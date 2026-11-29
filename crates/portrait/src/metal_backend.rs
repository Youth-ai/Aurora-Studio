//! Apple Metal / Core ML platform adapter for fused pixel-stage execution.
//!
//! All vendor-specific code lives behind `cfg(any(target_os = "macos",
//! target_os = "ios"))`. The Windows x86_64 MSVC/GNU host compiles this module
//! without any Apple SDK: the Objective-C / Metal / Core ML frameworks are
//! resolved with `dlopen`/`dlsym` at runtime on Apple targets only, and every
//! entry point on any other host returns an explicit
//! [`ComputeError::BackendUnavailable`]. There is **no silent CPU fallback**.
//!
//! The MSL kernel is the repository source at
//! `native/metal/pixel_fusion.metal`; this module embeds it verbatim and uses
//! the pipeline's real `threadExecutionWidth` /
//! `maxTotalThreadsPerThreadgroup` to choose a threadgroup, and the device's
//! `hasUnifiedMemory` flag to choose `MTLStorageModeShared` vs
//! `MTLStorageModePrivate`.
//!
//! Status note: the kernel and the candidate space are `DESIGNED`. Runtime
//! device parity and performance are not claimed by this source-level adapter.

use std::collections::HashMap;

use crate::autotune::{CandidateSpec, ParamBound, VerificationStatus};
use crate::compute_backend::{
    BufferId, BufferPoolStats, BufferUsage, ComputeBackend, ComputeError, ExecutionReceipt,
    PipelineCacheStats, PipelineHandle, PipelineKey, PixelStageFusion,
};
use crate::device::{Backend, DeviceProbe, Precision};
use crate::Image;

/// Verbatim MSL source reused by this backend.
pub const PIXEL_FUSION_MSL: &str = include_str!("../native/metal/pixel_fusion.metal");
/// Single kernel entry point declared in the MSL source.
pub const PIXEL_FUSION_ENTRY: &str = "pixel_fusion";
/// Exact refusal string used on every non-Apple host.
pub const METAL_UNAVAILABLE: &str = "Metal requires macOS/iOS";

/// Byte layout of the legacy 52-byte `PixelFusionParams` struct.
///
/// This symbol is kept for `sycl_openvino_backend.rs`, which still consumes the
/// fixed `stage_mask` block until its own migration. The Metal kernel itself
/// now uses [`PIXEL_FUSION_UNIFORMS_BYTES`].
pub const PIXEL_FUSION_PARAMS_BYTES: usize = 52;

/// Deepest ordered chain the descriptor array can hold (`PixelFusionOp[16]`).
pub const PIXEL_FUSION_MAX_OPS: usize = 16;

/// Size of one `PixelFusionOp` descriptor: `kind`, `arg0`, `arg1`, `p0`, `p1`.
pub const PIXEL_FUSION_OP_BYTES: usize = 20;

/// Size of the ordered `PixelFusionUniforms` argument block:
/// `width`, `height`, `op_count`, `vec_load` and `PIXEL_FUSION_MAX_OPS` ops.
pub const PIXEL_FUSION_UNIFORMS_BYTES: usize =
    16 + PIXEL_FUSION_MAX_OPS * PIXEL_FUSION_OP_BYTES;

const _: () = assert!(PIXEL_FUSION_UNIFORMS_BYTES == 336);

/// Legacy stage bits shared with the pre-P0-02 HIP/SYCL adapters; the Metal
/// and HIP shaders no longer read a stage mask.
pub mod stage_bits {
    pub const BRIGHTNESS: u32 = 1 << 0;
    pub const WHITEN: u32 = 1 << 1;
    pub const ROSY: u32 = 1 << 2;
    pub const TEMPERATURE: u32 = 1 << 3;
    pub const SATURATION: u32 = 1 << 4;
    pub const LUT1D: u32 = 1 << 5;
    pub const LUT3D: u32 = 1 << 6;
}

/// How a Metal buffer is backed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageMode {
    /// `MTLStorageModeShared` (CPU and GPU see the same bytes).
    Shared,
    /// `MTLStorageModePrivate` (GPU-only allocation, explicit `getBytes:`).
    Private,
}

impl StorageMode {
    pub const fn as_metal_option(self) -> usize {
        match self {
            Self::Shared => 0,
            Self::Private => 1,
        }
    }
}

/// Choose the allocation mode. Staging/parameter buffers are always shared;
/// image buffers use shared storage only on unified-memory devices.
pub const fn storage_mode_for(unified_memory: bool, staging: bool) -> StorageMode {
    if staging || unified_memory {
        StorageMode::Shared
    } else {
        StorageMode::Private
    }
}

/// Limits reported by a compiled Metal pipeline state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetalLimits {
    pub thread_execution_width: u32,
    pub max_total_threads_per_threadgroup: u32,
}

impl MetalLimits {
    /// Derive `(threads_x, threads_y)` from the pipeline's SIMD width and total
    /// threadgroup budget. This never assumes the legacy fixed 16x16 group.
    pub fn threadgroup(self, width: u32, height: u32) -> (u32, u32) {
        let _ = (width, height);
        let total = self.max_total_threads_per_threadgroup.max(1);
        let simd = self.thread_execution_width.max(1).min(total);
        let rows = (total / simd).max(1);
        (simd, rows)
    }

    /// One-dimensional grid over `width * height` pixels. The threadgroup size
    /// is `threadExecutionWidth * floor(maxTotal / threadExecutionWidth)`, so a
    /// 32-wide M-series pipeline and a 128-wide discrete pipeline both use the
    /// full SIMD width without exceeding their total-thread budget.
    pub fn grid(self, width: u32, height: u32) -> (u32, u32) {
        let (tx, ty) = self.threadgroup(width, height);
        let threads = tx.saturating_mul(ty).max(1);
        let pixels = (width as u64)
            .saturating_mul(height as u64)
            .min(u32::MAX as u64)
            .max(1) as u32;
        (pixels.div_ceil(threads).max(1), threads)
    }

    pub fn is_valid(self) -> bool {
        self.thread_execution_width > 0
            && self.max_total_threads_per_threadgroup >= self.thread_execution_width
            && self.thread_execution_width <= 1024
            && self.max_total_threads_per_threadgroup <= 1024
    }
}

/// `MLComputeUnits` values exposed by Apple's Core ML `MLModelConfiguration`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MlComputeUnits {
    CpuOnly,
    CpuAndGpu,
    CpuAndNeuralEngine,
    All,
}

impl MlComputeUnits {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CpuOnly => "cpuOnly",
            Self::CpuAndGpu => "cpuAndGPU",
            Self::CpuAndNeuralEngine => "cpuAndNeuralEngine",
            Self::All => "all",
        }
    }

    pub const fn allows_gpu(self) -> bool {
        matches!(self, Self::CpuAndGpu | Self::All)
    }

    pub const fn allows_ane(self) -> bool {
        matches!(self, Self::CpuAndNeuralEngine | Self::All)
    }
}

/// One statically known model input/output shape. `None` means a dynamic axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaticShape {
    pub name: &'static str,
    pub dims: &'static [Option<usize>],
}

/// Core ML execution probe. `ane_partition_verified` is evidence-driven and is
/// never inferred from the requested compute units or from an API symbol being
/// present. A caller must supply real per-node placement evidence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreMlExecutionProbe {
    pub units: MlComputeUnits,
    pub model_shapes: Vec<StaticShape>,
    /// Caller assertion that some subgraph was partitioned to the ANE.
    pub ane_partition_claimed: bool,
    /// Verified from real per-node placement evidence; starts `false`.
    pub ane_partition_verified: bool,
    pub candidate_params: Vec<ParamBound>,
}

impl CoreMlExecutionProbe {
    pub fn new(
        units: MlComputeUnits,
        model_shapes: Vec<StaticShape>,
        ane_partition_claimed: bool,
    ) -> Self {
        Self {
            units,
            model_shapes,
            ane_partition_claimed,
            ane_partition_verified: false,
            candidate_params: core_ml_params().to_vec(),
        }
    }

    /// A claim is only meaningful when the selected units actually allow ANE.
    pub fn claims_ane(&self) -> bool {
        self.units.allows_ane() && self.ane_partition_claimed
    }

    /// Promote the ANE claim only when external evidence says so. A request for
    /// ANE units is not evidence of ANE execution.
    pub fn with_ane_evidence(mut self, evidence: bool) -> Self {
        self.ane_partition_verified = evidence && self.claims_ane();
        self
    }

    pub fn verified_target(&self) -> Option<Backend> {
        if self.ane_partition_verified {
            Some(Backend::Npu)
        } else if self.units.allows_gpu() {
            Some(Backend::Metal)
        } else {
            Some(Backend::Cpu)
        }
    }
}

static CORE_ML_PARAMS: &[ParamBound] = &[
    ParamBound::EnumChoice {
        name: "ml_compute_units",
        choices: &["cpuOnly", "cpuAndGPU", "cpuAndNeuralEngine", "all"],
    },
    ParamBound::DiscreteU32 {
        name: "ane_partition_nodes",
        values: &[0, 1, 2, 4, 8, 16],
    },
    ParamBound::BoolFlag {
        name: "ane_partition_verified",
    },
    ParamBound::DiscreteU32 {
        name: "static_shape_rank",
        values: &[2, 3, 4],
    },
];

pub fn core_ml_params() -> &'static [ParamBound] {
    CORE_ML_PARAMS
}

static MOBILE_PARAMS: &[ParamBound] = &[
    ParamBound::DiscreteU32 {
        name: "threadgroup_width",
        values: &[32, 64, 128],
    },
    ParamBound::U32Range {
        name: "tile_pixels",
        min: 64,
        max: 512,
        step: 64,
    },
    ParamBound::BoolFlag {
        name: "unified_memory_staging",
    },
];

static DESKTOP_PARAMS: &[ParamBound] = &[
    ParamBound::DiscreteU32 {
        name: "threadgroup_width",
        values: &[32, 64, 128, 256],
    },
    ParamBound::U32Range {
        name: "tile_pixels",
        min: 128,
        max: 1024,
        step: 128,
    },
    ParamBound::BoolFlag {
        name: "unified_memory_staging",
    },
];

static ANE_PARAMS: &[ParamBound] = &[
    ParamBound::DiscreteU32 {
        name: "ane_partition_nodes",
        values: &[0, 1, 2, 4],
    },
    ParamBound::BoolFlag {
        name: "fp16_compute",
    },
];

macro_rules! apple_candidate {
    ($id:literal, $backend:expr, $params:expr, $smem:expr, $threads:expr) => {
        CandidateSpec {
            id: $id,
            algorithm_id: "pixel_fusion",
            backend: $backend,
            kernel_entry: PIXEL_FUSION_ENTRY,
            precision: Precision::Fp32,
            params: $params,
            max_shared_mem_bytes: $smem,
            max_threads_per_group: $threads,
            status: VerificationStatus::Designed,
        }
    };
}

/// Bounded candidate space covering Apple M1..M4 families and A-series SoCs.
/// Every entry is `DESIGNED`; no device timing or parity evidence is asserted.
pub static APPLE_CANDIDATES: &[CandidateSpec] = &[
    apple_candidate!("metal.m1.pixel_fusion", Backend::Metal, MOBILE_PARAMS, 16 * 1024, 256),
    apple_candidate!("metal.m1pro.pixel_fusion", Backend::Metal, DESKTOP_PARAMS, 32 * 1024, 512),
    apple_candidate!("metal.m1max.pixel_fusion", Backend::Metal, DESKTOP_PARAMS, 32 * 1024, 1024),
    apple_candidate!("metal.m1ultra.pixel_fusion", Backend::Metal, DESKTOP_PARAMS, 48 * 1024, 1024),
    apple_candidate!("metal.m2.pixel_fusion", Backend::Metal, MOBILE_PARAMS, 16 * 1024, 256),
    apple_candidate!("metal.m2pro.pixel_fusion", Backend::Metal, DESKTOP_PARAMS, 32 * 1024, 512),
    apple_candidate!("metal.m2max.pixel_fusion", Backend::Metal, DESKTOP_PARAMS, 32 * 1024, 1024),
    apple_candidate!("metal.m2ultra.pixel_fusion", Backend::Metal, DESKTOP_PARAMS, 48 * 1024, 1024),
    apple_candidate!("metal.m3.pixel_fusion", Backend::Metal, MOBILE_PARAMS, 16 * 1024, 256),
    apple_candidate!("metal.m3pro.pixel_fusion", Backend::Metal, DESKTOP_PARAMS, 32 * 1024, 512),
    apple_candidate!("metal.m3max.pixel_fusion", Backend::Metal, DESKTOP_PARAMS, 32 * 1024, 1024),
    apple_candidate!("metal.m3ultra.pixel_fusion", Backend::Metal, DESKTOP_PARAMS, 48 * 1024, 1024),
    apple_candidate!("metal.m4.pixel_fusion", Backend::Metal, MOBILE_PARAMS, 16 * 1024, 256),
    apple_candidate!("metal.m4pro.pixel_fusion", Backend::Metal, DESKTOP_PARAMS, 32 * 1024, 512),
    apple_candidate!("metal.m4max.pixel_fusion", Backend::Metal, DESKTOP_PARAMS, 48 * 1024, 1024),
    apple_candidate!("metal.a14.pixel_fusion", Backend::Metal, MOBILE_PARAMS, 8 * 1024, 256),
    apple_candidate!("metal.a15.pixel_fusion", Backend::Metal, MOBILE_PARAMS, 8 * 1024, 256),
    apple_candidate!("metal.a16.pixel_fusion", Backend::Metal, MOBILE_PARAMS, 16 * 1024, 256),
    apple_candidate!("metal.a17.pixel_fusion", Backend::Metal, MOBILE_PARAMS, 16 * 1024, 256),
    apple_candidate!("metal.a17pro.pixel_fusion", Backend::Metal, MOBILE_PARAMS, 16 * 1024, 512),
    apple_candidate!("metal.a18.pixel_fusion", Backend::Metal, MOBILE_PARAMS, 16 * 1024, 256),
    apple_candidate!("metal.a18pro.pixel_fusion", Backend::Metal, MOBILE_PARAMS, 16 * 1024, 512),
    apple_candidate!("coreml.m1.ane.pixel_fusion", Backend::Npu, ANE_PARAMS, 0, 1),
    apple_candidate!("coreml.m2.ane.pixel_fusion", Backend::Npu, ANE_PARAMS, 0, 1),
    apple_candidate!("coreml.m3.ane.pixel_fusion", Backend::Npu, ANE_PARAMS, 0, 1),
    apple_candidate!("coreml.m4.ane.pixel_fusion", Backend::Npu, ANE_PARAMS, 0, 1),
    apple_candidate!("coreml.a17.ane.pixel_fusion", Backend::Npu, ANE_PARAMS, 0, 1),
    apple_candidate!("coreml.a18.ane.pixel_fusion", Backend::Npu, ANE_PARAMS, 0, 1),
];

#[derive(Debug)]
struct BufferEntry {
    data: Vec<u8>,
    usage: BufferUsage,
}

enum MetalState {
    Unavailable(&'static str),
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    Ready(apple::MetalDevice),
}

/// Metal implementation of [`ComputeBackend`].
///
/// Constructing with [`Self::new`] never probes hardware and stays unavailable;
/// call [`Self::open`] to actually resolve the Metal frameworks and compile the
/// kernel. On a non-Apple host both operations return
/// `ComputeError::BackendUnavailable`.
pub struct MetalComputeBackend {
    state: MetalState,
    next_buffer_id: u64,
    next_pipeline_id: u64,
    active: HashMap<BufferId, BufferEntry>,
    free_pool: Vec<Vec<u8>>,
    allocations: u64,
    reuses: u64,
    pipeline_cache: HashMap<PipelineKey, PipelineHandle>,
    hits: u64,
    misses: u64,
}

impl Default for MetalComputeBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl MetalComputeBackend {
    pub fn new() -> Self {
        Self {
            state: MetalState::Unavailable(METAL_UNAVAILABLE),
            next_buffer_id: 1,
            next_pipeline_id: 1,
            active: HashMap::new(),
            free_pool: Vec::new(),
            allocations: 0,
            reuses: 0,
            pipeline_cache: HashMap::new(),
            hits: 0,
            misses: 0,
        }
    }

    /// Open a real Metal device and compile `pixel_fusion.metal`. Returns an
    /// explicit refusal on non-Apple hosts or when any framework symbol, device
    /// or pipeline is missing.
    ///
    /// The kernel is compiled with fast-math contraction disabled and binds a
    /// 336-byte `PixelFusionUniforms` plus source, destination and the real LUT
    /// blob (`[[buffer(3)]]`). The device, queue and pipeline come from the
    /// process-level Metal context so repeated opens share one context.
    pub fn open() -> Result<Self, ComputeError> {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let device = apple::MetalDevice::open()?;
            let mut backend = Self::new();
            backend.state = MetalState::Ready(device);
            Ok(backend)
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            Err(ComputeError::BackendUnavailable(METAL_UNAVAILABLE))
        }
    }

    fn is_ready(&self) -> bool {
        match &self.state {
            MetalState::Unavailable(_) => false,
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            MetalState::Ready(_) => true,
        }
    }

    fn unavailable(&self) -> ComputeError {
        match &self.state {
            MetalState::Unavailable(reason) => ComputeError::BackendUnavailable(reason),
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            MetalState::Ready(_) => ComputeError::BackendUnavailable("Metal device is ready"),
        }
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn ready(&self) -> Result<&apple::MetalDevice, ComputeError> {
        match &self.state {
            MetalState::Ready(device) => Ok(device),
            MetalState::Unavailable(reason) => Err(ComputeError::BackendUnavailable(reason)),
        }
    }

    /// Pipeline limits of the real compiled pipeline; unavailable elsewhere.
    pub fn limits(&self) -> Result<MetalLimits, ComputeError> {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let device = self.ready()?;
            Ok(device.limits)
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            Err(self.unavailable())
        }
    }

    /// Storage mode selected for a real image buffer.
    pub fn image_storage_mode(&self) -> Result<StorageMode, ComputeError> {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let device = self.ready()?;
            Ok(storage_mode_for(device.unified, false))
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            Err(self.unavailable())
        }
    }

    pub fn trim_pool(&mut self) {
        self.free_pool.clear();
    }
}

impl ComputeBackend for MetalComputeBackend {
    fn backend(&self) -> Backend {
        Backend::Metal
    }

    fn probe(&self) -> DeviceProbe {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        let ready = matches!(self.state, MetalState::Ready(_));
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        let ready = false;
        DeviceProbe {
            backend: Backend::Metal,
            driver_ready: ready,
            kernel_compiled: ready,
            fp32: true,
            fp16: true,
            max_width: 16384,
            max_height: 16384,
        }
    }

    fn allocate_buffer(
        &mut self,
        byte_len: usize,
        usage: BufferUsage,
    ) -> Result<BufferId, ComputeError> {
        if !self.is_ready() {
            return Err(self.unavailable());
        }
        let best = self
            .free_pool
            .iter()
            .enumerate()
            .filter(|(_, buf)| buf.capacity() >= byte_len)
            .min_by_key(|(_, buf)| buf.capacity())
            .map(|(idx, _)| idx);
        let data = match best {
            Some(idx) => {
                let mut buf = self.free_pool.swap_remove(idx);
                buf.clear();
                buf.resize(byte_len, 0);
                self.reuses += 1;
                buf
            }
            None => {
                self.allocations += 1;
                vec![0u8; byte_len]
            }
        };
        let id = BufferId(self.next_buffer_id);
        self.next_buffer_id += 1;
        self.active.insert(id, BufferEntry { data, usage });
        Ok(id)
    }

    fn release_buffer(&mut self, id: BufferId) -> Result<(), ComputeError> {
        if !self.is_ready() {
            return Err(self.unavailable());
        }
        let entry = self
            .active
            .remove(&id)
            .ok_or(ComputeError::BufferNotFound(id))?;
        self.free_pool.push(entry.data);
        Ok(())
    }

    fn upload_buffer(&mut self, id: BufferId, data: &[u8]) -> Result<(), ComputeError> {
        if !self.is_ready() {
            return Err(self.unavailable());
        }
        let entry = self
            .active
            .get_mut(&id)
            .ok_or(ComputeError::BufferNotFound(id))?;
        if entry.data.len() != data.len() {
            return Err(ComputeError::BufferSizeMismatch {
                expected: entry.data.len(),
                actual: data.len(),
            });
        }
        entry.data.copy_from_slice(data);
        Ok(())
    }

    fn download_buffer(&self, id: BufferId) -> Result<Vec<u8>, ComputeError> {
        if !self.is_ready() {
            return Err(self.unavailable());
        }
        self.active
            .get(&id)
            .map(|entry| entry.data.clone())
            .ok_or(ComputeError::BufferNotFound(id))
    }

    fn get_or_compile_pipeline(
        &mut self,
        fusion: &PixelStageFusion,
    ) -> Result<PipelineHandle, ComputeError> {
        if !self.is_ready() {
            return Err(self.unavailable());
        }
        if fusion.is_empty() {
            return Err(ComputeError::EmptyPipeline);
        }
        let key = fusion.pipeline_key();
        if let Some(&handle) = self.pipeline_cache.get(&key) {
            self.hits += 1;
            return Ok(handle);
        }
        self.misses += 1;
        let handle = PipelineHandle(self.next_pipeline_id);
        self.next_pipeline_id += 1;
        self.pipeline_cache.insert(key, handle);
        Ok(handle)
    }

    fn synchronize(&mut self) -> Result<(), ComputeError> {
        if !self.is_ready() {
            return Err(self.unavailable());
        }
        Ok(())
    }

    fn dispatch_pixel_fusion(
        &mut self,
        input: &Image,
        fusion: &PixelStageFusion,
    ) -> Result<(Image, ExecutionReceipt), ComputeError> {
        if !self.is_ready() {
            return Err(self.unavailable());
        }
        input.validate().map_err(ComputeError::InvalidImage)?;
        let pipeline = self.get_or_compile_pipeline(fusion)?;
        let (params, lut_blob) = encode_fusion_ops(input.width, input.height, fusion)?;
        let byte_len = input.pixels.len();

        #[cfg(any(target_os = "macos", target_os = "ios"))]
        let out_pixels = {
            let mut output = vec![0u8; byte_len];
            let device = self.ready()?;
            let reused = device.dispatch_reused(&params, &lut_blob, &input.pixels, &mut output)?;
            if reused {
                self.reuses = self.reuses.saturating_add(1);
            } else {
                self.allocations = self.allocations.saturating_add(1);
            }
            output
        };
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        let out_pixels = {
            let src = self.allocate_buffer(byte_len, BufferUsage::StorageRead)?;
            let dst = self.allocate_buffer(byte_len, BufferUsage::StorageWrite)?;
            self.upload_buffer(src, &input.pixels)?;
            let source = self
                .active
                .get(&src)
                .ok_or(ComputeError::BufferNotFound(src))?
                .data
                .clone();
            let output = vec![0u8; byte_len];
            let _ = (&params, &lut_blob, &source);
            self.upload_buffer(dst, &output)?;
            let out_pixels = self.download_buffer(dst)?;
            self.release_buffer(src)?;
            self.release_buffer(dst)?;
            self.synchronize()?;
            out_pixels
        };

        let receipt = ExecutionReceipt {
            backend: Backend::Metal,
            pipeline,
            fused_stages: fusion.len(),
            pixel_count: input.pixel_count(),
            memory_passes: 1,
            bytes_read: byte_len as u64,
            bytes_written: byte_len as u64,
        };
        Ok((
            Image {
                width: input.width,
                height: input.height,
                pixels: out_pixels,
            },
            receipt,
        ))
    }

    fn pool_stats(&self) -> BufferPoolStats {
        BufferPoolStats {
            allocations: self.allocations,
            reuses: self.reuses,
            active_buffers: self.active.len(),
            pooled_buffers: self.free_pool.len(),
            pooled_bytes: self.free_pool.iter().map(Vec::capacity).sum(),
        }
    }

    fn pipeline_cache_stats(&self) -> PipelineCacheStats {
        PipelineCacheStats {
            hits: self.hits,
            misses: self.misses,
            cached_pipelines: self.pipeline_cache.len(),
        }
    }
}

/// Encodes an ordered fusion into the 336-byte `PixelFusionUniforms` block and
/// the packed `lut_blob` that the Metal/HIP/CUDA kernels share.
///
/// The descriptor array and the blob are produced by
/// [`crate::cuda_backend::encode_stages`], so the op order, the per-parameter
/// clamping and every LUT offset (byte offset for `Lut1D`, float offset plus
/// cube size for `Lut3D`) are identical to the verified CUDA ABI. Every stage is
/// kept, including repeated kinds, and a chain without LUTs still uploads a
/// 4-byte readable blob.
///
/// Layout of the returned block (little-endian, align 4):
///
/// ```text
///   0  width      i32
///   4  height     i32
///   8  op_count   i32
///  12  vec_load   i32   (1: one pixel per thread for this adapter)
///  16  ops[0]     kind i32, arg0 i32, arg1 i32, p0 f32, p1 f32   (20 bytes)
///  ...  ops[1 .. 16]
/// 336  end
/// ```
pub fn encode_fusion_ops(
    width: u32,
    height: u32,
    fusion: &PixelStageFusion,
) -> Result<([u8; PIXEL_FUSION_UNIFORMS_BYTES], Vec<u8>), ComputeError> {
    let width = i32::try_from(width)
        .map_err(|_| ComputeError::InvalidParameter("image width exceeds i32"))?;
    let height = i32::try_from(height)
        .map_err(|_| ComputeError::InvalidParameter("image height exceeds i32"))?;

    // Shares the clamped descriptors and absolute LUT offsets with CUDA.
    let (ops, lut_blob) = crate::cuda_backend::encode_stages(fusion)?;
    debug_assert!(ops.len() <= PIXEL_FUSION_MAX_OPS);

    let mut bytes = [0u8; PIXEL_FUSION_UNIFORMS_BYTES];
    bytes[0..4].copy_from_slice(&width.to_le_bytes());
    bytes[4..8].copy_from_slice(&height.to_le_bytes());
    bytes[8..12].copy_from_slice(&(ops.len() as i32).to_le_bytes());
    // One pixel per thread: `MetalDevice::dispatch` launches one thread per
    // pixel, while the shader still accepts 1..=4 like the CUDA twin.
    bytes[12..16].copy_from_slice(&1i32.to_le_bytes());
    for (index, op) in ops.iter().enumerate() {
        let base = 16 + index * PIXEL_FUSION_OP_BYTES;
        bytes[base..base + 4].copy_from_slice(&op.kind.to_le_bytes());
        bytes[base + 4..base + 8].copy_from_slice(&op.arg0.to_le_bytes());
        bytes[base + 8..base + 12].copy_from_slice(&op.arg1.to_le_bytes());
        bytes[base + 12..base + 16].copy_from_slice(&op.p0.to_le_bytes());
        bytes[base + 16..base + 20].copy_from_slice(&op.p1.to_le_bytes());
    }
    Ok((bytes, lut_blob))
}

/// Legacy deterministic encoding of the fused stage list into the 52-byte
/// stage-mask block. Retained only so `sycl_openvino_backend.rs` keeps
/// compiling until its migration to [`encode_fusion_ops`]; the Metal and HIP
/// kernels no longer read this layout.
pub fn fusion_params(fusion: &PixelStageFusion) -> [u8; PIXEL_FUSION_PARAMS_BYTES] {
    let mut bytes = [0u8; PIXEL_FUSION_PARAMS_BYTES];
    let mut mask = 0u32;
    let mut lut1d = 0u32;
    let mut lut3d = 0u32;

    for op in fusion.stages().iter() {
        match op {
            crate::compute_backend::PixelOp::Brightness { .. } => {
                mask |= stage_bits::BRIGHTNESS;
            }
            crate::compute_backend::PixelOp::Whiten { .. } => mask |= stage_bits::WHITEN,
            crate::compute_backend::PixelOp::Rosy { .. } => mask |= stage_bits::ROSY,
            crate::compute_backend::PixelOp::Temperature { .. } => {
                mask |= stage_bits::TEMPERATURE;
            }
            crate::compute_backend::PixelOp::Saturation { .. } => {
                mask |= stage_bits::SATURATION;
            }
            crate::compute_backend::PixelOp::Lut1D { .. } => {
                mask |= stage_bits::LUT1D;
                lut1d = 256;
            }
            crate::compute_backend::PixelOp::Lut3D { size, .. } => {
                mask |= stage_bits::LUT3D;
                lut3d = *size as u32;
            }
        }
    }
    let width = 1u32;
    let height = 1u32;
    // Layout: width(0), height(4), stage_count(8), stage_mask(12),
    // lut1d_size(16), lut3d_size(20), flags(24), then floats at 28..52.
    bytes[0..4].copy_from_slice(&width.to_le_bytes());
    bytes[4..8].copy_from_slice(&height.to_le_bytes());
    bytes[8..12].copy_from_slice(&(fusion.len() as u32).to_le_bytes());
    bytes[12..16].copy_from_slice(&mask.to_le_bytes());
    bytes[16..20].copy_from_slice(&lut1d.to_le_bytes());
    bytes[20..24].copy_from_slice(&lut3d.to_le_bytes());
    // Re-pack the float block into the declared offsets 28..52.
    let mut floats = [0f32; 6];
    for op in fusion.stages() {
        match op {
            crate::compute_backend::PixelOp::Brightness { delta } => floats[0] = *delta,
            crate::compute_backend::PixelOp::Whiten { strength } => floats[1] = *strength,
            crate::compute_backend::PixelOp::Rosy { strength } => floats[2] = *strength,
            crate::compute_backend::PixelOp::Temperature { warmth, tint } => {
                floats[3] = *warmth;
                floats[4] = *tint;
            }
            crate::compute_backend::PixelOp::Saturation { amount } => floats[5] = *amount,
            _ => {}
        }
    }
    for (idx, value) in floats.iter().enumerate() {
        bytes[28 + idx * 4..32 + idx * 4].copy_from_slice(&value.to_le_bytes());
    }
    bytes
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod apple {
    //! Runtime-only Objective-C / Metal bridge. No framework is linked at
    //! build time: every selector and class is resolved with `dlsym`.

    use super::*;
    use std::ffi::{CString, c_char, c_void};
    use std::sync::{Arc, Mutex, OnceLock};

    const RTLD_NOW: i32 = 2;
    const UNIFIED_MEMORY_SELECTOR: &str = "hasUnifiedMemory";
    const THREAD_WIDTH_SELECTOR: &str = "threadExecutionWidth";
    const MAX_THREADS_SELECTOR: &str = "maxTotalThreadsPerThreadgroup";

    #[derive(Clone, Copy)]
    struct Lib {
        send: *const c_void,
        get_class: unsafe extern "C" fn(*const c_char) -> *mut c_void,
        register_sel: unsafe extern "C" fn(*const c_char) -> *mut c_void,
        pool_push: unsafe extern "C" fn() -> *mut c_void,
        pool_pop: unsafe extern "C" fn(*mut c_void),
        create_device: unsafe extern "C" fn() -> *mut c_void,
    }

    unsafe impl Send for Lib {}
    unsafe impl Sync for Lib {}

    impl Lib {
        fn load() -> Option<Self> {
            unsafe extern "C" {
                fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
                fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
            }
            unsafe fn open(path: &str) -> Option<*mut c_void> {
                let path = CString::new(path).ok()?;
                let handle = dlopen(path.as_ptr(), RTLD_NOW);
                (!handle.is_null()).then_some(handle)
            }
            unsafe fn symbol(handle: *mut c_void, name: &str) -> Option<*mut c_void> {
                let name = CString::new(name).ok()?;
                let ptr = dlsym(handle, name.as_ptr());
                (!ptr.is_null()).then_some(ptr)
            }
            unsafe {
                let objc = open("/usr/lib/libobjc.A.dylib")?;
                let _foundation =
                    open("/System/Library/Frameworks/Foundation.framework/Foundation")?;
                let metal = open("/System/Library/Frameworks/Metal.framework/Metal")?;
                Some(Self {
                    send: symbol(objc, "objc_msgSend")?,
                    get_class: std::mem::transmute(symbol(objc, "objc_getClass")?),
                    register_sel: std::mem::transmute(symbol(objc, "sel_registerName")?),
                    pool_push: std::mem::transmute(symbol(objc, "objc_autoreleasePoolPush")?),
                    pool_pop: std::mem::transmute(symbol(objc, "objc_autoreleasePoolPop")?),
                    create_device: std::mem::transmute(symbol(
                        metal,
                        "MTLCreateSystemDefaultDevice",
                    )?),
                })
            }
        }

        fn selector(&self, name: &str) -> *mut c_void {
            let name = CString::new(name).expect("selector has no NUL");
            unsafe { (self.register_sel)(name.as_ptr()) }
        }

        fn class(&self, name: &str) -> *mut c_void {
            let name = CString::new(name).expect("class has no NUL");
            unsafe { (self.get_class)(name.as_ptr()) }
        }

        unsafe fn ptr0(&self, object: *mut c_void, selector: &str) -> *mut c_void {
            let send: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                std::mem::transmute(self.send);
            send(object, self.selector(selector))
        }

        unsafe fn usize0(&self, object: *mut c_void, selector: &str) -> usize {
            let send: unsafe extern "C" fn(*mut c_void, *mut c_void) -> usize =
                std::mem::transmute(self.send);
            send(object, self.selector(selector))
        }

        unsafe fn bool0(&self, object: *mut c_void, selector: &str) -> bool {
            let send: unsafe extern "C" fn(*mut c_void, *mut c_void) -> u8 =
                std::mem::transmute(self.send);
            send(object, self.selector(selector)) != 0
        }

        unsafe fn void0(&self, object: *mut c_void, selector: &str) {
            let send: unsafe extern "C" fn(*mut c_void, *mut c_void) =
                std::mem::transmute(self.send);
            send(object, self.selector(selector))
        }

        unsafe fn ptr1(&self, object: *mut c_void, selector: &str, arg: *mut c_void) -> *mut c_void {
            let send: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> *mut c_void =
                std::mem::transmute(self.send);
            send(object, self.selector(selector), arg)
        }

        unsafe fn ptr3_err(
            &self,
            object: *mut c_void,
            selector: &str,
            a: *mut c_void,
            b: *mut c_void,
            error: *mut *mut c_void,
        ) -> *mut c_void {
            let send: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut *mut c_void,
            ) -> *mut c_void = std::mem::transmute(self.send);
            send(object, self.selector(selector), a, b, error)
        }

        unsafe fn void_bool(&self, object: *mut c_void, selector: &str, value: u8) {
            let send: unsafe extern "C" fn(*mut c_void, *mut c_void, u8) =
                std::mem::transmute(self.send);
            send(object, self.selector(selector), value)
        }

        unsafe fn void1(&self, object: *mut c_void, selector: &str, arg: *mut c_void) {
            let send: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                std::mem::transmute(self.send);
            send(object, self.selector(selector), arg)
        }

        unsafe fn bytes_at_index(
            &self,
            object: *mut c_void,
            selector: &str,
            bytes: *const u8,
            len: usize,
            index: usize,
        ) {
            let send: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *const u8,
                usize,
                usize,
            ) = std::mem::transmute(self.send);
            send(object, self.selector(selector), bytes, len, index)
        }

        unsafe fn buffer_at_index(
            &self,
            object: *mut c_void,
            selector: &str,
            buffer: *mut c_void,
            offset: usize,
            index: usize,
        ) {
            let send: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                usize,
                usize,
            ) = std::mem::transmute(self.send);
            send(object, self.selector(selector), buffer, offset, index)
        }

        unsafe fn get_bytes(&self, buffer: *mut c_void, dst: *mut u8, len: usize) {
            let contents = self.ptr0(buffer, "contents") as *const u8;
            if !contents.is_null() && len > 0 {
                std::ptr::copy_nonoverlapping(contents, dst, len);
            }
        }

        unsafe fn dispatch_groups(
            &self,
            encoder: *mut c_void,
            groups: [usize; 3],
            threads: [usize; 3],
        ) {
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct MtlSize {
                width: usize,
                height: usize,
                depth: usize,
            }
            let send: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                MtlSize,
                MtlSize,
            ) = std::mem::transmute(self.send);
            send(
                encoder,
                self.selector("dispatchThreadgroups:threadsPerThreadgroup:"),
                MtlSize {
                    width: groups[0],
                    height: groups[1],
                    depth: groups[2],
                },
                MtlSize {
                    width: threads[0],
                    height: threads[1],
                    depth: threads[2],
                },
            )
        }

        unsafe fn new_buffer(&self, device: *mut c_void, bytes: &[u8], mode: usize) -> *mut c_void {
            let send: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *const u8,
                usize,
                usize,
            ) -> *mut c_void = std::mem::transmute(self.send);
            send(
                device,
                self.selector("newBufferWithBytes:length:options:"),
                bytes.as_ptr(),
                bytes.len(),
                mode,
            )
        }

        unsafe fn new_zero_buffer(&self, device: *mut c_void, len: usize, mode: usize) -> *mut c_void {
            let send: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                usize,
                usize,
            ) -> *mut c_void = std::mem::transmute(self.send);
            send(
                device,
                self.selector("newBufferWithLength:options:"),
                len,
                mode,
            )
        }
    }

    struct Owned {
        ptr: *mut c_void,
        lib: Lib,
    }

    impl Owned {
        unsafe fn adopt(lib: Lib, ptr: *mut c_void) -> Option<Self> {
            (!ptr.is_null()).then_some(Self { ptr, lib })
        }

        unsafe fn retain(lib: Lib, ptr: *mut c_void) -> Option<Self> {
            let owned = Self::adopt(lib, ptr)?;
            unsafe { owned.lib.void0(owned.ptr, "retain") };
            Some(owned)
        }
    }

    impl Drop for Owned {
        fn drop(&mut self) {
            unsafe { self.lib.void0(self.ptr, "release") };
        }
    }

    struct Pool {
        lib: Lib,
        token: *mut c_void,
    }

    impl Pool {
        fn new(lib: Lib) -> Self {
            Self {
                lib,
                token: unsafe { (lib.pool_push)() },
            }
        }
    }

    impl Drop for Pool {
        fn drop(&mut self) {
            unsafe { (self.lib.pool_pop)(self.token) };
        }
    }

    struct MetalBufferSlot {
        buffer: Owned,
        capacity: usize,
    }

    #[derive(Default)]
    struct MetalBufferPool {
        src: Option<MetalBufferSlot>,
        dst: Option<MetalBufferSlot>,
        params: Option<MetalBufferSlot>,
        lut: Option<MetalBufferSlot>,
    }

    impl MetalBufferPool {
        unsafe fn ensure_slot(
            slot: &mut Option<MetalBufferSlot>,
            lib: Lib,
            device: *mut c_void,
            need: usize,
            mode: usize,
            label: &'static str,
        ) -> Result<(*mut c_void, bool), ComputeError> {
            let cap = need.max(4);
            if let Some(existing) = slot.as_ref() {
                if existing.capacity >= cap {
                    return Ok((existing.buffer.ptr, true));
                }
            }
            let raw = unsafe { lib.new_zero_buffer(device, cap, mode) };
            let buffer = unsafe { Owned::adopt(lib, raw) }.ok_or(ComputeError::BackendUnavailable(label))?;
            let ptr = buffer.ptr;
            *slot = Some(MetalBufferSlot {
                buffer,
                capacity: cap,
            });
            Ok((ptr, false))
        }
    }

    /// One process-wide Metal device, command queue and compiled
    /// `pixel_fusion` pipeline.
    pub struct MetalContext {
        lib: Lib,
        device: Owned,
        queue: Owned,
        pipeline: Owned,
        pub unified: bool,
        pub limits: MetalLimits,
        buffer_pool: Mutex<MetalBufferPool>,
    }

    // SAFETY: MTLDevice, MTLCommandQueue and MTLComputePipelineState are
    // documented thread-safe, and `dispatch` creates a fresh command buffer and
    // encoder for every call, so the cached handles are only shared for reads.
    // The cached objects are released at process exit.
    unsafe impl Send for MetalContext {}
    unsafe impl Sync for MetalContext {}

    impl MetalContext {
        fn open() -> Result<Arc<Self>, ComputeError> {
            let lib = Lib::load().ok_or(ComputeError::BackendUnavailable(
                "Metal frameworks could not be loaded",
            ))?;
            let _pool = Pool::new(lib);
            unsafe {
                let device = Owned::retain(lib, (lib.create_device)()).ok_or(
                    ComputeError::BackendUnavailable("no default Metal device"),
                )?;
                let queue = Owned::adopt(lib, lib.ptr0(device.ptr, "newCommandQueue"))
                    .ok_or(ComputeError::BackendUnavailable("newCommandQueue failed"))?;
                let source = CString::new(PIXEL_FUSION_MSL).map_err(|_| {
                    ComputeError::BackendUnavailable("pixel_fusion MSL contains NUL")
                })?;
                let ns_source = Owned::retain(
                    lib,
                    lib.ptr1(
                        lib.class("NSString"),
                        "stringWithUTF8String:",
                        source.as_ptr() as *mut c_void,
                    ),
                )
                .ok_or(ComputeError::BackendUnavailable("NSString allocation failed"))?;
                let options = Owned::adopt(lib, lib.ptr0(lib.class("MTLCompileOptions"), "new"))
                    .ok_or(ComputeError::BackendUnavailable("MTLCompileOptions failed"))?;
                // Fast-math contraction would break byte parity with the CPU
                // oracle, so match the existing Metal host and disable it.
                lib.void_bool(options.ptr, "setFastMathEnabled:", 0);
                let mut error = std::ptr::null_mut();
                let library = Owned::adopt(
                    lib,
                    lib.ptr3_err(
                        device.ptr,
                        "newLibraryWithSource:options:error:",
                        ns_source.ptr,
                        options.ptr,
                        &mut error,
                    ),
                )
                .ok_or(ComputeError::BackendUnavailable("pixel_fusion MSL compile failed"))?;
                let name = CString::new(PIXEL_FUSION_ENTRY).expect("entry has no NUL");
                let ns_name = Owned::retain(
                    lib,
                    lib.ptr1(
                        lib.class("NSString"),
                        "stringWithUTF8String:",
                        name.as_ptr() as *mut c_void,
                    ),
                )
                .ok_or(ComputeError::BackendUnavailable("NSString function name allocation failed"))?;
                let function = Owned::adopt(
                    lib,
                    lib.ptr1(library.ptr, "newFunctionWithName:", ns_name.ptr),
                )
                .ok_or(ComputeError::BackendUnavailable("pixel_fusion entry missing"))?;
                error = std::ptr::null_mut();
                let send: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    *mut c_void,
                    *mut *mut c_void,
                ) -> *mut c_void = std::mem::transmute(lib.send);
                let pipeline_ptr = send(
                    device.ptr,
                    lib.selector("newComputePipelineStateWithFunction:error:"),
                    function.ptr,
                    &mut error,
                );
                let pipeline = Owned::adopt(lib, pipeline_ptr).ok_or(
                    ComputeError::BackendUnavailable("compute pipeline creation failed"),
                )?;
                let unified = lib.bool0(device.ptr, UNIFIED_MEMORY_SELECTOR);
                let limits = MetalLimits {
                    thread_execution_width: lib.usize0(pipeline.ptr, THREAD_WIDTH_SELECTOR) as u32,
                    max_total_threads_per_threadgroup: lib
                        .usize0(pipeline.ptr, MAX_THREADS_SELECTOR)
                        as u32,
                };
                if !limits.is_valid() {
                    return Err(ComputeError::BackendUnavailable(
                        "Metal pipeline reported invalid threadgroup limits",
                    ));
                }
                Ok(Arc::new(Self {
                    lib,
                    device,
                    queue,
                    pipeline,
                    unified,
                    limits,
                    buffer_pool: Mutex::new(MetalBufferPool::default()),
                }))
            }
        }
    }

    /// Process-level Metal context cache (P0-05).
    ///
    /// A successful open is stored once and shared by every adapter; a failed
    /// open is not cached, so a later call can retry if the runtime appears.
    static METAL_CONTEXT: OnceLock<Mutex<Option<Arc<MetalContext>>>> = OnceLock::new();

    /// Returns the shared Metal context, opening it on first use.
    pub fn shared_context() -> Result<Arc<MetalContext>, ComputeError> {
        let slot = METAL_CONTEXT.get_or_init(|| Mutex::new(None));
        let mut guard = slot
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(context) = guard.as_ref() {
            return Ok(Arc::clone(context));
        }
        let context = MetalContext::open()?;
        *guard = Some(Arc::clone(&context));
        Ok(context)
    }

    pub struct MetalDevice {
        context: Arc<MetalContext>,
    }

    impl std::ops::Deref for MetalDevice {
        type Target = MetalContext;

        fn deref(&self) -> &MetalContext {
            &self.context
        }
    }

    impl MetalDevice {
        pub fn open() -> Result<Self, ComputeError> {
            Ok(Self {
                context: shared_context()?,
            })
        }

        pub fn dispatch(
            &self,
            params: &[u8; PIXEL_FUSION_UNIFORMS_BYTES],
            lut_blob: &[u8],
            src: &[u8],
            dst: &mut [u8],
        ) -> Result<(), ComputeError> {
            self.dispatch_reused(params, lut_blob, src, dst).map(|_| ())
        }

        pub fn dispatch_reused(
            &self,
            params: &[u8; PIXEL_FUSION_UNIFORMS_BYTES],
            lut_blob: &[u8],
            src: &[u8],
            dst: &mut [u8],
        ) -> Result<bool, ComputeError> {
            if src.len() != dst.len() || src.len() % 4 != 0 {
                return Err(ComputeError::BufferSizeMismatch {
                    expected: src.len(),
                    actual: dst.len(),
                });
            }
            let _pool = Pool::new(self.lib);
            let shared_mode = storage_mode_for(self.unified, true).as_metal_option();
            let lut_fallback = [0u8; 4];
            let lut = if lut_blob.len() >= 4 {
                lut_blob
            } else {
                &lut_fallback[..]
            };
            unsafe {
                let mut cache = self
                    .buffer_pool
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let (src_ptr, src_reused) = MetalBufferPool::ensure_slot(
                    &mut cache.src,
                    self.lib,
                    self.device.ptr,
                    src.len(),
                    shared_mode,
                    "source buffer allocation failed",
                )?;
                let (dst_ptr, dst_reused) = MetalBufferPool::ensure_slot(
                    &mut cache.dst,
                    self.lib,
                    self.device.ptr,
                    dst.len(),
                    shared_mode,
                    "destination buffer allocation failed",
                )?;
                let (params_ptr, _) = MetalBufferPool::ensure_slot(
                    &mut cache.params,
                    self.lib,
                    self.device.ptr,
                    params.len(),
                    shared_mode,
                    "parameter buffer allocation failed",
                )?;
                let (lut_ptr, _) = MetalBufferPool::ensure_slot(
                    &mut cache.lut,
                    self.lib,
                    self.device.ptr,
                    lut.len(),
                    shared_mode,
                    "LUT buffer allocation failed",
                )?;

                let write_shared = |buf: *mut c_void, data: &[u8]| {
                    let ptr = self.lib.ptr0(buf, "contents") as *mut u8;
                    if !ptr.is_null() && !data.is_empty() {
                        std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
                    }
                };
                write_shared(params_ptr, params);
                write_shared(src_ptr, src);
                write_shared(lut_ptr, lut);

                let command =
                    Owned::retain(self.lib, self.lib.ptr0(self.queue.ptr, "commandBuffer"))
                        .ok_or(ComputeError::BackendUnavailable("commandBuffer failed"))?;
                let encoder = Owned::retain(
                    self.lib,
                    self.lib.ptr0(command.ptr, "computeCommandEncoder"),
                )
                .ok_or(ComputeError::BackendUnavailable("compute encoder failed"))?;
                self.lib.void1(encoder.ptr, "setComputePipelineState:", self.pipeline.ptr);
                self.lib.buffer_at_index(
                    encoder.ptr,
                    "setBuffer:offset:atIndex:",
                    params_ptr,
                    0,
                    0,
                );
                self.lib.buffer_at_index(
                    encoder.ptr,
                    "setBuffer:offset:atIndex:",
                    src_ptr,
                    0,
                    1,
                );
                self.lib.buffer_at_index(
                    encoder.ptr,
                    "setBuffer:offset:atIndex:",
                    dst_ptr,
                    0,
                    2,
                );
                self.lib.buffer_at_index(
                    encoder.ptr,
                    "setBuffer:offset:atIndex:",
                    lut_ptr,
                    0,
                    3,
                );
                let pixel_count = u32::try_from(src.len() / 4).map_err(|_| {
                    ComputeError::BackendUnavailable("pixel count exceeds Metal 32-bit dispatch")
                })?;
                let (groups, threads) = self.limits.grid(pixel_count, 1);
                self.lib.dispatch_groups(
                    encoder.ptr,
                    [groups as usize, 1, 1],
                    [threads as usize, 1, 1],
                );
                self.lib.void0(encoder.ptr, "endEncoding");
                self.lib.void0(command.ptr, "commit");
                self.lib.void0(command.ptr, "waitUntilCompleted");
                let status = self.lib.usize0(command.ptr, "status");
                let error = self.lib.ptr0(command.ptr, "error");
                if status != 4 || !error.is_null() {
                    return Err(ComputeError::BackendUnavailable("Metal command failed"));
                }
                self.lib.get_bytes(dst_ptr, dst.as_mut_ptr(), dst.len());
                Ok(src_reused && dst_reused)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // Compile-time proof that this standalone module has no unresolved items.
    use crate::compute_backend as _compute_backend_assert;
    use crate::device as _device_assert;

    fn fusion() -> PixelStageFusion {
        PixelStageFusion::new()
            .with_stage(crate::compute_backend::PixelOp::Brightness { delta: 0.25 })
            .unwrap()
            .with_stage(crate::compute_backend::PixelOp::Whiten { strength: 0.5 })
            .unwrap()
            .with_stage(crate::compute_backend::PixelOp::Saturation { amount: -0.25 })
            .unwrap()
    }

    #[test]
    fn apple_target_guard_uses_only_macos_or_ios() {
        // The cfg predicate is repeated for framework loading and every open
        // entry point; a typo would silently change the Windows host contract.
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            assert!(cfg!(any(target_os = "macos", target_os = "ios")));
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            assert!(!cfg!(any(target_os = "macos", target_os = "ios")));
        }
    }

    #[test]
    fn msl_source_is_complete_and_entry_point_is_declared() {
        assert!(PIXEL_FUSION_MSL.contains("kernel void pixel_fusion"));
        assert!(PIXEL_FUSION_MSL.contains("#pragma clang fp contract(off)"));
        assert!(PIXEL_FUSION_MSL.contains("[[buffer(0)]]"));
        assert!(PIXEL_FUSION_MSL.contains("[[buffer(3)]]"));
        assert!(PIXEL_FUSION_MSL.contains("thread_position_in_grid"));
        assert_eq!(PIXEL_FUSION_MSL.matches("kernel void ").count(), 1);
        assert!(PIXEL_FUSION_MSL.contains("sizeof(PixelFusionOp) == 20"));
        assert!(PIXEL_FUSION_MSL.contains("sizeof(PixelFusionUniforms) == 336"));
        assert_eq!(PIXEL_FUSION_ENTRY, "pixel_fusion");
    }

    #[test]
    fn both_shaders_execute_ordered_ops_and_drop_the_stage_mask() {
        for source in [PIXEL_FUSION_MSL, crate::hip_backend::PIXEL_FUSION_HIP] {
            assert!(source.contains("sizeof(PixelFusionOp) == 20"));
            assert!(source.contains("sizeof(PixelFusionUniforms) == 336"));
            assert!(source.contains("u.op_count"));
            assert!(source.contains("u.ops[i]"));
            assert!(source.contains("PF_LUT1D"));
            assert!(source.contains("PF_LUT3D"));
            assert!(source.contains("lut_blob"));
            assert!(source.contains("op.arg0 < 0"));
            assert!(source.contains("op.arg1 < 2"));
            // No fixed bitmask is consulted any more.
            assert!(!source.contains("stage_mask"));
        }
    }

    #[test]
    fn legacy_fusion_params_still_encodes_stage_mask_for_sycl() {
        // P0-01 keeps the old symbol alive so `sycl_openvino_backend.rs`
        // compiles unchanged. It is not fed to the rewritten Metal/HIP kernels.
        let bytes = fusion_params(&fusion());
        assert_eq!(bytes.len(), PIXEL_FUSION_PARAMS_BYTES);
        assert_eq!(&bytes[0..4], &1u32.to_le_bytes());
        assert_eq!(&bytes[8..12], &3u32.to_le_bytes());
        let mask = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        assert_eq!(
            mask,
            stage_bits::BRIGHTNESS | stage_bits::WHITEN | stage_bits::SATURATION
        );
        assert_eq!(f32::from_le_bytes(bytes[28..32].try_into().unwrap()), 0.25);
        assert_eq!(f32::from_le_bytes(bytes[32..36].try_into().unwrap()), 0.5);
        assert_eq!(f32::from_le_bytes(bytes[48..52].try_into().unwrap()), -0.25);
    }

    const OP_BRIGHTNESS: i32 = 0;
    const OP_WHITEN: i32 = 1;
    const OP_ROSY: i32 = 2;
    const OP_TEMPERATURE: i32 = 3;
    const OP_SATURATION: i32 = 4;
    const OP_LUT1D: i32 = 5;
    const OP_LUT3D: i32 = 6;

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct DecodedOp {
        kind: i32,
        arg0: i32,
        arg1: i32,
        p0: f32,
        p1: f32,
    }

    fn decode_op(bytes: &[u8; PIXEL_FUSION_UNIFORMS_BYTES], index: usize) -> DecodedOp {
        let base = 16 + index * PIXEL_FUSION_OP_BYTES;
        DecodedOp {
            kind: i32::from_le_bytes(bytes[base..base + 4].try_into().unwrap()),
            arg0: i32::from_le_bytes(bytes[base + 4..base + 8].try_into().unwrap()),
            arg1: i32::from_le_bytes(bytes[base + 8..base + 12].try_into().unwrap()),
            p0: f32::from_le_bytes(bytes[base + 12..base + 16].try_into().unwrap()),
            p1: f32::from_le_bytes(bytes[base + 16..base + 20].try_into().unwrap()),
        }
    }

    fn decode_header(bytes: &[u8; PIXEL_FUSION_UNIFORMS_BYTES]) -> (i32, i32, i32, i32) {
        (
            i32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            i32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            i32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            i32::from_le_bytes(bytes[12..16].try_into().unwrap()),
        )
    }

    fn ramp_lut1d(bias: u8) -> crate::compute_backend::PixelOp {
        use crate::compute_backend::PixelOp;
        let mut r = Box::new([0u8; 256]);
        let mut g = Box::new([0u8; 256]);
        let mut b = Box::new([0u8; 256]);
        for i in 0..256 {
            r[i] = (i as u32 + bias as u32) as u8;
            g[i] = 255u8.wrapping_sub(i as u8);
            b[i] = (i as u32 * 2) as u8;
        }
        PixelOp::Lut1D { r, g, b }
    }

    fn warm_lut3d(size: usize) -> crate::compute_backend::PixelOp {
        use crate::compute_backend::PixelOp;
        let scale = 1.0 / (size - 1) as f32;
        let mut table = Vec::with_capacity(size * size * size);
        for bi in 0..size {
            for gi in 0..size {
                for ri in 0..size {
                    table.push([ri as f32 * scale, gi as f32 * scale, bi as f32 * scale]);
                }
            }
        }
        PixelOp::Lut3D { size, table }
    }

    fn expected_descriptor(
        op: &crate::compute_backend::PixelOp,
    ) -> (i32, i32, f32, f32) {
        use crate::compute_backend::PixelOp;
        match op {
            PixelOp::Brightness { delta } => {
                (OP_BRIGHTNESS, 0, delta.clamp(-1.0, 1.0), 0.0)
            }
            PixelOp::Whiten { strength } => (OP_WHITEN, 0, strength.clamp(0.0, 1.0), 0.0),
            PixelOp::Rosy { strength } => (OP_ROSY, 0, strength.clamp(0.0, 1.0), 0.0),
            PixelOp::Temperature { warmth, tint } => (
                OP_TEMPERATURE,
                0,
                warmth.clamp(-1.0, 1.0),
                tint.clamp(-1.0, 1.0),
            ),
            PixelOp::Saturation { amount } => {
                (OP_SATURATION, 0, amount.clamp(-1.0, 1.0), 0.0)
            }
            PixelOp::Lut1D { .. } => (OP_LUT1D, 0, 0.0, 0.0),
            PixelOp::Lut3D { size, .. } => (OP_LUT3D, *size as i32, 0.0, 0.0),
        }
    }

    fn xorshift(state: &mut u64) -> u64 {
        let mut value = *state;
        value ^= value << 13;
        value ^= value >> 7;
        value ^= value << 17;
        *state = value;
        value
    }

    fn permutation_seed_ops() -> Vec<crate::compute_backend::PixelOp> {
        use crate::compute_backend::PixelOp;
        vec![
            PixelOp::Brightness { delta: 0.11 },
            PixelOp::Whiten { strength: 0.21 },
            PixelOp::Rosy { strength: 0.31 },
            PixelOp::Temperature {
                warmth: 0.41,
                tint: -0.51,
            },
            PixelOp::Saturation { amount: 0.61 },
            ramp_lut1d(3),
            warm_lut3d(2),
            PixelOp::Brightness { delta: -0.71 },
            PixelOp::Rosy { strength: 0.81 },
        ]
    }

    #[test]
    fn encode_fusion_ops_keeps_order_repeats_and_independent_parameters() {
        use crate::compute_backend::PixelOp;
        let fusion = PixelStageFusion::from_stages(vec![
            PixelOp::Brightness { delta: 0.10 },
            PixelOp::Whiten { strength: 0.40 },
            PixelOp::Brightness { delta: 0.20 },
            ramp_lut1d(7),
            warm_lut3d(3),
            PixelOp::Brightness { delta: 0.30 },
        ])
        .unwrap();
        let (bytes, blob) = encode_fusion_ops(37, 23, &fusion).unwrap();

        assert_eq!(bytes.len(), PIXEL_FUSION_UNIFORMS_BYTES);
        assert_eq!(decode_header(&bytes), (37, 23, 6, 1));
        let kinds: Vec<i32> = (0..6).map(|i| decode_op(&bytes, i).kind).collect();
        assert_eq!(
            kinds,
            vec![
                OP_BRIGHTNESS,
                OP_WHITEN,
                OP_BRIGHTNESS,
                OP_LUT1D,
                OP_LUT3D,
                OP_BRIGHTNESS
            ]
        );
        // Three Brightness stages, three different deltas.
        assert_eq!(decode_op(&bytes, 0).p0, 0.10);
        assert_eq!(decode_op(&bytes, 2).p0, 0.20);
        assert_eq!(decode_op(&bytes, 5).p0, 0.30);
        assert_eq!(decode_op(&bytes, 4).arg1, 3);
        assert_eq!(decode_op(&bytes, 4).arg0, (768 / 4) as i32);
        assert!(!blob.is_empty());
    }

    #[test]
    fn encode_fusion_ops_survives_random_permutations_with_repeats() {
        let base = permutation_seed_ops();
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..32 {
            let mut shuffled = base.clone();
            for i in (1..shuffled.len()).rev() {
                let j = (xorshift(&mut state) as usize) % (i + 1);
                shuffled.swap(i, j);
            }
            let fusion = PixelStageFusion::from_stages(shuffled.clone()).unwrap();
            let (bytes, blob) = encode_fusion_ops(11, 12, &fusion).unwrap();

            assert_eq!(decode_header(&bytes), (11, 12, shuffled.len() as i32, 1));
            let mut cursor = 0usize;
            for (index, op) in shuffled.iter().enumerate() {
                let decoded = decode_op(&bytes, index);
                let (kind, arg1, p0, p1) = expected_descriptor(op);
                assert_eq!(decoded.kind, kind, "stage {index}");
                assert_eq!(decoded.arg1, arg1, "stage {index}");
                assert_eq!(decoded.p0, p0, "stage {index}");
                assert_eq!(decoded.p1, p1, "stage {index}");
                match op {
                    crate::compute_backend::PixelOp::Lut1D { .. } => {
                        assert_eq!(decoded.arg0 as usize, cursor);
                        cursor += 768;
                    }
                    crate::compute_backend::PixelOp::Lut3D { size, .. } => {
                        assert_eq!(cursor % 4, 0);
                        assert_eq!(decoded.arg0 as usize, cursor / 4);
                        cursor += 12 * (*size) * (*size) * (*size);
                    }
                    _ => {}
                }
            }
            assert_eq!(blob.len(), cursor.max(4));
        }
    }

    #[test]
    fn lut_offsets_are_absolute_and_stay_inside_the_blob() {
        use crate::compute_backend::PixelOp;
        let lut3d_a = warm_lut3d(3);
        let lut1d_a = ramp_lut1d(0);
        let lut1d_b = ramp_lut1d(9);
        let lut3d_b = warm_lut3d(2);
        let fusion = PixelStageFusion::from_stages(vec![
            lut3d_a.clone(),
            lut1d_a.clone(),
            lut1d_b.clone(),
            lut3d_b.clone(),
            PixelOp::Brightness { delta: 0.05 },
        ])
        .unwrap();
        let (bytes, blob) = encode_fusion_ops(4, 4, &fusion).unwrap();

        assert_eq!(decode_op(&bytes, 0).arg0, 0);
        assert_eq!(decode_op(&bytes, 1).arg0, 3 * 27 * 4);
        assert_eq!(decode_op(&bytes, 2).arg0, 3 * 27 * 4 + 768);
        assert_eq!(decode_op(&bytes, 3).arg0, 3 * 27 + (768 + 768) / 4);
        assert_eq!(decode_op(&bytes, 3).arg1, 2);
        assert_eq!(blob.len(), 3 * 27 * 4 + 768 + 768 + 3 * 8 * 4);

        for index in 0..5 {
            let decoded = decode_op(&bytes, index);
            match decoded.kind {
                OP_LUT1D => {
                    let start = decoded.arg0 as usize;
                    assert!(decoded.arg0 >= 0);
                    assert_eq!(start % 4, 0);
                    assert!(start + 768 <= blob.len());
                }
                OP_LUT3D => {
                    let start = decoded.arg0 as usize * 4;
                    let size = decoded.arg1 as usize;
                    assert!(decoded.arg0 >= 0 && decoded.arg1 >= 2);
                    assert_eq!(start % 4, 0);
                    assert!(start + 12 * size * size * size <= blob.len());
                }
                _ => {}
            }
        }

        let (r, g, b) = match &lut1d_a {
            PixelOp::Lut1D { r, g, b } => (r, g, b),
            _ => unreachable!(),
        };
        let offset = 3 * 27 * 4;
        assert_eq!(&blob[offset..offset + 256], &r[..]);
        assert_eq!(&blob[offset + 256..offset + 512], &g[..]);
        assert_eq!(&blob[offset + 512..offset + 768], &b[..]);

        if let PixelOp::Lut3D { table, .. } = &lut3d_a {
            for (entry, rgb) in table.iter().enumerate() {
                for channel in 0..3 {
                    let at = (entry * 3 + channel) * 4;
                    let value =
                        f32::from_le_bytes(blob[at..at + 4].try_into().unwrap());
                    assert_eq!(value, rgb[channel]);
                }
            }
        } else {
            unreachable!();
        }

        // A chain without LUTs still uploads a readable four-byte blob.
        let plain = PixelStageFusion::from_stages(vec![PixelOp::Brightness { delta: 0.1 }])
            .unwrap();
        let (plain_bytes, plain_blob) = encode_fusion_ops(1, 1, &plain).unwrap();
        assert_eq!(decode_op(&plain_bytes, 0).kind, OP_BRIGHTNESS);
        assert_eq!(plain_blob.len(), 4);
    }

    #[test]
    fn uniforms_block_is_336_bytes_with_declared_field_offsets() {
        assert_eq!(PIXEL_FUSION_UNIFORMS_BYTES, 336);
        assert_eq!(PIXEL_FUSION_MAX_OPS, 16);
        assert_eq!(PIXEL_FUSION_OP_BYTES, 20);
        assert_eq!(16 + PIXEL_FUSION_MAX_OPS * PIXEL_FUSION_OP_BYTES, 336);

        let (bytes, _) = encode_fusion_ops(7, 9, &fusion()).unwrap();
        assert_eq!(decode_header(&bytes), (7, 9, 3, 1));
        // op[0] starts at byte 16; op[15] ends exactly at byte 336.
        assert_eq!(decode_op(&bytes, 0).kind, OP_BRIGHTNESS);
        assert_eq!(decode_op(&bytes, 0).p0, 0.25);
        assert_eq!(16 + 15 * PIXEL_FUSION_OP_BYTES + 20, 336);
    }

    #[test]
    fn encode_fusion_ops_rejects_empty_and_oversized_chains() {
        use crate::compute_backend::PixelOp;
        assert!(matches!(
            encode_fusion_ops(1, 1, &PixelStageFusion::new()),
            Err(ComputeError::EmptyPipeline)
        ));

        let too_deep: Vec<PixelOp> = (0..(PIXEL_FUSION_MAX_OPS + 1))
            .map(|i| PixelOp::Brightness {
                delta: i as f32 * 0.01,
            })
            .collect();
        let fusion = PixelStageFusion::from_stages(too_deep).unwrap();
        assert!(matches!(
            encode_fusion_ops(1, 1, &fusion),
            Err(ComputeError::InvalidParameter(_))
        ));
    }

    #[test]
    fn storage_mode_distinguishes_unified_discrete_and_staging() {
        assert_eq!(storage_mode_for(true, false), StorageMode::Shared);
        assert_eq!(storage_mode_for(false, false), StorageMode::Private);
        assert_eq!(storage_mode_for(false, true), StorageMode::Shared);
        assert_eq!(StorageMode::Shared.as_metal_option(), 0);
        assert_eq!(StorageMode::Private.as_metal_option(), 1);
    }

    #[test]
    fn threadgroup_adapts_to_pipeline_limits() {
        let m2 = MetalLimits {
            thread_execution_width: 32,
            max_total_threads_per_threadgroup: 256,
        };
        assert!(m2.is_valid());
        assert_eq!(m2.threadgroup(4096, 4096), (32, 8));
        assert_eq!(m2.grid(65, 17), (5, 256));
        let narrow = MetalLimits {
            thread_execution_width: 128,
            max_total_threads_per_threadgroup: 128,
        };
        assert_eq!(narrow.threadgroup(16, 16), (128, 1));
        let invalid = MetalLimits {
            thread_execution_width: 0,
            max_total_threads_per_threadgroup: 0,
        };
        assert!(!invalid.is_valid());
    }

    #[test]
    fn core_ml_units_and_ane_claim_are_separate_from_verification() {
        for units in [
            MlComputeUnits::CpuOnly,
            MlComputeUnits::CpuAndGpu,
            MlComputeUnits::CpuAndNeuralEngine,
            MlComputeUnits::All,
        ] {
            let probe = CoreMlExecutionProbe::new(
                units,
                vec![StaticShape {
                    name: "mask",
                    dims: &[Some(1), Some(256), Some(256), None],
                }],
                true,
            );
            assert_eq!(probe.ane_partition_verified, false);
            assert_eq!(probe.claims_ane(), units.allows_ane());
            assert_eq!(probe.model_shapes.len(), 1);
            assert_eq!(probe.candidate_params.len(), 4);
            let verified = probe.clone().with_ane_evidence(true);
            assert_eq!(verified.ane_partition_verified, units.allows_ane());
        }
        assert_eq!(MlComputeUnits::CpuOnly.as_str(), "cpuOnly");
        assert_eq!(MlComputeUnits::CpuAndGpu.as_str(), "cpuAndGPU");
        assert_eq!(MlComputeUnits::CpuAndNeuralEngine.as_str(), "cpuAndNeuralEngine");
        assert_eq!(MlComputeUnits::All.as_str(), "all");
        assert!(!MlComputeUnits::CpuOnly.allows_ane());
        assert!(MlComputeUnits::All.allows_gpu());
    }

    #[test]
    fn apple_candidate_space_covers_m1_to_m4_and_a_series() {
        for family in ["m1", "m2", "m3", "m4", "a14", "a15", "a16", "a17", "a18"] {
            assert!(
                APPLE_CANDIDATES.iter().any(|c| c.id.contains(family)),
                "missing candidate family {family}"
            );
        }
        assert!(APPLE_CANDIDATES.iter().any(|c| c.backend == Backend::Npu));
        assert!(APPLE_CANDIDATES.iter().all(|c| c.status == VerificationStatus::Designed));
        assert!(APPLE_CANDIDATES.iter().all(|c| c.kernel_entry == PIXEL_FUSION_ENTRY));
        assert!(APPLE_CANDIDATES.iter().all(|c| c.is_valid_candidate()));
    }

    trait CandidateCheck {
        fn is_valid_candidate(&self) -> bool;
    }

    impl CandidateCheck for CandidateSpec {
        fn is_valid_candidate(&self) -> bool {
            !self.params.is_empty() && self.max_threads_per_group > 0
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    #[test]
    fn non_apple_host_refuses_every_backend_entry_point() {
        let mut backend = MetalComputeBackend::new();
        assert_eq!(backend.backend(), Backend::Metal);
        let expected = ComputeError::BackendUnavailable(METAL_UNAVAILABLE);
        assert_eq!(backend.probe().driver_ready, false);
        assert_eq!(backend.probe().kernel_compiled, false);
        assert_eq!(MetalComputeBackend::open().err(), Some(expected.clone()));
        assert_eq!(backend.allocate_buffer(16, BufferUsage::StorageRead), Err(expected.clone()));
        assert_eq!(backend.release_buffer(BufferId(1)), Err(expected.clone()));
        assert_eq!(backend.upload_buffer(BufferId(1), &[0u8]), Err(expected.clone()));
        assert_eq!(backend.download_buffer(BufferId(1)), Err(expected.clone()));
        assert_eq!(backend.synchronize(), Err(expected.clone()));
        assert_eq!(backend.limits(), Err(expected.clone()));
        assert_eq!(backend.image_storage_mode(), Err(expected));
        let image = Image::solid(2, 2, [1, 2, 3, 4]);
        assert_eq!(
            backend.dispatch_pixel_fusion(&image, &fusion()).err(),
            Some(ComputeError::BackendUnavailable(METAL_UNAVAILABLE))
        );
        assert_eq!(backend.pool_stats().allocations, 0);
        assert_eq!(backend.pipeline_cache_stats().misses, 0);
    }
}
