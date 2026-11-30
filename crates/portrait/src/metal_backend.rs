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
//! `maxTotalThreadsPerThreadgroup` to choose a threadgroup. The device's
//! `hasUnifiedMemory` flag and whether an allocation is staged through the CPU
//! decide `MTLStorageModeShared` vs `MTLStorageModePrivate` in
//! [`storage_mode_for`]; every surface this adapter actually allocates is
//! uploaded and/or read back, so all of them are `MTLStorageModeShared`.
//!
//! Status note: the kernel and the candidate space are `DESIGNED`. Runtime
//! device parity and performance are not claimed by this source-level adapter.
//!
//! # Resident execution (F04/F06)
//!
//! On Apple targets every managed buffer and texture owns a resident
//! `MTLBuffer`. [`MetalComputeBackend::dispatch_pixel_fusion_buffer`] and
//! [`MetalComputeBackend::dispatch_pixel_fusion_texture`] therefore bind those
//! resident surfaces directly: the only host traffic per step is the 336-byte
//! uniform block and the LUT blob, so a multi-step chain never round-trips the
//! image through the CPU between steps. The surfaces are `StorageModeShared`,
//! which is copy-free in both directions on Apple Silicon unified memory.
//!
//! Textures are stored as row-major RGBA8 surfaces in a buffer rather than as
//! `MTLTexture` objects because the fused pixel law reads and writes plain
//! `device` pointers; `Rgba16Unorm`/`Rgba32Float` are refused rather than
//! silently quantised.
//!
//! [`APPLE_LAUNCH_CANDIDATES`] lists the `(threadgroup, tile)` shapes the Metal
//! API accepts per device family. They are admissible parameters, not measured
//! results: only an on-device AutoTune run may mark one `PERF_OK`.

use std::collections::HashMap;

use crate::autotune::{CandidateSpec, ParamBound, VerificationStatus};
use crate::compute_backend::{
    BufferId, BufferPoolStats, BufferUsage, ChainDispatchReceipt, ChainDispatchStep,
    ComputeBackend, ComputeError, DeviceGeneration, DeviceResourceOwner, DeviceTextureHandle,
    ExecutionReceipt, PipelineCacheStats, PipelineHandle, PipelineKey, PixelStageFusion,
    TextureFormat,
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
    /// `MTLStorageModePrivate` (GPU-only allocation; no `contents` pointer).
    Private,
}

/// `MTLResourceStorageModeShift`: a storage mode lives in bits 4..5 of
/// `MTLResourceOptions`.
pub const MTL_RESOURCE_STORAGE_MODE_SHIFT: usize = 4;

impl StorageMode {
    /// `MTLStorageMode` value: Shared = 0, Managed = 1, Private = 2.
    pub const fn storage_mode_value(self) -> usize {
        match self {
            Self::Shared => 0,
            Self::Private => 2,
        }
    }

    /// `MTLResourceOptions` value for a fresh allocation.
    ///
    /// The mode is shifted into bits 4..5, so Private is `2 << 4 == 32`.
    /// Returning the bare mode (2) or a bit offset of 1 would silently select
    /// `Managed`/`WriteCombined`, and a Private buffer has no `contents` pointer
    /// to read back.
    pub const fn as_metal_option(self) -> usize {
        self.storage_mode_value() << MTL_RESOURCE_STORAGE_MODE_SHIFT
    }

    /// Whether the CPU can map this allocation's bytes.
    pub const fn is_cpu_visible(self) -> bool {
        matches!(self, Self::Shared)
    }
}

/// Choose the allocation mode for an image buffer.
///
/// `unified_memory` is the device's `hasUnifiedMemory` flag; `staging` is true
/// when the allocation has to be mapped by the CPU during its life (the initial
/// upload or a later readback through `contents`).
///
/// * Unified memory: CPU and GPU address the same bytes, so `Shared` is
///   copy-free and is always selected.
/// * Staging: the CPU must read or write these bytes, and
///   `MTLStorageModePrivate` has no `contents` pointer, so `Shared` is the only
///   mode that can serve the allocation.
/// * Discrete memory with no CPU traffic: `Private` keeps the surface in VRAM
///   and out of system memory. This is the only case where `Private` is legal.
///
/// Every surface this adapter allocates is uploaded and/or read back, so every
/// real allocation passes `staging = true` and is `Shared`; `Private` is the
/// modelled GPU-only intermediate case and is not selected by any current call
/// site. Reporting the mode from the same function the allocator uses keeps the
/// capability report and the executed allocation in agreement.
pub const fn storage_mode_for(unified_memory: bool, staging: bool) -> StorageMode {
    if unified_memory || staging {
        StorageMode::Shared
    } else {
        StorageMode::Private
    }
}

/// Classification of an `MTLCommandBuffer` status plus `NSError.code`.
///
/// The numeric status is `MTLCommandBufferStatus` (4 = Completed, 5 = Error).
/// The code is the raw `NSError.code` carrying an `MTLCommandBufferError`:
/// `PageFault = 3`, `AccessRevoked = 4`, `NotPermitted = 7`, `OutOfMemory = 8`,
/// `InvalidResource = 9`, `Memoryless = 10`, `DeviceRemoved = 11`,
/// `StackOverflow = 12` (mirrored from `objc2-metal 0.3.2`). Keeping the
/// mapping pure makes device-exception handling testable without a GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalCommandFailure {
    /// The device disappeared or access was revoked; handles are invalid.
    DeviceLost,
    /// The device ran out of memory.
    OutOfMemory,
    /// A bound resource was invalid.
    InvalidResource,
    /// Any other command-buffer failure.
    Other,
}

// Raw `MTLCommandBufferError` values, mirrored as integers from
// `objc2-metal 0.3.2` (`src/generated/MTLCommandBuffer.rs`). This module also
// compiles on hosts where `objc2-metal` is not a dependency, so the values are
// declared here instead of being imported from the crate.
const MTL_ERROR_PAGE_FAULT: i64 = 3;
const MTL_ERROR_ACCESS_REVOKED: i64 = 4;
const MTL_ERROR_OUT_OF_MEMORY: i64 = 8;
const MTL_ERROR_INVALID_RESOURCE: i64 = 9;
const MTL_ERROR_DEVICE_REMOVED: i64 = 11;

/// `Some(failure)` when the status/error pair represents a failed command, or
/// `None` when it completed successfully.
pub const fn classify_metal_command_failure(
    status: usize,
    error_code: Option<i64>,
) -> Option<MetalCommandFailure> {
    if status == 4 && error_code.is_none() {
        return None;
    }
    Some(match error_code {
        // AccessRevoked/Blacklisted (4) and DeviceRemoved (11): the device
        // handles are dead, so the caller must rebuild before retrying.
        Some(MTL_ERROR_ACCESS_REVOKED) | Some(MTL_ERROR_DEVICE_REMOVED) => {
            MetalCommandFailure::DeviceLost
        }
        Some(MTL_ERROR_OUT_OF_MEMORY) => MetalCommandFailure::OutOfMemory,
        // A GPU page fault (3) is an access to unmapped device memory and an
        // invalid resource (9) is a bad binding; both mean the command touched
        // memory it should not have.
        Some(MTL_ERROR_PAGE_FAULT) | Some(MTL_ERROR_INVALID_RESOURCE) => {
            MetalCommandFailure::InvalidResource
        }
        // Internal (1), Timeout (2), NotPermitted (7), Memoryless (10) and
        // StackOverflow (12) are neither device loss nor OOM.
        _ => MetalCommandFailure::Other,
    })
}

#[allow(dead_code, reason = "only the Apple command path classifies NSError codes")]
fn command_failure_error(failure: MetalCommandFailure, detail: String) -> ComputeError {
    match failure {
        MetalCommandFailure::DeviceLost => ComputeError::DeviceLost(detail),
        MetalCommandFailure::OutOfMemory => ComputeError::BudgetExceeded(detail),
        MetalCommandFailure::InvalidResource | MetalCommandFailure::Other => {
            ComputeError::BackendUnavailable("Metal command failed")
        }
    }
}

/// Aligns a byte offset for `setBuffer:offset:atIndex:` (Metal requires buffer
/// offsets to be suitably aligned; 256 is the safe common denominator).
#[allow(dead_code, reason = "used by the Apple chain encoder only")]
const UNIFORM_ARENA_ALIGN: usize = 256;

#[allow(dead_code, reason = "used by the Apple chain encoder only")]
const fn align_up(value: usize, align: usize) -> usize {
    if align == 0 {
        return value;
    }
    match value % align {
        0 => value,
        rem => value.saturating_add(align - rem),
    }
}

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

    /// Whether these limits can describe a real pipeline.
    ///
    /// `const` so [`LaunchCandidate::is_legal_for`] can be evaluated in a
    /// constant context.
    pub const fn is_valid(self) -> bool {
        self.thread_execution_width > 0
            && self.max_total_threads_per_threadgroup >= self.thread_execution_width
            && self.thread_execution_width <= METAL_MAX_THREADS_PER_THREADGROUP
            && self.max_total_threads_per_threadgroup <= METAL_MAX_THREADS_PER_THREADGROUP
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

/// One legal `(threadgroup, tile)` launch candidate for a kernel.
///
/// These are *admissible* parameter tuples, not measurements. A candidate says
/// "the Metal API and this GPU family accept this shape"; it does not say the
/// shape is fast. Only an on-device AutoTune run may promote one to
/// [`VerificationStatus::PerfOk`].
///
/// Legal bounds come from the Metal API, not from a device guess:
/// `threadgroup_width` must be a positive multiple of the pipeline's
/// `threadExecutionWidth`, the threadgroup product must not exceed
/// `maxTotalThreadsPerThreadgroup` (1024 on every current Apple GPU), and
/// `tile_pixels` must fit the threadgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LaunchCandidate {
    pub device_family: &'static str,
    /// Threads along x inside one threadgroup.
    pub threadgroup_width: u32,
    /// Threads along y inside one threadgroup.
    pub threadgroup_height: u32,
    /// Pixels covered by one threadgroup tile (width * height).
    pub tile_pixels: u32,
    pub status: VerificationStatus,
}

impl LaunchCandidate {
    pub const fn threads(self) -> u32 {
        self.threadgroup_width * self.threadgroup_height
    }

    /// Structural admissibility: non-zero dimensions, a threadgroup product
    /// inside the Metal limit, and a tile that matches the threadgroup.
    pub const fn is_admissible(self) -> bool {
        self.threadgroup_width > 0
            && self.threadgroup_height > 0
            && self.threads() <= METAL_MAX_THREADS_PER_THREADGROUP
            && self.tile_pixels == self.threads()
    }

    /// Whether this candidate is legal for a pipeline that reports `limits`.
    ///
    /// `threadExecutionWidth` is the SIMD width, so a threadgroup that is not a
    /// multiple of it wastes lanes; `maxTotalThreadsPerThreadgroup` is the hard
    /// ceiling. Both are read from the real pipeline state at runtime.
    pub const fn is_legal_for(self, limits: MetalLimits) -> bool {
        self.is_admissible()
            && limits.is_valid()
            && self.threads() <= limits.max_total_threads_per_threadgroup
            && self.threadgroup_width % limits.thread_execution_width == 0
    }
}

/// `maxTotalThreadsPerThreadgroup` upper bound documented by Metal for every
/// Apple GPU family the app supports (A11 and later, M1 and later).
pub const METAL_MAX_THREADS_PER_THREADGROUP: u32 = 1024;

/// Smallest `threadExecutionWidth` reported by current Apple GPUs (32). Used
/// only to describe candidate widths, never to override a live pipeline.
pub const APPLE_SIMD_WIDTH: u32 = 32;

/// Threadgroup-memory ceiling documented by Metal for the Apple GPU families
/// this adapter targets (A11 and later, M1 and later): 32 KiB. Used only to
/// fill the `Autotune` budget field, never to size a real allocation.
pub const APPLE_THREADGROUP_MEMORY_BYTES: u32 = 32 * 1024;

/// Legal `(threadgroup, tile)` candidates per Apple device family.
///
/// Every row is `DESIGNED`: it encodes what the API accepts for that family's
/// SIMD width and thread budget. No timing, parity or "best" claim is made for
/// any row, and a family not listed here has no candidate rather than an
/// invented one.
pub static APPLE_LAUNCH_CANDIDATES: &[LaunchCandidate] = &[
    // M1..M4 base: 32-wide SIMD, 1024-thread budget. 32x8 = 256 is the shape the
    // host derives from a 32-wide pipeline; 32x32 = 1024 is the largest legal
    // 2-D group on the same budget.
    LaunchCandidate { device_family: "m1", threadgroup_width: 32, threadgroup_height: 8, tile_pixels: 256, status: VerificationStatus::Designed },
    LaunchCandidate { device_family: "m1", threadgroup_width: 32, threadgroup_height: 32, tile_pixels: 1024, status: VerificationStatus::Designed },
    LaunchCandidate { device_family: "m2", threadgroup_width: 32, threadgroup_height: 8, tile_pixels: 256, status: VerificationStatus::Designed },
    LaunchCandidate { device_family: "m2", threadgroup_width: 32, threadgroup_height: 32, tile_pixels: 1024, status: VerificationStatus::Designed },
    LaunchCandidate { device_family: "m3", threadgroup_width: 32, threadgroup_height: 8, tile_pixels: 256, status: VerificationStatus::Designed },
    LaunchCandidate { device_family: "m3", threadgroup_width: 32, threadgroup_height: 32, tile_pixels: 1024, status: VerificationStatus::Designed },
    LaunchCandidate { device_family: "m4", threadgroup_width: 32, threadgroup_height: 8, tile_pixels: 256, status: VerificationStatus::Designed },
    LaunchCandidate { device_family: "m4", threadgroup_width: 32, threadgroup_height: 32, tile_pixels: 1024, status: VerificationStatus::Designed },
    // Pro/Max/Ultra share the same API limits as the base family; the extra
    // GPU cores change throughput, not legal group shapes. Listed separately so
    // a device-name match never has to borrow another family's row.
    LaunchCandidate { device_family: "m1_pro", threadgroup_width: 32, threadgroup_height: 16, tile_pixels: 512, status: VerificationStatus::Designed },
    LaunchCandidate { device_family: "m1_max", threadgroup_width: 32, threadgroup_height: 32, tile_pixels: 1024, status: VerificationStatus::Designed },
    LaunchCandidate { device_family: "m1_ultra", threadgroup_width: 32, threadgroup_height: 32, tile_pixels: 1024, status: VerificationStatus::Designed },
    LaunchCandidate { device_family: "m2_pro", threadgroup_width: 32, threadgroup_height: 16, tile_pixels: 512, status: VerificationStatus::Designed },
    LaunchCandidate { device_family: "m2_max", threadgroup_width: 32, threadgroup_height: 32, tile_pixels: 1024, status: VerificationStatus::Designed },
    LaunchCandidate { device_family: "m2_ultra", threadgroup_width: 32, threadgroup_height: 32, tile_pixels: 1024, status: VerificationStatus::Designed },
    LaunchCandidate { device_family: "m3_pro", threadgroup_width: 32, threadgroup_height: 16, tile_pixels: 512, status: VerificationStatus::Designed },
    LaunchCandidate { device_family: "m3_max", threadgroup_width: 32, threadgroup_height: 32, tile_pixels: 1024, status: VerificationStatus::Designed },
    LaunchCandidate { device_family: "m3_ultra", threadgroup_width: 32, threadgroup_height: 32, tile_pixels: 1024, status: VerificationStatus::Designed },
    LaunchCandidate { device_family: "m4_pro", threadgroup_width: 32, threadgroup_height: 16, tile_pixels: 512, status: VerificationStatus::Designed },
    LaunchCandidate { device_family: "m4_max", threadgroup_width: 32, threadgroup_height: 32, tile_pixels: 1024, status: VerificationStatus::Designed },
    // A14..A18: same 32-wide SIMD and 1024-thread budget as M1 base.
    LaunchCandidate { device_family: "a14", threadgroup_width: 32, threadgroup_height: 8, tile_pixels: 256, status: VerificationStatus::Designed },
    LaunchCandidate { device_family: "a15", threadgroup_width: 32, threadgroup_height: 8, tile_pixels: 256, status: VerificationStatus::Designed },
    LaunchCandidate { device_family: "a16", threadgroup_width: 32, threadgroup_height: 8, tile_pixels: 256, status: VerificationStatus::Designed },
    LaunchCandidate { device_family: "a17", threadgroup_width: 32, threadgroup_height: 8, tile_pixels: 256, status: VerificationStatus::Designed },
    LaunchCandidate { device_family: "a17_pro", threadgroup_width: 32, threadgroup_height: 16, tile_pixels: 512, status: VerificationStatus::Designed },
    LaunchCandidate { device_family: "a18", threadgroup_width: 32, threadgroup_height: 8, tile_pixels: 256, status: VerificationStatus::Designed },
    LaunchCandidate { device_family: "a18_pro", threadgroup_width: 32, threadgroup_height: 16, tile_pixels: 512, status: VerificationStatus::Designed },
];

/// Candidates declared for one device family, in declaration order.
pub fn launch_candidates_for(family: &str) -> Vec<LaunchCandidate> {
    APPLE_LAUNCH_CANDIDATES
        .iter()
        .copied()
        .filter(|candidate| candidate.device_family == family)
        .collect()
}

/// Bounded candidate space covering Apple M1..M4 families and A-series SoCs.
/// Every entry is `DESIGNED`; no device timing or parity evidence is asserted.
///
/// `max_shared_mem_bytes` is **not** a per-family measurement.
/// `pixel_fusion.metal` declares no `threadgroup` variables, so its real
/// static threadgroup-memory requirement is zero. The Metal rows all declare
/// [`APPLE_THREADGROUP_MEMORY_BYTES`] (the Metal-documented 32 KiB ceiling for
/// A11+/M1+) solely because `Autotune`'s `ResourceBudget::validate` rejects a
/// zero budget; no row claims a family-specific amount. The Core ML / ANE rows
/// declare 0 because that path allocates no threadgroup memory at all.
pub static APPLE_CANDIDATES: &[CandidateSpec] = &[
    apple_candidate!("metal.m1.pixel_fusion", Backend::Metal, MOBILE_PARAMS, APPLE_THREADGROUP_MEMORY_BYTES, 256),
    apple_candidate!("metal.m1pro.pixel_fusion", Backend::Metal, DESKTOP_PARAMS, APPLE_THREADGROUP_MEMORY_BYTES, 512),
    apple_candidate!("metal.m1max.pixel_fusion", Backend::Metal, DESKTOP_PARAMS, APPLE_THREADGROUP_MEMORY_BYTES, 1024),
    apple_candidate!("metal.m1ultra.pixel_fusion", Backend::Metal, DESKTOP_PARAMS, APPLE_THREADGROUP_MEMORY_BYTES, 1024),
    apple_candidate!("metal.m2.pixel_fusion", Backend::Metal, MOBILE_PARAMS, APPLE_THREADGROUP_MEMORY_BYTES, 256),
    apple_candidate!("metal.m2pro.pixel_fusion", Backend::Metal, DESKTOP_PARAMS, APPLE_THREADGROUP_MEMORY_BYTES, 512),
    apple_candidate!("metal.m2max.pixel_fusion", Backend::Metal, DESKTOP_PARAMS, APPLE_THREADGROUP_MEMORY_BYTES, 1024),
    apple_candidate!("metal.m2ultra.pixel_fusion", Backend::Metal, DESKTOP_PARAMS, APPLE_THREADGROUP_MEMORY_BYTES, 1024),
    apple_candidate!("metal.m3.pixel_fusion", Backend::Metal, MOBILE_PARAMS, APPLE_THREADGROUP_MEMORY_BYTES, 256),
    apple_candidate!("metal.m3pro.pixel_fusion", Backend::Metal, DESKTOP_PARAMS, APPLE_THREADGROUP_MEMORY_BYTES, 512),
    apple_candidate!("metal.m3max.pixel_fusion", Backend::Metal, DESKTOP_PARAMS, APPLE_THREADGROUP_MEMORY_BYTES, 1024),
    apple_candidate!("metal.m3ultra.pixel_fusion", Backend::Metal, DESKTOP_PARAMS, APPLE_THREADGROUP_MEMORY_BYTES, 1024),
    apple_candidate!("metal.m4.pixel_fusion", Backend::Metal, MOBILE_PARAMS, APPLE_THREADGROUP_MEMORY_BYTES, 256),
    apple_candidate!("metal.m4pro.pixel_fusion", Backend::Metal, DESKTOP_PARAMS, APPLE_THREADGROUP_MEMORY_BYTES, 512),
    apple_candidate!("metal.m4max.pixel_fusion", Backend::Metal, DESKTOP_PARAMS, APPLE_THREADGROUP_MEMORY_BYTES, 1024),
    apple_candidate!("metal.a14.pixel_fusion", Backend::Metal, MOBILE_PARAMS, APPLE_THREADGROUP_MEMORY_BYTES, 256),
    apple_candidate!("metal.a15.pixel_fusion", Backend::Metal, MOBILE_PARAMS, APPLE_THREADGROUP_MEMORY_BYTES, 256),
    apple_candidate!("metal.a16.pixel_fusion", Backend::Metal, MOBILE_PARAMS, APPLE_THREADGROUP_MEMORY_BYTES, 256),
    apple_candidate!("metal.a17.pixel_fusion", Backend::Metal, MOBILE_PARAMS, APPLE_THREADGROUP_MEMORY_BYTES, 256),
    apple_candidate!("metal.a17pro.pixel_fusion", Backend::Metal, MOBILE_PARAMS, APPLE_THREADGROUP_MEMORY_BYTES, 512),
    apple_candidate!("metal.a18.pixel_fusion", Backend::Metal, MOBILE_PARAMS, APPLE_THREADGROUP_MEMORY_BYTES, 256),
    apple_candidate!("metal.a18pro.pixel_fusion", Backend::Metal, MOBILE_PARAMS, APPLE_THREADGROUP_MEMORY_BYTES, 512),
    apple_candidate!("coreml.m1.ane.pixel_fusion", Backend::Npu, ANE_PARAMS, 0, 1),
    apple_candidate!("coreml.m2.ane.pixel_fusion", Backend::Npu, ANE_PARAMS, 0, 1),
    apple_candidate!("coreml.m3.ane.pixel_fusion", Backend::Npu, ANE_PARAMS, 0, 1),
    apple_candidate!("coreml.m4.ane.pixel_fusion", Backend::Npu, ANE_PARAMS, 0, 1),
    apple_candidate!("coreml.a17.ane.pixel_fusion", Backend::Npu, ANE_PARAMS, 0, 1),
    apple_candidate!("coreml.a18.ane.pixel_fusion", Backend::Npu, ANE_PARAMS, 0, 1),
];

#[derive(Debug)]
struct BufferEntry {
    /// Host mirror. Only the non-Apple reference path keeps bytes here; on
    /// Apple targets the resident `StorageModeShared` `MTLBuffer` is the single
    /// storage, so a full duplicate in host RAM would double-count a UMA image.
    data: Vec<u8>,
    /// Logical byte length, tracked separately because the Apple path keeps no
    /// host copy.
    byte_len: usize,
    usage: BufferUsage,
}

/// Host-side record of one resident texture allocation. The handle carries the
/// shape and format; this record only needs the allocation size for bounds.
#[derive(Debug)]
struct TextureEntry {
    byte_len: usize,
}

/// Storage size of a `width x height` texture in `format`, rejecting zero
/// dimensions and overflow.
fn texture_bytes(width: u32, height: u32, format: TextureFormat) -> Result<usize, ComputeError> {
    if width == 0 || height == 0 {
        return Err(ComputeError::InvalidParameter(
            "texture dimensions must be non-zero",
        ));
    }
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|texels| texels.checked_mul(format.bytes_per_pixel()))
        .ok_or(ComputeError::InvalidParameter("texture byte length overflow"))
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
    /// Resident `MTLBuffer` per [`BufferId`] on Apple targets. These are the
    /// buffers a buffer-to-buffer or chain dispatch actually reads and writes,
    /// so the image bytes never cross back to the host between steps.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    resident_buffers: HashMap<BufferId, apple::Owned>,
    /// Resident `MTLBuffer` per texture handle. `PixelOp` kernels read and
    /// write plain buffers, so an "Rgba8Unorm texture" here is a row-major
    /// 2D RGBA8 surface in a buffer, not an `MTLTexture` object.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    resident_textures: HashMap<u64, apple::Owned>,
    next_texture_id: u64,
    /// Host-side record of each live texture allocation.
    #[cfg_attr(
        not(any(target_os = "macos", target_os = "ios")),
        allow(dead_code, reason = "only the Apple path reads the record")
    )]
    textures: HashMap<u64, TextureEntry>,
    /// Device generation stamped into every handle this backend issues.
    generation: DeviceGeneration,
}

// SAFETY: the only non-`Send`/`Sync` members are the resident `Owned` handles
// in `resident_buffers`/`resident_textures` (a `HashMap` is not automatically
// `Send` once it holds a raw pointer). Each `Owned` in those maps is a live
// `MTLBuffer`, which Metal documents as thread-safe and not thread-affine, and
// command buffers/encoders are created per dispatch and never stored here (see
// the `Owned` SAFETY note). Handles are only reached through `&mut self` or a
// shared `Mutex<MetalComputeBackend>`, so no two threads touch one table entry
// without that lock. The remaining fields are plain owned host data
// (`Vec<u8>`, `HashMap`, counters); `MetalState::Ready` only holds an
// `Arc<MetalContext>`, which is already `Send + Sync`.
unsafe impl Send for MetalComputeBackend {}
unsafe impl Sync for MetalComputeBackend {}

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
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            resident_buffers: HashMap::new(),
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            resident_textures: HashMap::new(),
            next_texture_id: 1,
            textures: HashMap::new(),
            generation: DeviceGeneration::INITIAL,
        }
    }

    fn owner(&self) -> DeviceResourceOwner {
        DeviceResourceOwner::new(Backend::Metal, self.device_index())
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

    /// Storage mode used for a real image buffer.
    ///
    /// Image surfaces are uploaded and read back through `contents`, so the
    /// allocator always treats them as staged: this reports `Shared` on every
    /// device, including a discrete Mac, and therefore matches what the
    /// resident surface allocator actually creates.
    pub fn image_storage_mode(&self) -> Result<StorageMode, ComputeError> {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let device = self.ready()?;
            Ok(storage_mode_for(device.unified, true))
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            Err(self.unavailable())
        }
    }

    pub fn trim_pool(&mut self) {
        self.free_pool.clear();
    }

    /// Whether `id` currently has a resident Metal surface on this backend.
    ///
    /// On non-Apple hosts this is always `false`, because resident surfaces do
    /// not exist there; the method exists so callers can report capability
    /// without a platform-specific `cfg`.
    pub fn has_resident_buffer(&self, id: BufferId) -> bool {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            self.resident_buffers.contains_key(&id)
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            let _ = id;
            false
        }
    }

    /// Whether `id` currently has a resident Metal surface for a texture.
    pub fn has_resident_texture(&self, id: u64) -> bool {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            self.resident_textures.contains_key(&id)
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            let _ = id;
            false
        }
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
        // On Apple targets the resident `StorageModeShared` surface is the only
        // allocation; keeping a host `Vec` mirror would duplicate every image in
        // unified memory. Non-Apple hosts (where this backend refuses device
        // work) keep the host reference bytes.
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        let data = Vec::new();
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        let data = {
            let best = self
                .free_pool
                .iter()
                .enumerate()
                .filter(|(_, buf)| buf.capacity() >= byte_len)
                .min_by_key(|(_, buf)| buf.capacity())
                .map(|(idx, _)| idx);
            match best {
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
            }
        };
        let id = BufferId(self.next_buffer_id);
        self.next_buffer_id += 1;
        self.active.insert(id, BufferEntry { data, byte_len, usage });
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            // Every managed buffer gets its resident Metal allocation up front,
            // so `upload_buffer` and the resident dispatch paths only ever copy
            // into memory that already exists.
            let device = self.ready()?;
            let buffer = device.allocate_surface(byte_len)?;
            self.resident_buffers.insert(id, buffer);
            self.allocations = self.allocations.saturating_add(1);
        }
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
        // The Apple path keeps no host mirror, so an empty Vec must not enter
        // the free list.
        if !entry.data.is_empty() {
            self.free_pool.push(entry.data);
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        self.resident_buffers.remove(&id);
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
        if entry.byte_len != data.len() {
            return Err(ComputeError::BufferSizeMismatch {
                expected: entry.byte_len,
                actual: data.len(),
            });
        }
        // Skip the redundant host mirror on Apple: the surface write below is
        // the only copy needed on unified memory.
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        entry.data.copy_from_slice(data);
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let buffer = self
                .resident_buffers
                .get(&id)
                .ok_or_else(|| {
                    ComputeError::ResourceNotResident(
                        "buffer has no resident Metal allocation".to_string(),
                    )
                })?;
            let device = self.ready()?;
            unsafe { device.write_surface(buffer, data) };
        }
        Ok(())
    }

    /// Copies the resident device contents back to the host.
    ///
    /// A buffer that only ever received host uploads has identical resident and
    /// host bytes; one written by a resident dispatch holds the newer GPU
    /// result, so the read goes through the device allocation.
    fn download_buffer(&self, id: BufferId) -> Result<Vec<u8>, ComputeError> {
        if !self.is_ready() {
            return Err(self.unavailable());
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let entry = self
                .active
                .get(&id)
                .ok_or(ComputeError::BufferNotFound(id))?;
            let buffer = self
                .resident_buffers
                .get(&id)
                .ok_or_else(|| {
                    ComputeError::ResourceNotResident(
                        "buffer has no resident Metal allocation".to_string(),
                    )
                })?;
            let device = self.ready()?;
            return Ok(unsafe { device.read_surface(buffer, entry.byte_len) });
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            self.active
                .get(&id)
                .map(|entry| entry.data.clone())
                .ok_or(ComputeError::BufferNotFound(id))
        }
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
        // Every Metal dispatch waits inside `encode_and_wait` /
        // `encode_chain_wait` before returning, so the backend has no
        // outstanding command buffers here and there is nothing to block on.
        Ok(())
    }

    /// Drops every cached handle after a device-loss event.
    ///
    /// `MetalContext` is process-wide and its device is shared by all adapters,
    /// so the context must be reopened first; only then are per-backend buffer
    /// and pipeline caches safe to rebuild. Handles from the dead generation are
    /// discarded instead of being reused against a new device.
    fn rebuild_after_device_loss(&mut self) -> Result<(), ComputeError> {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            apple::reset_shared_context();
            let device = apple::MetalDevice::open()?;
            self.state = MetalState::Ready(device);
            self.active.clear();
            self.resident_buffers.clear();
            self.resident_textures.clear();
            self.textures.clear();
            self.free_pool.clear();
            self.pipeline_cache.clear();
            self.hits = 0;
            self.misses = 0;
            self.allocations = 0;
            self.reuses = 0;
            self.generation = DeviceGeneration(self.generation.0.checked_add(1).ok_or_else(|| {
                ComputeError::DeviceLost("device generation overflow: u64::MAX".to_owned())
            })?);
            Ok(())
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            Err(self.unavailable())
        }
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

    /// Buffer-to-buffer resident execution.
    ///
    /// Both `BufferId`s name this backend's own resident pool, so the only host
    /// traffic is the 336-byte uniform block and the LUT blob; the image bytes
    /// stay in the resident `MTLBuffer`s, which is what makes a multi-step chain
    /// resident. This overrides the trait default that refuses the call.
    fn dispatch_pixel_fusion_buffer(
        &mut self,
        src: BufferId,
        dst: BufferId,
        width: u32,
        height: u32,
        fusion: &PixelStageFusion,
    ) -> Result<ExecutionReceipt, ComputeError> {
        if !self.is_ready() {
            return Err(self.unavailable());
        }
        if fusion.is_empty() {
            return Err(ComputeError::EmptyPipeline);
        }
        if width == 0 || height == 0 {
            return Err(ComputeError::InvalidParameter(
                "buffer fusion dimensions must be non-zero",
            ));
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(ComputeError::InvalidParameter(
                "buffer fusion byte length overflow",
            ))?;

        for (id, writable) in [(src, false), (dst, true)] {
            let entry = self
                .active
                .get(&id)
                .ok_or(ComputeError::BufferNotFound(id))?;
            if entry.byte_len != expected {
                return Err(ComputeError::BufferSizeMismatch {
                    expected,
                    actual: entry.byte_len,
                });
            }
            if writable && !entry.usage.is_writable() {
                return Err(ComputeError::InvalidParameter(
                    "destination buffer is not writable",
                ));
            }
            if !writable && !entry.usage.is_readable() {
                return Err(ComputeError::InvalidParameter(
                    "source buffer is not readable",
                ));
            }
        }

        let pipeline = self.get_or_compile_pipeline(fusion)?;
        let (params, lut_blob) = encode_fusion_ops(width, height, fusion)?;

        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let src_ptr = self
                .resident_buffers
                .get(&src)
                .map(apple::Owned::ptr)
                .ok_or_else(|| {
                    ComputeError::ResourceNotResident(
                        "source buffer has no resident Metal allocation".to_string(),
                    )
                })?;
            let dst_ptr = self
                .resident_buffers
                .get(&dst)
                .map(apple::Owned::ptr)
                .ok_or_else(|| {
                    ComputeError::ResourceNotResident(
                        "destination buffer has no resident Metal allocation".to_string(),
                    )
                })?;
            let device = self.ready()?;
            let reused = unsafe {
                device.dispatch_resident(&params, &lut_blob, src_ptr, dst_ptr, expected)?
            };
            if reused {
                self.reuses = self.reuses.saturating_add(1);
            }
        }
        // On non-Apple hosts `is_ready()` is always false, so this point is
        // unreachable there; the parameters are still consumed to keep the
        // non-Apple build warning-free.
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        let _ = (&params, &lut_blob);

        Ok(ExecutionReceipt {
            backend: Backend::Metal,
            pipeline,
            fused_stages: fusion.len(),
            pixel_count: (width as usize) * (height as usize),
            memory_passes: 1,
            bytes_read: expected as u64,
            bytes_written: expected as u64,
        })
    }

    fn allocate_texture(
        &mut self,
        width: u32,
        height: u32,
        format: TextureFormat,
    ) -> Result<DeviceTextureHandle, ComputeError> {
        if !self.is_ready() {
            return Err(self.unavailable());
        }
        let byte_len = texture_bytes(width, height, format)?;
        let id = self.next_texture_id;
        self.next_texture_id += 1;
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let device = self.ready()?;
            let buffer = device.allocate_surface(byte_len)?;
            self.resident_textures.insert(id, buffer);
        }
        self.textures.insert(id, TextureEntry { byte_len });
        Ok(DeviceTextureHandle {
            id,
            owner: self.owner(),
            width,
            height,
            format,
            generation: self.generation,
        })
    }

    fn release_texture(&mut self, handle: DeviceTextureHandle) -> Result<(), ComputeError> {
        if !self.is_ready() {
            return Err(self.unavailable());
        }
        if handle.owner != self.owner() {
            return Err(ComputeError::InvalidParameter(
                "texture handle belongs to another device",
            ));
        }
        if self.textures.remove(&handle.id).is_none() {
            return Err(ComputeError::InvalidParameter("texture handle not found"));
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        self.resident_textures.remove(&handle.id);
        Ok(())
    }

    fn upload_texture(
        &mut self,
        handle: &DeviceTextureHandle,
        data: &[u8],
    ) -> Result<(), ComputeError> {
        if !self.is_ready() {
            return Err(self.unavailable());
        }
        let entry = self
            .textures
            .get(&handle.id)
            .ok_or(ComputeError::InvalidParameter("texture handle not found"))?;
        if entry.byte_len != data.len() {
            return Err(ComputeError::BufferSizeMismatch {
                expected: entry.byte_len,
                actual: data.len(),
            });
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let buffer = self
                .resident_textures
                .get(&handle.id)
                .ok_or_else(|| {
                    ComputeError::ResourceNotResident(
                        "texture has no resident Metal allocation".to_string(),
                    )
                })?;
            let device = self.ready()?;
            unsafe { device.write_surface(buffer, data) };
        }
        Ok(())
    }

    fn download_texture(&self, handle: &DeviceTextureHandle) -> Result<Vec<u8>, ComputeError> {
        if !self.is_ready() {
            return Err(self.unavailable());
        }
        let entry = self
            .textures
            .get(&handle.id)
            .ok_or(ComputeError::InvalidParameter("texture handle not found"))?;
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let buffer = self
                .resident_textures
                .get(&handle.id)
                .ok_or_else(|| {
                    ComputeError::ResourceNotResident(
                        "texture has no resident Metal allocation".to_string(),
                    )
                })?;
            let device = self.ready()?;
            return Ok(unsafe { device.read_surface(buffer, entry.byte_len) });
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            let _ = entry;
            Err(self.unavailable())
        }
    }

    /// Texture-to-texture resident execution.
    ///
    /// The kernel is the same `pixel_fusion` entry point; only the resident
    /// surface objects differ from the buffer path. `Rgba8Unorm` is the format
    /// the fused pixel law is defined on, so a wider format is refused rather
    /// than silently quantised.
    fn dispatch_pixel_fusion_texture(
        &mut self,
        src: &DeviceTextureHandle,
        dst: &DeviceTextureHandle,
        fusion: &PixelStageFusion,
    ) -> Result<ExecutionReceipt, ComputeError> {
        if !self.is_ready() {
            return Err(self.unavailable());
        }
        if fusion.is_empty() {
            return Err(ComputeError::EmptyPipeline);
        }
        if src.owner != self.owner() || dst.owner != self.owner() {
            return Err(ComputeError::InvalidParameter(
                "texture handle belongs to another device",
            ));
        }
        if src.format != TextureFormat::Rgba8Unorm || dst.format != TextureFormat::Rgba8Unorm {
            return Err(ComputeError::InvalidParameter(
                "Metal texture fusion requires Rgba8Unorm textures",
            ));
        }
        if src.width != dst.width || src.height != dst.height {
            return Err(ComputeError::InvalidParameter(
                "source and destination texture dimensions differ",
            ));
        }
        let src_entry = self
            .textures
            .get(&src.id)
            .ok_or(ComputeError::InvalidParameter("source texture handle not found"))?;
        let dst_entry = self
            .textures
            .get(&dst.id)
            .ok_or(ComputeError::InvalidParameter(
                "destination texture handle not found",
            ))?;
        if src_entry.byte_len != dst_entry.byte_len {
            return Err(ComputeError::BufferSizeMismatch {
                expected: src_entry.byte_len,
                actual: dst_entry.byte_len,
            });
        }
        let expected = src_entry.byte_len;
        let pixel_count = (src.width as usize) * (src.height as usize);
        let pipeline = self.get_or_compile_pipeline(fusion)?;
        let (params, lut_blob) = encode_fusion_ops(src.width, src.height, fusion)?;

        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let src_ptr = self
                .resident_textures
                .get(&src.id)
                .map(apple::Owned::ptr)
                .ok_or_else(|| {
                    ComputeError::ResourceNotResident(
                        "source texture has no resident Metal allocation".to_string(),
                    )
                })?;
            let dst_ptr = self
                .resident_textures
                .get(&dst.id)
                .map(apple::Owned::ptr)
                .ok_or_else(|| {
                    ComputeError::ResourceNotResident(
                        "destination texture has no resident Metal allocation".to_string(),
                    )
                })?;
            let device = self.ready()?;
            let reused = unsafe {
                device.dispatch_resident(&params, &lut_blob, src_ptr, dst_ptr, expected)?
            };
            if reused {
                self.reuses = self.reuses.saturating_add(1);
            }
        }
        // On non-Apple hosts `is_ready()` is always false, so this point is
        // unreachable there; the parameters are still consumed to keep the
        // non-Apple build warning-free.
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        let _ = (&params, &lut_blob);

        Ok(ExecutionReceipt {
            backend: Backend::Metal,
            pipeline,
            fused_stages: fusion.len(),
            pixel_count,
            memory_passes: 1,
            bytes_read: expected as u64,
            bytes_written: expected as u64,
        })
    }

    /// Resident chain: every step is one buffer-to-buffer dispatch over buffers
    /// that already live in this backend's pool, so no intermediate result is
    /// copied back to the host.
    fn dispatch_chain_buffer(
        &mut self,
        steps: &[ChainDispatchStep],
    ) -> Result<ChainDispatchReceipt, ComputeError> {
        if !self.is_ready() {
            return Err(self.unavailable());
        }
        if steps.is_empty() {
            return Err(ComputeError::EmptyPipeline);
        }
        let owner = self.owner();
        let generation = self.generation;
        let mut total_pixels = 0usize;
        let mut fused_stages = 0usize;
        let mut read_bytes = 0u64;
        let mut write_bytes = 0u64;

        // Validate the whole chain before dispatching anything, so a bad step
        // cannot leave a half-written intermediate frame.
        for step in steps {
            if step.width == 0 || step.height == 0 {
                return Err(ComputeError::InvalidParameter(
                    "chain dispatch dimensions must be non-zero",
                ));
            }
            if step.fusion.is_empty() {
                return Err(ComputeError::EmptyPipeline);
            }
            let expected = (step.width as usize)
                .checked_mul(step.height as usize)
                .and_then(|pixels| pixels.checked_mul(4))
                .ok_or(ComputeError::InvalidParameter(
                    "chain dispatch byte length overflow",
                ))?;
            for (handle, writable) in [(step.src, false), (step.dst, true)] {
                if handle.owner != owner {
                    return Err(ComputeError::InvalidParameter(
                        "chain buffer handle belongs to another device",
                    ));
                }
                if handle.generation != generation {
                    return Err(ComputeError::StaleSubmission(format!(
                        "chain buffer {} belongs to an older device generation",
                        handle.id.0
                    )));
                }
                let entry = self
                    .active
                    .get(&handle.id)
                    .ok_or(ComputeError::BufferNotFound(handle.id))?;
                if entry.byte_len != expected || handle.byte_len != expected {
                    return Err(ComputeError::BufferSizeMismatch {
                        expected,
                        actual: entry.byte_len,
                    });
                }
                if writable && !entry.usage.is_writable() {
                    return Err(ComputeError::InvalidParameter(
                        "chain destination buffer is not writable",
                    ));
                }
                if !writable && !entry.usage.is_readable() {
                    return Err(ComputeError::InvalidParameter(
                        "chain source buffer is not readable",
                    ));
                }
            }
            let pixels = (step.width as usize) * (step.height as usize);
            total_pixels = total_pixels.saturating_add(pixels);
            fused_stages = fused_stages.saturating_add(step.fusion.len());
            read_bytes = read_bytes.saturating_add((pixels * 4) as u64);
            write_bytes = write_bytes.saturating_add((pixels * 4) as u64);
        }

        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let mut encoded: Vec<([u8; PIXEL_FUSION_UNIFORMS_BYTES], Vec<u8>)> =
                Vec::with_capacity(steps.len());
            for step in steps {
                encoded.push(encode_fusion_ops(step.width, step.height, &step.fusion)?);
            }
            let resident: Vec<apple::ResidentChainStep<'_>> = steps
                .iter()
                .zip(encoded.iter())
                .map(|(step, (params, lut))| {
                    let src = self
                        .resident_buffers
                        .get(&step.src.id)
                        .map(apple::Owned::ptr)
                        .ok_or_else(|| {
                            ComputeError::ResourceNotResident(
                                "chain source has no resident Metal allocation".to_string(),
                            )
                        })?;
                    let dst = self
                        .resident_buffers
                        .get(&step.dst.id)
                        .map(apple::Owned::ptr)
                        .ok_or_else(|| {
                            ComputeError::ResourceNotResident(
                                "chain destination has no resident Metal allocation".to_string(),
                            )
                        })?;
                    Ok(apple::ResidentChainStep {
                        src,
                        dst,
                        params: params.as_slice(),
                        lut: lut.as_slice(),
                        byte_len: (step.width as usize)
                            .saturating_mul(step.height as usize)
                            .saturating_mul(4),
                    })
                })
                .collect::<Result<_, ComputeError>>()?;
            let device = self.ready()?;
            unsafe { device.encode_chain_wait(&resident)? };
            self.reuses = self.reuses.saturating_add(1);
        }
        // On non-Apple hosts the `is_ready()` check above already returned; the
        // encoding block is compiled out and nothing else runs.
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            let _ = (&steps, &total_pixels, &fused_stages);
        }

        Ok(ChainDispatchReceipt {
            backend: Backend::Metal,
            owner,
            chain_len: steps.len(),
            stages: steps.len(),
            fused_stages,
            pixel_count: total_pixels,
            // One full-image pass per step, even though every step shares a
            // single command buffer and a single wait.
            memory_passes: steps.len(),
            bytes_read: read_bytes,
            bytes_written: write_bytes,
            d2h_bytes: 0,
            readbacks: 0,
            token: None,
            fallback_reason: None,
        })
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
                // SAFETY: `path` is a valid NUL-terminated C string; `dlopen` is
                // called once per framework and the handle is checked for null.
                let handle = unsafe { dlopen(path.as_ptr(), RTLD_NOW) };
                (!handle.is_null()).then_some(handle)
            }
            unsafe fn symbol(handle: *mut c_void, name: &str) -> Option<*mut c_void> {
                let name = CString::new(name).ok()?;
                // SAFETY: `handle` came from `dlopen` above and `name` is a
                // valid NUL-terminated C string.
                let ptr = unsafe { dlsym(handle, name.as_ptr()) };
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

        /// Registers `name` and returns its selector.
        ///
        /// Returns `None` when `name` contains an interior NUL, which
        /// `CString::new` refuses. This path is reachable from `Owned::drop`,
        /// so it must not panic: a failed registration is reported as `None`
        /// and the caller skips the message send.
        fn try_selector(&self, name: &str) -> Option<*mut c_void> {
            let name = CString::new(name).ok()?;
            Some(unsafe { (self.register_sel)(name.as_ptr()) })
        }

        /// Selector for the statically known names used by the `send*` helpers.
        ///
        /// Every caller passes a string literal, so `None` cannot occur in
        /// practice; the helpers turn it into a null/zero/false result instead
        /// of panicking, which keeps them infallible in type.
        fn selector(&self, name: &str) -> Option<*mut c_void> {
            self.try_selector(name)
        }

        /// Class object for `name`, or `None` if it contains an interior NUL.
        fn class(&self, name: &str) -> Option<*mut c_void> {
            let name = CString::new(name).ok()?;
            Some(unsafe { (self.get_class)(name.as_ptr()) })
        }

        // SAFETY (all `send*` helpers): `self.send` is `objc_msgSend` resolved
        // from the Objective-C runtime, the selector is registered with
        // `sel_registerName`, and the caller supplies an object and arguments
        // whose types match the selector's signature. Every body wraps the
        // transmute and the `unsafe extern "C"` call in an explicit block so
        // this module is `unsafe_op_in_unsafe_fn` clean under Rust 2024.
        unsafe fn ptr0(&self, object: *mut c_void, selector: &str) -> *mut c_void {
            let Some(selector) = self.selector(selector) else {
                return std::ptr::null_mut();
            };
            let send: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                unsafe { std::mem::transmute(self.send) };
            unsafe { send(object, selector) }
        }

        unsafe fn usize0(&self, object: *mut c_void, selector: &str) -> usize {
            let Some(selector) = self.selector(selector) else {
                return 0;
            };
            let send: unsafe extern "C" fn(*mut c_void, *mut c_void) -> usize =
                unsafe { std::mem::transmute(self.send) };
            unsafe { send(object, selector) }
        }

        unsafe fn bool0(&self, object: *mut c_void, selector: &str) -> bool {
            let Some(selector) = self.selector(selector) else {
                return false;
            };
            let send: unsafe extern "C" fn(*mut c_void, *mut c_void) -> u8 =
                unsafe { std::mem::transmute(self.send) };
            unsafe { send(object, selector) != 0 }
        }

        unsafe fn void0(&self, object: *mut c_void, selector: &str) {
            let Some(selector) = self.selector(selector) else {
                return;
            };
            let send: unsafe extern "C" fn(*mut c_void, *mut c_void) =
                unsafe { std::mem::transmute(self.send) };
            unsafe { send(object, selector) }
        }

        unsafe fn ptr1(&self, object: *mut c_void, selector: &str, arg: *mut c_void) -> *mut c_void {
            let Some(selector) = self.selector(selector) else {
                return std::ptr::null_mut();
            };
            let send: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> *mut c_void =
                unsafe { std::mem::transmute(self.send) };
            unsafe { send(object, selector, arg) }
        }

        unsafe fn ptr3_err(
            &self,
            object: *mut c_void,
            selector: &str,
            a: *mut c_void,
            b: *mut c_void,
            error: *mut *mut c_void,
        ) -> *mut c_void {
            let Some(selector) = self.selector(selector) else {
                return std::ptr::null_mut();
            };
            let send: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut *mut c_void,
            ) -> *mut c_void = unsafe { std::mem::transmute(self.send) };
            unsafe { send(object, selector, a, b, error) }
        }

        unsafe fn void_bool(&self, object: *mut c_void, selector: &str, value: u8) {
            let Some(selector) = self.selector(selector) else {
                return;
            };
            let send: unsafe extern "C" fn(*mut c_void, *mut c_void, u8) =
                unsafe { std::mem::transmute(self.send) };
            unsafe { send(object, selector, value) }
        }

        /// `NSUInteger` argument (e.g. `memoryBarrierWithScope:`).
        unsafe fn void_usize(&self, object: *mut c_void, selector: &str, value: usize) {
            let Some(selector) = self.selector(selector) else {
                return;
            };
            let send: unsafe extern "C" fn(*mut c_void, *mut c_void, usize) =
                unsafe { std::mem::transmute(self.send) };
            unsafe { send(object, selector, value) }
        }

        /// Reads an integral Objective-C property (e.g. `NSError.code`).
        unsafe fn isize0(&self, object: *mut c_void, selector: &str) -> isize {
            let Some(selector) = self.selector(selector) else {
                return 0;
            };
            let send: unsafe extern "C" fn(*mut c_void, *mut c_void) -> isize =
                unsafe { std::mem::transmute(self.send) };
            unsafe { send(object, selector) }
        }

        unsafe fn void1(&self, object: *mut c_void, selector: &str, arg: *mut c_void) {
            let Some(selector) = self.selector(selector) else {
                return;
            };
            let send: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                unsafe { std::mem::transmute(self.send) };
            unsafe { send(object, selector, arg) }
        }

        unsafe fn bytes_at_index(
            &self,
            object: *mut c_void,
            selector: &str,
            bytes: *const u8,
            len: usize,
            index: usize,
        ) {
            let Some(selector) = self.selector(selector) else {
                return;
            };
            let send: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *const u8,
                usize,
                usize,
            ) = unsafe { std::mem::transmute(self.send) };
            unsafe { send(object, selector, bytes, len, index) }
        }

        unsafe fn buffer_at_index(
            &self,
            object: *mut c_void,
            selector: &str,
            buffer: *mut c_void,
            offset: usize,
            index: usize,
        ) {
            let Some(selector) = self.selector(selector) else {
                return;
            };
            let send: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                usize,
                usize,
            ) = unsafe { std::mem::transmute(self.send) };
            unsafe { send(object, selector, buffer, offset, index) }
        }

        unsafe fn get_bytes(&self, buffer: *mut c_void, dst: *mut u8, len: usize) {
            // SAFETY: `buffer` is a live Shared `MTLBuffer`; its `contents`
            // pointer is valid for at least the allocation length.
            let contents = unsafe { self.ptr0(buffer, "contents") } as *const u8;
            if !contents.is_null() && len > 0 {
                unsafe { std::ptr::copy_nonoverlapping(contents, dst, len) };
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
            let Some(selector) = self.selector("dispatchThreadgroups:threadsPerThreadgroup:")
            else {
                return;
            };
            let send: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                MtlSize,
                MtlSize,
            ) = unsafe { std::mem::transmute(self.send) };
            unsafe {
                send(
                    encoder,
                    selector,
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
        }

        unsafe fn new_buffer(&self, device: *mut c_void, bytes: &[u8], mode: usize) -> *mut c_void {
            let Some(selector) = self.selector("newBufferWithBytes:length:options:") else {
                return std::ptr::null_mut();
            };
            let send: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *const u8,
                usize,
                usize,
            ) -> *mut c_void = unsafe { std::mem::transmute(self.send) };
            unsafe {
                send(
                    device,
                    selector,
                    bytes.as_ptr(),
                    bytes.len(),
                    mode,
                )
            }
        }

        unsafe fn new_zero_buffer(&self, device: *mut c_void, len: usize, mode: usize) -> *mut c_void {
            let Some(selector) = self.selector("newBufferWithLength:options:") else {
                return std::ptr::null_mut();
            };
            let send: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                usize,
                usize,
            ) -> *mut c_void = unsafe { std::mem::transmute(self.send) };
            unsafe { send(device, selector, len, mode) }
        }
    }

    pub(super) struct Owned {
        ptr: *mut c_void,
        lib: Lib,
    }

    // SAFETY: `Owned` wraps an Objective-C Metal resource handle (`MTLDevice`,
    // `MTLCommandQueue`, `MTLComputePipelineState`, `MTLBuffer`). Those are
    // documented thread-safe and not thread-affine; the only thread-affine
    // objects (command buffers and encoders) are created per call and are never
    // stored in an `Owned` that crosses a thread. The backend is kept in a
    // process-wide `Mutex`, so `Send`/`Sync` are required.
    unsafe impl Send for Owned {}
    unsafe impl Sync for Owned {}

    impl Owned {
        /// Raw Objective-C object pointer. Callers only pass it straight back
        /// into a Metal call that does not take ownership.
        pub(super) fn ptr(&self) -> *mut c_void {
            self.ptr
        }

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
            // SAFETY: `self.ptr` is an Objective-C object whose
            // `alloc`/`new`/`retain` ownership this `Owned` holds, so a single
            // `release` balances it. `Drop` must not unwind: the selector is
            // resolved through the non-panicking `try_selector`, and a failed
            // registration leaves the object leaked rather than aborting the
            // process.
            let Some(release) = self.lib.try_selector("release") else {
                return;
            };
            let send: unsafe extern "C" fn(*mut c_void, *mut c_void) =
                unsafe { std::mem::transmute(self.lib.send) };
            unsafe { send(self.ptr, release) };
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

    /// One resident step of a continuously encoded chain.
    ///
    /// The step owns no buffers: `src`/`dst` must already live in the backend's
    /// resident table, and `params`/`lut` are copied into per-step scratch
    /// buffers that the command buffer retains until it completes.
    pub(super) struct ResidentChainStep<'a> {
        pub src: *mut c_void,
        pub dst: *mut c_void,
        pub params: &'a [u8],
        pub lut: &'a [u8],
        pub byte_len: usize,
    }

    /// Resident pixel-fusion working set.
    ///
    /// `src`/`dst` are the image surfaces (they hold their contents between
    /// frames); `params` and `lut` are rewritten every dispatch. Keeping all
    /// four here means a warm frame allocates nothing and only uploads the
    /// bytes it actually changed.
    #[derive(Default)]
    struct MetalBufferPool {
        src: Option<MetalBufferSlot>,
        dst: Option<MetalBufferSlot>,
        params: Option<MetalBufferSlot>,
        lut: Option<MetalBufferSlot>,
    }

    #[derive(Clone, Copy)]
    struct SlotHandle {
        object: *mut c_void,
        contents: *mut c_void,
    }

    impl MetalBufferPool {
        /// Returns `(SlotHandle, reused)`.
        unsafe fn ensure_slot(
            slot: &mut Option<MetalBufferSlot>,
            lib: Lib,
            device: *mut c_void,
            need: usize,
            mode: usize,
            label: &'static str,
        ) -> Result<(SlotHandle, bool), ComputeError> {
            let cap = need.max(4);
            if let Some(existing) = slot.as_ref() {
                if existing.capacity >= cap {
                    let contents = unsafe { lib.ptr0(existing.buffer.ptr, "contents") } as *mut c_void;
                    if contents.is_null() {
                        return Err(ComputeError::BackendUnavailable(label));
                    }
                    return Ok((
                        SlotHandle {
                            object: existing.buffer.ptr,
                            contents,
                        },
                        true,
                    ));
                }
            }
            let raw = unsafe { lib.new_zero_buffer(device, cap, mode) };
            let buffer = unsafe { Owned::adopt(lib, raw) }.ok_or(ComputeError::BackendUnavailable(label))?;
            let contents = unsafe { lib.ptr0(buffer.ptr, "contents") } as *mut c_void;
            if contents.is_null() {
                return Err(ComputeError::BackendUnavailable(label));
            }
            let object = buffer.ptr;
            *slot = Some(MetalBufferSlot {
                buffer,
                capacity: cap,
            });
            Ok((SlotHandle { object, contents }, false))
        }

        /// Resident `src`/`dst` surfaces for `byte_len` pixels.
        unsafe fn ensure_surfaces(
            &mut self,
            lib: Lib,
            device: *mut c_void,
            byte_len: usize,
            mode: usize,
        ) -> Result<((SlotHandle, SlotHandle), bool), ComputeError> {
            let (src, src_reused) = unsafe {
                Self::ensure_slot(&mut self.src, lib, device, byte_len, mode, "source buffer allocation failed")
            }?;
            let (dst, dst_reused) = unsafe {
                Self::ensure_slot(&mut self.dst, lib, device, byte_len, mode, "destination buffer allocation failed")
            }?;
            Ok(((src, dst), src_reused && dst_reused))
        }

        /// Resident parameter and LUT blobs for one dispatch.
        unsafe fn ensure_uniforms(
            &mut self,
            lib: Lib,
            device: *mut c_void,
            params_len: usize,
            lut: &[u8],
            mode: usize,
        ) -> Result<(SlotHandle, SlotHandle), ComputeError> {
            let (params, _) = unsafe {
                Self::ensure_slot(&mut self.params, lib, device, params_len, mode, "parameter buffer allocation failed")
            }?;
            let (lut_slot, _) = unsafe {
                Self::ensure_slot(&mut self.lut, lib, device, lut.len(), mode, "LUT buffer allocation failed")
            }?;
            Ok((params, lut_slot))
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
                let ns_string_class = lib.class("NSString").ok_or(
                    ComputeError::BackendUnavailable("NSString class not found"),
                )?;
                let ns_source = Owned::retain(
                    lib,
                    lib.ptr1(
                        ns_string_class,
                        "stringWithUTF8String:",
                        source.as_ptr() as *mut c_void,
                    ),
                )
                .ok_or(ComputeError::BackendUnavailable("NSString allocation failed"))?;
                let compile_options_class = lib.class("MTLCompileOptions").ok_or(
                    ComputeError::BackendUnavailable("MTLCompileOptions class not found"),
                )?;
                let options = Owned::adopt(lib, lib.ptr0(compile_options_class, "new"))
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
                        ns_string_class,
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
                let pipeline_selector =
                    lib.selector("newComputePipelineStateWithFunction:error:").ok_or(
                        ComputeError::BackendUnavailable("pipeline selector registration failed"),
                    )?;
                let pipeline_ptr = send(
                    device.ptr,
                    pipeline_selector,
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

    /// Discards the cached device after `MTLCommandBufferErrorDeviceRemoved`
    /// (or an equivalent device-lost failure). Other adapters that still hold
    /// an `Arc<MetalContext>` will finish their in-flight work on the old
    /// device; the next `shared_context()` opens a new one.
    pub(super) fn reset_shared_context() {
        let slot = METAL_CONTEXT.get_or_init(|| Mutex::new(None));
        let mut guard = slot
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = None;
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

        /// Allocates one resident `StorageModeShared` surface for a buffer or
        /// texture that will be used by buffer-to-buffer / texture-to-texture
        /// dispatches.
        ///
        /// Shared is the right mode here on every Apple GPU: the CPU uploads the
        /// initial bytes and may read the result, and on Apple Silicon unified
        /// memory makes both directions copy-free. The handle is owned by the
        /// caller and released when it drops, so it cannot be freed while a
        /// dispatch still binds it.
        pub(super) fn allocate_surface(&self, byte_len: usize) -> Result<Owned, ComputeError> {
            if byte_len == 0 {
                return Err(ComputeError::InvalidParameter(
                    "cannot allocate a zero-byte surface",
                ));
            }
            let mode = storage_mode_for(self.unified, true).as_metal_option();
            unsafe {
                let raw = self.lib.new_zero_buffer(self.device.ptr, byte_len, mode);
                Owned::adopt(self.lib, raw).ok_or(ComputeError::BackendUnavailable(
                    "resident surface allocation failed",
                ))
            }
        }

        /// Copies host bytes into a resident surface.
        ///
        /// # Safety
        ///
        /// `buffer` must be a live surface from [`Self::allocate_surface`] and
        /// `data.len()` must not exceed its allocation.
        pub(super) unsafe fn write_surface(&self, buffer: &Owned, data: &[u8]) {
            unsafe {
                let ptr = self.lib.ptr0(buffer.ptr, "contents") as *mut u8;
                if !ptr.is_null() && !data.is_empty() {
                    std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
                }
            }
        }

        /// Copies `len` bytes out of a resident surface.
        ///
        /// # Safety
        ///
        /// `buffer` must be a live surface of at least `len` bytes, and every
        /// dispatch that writes it must have completed.
        pub(super) unsafe fn read_surface(&self, buffer: &Owned, len: usize) -> Vec<u8> {
            let mut out = vec![0u8; len];
            unsafe { self.lib.get_bytes(buffer.ptr, out.as_mut_ptr(), len) };
            out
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
            let shared_mode = storage_mode_for(self.unified, true).as_metal_option();
            // Drain autoreleased Objective-C objects created by this call.
            let _pool = Pool::new(self.lib);
            unsafe {
                let mut cache = self
                    .buffer_pool
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let ((src_slot, dst_slot), surfaces_reused) = unsafe {
                    cache.ensure_surfaces(self.lib, self.device.ptr, src.len(), shared_mode)
                }?;
                let (params_slot, lut_slot) = unsafe {
                    cache.ensure_uniforms(self.lib, self.device.ptr, params.len(), lut_blob, shared_mode)
                }?;

                let write_shared = |slot: SlotHandle, data: &[u8]| {
                    let ptr = slot.contents as *mut u8;
                    if !ptr.is_null() && !data.is_empty() {
                        std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
                    }
                };
                write_shared(params_slot, params);
                write_shared(src_slot, src);
                // Always upload a readable blob so `[[buffer(3)]]` is never a
                // stale table from a previous chain.
                let lut_fallback = [0u8; 4];
                let lut = if lut_blob.len() >= 4 { lut_blob } else { &lut_fallback[..] };
                write_shared(lut_slot, lut);

                self.encode_and_wait(
                    src_slot.object,
                    dst_slot.object,
                    params_slot.object,
                    lut_slot.object,
                    src.len(),
                )?;
                self.lib.get_bytes(dst_slot.object, dst.as_mut_ptr(), dst.len());
                Ok(surfaces_reused)
            }
        }

        /// Buffer-to-buffer resident execution.
        ///
        /// `src` and `dst` must already be resident on this device (allocated
        /// through [`MetalComputeBackend::allocate_buffer`]); only `params` and
        /// the LUT blob are copied into the resident uniform slots. Nothing is
        /// read back to the host, so a chain of these never leaves the GPU.
        ///
        /// # Safety
        ///
        /// `src`/`dst` are raw `MTLBuffer` handles owned by the caller's
        /// resident pool and must stay alive for the duration of the call.
        pub unsafe fn dispatch_resident(
            &self,
            params: &[u8; PIXEL_FUSION_UNIFORMS_BYTES],
            lut_blob: &[u8],
            src: *mut c_void,
            dst: *mut c_void,
            byte_len: usize,
        ) -> Result<bool, ComputeError> {
            if byte_len == 0 || byte_len % 4 != 0 {
                return Err(ComputeError::InvalidParameter(
                    "resident fusion byte length must be a non-zero multiple of 4",
                ));
            }
            if src.is_null() || dst.is_null() {
                return Err(ComputeError::InvalidParameter(
                    "resident fusion buffers must not be null",
                ));
            }
            let shared_mode = storage_mode_for(self.unified, true).as_metal_option();
            let _pool = Pool::new(self.lib);
            unsafe {
                let mut cache = self
                    .buffer_pool
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let (params_slot, lut_slot) = cache.ensure_uniforms(
                    self.lib,
                    self.device.ptr,
                    params.len(),
                    lut_blob,
                    shared_mode,
                )?;
                let write_shared = |slot: SlotHandle, data: &[u8]| {
                    let ptr = slot.contents as *mut u8;
                    if !ptr.is_null() && !data.is_empty() {
                        std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
                    }
                };
                write_shared(params_slot, params);
                let lut_fallback = [0u8; 4];
                let lut = if lut_blob.len() >= 4 { lut_blob } else { &lut_fallback[..] };
                write_shared(lut_slot, lut);
                self.encode_and_wait(src, dst, params_slot.object, lut_slot.object, byte_len)?;
                Ok(true)
            }
        }

        /// Reads the command buffer's terminal status and maps device-loss /
        /// OOM / invalid-resource failures to typed errors.
        unsafe fn check_command(&self, command: *mut c_void) -> Result<(), ComputeError> {
            let status = self.lib.usize0(command, "status");
            let error = self.lib.ptr0(command, "error");
            let code = if error.is_null() {
                None
            } else {
                Some(self.lib.isize0(error, "code") as i64)
            };
            match classify_metal_command_failure(status, code) {
                None => Ok(()),
                Some(failure) => Err(command_failure_error(
                    failure,
                    format!("Metal command failed (status {status}, code {code:?})"),
                )),
            }
        }

        /// Encodes one `pixel_fusion` dispatch, commits and waits for it.
        ///
        /// This is the shared tail of every single-step entry point; it never
        /// uploads image bytes, so resident callers pay only the parameter
        /// copy. Multi-step chains use [`Self::encode_chain_wait`] instead, so
        /// they perform exactly one commit and one wait.
        unsafe fn encode_and_wait(
            &self,
            src: *mut c_void,
            dst: *mut c_void,
            params: *mut c_void,
            lut: *mut c_void,
            byte_len: usize,
        ) -> Result<(), ComputeError> {
            unsafe {
                let command =
                    Owned::retain(self.lib, self.lib.ptr0(self.queue.ptr, "commandBuffer"))
                        .ok_or(ComputeError::BackendUnavailable("commandBuffer failed"))?;
                let encoder = Owned::retain(
                    self.lib,
                    self.lib.ptr0(command.ptr, "computeCommandEncoder"),
                )
                .ok_or(ComputeError::BackendUnavailable("compute encoder failed"))?;
                self.lib
                    .void1(encoder.ptr, "setComputePipelineState:", self.pipeline.ptr);
                self.lib
                    .buffer_at_index(encoder.ptr, "setBuffer:offset:atIndex:", params, 0, 0);
                self.lib
                    .buffer_at_index(encoder.ptr, "setBuffer:offset:atIndex:", src, 0, 1);
                self.lib
                    .buffer_at_index(encoder.ptr, "setBuffer:offset:atIndex:", dst, 0, 2);
                self.lib
                    .buffer_at_index(encoder.ptr, "setBuffer:offset:atIndex:", lut, 0, 3);
                let pixel_count = u32::try_from(byte_len / 4).map_err(|_| {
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
                self.check_command(command.ptr)?;
                Ok(())
            }
        }

        /// Continuous encoding: every step is one compute encoder inside **one**
        /// command buffer, committed once and waited on once.
        ///
        /// This is what makes a resident chain cheaper than N independent
        /// dispatches: the GPU sees the whole chain as one submission, so the
        /// CPU never stalls between steps and no intermediate result is
        /// read back. Each step still has its own uniform block and LUT blob;
        /// those small buffers are retained by the command buffer until it
        /// completes.
        ///
        /// # Safety
        ///
        /// Every `src`/`dst` must be a live resident surface, and `byte_len`
        /// must not exceed either allocation.
        pub(super) unsafe fn encode_chain_wait(
            &self,
            steps: &[ResidentChainStep<'_>],
        ) -> Result<usize, ComputeError> {
            if steps.is_empty() {
                return Err(ComputeError::EmptyPipeline);
            }
            let shared_mode = storage_mode_for(self.unified, true).as_metal_option();
            let _pool = Pool::new(self.lib);
            unsafe {
                let command =
                    Owned::retain(self.lib, self.lib.ptr0(self.queue.ptr, "commandBuffer"))
                        .ok_or(ComputeError::BackendUnavailable("commandBuffer failed"))?;
                // Validate every step before allocating or encoding.
                for step in steps {
                    if step.byte_len == 0 || step.byte_len % 4 != 0 {
                        return Err(ComputeError::InvalidParameter(
                            "chain step byte length must be a non-zero multiple of 4",
                        ));
                    }
                    if step.src.is_null() || step.dst.is_null() {
                        return Err(ComputeError::InvalidParameter(
                            "chain step buffers must not be null",
                        ));
                    }
                }

                // One aligned arena holds every step's parameters and LUTs.
                // Previously each step allocated two MTLBuffers (2N allocations
                // per chain); the whole chain now allocates one.
                let mut uniform_len = 0usize;
                for step in steps {
                    uniform_len = align_up(uniform_len, UNIFORM_ARENA_ALIGN)
                        .saturating_add(align_up(step.params.len().max(4), 4));
                    uniform_len = align_up(uniform_len, UNIFORM_ARENA_ALIGN)
                        .saturating_add(align_up(step.lut.len().max(4), 4));
                }
                let arena_raw = self
                    .lib
                    .new_zero_buffer(self.device.ptr, uniform_len.max(4), shared_mode);
                let arena = Owned::adopt(self.lib, arena_raw).ok_or(
                    ComputeError::BackendUnavailable("chain uniform arena allocation failed"),
                )?;
                let arena_ptr = self.lib.ptr0(arena.ptr, "contents") as *mut u8;
                if arena_ptr.is_null() {
                    return Err(ComputeError::BackendUnavailable(
                        "chain uniform arena has no CPU-visible contents",
                    ));
                }
                let write_shared = |offset: usize, data: &[u8]| {
                    if !data.is_empty() {
                        // SAFETY: `offset` and `data.len()` are bounded by the
                        // single arena allocation built above.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                data.as_ptr(),
                                arena_ptr.add(offset),
                                data.len(),
                            );
                        }
                    }
                };

                // One encoder for the whole chain. A buffer barrier between
                // dependent dispatches makes prior writes visible.
                let encoder = Owned::retain(
                    self.lib,
                    self.lib.ptr0(command.ptr, "computeCommandEncoder"),
                )
                .ok_or(ComputeError::BackendUnavailable("compute encoder failed"))?;
                // MTLBarrierScopeBuffers == 1.
                const MTL_BARRIER_SCOPE_BUFFERS: usize = 1;
                let mut cursor = 0usize;
                for (index, step) in steps.iter().enumerate() {
                    cursor = align_up(cursor, UNIFORM_ARENA_ALIGN);
                    let params_offset = cursor;
                    write_shared(params_offset, step.params);
                    cursor = cursor.saturating_add(align_up(step.params.len().max(4), 4));
                    cursor = align_up(cursor, UNIFORM_ARENA_ALIGN);
                    let lut_offset = cursor;
                    let lut_fallback = [0u8; 4];
                    let lut_data = if step.lut.len() >= 4 {
                        step.lut
                    } else {
                        &lut_fallback[..]
                    };
                    write_shared(lut_offset, lut_data);
                    cursor = cursor.saturating_add(align_up(lut_data.len().max(4), 4));

                    self.lib
                        .void1(encoder.ptr, "setComputePipelineState:", self.pipeline.ptr);
                    if index > 0 {
                        self.lib.void_usize(
                            encoder.ptr,
                            "memoryBarrierWithScope:",
                            MTL_BARRIER_SCOPE_BUFFERS,
                        );
                    }
                    // `setBuffer:offset:atIndex:` takes the MTLBuffer object
                    // plus a byte offset into it — not the CPU contents pointer.
                    self.lib.buffer_at_index(
                        encoder.ptr,
                        "setBuffer:offset:atIndex:",
                        arena.ptr,
                        params_offset,
                        0,
                    );
                    self.lib.buffer_at_index(
                        encoder.ptr,
                        "setBuffer:offset:atIndex:",
                        step.src,
                        0,
                        1,
                    );
                    self.lib.buffer_at_index(
                        encoder.ptr,
                        "setBuffer:offset:atIndex:",
                        step.dst,
                        0,
                        2,
                    );
                    self.lib.buffer_at_index(
                        encoder.ptr,
                        "setBuffer:offset:atIndex:",
                        arena.ptr,
                        lut_offset,
                        3,
                    );
                    let pixel_count = u32::try_from(step.byte_len / 4).map_err(|_| {
                        ComputeError::BackendUnavailable(
                            "pixel count exceeds Metal 32-bit dispatch",
                        )
                    })?;
                    let (groups, threads) = self.limits.grid(pixel_count, 1);
                    self.lib.dispatch_groups(
                        encoder.ptr,
                        [groups as usize, 1, 1],
                        [threads as usize, 1, 1],
                    );
                }
                self.lib.void0(encoder.ptr, "endEncoding");
                self.lib.void0(command.ptr, "commit");
                self.lib.void0(command.ptr, "waitUntilCompleted");
                self.check_command(command.ptr)?;
                // `arena` is dropped after the wait, so no command in flight
                // can reference a released uniform buffer.
                drop(arena);
                Ok(steps.len())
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
    fn command_failures_map_device_loss_and_oom_to_typed_errors() {
        // `MTLCommandBufferErrorMemoryless = 10`; a resource-limit condition,
        // not device removal.
        const MEMORYLESS: i64 = 10;
        assert_eq!(classify_metal_command_failure(4, None), None);
        assert_eq!(
            classify_metal_command_failure(5, Some(MTL_ERROR_DEVICE_REMOVED)),
            Some(MetalCommandFailure::DeviceLost)
        );
        assert_eq!(
            classify_metal_command_failure(5, Some(MTL_ERROR_ACCESS_REVOKED)),
            Some(MetalCommandFailure::DeviceLost)
        );
        assert_eq!(
            classify_metal_command_failure(5, Some(MTL_ERROR_OUT_OF_MEMORY)),
            Some(MetalCommandFailure::OutOfMemory)
        );
        assert_eq!(
            classify_metal_command_failure(5, Some(MTL_ERROR_INVALID_RESOURCE)),
            Some(MetalCommandFailure::InvalidResource)
        );
        assert_eq!(
            classify_metal_command_failure(5, Some(MTL_ERROR_PAGE_FAULT)),
            Some(MetalCommandFailure::InvalidResource)
        );
        assert_eq!(
            classify_metal_command_failure(5, Some(MEMORYLESS)),
            Some(MetalCommandFailure::Other)
        );
        assert_eq!(
            classify_metal_command_failure(5, None),
            Some(MetalCommandFailure::Other)
        );
    }

    #[test]
    fn uniform_arena_aligns_every_buffer_binding() {
        assert_eq!(align_up(0, UNIFORM_ARENA_ALIGN), 0);
        assert_eq!(align_up(1, UNIFORM_ARENA_ALIGN), 256);
        assert_eq!(align_up(256, UNIFORM_ARENA_ALIGN), 256);
        assert_eq!(align_up(257, UNIFORM_ARENA_ALIGN), 512);
        // A 336-byte uniform plus a LUT still fits one aligned arena.
        let params = align_up(PIXEL_FUSION_UNIFORMS_BYTES.max(4), 4);
        let lut = align_up(768.max(4), 4);
        let total = align_up(align_up(0, UNIFORM_ARENA_ALIGN) + params, UNIFORM_ARENA_ALIGN) + lut;
        assert_eq!(total, 512 + 768);
    }

    #[test]
    fn storage_mode_distinguishes_unified_discrete_and_staging() {
        // Unified memory: Shared is copy-free and always selected.
        assert_eq!(storage_mode_for(true, false), StorageMode::Shared);
        assert_eq!(storage_mode_for(true, true), StorageMode::Shared);
        // Staging: Private has no `contents` pointer, so Shared is mandatory.
        assert_eq!(storage_mode_for(false, true), StorageMode::Shared);
        // Only a discrete GPU-only allocation may be Private.
        assert_eq!(storage_mode_for(false, false), StorageMode::Private);
        assert!(StorageMode::Shared.is_cpu_visible());
        assert!(!StorageMode::Private.is_cpu_visible());

        // `MTLResourceOptions` shifts the mode into bits 4..5.
        assert_eq!(StorageMode::Shared.as_metal_option(), 0);
        assert_eq!(
            StorageMode::Private.as_metal_option(),
            2 << MTL_RESOURCE_STORAGE_MODE_SHIFT
        );
        assert_eq!(StorageMode::Private.as_metal_option(), 32);
        assert_eq!(StorageMode::Private.storage_mode_value(), 2);
    }

    #[test]
    fn metal_backend_handle_can_live_in_a_shared_mutex() {
        // The backend is kept in a process-wide `Mutex` (see `mobile_ffi`), so
        // its handle type must stay `Send + Sync` even though it owns resident
        // `MTLBuffer` handles behind raw pointers on Apple targets.
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<MetalComputeBackend>();
    }

    #[test]
    fn apple_candidates_share_one_documented_threadgroup_memory_budget() {
        // The MSL kernel declares no threadgroup memory, so the Metal rows only
        // carry the documented API ceiling used by autotune's >0 validation.
        // No row may invent a family-specific amount.
        for candidate in APPLE_CANDIDATES.iter().filter(|c| c.backend == Backend::Metal) {
            assert_eq!(candidate.max_shared_mem_bytes, APPLE_THREADGROUP_MEMORY_BYTES);
        }
        assert_eq!(APPLE_THREADGROUP_MEMORY_BYTES, 32 * 1024);
        // Core ML / ANE allocates no threadgroup memory and declares zero.
        for candidate in APPLE_CANDIDATES.iter().filter(|c| c.backend == Backend::Npu) {
            assert_eq!(candidate.max_shared_mem_bytes, 0);
        }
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
    fn launch_candidates_are_api_legal_and_family_scoped() {
        // Every declared candidate must satisfy the Metal API bounds.
        for candidate in APPLE_LAUNCH_CANDIDATES {
            assert!(
                candidate.is_admissible(),
                "{} is not an admissible launch shape",
                candidate.device_family
            );
            assert_eq!(candidate.status, VerificationStatus::Designed);
            assert_eq!(candidate.tile_pixels, candidate.threads());
        }
        // M1..M4 and the A series each have at least one declared shape.
        for family in [
            "m1", "m1_pro", "m1_max", "m1_ultra", "m2", "m2_pro", "m2_max", "m2_ultra", "m3",
            "m3_pro", "m3_max", "m3_ultra", "m4", "m4_pro", "m4_max", "a14", "a15", "a16",
            "a17", "a17_pro", "a18", "a18_pro",
        ] {
            assert!(
                !launch_candidates_for(family).is_empty(),
                "missing launch candidates for {family}"
            );
        }
        // A family with no measured/declared shape must return nothing rather
        // than borrowing another family's row.
        assert!(launch_candidates_for("m9_ultra").is_empty());
    }

    #[test]
    fn launch_candidates_reject_shapes_the_pipeline_cannot_run() {
        let wide = LaunchCandidate {
            device_family: "m2",
            threadgroup_width: 32,
            threadgroup_height: 8,
            tile_pixels: 256,
            status: VerificationStatus::Designed,
        };
        let m2_limits = MetalLimits {
            thread_execution_width: 32,
            max_total_threads_per_threadgroup: 256,
        };
        assert!(wide.is_legal_for(m2_limits));

        // A group wider than the pipeline's total-thread budget is illegal.
        let oversized = LaunchCandidate {
            threadgroup_height: 64,
            tile_pixels: 2048,
            ..wide
        };
        assert!(!oversized.is_admissible());
        assert!(!oversized.is_legal_for(m2_limits));

        // A group that is not a multiple of the SIMD width wastes lanes.
        let misaligned = LaunchCandidate {
            threadgroup_width: 48,
            tile_pixels: 384,
            ..wide
        };
        assert!(misaligned.is_admissible());
        assert!(!misaligned.is_legal_for(m2_limits));

        // A degenerate pipeline limit refuses everything.
        let invalid = MetalLimits {
            thread_execution_width: 0,
            max_total_threads_per_threadgroup: 0,
        };
        assert!(!wide.is_legal_for(invalid));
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
