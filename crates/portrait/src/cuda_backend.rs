//! CUDA implementation of the unified [`ComputeBackend`] and the single-pass
//! [`PixelStageFusion`] dispatch.
//!
//! The kernel lives in `native/cuda/pixel_fusion.cu` and is compiled to
//! `native/cuda/pixel_fusion.ptx` with `-fmad=false`; the driver, context,
//! JIT module cache and buffer pool are the shared ones in [`crate::cuda`].
//! This module owns only the CUDA-specific side of the platform-neutral
//! contract:
//!
//! * the kernel argument block (`PixelFusionUniforms`) and the LUT blob layout,
//! * the launch configuration (`block_x` / `block_y` / `vector_load`) and its
//!   [`CandidateSpec`] for AutoTune,
//! * a host staging pool plus a pipeline cache with the same bookkeeping as
//!   [`CpuComputeBackend`], so the two backends are directly comparable,
//! * host-precise [`BackendTiming`] and the last real [`Dispatch`] evidence.
//!
//! Honesty rules this module keeps:
//!
//! * `PixelStageFusion::pipeline_key()` hashes stage *kinds*, not parameters,
//!   so the pipeline cache only ever caches a handle identity; the op
//!   descriptor array and LUT blob are rebuilt on every dispatch.
//! * A missing driver, an unbuilt PTX image or a driver error is never
//!   reported as a CUDA success. In [`ExecutionMode::Strict`] the dispatch
//!   fails with [`ComputeError::BackendUnavailable`]; in
//!   [`ExecutionMode::AutoFallback`] it runs the CPU reference and the
//!   [`ExecutionReceipt`] says `Backend::Cpu`.
//! * [`ComputeBackend::dispatch_chain_buffer`] submits every stage on the
//!   device: the first stage's source is uploaded once (H2D only) and each
//!   later stage reads the previous stage's output pointer directly, so no
//!   intermediate ever crosses back to the host (`d2h_bytes == 0`,
//!   `readbacks == 0`, `stayed_resident() == true`). Device ownership and the
//!   context `generation` of every source/destination handle are checked
//!   before the first launch, and a missing driver is still a typed refusal in
//!   `Strict` mode.
//! * Device-resident buffers come from the crate-wide named pool in
//!   [`crate::cuda`] (exact-shape reuse, one group per source/LUT/destination
//!   triple). When the driver exposes pinned host memory and a non-blocking
//!   stream, the hot path instead keeps one resident group per shape (device
//!   buffers + pinned staging + stream) and issues upload, kernel and readback
//!   as one ordered async pipeline; repeating a shape then performs zero device
//!   or pinned allocations. [`CudaComputeBackend::pool_stats`] reports those
//!   resident groups as pooled, and the host staging pool is still counted
//!   exactly as `CpuComputeBackend` counts its own.
//! * The embedded image is inspected, never assumed: [`ptx_target_info`] reads
//!   the header and [`CudaArchSupport`] compares it with the device the driver
//!   reports. A card older than the PTX target is a typed refusal, not a
//!   guessed success, and the kernel needs no tensor/matrix instructions.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::OnceLock;
use std::time::Instant;

use crate::autotune::{
    BackendTiming, CandidateSpec, ExecutionMode, ParamBound, VerificationStatus,
};
use crate::compute_backend::{
    BufferId, BufferPoolStats, BufferUsage, ChainDispatchReceipt, ChainDispatchStep,
    ComputeBackend, ComputeError, CpuComputeBackend, DeviceBufferHandle, DeviceGeneration,
    DeviceResourceOwner, ExecutionReceipt, PipelineCacheStats, PipelineHandle, PipelineKey,
    PixelOp, PixelStageFusion, ResidentResourceRegistry, SubmissionState, SubmissionToken,
};
use crate::cuda::{CudaError, DeviceBuffer, Dispatch, Nvidia, PinnedBuffer, Stream};
use crate::device::{Backend, DeviceProbe, Precision};
use crate::{Image, Refusal};

/// Fused pixel-stage kernel entry point (`native/cuda/pixel_fusion.cu`).
pub const PIXEL_FUSION_KERNEL: &str = "pixel_fusion_kernel";

/// JIT image for [`PIXEL_FUSION_KERNEL`].
pub const PIXEL_FUSION_PTX: &str = include_str!("../native/cuda/pixel_fusion.ptx");

/// Marker the checked-in placeholder image carries. Never a success path.
pub const PTX_PLACEHOLDER_MARKER: &str = "AURORA-PTX-PLACEHOLDER";

/// Deepest chain the kernel's by-value descriptor array can hold.
pub const MAX_FUSED_STAGES: usize = 16;

/// `PixelFusionOp::kind` values, field-for-field with the `.cu` `#define`s.
pub const OP_BRIGHTNESS: i32 = 0;
pub const OP_WHITEN: i32 = 1;
pub const OP_ROSY: i32 = 2;
pub const OP_TEMPERATURE: i32 = 3;
pub const OP_SATURATION: i32 = 4;
pub const OP_LUT1D: i32 = 5;
pub const OP_LUT3D: i32 = 6;

/// Largest frame the backend advertises. The kernel itself is bounds-checked
/// and has no such limit; this is the probe's declared ceiling.
const MAX_IMAGE_DIMENSION: u32 = 16_384;

/// Name of the shared device-buffer group used by this backend.
const FUSION_POOL: &str = "cuda.pixel_fusion";

/// How many exact chain shapes stay resident on the device.
const RESIDENT_CHAIN_SLOTS: usize = 2;

/// One encoded [`PixelOp`] inside the kernel's argument block.
///
/// Mirrors `PixelFusionOp` in `native/cuda/pixel_fusion.cu`: 20 bytes, align 4.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FusionOp {
    /// One of [`OP_BRIGHTNESS`] .. [`OP_LUT3D`].
    pub kind: i32,
    /// `Lut1D`: byte offset into the LUT blob. `Lut3D`: float offset.
    pub arg0: i32,
    /// `Lut3D`: cube size. Unused otherwise.
    pub arg1: i32,
    /// First already-clamped parameter.
    pub p0: f32,
    /// Second already-clamped parameter.
    pub p1: f32,
}

/// Kernel argument block for [`PIXEL_FUSION_KERNEL`].
///
/// Mirrors `PixelFusionUniforms`: 336 bytes, align 4.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FusionUniforms {
    pub width: i32,
    pub height: i32,
    pub op_count: i32,
    /// Pixels per thread: 1, 2 or 4.
    pub vec_load: i32,
    pub ops: [FusionOp; MAX_FUSED_STAGES],
}

const _: () = assert!(std::mem::size_of::<FusionOp>() == 20);
const _: () = assert!(std::mem::size_of::<FusionUniforms>() == 336);

/// Tunable launch shape for [`PIXEL_FUSION_KERNEL`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FusionLaunchConfig {
    pub block_x: u32,
    pub block_y: u32,
    pub vector_load: u32,
}

impl Default for FusionLaunchConfig {
    fn default() -> Self {
        Self {
            block_x: 16,
            block_y: 16,
            vector_load: 1,
        }
    }
}

impl FusionLaunchConfig {
    /// Restricts the tunables to the values the kernel's guards are written for.
    pub fn validate(&self) -> Result<(), ComputeError> {
        if !matches!(self.block_x, 8 | 16 | 32) {
            return Err(ComputeError::InvalidParameter(
                "pixel fusion block_x must be 8, 16 or 32",
            ));
        }
        if !matches!(self.block_y, 4 | 8 | 16 | 32) {
            return Err(ComputeError::InvalidParameter(
                "pixel fusion block_y must be 4, 8, 16 or 32",
            ));
        }
        if !matches!(self.vector_load, 1 | 2 | 4) {
            return Err(ComputeError::InvalidParameter(
                "pixel fusion vector_load must be 1, 2 or 4",
            ));
        }
        if self.block_x * self.block_y > 1024 {
            return Err(ComputeError::InvalidParameter(
                "pixel fusion block must not exceed 1024 threads",
            ));
        }
        Ok(())
    }

    /// Launch geometry for one image.
    pub fn grid(&self, width: u32, height: u32) -> (u32, u32) {
        let span_x = self.block_x.saturating_mul(self.vector_load.max(1)).max(1);
        let span_y = self.block_y.max(1);
        (width.div_ceil(span_x).max(1), height.div_ceil(span_y).max(1))
    }

    /// `(block_x, block_y, vector_load)` as AutoTune parameters.
    pub fn parameter_values(&self) -> (u32, u32, u32) {
        (self.block_x, self.block_y, self.vector_load)
    }
}

const BLOCK_X_CHOICES: &[u32] = &[8, 16, 32];
const BLOCK_Y_CHOICES: &[u32] = &[4, 8, 16, 32];
const VECTOR_LOAD_CHOICES: &[u32] = &[1, 2, 4];

const FUSION_PARAMS: &[ParamBound] = &[
    ParamBound::DiscreteU32 {
        name: "block_x",
        values: BLOCK_X_CHOICES,
    },
    ParamBound::DiscreteU32 {
        name: "block_y",
        values: BLOCK_Y_CHOICES,
    },
    ParamBound::DiscreteU32 {
        name: "vector_load",
        values: VECTOR_LOAD_CHOICES,
    },
];

/// AutoTune view of this backend's fused pixel kernel.
///
/// `Implemented` is deliberate: the ladder only reaches `Compiled` once the
/// checked-in PTX is a real `nvcc` output, and `SyntheticOk` / `DeviceOk` once
/// the parity test below actually ran on this host.
pub fn candidate_spec() -> CandidateSpec {
    CandidateSpec {
        id: "cuda.pixel_fusion.fp32",
        algorithm_id: "pixel_stage_fusion",
        backend: Backend::Cuda,
        kernel_entry: PIXEL_FUSION_KERNEL,
        precision: Precision::Fp32,
        params: FUSION_PARAMS,
        max_shared_mem_bytes: 0,
        max_threads_per_group: 1024,
        status: VerificationStatus::Implemented,
    }
}

/// True for the checked-in placeholder, i.e. before `nvcc` produced the module.
pub fn ptx_is_placeholder(ptx: &str) -> bool {
    ptx.contains(PTX_PLACEHOLDER_MARKER)
}

/// Opens the fused-pixel module, refusing a placeholder image.
pub fn open_pixel_fusion() -> Result<Nvidia, CudaError> {
    if ptx_is_placeholder(PIXEL_FUSION_PTX) {
        return Err(CudaError::Unavailable(
            "pixel_fusion.ptx is a placeholder (run nvcc -ptx -fmad=false)",
        ));
    }
    Nvidia::open_ptx(PIXEL_FUSION_PTX)
}

/// Whether a real fused-pixel dispatch can run on this host right now.
pub fn device_available() -> bool {
    open_pixel_fusion().is_ok()
}

// ---------------------------------------------------------------------------
// NV-01: image / device architecture capability (never assume the newest SM)
// ---------------------------------------------------------------------------

/// One architecture `scripts/build_cuda_ptx.ps1` compiles for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaArchTarget {
    /// Marketing generation, for reports only.
    pub family: &'static str,
    /// `sm_XX` value (75 Turing, 80/86 Ampere, 89 Ada, 100+ Blackwell).
    pub sm: u32,
}

/// Every real architecture the build script emits. The image also carries
/// `compute_89` PTX, which a newer driver JITs forward onto Blackwell and later,
/// so an old card is never handed a cubin built for a newer SM revision.
pub const BUILD_ARCHES: &[CudaArchTarget] = &[
    CudaArchTarget {
        family: "Turing",
        sm: 75,
    },
    CudaArchTarget {
        family: "Ampere",
        sm: 80,
    },
    CudaArchTarget {
        family: "Ampere",
        sm: 86,
    },
    CudaArchTarget {
        family: "Ada",
        sm: 89,
    },
];

/// What the embedded PTX image itself declares.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PtxTargetInfo {
    /// `.version` (PTX ISA level).
    pub isa: Option<(u32, u32)>,
    /// `.target sm_XX`.
    pub target_sm: Option<u32>,
    /// `.address_size`.
    pub address_size: Option<u32>,
    /// True for the checked-in placeholder, which is never a usable image.
    pub placeholder: bool,
}

/// Reads `.version`, `.target` and `.address_size` out of a PTX header.
pub fn parse_ptx_target(ptx: &str) -> PtxTargetInfo {
    let isa = crate::cuda::ptx_isa(ptx);
    let target_sm = ptx
        .split(".target ")
        .nth(1)
        .and_then(|rest| rest.split(|c: char| c.is_whitespace() || c == ',').next())
        .and_then(|token| token.strip_prefix("sm_"))
        .and_then(|digits| digits.parse::<u32>().ok());
    let address_size = ptx
        .split(".address_size ")
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|token| token.parse::<u32>().ok());
    PtxTargetInfo {
        isa,
        target_sm,
        address_size,
        placeholder: ptx_is_placeholder(ptx),
    }
}

/// Target description of the image this build embeds.
pub fn ptx_target_info() -> PtxTargetInfo {
    parse_ptx_target(PIXEL_FUSION_PTX)
}

/// `sm_XX` integer for a `(major, minor)` compute capability: `(8, 9)` -> 89.
pub fn sm_number(compute_cap: (i32, i32)) -> u32 {
    (compute_cap.0.max(0) as u32) * 10 + compute_cap.1.max(0) as u32
}

/// Capability report for the fused pixel kernel on this host.
///
/// `None` on an observed field means "not known yet", never a guessed yes. A
/// fresh process learns the device's SM from the driver name at probe time; a
/// backend that already dispatched also fills `driver_version` and
/// `driver_max_isa` from its last [`Dispatch`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaArchSupport {
    /// Static description of the embedded image.
    pub image: PtxTargetInfo,
    /// Real SM revisions the build script covers.
    pub build_arches: &'static [CudaArchTarget],
    /// The kernel uses no tensor/matrix instructions, so an SM revision that is
    /// new enough for the PTX target is sufficient.
    pub uses_matrix_instructions: bool,
    /// `-fmad=false`: the kernel keeps the CPU reference's rounding.
    pub fmad_disabled: bool,
    /// Largest vector load the kernel issues (4 pixels / `uint4`).
    pub max_vector_load: u32,
    /// Alignment the `uint4`/`uint2` paths require; unaligned rows fall back to
    /// scalar loads, so this is an optimisation and not a correctness limit.
    pub vector_alignment_bytes: u32,
    /// The driver loaded the image (or its module was already cached).
    pub driver_available: bool,
    /// Device name and SM exactly as the driver reported them.
    pub device_label: Option<String>,
    pub device_compute_cap: Option<(i32, i32)>,
    pub driver_version: Option<i32>,
    /// Highest PTX ISA this driver can JIT.
    pub driver_max_isa: Option<(u32, u32)>,
    /// Whether the device's SM can run the image's `.target`.
    pub device_sm_sufficient: Option<bool>,
}

impl CudaArchSupport {
    /// True when a real dispatch is possible here.
    pub fn is_usable(&self) -> bool {
        self.refusal_reason().is_none()
    }

    /// First reason the kernel cannot run, if any.
    pub fn refusal_reason(&self) -> Option<&'static str> {
        if self.image.placeholder {
            return Some("pixel_fusion.ptx is a placeholder image");
        }
        if !self.driver_available {
            return Some("CUDA driver or the pixel_fusion module is unavailable");
        }
        if self.device_sm_sufficient == Some(false) {
            return Some("device SM is older than the PTX target (rebuild with an older compute_XX)");
        }
        None
    }
}

fn parse_sm_label(label: &str) -> Option<(i32, i32)> {
    let tail = label.rsplit("SM ").next()?;
    let (major, minor) = tail.split_once('.')?;
    Some((major.trim().parse().ok()?, minor.trim().parse().ok()?))
}

#[cfg(windows)]
fn device_label_of(gpu: &Nvidia) -> Option<String> {
    Some(gpu.device_label())
}

#[cfg(not(windows))]
fn device_label_of(_gpu: &Nvidia) -> Option<String> {
    None
}

/// Static capability report: the embedded image, the build matrix, and, when
/// the driver answers, the device's own SM. It opens the module, not a dispatch.
pub fn arch_support() -> CudaArchSupport {
    let image = ptx_target_info();
    let (driver_available, device_label, device_compute_cap) = match open_pixel_fusion() {
        Ok(gpu) => {
            let label = device_label_of(&gpu);
            let cap = label.as_deref().and_then(parse_sm_label);
            (true, label, cap)
        }
        Err(_) => (false, None, None),
    };
    let device_sm_sufficient = match (device_compute_cap, image.target_sm) {
        (Some(cap), Some(target)) => Some(sm_number(cap) >= target),
        _ => None,
    };
    CudaArchSupport {
        image,
        build_arches: BUILD_ARCHES,
        uses_matrix_instructions: false,
        fmad_disabled: true,
        max_vector_load: 4,
        vector_alignment_bytes: 16,
        driver_available,
        device_label,
        device_compute_cap,
        driver_version: None,
        driver_max_isa: None,
        device_sm_sufficient,
    }
}

/// Process-wide handle to the fused-pixel module.
///
/// Resident device buffers, pinned staging and the stream borrow a handle, so
/// they need a `'static` one. The context and module cache are process-wide in
/// [`crate::cuda`]; this only stores the cheap handle.
fn fusion_driver() -> Result<&'static Nvidia, CudaError> {
    static DRIVER: OnceLock<Nvidia> = OnceLock::new();
    if let Some(gpu) = DRIVER.get() {
        return Ok(gpu);
    }
    let gpu = open_pixel_fusion()?;
    let _ = DRIVER.set(gpu);
    DRIVER
        .get()
        .ok_or(CudaError::Unavailable("pixel_fusion driver handle"))
}

/// Encodes a fusion into the kernel's descriptor array plus the LUT blob.
///
/// Parameters are clamped here because `PixelOp::apply_pixel` clamps them
/// internally; the kernel never sees an out-of-range value. LUT tables are
/// appended in stage order and every offset is recorded absolutely, so a
/// `Lut3D` before a `Lut1D` stays 4-byte aligned (768 and `12 * size^3` bytes
/// are both multiples of four).
pub fn encode_stages(fusion: &PixelStageFusion) -> Result<(Vec<FusionOp>, Vec<u8>), ComputeError> {
    let stages = fusion.stages();
    if stages.is_empty() {
        return Err(ComputeError::EmptyPipeline);
    }
    if stages.len() > MAX_FUSED_STAGES {
        return Err(ComputeError::InvalidParameter(
            "pixel stage fusion supports at most 16 stages",
        ));
    }

    let mut ops = Vec::with_capacity(stages.len());
    let mut blob: Vec<u8> = Vec::new();
    for op in stages {
        op.validate()?;
        let encoded = match op {
            PixelOp::Brightness { delta } => FusionOp {
                kind: OP_BRIGHTNESS,
                p0: delta.clamp(-1.0, 1.0),
                ..FusionOp::default()
            },
            PixelOp::Whiten { strength } => FusionOp {
                kind: OP_WHITEN,
                p0: strength.clamp(0.0, 1.0),
                ..FusionOp::default()
            },
            PixelOp::Rosy { strength } => FusionOp {
                kind: OP_ROSY,
                p0: strength.clamp(0.0, 1.0),
                ..FusionOp::default()
            },
            PixelOp::Temperature { warmth, tint } => FusionOp {
                kind: OP_TEMPERATURE,
                p0: warmth.clamp(-1.0, 1.0),
                p1: tint.clamp(-1.0, 1.0),
                ..FusionOp::default()
            },
            PixelOp::Saturation { amount } => FusionOp {
                kind: OP_SATURATION,
                p0: amount.clamp(-1.0, 1.0),
                ..FusionOp::default()
            },
            PixelOp::Lut1D { r, g, b } => {
                let offset = blob.len();
                blob.extend_from_slice(r.as_slice());
                blob.extend_from_slice(g.as_slice());
                blob.extend_from_slice(b.as_slice());
                FusionOp {
                    kind: OP_LUT1D,
                    arg0: i32::try_from(offset).map_err(|_| {
                        ComputeError::InvalidParameter("LUT blob offset exceeds i32")
                    })?,
                    ..FusionOp::default()
                }
            }
            PixelOp::Lut3D { size, table } => {
                let offset = blob.len();
                if offset % 4 != 0 {
                    return Err(ComputeError::InvalidParameter(
                        "3D LUT table is not 4-byte aligned in the blob",
                    ));
                }
                for entry in table {
                    for channel in entry {
                        blob.extend_from_slice(&channel.to_le_bytes());
                    }
                }
                let float_offset = i32::try_from(offset / 4).map_err(|_| {
                    ComputeError::InvalidParameter("3D LUT offset exceeds i32")
                })?;
                FusionOp {
                    kind: OP_LUT3D,
                    arg0: float_offset,
                    arg1: i32::try_from(*size).map_err(|_| {
                        ComputeError::InvalidParameter("3D LUT size exceeds i32")
                    })?,
                    ..FusionOp::default()
                }
            }
        };
        ops.push(encoded);
    }

    // The kernel always receives a readable blob pointer; an unused blob still
    // has to be a legal upload.
    if blob.is_empty() {
        blob.resize(4, 0);
    }
    Ok((ops, blob))
}

/// Builds the kernel argument block for one image.
pub fn fusion_uniforms(
    width: u32,
    height: u32,
    vector_load: u32,
    ops: &[FusionOp],
) -> Result<FusionUniforms, ComputeError> {
    if ops.len() > MAX_FUSED_STAGES {
        return Err(ComputeError::InvalidParameter(
            "pixel stage fusion supports at most 16 stages",
        ));
    }
    let width = i32::try_from(width)
        .map_err(|_| ComputeError::InvalidParameter("image width exceeds i32"))?;
    let height = i32::try_from(height)
        .map_err(|_| ComputeError::InvalidParameter("image height exceeds i32"))?;
    let vec_load = i32::try_from(vector_load)
        .map_err(|_| ComputeError::InvalidParameter("vector_load exceeds i32"))?;
    let mut block = FusionUniforms {
        width,
        height,
        op_count: ops.len() as i32,
        vec_load,
        ops: [FusionOp::default(); MAX_FUSED_STAGES],
    };
    block.ops[..ops.len()].copy_from_slice(ops);
    Ok(block)
}

/// Maps a driver failure onto the backend-neutral error vocabulary.
fn map_cuda_error(error: CudaError) -> ComputeError {
    match error {
        CudaError::Unavailable(what) => ComputeError::BackendUnavailable(what),
        CudaError::Driver(call, _) => ComputeError::BackendUnavailable(call),
        CudaError::Refused(refusal) => ComputeError::InvalidImage(refusal),
    }
}

/// One real fused pass: upload source + LUT, launch, read back.
///
/// The three device buffers are the crate-wide named pool's exact-size group,
/// so a repeated preview of the same image size re-uses the allocation.
fn run_fusion(
    gpu: &Nvidia,
    uniforms: &FusionUniforms,
    lut_blob: &[u8],
    source: &[u8],
    config: FusionLaunchConfig,
) -> Result<(Vec<u8>, Dispatch), CudaError> {
    let bytes = source.len();
    if bytes == 0 || bytes % 4 != 0 {
        return Err(CudaError::Refused(Refusal::ShapeMismatch("fusion source")));
    }
    if lut_blob.is_empty() {
        return Err(CudaError::Refused(Refusal::ShapeMismatch("fusion LUT blob")));
    }
    let sizes = [bytes, lut_blob.len(), bytes];
    let (grid_x, grid_y) = config.grid(uniforms.width.max(0) as u32, uniforms.height.max(0) as u32);
    let block = (config.block_x, config.block_y);

    gpu.with_reusable_buffers(FUSION_POOL, &sizes[..], |buffers| {
        buffers.upload(0, source)?;
        buffers.upload(1, lut_blob)?;

        let mut source_arg = buffers.handle(0);
        let mut lut_arg = buffers.handle(1);
        let mut output_arg = buffers.handle(2);
        let mut block_arg = *uniforms;
        let mut params: [*mut c_void; 4] = [
            &mut source_arg as *mut u64 as *mut c_void,
            &mut lut_arg as *mut u64 as *mut c_void,
            &mut output_arg as *mut u64 as *mut c_void,
            &mut block_arg as *mut FusionUniforms as *mut c_void,
        ];

        let dispatch =
            buffers.launch(PIXEL_FUSION_KERNEL, (grid_x, grid_y), block, &mut params)?;
        let mut output = vec![0u8; bytes];
        buffers.download(2, &mut output)?;
        buffers.mark_consumed();
        Ok((output, dispatch))
    })
}

// ---------------------------------------------------------------------------
// NV-02 / NV-03: resident device + pinned + stream group, zero hot allocations
// ---------------------------------------------------------------------------

/// How many exact shapes stay resident (preview/export interleaving).
const RESIDENT_FUSION_SLOTS: usize = 2;

/// Host-observed phases of one async dispatch. Total wall time is measured by
/// the caller, so it also covers resident-group acquisition.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct FusionPhase {
    queue_submit_ns: u64,
    device_exec_ns: u64,
}

fn elapsed_ns(started: Instant) -> u64 {
    started.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

/// One shape's fully resident device + pinned + stream set.
///
/// Every handle is `'static` because the process-wide driver handle is; the CUDA
/// context is global and each driver call binds it on the calling thread.
struct ResidentFusion {
    // First so the stream is destroyed before the buffers it served.
    stream: Stream<'static>,
    source: DeviceBuffer<'static>,
    lut: DeviceBuffer<'static>,
    output: DeviceBuffer<'static>,
    upload: PinnedBuffer<'static>,
    lut_upload: PinnedBuffer<'static>,
    readback: PinnedBuffer<'static>,
    width: u32,
    height: u32,
    bytes: usize,
    lut_capacity: usize,
}

// SAFETY: the stream, pinned and device handles belong to the process-wide
// retained domain, not to the thread that allocated them. `CudaComputeBackend`
// serialises dispatches through `&mut self`, and every driver entry point binds
// that domain on the calling thread, so moving the group between host threads
// cannot race a launch or a free. Same argument as
// `native_infer::cuda_graph::replay::StaticGraph`.
unsafe impl Send for ResidentFusion {}

impl ResidentFusion {
    fn matches(&self, width: u32, height: u32, bytes: usize, lut_len: usize) -> bool {
        self.width == width
            && self.height == height
            && self.bytes == bytes
            && lut_len <= self.lut_capacity
    }

    fn device_bytes(&self) -> usize {
        self.bytes * 2 + self.lut_capacity
    }

    fn pinned_bytes(&self) -> usize {
        self.bytes * 2 + self.lut_capacity
    }
}

/// One exact chain shape's device-resident working set.
///
/// The four buffers persist between chains so a repeated chain allocates no
/// device memory and never sends an intermediate back to the host:
/// `[source, lut, out_a, out_b]`. Stage `n` writes `out_a`/`out_b`
/// alternately, and stage `n + 1` reads exactly the slot stage `n` wrote.
struct ResidentChain {
    stream: Stream<'static>,
    source: DeviceBuffer<'static>,
    lut: DeviceBuffer<'static>,
    out_a: DeviceBuffer<'static>,
    out_b: DeviceBuffer<'static>,
    image_bytes: usize,
    lut_bytes: usize,
    /// Staged host bytes for the next chain's first source upload.
    host_source: Vec<u8>,
    /// Staged host bytes for the next chain's LUT upload.
    host_lut: Vec<u8>,
}

// SAFETY: every handle belongs to the process-wide retained CUDA domain, not
// the allocating thread. `CudaComputeBackend` serialises chains through
// `&mut self`, and each driver call binds that domain on the calling thread.
unsafe impl Send for ResidentChain {}

impl ResidentChain {
    fn matches(&self, image_bytes: usize, lut_bytes: usize) -> bool {
        self.image_bytes == image_bytes && self.lut_bytes == lut_bytes
    }

    fn device_bytes(&self) -> usize {
        self.image_bytes * 3 + self.lut_bytes
    }

    fn pinned_bytes(&self) -> usize {
        self.host_source.capacity() + self.host_lut.capacity()
    }
}

/// Allocates one resident chain group. A missing pinned allocator or stream
/// surfaces as [`CudaError::Unavailable`].
fn build_resident_chain(
    gpu: &'static Nvidia,
    image_bytes: usize,
    lut_bytes: usize,
) -> Result<ResidentChain, CudaError> {
    let image_bytes = image_bytes.max(1);
    let lut_bytes = lut_bytes.max(1);
    Ok(ResidentChain {
        stream: gpu.create_stream()?,
        source: gpu.alloc_buffer(image_bytes)?,
        lut: gpu.alloc_buffer(lut_bytes)?,
        out_a: gpu.alloc_buffer(image_bytes)?,
        out_b: gpu.alloc_buffer(image_bytes)?,
        image_bytes,
        lut_bytes,
        host_source: vec![0u8; image_bytes],
        host_lut: vec![0u8; lut_bytes],
    })
}

/// All-pinned-allocation stats for the resident hot path.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaResidentStats {
    /// Exact shapes currently resident.
    pub resident_groups: usize,
    /// Resident groups ever built (each is a fresh device + pinned allocation).
    pub device_groups_allocated: u64,
    /// Dispatches served by an already-resident group.
    pub device_group_reuses: u64,
    /// Device bytes held by resident groups.
    pub device_buffer_bytes: usize,
    /// Pinned host bytes held by resident groups.
    pub pinned_bytes: usize,
    /// Dispatches that took the async pinned + stream path.
    pub async_dispatches: u64,
    /// Dispatches that kept the GPU but fell back to pageable staging because an
    /// async entry point was absent.
    pub sync_fallbacks: u64,
    pub last_h2d_bytes: u64,
    pub last_d2h_bytes: u64,
    pub last_queue_submit_ns: u64,
    pub last_device_exec_ns: u64,
    pub last_wall_ns: u64,
}

/// Allocates one resident group. A missing pinned allocator or stream surfaces
/// as [`CudaError::Unavailable`] so the caller keeps the synchronous device
/// path instead of treating it as a device failure.
fn build_resident(
    gpu: &'static Nvidia,
    width: u32,
    height: u32,
    lut_len: usize,
) -> Result<ResidentFusion, CudaError> {
    let bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(CudaError::Refused(Refusal::ValueOutOfRange("fusion image")))?;
    if bytes == 0 {
        return Err(CudaError::Refused(Refusal::ShapeMismatch("fusion source")));
    }
    let lut_capacity = lut_len.max(4);
    let source = gpu.alloc_buffer(bytes)?;
    let lut = gpu.alloc_buffer(lut_capacity)?;
    let output = gpu.alloc_buffer(bytes)?;
    let upload = gpu.alloc_pinned(bytes)?;
    let lut_upload = gpu.alloc_pinned(lut_capacity)?;
    let readback = gpu.alloc_pinned(bytes)?;
    let stream = gpu.create_stream()?;
    Ok(ResidentFusion {
        stream,
        source,
        lut,
        output,
        upload,
        lut_upload,
        readback,
        width,
        height,
        bytes,
        lut_capacity,
    })
}

/// One fused pass over a resident group: upload, launch and readback are queued
/// on one non-blocking stream and drained by a single `cuStreamSynchronize`.
fn run_fusion_resident(
    gpu: &'static Nvidia,
    resident: &mut ResidentFusion,
    uniforms: &FusionUniforms,
    lut_blob: &[u8],
    source: &[u8],
    config: FusionLaunchConfig,
) -> Result<(Vec<u8>, Dispatch, FusionPhase), CudaError> {
    let bytes = source.len();
    if bytes == 0 || bytes % 4 != 0 || bytes != resident.bytes {
        return Err(CudaError::Refused(Refusal::ShapeMismatch("fusion source")));
    }
    if lut_blob.is_empty() || lut_blob.len() > resident.lut_capacity {
        return Err(CudaError::Refused(Refusal::ShapeMismatch("fusion LUT blob")));
    }
    let (grid_x, grid_y) = config.grid(
        uniforms.width.max(0) as u32,
        uniforms.height.max(0) as u32,
    );

    let submit_started = Instant::now();

    // Pageable reads go through a pinned bounce buffer so the async copies use
    // the DMA path the driver documents.
    resident.upload.copy_from(source);
    resident.lut_upload.copy_from(lut_blob);
    gpu.upload_async(
        &resident.source,
        &resident.upload.as_slice()[..bytes],
        &resident.stream,
    )?;
    gpu.upload_async(
        &resident.lut,
        &resident.lut_upload.as_slice()[..lut_blob.len()],
        &resident.stream,
    )?;

    let mut source_arg = resident.source.handle();
    let mut lut_arg = resident.lut.handle();
    let mut output_arg = resident.output.handle();
    let mut block_arg = *uniforms;
    let mut params: [*mut c_void; 4] = [
        &mut source_arg as *mut u64 as *mut c_void,
        &mut lut_arg as *mut u64 as *mut c_void,
        &mut output_arg as *mut u64 as *mut c_void,
        &mut block_arg as *mut FusionUniforms as *mut c_void,
    ];
    let dispatch = gpu.launch_raw_stream(
        PIXEL_FUSION_KERNEL,
        (grid_x, grid_y),
        (config.block_x, config.block_y),
        &mut params,
        &resident.stream,
    )?;
    // The kernel wrote `resident.output` earlier on this stream, so the D2H is
    // ordered after it with no host wait in between.
    gpu.download_async(
        &resident.output,
        resident.readback.as_mut_slice(),
        &resident.stream,
    )?;
    let queue_submit_ns = elapsed_ns(submit_started);

    let sync_started = Instant::now();
    gpu.stream_sync(&resident.stream)?;
    let device_exec_ns = elapsed_ns(sync_started);

    let mut output = vec![0u8; bytes];
    resident.readback.copy_to(&mut output);
    Ok((
        output,
        dispatch,
        FusionPhase {
            queue_submit_ns,
            device_exec_ns,
        },
    ))
}

#[derive(Debug)]
struct StagingEntry {
    data: Vec<u8>,
    usage: BufferUsage,
}

/// CUDA [`ComputeBackend`] for the fused pixel-stage pipeline.
///
/// Construction never touches the driver: the module is opened on the first
/// [`ComputeBackend::dispatch_pixel_fusion`] (or [`Self::probe`]) call, so a
/// build without a GPU still constructs and reports `driver_ready: false`.
pub struct CudaComputeBackend {
    gpu: Option<Nvidia>,
    mode: ExecutionMode,
    config: FusionLaunchConfig,
    next_buffer_id: u64,
    next_pipeline_id: u64,
    staging: HashMap<BufferId, StagingEntry>,
    free_pool: Vec<Vec<u8>>,
    allocations: u64,
    reuses: u64,
    resident: Vec<ResidentFusion>,
    resident_chains: Vec<ResidentChain>,
    resident_allocations: u64,
    resident_reuses: u64,
    chain_groups_allocated: u64,
    chain_group_reuses: u64,
    async_dispatches: u64,
    sync_fallbacks: u64,
    pipelines: HashMap<PipelineKey, PipelineHandle>,
    cache_hits: u64,
    cache_misses: u64,
    last_timing: BackendTiming,
    last_dispatch: Option<Dispatch>,
    cpu_reference: CpuComputeBackend,
    /// Device context generation; bumped by device-loss rebuild. Handles and
    /// submission tokens issued under an older generation are refused.
    generation: DeviceGeneration,
    /// Number of submissions accepted by this backend instance.
    next_submission_id: u64,
    /// Leases for chain-pinned LUT/mask/intermediate resources.
    resident_registry: ResidentResourceRegistry,
    /// Last chain submission token, so a completed chain can release holders.
    chain_tokens: HashMap<u64, Vec<u64>>,
}

impl Default for CudaComputeBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl CudaComputeBackend {
    /// Strict backend: a missing device is an error, never a silent CPU run.
    pub fn new() -> Self {
        Self::with_config(FusionLaunchConfig::default())
    }

    /// Strict backend with an explicit AutoTune launch shape.
    pub fn with_config(config: FusionLaunchConfig) -> Self {
        Self {
            gpu: None,
            mode: ExecutionMode::Strict,
            config,
            next_buffer_id: 1,
            next_pipeline_id: 1,
            staging: HashMap::new(),
            free_pool: Vec::new(),
            allocations: 0,
            reuses: 0,
            resident: Vec::new(),
            resident_chains: Vec::new(),
            resident_allocations: 0,
            resident_reuses: 0,
            chain_groups_allocated: 0,
            chain_group_reuses: 0,
            async_dispatches: 0,
            sync_fallbacks: 0,
            pipelines: HashMap::new(),
            cache_hits: 0,
            cache_misses: 0,
            last_timing: BackendTiming::default(),
            last_dispatch: None,
            cpu_reference: CpuComputeBackend::new(),
            generation: DeviceGeneration::INITIAL,
            next_submission_id: 1,
            resident_registry: ResidentResourceRegistry::new(),
            chain_tokens: HashMap::new(),
        }
    }

    /// Selects [`ExecutionMode::Strict`] (default) or
    /// [`ExecutionMode::AutoFallback`]. A fallback dispatch runs the CPU
    /// reference and labels its receipt `Backend::Cpu`.
    pub fn with_mode(config: FusionLaunchConfig, mode: ExecutionMode) -> Self {
        let mut backend = Self::with_config(config);
        backend.mode = mode;
        backend
    }

    /// Launch shape currently used for dispatches.
    pub fn config(&self) -> FusionLaunchConfig {
        self.config
    }

    /// Replaces the launch shape (rejected values keep the old one).
    pub fn set_config(&mut self, config: FusionLaunchConfig) -> Result<(), ComputeError> {
        config.validate()?;
        self.config = config;
        Ok(())
    }

    /// Host-side timing of the most recent successful dispatch.
    pub fn last_timing(&self) -> BackendTiming {
        self.last_timing
    }

    /// Evidence of the most recent real launch, if one happened.
    pub fn last_dispatch(&self) -> Option<&Dispatch> {
        self.last_dispatch.as_ref()
    }

    /// Drops every idle host staging buffer. Resident device groups stay.
    pub fn trim_pool(&mut self) {
        self.free_pool.clear();
    }

    /// Drops every resident device + pinned + stream group.
    pub fn trim_resident(&mut self) {
        self.resident.clear();
    }

    /// Resident hot-path telemetry.
    pub fn resident_stats(&self) -> CudaResidentStats {
        CudaResidentStats {
            resident_groups: self.resident.len() + self.resident_chains.len(),
            device_groups_allocated: self.resident_allocations + self.chain_groups_allocated,
            device_group_reuses: self.resident_reuses + self.chain_group_reuses,
            device_buffer_bytes: self
                .resident
                .iter()
                .map(ResidentFusion::device_bytes)
                .chain(self.resident_chains.iter().map(ResidentChain::device_bytes))
                .sum(),
            pinned_bytes: self
                .resident
                .iter()
                .map(ResidentFusion::pinned_bytes)
                .chain(self.resident_chains.iter().map(ResidentChain::pinned_bytes))
                .sum(),
            async_dispatches: self.async_dispatches,
            sync_fallbacks: self.sync_fallbacks,
            last_h2d_bytes: self.last_timing.h2d_bytes,
            last_d2h_bytes: self.last_timing.d2h_bytes,
            last_queue_submit_ns: self.last_timing.queue_submit_ns,
            last_device_exec_ns: self.last_timing.device_exec_ns,
            last_wall_ns: self.last_timing.wall_ns,
        }
    }

    /// Architecture report, including the device SM from the last dispatch.
    pub fn arch_support(&self) -> CudaArchSupport {
        let mut support = crate::cuda_backend::arch_support();
        if let Some(dispatch) = self.last_dispatch.as_ref() {
            support.driver_available = true;
            support.driver_version = Some(dispatch.driver_version);
            support.driver_max_isa = Some(crate::cuda::driver_ptx_isa(dispatch.driver_version));
            support.device_compute_cap = Some(dispatch.compute_cap);
            support.device_sm_sufficient = support
                .image
                .target_sm
                .map(|target| sm_number(dispatch.compute_cap) >= target);
        }
        support
    }

    /// Makes `(width, height, ≤lut_len)` resident, evicting the least recently
    /// used group when both slots are taken. A hit allocates nothing.
    fn acquire_resident(
        &mut self,
        gpu: &'static Nvidia,
        width: u32,
        height: u32,
        lut_len: usize,
    ) -> Result<(), CudaError> {
        let bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(CudaError::Refused(Refusal::ValueOutOfRange("fusion image")))?;
        if let Some(index) = self
            .resident
            .iter()
            .position(|entry| entry.matches(width, height, bytes, lut_len))
        {
            let entry = self.resident.remove(index);
            self.resident.push(entry);
            self.resident_reuses += 1;
            return Ok(());
        }
        if self.resident.len() >= RESIDENT_FUSION_SLOTS {
            // Dropping the least recently used group frees its device, pinned
            // and stream resources before the new one is allocated.
            let _ = self.resident.remove(0);
        }
        let entry = build_resident(gpu, width, height, lut_len)?;
        self.resident.push(entry);
        self.resident_allocations += 1;
        Ok(())
    }

    /// Runs one fused pass on the device, preferring the resident async path.
    fn run_gpu(
        &mut self,
        uniforms: &FusionUniforms,
        lut_blob: &[u8],
        source: &[u8],
        config: FusionLaunchConfig,
    ) -> Result<(Vec<u8>, Dispatch, FusionPhase), CudaError> {
        let gpu = fusion_driver()?;
        let width = uniforms.width.max(0) as u32;
        let height = uniforms.height.max(0) as u32;
        match self.acquire_resident(gpu, width, height, lut_blob.len()) {
            Ok(()) => {
                let resident = self
                    .resident
                    .last_mut()
                    .ok_or(CudaError::Unavailable("resident fusion group"))?;
                let result =
                    run_fusion_resident(gpu, resident, uniforms, lut_blob, source, config)?;
                self.async_dispatches += 1;
                Ok(result)
            }
            Err(CudaError::Unavailable(_)) => {
                // Old driver: no pinned allocator, stream or async copy entry
                // points. Still a real device dispatch, just pageable staging.
                let (output, dispatch) = run_fusion(gpu, uniforms, lut_blob, source, config)?;
                self.sync_fallbacks += 1;
                Ok((output, dispatch, FusionPhase::default()))
            }
            Err(error) => Err(error),
        }
    }

    /// Opens the module on first use and remembers it.
    fn ensure_device(&mut self) -> Result<(), CudaError> {
        if self.gpu.is_none() {
            self.gpu = Some(open_pixel_fusion()?);
        }
        Ok(())
    }

    /// CPU reference run for [`ExecutionMode::AutoFallback`].
    fn fallback_pixel_fusion(
        &mut self,
        input: &Image,
        fusion: &PixelStageFusion,
        pipeline: PipelineHandle,
        error: CudaError,
    ) -> Result<(Image, ExecutionReceipt), ComputeError> {
        match self.mode {
            ExecutionMode::Strict => Err(map_cuda_error(error)),
            ExecutionMode::AutoFallback => {
                let (image, mut receipt) = self.cpu_reference.dispatch_pixel_fusion(input, fusion)?;
                receipt.pipeline = pipeline;
                receipt.backend = Backend::Cpu;
                Ok((image, receipt))
            }
        }
    }

    /// Real `cuCtxSynchronize` through the shared domain, where the driver
    /// layer exposes it. Every dispatch already ends in a blocking readback,
    /// so on other platforms there is nothing outstanding and `Ok(())` is the
    /// truthful answer.
    #[cfg(windows)]
    fn synchronize_device(&mut self) -> Result<(), ComputeError> {
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.suspend().map_err(map_cuda_error)?;
        }
        Ok(())
    }

    #[cfg(not(windows))]
    fn synchronize_device(&mut self) -> Result<(), ComputeError> {
        Ok(())
    }

    /// Resource owner stamped into the handles this backend accepts.
    fn resource_owner(&self) -> DeviceResourceOwner {
        DeviceResourceOwner::new(Backend::Cuda, 0)
    }

    /// Current device context generation.
    pub fn generation(&self) -> DeviceGeneration {
        self.generation
    }

    /// Self-describing handle for a buffer in this backend's staging pool.
    pub fn buffer_handle(&self, id: BufferId) -> Option<DeviceBufferHandle> {
        self.staging.get(&id).map(|entry| DeviceBufferHandle {
            id,
            owner: self.resource_owner(),
            byte_len: entry.data.len(),
            usage: entry.usage,
            generation: self.generation,
        })
    }

    /// Read-only view of the chain-resource lease registry.
    pub fn resident_registry(&self) -> &ResidentResourceRegistry {
        &self.resident_registry
    }

    /// Mutable view used to register LUT/mask/intermediate leases before a
    /// chain references them.
    pub fn resident_registry_mut(&mut self) -> &mut ResidentResourceRegistry {
        &mut self.resident_registry
    }

    /// Drops idle host staging buffers and idle resident device groups, then
    /// removes zero-holder resident leases. Work still queued is never
    /// disturbed; each `ResidentFusion` synchronises its stream on drop.
    /// Returns the number of idle groups + leases + pooled buffers released.
    pub fn reclaim_memory(&mut self) -> usize {
        let leases = self.resident_registry.reclaim_idle().len();
        let groups = self.resident.len() + self.resident_chains.len();
        let buffers = self.free_pool.len();
        self.resident.clear();
        self.resident_chains.clear();
        self.trim_pool();
        leases + groups + buffers
    }

    /// Rebuild after device loss: invalidate all generation-scoped handles and
    /// leases, drop stale device groups and reopen the module on the next use.
    pub fn rebuild_after_device_loss(&mut self) {
        self.generation.0 += 1;
        self.gpu = None;
        self.resident.clear();
        self.resident_chains.clear();
        self.chain_tokens.clear();
        self.last_dispatch = None;
        self.resident_registry = ResidentResourceRegistry::new();
    }

    /// Release the pinned leases a completed chain retained.
    fn release_chain_pins(&mut self, token: u64) {
        if let Some(pins) = self.chain_tokens.remove(&token) {
            self.resident_registry.release_holders_stale_ok(&pins);
        }
    }

    /// Makes `(image_bytes, lut_bytes)` device-resident, evicting the least
    /// recently used group when both slots are taken. A hit allocates nothing.
    fn acquire_resident_chain(
        &mut self,
        gpu: &'static Nvidia,
        image_bytes: usize,
        lut_bytes: usize,
    ) -> Result<(), CudaError> {
        if let Some(index) = self
            .resident_chains
            .iter()
            .position(|group| group.matches(image_bytes, lut_bytes))
        {
            let group = self.resident_chains.remove(index);
            self.resident_chains.push(group);
            self.chain_group_reuses += 1;
            return Ok(());
        }
        if self.resident_chains.len() >= RESIDENT_CHAIN_SLOTS {
            let _ = self.resident_chains.remove(0);
        }
        let group = build_resident_chain(gpu, image_bytes, lut_bytes)?;
        self.resident_chains.push(group);
        self.chain_groups_allocated += 1;
        Ok(())
    }
}

impl ComputeBackend for CudaComputeBackend {
    fn backend(&self) -> Backend {
        Backend::Cuda
    }

    fn probe(&self) -> DeviceProbe {
        let ready = open_pixel_fusion().is_ok();
        DeviceProbe {
            backend: Backend::Cuda,
            driver_ready: ready,
            kernel_compiled: ready,
            fp32: true,
            fp16: false,
            max_width: MAX_IMAGE_DIMENSION,
            max_height: MAX_IMAGE_DIMENSION,
        }
    }

    fn allocate_buffer(
        &mut self,
        byte_len: usize,
        usage: BufferUsage,
    ) -> Result<BufferId, ComputeError> {
        let best = self
            .free_pool
            .iter()
            .enumerate()
            .filter(|(_, buffer)| buffer.capacity() >= byte_len)
            .min_by_key(|(_, buffer)| buffer.capacity())
            .map(|(index, _)| index);

        let data = match best {
            Some(index) => {
                let mut buffer = self.free_pool.swap_remove(index);
                buffer.clear();
                buffer.resize(byte_len, 0);
                self.reuses += 1;
                buffer
            }
            None => {
                self.allocations += 1;
                vec![0u8; byte_len]
            }
        };

        let id = BufferId(self.next_buffer_id);
        self.next_buffer_id += 1;
        self.staging.insert(id, StagingEntry { data, usage });
        Ok(id)
    }

    fn release_buffer(&mut self, id: BufferId) -> Result<(), ComputeError> {
        let entry = self
            .staging
            .remove(&id)
            .ok_or(ComputeError::BufferNotFound(id))?;
        self.free_pool.push(entry.data);
        Ok(())
    }

    fn upload_buffer(&mut self, id: BufferId, data: &[u8]) -> Result<(), ComputeError> {
        let entry = self
            .staging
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
        let entry = self
            .staging
            .get(&id)
            .ok_or(ComputeError::BufferNotFound(id))?;
        Ok(entry.data.clone())
    }

    fn get_or_compile_pipeline(
        &mut self,
        fusion: &PixelStageFusion,
    ) -> Result<PipelineHandle, ComputeError> {
        if fusion.is_empty() {
            return Err(ComputeError::EmptyPipeline);
        }
        if fusion.len() > MAX_FUSED_STAGES {
            return Err(ComputeError::InvalidParameter(
                "pixel stage fusion supports at most 16 stages",
            ));
        }
        let key = fusion.pipeline_key();
        if let Some(&handle) = self.pipelines.get(&key) {
            self.cache_hits += 1;
            return Ok(handle);
        }
        self.cache_misses += 1;
        let handle = PipelineHandle(self.next_pipeline_id);
        self.next_pipeline_id += 1;
        self.pipelines.insert(key, handle);
        Ok(handle)
    }

    fn synchronize(&mut self) -> Result<(), ComputeError> {
        self.synchronize_device()
    }

    fn dispatch_pixel_fusion(
        &mut self,
        input: &Image,
        fusion: &PixelStageFusion,
    ) -> Result<(Image, ExecutionReceipt), ComputeError> {
        input.validate().map_err(ComputeError::InvalidImage)?;
        let pipeline = self.get_or_compile_pipeline(fusion)?;
        let config = self.config;
        config.validate()?;

        // Rebuilt per dispatch: `pipeline_key` hashes stage kinds, not values.
        let (ops, lut_blob) = encode_stages(fusion)?;
        if let Err(error) = self.ensure_device() {
            return self.fallback_pixel_fusion(input, fusion, pipeline, error);
        }
        let uniforms = fusion_uniforms(input.width, input.height, config.vector_load, &ops)?;

        let started = Instant::now();
        let (pixels, dispatch, phase) = self
            .run_gpu(&uniforms, &lut_blob, &input.pixels, config)
            .map_err(map_cuda_error)?;
        let wall_ns = elapsed_ns(started);

        let byte_len = input.pixels.len() as u64;
        self.last_timing = BackendTiming {
            queue_submit_ns: phase.queue_submit_ns,
            device_exec_ns: phase.device_exec_ns,
            wall_ns,
            h2d_bytes: byte_len + lut_blob.len() as u64,
            d2h_bytes: byte_len,
        };
        self.last_dispatch = Some(dispatch);

        let receipt = ExecutionReceipt {
            backend: Backend::Cuda,
            pipeline,
            fused_stages: fusion.len(),
            pixel_count: input.pixel_count(),
            memory_passes: 1,
            bytes_read: byte_len,
            bytes_written: byte_len,
        };
        Ok((
            Image {
                width: input.width,
                height: input.height,
                pixels,
            },
            receipt,
        ))
    }

    fn pool_stats(&self) -> BufferPoolStats {
        // Resident groups sit idle between dispatches and are reused by the
        // next exact-shape dispatch, so they are reported as pooled. Each group
        // owns three logical device buffers (source / LUT / destination).
        let resident_buffers = self.resident.len() * 3;
        let resident_bytes: usize = self.resident.iter().map(ResidentFusion::device_bytes).sum();
        BufferPoolStats {
            allocations: self.allocations + self.resident_allocations,
            reuses: self.reuses + self.resident_reuses,
            active_buffers: self.staging.len(),
            pooled_buffers: self.free_pool.len() + resident_buffers,
            pooled_bytes: self.free_pool.iter().map(Vec::capacity).sum::<usize>() + resident_bytes,
        }
    }

    fn pipeline_cache_stats(&self) -> PipelineCacheStats {
        PipelineCacheStats {
            hits: self.cache_hits,
            misses: self.cache_misses,
            cached_pipelines: self.pipelines.len(),
        }
    }

    fn dispatch_chain_buffer(
        &mut self,
        steps: &[ChainDispatchStep],
    ) -> Result<ChainDispatchReceipt, ComputeError> {
        if steps.is_empty() {
            return Err(ComputeError::EmptyPipeline);
        }

        // Strict never falls back to the CPU; AutoFallback still refuses to
        // attribute a host run to CUDA, so a missing module is an error here in
        // every mode. The router owns the optional fallback policy.
        let gpu = fusion_driver().map_err(map_cuda_error)?;

        let config = self.config;
        config.validate()?;
        let owner = self.resource_owner();

        // Validate the entire chain before touching the device, so a partially
        // invalid chain cannot leave a half-written intermediate buffer.
        let mut pinned: Vec<u64> = Vec::new();
        let mut fused_stages = 0usize;
        let mut pixel_count = 0usize;
        let mut read_bytes = 0u64;
        let mut write_bytes = 0u64;
        let mut encoded: Vec<(FusionUniforms, Vec<u8>)> = Vec::with_capacity(steps.len());
        for step in steps {
            if step.width == 0 || step.height == 0 {
                return Err(ComputeError::InvalidParameter(
                    "chain dispatch dimensions must be non-zero",
                ));
            }
            if step.fusion.is_empty() {
                return Err(ComputeError::EmptyPipeline);
            }
            for (handle, writable) in [(step.src, false), (step.dst, true)] {
                if handle.owner != owner {
                    return Err(ComputeError::InvalidParameter(
                        "chain buffer handle belongs to another device",
                    ));
                }
                if handle.generation != self.generation {
                    return Err(ComputeError::StaleSubmission(format!(
                        "chain buffer {} belongs to an older device generation",
                        handle.id.0
                    )));
                }
                let entry = self
                    .staging
                    .get(&handle.id)
                    .ok_or(ComputeError::BufferNotFound(handle.id))?;
                let expected = (step.width as usize)
                    .checked_mul(step.height as usize)
                    .and_then(|pixels| pixels.checked_mul(4))
                    .ok_or(ComputeError::InvalidParameter(
                        "chain dispatch byte length overflow",
                    ))?;
                if entry.data.len() != expected || handle.byte_len != expected {
                    return Err(ComputeError::BufferSizeMismatch {
                        expected,
                        actual: entry.data.len(),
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
            // Pin LUT/intermediate leases for the whole chain; they must stay
            // alive until the final stream synchronisation below.
            self.resident_registry.retain(&step.pinned)?;
            for id in &step.pinned {
                if !pinned.contains(id) {
                    pinned.push(*id);
                }
            }
            let (ops, lut_blob) = encode_stages(&step.fusion)?;
            encoded.push((
                fusion_uniforms(step.width, step.height, config.vector_load, &ops)?,
                lut_blob,
            ));
            let pixels = (step.width as usize) * (step.height as usize);
            pixel_count = pixel_count.saturating_add(pixels);
            fused_stages = fused_stages.saturating_add(step.fusion.len());
            read_bytes = read_bytes.saturating_add((pixels * 4) as u64);
            write_bytes = write_bytes.saturating_add((pixels * 4) as u64);
        }

        // A single fixed-shape device group carries the whole chain:
        // `[source, lut, out_a, out_b]`. Slots `out_a`/`out_b` alternate, so
        // stage `n + 1` reads exactly the pointer stage `n` wrote — the
        // intermediate never leaves the device and `d2h_bytes` stays zero.
        let max_lut = encoded
            .iter()
            .map(|(_, blob)| blob.len())
            .max()
            .unwrap_or(4)
            .max(1);
        // Size every image slot for the largest stage so a chain whose stages
        // differ in dimensions can never write past its device allocation.
        let image_bytes = steps
            .iter()
            .map(|step| step.src.byte_len)
            .max()
            .unwrap_or(4)
            .max(1);

        // A stage chains straight from the previous stage's output when it
        // consumes that exact buffer id; otherwise its source is seeded from
        // host staging (H2D only, never a readback). Snapshot the seeds before
        // the group is borrowed so the staging map and the group can coexist.
        let mut seeds: Vec<Option<Vec<u8>>> = Vec::with_capacity(steps.len());
        for (index, step) in steps.iter().enumerate() {
            let chained = index > 0 && steps[index - 1].dst.id == step.src.id;
            if chained {
                seeds.push(None);
            } else {
                let mut seed = self
                    .staging
                    .get(&step.src.id)
                    .map(|entry| entry.data.clone())
                    .ok_or(ComputeError::BufferNotFound(step.src.id))?;
                seed.resize(image_bytes, 0);
                seeds.push(Some(seed));
            }
        }

        // The group's stream is held for the whole chain: launches are queued
        // back to back and drained by one stream fence below, so a concurrent
        // chain can never observe a half-written intermediate.
        self.acquire_resident_chain(gpu, image_bytes, max_lut)
            .map_err(|error| {
                self.resident_registry.release_holders_stale_ok(&pinned);
                map_cuda_error(error)
            })?;

        let launches: Result<Option<Dispatch>, CudaError> = (|| {
            let group = self
                .resident_chains
                .last_mut()
                .ok_or(CudaError::Unavailable("resident chain group"))?;
            let mut last_dispatch: Option<Dispatch> = None;
            let mut previous_out_a: Option<bool> = None;
            for (index, (step, (uniforms, lut_blob))) in
                steps.iter().zip(encoded.iter()).enumerate()
            {
                // Copy the real blob into the reusable host slot and zero-pad
                // the tail; the kernel only reads offsets inside the real blob.
                let lut_len = lut_blob.len().min(group.lut_bytes);
                group.host_lut[..lut_len].copy_from_slice(&lut_blob[..lut_len]);
                group.host_lut[lut_len..].fill(0);
                gpu.upload_async(&group.lut, &group.host_lut, &group.stream)?;

                let source_ptr = match &seeds[index] {
                    Some(seed) => {
                        group.host_source.copy_from_slice(seed);
                        gpu.upload_async(&group.source, &group.host_source, &group.stream)?;
                        group.source.handle()
                    }
                    None => match previous_out_a {
                        Some(true) => group.out_a.handle(),
                        Some(false) => group.out_b.handle(),
                        None => group.source.handle(),
                    },
                };

                let output_is_a = index % 2 == 0;
                let mut source_arg = source_ptr;
                let mut lut_arg = group.lut.handle();
                let mut output_arg = if output_is_a {
                    group.out_a.handle()
                } else {
                    group.out_b.handle()
                };
                let mut block_arg = *uniforms;
                let mut params: [*mut c_void; 4] = [
                    &mut source_arg as *mut u64 as *mut c_void,
                    &mut lut_arg as *mut u64 as *mut c_void,
                    &mut output_arg as *mut u64 as *mut c_void,
                    &mut block_arg as *mut FusionUniforms as *mut c_void,
                ];
                let (grid_x, grid_y) = config.grid(step.width, step.height);
                let dispatch = gpu.launch_raw_stream(
                    PIXEL_FUSION_KERNEL,
                    (grid_x, grid_y),
                    (config.block_x, config.block_y),
                    &mut params,
                    &group.stream,
                )?;
                last_dispatch = Some(dispatch);
                previous_out_a = Some(output_is_a);
            }
            Ok(last_dispatch)
        })();

        match launches {
            Ok(last_dispatch) => {
                // One stream fence proves every queued stage has completed, so
                // the returned token truthfully means "done". No result was
                // read back: `d2h_bytes` and `readbacks` stay zero.
                let synced = match self.resident_chains.last() {
                    Some(group) => gpu.stream_sync(&group.stream),
                    None => Ok(()),
                };
                if let Err(error) = synced.map_err(map_cuda_error) {
                    self.resident_registry.release_holders_stale_ok(&pinned);
                    return Err(error);
                }
                if let Some(dispatch) = last_dispatch {
                    self.last_dispatch = Some(dispatch);
                }
                let submitted_at_ns = crate::compute_backend::process_rel_ns();
                let token = SubmissionToken::at_generation(
                    self.next_submission_id,
                    owner,
                    submitted_at_ns,
                    self.generation,
                );
                self.next_submission_id += 1;
                // Work completed at the context fence; release every lease
                // holder now.
                self.resident_registry.release_holders_stale_ok(&pinned);
                self.chain_tokens.insert(token.id, pinned);
                let token = Some(token);
                Ok(ChainDispatchReceipt {
                    backend: Backend::Cuda,
                    owner,
                    chain_len: steps.len(),
                    stages: steps.len(),
                    fused_stages,
                    pixel_count,
                    memory_passes: steps.len(),
                    bytes_read: read_bytes,
                    bytes_written: write_bytes,
                    d2h_bytes: 0,
                    readbacks: 0,
                    token,
                    fallback_reason: None,
                })
            }
            Err(error) => {
                self.resident_registry.release_holders_stale_ok(&pinned);
                Err(map_cuda_error(error))
            }
        }
    }

    fn rebuild_after_device_loss(&mut self) -> Result<(), ComputeError> {
        self.rebuild_after_device_loss();
        Ok(())
    }

    fn poll_submission(&self, token: SubmissionToken) -> SubmissionState {
        if token.owner != self.resource_owner() || token.generation != self.generation {
            return SubmissionState::Failed("submission token belongs to another device context".into());
        }
        if self.chain_tokens.contains_key(&token.id) {
            SubmissionState::Completed
        } else {
            SubmissionState::Failed(format!("unknown submission token {}", token.id))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute_backend::ResidentKind;

    fn synthetic_rgba8(width: u32, height: u32) -> Image {
        let boundary = [0u8, 1, 2, 63, 127, 128, 191, 253, 254, 255];
        let mut pixels = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                let index = (y * width + x) as usize;
                let (r, g, b, a) = if index < boundary.len() {
                    let v = boundary[index];
                    (
                        v,
                        255 - v,
                        v.wrapping_mul(37),
                        if index % 2 == 0 { 255 } else { 128 },
                    )
                } else {
                    (
                        ((x * 29 + y * 13) % 256) as u8,
                        ((x * 7 + y * 41 + 85) % 256) as u8,
                        ((x * 53 + y * 19 + 170) % 256) as u8,
                        ((index * 17) % 256) as u8,
                    )
                };
                pixels.extend_from_slice(&[r, g, b, a]);
            }
        }
        Image::new(width, height, pixels).expect("valid synthetic image")
    }

    fn s_curve_lut1d() -> PixelOp {
        let mut r = Box::new([0u8; 256]);
        let mut g = Box::new([0u8; 256]);
        let mut b = Box::new([0u8; 256]);
        for i in 0..256 {
            let x = i as f32 / 255.0;
            let s = x * x * (3.0 - 2.0 * x);
            r[i] = ((s * 1.04).min(1.0) * 255.0).round() as u8;
            g[i] = (s * 255.0).round() as u8;
            b[i] = ((s * 0.96) * 255.0).round() as u8;
        }
        PixelOp::Lut1D { r, g, b }
    }

    fn warm_lut3d(size: usize) -> PixelOp {
        let denom = (size - 1) as f32;
        let mut table = Vec::with_capacity(size * size * size);
        for bi in 0..size {
            for gi in 0..size {
                for ri in 0..size {
                    let r = ri as f32 / denom;
                    let g = gi as f32 / denom;
                    let b = bi as f32 / denom;
                    table.push([
                        (r * 1.05 + 0.02 * (1.0 - r)).clamp(0.0, 1.0),
                        g,
                        (b * 0.92).clamp(0.0, 1.0),
                    ]);
                }
            }
        }
        PixelOp::Lut3D { size, table }
    }

    fn portrait_chain() -> PixelStageFusion {
        PixelStageFusion::new()
            .with_stage(PixelOp::Brightness { delta: 0.08 })
            .unwrap()
            .with_stage(PixelOp::Whiten { strength: 0.65 })
            .unwrap()
            .with_stage(PixelOp::Rosy { strength: 0.45 })
            .unwrap()
            .with_stage(PixelOp::Temperature {
                warmth: 0.25,
                tint: -0.15,
            })
            .unwrap()
            .with_stage(PixelOp::Saturation { amount: 0.30 })
            .unwrap()
            .with_stage(s_curve_lut1d())
            .unwrap()
            .with_stage(warm_lut3d(9))
            .unwrap()
    }

    #[test]
    fn kernel_argument_block_matches_the_cuda_struct() {
        assert_eq!(std::mem::size_of::<FusionOp>(), 20);
        assert_eq!(std::mem::align_of::<FusionOp>(), 4);
        assert_eq!(std::mem::size_of::<FusionUniforms>(), 336);
        assert_eq!(std::mem::align_of::<FusionUniforms>(), 4);

        let (ops, _) = encode_stages(&portrait_chain()).unwrap();
        let uniform = fusion_uniforms(37, 23, 4, &ops).unwrap();
        assert_eq!((uniform.width, uniform.height), (37, 23));
        assert_eq!(uniform.op_count, 7);
        assert_eq!(uniform.vec_load, 4);
        assert_eq!(uniform.ops[0].kind, OP_BRIGHTNESS);
        assert_eq!(uniform.ops[6].kind, OP_LUT3D);
        assert_eq!(uniform.ops[6].arg1, 9);
    }

    #[test]
    fn encode_stages_clamps_parameters_and_rejects_bad_chains() {
        let (ops, blob) = encode_stages(
            &PixelStageFusion::from_stages(vec![
                PixelOp::Brightness { delta: 9.0 },
                PixelOp::Whiten { strength: -3.0 },
                PixelOp::Rosy { strength: 4.0 },
                PixelOp::Temperature {
                    warmth: -7.0,
                    tint: 7.0,
                },
                PixelOp::Saturation { amount: 5.0 },
            ])
            .unwrap(),
        )
        .unwrap();
        assert_eq!(ops[0].p0, 1.0);
        assert_eq!(ops[1].p0, 0.0);
        assert_eq!(ops[2].p0, 1.0);
        assert_eq!((ops[3].p0, ops[3].p1), (-1.0, 1.0));
        assert_eq!(ops[4].p0, 1.0);
        assert_eq!(blob.len(), 4, "an unused blob still uploads four bytes");

        assert_eq!(
            encode_stages(&PixelStageFusion::new()),
            Err(ComputeError::EmptyPipeline)
        );

        let too_deep: Vec<PixelOp> = (0..(MAX_FUSED_STAGES + 1))
            .map(|i| PixelOp::Brightness {
                delta: i as f32 * 0.01,
            })
            .collect();
        assert!(matches!(
            encode_stages(&PixelStageFusion::from_stages(too_deep).unwrap()),
            Err(ComputeError::InvalidParameter(_))
        ));
    }

    #[test]
    fn lut_tables_land_on_four_byte_offsets_in_stage_order() {
        let fusion = PixelStageFusion::from_stages(vec![
            warm_lut3d(3),
            s_curve_lut1d(),
            PixelOp::Brightness { delta: 0.1 },
            warm_lut3d(2),
        ])
        .unwrap();
        let (ops, blob) = encode_stages(&fusion).unwrap();
        assert_eq!(ops[0].kind, OP_LUT3D);
        assert_eq!(ops[0].arg0, 0);
        assert_eq!(ops[1].kind, OP_LUT1D);
        assert_eq!(ops[1].arg0, 3 * 27 * 4);
        assert_eq!(ops[2].kind, OP_BRIGHTNESS);
        assert_eq!(ops[3].kind, OP_LUT3D);
        assert_eq!(ops[3].arg0, 3 * 27 + 768 / 4);
        // 3*27 + 768/4 floats plus 3*8 floats, byte-exact.
        assert_eq!(blob.len(), 3 * 27 * 4 + 768 + 3 * 8 * 4);
        assert_eq!(blob.len() % 4, 0);
    }

    #[test]
    fn launch_config_rejects_unsupported_shapes() {
        assert!(FusionLaunchConfig::default().validate().is_ok());
        assert_eq!(
            FusionLaunchConfig {
                block_x: 12,
                ..FusionLaunchConfig::default()
            }
            .validate(),
            Err(ComputeError::InvalidParameter(
                "pixel fusion block_x must be 8, 16 or 32"
            ))
        );
        assert_eq!(
            FusionLaunchConfig {
                vector_load: 3,
                ..FusionLaunchConfig::default()
            }
            .validate(),
            Err(ComputeError::InvalidParameter(
                "pixel fusion vector_load must be 1, 2 or 4"
            ))
        );

        let config = FusionLaunchConfig {
            block_x: 32,
            block_y: 8,
            vector_load: 4,
        };
        assert!(config.validate().is_ok());
        assert_eq!(config.grid(37, 23), (1, 3));
        assert_eq!(config.grid(129, 1), (2, 1));
        assert_eq!(config.grid(0, 0), (1, 1));
    }

    #[test]
    fn candidate_spec_declares_the_tunable_parameter_space() {
        let spec = candidate_spec();
        assert_eq!(spec.backend, Backend::Cuda);
        assert_eq!(spec.kernel_entry, PIXEL_FUSION_KERNEL);
        assert_eq!(spec.params.len(), 3);
        let block_x = &spec.params[0];
        assert_eq!(block_x.name(), "block_x");
        assert!(block_x.accepts_u32(16));
        assert!(!block_x.accepts_u32(24));
        assert!(spec.fits_budget(&crate::autotune::ResourceBudget::desktop_default()));
    }

    #[test]
    fn staging_pool_reuses_buffers_and_pipelines_cache_by_topology() {
        let mut backend = CudaComputeBackend::new();
        let fusion = portrait_chain();

        let first = backend.get_or_compile_pipeline(&fusion).unwrap();
        let second = backend.get_or_compile_pipeline(&fusion).unwrap();
        assert_eq!(first, second);
        let stats = backend.pipeline_cache_stats();
        assert_eq!((stats.misses, stats.hits, stats.cached_pipelines), (1, 1, 1));

        let id = backend
            .allocate_buffer(64, BufferUsage::StorageWrite)
            .unwrap();
        backend.upload_buffer(id, &[7u8; 64]).unwrap();
        assert_eq!(backend.download_buffer(id).unwrap(), vec![7u8; 64]);
        assert_eq!(
            backend.upload_buffer(id, &[0u8; 63]),
            Err(ComputeError::BufferSizeMismatch {
                expected: 64,
                actual: 63,
            })
        );
        backend.release_buffer(id).unwrap();
        assert_eq!(backend.pool_stats().pooled_buffers, 1);

        let again = backend
            .allocate_buffer(32, BufferUsage::StorageRead)
            .unwrap();
        assert_eq!(backend.pool_stats().reuses, 1);
        assert_eq!(again, BufferId(2));
        backend.trim_pool();
        assert_eq!(backend.pool_stats().pooled_buffers, 0);
    }

    #[test]
    fn strict_mode_never_reports_a_cpu_run_as_cuda() {
        if device_available() {
            return; // the negative case only exists without a device
        }
        let mut backend = CudaComputeBackend::new();
        let image = synthetic_rgba8(9, 7);
        match backend.dispatch_pixel_fusion(&image, &portrait_chain()) {
            Err(ComputeError::BackendUnavailable(_)) => {}
            other => panic!("strict dispatch must refuse without a device, got {other:?}"),
        }
        assert!(backend.last_dispatch().is_none());
        assert!(!backend.probe().is_ready());
    }

    #[test]
    fn auto_fallback_labels_the_receipt_as_cpu() {
        if device_available() {
            return;
        }
        let mut backend =
            CudaComputeBackend::with_mode(FusionLaunchConfig::default(), ExecutionMode::AutoFallback);
        let image = synthetic_rgba8(9, 7);
        let fusion = portrait_chain();
        let (fused, receipt) = backend.dispatch_pixel_fusion(&image, &fusion).unwrap();
        assert_eq!(receipt.backend, Backend::Cpu);
        assert!(backend.last_dispatch().is_none());
        assert_eq!(
            fused.pixels,
            fusion.execute_fused(&image).unwrap().pixels,
            "the fallback must be the verified CPU reference"
        );
    }

    #[test]
    fn gpu_fusion_matches_the_cpu_reference_pixel_for_pixel() {
        if !device_available() {
            return; // documented: no driver, or the PTX image is still a placeholder
        }
        let fusion = portrait_chain();
        let mut backend = CudaComputeBackend::new();
        for (width, height) in [(1, 1), (3, 5), (16, 16), (17, 19), (64, 37)] {
            let image = synthetic_rgba8(width, height);
            let reference = fusion.execute_fused(&image).expect("cpu fused");
            let (fused, receipt) = backend
                .dispatch_pixel_fusion(&image, &fusion)
                .expect("cuda fused dispatch");
            assert_eq!(receipt.backend, Backend::Cuda);
            assert_eq!(receipt.fused_stages, 7);
            assert_eq!(receipt.memory_passes, 1);
            assert_eq!(receipt.pixel_count, (width * height) as usize);
            assert!(backend.last_dispatch().is_some());

            for (index, (got, want)) in fused
                .pixels
                .chunks_exact(4)
                .zip(reference.pixels.chunks_exact(4))
                .enumerate()
            {
                assert_eq!(got[3], want[3], "alpha differs at pixel {index}");
                for channel in 0..3 {
                    let delta = (got[channel] as i32 - want[channel] as i32).abs();
                    assert!(
                        delta <= 1,
                        "channel {channel} at pixel {index} differs by {delta}: {} vs {} for {width}x{height}",
                        got[channel],
                        want[channel]
                    );
                }
            }
        }
    }

    #[test]
    fn ptx_target_info_reads_the_declared_header() {
        let parsed = parse_ptx_target(
            ".version 8.0\n.target sm_80, texmode_unified\n.address_size 64\n",
        );
        assert_eq!(parsed.isa, Some((8, 0)));
        assert_eq!(parsed.target_sm, Some(80));
        assert_eq!(parsed.address_size, Some(64));
        assert!(!parsed.placeholder);

        // The checked-in image must be a real nvcc output with a target. A
        // placeholder or a header without `.target` makes the capability probe
        // say so instead of assuming a device can run it.
        let embedded = ptx_target_info();
        assert!(!embedded.placeholder, "checked-in PTX is a placeholder");
        assert!(embedded.isa.is_some(), "checked-in PTX has no .version");
        assert!(
            embedded.target_sm.is_some(),
            "checked-in PTX has no .target sm_XX"
        );
    }

    #[test]
    fn arch_support_never_assumes_matrix_instructions() {
        let support = arch_support();
        assert!(!support.uses_matrix_instructions);
        assert!(support.fmad_disabled);
        assert_eq!(support.max_vector_load, 4);
        assert_eq!(support.vector_alignment_bytes, 16);
        assert_eq!(support.build_arches.len(), 4);
        assert!(support.build_arches.iter().any(|arch| arch.sm == 75));
        assert!(support.build_arches.iter().any(|arch| arch.sm == 89));
        assert_eq!(sm_number((8, 9)), 89);
        assert_eq!(sm_number((10, 0)), 100);
        assert_eq!(parse_sm_label("NVIDIA GeForce RTX 4090 · SM 8.9"), Some((8, 9)));
        assert_eq!(parse_sm_label("no compute capability here"), None);
        // A device older than the PTX target is refused, never rounded up.
        assert!(sm_number((7, 5)) >= 75);
        assert!(sm_number((6, 1)) < 75);

        if !support.driver_available {
            assert_eq!(
                support.refusal_reason(),
                Some("CUDA driver or the pixel_fusion module is unavailable")
            );
            assert!(!support.is_usable());
        }
    }

    #[test]
    fn vector_load_indexing_covers_every_pixel_exactly_once() {
        // Mirrors `pixel_fusion_kernel` exactly: vec == 4 takes the `uint4`
        // path only when the 16-byte window fits and is aligned, otherwise the
        // scalar loop; vec == 2 only when an 8-byte window fits and is aligned.
        for (width, height) in [(1u32, 1u32), (17, 19), (63, 37), (16, 16), (64, 37)] {
            for vector_load in [1u32, 2, 4] {
                let config = FusionLaunchConfig {
                    block_x: 8,
                    block_y: 8,
                    vector_load,
                };
                let (grid_x, grid_y) = config.grid(width, height);
                let mut hits = vec![0u32; (width * height) as usize];
                for by in 0..grid_y {
                    for bx in 0..grid_x {
                        for ty in 0..config.block_y {
                            for tx in 0..config.block_x {
                                let x0 = ((bx * config.block_x + tx) * vector_load) as i32;
                                let y = (by * config.block_y + ty) as i32;
                                if y >= height as i32 || x0 >= width as i32 {
                                    continue;
                                }
                                let row = y * width as i32;
                                if vector_load == 4 && x0 + 4 <= width as i32 && ((row + x0) & 3) == 0
                                {
                                    for k in 0..4 {
                                        hits[(row + x0 + k) as usize] += 1;
                                    }
                                    continue;
                                }
                                if vector_load == 2 && x0 + 2 <= width as i32 && ((row + x0) & 1) == 0
                                {
                                    for k in 0..2 {
                                        hits[(row + x0 + k) as usize] += 1;
                                    }
                                    continue;
                                }
                                for k in 0..vector_load as i32 {
                                    let x = x0 + k;
                                    if x >= width as i32 {
                                        break;
                                    }
                                    hits[(row + x) as usize] += 1;
                                }
                            }
                        }
                    }
                }
                assert!(
                    hits.iter().all(|&count| count == 1),
                    "{width}x{height} vec_load={vector_load} left a gap or a double write"
                );
            }
        }
    }

    #[test]
    fn resident_stats_start_empty() {
        let backend = CudaComputeBackend::new();
        let stats = backend.resident_stats();
        assert_eq!(stats.resident_groups, 0);
        assert_eq!(stats.device_groups_allocated, 0);
        assert_eq!(stats.async_dispatches, 0);
        assert_eq!(backend.pool_stats().pooled_buffers, 0);
    }

    fn chain_fusion() -> PixelStageFusion {
        PixelStageFusion::new()
            .with_stage(PixelOp::Brightness { delta: 0.1 })
            .unwrap()
            .with_stage(PixelOp::Saturation { amount: 0.2 })
            .unwrap()
    }

    fn chain_step(backend: &mut CudaComputeBackend, src: BufferId, dst: BufferId) -> ChainDispatchStep {
        let width = 4;
        let height = 4;
        ChainDispatchStep::new(
            backend.buffer_handle(src).unwrap(),
            backend.buffer_handle(dst).unwrap(),
            width,
            height,
            chain_fusion(),
        )
    }

    #[test]
    fn chain_buffer_reports_zero_readbacks() {
        if !device_available() {
            return;
        }
        let mut backend = CudaComputeBackend::new();
        let bytes = 4 * 4 * 4;
        let a = backend.allocate_buffer(bytes, BufferUsage::StorageReadWrite).unwrap();
        let b = backend.allocate_buffer(bytes, BufferUsage::StorageReadWrite).unwrap();
        let c = backend.allocate_buffer(bytes, BufferUsage::StorageReadWrite).unwrap();
        backend.upload_buffer(a, &[64u8; 64]).unwrap();

        let owner = DeviceResourceOwner::new(Backend::Cuda, 0);
        let lease = backend
            .resident_registry_mut()
            .register(ResidentKind::Lut, owner, 64);
        let steps = vec![
            chain_step(&mut backend, a, b).with_pinned(vec![lease]),
            chain_step(&mut backend, b, c),
        ];
        let receipt = backend.dispatch_chain_buffer(&steps).expect("resident chain");
        assert_eq!(receipt.backend, Backend::Cuda);
        assert_eq!(receipt.owner, DeviceResourceOwner::new(Backend::Cuda, 0));
        assert_eq!(receipt.stages, 2);
        assert_eq!(receipt.fused_stages, 4);
        assert_eq!(receipt.pixel_count, 32);
        assert_eq!(receipt.readbacks, 0);
        assert_eq!(receipt.d2h_bytes, 0);
        assert!(receipt.stayed_resident());
        assert!(receipt.token.is_some());

        let token = receipt.token.unwrap();
        assert_eq!(backend.poll_submission(token), SubmissionState::Completed);
        // The chain held the lease across the context fence and released it on
        // completion; releasing the recorded pins again is a harmless no-op.
        assert!(backend.resident_registry().can_reclaim(lease));
        backend.release_chain_pins(token.id);
        assert!(backend.resident_registry().can_reclaim(lease));
    }

    #[test]
    fn chain_buffer_keeps_intermediates_on_the_device() {
        if !device_available() {
            return;
        }
        let mut backend = CudaComputeBackend::new();
        // A shape distinct from the other device test, so the two tests never
        // share one named chain group and clobber each other's intermediates.
        let (width, height) = (5u32, 3u32);
        let bytes = (width as usize) * (height as usize) * 4;
        let a = backend.allocate_buffer(bytes, BufferUsage::StorageReadWrite).unwrap();
        let b = backend.allocate_buffer(bytes, BufferUsage::StorageReadWrite).unwrap();
        let c = backend.allocate_buffer(bytes, BufferUsage::StorageReadWrite).unwrap();
        let image = synthetic_rgba8(width, height);
        backend.upload_buffer(a, &image.pixels).unwrap();

        let fusion = portrait_chain();
        let steps = vec![
            ChainDispatchStep::new(
                backend.buffer_handle(a).unwrap(),
                backend.buffer_handle(b).unwrap(),
                width,
                height,
                fusion.clone(),
            ),
            ChainDispatchStep::new(
                backend.buffer_handle(b).unwrap(),
                backend.buffer_handle(c).unwrap(),
                width,
                height,
                fusion.clone(),
            ),
        ];
        let receipt = backend.dispatch_chain_buffer(&steps).expect("resident chain");
        assert_eq!(receipt.readbacks, 0);
        assert_eq!(receipt.d2h_bytes, 0);
        assert!(receipt.stayed_resident());

        // Verification only: read the final *resident* output slot back. This
        // happens after the chain and is not part of its receipt. Stage 0 wrote
        // `out_a`, stage 1 wrote `out_b`, so the chain result lives in `out_b`.
        let gpu = fusion_driver().expect("driver");
        let mut out = vec![0u8; bytes];
        {
            let group = backend
                .resident_chains
                .last()
                .expect("resident chain group");
            gpu.download_buffer(&group.out_b, &mut out)
                .expect("read resident output");
        }

        let once = fusion.execute_fused(&image).expect("cpu pass 1");
        let twice = fusion.execute_fused(&once).expect("cpu pass 2");
        for (index, (got, want)) in out
            .chunks_exact(4)
            .zip(twice.pixels.chunks_exact(4))
            .enumerate()
        {
            assert_eq!(got[3], want[3], "alpha differs at pixel {index}");
            for channel in 0..3 {
                let delta = (got[channel] as i32 - want[channel] as i32).abs();
                assert!(
                    delta <= 2,
                    "channel {channel} at pixel {index} differs by {delta}: {} vs {}",
                    got[channel],
                    want[channel]
                );
            }
        }
    }

    #[test]
    fn chain_buffer_validates_owner_generation_and_shape() {
        let mut backend = CudaComputeBackend::new();
        let bytes = 4 * 4 * 4;
        let a = backend.allocate_buffer(bytes, BufferUsage::StorageReadWrite).unwrap();
        let b = backend.allocate_buffer(bytes, BufferUsage::StorageReadWrite).unwrap();
        let mut steps = vec![chain_step(&mut backend, a, b)];

        if device_available() {
            // Wrong owner is rejected before any device work.
            let mut wrong = steps[0].clone();
            wrong.src.owner = DeviceResourceOwner::new(Backend::Cpu, 0);
            assert!(matches!(
                backend.dispatch_chain_buffer(&[wrong]),
                Err(ComputeError::InvalidParameter(_))
            ));
            // Stale generation is refused with a typed error.
            let mut stale = steps[0].clone();
            stale.src.generation = DeviceGeneration(0);
            assert!(matches!(
                backend.dispatch_chain_buffer(&[stale]),
                Err(ComputeError::StaleSubmission(_))
            ));
        }

        // A zero-dimension step is refused even without a device.
        steps[0].width = 0;
        let err = backend.dispatch_chain_buffer(&steps).unwrap_err();
        if device_available() {
            assert!(matches!(err, ComputeError::InvalidParameter(_)));
        }
        // Without a driver, Strict never runs the CPU reference.
        if !device_available() {
            assert!(matches!(err, ComputeError::BackendUnavailable(_)));
        }
    }

    #[test]
    fn strict_chain_never_reports_a_cpu_run_as_cuda() {
        if device_available() {
            return;
        }
        let mut backend = CudaComputeBackend::new();
        let bytes = 4 * 4 * 4;
        let a = backend.allocate_buffer(bytes, BufferUsage::StorageReadWrite).unwrap();
        let b = backend.allocate_buffer(bytes, BufferUsage::StorageReadWrite).unwrap();
        let steps = vec![chain_step(&mut backend, a, b)];
        assert!(matches!(
            backend.dispatch_chain_buffer(&steps),
            Err(ComputeError::BackendUnavailable(_))
        ));
        assert!(backend.last_dispatch().is_none());
    }

    #[test]
    fn reclaim_memory_and_device_loss_invalidate_state() {
        let mut backend = CudaComputeBackend::new();
        let id = backend.allocate_buffer(64, BufferUsage::StorageRead).unwrap();
        backend.release_buffer(id).unwrap();
        let owner = DeviceResourceOwner::new(Backend::Cuda, 0);
        let lease = backend
            .resident_registry_mut()
            .register(ResidentKind::Intermediate, owner, 64);
        assert!(backend.reclaim_memory() >= 2);
        assert_eq!(backend.pool_stats().pooled_buffers, 0);
        assert_eq!(backend.resident_registry().lease_count(), 0);

        let old = backend.generation();
        backend.rebuild_after_device_loss();
        assert_eq!(backend.generation().0, old.0 + 1);
        assert!(matches!(
            backend.poll_submission(SubmissionToken::new(1, owner, 0)),
            SubmissionState::Failed(_)
        ));
        let _ = lease;
    }

    #[test]
    fn vector_load_paths_match_cpu_on_unaligned_widths() {
        if !device_available() {
            return; // documented: no driver, or the PTX image is still a placeholder
        }
        let fusion = portrait_chain();
        // Widths that are not a multiple of 4 or 2 leave the `uint4`/`uint2`
        // windows misaligned for most rows, exercising the scalar fallback.
        for (width, height) in [(17u32, 19u32), (63, 37)] {
            let image = synthetic_rgba8(width, height);
            let reference = fusion.execute_fused(&image).expect("cpu fused");
            let mut baseline: Option<Vec<u8>> = None;
            for vector_load in [1u32, 2, 4] {
                let config = FusionLaunchConfig {
                    block_x: 16,
                    block_y: 16,
                    vector_load,
                };
                let mut backend = CudaComputeBackend::with_config(config);
                let (fused, receipt) = backend
                    .dispatch_pixel_fusion(&image, &fusion)
                    .expect("cuda fused dispatch");
                assert_eq!(receipt.backend, Backend::Cuda);
                assert_eq!(receipt.pixel_count, (width * height) as usize);

                for (index, (got, want)) in fused
                    .pixels
                    .chunks_exact(4)
                    .zip(reference.pixels.chunks_exact(4))
                    .enumerate()
                {
                    assert_eq!(
                        got[3], want[3],
                        "alpha differs at pixel {index} for {width}x{height} vec_load={vector_load}"
                    );
                    for channel in 0..3 {
                        let delta = (got[channel] as i32 - want[channel] as i32).abs();
                        assert!(
                            delta <= 1,
                            "channel {channel} at pixel {index} differs by {delta}: {} vs {} \
                             for {width}x{height} vec_load={vector_load}",
                            got[channel],
                            want[channel]
                        );
                    }
                }
                // Alpha is carried through untouched by every path.
                for (got, source) in fused
                    .pixels
                    .chunks_exact(4)
                    .zip(image.pixels.chunks_exact(4))
                {
                    assert_eq!(got[3], source[3], "kernel changed alpha");
                }
                if let Some(expected) = baseline.as_ref() {
                    assert_eq!(
                        &fused.pixels, expected,
                        "vec_load={vector_load} changed pixels at {width}x{height}"
                    );
                } else {
                    baseline = Some(fused.pixels);
                }
            }
        }
    }
}
