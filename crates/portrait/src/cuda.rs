//! NVIDIA execution path for the P15 `FacialSmoothProcessV2` pixel law.
//!
//! The PTX in `native/cuda/` is the recovered source-order translation compiled
//! with `-fmad=false`. It is JIT-compiled by the installed driver through the
//! CUDA driver API, which is loaded dynamically: this crate links no CUDA
//! import library and gains no dependency.
//!
//! Inputs are the same live-job inputs the CPU lane needs. A missing driver,
//! an unloadable kernel, a short buffer or a non-square ROI is a typed refusal.
//! Producing pixels on the CPU is never reported as GPU success: [`Dispatch`]
//! names the kernel and geometry that actually ran.
//!
//! Two host-side audits sit in front of the driver:
//!
//! * **E01** — [`audit_ptx`] compares the image's `.version`, `.target sm_XX`
//!   and `.address_size` with the driver's `cuDriverGetVersion` and the device's
//!   compute capability, so a too-new image is a named refusal instead of the
//!   driver's opaque `CUresult 222`. Re-stamping the header is bounded by the
//!   ISA floor the image's own `.target` implies ([`isa_floor_for_sm`]).
//! * **E02** — [`Event`] plus the stream-aware pending bookkeeping let a replay
//!   on a non-blocking stream be drained by `cuStreamSynchronize` on that
//!   stream rather than a process-wide `cuCtxSynchronize`.

use crate::kernels::facial_smooth as cpu;
use crate::{Image, Refusal};

/// Recovered kernel entry points, in job order.
pub const COMPOSITE: &str = "p15_facial_smooth_composite_kernel";
/// Byte-input twin of [`Self::COMPOSITE`]: same alpha law, same per-channel
/// expression, same float RGBA output, but the five inputs are the caller's own
/// `u8` buffers expanded in-register. See `composite_u8`.
pub const COMPOSITE_U8: &str = "p15_facial_smooth_composite_u8_kernel";
pub const SURFACE: &str = "p15_surface_pass_kernel";
pub const GAUSS: &str = "p15_gauss_pass_kernel";
pub const BOX_BLUR: &str = "p15_box_blur_kernel";

const PTX: &str = include_str!("../native/cuda/p15_facial_smooth.ptx");

/// The vendor gate value the adapter refuses to guess.
pub const GATE: f32 = 0.001;

/// 88-byte kernel argument block, field-for-field with
/// `P15FacialSmoothUniforms` in `native/cuda/p15_facial_smooth_public.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Uniforms {
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub pf: u32,
    pub pf_value: f32,
    pub gate: f32,
    pub legal_alpha: f32,
    pub dark_circle_alpha: f32,
    pub diff_factor: f32,
    pub diff_factor2: f32,
    pub color_threshold_factor: f32,
    pub mix_alpha: f32,
    pub diff_min_threshold: f32,
    pub diff_max_threshold: f32,
    pub high_frequency_min_threshold: f32,
    pub high_frequency_max_threshold: f32,
    pub surface_radius: f32,
    pub surface_threshold: f32,
    pub gauss_offset: f32,
    pub roi_size: u32,
    pub algo_type: u32,
    pub box_blur_stage: u32,
}

impl Uniforms {
    /// Builds the block for one square ROI job from the CPU lane's uniforms.
    ///
    /// Only `SurfaceBlurBasic` (algo 0) is recovered, so `algo_type` is 0. The
    /// blur-pass fields stay zero until a caller sets them for `SURFACE`,
    /// `GAUSS` or `BOX_BLUR`; the composite kernel does not read them.
    pub fn new(width: u32, height: u32, pf: u32, pf_value: f32, uniforms: &cpu::Uniforms) -> Self {
        Self {
            width,
            height,
            stride: width,
            pf,
            pf_value,
            gate: GATE,
            legal_alpha: uniforms.legal_alpha,
            dark_circle_alpha: uniforms.dark_circle_alpha,
            diff_factor: uniforms.diff_factor,
            diff_factor2: uniforms.diff_factor2,
            color_threshold_factor: uniforms.color_threshold_factor,
            mix_alpha: uniforms.mix_alpha,
            diff_min_threshold: uniforms.diff_min_threshold,
            diff_max_threshold: uniforms.diff_max_threshold,
            high_frequency_min_threshold: uniforms.high_freq_min_threshold,
            high_frequency_max_threshold: uniforms.high_freq_max_threshold,
            surface_radius: 0.0,
            surface_threshold: 0.0,
            gauss_offset: 0.0,
            roi_size: width,
            algo_type: 0,
            box_blur_stage: 0,
        }
    }

    /// Mirrors `p15_validate_launch` minus the texture/GL-state half, which the
    /// caller proves by supplying the buffers.
    pub fn validate(&self) -> Result<(), Refusal> {
        let finite = [
            self.pf_value,
            self.surface_radius,
            self.surface_threshold,
            self.gauss_offset,
            self.legal_alpha,
            self.dark_circle_alpha,
            self.diff_factor,
            self.diff_factor2,
            self.color_threshold_factor,
            self.mix_alpha,
            self.diff_min_threshold,
            self.diff_max_threshold,
            self.high_frequency_min_threshold,
            self.high_frequency_max_threshold,
        ]
        .iter()
        .all(|value| value.is_finite());
        if !finite
            || self.diff_min_threshold > self.diff_max_threshold
            || self.high_frequency_min_threshold > self.high_frequency_max_threshold
        {
            return Err(Refusal::ValueOutOfRange("uniforms"));
        }
        if self.width == 0 || self.height == 0 || self.stride < self.width {
            return Err(Refusal::ShapeMismatch("uniforms"));
        }
        // The kernel guards `x < width` and `y < height`, so the launch geometry
        // needs no square ROI; the vendor 1000x1000 job simply always passes
        // `roi_size == width`. A mismatched ROI side is still refused.
        if self.roi_size != self.width {
            return Err(Refusal::ShapeMismatch("roi_size"));
        }
        if !matches!(
            self.pf,
            90023 | 90024 | 21024 | 21025 | 21069 | 21070 | 21071
        ) {
            return Err(Refusal::UnknownEffect(self.pf));
        }
        if !(self.pf_value > self.gate) || self.gate != GATE {
            return Err(Refusal::ValueOutOfRange("pf_value"));
        }
        if self.algo_type != 0 {
            return Err(Refusal::NotImplemented(self.algo_type));
        }
        Ok(())
    }

    fn buffer_f32(&self) -> usize {
        self.stride as usize * self.height as usize * 4
    }
}

/// Which recovered pass to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    Surface,
    Gauss,
    BoxBlur,
}

impl Pass {
    fn kernel(self) -> &'static str {
        match self {
            Pass::Surface => SURFACE,
            Pass::Gauss => GAUSS,
            Pass::BoxBlur => BOX_BLUR,
        }
    }
}

/// Evidence that a real dispatch happened.
#[derive(Clone, Debug, PartialEq)]
pub struct Dispatch {
    pub kernel: &'static str,
    pub grid: (u32, u32),
    pub block: (u32, u32),
    pub ptx_bytes: usize,
    /// PTX ISA level actually handed to the JIT; below the image's own level on
    /// hosts whose driver predates the toolkit that produced it.
    pub ptx_isa: (u32, u32),
    pub device: String,
    pub compute_cap: (i32, i32),
    pub driver_version: i32,
}

// ---------------------------------------------------------------------------
// B04: SM 8.9 (Ada / RTX 4070 Ti) launch candidates
// ---------------------------------------------------------------------------
//
// Nothing in this block launches anything. It describes what an SM 8.9 device
// can legally accept and what each shape would do to occupancy, so a caller
// (the Dot lane) can choose a candidate and hand it to the strict entry
// [`Nvidia::launch_candidate`]. Every row is a *designed* shape: no timing or
// "fastest" claim is attached to it, and a kernel that is not rebuilt with the
// matching vector width simply ignores the extra lanes.

/// Hardware limits that bound one CUDA launch on a compute target.
///
/// These are architecture limits, not a measurement of one board: the RTX 4070
/// Ti (AD104, SM 8.9) reports the same row as every other Ada part.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdaLaunchLimits {
    pub sm_major: i32,
    pub sm_minor: i32,
    /// Threads in one block.
    pub max_threads_per_block: u32,
    /// Resident threads in one SM.
    pub max_threads_per_sm: u32,
    /// Resident warps in one SM.
    pub max_warps_per_sm: u32,
    /// Resident blocks in one SM.
    pub max_blocks_per_sm: u32,
    /// 32-bit registers in one SM.
    pub registers_per_sm: u32,
    /// Registers the driver can allocate to one thread.
    pub max_registers_per_thread: u32,
    /// Default shared-memory ceiling of one block, before the opt-in carve-out.
    pub shared_memory_per_block: u32,
    /// Shared memory in one SM.
    pub shared_memory_per_sm: u32,
}

/// SM 8.9 (Ada Lovelace) limits, the RTX 4070 Ti target.
///
/// Values follow the CUDA C Programming Guide "Compute Capability" row for
/// 8.9. The 99 KiB block ceiling is the opt-in dynamic-shared-memory limit
/// (`cudaFuncAttributeMaxDynamicSharedMemorySize`); the default 48 KiB is not a
/// hardware limit but a launch attribute a kernel must raise first.
pub const ADA_SM89_LIMITS: AdaLaunchLimits = AdaLaunchLimits {
    sm_major: 8,
    sm_minor: 9,
    max_threads_per_block: 1024,
    max_threads_per_sm: 1536,
    max_warps_per_sm: 48,
    max_blocks_per_sm: 24,
    registers_per_sm: 65_536,
    max_registers_per_thread: 255,
    shared_memory_per_block: 99 * 1024,
    shared_memory_per_sm: 100 * 1024,
};

/// Ada Lovelace compute capability.
pub const ADA_SM_VERSION: (i32, i32) = (8, 9);

/// One legal launch shape for a CUDA kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CudaLaunchCandidate {
    /// Threads per block, `(x, y)`; the `z` dimension is always 1 here.
    pub block: (u32, u32),
    /// Dynamic shared memory requested per block, in bytes.
    pub shared_memory_bytes: u32,
    /// 32-bit elements one thread reads/writes per iteration: 1, 2 or 4.
    pub vector_width: u32,
    /// Registers per thread the kernel is compiled for (occupancy input only).
    pub registers_per_thread: u32,
}

impl CudaLaunchCandidate {
    /// Threads in one block.
    pub const fn threads(&self) -> u32 {
        self.block.0.saturating_mul(self.block.1)
    }

    /// Grid for a flat 1-D kernel: `ceil(elements / (threads * vector_width))`.
    ///
    /// Zero elements still yields one block so a caller never submits a
    /// zero-sized grid; the kernel's own `i < count` guard retires it.
    pub fn grid_for_linear(&self, elements: usize) -> (u32, u32) {
        let per_block = (self.threads().max(1) as u64) * (self.vector_width.max(1) as u64);
        let blocks = (elements as u64).div_ceil(per_block.max(1)).max(1);
        (blocks.min(u32::MAX as u64) as u32, 1)
    }
}

/// Why a candidate is not legal on a target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaLaunchError {
    ZeroBlock,
    ThreadBlockProductOverflow,
    TooManyThreadsPerBlock {
        threads: u32,
        limit: u32,
    },
    UnsupportedVectorWidth {
        width: u32,
    },
    SharedMemoryTooLarge {
        bytes: u32,
        limit: u32,
    },
    TooManyRegistersPerThread {
        registers: u32,
        limit: u32,
    },
    RegistersPerBlockExceedSm {
        required: u64,
        available: u32,
    },
}

/// Registers the driver hands out in 8-register granules per thread.
const fn ada_registers_rounded(registers: u32) -> u32 {
    let registers = if registers == 0 { 1 } else { registers };
    // Plain arithmetic, not `div_ceil`: this stays usable in a `const` context
    // on the oldest toolchain the workspace builds with.
    ((registers + 7) / 8) * 8
}

/// Legal bounds for one candidate against a target's limits.
///
/// Structural only: it never queries a driver and never assumes the kernel
/// exists. `vector_width` is checked because the cast kernels only have 1-, 2-
/// and 4-wide paths.
pub fn validate_cuda_launch_candidate(
    candidate: &CudaLaunchCandidate,
    limits: &AdaLaunchLimits,
) -> Result<(), CudaLaunchError> {
    if candidate.block.0 == 0 || candidate.block.1 == 0 {
        return Err(CudaLaunchError::ZeroBlock);
    }
    let threads = candidate
        .block
        .0
        .checked_mul(candidate.block.1)
        .ok_or(CudaLaunchError::ThreadBlockProductOverflow)?;
    if threads > limits.max_threads_per_block {
        return Err(CudaLaunchError::TooManyThreadsPerBlock {
            threads,
            limit: limits.max_threads_per_block,
        });
    }
    if !matches!(candidate.vector_width, 1 | 2 | 4) {
        return Err(CudaLaunchError::UnsupportedVectorWidth {
            width: candidate.vector_width,
        });
    }
    if candidate.shared_memory_bytes > limits.shared_memory_per_block {
        return Err(CudaLaunchError::SharedMemoryTooLarge {
            bytes: candidate.shared_memory_bytes,
            limit: limits.shared_memory_per_block,
        });
    }
    if candidate.registers_per_thread == 0
        || candidate.registers_per_thread > limits.max_registers_per_thread
    {
        return Err(CudaLaunchError::TooManyRegistersPerThread {
            registers: candidate.registers_per_thread,
            limit: limits.max_registers_per_thread,
        });
    }
    let required =
        (threads as u64) * (ada_registers_rounded(candidate.registers_per_thread) as u64);
    if required > limits.registers_per_sm as u64 {
        return Err(CudaLaunchError::RegistersPerBlockExceedSm {
            required,
            available: limits.registers_per_sm,
        });
    }
    Ok(())
}

/// Whether a candidate is legal on `ADA_SM89_LIMITS`.
pub fn is_ada_legal(candidate: &CudaLaunchCandidate) -> bool {
    validate_cuda_launch_candidate(candidate, &ADA_SM89_LIMITS).is_ok()
}

/// Occupancy a candidate would reach on one SM.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CudaOccupancy {
    pub warps_per_block: u32,
    pub blocks_by_threads: u32,
    pub blocks_by_warps: u32,
    pub blocks_by_registers: u32,
    pub blocks_by_shared_memory: u32,
    pub resident_blocks: u32,
    pub resident_warps: u32,
    pub max_warps: u32,
    /// `resident_warps / max_warps`, in `[0.0, 1.0]`.
    pub occupancy: f32,
}

/// Estimates occupancy from the documented limits.
///
/// The estimate is deliberately conservative: registers are rounded up to the
/// 8-register allocation granule and shared memory to the 128-byte granule, so
/// a candidate can only look *worse* than it is, never better. It is a planning
/// number, not a profiler sample.
pub fn estimate_cuda_occupancy(
    candidate: &CudaLaunchCandidate,
    limits: &AdaLaunchLimits,
) -> Result<CudaOccupancy, CudaLaunchError> {
    validate_cuda_launch_candidate(candidate, limits)?;
    let threads = candidate.threads();
    let warps_per_block = threads.div_ceil(32);
    let registers = ada_registers_rounded(candidate.registers_per_thread);
    let registers_per_block = (threads as u64) * (registers as u64);
    // Round up to the 128-byte shared-memory allocation granule.
    let shared = (candidate.shared_memory_bytes as u64).div_ceil(128) * 128;
    let blocks_by_threads = limits.max_threads_per_sm / threads.max(1);
    let blocks_by_warps = limits.max_warps_per_sm / warps_per_block.max(1);
    let blocks_by_registers =
        (limits.registers_per_sm as u64 / registers_per_block.max(1)) as u32;
    let blocks_by_shared_memory = if shared == 0 {
        limits.max_blocks_per_sm
    } else {
        (limits.shared_memory_per_sm as u64 / shared) as u32
    };
    let resident_blocks = blocks_by_threads
        .min(blocks_by_warps)
        .min(blocks_by_registers)
        .min(blocks_by_shared_memory)
        .min(limits.max_blocks_per_sm);
    let resident_warps = resident_blocks
        .saturating_mul(warps_per_block)
        .min(limits.max_warps_per_sm);
    let occupancy = if limits.max_warps_per_sm == 0 {
        0.0
    } else {
        resident_warps as f32 / limits.max_warps_per_sm as f32
    };
    Ok(CudaOccupancy {
        warps_per_block,
        blocks_by_threads,
        blocks_by_warps,
        blocks_by_registers,
        blocks_by_shared_memory,
        resident_blocks,
        resident_warps,
        max_warps: limits.max_warps_per_sm,
        occupancy,
    })
}

/// Designed launch candidates for a 1-D streaming kernel on SM 8.9.
///
/// The first two rows are the vectorized float4 streaming shapes; the third
/// trades vector width for a larger block; the fourth reserves 32 KiB of shared
/// memory for a block-wide reduction (group-norm style). All four are legal on
/// [`ADA_SM89_LIMITS`] and none is claimed to be fastest.
pub const ADA_1D_LAUNCH_CANDIDATES: [CudaLaunchCandidate; 4] = [
    CudaLaunchCandidate {
        block: (128, 1),
        shared_memory_bytes: 0,
        vector_width: 4,
        registers_per_thread: 32,
    },
    CudaLaunchCandidate {
        block: (256, 1),
        shared_memory_bytes: 0,
        vector_width: 4,
        registers_per_thread: 32,
    },
    CudaLaunchCandidate {
        block: (512, 1),
        shared_memory_bytes: 0,
        vector_width: 2,
        registers_per_thread: 40,
    },
    CudaLaunchCandidate {
        block: (256, 1),
        shared_memory_bytes: 32 * 1024,
        vector_width: 1,
        registers_per_thread: 32,
    },
];

/// Picks the candidate with the highest estimated occupancy.
///
/// Ties break deterministically: wider vector first, then more threads, then
/// less shared memory, so repeated calls on the same input never disagree.
pub fn select_cuda_launch_candidate<'a>(
    candidates: &'a [CudaLaunchCandidate],
    limits: &AdaLaunchLimits,
) -> Option<(&'a CudaLaunchCandidate, CudaOccupancy)> {
    candidates
        .iter()
        .filter_map(|candidate| {
            estimate_cuda_occupancy(candidate, limits)
                .ok()
                .map(|occupancy| (candidate, occupancy))
        })
        .max_by(|(candidate_a, occupancy_a), (candidate_b, occupancy_b)| {
            occupancy_a
                .occupancy
                .total_cmp(&occupancy_b.occupancy)
                .then(candidate_a.vector_width.cmp(&candidate_b.vector_width))
                .then(candidate_a.threads().cmp(&candidate_b.threads()))
                .then(
                    candidate_b
                        .shared_memory_bytes
                        .cmp(&candidate_a.shared_memory_bytes),
                )
        })
}

/// Widest legal vector width for a contiguous buffer.
///
/// `base_alignment_bytes` is the byte alignment of the buffer start (a fresh
/// `cuMemAlloc` is at least 256-byte aligned, so pass 256 when unknown). A
/// width is legal only when both the element count and the base alignment are
/// multiples of `element_bytes * width`; otherwise the kernel would need a
/// peel/tail it does not have.
pub fn vector_width_for(
    elements: usize,
    base_alignment_bytes: usize,
    element_bytes: usize,
) -> u32 {
    if element_bytes == 0 {
        return 1;
    }
    for width in [4u32, 2, 1] {
        let vector_bytes = element_bytes.saturating_mul(width as usize);
        if vector_bytes > 0
            && elements % width as usize == 0
            && base_alignment_bytes % vector_bytes == 0
        {
            return width;
        }
    }
    1
}

/// True when rows are packed with no padding between them.
pub const fn is_dense_row_major(width: u32, height: u32, stride: u32) -> bool {
    width > 0 && height > 0 && stride == width
}

/// [`vector_width_for`] for a dense row-major plane.
///
/// A strided plane cannot be vectorized across rows without a per-row tail, so
/// a mismatched stride always falls back to scalar.
pub fn vector_width_for_dense(
    height: usize,
    width: usize,
    stride: usize,
    base_alignment_bytes: usize,
    element_bytes: usize,
) -> u32 {
    if height == 0 || width == 0 || stride != width {
        return 1;
    }
    vector_width_for(width.saturating_mul(height), base_alignment_bytes, element_bytes)
}

/// Process-wide counters for the cached LUT path.
#[cfg(windows)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DriverMetrics {
    pub ptx_module_load_calls: usize,
    pub skin_lut_uploads: usize,
    pub teeth_lut_uploads: usize,
    pub host_to_device_bytes: usize,
    pub device_to_host_bytes: usize,
    pub device_allocations: usize,
    pub context_syncs: usize,
}

/// Device-wide memory reported by the CUDA context at the sampling instant.
#[cfg(windows)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceMemoryInfo {
    pub free_bytes: usize,
    pub total_bytes: usize,
}

/// One launch in a device-resident staging chain.
#[cfg(windows)]
pub(crate) struct ChainStage<'a> {
    pub kernel: &'static str,
    pub grid: (u32, u32),
    pub inputs: &'a [usize],
    pub output: usize,
    pub lut: Option<usize>,
    pub lut_arg: bool,
    pub init_from: Option<usize>,
    pub uniforms: &'a [u8],
}

#[cfg(windows)]
pub fn driver_metrics() -> DriverMetrics {
    driver::metrics()
}

#[cfg(windows)]
pub fn driver_memory_info() -> Result<DeviceMemoryInfo, CudaError> {
    driver::memory_info()
}

/// E02: stream-level counters, `(stream_syncs, pipeline_stream_present)`.
///
/// Both are zero on a build without the Windows driver layer, where no stream
/// can exist.
#[cfg(windows)]
pub fn driver_stream_metrics() -> (usize, usize) {
    driver::stream_metrics()
}

#[cfg(not(windows))]
pub fn driver_stream_metrics() -> (usize, usize) {
    (0, 0)
}

#[cfg(all(windows, test))]
pub(crate) fn test_driver_counts() -> [usize; 3] {
    [
        driver::live_contexts(),
        driver::device_allocations(),
        driver::context_syncs(),
    ]
}

#[cfg(all(windows, test))]
pub(crate) fn test_exclusive_cache_guard() -> driver::TestCacheGuard {
    driver::test_exclusive_cache_guard()
}

/// Why an explicit CUDA Graph recording was refused.
///
/// Deliberately separate from [`CudaError`]: a refused capture is not a failed
/// inference. The caller already has a correct result from the plain path and
/// only loses the replay optimisation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GraphRecordError {
    /// The driver build does not export the entry point (`cuGraphAddKernelNode`
    /// needs CUDA 10 or newer, `cuGraphInstantiateWithFlags` CUDA 11).
    Unavailable(&'static str),
    /// A driver call returned a non-zero `CUresult`.
    Driver(&'static str, i32),
    /// The pass touched host state that a replay cannot reproduce: a device
    /// allocation, a host readback/upload, or a device-to-device copy.
    NotStatic(&'static str),
    /// Nothing was recorded, so there is no graph to instantiate.
    Empty,
}

impl From<CudaError> for GraphRecordError {
    fn from(error: CudaError) -> Self {
        match error {
            CudaError::Unavailable(what) => Self::Unavailable(what),
            CudaError::Driver(call, code) => Self::Driver(call, code),
            CudaError::Refused(_) => Self::Unavailable("graph recording"),
        }
    }
}

/// Process-wide CUDA Graph counters, for the A/B report and the tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GraphMetrics {
    /// Kernel nodes appended by every recording so far.
    pub nodes: usize,
    /// Successful `cuGraphInstantiate*` calls.
    pub instantiations: usize,
    /// Successful `cuGraphLaunch` calls.
    pub launches: usize,
}

/// Starts recording kernel launches on the calling thread onto a fresh graph.
#[cfg(windows)]
pub(crate) fn graph_record_begin() -> Result<(), GraphRecordError> {
    driver::graph_record_begin()
}

/// Stops recording and instantiates the recorded graph.
#[cfg(windows)]
pub(crate) fn graph_record_end() -> Result<GraphExec, GraphRecordError> {
    driver::graph_record_end()
}

/// Throws the recording away (also called by the guard's `Drop`).
#[cfg(windows)]
pub(crate) fn graph_record_abort() {
    driver::graph_record_abort()
}

/// Records one host-side effect that a replay could not reproduce.
#[cfg(windows)]
pub(crate) fn graph_record_violation(what: &'static str) {
    driver::graph_record_violation(what)
}

/// Number of kernel nodes appended so far by the armed recording.
#[cfg(windows)]
pub(crate) fn graph_record_nodes() -> usize {
    driver::graph_record_nodes()
}

/// First static-execution violation seen by the armed recording.
#[cfg(windows)]
pub(crate) fn graph_record_first_violation() -> Option<&'static str> {
    driver::graph_record_first_violation()
}

#[cfg(windows)]
pub(crate) fn graph_metrics() -> GraphMetrics {
    driver::graph_metrics()
}

#[cfg(not(windows))]
pub(crate) fn graph_record_begin() -> Result<(), GraphRecordError> {
    Err(GraphRecordError::Unavailable(
        "CUDA driver (non-Windows build)",
    ))
}

#[cfg(not(windows))]
pub(crate) fn graph_record_end() -> Result<GraphExec, GraphRecordError> {
    Err(GraphRecordError::Unavailable(
        "CUDA driver (non-Windows build)",
    ))
}

#[cfg(not(windows))]
pub(crate) fn graph_record_abort() {}

#[cfg(not(windows))]
pub(crate) fn graph_record_violation(_what: &'static str) {}

#[cfg(not(windows))]
pub(crate) fn graph_record_nodes() -> usize {
    0
}

#[cfg(not(windows))]
pub(crate) fn graph_record_first_violation() -> Option<&'static str> {
    None
}

#[cfg(not(windows))]
pub(crate) fn graph_metrics() -> GraphMetrics {
    GraphMetrics::default()
}

/// Why the NVIDIA path produced nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CudaError {
    /// No usable driver, device or kernel image on this host.
    Unavailable(&'static str),
    /// A driver call returned a non-zero `CUresult`.
    Driver(&'static str, i32),
    /// The same typed refusal the CPU lane returns.
    Refused(Refusal),
}

impl From<Refusal> for CudaError {
    fn from(refusal: Refusal) -> Self {
        CudaError::Refused(refusal)
    }
}

/// PTX ISA level declared by a PTX image.
pub fn ptx_isa(ptx: &str) -> Option<(u32, u32)> {
    let rest = ptx.split(".version ").nth(1)?;
    let token = rest.split_whitespace().next()?;
    let (major, minor) = token.split_once('.')?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}

/// Highest PTX ISA the driver reported by `cuDriverGetVersion` can JIT.
///
/// A driver version is `major * 1000 + minor * 10` and the PTX ISA for it is
/// `(major - 4, minor)`, so CUDA 13.3 maps to ISA 9.3. Anything below CUDA 4
/// yields major 0, which `restamp_ptx` refuses rather than over-downgrading.
pub fn driver_ptx_isa(driver_version: i32) -> (u32, u32) {
    let version = driver_version.max(0) as u32;
    ((version / 1000).saturating_sub(4), (version % 1000) / 10)
}

// ---------------------------------------------------------------------------
// E01: PTX version, SM range and driver version gate
// ---------------------------------------------------------------------------
//
// Three independent facts decide whether a checked-in PTX image can run:
//
// 1. the PTX ISA `.version` (syntax level the JIT must understand),
// 2. the `.target sm_XX` (hardware the instruction forms were generated for),
// 3. the driver's `cuDriverGetVersion` (which of the two it can handle).
//
// The driver reports all three failures as the same opaque `CUresult`
// (222/209), which reads like a broken install on a perfectly healthy older
// card. The audit below turns each of them into a distinct, static reason
// *before* `cuModuleLoadDataEx` is called, and it refuses to re-stamp a header
// below the ISA the image's own `.target` implies.

/// Oldest PTX ISA this build can honestly re-stamp an image down to.
///
/// Every image under `native/cuda/` is CUDA 13.4 output (ISA 9.4) whose bodies
/// use instruction forms that existed well before ISA 6.0, so lowering the
/// header to the driver's own ISA is sound at or above this floor. Below it the
/// rewrite would be a guess, and a guess must not turn into a JIT failure on
/// the user's GPU.
pub const MIN_RESTAMP_ISA: (u32, u32) = (6, 0);

/// Oldest CUDA driver this build supports, in `cuDriverGetVersion` units.
///
/// CUDA 11.0 is the release the recovered kernels' ISA surface was checked
/// against; below it the PTX floor above is not reachable.
pub const MIN_DRIVER_VERSION: i32 = 11_000;

/// Static refusal reason for a PTX image whose `.target sm_XX` cannot be read.
///
/// A readable `.version` without a `.target` cannot be floored to any
/// architecture, so the audit refuses instead of guessing.
pub const PTX_NO_TARGET_REASON: &str = "ptx image has no readable .target sm_XX";

/// `.target sm_XX` a PTX image was built for.
///
/// `sm_90a`-style architecture-specific targets report their numeric part.
pub fn ptx_target_sm(ptx: &str) -> Option<u32> {
    let rest = ptx.split(".target ").nth(1)?;
    let token = rest
        .split(|c: char| c.is_whitespace() || c == ',')
        .next()?;
    let digits = token.strip_prefix("sm_")?;
    let digits = digits.trim_end_matches(|c: char| c.is_ascii_alphabetic());
    digits.parse().ok()
}

/// `.address_size` a PTX image declares.
pub fn ptx_address_size(ptx: &str) -> Option<u32> {
    ptx.split(".address_size ")
        .nth(1)?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

/// `sm_XX` ordinal of a compute capability: `(8, 9)` -> `89`.
pub fn compute_cap_sm(compute_cap: (i32, i32)) -> u32 {
    (compute_cap.0.max(0) as u32) * 10 + compute_cap.1.max(0) as u32
}

/// CUDA version named by a `cuDriverGetVersion` number: `13030` -> `(13, 3)`.
pub fn driver_cuda_version(driver_version: i32) -> (u32, u32) {
    let version = driver_version.max(0) as u32;
    (version / 1000, (version % 1000) / 10)
}

/// Oldest PTX ISA whose instruction set covers `.target sm_XX`.
///
/// Callers must only ask about a target they actually parsed: an absent
/// `.target` is not "SM 0" and must be refused, not floored to
/// [`MIN_RESTAMP_ISA`] (see [`audit_ptx`] / [`restamp_ptx`]).
pub fn isa_floor_for_sm(sm: u32) -> (u32, u32) {
    match sm {
        0..=51 => (4, 0),
        52..=59 => (4, 2),
        60..=62 => (5, 0),
        70..=72 => (6, 0),
        75 => (6, 3),
        80 => (7, 0),
        86 => (7, 1),
        87 => (7, 2),
        89 => (7, 8),
        90..=99 => (8, 0),
        // Blackwell (`sm_100` and later) needs ISA 8.7, introduced with CUDA
        // 12.8; 8.6 is below the architecture's own floor.
        100..=119 => (8, 7),
        _ => (8, 7),
    }
}

/// Verdict of the PTX / device / driver audit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtxVerdict {
    /// Hand the image to the driver exactly as it is.
    Native,
    /// Rewrite `.version` down to `to` before loading.
    Restamped { from: (u32, u32), to: (u32, u32) },
    /// The header is unreadable, so the driver's own error is the honest
    /// answer; the loader must not invent a refusal for it.
    Unparsed,
    /// Refuse before touching the driver. `reason` is the static message the
    /// loader reports, so an older card sees a cause instead of `CUresult 222`.
    Refused(&'static str),
}

/// What the loader decided for one PTX image on one host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PtxAudit {
    /// `.version` declared by the image (`None` when unreadable).
    pub image_isa: Option<(u32, u32)>,
    /// `.target sm_XX` declared by the image.
    pub image_target_sm: Option<u32>,
    /// `.address_size` declared by the image.
    pub image_address_size: Option<u32>,
    pub driver_version: i32,
    /// Highest ISA [`driver_ptx_isa`] allows for `driver_version`.
    pub driver_isa: (u32, u32),
    /// Device SM reported by the driver, when it could be read.
    pub device_sm: Option<u32>,
    pub verdict: PtxVerdict,
}

impl PtxAudit {
    /// Static reason the image is refused, if it is.
    pub const fn refusal(self) -> Option<&'static str> {
        match self.verdict {
            PtxVerdict::Refused(reason) => Some(reason),
            _ => None,
        }
    }

    /// ISA the JIT will actually see: the image's own level, or the re-stamped
    /// one.
    pub const fn loaded_isa(self) -> Option<(u32, u32)> {
        match self.verdict {
            PtxVerdict::Native | PtxVerdict::Unparsed => self.image_isa,
            PtxVerdict::Restamped { to, .. } => Some(to),
            PtxVerdict::Refused(_) => None,
        }
    }
}

/// Audits one PTX image against a driver version and a device SM.
///
/// Pure: no driver call and no allocation, so a report can be produced for a
/// host that has no CUDA install at all. `compute_cap.0 < 1` means the SM could
/// not be read and the device half of the gate stays open.
pub fn audit_ptx(image: &str, driver_version: i32, compute_cap: (i32, i32)) -> PtxAudit {
    let image_isa = ptx_isa(image);
    let image_target_sm = ptx_target_sm(image);
    let image_address_size = ptx_address_size(image);
    let driver_isa = driver_ptx_isa(driver_version);
    let device_sm = (compute_cap.0 >= 1).then(|| compute_cap_sm(compute_cap));
    let mut audit = PtxAudit {
        image_isa,
        image_target_sm,
        image_address_size,
        driver_version,
        driver_isa,
        device_sm,
        verdict: PtxVerdict::Unparsed,
    };
    // An unreadable header is not evidence of an incompatible image; the JIT
    // error that follows names the real problem.
    let Some(isa) = image_isa else {
        return audit;
    };
    if image_address_size.is_some_and(|size| size != 64) {
        audit.verdict = PtxVerdict::Refused("ptx image is not a 64-bit image");
        return audit;
    }
    // E01's contract is "do not guess when the floor cannot be proven". Without
    // a readable `.target` there is no architecture floor to honour, so a
    // re-stamp could silently drop a high-SM image below what its JIT accepts.
    // Refuse instead of falling back to `MIN_RESTAMP_ISA`.
    let Some(target_sm) = image_target_sm else {
        audit.verdict = PtxVerdict::Refused(PTX_NO_TARGET_REASON);
        return audit;
    };
    // PTX is forward compatible only: an image generated for a newer SM cannot
    // be JIT-compiled for an older one.
    if let Some(device) = device_sm
        && device < target_sm
    {
        audit.verdict = PtxVerdict::Refused("ptx .target is newer than this device's SM");
        return audit;
    }
    if isa <= driver_isa {
        audit.verdict = PtxVerdict::Native;
        return audit;
    }
    let floor = isa_floor_for_sm(target_sm).max(MIN_RESTAMP_ISA);
    if driver_version < MIN_DRIVER_VERSION || driver_isa < floor {
        audit.verdict = PtxVerdict::Refused("cuda driver is older than the PTX ISA this image needs");
        return audit;
    }
    audit.verdict = PtxVerdict::Restamped {
        from: isa,
        to: driver_isa,
    };
    audit
}

/// Re-stamps the ISA header down to `target`.
///
/// The driver's JIT refuses a PTX image newer than its own CUDA version, and a
/// toolkit newer than the driver is common on Windows. Re-stamping is only
/// sound down to the floor the image's own `.target` implies (see
/// [`isa_floor_for_sm`] and [`MIN_RESTAMP_ISA`]); below it this returns `None`
/// so [`audit_ptx`] can refuse instead of handing the JIT a guessed header.
/// Returns `None` when the image is already at or below `target`, or when its
/// `.target sm_XX` cannot be read (no floor to prove, so no rewrite).
pub fn restamp_ptx(ptx: &str, target: (u32, u32)) -> Option<String> {
    // shortcut: only images whose bodies were audited may be lowered; rebuild
    // changed PTX with a matching toolkit instead of widening this.
    let current = ptx_isa(ptx)?;
    // Without a readable `.target` there is no architecture floor to honour, so
    // this refuses rather than falling back to the global `MIN_RESTAMP_ISA`.
    let target_sm = ptx_target_sm(ptx)?;
    let floor = isa_floor_for_sm(target_sm).max(MIN_RESTAMP_ISA);
    if current <= target || target < floor {
        return None;
    }
    let header = format!(".version {}.{}", current.0, current.1);
    let replacement = format!(".version {}.{}", target.0, target.1);
    Some(ptx.replacen(&header, &replacement, 1))
}

/// PP-2: bridge between this driver layer and the engine's unified GPU runtime.
///
/// The dependency can only point `aurora-engine -> aurora-portrait`, so the
/// engine's `mock::gpu_runtime` cannot be named from here. Instead the engine
/// runtime installs one [`Observer`] and receives the same events its own
/// stages report: cached module loads, kernel dispatches, transfers, context
/// syncs and typed failures. Nothing is duplicated: there is still exactly one
/// process context, one JIT module per PTX image and one buffer pool (this
/// module's `Domain`); the observer only makes that work visible.
///
/// With no observer installed every hook is one relaxed atomic load, so the
/// CPU/GPU byte-parity paths and the refusal paths are unchanged.
pub mod runtime_bridge {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, OnceLock};

    /// One observable GPU-runtime event from this crate's driver layer.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum GpuEvent {
        /// First use of a PTX image in this process; later opens are cache hits.
        ModuleLoaded {
            image: &'static str,
            bytes: usize,
            ptx_isa: (u32, u32),
        },
        /// One real `cuLaunchKernel` on the shared context, on its stream or
        /// the default stream (`grid`/`block` are the CUDA launch geometry).
        Launched {
            image: &'static str,
            kernel: &'static str,
            grid: (u32, u32),
            block: (u32, u32),
        },
        /// `cuCtxSynchronize` actually drained pending work. The context is
        /// process-wide, so the event names no single image.
        Synchronized,
        Uploaded { image: &'static str, bytes: usize },
        Downloaded { image: &'static str, bytes: usize },
        /// A driver call returned a non-zero `CUresult`.
        Failed {
            image: &'static str,
            call: &'static str,
            code: i32,
        },
        /// No driver/device/entry point, or the PTX image is unusable.
        Unavailable {
            image: &'static str,
            what: &'static str,
        },
        /// The wrapper refused the work before touching the driver.
        Refused {
            image: &'static str,
            tag: &'static str,
        },
    }

    /// Sink for [`GpuEvent`]s. Implementations must not call back into this
    /// crate's GPU API (the domain mutex is held on some paths).
    pub trait Observer: Send + Sync {
        fn observe(&self, event: &GpuEvent);
    }

    static OBSERVER: OnceLock<Arc<dyn Observer>> = OnceLock::new();
    static ENABLED: AtomicBool = AtomicBool::new(false);

    /// Installs the process-wide observer. Only the first install wins, which
    /// keeps accounting for one owner; a second attempt gets its handle back.
    pub fn install(observer: Arc<dyn Observer>) -> Result<(), Arc<dyn Observer>> {
        OBSERVER.set(observer)?;
        ENABLED.store(true, Ordering::Release);
        Ok(())
    }

    /// True once an observer is installed.
    pub fn installed() -> bool {
        ENABLED.load(Ordering::Acquire)
    }

    pub(crate) fn emit(event: GpuEvent) {
        if !ENABLED.load(Ordering::Acquire) {
            return;
        }
        if let Some(observer) = OBSERVER.get() {
            observer.observe(&event);
        }
    }

    /// Stable tag for the refusal classes the CPU lane also returns, so a
    /// report can separate "not implemented" from "bad input".
    pub(crate) fn refusal_tag(refusal: &crate::Refusal) -> &'static str {
        match refusal {
            crate::Refusal::UnknownEffect(_) => "unknown_effect",
            crate::Refusal::MissingInput(_) => "missing_input",
            crate::Refusal::ShapeMismatch(_) => "shape_mismatch",
            crate::Refusal::ValueOutOfRange(_) => "value_out_of_range",
            crate::Refusal::NotImplemented(_) => "not_implemented",
        }
    }

    pub(crate) fn note_failure(image: &'static str, error: &super::CudaError) {
        if !ENABLED.load(Ordering::Acquire) {
            return;
        }
        match error {
            super::CudaError::Unavailable(what) => emit(GpuEvent::Unavailable {
                image,
                what,
            }),
            super::CudaError::Driver(call, code) => emit(GpuEvent::Failed {
                image,
                call,
                code: *code,
            }),
            super::CudaError::Refused(refusal) => emit(GpuEvent::Refused {
                image,
                tag: refusal_tag(refusal),
            }),
        }
    }
}

#[cfg(windows)]
mod driver {
    use super::{
        AdaLaunchLimits, ChainStage, CudaError, CudaLaunchCandidate, DeviceMemoryInfo, Dispatch,
        DriverMetrics, GraphMetrics, GraphRecordError, Image, PTX, Pass, Refusal, Uniforms, cpu,
        ptx_isa, validate_cuda_launch_candidate,
    };
    use crate::cuda_job_upload::{
        JobBufferPlan, JobBufferRole, JobContentKey, JobShapeKey, JobUploadReceipt,
    };
    #[cfg(test)]
    use std::cell::Cell;
    use std::ffi::{CStr, CString, c_char, c_void};
    use std::ptr;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock};
    // Test-only process census. The domain is intentionally process-wide.
    #[cfg(test)]
    static LIVE_CONTEXTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    #[cfg(test)]
    static TEST_CACHE_GATE: std::sync::RwLock<()> = std::sync::RwLock::new(());
    #[cfg(test)]
    thread_local! {
        static DEVICE_ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
        static CONTEXT_SYNCS: Cell<usize> = const { Cell::new(0) };
        static EXCLUSIVE_CACHE_DEPTH: Cell<usize> = const { Cell::new(0) };
    }

    #[cfg(test)]
    pub(crate) struct TestCacheGuard {
        _guard: Option<std::sync::RwLockWriteGuard<'static, ()>>,
    }

    #[cfg(test)]
    impl Drop for TestCacheGuard {
        fn drop(&mut self) {
            EXCLUSIVE_CACHE_DEPTH.with(|depth| {
                let current = depth.get();
                debug_assert!(current > 0);
                depth.set(current.saturating_sub(1));
            });
        }
    }

    /// Serialises cache-sensitive tests against concurrent GPU tests so
    /// shared LRU slots and `clear_*` helpers cannot race under parallel
    /// `cargo test`, while allowing non-exclusive tests to run concurrently.
    #[cfg(test)]
    pub(crate) fn test_exclusive_cache_guard() -> TestCacheGuard {
        let _guard = if EXCLUSIVE_CACHE_DEPTH.with(|depth| depth.get() == 0) {
            Some(
                TEST_CACHE_GATE
                    .write()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()),
            )
        } else {
            None
        };
        EXCLUSIVE_CACHE_DEPTH.with(|depth| depth.set(depth.get() + 1));
        TestCacheGuard { _guard }
    }

    #[cfg(test)]
    fn count_context(delta: isize) {
        use std::sync::atomic::Ordering;
        if delta >= 0 {
            LIVE_CONTEXTS.fetch_add(delta as usize, Ordering::SeqCst);
        } else {
            LIVE_CONTEXTS.fetch_sub((-delta) as usize, Ordering::SeqCst);
        }
    }

    #[cfg(test)]
    pub(crate) fn live_contexts() -> usize {
        LIVE_CONTEXTS.load(std::sync::atomic::Ordering::SeqCst)
    }

    fn count_device_allocation() {
        DEVICE_ALLOCATIONS_TOTAL.fetch_add(1, Ordering::Relaxed);
        #[cfg(test)]
        DEVICE_ALLOCATIONS.with(|count| count.set(count.get() + 1));
    }

    pub(crate) fn device_allocations() -> usize {
        #[cfg(test)]
        {
            DEVICE_ALLOCATIONS.with(|count| count.get())
        }
        #[cfg(not(test))]
        {
            DEVICE_ALLOCATIONS_TOTAL.load(Ordering::Relaxed)
        }
    }

    fn count_context_sync() {
        CONTEXT_SYNCS_TOTAL.fetch_add(1, Ordering::Relaxed);
        #[cfg(test)]
        CONTEXT_SYNCS.with(|count| count.set(count.get() + 1));
    }

    pub(crate) fn context_syncs() -> usize {
        #[cfg(test)]
        {
            CONTEXT_SYNCS.with(|count| count.get())
        }
        #[cfg(not(test))]
        {
            CONTEXT_SYNCS_TOTAL.load(Ordering::Relaxed)
        }
    }

    type CuResult = i32;
    type CuDevice = i32;
    type CuContext = *mut c_void;
    type CuModule = *mut c_void;
    type CuFunction = *mut c_void;
    type CuPtr = u64;
    type CuStream = *mut c_void;
    type CuEvent = *mut c_void;
    type CuGraph = *mut c_void;
    type CuGraphExec = *mut c_void;
    type CuGraphNode = *mut c_void;

    /// `CUDA_SUCCESS`.
    const CUDA_SUCCESS: CuResult = 0;
    /// `CUDA_ERROR_NOT_READY`: `cuEventQuery` on an event that has not fired.
    const CUDA_ERROR_NOT_READY: CuResult = 600;
    /// `CU_EVENT_DEFAULT`: timing enabled, so `cuEventElapsedTime` works.
    const CU_EVENT_DEFAULT: u32 = 0;
    /// `CU_EVENT_DISABLE_TIMING`: cheaper event for pure ordering.
    const CU_EVENT_DISABLE_TIMING: u32 = 2;

    /// `CUDA_KERNEL_NODE_PARAMS`.
    ///
    /// The CUDA 11 layout stops at `extra`; CUDA 12 appends `CUkernel` and
    /// CUDA 12.4 appends `CUcontext`. This block is the CUDA 11 prefix followed
    /// by the zeroed tail, so an older driver reads exactly the fields it knows
    /// and a newer one sees "no CUkernel / no override context" and uses `func`.
    #[repr(C)]
    struct KernelNodeParams {
        func: CuFunction,
        grid_dim_x: u32,
        grid_dim_y: u32,
        grid_dim_z: u32,
        block_dim_x: u32,
        block_dim_y: u32,
        block_dim_z: u32,
        shared_mem_bytes: u32,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
        kernel: *mut c_void,
        ctx: *mut c_void,
    }

    const ATTR_CC_MAJOR: i32 = 75;
    const ATTR_CC_MINOR: i32 = 76;
    const BLOCK: (u32, u32) = (16, 16);

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    #[derive(Clone, Copy)]
    struct Api {
        init: unsafe extern "system" fn(u32) -> CuResult,
        device_get: unsafe extern "system" fn(*mut CuDevice, i32) -> CuResult,
        device_name: unsafe extern "system" fn(*mut c_char, i32, CuDevice) -> CuResult,
        device_attribute: unsafe extern "system" fn(*mut i32, i32, CuDevice) -> CuResult,
        driver_version: unsafe extern "system" fn(*mut i32) -> CuResult,
        ctx_create: unsafe extern "system" fn(*mut CuContext, u32, CuDevice) -> CuResult,
        ctx_destroy: unsafe extern "system" fn(CuContext) -> CuResult,
        ctx_set_current: unsafe extern "system" fn(CuContext) -> CuResult,
        ctx_sync: unsafe extern "system" fn() -> CuResult,
        module_load: unsafe extern "system" fn(
            *mut CuModule,
            *const c_void,
            u32,
            *mut i32,
            *mut *mut c_void,
        ) -> CuResult,
        module_unload: unsafe extern "system" fn(CuModule) -> CuResult,
        module_function:
            unsafe extern "system" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
        mem_alloc: unsafe extern "system" fn(*mut CuPtr, usize) -> CuResult,
        mem_free: unsafe extern "system" fn(CuPtr) -> CuResult,
        mem_get_info: unsafe extern "system" fn(*mut usize, *mut usize) -> CuResult,
        copy_in: unsafe extern "system" fn(CuPtr, *const c_void, usize) -> CuResult,
        copy_out: unsafe extern "system" fn(*mut c_void, CuPtr, usize) -> CuResult,
        copy_device: unsafe extern "system" fn(CuPtr, CuPtr, usize) -> CuResult,
        /// Optional pinned/async entry points. They are absent on very old
        /// drivers; callers fall back to the synchronous pageable copies.
        mem_alloc_host: Option<unsafe extern "system" fn(*mut *mut c_void, usize) -> CuResult>,
        mem_free_host: Option<unsafe extern "system" fn(*mut c_void) -> CuResult>,
        mem_host_register: Option<unsafe extern "system" fn(*mut c_void, usize, u32) -> CuResult>,
        mem_host_unregister: Option<unsafe extern "system" fn(*mut c_void) -> CuResult>,
        copy_in_async:
            Option<unsafe extern "system" fn(CuPtr, *const c_void, usize, CuStream) -> CuResult>,
        copy_out_async:
            Option<unsafe extern "system" fn(*mut c_void, CuPtr, usize, CuStream) -> CuResult>,
        stream_create: Option<unsafe extern "system" fn(*mut CuStream, u32) -> CuResult>,
        stream_destroy: Option<unsafe extern "system" fn(CuStream) -> CuResult>,
        stream_sync: Option<unsafe extern "system" fn(CuStream) -> CuResult>,
        /// E02: cross-stream ordering without a full host wait.
        stream_wait_event: Option<unsafe extern "system" fn(CuStream, CuEvent, u32) -> CuResult>,
        /// E02: events used for stream-scoped waits and device-time sampling.
        /// Absent on very old drivers; every caller falls back to a stream or
        /// context synchronisation.
        event_create: Option<unsafe extern "system" fn(*mut CuEvent, u32) -> CuResult>,
        event_destroy: Option<unsafe extern "system" fn(CuEvent) -> CuResult>,
        event_record: Option<unsafe extern "system" fn(CuEvent, CuStream) -> CuResult>,
        event_sync: Option<unsafe extern "system" fn(CuEvent) -> CuResult>,
        event_query: Option<unsafe extern "system" fn(CuEvent) -> CuResult>,
        event_elapsed: Option<unsafe extern "system" fn(*mut f32, CuEvent, CuEvent) -> CuResult>,
        /// Optional CUDA Graph entry points (CUDA 10+). A driver without them
        /// only loses graph replay; every other path is unchanged.
        graph_create: Option<unsafe extern "system" fn(*mut CuGraph, u32) -> CuResult>,
        graph_destroy: Option<unsafe extern "system" fn(CuGraph) -> CuResult>,
        graph_add_kernel_node: Option<
            unsafe extern "system" fn(
                *mut CuGraphNode,
                CuGraph,
                *const CuGraphNode,
                usize,
                *const KernelNodeParams,
            ) -> CuResult,
        >,
        graph_instantiate_with_flags:
            Option<unsafe extern "system" fn(*mut CuGraphExec, CuGraph, u64, *mut CuGraphNode) -> CuResult>,
        graph_instantiate: Option<
            unsafe extern "system" fn(
                *mut CuGraphExec,
                CuGraph,
                *mut CuGraphNode,
                *mut c_char,
                usize,
            ) -> CuResult,
        >,
        graph_launch: Option<unsafe extern "system" fn(CuGraphExec, CuStream) -> CuResult>,
        graph_exec_destroy: Option<unsafe extern "system" fn(CuGraphExec) -> CuResult>,
        /// `cuGraphUpload` (CUDA 11.4+): move the executable's device work to
        /// the GPU ahead of the first replay. Purely a latency optimisation.
        graph_upload: Option<unsafe extern "system" fn(CuGraphExec, CuStream) -> CuResult>,
        launch: unsafe extern "system" fn(
            CuFunction,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut c_void,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> CuResult,
    }

    fn load() -> Result<Api, CudaError> {
        unsafe {
            let handle = LoadLibraryA(c"nvcuda.dll".as_ptr());
            if handle.is_null() {
                return Err(CudaError::Unavailable("nvcuda.dll"));
            }
            macro_rules! sym {
                ($name:literal) => {{
                    let address =
                        GetProcAddress(handle, concat!($name, "\0").as_ptr() as *const c_char);
                    if address.is_null() {
                        return Err(CudaError::Unavailable($name));
                    }
                    std::mem::transmute::<*mut c_void, _>(address)
                }};
            }
            // 64-bit driver builds export the `_v2` forms; older ones only the plain name.
            macro_rules! sym2 {
                ($v2:literal, $plain:literal) => {{
                    let mut address =
                        GetProcAddress(handle, concat!($v2, "\0").as_ptr() as *const c_char);
                    if address.is_null() {
                        address =
                            GetProcAddress(handle, concat!($plain, "\0").as_ptr() as *const c_char);
                    }
                    if address.is_null() {
                        return Err(CudaError::Unavailable($plain));
                    }
                    std::mem::transmute::<*mut c_void, _>(address)
                }};
            }
            macro_rules! sym_opt {
                ($v2:literal, $plain:literal) => {{
                    let mut address =
                        GetProcAddress(handle, concat!($v2, "\0").as_ptr() as *const c_char);
                    if address.is_null() {
                        address =
                            GetProcAddress(handle, concat!($plain, "\0").as_ptr() as *const c_char);
                    }
                    if address.is_null() {
                        None
                    } else {
                        Some(std::mem::transmute::<*mut c_void, _>(address))
                    }
                }};
            }
            Ok(Api {
                init: sym!("cuInit"),
                device_get: sym!("cuDeviceGet"),
                device_name: sym!("cuDeviceGetName"),
                device_attribute: sym!("cuDeviceGetAttribute"),
                driver_version: sym2!("cuDriverGetVersion", "cuDriverGetVersion"),
                ctx_create: sym2!("cuCtxCreate_v2", "cuCtxCreate"),
                ctx_destroy: sym2!("cuCtxDestroy_v2", "cuCtxDestroy"),
                ctx_set_current: sym!("cuCtxSetCurrent"),
                ctx_sync: sym!("cuCtxSynchronize"),
                module_load: sym!("cuModuleLoadDataEx"),
                module_unload: sym!("cuModuleUnload"),
                module_function: sym!("cuModuleGetFunction"),
                mem_alloc: sym2!("cuMemAlloc_v2", "cuMemAlloc"),
                mem_free: sym2!("cuMemFree_v2", "cuMemFree"),
                mem_get_info: sym2!("cuMemGetInfo_v2", "cuMemGetInfo"),
                copy_in: sym2!("cuMemcpyHtoD_v2", "cuMemcpyHtoD"),
                copy_out: sym2!("cuMemcpyDtoH_v2", "cuMemcpyDtoH"),
                copy_device: sym2!("cuMemcpyDtoD_v2", "cuMemcpyDtoD"),
                mem_alloc_host: sym_opt!("cuMemAllocHost_v2", "cuMemAllocHost"),
                mem_free_host: sym_opt!("cuMemFreeHost", "cuMemFreeHost"),
                mem_host_register: sym_opt!("cuMemHostRegister_v2", "cuMemHostRegister"),
                mem_host_unregister: sym_opt!("cuMemHostUnregister", "cuMemHostUnregister"),
                copy_in_async: sym_opt!("cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync"),
                copy_out_async: sym_opt!("cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync"),
                stream_create: sym_opt!("cuStreamCreate", "cuStreamCreate"),
                stream_destroy: sym_opt!("cuStreamDestroy_v2", "cuStreamDestroy"),
                stream_sync: sym_opt!("cuStreamSynchronize", "cuStreamSynchronize"),
                stream_wait_event: sym_opt!("cuStreamWaitEvent", "cuStreamWaitEvent"),
                event_create: sym_opt!("cuEventCreate", "cuEventCreate"),
                event_destroy: sym_opt!("cuEventDestroy_v2", "cuEventDestroy"),
                event_record: sym_opt!("cuEventRecord", "cuEventRecord"),
                event_sync: sym_opt!("cuEventSynchronize", "cuEventSynchronize"),
                event_query: sym_opt!("cuEventQuery", "cuEventQuery"),
                event_elapsed: sym_opt!("cuEventElapsedTime", "cuEventElapsedTime"),
                graph_create: sym_opt!("cuGraphCreate", "cuGraphCreate"),
                graph_destroy: sym_opt!("cuGraphDestroy", "cuGraphDestroy"),
                // Loaded by its only exported spelling: a `_v2` form with a
                // different parameter block would silently misread the struct.
                graph_add_kernel_node: sym_opt!(
                    "cuGraphAddKernelNode",
                    "cuGraphAddKernelNode"
                ),
                graph_instantiate_with_flags: sym_opt!(
                    "cuGraphInstantiateWithFlags",
                    "cuGraphInstantiateWithFlags"
                ),
                graph_instantiate: sym_opt!("cuGraphInstantiate_v2", "cuGraphInstantiate"),
                graph_launch: sym_opt!("cuGraphLaunch", "cuGraphLaunch"),
                graph_exec_destroy: sym_opt!("cuGraphExecDestroy", "cuGraphExecDestroy"),
                graph_upload: sym_opt!("cuGraphUpload", "cuGraphUpload"),
                launch: sym!("cuLaunchKernel"),
            })
        }
    }

    fn check(code: CuResult, call: &'static str) -> Result<(), CudaError> {
        if code == 0 {
            Ok(())
        } else {
            Err(CudaError::Driver(call, code))
        }
    }

    #[derive(Clone, Copy)]
    struct LoadedModule {
        image: &'static str,
        module: usize,
        ptx_isa: (u32, u32),
        image_bytes: usize,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct BufferShape {
        width: u32,
        height: u32,
        stride: u32,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct StagingShape {
        input_count: usize,
        input_bytes: Vec<usize>,
        output_bytes: usize,
        alias_input0: bool,
    }

    struct CachedStaging {
        shape: StagingShape,
        buffers: Vec<(CuPtr, usize)>,
    }

    // One arena backs all six logical P15 slots for an exact image shape.
    struct CachedComposite {
        shape: BufferShape,
        allocation: CuPtr,
        buffers: Vec<(CuPtr, usize)>,
    }

    impl CachedComposite {
        fn matches(&self, shape: BufferShape, sizes: &[usize; 6]) -> bool {
            self.shape == shape
                && self
                    .buffers
                    .iter()
                    .map(|(_, size)| *size)
                    .eq(sizes.iter().copied())
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct LutBufferShape {
        grid: (u32, u32),
        source_bytes: usize,
        mask_bytes: usize,
    }

    struct CachedLutBuffers {
        shape: LutBufferShape,
        buffers: Vec<(CuPtr, usize)>,
    }

    impl CachedLutBuffers {
        fn matches(&self, shape: LutBufferShape) -> bool {
            self.shape == shape
                && self.buffers.iter().map(|(_, size)| *size).eq([
                    shape.source_bytes,
                    shape.source_bytes,
                    shape.mask_bytes,
                ]
                .iter()
                .copied())
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct NamedBufferShape {
        pool: &'static str,
        sizes: Vec<usize>,
    }

    struct CachedNamedBuffers {
        shape: NamedBufferShape,
        buffers: Vec<(CuPtr, usize)>,
    }

    struct CachedJobArena {
        shape: JobShapeKey,
        ptr: CuPtr,
        bytes: usize,
        content_keys: Vec<Option<JobContentKey>>,
        staging: Vec<u8>,
    }

    impl CachedNamedBuffers {
        fn matches(&self, shape: &NamedBufferShape) -> bool {
            self.shape == *shape
                && self
                    .buffers
                    .iter()
                    .map(|(_, size)| *size)
                    .eq(shape.sizes.iter().copied())
        }
    }

    /// One process-wide context owns every JIT-compiled PTX module.
    ///
    /// The handle stores no resource and therefore cannot outlive the domain.
    /// Every driver call locks the domain and makes this context current on the
    /// calling thread before touching a module or allocation.
    struct Domain {
        api: Api,
        ctx: usize,
        modules: Vec<LoadedModule>,
        pending: bool,
        /// Device SM as the driver reported it; `(0, 0)` when the attribute read
        /// failed, which the E01 audit treats as "unreadable", never as SM 0.
        compute_cap: (i32, i32),
        driver_version: i32,
        /// E02: true while the domain knows of work queued on a single explicit
        /// stream. Only then can a host read wait on that stream instead of the
        /// whole context.
        pipeline_pending: bool,
        /// The explicit stream that pending work is on, as a raw address
        /// (`0` = none). Stored as `usize`, not `*mut c_void`, so the domain
        /// stays `Send`.
        pipeline_stream: usize,
        /// `cuStreamSynchronize` calls the async path actually made.
        stream_syncs: usize,
        composite_buffers: Vec<CachedComposite>,
        lut_buffers: Vec<CachedLutBuffers>,
        generic_staging: Vec<CachedStaging>,
        named_buffers: Vec<CachedNamedBuffers>,
        job_arenas: Vec<CachedJobArena>,
        skin_luts: Vec<CachedLut>,
        teeth_luts: Vec<CachedLut>,
        name: String,
    }

    #[cfg(test)]
    struct DomainLock(Mutex<Domain>);

    #[cfg(test)]
    struct DomainGuard<'a> {
        guard: std::sync::MutexGuard<'a, Domain>,
        _shared_gate: Option<std::sync::RwLockReadGuard<'static, ()>>,
    }

    #[cfg(test)]
    impl std::ops::Deref for DomainGuard<'_> {
        type Target = Domain;

        fn deref(&self) -> &Self::Target {
            &self.guard
        }
    }

    #[cfg(test)]
    impl std::ops::DerefMut for DomainGuard<'_> {
        fn deref_mut(&mut self) -> &mut Self::Target {
            &mut self.guard
        }
    }

    #[cfg(test)]
    impl DomainLock {
        fn new(domain: Domain) -> Self {
            Self(Mutex::new(domain))
        }

        fn lock(&self) -> Result<DomainGuard<'_>, std::sync::PoisonError<DomainGuard<'_>>> {
            let _shared_gate = if EXCLUSIVE_CACHE_DEPTH.with(|depth| depth.get() == 0) {
                Some(
                    TEST_CACHE_GATE
                        .read()
                        .unwrap_or_else(|poisoned| poisoned.into_inner()),
                )
            } else {
                None
            };
            match self.0.lock() {
                Ok(guard) => Ok(DomainGuard {
                    guard,
                    _shared_gate,
                }),
                Err(poisoned) => Err(std::sync::PoisonError::new(DomainGuard {
                    guard: poisoned.into_inner(),
                    _shared_gate,
                })),
            }
        }
    }

    #[cfg(not(test))]
    type DomainLock = Mutex<Domain>;

    static DOMAIN: OnceLock<Result<DomainLock, CudaError>> = OnceLock::new();
    static PTX_MODULE_LOADS: AtomicUsize = AtomicUsize::new(0);
    static SKIN_LUT_UPLOADS: AtomicUsize = AtomicUsize::new(0);
    static TEETH_LUT_UPLOADS: AtomicUsize = AtomicUsize::new(0);
    static HOST_TO_DEVICE_BYTES: AtomicUsize = AtomicUsize::new(0);
    static DEVICE_TO_HOST_BYTES: AtomicUsize = AtomicUsize::new(0);
    static DEVICE_ALLOCATIONS_TOTAL: AtomicUsize = AtomicUsize::new(0);
    static CONTEXT_SYNCS_TOTAL: AtomicUsize = AtomicUsize::new(0);
    const LUT_CACHE_SLOTS: usize = 2;
    // Two exact shapes cover preview/export interleaving; eviction waits before freeing.
    const COMPOSITE_BUFFER_SLOTS: usize = 2;
    const COMPOSITE_ARENA_ALIGN: usize = 256;
    const LUT_BUFFER_SLOTS: usize = 2;
    const TEETH_LUT_CACHE_SLOTS: usize = 2;
    // Two slots cover the common single-pass then four-input blend pair.
    // shortcut: only two exact shapes stay resident, add a byte-budgeted LRU if adapters interleave more.
    const GENERIC_STAGING_SLOTS: usize = 2;
    const NAMED_BUFFER_SLOTS: usize = 8;
    const JOB_ARENA_SLOTS: usize = 2;

    fn composite_arena_layout(
        sizes: [usize; 6],
    ) -> Result<(usize, [usize; 6]), CudaError> {
        let mut offsets = [0usize; 6];
        let mut allocation_bytes = 0usize;
        for (slot, size) in sizes.iter().copied().enumerate() {
            offsets[slot] = allocation_bytes;
            allocation_bytes = size
                .checked_add(COMPOSITE_ARENA_ALIGN - 1)
                .map(|value| value & !(COMPOSITE_ARENA_ALIGN - 1))
                .and_then(|aligned| allocation_bytes.checked_add(aligned))
                .ok_or(CudaError::Refused(Refusal::ValueOutOfRange(
                    "composite arena",
                )))?;
        }
        Ok((allocation_bytes, offsets))
    }

    #[derive(Debug)]
    struct CachedLut {
        bytes: Vec<u8>,
        ptr: CuPtr,
    }

    fn domain() -> Result<&'static DomainLock, CudaError> {
        // Do not poison the process-wide driver cache when CPU/another GPU is selected.
        use crate::native_infer::backend::{BackendKind,BackendRequest};
        if !BackendRequest::from_env().is_ok_and(|r|r.permits(BackendKind::Cuda)) {return Err(CudaError::Unavailable("AURORA_GPU_BACKEND excludes CUDA"));}
        match DOMAIN.get_or_init(|| Domain::open().map(DomainLock::new)) {
            Ok(domain) => Ok(domain),
            Err(error) => Err(error.clone()),
        }
    }

    pub struct Nvidia {
        image: &'static str,
        api: Api,
        name: String,
        compute_cap: (i32, i32),
        driver_version: i32,
        ptx_isa: (u32, u32),
        image_bytes: usize,
    }

    /// Records that work was queued on one explicit stream.
    ///
    /// Only one stream can be drained without a context-wide sync. A second
    /// distinct stream makes the pending set unprovable, so it degrades to the
    /// context synchronisation instead of waiting on half the work.
    ///
    /// Split out of [`Domain::note_stream_launch`] so the bookkeeping can be
    /// unit-tested without a driver: every async entry point (kernel launch,
    /// graph replay and both async copy directions) must funnel through it
    /// before a `DeviceBuffer`/`PinnedBuffer` drop is allowed to free memory.
    fn record_stream_pending(
        pipeline_pending: &mut bool,
        pipeline_stream: &mut usize,
        context_pending: &mut bool,
        stream: usize,
    ) {
        if *pipeline_pending && *pipeline_stream != stream {
            *pipeline_pending = false;
            *pipeline_stream = 0;
            *context_pending = true;
            return;
        }
        *pipeline_pending = true;
        *pipeline_stream = stream;
    }

    impl Domain {
        fn open() -> Result<Self, CudaError> {
            let api = load()?;
            let mut device: CuDevice = 0;
            let mut ctx: CuContext = ptr::null_mut();
            let mut version = 0;
            unsafe {
                check((api.init)(0), "cuInit")?;
                check((api.driver_version)(&mut version), "cuDriverGetVersion")?;
                check((api.device_get)(&mut device, 0), "cuDeviceGet")?;
                check((api.ctx_create)(&mut ctx, 0, device), "cuCtxCreate")?;
            }
            #[cfg(test)]
            count_context(1);
            let mut domain = Self {
                api,
                ctx: ctx as usize,
                modules: Vec::new(),
                pending: false,
                compute_cap: (0, 0),
                driver_version: version,
                pipeline_pending: false,
                pipeline_stream: 0,
                stream_syncs: 0,
                composite_buffers: Vec::new(),
                lut_buffers: Vec::new(),
                generic_staging: Vec::new(),
                named_buffers: Vec::new(),
                job_arenas: Vec::new(),
                skin_luts: Vec::new(),
                teeth_luts: Vec::new(),
                name: String::new(),
            };
            let mut name_buf = [0 as c_char; 256];
            let mut major = 0;
            let mut minor = 0;
            unsafe {
                check(
                    (domain.api.device_name)(name_buf.as_mut_ptr(), name_buf.len() as i32, device),
                    "cuDeviceGetName",
                )?;
                check(
                    (domain.api.device_attribute)(&mut major, ATTR_CC_MAJOR, device),
                    "cuDeviceGetAttribute",
                )?;
                check(
                    (domain.api.device_attribute)(&mut minor, ATTR_CC_MINOR, device),
                    "cuDeviceGetAttribute",
                )?;
            }
            domain.name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            domain.compute_cap = (major, minor);
            Ok(domain)
        }

        fn bind(&mut self) -> Result<(), CudaError> {
            unsafe {
                check(
                    (self.api.ctx_set_current)(self.ctx as CuContext),
                    "cuCtxSetCurrent",
                )
            }
        }

        fn load_module(api: &Api, text: &str) -> Result<CuModule, CudaError> {
            let mut image = text.as_bytes().to_vec();
            image.push(0);
            let mut module: CuModule = ptr::null_mut();
            PTX_MODULE_LOADS.fetch_add(1, Ordering::Relaxed);
            unsafe {
                check(
                    (api.module_load)(
                        &mut module,
                        image.as_ptr() as *const c_void,
                        0,
                        ptr::null_mut(),
                        ptr::null_mut(),
                    ),
                    "cuModuleLoadDataEx",
                )?;
            }
            Ok(module)
        }

        fn module(&mut self, image: &'static str) -> Result<LoadedModule, CudaError> {
            // Module cache hits may run on a different host thread, so binding
            // must precede the lookup rather than only the first JIT load.
            self.bind()?;
            if let Some(module) = self.modules.iter().find(|module| module.image == image) {
                return Ok(*module);
            }
            // E01: the three failure modes the driver reports as the same
            // opaque CUresult are separated here, before the image is handed to
            // the JIT. A `.target` newer than the device, or a driver older than
            // the image's ISA floor, is a typed refusal that names the cause.
            let audit = super::audit_ptx(image, self.driver_version, self.compute_cap);
            if let Some(reason) = audit.refusal() {
                super::runtime_bridge::note_failure(image, &CudaError::Unavailable(reason));
                return Err(CudaError::Unavailable(reason));
            }
            // A toolkit newer than the driver used to make the first load a
            // guaranteed error-222 round trip before the same text was loaded
            // again at a supported ISA. Re-stamping the header up front keeps
            // the cold path to one module load per image.
            let downgraded = match audit.verdict {
                super::PtxVerdict::Restamped { to, .. } => super::restamp_ptx(image, to),
                _ => None,
            };
            let preferred = downgraded.as_deref().unwrap_or(image);
            let module = Self::load_module(&self.api, preferred)?;
            let (isa, loaded) = (
                ptx_isa(preferred).ok_or(CudaError::Unavailable("ptx image"))?,
                preferred.len(),
            );
            let loaded_module = LoadedModule {
                image,
                module: module as usize,
                ptx_isa: isa,
                image_bytes: loaded,
            };
            self.modules.push(loaded_module);
            super::runtime_bridge::emit(super::runtime_bridge::GpuEvent::ModuleLoaded {
                image,
                bytes: loaded_module.image_bytes,
                ptx_isa: loaded_module.ptx_isa,
            });
            Ok(loaded_module)
        }

        fn synchronize_pending(&mut self) -> Result<(), CudaError> {
            // E02: work queued on the domain's own stream is not ordered
            // against the legacy default stream, so it must be drained first
            // (by a stream wait, not a context-wide stall) before any caller
            // reads host memory or the context is synchronised.
            self.drain_pipeline()?;
            if self.pending {
                count_context_sync();
                let image = self.modules.last().map_or(PTX, |module| module.image);
                unsafe { check((self.api.ctx_sync)(), "cuCtxSynchronize") }.map_err(|error| {
                    super::runtime_bridge::note_failure(image, &error);
                    error
                })?;
                self.pending = false;
                super::runtime_bridge::emit(super::runtime_bridge::GpuEvent::Synchronized);
            }
            Ok(())
        }

        /// Waits for exactly the domain stream, never the whole context.
        ///
        /// A context synchronisation also stalls unrelated work queued by other
        /// providers in this process; a stream wait does not. When the driver
        /// has no `cuStreamSynchronize`, the pending flag is promoted so the
        /// next [`Self::synchronize_pending`] drains it with the context call.
        /// Records work queued on one explicit stream.
        ///
        /// Only one stream can be drained without a context-wide sync. A second
        /// distinct stream makes the pending set unprovable, so it degrades to
        /// the context synchronisation instead of waiting on half the work.
        fn note_stream_launch(&mut self, stream: CuStream) {
            record_stream_pending(
                &mut self.pipeline_pending,
                &mut self.pipeline_stream,
                &mut self.pending,
                stream as usize,
            );
        }

        /// Waits for exactly the recorded stream, never the whole context.
        ///
        /// A context synchronisation also stalls unrelated work queued by other
        /// providers in this process; a stream wait does not. When the driver
        /// has no `cuStreamSynchronize`, the pending flag is promoted so the
        /// next [`Self::synchronize_pending`] drains it with the context call.
        fn drain_pipeline(&mut self) -> Result<(), CudaError> {
            if !self.pipeline_pending {
                return Ok(());
            }
            let stream = self.pipeline_stream;
            let Some(sync) = self.api.stream_sync.filter(|_| stream != 0) else {
                self.pipeline_pending = false;
                self.pipeline_stream = 0;
                self.pending = true;
                return Ok(());
            };
            self.pipeline_pending = false;
            self.pipeline_stream = 0;
            self.stream_syncs += 1;
            unsafe { check(sync(stream as CuStream), "cuStreamSynchronize") }.map_err(|error| {
                // The wait failed, so the work may still be in flight: hand the
                // drain to the context path rather than pretending it retired.
                self.pending = true;
                super::runtime_bridge::note_failure(
                    self.modules.last().map_or(PTX, |module| module.image),
                    &error,
                );
                error
            })
        }

        /// True when async copies and a stream wait are all available.
        fn pipeline_available(&self) -> bool {
            self.api.copy_in_async.is_some()
                && self.api.copy_out_async.is_some()
                && self.api.stream_sync.is_some()
        }

        fn composite_buffers(
            &mut self,
            uniforms: &Uniforms,
            sizes: [usize; 6],
        ) -> Result<[CuPtr; 6], CudaError> {
            let shape = BufferShape {
                width: uniforms.width,
                height: uniforms.height,
                stride: uniforms.stride,
            };
            if let Some(index) = self
                .composite_buffers
                .iter()
                .position(|entry| entry.matches(shape, &sizes))
            {
                let entry = self.composite_buffers.remove(index);
                let ptrs = std::array::from_fn(|slot| entry.buffers[slot].0);
                self.composite_buffers.push(entry);
                return Ok(ptrs);
            }
            if self.composite_buffers.len() == COMPOSITE_BUFFER_SLOTS {
                let evicted = self.composite_buffers.remove(0);
                self.free_composite_group(evicted, true)?;
            }
            let (allocation_bytes, offsets) = composite_arena_layout(sizes)?;
            let mut allocation: CuPtr = 0;
            unsafe {
                check(
                    (self.api.mem_alloc)(&mut allocation, allocation_bytes.max(1)),
                    "cuMemAlloc",
                )?;
            }
            count_device_allocation();
            let buffers: Vec<(CuPtr, usize)> = sizes
                .iter()
                .copied()
                .zip(offsets)
                .map(|(size, offset)| (allocation + offset as CuPtr, size))
                .collect();
            let ptrs = std::array::from_fn(|slot| buffers[slot].0);
            self.composite_buffers.push(CachedComposite {
                shape,
                allocation,
                buffers,
            });
            Ok(ptrs)
        }

        fn free_group(&mut self, buffers: Vec<(CuPtr, usize)>) -> Result<(), CudaError> {
            let mut first_error = Ok(());
            for (ptr, _) in buffers {
                unsafe {
                    if let Err(error) = check((self.api.mem_free)(ptr), "cuMemFree") {
                        if first_error.is_ok() {
                            first_error = Err(error);
                        }
                    }
                }
            }
            first_error
        }

        fn free_composite_group(
            &mut self,
            group: CachedComposite,
            sync: bool,
        ) -> Result<(), CudaError> {
            if sync {
                self.synchronize_pending()?;
            }
            unsafe { check((self.api.mem_free)(group.allocation), "cuMemFree") }
        }

        fn lut_buffers(
            &mut self,
            grid: (u32, u32),
            source_bytes: usize,
            mask_bytes: usize,
        ) -> Result<[CuPtr; 3], CudaError> {
            let shape = LutBufferShape {
                grid,
                source_bytes,
                mask_bytes,
            };
            if let Some(index) = self
                .lut_buffers
                .iter()
                .position(|entry| entry.matches(shape))
            {
                let entry = self.lut_buffers.remove(index);
                let ptrs = std::array::from_fn(|slot| entry.buffers[slot].0);
                self.lut_buffers.push(entry);
                return Ok(ptrs);
            }
            if self.lut_buffers.len() == LUT_BUFFER_SLOTS {
                self.synchronize_pending()?;
                let evicted = self.lut_buffers.remove(0);
                self.free_group(evicted.buffers)?;
            }
            let sizes = [source_bytes, source_bytes, mask_bytes];
            let mut allocations = Buffers {
                api: &self.api,
                ptrs: Vec::new(),
                pending_launch: false,
            };
            for size in sizes {
                allocations.alloc(size)?;
            }
            let buffers: Vec<_> = allocations.ptrs.drain(..).zip(sizes).collect();
            let ptrs = std::array::from_fn(|slot| buffers[slot].0);
            self.lut_buffers.push(CachedLutBuffers { shape, buffers });
            Ok(ptrs)
        }

        fn generic_staging(&mut self, shape: &StagingShape) -> Result<Vec<CuPtr>, CudaError> {
            if let Some(index) = self
                .generic_staging
                .iter()
                .position(|entry| &entry.shape == shape)
            {
                let entry = self.generic_staging.remove(index);
                let ptrs = entry.buffers.iter().map(|(ptr, _)| *ptr).collect();
                self.generic_staging.push(entry);
                return Ok(ptrs);
            }

            if self.generic_staging.len() == GENERIC_STAGING_SLOTS {
                self.synchronize_pending()?;
                let evicted = self.generic_staging.remove(0);
                for (ptr, _) in evicted.buffers {
                    unsafe {
                        let _ = (self.api.mem_free)(ptr);
                    }
                }
            }
            let mut allocations = Buffers {
                api: &self.api,
                ptrs: Vec::new(),
                pending_launch: false,
            };
            let mut sizes = shape.input_bytes.clone();
            if !shape.alias_input0 {
                sizes.push(shape.output_bytes);
            }
            for size in &sizes {
                allocations.alloc(*size)?;
            }
            let ptrs = allocations.ptrs.iter().copied().collect();
            let buffers = allocations.ptrs.drain(..).zip(sizes).collect();
            self.generic_staging.push(CachedStaging {
                shape: shape.clone(),
                buffers,
            });
            Ok(ptrs)
        }

        fn clear_generic_staging(&mut self) {
            for entry in self.generic_staging.drain(..) {
                for (ptr, _) in entry.buffers {
                    unsafe {
                        let _ = (self.api.mem_free)(ptr);
                    }
                }
            }
        }

        fn named_buffers(&mut self, shape: NamedBufferShape) -> Result<Vec<CuPtr>, CudaError> {
            if let Some(index) = self
                .named_buffers
                .iter()
                .position(|entry| entry.matches(&shape))
            {
                let entry = self.named_buffers.remove(index);
                let ptrs = entry.buffers.iter().map(|(ptr, _)| *ptr).collect();
                self.named_buffers.push(entry);
                return Ok(ptrs);
            }
            if self.named_buffers.len() == NAMED_BUFFER_SLOTS {
                self.synchronize_pending()?;
                let evicted = self.named_buffers.remove(0);
                self.free_group(evicted.buffers)?;
            }
            let mut allocations = Buffers {
                api: &self.api,
                ptrs: Vec::new(),
                pending_launch: false,
            };
            for size in &shape.sizes {
                allocations.alloc((*size).max(1))?;
            }
            let buffers: Vec<(CuPtr, usize)> = allocations
                .ptrs
                .drain(..)
                .zip(shape.sizes.iter().copied())
                .collect();
            let ptrs: Vec<CuPtr> = buffers.iter().map(|(ptr, _)| *ptr).collect();
            self.named_buffers
                .push(CachedNamedBuffers { shape, buffers });
            Ok(ptrs)
        }

        fn job_arena(&mut self, plan: &JobBufferPlan<'_>) -> Result<usize, CudaError> {
            if let Some(index) = self
                .job_arenas
                .iter()
                .position(|entry| entry.shape == plan.shape_key())
            {
                let entry = self.job_arenas.remove(index);
                self.job_arenas.push(entry);
                return Ok(self.job_arenas.len() - 1);
            }

            if self.job_arenas.len() == JOB_ARENA_SLOTS {
                self.synchronize_pending()?;
                let evicted = self.job_arenas.remove(0);
                self.free_group(vec![(evicted.ptr, evicted.bytes)])?;
            }

            let mut ptr: CuPtr = 0;
            unsafe {
                check(
                    (self.api.mem_alloc)(&mut ptr, plan.total_bytes()),
                    "cuMemAlloc",
                )?;
            }
            count_device_allocation();
            self.job_arenas.push(CachedJobArena {
                shape: plan.shape_key(),
                ptr,
                bytes: plan.total_bytes(),
                content_keys: vec![None; plan.len()],
                staging: vec![0; plan.total_bytes()],
            });
            Ok(self.job_arenas.len() - 1)
        }

        fn cached_skin_lut(&mut self, data: &[u8]) -> Result<CuPtr, CudaError> {
            if let Some(hit) = self.skin_luts.iter().find(|entry| entry.bytes == data) {
                return Ok(hit.ptr);
            }
            if self.skin_luts.len() == LUT_CACHE_SLOTS {
                self.synchronize_pending()?;
                let evicted = self.skin_luts.remove(0);
                unsafe {
                    let _ = (self.api.mem_free)(evicted.ptr);
                }
            }
            let mut ptr: CuPtr = 0;
            unsafe {
                check(
                    (self.api.mem_alloc)(&mut ptr, data.len().max(1)),
                    "cuMemAlloc",
                )?;
            }
            count_device_allocation();
            if let Err(error) = unsafe {
                check(
                    (self.api.copy_in)(ptr, data.as_ptr() as *const c_void, data.len()),
                    "cuMemcpyHtoD",
                )
            } {
                unsafe {
                    let _ = (self.api.mem_free)(ptr);
                }
                return Err(error);
            }
            HOST_TO_DEVICE_BYTES.fetch_add(data.len(), Ordering::Relaxed);
            SKIN_LUT_UPLOADS.fetch_add(1, Ordering::Relaxed);
            self.skin_luts.push(CachedLut {
                bytes: data.to_vec(),
                ptr,
            });
            Ok(ptr)
        }

        fn cached_teeth_lut(&mut self, data: &[u8]) -> Result<CuPtr, CudaError> {
            if let Some(hit) = self.teeth_luts.iter().find(|entry| entry.bytes == data) {
                return Ok(hit.ptr);
            }
            if self.teeth_luts.len() == TEETH_LUT_CACHE_SLOTS {
                // P1-3: a launch may still be sampling the evicted LUT. Drain
                // pending work first, exactly like `cached_skin_lut`, or the
                // in-flight kernel reads freed device memory.
                self.synchronize_pending()?;
                let evicted = self.teeth_luts.remove(0);
                unsafe {
                    let _ = (self.api.mem_free)(evicted.ptr);
                }
            }
            let mut ptr: CuPtr = 0;
            unsafe {
                check(
                    (self.api.mem_alloc)(&mut ptr, data.len().max(1)),
                    "cuMemAlloc",
                )?;
                check(
                    (self.api.copy_in)(ptr, data.as_ptr() as *const c_void, data.len()),
                    "cuMemcpyHtoD",
                )?;
            }
            count_device_allocation();
            TEETH_LUT_UPLOADS.fetch_add(1, Ordering::Relaxed);
            self.teeth_luts.push(CachedLut {
                bytes: data.to_vec(),
                ptr,
            });
            Ok(ptr)
        }
    }

    impl Drop for Domain {
        fn drop(&mut self) {
            let _ = self.synchronize_pending();
            // No stream is owned here: `pipeline_stream` only ever names a
            // caller's stream, so destroying it here would be a double free.
            for group in std::mem::take(&mut self.composite_buffers) {
                let _ = self.free_group(group.buffers);
            }
            for group in std::mem::take(&mut self.lut_buffers) {
                let _ = self.free_group(group.buffers);
            }
            self.clear_generic_staging();
            for group in std::mem::take(&mut self.named_buffers) {
                let _ = self.free_group(group.buffers);
            }
            for arena in std::mem::take(&mut self.job_arenas) {
                let _ = self.free_group(vec![(arena.ptr, arena.bytes)]);
            }
            for lut in self.skin_luts.drain(..) {
                unsafe {
                    let _ = (self.api.mem_free)(lut.ptr);
                }
            }
            for lut in self.teeth_luts.drain(..) {
                unsafe {
                    let _ = (self.api.mem_free)(lut.ptr);
                }
            }
            unsafe {
                let _ = (self.api.ctx_set_current)(self.ctx as CuContext);
                for module in self.modules.drain(..) {
                    let _ = (self.api.module_unload)(module.module as CuModule);
                }
                if self.ctx != 0 {
                    let _ = (self.api.ctx_destroy)(self.ctx as CuContext);
                }
                #[cfg(test)]
                count_context(-1);
            }
        }
    }

    struct Buffers<'a> {
        api: &'a Api,
        ptrs: Vec<CuPtr>,
        pending_launch: bool,
    }

    impl Buffers<'_> {
        fn alloc(&mut self, bytes: usize) -> Result<CuPtr, CudaError> {
            let mut ptr: CuPtr = 0;
            unsafe { check((self.api.mem_alloc)(&mut ptr, bytes), "cuMemAlloc")? };
            count_device_allocation();
            self.ptrs.push(ptr);
            Ok(ptr)
        }
    }

    impl Drop for Buffers<'_> {
        fn drop(&mut self) {
            if self.pending_launch {
                unsafe {
                    let _ = (self.api.ctx_sync)();
                }
            }
            for ptr in self.ptrs.drain(..) {
                unsafe {
                    let _ = (self.api.mem_free)(ptr);
                }
            }
        }
    }

    /// One owned device allocation, freed on drop. Crate-private so a backend
    /// that needs several buffers alive across two launches can hold them.
    #[allow(dead_code)] // consumed by `cuda_mesh`
    pub struct DeviceBuffer<'a> {
        ptr: CuPtr,
        bytes: usize,
        owner: std::marker::PhantomData<&'a Nvidia>,
    }

    impl DeviceBuffer<'_> {
        #[allow(dead_code)] // consumed by `cuda_mesh`
        pub fn handle(&self) -> u64 {
            self.ptr
        }
    }

    impl Drop for DeviceBuffer<'_> {
        fn drop(&mut self) {
            if let Ok(domain) = domain() {
                let mut domain = domain
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if domain.bind().is_ok() {
                    let _ = domain.synchronize_pending();
                    unsafe {
                        let _ = (domain.api.mem_free)(self.ptr);
                    }
                }
            }
        }
    }

    /// Page-locked host allocation (`cuMemAllocHost`): a DMA copy reads and
    /// writes it directly instead of staging through the driver's pageable
    /// bounce buffer.
    #[allow(dead_code)] // consumed by `nr_gpu` and `blemish_gainmap_cuda`
    pub struct PinnedBuffer<'a> {
        ptr: *mut c_void,
        bytes: usize,
        owner: std::marker::PhantomData<&'a Nvidia>,
    }

    #[allow(dead_code)] // consumed by `nr_gpu` and `blemish_gainmap_cuda`
    impl PinnedBuffer<'_> {
        pub fn bytes(&self) -> usize {
            self.bytes
        }

        pub fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.bytes) }
        }

        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.bytes) }
        }

        /// Raw address of the page-locked block, for a driver call that takes a
        /// bare host pointer.
        #[allow(dead_code)] // for a caller that hands the address to its own driver call
        pub fn as_ptr(&self) -> *mut c_void {
            self.ptr
        }

        pub fn copy_from(&mut self, data: &[u8]) {
            assert!(data.len() <= self.bytes, "pinned buffer too small");
            unsafe {
                ptr::copy_nonoverlapping(data.as_ptr(), self.ptr as *mut u8, data.len());
            }
        }

        pub fn copy_to(&self, out: &mut [u8]) {
            assert!(out.len() <= self.bytes, "pinned buffer too small");
            unsafe {
                ptr::copy_nonoverlapping(self.ptr as *const u8, out.as_mut_ptr(), out.len());
            }
        }

        /// [`Self::copy_to`] with a `Result` instead of an assert, for the
        /// download path where a short caller slice is bad input, not a bug.
        #[allow(dead_code)] // for the async readback path
        pub fn try_copy_to(&self, out: &mut [u8]) -> Result<(), Refusal> {
            if out.len() > self.bytes {
                return Err(Refusal::ShapeMismatch("pinned readback"));
            }
            self.copy_to(out);
            Ok(())
        }
    }

    impl Drop for PinnedBuffer<'_> {
        fn drop(&mut self) {
            if let Ok(domain) = domain() {
                let mut domain = domain
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if domain.bind().is_ok()
                    && let Some(free) = domain.api.mem_free_host
                {
                    let _ = domain.synchronize_pending();
                    unsafe {
                        let _ = free(self.ptr);
                    }
                }
            }
        }
    }

    /// A caller-owned host slice pinned in place (`cuMemHostRegister`), so an
    /// existing `Vec` can feed async copies without a host-side copy.
    #[allow(dead_code)] // consumed by `nr_gpu`
    pub struct HostRegistration<'a> {
        ptr: *mut c_void,
        bytes: usize,
        owner: std::marker::PhantomData<&'a mut [u8]>,
    }

    #[allow(dead_code)] // consumed by `nr_gpu`
    impl HostRegistration<'_> {
        pub fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.bytes) }
        }

        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.bytes) }
        }
    }

    impl Drop for HostRegistration<'_> {
        fn drop(&mut self) {
            if let Ok(domain) = domain() {
                let mut domain = domain
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if domain.bind().is_ok()
                    && let Some(unregister) = domain.api.mem_host_unregister
                {
                    unsafe {
                        let _ = unregister(self.ptr);
                    }
                }
            }
        }
    }

    /// A non-blocking stream so async copies and kernels do not serialise
    /// against the legacy default stream.
    #[allow(dead_code)] // consumed by `nr_gpu`
    pub struct Stream<'a> {
        ptr: CuStream,
        owner: std::marker::PhantomData<&'a Nvidia>,
    }

    impl Drop for Stream<'_> {
        fn drop(&mut self) {
            if let Ok(domain) = domain() {
                let mut domain = domain
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if domain.bind().is_ok() {
                    // Work may still be queued on this very stream; drain it
                    // before the handle disappears so a later read cannot wait
                    // on a destroyed stream.
                    if domain.pipeline_pending && domain.pipeline_stream == self.ptr as usize {
                        let _ = domain.drain_pipeline();
                    }
                    if let Some(destroy) = domain.api.stream_destroy {
                        unsafe {
                            let _ = destroy(self.ptr);
                        }
                    }
                }
            }
        }
    }

    impl Stream<'_> {
        /// Raw `CUstream` for a driver call that needs the handle itself.
        pub fn handle(&self) -> u64 {
            self.ptr as u64
        }
    }

    /// One `CUevent` used to order two streams without stopping the host.
    ///
    /// E02: a non-blocking replay stream and the legacy-stream copies around it
    /// are only ordered by an explicit wait. `cuStreamWaitEvent` queues that
    /// wait on the device, so the host thread never blocks; `cuEventSynchronize`
    /// is only needed when the caller must read the result.
    pub(crate) struct Event<'a> {
        ptr: CuEvent,
        api: Api,
        owner: std::marker::PhantomData<&'a Nvidia>,
    }

    // SAFETY: the event is driver-owned; every access happens while the
    // process-wide domain mutex is held and the context is current.
    unsafe impl Send for Event<'_> {}

    impl Event<'_> {
        pub fn handle(&self) -> u64 {
            self.ptr as u64
        }
    }

    impl Drop for Event<'_> {
        fn drop(&mut self) {
            let Some(destroy) = self.api.event_destroy else {
                return;
            };
            if let Ok(domain) = domain() {
                let mut domain = domain
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if domain.bind().is_ok() {
                    // An event that a queued wait still references must not be
                    // destroyed until that work retired.
                    let _ = domain.synchronize_pending();
                    unsafe {
                        let _ = destroy(self.ptr);
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // CUDA Graph: explicit-node recording and replay
    // -----------------------------------------------------------------------
    //
    // The native inference session walks the whole ONNX graph on the host and
    // issues one `cuLaunchKernel` per node; for `323773030.onnx` that walk is
    // 1,511 host-to-driver calls. A CUDA Graph turns the walk into one
    // `cuGraphLaunch`.
    //
    // Recording happens inside the launch path itself: while a recording is
    // armed on the calling thread, `launch_on_stream` appends a kernel node
    // whose argument *values* the driver copies at node creation, exactly like
    // `cuLaunchKernel` copies them at launch. Nothing executes during the
    // recording, so a pass that needs a host readback between two nodes cannot
    // be recorded by accident: those entry points flag the violation and the
    // recording is thrown away.
    //
    // Deliberately not stream capture (`cuStreamBeginCapture`): every operator
    // suite shares one process context and several dispatch on the legacy
    // default stream, which CUDA refuses to capture. Explicit nodes record the
    // same kernels whichever stream each dispatch names, and the replay stream
    // is chosen at launch time.

    /// One armed recording on the calling thread.
    struct Recording {
        api: Api,
        graph: CuGraph,
        /// Tail dependency: every node depends on the previous one, so the
        /// instantiated graph replays the dispatch order exactly.
        last: CuGraphNode,
        nodes: usize,
        violation: Option<&'static str>,
    }

    thread_local! {
        static RECORDING: std::cell::RefCell<Option<Recording>> =
            const { std::cell::RefCell::new(None) };
    }

    static GRAPH_NODES_RECORDED: AtomicUsize = AtomicUsize::new(0);
    static GRAPH_INSTANTIATIONS: AtomicUsize = AtomicUsize::new(0);
    static GRAPH_LAUNCHES: AtomicUsize = AtomicUsize::new(0);

    /// One instantiated CUDA Graph. A replay is a single `cuGraphLaunch`.
    pub(crate) struct GraphExec {
        api: Api,
        ptr: usize,
        nodes: usize,
        /// E02: the executable has been handed to `cuGraphUpload`, so the first
        /// replay does not also pay for moving its device work to the GPU.
        uploaded: bool,
    }

    // SAFETY: the executable holds only driver-owned state. Every access in
    // this module happens while the process-wide domain mutex is held and the
    // primary context has been made current on the calling thread, so moving
    // the handle between threads cannot race a replay or a destroy.
    unsafe impl Send for GraphExec {}

    impl GraphExec {
        pub(crate) fn node_count(&self) -> usize {
            self.nodes
        }

        /// True once [`Nvidia::graph_upload`] moved this executable's work to
        /// the device.
        #[allow(dead_code)] // read by the replay receipt and the A/B report
        pub(crate) fn is_uploaded(&self) -> bool {
            self.uploaded
        }
    }

    impl Drop for GraphExec {
        fn drop(&mut self) {
            let Some(destroy) = self.api.graph_exec_destroy else {
                return;
            };
            if let Ok(domain) = domain() {
                let mut domain = domain
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if domain.bind().is_ok() {
                    // A replay may still be in flight on a session stream.
                    unsafe {
                        let _ = (domain.api.ctx_sync)();
                        let _ = destroy(self.ptr as CuGraphExec);
                    }
                }
            }
        }
    }

    pub(crate) fn graph_record_active() -> bool {
        RECORDING.with(|cell| cell.borrow().is_some())
    }

    /// Flags the armed recording as non-static. A no-op when not recording.
    pub(crate) fn graph_record_violation(what: &'static str) {
        if !graph_record_active() {
            return;
        }
        RECORDING.with(|cell| {
            if let Some(recording) = cell.borrow_mut().as_mut()
                && recording.violation.is_none()
            {
                recording.violation = Some(what);
            }
        });
    }

    pub(crate) fn graph_record_nodes() -> usize {
        RECORDING.with(|cell| cell.borrow().as_ref().map_or(0, |recording| recording.nodes))
    }

    pub(crate) fn graph_record_first_violation() -> Option<&'static str> {
        RECORDING.with(|cell| cell.borrow().as_ref().and_then(|recording| recording.violation))
    }

    fn graph_record_bind() -> Result<(), GraphRecordError> {
        let domain = domain()?;
        let mut domain = domain
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        domain.bind()?;
        Ok(())
    }

    pub(crate) fn graph_record_begin() -> Result<(), GraphRecordError> {
        if graph_record_active() {
            return Err(GraphRecordError::NotStatic("nested graph recording"));
        }
        graph_record_bind()?;
        let domain = domain()?;
        let api = domain
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .api;
        for (available, what) in [
            (api.graph_create.is_some(), "cuGraphCreate"),
            (
                api.graph_add_kernel_node.is_some(),
                "cuGraphAddKernelNode",
            ),
            (api.graph_destroy.is_some(), "cuGraphDestroy"),
            (api.graph_launch.is_some(), "cuGraphLaunch"),
            (
                api.graph_exec_destroy.is_some(),
                "cuGraphExecDestroy",
            ),
            (
                api.graph_instantiate_with_flags.is_some() || api.graph_instantiate.is_some(),
                "cuGraphInstantiate",
            ),
        ] {
            if !available {
                return Err(GraphRecordError::Unavailable(what));
            }
        }
        let create = api
            .graph_create
            .ok_or(GraphRecordError::Unavailable("cuGraphCreate"))?;
        let mut graph: CuGraph = ptr::null_mut();
        unsafe {
            check(create(&mut graph, 0), "cuGraphCreate")?;
        }
        RECORDING.with(|cell| {
            *cell.borrow_mut() = Some(Recording {
                api,
                graph,
                last: ptr::null_mut(),
                nodes: 0,
                violation: None,
            });
        });
        Ok(())
    }

    pub(crate) fn graph_record_abort() {
        let recording = RECORDING.with(|cell| cell.borrow_mut().take());
        if let Some(recording) = recording
            && let Some(destroy) = recording.api.graph_destroy
        {
            let _ = graph_record_bind();
            unsafe {
                let _ = destroy(recording.graph);
            }
        }
    }

    pub(crate) fn graph_record_end() -> Result<GraphExec, GraphRecordError> {
        let recording = RECORDING
            .with(|cell| cell.borrow_mut().take())
            .ok_or(GraphRecordError::Unavailable("cuGraph recording"))?;
        let release = |api: &Api, graph: CuGraph| {
            if let Some(destroy) = api.graph_destroy {
                let _ = graph_record_bind();
                unsafe {
                    let _ = destroy(graph);
                }
            }
        };
        if let Some(what) = recording.violation {
            release(&recording.api, recording.graph);
            return Err(GraphRecordError::NotStatic(what));
        }
        if recording.nodes == 0 {
            release(&recording.api, recording.graph);
            return Err(GraphRecordError::Empty);
        }
        graph_record_bind()?;
        let mut exec: CuGraphExec = ptr::null_mut();
        let instantiated = if let Some(instantiate) = recording.api.graph_instantiate_with_flags {
            // flags = 0: keep the executable independent of the container graph.
            unsafe {
                check(
                    instantiate(&mut exec, recording.graph, 0, ptr::null_mut()),
                    "cuGraphInstantiateWithFlags",
                )
            }
        } else if let Some(instantiate) = recording.api.graph_instantiate {
            let mut error_node: CuGraphNode = ptr::null_mut();
            let mut log = vec![0 as c_char; 2048];
            unsafe {
                check(
                    instantiate(
                        &mut exec,
                        recording.graph,
                        &mut error_node,
                        log.as_mut_ptr(),
                        log.len(),
                    ),
                    "cuGraphInstantiate",
                )
            }
        } else {
            Err(CudaError::Unavailable("cuGraphInstantiate"))
        };
        // The container graph is only needed to build the executable; CUDA
        // keeps the instantiated copy.
        release(&recording.api, recording.graph);
        instantiated?;
        if exec.is_null() {
            return Err(GraphRecordError::NotStatic(
                "cuGraphInstantiate returned no executable",
            ));
        }
        GRAPH_INSTANTIATIONS.fetch_add(1, Ordering::Relaxed);
        GRAPH_NODES_RECORDED.fetch_add(recording.nodes, Ordering::Relaxed);
        Ok(GraphExec {
            api: recording.api,
            ptr: exec as usize,
            nodes: recording.nodes,
            uploaded: false,
        })
    }

    pub(crate) fn graph_metrics() -> GraphMetrics {
        GraphMetrics {
            nodes: GRAPH_NODES_RECORDED.load(Ordering::Relaxed),
            instantiations: GRAPH_INSTANTIATIONS.load(Ordering::Relaxed),
            launches: GRAPH_LAUNCHES.load(Ordering::Relaxed),
        }
    }

    /// Appends one kernel node instead of launching it.
    ///
    /// Returns `Ok(false)` when no recording is armed, so the caller falls
    /// through to the real `cuLaunchKernel`.
    fn record_kernel_node(
        function: &CuFunction,
        geometry: (u32, u32),
        block: (u32, u32),
        params: &mut [*mut c_void],
    ) -> Result<bool, CudaError> {
        if !graph_record_active() {
            return Ok(false);
        }
        RECORDING.with(|cell| {
            let mut guard = cell.borrow_mut();
            let Some(recording) = guard.as_mut() else {
                return Ok(false);
            };
            let add = recording
                .api
                .graph_add_kernel_node
                .ok_or(CudaError::Unavailable("cuGraphAddKernelNode"))?;
            let node_params = KernelNodeParams {
                func: *function,
                grid_dim_x: geometry.0,
                grid_dim_y: geometry.1,
                grid_dim_z: 1,
                block_dim_x: block.0,
                block_dim_y: block.1,
                block_dim_z: 1,
                shared_mem_bytes: 0,
                kernel_params: params.as_mut_ptr(),
                extra: ptr::null_mut(),
                kernel: ptr::null_mut(),
                ctx: ptr::null_mut(),
            };
            let dependency = recording.last;
            let (dependencies, dependency_count) = if dependency.is_null() {
                (ptr::null::<CuGraphNode>(), 0usize)
            } else {
                (&dependency as *const CuGraphNode, 1usize)
            };
            let mut node: CuGraphNode = ptr::null_mut();
            unsafe {
                check(
                    add(
                        &mut node,
                        recording.graph,
                        dependencies,
                        dependency_count,
                        &node_params,
                    ),
                    "cuGraphAddKernelNode",
                )?;
            }
            recording.last = node;
            recording.nodes += 1;
            Ok(true)
        })
    }

    impl Nvidia {
        /// Replays one instantiated graph on `stream`.
        ///
        /// The graph was recorded for one exact set of device pointers, so the
        /// caller must replay it against the same buffers it recorded with.
        pub(crate) fn graph_launch(
            &self,
            exec: &mut GraphExec,
            stream: &Stream<'_>,
        ) -> Result<(), CudaError> {
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()?;
            // E02: a replay is queued on the caller's stream. Mark the domain
            // pending so a later host read drains exactly that work; the flag
            // covers both the legacy default stream and a dedicated one because
            // `synchronize_pending` drains the pipeline stream first.
            let launch = domain
                .api
                .graph_launch
                .ok_or(CudaError::Unavailable("cuGraphLaunch"))?;
            unsafe {
                check(
                    launch(exec.ptr as CuGraphExec, stream.ptr),
                    "cuGraphLaunch",
                )
            }
            .map_err(|error| {
                super::runtime_bridge::note_failure(self.image, &error);
                error
            })?;
            GRAPH_LAUNCHES.fetch_add(1, Ordering::Relaxed);
            // E02: the replay is queued on the caller's stream, which is not
            // ordered against the legacy default stream. Recording *which*
            // stream lets a later host read wait on that stream instead of
            // stalling the whole context.
            domain.note_stream_launch(stream.ptr);
            Ok(())
        }

        /// Moves a graph executable's device work to the GPU ahead of the first
        /// replay (`cuGraphUpload`, CUDA 11.4+).
        ///
        /// Optional by design: a driver without the entry point only loses the
        /// warm-up, and the first replay then pays the transfer itself. The
        /// call is queued on `stream`, so it is ordered before a replay queued
        /// on the same stream.
        pub(crate) fn graph_upload(
            &self,
            exec: &mut GraphExec,
            stream: &Stream<'_>,
        ) -> Result<bool, CudaError> {
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()?;
            let Some(upload) = domain.api.graph_upload else {
                return Ok(false);
            };
            unsafe {
                check(
                    upload(exec.ptr as CuGraphExec, stream.ptr),
                    "cuGraphUpload",
                )
            }
            .map_err(|error| {
                super::runtime_bridge::note_failure(self.image, &error);
                error
            })?;
            exec.uploaded = true;
            domain.note_stream_launch(stream.ptr);
            Ok(true)
        }

        /// Records `event` after all work already queued on `stream`.
        pub fn event_record(
            &self,
            event: &Event<'_>,
            stream: &Stream<'_>,
        ) -> Result<(), CudaError> {
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()?;
            let record = domain
                .api
                .event_record
                .ok_or(CudaError::Unavailable("cuEventRecord"))?;
            unsafe { check(record(event.ptr, stream.ptr), "cuEventRecord") }
        }

        /// Queues `stream` behind `event` without blocking the host thread.
        ///
        /// This is the cross-stream ordering primitive: a legacy-stream upload
        /// waits for a replayed graph, or a replay stream waits for the copy
        /// that produced its inputs, with no `cuCtxSynchronize` in between.
        pub fn stream_wait_event(
            &self,
            stream: &Stream<'_>,
            event: &Event<'_>,
        ) -> Result<(), CudaError> {
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()?;
            let wait = domain
                .api
                .stream_wait_event
                .ok_or(CudaError::Unavailable("cuStreamWaitEvent"))?;
            // flags = 0: no spin, no per-thread default-stream special case.
            unsafe { check(wait(stream.ptr, event.ptr, 0), "cuStreamWaitEvent") }
        }

        /// Blocks the host until `event` has fired.
        pub fn event_sync(&self, event: &Event<'_>) -> Result<(), CudaError> {
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()?;
            let sync = domain
                .api
                .event_sync
                .ok_or(CudaError::Unavailable("cuEventSynchronize"))?;
            unsafe { check(sync(event.ptr), "cuEventSynchronize") }
        }

        /// Non-blocking completion check: `Ok(true)` when `event` has fired.
        pub fn event_ready(&self, event: &Event<'_>) -> Result<bool, CudaError> {
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()?;
            let query = domain
                .api
                .event_query
                .ok_or(CudaError::Unavailable("cuEventQuery"))?;
            match unsafe { query(event.ptr) } {
                CUDA_SUCCESS => Ok(true),
                CUDA_ERROR_NOT_READY => Ok(false),
                code => Err(CudaError::Driver("cuEventQuery", code)),
            }
        }

        /// Device-side milliseconds between two recorded events.
        ///
        /// Unlike `Instant::now` around a synchronous call, this measures only
        /// the work between the two markers, so queueing and host latency do not
        /// leak into the number.
        pub fn event_elapsed_ms(
            &self,
            start: &Event<'_>,
            end: &Event<'_>,
        ) -> Result<f32, CudaError> {
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()?;
            let elapsed = domain
                .api
                .event_elapsed
                .ok_or(CudaError::Unavailable("cuEventElapsedTime"))?;
            let mut millis = 0.0f32;
            unsafe { check(elapsed(&mut millis, start.ptr, end.ptr), "cuEventElapsedTime")? };
            Ok(millis)
        }

        /// Creates one event for stream ordering or device timing.
        pub fn create_event(&self, timing: bool) -> Result<Event<'_>, CudaError> {
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()?;
            let create = domain
                .api
                .event_create
                .ok_or(CudaError::Unavailable("cuEventCreate"))?;
            let flags = if timing {
                CU_EVENT_DEFAULT
            } else {
                CU_EVENT_DISABLE_TIMING
            };
            let mut ptr: CuEvent = ptr::null_mut();
            unsafe { check(create(&mut ptr, flags), "cuEventCreate")? };
            Ok(Event {
                ptr,
                api: domain.api,
                owner: std::marker::PhantomData,
            })
        }
    }

    /// A fixed group of device buffers, allocated once and reused across
    /// launches. Crate-private: a session that repeats the same job shape should
    /// not pay `cuMemAlloc` per launch.
    #[allow(dead_code)] // consumed by the O1h session benchmark
    pub(crate) struct DeviceSet<'a> {        buffers: Vec<(CuPtr, usize)>,
        owner: std::marker::PhantomData<&'a Nvidia>,
    }

    #[allow(dead_code)] // consumed by the O1h session benchmark
    impl DeviceSet<'_> {
        pub(crate) fn handle(&self, index: usize) -> u64 {
            self.buffers[index].0
        }

        pub(crate) fn len(&self) -> usize {
            self.buffers.len()
        }
    }

    impl Drop for DeviceSet<'_> {
        fn drop(&mut self) {
            if let Ok(domain) = domain() {
                let mut domain = domain
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if domain.bind().is_ok() {
                    let _ = domain.synchronize_pending();
                    for (ptr, _) in self.buffers.drain(..) {
                        unsafe {
                            let _ = (domain.api.mem_free)(ptr);
                        }
                    }
                }
            }
        }
    }

    /// A bounded operation over one exact-shape group from the shared pool.
    /// The domain remains locked until the caller finishes its CPU readback.
    pub struct BufferSession<'a> {
        gpu: &'a Nvidia,
        domain: &'a mut Domain,
        module: CuModule,
        sizes: Vec<usize>,
        ptrs: Vec<CuPtr>,
    }

    impl BufferSession<'_> {
        pub fn handle(&self, index: usize) -> u64 {
            self.ptrs[index]
        }

        pub fn upload(&mut self, index: usize, data: &[u8]) -> Result<(), CudaError> {
            let ptr = self.checked_ptr(index, data.len())?;
            self.gpu.upload(ptr, data)
        }

        pub fn launch(
            &mut self,
            kernel: &'static str,
            geometry: (u32, u32),
            block: (u32, u32),
            params: &mut [*mut c_void],
        ) -> Result<Dispatch, CudaError> {
            let api = self.domain.api;
            let dispatch =
                self.gpu
                    .launch_on(&api, self.module, kernel, geometry, block, params)?;
            self.domain.pending = true;
            Ok(dispatch)
        }

        /// Runs a kernel from another PTX image already loadable in this
        /// session's context. Every module shares the device context, so a
        /// chained stage reads and writes the same buffers without a roundtrip.
        pub fn launch_from_image(
            &mut self,
            image: &'static str,
            kernel: &'static str,
            geometry: (u32, u32),
            block: (u32, u32),
            params: &mut [*mut c_void],
        ) -> Result<Dispatch, CudaError> {
            let module = self.domain.module(image)?.module as CuModule;
            let api = self.domain.api;
            let dispatch = self.gpu.launch_on(&api, module, kernel, geometry, block, params)?;
            self.domain.pending = true;
            Ok(dispatch)
        }

        pub fn download(&mut self, index: usize, data: &mut [u8]) -> Result<(), CudaError> {
            let ptr = self.checked_ptr(index, data.len())?;
            self.gpu.download(ptr, data)
        }

        pub fn upload_pinned(
            &mut self,
            index: usize,
            data: &PinnedBuffer,
        ) -> Result<(), CudaError> {
            let ptr = self.checked_ptr(index, data.bytes)?;
            let api = self.domain.api;
            unsafe {
                check(
                    (api.copy_in)(ptr, data.ptr as *const c_void, data.bytes),
                    "cuMemcpyHtoD(pinned)",
                )
            }?;
            HOST_TO_DEVICE_BYTES.fetch_add(data.bytes, Ordering::Relaxed);
            Ok(())
        }

        pub fn download_pinned(
            &mut self,
            index: usize,
            data: &mut PinnedBuffer,
        ) -> Result<(), CudaError> {
            let ptr = self.checked_ptr(index, data.bytes)?;
            let api = self.domain.api;
            unsafe {
                check(
                    (api.copy_out)(data.ptr, ptr, data.bytes),
                    "cuMemcpyDtoH(pinned)",
                )
            }?;
            DEVICE_TO_HOST_BYTES.fetch_add(data.bytes, Ordering::Relaxed);
            Ok(())
        }

        pub fn copy_from_device(
            &mut self,
            dst: usize,
            src: usize,
            bytes: usize,
        ) -> Result<(), CudaError> {
            let dst = self.checked_ptr(dst, bytes)?;
            let src = self.checked_ptr(src, bytes)?;
            self.gpu.copy_from_device(dst, src, bytes)
        }

        pub fn mark_consumed(&mut self) {
            self.domain.pending = false;
        }

        fn checked_ptr(&self, index: usize, bytes: usize) -> Result<CuPtr, CudaError> {
            match (self.ptrs.get(index), self.sizes.get(index)) {
                (Some(ptr), Some(size)) if *size == bytes => Ok(*ptr),
                _ => Err(CudaError::Refused(Refusal::ShapeMismatch(
                    "reusable buffer",
                ))),
            }
        }
    }

    /// One job-wide view over the shared device arena. The arena is allocated
    /// and uploaded once before this session is handed to the caller; every
    /// face/body/repair/historical payload address comes from the same base.
    pub struct JobBufferSession<'a> {
        gpu: &'a Nvidia,
        domain: &'a mut Domain,
        module: CuModule,
        arena: CuPtr,
        roles: Vec<(JobBufferRole, u16)>,
        offsets: Vec<usize>,
        sizes: Vec<usize>,
        receipt: JobUploadReceipt,
    }

    impl JobBufferSession<'_> {
        pub fn receipt(&self) -> JobUploadReceipt {
            self.receipt
        }

        pub fn handle(&self, role: JobBufferRole, ordinal: u16) -> Result<u64, CudaError> {
            let index = self
                .roles
                .iter()
                .position(|candidate| *candidate == (role, ordinal))
                .ok_or(CudaError::Refused(Refusal::MissingInput(
                    "CUDA job buffer role",
                )))?;
            Ok(self.arena + self.offsets[index] as u64)
        }

        pub fn launch(
            &mut self,
            kernel: &'static str,
            geometry: (u32, u32),
            block: (u32, u32),
            params: &mut [*mut c_void],
        ) -> Result<Dispatch, CudaError> {
            let api = self.domain.api;
            let dispatch =
                self.gpu
                    .launch_on(&api, self.module, kernel, geometry, block, params)?;
            self.domain.pending = true;
            Ok(dispatch)
        }

        pub fn mark_consumed(&mut self) {
            self.domain.pending = false;
        }

        pub fn payload_bytes(&self, role: JobBufferRole, ordinal: u16) -> Option<usize> {
            self.roles
                .iter()
                .position(|candidate| *candidate == (role, ordinal))
                .map(|index| self.sizes[index])
        }

        pub fn download_f32(
            &mut self,
            role: JobBufferRole,
            ordinal: u16,
            values: &mut [f32],
        ) -> Result<(), CudaError> {
            let ptr = self.handle(role, ordinal)?;
            if self.payload_bytes(role, ordinal) != values.len().checked_mul(4) {
                return Err(CudaError::Refused(Refusal::ShapeMismatch(
                    "CUDA job f32 readback",
                )));
            }
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    values.as_mut_ptr().cast::<u8>(),
                    std::mem::size_of_val(values),
                )
            };
            self.gpu.download(ptr, bytes)?;
            self.domain.pending = false;
            Ok(())
        }
    }

    fn grid(width: u32, height: u32) -> (u32, u32) {
        (
            width.div_ceil(BLOCK.0).max(1),
            height.div_ceil(BLOCK.1).max(1),
        )
    }

    /// Active pixels of each row, skipping `stride - width` padding columns.
    fn rows<'a>(
        values: &'a [f32],
        uniforms: &Uniforms,
        per_pixel: usize,
    ) -> impl Iterator<Item = &'a [f32]> + 'a {
        let stride = uniforms.stride as usize * per_pixel;
        let active = uniforms.width as usize * per_pixel;
        (0..uniforms.height as usize).map(move |row| &values[row * stride..row * stride + active])
    }

    /// Scalar values must be finite; the kernel writes NaN straight through.
    fn check_pixels(values: &[f32], uniforms: &Uniforms) -> Result<(), Refusal> {
        if rows(values, uniforms, 4).any(|row| row.iter().any(|value| !value.is_finite())) {
            return Err(Refusal::ValueOutOfRange("pixel"));
        }
        Ok(())
    }

    /// Masks are weights: `.r`/`.b` and the skin plane must be finite and in
    /// `[0,1]`, exactly as `composite_pixel` requires.
    fn check_masks(mask: &[f32], skin_mask: &[f32], uniforms: &Uniforms) -> Result<(), Refusal> {
        let weight = |value: f32| value.is_finite() && (0.0..=1.0).contains(&value);
        let mask_bad = rows(mask, uniforms, 4).any(|row| {
            row.chunks_exact(4)
                .any(|pixel| !weight(pixel[0]) || !weight(pixel[2]))
        });
        let skin_bad =
            rows(skin_mask, uniforms, 1).any(|row| row.iter().any(|value| !weight(*value)));
        if mask_bad || skin_bad {
            return Err(Refusal::ValueOutOfRange("mask"));
        }
        Ok(())
    }

    fn rgba_f32(image: &Image) -> Vec<f32> {
        image
            .pixels
            .iter()
            .map(|byte| *byte as f32 / 255.0)
            .collect()
    }

    fn quantize(values: &[f32], source: &Image) -> Image {
        let mut out = source.clone();
        for (index, value) in values.iter().enumerate() {
            out.pixels[index] = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        out
    }

    impl Nvidia {
        pub(crate) fn device_label(&self) -> String {
            format!("{} · SM {}.{}",self.name,self.compute_cap.0,self.compute_cap.1)
        }
        /// Returns a handle to the process domain's cached P15 module.
        pub fn open() -> Result<Self, CudaError> {
            Self::open_image(PTX)
        }

        /// Returns a handle after ensuring this PTX image is in the cached domain.
        pub(crate) fn open_image(image: &'static str) -> Result<Self, CudaError> {
            let domain = domain().map_err(|error| {
                super::runtime_bridge::note_failure(image, &error);
                error
            })?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let module = domain.module(image).map_err(|error| {
                super::runtime_bridge::note_failure(image, &error);
                error
            })?;
            Ok(Self {
                image,
                api: domain.api,
                name: domain.name.clone(),
                compute_cap: domain.compute_cap,
                driver_version: domain.driver_version,
                ptx_isa: module.ptx_isa,
                image_bytes: module.image_bytes,
            })
        }

        /// Kept for the LUT session API. The operation lock is already
        /// released between calls, so this only refreshes the current context.
        pub(crate) fn resume(&mut self) -> Result<(), CudaError> {
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()
        }

        /// Kept for the LUT session API. All work is synchronous at this
        /// boundary, and no lock is held after the operation returns.
        pub(crate) fn suspend(&mut self) -> Result<(), CudaError> {
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()?;
            domain.synchronize_pending()
        }

        /// Crate-private: load another recovered image through the same guarded
        /// opener and the same 222-only retry.
        #[allow(dead_code)] // consumed by `cuda_lut`, which lib.rs mounts separately
        pub fn open_ptx(image: &'static str) -> Result<Self, CudaError> {
            Self::open_image(image)
        }

        #[cfg(test)]
        pub(crate) fn clear_composite_buffers(&self) -> Result<(), CudaError> {
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()?;
            domain.synchronize_pending()?;
            for group in std::mem::take(&mut domain.composite_buffers) {
                domain.free_composite_group(group, false)?;
            }
            Ok(())
        }

        #[cfg(test)]
        pub(crate) fn clear_generic_staging(&self) -> Result<(), CudaError> {
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()?;
            domain.synchronize_pending()?;
            domain.clear_generic_staging();
            Ok(())
        }

        fn with_domain<T>(
            &self,
            call: impl FnOnce(&mut Domain, CuModule) -> Result<T, CudaError>,
        ) -> Result<T, CudaError> {
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let module = domain.module(self.image)?.module as CuModule;
            call(&mut domain, module)
        }

        /// Crate-private: run one loaded kernel over byte buffers, reusing the
        /// allocate/upload/launch/download path of the P15 stages.
        ///
        /// Parameters are `(inputs..., output, uniforms)`: the output has the
        /// length of `inputs[0]`, and `uniform_bytes` is the kernel's by-value
        /// argument block, whose size the PTX signature fixes.
        #[allow(dead_code)] // consumed by `cuda_lut`, which lib.rs mounts separately
        pub(crate) fn run_u8(
            &self,
            kernel: &'static str,
            grid: (u32, u32),
            inputs: &[&[u8]],
            uniform_bytes: &[u8],
        ) -> Result<(Vec<u8>, Dispatch), CudaError> {
            self.run_u8_with_init(kernel, grid, inputs, uniform_bytes, None)
        }

        /// Runs a chain of kernels over one cached staging group. Only the
        /// final output returns to the host; intermediate slots stay on device.
        pub(crate) fn run_u8_chain(
            &self,
            stages: &[ChainStage<'_>],
            slot_bytes: &[usize],
            uploads: &[(usize, &[u8])],
            output_slot: usize,
        ) -> Result<(Vec<u8>, Vec<Dispatch>), CudaError> {
            if slot_bytes.len() < 2 || output_slot + 1 != slot_bytes.len() {
                return Err(CudaError::Refused(Refusal::ShapeMismatch("chain slots")));
            }
            for &(slot, data) in uploads {
                if slot >= slot_bytes.len() - 1 || data.len() != slot_bytes[slot] {
                    return Err(CudaError::Refused(Refusal::ShapeMismatch("chain upload")));
                }
            }
            for stage in stages {
                if stage.uniforms.is_empty() || stage.uniforms.len() % 4 != 0 {
                    return Err(CudaError::Refused(Refusal::ShapeMismatch("uniforms")));
                }
                if stage.output >= slot_bytes.len()
                    || stage.inputs.iter().any(|&slot| slot >= slot_bytes.len())
                    || stage.lut.is_some_and(|slot| slot >= slot_bytes.len())
                    || stage.init_from.is_some_and(|slot| slot >= slot_bytes.len())
                {
                    return Err(CudaError::Refused(Refusal::ShapeMismatch("chain stage")));
                }
            }
            let output_bytes = slot_bytes[output_slot];
            let shape = StagingShape {
                input_count: slot_bytes.len() - 1,
                input_bytes: slot_bytes[..slot_bytes.len() - 1].to_vec(),
                output_bytes,
                alias_input0: false,
            };

            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let module = domain.module(self.image)?.module as CuModule;
            let api = domain.api;
            let buffers = domain.generic_staging(&shape)?;
            for &(slot, data) in uploads {
                self.upload(buffers[slot], data)?;
            }

            let mut dispatches = Vec::with_capacity(stages.len());
            for stage in stages {
                let mut args: Vec<CuPtr> = stage.inputs.iter().map(|&slot| buffers[slot]).collect();
                let mut params: Vec<*mut c_void> = args
                    .iter_mut()
                    .map(|arg| arg as *mut CuPtr as *mut c_void)
                    .collect();
                if stage.lut_arg {
                    let mut lut = stage.lut.map_or(0, |slot| buffers[slot]);
                    params.push(&mut lut as *mut CuPtr as *mut c_void);
                }
                if let Some(slot) = stage.init_from {
                    self.copy_from_device(
                        buffers[stage.output],
                        buffers[slot],
                        slot_bytes[stage.output],
                    )?;
                }
                let mut output = buffers[stage.output];
                params.push(&mut output as *mut CuPtr as *mut c_void);
                let mut block = stage.uniforms.to_vec();
                params.push(block.as_mut_ptr() as *mut c_void);
                match self.launch_on(&api, module, stage.kernel, stage.grid, BLOCK, &mut params) {
                    Ok(dispatch) => {
                        domain.pending = true;
                        dispatches.push(dispatch);
                    }
                    Err(error) => {
                        let _ = domain.synchronize_pending();
                        return Err(error);
                    }
                }
            }

            let mut output = vec![0u8; output_bytes];
            let downloaded = self.download(buffers[output_slot], &mut output);
            if downloaded.is_ok() {
                domain.pending = false;
            }
            downloaded?;
            Ok((output, dispatches))
        }

        /// Run RGBA8 + mask + one LUT while retaining the LUT on device.
        pub(crate) fn run_u8_cached_lut(
            &self,
            kernel: &'static str,
            grid: (u32, u32),
            source: &[u8],
            mask: &[u8],
            lut: &[u8],
            uniform_bytes: &[u8],
        ) -> Result<(Vec<u8>, Dispatch), CudaError> {
            if source.is_empty() || uniform_bytes.is_empty() || uniform_bytes.len() % 4 != 0 {
                return Err(CudaError::Refused(Refusal::ShapeMismatch("buffers")));
            }
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let module = domain.module(self.image)?.module as CuModule;
            let api = domain.api;
            let [source_ptr, output_ptr, mask_ptr] =
                domain.lut_buffers(grid, source.len(), mask.len())?;
            self.upload(source_ptr, source)?;
            self.upload(mask_ptr, mask)?;
            let lut_ptr = domain.cached_skin_lut(lut)?;

            let mut source_arg = source_ptr;
            let mut mask_arg = mask_ptr;
            let mut lut_arg = lut_ptr;
            let mut output_arg = output_ptr;
            let mut block = uniform_bytes.to_vec();
            let mut params: [*mut c_void; 5] = [
                &mut source_arg as *mut CuPtr as *mut c_void,
                &mut mask_arg as *mut CuPtr as *mut c_void,
                &mut lut_arg as *mut CuPtr as *mut c_void,
                &mut output_arg as *mut CuPtr as *mut c_void,
                block.as_mut_ptr() as *mut c_void,
            ];
            let dispatch = self.launch_on(&api, module, kernel, grid, BLOCK, &mut params)?;
            domain.pending = true;
            let mut output = vec![0u8; source.len()];
            let downloaded = self.download(output_ptr, &mut output);
            if downloaded.is_ok() {
                domain.pending = false;
            }
            downloaded?;
            Ok((output, dispatch))
        }

        /// Run a byte kernel while retaining selected inputs in the process-wide
        /// LUT cache. Non-cached inputs still use the exact-shape staging path.
        pub(crate) fn run_u8_cached_luts(
            &self,
            kernel: &'static str,
            grid: (u32, u32),
            inputs: &[&[u8]],
            cached_inputs: &[usize],
            uniform_bytes: &[u8],
        ) -> Result<(Vec<u8>, Dispatch), CudaError> {
            self.run_u8_mode(
                kernel,
                grid,
                inputs,
                uniform_bytes,
                None,
                false,
                cached_inputs,
            )
        }

        /// Run two LUT stages without returning the intermediate image to the host.
        pub(crate) fn run_u8_cached_lut_chain(
            &self,
            kernel: &'static str,
            grid: (u32, u32),
            source: &[u8],
            mask: &[u8],
            first_lut: &[u8],
            second_lut: &[u8],
            first_uniforms: &[u8],
            second_uniforms: &[u8],
        ) -> Result<(Vec<u8>, Vec<Dispatch>), CudaError> {
            if source.is_empty()
                || first_uniforms.is_empty()
                || first_uniforms.len() % 4 != 0
                || second_uniforms.is_empty()
                || second_uniforms.len() % 4 != 0
            {
                return Err(CudaError::Refused(Refusal::ShapeMismatch("buffers")));
            }
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let module = domain.module(self.image)?.module as CuModule;
            let api = domain.api;
            // The first kernel writes the scratch image; the second reads it and
            // writes back into the original allocation for the sole download.
            let [image_ptr, scratch_ptr, mask_ptr] =
                domain.lut_buffers(grid, source.len(), mask.len())?;
            self.upload(image_ptr, source)?;
            self.upload(mask_ptr, mask)?;
            let first_lut_ptr = domain.cached_skin_lut(first_lut)?;
            let second_lut_ptr = domain.cached_skin_lut(second_lut)?;

            let mut first_source = image_ptr;
            let mut first_mask = mask_ptr;
            let mut first_lut_arg = first_lut_ptr;
            let mut first_output = scratch_ptr;
            let mut first_block = first_uniforms.to_vec();
            let mut first_params: [*mut c_void; 5] = [
                &mut first_source as *mut CuPtr as *mut c_void,
                &mut first_mask as *mut CuPtr as *mut c_void,
                &mut first_lut_arg as *mut CuPtr as *mut c_void,
                &mut first_output as *mut CuPtr as *mut c_void,
                first_block.as_mut_ptr() as *mut c_void,
            ];
            let first_dispatch =
                match self.launch_on(&api, module, kernel, grid, BLOCK, &mut first_params) {
                    Ok(dispatch) => dispatch,
                    Err(error) => {
                        let _ = domain.synchronize_pending();
                        return Err(error);
                    }
                };
            domain.pending = true;

            let mut second_source = scratch_ptr;
            let mut second_mask = mask_ptr;
            let mut second_lut_arg = second_lut_ptr;
            let mut second_output = image_ptr;
            let mut second_block = second_uniforms.to_vec();
            let mut second_params: [*mut c_void; 5] = [
                &mut second_source as *mut CuPtr as *mut c_void,
                &mut second_mask as *mut CuPtr as *mut c_void,
                &mut second_lut_arg as *mut CuPtr as *mut c_void,
                &mut second_output as *mut CuPtr as *mut c_void,
                second_block.as_mut_ptr() as *mut c_void,
            ];
            let second_dispatch =
                match self.launch_on(&api, module, kernel, grid, BLOCK, &mut second_params) {
                    Ok(dispatch) => dispatch,
                    Err(error) => {
                        let _ = domain.synchronize_pending();
                        return Err(error);
                    }
                };
            let mut output = vec![0u8; source.len()];
            let downloaded = self.download(image_ptr, &mut output);
            if downloaded.is_ok() {
                domain.pending = false;
            }
            downloaded?;
            Ok((output, vec![first_dispatch, second_dispatch]))
        }

        /// Reuse `inputs[0]` as the output allocation. The kernel must read the
        /// source pixel before writing that same pixel in every code path.
        pub(crate) fn run_u8_inplace(
            &self,
            kernel: &'static str,
            grid: (u32, u32),
            inputs: &[&[u8]],
            uniform_bytes: &[u8],
        ) -> Result<(Vec<u8>, Dispatch), CudaError> {
            self.run_u8_mode(kernel, grid, inputs, uniform_bytes, None, true, &[])
        }

        /// Same as [`Self::run_u8`], but optionally seeds the output buffer from
        /// one input before launch. ROI kernels that only write inside the ROI
        /// need this so pixels outside the ROI keep the source bytes.
        #[allow(dead_code)]
        pub(crate) fn run_u8_with_init(
            &self,
            kernel: &'static str,
            grid: (u32, u32),
            inputs: &[&[u8]],
            uniform_bytes: &[u8],
            init_output_from: Option<usize>,
        ) -> Result<(Vec<u8>, Dispatch), CudaError> {
            self.run_u8_mode(
                kernel,
                grid,
                inputs,
                uniform_bytes,
                init_output_from,
                false,
                &[],
            )
        }

        /// Run a kernel whose optional LUT argument follows the regular inputs.
        pub(crate) fn run_u8_with_init_optional_lut(
            &self,
            kernel: &'static str,
            grid: (u32, u32),
            inputs: &[&[u8]],
            lut: Option<&[u8]>,
            uniform_bytes: &[u8],
            init_output_from: usize,
        ) -> Result<(Vec<u8>, Dispatch), CudaError> {
            let output_bytes = inputs.first().map_or(0, |first| first.len());
            if output_bytes == 0 || uniform_bytes.is_empty() || uniform_bytes.len() % 4 != 0 {
                return Err(CudaError::Refused(Refusal::ShapeMismatch("buffers")));
            }
            let seed =
                inputs
                    .get(init_output_from)
                    .ok_or(CudaError::Refused(Refusal::ShapeMismatch(
                        "init_output_from",
                    )))?;
            if seed.len() != output_bytes {
                return Err(CudaError::Refused(Refusal::ShapeMismatch(
                    "init_output_from",
                )));
            }
            let output_slot = inputs.len();
            let lut_slot = lut.map(|_| output_slot + 1);
            let mut sizes = inputs.iter().map(|input| input.len()).collect::<Vec<_>>();
            sizes.push(output_bytes);
            if let Some(lut) = lut {
                sizes.push(lut.len());
            }

            self.with_reusable_buffers(
                "cuda.run_u8_with_init_optional_lut",
                &sizes,
                |buffers| {
                    for (index, input) in inputs.iter().enumerate() {
                        buffers.upload(index, input)?;
                    }
                    buffers.copy_from_device(output_slot, init_output_from, output_bytes)?;
                    if let (Some(slot), Some(lut)) = (lut_slot, lut) {
                        buffers.upload(slot, lut)?;
                    }

                    let mut args = (0..inputs.len())
                        .map(|index| buffers.handle(index))
                        .collect::<Vec<_>>();
                    let mut params = args
                        .iter_mut()
                        .map(|arg| arg as *mut CuPtr as *mut c_void)
                        .collect::<Vec<_>>();
                    let mut lut_arg = lut_slot.map_or(0, |slot| buffers.handle(slot));
                    params.push(&mut lut_arg as *mut CuPtr as *mut c_void);
                    let mut output_arg = buffers.handle(output_slot);
                    params.push(&mut output_arg as *mut CuPtr as *mut c_void);
                    let mut block = uniform_bytes.to_vec();
                    params.push(block.as_mut_ptr() as *mut c_void);

                    let dispatch = buffers.launch(kernel, grid, BLOCK, &mut params)?;
                    let mut output = vec![0u8; output_bytes];
                    buffers.download(output_slot, &mut output)?;
                    buffers.mark_consumed();
                    Ok((output, dispatch))
                },
            )
        }

        fn run_u8_mode(
            &self,
            kernel: &'static str,
            grid: (u32, u32),
            inputs: &[&[u8]],
            uniform_bytes: &[u8],
            init_output_from: Option<usize>,
            alias_input0: bool,
            cached_inputs: &[usize],
        ) -> Result<(Vec<u8>, Dispatch), CudaError> {
            let output_bytes = inputs.first().map_or(0, |first| first.len());
            if output_bytes == 0 || uniform_bytes.is_empty() || uniform_bytes.len() % 4 != 0 {
                return Err(CudaError::Refused(Refusal::ShapeMismatch("buffers")));
            }
            if cached_inputs.iter().any(|&index| index >= inputs.len()) {
                return Err(CudaError::Refused(Refusal::ShapeMismatch("cached_inputs")));
            }
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let module = domain.module(self.image)?.module as CuModule;
            let api = domain.api;
            let shape = StagingShape {
                input_count: inputs.len(),
                input_bytes: inputs.iter().map(|input| input.len()).collect(),
                output_bytes,
                alias_input0,
            };
            let buffers = domain.generic_staging(&shape)?;
            let output = if alias_input0 {
                buffers[0]
            } else {
                buffers[shape.input_count]
            };
            for (index, (ptr, input)) in buffers
                .iter()
                .take(shape.input_count)
                .zip(inputs)
                .enumerate()
            {
                if !cached_inputs.contains(&index) {
                    self.upload(*ptr, input)?;
                }
            }
            let mut cached_ptrs = Vec::with_capacity(cached_inputs.len());
            for &index in cached_inputs {
                cached_ptrs.push((index, domain.cached_teeth_lut(inputs[index])?));
            }
            if let Some(index) = init_output_from {
                let seed = inputs
                    .get(index)
                    .ok_or(CudaError::Refused(Refusal::ShapeMismatch(
                        "init_output_from",
                    )))?;
                if seed.len() != output_bytes {
                    return Err(CudaError::Refused(Refusal::ShapeMismatch(
                        "init_output_from",
                    )));
                }
                self.copy_from_device(output, buffers[index], output_bytes)?;
            }

            let count = shape.input_count;
            let mut params: Vec<*mut c_void> = Vec::with_capacity(count + 2);
            let mut args = buffers[..count].to_vec();
            for &(index, ptr) in &cached_ptrs {
                args[index] = ptr;
            }
            for arg in &mut args {
                params.push(arg as *mut CuPtr as *mut c_void);
            }
            let mut output_arg = output;
            params.push(&mut output_arg as *mut CuPtr as *mut c_void);
            let mut block = uniform_bytes.to_vec();
            params.push(block.as_mut_ptr() as *mut c_void);

            let dispatch = self.launch_on(&api, module, kernel, grid, BLOCK, &mut params)?;
            domain.pending = true;
            let mut bytes = vec![0u8; output_bytes];
            let downloaded = self.download(output, &mut bytes);
            if downloaded.is_ok() {
                domain.pending = false;
            }
            downloaded?;
            Ok((bytes, dispatch))
        }

        fn dispatch(&self, kernel: &'static str, grid: (u32, u32), block: (u32, u32)) -> Dispatch {
            Dispatch {
                kernel,
                grid,
                block,
                ptx_bytes: self.image_bytes,
                ptx_isa: self.ptx_isa,
                device: self.name.clone(),
                compute_cap: self.compute_cap,
                driver_version: self.driver_version,
            }
        }

        fn launch_on(
            &self,
            api: &Api,
            module: CuModule,
            kernel: &'static str,
            geometry: (u32, u32),
            block: (u32, u32),
            params: &mut [*mut c_void],
        ) -> Result<Dispatch, CudaError> {
            self.launch_on_stream(
                api,
                module,
                kernel,
                geometry,
                block,
                params,
                ptr::null_mut(),
            )
        }

        fn launch_on_stream(
            &self,
            api: &Api,
            module: CuModule,
            kernel: &'static str,
            geometry: (u32, u32),
            block: (u32, u32),
            params: &mut [*mut c_void],
            stream: CuStream,
        ) -> Result<Dispatch, CudaError> {
            self.launch_on_stream_shared(
                api,
                module,
                kernel,
                geometry,
                block,
                0,
                params,
                stream,
            )
        }

        /// [`Self::launch_on_stream`] with an explicit dynamic shared-memory
        /// request. The B04 candidate path is the only caller; every existing
        /// kernel still launches with zero dynamic shared memory.
        #[allow(clippy::too_many_arguments)]
        fn launch_on_stream_shared(
            &self,
            api: &Api,
            module: CuModule,
            kernel: &'static str,
            geometry: (u32, u32),
            block: (u32, u32),
            shared_memory_bytes: u32,
            params: &mut [*mut c_void],
            stream: CuStream,
        ) -> Result<Dispatch, CudaError> {
            let symbol = CString::new(kernel).expect("static kernel name");
            let mut function: CuFunction = ptr::null_mut();
            unsafe {
                check(
                    (api.module_function)(&mut function, module, symbol.as_ptr()),
                    "cuModuleGetFunction",
                )
                .map_err(|error| {
                    super::runtime_bridge::note_failure(self.image, &error);
                    error
                })?;
            }
            // An armed recording takes the dispatch instead of the device: the
            // node keeps the argument values and the grid, and the graph replays
            // them in the recorded order.
            if record_kernel_node(&function, geometry, block, params)? {
                return Ok(self.dispatch(kernel, geometry, block));
            }
            unsafe {
                check(
                    (api.launch)(
                        function,
                        geometry.0,
                        geometry.1,
                        1,
                        block.0,
                        block.1,
                        1,
                        shared_memory_bytes,
                        stream,
                        params.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    "cuLaunchKernel",
                )
                .map_err(|error| {
                    super::runtime_bridge::note_failure(self.image, &error);
                    error
                })?;
            }
            super::runtime_bridge::emit(super::runtime_bridge::GpuEvent::Launched {
                image: self.image,
                kernel,
                grid: geometry,
                block,
            });
            Ok(self.dispatch(kernel, geometry, block))
        }

        /// Crate-private: the same launch path with an explicit block shape, for
        /// kernels whose geometry is not the P15 16x16 tiling.
        #[allow(dead_code)] // consumed by `cuda_mesh`
        pub fn launch_raw(
            &self,
            kernel: &'static str,
            geometry: (u32, u32),
            block: (u32, u32),
            params: &mut [*mut c_void],
        ) -> Result<Dispatch, CudaError> {
            self.with_domain(|domain, module| {
                let dispatch =
                    self.launch_on(&domain.api, module, kernel, geometry, block, params)?;
                domain.pending = true;
                Ok(dispatch)
            })
        }

        /// B04 strict entry: launch `kernel` with a validated Ada candidate.
        ///
        /// The candidate is checked against `limits` before the driver sees it,
        /// so an illegal block, vector width, shared-memory request or register
        /// budget is a typed [`CudaError::Refused`] rather than an opaque
        /// `cuLaunchKernel` failure. The grid is derived as
        /// `ceil(elements / (threads * vector_width))`; the kernel must be
        /// rebuilt for that vector width to read the extra lanes, otherwise the
        /// widened threads simply retire on the same `i < count` guard.
        pub fn launch_candidate(
            &self,
            kernel: &'static str,
            candidate: &CudaLaunchCandidate,
            elements: usize,
            limits: &AdaLaunchLimits,
            params: &mut [*mut c_void],
        ) -> Result<Dispatch, CudaError> {
            validate_cuda_launch_candidate(candidate, limits)
                .map_err(|_| CudaError::Refused(Refusal::ValueOutOfRange("launch candidate")))?;
            let geometry = candidate.grid_for_linear(elements);
            self.with_domain(|domain, module| {
                let dispatch = self.launch_on_stream_shared(
                    &domain.api,
                    module,
                    kernel,
                    geometry,
                    candidate.block,
                    candidate.shared_memory_bytes,
                    params,
                    ptr::null_mut(),
                )?;
                domain.pending = true;
                Ok(dispatch)
            })
        }

        fn upload(&self, ptr: CuPtr, data: &[u8]) -> Result<(), CudaError> {
            graph_record_violation("host upload");
            unsafe {
                check(
                    (self.api.copy_in)(ptr, data.as_ptr() as *const c_void, data.len()),
                    "cuMemcpyHtoD",
                )
                .map_err(|error| {
                    super::runtime_bridge::note_failure(self.image, &error);
                    error
                })?
            };
            HOST_TO_DEVICE_BYTES.fetch_add(data.len(), Ordering::Relaxed);
            super::runtime_bridge::emit(super::runtime_bridge::GpuEvent::Uploaded {
                image: self.image,
                bytes: data.len(),
            });
            Ok(())
        }

        fn download(&self, ptr: CuPtr, data: &mut [u8]) -> Result<(), CudaError> {
            graph_record_violation("host readback");
            unsafe {
                check(
                    (self.api.copy_out)(data.as_mut_ptr() as *mut c_void, ptr, data.len()),
                    "cuMemcpyDtoH",
                )
                .map_err(|error| {
                    super::runtime_bridge::note_failure(self.image, &error);
                    error
                })
            }?;
            DEVICE_TO_HOST_BYTES.fetch_add(data.len(), Ordering::Relaxed);
            super::runtime_bridge::emit(super::runtime_bridge::GpuEvent::Downloaded {
                image: self.image,
                bytes: data.len(),
            });
            Ok(())
        }

        fn copy_from_device(&self, dst: CuPtr, src: CuPtr, bytes: usize) -> Result<(), CudaError> {
            graph_record_violation("device-to-device copy");
            unsafe { check((self.api.copy_device)(dst, src, bytes), "cuMemcpyDtoD") }
        }

        /// Uploads one complete provider job through the shared CUDA domain.
        ///
        /// Shape reuse selects one arena; content keys suppress unchanged H2D
        /// slices. All changed slices are copied before one explicit context
        /// synchronisation. The callback receives stable addresses for kernels
        /// and may mark the final readback as consumed.
        pub fn with_job_buffers<T>(
            &self,
            plan: &JobBufferPlan<'_>,
            call: impl FnOnce(&mut JobBufferSession<'_>) -> Result<T, CudaError>,
        ) -> Result<(T, JobUploadReceipt), CudaError> {
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let module = domain.module(self.image)?.module as CuModule;
            let arena_index = domain.job_arena(plan)?;

            let mut changed = Vec::with_capacity(plan.len());
            {
                let arena = &mut domain.job_arenas[arena_index];
                for index in 0..plan.len() {
                    let content_key = plan.content_key(index).ok_or(CudaError::Refused(
                        Refusal::ShapeMismatch("CUDA job payload index"),
                    ))?;
                    let differs = arena.content_keys[index] != Some(content_key);
                    changed.push(differs);
                    if !differs {
                        continue;
                    }
                    let offset = plan.offset(index).ok_or(CudaError::Refused(
                        Refusal::ShapeMismatch("CUDA job offset"),
                    ))?;
                    let bytes = plan.byte_len(index).ok_or(CudaError::Refused(
                        Refusal::ShapeMismatch("CUDA job payload length"),
                    ))?;
                    plan.write_payload(index, &mut arena.staging[offset..offset + bytes])
                        .map_err(CudaError::Refused)?;
                }
            }

            let mut runs = Vec::new();
            let mut index = 0usize;
            while index < changed.len() {
                if !changed[index] {
                    index += 1;
                    continue;
                }
                let start = plan.offset(index).ok_or(CudaError::Refused(
                    Refusal::ShapeMismatch("CUDA job offset"),
                ))?;
                let mut end = start
                    + plan.byte_len(index).ok_or(CudaError::Refused(
                        Refusal::ShapeMismatch("CUDA job payload length"),
                    ))?;
                index += 1;
                while index < changed.len() && changed[index] {
                    let offset = plan.offset(index).ok_or(CudaError::Refused(
                        Refusal::ShapeMismatch("CUDA job offset"),
                    ))?;
                    end = offset
                        + plan.byte_len(index).ok_or(CudaError::Refused(
                            Refusal::ShapeMismatch("CUDA job payload length"),
                        ))?;
                    index += 1;
                }
                runs.push((start, end));
            }

            let arena_ptr = domain.job_arenas[arena_index].ptr;
            for &(start, end) in &runs {
                self.upload(
                    arena_ptr + start as u64,
                    &domain.job_arenas[arena_index].staging[start..end],
                )?;
            }
            if !runs.is_empty() {
                domain.pending = true;
                domain.synchronize_pending()?;
            }

            let uploaded_payloads = changed.iter().filter(|changed| **changed).count();
            let h2d_bytes = runs.iter().map(|(start, end)| end - start).sum();
            let receipt = JobUploadReceipt {
                shape_key: plan.shape_key(),
                payloads: plan.len(),
                uploaded_payloads,
                deduped_payloads: plan.len() - uploaded_payloads,
                h2d_copies: runs.len(),
                h2d_bytes,
                explicit_syncs: usize::from(!runs.is_empty()),
                arena_bytes: plan.total_bytes(),
            };

            let arena = &mut domain.job_arenas[arena_index];
            for (index, changed) in changed.iter().copied().enumerate() {
                if changed {
                    arena.content_keys[index] = plan.content_key(index);
                }
            }

            let roles = (0..plan.len())
                .map(|index| {
                    let descriptor = plan.descriptor(index).ok_or(CudaError::Refused(
                        Refusal::ShapeMismatch("CUDA job descriptor"),
                    ))?;
                    Ok((descriptor.role, descriptor.ordinal))
                })
                .collect::<Result<Vec<_>, CudaError>>()?;
            let offsets = (0..plan.len())
                .map(|index| {
                    plan.offset(index).ok_or(CudaError::Refused(
                        Refusal::ShapeMismatch("CUDA job offset"),
                    ))
                })
                .collect::<Result<Vec<_>, CudaError>>()?;
            let sizes = (0..plan.len())
                .map(|index| {
                    plan.byte_len(index).ok_or(CudaError::Refused(
                        Refusal::ShapeMismatch("CUDA job payload length"),
                    ))
                })
                .collect::<Result<Vec<_>, CudaError>>()?;
            let mut session = JobBufferSession {
                gpu: self,
                domain: &mut domain,
                module,
                arena: arena_ptr,
                roles,
                offsets,
                sizes,
                receipt,
            };
            let result = call(&mut session);
            if result.is_err() && session.domain.pending {
                let _ = session.domain.synchronize_pending();
            }
            match result {
                Ok(value) => Ok((value, receipt)),
                Err(error) => Err(error),
            }
        }

        pub fn with_reusable_buffers<T>(
            &self,
            pool: &'static str,
            sizes: &[usize],
            call: impl FnOnce(&mut BufferSession<'_>) -> Result<T, CudaError>,
        ) -> Result<T, CudaError> {
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let module = domain.module(self.image)?.module as CuModule;
            let ptrs = domain.named_buffers(NamedBufferShape {
                pool,
                sizes: sizes.to_vec(),
            })?;
            let mut session = BufferSession {
                gpu: self,
                domain: &mut domain,
                module,
                sizes: sizes.to_vec(),
                ptrs,
            };
            match call(&mut session) {
                Ok(result) => Ok(result),
                Err(error) => {
                    if session.domain.pending {
                        session.domain.synchronize_pending()?;
                    }
                    Err(error)
                }
            }
        }

        /// Crate-private: allocate a buffer that lives across several launches.
        #[allow(dead_code)] // consumed by `cuda_mesh`
        pub fn alloc_buffer(&self, bytes: usize) -> Result<DeviceBuffer<'_>, CudaError> {
            graph_record_violation("device allocation");
            self.with_domain(|domain, _| {
                let mut ptr: CuPtr = 0;
                unsafe {
                    check((domain.api.mem_alloc)(&mut ptr, bytes), "cuMemAlloc")?;
                }
                count_device_allocation();
                Ok(DeviceBuffer {
                    ptr,
                    bytes,
                    owner: std::marker::PhantomData,
                })
            })
        }

        #[allow(dead_code)] // consumed by `cuda_mesh`
        pub fn upload_buffer(
            &self,
            buffer: &DeviceBuffer<'_>,
            data: &[u8],
        ) -> Result<(), CudaError> {
            graph_record_violation("host upload");
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()?;
            unsafe {
                check(
                    (domain.api.copy_in)(buffer.ptr, data.as_ptr() as *const c_void, data.len()),
                    "cuMemcpyHtoD",
                )
            }
        }

        /// H2D copy into `buffer` starting at `offset` bytes.
        ///
        /// Used to refresh one block of a device staging buffer that a captured
        /// graph addresses by a fixed pointer, so the whole buffer cannot be
        /// reallocated.
        pub fn upload_buffer_at(
            &self,
            buffer: &DeviceBuffer<'_>,
            offset: usize,
            data: &[u8],
        ) -> Result<(), CudaError> {
            graph_record_violation("host upload");
            if offset + data.len() > buffer.bytes {
                return Err(CudaError::Driver("cuMemcpyHtoD", -1));
            }
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()?;
            unsafe {
                check(
                    (domain.api.copy_in)(
                        buffer.ptr.wrapping_add(offset as u64),
                        data.as_ptr() as *const c_void,
                        data.len(),
                    ),
                    "cuMemcpyHtoD",
                )
            }
        }

        #[allow(dead_code)] // consumed by `cuda_mesh`
        pub fn download_buffer(
            &self,
            buffer: &DeviceBuffer<'_>,
            data: &mut [u8],
        ) -> Result<(), CudaError> {
            graph_record_violation("host readback");
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()?;
            let downloaded = unsafe {
                check(
                    (domain.api.copy_out)(data.as_mut_ptr() as *mut c_void, buffer.ptr, data.len()),
                    "cuMemcpyDtoH",
                )
            };
            if downloaded.is_ok() {
                domain.pending = false;
            }
            downloaded
        }

        /// D2H copy from `buffer` starting at `offset` bytes.
        ///
        /// E03: a native-inference slot lives at a byte offset inside one arena
        /// allocation, so an output readback addresses the slot rather than
        /// staging the whole arena through a second device copy.
        pub fn download_buffer_at(
            &self,
            buffer: &DeviceBuffer<'_>,
            offset: usize,
            data: &mut [u8],
        ) -> Result<(), CudaError> {
            graph_record_violation("host readback");
            if offset > buffer.bytes || data.len() > buffer.bytes - offset {
                return Err(CudaError::Refused(Refusal::ShapeMismatch(
                    "device readback range",
                )));
            }
            let src = buffer
                .ptr
                .checked_add(offset as u64)
                .ok_or(CudaError::Refused(Refusal::ShapeMismatch("device address")))?;
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()?;
            let downloaded = unsafe {
                check(
                    (domain.api.copy_out)(data.as_mut_ptr() as *mut c_void, src, data.len()),
                    "cuMemcpyDtoH",
                )
            };
            if downloaded.is_ok() {
                domain.pending = false;
            }
            downloaded
        }

        /// Allocates page-locked host memory. `Unavailable` means the driver
        /// has no `cuMemAllocHost`; callers then keep the pageable path.
        #[allow(dead_code)] // consumed by `nr_gpu`
        pub fn alloc_pinned(&self, bytes: usize) -> Result<PinnedBuffer<'_>, CudaError> {
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()?;
            let alloc = domain
                .api
                .mem_alloc_host
                .ok_or(CudaError::Unavailable("cuMemAllocHost"))?;
            let mut ptr: *mut c_void = ptr::null_mut();
            unsafe {
                check(alloc(&mut ptr, bytes.max(1)), "cuMemAllocHost")?;
            }
            Ok(PinnedBuffer {
                ptr,
                bytes,
                owner: std::marker::PhantomData,
            })
        }

        /// Pins a caller-owned slice in place so it can be the direct DMA
        /// source or sink. The registration lives until the guard is dropped.
        #[allow(dead_code)] // consumed by `nr_gpu`
        pub fn register_host<'a>(
            &self,
            data: &'a mut [u8],
        ) -> Result<HostRegistration<'a>, CudaError> {
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()?;
            let register = domain
                .api
                .mem_host_register
                .ok_or(CudaError::Unavailable("cuMemHostRegister"))?;
            let ptr = data.as_mut_ptr() as *mut c_void;
            unsafe {
                check(register(ptr, data.len().max(1), 0), "cuMemHostRegister")?;
            }
            Ok(HostRegistration {
                ptr,
                bytes: data.len(),
                owner: std::marker::PhantomData,
            })
        }

        /// Creates a non-blocking stream for async copies and kernels.
        #[allow(dead_code)] // consumed by `nr_gpu`
        pub fn create_stream(&self) -> Result<Stream<'_>, CudaError> {
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()?;
            let create = domain
                .api
                .stream_create
                .ok_or(CudaError::Unavailable("cuStreamCreate"))?;
            const CU_STREAM_NON_BLOCKING: u32 = 1;
            let mut stream: CuStream = ptr::null_mut();
            unsafe {
                check(create(&mut stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate")?;
            }
            Ok(Stream {
                ptr: stream,
                owner: std::marker::PhantomData,
            })
        }

        /// H2D copy from pinned (or registered) host memory on `stream`.
        #[allow(dead_code)] // consumed by `nr_gpu`
        pub fn upload_async(
            &self,
            buffer: &DeviceBuffer<'_>,
            data: &[u8],
            stream: &Stream<'_>,
        ) -> Result<(), CudaError> {
            self.upload_async_at(buffer, 0, data, stream)
        }

        /// H2D copy of `data.len()` bytes into `buffer` at `offset` on `stream`.
        ///
        /// E02: the source must be pinned (or registered) host memory, else the
        /// driver stages it through a bounce buffer and the copy is no longer
        /// asynchronous. The range is checked before the driver sees it, so a
        /// short buffer is a typed refusal rather than a device-side overrun.
        #[allow(dead_code)] // consumed by `nr_gpu`
        pub fn upload_async_at(
            &self,
            buffer: &DeviceBuffer<'_>,
            offset: usize,
            data: &[u8],
            stream: &Stream<'_>,
        ) -> Result<(), CudaError> {
            if offset > buffer.bytes || data.len() > buffer.bytes - offset {
                return Err(CudaError::Refused(Refusal::ShapeMismatch("device upload range")));
            }
            if data.is_empty() {
                return Ok(());
            }
            let dst = buffer
                .ptr
                .checked_add(offset as u64)
                .ok_or(CudaError::Refused(Refusal::ShapeMismatch("device address")))?;
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()?;
            let copy = domain
                .api
                .copy_in_async
                .ok_or(CudaError::Unavailable("cuMemcpyHtoDAsync"))?;
            unsafe {
                check(
                    copy(dst, data.as_ptr() as *const c_void, data.len(), stream.ptr),
                    "cuMemcpyHtoDAsync",
                )
            }
            .map_err(|error| {
                super::runtime_bridge::note_failure(self.image, &error);
                error
            })?;
            // P1-4: the DMA is now queued on `stream`; without recording it a
            // later `DeviceBuffer::drop` drains nothing and can free `buffer`
            // while the copy engine is still writing into it.
            domain.note_stream_launch(stream.ptr);
            HOST_TO_DEVICE_BYTES.fetch_add(data.len(), Ordering::Relaxed);
            super::runtime_bridge::emit(super::runtime_bridge::GpuEvent::Uploaded {
                image: self.image,
                bytes: data.len(),
            });
            Ok(())
        }

        /// [`Self::upload_async`] straight from page-locked host memory.
        ///
        /// The pointer is the pinned block itself, so no host-side copy is made
        /// between the caller's fill and the DMA.
        #[allow(dead_code)] // consumed by `nr_gpu`
        pub fn upload_pinned_async(
            &self,
            buffer: &DeviceBuffer<'_>,
            data: &PinnedBuffer<'_>,
            stream: &Stream<'_>,
        ) -> Result<(), CudaError> {
            let slice = data.as_slice();
            self.upload_async_at(buffer, 0, slice, stream)
        }

        /// D2H copy into pinned (or registered) host memory on `stream`.
        #[allow(dead_code)] // consumed by `nr_gpu`
        pub fn download_async(
            &self,
            buffer: &DeviceBuffer<'_>,
            data: &mut [u8],
            stream: &Stream<'_>,
        ) -> Result<(), CudaError> {
            self.download_async_at(buffer, 0, data, stream)
        }

        /// Copy only `data.len()` bytes starting at a checked device offset. The
        /// caller owns pinned host storage until it synchronizes this stream.
        pub fn download_async_at(
            &self, buffer: &DeviceBuffer<'_>, offset: usize, data: &mut [u8], stream: &Stream<'_>,
        ) -> Result<(), CudaError> {
            if offset > buffer.bytes || data.len() > buffer.bytes - offset {
                return Err(CudaError::Refused(Refusal::ShapeMismatch("device readback range")));
            }
            if data.is_empty() { return Ok(()); }
            let src = buffer.ptr.checked_add(offset as u64)
                .ok_or(CudaError::Refused(Refusal::ShapeMismatch("device address")))?;
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()?;
            let copy = domain
                .api
                .copy_out_async
                .ok_or(CudaError::Unavailable("cuMemcpyDtoHAsync"))?;
            unsafe {
                check(
                    copy(data.as_mut_ptr() as *mut c_void, src, data.len(), stream.ptr),
                    "cuMemcpyDtoHAsync",
                )
            }
            .map_err(|error| {
                super::runtime_bridge::note_failure(self.image, &error);
                error
            })?;
            // P1-4: the DMA reads `buffer` and is still in flight; record the
            // stream so dropping the device buffer waits for it instead of
            // freeing memory under the copy engine.
            domain.note_stream_launch(stream.ptr);
            DEVICE_TO_HOST_BYTES.fetch_add(data.len(), Ordering::Relaxed);
            super::runtime_bridge::emit(super::runtime_bridge::GpuEvent::Downloaded {
                image: self.image,
                bytes: data.len(),
            });
            Ok(())
        }

        /// [`Self::download_async`] into a page-locked buffer.
        ///
        /// The device copy stays asynchronous; the caller synchronizes `stream`
        /// and then reads the pinned bytes with [`PinnedBuffer::copy_to`].
        pub fn download_pinned_async(
            &self,
            buffer: &DeviceBuffer<'_>,
            data: &mut PinnedBuffer<'_>,
            stream: &Stream<'_>,
        ) -> Result<(), CudaError> {
            self.download_async_at(buffer, 0, data.as_mut_slice(), stream)
        }

        /// Waits for every async copy and kernel queued on `stream`.
        #[allow(dead_code)] // consumed by `nr_gpu`
        pub fn stream_sync(&self, stream: &Stream<'_>) -> Result<(), CudaError> {
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()?;
            let sync = domain
                .api
                .stream_sync
                .ok_or(CudaError::Unavailable("cuStreamSynchronize"))?;
            domain.stream_syncs += 1;
            let synced = unsafe { check(sync(stream.ptr), "cuStreamSynchronize") }.map_err(|error| {
                super::runtime_bridge::note_failure(self.image, &error);
                error
            });
            // E02: this wait already drained the recorded stream, so the next
            // host read must not pay for the same drain a second time.
            if synced.is_ok()
                && domain.pipeline_pending
                && domain.pipeline_stream == stream.ptr as usize
            {
                domain.pipeline_pending = false;
                domain.pipeline_stream = 0;
            }
            synced
        }

        /// True when the driver exposes the async transfer surface: pinned H2D
        /// and D2H copies plus a stream wait.
        pub fn pipeline_available(&self) -> bool {
            domain().is_ok_and(|domain| {
                domain
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .pipeline_available()
            })
        }

        /// [`Nvidia::launch_raw`] on an explicit stream.
        #[allow(dead_code)] // consumed by `nr_gpu`
        pub fn launch_raw_stream(
            &self,
            kernel: &'static str,
            geometry: (u32, u32),
            block: (u32, u32),
            params: &mut [*mut c_void],
            stream: &Stream<'_>,
        ) -> Result<Dispatch, CudaError> {
            self.with_domain(|domain, module| {
                let dispatch = self.launch_on_stream(
                    &domain.api,
                    module,
                    kernel,
                    geometry,
                    block,
                    params,
                    stream.ptr,
                )?;
                // E02: the launch is on an explicit stream; a later host read
                // drains it with a stream wait rather than the whole context.
                domain.note_stream_launch(stream.ptr);
                Ok(dispatch)
            })
        }

        /// Crate-private: allocate a group of buffers that can be reused for
        /// every launch of the same job shape.
        #[allow(dead_code)] // consumed by the O1h session benchmark
        pub(crate) fn alloc_set(&self, sizes: &[usize]) -> Result<DeviceSet<'_>, CudaError> {
            self.with_domain(|domain, _| {
                let mut buffers = Vec::with_capacity(sizes.len());
                for size in sizes {
                    let mut ptr: CuPtr = 0;
                    unsafe {
                        check(
                            (domain.api.mem_alloc)(&mut ptr, (*size).max(1)),
                            "cuMemAlloc",
                        )?;
                    }
                    count_device_allocation();
                    buffers.push((ptr, *size));
                }
                Ok(DeviceSet {
                    buffers,
                    owner: std::marker::PhantomData,
                })
            })
        }

        #[allow(dead_code)] // consumed by the O1h session benchmark
        pub(crate) fn set_upload(
            &self,
            set: &DeviceSet<'_>,
            index: usize,
            data: &[u8],
        ) -> Result<(), CudaError> {
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()?;
            match set.buffers.get(index) {
                Some((ptr, size)) if data.len() <= *size => unsafe {
                    check(
                        (domain.api.copy_in)(*ptr, data.as_ptr() as *const c_void, data.len()),
                        "cuMemcpyHtoD",
                    )
                },
                _ => Err(CudaError::Refused(Refusal::ShapeMismatch("buffer"))),
            }
        }

        #[allow(dead_code)] // consumed by the O1h session benchmark
        pub(crate) fn set_download(
            &self,
            set: &DeviceSet<'_>,
            index: usize,
            data: &mut [u8],
        ) -> Result<(), CudaError> {
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain.bind()?;
            let downloaded = match set.buffers.get(index) {
                Some((ptr, size)) if data.len() <= *size => unsafe {
                    check(
                        (domain.api.copy_out)(data.as_mut_ptr() as *mut c_void, *ptr, data.len()),
                        "cuMemcpyDtoH",
                    )
                },
                _ => Err(CudaError::Refused(Refusal::ShapeMismatch("buffer"))),
            };
            if downloaded.is_ok() {
                domain.pending = false;
            }
            downloaded
        }

        /// Runs the composite kernel on float32 RGBA buffers already in [0,1].
        ///
        /// `mask` is RGBA (`.r` and `.b` are read), `skin_mask` is one float per
        /// pixel, exactly as the recovered contract declares them. This is the
        /// float-in/float-out entry point, so callers can compare against
        /// `composite_pixel` goldens without RGBA8 quantisation.
        pub fn composite_f32(
            &self,
            source: &[f32],
            mask: &[f32],
            skin_mask: &[f32],
            base: &[f32],
            residual: &[f32],
            uniforms: &Uniforms,
        ) -> Result<(Vec<f32>, Dispatch), CudaError> {
            uniforms.validate()?;
            let len = uniforms.buffer_f32();
            for (field, buffer) in [
                ("source", source.len()),
                ("mask_rgba", mask.len()),
                ("base", base.len()),
                ("residual", residual.len()),
            ] {
                if buffer != len {
                    return Err(CudaError::Refused(Refusal::ShapeMismatch(field)));
                }
            }
            if skin_mask.len() != len / 4 {
                return Err(CudaError::Refused(Refusal::ShapeMismatch("skin_mask")));
            }
            for values in [source, base, residual] {
                check_pixels(values, uniforms)?;
            }
            check_masks(mask, skin_mask, uniforms)?;
            let bytes = len * 4;
            let skin_bytes = skin_mask.len() * 4;
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let module = domain.module(self.image)?.module as CuModule;
            let [
                device_source,
                device_mask,
                device_skin,
                device_base,
                device_residual,
                device_output,
            ] = domain
                .composite_buffers(uniforms, [bytes, bytes, skin_bytes, bytes, bytes, bytes])?;
            self.upload(device_source, as_bytes(source))?;
            self.upload(device_mask, as_bytes(mask))?;
            self.upload(device_skin, as_bytes(skin_mask))?;
            self.upload(device_base, as_bytes(base))?;
            self.upload(device_residual, as_bytes(residual))?;

            let mut source_arg = device_source;
            let mut mask_arg = device_mask;
            let mut skin_arg = device_skin;
            let mut base_arg = device_base;
            let mut residual_arg = device_residual;
            let mut output_arg = device_output;
            let mut uniforms_arg = *uniforms;
            let mut params: [*mut c_void; 7] = [
                &mut source_arg as *mut CuPtr as *mut c_void,
                &mut mask_arg as *mut CuPtr as *mut c_void,
                &mut skin_arg as *mut CuPtr as *mut c_void,
                &mut base_arg as *mut CuPtr as *mut c_void,
                &mut residual_arg as *mut CuPtr as *mut c_void,
                &mut output_arg as *mut CuPtr as *mut c_void,
                &mut uniforms_arg as *mut Uniforms as *mut c_void,
            ];
            let dispatch = self.launch_on(
                &domain.api,
                module,
                super::COMPOSITE,
                grid(uniforms.width, uniforms.height),
                BLOCK,
                &mut params,
            )?;
            domain.pending = true;
            let mut output = vec![0f32; len];
            // DtoH copies to pageable host memory wait for prior launches.
            match self.download(device_output, as_bytes_mut(&mut output)) {
                Ok(()) => {
                    domain.pending = false;
                    Ok((output, dispatch))
                }
                Err(error) => {
                    let _ = domain.synchronize_pending();
                    Err(error)
                }
            }
        }

        /// Byte-input twin of [`Self::composite_f32`]: uploads the caller's own
        /// `u8` RGBA planes and byte mask plane, expands them to f32 inside the
        /// kernel, and returns the same float RGBA output. Only the five input
        /// sizes change, so the exact-shape composite pool keeps a separate
        /// cached group per flavor and both stay resident within the two slots.
        ///
        /// Kernel must be [`Self::COMPOSITE_U8`]: the alpha law and the
        /// per-channel expression are the float kernel's statements unchanged.
        /// The expansion is `byte * (1/255)`, matching the CPU wrinkle oracle;
        /// `byte / 255.0` is not bit-identical and must not be substituted.
        #[allow(clippy::too_many_arguments)]
        pub fn composite_u8(
            &self,
            kernel: &'static str,
            source: &[u8],
            mask: &[u8],
            skin_mask: &[u8],
            base: &[u8],
            residual: &[u8],
            uniforms: &Uniforms,
        ) -> Result<(Vec<f32>, Dispatch), CudaError> {
            uniforms.validate()?;
            if kernel != super::COMPOSITE_U8 {
                return Err(CudaError::Refused(Refusal::MissingInput(
                    "p15 composite u8 kernel",
                )));
            }
            let len = uniforms.buffer_f32();
            let rgba_bytes = uniforms.width as usize * uniforms.height as usize * 4;
            let plane_bytes = uniforms.width as usize * uniforms.height as usize;
            // The kernel indexes by `y * stride + x`, so a padded stride would
            // read past these tightly packed byte planes. `Uniforms::new` always
            // sets `stride = width`; refuse rather than silently misindex.
            if uniforms.stride != uniforms.width {
                return Err(CudaError::Refused(Refusal::ShapeMismatch("stride")));
            }
            for (field, buffer) in [
                ("source", source.len()),
                ("mask_rgba", mask.len()),
                ("base", base.len()),
                ("residual", residual.len()),
            ] {
                if buffer != rgba_bytes {
                    return Err(CudaError::Refused(Refusal::ShapeMismatch(field)));
                }
            }
            if skin_mask.len() != plane_bytes {
                return Err(CudaError::Refused(Refusal::ShapeMismatch("skin_mask")));
            }
            let out_bytes = len * 4;
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let module = domain.module(self.image)?.module as CuModule;
            let [
                device_source,
                device_mask,
                device_skin,
                device_base,
                device_residual,
                device_output,
            ] = domain.composite_buffers(
                uniforms,
                [
                    rgba_bytes,
                    rgba_bytes,
                    plane_bytes,
                    rgba_bytes,
                    rgba_bytes,
                    out_bytes,
                ],
            )?;
            self.upload(device_source, source)?;
            self.upload(device_mask, mask)?;
            self.upload(device_skin, skin_mask)?;
            self.upload(device_base, base)?;
            self.upload(device_residual, residual)?;

            let mut source_arg = device_source;
            let mut mask_arg = device_mask;
            let mut skin_arg = device_skin;
            let mut base_arg = device_base;
            let mut residual_arg = device_residual;
            let mut output_arg = device_output;
            let mut uniforms_arg = *uniforms;
            let mut params: [*mut c_void; 7] = [
                &mut source_arg as *mut CuPtr as *mut c_void,
                &mut mask_arg as *mut CuPtr as *mut c_void,
                &mut skin_arg as *mut CuPtr as *mut c_void,
                &mut base_arg as *mut CuPtr as *mut c_void,
                &mut residual_arg as *mut CuPtr as *mut c_void,
                &mut output_arg as *mut CuPtr as *mut c_void,
                &mut uniforms_arg as *mut Uniforms as *mut c_void,
            ];
            let dispatch = self.launch_on(
                &domain.api,
                module,
                kernel,
                grid(uniforms.width, uniforms.height),
                BLOCK,
                &mut params,
            )?;
            domain.pending = true;
            let mut output = vec![0f32; len];
            // DtoH copies to pageable host memory wait for prior launches.
            match self.download(device_output, as_bytes_mut(&mut output)) {
                Ok(()) => {
                    domain.pending = false;
                    Ok((output, dispatch))
                }
                Err(error) => {
                    let _ = domain.synchronize_pending();
                    Err(error)
                }
            }
        }

        /// Runs one blur pass, returning the pass output and its dispatch.
        pub fn run_pass(
            &self,
            pass: Pass,
            source: &[f32],
            uniforms: &Uniforms,
        ) -> Result<(Vec<f32>, Dispatch), CudaError> {
            uniforms.validate()?;
            let len = uniforms.buffer_f32();
            if source.len() != len {
                return Err(CudaError::Refused(Refusal::ShapeMismatch("source")));
            }
            check_pixels(source, uniforms)?;
            let bytes = len * 4;
            let domain = domain()?;
            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let module = domain.module(self.image)?.module as CuModule;
            let api = domain.api;
            let mut buffers = Buffers {
                api: &api,
                ptrs: Vec::new(),
                pending_launch: false,
            };
            let device_source = buffers.alloc(bytes)?;
            let device_output = buffers.alloc(bytes)?;
            self.upload(device_source, as_bytes(source))?;
            let mut source_arg = device_source;
            let mut output_arg = device_output;
            let mut uniforms_arg = *uniforms;
            let mut params: [*mut c_void; 3] = [
                &mut source_arg as *mut CuPtr as *mut c_void,
                &mut output_arg as *mut CuPtr as *mut c_void,
                &mut uniforms_arg as *mut Uniforms as *mut c_void,
            ];
            let dispatch = self.launch_on(
                &api,
                module,
                pass.kernel(),
                grid(uniforms.width, uniforms.height),
                BLOCK,
                &mut params,
            )?;
            buffers.pending_launch = true;
            domain.pending = true;
            let mut output = vec![0f32; len];
            let downloaded = self.download(device_output, as_bytes_mut(&mut output));
            if downloaded.is_ok() {
                domain.pending = false;
                buffers.pending_launch = false;
            }
            downloaded?;
            Ok((output, dispatch))
        }

        /// Drop-in GPU twin of `kernels::facial_smooth::apply`.
        pub fn facial_smooth(
            &self,
            source: &Image,
            base: &Image,
            residual: &Image,
            mask_r: &[u8],
            mask_b: &[u8],
            skin_mask: &[u8],
            pf: u32,
            pf_value: f32,
            uniforms: &cpu::Uniforms,
        ) -> Result<(Image, Dispatch), CudaError> {
            source.validate()?;
            base.validate()?;
            residual.validate()?;
            if (source.width, source.height) != (base.width, base.height)
                || (source.width, source.height) != (residual.width, residual.height)
            {
                return Err(Refusal::ShapeMismatch("base/residual").into());
            }
            let pixels = source.pixel_count();
            for (field, buffer) in [
                ("mask_r", mask_r.len()),
                ("mask_b", mask_b.len()),
                ("skin_mask", skin_mask.len()),
            ] {
                if buffer != pixels {
                    return Err(Refusal::ShapeMismatch(field).into());
                }
            }
            let uniforms = Uniforms::new(source.width, source.height, pf, pf_value, uniforms);
            let mask: Vec<f32> = (0..pixels)
                .flat_map(|i| [mask_r[i] as f32 / 255.0, 0.0, mask_b[i] as f32 / 255.0, 0.0])
                .collect();
            let skin: Vec<f32> = skin_mask.iter().map(|byte| *byte as f32 / 255.0).collect();
            let (output, dispatch) = self.composite_f32(
                &rgba_f32(source),
                &mask,
                &skin,
                &rgba_f32(base),
                &rgba_f32(residual),
                &uniforms,
            )?;
            Ok((quantize(&output, source), dispatch))
        }
    }

    fn as_bytes(values: &[f32]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, values.len() * 4) }
    }

    fn as_bytes_mut(values: &mut [f32]) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr() as *mut u8, values.len() * 4) }
    }

    #[cfg(test)]
    mod staging_tests {
        use super::*;

        #[test]
        fn lut_buffer_pool_key_is_exact_grid_and_bytes() {
            let shape = LutBufferShape {
                grid: (375, 250),
                source_bytes: 96_000_000,
                mask_bytes: 24_000_000,
            };
            let entry = CachedLutBuffers {
                shape,
                buffers: vec![(1, 96_000_000), (2, 96_000_000), (3, 24_000_000)],
            };
            assert!(entry.matches(shape));
            assert!(!entry.matches(LutBufferShape {
                grid: (32, 32),
                ..shape
            }));
            assert!(!entry.matches(LutBufferShape {
                source_bytes: 95_999_996,
                ..shape
            }));
            assert!(!entry.matches(LutBufferShape {
                mask_bytes: 23_999_996,
                ..shape
            }));
        }

        #[test]
        fn composite_pool_key_is_exact_shape_and_sizes() {
            let shape = BufferShape {
                width: 64,
                height: 64,
                stride: 64,
            };
            let sizes = [16384, 16384, 4096, 16384, 16384, 16384];
            let entry = CachedComposite {
                shape,
                allocation: 1,
                buffers: sizes
                    .iter()
                    .enumerate()
                    .map(|(index, size)| (index as CuPtr + 1, *size))
                    .collect(),
            };
            assert!(entry.matches(shape, &sizes));
            assert!(!entry.matches(BufferShape { width: 63, ..shape }, &sizes));
            let mut changed = sizes;
            changed[5] -= 4;
            assert!(!entry.matches(shape, &changed));
        }

        #[test]
        fn composite_arena_keeps_six_aligned_slots_in_one_allocation() {
            let sizes = [16_384, 16_384, 703, 16_384, 16_384, 16_384];
            let (allocation_bytes, offsets) =
                composite_arena_layout(sizes).expect("composite arena layout");
            assert_eq!(offsets[0], 0);
            let mut expected = 0;
            for (slot, size) in sizes.iter().copied().enumerate() {
                assert_eq!(offsets[slot], expected);
                expected += (size + COMPOSITE_ARENA_ALIGN - 1) & !(COMPOSITE_ARENA_ALIGN - 1);
            }
            assert_eq!(allocation_bytes, expected);
            let skin_padding =
                ((sizes[2] + COMPOSITE_ARENA_ALIGN - 1) & !(COMPOSITE_ARENA_ALIGN - 1))
                    - sizes[2];
            assert_eq!(
                allocation_bytes - sizes.iter().sum::<usize>(),
                skin_padding
            );
        }

        #[test]
        fn cache_keys_exact_shape_and_input_count() {
            let _cache_guard = test_exclusive_cache_guard();
            let domain = match domain() {
                Ok(domain) => domain,
                Err(error) if std::env::var_os("PORTRAIT_CUDA_REQUIRED").is_none() => {
                    eprintln!("SKIPPED (no NVIDIA execution path): {error:?}");
                    return;
                }
                Err(error) => panic!("CUDA required but unavailable: {error:?}"),
            };
            {
                let mut domain = domain
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                domain.bind().expect("bind shared context");
                domain
                    .synchronize_pending()
                    .expect("sync before cache clear");
                domain.clear_generic_staging();
            }

            let one = StagingShape {
                input_count: 1,
                input_bytes: vec![3584],
                output_bytes: 3584,
                alias_input0: false,
            };
            let two = StagingShape {
                input_count: 2,
                input_bytes: vec![3584, 1792],
                output_bytes: 3584,
                alias_input0: false,
            };
            let allocations = || device_allocations();
            let cache = |shape: &StagingShape| {
                let mut domain = domain
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                domain.bind().expect("bind shared context");
                domain.generic_staging(shape).expect("staging buffers")
            };

            let before = allocations();
            let first = cache(&one);
            let cold = allocations() - before;
            let before = allocations();
            let repeated = cache(&one);
            let warm = allocations() - before;
            let before = allocations();
            let with_two_inputs = cache(&two);
            let second_shape = allocations() - before;
            let before = allocations();
            let repeated_two = cache(&two);
            let warm_two = allocations() - before;

            assert_eq!(first, repeated);
            assert_eq!(first.len(), 2);
            assert_eq!(cold, 2);
            assert_eq!(warm, 0);
            assert_eq!(with_two_inputs.len(), 3);
            assert_eq!(second_shape, 3);
            assert_eq!(repeated_two, with_two_inputs);
            assert_eq!(warm_two, 0);
            assert_eq!(
                cache(&one),
                first,
                "the second cache slot keeps the first shape"
            );
            eprintln!(
                "one_input cold_alloc={cold} warm_alloc={warm}; two_inputs cold_alloc={second_shape} warm_alloc={warm_two}; two_slots=true"
            );

            let mut domain = domain
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            domain
                .synchronize_pending()
                .expect("sync before cache clear");
            domain.clear_generic_staging();
        }

        #[test]
        fn named_pool_reuses_exact_key_and_shape() {
            let _cache_guard = test_exclusive_cache_guard();
            let nvidia = match Nvidia::open() {
                Ok(nvidia) => nvidia,
                Err(error) if std::env::var_os("PORTRAIT_CUDA_REQUIRED").is_none() => {
                    eprintln!("SKIPPED (no NVIDIA execution path): {error:?}");
                    return;
                }
                Err(error) => panic!("CUDA required but unavailable: {error:?}"),
            };
            let sizes = [4096usize, 8192];
            let before = device_allocations();
            let first = nvidia
                .with_reusable_buffers("test.n35.named", &sizes, |buffers| {
                    Ok(vec![buffers.handle(0), buffers.handle(1)])
                })
                .expect("cold named buffers");
            let cold = device_allocations() - before;
            let before = device_allocations();
            let repeated = nvidia
                .with_reusable_buffers("test.n35.named", &sizes, |buffers| {
                    Ok(vec![buffers.handle(0), buffers.handle(1)])
                })
                .expect("warm named buffers");
            let warm = device_allocations() - before;
            let before = device_allocations();
            let other_key = nvidia
                .with_reusable_buffers("test.n35.named-other", &sizes, |buffers| {
                    Ok(vec![buffers.handle(0), buffers.handle(1)])
                })
                .expect("distinct named buffers");
            let distinct = device_allocations() - before;

            assert_eq!(first, repeated);
            assert_ne!(first, other_key);
            assert_eq!(cold, 2);
            assert_eq!(warm, 0);
            assert_eq!(distinct, 2);
            eprintln!(
                "N35_NAMED_POOL cold={cold} warm={warm} distinct={distinct} buffers={}",
                first.len()
            );
        }
    }

    /// P1-3 / P1-4: async work must be recorded against its stream so the
    /// next eviction or buffer drop waits instead of freeing in-flight memory.
    #[cfg(test)]
    mod pending_stream_tests {
        use super::*;

        fn nvidia_or_skip() -> Option<Nvidia> {
            match Nvidia::open() {
                Ok(nvidia) => Some(nvidia),
                Err(error) if std::env::var_os("PORTRAIT_CUDA_REQUIRED").is_none() => {
                    eprintln!("SKIPPED (no NVIDIA execution path): {error:?}");
                    None
                }
                Err(error) => panic!("CUDA required but unavailable: {error:?}"),
            }
        }

        fn clear_teeth_luts(domain: &mut Domain) {
            domain.synchronize_pending().expect("sync before clearing");
            let free = domain.api.mem_free;
            for entry in domain.teeth_luts.drain(..) {
                unsafe {
                    let _ = free(entry.ptr);
                }
            }
        }

        /// Pure bookkeeping: one stream stays on the cheap drain path, a second
        /// distinct stream degrades to the context-wide synchronisation.
        #[test]
        fn pending_stream_bookkeeping_keeps_one_stream_or_degrades_to_context() {
            let (mut pending, mut stream, mut context) = (false, 0usize, false);
            record_stream_pending(&mut pending, &mut stream, &mut context, 0x1000);
            assert!(pending);
            assert_eq!(stream, 0x1000);
            assert!(!context);

            // Recording the same stream again keeps the stream-scoped wait.
            record_stream_pending(&mut pending, &mut stream, &mut context, 0x1000);
            assert!(pending);
            assert_eq!(stream, 0x1000);
            assert!(!context);

            // A second distinct stream cannot be proven drained by one wait, so
            // the domain promotes the drain to a context synchronisation.
            record_stream_pending(&mut pending, &mut stream, &mut context, 0x2000);
            assert!(!pending);
            assert_eq!(stream, 0);
            assert!(context);
        }

        /// P1-4: both async copy directions register the stream they queue the
        /// DMA on, so `DeviceBuffer::drop` will drain it before `cuMemFree`.
        #[test]
        fn async_copies_register_the_stream_they_use() {
            let _cache_guard = test_exclusive_cache_guard();
            let Some(nvidia) = nvidia_or_skip() else {
                return;
            };
            let bytes = 4096usize;
            let device = nvidia.alloc_buffer(bytes).expect("device buffer");
            let mut upload = nvidia.alloc_pinned(bytes).expect("pinned upload");
            let mut readback = nvidia.alloc_pinned(bytes).expect("pinned readback");
            let stream = nvidia.create_stream().expect("stream");
            upload.copy_from(&[0x5a; 4096]);

            // The domain is process-wide; start from a known-clean pending set
            // so the assertions below observe only this test's copies.
            {
                let domain = domain().expect("domain");
                let mut domain = domain
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                domain.bind().expect("bind shared context");
                domain
                    .synchronize_pending()
                    .expect("sync before async copy");
            }

            nvidia
                .upload_pinned_async(&device, &upload, &stream)
                .expect("pinned upload");
            {
                let domain = domain().expect("domain");
                let domain = domain
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                assert!(domain.pipeline_pending, "H2D copy must register its stream");
                assert_eq!(domain.pipeline_stream, stream.ptr as usize);
            }

            nvidia
                .download_pinned_async(&device, &mut readback, &stream)
                .expect("pinned download");
            {
                let domain = domain().expect("domain");
                let domain = domain
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                assert!(domain.pipeline_pending, "D2H copy must register its stream");
                assert_eq!(domain.pipeline_stream, stream.ptr as usize);
            }

            // `stream_sync` is the documented point after which the caller may
            // read the pinned bytes; it must also clear the registration.
            nvidia.stream_sync(&stream).expect("stream sync");
            {
                let domain = domain().expect("domain");
                let domain = domain
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                assert!(
                    !domain.pipeline_pending,
                    "stream_sync must retire the recorded stream"
                );
                assert_eq!(domain.pipeline_stream, 0);
            }
        }

        /// P1-3: evicting a cached teeth LUT while a kernel may still sample it
        /// drains the recorded stream before `cuMemFree`.
        #[test]
        fn teeth_lut_eviction_waits_for_the_recorded_stream() {
            let _cache_guard = test_exclusive_cache_guard();
            let Some(nvidia) = nvidia_or_skip() else {
                return;
            };
            let stream = nvidia.create_stream().expect("stream");

            {
                let domain = domain().expect("domain");
                let mut domain = domain
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                domain.bind().expect("bind shared context");
                clear_teeth_luts(&mut domain);
            }

            let before = {
                let domain = domain().expect("domain");
                let mut domain = domain
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                domain.bind().expect("bind shared context");
                // Fill both slots without eviction.
                domain.cached_teeth_lut(&[1u8; 32]).expect("first LUT");
                domain.cached_teeth_lut(&[2u8; 32]).expect("second LUT");
                domain.stream_syncs
            };

            // Pretend a launch is still sampling the cached LUTs on `stream`.
            {
                let domain = domain().expect("domain");
                let mut domain = domain
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                domain.note_stream_launch(stream.ptr);
                assert!(domain.pipeline_pending, "launch must mark the domain pending");
            }

            let after = {
                let domain = domain().expect("domain");
                let mut domain = domain
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                domain.bind().expect("bind shared context");
                // Third shape evicts the oldest slot; the recorded stream must
                // be drained first.
                let ptr = domain.cached_teeth_lut(&[3u8; 32]).expect("third LUT");
                assert_ne!(ptr, 0);
                assert!(
                    !domain.pipeline_pending,
                    "eviction must drain the pending stream before freeing"
                );
                domain.stream_syncs
            };
            assert!(
                after > before,
                "eviction must synchronise the recorded stream: before={before} after={after}"
            );

            {
                let domain = domain().expect("domain");
                let mut domain = domain
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                domain.bind().expect("bind shared context");
                clear_teeth_luts(&mut domain);
            }
        }
    }

    pub(super) fn metrics() -> DriverMetrics {
        DriverMetrics {
            ptx_module_load_calls: PTX_MODULE_LOADS.load(Ordering::Relaxed),
            skin_lut_uploads: SKIN_LUT_UPLOADS.load(Ordering::Relaxed),
            teeth_lut_uploads: TEETH_LUT_UPLOADS.load(Ordering::Relaxed),
            host_to_device_bytes: HOST_TO_DEVICE_BYTES.load(Ordering::Relaxed),
            device_to_host_bytes: DEVICE_TO_HOST_BYTES.load(Ordering::Relaxed),
            device_allocations: device_allocations(),
            context_syncs: context_syncs(),
        }
    }

    /// E02: stream-level counters that never touch the device.
    ///
    /// `stream_syncs` counts the waits the async path made on an explicit
    /// stream instead of the whole context, and the second value says whether
    /// the driver exposes the async surface at all.
    pub(super) fn stream_metrics() -> (usize, usize) {
        let domain = match DOMAIN.get() {
            Some(Ok(domain)) => domain,
            _ => return (0, 0),
        };
        let domain = domain
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        (domain.stream_syncs, usize::from(domain.pipeline_available()))
    }

    pub(super) fn memory_info() -> Result<DeviceMemoryInfo, CudaError> {
        let domain = domain()?;
        let mut domain = domain
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        domain.bind()?;
        let mut free_bytes = 0usize;
        let mut total_bytes = 0usize;
        unsafe {
            check(
                (domain.api.mem_get_info)(&mut free_bytes, &mut total_bytes),
                "cuMemGetInfo",
            )?;
        }
        Ok(DeviceMemoryInfo {
            free_bytes,
            total_bytes,
        })
    }
}

#[cfg(windows)]
pub use driver::DeviceBuffer;
#[cfg(windows)]
pub(crate) use driver::Event;
#[cfg(windows)]
pub(crate) use driver::GraphExec;
#[cfg(windows)]
pub use driver::HostRegistration;
#[cfg(windows)]
pub use driver::PinnedBuffer;
#[cfg(windows)]
pub use driver::Stream;
#[cfg(windows)]
pub use driver::{BufferSession, JobBufferSession, Nvidia};

/// Session buffer group, shared by the LUT stages inside this crate.
#[cfg(windows)]
#[allow(unused_imports)] // used by `cuda_teeth`, which lib.rs mounts separately
pub(crate) use driver::DeviceSet;

/// Non-Windows face of the CUDA adapter.
///
/// The platform driver is Windows-only, but the stages above it (the shared
/// `gpu_runtime` in the engine, `pixel_gpu`, `blemish_gainmap_cuda`) are
/// compiled everywhere and are expected to fall back to their CPU reference
/// when no device is present. This module supplies the same type and method
/// surface as `driver`, with every operation reporting
/// [`CudaError::Unavailable`] instead of linking a driver. It is an adapter,
/// not a second implementation: no kernel, buffer or stream is ever created.
#[cfg(not(windows))]
mod no_driver {
    use std::ffi::c_void;
    use std::marker::PhantomData;

    use super::{AdaLaunchLimits, CudaError, CudaLaunchCandidate, Dispatch};

    fn unavailable() -> CudaError {
        CudaError::Unavailable("CUDA driver (non-Windows build)")
    }

    pub struct Nvidia {
        _private: (),
    }

    impl Nvidia {
        pub fn open() -> Result<Self, CudaError> {
            Err(unavailable())
        }

        pub(crate) fn open_image(_image: &'static str) -> Result<Self, CudaError> {
            Err(unavailable())
        }

        pub fn open_ptx(_image: &'static str) -> Result<Self, CudaError> {
            Err(unavailable())
        }

        pub fn alloc_buffer(&self, _bytes: usize) -> Result<DeviceBuffer<'_>, CudaError> {
            Err(unavailable())
        }

        pub fn upload_buffer(
            &self,
            _buffer: &DeviceBuffer<'_>,
            _data: &[u8],
        ) -> Result<(), CudaError> {
            Err(unavailable())
        }

        pub fn download_buffer(
            &self,
            _buffer: &DeviceBuffer<'_>,
            _data: &mut [u8],
        ) -> Result<(), CudaError> {
            Err(unavailable())
        }

        pub fn download_buffer_at(
            &self,
            _buffer: &DeviceBuffer<'_>,
            _offset: usize,
            _data: &mut [u8],
        ) -> Result<(), CudaError> {
            Err(unavailable())
        }

        pub fn upload_async(
            &self,
            _buffer: &DeviceBuffer<'_>,
            _data: &[u8],
            _stream: &Stream<'_>,
        ) -> Result<(), CudaError> {
            Err(unavailable())
        }

        pub fn download_async(
            &self,
            _buffer: &DeviceBuffer<'_>,
            _data: &mut [u8],
            _stream: &Stream<'_>,
        ) -> Result<(), CudaError> {
            Err(unavailable())
        }

        pub fn upload_async_at(
            &self,
            _buffer: &DeviceBuffer<'_>,
            _offset: usize,
            _data: &[u8],
            _stream: &Stream<'_>,
        ) -> Result<(), CudaError> {
            Err(unavailable())
        }

        pub fn upload_pinned_async(
            &self,
            _buffer: &DeviceBuffer<'_>,
            _data: &PinnedBuffer<'_>,
            _stream: &Stream<'_>,
        ) -> Result<(), CudaError> {
            Err(unavailable())
        }

        pub fn download_pinned_async(
            &self,
            _buffer: &DeviceBuffer<'_>,
            _data: &mut PinnedBuffer<'_>,
            _stream: &Stream<'_>,
        ) -> Result<(), CudaError> {
            Err(unavailable())
        }

        pub fn pipeline_available(&self) -> bool {
            false
        }

        pub fn download_async_at(
            &self, _buffer: &DeviceBuffer<'_>, _offset: usize, _data: &mut [u8], _stream: &Stream<'_>,
        ) -> Result<(), CudaError> {
            Err(unavailable())
        }

        pub fn alloc_pinned(&self, _bytes: usize) -> Result<PinnedBuffer<'_>, CudaError> {
            Err(unavailable())
        }

        pub fn register_host<'a>(
            &self,
            _data: &'a mut [u8],
        ) -> Result<HostRegistration<'a>, CudaError> {
            Err(unavailable())
        }

        pub fn create_stream(&self) -> Result<Stream<'_>, CudaError> {
            Err(unavailable())
        }

        pub fn stream_sync(&self, _stream: &Stream<'_>) -> Result<(), CudaError> {
            Err(unavailable())
        }

        pub fn launch_raw(
            &self,
            _kernel: &'static str,
            _geometry: (u32, u32),
            _block: (u32, u32),
            _params: &mut [*mut c_void],
        ) -> Result<Dispatch, CudaError> {
            Err(unavailable())
        }

        /// B04 strict entry on a host with no driver: the candidate is never
        /// launched, so the only honest answer is `Unavailable`.
        pub fn launch_candidate(
            &self,
            _kernel: &'static str,
            _candidate: &CudaLaunchCandidate,
            _elements: usize,
            _limits: &AdaLaunchLimits,
            _params: &mut [*mut c_void],
        ) -> Result<Dispatch, CudaError> {
            Err(unavailable())
        }

        pub fn launch_raw_stream(
            &self,
            _kernel: &'static str,
            _geometry: (u32, u32),
            _block: (u32, u32),
            _params: &mut [*mut c_void],
            _stream: &Stream<'_>,
        ) -> Result<Dispatch, CudaError> {
            Err(unavailable())
        }

        pub fn with_reusable_buffers<T>(
            &self,
            _pool: &'static str,
            _sizes: &[usize],
            _call: impl FnOnce(&mut BufferSession<'_>) -> Result<T, CudaError>,
        ) -> Result<T, CudaError> {
            Err(unavailable())
        }
    }

    pub struct DeviceBuffer<'a> {
        _owner: PhantomData<&'a ()>,
    }

    impl DeviceBuffer<'_> {
        pub fn handle(&self) -> u64 {
            0
        }
    }

    /// Non-Windows stand-in: a graph executable can never be created here, so
    /// the type carries no pointer and no destructor.
    pub(crate) struct GraphExec {
        _private: (),
    }

    impl GraphExec {
        pub(crate) fn node_count(&self) -> usize {
            0
        }

        #[allow(dead_code)] // read by the replay receipt on Windows only
        pub(crate) fn is_uploaded(&self) -> bool {
            false
        }
    }

    /// Non-Windows stand-in: no event can be created, so the type carries no
    /// handle and no destructor.
    pub struct Event<'a> {
        _owner: PhantomData<&'a ()>,
    }

    impl Event<'_> {
        pub fn handle(&self) -> u64 {
            0
        }
    }

    impl Nvidia {
        pub(crate) fn graph_launch(
            &self,
            _exec: &mut GraphExec,
            _stream: &Stream<'_>,
        ) -> Result<(), CudaError> {
            Err(unavailable())
        }

        #[allow(dead_code)] // consumed by the Windows graph replay path
        pub(crate) fn graph_upload(
            &self,
            _exec: &mut GraphExec,
            _stream: &Stream<'_>,
        ) -> Result<bool, CudaError> {
            Err(unavailable())
        }

        pub fn create_event(&self, _timing: bool) -> Result<Event<'_>, CudaError> {
            Err(unavailable())
        }

        pub fn event_record(
            &self,
            _event: &Event<'_>,
            _stream: &Stream<'_>,
        ) -> Result<(), CudaError> {
            Err(unavailable())
        }

        pub fn stream_wait_event(
            &self,
            _stream: &Stream<'_>,
            _event: &Event<'_>,
        ) -> Result<(), CudaError> {
            Err(unavailable())
        }

        pub fn event_sync(&self, _event: &Event<'_>) -> Result<(), CudaError> {
            Err(unavailable())
        }

        pub fn event_ready(&self, _event: &Event<'_>) -> Result<bool, CudaError> {
            Err(unavailable())
        }

        pub fn event_elapsed_ms(
            &self,
            _start: &Event<'_>,
            _end: &Event<'_>,
        ) -> Result<f32, CudaError> {
            Err(unavailable())
        }
    }

    pub struct PinnedBuffer<'a> {
        _owner: PhantomData<&'a mut ()>,
    }

    impl PinnedBuffer<'_> {
        pub fn bytes(&self) -> usize {
            0
        }

        pub fn as_ptr(&self) -> *mut c_void {
            std::ptr::null_mut()
        }

        pub fn as_slice(&self) -> &[u8] {
            &[]
        }

        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            &mut []
        }

        pub fn copy_from(&mut self, _data: &[u8]) {}

        pub fn copy_to(&self, _out: &mut [u8]) {}

        pub fn try_copy_to(&self, _out: &mut [u8]) -> Result<(), crate::Refusal> {
            Err(crate::Refusal::ShapeMismatch("pinned readback"))
        }
    }

    pub struct HostRegistration<'a> {
        _owner: PhantomData<&'a mut ()>,
    }

    impl HostRegistration<'_> {
        pub fn as_slice(&self) -> &[u8] {
            &[]
        }

        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            &mut []
        }
    }

    pub struct Stream<'a> {
        _owner: PhantomData<&'a ()>,
    }

    impl Stream<'_> {
        pub fn handle(&self) -> u64 {
            0
        }
    }

    pub struct BufferSession<'a> {
        _owner: PhantomData<&'a mut ()>,
    }

    impl BufferSession<'_> {
        pub fn handle(&self, _index: usize) -> u64 {
            0
        }

        pub fn upload(&mut self, _index: usize, _data: &[u8]) -> Result<(), CudaError> {
            Err(unavailable())
        }

        pub fn launch(
            &mut self,
            _kernel: &'static str,
            _geometry: (u32, u32),
            _block: (u32, u32),
            _params: &mut [*mut c_void],
        ) -> Result<Dispatch, CudaError> {
            Err(unavailable())
        }

        pub fn launch_from_image(
            &mut self,
            _image: &'static str,
            _kernel: &'static str,
            _geometry: (u32, u32),
            _block: (u32, u32),
            _params: &mut [*mut c_void],
        ) -> Result<Dispatch, CudaError> {
            Err(unavailable())
        }

        pub fn download(&mut self, _index: usize, _data: &mut [u8]) -> Result<(), CudaError> {
            Err(unavailable())
        }

        pub fn upload_pinned(
            &mut self,
            _index: usize,
            _data: &PinnedBuffer,
        ) -> Result<(), CudaError> {
            Err(unavailable())
        }

        pub fn download_pinned(
            &mut self,
            _index: usize,
            _data: &mut PinnedBuffer,
        ) -> Result<(), CudaError> {
            Err(unavailable())
        }

        pub fn copy_from_device(
            &mut self,
            _dst: usize,
            _src: usize,
            _bytes: usize,
        ) -> Result<(), CudaError> {
            Err(unavailable())
        }

        pub fn mark_consumed(&mut self) {}
    }
}

#[cfg(not(windows))]
pub use no_driver::{
    BufferSession, DeviceBuffer, Event, HostRegistration, Nvidia, PinnedBuffer, Stream,
};

#[cfg(not(windows))]
pub(crate) use no_driver::GraphExec;

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    /// PP-2: the observer sink is process-wide and installed at most once, so
    /// this test proves the contract that matters: once installed, events reach
    /// exactly one sink and a second install is refused with its handle back.
    #[test]
    fn runtime_bridge_delivers_events_to_one_observer() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct Counter(AtomicUsize);
        impl runtime_bridge::Observer for Counter {
            fn observe(&self, _event: &runtime_bridge::GpuEvent) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let counter = std::sync::Arc::new(Counter(AtomicUsize::new(0)));
        match runtime_bridge::install(counter.clone()) {
            Ok(()) => {
                assert!(runtime_bridge::installed());
                runtime_bridge::emit(runtime_bridge::GpuEvent::Uploaded {
                    image: "bridge-test",
                    bytes: 4,
                });
                runtime_bridge::emit(runtime_bridge::GpuEvent::Failed {
                    image: "bridge-test",
                    call: "cuLaunchKernel",
                    code: 700,
                });
                assert_eq!(counter.0.load(Ordering::Relaxed), 2);
                let second = std::sync::Arc::new(Counter(AtomicUsize::new(0)));
                assert!(runtime_bridge::install(second).is_err());
            }
            Err(returned) => {
                // Another test owns the sink; the bridge is still enabled and
                // the refusal hands the caller's handle back.
                assert!(runtime_bridge::installed());
                let ours: std::sync::Arc<dyn runtime_bridge::Observer> = counter;
                assert!(std::sync::Arc::ptr_eq(&returned, &ours));
            }
        }
    }

    fn samples() -> cpu::Uniforms {
        cpu::Uniforms {
            legal_alpha: 0.7,
            dark_circle_alpha: 0.9,
            diff_factor: 0.6,
            diff_factor2: 0.25,
            color_threshold_factor: 0.4,
            mix_alpha: 0.35,
            diff_min_threshold: -0.5,
            diff_max_threshold: 0.5,
            high_freq_min_threshold: -0.06,
            high_freq_max_threshold: 0.04,
        }
    }

    fn block(width: u32, height: u32) -> Uniforms {
        let mut uniforms = Uniforms::new(width, height, 90024, 0.5, &samples());
        uniforms.surface_radius = 2.0;
        uniforms.surface_threshold = 30.0;
        uniforms.gauss_offset = 1.5;
        uniforms.box_blur_stage = 1;
        uniforms
    }

    /// Deterministic noise so a failure is reproducible.
    fn noise(len: usize, seed: u32) -> Vec<u8> {
        let mut state = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            })
            .collect()
    }

    /// The byte expansion both backends must agree on: the reciprocal rounded
    /// once, then multiplied. `byte / 255.0` is a different function.
    const INV255: f32 = 1.0 / 255.0;

    #[test]
    fn p15_u8_image_declares_the_byte_kernel_and_the_shared_constant() {
        // No device needed: this pins the ABI the adapter launches against.
        assert!(
            PTX.contains(".visible .entry p15_facial_smooth_composite_u8_kernel("),
            "u8 composite kernel is missing from the P15 image"
        );
        assert!(
            PTX.contains(".visible .entry p15_facial_smooth_composite_kernel("),
            "float composite kernel must stay in the same image"
        );
        let u8_body_start = PTX
            .find(".visible .entry p15_facial_smooth_composite_u8_kernel(")
            .expect("u8 entry");
        let float_body_start = PTX
            .find(".visible .entry p15_facial_smooth_composite_kernel(")
            .expect("float entry");
        assert!(
            float_body_start < u8_body_start,
            "float kernel must keep its original position in the image"
        );
        let body_after = |start: usize| -> &str {
            let tail = &PTX[start..];
            let end = tail[1..]
                .find(".visible .entry")
                .map(|offset| offset + 1)
                .unwrap_or(tail.len());
            &tail[..end]
        };
        let u8_body = body_after(u8_body_start);
        assert!(
            u8_body.contains("ld.global.u8"),
            "u8 kernel must load byte inputs, not float"
        );
        // The float kernel keeps its original byte-free loads; a swap here would
        // silently change its input contract.
        assert!(
            !body_after(float_body_start).contains("ld.global.u8"),
            "float kernel must not start loading bytes"
        );
        // Same single-rounded reciprocal the CPU oracle multiplies by.
        let bits = INV255.to_bits();
        assert_eq!(bits, 0x3B80_8081, "INV255 constant drifted");
        let literal = format!("0f{:08X}", bits);
        assert!(
            u8_body.contains(&literal),
            "u8 kernel must scale by the byte-identical {literal}"
        );
    }

    #[test]
    fn byte_oracle_expansion_is_not_a_division() {
        // Guards the premise the u8 kernel is built on: 126 of 256 byte values
        // differ between the two laws, so a substitution cannot pass silently.
        let differing = (0u32..=255)
            .filter(|byte| {
                let b = *byte as f32;
                (b * INV255).to_bits() != (b / 255.0f32).to_bits()
            })
            .count();
        assert_eq!(differing, 126, "expansion law changed under us");
    }

    // Only the gated GPU comparison consumes this; keep it gated so a
    // non-Windows test build does not report it as dead code.
    #[cfg(windows)]
    fn expand_u8_rgba(values: &[u8]) -> Vec<f32> {
        values.iter().map(|byte| *byte as f32 * INV255).collect()
    }

    #[cfg(windows)]
    #[test]
    fn composite_u8_matches_composite_f32_bit_for_bit() {
        let _cache_guard = super::test_exclusive_cache_guard();
        let Some(nvidia) = gpu() else { return };
        nvidia
            .clear_composite_buffers()
            .expect("clear composite cache");
        for (width, height) in [(64u32, 64u32), (37u32, 19u32)] {
            let (source, base, residual, mask_r, mask_b, skin) = smooth_case(width, height, false);
            let pixels = width as usize * height as usize;
            let uniforms = block(width, height);
            // Float path: exactly what `facial_smooth` builds on the host today.
            // Built with the same reciprocal law the u8 kernel applies, so any
            // remaining difference is the kernel and not the expansion. The
            // division law `facial_smooth` uses is covered separately.
            let mask_f32: Vec<f32> = (0..pixels)
                .flat_map(|i| {
                    [
                        mask_r[i] as f32 * INV255,
                        0.0,
                        mask_b[i] as f32 * INV255,
                        0.0,
                    ]
                })
                .collect();
            let skin_f32: Vec<f32> = skin.iter().map(|byte| *byte as f32 * INV255).collect();
            let (float_out, float_dispatch) = nvidia
                .composite_f32(
                    &expand_u8_rgba(&source.pixels),
                    &mask_f32,
                    &skin_f32,
                    &expand_u8_rgba(&base.pixels),
                    &expand_u8_rgba(&residual.pixels),
                    &uniforms,
                )
                .expect("float composite dispatch");
            // Byte path: same u8 planes the CPU oracle consumes, no host f32.
            let mut mask_rgba = Vec::with_capacity(pixels * 4);
            for i in 0..pixels {
                mask_rgba.extend_from_slice(&[mask_r[i], 0, mask_b[i], 0]);
            }
            let (byte_out, byte_dispatch) = nvidia
                .composite_u8(
                    COMPOSITE_U8,
                    &source.pixels,
                    &mask_rgba,
                    &skin,
                    &base.pixels,
                    &residual.pixels,
                    &uniforms,
                )
                .expect("u8 composite dispatch");
            assert_eq!(byte_dispatch.kernel, COMPOSITE_U8);
            assert_eq!(float_dispatch.kernel, COMPOSITE);
            assert_eq!(
                byte_out
                    .iter()
                    .copied()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
                    .as_slice(),
                float_out
                    .iter()
                    .copied()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
                    .as_slice(),
                "{width}x{height}: byte-input output is not bit-identical"
            );
        }
    }

    #[test]
    fn kernel_argument_block_matches_the_c_header() {
        assert_eq!(size_of::<Uniforms>(), 88);
        assert_eq!(align_of::<Uniforms>(), 4);
        let uniforms = block(8, 8);
        assert_eq!(&uniforms as *const Uniforms as usize % 4, 0);
    }

    #[test]
    fn isa_downgrade_touches_only_the_header() {
        assert_eq!(ptx_isa(PTX), Some((9, 4)));
        // The P15 image is `.target sm_89`, whose ISA floor is 7.8, so 9.3 is a
        // sound re-stamp and only the `.version` line changes.
        let lowered = restamp_ptx(PTX, (9, 3)).expect("9.4 image can be lowered to 9.3");
        assert_eq!(ptx_isa(&lowered), Some((9, 3)));
        assert_eq!(lowered.len(), PTX.len());
        assert_eq!(restamp_ptx(PTX, (9, 4)), None);
        assert_eq!(restamp_ptx(PTX, (10, 0)), None);
    }

    #[test]
    fn restamp_refuses_to_go_below_the_images_own_target() {
        // E01: lowering `.version` below the ISA the `.target` needs would hand
        // the JIT a header its own instruction selection cannot honour.
        assert_eq!(ptx_target_sm(PTX), Some(89));
        assert_eq!(isa_floor_for_sm(89), (7, 8));
        assert_eq!(restamp_ptx(PTX, (7, 7)), None);
        assert_eq!(restamp_ptx(PTX, (7, 8)).map(|p| ptx_isa(&p)), Some(Some((7, 8))));
        // A sm_75 image (the native-infer ops) can go lower than an sm_89 one.
        let ops = include_str!("../native/cuda/native_infer_ops.ptx");
        assert_eq!(ptx_target_sm(ops), Some(75));
        assert_eq!(restamp_ptx(ops, (6, 3)).map(|p| ptx_isa(&p)), Some(Some((6, 3))));
        // ...but never below the global floor.
        assert_eq!(restamp_ptx(ops, (5, 9)), None);
        assert_eq!(MIN_RESTAMP_ISA, (6, 0));
    }

    #[test]
    fn blackwell_floor_is_isa_8_7() {
        // R3: `sm_100` (Blackwell) needs ISA 8.7, not 8.6. A `pub` floor that is
        // too low would let a future sm_100 image be re-stamped below what the
        // JIT accepts.
        assert_eq!(isa_floor_for_sm(100), (8, 7));
        assert_eq!(isa_floor_for_sm(119), (8, 7));
        let image = ".version 9.4\n.target sm_100\n.address_size 64\n";
        assert_eq!(ptx_target_sm(image), Some(100));
        assert_eq!(restamp_ptx(image, (8, 6)), None);
        assert_eq!(
            restamp_ptx(image, (8, 7)).map(|p| ptx_isa(&p)),
            Some(Some((8, 7)))
        );
    }

    #[test]
    fn a_missing_target_is_refused_instead_of_floored_to_the_global_minimum() {
        // R4: a readable `.version` without a `.target` proves no architecture
        // floor, so neither the audit nor the re-stamp may guess one.
        let image = ".version 9.4\n.address_size 64\n";
        assert_eq!(ptx_isa(image), Some((9, 4)));
        assert_eq!(ptx_target_sm(image), None);
        assert_eq!(restamp_ptx(image, (9, 3)), None);
        // Refused even when the driver could take the image as-is: the header is
        // incomplete, and "native" would be an unproven claim.
        assert_eq!(
            audit_ptx(image, 13030, (8, 9)).verdict,
            PtxVerdict::Refused(PTX_NO_TARGET_REASON)
        );
        assert_eq!(
            audit_ptx(image, 13040, (10, 0)).verdict,
            PtxVerdict::Refused(PTX_NO_TARGET_REASON)
        );
        assert_eq!(
            audit_ptx(image, 13030, (8, 9)).refusal(),
            Some(PTX_NO_TARGET_REASON)
        );
    }

    #[test]
    fn ptx_header_fields_are_read_from_the_bundled_images() {
        assert_eq!(ptx_target_sm(PTX), Some(89));
        assert_eq!(ptx_address_size(PTX), Some(64));
        assert_eq!(ptx_target_sm(".target sm_90a"), Some(90));
        assert_eq!(ptx_target_sm(".target sm_75, debug"), Some(75));
        assert_eq!(ptx_target_sm("no target here"), None);
        assert_eq!(ptx_address_size("no address size"), None);
        assert_eq!(compute_cap_sm((8, 9)), 89);
        assert_eq!(compute_cap_sm((10, 0)), 100);
        assert_eq!(compute_cap_sm((-1, 0)), 0);
        assert_eq!(driver_cuda_version(13030), (13, 3));
        assert_eq!(driver_cuda_version(12020), (12, 2));
        assert_eq!(driver_cuda_version(-5), (0, 0));
    }

    #[test]
    fn audit_reports_native_restamped_and_refused_separately() {
        // The shipping host: driver 13.3, RTX 4090 (sm_89), 9.4 image. The ISA
        // is re-stamped, and the verdict names both ends of the rewrite.
        let host = audit_ptx(PTX, 13030, (8, 9));
        assert_eq!(host.image_isa, Some((9, 4)));
        assert_eq!(host.image_target_sm, Some(89));
        assert_eq!(host.driver_isa, (9, 3));
        assert_eq!(host.device_sm, Some(89));
        assert_eq!(
            host.verdict,
            PtxVerdict::Restamped {
                from: (9, 4),
                to: (9, 3)
            }
        );
        assert_eq!(host.refusal(), None);
        assert_eq!(host.loaded_isa(), Some((9, 3)));

        // A driver new enough for the image's own ISA: nothing to do.
        let native = audit_ptx(PTX, 13040, (8, 9));
        assert_eq!(native.verdict, PtxVerdict::Native);
        assert_eq!(native.loaded_isa(), Some((9, 4)));

        // An older card than the `.target`: refused before the JIT, with a
        // reason instead of `CUresult 222`.
        let pascal = audit_ptx(PTX, 13030, (6, 1));
        assert_eq!(
            pascal.verdict,
            PtxVerdict::Refused("ptx .target is newer than this device's SM")
        );
        assert_eq!(pascal.loaded_isa(), None);

        // A driver too old to reach the sm_89 ISA floor.
        let old_driver = audit_ptx(PTX, 10_020, (8, 9));
        assert_eq!(
            old_driver.verdict,
            PtxVerdict::Refused("cuda driver is older than the PTX ISA this image needs")
        );

        // An unreadable SM must not be mistaken for SM 0 and refused.
        let unreadable = audit_ptx(PTX, 13030, (0, 0));
        assert_eq!(unreadable.device_sm, None);
        assert_eq!(
            unreadable.verdict,
            PtxVerdict::Restamped {
                from: (9, 4),
                to: (9, 3)
            }
        );

        // An unreadable header is left to the driver's own error.
        assert_eq!(audit_ptx("junk", 13030, (8, 9)).verdict, PtxVerdict::Unparsed);
        assert_eq!(audit_ptx("junk", 13030, (8, 9)).refusal(), None);
    }

    #[test]
    fn driver_version_maps_to_the_highest_jittable_isa() {
        // The shipping host: driver API 13030 must accept ISA 9.3, not 9.4.
        assert_eq!(driver_ptx_isa(13030), (9, 3));
        assert_eq!(driver_ptx_isa(13040), (9, 4));
        assert_eq!(driver_ptx_isa(12020), (8, 2));
        // A driver older than CUDA 4 has no PTX ISA this mapping can name.
        assert_eq!(driver_ptx_isa(3020), (0, 2));
        assert_eq!(restamp_ptx(PTX, driver_ptx_isa(3020)), None);
        // Re-stamping up front is what the loader now does, so the driver that
        // refuses 9.4 lands on 9.3 directly rather than through error 222.
        let target = driver_ptx_isa(13030);
        assert_eq!(
            restamp_ptx(PTX, target).map(|p| ptx_isa(&p)),
            Some(Some(target))
        );
    }

    #[test]
    fn layout_gates_are_refused() {
        let mut uniforms = block(8, 8);
        uniforms.width = 0;
        assert_eq!(uniforms.validate(), Err(Refusal::ShapeMismatch("uniforms")));

        let mut uniforms = block(8, 8);
        uniforms.stride = 4;
        assert_eq!(uniforms.validate(), Err(Refusal::ShapeMismatch("uniforms")));

        let mut uniforms = block(8, 8);
        uniforms.roi_size = 16;
        assert_eq!(uniforms.validate(), Err(Refusal::ShapeMismatch("roi_size")));

        let mut uniforms = block(8, 8);
        uniforms.pf = 90025;
        assert_eq!(uniforms.validate(), Err(Refusal::UnknownEffect(90025)));

        let mut uniforms = block(8, 8);
        uniforms.pf_value = 0.001;
        assert_eq!(
            uniforms.validate(),
            Err(Refusal::ValueOutOfRange("pf_value"))
        );

        let mut uniforms = block(8, 8);
        uniforms.gate = 0.002;
        assert_eq!(
            uniforms.validate(),
            Err(Refusal::ValueOutOfRange("pf_value"))
        );

        let mut uniforms = block(8, 8);
        uniforms.algo_type = 1;
        assert_eq!(uniforms.validate(), Err(Refusal::NotImplemented(1)));

        let mut uniforms = block(8, 8);
        uniforms.mix_alpha = f32::NAN;
        assert_eq!(
            uniforms.validate(),
            Err(Refusal::ValueOutOfRange("uniforms"))
        );

        let mut uniforms = block(8, 8);
        uniforms.diff_min_threshold = 2.0;
        assert_eq!(
            uniforms.validate(),
            Err(Refusal::ValueOutOfRange("uniforms"))
        );
    }

    #[cfg(windows)]
    fn gpu() -> Option<Nvidia> {
        match Nvidia::open() {
            Ok(nvidia) => Some(nvidia),
            Err(error) => {
                if std::env::var_os("PORTRAIT_CUDA_REQUIRED").is_some() {
                    panic!("CUDA required but unavailable: {error:?}");
                }
                eprintln!("SKIPPED (no NVIDIA execution path): {error:?}");
                None
            }
        }
    }

    #[cfg(windows)]
    #[test]
    fn composite_float_output_matches_composite_pixel() {
        let Some(nvidia) = gpu() else { return };
        let (width, height) = (16, 16);
        let pixels = (width * height) as usize;
        let source: Vec<f32> = noise(pixels * 4, 7)
            .iter()
            .map(|b| *b as f32 / 255.0)
            .collect();
        let base: Vec<f32> = noise(pixels * 4, 11)
            .iter()
            .map(|b| *b as f32 / 255.0)
            .collect();
        let residual: Vec<f32> = noise(pixels * 4, 13)
            .iter()
            .map(|b| *b as f32 / 255.0)
            .collect();
        let mask_r = noise(pixels, 17);
        let mask_b = noise(pixels, 19);
        let skin = noise(pixels, 23);
        let mask: Vec<f32> = (0..pixels)
            .flat_map(|i| [mask_r[i] as f32 / 255.0, 0.0, mask_b[i] as f32 / 255.0, 0.0])
            .collect();
        let skin_plane: Vec<f32> = skin.iter().map(|b| *b as f32 / 255.0).collect();
        let uniforms = block(width, height);
        // The single-channel skin plane is one float per pixel; RGBA packing is
        // the bug this entry point refuses rather than silently mis-indexes.
        assert_eq!(
            nvidia
                .composite_f32(
                    &source,
                    &mask,
                    &skin_plane.repeat(4),
                    &base,
                    &residual,
                    &uniforms
                )
                .err(),
            Some(CudaError::Refused(Refusal::ShapeMismatch("skin_mask")))
        );
        let (gpu, dispatch) = nvidia
            .composite_f32(&source, &mask, &skin_plane, &base, &residual, &uniforms)
            .expect("real GPU dispatch");
        assert_eq!(dispatch.kernel, COMPOSITE);
        assert_eq!(dispatch.ptx_bytes, PTX.len());
        assert!(dispatch.compute_cap.0 >= 8, "PTX needs sm_89 or newer");

        let mut worst = 0f32;
        for pixel in 0..pixels {
            let at = pixel * 4;
            let rgba =
                |values: &[f32]| [values[at], values[at + 1], values[at + 2], values[at + 3]];
            let expected = cpu::composite_pixel(
                rgba(&source),
                rgba(&base),
                rgba(&residual),
                mask_r[pixel] as f32 / 255.0,
                mask_b[pixel] as f32 / 255.0,
                skin[pixel] as f32 / 255.0,
                samples(),
            )
            .unwrap();
            for channel in 0..4 {
                let delta = (expected[channel] - gpu[at + channel]).abs();
                if delta > 1e-5 {
                    panic!(
                        "pixel {pixel} channel {channel}: cpu {:?} gpu {:?} source {:?} base {:?} residual {:?} masks {:?}",
                        expected,
                        &gpu[at..at + 4],
                        rgba(&source),
                        rgba(&base),
                        rgba(&residual),
                        (mask_r[pixel], mask_b[pixel], skin[pixel])
                    );
                }
                worst = worst.max(delta);
            }
        }
        eprintln!(
            "GPU {} cc{}.{} driver {} isa {}.{} kernel {} grid {}x{} block {}x{} worst_float_delta={}",
            dispatch.device,
            dispatch.compute_cap.0,
            dispatch.compute_cap.1,
            dispatch.driver_version,
            dispatch.ptx_isa.0,
            dispatch.ptx_isa.1,
            dispatch.kernel,
            dispatch.grid.0,
            dispatch.grid.1,
            dispatch.block.0,
            dispatch.block.1,
            worst,
        );
    }

    #[cfg(windows)]
    #[test]
    fn rgba8_wrapper_is_byte_identical_to_the_cpu_twin() {
        let Some(nvidia) = gpu() else { return };
        let (width, height) = (64, 64);
        let pixels = (width * height) as usize;
        let source = Image::new(width, height, noise(pixels * 4, 7)).unwrap();
        let base = Image::new(width, height, noise(pixels * 4, 11)).unwrap();
        let residual = Image::new(width, height, noise(pixels * 4, 13)).unwrap();
        let mask_r = noise(pixels, 17);
        let mask_b = noise(pixels, 19);
        let skin = noise(pixels, 23);

        let expected = cpu::apply(
            &source,
            &base,
            &residual,
            &mask_r,
            &mask_b,
            &skin,
            samples(),
        )
        .unwrap();
        let (actual, dispatch) = nvidia
            .facial_smooth(
                &source,
                &base,
                &residual,
                &mask_r,
                &mask_b,
                &skin,
                90024,
                0.5,
                &samples(),
            )
            .expect("real GPU dispatch");

        assert_eq!(dispatch.kernel, COMPOSITE);
        let mut worst = 0i16;
        let mut differing = 0usize;
        for (index, (left, right)) in expected.pixels.iter().zip(&actual.pixels).enumerate() {
            let delta = (*left as i16 - *right as i16).abs();
            differing += usize::from(delta != 0);
            if index % 4 == 3 {
                assert_eq!(delta, 0, "alpha diverged at pixel {}", index / 4);
            }
            worst = worst.max(delta);
        }
        // A one-level tolerance hid nothing here; the twin is exact, so demand it.
        assert_eq!(
            worst,
            0,
            "{differing} of {} bytes differ, max delta {worst}",
            expected.pixels.len()
        );
    }

    #[cfg(windows)]
    fn smooth_case(
        width: u32,
        height: u32,
        constant: bool,
    ) -> (Image, Image, Image, Vec<u8>, Vec<u8>, Vec<u8>) {
        let pixels = (width * height) as usize;
        if constant {
            (
                Image::solid(width, height, [127, 63, 191, 255]),
                Image::solid(width, height, [91, 113, 137, 255]),
                Image::solid(width, height, [19, 29, 43, 255]),
                vec![128; pixels],
                vec![64; pixels],
                vec![200; pixels],
            )
        } else {
            (
                Image::new(width, height, noise(pixels * 4, 7)).unwrap(),
                Image::new(width, height, noise(pixels * 4, 11)).unwrap(),
                Image::new(width, height, noise(pixels * 4, 13)).unwrap(),
                noise(pixels, 17),
                noise(pixels, 19),
                noise(pixels, 23),
            )
        }
    }

    #[cfg(windows)]
    #[test]
    fn reused_shape_buffers_are_byte_identical_for_constant_and_random_fields() {
        let _cache_guard = super::test_exclusive_cache_guard();
        let Some(nvidia) = gpu() else { return };
        nvidia
            .clear_composite_buffers()
            .expect("clear composite cache");
        let cases = [
            ("constant_64", 64, 64, true, 1usize),
            ("random_64_same_shape", 64, 64, false, 0usize),
            ("random_37x19_shape_change", 37, 19, false, 1usize),
            ("random_64_return_shape", 64, 64, false, 0usize),
        ];
        for (label, width, height, constant, cold_allocations) in cases {
            let (source, base, residual, mask_r, mask_b, skin) =
                smooth_case(width, height, constant);
            let expected = cpu::apply(
                &source,
                &base,
                &residual,
                &mask_r,
                &mask_b,
                &skin,
                samples(),
            )
            .unwrap();

            let before_syncs = super::driver::context_syncs();
            let before = super::driver::device_allocations();
            let (first, dispatch) = nvidia
                .facial_smooth(
                    &source,
                    &base,
                    &residual,
                    &mask_r,
                    &mask_b,
                    &skin,
                    90024,
                    0.5,
                    &samples(),
                )
                .expect("real GPU dispatch");
            let cold = super::driver::device_allocations() - before;
            let cold_syncs = super::driver::context_syncs() - before_syncs;

            let before_syncs = super::driver::context_syncs();
            let before = super::driver::device_allocations();
            let (second, _) = nvidia
                .facial_smooth(
                    &source,
                    &base,
                    &residual,
                    &mask_r,
                    &mask_b,
                    &skin,
                    90024,
                    0.5,
                    &samples(),
                )
                .expect("warm GPU dispatch");
            let warm = super::driver::device_allocations() - before;
            let warm_syncs = super::driver::context_syncs() - before_syncs;

            assert_eq!(cold, cold_allocations, "{label}: cold allocations");
            assert_eq!(warm, 0, "{label}: warm allocations");
            assert_eq!(
                cold_syncs, 0,
                "{label}: readback owns the cold sync boundary"
            );
            assert_eq!(
                warm_syncs, 0,
                "{label}: readback owns the warm sync boundary"
            );
            assert_eq!(dispatch.kernel, COMPOSITE);
            assert_eq!(first.pixels, expected.pixels, "{label}: CPU byte mismatch");
            assert_eq!(
                second.pixels, expected.pixels,
                "{label}: warm CPU byte mismatch"
            );
            assert_eq!(first.pixels, second.pixels, "{label}: reuse changed output");
            eprintln!(
                "{label} {}x{} cold_alloc={cold} warm_alloc={warm} cold_sync={cold_syncs} warm_sync={warm_syncs} kernel={} device={} bytes={} exact",
                width,
                height,
                dispatch.kernel,
                dispatch.device,
                first.pixels.len()
            );
        }

        let (source, base, residual, mask_r, mask_b, skin) = smooth_case(64, 64, false);
        let expected = cpu::apply(
            &source,
            &base,
            &residual,
            &mask_r,
            &mask_b,
            &skin,
            samples(),
        )
        .unwrap();
        let before_allocations = super::driver::device_allocations();
        let before_syncs = super::driver::context_syncs();
        let mut micros = Vec::with_capacity(20);
        for _ in 0..20 {
            let started = std::time::Instant::now();
            let (actual, _) = nvidia
                .facial_smooth(
                    &source,
                    &base,
                    &residual,
                    &mask_r,
                    &mask_b,
                    &skin,
                    90024,
                    0.5,
                    &samples(),
                )
                .expect("warm timing dispatch");
            micros.push(started.elapsed().as_micros() as u64);
            assert_eq!(actual.pixels, expected.pixels);
        }
        assert_eq!(super::driver::device_allocations(), before_allocations);
        assert_eq!(super::driver::context_syncs(), before_syncs);
        micros.sort_unstable();
        eprintln!(
            "warm_64x64 samples=20 p50_us={} p95_us={} min_us={} max_us={}",
            micros[micros.len() / 2],
            micros[micros.len() * 95 / 100 - 1],
            micros[0],
            micros[micros.len() - 1],
        );
    }

    #[cfg(windows)]
    #[test]
    fn failed_kernel_load_reuses_the_shared_context() {
        {
            let Some(_probe) = gpu() else { return };
        }
        assert_eq!(super::driver::live_contexts(), 1, "one shared context");
        for _ in 0..8 {
            let error = match Nvidia::open_image("not a ptx image") {
                Err(error) => error,
                Ok(_) => panic!("junk PTX must not load"),
            };
            assert!(
                matches!(error, CudaError::Driver("cuModuleLoadDataEx", _)),
                "junk PTX must fail at load, got {error:?}"
            );
            assert_eq!(
                super::driver::live_contexts(),
                1,
                "a failed module load must not rebuild the context"
            );
        }
        let _gpu = Nvidia::open_image(PTX).expect("bundled image still loads");
        assert_eq!(super::driver::live_contexts(), 1);
    }

    #[cfg(windows)]
    #[test]
    fn portrait_stage_handles_share_one_context_without_holding_the_lock() {
        const SECOND_STAGE_PTX: &str = include_str!("../native/cuda/skin_lut.ptx");

        let Some(first) = gpu() else { return };
        let second = Nvidia::open_ptx(SECOND_STAGE_PTX).expect("second stage handle");
        let third = Nvidia::open_ptx(PTX).expect("third stage handle");
        assert_eq!(
            super::driver::live_contexts(),
            1,
            "all handles share one context"
        );

        let uniforms = block(16, 16);
        let source = vec![0.5; uniforms.buffer_f32()];
        first
            .run_pass(Pass::BoxBlur, &source, &uniforms)
            .expect("a retained handle still dispatches");

        drop((first, second, third));
        assert_eq!(
            super::driver::live_contexts(),
            1,
            "the process registry keeps the shared context alive"
        );
    }

    #[cfg(windows)]
    #[test]
    fn non_finite_and_out_of_range_inputs_are_refused() {
        let Some(nvidia) = gpu() else { return };
        let uniforms = block(4, 4);
        let len = uniforms.buffer_f32();
        let pixels = len / 4;
        let plane = vec![0.5f32; len];
        let mask = vec![0.5f32; len];
        let skin = vec![0.5f32; pixels];
        let run = |source: &[f32], mask: &[f32], skin: &[f32]| {
            nvidia
                .composite_f32(source, mask, skin, &plane, &plane, &uniforms)
                .err()
        };
        assert_eq!(
            run(&plane, &mask, &skin),
            None,
            "clean inputs must dispatch"
        );

        for slot in [0usize, len - 1] {
            let mut nan = plane.clone();
            nan[slot] = f32::NAN;
            assert_eq!(
                run(&nan, &mask, &skin),
                Some(CudaError::Refused(Refusal::ValueOutOfRange("pixel")))
            );

            let mut inf = plane.clone();
            inf[slot] = f32::NEG_INFINITY;
            assert_eq!(
                nvidia
                    .composite_f32(&plane, &mask, &skin, &inf, &plane, &uniforms)
                    .err(),
                Some(CudaError::Refused(Refusal::ValueOutOfRange("pixel")))
            );
        }

        for (slot, value) in [(0usize, 1.001f32), (2, -0.001), (0, f32::NAN)] {
            let mut broken = mask.clone();
            broken[slot] = value;
            assert_eq!(
                run(&plane, &broken, &skin),
                Some(CudaError::Refused(Refusal::ValueOutOfRange("mask")))
            );
        }
        // `.g` and `.a` are not weights the recovered law reads, so junk there
        // must not refuse a job the CPU lane would also accept.
        let mut unused = mask.clone();
        unused[1] = f32::NAN;
        unused[3] = 7.5;
        assert_eq!(run(&plane, &unused, &skin), None);
        let mut broken = skin.clone();
        broken[3] = 1.5;
        assert_eq!(
            run(&plane, &mask, &broken),
            Some(CudaError::Refused(Refusal::ValueOutOfRange("mask")))
        );

        let mut broken = vec![0.5f32; len];
        broken[7] = f32::NAN;
        assert_eq!(
            nvidia.run_pass(Pass::BoxBlur, &broken, &uniforms).err(),
            Some(CudaError::Refused(Refusal::ValueOutOfRange("pixel")))
        );
    }

    #[cfg(windows)]
    #[test]
    fn padded_rows_are_ignored_by_the_input_gates() {
        let Some(nvidia) = gpu() else { return };
        let mut uniforms = block(4, 4);
        uniforms.stride = 6;
        let len = uniforms.buffer_f32();
        let mut source = vec![0.5f32; len];
        let mask = vec![0.5f32; len];
        let skin = vec![0.5f32; len / 4];
        // Garbage in the two padding columns of every row must not be refused.
        for row in 0..uniforms.height as usize {
            for column in uniforms.width as usize..uniforms.stride as usize {
                source[row * uniforms.stride as usize * 4 + column * 4] = f32::NAN;
            }
        }
        let (output, dispatch) = nvidia
            .composite_f32(&source, &mask, &skin, &source, &source, &uniforms)
            .expect("padding is never read by the kernel");
        assert_eq!(output.len(), len);
        assert_eq!(dispatch.grid, (1, 1));
    }

    #[cfg(windows)]
    #[test]
    fn blur_passes_preserve_a_constant_field() {
        let Some(nvidia) = gpu() else { return };
        let uniforms = block(32, 32);
        let pixels = (uniforms.width * uniforms.height) as usize;
        let source: Vec<f32> = (0..pixels)
            .flat_map(|_| [0.25f32, 0.5, 0.75, 1.0])
            .collect();
        for pass in [Pass::Surface, Pass::Gauss, Pass::BoxBlur] {
            let (output, dispatch) = nvidia
                .run_pass(pass, &source, &uniforms)
                .expect("real GPU dispatch");
            assert_eq!(dispatch.kernel, pass.kernel());
            let worst = output
                .iter()
                .zip(&source)
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0f32, f32::max);
            assert!(
                worst < 1e-6,
                "{:?} shifted a constant field by {worst}",
                pass
            );
        }
    }

    // -- B04: SM 8.9 launch candidates -------------------------------------

    #[test]
    fn ada_limits_name_sm_8_9_and_are_self_consistent() {
        assert_eq!((ADA_SM89_LIMITS.sm_major, ADA_SM89_LIMITS.sm_minor), ADA_SM_VERSION);
        assert_eq!(ADA_SM89_LIMITS.max_threads_per_block, 1024);
        // 1536 threads per SM is 48 warps of 32.
        assert_eq!(
            ADA_SM89_LIMITS.max_threads_per_sm,
            ADA_SM89_LIMITS.max_warps_per_sm * 32
        );
        // The opt-in shared-memory ceiling sits below the per-SM pool.
        assert!(ADA_SM89_LIMITS.shared_memory_per_block < ADA_SM89_LIMITS.shared_memory_per_sm);
        // A block cannot ask for more threads than the SM holds.
        assert!(ADA_SM89_LIMITS.max_threads_per_block <= ADA_SM89_LIMITS.max_threads_per_sm);
    }

    #[test]
    fn every_designed_ada_candidate_is_legal_and_reports_occupancy() {
        assert_eq!(ADA_1D_LAUNCH_CANDIDATES.len(), 4);
        for candidate in ADA_1D_LAUNCH_CANDIDATES {
            assert!(
                is_ada_legal(&candidate),
                "designed candidate {candidate:?} must be legal"
            );
            let occupancy = estimate_cuda_occupancy(&candidate, &ADA_SM89_LIMITS)
                .expect("legal candidate has an estimate");
            assert!(occupancy.occupancy > 0.0 && occupancy.occupancy <= 1.0);
            assert!(occupancy.resident_warps <= ADA_SM89_LIMITS.max_warps_per_sm);
            assert!(occupancy.resident_blocks <= ADA_SM89_LIMITS.max_blocks_per_sm);
            // Every limiter is a positive count for a legal candidate.
            assert!(occupancy.blocks_by_threads > 0);
            assert!(occupancy.blocks_by_warps > 0);
            assert!(occupancy.blocks_by_registers > 0);
            assert!(occupancy.blocks_by_shared_memory > 0);
        }
    }

    #[test]
    fn occupancy_is_bounded_by_the_tightest_limiter() {
        // 256 threads with 128 registers each: 256 * 128 = 32 768 registers per
        // block, so at most two blocks fit in a 65 536-register SM even though
        // threads and warps would allow more.
        let register_bound = CudaLaunchCandidate {
            block: (256, 1),
            shared_memory_bytes: 0,
            vector_width: 4,
            registers_per_thread: 128,
        };
        let occupancy =
            estimate_cuda_occupancy(&register_bound, &ADA_SM89_LIMITS).expect("legal");
        assert_eq!(occupancy.blocks_by_registers, 2);
        assert_eq!(occupancy.resident_blocks, 2);
        assert_eq!(occupancy.resident_warps, 16);

        // 48 KiB of shared memory per block: the 100 KiB SM fits two.
        let shared_bound = CudaLaunchCandidate {
            block: (128, 1),
            shared_memory_bytes: 48 * 1024,
            vector_width: 1,
            registers_per_thread: 32,
        };
        let occupancy =
            estimate_cuda_occupancy(&shared_bound, &ADA_SM89_LIMITS).expect("legal");
        assert_eq!(occupancy.blocks_by_shared_memory, 2);
        assert_eq!(occupancy.resident_blocks, 2);
    }

    #[test]
    fn illegal_candidates_are_named_before_any_launch() {
        let too_many_threads = CudaLaunchCandidate {
            block: (2048, 1),
            shared_memory_bytes: 0,
            vector_width: 1,
            registers_per_thread: 32,
        };
        assert_eq!(
            validate_cuda_launch_candidate(&too_many_threads, &ADA_SM89_LIMITS),
            Err(CudaLaunchError::TooManyThreadsPerBlock {
                threads: 2048,
                limit: 1024
            })
        );

        let zero_block = CudaLaunchCandidate {
            block: (0, 4),
            shared_memory_bytes: 0,
            vector_width: 1,
            registers_per_thread: 32,
        };
        assert_eq!(
            validate_cuda_launch_candidate(&zero_block, &ADA_SM89_LIMITS),
            Err(CudaLaunchError::ZeroBlock)
        );

        let odd_vector = CudaLaunchCandidate {
            block: (128, 1),
            shared_memory_bytes: 0,
            vector_width: 3,
            registers_per_thread: 32,
        };
        assert_eq!(
            validate_cuda_launch_candidate(&odd_vector, &ADA_SM89_LIMITS),
            Err(CudaLaunchError::UnsupportedVectorWidth { width: 3 })
        );

        let too_much_shared = CudaLaunchCandidate {
            block: (128, 1),
            shared_memory_bytes: ADA_SM89_LIMITS.shared_memory_per_block + 1,
            vector_width: 1,
            registers_per_thread: 32,
        };
        assert!(matches!(
            validate_cuda_launch_candidate(&too_much_shared, &ADA_SM89_LIMITS),
            Err(CudaLaunchError::SharedMemoryTooLarge { .. })
        ));

        let too_many_registers = CudaLaunchCandidate {
            block: (128, 1),
            shared_memory_bytes: 0,
            vector_width: 1,
            registers_per_thread: 256,
        };
        assert_eq!(
            validate_cuda_launch_candidate(&too_many_registers, &ADA_SM89_LIMITS),
            Err(CudaLaunchError::TooManyRegistersPerThread {
                registers: 256,
                limit: 255
            })
        );

        // 1024 threads x 128 registers = 131 072 > 65 536: legal per-thread and
        // per-block, illegal per-SM.
        let block_over_sm = CudaLaunchCandidate {
            block: (1024, 1),
            shared_memory_bytes: 0,
            vector_width: 1,
            registers_per_thread: 128,
        };
        assert!(matches!(
            validate_cuda_launch_candidate(&block_over_sm, &ADA_SM89_LIMITS),
            Err(CudaLaunchError::RegistersPerBlockExceedSm { .. })
        ));
        // A candidate that fails validation has no occupancy estimate.
        assert!(estimate_cuda_occupancy(&block_over_sm, &ADA_SM89_LIMITS).is_err());
    }

    #[test]
    fn selection_is_deterministic_and_prefers_a_legal_wide_shape() {
        let (candidate, occupancy) =
            select_cuda_launch_candidate(&ADA_1D_LAUNCH_CANDIDATES, &ADA_SM89_LIMITS)
                .expect("at least one legal candidate");
        // Repeated calls agree, and the pick is legal.
        let (again, _) =
            select_cuda_launch_candidate(&ADA_1D_LAUNCH_CANDIDATES, &ADA_SM89_LIMITS).unwrap();
        assert_eq!(candidate, again);
        assert!(is_ada_legal(candidate));
        assert!(occupancy.occupancy > 0.0);

        // A slice with only illegal candidates selects nothing instead of
        // inventing a fallback.
        let illegal = [CudaLaunchCandidate {
            block: (4096, 1),
            shared_memory_bytes: 0,
            vector_width: 1,
            registers_per_thread: 32,
        }];
        assert!(select_cuda_launch_candidate(&illegal, &ADA_SM89_LIMITS).is_none());
        assert!(select_cuda_launch_candidate(&[], &ADA_SM89_LIMITS).is_none());
    }

    #[test]
    fn grid_covers_every_element_and_never_under_launches() {
        let candidate = CudaLaunchCandidate {
            block: (256, 1),
            shared_memory_bytes: 0,
            vector_width: 4,
            registers_per_thread: 32,
        };
        // 1024 elements / (256 threads * 4) = exactly one block.
        assert_eq!(candidate.grid_for_linear(1024), (1, 1));
        // One element past that is a second block.
        assert_eq!(candidate.grid_for_linear(1025), (2, 1));
        // Zero elements still submits one block (the kernel retires it).
        assert_eq!(candidate.grid_for_linear(0), (1, 1));
        // Every element is covered: blocks * threads * vector >= elements.
        for elements in [1usize, 255, 256, 257, 4095, 1 << 20] {
            let (blocks, _) = candidate.grid_for_linear(elements);
            let capacity = blocks as u64 * candidate.threads() as u64 * candidate.vector_width as u64;
            assert!(capacity >= elements as u64, "grid under-launched {elements}");
        }
    }

    #[test]
    fn vector_width_respects_count_and_base_alignment() {
        // 16 float4-aligned elements: widest vector.
        assert_eq!(vector_width_for(16, 256, 4), 4);
        // Not a multiple of 4 elements: falls back to 2.
        assert_eq!(vector_width_for(10, 256, 4), 2);
        // Odd count: scalar.
        assert_eq!(vector_width_for(9, 256, 4), 1);
        // Aligned count but a 4-byte base: float4 would straddle a 16-byte
        // boundary, so only float2 is safe (8-byte alignment holds).
        assert_eq!(vector_width_for(16, 8, 4), 2);
        // 4-byte base: scalar.
        assert_eq!(vector_width_for(16, 4, 4), 1);
        // Zero element size cannot vectorize.
        assert_eq!(vector_width_for(16, 256, 0), 1);
    }

    #[test]
    fn dense_vector_width_refuses_strided_planes() {
        // Dense 4x16 float plane, 256-byte base: vectorized.
        assert_eq!(vector_width_for_dense(4, 16, 16, 256, 4), 4);
        // A padded row (stride > width) cannot be vectorized without a per-row
        // tail, so it is scalar even though the total count is divisible.
        assert_eq!(vector_width_for_dense(4, 16, 20, 256, 4), 1);
        assert!(!is_dense_row_major(16, 4, 20));
        assert!(is_dense_row_major(16, 4, 16));
        // Degenerate dimensions are not dense.
        assert_eq!(vector_width_for_dense(0, 16, 16, 256, 4), 1);
        assert!(!is_dense_row_major(0, 4, 0));
    }
}


/// CUDA Graph recorder tests: real driver, real kernels, no ONNX model on disk.
///
/// These prove the two properties the session relies on — a recorded graph
/// replays the recorded sequence exactly, and a pass with a host round trip is
/// refused instead of silently pointing at dead memory. Without a CUDA device
/// they report and return, so the suite still passes on CI.
#[cfg(all(windows, test))]
mod graph_tests {
    use super::*;
    use crate::native_infer::ops_elem_norm::{ElemNormKernels, UnaryOp};

    fn f32_bytes(values: &[f32]) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
        }
    }

    fn f32_bytes_mut(values: &mut [f32]) -> &mut [u8] {
        unsafe {
            std::slice::from_raw_parts_mut(
                values.as_mut_ptr().cast::<u8>(),
                std::mem::size_of_val(values),
            )
        }
    }

    fn open_kernels() -> Option<ElemNormKernels> {
        match ElemNormKernels::open() {
            Ok(kernels) => Some(kernels),
            Err(error) => {
                eprintln!("no CUDA device on this host: {error:?}");
                None
            }
        }
    }

    #[test]
    fn graph_record_replays_a_kernel_sequence_identically() {
        let Some(kernels) = open_kernels() else {
            return;
        };
        let gpu = kernels.nvidia();
        const COUNT: usize = 4096;
        let source: Vec<f32> = (0..COUNT).map(|i| (i as f32 - 2048.0) / 61.0).collect();

        let x = gpu.alloc_buffer(COUNT * 4).expect("x");
        let mid = gpu.alloc_buffer(COUNT * 4).expect("mid");
        let y = gpu.alloc_buffer(COUNT * 4).expect("y");
        gpu.upload_buffer(&x, f32_bytes(&source))
            .expect("upload source");

        // Reference: the same two kernels, launched directly.
        kernels
            .unary_f32(UnaryOp::Sigmoid, x.handle(), mid.handle(), COUNT, 0.0, 0.0)
            .expect("sigmoid");
        kernels
            .unary_f32(UnaryOp::Relu, mid.handle(), y.handle(), COUNT, 0.0, 0.0)
            .expect("relu");
        let mut direct = vec![0.0f32; COUNT];
        gpu.download_buffer(&y, f32_bytes_mut(&mut direct))
            .expect("download reference");

        // Recording: the two launches become nodes and nothing runs.
        let before = graph_metrics();
        graph_record_begin().expect("begin recording");
        kernels
            .unary_f32(UnaryOp::Sigmoid, x.handle(), mid.handle(), COUNT, 0.0, 0.0)
            .expect("recorded sigmoid");
        kernels
            .unary_f32(UnaryOp::Relu, mid.handle(), y.handle(), COUNT, 0.0, 0.0)
            .expect("recorded relu");
        assert_eq!(graph_record_nodes(), 2);
        assert_eq!(graph_record_first_violation(), None);
        let mut exec = graph_record_end().expect("instantiate");
        assert_eq!(exec.node_count(), 2);
        assert_eq!(graph_metrics().instantiations, before.instantiations + 1);

        // A replay has to rewrite the output even if it was cleared meanwhile.
        let cleared = vec![0u8; COUNT * 4];
        gpu.upload_buffer(&y, &cleared).expect("clear output");
        let stream = gpu.create_stream().expect("stream");
        // E02: warm the executable on the same stream the replay uses, then
        // prove the replay itself is what wrote the output.
        if gpu.graph_upload(&mut exec, &stream).expect("graph upload") {
            assert!(exec.is_uploaded());
        }
        gpu.graph_launch(&mut exec, &stream).expect("graph launch");
        gpu.stream_sync(&stream).expect("stream sync");
        assert_eq!(graph_metrics().launches, before.launches + 1);
        let mut replayed = vec![0.0f32; COUNT];
        gpu.download_buffer(&y, f32_bytes_mut(&mut replayed))
            .expect("download replayed");
        assert_eq!(
            direct, replayed,
            "graph replay diverged from the recorded launches"
        );
        eprintln!("CUDA_GRAPH_REPLAY nodes=2 identical=1");
    }

    #[test]
    fn graph_record_refuses_a_pass_with_a_host_round_trip() {
        let Some(kernels) = open_kernels() else {
            return;
        };
        let gpu = kernels.nvidia();
        let buffer = gpu.alloc_buffer(16).expect("buffer");
        graph_record_begin().expect("begin recording");
        gpu.upload_buffer(&buffer, &[0u8; 16]).expect("upload");
        assert_eq!(graph_record_first_violation(), Some("host upload"));
        let mut host = [0u8; 16];
        gpu.download_buffer(&buffer, &mut host).expect("download");
        // The first violation wins: it names the cause, not the consequence.
        assert_eq!(graph_record_first_violation(), Some("host upload"));
        assert!(matches!(
            graph_record_end(),
            Err(GraphRecordError::NotStatic("host upload"))
        ));
        // The recording is gone, so a later pass cannot inherit it.
        assert_eq!(graph_record_nodes(), 0);
    }

    /// E02: an event orders two streams on the device, with no host-wide sync.
    #[test]
    fn event_orders_two_streams_and_measures_device_time() {
        let Some(kernels) = open_kernels() else {
            return;
        };
        let gpu = kernels.nvidia();
        let producer = gpu.create_stream().expect("producer stream");
        let consumer = gpu.create_stream().expect("consumer stream");

        // A timing event, so `event_elapsed_ms` has something to measure.
        let start = gpu.create_event(true).expect("start event");
        let end = gpu.create_event(true).expect("end event");
        gpu.event_record(&start, &producer).expect("record start");
        // The consumer waits for the producer's marker without the host
        // blocking, which is the whole point of the event.
        gpu.stream_wait_event(&consumer, &start)
            .expect("stream wait");
        gpu.event_sync(&start).expect("event sync");
        assert!(gpu.event_ready(&start).expect("event ready"));

        // An event that already fired measures zero-or-more milliseconds.
        gpu.event_record(&end, &consumer).expect("record end");
        gpu.stream_sync(&consumer).expect("consumer sync");
        let millis = gpu.event_elapsed_ms(&start, &end).expect("elapsed");
        assert!(millis >= 0.0, "device time must not be negative: {millis}");

        // A non-timing event is still usable for ordering.
        let ordering = gpu.create_event(false).expect("ordering event");
        gpu.event_record(&ordering, &producer)
            .expect("record ordering");
        gpu.event_sync(&ordering).expect("sync ordering");
        eprintln!("CUDA_EVENT_ORDERING ok elapsed_ms={millis:.6}");
    }

    /// E02: the pinned upload/download pair is asynchronous and byte-exact.
    #[test]
    fn pinned_async_round_trip_preserves_bytes() {
        let Some(kernels) = open_kernels() else {
            return;
        };
        let gpu = kernels.nvidia();
        let bytes = 4096usize;
        let device = gpu.alloc_buffer(bytes).expect("device buffer");
        let mut upload = gpu.alloc_pinned(bytes).expect("pinned upload");
        let mut readback = gpu.alloc_pinned(bytes).expect("pinned readback");
        let stream = gpu.create_stream().expect("stream");

        let source: Vec<u8> = (0..bytes).map(|i| ((i * 7 + 3) % 251) as u8).collect();
        upload.copy_from(&source);
        gpu.upload_pinned_async(&device, &upload, &stream)
            .expect("pinned upload");
        gpu.download_pinned_async(&device, &mut readback, &stream)
            .expect("pinned download");
        gpu.stream_sync(&stream).expect("stream sync");

        let mut out = vec![0u8; bytes];
        readback.copy_to(&mut out);
        assert_eq!(out, source, "pinned round trip changed the bytes");

        // An out-of-range request is a typed refusal, not a device overrun.
        assert!(matches!(
            gpu.upload_async_at(&device, bytes - 8, &[0u8; 16], &stream),
            Err(CudaError::Refused(Refusal::ShapeMismatch(_)))
        ));
    }
}
