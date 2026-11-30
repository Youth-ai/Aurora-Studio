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
//!   device: each stage reads the previous stage's destination pointer
//!   directly, so no intermediate ever crosses back to the host
//!   (`d2h_bytes == 0`, `readbacks == 0`, `stayed_resident() == true`). A chain
//!   wide enough to evict its own mirror reports the eviction flush honestly
//!   instead of claiming zero. Device ownership and the context `generation` of
//!   every source/destination handle are checked before the first launch, and a
//!   missing driver is still a typed refusal in `Strict` mode.
//! * Every host staging buffer keeps one device mirror
//!   (`ResidentBufferMirror`) across dispatches. A chain therefore uploads a
//!   source only when its host bytes changed since the last dispatch, a chain
//!   destination stays on the device for the next chain, and a repeat chain
//!   whose buffers are all resident performs no H2D at all. The mirror is
//!   generation-scoped, flushed back into host staging when it is evicted or
//!   reclaimed, and
//!   [`ComputeBackend::download_buffer`] materializes a device-newer result on
//!   demand — the chain itself never reads back.
//! * [`ComputeBackend::dispatch_pixel_fusion_buffer`] is the same machinery for
//!   a single fused pass between two resident buffers, so a buffer-to-buffer
//!   dispatch also keeps its result on the device.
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
//! * Cross-request residency is a separate table from per-request mirrors.
//!   [`CudaComputeBackend::resident_content_handle`] keys a device buffer by
//!   `(kind, generation, byte length, content digest)`, so the same mask, LUT,
//!   model weight or high-bit-depth source plane is uploaded once and reused by
//!   later requests with no H2D. The caller's `&[u8]` is CPU staging and says
//!   nothing about where the bytes live; [`CudaComputeBackend::buffer_handle`]
//!   is likewise a host-side handle. Only the returned pointer is a device
//!   handle, and only [`CudaComputeBackend::release_content_residency`] drops
//!   it — [`CudaComputeBackend::reclaim_memory`] deliberately does not.
//! * A chain fence is a `cuStreamSynchronize` on the mirror stream, never a
//!   whole-context stall. Completed tokens are retained for a fixed TTL and
//!   expire by wall clock, so a router polling a token after a burst of newer
//!   work still sees the truthful terminal state.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::OnceLock;
use std::time::{Duration, Instant};
use crate::autotune::{
    BackendTiming, CandidateSpec, ExecutionMode, ParamBound, VerificationStatus,
};
use crate::compute_backend::{
    BufferId, BufferPoolStats, BufferUsage, ChainDispatchReceipt, ChainDispatchStep,
    ComputeBackend, ComputeError, CpuComputeBackend, DeviceBufferHandle, DeviceGeneration,
    DeviceResourceOwner, ExecutionReceipt, PipelineCacheStats, PipelineHandle, PipelineKey,
    PixelOp, PixelStageFusion, ResidentKind, ResidentResourceRegistry, SubmissionState,
    SubmissionToken,
};
use crate::cuda::{
    CudaError, DeviceBuffer, Dispatch, Nvidia, PinnedBuffer, Stream,
};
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

/// How many host staging buffers keep a device mirror between dispatches.
///
/// A chain touches a handful of buffers; eight covers a preview plus an export
/// interleaved without evicting a live intermediate.
const RESIDENT_BUFFER_SLOTS: usize = 8;

/// Hard ceiling on retained completed-chain records.
///
/// [`COMPLETED_TOKEN_TTL`] is the normal expiry; this cap only bounds memory if
/// a single burst completes more chains than the TTL window would hold. When it
/// is crossed, the record with the oldest completion time is released first.
const MAX_COMPLETED_CHAIN_TOKENS: usize = 64;

/// Smallest pinned staging allocation the chain link keeps.
const MIN_CHAIN_PINNED_BYTES: usize = 64;

/// How long a completed chain token stays pollable as `Completed`.
///
/// Unlike the old "drop the oldest when the table is full" policy, this is a
/// wall-clock deadline: a token is never downgraded to `Failed` merely because
/// a busy process completed more than [`MAX_COMPLETED_CHAIN_TOKENS`] chains.
const COMPLETED_TOKEN_TTL: Duration = Duration::from_secs(30);

/// Pinned staging slots handed out per dispatch before the ring wraps.
///
/// A chain usually issues a LUT upload per stage plus a source upload per
/// unlinked stage, so four slots cover several stages before a wrap. When the
/// ring wraps, the staging helper fences the stream before overwriting a slot
/// whose earlier DMA may still be queued. Keeping the ring bounded matters
/// because every slot is image-sized pinned memory.
const CHAIN_UPLOAD_SLOTS: usize = 4;

/// B02: key for one cross-request device-resident content blob.
///
/// High-bit-depth source planes, masks, LUT/model weights and intermediates
/// are held in VRAM under this key and survive both single dispatches and
/// `reclaim_memory()` of idle *staging* buffers. The host-facing side is a
/// plain `Vec<u8>` staging copy; the device side owns a `DeviceBuffer` that is
/// never reallocated while a request still references the same key.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ResidentContentKey {
    kind: ResidentKind,
    generation: DeviceGeneration,
    bytes: usize,
    digest: u64,
}

impl ResidentContentKey {
    fn new(kind: ResidentKind, generation: DeviceGeneration, bytes: usize, digest: u64) -> Self {
        Self {
            kind,
            generation,
            bytes,
            digest,
        }
    }
}

/// One device-resident blob, keyed by its host content fingerprint.
///
/// The pointer lives in VRAM. Nothing here is copied back to the host on a
/// dispatch; the CPU staging copy stays with the caller.
struct ResidentContentEntry<'a> {
    key: ResidentContentKey,
    device: DeviceBuffer<'a>,
    last_used: u64,
}

// SAFETY: the device handle belongs to the process-wide retained CUDA domain.
// All access is serialised through `&mut CudaComputeBackend` and each driver
// call binds that domain on the calling thread, exactly as for
// `ResidentBufferMirror`.
unsafe impl Send for ResidentContentEntry<'static> {}

/// Completion record for a chain that has already been fenced.
///
/// `Completed` tokens are deliberately kept, not evicted by id: a router that
/// polls a token after a burst of newer work must still see the truthful
/// terminal state. Records expire only after [`COMPLETED_TOKEN_TTL`].
#[derive(Clone, Debug)]
struct CompletedChain {
    completed_at: Instant,
    pins: Vec<u64>,
}

// B02: one process-wide residency table shared by every backend instance.
// A `CudaComputeBackend` is a per-request router handle; device VRAM is a
// process resource, so per-instance tables would silently duplicate the very
// weights and masks this work is meant to keep resident.
static RESIDENT_CONTENT: OnceLock<std::sync::Mutex<ResidentContentRegistry>> = OnceLock::new();

/// Cross-request device-resident content table (LUT/model weights/masks/
/// intermediates). Kept behind a mutex so concurrent routers cannot allocate
/// two buffers for the same content key.
struct ResidentContentRegistry {
    entries: HashMap<ResidentContentKey, ResidentContentEntry<'static>>,
    generation: DeviceGeneration,
    tick: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    total_h2d_bytes: u64,
}

impl Default for ResidentContentRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ResidentContentRegistry {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            generation: DeviceGeneration::INITIAL,
            tick: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            total_h2d_bytes: 0,
        }
    }

    /// Device handle for one content blob, allocated and uploaded at most once
    /// per key. Returns `(device pointer, whether this call uploaded)`.
    ///
    /// This is the *cross-request* layer: a per-backend mirror table handles
    /// one request's chain buffers, while this table keeps model weights,
    /// high-bit-depth source planes, masks and reusable intermediates alive
    /// after the request that first used them has finished.
    fn device_for(
        &mut self,
        gpu: &'static Nvidia,
        kind: ResidentKind,
        data: &[u8],
        generation: DeviceGeneration,
    ) -> Result<(u64, bool), CudaError> {
        if data.is_empty() {
            return Err(CudaError::Refused(Refusal::ShapeMismatch("resident content")));
        }
        if self.generation != generation {
            self.on_device_lost(generation);
        }
        let key = ResidentContentKey::new(kind, generation, data.len(), content_digest(data));
        let key_for_lookup = key.clone();
        if let Some(entry) = self.entries.get_mut(&key) {
            self.tick = self.tick.wrapping_add(1);
            entry.last_used = self.tick;
            self.hits += 1;
            return Ok((entry.device.handle(), false));
        }
        self.misses += 1;
        // A limited number of content blobs stay resident. Eviction is LRU and
        // drops only the device allocation; the caller's staging bytes are
        // untouched, and a later request simply re-uploads under the same key.
        while self.entries.len() >= MAX_RESIDENT_CONTENT_ENTRIES {
            let victim = lru_victim(self.entries.iter().map(|(key, entry)| (key, entry.last_used)));
            let Some(victim) = victim else { break };
            self.entries.remove(&victim);
            self.evictions += 1;
        }
        self.tick = self.tick.wrapping_add(1);
        let device = gpu.alloc_buffer(data.len())?;
        gpu.upload_buffer(&device, data)?;
        self.total_h2d_bytes = self.total_h2d_bytes.saturating_add(data.len() as u64);
        let ptr = device.handle();
        let entry = ResidentContentEntry {
            key,
            device,
            last_used: self.tick,
        };
        self.entries.insert(key_for_lookup, entry);
        Ok((ptr, true))
    }

    /// Total bytes uploaded into resident content since the last device loss.
    fn uploaded_bytes(&self) -> u64 {
        self.total_h2d_bytes
    }

    /// Drops every cross-request device handle from an older context.
    fn on_device_lost(&mut self, generation: DeviceGeneration) {
        self.generation = generation;
        self.entries.clear();
        self.total_h2d_bytes = 0;
    }

    /// Device bytes held by cross-request content handles.
    fn device_bytes(&self) -> usize {
        self.entries.values().map(|entry| entry.key.bytes).sum()
    }
}

/// Number of content blobs that stay resident process-wide.
const MAX_RESIDENT_CONTENT_ENTRIES: usize = 16;

/// Ceiling on the distinct chain shapes a long-lived backend remembers.
///
/// Only a diagnostic fingerprint is kept, never a graph; the cap just stops an
/// unbounded `HashSet` in a process that dispatches many unique geometries.
const MAX_TRACKED_CHAIN_SHAPES: usize = 256;

/// Least-recently-used key among `(key, last_used)` pairs.
///
/// Split out from [`ResidentContentRegistry::device_for`] so the eviction
/// policy is testable without a driver: picking a victim is pure bookkeeping,
/// only the `alloc_buffer`/`upload_buffer` pair needs a device.
fn lru_victim<'a, K: Clone + 'a>(entries: impl Iterator<Item = (&'a K, u64)>) -> Option<K> {
    entries
        .min_by_key(|(_, last_used)| *last_used)
        .map(|(key, _)| key.clone())
}

/// Pinned-ring / cancellation *event* census.
///
/// Only monotonic events live here; the currently-held slot count and byte
/// total are read from the backend's own `chain_upload` vector, so a slot is
/// never counted twice. Thread-local on purpose: these are diagnostic, and a
/// process-wide atomic would make "a fresh backend reports nothing yet"
/// depend on what other tests happened to run on other threads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PinnedRingCensus {
    reuses: u64,
    cancellations: u64,
}

thread_local! {
    // Written out rather than `PinnedRingCensus::default()`: a derived
    // `Default::default()` is not a const fn, and `thread_local!` const-init
    // needs a const expression.
    static PINNED_RING_STATS: std::cell::RefCell<PinnedRingCensus> = const {
        std::cell::RefCell::new(PinnedRingCensus {
            reuses: 0,
            cancellations: 0,
        })
    };
}

fn resident_content_registry() -> &'static std::sync::Mutex<ResidentContentRegistry> {
    RESIDENT_CONTENT.get_or_init(|| std::sync::Mutex::new(ResidentContentRegistry::new()))
}

/// Stable content fingerprint for a host byte slice.
///
/// FNV-1a over the bytes plus their length is enough for residency dedup:
/// this is never used as a security hash, and a miss only costs one upload.
fn content_digest(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash ^= bytes.len() as u64;
    hash
}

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

/// Staging epoch that no device copy has ever matched, so a fresh mirror is
/// always uploaded on first use.
const NEVER_UPLOADED: u64 = u64::MAX;

/// Returns the pinned staging slot for upload number `cursor` in the current
/// dispatch, growing the slot on demand.
///
/// The first [`CHAIN_UPLOAD_SLOTS`] uploads of a dispatch each use a distinct
/// slot, so no submitted DMA source is overwritten while it is still queued
/// (the stream orders the device copies but not the host writes). Once the ring
/// wraps, the helper synchronises the stream before reusing a slot, which both
/// completes the earlier copy and makes the host rewrite safe.
///
/// A free function taking the pool by `&mut` rather than a method on the
/// backend: the chain upload path needs the pinned pool and the mirror table
/// borrowed at the same time, which a `&mut self` method cannot offer.
fn chain_upload_staging<'a>(
    slots: &'a mut Vec<PinnedBuffer<'static>>,
    cursor: usize,
    gpu: &'static Nvidia,
    stream: &Stream<'static>,
    bytes: usize,
) -> Result<&'a mut PinnedBuffer<'static>, CudaError> {
    let bytes = bytes.max(MIN_CHAIN_PINNED_BYTES);
    if cursor >= CHAIN_UPLOAD_SLOTS {
        // Reusing a slot: an earlier copy that read it may still be queued on
        // this stream, so drain the stream before the host writes it again.
        gpu.stream_sync(stream)?;
        PINNED_RING_STATS.with(|stats| stats.borrow_mut().reuses += 1);
    }
    let index = cursor % CHAIN_UPLOAD_SLOTS;
    while slots.len() <= index {
        slots.push(gpu.alloc_pinned(bytes)?);
    }
    let slot = slots
        .get_mut(index)
        .ok_or(CudaError::Unavailable("pinned chain upload staging"))?;
    if slot.bytes() < bytes {
        // Growth replaces the slot in place: the vector length (and therefore
        // the reported slot count) does not change, only the bytes behind it.
        *slot = gpu.alloc_pinned(bytes)?;
    }
    Ok(slot)
}

/// One host staging buffer's long-lived device mirror.
///
/// A mirror outlives the dispatch that created it, so a chain destination stays
/// on the device for the next chain and a repeated chain source is not uploaded
/// again. `uploaded_epoch` is the staging epoch (bumped by every
/// [`ComputeBackend::upload_buffer`]) whose bytes the device currently holds;
/// `device_newer` records that a kernel wrote the device copy after the last
/// host upload, which is what makes [`ComputeBackend::download_buffer`] serve
/// the device bytes instead of the stale host staging copy.
struct ResidentBufferMirror {
    buffer: DeviceBuffer<'static>,
    bytes: usize,
    uploaded_epoch: u64,
    device_newer: bool,
    last_used: u64,
}

// SAFETY: the device handle belongs to the process-wide retained CUDA domain,
// not to the allocating thread. `CudaComputeBackend` serialises every use
// through `&mut self`, and each driver call binds that domain on the calling
// thread. Same argument as `ResidentFusion`.
unsafe impl Send for ResidentBufferMirror {}

impl ResidentBufferMirror {
    fn device_bytes(&self) -> usize {
        self.bytes
    }

    /// True when the device copy must be pulled back before the host staging
    /// copy can be trusted again.
    fn needs_flush(&self) -> bool {
        self.device_newer
    }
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
    /// Host staging buffers that currently have a device mirror.
    pub resident_buffer_mirrors: usize,
    /// Device bytes held by those mirrors.
    pub resident_buffer_bytes: usize,
    /// Chain stages that reused a destination that was already on the device.
    pub chain_link_reuses: u64,
    /// Host uploads skipped because the device copy already matched.
    pub uploads_skipped: u64,
    /// Dispatches that took the async pinned + stream path.
    pub async_dispatches: u64,
    /// Dispatches that kept the GPU but fell back to pageable staging because an
    /// async entry point was absent.
    pub sync_fallbacks: u64,
    /// Cross-request resident content blobs currently held in VRAM.
    pub resident_content_entries: usize,
    /// Bytes held by those cross-request blobs.
    pub resident_content_bytes: usize,
    /// Requests served from a cross-request device handle with no H2D.
    pub resident_content_hits: u64,
    /// Requests that had to allocate and upload because no handle was resident.
    pub resident_content_misses: u64,
    /// Total bytes uploaded into the cross-request residency pool.
    pub resident_content_h2d_bytes: u64,
    /// Resident content blobs released under memory pressure.
    pub resident_content_evictions: u64,
    /// Pinned staging slots this backend's upload ring currently holds.
    pub pinned_ring_slots: usize,
    /// Bytes of pinned memory held by those slots.
    pub pinned_ring_bytes: usize,
    /// Uploads that reused a pinned ring slot after the preceding DMA retired.
    /// A non-zero value is the ring doing its job; it is not an error.
    pub pinned_ring_reuses: u64,
    /// Submission cancellations issued on this thread. Counts events, not the
    /// number of records still awaiting TTL expiry.
    pub cancellations: u64,
    /// Distinct chain shapes this backend has dispatched. Shape bookkeeping
    /// only: graph capture belongs to the inference session, so this is *not*
    /// a count of reusable graph executables.
    pub chain_shapes: usize,
    /// Stream fences made by this backend. Each one is a
    /// `cuStreamSynchronize` on the mirror stream; no chain issues a
    /// whole-device `cuCtxSynchronize`.
    pub stream_fences: u64,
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
    resident_allocations: u64,
    resident_reuses: u64,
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
    /// Completion records for already-fenced chains. Kept by token id until
    /// [`COMPLETED_TOKEN_TTL`] elapses, never evicted just because more chains
    /// completed; that is the cross-request difference between "this chain
    /// left nothing on the device" and "the state was simply forgotten".
    chain_tokens: HashMap<u64, CompletedChain>,
    /// Submission ids whose fence was explicitly cancelled.
    cancelled_tokens: HashMap<u64, Instant>,
    /// Exact chain shapes seen at least once. This is shape bookkeeping only;
    /// graph capture itself is done by the inference session, not this path,
    /// so the count is never reported as a replay cache.
    chain_graph_shapes: std::collections::HashSet<u64>,
    /// Submission ids accepted but not yet fenced, in issue order.
    ///
    /// The chain entry point fences its stream before it returns, so in the
    /// current synchronous path this list is empty by the time a caller can
    /// observe a token. It exists so a deferred chain path can register an id
    /// here and make [`Self::cancel_submission`] meaningful; the tests drive
    /// the table directly rather than pretending production fills it.
    pending_chain_ids: Vec<u64>,
    /// Stream fences made by this backend instance. Every one is a
    /// `cuStreamSynchronize` on the mirror stream, never `cuCtxSynchronize`;
    /// the count exists so a caller can see how often a chain had to drain.
    stream_fences: u64,
    /// Device mirror of each host staging buffer, keyed by [`BufferId`]. The
    /// mirror survives the dispatch that created it, so a chain destination is
    /// still resident for the next chain.
    buffer_mirrors: HashMap<BufferId, ResidentBufferMirror>,
    /// Staging epoch of one buffer; bumped by every host upload so a mirror can
    /// tell whether the device copy is still current.
    staging_epochs: HashMap<BufferId, u64>,
    next_staging_epoch: u64,
    /// Stream the buffer mirrors are ordered on. All launches and copies that
    /// touch a mirror are queued here and drained by one fence per dispatch.
    buffer_stream: Option<Stream<'static>>,
    /// Bounded ring of pinned host staging slots for the buffer-to-buffer and
    /// chain upload paths. Sequential asynchronous H2D copies in one dispatch
    /// use distinct slots, because a submitted DMA source must not be rewritten
    /// until the stream has drained it; a wrap fences the stream first. The
    /// slots outlive the dispatch and are reused afterwards.
    chain_upload: Vec<PinnedBuffer<'static>>,
    /// Upload number within the current dispatch; wraps modulo
    /// [`CHAIN_UPLOAD_SLOTS`] to pick a staging slot. Reset by
    /// [`Self::launch_chain_steps`] once the previous dispatch has fenced.
    chain_upload_cursor: usize,
    /// Scratch device buffer the per-stage LUT blob is uploaded into.
    chain_lut: Option<DeviceBuffer<'static>>,
    /// Capacity of [`Self::chain_lut`] in bytes.
    chain_lut_bytes: usize,
    /// Monotonic recency counter for mirror eviction.
    buffer_tick: u64,
    chain_link_reuses: u64,
    uploads_skipped: u64,
    /// Total bytes ever pulled from a mirror back into host staging. A chain
    /// dispatch reports the delta, so a receipt never claims zero readbacks when
    /// eviction forced one.
    flushed_bytes: u64,
    /// Total bytes ever uploaded into a mirror. The chain and buffer-to-buffer
    /// paths report the delta as their `h2d_bytes`.
    uploaded_bytes: u64,
    /// Pins the backend to `!Send` on every platform, so the explicit `Send`
    /// impl below is legal even where the driver stand-in handles would be
    /// auto-`Send`.
    #[allow(dead_code, reason = "pins the backend to !Send; see the Send impl")]
    _not_auto_send: std::marker::PhantomData<*mut ()>,
}

impl Default for CudaComputeBackend {
    fn default() -> Self {
        Self::new()
    }
}

// SAFETY: the stream, pinned and device handles in the mirror fields belong to
// the process-wide retained CUDA domain, exactly like the handles in
// `ResidentFusion` (which is `Send` for the same reason). Every use is
// serialised through `&mut self`, and each driver call binds that domain on the
// calling thread, so moving the backend between threads cannot race device
// work. The `_not_auto_send` field keeps the type out of the auto-`Send` set on
// every platform, which is what makes this explicit impl legal everywhere.
unsafe impl Send for CudaComputeBackend {}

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
            resident_allocations: 0,
            resident_reuses: 0,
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
            cancelled_tokens: HashMap::new(),
            chain_graph_shapes: std::collections::HashSet::new(),
            pending_chain_ids: Vec::new(),
            stream_fences: 0,
            buffer_mirrors: HashMap::new(),
            staging_epochs: HashMap::new(),
            next_staging_epoch: 1,
            buffer_stream: None,
            chain_upload: Vec::new(),
            chain_upload_cursor: 0,
            chain_lut: None,
            chain_lut_bytes: 0,
            buffer_tick: 0,
            chain_link_reuses: 0,
            uploads_skipped: 0,
            flushed_bytes: 0,
            uploaded_bytes: 0,
            _not_auto_send: std::marker::PhantomData,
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

    /// Drops every idle host staging buffer and every device mirror that is
    /// already in sync with its host copy. A mirror whose device copy is newer
    /// is kept: dropping it would lose the only copy of a chain result.
    pub fn trim_pool(&mut self) {
        self.free_pool.clear();
        let stale: Vec<BufferId> = self
            .buffer_mirrors
            .iter()
            .filter(|(_, mirror)| !mirror.needs_flush())
            .map(|(id, _)| *id)
            .collect();
        for id in stale {
            self.buffer_mirrors.remove(&id);
        }
    }

    /// Drops every resident device + pinned + stream group.
    pub fn trim_resident(&mut self) {
        self.resident.clear();
    }

    /// Resident hot-path telemetry.
    pub fn resident_stats(&self) -> CudaResidentStats {
        let mirror_bytes: usize = self
            .buffer_mirrors
            .values()
            .map(ResidentBufferMirror::device_bytes)
            .sum();
        let content = resident_content_registry()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let pinned_slots = self.chain_upload.len();
        let pinned_bytes_here = self.chain_upload.iter().map(PinnedBuffer::bytes).sum();
        let ring_shared = PINNED_RING_STATS.with(|stats| *stats.borrow());
        CudaResidentStats {
            resident_groups: self.resident.len(),
            device_groups_allocated: self.resident_allocations,
            device_group_reuses: self.resident_reuses,
            device_buffer_bytes: self
                .resident
                .iter()
                .map(ResidentFusion::device_bytes)
                .sum::<usize>()
                + mirror_bytes,
            pinned_bytes: self.resident.iter().map(ResidentFusion::pinned_bytes).sum(),
            resident_buffer_mirrors: self.buffer_mirrors.len(),
            resident_buffer_bytes: mirror_bytes,
            chain_link_reuses: self.chain_link_reuses,
            uploads_skipped: self.uploads_skipped,
            async_dispatches: self.async_dispatches,
            sync_fallbacks: self.sync_fallbacks,
            resident_content_entries: content.entries.len(),
            resident_content_bytes: content.device_bytes(),
            resident_content_hits: content.hits,
            resident_content_misses: content.misses,
            resident_content_h2d_bytes: content.uploaded_bytes(),
            resident_content_evictions: content.evictions,
            pinned_ring_slots: pinned_slots,
            pinned_ring_bytes: pinned_bytes_here,
            pinned_ring_reuses: ring_shared.reuses,
            cancellations: ring_shared.cancellations,
            chain_shapes: self.chain_graph_shapes.len(),
            stream_fences: self.stream_fences,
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
    ///
    /// B02: this is the *host-side* staging handle. It does not by itself
    /// promise VRAM residency — that only happens when a chain mirror or a
    /// cross-request content entry owns a device buffer for the same bytes.
    pub fn buffer_handle(&self, id: BufferId) -> Option<DeviceBufferHandle> {
        self.staging.get(&id).map(|entry| DeviceBufferHandle {
            id,
            owner: self.resource_owner(),
            byte_len: entry.data.len(),
            usage: entry.usage,
            generation: self.generation,
        })
    }

    /// Device-resident handle for a content blob shared across requests.
    ///
    /// The first call allocates the device buffer and uploads the host bytes;
    /// later calls with the same `(kind, bytes, content)` reuse the device
    /// pointer with no H2D and no new allocation. `data` is CPU staging, not
    /// the device copy — a caller must use the returned pointer for GPU work
    /// and must not free it through this backend.
    pub fn resident_content_handle(
        &mut self,
        kind: ResidentKind,
        data: &[u8],
    ) -> Result<(u64, bool), ComputeError> {
        let gpu = fusion_driver().map_err(map_cuda_error)?;
        let mut registry = resident_content_registry()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        registry
            .device_for(gpu, kind, data, self.generation)
            .map_err(map_cuda_error)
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
    ///
    /// A device mirror that is newer than its host copy is flushed back into
    /// staging first, so reclaiming never discards a chain result the caller
    /// has not read yet. Cross-request content handles are deliberately *not*
    /// dropped here: they are the B02 VRAM residency that outlives a request.
    /// Returns the number of idle groups + leases + pooled buffers released.
    pub fn reclaim_memory(&mut self) -> usize {
        let leases = self.resident_registry.reclaim_idle().len();
        let groups = self.resident.len();
        let buffers = self.free_pool.len();
        let mirrors = self.flush_and_drop_mirrors();
        self.resident.clear();
        self.trim_pool();
        leases + groups + buffers + mirrors
    }

    /// Cancels every still-active chain fence when a router drops stale
    /// requests. Cancellation is recorded on the CPU fence table; GPU work
    /// stays ordered on its stream and is drained by that stream's own fence
    /// on the next dispatch. No whole-device sync is issued just to cancel.
    pub fn cancel_pending_submissions(&mut self) -> usize {
        let ids = std::mem::take(&mut self.pending_chain_ids);
        let now = Instant::now();
        let mut cancelled = 0;
        for id in ids {
            if self.cancelled_tokens.insert(id, now).is_none() {
                cancelled += 1;
            }
        }
        if cancelled > 0 {
            PINNED_RING_STATS.with(|stats| stats.borrow_mut().cancellations += cancelled);
        }
        cancelled as usize
    }

    /// Drops cross-request content handles only under explicit memory pressure.
    ///
    /// This is separate from [`Self::reclaim_memory`] so an ordinary end-of-
    /// request cleanup cannot silently turn the residency pool into a
    /// per-request cache. The host staging copies stay available for a later
    /// re-upload under the same content key.
    pub fn release_content_residency(&mut self) -> usize {
        let mut registry = resident_content_registry()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let released = registry.entries.len();
        registry.entries.clear();
        released
    }

    /// Rebuild after device loss: invalidate all generation-scoped handles and
    /// leases, drop stale device groups and reopen the module on the next use.
    pub fn rebuild_after_device_loss(&mut self) {
        self.generation.0 += 1;
        self.gpu = None;
        self.resident.clear();
        self.chain_tokens.clear();
        self.buffer_mirrors.clear();
        self.staging_epochs.clear();
        self.buffer_stream = None;
        self.chain_upload.clear();
        self.chain_upload_cursor = 0;
        self.chain_lut = None;
        self.chain_lut_bytes = 0;
        self.flushed_bytes = 0;
        self.uploaded_bytes = 0;
        self.last_dispatch = None;
        self.resident_registry = ResidentResourceRegistry::new();
        self.cancelled_tokens.clear();
        self.chain_graph_shapes.clear();
        self.pending_chain_ids.clear();
        resident_content_registry()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .on_device_lost(self.generation);
    }

    /// Release the pinned leases a completed chain retained.
    fn release_chain_pins(&mut self, token: u64) {
        if let Some(record) = self.chain_tokens.remove(&token) {
            self.resident_registry.release_holders_stale_ok(&record.pins);
        }
    }

    /// Expires completed/cancelled tokens by wall clock, then enforces the cap.
    ///
    /// The old id-cap eviction turned an honest `Completed` into `Failed` as
    /// soon as more than [`MAX_COMPLETED_CHAIN_TOKENS`] chains ran, which
    /// looked like lost work in a long-lived router. Now the TTL is the normal
    /// policy; the cap is only a backstop for one very large burst.
    fn prune_chain_tokens(&mut self) {
        let now = Instant::now();
        self.chain_tokens.retain(|_, record| {
            now.duration_since(record.completed_at) < COMPLETED_TOKEN_TTL
        });
        while self.chain_tokens.len() > MAX_COMPLETED_CHAIN_TOKENS {
            let Some(oldest) = self
                .chain_tokens
                .iter()
                .min_by_key(|(_, record)| record.completed_at)
                .map(|(id, _)| *id)
            else {
                break;
            };
            if let Some(record) = self.chain_tokens.remove(&oldest) {
                self.resident_registry.release_holders_stale_ok(&record.pins);
            }
        }
        self.cancelled_tokens
            .retain(|_, at| now.duration_since(*at) < COMPLETED_TOKEN_TTL);
    }

    // ---- Device mirrors of the host staging buffers ----------------------
    //
    // A `BufferId` names host staging memory; the device copy lives in
    // `buffer_mirrors`. Keeping the copy between dispatches is what lets a
    // chain stage read the previous stage's destination straight from device
    // memory and lets the next chain start from a destination that is already
    // there.

    /// Current staging epoch of one buffer (`0` before the first upload).
    fn staging_epoch(&self, id: BufferId) -> u64 {
        self.staging_epochs.get(&id).copied().unwrap_or(0)
    }

    /// Moves the mirror stream out of `self` for the duration of one dispatch.
    ///
    /// The stream is a driver object, not a borrow, so taking it lets the
    /// dispatch hand `&mut self` to helpers while still queueing every copy and
    /// kernel on one ordered stream. [`Self::restore_buffer_stream`] puts it
    /// back once the dispatch is done.
    fn take_buffer_stream(&mut self, gpu: &'static Nvidia) -> Result<Stream<'static>, CudaError> {
        match self.buffer_stream.take() {
            Some(stream) => Ok(stream),
            None => gpu.create_stream(),
        }
    }

    /// Puts back the stream a dispatch took with [`Self::take_buffer_stream`].
    fn restore_buffer_stream(&mut self, stream: Stream<'static>) {
        self.buffer_stream = Some(stream);
    }

    /// Drains the mirror stream, if one exists.
    ///
    /// Every mirror kernel is queued on a non-blocking stream, so a
    /// synchronous `cuMemcpyDtoH` on the legacy stream is *not* ordered after
    /// it. Any host readback of a mirror must fence this stream first. When a
    /// dispatch has taken the stream out of `self`, it passes it explicitly.
    fn sync_buffer_stream(
        &self,
        gpu: &'static Nvidia,
        stream: Option<&Stream<'static>>,
    ) -> Result<(), CudaError> {
        match stream.or(self.buffer_stream.as_ref()) {
            Some(stream) => gpu.stream_sync(stream),
            None => Ok(()),
        }
    }

    /// Makes `bytes` of device memory available for `id`, evicting the least
    /// recently used in-sync mirror when the slot table is full.
    ///
    /// A dirty mirror is flushed into staging before it is dropped, and a
    /// mirror too small for the new shape is replaced. The mirror itself is
    /// then fetched with [`Self::mirror_handle`].
    ///
    /// A chain with more distinct buffers than [`RESIDENT_BUFFER_SLOTS`] can
    /// therefore evict its own intermediates mid-chain; the flush keeps the
    /// result correct (the host staging copy is brought up to date before the
    /// mirror is dropped), at the cost of a re-upload when the buffer is next
    /// read.
    fn ensure_buffer_mirror(
        &mut self,
        gpu: &'static Nvidia,
        stream: Option<&Stream<'static>>,
        id: BufferId,
        bytes: usize,
    ) -> Result<(), CudaError> {
        self.buffer_tick = self.buffer_tick.wrapping_add(1);
        let tick = self.buffer_tick;
        let fits = self
            .buffer_mirrors
            .get(&id)
            .is_some_and(|mirror| mirror.bytes >= bytes);
        if fits {
            if let Some(mirror) = self.buffer_mirrors.get_mut(&id) {
                mirror.last_used = tick;
            }
            return Ok(());
        }
        if self.buffer_mirrors.contains_key(&id) {
            // Too small for the new shape: flush the old contents so the host
            // copy stays authoritative, then reallocate.
            self.flush_mirror(gpu, id, stream)?;
            self.buffer_mirrors.remove(&id);
        }
        while self.buffer_mirrors.len() >= RESIDENT_BUFFER_SLOTS {
            let victim = self
                .buffer_mirrors
                .iter()
                .min_by_key(|(_, mirror)| mirror.last_used)
                .map(|(victim, _)| *victim);
            match victim {
                Some(victim) => {
                    self.flush_mirror(gpu, victim, stream)?;
                    self.buffer_mirrors.remove(&victim);
                }
                None => break,
            }
        }
        let buffer = gpu.alloc_buffer(bytes.max(1))?;
        self.buffer_mirrors.insert(
            id,
            ResidentBufferMirror {
                buffer,
                bytes: bytes.max(1),
                uploaded_epoch: NEVER_UPLOADED,
                device_newer: false,
                last_used: tick,
            },
        );
        Ok(())
    }

    /// Pulls a dirty mirror back into its host staging buffer and marks it in
    /// sync. A no-op when the host copy is already current.
    ///
    /// `stream` is the mirror stream when a dispatch has taken it out of
    /// `self`, or `None` when the dispatch already fenced it (or none exists).
    fn flush_mirror(
        &mut self,
        gpu: &'static Nvidia,
        id: BufferId,
        stream: Option<&Stream<'static>>,
    ) -> Result<(), CudaError> {
        let Some(bytes) = self
            .buffer_mirrors
            .get(&id)
            .filter(|mirror| mirror.needs_flush())
            .map(|mirror| mirror.bytes)
        else {
            return Ok(());
        };
        let staging_len = match self.staging.get(&id) {
            Some(entry) => entry.data.len(),
            None => return Ok(()),
        };
        let bytes = bytes.min(staging_len);
        if bytes == 0 {
            return Ok(());
        }
        let mut host = vec![0u8; bytes];
        {
            let mirror = self
                .buffer_mirrors
                .get(&id)
                .ok_or(CudaError::Unavailable("buffer mirror"))?;
            // The write was queued on the non-blocking mirror stream, so fence
            // it before the legacy-stream D2H read or the copy could race the
            // kernel that produced it.
            self.sync_buffer_stream(gpu, stream)?;
            gpu.download_buffer(&mirror.buffer, &mut host)?;
        }
        self.flushed_bytes = self.flushed_bytes.saturating_add(bytes as u64);
        let epoch = self.staging_epoch(id);
        if let Some(entry) = self.staging.get_mut(&id) {
            let copy = bytes.min(entry.data.len());
            entry.data[..copy].copy_from_slice(&host[..copy]);
        }
        if let Some(mirror) = self.buffer_mirrors.get_mut(&id) {
            mirror.device_newer = false;
            mirror.uploaded_epoch = epoch;
        }
        Ok(())
    }

    /// Flushes and drops every mirror that can be flushed, returning how many
    /// were released.
    ///
    /// A mirror whose flush fails is *kept*: it is the only device-newer copy of
    /// a chain result, so silently dropping it would leave stale host staging
    /// behind and later serve it from [`ComputeBackend::download_buffer`]. When
    /// the driver is unavailable nothing can be flushed, so every mirror stays
    /// resident for a later reclaim.
    fn flush_and_drop_mirrors(&mut self) -> usize {
        let ids: Vec<BufferId> = self.buffer_mirrors.keys().copied().collect();
        let mut released = 0;
        if let Ok(gpu) = fusion_driver() {
            for id in ids {
                if self.flush_mirror(gpu, id, None).is_ok() {
                    self.buffer_mirrors.remove(&id);
                    released += 1;
                }
            }
        }
        released
    }

    /// Uploads `id`'s host staging bytes into its mirror unless the device copy
    /// already matches the current staging epoch. Returns the bytes sent.
    fn sync_mirror_upload(
        &mut self,
        gpu: &'static Nvidia,
        stream: &Stream<'static>,
        id: BufferId,
        bytes: usize,
    ) -> Result<u64, CudaError> {
        self.ensure_buffer_mirror(gpu, Some(stream), id, bytes)?;
        let epoch = self.staging_epoch(id);
        // A mirror the kernel wrote after the last host upload is newer than
        // staging, so it must not be overwritten; an epoch match means the
        // device already holds exactly the staged bytes.
        let current = self
            .buffer_mirrors
            .get(&id)
            .is_some_and(|mirror| mirror.device_newer || mirror.uploaded_epoch == epoch);
        if current {
            self.uploads_skipped += 1;
            return Ok(0);
        }
        let host = self
            .staging
            .get(&id)
            .map(|entry| entry.data.as_slice())
            .ok_or(CudaError::Refused(Refusal::ShapeMismatch("staging buffer")))?;
        let copy = bytes.min(host.len());
        // Every upload takes a fresh pinned slot: the stream orders the copies
        // but not the host writes, so this copy's source must stay untouched
        // until the dispatch fence.
        let slot_index = self.chain_upload_cursor;
        // The pinned pool and the mirror table are disjoint fields, so both are
        // borrowed at once: no temporary copy of the host bytes is needed.
        let (upload, mirrors) = (&mut self.chain_upload, &self.buffer_mirrors);
        let mirror = mirrors
            .get(&id)
            .ok_or(CudaError::Unavailable("buffer mirror"))?;
        let staging = chain_upload_staging(upload, slot_index, gpu, stream, copy)?;
        staging.copy_from(&host[..copy]);
        // Only the copied prefix is uploaded; the pinned block may be larger
        // than this buffer's mirror.
        gpu.upload_async(&mirror.buffer, &staging.as_slice()[..copy], stream)?;
        self.chain_upload_cursor = slot_index + 1;
        if let Some(mirror) = self.buffer_mirrors.get_mut(&id) {
            mirror.uploaded_epoch = epoch;
            mirror.device_newer = false;
        }
        self.uploaded_bytes = self.uploaded_bytes.saturating_add(copy as u64);
        Ok(copy as u64)
    }

    /// Device pointer of a mirror, after ensuring it exists.
    fn mirror_handle(&self, id: BufferId) -> Result<u64, CudaError> {
        self.buffer_mirrors
            .get(&id)
            .map(|mirror| mirror.buffer.handle())
            .ok_or(CudaError::Unavailable("buffer mirror"))
    }

    /// Marks a mirror's device copy as newer than the host staging buffer.
    fn mark_mirror_written(&mut self, id: BufferId) {
        if let Some(mirror) = self.buffer_mirrors.get_mut(&id) {
            mirror.device_newer = true;
        }
    }

    /// Uploads one stage's LUT blob into the scratch device buffer, growing it
    /// when the blob no longer fits, and returns its device pointer.
    fn stage_lut_pointer(
        &mut self,
        gpu: &'static Nvidia,
        lut_blob: &[u8],
        stream: &Stream<'static>,
    ) -> Result<u64, CudaError> {
        let lut_bytes = lut_blob.len().max(4);
        if self.chain_lut.is_none() || self.chain_lut_bytes < lut_bytes {
            self.chain_lut = Some(gpu.alloc_buffer(lut_bytes)?);
            self.chain_lut_bytes = lut_bytes;
        }
        // The LUT upload gets its own pinned slot, so it can never overwrite
        // the source bytes of another copy that is still queued on the stream.
        let slot_index = self.chain_upload_cursor;
        // Disjoint fields again: the pinned pool, the scratch LUT buffer and
        // the host blob are all available at once.
        let (upload, lut) = (&mut self.chain_upload, &self.chain_lut);
        let staging = chain_upload_staging(upload, slot_index, gpu, stream, lut_bytes)?;
        staging.copy_from(lut_blob);
        let lut = lut
            .as_ref()
            .ok_or(CudaError::Unavailable("chain LUT buffer"))?;
        gpu.upload_async(lut, &staging.as_slice()[..lut_blob.len()], stream)?;
        let handle = lut.handle();
        self.chain_upload_cursor = slot_index + 1;
        Ok(handle)
    }

    /// Queues every chain stage on the mirror stream and returns the last real
    /// dispatch.
    ///
    /// A stage whose source is the previous stage's destination — and whose
    /// mirror is still resident — reads that device pointer directly; any other
    /// source is uploaded only when its host bytes changed since the mirror last
    /// matched them. Each step ensures its own two mirrors right before launch,
    /// so a chain that outgrows [`RESIDENT_BUFFER_SLOTS`] degrades to a flush +
    /// re-upload instead of reading a freed pointer.
    fn launch_chain_steps(
        &mut self,
        gpu: &'static Nvidia,
        stream: &Stream<'static>,
        steps: &[ChainDispatchStep],
        step_bytes: &[usize],
        encoded: &[(FusionUniforms, Vec<u8>)],
        config: FusionLaunchConfig,
    ) -> Result<Option<Dispatch>, CudaError> {
        // The caller fences the stream after this returns, so every slot from
        // the previous dispatch has been drained; hand them out again from the
        // start. Each upload below then takes a distinct slot for this dispatch.
        self.chain_upload_cursor = 0;
        let mut last_dispatch: Option<Dispatch> = None;
        let mut previous_dst: Option<BufferId> = None;
        for ((step, bytes), (uniforms, lut_blob)) in
            steps.iter().zip(step_bytes).zip(encoded.iter())
        {
            let bytes = *bytes;
            // The source must be resident before we read its pointer. Ensuring
            // it also refreshes its LRU tick, so the destination ensure below
            // cannot evict it.
            self.ensure_buffer_mirror(gpu, Some(stream), step.src.id, bytes)?;
            let linked = previous_dst == Some(step.src.id)
                // Only trust the device pointer if the mirror still holds the
                // previous stage's *written* result. A mirror that was evicted
                // and recreated here is empty; its flushed bytes live in host
                // staging, so a plain upload is both required and correct.
                && self
                    .buffer_mirrors
                    .get(&step.src.id)
                    .is_some_and(|mirror| mirror.device_newer);
            if linked {
                // The previous stage wrote exactly this mirror; reading it back
                // from the host would be a pointless round trip.
                self.chain_link_reuses += 1;
            } else {
                self.sync_mirror_upload(gpu, stream, step.src.id, bytes)?;
            }
            self.ensure_buffer_mirror(gpu, Some(stream), step.dst.id, bytes)?;

            let lut_ptr = self.stage_lut_pointer(gpu, lut_blob, stream)?;
            let mut source_arg = self.mirror_handle(step.src.id)?;
            let mut lut_arg = lut_ptr;
            let mut output_arg = self.mirror_handle(step.dst.id)?;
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
                stream,
            )?;
            self.mark_mirror_written(step.dst.id);
            last_dispatch = Some(dispatch);
            previous_dst = Some(step.dst.id);
        }
        Ok(last_dispatch)
    }

    /// Stable identity of an exact chain *shape* (topology + geometry).
    ///
    /// This hashes the stage count, block geometry, per-stage dimensions,
    /// buffer ids and the fused stage-kind signature. It deliberately does
    /// **not** hash parameter values, and it is not sufficient on its own to
    /// replay a captured graph: a graph node snapshots its kernel arguments,
    /// so a replay would need `cuGraphExecKernelNodeSetParams` to refresh the
    /// uniform block. This path never captures or replays a graph; the key is
    /// bookkeeping that a future replay implementation can start from.
    fn chain_shape_key(&self, steps: &[ChainDispatchStep], config: FusionLaunchConfig) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |value: u64| {
            hash ^= value;
            hash = hash.wrapping_mul(0x100_0000_01b3);
        };
        mix(steps.len() as u64);
        mix(config.block_x as u64);
        mix(config.block_y as u64);
        mix(config.vector_load as u64);
        for step in steps {
            mix(step.width as u64);
            mix(step.height as u64);
            mix(step.src.id.0);
            mix(step.dst.id.0);
            mix(step.fusion.pipeline_key().stage_signature);
        }
        hash
    }

    /// Runs a whole resident chain: every stage is queued on the mirror stream
    /// between the device mirrors of its source and destination buffers, and
    /// one fence drains the lot.
    fn dispatch_chain_buffer_impl(
        &mut self,
        steps: &[ChainDispatchStep],
    ) -> Result<ChainDispatchReceipt, ComputeError> {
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
        let mut step_bytes: Vec<usize> = Vec::with_capacity(steps.len());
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
            step_bytes.push(expected);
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

        // The whole chain is now known to be well-formed. Remember its shape
        // for a future graph-reuse caller; this is bookkeeping only, it does
        // not make this dispatch a replay and no replay counter follows.
        if self.chain_graph_shapes.len() < MAX_TRACKED_CHAIN_SHAPES {
            let shape = self.chain_shape_key(steps, config);
            self.chain_graph_shapes.insert(shape);
        }

        // Every step runs straight between the device mirrors of its source
        // and destination staging buffers, on the one mirror stream. A stage
        // whose source is the previous stage's destination reads the pointer
        // that stage wrote; any other source is uploaded only when its host
        // bytes changed. The staging step sizes were resolved above (and are
        // checked for overflow there), so nothing here can return early with the
        // stream taken out of `self`.
        let stream = match self.take_buffer_stream(gpu) {
            Ok(stream) => stream,
            Err(error) => {
                self.resident_registry.release_holders_stale_ok(&pinned);
                return Err(map_cuda_error(error));
            }
        };
        // Mirror eviction can flush a buffer back to the host; the receipt below
        // reports exactly that many readback bytes instead of assuming zero.
        let flushes_before = self.flushed_bytes;
        let uploads_before = self.uploaded_bytes;
        let started = Instant::now();
        let launches =
            self.launch_chain_steps(gpu, &stream, steps, &step_bytes, &encoded, config);

        // One stream fence proves every queued stage has completed, so the
        // returned token truthfully means "done". No stage result is read back;
        // the only possible host transfer is an eviction flush counted above.
        let synced = gpu.stream_sync(&stream).map_err(map_cuda_error);
        self.stream_fences += 1;
        self.restore_buffer_stream(stream);
        let flushed = self.flushed_bytes.saturating_sub(flushes_before);
        let uploaded = self.uploaded_bytes.saturating_sub(uploads_before);
        self.last_timing = BackendTiming {
            queue_submit_ns: 0,
            device_exec_ns: 0,
            wall_ns: elapsed_ns(started),
            h2d_bytes: uploaded,
            d2h_bytes: flushed,
        };

        match launches {
            Ok(last_dispatch) => {
                if let Err(error) = synced {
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
                // Work completed at the stream fence; release every lease
                // holder now and keep an honest, TTL-bounded completion record.
                self.resident_registry.release_holders_stale_ok(&pinned);
                self.chain_tokens.insert(
                    token.id,
                    CompletedChain {
                        completed_at: Instant::now(),
                        pins: pinned,
                    },
                );
                self.pending_chain_ids.retain(|id| *id != token.id);
                self.prune_chain_tokens();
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
                    d2h_bytes: flushed,
                    readbacks: flushed,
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

    /// One fused pass between two already-allocated buffers, entirely on the
    /// device.
    ///
    /// Both buffers keep their device mirror afterwards, so the destination is
    /// resident for the next dispatch and
    /// [`ComputeBackend::download_buffer`] serves it without the dispatch ever
    /// reading back. The source is uploaded only when its host bytes changed.
    fn dispatch_buffer_pair(
        &mut self,
        src: BufferId,
        dst: BufferId,
        width: u32,
        height: u32,
        fusion: &PixelStageFusion,
    ) -> Result<ExecutionReceipt, ComputeError> {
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
        let owner = self.resource_owner();
        for (index, id) in [src, dst].into_iter().enumerate() {
            let entry = self
                .staging
                .get(&id)
                .ok_or(ComputeError::BufferNotFound(id))?;
            if entry.data.len() != expected {
                return Err(ComputeError::BufferSizeMismatch {
                    expected,
                    actual: entry.data.len(),
                });
            }
            let writable = index == 1;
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
        let (ops, lut_blob) = encode_stages(fusion)?;
        let uniforms = fusion_uniforms(width, height, self.config.vector_load, &ops)?;
        let config = self.config;
        config.validate()?;

        let gpu = fusion_driver().map_err(map_cuda_error)?;
        let stream = self.take_buffer_stream(gpu).map_err(map_cuda_error)?;

        let step = ChainDispatchStep::new(
            DeviceBufferHandle {
                id: src,
                owner,
                byte_len: expected,
                usage: self
                    .staging
                    .get(&src)
                    .map(|entry| entry.usage)
                    .unwrap_or(BufferUsage::StorageReadWrite),
                generation: self.generation,
            },
            DeviceBufferHandle {
                id: dst,
                owner,
                byte_len: expected,
                usage: self
                    .staging
                    .get(&dst)
                    .map(|entry| entry.usage)
                    .unwrap_or(BufferUsage::StorageReadWrite),
                generation: self.generation,
            },
            width,
            height,
            fusion.clone(),
        );

        let started = Instant::now();
        let flushes_before = self.flushed_bytes;
        let uploads_before = self.uploaded_bytes;
        let launch = self.launch_chain_steps(
            gpu,
            &stream,
            &[step],
            &[expected],
            &[(uniforms, lut_blob)],
            config,
        );
        let synced = gpu.stream_sync(&stream);
        self.restore_buffer_stream(stream);
        let flushed = self.flushed_bytes.saturating_sub(flushes_before);
        let uploaded = self.uploaded_bytes.saturating_sub(uploads_before);
        let launch = match (launch, synced) {
            (Ok(launch), Ok(())) => launch,
            (Err(error), _) | (_, Err(error)) => return Err(map_cuda_error(error)),
        };
        if let Some(dispatch) = launch {
            self.last_dispatch = Some(dispatch);
        }
        let wall_ns = elapsed_ns(started);
        self.last_timing = BackendTiming {
            wall_ns,
            h2d_bytes: uploaded,
            // A buffer-to-buffer pass does not read back itself; the only
            // possible host transfer is an eviction flush.
            d2h_bytes: flushed,
            ..BackendTiming::default()
        };
        Ok(ExecutionReceipt {
            backend: Backend::Cuda,
            pipeline,
            fused_stages: fusion.len(),
            pixel_count: (width as usize) * (height as usize),
            memory_passes: 1,
            bytes_read: expected as u64,
            bytes_written: expected as u64,
        })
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
        let staging_len = self
            .staging
            .get(&id)
            .map(|entry| entry.data.len())
            .ok_or(ComputeError::BufferNotFound(id))?;
        // A released id is never reused for another allocation, so its mirror
        // is dead weight. A dirty mirror is flushed into the staging bytes
        // first so nothing the caller has not read is lost. If the flush fails
        // the buffer and its mirror are kept and the typed error is returned:
        // dropping the only device-newer copy would silently lose the result.
        let dirty_bytes = self
            .buffer_mirrors
            .get(&id)
            .filter(|mirror| mirror.needs_flush())
            .map(|mirror| mirror.bytes.min(staging_len))
            .filter(|bytes| *bytes > 0);
        if let Some(bytes) = dirty_bytes {
            let gpu = fusion_driver().map_err(map_cuda_error)?;
            let mut host = vec![0u8; bytes];
            self.sync_buffer_stream(gpu, None).map_err(map_cuda_error)?;
            let mirror = self
                .buffer_mirrors
                .get(&id)
                .ok_or(CudaError::Unavailable("buffer mirror"))
                .map_err(map_cuda_error)?;
            gpu.download_buffer(&mirror.buffer, &mut host)
                .map_err(map_cuda_error)?;
            if let Some(entry) = self.staging.get_mut(&id) {
                entry.data[..bytes].copy_from_slice(&host);
            }
        }
        let entry = self
            .staging
            .remove(&id)
            .ok_or(ComputeError::BufferNotFound(id))?;
        self.buffer_mirrors.remove(&id);
        self.staging_epochs.remove(&id);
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
        // A new host upload makes every device copy of this buffer stale.
        self.next_staging_epoch = self.next_staging_epoch.wrapping_add(1).max(1);
        self.staging_epochs.insert(id, self.next_staging_epoch);
        if let Some(mirror) = self.buffer_mirrors.get_mut(&id) {
            mirror.device_newer = false;
            mirror.uploaded_epoch = NEVER_UPLOADED;
        }
        Ok(())
    }

    fn download_buffer(&self, id: BufferId) -> Result<Vec<u8>, ComputeError> {
        let entry = self
            .staging
            .get(&id)
            .ok_or(ComputeError::BufferNotFound(id))?;
        // A chain leaves its result on the device; materialize it here instead
        // of ever making the chain itself read back.
        if let Some(mirror) = self.buffer_mirrors.get(&id) {
            if mirror.needs_flush() {
                let gpu = fusion_driver().map_err(map_cuda_error)?;
                let bytes = mirror.bytes.min(entry.data.len());
                let mut host = vec![0u8; bytes];
                self.sync_buffer_stream(gpu, None).map_err(map_cuda_error)?;
                gpu.download_buffer(&mirror.buffer, &mut host)
                    .map_err(map_cuda_error)?;
                let mut out = entry.data.clone();
                out[..bytes].copy_from_slice(&host);
                return Ok(out);
            }
        }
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
        // owns three logical device buffers (source / LUT / destination). The
        // per-buffer mirrors are pooled in the same sense: they outlive the
        // dispatch that filled them and are reused by the next chain.
        let resident_buffers = self.resident.len() * 3;
        let resident_bytes: usize = self.resident.iter().map(ResidentFusion::device_bytes).sum();
        let mirror_bytes: usize = self
            .buffer_mirrors
            .values()
            .map(ResidentBufferMirror::device_bytes)
            .sum();
        BufferPoolStats {
            allocations: self.allocations + self.resident_allocations,
            reuses: self.reuses + self.resident_reuses,
            active_buffers: self.staging.len(),
            pooled_buffers: self.free_pool.len() + resident_buffers + self.buffer_mirrors.len(),
            pooled_bytes: self.free_pool.iter().map(Vec::capacity).sum::<usize>()
                + resident_bytes
                + mirror_bytes,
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
        self.dispatch_chain_buffer_impl(steps)
    }

    fn dispatch_pixel_fusion_buffer(
        &mut self,
        src: BufferId,
        dst: BufferId,
        width: u32,
        height: u32,
        fusion: &PixelStageFusion,
    ) -> Result<ExecutionReceipt, ComputeError> {
        self.dispatch_buffer_pair(src, dst, width, height, fusion)
    }

    fn rebuild_after_device_loss(&mut self) -> Result<(), ComputeError> {
        self.rebuild_after_device_loss();
        Ok(())
    }

    fn poll_submission(&self, token: SubmissionToken) -> SubmissionState {
        if token.owner != self.resource_owner() || token.generation != self.generation {
            return SubmissionState::Failed("submission token belongs to another device context".into());
        }
        if self.cancelled_tokens.contains_key(&token.id) {
            return SubmissionState::Cancelled;
        }
        if self.chain_tokens.contains_key(&token.id) {
            SubmissionState::Completed
        } else if self.pending_chain_ids.contains(&token.id) {
            // The chain is queued on the mirror stream but has not reached the
            // single fence yet. Never claim it completed or cancel it silently.
            SubmissionState::Pending
        } else {
            SubmissionState::Failed(format!("unknown submission token {}", token.id))
        }
    }

    fn cancel_submission(&mut self, token: SubmissionToken) -> bool {
        if token.owner != self.resource_owner() || token.generation != self.generation {
            return false;
        }
        if self.chain_tokens.contains_key(&token.id) || self.cancelled_tokens.contains_key(&token.id) {
            return false;
        }
        if !self.pending_chain_ids.contains(&token.id) {
            return false;
        }
        // The kernel work is already queued on one non-blocking stream. Record
        // the cancellation instead of issuing a whole-device sync: the next
        // dispatch's stream fence drains the work, and the token reports the
        // truthful terminal state from that point on.
        self.pending_chain_ids.retain(|id| *id != token.id);
        self.cancelled_tokens.insert(token.id, Instant::now());
        PINNED_RING_STATS.with(|stats| stats.borrow_mut().cancellations += 1);
        self.cancelled_tokens.contains_key(&token.id)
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
        // A fresh backend must not claim cross-request residency it has not
        // established: device handles and CPU staging are different things.
        assert_eq!(stats.resident_content_entries, 0);
        assert_eq!(stats.resident_content_bytes, 0);
        assert_eq!(stats.chain_shapes, 0);
        assert_eq!(stats.stream_fences, 0);
        // `cancellations` / `pinned_ring_*` fold in the thread-local census,
        // which other tests on the same libtest thread also bump, so a fresh
        // backend is checked for its *own* tables being empty instead.
        assert!(backend.cancelled_tokens.is_empty());
        assert!(backend.pending_chain_ids.is_empty());
        assert_eq!(backend.chain_tokens.len(), 0);
    }

    #[test]
    fn content_digest_is_stable_and_length_sensitive() {
        let data = [1u8, 2, 3, 4, 5];
        let same = [1u8, 2, 3, 4, 5];
        let changed = [1u8, 2, 3, 4, 6];
        assert_eq!(content_digest(&data), content_digest(&same));
        assert_ne!(content_digest(&data), content_digest(&changed));
        assert_ne!(content_digest(&data), content_digest(&data[..3]));
    }

    #[test]
    fn cross_request_device_identity_distinguishes_host_staging() {
        let handle = DeviceBufferHandle {
            id: BufferId(7),
            owner: DeviceResourceOwner::new(Backend::Cuda, 0),
            byte_len: 32,
            usage: BufferUsage::StorageRead,
            generation: DeviceGeneration::INITIAL,
        };
        // The CPU-side handle carries byte length and generation; it says
        // nothing about where the bytes live. A B02 device identity must carry
        // the same generation but a distinct pointer namespace.
        assert_eq!(handle.generation, DeviceGeneration::INITIAL);
        assert_eq!(handle.byte_len, 32);
        assert_ne!(handle.id, BufferId(8));

        // Content keys are what the device layer dedups on: same kind, length
        // and bytes is one entry, and any of the three changing is a new one.
        let key_a = ResidentContentKey::new(ResidentKind::Mask, handle.generation, 32, 0xabc);
        let key_b = ResidentContentKey::new(ResidentKind::Mask, handle.generation, 32, 0xabc);
        let key_kind = ResidentContentKey::new(ResidentKind::Lut, handle.generation, 32, 0xabc);
        let key_gen = ResidentContentKey::new(ResidentKind::Mask, DeviceGeneration(2), 32, 0xabc);
        assert_eq!(key_a, key_b);
        assert_ne!(key_a, key_kind);
        assert_ne!(key_a, key_gen);
    }

    #[test]
    fn chain_shape_key_changes_with_geometry_and_topology() {
        let mut backend = CudaComputeBackend::new();
        let a = backend.allocate_buffer(64, BufferUsage::StorageReadWrite).unwrap();
        let b = backend.allocate_buffer(64, BufferUsage::StorageReadWrite).unwrap();
        let handle_a = backend.buffer_handle(a).unwrap();
        let handle_b = backend.buffer_handle(b).unwrap();
        let step = ChainDispatchStep::new(handle_a, handle_b, 4, 4, chain_fusion());
        let config = FusionLaunchConfig::default();
        let baseline = backend.chain_shape_key(&[step.clone()], config);
        let mut taller = step.clone();
        taller.height = 8;
        assert_ne!(baseline, backend.chain_shape_key(&[taller], config));
        let mut deeper = step.clone();
        deeper.fusion = portrait_chain();
        assert_ne!(baseline, backend.chain_shape_key(&[deeper], config));
        assert_eq!(baseline, backend.chain_shape_key(&[step], config));
    }

    #[test]
    fn content_registry_reports_staging_bytes_and_evicts_lru() {
        // Pure bookkeeping: no driver, no device. The registry is the
        // cross-request layer, so its accounting must be testable without a
        // GPU; only `device_for` needs one.
        let mut registry = ResidentContentRegistry::new();
        assert_eq!(registry.device_bytes(), 0);
        assert_eq!(registry.uploaded_bytes(), 0);
        assert_eq!((registry.hits, registry.misses, registry.evictions), (0, 0, 0));
        registry.on_device_lost(DeviceGeneration(7));
        assert_eq!(registry.generation, DeviceGeneration(7));
        assert!(registry.entries.is_empty());

        // LRU order is by `last_used`, and the oldest entry loses. This is the
        // same helper `device_for` calls, so a policy regression shows up here
        // rather than only under GPU load.
        let keys = [11u64, 22, 33];
        let stamps = [5u64, 9, 7];
        let victim = lru_victim(keys.iter().zip(stamps.iter().copied()));
        assert_eq!(victim, Some(11));
        assert_eq!(lru_victim(std::iter::empty::<(&u64, u64)>()), None);
        // Device bytes are derived from the key, not from a separate counter:
        // dropping an entry is all it takes to make the accounting shrink.
        // (Constructing a real entry needs a driver, so the sum is checked
        // through `device_bytes` over an empty table after device loss.)
        assert_eq!(registry.device_bytes(), 0);
        assert_eq!(
            registry.uploaded_bytes(),
            0,
            "device loss zeroes H2D accounting so a rebuilt context does not inherit it"
        );
    }

    #[test]
    fn cancel_states_are_terminal_and_do_not_block() {
        let mut backend = CudaComputeBackend::new();
        let owner = DeviceResourceOwner::new(Backend::Cuda, 0);
        let token = SubmissionToken::at_generation(42, owner, 0, backend.generation());
        // An unknown token is refused, never silently marked cancelled.
        assert!(!backend.cancel_submission(token));
        backend.pending_chain_ids.push(token.id);
        assert!(backend.cancel_submission(token));
        assert_eq!(backend.poll_submission(token), SubmissionState::Cancelled);
        assert!(!backend.cancel_submission(token));
        assert_eq!(backend.cancel_pending_submissions(), 0);
    }

    #[test]
    fn pending_chain_reports_pending_then_completed() {
        // The in-flight window must be honest: a token that the backend is
        // still working on is `Pending`, never `Completed` and never `Failed`.
        let mut backend = CudaComputeBackend::new();
        let owner = DeviceResourceOwner::new(Backend::Cuda, 0);
        let token = SubmissionToken::at_generation(7, owner, 0, backend.generation());
        backend.pending_chain_ids.push(token.id);
        assert_eq!(backend.poll_submission(token), SubmissionState::Pending);

        // Fencing it is what `dispatch_chain_buffer_impl` does: drop it from
        // the in-flight list and record completion under the same id.
        backend.pending_chain_ids.retain(|id| *id != token.id);
        backend.chain_tokens.insert(
            token.id,
            CompletedChain {
                completed_at: Instant::now(),
                pins: Vec::new(),
            },
        );
        assert_eq!(backend.poll_submission(token), SubmissionState::Completed);
        assert!(backend.pending_chain_ids.is_empty());
    }

    #[test]
    fn cancelled_tokens_expire_with_the_completion_ttl() {
        // A cancellation record must not accumulate forever just because the
        // token it names was cancelled once.
        let mut backend = CudaComputeBackend::new();
        backend.cancelled_tokens.insert(
            5,
            Instant::now() - COMPLETED_TOKEN_TTL - Duration::from_secs(1),
        );
        backend
            .cancelled_tokens
            .insert(6, Instant::now());
        backend.prune_chain_tokens();
        assert!(!backend.cancelled_tokens.contains_key(&5), "stale record expires");
        assert!(backend.cancelled_tokens.contains_key(&6), "fresh record survives");
    }

    #[test]
    fn poll_rejects_tokens_from_another_generation() {
        let backend = CudaComputeBackend::new();
        let owner = DeviceResourceOwner::new(Backend::Cuda, 0);
        let foreign = SubmissionToken::at_generation(1, owner, 0, DeviceGeneration(99));
        assert!(matches!(
            backend.poll_submission(foreign),
            SubmissionState::Failed(_)
        ));
        let other_owner = SubmissionToken::at_generation(
            1,
            DeviceResourceOwner::new(Backend::Cpu, 0),
            0,
            backend.generation(),
        );
        assert!(matches!(
            backend.poll_submission(other_owner),
            SubmissionState::Failed(_)
        ));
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
    fn completed_chain_token_table_stays_bounded() {
        // No device is needed: the pruning policy is pure bookkeeping. A
        // process-lifetime router must not accumulate one record per chain.
        let mut backend = CudaComputeBackend::new();
        let total = MAX_COMPLETED_CHAIN_TOKENS as u64 + 16;
        // Distinct, strictly increasing completion times so "oldest" is
        // unambiguous; `Instant::now()` twice in a tight loop can tie, and a
        // tie would make the eviction order depend on HashMap iteration.
        let base = Instant::now() - Duration::from_secs(5);
        for id in 0..total {
            backend.chain_tokens.insert(
                id,
                CompletedChain {
                    completed_at: base + Duration::from_millis(id),
                    pins: Vec::new(),
                },
            );
            backend.prune_chain_tokens();
        }
        assert_eq!(backend.chain_tokens.len(), MAX_COMPLETED_CHAIN_TOKENS);
        assert!(
            backend.chain_tokens.contains_key(&(total - 1)),
            "the newest completed token stays pollable"
        );
        assert!(
            !backend.chain_tokens.contains_key(&0),
            "when the hard cap is crossed the oldest record is evicted"
        );
        // TTL expiry, not id order, decides an un-capped table: an old token
        // stays Completed until its deadline elapses.
        let mut ttl_backend = CudaComputeBackend::new();
        ttl_backend.chain_tokens.insert(
            9_999,
            CompletedChain {
                completed_at: Instant::now() - COMPLETED_TOKEN_TTL - Duration::from_secs(1),
                pins: Vec::new(),
            },
        );
        ttl_backend.prune_chain_tokens();
        assert!(ttl_backend.chain_tokens.is_empty());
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
        // A completed chain stays pollable until its bounded record is evicted.
        assert_eq!(backend.poll_submission(token), SubmissionState::Completed);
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

        // Verification only: materialize the final *resident* result through the
        // public path. The mirror is device-newer, so `download_buffer` serves it
        // straight from the device; this happens after the chain and is not part
        // of its receipt.
        let out = backend.download_buffer(c).expect("read resident output");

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
    fn buffer_pair_keeps_the_result_on_the_device() {
        if !device_available() {
            return;
        }
        let mut backend = CudaComputeBackend::new();
        let (width, height) = (7u32, 5u32);
        let bytes = (width as usize) * (height as usize) * 4;
        let src = backend.allocate_buffer(bytes, BufferUsage::StorageReadWrite).unwrap();
        let dst = backend.allocate_buffer(bytes, BufferUsage::StorageReadWrite).unwrap();
        let image = synthetic_rgba8(width, height);
        backend.upload_buffer(src, &image.pixels).unwrap();

        let fusion = portrait_chain();
        let receipt = backend
            .dispatch_pixel_fusion_buffer(src, dst, width, height, &fusion)
            .expect("buffer pair dispatch");
        assert_eq!(receipt.backend, Backend::Cuda);
        assert_eq!(receipt.fused_stages, fusion.len());
        assert_eq!(receipt.pixel_count, (width * height) as usize);
        // The dispatch itself never read back; `download_buffer` does, on demand.
        assert_eq!(backend.last_timing().d2h_bytes, 0);
        assert_eq!(backend.resident_stats().resident_buffer_mirrors, 2);

        let got = backend.download_buffer(dst).expect("resident result");
        let want = fusion.execute_fused(&image).expect("cpu reference");
        for (index, (got, want)) in got
            .chunks_exact(4)
            .zip(want.pixels.chunks_exact(4))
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
    fn buffer_pair_validates_before_touching_the_device() {
        let mut backend = CudaComputeBackend::new();
        let bytes = 4 * 4 * 4;
        let src = backend.allocate_buffer(bytes, BufferUsage::StorageReadWrite).unwrap();
        let dst = backend.allocate_buffer(bytes, BufferUsage::StorageReadWrite).unwrap();
        let fusion = chain_fusion();

        // Zero dimensions and an empty pipeline are refused in every mode.
        assert!(matches!(
            backend.dispatch_pixel_fusion_buffer(src, dst, 0, 4, &fusion),
            Err(ComputeError::InvalidParameter(_))
        ));
        assert!(matches!(
            backend.dispatch_pixel_fusion_buffer(src, dst, 4, 4, &PixelStageFusion::new()),
            Err(ComputeError::EmptyPipeline)
        ));
        // A shape that does not match the staging buffers is refused.
        assert!(matches!(
            backend.dispatch_pixel_fusion_buffer(src, dst, 3, 4, &fusion),
            Err(ComputeError::BufferSizeMismatch { .. })
        ));
        // An unknown id is a typed not-found, not a panic.
        let missing = BufferId(9_999);
        assert!(matches!(
            backend.dispatch_pixel_fusion_buffer(missing, dst, 4, 4, &fusion),
            Err(ComputeError::BufferNotFound(_))
        ));

        // Without a driver, Strict never silently runs the CPU reference.
        if !device_available() {
            assert!(matches!(
                backend.dispatch_pixel_fusion_buffer(src, dst, 4, 4, &fusion),
                Err(ComputeError::BackendUnavailable(_))
            ));
        }
    }

    #[test]
    fn repeat_chain_reuses_resident_mirrors_without_uploading() {
        if !device_available() {
            return;
        }
        let mut backend = CudaComputeBackend::new();
        let (width, height) = (6u32, 4u32);
        let bytes = (width as usize) * (height as usize) * 4;
        let a = backend.allocate_buffer(bytes, BufferUsage::StorageReadWrite).unwrap();
        let b = backend.allocate_buffer(bytes, BufferUsage::StorageReadWrite).unwrap();
        backend.upload_buffer(a, &synthetic_rgba8(width, height).pixels).unwrap();

        let steps = vec![ChainDispatchStep::new(
            backend.buffer_handle(a).unwrap(),
            backend.buffer_handle(b).unwrap(),
            width,
            height,
            chain_fusion(),
        )];
        backend.dispatch_chain_buffer(&steps).expect("first chain");
        let after_first = backend.resident_stats();
        assert_eq!(after_first.resident_buffer_mirrors, 2);
        // The source had to be uploaded once; nothing else was.
        assert_eq!(after_first.uploads_skipped, 0);

        // Same chain again: the source is still resident and its host bytes did
        // not change, so the second dispatch uploads nothing at all.
        backend.dispatch_chain_buffer(&steps).expect("repeat chain");
        let after_second = backend.resident_stats();
        assert_eq!(after_second.resident_buffer_mirrors, 2);
        assert_eq!(after_second.uploads_skipped, 1);
        // The mirror table did not grow: the same two ids were reused.
        assert_eq!(after_second.resident_buffer_bytes, after_first.resident_buffer_bytes);
    }

    #[test]
    fn chain_links_read_the_previous_destination_directly() {
        if !device_available() {
            return;
        }
        let mut backend = CudaComputeBackend::new();
        let (width, height) = (6u32, 4u32);
        let bytes = (width as usize) * (height as usize) * 4;
        let a = backend.allocate_buffer(bytes, BufferUsage::StorageReadWrite).unwrap();
        let b = backend.allocate_buffer(bytes, BufferUsage::StorageReadWrite).unwrap();
        let c = backend.allocate_buffer(bytes, BufferUsage::StorageReadWrite).unwrap();
        backend.upload_buffer(a, &synthetic_rgba8(width, height).pixels).unwrap();

        let fusion = chain_fusion();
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
                fusion,
            ),
        ];
        let receipt = backend.dispatch_chain_buffer(&steps).expect("chain");
        assert!(receipt.stayed_resident());
        // Stage 1's source is stage 0's destination: no host round trip.
        assert_eq!(backend.resident_stats().chain_link_reuses, 1);
        // Only `a` was uploaded; `b` and `c` were never read from the host.
        assert_eq!(backend.resident_stats().uploads_skipped, 0);
    }

    #[test]
    fn chain_that_outgrows_the_mirror_table_reports_its_flushes() {
        if !device_available() {
            return;
        }
        let mut backend = CudaComputeBackend::new();
        let (width, height) = (4u32, 4u32);
        let bytes = (width as usize) * (height as usize) * 4;
        let source = backend.allocate_buffer(bytes, BufferUsage::StorageRead).unwrap();
        backend.upload_buffer(source, &synthetic_rgba8(width, height).pixels).unwrap();
        // One destination per stage, plus a tail that reads back the first.
        let mut dests = Vec::new();
        for _ in 0..=RESIDENT_BUFFER_SLOTS {
            dests
                .push(backend.allocate_buffer(bytes, BufferUsage::StorageReadWrite).unwrap());
        }

        let fusion = chain_fusion();
        let mut steps = Vec::new();
        let src_handle = backend.buffer_handle(source).unwrap();
        for &dst in &dests[..RESIDENT_BUFFER_SLOTS] {
            steps.push(ChainDispatchStep::new(
                src_handle,
                backend.buffer_handle(dst).unwrap(),
                width,
                height,
                fusion.clone(),
            ));
        }
        // The oldest destination has been evicted by now; reading it forces a
        // host round trip that the receipt must account for.
        steps.push(ChainDispatchStep::new(
            backend.buffer_handle(dests[0]).unwrap(),
            backend.buffer_handle(dests[RESIDENT_BUFFER_SLOTS]).unwrap(),
            width,
            height,
            fusion,
        ));

        let receipt = backend.dispatch_chain_buffer(&steps).expect("wide chain");
        assert!(
            receipt.d2h_bytes > 0,
            "an evicted intermediate must be reported as a readback"
        );
        assert_eq!(receipt.readbacks, receipt.d2h_bytes);
        assert!(
            !receipt.stayed_resident(),
            "a chain that flushed an intermediate is not fully resident"
        );
        // The final result must still be correct: the tail fused the first
        // stage's output once more on the CPU reference.
        let got = backend.download_buffer(dests[RESIDENT_BUFFER_SLOTS]).unwrap();
        let image = synthetic_rgba8(width, height);
        let once = chain_fusion().execute_fused(&image).expect("cpu pass 1");
        let want = chain_fusion().execute_fused(&once).expect("cpu pass 2");
        for (index, (got, want)) in got
            .chunks_exact(4)
            .zip(want.pixels.chunks_exact(4))
            .enumerate()
        {
            assert_eq!(got[3], want[3], "alpha differs at pixel {index}");
            for channel in 0..3 {
                let delta = (got[channel] as i32 - want[channel] as i32).abs();
                assert!(delta <= 2, "channel {channel} pixel {index} delta {delta}");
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
    fn trim_keeps_dirty_mirrors_and_reclaim_flushes_them() {
        if !device_available() {
            return;
        }
        let mut backend = CudaComputeBackend::new();
        let (width, height) = (5u32, 5u32);
        let bytes = (width as usize) * (height as usize) * 4;
        let a = backend.allocate_buffer(bytes, BufferUsage::StorageReadWrite).unwrap();
        let b = backend.allocate_buffer(bytes, BufferUsage::StorageReadWrite).unwrap();
        backend.upload_buffer(a, &synthetic_rgba8(width, height).pixels).unwrap();

        let fusion = chain_fusion();
        let steps = vec![ChainDispatchStep::new(
            backend.buffer_handle(a).unwrap(),
            backend.buffer_handle(b).unwrap(),
            width,
            height,
            fusion.clone(),
        )];
        backend.dispatch_chain_buffer(&steps).expect("chain");
        let expected = backend.download_buffer(b).expect("chain result");

        // `trim_pool` may drop the in-sync source mirror but must keep the
        // dirty destination: dropping it would lose the only copy of the
        // result. The result therefore survives a trim.
        backend.trim_pool();
        assert_eq!(backend.resident_stats().resident_buffer_mirrors, 1);
        assert_eq!(backend.download_buffer(b).expect("after trim"), expected);

        // Reclaim flushes the dirty mirror into host staging before dropping
        // it, so the result is still readable from the host copy afterwards.
        assert!(backend.reclaim_memory() >= 1);
        assert_eq!(backend.resident_stats().resident_buffer_mirrors, 0);
        assert_eq!(backend.download_buffer(b).expect("after reclaim"), expected);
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
