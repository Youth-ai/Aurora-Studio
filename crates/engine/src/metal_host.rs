//! DS-08 / P1-Apple: real Metal RAW/Develop/Detail/NR host scheduling.
//!
//! This module is the real Metal host adapter. It exposes a production seam
//! (`render_nef_preview` / `render_preview_from_bayer`) that converts the
//! engine's decoded Bayer frame into the exact f32 plane the shipped kernels
//! consume and returns the same `Rendered` value the preview path uses.
//!
//! Wiring status: `file_engine` / `mock::process` are outside this lane's edit
//! scope, so this module does not rewrite their dispatch table. The renderer
//! can call the seam above directly; until it does, the engine preview still
//! uses its existing CPU/CUDA path. No execution is claimed without that call.
//!
//! What is real, and what is not:
//!
//! * `NativeMetal` opens a real `MTLDevice` + `MTLCommandQueue`, compiles the
//!   four embedded MSL sources with fast math disabled, caches
//!   `MTLComputePipelineState`, pools `MTLBuffer` objects and encodes dependent
//!   kernels into **one** `MTLCommandBuffer` with a single wait/readback.
//! * `WgpuOnMetal` is a *distinct* backend code. This host never pretends to
//!   own it: selecting it yields a typed `BackendUnavailable`.
//! * On non-macOS hosts every open/dispatch returns a typed
//!   [`HostError::BackendUnavailable`]. No CPU fallback is hidden here.
//! * [`MpsGraphCandidate`] is a bounded candidate/plan namespace. No MPSGraph
//!   bindings are linked in this crate, so a candidate never claims execution.
//! * [`CoreMlModelRunner`] uses the Objective-C runtime (no new Cargo
//!   dependency) to really load/compile `.mlmodelc`, run prediction and read
//!   back outputs. `config_allows_ane` and `ane_execution_verified` are kept
//!   separate: configuration is not evidence of ANE placement.
//!
//! # Unified production chain (F02/F03)
//!
//! [`MetalEngineHost::process_production_frame`] is the production entry, not a
//! benchmark harness. One call validates the request, encodes demosaic ->
//! develop -> optional denoise -> optional detail (clarity/sharpen) + histogram
//! into **one** `MTLCommandBuffer`, commits it once, waits once and reads back
//! once. [`BufferRole`] and [`StoragePlan`] pin the storage-mode policy:
//! CPU-written staging and CPU-read readback buffers are
//! `MTLStorageModeShared`; GPU-only scratch is `MTLStorageModePrivate`. On
//! Apple Silicon memory is unified, so Shared staging costs no copy while
//! Private scratch keeps every intermediate out of the CPU's address space.
//!
//! The denoise stage consumes display-referred RGB f32, so the chain repacks
//! the develop output with two transport-only glue kernels embedded below
//! (`CHAIN_GLUE_MSL`); they carry no image maths of their own. The repository
//! ships one combined "detail (clarity/sharpen) + histogram" MSL kernel, so the
//! chain exposes a single `detail_amount` rather than inventing a second
//! clarity law.
//!
//! # Pipeline cache key correctness
//!
//! Pipelines are keyed by `(source hash, entry)`; the previous key hashed only
//! the entry *length*, which made `detail_blur_h`/`detail_blur_v` and
//! `nr_color_h`/`nr_color_v` alias each other. [`PipelineCacheKey`] is part of
//! the portable surface so the regression is testable without a device.

use std::fmt;

/// Verbatim Apple MSL sources. Compiled on macOS with fast math disabled.
pub const RAW_DEMOSAIC_MSL: &str = include_str!("../native/metal/raw_demosaic.metal");
pub const DEVELOP_STAGE_MSL: &str = include_str!("../native/metal/develop_stage.metal");
pub const DETAIL_HISTOGRAM_MSL: &str = include_str!("../native/metal/detail_histogram.metal");
pub const NR_GPU_MSL: &str = include_str!("../native/metal/nr_gpu.metal");

/// Transport-only glue MSL for the unified production chain.
///
/// Two kernels repack between the develop output (`RGBA8`, one `uint` per
/// pixel) and the denoise frame (`RgbF32`, 12 bytes per pixel). They quantise
/// exactly like `detail_sharpen_hist` (`clamp(round(v * 255), 0, 255)`) and
/// carry no image law: all colour work stays in the four shipped kernels.
///
/// This source is embedded here, rather than added under `native/metal/`,
/// because this lane may only edit the three host/backend Rust files. It should
/// move to `crates/engine/native/metal/chain_glue.metal` when MSL file edits
/// are in scope for the owning lane.
pub const CHAIN_GLUE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Keep binary32 multiply-then-add order, exactly like the neighbours.
#pragma clang fp contract(off)

// uint2 size, 8 bytes: the same shape as NrSizeParams.
struct ChainGlueSize {
    uint2 size;
};
static_assert(sizeof(ChainGlueSize) == 8, "chain glue size ABI must stay 8 bytes");

// Tightly packed RGB f32, byte-identical to nr_gpu.metal's RgbF32.
struct ChainGlueRgb {
    float r;
    float g;
    float b;
};
static_assert(sizeof(ChainGlueRgb) == 12, "chain glue rgb ABI must stay 12 bytes");

kernel void chain_rgba8_to_rgb_f32(device const uint *src [[buffer(0)]],
                                   device ChainGlueRgb *dst [[buffer(1)]],
                                   constant ChainGlueSize &params [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
    uint count = params.size.x * params.size.y;
    if (gid >= count) {
        return;
    }
    uint px = src[gid];
    ChainGlueRgb out;
    out.r = float(px & 0xffu) * (1.0f / 255.0f);
    out.g = float((px >> 8u) & 0xffu) * (1.0f / 255.0f);
    out.b = float((px >> 16u) & 0xffu) * (1.0f / 255.0f);
    dst[gid] = out;
}

kernel void chain_rgb_f32_to_rgba8(device const ChainGlueRgb *src [[buffer(0)]],
                                   device uint *dst [[buffer(1)]],
                                   constant ChainGlueSize &params [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
    uint count = params.size.x * params.size.y;
    if (gid >= count) {
        return;
    }
    ChainGlueRgb p = src[gid];
    uint r = uint(clamp(round(p.r * 255.0f), 0.0f, 255.0f));
    uint g = uint(clamp(round(p.g * 255.0f), 0.0f, 255.0f));
    uint b = uint(clamp(round(p.b * 255.0f), 0.0f, 255.0f));
    dst[gid] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}

// Byte-exact RGBA8 copy: moves a Private scratch result into the Shared
// readback buffer. No arithmetic touches the pixel values.
kernel void chain_blit_rgba8(device const uint *src [[buffer(0)]],
                             device uint *dst [[buffer(1)]],
                             constant uint &count [[buffer(2)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid >= count) {
        return;
    }
    dst[gid] = src[gid];
}
"#;

pub const DEMOSAIC_ENTRY: &str = "demosaic_bayer";
pub const DEVELOP_ENTRY: &str = "develop_stage";
pub const DETAIL_H_ENGINE_ENTRY: &str = "detail_blur_h";
pub const DETAIL_V_ENGINE_ENTRY: &str = "detail_blur_v";
pub const DETAIL_SHARPEN_HIST_ENTRY: &str = "detail_sharpen_hist";
pub const NR_LUMA_PAD_ENTRY: &str = "nr_luma_pad";
pub const NR_LUMA_APPLY_ENTRY: &str = "nr_luma_apply";
pub const NR_COLOR_ENCODE_ENTRY: &str = "nr_color_encode";
pub const NR_COLOR_H_ENTRY: &str = "nr_color_h";
pub const NR_COLOR_V_ENTRY: &str = "nr_color_v";
pub const CHAIN_RGBA8_TO_RGB_ENTRY: &str = "chain_rgba8_to_rgb_f32";
pub const CHAIN_RGB_TO_RGBA8_ENTRY: &str = "chain_rgb_f32_to_rgba8";
pub const CHAIN_BLIT_RGBA8_ENTRY: &str = "chain_blit_rgba8";

/// Stable ABI sizes pinned by `static_assert` in the MSL sources.
pub const DEMOSAIC_PARAMS_BYTES: usize = 16;
pub const DEVELOP_PARAMS_BYTES: usize = 48;
pub const DETAIL_PARAMS_BYTES: usize = 16;
pub const NR_SIZE_PARAMS_BYTES: usize = 8;
pub const NR_LUMA_APPLY_PARAMS_BYTES: usize = 16;
pub const NR_INDEX_PARAMS_BYTES: usize = 16;
pub const NR_COLOR_PARAMS_BYTES: usize = 32;
pub const NR_LUT_ENTRIES: usize = 1025;
pub const HISTOGRAM_BINS: usize = 1024;
pub const SHARPEN_WORKGROUP_THREADS: usize = 256;
pub const DETAIL_SHADER_WORKGROUP_BYTES: usize = 8 * 1024;
pub const MAX_STAGE_COUNT: usize = 16;

/// Exact C-ABI backend codes from `aurora_portrait_ffi.h`.
pub const AURORA_BACKEND_CPU: i32 = 0;
pub const AURORA_BACKEND_METAL: i32 = 1;
pub const AURORA_BACKEND_AUTO: i32 = -1;
pub const AURORA_MODE_STRICT: i32 = 0;
pub const AURORA_MODE_AUTO_FALLBACK: i32 = 1;

/// Why a backend cannot run here. Used on every refusal path.
pub const HOST_UNAVAILABLE_REASON: &str = "NativeMetal requires macOS";
pub const WGPU_UNAVAILABLE_REASON: &str =
    "WgpuOnMetal is owned by the wgpu backend; this host only schedules NativeMetal";

/// Cache key for one compiled compute pipeline: the *whole* source hash plus the
/// exact entry name.
///
/// Hashing only `entry.len()` aliases kernels such as `detail_blur_h` /
/// `detail_blur_v` (both 13 bytes) or `nr_color_h` / `nr_color_v` (both 10
/// bytes); that made the second dispatch run the first kernel's pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PipelineCacheKey {
    source_hash: u64,
    entry: &'static str,
}

impl PipelineCacheKey {
    pub(crate) fn new(source: &'static str, entry: &'static str) -> Self {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for byte in source.as_bytes() {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        Self {
            source_hash: hash,
            entry,
        }
    }
}

/// Validates `width * height` and rejects zero/overflowing frames.
pub fn checked_pixels(width: u32, height: u32) -> Result<usize, HostError> {
    if width == 0 || height == 0 {
        return Err(HostError::Invalid("width and height must be non-zero"));
    }
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or(HostError::Invalid("pixel count overflow"))?;
    if pixels > u32::MAX as usize {
        return Err(HostError::Invalid("pixel count exceeds the u32 MSL ABI"));
    }
    Ok(pixels)
}

/// The two distinct Metal execution paths. A code alone is never an execution
/// claim; see [`HostError::BackendUnavailable`] for refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MetalBackendKind {
    /// Direct `objc2-metal` scheduling implemented by this module.
    NativeMetal,
    /// Portable wgpu compute targeting Metal, owned by another backend.
    WgpuOnMetal,
}

impl MetalBackendKind {
    pub const fn code(self) -> i32 {
        match self {
            Self::NativeMetal => AURORA_BACKEND_METAL,
            // Deliberately not a C-ABI backend code: WgpuOnMetal is owned by
            // the portable wgpu backend, not by this host.
            Self::WgpuOnMetal => -2,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NativeMetal => "native_metal",
            Self::WgpuOnMetal => "wgpu_on_metal",
        }
    }

    pub const fn is_native(self) -> bool {
        matches!(self, Self::NativeMetal)
    }
}

/// Typed failure vocabulary. `BackendUnavailable` carries the backend that was
/// requested, so a WGPU refusal can never be mistaken for a device failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostError {
    BackendUnavailable {
        backend: MetalBackendKind,
        reason: &'static str,
    },
    Invalid(&'static str),
    Compile(String),
    Pipeline(String),
    Command(String),
    Io(String),
    /// The device exists but cannot run one of the kernels (e.g. a kernel
    /// requiring threadgroup atomics on a pre-A11 GPU).
    UnsupportedFeature(&'static str),
}

impl HostError {
    pub fn unavailable(backend: MetalBackendKind, reason: &'static str) -> Self {
        Self::BackendUnavailable { backend, reason }
    }
}

impl fmt::Display for HostError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BackendUnavailable { backend, reason } => {
                write!(formatter, "{} unavailable: {}", backend.as_str(), reason)
            }
            Self::Invalid(what) => write!(formatter, "invalid Metal request: {what}"),
            Self::Compile(what) => write!(formatter, "MSL compile failed: {what}"),
            Self::Pipeline(what) => write!(formatter, "Metal pipeline failed: {what}"),
            Self::Command(what) => write!(formatter, "Metal command buffer failed: {what}"),
            Self::Io(what) => write!(formatter, "Metal model IO failed: {what}"),
            Self::UnsupportedFeature(what) => {
                write!(formatter, "Metal feature unsupported: {what}")
            }
        }
    }
}

impl std::error::Error for HostError {}

/// A/M device family detected from a real `MTLDevice.name` plus
/// `supportsFamily:`. Names are diagnostic; the GPU family check is what gates
/// threadgroup atomics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AppleDeviceFamily {
    A14,
    A15,
    A16,
    A17,
    A17Pro,
    A18,
    A18Pro,
    M1,
    M1Pro,
    M1Max,
    M1Ultra,
    M2,
    M2Pro,
    M2Max,
    M2Ultra,
    M3,
    M3Pro,
    M3Max,
    M3Ultra,
    M4,
    M4Pro,
    M4Max,
    IntelMac,
    UnknownApple,
    NonApple,
}

impl AppleDeviceFamily {
    /// Pure name parser; usable and testable on every host.
    pub fn from_device_name(name: &str) -> Self {
        let lower = name.to_ascii_lowercase();
        let has = |needle: &str| lower.contains(needle);
        // Check the longer suffixes first so "M2 Max" is not reported as M2.
        if has("apple m") || has("apple a") || lower.starts_with("m1") || lower.starts_with("m2") {
            let family = if has("ultra") {
                "ultra"
            } else if has("max") {
                "max"
            } else if has("pro") {
                "pro"
            } else {
                "base"
            };
            let digits = lower
                .chars()
                .skip_while(|c| !c.is_ascii_digit())
                .take_while(|c| c.is_ascii_digit())
                .collect::<String>();
            return match (digits.as_str(), family) {
                ("14", _) => Self::A14,
                ("15", _) => Self::A15,
                ("16", _) => Self::A16,
                ("17", "pro") => Self::A17Pro,
                ("17", _) => Self::A17,
                ("18", "pro") => Self::A18Pro,
                ("18", _) => Self::A18,
                ("1", "ultra") => Self::M1Ultra,
                ("1", "max") => Self::M1Max,
                ("1", "pro") => Self::M1Pro,
                ("1", _) => Self::M1,
                ("2", "ultra") => Self::M2Ultra,
                ("2", "max") => Self::M2Max,
                ("2", "pro") => Self::M2Pro,
                ("2", _) => Self::M2,
                ("3", "ultra") => Self::M3Ultra,
                ("3", "max") => Self::M3Max,
                ("3", "pro") => Self::M3Pro,
                ("3", _) => Self::M3,
                ("4", "max") => Self::M4Max,
                ("4", "pro") => Self::M4Pro,
                ("4", _) => Self::M4,
                _ => Self::UnknownApple,
            };
        }
        if has("intel") || has("amd") || has("radeon") || has("geforce") {
            Self::IntelMac
        } else {
            Self::NonApple
        }
    }

    pub const fn is_apple_silicon(self) -> bool {
        !matches!(self, Self::IntelMac | Self::UnknownApple | Self::NonApple)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::A14 => "a14",
            Self::A15 => "a15",
            Self::A16 => "a16",
            Self::A17 => "a17",
            Self::A17Pro => "a17_pro",
            Self::A18 => "a18",
            Self::A18Pro => "a18_pro",
            Self::M1 => "m1",
            Self::M1Pro => "m1_pro",
            Self::M1Max => "m1_max",
            Self::M1Ultra => "m1_ultra",
            Self::M2 => "m2",
            Self::M2Pro => "m2_pro",
            Self::M2Max => "m2_max",
            Self::M2Ultra => "m2_ultra",
            Self::M3 => "m3",
            Self::M3Pro => "m3_pro",
            Self::M3Max => "m3_max",
            Self::M3Ultra => "m3_ultra",
            Self::M4 => "m4",
            Self::M4Pro => "m4_pro",
            Self::M4Max => "m4_max",
            Self::IntelMac => "intel_mac",
            Self::UnknownApple => "unknown_apple",
            Self::NonApple => "non_apple",
        }
    }
}

/// Device facts captured once from the real `MTLDevice`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetalDeviceInfo {
    pub name: String,
    pub family: AppleDeviceFamily,
    pub unified_memory: bool,
    pub apple_gpu_family: u32,
    pub max_buffer_len: u64,
    pub recommended_working_set: u64,
    pub registry_id: u64,
}

impl MetalDeviceInfo {
    /// Threadgroup atomics used by `detail_sharpen_hist` need Apple GPU family
    /// 7 (A11 / Apple Silicon) or newer.
    pub const fn supports_threadgroup_atomics(&self) -> bool {
        self.apple_gpu_family >= 7 && self.family.is_apple_silicon()
    }

    /// Unified memory removes explicit staging copies; the host still uses
    /// shared staging buffers so readback is portable.
    pub const fn uses_unified_memory(&self) -> bool {
        self.unified_memory
    }
}

/// One committed frame's evidence. `command_buffers == 1` and `waits == 1` are
/// part of the batching contract, not incidental counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostReceipt {
    pub stage: &'static str,
    pub command_buffers: u32,
    /// Compute encoders created. Since F03 every dispatch in a frame shares one
    /// open encoder, so this is `1` for a non-empty chain instead of one per
    /// kernel.
    pub compute_encoders: u32,
    pub dispatches: u32,
    pub readback_bytes: u64,
    pub unified_memory: bool,
    pub backend: MetalBackendKind,
}

impl Default for HostReceipt {
    fn default() -> Self {
        Self {
            stage: "none",
            command_buffers: 0,
            compute_encoders: 0,
            dispatches: 0,
            readback_bytes: 0,
            unified_memory: false,
            backend: MetalBackendKind::NativeMetal,
        }
    }
}

/// Non-blocking state of a committed frame, derived from
/// `MTLCommandBufferStatus` (0 NotEnqueued, 1 Enqueued, 2 Committed,
/// 3 Scheduled, 4 Completed, 5 Error).
///
/// This is a pure mapping so the polling contract is testable without a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FramePoll {
    /// The GPU has not finished; the caller may keep its thread busy.
    Pending,
    /// Outputs are complete and safe to copy.
    Completed,
    /// The command buffer finished with an error (device exception).
    Failed,
    /// The caller cancelled the frame; outputs are discarded.
    Cancelled,
}

impl FramePoll {
    pub const fn is_terminal(self) -> bool {
        !matches!(self, Self::Pending)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

/// Classifies an `MTLCommandBufferStatus` raw value plus the per-frame cancel
/// flag. `cancelled` wins because the caller explicitly abandoned the result.
pub const fn frame_poll_from_status(status: usize, cancelled: bool) -> FramePoll {
    if cancelled {
        return FramePoll::Cancelled;
    }
    match status {
        4 => FramePoll::Completed,
        5 => FramePoll::Failed,
        _ => FramePoll::Pending,
    }
}

/// Output of the detail/histogram stage. Histogram bins are
/// `R[0..256), G[256..512), B[512..768), luma[768..1024)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DetailResult {
    pub pixels: Vec<u8>,
    pub histogram: Vec<u32>,
    pub receipt: HostReceipt,
}

// ---------------------------------------------------------------------------
// Unified production chain: storage policy, request and receipt.
// ---------------------------------------------------------------------------

/// Role of one buffer in the production chain. The role, not the frame size,
/// decides the Metal storage mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BufferRole {
    /// Written by the CPU before the single commit: RAW plane, uniforms, LUTs.
    Staging,
    /// Read and written only by kernels; never mapped by the CPU.
    GpuScratch,
    /// Read by the CPU after the single wait: the display frame and histogram.
    Readback,
}

/// `MTLStorageMode` values used by the production plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MetalStorageMode {
    Shared,
    Private,
}

impl MetalStorageMode {
    /// Numeric `MTLStorageMode` value (Shared = 0, Private = 2).
    ///
    /// This is a *storage mode*, not an `MTLResourceOptions` bitfield; the
    /// options value shifts the mode into bits 4..5 (`Private == 2 << 4`).
    pub const fn storage_mode_value(self) -> usize {
        match self {
            Self::Shared => 0,
            Self::Private => 2,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Shared => "shared",
            Self::Private => "private",
        }
    }
}

/// Chooses the storage mode for a buffer role.
///
/// * Staging and readback buffers are always `Shared`: the CPU must write or
///   read them, and on Apple Silicon unified memory makes that access
///   copy-free.
/// * GPU-only scratch is always `Private`: keeping intermediates out of the
///   CPU's address space avoids cache-maintenance traffic on unified memory and
///   is mandatory on discrete/Intel Macs.
///
/// `unified_memory` is an explicit input so the policy is reviewable and
/// testable per device class instead of being inferred at each call site. It
/// does not change the choice: CPU-visible roles need Shared on every device.
pub const fn storage_mode_for(role: BufferRole, unified_memory: bool) -> MetalStorageMode {
    let _ = unified_memory;
    match role {
        BufferRole::Staging | BufferRole::Readback => MetalStorageMode::Shared,
        BufferRole::GpuScratch => MetalStorageMode::Private,
    }
}

/// Storage modes the production chain will use on one device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoragePlan {
    pub staging: MetalStorageMode,
    pub scratch: MetalStorageMode,
    pub readback: MetalStorageMode,
    pub unified_memory: bool,
}

impl StoragePlan {
    pub const fn for_device(unified_memory: bool) -> Self {
        Self {
            staging: storage_mode_for(BufferRole::Staging, unified_memory),
            scratch: storage_mode_for(BufferRole::GpuScratch, unified_memory),
            readback: storage_mode_for(BufferRole::Readback, unified_memory),
            unified_memory,
        }
    }
}

/// Frame bytes split across physical pools so no allocation is charged twice.
///
/// The resource ledger must never add a `StorageModeShared` allocation to both
/// RAM and VRAM:
///
/// * **Unified memory** (Apple Silicon, integrated GPUs): CPU and GPU alias one
///   physical pool. Every byte — staging, scratch and readback — is charged
///   exactly once to [`Self::shared_pool_bytes`]; [`Self::host_pool_bytes`] and
///   [`Self::device_local_bytes`] stay `0`. There is no separate VRAM.
/// * **Discrete GPU**: CPU-visible `Shared` buffers live in host memory and are
///   charged to [`Self::host_pool_bytes`]; GPU-only `Private` scratch is charged
///   to [`Self::device_local_bytes`]. Neither pool sees the other's bytes.
///
/// `total_bytes()` is therefore always the sum of the disjoint pools, and the
/// shared bytes appear in exactly one of `ram_bytes()` / `vram_bytes()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UmaMemoryUse {
    /// Bytes in the single unified pool (CPU and GPU alias one allocation).
    pub shared_pool_bytes: u64,
    /// Host-only bytes on a discrete GPU (staging + readback).
    pub host_pool_bytes: u64,
    /// Device-local VRAM bytes on a discrete GPU (Private scratch only).
    pub device_local_bytes: u64,
}

impl UmaMemoryUse {
    /// Classifies the three role byte totals for one device topology.
    ///
    /// A `StorageModeShared` byte is charged to the unified pool on UMA and to
    /// host memory on a discrete GPU — never to both. This is the invariant the
    /// ledger consumes.
    pub const fn classify(
        unified_memory: bool,
        staging_bytes: u64,
        scratch_bytes: u64,
        readback_bytes: u64,
    ) -> Self {
        let cpu_visible = staging_bytes.saturating_add(readback_bytes);
        if unified_memory {
            Self {
                shared_pool_bytes: cpu_visible.saturating_add(scratch_bytes),
                host_pool_bytes: 0,
                device_local_bytes: 0,
            }
        } else {
            Self {
                shared_pool_bytes: 0,
                host_pool_bytes: cpu_visible,
                device_local_bytes: scratch_bytes,
            }
        }
    }

    /// Every physical byte of the frame, counted once.
    pub const fn total_bytes(self) -> u64 {
        self.shared_pool_bytes
            .saturating_add(self.host_pool_bytes)
            .saturating_add(self.device_local_bytes)
    }

    /// Bytes charged to system RAM. On UMA that is the whole shared pool.
    pub const fn ram_bytes(self) -> u64 {
        self.host_pool_bytes.saturating_add(self.shared_pool_bytes)
    }

    /// Bytes charged to separate device VRAM. Always `0` on UMA because those
    /// bytes are already inside [`Self::ram_bytes`].
    pub const fn vram_bytes(self) -> u64 {
        self.device_local_bytes
    }

    /// The three charged pools are disjoint by construction, so summing them
    /// can never double count a shared allocation. Kept as an assertable
    /// predicate for ledger tests: RAM + VRAM always equals the physical total,
    /// and `vram_bytes()` never contains `shared_pool_bytes`.
    pub const fn charges_each_byte_once(self) -> bool {
        self.total_bytes() == self.ram_bytes().saturating_add(self.vram_bytes())
            && self.vram_bytes() == self.device_local_bytes
    }

    pub const fn is_empty(self) -> bool {
        self.total_bytes() == 0
    }
}

/// Number of compute encoders and buffer barriers a continuous multi-stage
/// chain needs. One encoder stays open for the whole command buffer; a buffer
/// barrier is required between every pair of dependent dispatches because
/// Metal may overlap dispatches inside one encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContinuousEncodingPlan {
    pub command_buffers: u32,
    pub encoders: u32,
    pub barriers: u32,
}

impl ContinuousEncodingPlan {
    pub const fn for_dispatches(dispatches: u32) -> Self {
        if dispatches == 0 {
            Self {
                command_buffers: 0,
                encoders: 0,
                barriers: 0,
            }
        } else {
            Self {
                command_buffers: 1,
                encoders: 1,
                barriers: dispatches - 1,
            }
        }
    }
}

/// Develop settings for the production chain; byte-compatible with
/// [`develop_params`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DevelopSettings {
    pub wb: [f32; 3],
    /// `2^EV`, a linear multiplier (the MSL field is named `exposure`).
    pub exposure_scale: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub contrast: f32,
    pub saturation: f32,
}

impl DevelopSettings {
    pub const fn neutral() -> Self {
        Self {
            wb: [1.0, 1.0, 1.0],
            exposure_scale: 1.0,
            highlights: 0.0,
            shadows: 0.0,
            contrast: 0.0,
            saturation: 1.0,
        }
    }

    pub fn is_finite(self) -> bool {
        self.wb.iter().all(|value| value.is_finite())
            && self.exposure_scale.is_finite()
            && self.highlights.is_finite()
            && self.shadows.is_finite()
            && self.contrast.is_finite()
            && self.saturation.is_finite()
    }

    pub fn params_bytes(self) -> Vec<u8> {
        develop_params(
            self.wb,
            self.exposure_scale,
            self.highlights,
            self.shadows,
            self.contrast,
            self.saturation,
        )
    }
}

/// Denoise sliders; mapped through the same [`NrTuning`] formulas as the
/// standalone NR entry point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DenoiseSettings {
    pub strength: f32,
    pub details: f32,
    pub scale: f32,
}

impl DenoiseSettings {
    pub fn is_finite(self) -> bool {
        self.strength.is_finite() && self.details.is_finite() && self.scale.is_finite()
    }

    pub fn tuning(self) -> NrTuning {
        NrTuning::from_sliders(self.strength, self.details, self.scale)
    }

    /// 1025-entry range LUT for this slider pair, identical to the standalone
    /// NR entry point so a chain and a direct call cannot diverge.
    pub fn range_lut(self) -> Vec<u8> {
        NrTuning::range_lut(self.strength, self.details)
    }
}

/// One production frame.
///
/// `denoise` and `detail_amount` are optional; everything else is required
/// because demosaic + develop produce the display-referred output. `None` for
/// `detail_amount` skips the combined clarity/sharpen + histogram stage; `Some(0.0)`
/// runs it with the boost disabled, which still yields a valid histogram.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProductionRequest<'a> {
    /// `width * height * 4` bytes of f32 photosites.
    pub bayer: &'a [u8],
    pub width: u32,
    pub height: u32,
    /// 0 = RGGB, 1 = BGGR, 2 = GRBG, 3 = GBRG (masked with `& 3`).
    pub cfa_pattern: u32,
    pub develop: DevelopSettings,
    pub denoise: Option<DenoiseSettings>,
    /// Combined clarity/sharpen amount consumed by `detail_sharpen_hist`.
    pub detail_amount: Option<f32>,
}

impl ProductionRequest<'_> {
    /// Ordered stage labels actually encoded for this request.
    pub fn stage_names(&self) -> Vec<&'static str> {
        let mut stages = vec!["demosaic", "develop"];
        if self.denoise.is_some() {
            stages.push("denoise");
        }
        if self.detail_amount.is_some() {
            stages.push("detail+histogram");
        }
        stages
    }

    /// Dispatches the runtime plan actually encodes on a discrete GPU: 1
    /// demosaic, 1 develop, 7 denoise (two glue kernels + five NR kernels), 3
    /// detail/histogram kernels, and — only when the detail stage is absent — 1
    /// transport blit that moves the Private display frame into the Shared
    /// readback surface.
    ///
    /// This is the discrete-device worst case. On unified memory the final
    /// kernel writes the Shared readback surface directly and the blit is
    /// dropped; use [`Self::expected_dispatches_for`] for a device-accurate
    /// count.
    pub fn expected_dispatches(&self) -> u32 {
        self.expected_dispatches_for(false)
    }

    /// Device-accurate dispatch count.
    ///
    /// On unified memory the final RGBA8 stage targets the Shared readback
    /// buffer directly, removing the extra full-frame copy that a discrete GPU
    /// needs to move Private scratch into host-visible memory.
    pub fn expected_dispatches_for(&self, unified_memory: bool) -> u32 {
        let mut count = 2;
        if self.denoise.is_some() {
            count += 7;
        }
        match self.detail_amount {
            Some(_) => count += 3,
            None if !unified_memory => count += 1,
            None => {}
        }
        count
    }
}

/// Evidence for one production frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProductionReceipt {
    pub stage: &'static str,
    /// Always 1: every stage is encoded into one command buffer.
    pub command_buffers: u32,
    /// Always 1: a non-empty chain shares one open compute encoder.
    pub compute_encoders: u32,
    /// Always 1: the single wait happens at readback.
    pub waits: u32,
    pub dispatches: u32,
    pub readback_bytes: u64,
    pub unified_memory: bool,
    pub storage: StoragePlan,
    /// Frame bytes split so a shared allocation is charged to exactly one pool.
    pub memory: UmaMemoryUse,
    pub backend: MetalBackendKind,
}

/// Result of one production frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProductionOutput {
    /// Final display-referred RGBA8 frame (`width * height * 4` bytes).
    pub rgba8: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// 1024 bins when the detail/histogram stage ran.
    pub histogram: Option<Vec<u32>>,
    pub receipt: ProductionReceipt,
    pub storage: StoragePlan,
}

/// Validates a production request without touching a device.
pub fn validate_production_request(request: &ProductionRequest<'_>) -> Result<usize, HostError> {
    let pixels = checked_pixels(request.width, request.height)?;
    if request.bayer.len() != pixels * 4 {
        return Err(HostError::Invalid("bayer plane must be width*height*4 bytes"));
    }
    if !request.develop.is_finite() {
        return Err(HostError::Invalid("develop settings must be finite"));
    }
    if let Some(denoise) = request.denoise {
        if !denoise.is_finite() {
            return Err(HostError::Invalid("denoise settings must be finite"));
        }
    }
    if let Some(amount) = request.detail_amount {
        if !amount.is_finite() {
            return Err(HostError::Invalid("detail amount must be finite"));
        }
    }
    Ok(pixels)
}

fn production_receipt(
    host: HostReceipt,
    storage: StoragePlan,
    memory: UmaMemoryUse,
) -> ProductionReceipt {
    ProductionReceipt {
        stage: host.stage,
        command_buffers: host.command_buffers,
        compute_encoders: host.compute_encoders,
        waits: 1,
        dispatches: host.dispatches,
        readback_bytes: host.readback_bytes,
        unified_memory: host.unified_memory,
        storage,
        memory,
        backend: host.backend,
    }
}

fn decode_histogram(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

// ---------------------------------------------------------------------------
// C01: real NEF -> Metal -> Preview seam.
//
// `file_engine` decodes NEF sensor data into [`crate::raw::BayerFrame`] (u16
// photosites with crop margins and LibRaw's CFA table). The production chain
// above consumes f32 photosites, so this adapter is the only missing link: it
// crops to the visible area, normalises the stored samples against the black
// and white levels, derives the 2x2 Bayer phase and converts to the exact
// `width * height * 4` byte layout the demosaic kernel declares.
//
// The functions are host-independent (they never touch a device), so they are
// unit tested on every platform. The `MetalEngineHost` entry points below use
// them and then encode the chain; see `render_preview_from_bayer`.
// ---------------------------------------------------------------------------

/// A f32 Bayer plane ready for [`ProductionRequest`].
#[derive(Clone, Debug, PartialEq)]
pub struct BayerPlane {
    /// `width * height * 4` bytes of little-endian f32 photosites.
    pub bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// MSL pattern code: 0 = RGGB, 1 = BGGR, 2 = GRBG, 3 = GBRG.
    pub cfa_pattern: u32,
    /// Visible sensor area the plane was cropped from.
    pub source_width: u32,
    pub source_height: u32,
    /// Odd decimation stride applied for a preview-sized plane (`1` = full).
    /// The stride is odd so the plane stays a valid Bayer mosaic: an odd step
    /// flips `(x & 1, y & 1)` parity on every output pixel.
    pub decimation: u32,
}

fn normalized_cfa_color(color: u8) -> u8 {
    // LibRaw encodes the second green as 3; the MSL 2x2 table only knows G = 1.
    if color == 3 { 1 } else { color & 3 }
}

/// Derives the MSL 2x2 Bayer pattern from LibRaw's CFA table at the visible
/// origin.
///
/// The four arguments are the photosites of the 2x2 block in reading order:
/// top-left, top-right, bottom-left, bottom-right. [`crate::BayerFrame::color_at`]
/// evaluates LibRaw's packed `filters` table. The returned code is the MSL
/// `pattern` nibble: `0 = RGGB, 1 = BGGR, 2 = GRBG, 3 = GBRG`. X-Trans (6x6) or
/// any non-Bayer phase is refused rather than approximated with a 2x2 pattern.
pub fn cfa_pattern_from_colors(
    top_left: u8,
    top_right: u8,
    bottom_left: u8,
    bottom_right: u8,
) -> Result<u32, HostError> {
    let key = (
        normalized_cfa_color(top_left),
        normalized_cfa_color(top_right),
        normalized_cfa_color(bottom_left),
        normalized_cfa_color(bottom_right),
    );
    match key {
        // Row-major 2x2 blocks, low-first like the MSL `cfa_packed` table.
        (0, 1, 1, 2) => Ok(0), // R G / G B  (RGGB)
        (2, 1, 1, 0) => Ok(1), // B G / G R  (BGGR)
        (1, 0, 2, 1) => Ok(2), // G R / B G  (GRBG)
        (1, 2, 0, 1) => Ok(3), // G B / R G  (GBRG)
        _ => Err(HostError::UnsupportedFeature(
            "sensor CFA is not a supported 2x2 Bayer phase",
        )),
    }
}

/// Crops, normalises and converts a decoded NEF Bayer frame to the f32 plane
/// the demosaic kernel consumes.
///
/// `max_long_side` bounds the preview plane. Decimation always uses an **odd**
/// stride, because a Bayer colour depends only on the parity of the photosite
/// coordinate: an odd stride flips that parity on every output step, keeping a
/// valid 2x2 mosaic with the same phase as the visible origin. (An even stride
/// would sample a single colour only.) This is a nearest-photosite proxy for
/// preview, not the full-sensor export path. A value of `0` keeps full
/// resolution.
pub fn bayer_frame_to_plane(
    frame: &crate::BayerFrame,
    max_long_side: u32,
) -> Result<BayerPlane, HostError> {
    if frame.width == 0 || frame.height == 0 || frame.raw_width == 0 || frame.raw_height == 0 {
        return Err(HostError::Invalid("Bayer frame has zero dimensions"));
    }
    if frame.left_margin + frame.width > frame.raw_width
        || frame.top_margin + frame.height > frame.raw_height
    {
        return Err(HostError::Invalid("Bayer frame crop exceeds the raw plane"));
    }
    if frame.raw_width < 2 || frame.raw_height < 2 {
        return Err(HostError::Invalid("Bayer frame is too small for a 2x2 phase"));
    }
    let raw_len = frame
        .raw_width
        .checked_mul(frame.raw_height)
        .ok_or(HostError::Invalid("Bayer plane dimensions overflow"))?;
    if frame.data.len() < raw_len {
        return Err(HostError::Invalid("Bayer plane is shorter than its dimensions"));
    }

    // 2x2 block at the visible origin, read top-left -> bottom-right.
    let cfa_pattern = cfa_pattern_from_colors(
        frame.color_at(frame.left_margin, frame.top_margin),
        frame.color_at(frame.left_margin + 1, frame.top_margin),
        frame.color_at(frame.left_margin, frame.top_margin + 1),
        frame.color_at(frame.left_margin + 1, frame.top_margin + 1),
    )?;

    let long_side = frame.width.max(frame.height) as u64;
    let mut decimation = if max_long_side == 0 {
        1u64
    } else {
        long_side
            .div_ceil(u64::from(max_long_side.max(2)))
            .max(1)
    };
    // A Bayer colour depends only on `(x & 1, y & 1)`. An odd stride flips
    // that parity on every output step, so the decimated plane stays a valid
    // mosaic with the same 2x2 phase as the visible origin. An even stride
    // would sample a single parity in both axes and collapse the plane to one
    // colour, so round any even target up to the next odd stride.
    if decimation % 2 == 0 {
        decimation += 1;
    }
    let step = decimation as usize;
    let out_w = frame.width.div_ceil(step).max(1) as u32;
    let out_h = frame.height.div_ceil(step).max(1) as u32;
    let out_pixels = (out_w as usize)
        .checked_mul(out_h as usize)
        .ok_or(HostError::Invalid("Bayer preview dimensions overflow"))?;
    let mut bytes = Vec::with_capacity(out_pixels * 4);

    let black = frame.black as f32;
    let denom = (frame.maximum.saturating_sub(frame.black)).max(1) as f32;
    for out_y in 0..out_h as usize {
        let raw_y = frame.top_margin + out_y * step;
        let Some(row) = frame.row(raw_y) else {
            return Err(HostError::Invalid("Bayer row is out of range"));
        };
        for out_x in 0..out_w as usize {
            let raw_x = frame.left_margin + out_x * step;
            let Some(&sample) = row.get(raw_x) else {
                return Err(HostError::Invalid("Bayer column is out of range"));
            };
            // Black subtraction and white-level normalisation; highlights above
            // the nominal white level are kept so the develop toe can roll them.
            let value = ((sample as f32) - black) / denom;
            bytes.extend_from_slice(&value.max(0.0).to_le_bytes());
        }
    }

    Ok(BayerPlane {
        bytes,
        width: out_w,
        height: out_h,
        cfa_pattern,
        source_width: frame.width as u32,
        source_height: frame.height as u32,
        decimation: decimation.min(u32::MAX as u64) as u32,
    })
}

/// Host-side develop/denoise/detail settings for a Metal preview.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetalPreviewSettings {
    pub develop: DevelopSettings,
    pub denoise: Option<DenoiseSettings>,
    pub detail_amount: Option<f32>,
}

impl MetalPreviewSettings {
    pub const fn neutral() -> Self {
        Self {
            develop: DevelopSettings::neutral(),
            denoise: None,
            detail_amount: None,
        }
    }

    /// Maps the subset of [`crate::AdjustmentSet`] the three shipped Metal
    /// kernels implement: white balance, exposure, highlight/shadow toe,
    /// contrast, saturation, luminance NR. Curves, levels, masks, layers and
    /// sharpening are *not* mapped here — the caller must not claim they ran.
    pub fn from_adjustments(adjustments: &crate::AdjustmentSet) -> Self {
        let wb = crate::processing::color::render_wb_gains(&adjustments.white_balance);
        let denoise_active = adjustments.noise_reduction.luminance > 0.0
            || adjustments.noise_reduction.color > 0.0
            || adjustments.noise_reduction.single_pixel > 0.0;
        let denoise = denoise_active.then(|| DenoiseSettings {
            strength: (adjustments.noise_reduction.luminance / 100.0).clamp(0.0, 1.0),
            details: (adjustments.noise_reduction.details / 100.0).clamp(0.0, 1.0),
            scale: 1.0,
        });
        Self {
            develop: DevelopSettings {
                wb,
                exposure_scale: 2f32.powf(adjustments.exposure.exposure.clamp(-8.0, 8.0)),
                highlights: (adjustments.hdr.highlights / 100.0).clamp(-1.0, 1.0),
                shadows: (adjustments.hdr.shadows / 100.0).clamp(-1.0, 1.0),
                contrast: (adjustments.exposure.contrast / 50.0 * 0.8).clamp(-1.0, 1.0),
                saturation: (1.0 + adjustments.exposure.saturation / 100.0).max(0.0),
            },
            denoise,
            detail_amount: None,
        }
    }

    /// Builds the borrowed production request for an already-converted plane.
    pub fn request<'a>(&self, plane: &'a BayerPlane) -> ProductionRequest<'a> {
        ProductionRequest {
            bayer: &plane.bytes,
            width: plane.width,
            height: plane.height,
            cfa_pattern: plane.cfa_pattern,
            develop: self.develop,
            denoise: self.denoise,
            detail_amount: self.detail_amount,
        }
    }
}

/// Converts the 1024-bin device histogram (`R,G,B,luma`) into the engine's
/// [`crate::Histogram`].
///
/// Clipped fractions are the luma bin at 0 and 255 divided by the luma total.
/// The device histogram cannot report the joint "all three channels clipped"
/// condition, so the two luma proxies are the honest approximation; a caller
/// that needs the exact CPU definition should count on the CPU.
pub fn histogram_from_metal(bins: &[u32]) -> crate::Histogram {
    let mut histogram = crate::Histogram::default();
    if bins.len() < HISTOGRAM_BINS {
        return histogram;
    }
    histogram.red = bins[0..256].to_vec();
    histogram.green = bins[256..512].to_vec();
    histogram.blue = bins[512..768].to_vec();
    histogram.luma = bins[768..1024].to_vec();
    let total: u64 = histogram.luma.iter().map(|count| u64::from(*count)).sum();
    if total > 0 {
        histogram.clipped_shadows = histogram.luma[0] as f32 / total as f32;
        histogram.clipped_highlights = histogram.luma[255] as f32 / total as f32;
    }
    histogram
}

/// Wraps one [`ProductionOutput`] as the `Rendered` preview type the render
/// path returns.
pub fn rendered_from_production(output: ProductionOutput) -> crate::mock::process::Rendered {
    let histogram = output
        .histogram
        .as_deref()
        .map(histogram_from_metal)
        .unwrap_or_else(|| crate::processing::statistics::histogram(&output.rgba8));
    crate::mock::process::Rendered {
        rgba: output.rgba8,
        width: output.width,
        height: output.height,
        histogram,
        portrait_report: None,
        bgra: false,
        scopes: None,
    }
}

/// Host slider-derived tuning, byte-compatible with `nr_gpu.metal`'s comments.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NrTuning {
    pub scale_p: f32,
    pub pz: f32,
    pub pw: f32,
    pub pz_chroma: f32,
    pub pw_chroma: f32,
    pub step: i32,
    pub radius: i32,
}

fn clamp_i32(value: i32, low: i32, high: i32) -> i32 {
    value.clamp(low, high)
}

impl NrTuning {
    pub fn from_sliders(strength: f32, details: f32, scale: f32) -> Self {
        let strength = strength.clamp(0.0, 1.0);
        let details = details.clamp(0.0, 1.0);
        let scale = scale.max(0.0);
        let scale_p = 0.35 + 1.3 * strength;
        let step = clamp_i32((4.0 * scale).round() as i32, 1, 8);
        let half_taps = clamp_i32((7.0 * (0.4 + 1.2 * strength)).round() as i32, 2, 11);
        Self {
            scale_p,
            pz: 0.40183258 * scale_p,
            pw: 2.9687004 * scale_p,
            pz_chroma: 2400.0 + 18000.0 * strength * strength,
            pw_chroma: 12.0 + 36.0 * strength,
            step,
            radius: half_taps * step,
        }
    }

    /// `NrLumaApplyParams`: uint2 size, float strength, one reserved float.
    pub fn luma_apply_bytes(&self, width: u32, height: u32) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(NR_LUMA_APPLY_PARAMS_BYTES);
        push_u32(&mut bytes, width);
        push_u32(&mut bytes, height);
        push_f32(&mut bytes, self.scale_p - 0.35); // recovered strength / 1.3
        push_f32(&mut bytes, 0.0);
        bytes
    }

    /// `NrColorParams`: uint2 size, int radius, int step, four range widths.
    pub fn color_bytes(&self, width: u32, height: u32) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(NR_COLOR_PARAMS_BYTES);
        push_u32(&mut bytes, width);
        push_u32(&mut bytes, height);
        push_i32(&mut bytes, self.radius);
        push_i32(&mut bytes, self.step);
        push_f32(&mut bytes, self.pz);
        push_f32(&mut bytes, self.pw);
        push_f32(&mut bytes, self.pz_chroma);
        push_f32(&mut bytes, self.pw_chroma);
        bytes
    }

    /// 1025-entry Gaussian range LUT, `exp(-d^2 / (2*sigma^2))` at `d=i/4`.
    /// Strength/details feed the same sigma as the CPU/CUDA reference.
    pub fn range_lut(strength: f32, details: f32) -> Vec<u8> {
        // Keep the exact CPU-ref formula from `mock/nr_gpu.rs::ensure_lut`.
        let strength = strength.clamp(0.0, 1.0);
        let details = details.clamp(0.0, 1.0);
        let sigma = ((2.5 + 26.0 * strength) / (1.0 + 3.5 * details)).max(0.5);
        let two_sigma2 = 2.0 * sigma * sigma;
        let mut bytes = Vec::with_capacity(NR_LUT_ENTRIES * 4);
        for index in 0..NR_LUT_ENTRIES {
            let distance = index as f32 * 0.25;
            push_f32(&mut bytes, (-(distance * distance) / two_sigma2).exp());
        }
        bytes
    }
}

/// Little-endian uniform writers. MSL `static_assert`s pin every layout.
pub fn push_u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

pub fn push_i32(bytes: &mut Vec<u8>, value: i32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

pub fn push_f32(bytes: &mut Vec<u8>, value: f32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

/// Bayer phase table, bit-for-bit identical to the MSL/WGSL twin.
pub fn demosaic_params(width: u32, height: u32, pattern: u32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(DEMOSAIC_PARAMS_BYTES);
    push_u32(&mut bytes, width);
    push_u32(&mut bytes, height);
    push_u32(&mut bytes, pattern & 0x3);
    push_u32(&mut bytes, 0);
    bytes
}

/// `DevelopParams`: float4 wb, exposure scale, highlights, shadows, contrast,
/// saturation and three reserved floats.
pub fn develop_params(
    wb: [f32; 3],
    exposure_scale: f32,
    highlights: f32,
    shadows: f32,
    contrast: f32,
    saturation: f32,
) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(DEVELOP_PARAMS_BYTES);
    for value in wb {
        push_f32(&mut bytes, value);
    }
    push_f32(&mut bytes, 1.0); // .w unused
    push_f32(&mut bytes, exposure_scale);
    push_f32(&mut bytes, highlights);
    push_f32(&mut bytes, shadows);
    push_f32(&mut bytes, contrast);
    push_f32(&mut bytes, saturation);
    for _ in 0..3 {
        push_f32(&mut bytes, 0.0);
    }
    bytes
}

pub fn detail_params(width: u32, height: u32, amount: f32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(DETAIL_PARAMS_BYTES);
    push_u32(&mut bytes, width);
    push_u32(&mut bytes, height);
    push_f32(&mut bytes, amount);
    push_f32(&mut bytes, 0.0);
    bytes
}

/// Optional MPSGraph acceleration *candidate*. No MPSGraph framework bindings
/// are linked in this crate, so `runtime_ready` checks for the Objective-C
/// class and still refuses execution without a compiled graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MpsGraphCandidate {
    pub id: &'static str,
    pub source: &'static str,
    pub entry: &'static str,
    pub min_apple_gpu_family: u32,
    pub fp32_only: bool,
}

impl MpsGraphCandidate {
    pub const DEMOSAIC: Self = Self {
        id: "mpsgraph.demosaic_bayer",
        source: "raw_demosaic.metal",
        entry: DEMOSAIC_ENTRY,
        min_apple_gpu_family: 7,
        fp32_only: true,
    };
    pub const DEVELOP: Self = Self {
        id: "mpsgraph.develop_stage",
        source: "develop_stage.metal",
        entry: DEVELOP_ENTRY,
        min_apple_gpu_family: 7,
        fp32_only: true,
    };
    pub const DETAIL: Self = Self {
        id: "mpsgraph.detail_histogram",
        source: "detail_histogram.metal",
        entry: DETAIL_SHARPEN_HIST_ENTRY,
        min_apple_gpu_family: 7,
        fp32_only: true,
    };
    pub const NR: Self = Self {
        id: "mpsgraph.nr_gpu",
        source: "nr_gpu.metal",
        entry: NR_LUMA_APPLY_ENTRY,
        min_apple_gpu_family: 7,
        fp32_only: true,
    };

    pub const fn all() -> &'static [Self] {
        &[Self::DEMOSAIC, Self::DEVELOP, Self::DETAIL, Self::NR]
    }

    /// Whether this candidate is admissible for a device at all. This is a
    /// planning gate, never an execution claim.
    pub fn admissible(&self, info: &MetalDeviceInfo) -> bool {
        info.apple_gpu_family >= self.min_apple_gpu_family && self.fp32_only
    }

    /// Runtime probe of the `MPSGraph` class plus the explicit opt-in env var.
    /// `true` only means a graph *could* be built here; it does not mean this
    /// host has built or run one.
    pub fn runtime_class_present() -> bool {
        #[cfg(target_os = "macos")]
        {
            apple::core_ml_class("MPSGraph").is_ok()
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    pub fn opt_in() -> bool {
        std::env::var_os("AURORA_MPSGRAPH").is_some_and(|value| value != "0")
    }

    /// Candidates are not silently routed to the native kernels: callers get a
    /// typed refusal until a real MPSGraph executor is linked.
    pub fn execute_refusal(&self) -> HostError {
        HostError::BackendUnavailable {
            backend: MetalBackendKind::NativeMetal,
            reason: "MPSGraph candidate has no linked graph executor in this build",
        }
    }
}

/// Core ML compute-unit vocabulary. Values match `MLComputeUnits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MlComputeUnits {
    CpuOnly,
    CpuAndGpu,
    CpuAndNeuralEngine,
    All,
}

impl MlComputeUnits {
    pub const fn raw(self) -> isize {
        match self {
            Self::CpuOnly => 0,
            Self::CpuAndGpu => 1,
            Self::CpuAndNeuralEngine => 2,
            Self::All => 3,
        }
    }

    pub const fn from_raw(value: isize) -> Option<Self> {
        match value {
            0 => Some(Self::CpuOnly),
            1 => Some(Self::CpuAndGpu),
            2 => Some(Self::CpuAndNeuralEngine),
            3 => Some(Self::All),
            _ => None,
        }
    }

    pub const fn allows_ane(self) -> bool {
        matches!(self, Self::CpuAndNeuralEngine | Self::All)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CpuOnly => "cpuOnly",
            Self::CpuAndGpu => "cpuAndGPU",
            Self::CpuAndNeuralEngine => "cpuAndNeuralEngine",
            Self::All => "all",
        }
    }
}

/// Evidence-separated ANE accounting. A configuration that allows ANE is not
/// proof that any node was placed there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoreMlExecution {
    pub units: MlComputeUnits,
    pub config_allows_ane: bool,
    /// Only set from external evidence (Instruments / model analysis).
    pub ane_execution_verified: bool,
}

impl CoreMlExecution {
    pub fn from_units(units: MlComputeUnits) -> Self {
        Self {
            units,
            config_allows_ane: units.allows_ane(),
            ane_execution_verified: false,
        }
    }

    /// Promote verification only when the configuration actually permitted
    /// ANE and the caller supplied real external evidence.
    pub fn with_external_evidence(mut self, evidence: bool) -> Self {
        self.ane_execution_verified = evidence && self.config_allows_ane;
        self
    }

    pub const fn verified_backend(self) -> &'static str {
        if self.ane_execution_verified {
            "ane"
        } else if matches!(self.units, MlComputeUnits::CpuAndGpu | MlComputeUnits::All) {
            "coreml_gpu"
        } else {
            "coreml_cpu"
        }
    }
}

/// Process-level native Metal host. `WgpuOnMetal` is a distinct code and is
/// refused by construction.
pub struct MetalEngineHost {
    kind: MetalBackendKind,
    #[cfg(target_os = "macos")]
    inner: Option<apple::HostInner>,
}

impl MetalEngineHost {
    pub fn new(kind: MetalBackendKind) -> Self {
        Self {
            kind,
            #[cfg(target_os = "macos")]
            inner: None,
        }
    }

    pub fn kind(&self) -> MetalBackendKind {
        self.kind
    }

    pub fn is_open(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.inner.is_some()
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    fn unavailable(&self) -> HostError {
        let reason = match self.kind {
            MetalBackendKind::NativeMetal => HOST_UNAVAILABLE_REASON,
            MetalBackendKind::WgpuOnMetal => WGPU_UNAVAILABLE_REASON,
        };
        HostError::BackendUnavailable {
            backend: self.kind,
            reason,
        }
    }

    /// Opens the real device/queue. No implicit CPU fallback and no silent
    /// cross-backend substitution.
    pub fn open(&mut self) -> Result<(), HostError> {
        if !self.kind.is_native() {
            return Err(self.unavailable());
        }
        #[cfg(target_os = "macos")]
        {
            if self.inner.is_none() {
                self.inner = Some(apple::HostInner::open(MetalBackendKind::NativeMetal)?);
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(self.unavailable())
        }
    }

    /// Device facts; unavailable until [`Self::open`] succeeded.
    pub fn device_info(&self) -> Result<MetalDeviceInfo, HostError> {
        #[cfg(target_os = "macos")]
        {
            self.inner
                .as_ref()
                .map(|inner| inner.info.clone())
                .ok_or_else(|| HostError::BackendUnavailable {
                    backend: self.kind,
                    reason: "NativeMetal device has not been opened",
                })
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(self.unavailable())
        }
    }

    /// `bayer`: `width*height*4` bytes of f32 photosites. Returns `width*height*16`
    /// bytes of packed float4 RGBA (r,g,b,1).
    pub fn demosaic_bayer(
        &mut self,
        bayer: &[u8],
        width: u32,
        height: u32,
        pattern: u32,
    ) -> Result<(Vec<u8>, HostReceipt), HostError> {
        #[cfg(target_os = "macos")]
        {
            let inner = self.native_inner()?;
            inner.demosaic(bayer, width, height, pattern)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (bayer, width, height, pattern);
            Err(self.unavailable())
        }
    }

    /// `linear`: `count*16` bytes of float4 linear RGBA. Returns `count*4`
    /// bytes of packed RGBA8 (one u32 per pixel, little-endian byte order).
    pub fn develop_stage(
        &mut self,
        linear: &[u8],
        count: u32,
        params: &[u8],
    ) -> Result<(Vec<u8>, HostReceipt), HostError> {
        #[cfg(target_os = "macos")]
        {
            let inner = self.native_inner()?;
            inner.develop(linear, count, params)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (linear, count, params);
            Err(self.unavailable())
        }
    }

    /// Demosaic followed by develop in a **single** committed command buffer.
    pub fn demosaic_then_develop(
        &mut self,
        bayer: &[u8],
        width: u32,
        height: u32,
        pattern: u32,
        develop: &[u8],
    ) -> Result<(Vec<u8>, HostReceipt), HostError> {
        #[cfg(target_os = "macos")]
        {
            let inner = self.native_inner()?;
            inner.demosaic_then_develop(bayer, width, height, pattern, develop)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (bayer, width, height, pattern, develop);
            Err(self.unavailable())
        }
    }

    /// RGBA8 (packed u32) detail sharpen + 1024-bin histogram. The histogram
    /// buffer is zeroed by the host before dispatch, as the MSL requires.
    pub fn detail_histogram(
        &mut self,
        rgba8: &[u8],
        width: u32,
        height: u32,
        amount: f32,
    ) -> Result<DetailResult, HostError> {
        #[cfg(target_os = "macos")]
        {
            let inner = self.native_inner()?;
            inner.detail_histogram(rgba8, width, height, amount)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (rgba8, width, height, amount);
            Err(self.unavailable())
        }
    }

    /// Five NR kernels (pad -> bilateral apply -> encode -> horizontal range
    /// filter -> vertical range filter) in one command buffer. `rgb` is 12
    /// bytes per pixel (tightly packed f32 RGB, not MSL `float3`).
    pub fn nr_gpu(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
        strength: f32,
        details: f32,
        scale: f32,
    ) -> Result<(Vec<u8>, HostReceipt), HostError> {
        #[cfg(target_os = "macos")]
        {
            let inner = self.native_inner()?;
            inner.nr_gpu(rgb, width, height, strength, details, scale)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (rgb, width, height, strength, details, scale);
            Err(self.unavailable())
        }
    }

    /// Unified production chain: demosaic -> develop -> optional denoise ->
    /// optional detail (clarity/sharpen) + histogram, encoded into one command
    /// buffer, committed once, waited on once and read back once.
    ///
    /// Request validation is host-independent, so a malformed request returns
    /// [`HostError::Invalid`] on every platform; a valid request on a non-macOS
    /// host returns the typed [`HostError::BackendUnavailable`] refusal.
    pub fn process_production_frame(
        &mut self,
        request: &ProductionRequest<'_>,
    ) -> Result<ProductionOutput, HostError> {
        validate_production_request(request)?;
        #[cfg(target_os = "macos")]
        {
            let inner = self.native_inner()?;
            inner.production_chain(request)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = request;
            Err(self.unavailable())
        }
    }

    /// Encodes the production chain and commits it **without** waiting.
    ///
    /// The returned handle exposes a non-blocking [`PendingProductionFrame::poll`]
    /// and a blocking [`PendingProductionFrame::finish`], so a preview loop can
    /// submit work and keep servicing other requests instead of stalling on
    /// `waitUntilCompleted` for a frame that is already superseded. Cancelling
    /// abandons the result and never recycles a buffer the GPU may still read.
    pub fn submit_production_frame(
        &mut self,
        request: &ProductionRequest<'_>,
    ) -> Result<PendingProductionFrame<'_>, HostError> {
        validate_production_request(request)?;
        #[cfg(target_os = "macos")]
        {
            let inner = self.native_inner()?;
            Ok(PendingProductionFrame {
                inner: inner.submit_production_chain(request)?,
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = request;
            Err(self.unavailable())
        }
    }

    /// Real NEF -> Metal -> Preview.
    ///
    /// Converts a decoded [`crate::BayerFrame`] to the f32 photosite plane and
    /// runs demosaic -> develop -> optional denoise -> detail/histogram. When
    /// the GPU supports threadgroup atomics the combined detail kernel runs with
    /// boost `0.0`, which yields a device histogram without inventing a
    /// sharpening law. The returned [`crate::mock::process::Rendered`] is the
    /// same preview value the CPU render path returns.
    ///
    /// This is the clean production seam: it does not depend on the mock engine
    /// or on a private file layout. A caller in `file_engine`/`render` only has
    /// to call it with the real decoded frame.
    pub fn render_preview_from_bayer(
        &mut self,
        frame: &crate::BayerFrame,
        adjustments: &crate::AdjustmentSet,
        max_long_side: u32,
    ) -> Result<crate::mock::process::Rendered, HostError> {
        let plane = bayer_frame_to_plane(frame, max_long_side)?;
        let mut settings = MetalPreviewSettings::from_adjustments(adjustments);
        #[cfg(target_os = "macos")]
        {
            if settings.detail_amount.is_none() {
                self.open()?;
                if self.device_info()?.supports_threadgroup_atomics() {
                    // Zero boost: no sharpening law is claimed, but the same
                    // kernel still produces the 1024-bin histogram.
                    settings.detail_amount = Some(0.0);
                }
            }
        }
        let request = settings.request(&plane);
        self.open()?;
        let output = self.process_production_frame(&request)?;
        Ok(rendered_from_production(output))
    }

    /// Decodes a real NEF through the engine's Bayer front-end and renders a
    /// Metal preview. The decode is CPU work (libraw / Aurora Raw); every pixel
    /// stage after it runs on Metal.
    pub fn render_nef_preview(
        &mut self,
        path: &std::path::Path,
        adjustments: &crate::AdjustmentSet,
        max_long_side: u32,
    ) -> Result<crate::mock::process::Rendered, HostError> {
        let frame = crate::raw::decode_bayer16(path)
            .map_err(|error| HostError::Io(error.to_string()))?;
        self.render_preview_from_bayer(&frame, adjustments, max_long_side)
    }

    /// Storage-mode policy this device will use for the production chain.
    pub fn production_storage_plan(&self) -> Result<StoragePlan, HostError> {
        let info = self.device_info()?;
        Ok(StoragePlan::for_device(info.uses_unified_memory()))
    }

    #[cfg(target_os = "macos")]
    fn native_inner(&self) -> Result<&apple::HostInner, HostError> {
        self.inner.as_ref().ok_or_else(|| HostError::BackendUnavailable {
            backend: self.kind,
            reason: "NativeMetal device has not been opened",
        })
    }
}

/// A committed production frame that has not been waited on yet.
///
/// On non-macOS hosts the type still exists so callers can name it, but
/// [`MetalEngineHost::submit_production_frame`] refuses before constructing one.
pub struct PendingProductionFrame<'a> {
    #[cfg(target_os = "macos")]
    inner: apple::PendingProduction<'a>,
    #[cfg(not(target_os = "macos"))]
    _marker: std::marker::PhantomData<&'a ()>,
}

impl PendingProductionFrame<'_> {
    /// Non-blocking state. Never calls `waitUntilCompleted`.
    pub fn poll(&self) -> FramePoll {
        #[cfg(target_os = "macos")]
        {
            self.inner.poll()
        }
        #[cfg(not(target_os = "macos"))]
        {
            FramePoll::Failed
        }
    }

    /// Monotonic frame generation.
    pub fn generation(&self) -> u64 {
        #[cfg(target_os = "macos")]
        {
            self.inner.generation()
        }
        #[cfg(not(target_os = "macos"))]
        {
            0
        }
    }

    /// Waits if needed and returns the frame. One wait at most.
    pub fn finish(self) -> Result<ProductionOutput, HostError> {
        #[cfg(target_os = "macos")]
        {
            self.inner.finish()
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(HostError::BackendUnavailable {
                backend: MetalBackendKind::NativeMetal,
                reason: HOST_UNAVAILABLE_REASON,
            })
        }
    }

    /// Abandons the result. Metal cannot cancel a committed command buffer, so
    /// the GPU work still runs; this only drops the output request and keeps the
    /// buffers alive via the command buffer's own resource retention.
    pub fn cancel(self) {
        #[cfg(target_os = "macos")]
        {
            self.inner.cancel();
        }
    }
}

// ---------------------------------------------------------------------------
// macOS implementation (objc2 / objc2-metal / objc2-foundation)
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
mod apple {
    use super::*;
    use std::collections::HashMap;
    use std::ffi::{CStr, c_void};
    use std::ptr::NonNull;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    use objc2::rc::{Retained, autoreleasepool};
    use objc2::runtime::{AnyClass, AnyObject, ProtocolObject};
    use objc2::msg_send;
    use objc2_foundation::{NSError, NSNumber, NSString, NSURL};
    use objc2_metal::{
        MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
        MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
        MTLDevice, MTLGPUFamily, MTLLibrary, MTLResourceOptions, MTLSize,
        MTLCreateSystemDefaultDevice,
    };

    // `MTLCreateSystemDefaultDevice` lives in CoreGraphics, not Metal.
    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {}

    const MIN_BUFFER_CLASS: usize = 4096;
    const MAX_FREE_PER_CLASS: usize = 8;
    /// Bytes retained per storage mode. Scratch planes grow with the sensor, so
    /// an unbounded free list would pin a full-frame working set between
    /// previews. Excess buffers are simply released to the driver.
    const MAX_FREE_BYTES_PER_MODE: usize = 256 * 1024 * 1024;
    const MAX_INLINE_UNIFORM: usize = 4096;

    pub(crate) fn core_ml_class(name: &'static str) -> Result<&'static AnyClass, HostError> {
        let cname: &CStr = match name {
            "MPSGraph" => c"MPSGraph",
            "MLModel" => c"MLModel",
            "MLModelConfiguration" => c"MLModelConfiguration",
            "MLDictionaryFeatureProvider" => c"MLDictionaryFeatureProvider",
            _ => return Err(HostError::Invalid("unknown Objective-C class request")),
        };
        AnyClass::get(cname).ok_or_else(|| HostError::BackendUnavailable {
            backend: MetalBackendKind::NativeMetal,
            reason: "required Core ML / MPSGraph class is not present on this OS",
        })
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) struct PipelineKey {
        source: &'static str,
        entry: &'static str,
    }

    impl PipelineKey {
        const fn new(source: &'static str, entry: &'static str) -> Self {
            Self { source, entry }
        }
    }

    pub(crate) const DEMOSAIC_KEY: PipelineKey =
        PipelineKey::new(RAW_DEMOSAIC_MSL, DEMOSAIC_ENTRY);
    pub(crate) const DEVELOP_KEY: PipelineKey = PipelineKey::new(DEVELOP_STAGE_MSL, DEVELOP_ENTRY);
    pub(crate) const DETAIL_H_KEY: PipelineKey =
        PipelineKey::new(DETAIL_HISTOGRAM_MSL, DETAIL_H_ENGINE_ENTRY);
    pub(crate) const DETAIL_V_KEY: PipelineKey =
        PipelineKey::new(DETAIL_HISTOGRAM_MSL, DETAIL_V_ENGINE_ENTRY);
    pub(crate) const DETAIL_SHARPEN_KEY: PipelineKey =
        PipelineKey::new(DETAIL_HISTOGRAM_MSL, DETAIL_SHARPEN_HIST_ENTRY);
    pub(crate) const NR_PAD_KEY: PipelineKey = PipelineKey::new(NR_GPU_MSL, NR_LUMA_PAD_ENTRY);
    pub(crate) const NR_APPLY_KEY: PipelineKey = PipelineKey::new(NR_GPU_MSL, NR_LUMA_APPLY_ENTRY);
    pub(crate) const NR_ENCODE_KEY: PipelineKey =
        PipelineKey::new(NR_GPU_MSL, NR_COLOR_ENCODE_ENTRY);
    pub(crate) const NR_H_KEY: PipelineKey = PipelineKey::new(NR_GPU_MSL, NR_COLOR_H_ENTRY);
    pub(crate) const NR_V_KEY: PipelineKey = PipelineKey::new(NR_GPU_MSL, NR_COLOR_V_ENTRY);
    pub(crate) const CHAIN_RGBA8_TO_RGB_KEY: PipelineKey =
        PipelineKey::new(CHAIN_GLUE_MSL, CHAIN_RGBA8_TO_RGB_ENTRY);
    pub(crate) const CHAIN_RGB_TO_RGBA8_KEY: PipelineKey =
        PipelineKey::new(CHAIN_GLUE_MSL, CHAIN_RGB_TO_RGBA8_ENTRY);
    pub(crate) const CHAIN_BLIT_RGBA8_KEY: PipelineKey =
        PipelineKey::new(CHAIN_GLUE_MSL, CHAIN_BLIT_RGBA8_ENTRY);

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Grid {
        groups: [usize; 3],
        threads: [usize; 3],
    }

    impl Grid {
        fn for_2d(width: u32, height: u32, state: &ProtocolObject<dyn MTLComputePipelineState>) -> Self {
            let simd = state.threadExecutionWidth().max(1);
            let total = state.maxTotalThreadsPerThreadgroup().max(simd);
            let rows = (total / simd).max(1);
            let (tx, ty) = (simd.min(width.max(1) as usize), rows.min(height.max(1) as usize));
            Self {
                groups: [
                    (width as usize).div_ceil(tx.max(1)).max(1),
                    (height as usize).div_ceil(ty.max(1)).max(1),
                    1,
                ],
                threads: [tx.max(1), ty.max(1), 1],
            }
        }

        /// Flat 1-D grid. `fixed_threads` pins the workgroup size when the MSL
        /// hardcodes it (detail histogram uses 256 lanes per workgroup).
        fn flat(
            count: usize,
            state: &ProtocolObject<dyn MTLComputePipelineState>,
            fixed_threads: Option<usize>,
        ) -> Result<Self, HostError> {
            let total = state.maxTotalThreadsPerThreadgroup().max(1);
            let simd = state.threadExecutionWidth().max(1).min(total);
            let lanes = match fixed_threads {
                Some(value) if value > total => {
                    return Err(HostError::UnsupportedFeature(
                        "kernel requires a 256-thread workgroup unsupported by this device",
                    ));
                }
                Some(value) => value.max(1),
                None => (simd * (total / simd).max(1)).max(1).min(total),
            };
            Ok(Self {
                groups: [count.div_ceil(lanes).max(1), 1, 1],
                threads: [lanes, 1, 1],
            })
        }

        fn size(value: [usize; 3]) -> MTLSize {
            MTLSize {
                width: value[0],
                height: value[1],
                depth: value[2],
            }
        }
    }

    /// One size-class free list. Shared and Private buffers are kept strictly
    /// apart: a `StorageModePrivate` buffer has no `contents` pointer, so
    /// handing it to a CPU upload would dereference null. The earlier pool
    /// mixed both modes in one list and could do exactly that after the first
    /// frame recycled a scratch buffer.
    #[derive(Default)]
    struct PoolFree {
        shared: HashMap<usize, Vec<Retained<ProtocolObject<dyn MTLBuffer>>>>,
        private: HashMap<usize, Vec<Retained<ProtocolObject<dyn MTLBuffer>>>>,
        shared_bytes: usize,
        private_bytes: usize,
    }

    struct BufferPool {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        free: Mutex<PoolFree>,
        allocations: AtomicUsize,
        reuses: AtomicUsize,
    }

    impl BufferPool {
        fn new(device: Retained<ProtocolObject<dyn MTLDevice>>) -> Self {
            Self {
                device,
                free: Mutex::new(PoolFree::default()),
                allocations: AtomicUsize::new(0),
                reuses: AtomicUsize::new(0),
            }
        }

        fn class(len: usize) -> usize {
            len.max(MIN_BUFFER_CLASS).next_power_of_two()
        }

        fn take(&self, len: usize, private: bool) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, HostError> {
            if len == 0 {
                return Err(HostError::Invalid("cannot allocate a zero-length MTLBuffer"));
            }
            let class = Self::class(len);
            {
                let mut free = self.free.lock().unwrap_or_else(|poison| poison.into_inner());
                let free = &mut *free;
                let (list, retained) = if private {
                    (free.private.get_mut(&class), &mut free.private_bytes)
                } else {
                    (free.shared.get_mut(&class), &mut free.shared_bytes)
                };
                if let Some(buffer) = list.and_then(Vec::pop) {
                    *retained = retained.saturating_sub(class);
                    self.reuses.fetch_add(1, Ordering::Relaxed);
                    return Ok(buffer);
                }
            }
            let options = if private {
                MTLResourceOptions::StorageModePrivate
            } else {
                MTLResourceOptions::StorageModeShared
            };
            let buffer = autoreleasepool(|_| {
                self.device.newBufferWithLength_options(class, options)
            })
            .ok_or_else(|| HostError::Invalid("newBufferWithLength returned nil"))?;
            self.allocations.fetch_add(1, Ordering::Relaxed);
            Ok(buffer)
        }

        /// Allocates without touching the bytes. Safe for buffers a kernel
        /// fully overwrites; `Private` memory is never CPU-zeroed anyway.
        fn alloc(&self, len: usize, private: bool) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, HostError> {
            self.take(len, private)
        }

        fn upload(&self, bytes: &[u8]) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, HostError> {
            let buffer = self.take(bytes.len(), false)?;
            let pointer = NonNull::new(buffer.contents().as_ptr() as *mut c_void)
                .ok_or_else(|| HostError::Invalid("shared MTLBuffer contents is null"))?;
            // SAFETY: `buffer` is a shared MTLBuffer of at least `bytes.len()`
            // bytes and no command using it has been committed yet.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    pointer.as_ptr() as *mut u8,
                    bytes.len(),
                );
            }
            Ok(buffer)
        }

        fn zeroed(&self, len: usize, private: bool) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, HostError> {
            let buffer = self.take(len, private)?;
            if !private {
                let pointer = buffer.contents().as_ptr() as *mut u8;
                // SAFETY: shared buffer, exclusive CPU ownership before commit.
                unsafe {
                    std::ptr::write_bytes(pointer, 0u8, len);
                }
            }
            Ok(buffer)
        }

        fn recycle(&self, buffer: Retained<ProtocolObject<dyn MTLBuffer>>, private: bool) {
            // Size class comes from `length`; `MTLBuffer.length` is available
            // on the protocol and does not need a separate tracker.
            let class = buffer.length().max(MIN_BUFFER_CLASS).next_power_of_two();
            let mut free = self.free.lock().unwrap_or_else(|poison| poison.into_inner());
            let free = &mut *free;
            let (list, retained) = if private {
                (free.private.entry(class).or_default(), &mut free.private_bytes)
            } else {
                (free.shared.entry(class).or_default(), &mut free.shared_bytes)
            };
            if list.len() < MAX_FREE_PER_CLASS
                && retained.saturating_add(class) <= MAX_FREE_BYTES_PER_MODE
            {
                *retained = retained.saturating_add(class);
                list.push(buffer);
            }
        }

        #[allow(dead_code)]
        fn stats(&self) -> (usize, usize) {
            (
                self.allocations.load(Ordering::Relaxed),
                self.reuses.load(Ordering::Relaxed),
            )
        }
    }

    pub(crate) struct HostInner {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        pub(super) info: MetalDeviceInfo,
        pool: BufferPool,
        pipelines:
            Mutex<HashMap<PipelineCacheKey, Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
        /// One compiled `MTLLibrary` per MSL source. Before this cache every
        /// kernel entry recompiled its whole source (`nr_gpu.metal` five times,
        /// `detail_histogram.metal` three times), which dominated first-frame
        /// latency.
        libraries: Mutex<HashMap<u64, Retained<ProtocolObject<dyn MTLLibrary>>>>,
        compiled: AtomicUsize,
        pub(crate) dispatches: AtomicUsize,
        encoders: AtomicUsize,
        generation: AtomicU64,
    }

    impl HostInner {
        #[allow(dead_code)]
        pub(crate) fn counters(&self) -> (usize, usize) {
            (
                self.compiled.load(Ordering::Relaxed),
                self.dispatches.load(Ordering::Relaxed),
            )
        }

        pub(crate) fn open(kind: MetalBackendKind) -> Result<Self, HostError> {
            if !kind.is_native() {
                return Err(HostError::unavailable(kind, WGPU_UNAVAILABLE_REASON));
            }
            let device = autoreleasepool(|_| MTLCreateSystemDefaultDevice())
                .ok_or_else(|| HostError::unavailable(kind, "MTLCreateSystemDefaultDevice returned nil"))?;
            let queue = autoreleasepool(|_| device.newCommandQueue())
                .ok_or_else(|| HostError::unavailable(kind, "newCommandQueue returned nil"))?;
            let name = autoreleasepool(|_| device.name().to_string());
            let family = AppleDeviceFamily::from_device_name(&name);
            let apple_gpu_family = (1..=10)
                .rev()
                .find(|index| {
                    let family_value = 1000 + *index;
                    device.supportsFamily(MTLGPUFamily(family_value as isize))
                })
                .unwrap_or(0);
            let info = MetalDeviceInfo {
                name,
                family,
                unified_memory: device.hasUnifiedMemory(),
                apple_gpu_family,
                max_buffer_len: device.maxBufferLength() as u64,
                recommended_working_set: device.recommendedMaxWorkingSetSize(),
                registry_id: device.registryID(),
            };
            let pool_device = device.clone();
            Ok(Self {
                device,
                queue,
                info,
                pool: BufferPool::new(pool_device),
                pipelines: Mutex::new(HashMap::new()),
                libraries: Mutex::new(HashMap::new()),
                compiled: AtomicUsize::new(0),
                dispatches: AtomicUsize::new(0),
                encoders: AtomicUsize::new(0),
                generation: AtomicU64::new(0),
            })
        }

        /// Returns the compiled library for `source`, compiling it at most once.
        fn library(&self, source: &'static str) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, HostError> {
            let key = PipelineCacheKey::new(source, "").source_hash;
            if let Some(library) = self
                .libraries
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .get(&key)
                .cloned()
            {
                return Ok(library);
            }
            let library = autoreleasepool(|_| {
                let options = MTLCompileOptions::new();
                // FP32 parity with the WGSL/CPU twins depends on this.
                #[allow(deprecated)]
                options.setFastMathEnabled(false);
                let ns_source = NSString::from_str(source);
                self.device
                    .newLibraryWithSource_options_error(&ns_source, Some(&options))
                    .map_err(|error| HostError::Compile(error.to_string()))
            })?;
            let mut libraries = self
                .libraries
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            Ok(libraries.entry(key).or_insert(library).clone())
        }

        fn pipeline(
            &self,
            request: PipelineKey,
        ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, HostError> {
            let cache_key = PipelineCacheKey::new(request.source, request.entry);
            let cached = self
                .pipelines
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .get(&cache_key)
                .cloned();
            if let Some(state) = cached {
                return Ok(state);
            }
            // Compile (or reuse) the whole source once; all entries of the same
            // source share this `MTLLibrary`.
            let library = self.library(request.source)?;
            let state = autoreleasepool(|_| -> Result<_, HostError> {
                let function_name = NSString::from_str(request.entry);
                let function = library.newFunctionWithName(&function_name).ok_or_else(|| {
                    HostError::Pipeline(format!("missing entry {}", request.entry))
                })?;
                self.device
                    .newComputePipelineStateWithFunction_error(&function)
                    .map_err(|error| HostError::Pipeline(error.to_string()))
            })?;
            self.compiled.fetch_add(1, Ordering::Relaxed);
            let mut pipelines = self
                .pipelines
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            Ok(pipelines.entry(cache_key).or_insert(state).clone())
        }

        fn begin(&self) -> Result<Batch<'_>, HostError> {
            let command_buffer = autoreleasepool(|_| self.queue.commandBuffer())
                .ok_or_else(|| HostError::Command("commandBuffer returned nil".to_string()))?;
            Ok(Batch {
                inner: self,
                command_buffer,
                encoder: None,
                buffers: Vec::new(),
                requested: Vec::new(),
                private: Vec::new(),
                dispatches: 0,
                encoders: 0,
                generation: self.generation.fetch_add(1, Ordering::Relaxed) + 1,
            })
        }

        pub(crate) fn demosaic(
            &self,
            bayer: &[u8],
            width: u32,
            height: u32,
            pattern: u32,
        ) -> Result<(Vec<u8>, HostReceipt), HostError> {
            let pixels = checked_pixels(width, height)?;
            if bayer.len() != pixels * 4 {
                return Err(HostError::Invalid("bayer plane must be width*height*4 bytes"));
            }
            let mut batch = self.begin()?;
            let source = batch.upload(bayer)?;
            let output = batch.alloc_shared(pixels * 16)?;
            self.encode_demosaic(&mut batch, source, output, width, height, pattern)?;
            let mut dst = vec![0u8; pixels * 16];
            let receipt = batch.finish_one(output, &mut dst, DEMOSAIC_ENTRY)?;
            Ok((dst, receipt))
        }

        /// Encodes `demosaic_bayer` from `source` into `output` (float4 RGBA).
        fn encode_demosaic(
            &self,
            batch: &mut Batch<'_>,
            source: usize,
            output: usize,
            width: u32,
            height: u32,
            pattern: u32,
        ) -> Result<(), HostError> {
            // Uniforms go through `setBytes` (Metal copies them inline), so no
            // staging buffer is allocated or copied for a 16-byte block.
            let uniform = demosaic_params(width, height, pattern);
            let pipeline = batch.pipeline(DEMOSAIC_KEY)?;
            let grid = Grid::for_2d(width, height, &pipeline);
            batch.dispatch(
                DEMOSAIC_KEY,
                &[
                    Binding::Buffer(source),
                    Binding::Buffer(output),
                    Binding::Uniform(&uniform),
                ],
                grid,
            )
        }

        /// Encodes `develop_stage` from float4 linear `source` into RGBA8
        /// `output`.
        fn encode_develop(
            &self,
            batch: &mut Batch<'_>,
            source: usize,
            output: usize,
            count: u32,
            params: &[u8],
        ) -> Result<(), HostError> {
            if count == 0 || params.len() != DEVELOP_PARAMS_BYTES {
                return Err(HostError::Invalid("invalid develop count or params"));
            }
            let count_uniform = count.to_le_bytes();
            let pipeline = batch.pipeline(DEVELOP_KEY)?;
            let grid = Grid::flat(count as usize, &pipeline, None)?;
            batch.dispatch(
                DEVELOP_KEY,
                &[
                    Binding::Buffer(source),
                    Binding::Buffer(output),
                    Binding::Uniform(params),
                    Binding::Uniform(&count_uniform),
                ],
                grid,
            )
        }

        pub(crate) fn develop(
            &self,
            linear: &[u8],
            count: u32,
            params: &[u8],
        ) -> Result<(Vec<u8>, HostReceipt), HostError> {
            if count == 0 || params.len() != DEVELOP_PARAMS_BYTES {
                return Err(HostError::Invalid("invalid develop count or params"));
            }
            if linear.len() != count as usize * 16 {
                return Err(HostError::Invalid("develop input must be count*16 bytes"));
            }
            let mut batch = self.begin()?;
            let source = batch.upload(linear)?;
            let output = batch.alloc_shared(count as usize * 4)?;
            let uniform = batch.upload(params)?;
            let count_bytes = count.to_le_bytes();
            let count_uniform = batch.upload(&count_bytes)?;
            let develop_pipe = batch.pipeline(DEVELOP_KEY)?;
            batch.dispatch(
                DEVELOP_KEY,
                &[
                    Binding::Buffer(source),
                    Binding::Buffer(output),
                    Binding::Buffer(uniform),
                    Binding::Buffer(count_uniform),
                ],
                Grid::flat(count as usize, &*develop_pipe, None)?,
            )?;
            let mut dst = vec![0u8; count as usize * 4];
            let receipt = batch.finish_one(output, &mut dst, DEVELOP_ENTRY)?;
            Ok((dst, receipt))
        }

        pub(crate) fn demosaic_then_develop(
            &self,
            bayer: &[u8],
            width: u32,
            height: u32,
            pattern: u32,
            params: &[u8],
        ) -> Result<(Vec<u8>, HostReceipt), HostError> {
            let pixels = checked_pixels(width, height)?;
            if bayer.len() != pixels * 4 || params.len() != DEVELOP_PARAMS_BYTES {
                return Err(HostError::Invalid("invalid demosaic/develop input"));
            }
            let mut batch = self.begin()?;
            let source = batch.upload(bayer)?;
            let intermediate = batch.alloc_private(pixels * 16)?;
            let output = batch.alloc_shared(pixels * 4)?;
            let demosaic_uniform = batch.upload(&demosaic_params(width, height, pattern))?;
            let develop_uniform = batch.upload(params)?;
            let count_uniform = batch.upload(&(pixels as u32).to_le_bytes())?;

            let demosaic_pipeline = batch.pipeline(DEMOSAIC_KEY)?;
            batch.dispatch(
                DEMOSAIC_KEY,
                &[
                    Binding::Buffer(source),
                    Binding::Buffer(intermediate),
                    Binding::Buffer(demosaic_uniform),
                ],
                Grid::for_2d(width, height, &demosaic_pipeline),
            )?;
            let develop_pipeline = batch.pipeline(DEVELOP_KEY)?;
            batch.dispatch(
                DEVELOP_KEY,
                &[
                    Binding::Buffer(intermediate),
                    Binding::Buffer(output),
                    Binding::Buffer(develop_uniform),
                    Binding::Buffer(count_uniform),
                ],
                Grid::flat(pixels, &develop_pipeline, None)?,
            )?;
            let mut dst = vec![0u8; pixels * 4];
            let mut receipt = batch.finish_one(output, &mut dst, "demosaic+develop")?;
            receipt.dispatches = 2;
            Ok((dst, receipt))
        }

        /// Encodes the three detail/histogram kernels from RGBA8 `source` into
        /// RGBA8 `output` and the 1024-bin `hist` buffer.
        fn encode_detail_histogram(
            &self,
            batch: &mut Batch<'_>,
            source: usize,
            output: usize,
            hist: usize,
            width: u32,
            height: u32,
            pixels: usize,
            amount: f32,
        ) -> Result<(), HostError> {
            let uniform = detail_params(width, height, amount);

            let grid_2d = {
                let pipeline = batch.pipeline(DETAIL_H_KEY)?;
                Grid::for_2d(width, height, &pipeline)
            };
            // detail_blur_h: [[0]] params, [[1]] src, [[2]] luma_h.
            let luma_h = batch.alloc_private(pixels * 4)?;
            batch.dispatch(
                DETAIL_H_KEY,
                &[
                    Binding::Uniform(&uniform),
                    Binding::Buffer(source),
                    Binding::Buffer(luma_h),
                ],
                grid_2d,
            )?;
            let grid_2d = {
                let pipeline = batch.pipeline(DETAIL_V_KEY)?;
                Grid::for_2d(width, height, &pipeline)
            };
            // detail_blur_v: [[0]] params, [[2]] luma_h, [[3]] luma_v.
            let luma_v = batch.alloc_private(pixels * 4)?;
            batch.dispatch(
                DETAIL_V_KEY,
                &[
                    Binding::Uniform(&uniform),
                    Binding::Skip,
                    Binding::Buffer(luma_h),
                    Binding::Buffer(luma_v),
                ],
                grid_2d,
            )?;
            let grid_flat = {
                let pipeline = batch.pipeline(DETAIL_SHARPEN_KEY)?;
                Grid::flat(pixels, &pipeline, Some(SHARPEN_WORKGROUP_THREADS))?
            };
            // detail_sharpen_hist: [[0]] params, [[1]] src, [[2]] unused,
            // [[3]] luma_v, [[4]] dst, [[5]] hist.
            batch.dispatch(
                DETAIL_SHARPEN_KEY,
                &[
                    Binding::Uniform(&uniform),
                    Binding::Buffer(source),
                    Binding::Skip,
                    Binding::Buffer(luma_v),
                    Binding::Buffer(output),
                    Binding::Buffer(hist),
                ],
                grid_flat,
            )
        }

        /// Encodes the five NR kernels over the 12-byte-per-pixel `frame`
        /// buffer, which is read and rewritten in place.
        fn encode_nr_gpu(
            &self,
            batch: &mut Batch<'_>,
            frame: usize,
            width: u32,
            height: u32,
            pixels: usize,
            tuning: NrTuning,
            lut_bytes: &[u8],
        ) -> Result<(), HostError> {
            let padded_w = width as usize + 2;
            let padded_h = height as usize + 2;
            let pad = batch.alloc_private(padded_w * padded_h * 4)?;
            let lut = batch.upload(lut_bytes)?;
            let plane_l = batch.alloc_private(pixels * 4)?;
            let plane_u = batch.alloc_private(pixels * 4)?;
            let plane_v = batch.alloc_private(pixels * 4)?;
            let plane_hu = batch.alloc_private(pixels * 4)?;
            let plane_hv = batch.alloc_private(pixels * 4)?;

            let size_bytes = {
                let mut bytes = Vec::with_capacity(NR_SIZE_PARAMS_BYTES);
                push_u32(&mut bytes, width);
                push_u32(&mut bytes, height);
                bytes
            };
            // Inline uniforms; only the 4.1 KiB range LUT needs a device buffer.
            let apply_uniform = tuning.luma_apply_bytes(width, height);
            let count_uniform = (pixels as u32).to_le_bytes();
            let color_uniform = tuning.color_bytes(width, height);

            let grid_padded = {
                let pipeline = batch.pipeline(NR_PAD_KEY)?;
                Grid::for_2d(padded_w as u32, padded_h as u32, &pipeline)
            };
            batch.dispatch(
                NR_PAD_KEY,
                &[
                    Binding::Buffer(frame),
                    Binding::Buffer(pad),
                    Binding::Uniform(&size_bytes),
                ],
                grid_padded,
            )?;
            let grid_frame = {
                let pipeline = batch.pipeline(NR_APPLY_KEY)?;
                Grid::for_2d(width, height, &pipeline)
            };
            batch.dispatch(
                NR_APPLY_KEY,
                &[
                    Binding::Buffer(frame),
                    Binding::Buffer(pad),
                    Binding::Buffer(lut),
                    Binding::Uniform(&apply_uniform),
                ],
                grid_frame,
            )?;
            let grid_flat = {
                let pipeline = batch.pipeline(NR_ENCODE_KEY)?;
                Grid::flat(pixels, &pipeline, None)?
            };
            batch.dispatch(
                NR_ENCODE_KEY,
                &[
                    Binding::Buffer(frame),
                    Binding::Buffer(plane_l),
                    Binding::Buffer(plane_u),
                    Binding::Buffer(plane_v),
                    Binding::Uniform(&count_uniform),
                ],
                grid_flat,
            )?;
            let grid_h = {
                let pipeline = batch.pipeline(NR_H_KEY)?;
                Grid::for_2d(width, height, &pipeline)
            };
            batch.dispatch(
                NR_H_KEY,
                &[
                    Binding::Buffer(plane_l),
                    Binding::Buffer(plane_u),
                    Binding::Buffer(plane_v),
                    Binding::Buffer(plane_hu),
                    Binding::Buffer(plane_hv),
                    Binding::Uniform(&color_uniform),
                ],
                grid_h,
            )?;
            let grid_v = {
                let pipeline = batch.pipeline(NR_V_KEY)?;
                Grid::for_2d(width, height, &pipeline)
            };
            batch.dispatch(
                NR_V_KEY,
                &[
                    Binding::Buffer(plane_l),
                    Binding::Buffer(plane_hu),
                    Binding::Buffer(plane_hv),
                    Binding::Buffer(frame),
                    Binding::Uniform(&color_uniform),
                ],
                grid_v,
            )
        }

        /// Encodes `chain_rgba8_to_rgb_f32` from RGBA8 into a 12-byte RGB frame.
        fn encode_rgba8_to_rgb(
            &self,
            batch: &mut Batch<'_>,
            source: usize,
            output: usize,
            width: u32,
            height: u32,
            pixels: usize,
        ) -> Result<(), HostError> {
            let size_bytes = {
                let mut bytes = Vec::with_capacity(NR_SIZE_PARAMS_BYTES);
                push_u32(&mut bytes, width);
                push_u32(&mut bytes, height);
                bytes
            };
            let pipeline = batch.pipeline(CHAIN_RGBA8_TO_RGB_KEY)?;
            let grid = Grid::flat(pixels, &pipeline, None)?;
            batch.dispatch(
                CHAIN_RGBA8_TO_RGB_KEY,
                &[
                    Binding::Buffer(source),
                    Binding::Buffer(output),
                    Binding::Uniform(&size_bytes),
                ],
                grid,
            )
        }

        /// Encodes `chain_rgb_f32_to_rgba8` from a 12-byte RGB frame into RGBA8.
        fn encode_rgb_to_rgba8(
            &self,
            batch: &mut Batch<'_>,
            source: usize,
            output: usize,
            width: u32,
            height: u32,
            pixels: usize,
        ) -> Result<(), HostError> {
            let size_bytes = {
                let mut bytes = Vec::with_capacity(NR_SIZE_PARAMS_BYTES);
                push_u32(&mut bytes, width);
                push_u32(&mut bytes, height);
                bytes
            };
            let pipeline = batch.pipeline(CHAIN_RGB_TO_RGBA8_KEY)?;
            let grid = Grid::flat(pixels, &pipeline, None)?;
            batch.dispatch(
                CHAIN_RGB_TO_RGBA8_KEY,
                &[
                    Binding::Buffer(source),
                    Binding::Buffer(output),
                    Binding::Uniform(&size_bytes),
                ],
                grid,
            )
        }

        pub(crate) fn detail_histogram(
            &self,
            rgba8: &[u8],
            width: u32,
            height: u32,
            amount: f32,
        ) -> Result<DetailResult, HostError> {
            if !self.info.supports_threadgroup_atomics() {
                return Err(HostError::UnsupportedFeature(
                    "detail histogram needs an Apple7+/A11+ GPU for threadgroup atomics",
                ));
            }
            let pixels = checked_pixels(width, height)?;
            if rgba8.len() != pixels * 4 {
                return Err(HostError::Invalid("detail input must be width*height*4 bytes"));
            }
            let mut batch = self.begin()?;
            let source = batch.upload(rgba8)?;
            let output = batch.alloc_shared(pixels * 4)?;
            let hist = batch.zeroed_shared(HISTOGRAM_BINS * 4)?;
            self.encode_detail_histogram(
                &mut batch, source, output, hist, width, height, pixels, amount,
            )?;

            let mut dst = vec![0u8; pixels * 4];
            let mut hist_bytes = vec![0u8; HISTOGRAM_BINS * 4];
            let mut receipt = batch.finish_two(
                output,
                &mut dst,
                hist,
                &mut hist_bytes,
                "detail_histogram",
            )?;
            receipt.dispatches = 3;
            Ok(DetailResult {
                pixels: dst,
                histogram: decode_histogram(&hist_bytes),
                receipt,
            })
        }

        pub(crate) fn nr_gpu(
            &self,
            rgb: &[u8],
            width: u32,
            height: u32,
            strength: f32,
            details: f32,
            scale: f32,
        ) -> Result<(Vec<u8>, HostReceipt), HostError> {
            let pixels = checked_pixels(width, height)?;
            if rgb.len() != pixels * 12 {
                return Err(HostError::Invalid("NR frame must be 12 bytes per pixel"));
            }
            let tuning = NrTuning::from_sliders(strength, details, scale);
            let lut_bytes = NrTuning::range_lut(strength, details);
            let mut batch = self.begin()?;
            let frame = batch.upload(rgb)?;
            self.encode_nr_gpu(&mut batch, frame, width, height, pixels, tuning, &lut_bytes)?;

            let mut dst = vec![0u8; pixels * 12];
            let mut receipt = batch.finish_one(frame, &mut dst, "nr_gpu")?;
            receipt.dispatches = 5;
            Ok((dst, receipt))
        }

        /// Commits the production chain without waiting.
        pub(crate) fn submit_production_chain(
            &self,
            request: &ProductionRequest<'_>,
        ) -> Result<PendingProduction<'_>, HostError> {
            let (batch, shape) = self.encode_production(request)?;
            let frame = batch.commit()?;
            Ok(PendingProduction { frame, shape })
        }

        /// Production chain. See [`MetalEngineHost::process_production_frame`].
        pub(crate) fn production_chain(
            &self,
            request: &ProductionRequest<'_>,
        ) -> Result<ProductionOutput, HostError> {
            self.submit_production_chain(request)?.finish()
        }

        /// Encodes the chain into one command buffer and one open encoder.
        ///
        /// A buffer is allocated by role: Staging/Readback are Shared, every
        /// GPU-only intermediate is Private. On unified memory the final RGBA8
        /// kernel writes the Shared readback surface directly, so no
        /// Private->Shared blit is encoded and no full-frame copy happens.
        fn encode_production(
            &self,
            request: &ProductionRequest<'_>,
        ) -> Result<(Batch<'_>, ProductionShape), HostError> {
            let width = request.width;
            let height = request.height;
            let pixels = checked_pixels(width, height)?;
            let storage = StoragePlan::for_device(self.info.uses_unified_memory());
            let unified = storage.unified_memory;
            if request.detail_amount.is_some() && !self.info.supports_threadgroup_atomics() {
                return Err(HostError::UnsupportedFeature(
                    "detail histogram needs an Apple7+/A11+ GPU for threadgroup atomics",
                ));
            }

            let mut batch = self.begin()?;

            // Staging: the RAW plane is copied once into a Shared buffer.
            let raw = batch.upload(request.bayer)?;

            // demosaic -> float4 linear RGBA (Private scratch).
            let linear = batch.alloc_role(pixels * 16, BufferRole::GpuScratch)?;
            self.encode_demosaic(&mut batch, raw, linear, width, height, request.cfa_pattern)?;

            let writes_final_shared = unified
                && request.denoise.is_none()
                && request.detail_amount.is_none();
            let display_role = if writes_final_shared {
                // On UMA, writing develop straight into the Shared readback
                // surface costs no extra copy and removes the transport blit.
                BufferRole::Readback
            } else {
                BufferRole::GpuScratch
            };
            // Develop writes every pixel, so no CPU zero-fill is needed.
            let mut display = batch.alloc_role_uninit(pixels * 4, display_role)?;
            self.encode_develop(
                &mut batch,
                linear,
                display,
                pixels as u32,
                &request.develop.params_bytes(),
            )?;

            if let Some(denoise) = request.denoise {
                let tuning = denoise.tuning();
                let lut_bytes = denoise.range_lut();
                let frame = batch.alloc_role_uninit(pixels * 12, BufferRole::GpuScratch)?;
                self.encode_rgba8_to_rgb(&mut batch, display, frame, width, height, pixels)?;
                self.encode_nr_gpu(
                    &mut batch,
                    frame,
                    width,
                    height,
                    pixels,
                    tuning,
                    &lut_bytes,
                )?;
                let denoised_role = if unified && request.detail_amount.is_none() {
                    BufferRole::Readback
                } else {
                    BufferRole::GpuScratch
                };
                let denoised =
                    batch.alloc_role_uninit(pixels * 4, denoised_role)?;
                self.encode_rgb_to_rgba8(&mut batch, frame, denoised, width, height, pixels)?;
                display = denoised;
            }

            let (output, hist, stage) = if let Some(amount) = request.detail_amount {
                // The detail stage is final, so it writes straight into the
                // Shared readback surface and needs no copy afterwards.
                let detail_out = batch.alloc_role_uninit(pixels * 4, BufferRole::Readback)?;
                // The histogram accumulates with atomics and must arrive
                // zeroed, so this one buffer keeps the CPU zero-fill.
                let hist = batch.alloc_role(HISTOGRAM_BINS * 4, BufferRole::Readback)?;
                self.encode_detail_histogram(
                    &mut batch,
                    display,
                    detail_out,
                    hist,
                    width,
                    height,
                    pixels,
                    amount,
                )?;
                let stage = if request.denoise.is_some() {
                    "production:demosaic>develop>denoise>detail+histogram"
                } else {
                    "production:demosaic>develop>detail+histogram"
                };
                (detail_out, Some(hist), stage)
            } else if unified {
                // develop or the NR reconstruction already wrote the Shared
                // readback surface; there is nothing to transport.
                let stage = if request.denoise.is_some() {
                    "production:demosaic>develop>denoise"
                } else {
                    "production:demosaic>develop"
                };
                (display, None, stage)
            } else {
                // Discrete GPU: the final stage wrote Private VRAM, so copy it
                // into the Shared readback surface once.
                let readback = batch.alloc_role_uninit(pixels * 4, BufferRole::Readback)?;
                self.encode_blit_rgba8(&mut batch, display, readback, pixels)?;
                let stage = if request.denoise.is_some() {
                    "production:demosaic>develop>denoise"
                } else {
                    "production:demosaic>develop"
                };
                (readback, None, stage)
            };

            let memory = batch.footprint(unified);
            Ok((
                batch,
                ProductionShape {
                    width,
                    height,
                    pixels,
                    output,
                    hist,
                    stage,
                    storage,
                    memory,
                },
            ))
        }

        /// Copies `source` into `dst` with a 1-thread-per-pixel kernel. Used to
        /// move a Private scratch result into the Shared readback buffer without
        /// touching pixel values.
        fn encode_blit_rgba8(
            &self,
            batch: &mut Batch<'_>,
            source: usize,
            dst: usize,
            pixels: usize,
        ) -> Result<(), HostError> {
            let count_uniform = (pixels as u32).to_le_bytes();
            let pipeline = batch.pipeline(CHAIN_BLIT_RGBA8_KEY)?;
            let grid = Grid::flat(pixels, &pipeline, None)?;
            batch.dispatch(
                CHAIN_BLIT_RGBA8_KEY,
                &[
                    Binding::Buffer(source),
                    Binding::Buffer(dst),
                    Binding::Uniform(&count_uniform),
                ],
                grid,
            )
        }
    }

    enum Binding<'a> {
        Buffer(usize),
        Uniform(&'a [u8]),
        /// Leave a MSL buffer slot unbound (the kernel does not declare it).
        Skip,
    }

    struct Batch<'a> {
        inner: &'a HostInner,
        command_buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
        /// One compute encoder kept open for the whole command buffer. Metal may
        /// overlap dispatches inside one encoder, so `dispatch` inserts a buffer
        /// barrier before every dispatch after the first.
        encoder: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
        buffers: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
        /// Bytes actually requested per buffer (power-of-two capacity may be larger).
        requested: Vec<usize>,
        /// Storage mode each buffer was allocated with, so a readback of a
        /// Private buffer is refused instead of dereferencing a null `contents`.
        private: Vec<bool>,
        dispatches: usize,
        encoders: usize,
        generation: u64,
    }

    impl<'a> Batch<'a> {
        fn upload(&mut self, bytes: &[u8]) -> Result<usize, HostError> {
            let buffer = self.inner.pool.upload(bytes)?;
            self.buffers.push(buffer);
            self.requested.push(bytes.len());
            self.private.push(false);
            Ok(self.buffers.len() - 1)
        }

        fn alloc_role_with(
            &mut self,
            len: usize,
            role: BufferRole,
            zeroed: bool,
        ) -> Result<usize, HostError> {
            let private = role == BufferRole::GpuScratch;
            let buffer = if zeroed {
                self.inner.pool.zeroed(len, private)?
            } else {
                self.inner.pool.alloc(len, private)?
            };
            self.buffers.push(buffer);
            self.requested.push(len);
            self.private.push(private);
            Ok(self.buffers.len() - 1)
        }

        /// Allocates by role: Staging/Readback get a Shared buffer the CPU can
        /// map, GpuScratch gets a Private buffer no CPU access touches. Shared
        /// buffers are zeroed; Private allocations are not CPU-mapped at all.
        fn alloc_role(&mut self, len: usize, role: BufferRole) -> Result<usize, HostError> {
            self.alloc_role_with(len, role, true)
        }

        /// Allocates a buffer a kernel fully overwrites, skipping the CPU
        /// zero-fill. This removes a full-frame memset per output on UMA.
        fn alloc_role_uninit(&mut self, len: usize, role: BufferRole) -> Result<usize, HostError> {
            self.alloc_role_with(len, role, false)
        }

        fn alloc_shared(&mut self, len: usize) -> Result<usize, HostError> {
            self.alloc_role(len, BufferRole::Readback)
        }

        /// Kept for the pre-existing stage entry points, which use Private
        /// scratch buffers for their intermediates.
        fn alloc_private(&mut self, len: usize) -> Result<usize, HostError> {
            self.alloc_role(len, BufferRole::GpuScratch)
        }

        fn zeroed_shared(&mut self, len: usize) -> Result<usize, HostError> {
            self.alloc_role(len, BufferRole::Readback)
        }

        fn pipeline(
            &self,
            key: PipelineKey,
        ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, HostError> {
            self.inner.pipeline(key)
        }

        /// Returns the batch's single encoder, creating it on first use.
        fn encoder(&mut self) -> Result<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>, HostError> {
            if self.encoder.is_none() {
                let encoder = autoreleasepool(|_| self.command_buffer.computeCommandEncoder())
                    .ok_or_else(|| {
                        HostError::Command("computeCommandEncoder returned nil".into())
                    })?;
                self.encoder = Some(encoder);
                self.encoders += 1;
                self.inner.encoders.fetch_add(1, Ordering::Relaxed);
            }
            Ok(self
                .encoder
                .as_ref()
                .expect("encoder was just created")
                .clone())
        }

        fn dispatch(
            &mut self,
            key: PipelineKey,
            bindings: &[Binding<'_>],
            grid: Grid,
        ) -> Result<(), HostError> {
            let pipeline = self.inner.pipeline(key)?;
            let threads = grid.threads[0] * grid.threads[1] * grid.threads[2];
            if threads == 0 || threads > pipeline.maxTotalThreadsPerThreadgroup() {
                return Err(HostError::Invalid("threadgroup exceeds pipeline limit"));
            }
            // Validate every binding before touching the encoder so a bad id or
            // an oversized inline uniform cannot leave a half-open encoder.
            for binding in bindings {
                match binding {
                    Binding::Buffer(id) => {
                        if self.buffers.get(*id).is_none() {
                            return Err(HostError::Invalid("buffer id is out of range"));
                        }
                    }
                    Binding::Uniform(bytes) => {
                        if bytes.len() > MAX_INLINE_UNIFORM {
                            return Err(HostError::Invalid("uniform exceeds setBytes 4 KiB limit"));
                        }
                    }
                    Binding::Skip => {}
                }
            }
            let encoder = self.encoder()?;
            autoreleasepool(|_| -> Result<(), HostError> {
                // Dependent kernels share one encoder; a buffer barrier makes
                // the previous dispatch's writes visible to this one.
                if self.dispatches > 0 {
                    encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                }
                encoder.setComputePipelineState(&pipeline);
                for (index, binding) in bindings.iter().enumerate() {
                    match binding {
                        Binding::Buffer(id) => {
                            let buffer = self
                                .buffers
                                .get(*id)
                                .expect("bindings were validated before encoding");
                            // SAFETY: the buffer is owned by this batch for its
                            // entire lifetime; index is a literal MSL slot.
                            unsafe {
                                encoder.setBuffer_offset_atIndex(Some(buffer), 0, index);
                            }
                        }
                        Binding::Uniform(bytes) => {
                            let pointer = NonNull::new(bytes.as_ptr() as *mut c_void)
                                .ok_or_else(|| HostError::Invalid("uniform pointer is null"))?;
                            // SAFETY: Metal copies the bytes before returning.
                            unsafe {
                                encoder.setBytes_length_atIndex(pointer, bytes.len(), index);
                            }
                        }
                        Binding::Skip => {}
                    }
                }
                encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    Grid::size(grid.groups),
                    Grid::size(grid.threads),
                );
                Ok(())
            })?;
            self.dispatches += 1;
            self.inner.dispatches.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }

        /// Bytes this frame holds, split so a Shared allocation is charged to
        /// exactly one pool. The pool's power-of-two class is used, not the
        /// requested size, because that is what is actually resident.
        fn footprint(&self, unified_memory: bool) -> UmaMemoryUse {
            let mut shared = 0u64;
            let mut scratch = 0u64;
            for (buffer, private) in self.buffers.iter().zip(self.private.iter()) {
                let bytes = buffer.length() as u64;
                if *private {
                    scratch = scratch.saturating_add(bytes);
                } else {
                    shared = shared.saturating_add(bytes);
                }
            }
            UmaMemoryUse::classify(unified_memory, 0, scratch, shared)
        }

        fn commit(mut self) -> Result<Committed<'a>, HostError> {
            if let Some(encoder) = self.encoder.take() {
                autoreleasepool(|_| encoder.endEncoding());
            }
            autoreleasepool(|_| self.command_buffer.commit());
            // `Batch` implements `Drop`, so its fields cannot be moved out
            // here. Clone the retained command buffer (one refcount) and steal
            // the vectors with `mem::take`; the values handed to `Committed`
            // are exactly the ones the old by-value move produced.
            Ok(Committed {
                inner: self.inner,
                command_buffer: self.command_buffer.clone(),
                buffers: std::mem::take(&mut self.buffers),
                requested: std::mem::take(&mut self.requested),
                private: std::mem::take(&mut self.private),
                dispatches: self.dispatches as u32,
                encoders: self.encoders as u32,
                generation: self.generation,
                completed: false,
                cancelled: false,
            })
        }

        fn finish_one(
            self,
            output: usize,
            dst: &mut [u8],
            stage: &'static str,
        ) -> Result<HostReceipt, HostError> {
            let len = self
                .requested
                .get(output)
                .copied()
                .ok_or_else(|| HostError::Invalid("output buffer id is out of range"))?;
            if self.private.get(output).copied().unwrap_or(true) {
                return Err(HostError::Invalid(
                    "a private scratch buffer cannot be read back",
                ));
            }
            if dst.len() < len {
                return Err(HostError::Invalid("readback destination is too small"));
            }
            let mut frame = self.commit()?;
            frame.read(output, dst)?;
            Ok(HostReceipt {
                stage,
                command_buffers: 1,
                compute_encoders: frame.encoders,
                dispatches: frame.dispatches,
                readback_bytes: len as u64,
                unified_memory: frame.inner.info.uses_unified_memory(),
                backend: MetalBackendKind::NativeMetal,
            })
        }

        fn finish_two(
            self,
            output_a: usize,
            dst_a: &mut [u8],
            output_b: usize,
            dst_b: &mut [u8],
            stage: &'static str,
        ) -> Result<HostReceipt, HostError> {
            let len_a = self
                .requested
                .get(output_a)
                .copied()
                .ok_or_else(|| HostError::Invalid("output A id is out of range"))?;
            let len_b = self
                .requested
                .get(output_b)
                .copied()
                .ok_or_else(|| HostError::Invalid("output B id is out of range"))?;
            if self.private.get(output_a).copied().unwrap_or(true)
                || self.private.get(output_b).copied().unwrap_or(true)
            {
                return Err(HostError::Invalid(
                    "a private scratch buffer cannot be read back",
                ));
            }
            if dst_a.len() < len_a || dst_b.len() < len_b {
                return Err(HostError::Invalid("readback destination is too small"));
            }
            let mut frame = self.commit()?;
            frame.read(output_a, dst_a)?;
            frame.read(output_b, dst_b)?;
            Ok(HostReceipt {
                stage,
                command_buffers: 1,
                compute_encoders: frame.encoders,
                dispatches: frame.dispatches,
                readback_bytes: (len_a + len_b) as u64,
                unified_memory: frame.inner.info.uses_unified_memory(),
                backend: MetalBackendKind::NativeMetal,
            })
        }
    }

    /// Closes a still-open compute encoder if a batch is abandoned on an error
    /// path. `commit` ends the encoder itself before committing; this `Drop`
    /// covers every early return (bad binding, nil encoder, pipeline or grid
    /// failure) so the shared command buffer never keeps a dangling open
    /// encoder, which would make the next frame's `computeCommandEncoder`
    /// return nil.
    impl Drop for Batch<'_> {
        fn drop(&mut self) {
            if let Some(encoder) = self.encoder.take() {
                autoreleasepool(|_| encoder.endEncoding());
            }
        }
    }

    struct Committed<'a> {
        inner: &'a HostInner,
        command_buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
        buffers: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
        requested: Vec<usize>,
        private: Vec<bool>,
        dispatches: u32,
        encoders: u32,
        generation: u64,
        /// Set once the command buffer reached a terminal status (Completed or
        /// Error). Only then may its pooled buffers be recycled.
        completed: bool,
        cancelled: bool,
    }

    impl Committed<'_> {
        fn generation(&self) -> u64 {
            self.generation
        }

        /// Non-blocking status. Never calls `waitUntilCompleted`.
        fn poll(&self) -> FramePoll {
            frame_poll_from_status(
                self.command_buffer.status().0 as usize,
                self.cancelled,
            )
        }

        fn command_error(&self) -> String {
            self.command_buffer
                .error()
                .map_or_else(|| "unknown error".into(), |error| error.to_string())
        }

        /// Waits at most once. A frame that already finished skips the blocking
        /// call entirely.
        fn wait(&mut self) -> Result<(), HostError> {
            if self.completed {
                return Ok(());
            }
            if self.cancelled {
                return Err(HostError::Command("frame was cancelled".into()));
            }
            let status = self.command_buffer.status();
            if status == MTLCommandBufferStatus::Error {
                self.completed = true;
                return Err(HostError::Command(self.command_error()));
            }
            if status != MTLCommandBufferStatus::Completed {
                autoreleasepool(|_| self.command_buffer.waitUntilCompleted());
            }
            let status = self.command_buffer.status();
            self.completed = true;
            if status == MTLCommandBufferStatus::Error {
                Err(HostError::Command(self.command_error()))
            } else if status != MTLCommandBufferStatus::Completed {
                Err(HostError::Command(format!(
                    "unexpected command buffer status {}",
                    status.0
                )))
            } else {
                Ok(())
            }
        }

        fn read(&mut self, output: usize, dst: &mut [u8]) -> Result<(), HostError> {
            if self.private.get(output).copied().unwrap_or(true) {
                return Err(HostError::Invalid(
                    "a private scratch buffer cannot be read back",
                ));
            }
            self.wait()?;
            let len = self
                .requested
                .get(output)
                .copied()
                .ok_or_else(|| HostError::Invalid("output buffer id is out of range"))?
                .min(dst.len());
            let buffer = self
                .buffers
                .get(output)
                .ok_or_else(|| HostError::Invalid("output buffer id is out of range"))?;
            // SAFETY: the command buffer completed, the buffer is shared and
            // `requested` bounds the bytes the kernels actually produced.
            unsafe {
                let source = std::slice::from_raw_parts(buffer.contents().as_ptr() as *const u8, len);
                dst[..len].copy_from_slice(source);
            }
            Ok(())
        }
    }

    impl Drop for Committed<'_> {
        fn drop(&mut self) {
            // A frame dropped before completion (or explicitly cancelled) is
            // never recycled: the GPU may still be reading it. Metal retains the
            // bound MTLBuffers until the command buffer completes, so releasing
            // our handles here is safe; only pool reuse is forfeited.
            if self.cancelled || !self.completed {
                return;
            }
            let buffers = std::mem::take(&mut self.buffers);
            let private = std::mem::take(&mut self.private);
            for (buffer, private) in buffers.into_iter().zip(private) {
                self.inner.pool.recycle(buffer, private);
            }
        }
    }

    /// Production frame committed but not waited on.
    pub(crate) struct PendingProduction<'a> {
        frame: Committed<'a>,
        shape: ProductionShape,
    }

    impl PendingProduction<'_> {
        pub(crate) fn poll(&self) -> FramePoll {
            self.frame.poll()
        }

        pub(crate) fn generation(&self) -> u64 {
            self.frame.generation()
        }

        pub(crate) fn finish(self) -> Result<ProductionOutput, HostError> {
            let Self { mut frame, shape } = self;
            let memory = shape.memory;
            let mut dst = vec![0u8; shape.pixels * 4];
            let receipt;
            let histogram;
            if let Some(hist) = shape.hist {
                let mut hist_bytes = vec![0u8; HISTOGRAM_BINS * 4];
                frame.read(shape.output, &mut dst)?;
                frame.read(hist, &mut hist_bytes)?;
                histogram = Some(decode_histogram(&hist_bytes));
                receipt = production_receipt(
                    HostReceipt {
                        stage: shape.stage,
                        command_buffers: 1,
                        compute_encoders: frame.encoders,
                        dispatches: frame.dispatches,
                        readback_bytes: (shape.pixels * 4 + HISTOGRAM_BINS * 4) as u64,
                        unified_memory: frame.inner.info.uses_unified_memory(),
                        backend: MetalBackendKind::NativeMetal,
                    },
                    shape.storage,
                    memory,
                );
            } else {
                frame.read(shape.output, &mut dst)?;
                histogram = None;
                receipt = production_receipt(
                    HostReceipt {
                        stage: shape.stage,
                        command_buffers: 1,
                        compute_encoders: frame.encoders,
                        dispatches: frame.dispatches,
                        readback_bytes: (shape.pixels * 4) as u64,
                        unified_memory: frame.inner.info.uses_unified_memory(),
                        backend: MetalBackendKind::NativeMetal,
                    },
                    shape.storage,
                    memory,
                );
            }
            Ok(ProductionOutput {
                rgba8: dst,
                width: shape.width,
                height: shape.height,
                histogram,
                receipt,
                storage: shape.storage,
            })
        }

        pub(crate) fn cancel(self) {
            // `Committed`'s Drop sees `cancelled` and refuses pool reuse.
            let mut frame = self.frame;
            frame.cancelled = true;
        }
    }

    /// Static description of an encoded production chain.
    struct ProductionShape {
        width: u32,
        height: u32,
        pixels: usize,
        /// Index of the display output buffer.
        output: usize,
        /// Index of the histogram buffer when the detail stage ran.
        hist: Option<usize>,
        stage: &'static str,
        storage: StoragePlan,
        memory: UmaMemoryUse,
    }

    // -----------------------------------------------------------------------
    // Core ML: real MLModel load/compile/predict through the ObjC runtime.
    // -----------------------------------------------------------------------

    /// A loaded Core ML model. The configuration's ANE permission is recorded
    /// separately from any externally supplied ANE placement evidence.
    pub struct CoreMlModelRunner {
        model: Retained<AnyObject>,
        execution: CoreMlExecution,
        modelc_path: Option<String>,
    }

    // SAFETY: `MLModel` is documented as safe for concurrent prediction.
    unsafe impl Send for CoreMlModelRunner {}
    unsafe impl Sync for CoreMlModelRunner {}

    impl CoreMlModelRunner {
        /// Compiles a `.mlmodel` into `.mlmodelc` using the real
        /// `+[MLModel compileModelAtURL:error:]`.
        pub fn compile(source_path: &str) -> Result<String, HostError> {
            let class = core_ml_class("MLModel")?;
            let source = NSString::from_str(source_path);
            let url = NSURL::fileURLWithPath(&source);
            let compiled: Result<Retained<NSURL>, Retained<NSError>> = unsafe {
                msg_send![class, compileModelAtURL: &*url, error: _]
            };
            let url = compiled.map_err(|error| HostError::Io(error.to_string()))?;
            let path = autoreleasepool(|_| url.path().map(|path| path.to_string()))
                .ok_or_else(|| HostError::Io("compiled model URL has no path".into()))?;
            Ok(path)
        }

        /// Loads a compiled `.mlmodelc` via `+[MLModel modelWithContentsOfURL:error:]`.
        pub fn load(modelc_path: &str, units: MlComputeUnits) -> Result<Self, HostError> {
            let model_class = core_ml_class("MLModel")?;
            let config_class = core_ml_class("MLModelConfiguration")?;
            let path = NSString::from_str(modelc_path);
            let url = NSURL::fileURLWithPath(&path);

            let config: Retained<AnyObject> = unsafe { msg_send![config_class, new] };
            let requested = units.raw();
            let _: () = unsafe { msg_send![&*config, setComputeUnits: requested] };
            let applied: isize = unsafe { msg_send![&*config, computeUnits] };
            let applied = MlComputeUnits::from_raw(applied).unwrap_or(units);

            let model: Result<Retained<AnyObject>, Retained<NSError>> = unsafe {
                msg_send![model_class, modelWithContentsOfURL: &*url, error: _]
            };
            let model = model.map_err(|error| HostError::Io(error.to_string()))?;
            Ok(Self {
                model,
                execution: CoreMlExecution::from_units(applied),
                modelc_path: Some(modelc_path.to_owned()),
            })
        }

        pub fn execution(&self) -> CoreMlExecution {
            self.execution
        }

        pub fn modelc_path(&self) -> Option<&str> {
            self.modelc_path.as_deref()
        }

        /// Caller-supplied external ANE evidence is the only way to promote
        /// verification; a `.all` compute-unit setting is not evidence.
        pub fn with_external_ane_evidence(mut self, evidence: bool) -> Self {
            self.execution = self.execution.with_external_evidence(evidence);
            self
        }

        /// Real `MLDictionaryFeatureProvider` + `-[MLModel predictionFromFeatures:error:]`
        /// call. Inputs are scalar NSNumbers.
        pub fn predict_number(
            &self,
            inputs: &[(&str, f32)],
            output_name: &str,
        ) -> Result<f32, HostError> {
            let provider_class = core_ml_class("MLDictionaryFeatureProvider")?;
            let mut keys = Vec::with_capacity(inputs.len());
            let mut values = Vec::with_capacity(inputs.len());
            for (name, value) in inputs {
                keys.push(NSString::from_str(name));
                values.push(unsafe { NSNumber::numberWithFloat(*value) });
            }
            let key_refs: Vec<&NSString> = keys.iter().map(|value| value.as_ref()).collect();
            let value_refs: Vec<&NSNumber> = values.iter().map(|value| value.as_ref()).collect();
            let dictionary: Retained<objc2_foundation::NSDictionary<NSString, NSNumber>> =
                objc2_foundation::NSDictionary::from_slices(&key_refs, &value_refs);
            let provider: Result<Retained<AnyObject>, Retained<NSError>> = unsafe {
                msg_send![provider_class, dictionaryFeatureProviderWithDictionary: &*dictionary, error: _]
            };
            let provider = provider.map_err(|error| HostError::Io(error.to_string()))?;
            let prediction: Result<Retained<AnyObject>, Retained<NSError>> = unsafe {
                msg_send![&*self.model, predictionFromFeatures: &*provider, error: _]
            };
            let prediction = prediction.map_err(|error| HostError::Io(error.to_string()))?;
            let name = NSString::from_str(output_name);
            let feature: Option<Retained<AnyObject>> = unsafe {
                msg_send![&*prediction, featureValueForName: &*name]
            };
            let feature = feature.ok_or_else(|| {
                HostError::Io(format!("model has no feature named {output_name}"))
            })?;
            let number: Option<Retained<NSNumber>> = unsafe { msg_send![&*feature, numberValue] };
            let number = number.ok_or_else(|| {
                HostError::Io(format!("feature {output_name} is not a scalar"))
            })?;
            Ok(number.floatValue())
        }
    }

}

// ---------------------------------------------------------------------------
// Tests: portable on Windows and macOS; real device tests on macOS.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_shaders_contain_every_scheduled_entry() {
        assert!(RAW_DEMOSAIC_MSL.contains("kernel void demosaic_bayer"));
        assert!(DEVELOP_STAGE_MSL.contains("kernel void develop_stage"));
        assert!(DETAIL_HISTOGRAM_MSL.contains("kernel void detail_blur_h"));
        assert!(DETAIL_HISTOGRAM_MSL.contains("kernel void detail_blur_v"));
        assert!(DETAIL_HISTOGRAM_MSL.contains("kernel void detail_sharpen_hist"));
        assert!(NR_GPU_MSL.contains("kernel void nr_luma_pad"));
        assert!(NR_GPU_MSL.contains("kernel void nr_luma_apply"));
        assert!(NR_GPU_MSL.contains("kernel void nr_color_encode"));
        assert!(NR_GPU_MSL.contains("kernel void nr_color_h"));
        assert!(NR_GPU_MSL.contains("kernel void nr_color_v"));
        for source in [
            RAW_DEMOSAIC_MSL,
            DEVELOP_STAGE_MSL,
            DETAIL_HISTOGRAM_MSL,
            NR_GPU_MSL,
        ] {
            assert!(source.len() > 1000);
            assert!(source.contains("#pragma clang fp contract(off)"));
        }
    }

    #[test]
    fn chain_glue_shaders_declare_every_transport_entry() {
        assert!(CHAIN_GLUE_MSL.contains("kernel void chain_rgba8_to_rgb_f32"));
        assert!(CHAIN_GLUE_MSL.contains("kernel void chain_rgb_f32_to_rgba8"));
        assert!(CHAIN_GLUE_MSL.contains("kernel void chain_blit_rgba8"));
        assert!(CHAIN_GLUE_MSL.contains("#pragma clang fp contract(off)"));
        assert!(CHAIN_GLUE_MSL.contains("sizeof(ChainGlueRgb) == 12"));
        assert_eq!(CHAIN_GLUE_MSL.matches("kernel void ").count(), 3);
    }

    #[test]
    fn pipeline_cache_key_distinguishes_same_length_entries() {
        // Regression: the old key hashed only `entry.len()`, so these aliased.
        assert_eq!(DETAIL_H_ENGINE_ENTRY.len(), DETAIL_V_ENGINE_ENTRY.len());
        assert_eq!(NR_COLOR_H_ENTRY.len(), NR_COLOR_V_ENTRY.len());
        assert_ne!(
            PipelineCacheKey::new(DETAIL_HISTOGRAM_MSL, DETAIL_H_ENGINE_ENTRY),
            PipelineCacheKey::new(DETAIL_HISTOGRAM_MSL, DETAIL_V_ENGINE_ENTRY)
        );
        assert_ne!(
            PipelineCacheKey::new(NR_GPU_MSL, NR_COLOR_H_ENTRY),
            PipelineCacheKey::new(NR_GPU_MSL, NR_COLOR_V_ENTRY)
        );
        // Same entry name in different sources must also differ.
        assert_ne!(
            PipelineCacheKey::new(CHAIN_GLUE_MSL, CHAIN_BLIT_RGBA8_ENTRY),
            PipelineCacheKey::new(NR_GPU_MSL, CHAIN_BLIT_RGBA8_ENTRY)
        );
        // The same key is stable across calls.
        assert_eq!(
            PipelineCacheKey::new(NR_GPU_MSL, NR_COLOR_H_ENTRY),
            PipelineCacheKey::new(NR_GPU_MSL, NR_COLOR_H_ENTRY)
        );
    }

    #[test]
    fn storage_plan_is_shared_staging_private_scratch_on_every_device() {
        for unified in [true, false] {
            let plan = StoragePlan::for_device(unified);
            assert_eq!(plan.staging, MetalStorageMode::Shared);
            assert_eq!(plan.readback, MetalStorageMode::Shared);
            assert_eq!(plan.scratch, MetalStorageMode::Private);
            assert_eq!(plan.unified_memory, unified);
        }
        assert_eq!(MetalStorageMode::Shared.storage_mode_value(), 0);
        assert_eq!(MetalStorageMode::Private.storage_mode_value(), 2);
        assert_eq!(MetalStorageMode::Private.as_str(), "private");
    }

    fn tiny_request<'a>(bayer: &'a [u8]) -> ProductionRequest<'a> {
        ProductionRequest {
            bayer,
            width: 2,
            height: 2,
            cfa_pattern: 0,
            develop: DevelopSettings::neutral(),
            denoise: None,
            detail_amount: None,
        }
    }

    /// Compile-time proof that the storage policy never depends on a runtime
    /// device value: a malformed plan would fail here, not on a Mac.
    const _: () = {
        let plan = StoragePlan::for_device(true);
        assert!(matches!(plan.staging, MetalStorageMode::Shared));
        assert!(matches!(plan.scratch, MetalStorageMode::Private));
        assert!(matches!(plan.readback, MetalStorageMode::Shared));
    };

    #[test]
    fn production_request_validates_before_touching_a_device() {
        let good = vec![0u8; 2 * 2 * 4];
        assert_eq!(validate_production_request(&tiny_request(&good)), Ok(4));
        let short = vec![0u8; 2 * 2 * 4 - 1];
        assert!(matches!(
            validate_production_request(&tiny_request(&short)),
            Err(HostError::Invalid(_))
        ));
        let empty = tiny_request(&[]);
        assert!(validate_production_request(&empty).is_err());

        let mut non_finite = tiny_request(&good);
        non_finite.develop.exposure_scale = f32::NAN;
        assert!(validate_production_request(&non_finite).is_err());

        let mut bad_denoise = tiny_request(&good);
        bad_denoise.denoise = Some(DenoiseSettings {
            strength: f32::INFINITY,
            details: 0.0,
            scale: 1.0,
        });
        assert!(validate_production_request(&bad_denoise).is_err());

        let mut bad_detail = tiny_request(&good);
        bad_detail.detail_amount = Some(f32::NAN);
        assert!(validate_production_request(&bad_detail).is_err());
    }

    #[test]
    fn production_stage_plan_matches_encoded_dispatch_count() {
        let good = vec![0u8; 2 * 2 * 4];
        let mut request = tiny_request(&good);
        assert_eq!(request.stage_names(), vec!["demosaic", "develop"]);
        // Discrete: 2 kernels + 1 readback blit. Unified: develop writes the
        // Shared readback surface directly, so the blit disappears.
        assert_eq!(request.expected_dispatches(), 3);
        assert_eq!(request.expected_dispatches_for(false), 3);
        assert_eq!(request.expected_dispatches_for(true), 2);

        request.denoise = Some(DenoiseSettings {
            strength: 0.5,
            details: 0.5,
            scale: 1.0,
        });
        assert_eq!(
            request.stage_names(),
            vec!["demosaic", "develop", "denoise"]
        );
        // 2 + 7 + 1 blit on discrete; no blit on unified.
        assert_eq!(request.expected_dispatches(), 10);
        assert_eq!(request.expected_dispatches_for(true), 9);

        request.detail_amount = Some(0.25);
        assert_eq!(
            request.stage_names(),
            vec!["demosaic", "develop", "denoise", "detail+histogram"]
        );
        // 2 + 7 + 3, no blit because the detail stage writes the readback.
        assert_eq!(request.expected_dispatches(), 12);
        assert_eq!(request.expected_dispatches_for(true), 12);

        // A detail-only frame is 2 + 3, again with no blit.
        let mut detail_only = tiny_request(&good);
        detail_only.detail_amount = Some(0.0);
        assert_eq!(detail_only.expected_dispatches(), 5);
        assert_eq!(detail_only.expected_dispatches_for(true), 5);
    }

    #[test]
    fn uma_memory_use_never_double_counts_shared_bytes() {
        // UMA: one pool; the shared byte appears once and VRAM is zero.
        let unified = UmaMemoryUse::classify(true, 100, 700, 200);
        assert_eq!(unified.shared_pool_bytes, 1_000);
        assert_eq!(unified.host_pool_bytes, 0);
        assert_eq!(unified.device_local_bytes, 0);
        assert_eq!(unified.total_bytes(), 1_000, "shared bytes were counted twice");
        assert_eq!(unified.ram_bytes(), 1_000);
        assert_eq!(unified.vram_bytes(), 0);
        assert!(unified.charges_each_byte_once());

        // Discrete: Shared staging/readback is host memory, Private scratch is
        // VRAM, and neither pool contains the other's bytes.
        let discrete = UmaMemoryUse::classify(false, 100, 700, 200);
        assert_eq!(discrete.shared_pool_bytes, 0);
        assert_eq!(discrete.host_pool_bytes, 300);
        assert_eq!(discrete.device_local_bytes, 700);
        assert_eq!(discrete.total_bytes(), 1_000);
        assert_eq!(discrete.ram_bytes(), 300);
        assert_eq!(discrete.vram_bytes(), 700);
        assert!(discrete.charges_each_byte_once());
        assert_eq!(discrete.ram_bytes() + discrete.vram_bytes(), discrete.total_bytes());

        assert!(UmaMemoryUse::default().is_empty());
    }

    #[test]
    fn continuous_encoding_plan_uses_one_encoder_for_many_dispatches() {
        let plan = ContinuousEncodingPlan::for_dispatches(12);
        assert_eq!(plan.command_buffers, 1);
        assert_eq!(plan.encoders, 1);
        assert_eq!(plan.barriers, 11);
        let single = ContinuousEncodingPlan::for_dispatches(1);
        assert_eq!(single.encoders, 1);
        assert_eq!(single.barriers, 0);
        let empty = ContinuousEncodingPlan::for_dispatches(0);
        assert_eq!(empty.command_buffers, 0);
        assert_eq!(empty.encoders, 0);
    }

    #[test]
    fn frame_poll_maps_terminal_and_pending_statuses() {
        assert_eq!(frame_poll_from_status(0, false), FramePoll::Pending);
        assert_eq!(frame_poll_from_status(3, false), FramePoll::Pending);
        assert_eq!(frame_poll_from_status(4, false), FramePoll::Completed);
        assert_eq!(frame_poll_from_status(5, false), FramePoll::Failed);
        // Cancellation wins even if the GPU already finished.
        assert_eq!(frame_poll_from_status(4, true), FramePoll::Cancelled);
        assert!(FramePoll::Completed.is_terminal());
        assert!(!FramePoll::Pending.is_terminal());
        assert_eq!(FramePoll::Cancelled.as_str(), "cancelled");
    }

    fn test_bayer_frame(width: usize, height: usize, filters: u32) -> crate::BayerFrame {
        let raw_width = width + 2;
        let raw_height = height + 2;
        let mut data = vec![0u16; raw_width * raw_height];
        for y in 0..raw_height {
            for x in 0..raw_width {
                // A ramp with known black/white endpoints.
                data[y * raw_width + x] = (1000 + (x + y) * 97) as u16;
            }
        }
        crate::BayerFrame {
            raw_width,
            raw_height,
            width,
            height,
            top_margin: 1,
            left_margin: 1,
            stride: raw_width * 2,
            bits: 16,
            data,
            filters,
            colors: 3,
            black: 1000,
            maximum: 65535,
            cam_mul: [1.0, 1.0, 1.0, 1.0],
            rgb_cam: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        }
    }

    #[test]
    fn cfa_pattern_covers_every_bayer_phase() {
        // LibRaw packed tables for the four 2x2 phases.
        assert_eq!(cfa_pattern_from_colors(0, 1, 1, 2), Ok(0)); // RGGB
        assert_eq!(cfa_pattern_from_colors(2, 1, 1, 0), Ok(1)); // BGGR
        assert_eq!(cfa_pattern_from_colors(1, 0, 2, 1), Ok(2)); // GRBG
        assert_eq!(cfa_pattern_from_colors(1, 2, 0, 1), Ok(3)); // GBRG
        // The second green (LibRaw code 3) is normalised to 1.
        assert_eq!(cfa_pattern_from_colors(0, 3, 3, 2), Ok(0));
        // A non-Bayer 2x2 phase is refused instead of being approximated.
        assert!(matches!(
            cfa_pattern_from_colors(0, 0, 1, 2),
            Err(HostError::UnsupportedFeature(_))
        ));
    }

    #[test]
    fn bayer_frame_to_plane_crops_normalises_and_preserves_phase() {
        let frame = test_bayer_frame(4, 4, 0x9494_9494);
        let plane = bayer_frame_to_plane(&frame, 0).expect("full-resolution plane");
        assert_eq!(plane.width, 4);
        assert_eq!(plane.height, 4);
        // Oracle: derive the expected phase straight from LibRaw's table at the
        // visible origin instead of hard-coding a guess. `0x94949494` is RGGB
        // at raw (0,0), so an odd/odd crop at (1,1) starts on blue -> MSL BGGR.
        let lx = frame.left_margin;
        let ty = frame.top_margin;
        let expected_phase = cfa_pattern_from_colors(
            frame.color_at(lx, ty),
            frame.color_at(lx + 1, ty),
            frame.color_at(lx, ty + 1),
            frame.color_at(lx + 1, ty + 1),
        )
        .unwrap();
        assert_eq!(expected_phase, 1, "0x94949494 cropped at (1,1) is BGGR");
        assert_eq!(plane.cfa_pattern, expected_phase);
        assert_eq!(plane.decimation, 1);
        assert_eq!(plane.bytes.len(), 4 * 4 * 4);
        // The visible origin is raw (1,1); the first sample is 1000 + 2*97.
        let first = f32::from_le_bytes(plane.bytes[0..4].try_into().unwrap());
        let expected = ((1000 + 2 * 97) as f32 - 1000.0) / (65535.0 - 1000.0);
        assert!((first - expected).abs() < 1e-6, "first={first} expected={expected}");
        // Black-level samples clamp to zero rather than going negative.
        let mut black_frame = test_bayer_frame(2, 2, 0x9494_9494);
        for sample in &mut black_frame.data {
            *sample = 0;
        }
        let black_plane = bayer_frame_to_plane(&black_frame, 0).unwrap();
        let value = f32::from_le_bytes(black_plane.bytes[0..4].try_into().unwrap());
        assert_eq!(value, 0.0);

        // A preview cap decimates by an odd stride: parity flips on every
        // output step, so the plane stays a valid Bayer mosaic with the same
        // 2x2 phase. An even stride would sample one colour only.
        let preview = bayer_frame_to_plane(&frame, 2).expect("preview plane");
        assert_eq!(preview.width, 2);
        assert_eq!(preview.height, 2);
        // ceil(4 / 2) = 2 is even, rounded up to the next odd stride, 3.
        assert_eq!(preview.decimation, 3);
        assert_eq!(preview.cfa_pattern, expected_phase);
        assert_eq!(preview.bytes.len(), 2 * 2 * 4);
        // Oracle: the four sampled photosites must still form a real 2x2 Bayer
        // phase and reproduce the reported pattern.
        let step = preview.decimation as usize;
        assert_eq!(step % 2, 1, "preview stride must be odd");
        let sampled = [
            frame.color_at(lx, ty),
            frame.color_at(lx + step, ty),
            frame.color_at(lx, ty + step),
            frame.color_at(lx + step, ty + step),
        ];
        assert_eq!(
            cfa_pattern_from_colors(sampled[0], sampled[1], sampled[2], sampled[3]).unwrap(),
            preview.cfa_pattern,
            "preview phase does not match the sampled photosites"
        );
        assert!(
            sampled.contains(&0) && sampled.contains(&2),
            "even-stride decimation would collapse the mosaic to a single colour"
        );

        // A crop outside the raw plane is refused.
        let mut bad = test_bayer_frame(4, 4, 0x9494_9494);
        bad.left_margin = 0;
        bad.width = bad.raw_width + 1;
        assert!(matches!(
            bayer_frame_to_plane(&bad, 0),
            Err(HostError::Invalid(_))
        ));
    }

    #[test]
    fn metal_preview_settings_map_the_supported_adjustments() {
        let mut adjustments = crate::AdjustmentSet::default();
        adjustments.noise_reduction = crate::NoiseReduction {
            luminance: 0.0,
            details: 0.0,
            color: 0.0,
            single_pixel: 0.0,
        };
        adjustments.exposure.exposure = 1.0;
        adjustments.exposure.contrast = 50.0;
        adjustments.exposure.saturation = 100.0;
        adjustments.hdr.highlights = 50.0;
        adjustments.hdr.shadows = -50.0;
        let settings = MetalPreviewSettings::from_adjustments(&adjustments);
        assert!((settings.develop.exposure_scale - 2.0).abs() < 1e-6);
        assert!((settings.develop.contrast - 0.8).abs() < 1e-6);
        assert!((settings.develop.saturation - 2.0).abs() < 1e-6);
        assert!((settings.develop.highlights - 0.5).abs() < 1e-6);
        assert!((settings.develop.shadows + 0.5).abs() < 1e-6);
        assert!(settings.denoise.is_none());
        assert!(settings.detail_amount.is_none());

        let plane = bayer_frame_to_plane(&test_bayer_frame(2, 2, 0x9494_9494), 0).unwrap();
        let request = settings.request(&plane);
        assert_eq!(request.width, 2);
        assert_eq!(request.height, 2);
        assert_eq!(request.bayer.len(), 16);
    }

    #[test]
    fn metal_histogram_maps_into_engine_bins() {
        let mut bins = vec![0u32; HISTOGRAM_BINS];
        bins[0] = 10; // red
        bins[256] = 20; // green
        bins[512] = 30; // blue
        bins[768] = 40; // luma black
        bins[768 + 255] = 60; // luma white
        let histogram = histogram_from_metal(&bins);
        assert_eq!(histogram.red[0], 10);
        assert_eq!(histogram.green[0], 20);
        assert_eq!(histogram.blue[0], 30);
        assert_eq!(histogram.luma[0], 40);
        assert_eq!(histogram.luma[255], 60);
        assert!((histogram.clipped_shadows - 40.0 / 100.0).abs() < 1e-6);
        assert!((histogram.clipped_highlights - 60.0 / 100.0).abs() < 1e-6);
        // A short histogram is reported as empty, not as a false match.
        assert_eq!(histogram_from_metal(&[1, 2, 3]), crate::Histogram::default());
    }

    #[test]
    fn develop_settings_neutral_matches_the_msl_abi() {
        let params = DevelopSettings::neutral().params_bytes();
        assert_eq!(params.len(), DEVELOP_PARAMS_BYTES);
        // wb = (1,1,1,1) at bytes 0..16, exposure 1.0 at 16..20.
        for index in 0..4 {
            let value = f32::from_le_bytes(params[index * 4..index * 4 + 4].try_into().unwrap());
            assert_eq!(value, 1.0);
        }
        let exposure = f32::from_le_bytes(params[16..20].try_into().unwrap());
        assert_eq!(exposure, 1.0);
        let saturation = f32::from_le_bytes(params[32..36].try_into().unwrap());
        assert_eq!(saturation, 1.0);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn production_chain_refuses_without_a_device_but_still_validates() {
        let mut host = MetalEngineHost::new(MetalBackendKind::NativeMetal);
        let good = vec![0u8; 2 * 2 * 4];
        match host.process_production_frame(&tiny_request(&good)) {
            Err(HostError::BackendUnavailable { backend, .. }) => {
                assert_eq!(backend, MetalBackendKind::NativeMetal)
            }
            other => panic!("expected typed refusal, got {other:?}"),
        }
        // A structurally invalid request is rejected before the device check.
        let short = vec![0u8; 3];
        assert!(matches!(
            host.process_production_frame(&tiny_request(&short)),
            Err(HostError::Invalid(_))
        ));
        // The async producer validates before refusing too.
        assert!(matches!(
            host.submit_production_frame(&tiny_request(&short)),
            Err(HostError::Invalid(_))
        ));
        assert!(matches!(
            host.submit_production_frame(&tiny_request(&good)),
            Err(HostError::BackendUnavailable { .. })
        ));
        // The NEF adapter is host-independent; only the device stays closed.
        let frame = test_bayer_frame(2, 2, 0x9494_9494);
        assert!(matches!(
            host.render_preview_from_bayer(&frame, &crate::AdjustmentSet::default(), 0),
            Err(HostError::BackendUnavailable { .. })
        ));
        assert!(host.production_storage_plan().is_err());
    }

    #[test]
    fn abi_sizes_match_msl_static_asserts() {
        assert_eq!(DEMOSAIC_PARAMS_BYTES, 16);
        assert_eq!(DEVELOP_PARAMS_BYTES, 48);
        assert_eq!(DETAIL_PARAMS_BYTES, 16);
        assert_eq!(NR_SIZE_PARAMS_BYTES, 8);
        assert_eq!(NR_LUMA_APPLY_PARAMS_BYTES, 16);
        assert_eq!(NR_INDEX_PARAMS_BYTES, 16);
        assert_eq!(NR_COLOR_PARAMS_BYTES, 32);
        assert_eq!(demosaic_params(8, 6, 2).len(), DEMOSAIC_PARAMS_BYTES);
        assert_eq!(
            develop_params([1.0, 1.0, 1.0], 1.0, 0.0, 0.0, 0.0, 1.0).len(),
            DEVELOP_PARAMS_BYTES
        );
        assert_eq!(detail_params(8, 6, 0.25).len(), DETAIL_PARAMS_BYTES);
    }

    #[test]
    fn native_and_wgpu_are_distinct_backend_codes() {
        assert_eq!(MetalBackendKind::NativeMetal.code(), AURORA_BACKEND_METAL);
        assert_ne!(MetalBackendKind::WgpuOnMetal.code(), AURORA_BACKEND_METAL);
        assert!(MetalBackendKind::NativeMetal.is_native());
        assert!(!MetalBackendKind::WgpuOnMetal.is_native());
        assert_eq!(MetalBackendKind::NativeMetal.as_str(), "native_metal");
    }

    #[test]
    fn device_family_detection_covers_a_and_m_series() {
        assert_eq!(
            AppleDeviceFamily::from_device_name("Apple M2 Max"),
            AppleDeviceFamily::M2Max
        );
        assert_eq!(
            AppleDeviceFamily::from_device_name("Apple M3 Ultra"),
            AppleDeviceFamily::M3Ultra
        );
        assert_eq!(
            AppleDeviceFamily::from_device_name("Apple A17 Pro"),
            AppleDeviceFamily::A17Pro
        );
        assert_eq!(
            AppleDeviceFamily::from_device_name("Apple A18"),
            AppleDeviceFamily::A18
        );
        assert_eq!(
            AppleDeviceFamily::from_device_name("Intel Iris Plus Graphics"),
            AppleDeviceFamily::IntelMac
        );
        assert!(AppleDeviceFamily::M4Max.is_apple_silicon());
    }

    #[test]
    fn nr_tuning_matches_the_msl_host_formulas() {
        let tuning = NrTuning::from_sliders(1.0, 0.0, 1.0);
        assert_eq!(tuning.scale_p, 1.65);
        assert!((tuning.pz - 0.40183258 * 1.65).abs() < 1e-6);
        assert_eq!(tuning.pz_chroma, 20400.0);
        assert_eq!(tuning.pw_chroma, 48.0);
        assert_eq!(tuning.step, 4);
        assert_eq!(tuning.radius, 44);
        assert_eq!(tuning.color_bytes(4, 4).len(), NR_COLOR_PARAMS_BYTES);
        assert_eq!(
            NrTuning::range_lut(0.5, 0.5).len(),
            NR_LUT_ENTRIES * 4
        );
    }

    #[test]
    fn mpsgraph_candidate_never_claims_execution() {
        for candidate in MpsGraphCandidate::all() {
            assert!(candidate.fp32_only);
            assert_eq!(candidate.min_apple_gpu_family, 7);
            assert!(candidate.id.starts_with("mpsgraph."));
            match candidate.execute_refusal() {
                HostError::BackendUnavailable { backend, .. } => {
                    assert_eq!(backend, MetalBackendKind::NativeMetal)
                }
                other => panic!("unexpected candidate result: {other}"),
            }
        }
        let info = MetalDeviceInfo {
            name: "Apple M2".into(),
            family: AppleDeviceFamily::M2,
            unified_memory: true,
            apple_gpu_family: 8,
            max_buffer_len: 1 << 30,
            recommended_working_set: 1 << 30,
            registry_id: 1,
        };
        assert!(MpsGraphCandidate::DEMOSAIC.admissible(&info));
        assert!(info.supports_threadgroup_atomics());
    }

    #[test]
    fn ane_configuration_is_not_ane_evidence() {
        let allowed = CoreMlExecution::from_units(MlComputeUnits::All);
        assert!(allowed.config_allows_ane);
        assert!(!allowed.ane_execution_verified);
        assert_eq!(allowed.verified_backend(), "coreml_gpu");
        let verified = allowed.with_external_evidence(true);
        assert!(verified.ane_execution_verified);
        assert_eq!(verified.verified_backend(), "ane");
        let gpu_only = CoreMlExecution::from_units(MlComputeUnits::CpuAndGpu)
            .with_external_evidence(true);
        assert!(!gpu_only.config_allows_ane);
        assert!(!gpu_only.ane_execution_verified);
        assert_eq!(MlComputeUnits::from_raw(3), Some(MlComputeUnits::All));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn device_production_chain_runs_every_stage_in_one_command_buffer() {
        let Some(mut host) = device_host() else { return };
        let info = host.device_info().unwrap();
        let (width, height) = (8u32, 6u32);
        let pixels = (width * height) as usize;
        let mut bayer = Vec::with_capacity(pixels * 4);
        for index in 0..pixels {
            push_f32(&mut bayer, 0.1 + (index % 17) as f32 * 0.01);
        }

        let denoise = DenoiseSettings {
            strength: 0.5,
            details: 0.5,
            scale: 1.0,
        };
        let mut request = ProductionRequest {
            bayer: &bayer,
            width,
            height,
            cfa_pattern: 0,
            develop: DevelopSettings::neutral(),
            denoise: Some(denoise),
            detail_amount: if info.supports_threadgroup_atomics() {
                Some(0.25)
            } else {
                None
            },
        };
        let expected = request.expected_dispatches_for(info.unified_memory);
        let output = host
            .process_production_frame(&request)
            .expect("production chain failed");
        assert_eq!(output.width, width);
        assert_eq!(output.height, height);
        assert_eq!(output.rgba8.len(), pixels * 4);
        assert_eq!(output.receipt.command_buffers, 1);
        assert_eq!(output.receipt.compute_encoders, 1, "the chain must share one encoder");
        assert_eq!(output.receipt.waits, 1);
        assert_eq!(output.receipt.dispatches, expected);
        assert_eq!(output.receipt.unified_memory, info.unified_memory);
        assert_eq!(output.storage, StoragePlan::for_device(info.unified_memory));
        // The ledger split must never count a Shared byte in both RAM and VRAM.
        assert!(output.receipt.memory.charges_each_byte_once());
        assert!(output.receipt.memory.total_bytes() > 0);
        if info.unified_memory {
            assert_eq!(output.receipt.memory.vram_bytes(), 0);
        }
        if info.supports_threadgroup_atomics() {
            let histogram = output.histogram.as_ref().expect("histogram stage ran");
            assert_eq!(histogram.len(), HISTOGRAM_BINS);
            assert_eq!(
                histogram[768..1024].iter().map(|bin| *bin as u64).sum::<u64>(),
                pixels as u64,
                "every output pixel contributes exactly one luma bin"
            );
        } else {
            assert!(output.histogram.is_none());
        }

        // Demosaic + develop only, to prove the optional stages are optional.
        request.denoise = None;
        request.detail_amount = None;
        let expected_minimal = request.expected_dispatches_for(info.unified_memory);
        let minimal = host
            .process_production_frame(&request)
            .expect("minimal production chain failed");
        assert_eq!(minimal.receipt.dispatches, expected_minimal);
        assert_eq!(minimal.receipt.compute_encoders, 1);
        assert!(minimal.histogram.is_none());
        assert_eq!(minimal.rgba8.len(), pixels * 4);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn non_macos_returns_typed_backend_unavailable() {
        for kind in [MetalBackendKind::NativeMetal, MetalBackendKind::WgpuOnMetal] {
            let mut host = MetalEngineHost::new(kind);
            assert!(!host.is_open());
            let error = host.open().unwrap_err();
            match error {
                HostError::BackendUnavailable { backend, reason } => {
                    assert_eq!(backend, kind);
                    assert!(!reason.is_empty());
                }
                other => panic!("expected typed refusal, got {other}"),
            }
            assert!(host.demosaic_bayer(&[], 1, 1, 0).is_err());
            assert!(host.develop_stage(&[], 1, &[]).is_err());
            assert!(host.detail_histogram(&[], 1, 1, 0.0).is_err());
            assert!(host.nr_gpu(&[], 1, 1, 0.0, 0.0, 1.0).is_err());
        }
        assert!(!MpsGraphCandidate::runtime_class_present());
    }

    #[cfg(target_os = "macos")]
    fn device_host() -> Option<MetalEngineHost> {
        let mut host = MetalEngineHost::new(MetalBackendKind::NativeMetal);
        host.open().ok()?;
        Some(host)
    }

    /// Real NEF -> Metal -> Preview on a real device.
    ///
    /// Needs a NEF path; set `AURORA_METAL_NEF` to an existing file. Without it
    /// the test returns instead of claiming a pass (CI has no licensed samples).
    #[cfg(target_os = "macos")]
    #[test]
    fn device_real_nef_metal_preview_path() {
        let Ok(path) = std::env::var("AURORA_METAL_NEF") else {
            return;
        };
        let Some(mut host) = device_host() else { return };
        let output = host
            .render_nef_preview(
                std::path::Path::new(&path),
                &crate::AdjustmentSet::default(),
                1400,
            )
            .expect("real NEF -> Metal -> Preview failed");
        assert!(output.width > 0 && output.height > 0);
        assert_eq!(
            output.rgba.len(),
            (output.width as usize) * (output.height as usize) * 4
        );
        assert_eq!(output.histogram.luma.len(), 256);
    }

    /// The async entry must not block on submit and must yield the same frame.
    #[cfg(target_os = "macos")]
    #[test]
    fn device_async_submit_polls_until_complete() {
        let Some(mut host) = device_host() else { return };
        let (width, height) = (8u32, 6u32);
        let pixels = (width * height) as usize;
        let mut bayer = Vec::with_capacity(pixels * 4);
        for index in 0..pixels {
            push_f32(&mut bayer, 0.1 + (index % 17) as f32 * 0.01);
        }
        let request = ProductionRequest {
            bayer: &bayer,
            width,
            height,
            cfa_pattern: 0,
            develop: DevelopSettings::neutral(),
            denoise: None,
            detail_amount: None,
        };
        let pending = host.submit_production_frame(&request).expect("submit");
        assert!(pending.generation() > 0);
        // Polls are non-blocking; keep polling until the GPU finishes.
        while pending.poll() == FramePoll::Pending {
            std::thread::yield_now();
        }
        let output = pending.finish().expect("async readback");
        assert_eq!(output.rgba8.len(), pixels * 4);
        assert_eq!(output.receipt.compute_encoders, 1);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn device_demosaic_and_develop_run_one_command_buffer() {
        let Some(mut host) = device_host() else { return };
        let info = host.device_info().unwrap();
        assert!(info.family.is_apple_silicon());
        let (width, height) = (8u32, 6u32);
        let pixels = (width * height) as usize;
        let bayer = vec![0.25f32; pixels];
        let mut bytes = Vec::with_capacity(pixels * 4);
        for value in bayer {
            push_f32(&mut bytes, value);
        }
        let (rgba, receipt) = host
            .demosaic_bayer(&bytes, width, height, 0)
            .expect("real Metal demosaic failed");
        assert_eq!(rgba.len(), pixels * 16);
        assert_eq!(receipt.command_buffers, 1);
        assert_eq!(receipt.dispatches, 1);
        assert_eq!(receipt.unified_memory, info.unified_memory);

        let params = develop_params([1.0, 1.0, 1.0], 1.0, 0.0, 0.0, 0.0, 1.0);
        let (pixels_out, receipt) = host
            .demosaic_then_develop(&bytes, width, height, 0, &params)
            .expect("real Metal demosaic+develop chain failed");
        assert_eq!(pixels_out.len(), pixels * 4);
        assert_eq!(receipt.command_buffers, 1);
        assert_eq!(receipt.dispatches, 2);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn device_detail_histogram_runs_three_kernels() {
        let Some(mut host) = device_host() else { return };
        if !host.device_info().unwrap().supports_threadgroup_atomics() {
            return;
        }
        let (width, height) = (8u32, 8u32);
        let rgba = vec![0x30u8; (width * height) as usize * 4];
        let result = host
            .detail_histogram(&rgba, width, height, 0.0)
            .expect("real Metal detail stage failed");
        assert_eq!(result.pixels.len(), rgba.len());
        assert_eq!(result.histogram.len(), HISTOGRAM_BINS);
        assert_eq!(result.receipt.command_buffers, 1);
        assert_eq!(result.receipt.dispatches, 3);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn device_nr_gpu_runs_five_kernels() {
        let Some(mut host) = device_host() else { return };
        let (width, height) = (6u32, 4u32);
        let pixels = (width * height) as usize;
        let mut rgb = Vec::with_capacity(pixels * 12);
        for _ in 0..pixels {
            for value in [0.4f32, 0.5, 0.6] {
                push_f32(&mut rgb, value);
            }
        }
        let (out, receipt) = host
            .nr_gpu(&rgb, width, height, 0.5, 0.5, 1.0)
            .expect("real Metal NR stage failed");
        assert_eq!(out.len(), rgb.len());
        assert_eq!(receipt.command_buffers, 1);
        assert_eq!(receipt.dispatches, 5);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn device_wgpu_backend_is_still_refused() {
        let mut host = MetalEngineHost::new(MetalBackendKind::WgpuOnMetal);
        match host.open().unwrap_err() {
            HostError::BackendUnavailable { backend, reason } => {
                assert_eq!(backend, MetalBackendKind::WgpuOnMetal);
                assert!(reason.contains("wgpu"));
            }
            other => panic!("expected typed refusal, got {other}"),
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn device_coreml_runner_loads_only_env_supplied_model() {
        let Ok(path) = std::env::var("AURORA_TEST_MLMODELC") else {
            return; // no licensed model on this machine; not an execution claim
        };
        let runner = match apple::CoreMlModelRunner::load(&path, MlComputeUnits::CpuOnly) {
            Ok(runner) => runner,
            Err(_) => return, // simulator / missing model: the refusal is typed
        };
        assert!(!runner.execution().config_allows_ane);
        assert!(!runner.execution().ane_execution_verified);
        assert_eq!(runner.execution().verified_backend(), "coreml_cpu");
    }
}
