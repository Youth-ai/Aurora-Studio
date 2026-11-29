//! Unified cross-platform compute backend abstraction and pixel-level stage fusion.
//!
//! This module defines:
//! - [`ComputeBackend`]: a platform-neutral interface for device capability
//!   probing, reusable buffer pools, compiled pipeline caching, explicit
//!   synchronization, and fused pixel-stage dispatch.
//! - [`CpuComputeBackend`]: the deterministic, byte-exact reference
//!   implementation available on every platform (Windows x86_64/ARM64, macOS,
//!   Linux).
//! - [`PixelStageFusion`]: fuses consecutive pixel-wise point operations
//!   (brightness, whiten, rosy, color temperature/tint, saturation, 1D/3D LUT)
//!   into a single full-image pass to eliminate intermediate VRAM/RAM round
//!   trips while guaranteeing byte-for-byte parity with serial stage execution.
//! - [`DeviceResourceOwner`] plus [`DeviceBufferHandle`],
//!   [`DeviceTextureHandle`] and [`DeviceTensorHandle`]: one resource identity
//!   vocabulary shared by the CPU reference, CUDA, Metal, Vulkan/WGPU, HIP and
//!   SYCL backends, so a handle can never be mistaken for another device's.
//! - [`SubmissionToken`] / [`SubmissionState`] and [`UnifiedDispatchReceipt`]:
//!   non-blocking submission tracking and a cross-backend dispatch receipt that
//!   records the resource owner, launch geometry, transfer volume, wall time and
//!   any fallback that actually happened. The fence state machine is explicit
//!   ([`SubmissionState::can_transition_to`]): `Pending -> Running -> Completed`
//!   forwards, `Pending`/`Running -> Cancelled` aborts, and every failure or
//!   device-loss path settles on `Failed`. Terminal states never transition
//!   again, so a stale token cannot resurrect finished work.
//! - [`DeviceResourceHandle`]: one enum over buffer/texture/tensor handles, so a
//!   submission can hand back the device resource it produced instead of
//!   forcing a host [`Image`] readback.
//! - [`ResidentResourceRegistry`]: lease-based lifetime tracking for resident
//!   device masks, LUTs and intermediate images, so releasing a handle cannot
//!   recycle memory that a queued dispatch still reads or writes. The CPU
//!   reference additionally refuses [`ComputeBackend::release_buffer`] and
//!   [`ComputeBackend::release_texture`] while an in-flight submission still
//!   binds that resource (safe release protection).
//! - [`ComputeMemoryBudget`]: shared VRAM / host-staging limits with pressure
//!   levels used by the router to trim idle resources before allocation fails.

use std::collections::HashMap;
use std::fmt;
use std::time::Instant;

use crate::device::{Backend, DeviceProbe};
use crate::{Image, Refusal};

/// Opaque handle to a buffer managed by a [`ComputeBackend`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BufferId(pub u64);

/// Intended memory access pattern for an allocated backend buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BufferUsage {
    StorageRead,
    StorageWrite,
    StorageReadWrite,
    Staging,
}

impl BufferUsage {
    /// Whether a dispatch may read this buffer as a source.
    pub const fn is_readable(self) -> bool {
        matches!(
            self,
            Self::StorageRead | Self::StorageReadWrite | Self::Staging
        )
    }

    /// Whether a dispatch may write this buffer as a destination.
    pub const fn is_writable(self) -> bool {
        matches!(
            self,
            Self::StorageWrite | Self::StorageReadWrite | Self::Staging
        )
    }
}

/// Telemetry counters for a backend's buffer reuse pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufferPoolStats {
    /// Total number of fresh backing allocations performed.
    pub allocations: u64,
    /// Total number of allocations satisfied by reusing a pooled buffer.
    pub reuses: u64,
    /// Currently checked-out (active) buffers.
    pub active_buffers: usize,
    /// Buffers currently idle in the reuse pool.
    pub pooled_buffers: usize,
    /// Total capacity in bytes retained in the reuse pool.
    pub pooled_bytes: usize,
}

/// Stable cache key identifying a compiled fused pipeline topology.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    /// Human-readable pipeline name (e.g. `"pixel_fusion:brightness>whiten>lut1d"`).
    pub name: String,
    /// Deterministic 64-bit structural signature of the stage sequence.
    pub stage_signature: u64,
}

/// Opaque handle to a cached compute pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PipelineHandle(pub u64);

/// Telemetry counters for a backend's pipeline cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub cached_pipelines: usize,
}

/// Receipt emitted after executing a fused pixel dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecutionReceipt {
    pub backend: Backend,
    pub pipeline: PipelineHandle,
    pub fused_stages: usize,
    pub pixel_count: usize,
    /// Number of full-image memory passes executed (always `1` for fused execution).
    pub memory_passes: usize,
    pub bytes_read: u64,
    pub bytes_written: u64,
}

/// Typed errors returned by [`ComputeBackend`] operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ComputeError {
    InvalidImage(Refusal),
    BufferNotFound(BufferId),
    BufferSizeMismatch { expected: usize, actual: usize },
    EmptyPipeline,
    InvalidParameter(&'static str),
    BackendUnavailable(&'static str),
    /// The requested device context was lost; cached handles and pipelines are
    /// no longer valid until the backend is rebuilt.
    DeviceLost(String),
    /// A submission referenced resources that are not resident on this backend.
    ResourceNotResident(String),
    /// A resource is still bound to an in-flight submission and must not be
    /// released or recycled yet.
    ResourceInUse(String),
    /// A submission token (or one of its resource generations) is stale.
    StaleSubmission(String),
    /// A fence was asked to make a transition its current state forbids.
    InvalidTransition {
        from: &'static str,
        to: &'static str,
    },
    /// An allocation would exceed the configured memory budget.
    BudgetExceeded(String),
}

impl fmt::Display for ComputeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidImage(refusal) => write!(f, "invalid image: {refusal:?}"),
            Self::BufferNotFound(id) => write!(f, "buffer {:?} not found", id),
            Self::BufferSizeMismatch { expected, actual } => write!(
                f,
                "buffer size mismatch: expected {expected} bytes, got {actual} bytes"
            ),
            Self::EmptyPipeline => f.write_str("pixel stage fusion has no stages"),
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::BackendUnavailable(msg) => write!(f, "compute backend unavailable: {msg}"),
            Self::DeviceLost(msg) => write!(f, "device lost: {msg}"),
            Self::ResourceNotResident(msg) => write!(f, "resource not resident: {msg}"),
            Self::ResourceInUse(msg) => write!(f, "resource still in use: {msg}"),
            Self::StaleSubmission(msg) => write!(f, "stale submission: {msg}"),
            Self::InvalidTransition { from, to } => {
                write!(f, "invalid submission transition: {from} -> {to}")
            }
            Self::BudgetExceeded(msg) => write!(f, "memory budget exceeded: {msg}"),
        }
    }
}

impl std::error::Error for ComputeError {}

/// One pixel-wise point operation eligible for single-pass [`PixelStageFusion`].
///
/// Every variant transforms an RGBA8 pixel deterministically while preserving
/// the alpha channel (`px[3]`) unchanged.
#[derive(Clone, Debug, PartialEq)]
pub enum PixelOp {
    /// Additive brightness offset in `[-1.0, 1.0]`.
    Brightness { delta: f32 },
    /// Portrait skin whitening / gentle highlight-preserving lift in `[0.0, 1.0]`.
    Whiten { strength: f32 },
    /// Portrait rosy / healthy blush warmth in `[0.0, 1.0]`.
    Rosy { strength: f32 },
    /// Color temperature (`warmth`) and green/magenta `tint`, each in `[-1.0, 1.0]`.
    Temperature { warmth: f32, tint: f32 },
    /// Saturation adjustment in `[-1.0, 1.0]` around BT.709 luminance.
    Saturation { amount: f32 },
    /// Independent per-channel 8-bit 1D LUT.
    Lut1D {
        r: Box<[u8; 256]>,
        g: Box<[u8; 256]>,
        b: Box<[u8; 256]>,
    },
    /// Cubic 3D LUT with trilinear interpolation (`table.len() == size^3`, `size >= 2`).
    /// Entries are stored in `[r_idx + size * (g_idx + size * b_idx)]` order with
    /// normalized RGB values in `[0.0, 1.0]`.
    Lut3D {
        size: usize,
        table: Vec<[f32; 3]>,
    },
}

impl PixelOp {
    /// Short stable tag for pipeline naming and hashing.
    pub fn kind_tag(&self) -> &'static str {
        match self {
            Self::Brightness { .. } => "brightness",
            Self::Whiten { .. } => "whiten",
            Self::Rosy { .. } => "rosy",
            Self::Temperature { .. } => "temperature",
            Self::Saturation { .. } => "saturation",
            Self::Lut1D { .. } => "lut1d",
            Self::Lut3D { .. } => "lut3d",
        }
    }

    /// Validate parameter finiteness and LUT dimensions.
    pub fn validate(&self) -> Result<(), ComputeError> {
        match self {
            Self::Brightness { delta } => {
                if !delta.is_finite() {
                    return Err(ComputeError::InvalidParameter("brightness delta must be finite"));
                }
            }
            Self::Whiten { strength } => {
                if !strength.is_finite() {
                    return Err(ComputeError::InvalidParameter("whiten strength must be finite"));
                }
            }
            Self::Rosy { strength } => {
                if !strength.is_finite() {
                    return Err(ComputeError::InvalidParameter("rosy strength must be finite"));
                }
            }
            Self::Temperature { warmth, tint } => {
                if !warmth.is_finite() || !tint.is_finite() {
                    return Err(ComputeError::InvalidParameter(
                        "temperature warmth/tint must be finite",
                    ));
                }
            }
            Self::Saturation { amount } => {
                if !amount.is_finite() {
                    return Err(ComputeError::InvalidParameter("saturation amount must be finite"));
                }
            }
            Self::Lut1D { .. } => {}
            Self::Lut3D { size, table } => {
                if *size < 2 {
                    return Err(ComputeError::InvalidParameter("3D LUT size must be >= 2"));
                }
                let expected = size
                    .checked_mul(*size)
                    .and_then(|v| v.checked_mul(*size))
                    .ok_or(ComputeError::InvalidParameter("3D LUT size overflow"))?;
                if table.len() != expected {
                    return Err(ComputeError::InvalidParameter(
                        "3D LUT table length must equal size^3",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Apply this single point operation to one RGBA8 pixel.
    ///
    /// Both serial execution and single-pass fused execution invoke this exact
    /// per-pixel kernel so outputs are bit-exact across all inputs.
    #[inline]
    pub fn apply_pixel(&self, px: [u8; 4]) -> [u8; 4] {
        let a = px[3];
        match self {
            Self::Brightness { delta } => {
                let d = delta.clamp(-1.0, 1.0);
                let r = quantize_u8(px[0] as f32 / 255.0 + d);
                let g = quantize_u8(px[1] as f32 / 255.0 + d);
                let b = quantize_u8(px[2] as f32 / 255.0 + d);
                [r, g, b, a]
            }
            Self::Whiten { strength } => {
                let s = strength.clamp(0.0, 1.0);
                if s == 0.0 {
                    return px;
                }
                let lift = |v: u8| -> u8 {
                    let x = v as f32 / 255.0;
                    // Smooth highlight-preserving lift (zero at 0 and 1, peaks in midtones).
                    let y = x + s * 0.35 * (1.0 - x) * x.sqrt();
                    quantize_u8(y)
                };
                [lift(px[0]), lift(px[1]), lift(px[2]), a]
            }
            Self::Rosy { strength } => {
                let s = strength.clamp(0.0, 1.0);
                if s == 0.0 {
                    return px;
                }
                let r0 = px[0] as f32 / 255.0;
                let g0 = px[1] as f32 / 255.0;
                let b0 = px[2] as f32 / 255.0;
                let r = r0 + s * 0.14 * (1.0 - r0);
                let g = g0 - s * 0.03 * g0;
                let b = b0 + s * 0.02 * (1.0 - b0);
                [quantize_u8(r), quantize_u8(g), quantize_u8(b), a]
            }
            Self::Temperature { warmth, tint } => {
                let w = warmth.clamp(-1.0, 1.0);
                let t = tint.clamp(-1.0, 1.0);
                let r = px[0] as f32 / 255.0 + w * 0.15 + t * 0.06;
                let g = px[1] as f32 / 255.0 - t * 0.10;
                let b = px[2] as f32 / 255.0 - w * 0.15 + t * 0.06;
                [quantize_u8(r), quantize_u8(g), quantize_u8(b), a]
            }
            Self::Saturation { amount } => {
                let factor = 1.0 + amount.clamp(-1.0, 1.0);
                let r0 = px[0] as f32 / 255.0;
                let g0 = px[1] as f32 / 255.0;
                let b0 = px[2] as f32 / 255.0;
                let luma = 0.2126 * r0 + 0.7152 * g0 + 0.0722 * b0;
                let r = luma + (r0 - luma) * factor;
                let g = luma + (g0 - luma) * factor;
                let b = luma + (b0 - luma) * factor;
                [quantize_u8(r), quantize_u8(g), quantize_u8(b), a]
            }
            Self::Lut1D { r, g, b } => [r[px[0] as usize], g[px[1] as usize], b[px[2] as usize], a],
            Self::Lut3D { size, table } => {
                let rgb = sample_lut3d(*size, table, px[0], px[1], px[2]);
                [quantize_u8(rgb[0]), quantize_u8(rgb[1]), quantize_u8(rgb[2]), a]
            }
        }
    }
}

#[inline]
fn quantize_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
fn sample_lut3d(size: usize, table: &[[f32; 3]], r_u8: u8, g_u8: u8, b_u8: u8) -> [f32; 3] {
    let max_idx = (size - 1) as f32;
    let rf = (r_u8 as f32 / 255.0) * max_idx;
    let gf = (g_u8 as f32 / 255.0) * max_idx;
    let bf = (b_u8 as f32 / 255.0) * max_idx;

    let r0 = (rf.floor() as usize).min(size - 1);
    let g0 = (gf.floor() as usize).min(size - 1);
    let b0 = (bf.floor() as usize).min(size - 1);
    let r1 = (r0 + 1).min(size - 1);
    let g1 = (g0 + 1).min(size - 1);
    let b1 = (b0 + 1).min(size - 1);

    let dr = rf - r0 as f32;
    let dg = gf - g0 as f32;
    let db = bf - b0 as f32;

    let at = |ri: usize, gi: usize, bi: usize| -> [f32; 3] {
        table[ri + size * (gi + size * bi)]
    };

    let c000 = at(r0, g0, b0);
    let c100 = at(r1, g0, b0);
    let c010 = at(r0, g1, b0);
    let c110 = at(r1, g1, b0);
    let c001 = at(r0, g0, b1);
    let c101 = at(r1, g0, b1);
    let c011 = at(r0, g1, b1);
    let c111 = at(r1, g1, b1);

    let mut out = [0.0f32; 3];
    for ch in 0..3 {
        let c00 = c000[ch] * (1.0 - dr) + c100[ch] * dr;
        let c10 = c010[ch] * (1.0 - dr) + c110[ch] * dr;
        let c01 = c001[ch] * (1.0 - dr) + c101[ch] * dr;
        let c11 = c011[ch] * (1.0 - dr) + c111[ch] * dr;
        let c0 = c00 * (1.0 - dg) + c10 * dg;
        let c1 = c01 * (1.0 - dg) + c11 * dg;
        out[ch] = c0 * (1.0 - db) + c1 * db;
    }
    out
}

/// Fuses consecutive pixel-wise point operations into a single full-image pass.
///
/// Instead of allocating `N - 1` intermediate full-frame buffers and reading /
/// writing VRAM/RAM `N` times, [`PixelStageFusion`] applies all stages to each
/// pixel in registers before storing the final RGBA8 pixel once.
#[derive(Clone, Debug, Default)]
pub struct PixelStageFusion {
    stages: Vec<PixelOp>,
}

impl PixelStageFusion {
    pub fn new() -> Self {
        Self { stages: Vec::new() }
    }

    pub fn from_stages(stages: Vec<PixelOp>) -> Result<Self, ComputeError> {
        for op in &stages {
            op.validate()?;
        }
        Ok(Self { stages })
    }

    pub fn push(&mut self, op: PixelOp) -> Result<&mut Self, ComputeError> {
        op.validate()?;
        self.stages.push(op);
        Ok(self)
    }

    pub fn with_stage(mut self, op: PixelOp) -> Result<Self, ComputeError> {
        self.push(op)?;
        Ok(self)
    }

    pub fn stages(&self) -> &[PixelOp] {
        &self.stages
    }

    pub fn len(&self) -> usize {
        self.stages.len()
    }

    pub fn is_empty(&self) -> bool {
        self.stages.is_empty()
    }

    /// Build a deterministic [`PipelineKey`] representing the stage topology
    /// (suitable for caching compiled WGSL/MSL/CUDA kernels per stage chain).
    pub fn pipeline_key(&self) -> PipelineKey {
        const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const FNV_PRIME: u64 = 0x0100_0000_01b3;

        let mut hash = FNV_OFFSET;
        let mut name = String::from("pixel_fusion:");
        for (idx, op) in self.stages.iter().enumerate() {
            if idx > 0 {
                name.push('>');
            }
            let tag = op.kind_tag();
            name.push_str(tag);
            for byte in tag.as_bytes() {
                hash ^= u64::from(*byte);
                hash = hash.wrapping_mul(FNV_PRIME);
            }
            hash ^= 0xff;
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        PipelineKey {
            name,
            stage_signature: hash,
        }
    }

    /// Execute all stages in a single full-image traversal (1 read + 1 write pass).
    pub fn execute_fused(&self, input: &Image) -> Result<Image, ComputeError> {
        input.validate().map_err(ComputeError::InvalidImage)?;
        if self.stages.is_empty() {
            return Err(ComputeError::EmptyPipeline);
        }
        let mut out = vec![0u8; input.pixels.len()];
        self.execute_fused_into(&input.pixels, &mut out)?;
        Ok(Image {
            width: input.width,
            height: input.height,
            pixels: out,
        })
    }

    /// Single-pass fused execution directly between raw RGBA8 slices.
    pub fn execute_fused_into(&self, src: &[u8], dst: &mut [u8]) -> Result<(), ComputeError> {
        if self.stages.is_empty() {
            return Err(ComputeError::EmptyPipeline);
        }
        if src.len() != dst.len() || src.len() % 4 != 0 {
            return Err(ComputeError::BufferSizeMismatch {
                expected: src.len(),
                actual: dst.len(),
            });
        }
        for (in_px, out_px) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
            let mut px = [in_px[0], in_px[1], in_px[2], in_px[3]];
            for stage in &self.stages {
                px = stage.apply_pixel(px);
            }
            out_px.copy_from_slice(&px);
        }
        Ok(())
    }

    /// Reference serial execution: runs each stage in a separate full-image pass.
    ///
    /// Provided as the oracle for parity verification tests (`execute_fused`
    /// must match `execute_serial` with 0 byte differences).
    pub fn execute_serial(&self, input: &Image) -> Result<Image, ComputeError> {
        input.validate().map_err(ComputeError::InvalidImage)?;
        if self.stages.is_empty() {
            return Err(ComputeError::EmptyPipeline);
        }
        let mut current = input.clone();
        for stage in &self.stages {
            let mut next = vec![0u8; current.pixels.len()];
            for (in_px, out_px) in current.pixels.chunks_exact(4).zip(next.chunks_exact_mut(4)) {
                let px = stage.apply_pixel([in_px[0], in_px[1], in_px[2], in_px[3]]);
                out_px.copy_from_slice(&px);
            }
            current.pixels = next;
        }
        Ok(current)
    }
}

/// Identity of the device that owns a resource handle or submission token.
///
/// A handle is only valid on the exact `(backend, device_index)` pair that
/// issued it. Multi-GPU hosts therefore can never confuse device 0's buffers
/// with device 1's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceResourceOwner {
    pub backend: Backend,
    /// Zero-based index of the device inside `backend`.
    pub device_index: u32,
}

impl DeviceResourceOwner {
    pub const fn new(backend: Backend, device_index: u32) -> Self {
        Self {
            backend,
            device_index,
        }
    }
}

impl fmt::Display for DeviceResourceOwner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.backend, self.device_index)
    }
}

/// Uniform, self-describing handle to a backend buffer.
///
/// The bare [`BufferId`] stays the allocation currency of [`ComputeBackend`];
/// this type adds the owner, byte length and usage so telemetry and the
/// cross-backend router can report exactly what was dispatched.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceBufferHandle {
    pub id: BufferId,
    pub owner: DeviceResourceOwner,
    pub byte_len: usize,
    pub usage: BufferUsage,
    /// Device generation that issued this handle.
    pub generation: DeviceGeneration,
}

/// Texel format of a [`DeviceTextureHandle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureFormat {
    /// 4 bytes per texel, 8-bit unsigned normalized RGBA. The format the
    /// pixel-stage fusion kernels operate on.
    Rgba8Unorm,
    /// 8 bytes per texel, 16-bit unsigned normalized RGBA (wide-gamut / 16-bit
    /// editing pipeline).
    Rgba16Unorm,
    /// 16 bytes per texel, 32-bit float RGBA (linear HDR working space).
    Rgba32Float,
}

impl TextureFormat {
    /// Size in bytes of one texel in this format.
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgba8Unorm => 4,
            Self::Rgba16Unorm => 8,
            Self::Rgba32Float => 16,
        }
    }

    /// Stable lowercase identifier for diagnostics and receipts.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rgba8Unorm => "rgba8unorm",
            Self::Rgba16Unorm => "rgba16unorm",
            Self::Rgba32Float => "rgba32float",
        }
    }
}

impl fmt::Display for TextureFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Uniform, self-describing handle to a backend 2D texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceTextureHandle {
    pub id: u64,
    pub owner: DeviceResourceOwner,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    /// Device generation that issued this handle.
    pub generation: DeviceGeneration,
}

impl DeviceTextureHandle {
    /// Total storage in bytes, or `None` if the dimensions overflow `usize`.
    pub fn byte_len(&self) -> Option<usize> {
        (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|texels| texels.checked_mul(self.format.bytes_per_pixel()))
    }
}

/// Uniform, self-describing handle to a backend tensor (mask, model input or
/// model output buffer).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceTensorHandle {
    pub id: u64,
    pub owner: DeviceResourceOwner,
    pub byte_len: usize,
    /// Bit width of one element (`8`, `16` or `32`).
    pub element_bits: u8,
    /// Device generation that issued this handle.
    pub generation: DeviceGeneration,
}

/// Monotonic generation counter for one device context.
///
/// Incremented whenever a backend is rebuilt after device loss, so a token or
/// resident handle issued by the previous context can be rejected instead of
/// being replayed against unrelated memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DeviceGeneration(pub u64);

impl DeviceGeneration {
    pub const INITIAL: Self = Self(1);
}

impl Default for DeviceGeneration {
    fn default() -> Self {
        Self::INITIAL
    }
}

/// Handle to one asynchronously submitted dispatch.
///
/// `generation` binds the token to the exact device context that accepted the
/// work; `resource_generation` is the generation all output resources must
/// still have when the work completes. A stale token is discarded safely.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SubmissionToken {
    pub id: u64,
    pub owner: DeviceResourceOwner,
    /// Process-relative submission timestamp in nanoseconds.
    pub submitted_at_ns: u64,
    /// Device context that accepted this submission.
    pub generation: DeviceGeneration,
    /// Generation every bound output resource had at submission time.
    pub resource_generation: DeviceGeneration,
}

impl SubmissionToken {
    /// Backward-compatible constructor: existing callers can build a token with
    /// the original three fields and get the initial device generation.
    pub const fn new(id: u64, owner: DeviceResourceOwner, submitted_at_ns: u64) -> Self {
        Self {
            id,
            owner,
            submitted_at_ns,
            generation: DeviceGeneration::INITIAL,
            resource_generation: DeviceGeneration::INITIAL,
        }
    }

    /// A token for the first submission in a device context.
    pub const fn at_generation(
        id: u64,
        owner: DeviceResourceOwner,
        submitted_at_ns: u64,
        generation: DeviceGeneration,
    ) -> Self {
        Self {
            id,
            owner,
            submitted_at_ns,
            generation,
            resource_generation: generation,
        }
    }

    /// Whether `other` names the same submission (ignoring informational time).
    pub fn matches(&self, other: &Self) -> bool {
        self.id == other.id
            && self.owner == other.owner
            && self.generation == other.generation
    }

    /// Whether this token still addresses live work on `(owner, generation)`.
    ///
    /// Both the device context generation and the bound resource generation
    /// must match: a token from a previous device context, or one whose output
    /// resources were re-created, may not complete against current memory.
    pub fn is_current(&self, owner: DeviceResourceOwner, generation: DeviceGeneration) -> bool {
        self.owner == owner
            && self.generation == generation
            && self.resource_generation == generation
    }

    /// Whether this token was issued by an older device context than
    /// `generation`. Such a token names expired work that must be cancelled or
    /// discarded rather than replayed.
    pub fn is_expired(&self, generation: DeviceGeneration) -> bool {
        self.generation < generation || self.resource_generation < generation
    }

    /// Whether `handle` is still a valid output for this token: same owner and
    /// the exact resource generation the token was submitted against.
    pub fn accepts_resource(&self, handle: &DeviceResourceHandle) -> bool {
        handle.owner() == self.owner
            && handle.generation() == self.resource_generation
            && handle.generation() == self.generation
    }
}

/// Fence / event state of a [`SubmissionToken`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SubmissionState {
    /// Queued but not yet started on the device.
    Pending,
    /// Fence signaled as started; the device is executing the dispatch.
    Running,
    /// Fence signaled as completed, results are safe to consume.
    Completed,
    /// Explicitly cancelled before completion; no further state transitions.
    Cancelled,
    /// Finished with an error, or the token is unknown to this backend.
    Failed(String),
}

impl SubmissionState {
    /// Stable identifier used by diagnostics and transition errors.
    pub const fn state_name(&self) -> &'static str {
        match self {
            Self::Pending => "Pending",
            Self::Running => "Running",
            Self::Completed => "Completed",
            Self::Cancelled => "Cancelled",
            Self::Failed(_) => "Failed",
        }
    }

    /// Whether this is a terminal state (no further transition is valid).
    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Completed | Self::Cancelled | Self::Failed(_))
    }

    /// Whether the device work has produced a usable result.
    pub fn is_completed(&self) -> bool {
        matches!(self, Self::Completed)
    }

    /// Whether the submission was explicitly cancelled.
    pub fn is_cancelled(&self) -> bool {
        matches!(self, Self::Cancelled)
    }

    /// Whether the fence is still queued or executing, i.e. it may still bind
    /// device resources and may still be cancelled.
    pub fn is_active(&self) -> bool {
        matches!(self, Self::Pending | Self::Running)
    }

    /// Whether `next` is a legal successor of this state.
    ///
    /// The only legal edges are:
    ///
    /// * `Pending -> Running | Completed | Cancelled | Failed`
    /// * `Running -> Completed | Cancelled | Failed`
    ///
    /// Terminal states have no successors. `Pending -> Completed` is allowed
    /// because the eager CPU reference finishes before `submit` returns; it
    /// never pretends to have observed a `Running` fence it did not see.
    pub fn can_transition_to(&self, next: &Self) -> bool {
        match self {
            Self::Pending => matches!(
                next,
                Self::Running | Self::Completed | Self::Cancelled | Self::Failed(_)
            ),
            Self::Running => matches!(
                next,
                Self::Completed | Self::Cancelled | Self::Failed(_)
            ),
            Self::Completed | Self::Cancelled | Self::Failed(_) => false,
        }
    }

    /// Apply `next`, rejecting transitions the state machine forbids.
    pub fn transition(&mut self, next: Self) -> Result<(), ComputeError> {
        if !self.can_transition_to(&next) {
            return Err(ComputeError::InvalidTransition {
                from: self.state_name(),
                to: next.state_name(),
            });
        }
        *self = next;
        Ok(())
    }
}

impl fmt::Display for SubmissionState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pending => f.write_str("Pending"),
            Self::Running => f.write_str("Running"),
            Self::Completed => f.write_str("Completed"),
            Self::Cancelled => f.write_str("Cancelled"),
            Self::Failed(reason) => write!(f, "Failed({reason})"),
        }
    }
}

/// One output bound to an asynchronous submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AsyncOutput {
    /// No device-side result; the backend produced a host image instead.
    None,
    /// Device buffer that will hold the fused RGBA8 result.
    Buffer(DeviceBufferHandle),
    /// Device texture that will hold the fused result.
    Texture(DeviceTextureHandle),
    /// Device tensor (mask / model output) that will hold the result.
    Tensor(DeviceTensorHandle),
}

impl AsyncOutput {
    /// Owner of the bound resource, if any.
    pub fn owner(&self) -> Option<DeviceResourceOwner> {
        match self {
            Self::None => None,
            Self::Buffer(handle) => Some(handle.owner),
            Self::Texture(handle) => Some(handle.owner),
            Self::Tensor(handle) => Some(handle.owner),
        }
    }

    /// Byte capacity of the bound resource, if known.
    pub fn byte_len(&self) -> Option<usize> {
        match self {
            Self::None => None,
            Self::Buffer(handle) => Some(handle.byte_len),
            Self::Texture(handle) => handle.byte_len(),
            Self::Tensor(handle) => Some(handle.byte_len),
        }
    }

    /// Typed handle for the bound resource, or `None` when the backend keeps
    /// its result in host memory ([`AsyncOutput::None`]).
    pub fn resource_handle(&self) -> Option<DeviceResourceHandle> {
        match self {
            Self::None => None,
            Self::Buffer(handle) => Some(DeviceResourceHandle::Buffer(*handle)),
            Self::Texture(handle) => Some(DeviceResourceHandle::Texture(*handle)),
            Self::Tensor(handle) => Some(DeviceResourceHandle::Tensor(*handle)),
        }
    }
}

/// Uniform handle to any device resource a submission may produce.
///
/// The CPU reference can return buffers, textures and tensors; a deferred GPU
/// backend hands back the resource it wrote so the caller can present it
/// without a host readback. Ownership and generation travel with the handle, so
/// a display or cache layer can reject a resource from another device or an
/// older device context before touching it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeviceResourceHandle {
    Buffer(DeviceBufferHandle),
    Texture(DeviceTextureHandle),
    Tensor(DeviceTensorHandle),
}

impl DeviceResourceHandle {
    /// Device that owns this resource.
    pub fn owner(&self) -> DeviceResourceOwner {
        match self {
            Self::Buffer(handle) => handle.owner,
            Self::Texture(handle) => handle.owner,
            Self::Tensor(handle) => handle.owner,
        }
    }

    /// Device context generation that issued this resource.
    pub fn generation(&self) -> DeviceGeneration {
        match self {
            Self::Buffer(handle) => handle.generation,
            Self::Texture(handle) => handle.generation,
            Self::Tensor(handle) => handle.generation,
        }
    }

    /// Storage in bytes, when the resource reports it.
    pub fn byte_len(&self) -> Option<usize> {
        match self {
            Self::Buffer(handle) => Some(handle.byte_len),
            Self::Texture(handle) => handle.byte_len(),
            Self::Tensor(handle) => Some(handle.byte_len),
        }
    }

    /// Stable lowercase kind tag for diagnostics.
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Buffer(_) => "buffer",
            Self::Texture(_) => "texture",
            Self::Tensor(_) => "tensor",
        }
    }

    /// Whether this handle belongs to `owner` in the current device context.
    pub fn is_valid_on(&self, owner: DeviceResourceOwner, generation: DeviceGeneration) -> bool {
        self.owner() == owner && self.generation() == generation
    }

    pub fn as_buffer(&self) -> Option<&DeviceBufferHandle> {
        match self {
            Self::Buffer(handle) => Some(handle),
            _ => None,
        }
    }

    pub fn as_texture(&self) -> Option<&DeviceTextureHandle> {
        match self {
            Self::Texture(handle) => Some(handle),
            _ => None,
        }
    }

    pub fn as_tensor(&self) -> Option<&DeviceTensorHandle> {
        match self {
            Self::Tensor(handle) => Some(handle),
            _ => None,
        }
    }

    /// The [`AsyncOutput`] form used by submission records.
    pub fn to_async_output(&self) -> AsyncOutput {
        match self {
            Self::Buffer(handle) => AsyncOutput::Buffer(*handle),
            Self::Texture(handle) => AsyncOutput::Texture(*handle),
            Self::Tensor(handle) => AsyncOutput::Tensor(*handle),
        }
    }
}

impl From<DeviceBufferHandle> for DeviceResourceHandle {
    fn from(handle: DeviceBufferHandle) -> Self {
        Self::Buffer(handle)
    }
}

impl From<DeviceTextureHandle> for DeviceResourceHandle {
    fn from(handle: DeviceTextureHandle) -> Self {
        Self::Texture(handle)
    }
}

impl From<DeviceTensorHandle> for DeviceResourceHandle {
    fn from(handle: DeviceTensorHandle) -> Self {
        Self::Tensor(handle)
    }
}

impl From<DeviceResourceHandle> for AsyncOutput {
    fn from(handle: DeviceResourceHandle) -> Self {
        handle.to_async_output()
    }
}

impl TryFrom<AsyncOutput> for DeviceResourceHandle {
    type Error = ComputeError;

    fn try_from(output: AsyncOutput) -> Result<Self, Self::Error> {
        output
            .resource_handle()
            .ok_or(ComputeError::InvalidParameter("submission has no device output"))
    }
}

/// Result of a non-blocking [`ComputeBackend::poll_submission`] call that also
/// carries the device output once the fence signals completion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsyncSubmissionOutput {
    pub token: SubmissionToken,
    pub state: SubmissionState,
    /// Device-side result handle, available only after completion.
    pub output: AsyncOutput,
    /// Host image for backends that materialize results in system memory.
    pub image: Option<Image>,
    /// Artificial fence/event latency in nanoseconds (diagnostic only).
    pub fence_ns: u64,
}

impl AsyncSubmissionOutput {
    pub fn new(token: SubmissionToken, state: SubmissionState, output: AsyncOutput) -> Self {
        Self {
            token,
            state,
            output,
            image: None,
            fence_ns: 0,
        }
    }

    pub fn with_image(mut self, image: Image) -> Self {
        self.image = Some(image);
        self
    }

    pub fn with_fence_ns(mut self, fence_ns: u64) -> Self {
        self.fence_ns = fence_ns;
        self
    }

    pub fn is_complete(&self) -> bool {
        self.state.is_completed()
    }

    /// Typed device handle for the bound output, if any.
    ///
    /// A deferred backend that keeps the result on the device returns this
    /// instead of a host [`Image`]; a caller can pass it straight to a display
    /// or caching layer and avoid the readback entirely.
    pub fn resource(&self) -> Option<DeviceResourceHandle> {
        self.output.resource_handle()
    }

    /// Whether the result lives on the device rather than in `image`.
    pub fn is_device_resident(&self) -> bool {
        self.resource().is_some()
    }
}

/// Kind of a long-lived device resource tracked by [`ResidentResourceRegistry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResidentKind {
    Mask,
    Lut,
    Intermediate,
}

/// One leased resident device resource.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentLease {
    pub id: u64,
    pub kind: ResidentKind,
    pub owner: DeviceResourceOwner,
    pub generation: DeviceGeneration,
    pub byte_len: usize,
    /// Number of in-flight dispatches that still reference this resource.
    pub holders: u32,
    /// Whether the backing memory can be recycled (free pool / release).
    pub reclaimable: bool,
}

/// Keeps GPU masks, LUTs and intermediate images alive until every submission
/// that read or wrote them has left the device queue.
///
/// A lease's `holders` count is incremented when a chain is submitted and
/// decremented on completion/cancellation. Only zero-holder leases may be
/// released. Device loss bumps the generation, dropping all stale leases.
#[derive(Clone, Debug)]
pub struct ResidentResourceRegistry {
    next_id: u64,
    generation: DeviceGeneration,
    leases: HashMap<u64, ResidentLease>,
}

impl Default for ResidentResourceRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ResidentResourceRegistry {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            generation: DeviceGeneration::INITIAL,
            leases: HashMap::new(),
        }
    }

    pub fn generation(&self) -> DeviceGeneration {
        self.generation
    }

    pub fn lease_count(&self) -> usize {
        self.leases.len()
    }

    pub fn resident_bytes(&self) -> u64 {
        self.leases.values().map(|lease| lease.byte_len as u64).sum()
    }

    /// Register a resident resource and return its stable lease id.
    pub fn register(
        &mut self,
        kind: ResidentKind,
        owner: DeviceResourceOwner,
        byte_len: usize,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.leases.insert(
            id,
            ResidentLease {
                id,
                kind,
                owner,
                generation: self.generation,
                byte_len,
                holders: 0,
                reclaimable: true,
            },
        );
        id
    }

    /// Add one in-flight holder to each lease, rejecting stale/missing ones.
    pub fn retain(&mut self, ids: &[u64]) -> Result<(), ComputeError> {
        self.assert_generation(ids)?;
        for id in ids {
            let lease = self
                .leases
                .get_mut(id)
                .ok_or_else(|| ComputeError::ResourceNotResident(format!("lease {id} is unknown")))?;
            lease.holders = lease
                .holders
                .checked_add(1)
                .ok_or(ComputeError::BudgetExceeded("resident lease holder overflow".into()))?;
            lease.reclaimable = false;
        }
        Ok(())
    }

    /// Release one in-flight holder from each lease.
    pub fn release_holder(&mut self, id: u64) -> Result<(), ComputeError> {
        match self.leases.get_mut(&id) {
            Some(lease) => {
                lease.holders = lease.holders.saturating_sub(1);
                if lease.holders == 0 {
                    lease.reclaimable = true;
                }
                Ok(())
            }
            None => Err(ComputeError::ResourceNotResident(format!(
                "lease {id} is unknown"
            ))),
        }
    }

    /// Same as [`Self::release_holder`], ignoring leases already invalidated by
    /// device loss (stale holders no longer pin current memory).
    pub fn release_holders_stale_ok(&mut self, ids: &[u64]) {
        for id in ids {
            let _ = self.release_holder(*id);
        }
    }

    /// Whether a lease may be reclaimed right now.
    pub fn can_reclaim(&self, id: u64) -> bool {
        self.leases
            .get(&id)
            .is_some_and(|lease| lease.holders == 0 && lease.reclaimable)
    }

    /// Reclaim all idle leases, returning their ids so the caller can free the
    /// corresponding device buffers. In-flight resources are never reclaimed.
    pub fn reclaim_idle(&mut self) -> Vec<u64> {
        let idle: Vec<u64> = self
            .leases
            .iter()
            .filter(|(_, lease)| lease.holders == 0 && lease.reclaimable)
            .map(|(id, _)| *id)
            .collect();
        for id in &idle {
            self.leases.remove(id);
        }
        idle
    }

    /// Explicitly unregister a lease; fails while submissions still hold it.
    pub fn unregister(&mut self, id: u64) -> Result<(), ComputeError> {
        if self.leases.get(&id).is_some_and(|lease| lease.holders > 0) {
            return Err(ComputeError::ResourceNotResident(format!(
                "lease {id} still has in-flight holders"
            )));
        }
        self.leases
            .remove(&id)
            .ok_or_else(|| ComputeError::ResourceNotResident(format!("lease {id} is unknown")))?;
        Ok(())
    }

    /// Bump the device generation after device loss, dropping all stale leases.
    /// Tokens issued before the bump cannot pin memory from the new context.
    pub fn on_device_lost(&mut self) -> DeviceGeneration {
        self.generation.0 += 1;
        self.leases.clear();
        self.generation
    }

    fn assert_generation(&self, ids: &[u64]) -> Result<(), ComputeError> {
        for id in ids {
            match self.leases.get(id) {
                Some(lease) if lease.generation == self.generation => {}
                Some(_) => {
                    return Err(ComputeError::StaleSubmission(format!(
                        "resident lease {id} belongs to an older device generation"
                    )))
                }
                None => {
                    return Err(ComputeError::ResourceNotResident(format!(
                        "resident lease {id} is unknown"
                    )))
                }
            }
        }
        Ok(())
    }
}

/// Severity of memory pressure reported by [`ComputeMemoryBudget`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryPressureLevel {
    /// Usage below the elevated watermark; keep warm pools as they are.
    #[default]
    Nominal,
    /// Usage crosses the elevated watermark; idle pool memory may be reclaimed.
    Elevated,
    /// Usage crosses the critical watermark; reclaim aggressively and refuse
    /// new large resident allocations until pressure drops.
    Critical,
}

impl MemoryPressureLevel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nominal => "nominal",
            Self::Elevated => "elevated",
            Self::Critical => "critical",
        }
    }

    /// Whether the router's pressure-reclaim pass should free idle memory.
    pub const fn triggers_reclaim(self) -> bool {
        !matches!(self, Self::Nominal)
    }

    /// Whether new large resident allocations should be refused.
    pub const fn refuses_allocations(self) -> bool {
        matches!(self, Self::Critical)
    }
}

impl fmt::Display for MemoryPressureLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Pressure-aware memory limits shared by the router and its backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeMemoryBudget {
    /// Hard ceiling for live device-resident bytes.
    pub max_vram_bytes: u64,
    /// Hard ceiling for host staging / reusable pool bytes.
    pub max_host_staging_bytes: u64,
    /// Pressure level computed for the last observed usage.
    pub pressure_level: MemoryPressureLevel,
}

impl Default for ComputeMemoryBudget {
    fn default() -> Self {
        Self::desktop_default()
    }
}

impl ComputeMemoryBudget {
    /// Conservative mobile limit (512 MiB VRAM / 64 MiB staging).
    pub const fn mobile_default() -> Self {
        Self {
            max_vram_bytes: 512 * 1024 * 1024,
            max_host_staging_bytes: 64 * 1024 * 1024,
            pressure_level: MemoryPressureLevel::Nominal,
        }
    }

    /// Desktop limit (2 GiB VRAM / 256 MiB staging).
    pub const fn desktop_default() -> Self {
        Self {
            max_vram_bytes: 2048 * 1024 * 1024,
            max_host_staging_bytes: 256 * 1024 * 1024,
            pressure_level: MemoryPressureLevel::Nominal,
        }
    }

    /// Alias kept for callers that used the short constructor name.
    pub const fn mobile() -> Self {
        Self::mobile_default()
    }

    /// Alias kept for callers that used the short constructor name.
    pub const fn desktop() -> Self {
        Self::desktop_default()
    }

    /// Builds a budget from explicit ceilings.
    pub const fn new(max_vram_bytes: u64, max_host_staging_bytes: u64) -> Self {
        Self {
            max_vram_bytes,
            max_host_staging_bytes,
            pressure_level: MemoryPressureLevel::Nominal,
        }
    }

    /// Stateless watermark classification (75% elevated, 90% critical).
    pub fn classify_usage(
        vram_used: u64,
        staging_used: u64,
        max_vram_bytes: u64,
        max_host_staging_bytes: u64,
    ) -> MemoryPressureLevel {
        fn ratio_level(used: u64, max: u64) -> MemoryPressureLevel {
            if max == 0 {
                return if used == 0 {
                    MemoryPressureLevel::Nominal
                } else {
                    MemoryPressureLevel::Critical
                };
            }
            if used.saturating_mul(100) >= max.saturating_mul(90) {
                MemoryPressureLevel::Critical
            } else if used.saturating_mul(100) >= max.saturating_mul(75) {
                MemoryPressureLevel::Elevated
            } else {
                MemoryPressureLevel::Nominal
            }
        }
        ratio_level(vram_used, max_vram_bytes)
            .max(ratio_level(staging_used, max_host_staging_bytes))
    }

    /// Classifies raw usage against this budget's two ceilings.
    pub fn classify(&self, vram_used: u64, staging_used: u64) -> MemoryPressureLevel {
        Self::classify_usage(
            vram_used,
            staging_used,
            self.max_vram_bytes,
            self.max_host_staging_bytes,
        )
    }

    /// Whether either ceiling is exceeded.
    pub fn is_exceeded(&self, vram_used: u64, staging_used: u64) -> bool {
        (self.max_vram_bytes > 0 && vram_used > self.max_vram_bytes)
            || (self.max_host_staging_bytes > 0 && staging_used > self.max_host_staging_bytes)
    }

    /// Whether memory pressure is high enough to require reclaiming idle pools.
    pub const fn is_pressured(self) -> bool {
        self.pressure_level.triggers_reclaim()
    }

    /// Records `level` and returns the updated budget.
    pub fn with_pressure_level(mut self, level: MemoryPressureLevel) -> Self {
        self.pressure_level = level;
        self
    }

    /// Clamp pressure into `0..=2` and map it onto a [`MemoryPressureLevel`].
    pub fn with_pressure(mut self, level: u8) -> Self {
        self.pressure_level = match level {
            0 => MemoryPressureLevel::Nominal,
            1 => MemoryPressureLevel::Elevated,
            _ => MemoryPressureLevel::Critical,
        };
        self
    }

    /// Recomputes and stores the pressure level for the observed usage.
    pub fn refresh_pressure(
        &mut self,
        vram_used: u64,
        staging_used: u64,
    ) -> MemoryPressureLevel {
        self.pressure_level = self.classify(vram_used, staging_used);
        self.pressure_level
    }

    /// Check a prospective resident allocation against both ceilings.
    pub fn can_allocate(self, vram_bytes: u64, staging_bytes: u64) -> bool {
        !self.pressure_level.refuses_allocations()
            && (self.max_vram_bytes == 0 || vram_bytes <= self.max_vram_bytes)
            && (self.max_host_staging_bytes == 0 || staging_bytes <= self.max_host_staging_bytes)
    }
}

/// Cross-backend receipt for one routed pixel-fusion dispatch.
///
/// Unlike [`ExecutionReceipt`] (backend-local pipeline identity), this receipt
/// is uniform across CUDA, WGPU, Metal and CPU so a caller can log one record
/// per dispatch regardless of the backend that actually ran.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnifiedDispatchReceipt {
    /// Device that owns the source/destination resources.
    pub owner: DeviceResourceOwner,
    /// Kernel entry point that was launched.
    pub kernel: String,
    /// Launch grid in work-groups.
    pub grid: [u32; 3],
    /// Thread block in threads per work-group.
    pub block: [u32; 3],
    /// Host-to-device bytes moved by this dispatch.
    pub h2d_bytes: u64,
    /// Device-to-host bytes moved by this dispatch.
    pub d2h_bytes: u64,
    /// Wall-clock time of the dispatch in nanoseconds.
    pub wall_ns: u64,
    /// `Some(reason)` only when a different execution path than the requested
    /// backend produced the result.
    pub fallback_reason: Option<String>,
}

/// Kernel name stamped into [`UnifiedDispatchReceipt`] for fused pixel stages.
pub const PIXEL_FUSION_KERNEL_NAME: &str = "pixel_fusion";

impl UnifiedDispatchReceipt {
    /// Builds a receipt for the fused pixel-stage kernel.
    pub fn new(
        owner: DeviceResourceOwner,
        grid: [u32; 3],
        block: [u32; 3],
        h2d_bytes: u64,
        d2h_bytes: u64,
        wall_ns: u64,
        fallback_reason: Option<String>,
    ) -> Self {
        Self {
            owner,
            kernel: PIXEL_FUSION_KERNEL_NAME.to_string(),
            grid,
            block,
            h2d_bytes,
            d2h_bytes,
            wall_ns,
            fallback_reason,
        }
    }

    /// Overrides the kernel name (for backends with specialized entry points).
    pub fn with_kernel(mut self, kernel: impl Into<String>) -> Self {
        self.kernel = kernel.into();
        self
    }

    /// Whether the result came from a fallback path rather than the requested
    /// backend.
    pub fn fell_back(&self) -> bool {
        self.fallback_reason.is_some()
    }
}

/// One stage of a resident chain: fused pixel work from `src` into `dst`.
#[derive(Clone, Debug)]
pub struct ChainDispatchStep {
    pub src: DeviceBufferHandle,
    pub dst: DeviceBufferHandle,
    pub width: u32,
    pub height: u32,
    /// Fused pixel operations submitted as one device dispatch for this stage.
    pub fusion: PixelStageFusion,
    /// Resident LUT/mask lease ids that must outlive this step.
    pub pinned: Vec<u64>,
}

impl ChainDispatchStep {
    pub fn new(
        src: DeviceBufferHandle,
        dst: DeviceBufferHandle,
        width: u32,
        height: u32,
        fusion: PixelStageFusion,
    ) -> Self {
        Self {
            src,
            dst,
            width,
            height,
            fusion,
            pinned: Vec::new(),
        }
    }

    pub fn with_pinned(mut self, pinned: Vec<u64>) -> Self {
        self.pinned = pinned;
        self
    }
}

/// Receipt covering an entire chain of resident dispatches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainDispatchReceipt {
    pub backend: Backend,
    /// Device that owns the chain's input/output buffers.
    pub owner: DeviceResourceOwner,
    /// Number of operator groups in the chain (alias of `stages`).
    pub chain_len: usize,
    /// Number of resident stages (operator groups) dispatched.
    pub stages: usize,
    /// Total number of fused pixel stages across every group.
    pub fused_stages: usize,
    pub pixel_count: usize,
    pub memory_passes: usize,
    pub bytes_read: u64,
    pub bytes_written: u64,
    /// Host readback performed by this chain. A resident chain must report `0`.
    pub d2h_bytes: u64,
    /// Alias of `d2h_bytes` for generic host-transfer accounting.
    pub readbacks: u64,
    /// Fence-backed asynchronous submission, when the backend defers execution.
    pub token: Option<SubmissionToken>,
    /// `Some(reason)` only when a different execution path produced the result.
    pub fallback_reason: Option<String>,
}

impl ChainDispatchReceipt {
    pub fn is_resident(&self) -> bool {
        self.d2h_bytes == 0
    }

    /// Whether the whole chain stayed on the device without a host round trip.
    pub fn stayed_resident(&self) -> bool {
        self.fallback_reason.is_none() && self.readbacks == 0
    }

    /// Compatibility constructor for backends that only track the original
    /// chain fields. Defaults to the CPU owner with no fallback.
    pub fn new(
        owner: DeviceResourceOwner,
        stages: usize,
        pixel_count: usize,
        bytes_read: u64,
        bytes_written: u64,
        d2h_bytes: u64,
        token: Option<SubmissionToken>,
    ) -> Self {
        Self {
            backend: owner.backend,
            owner,
            chain_len: stages,
            stages,
            fused_stages: 0,
            pixel_count,
            memory_passes: stages,
            bytes_read,
            bytes_written,
            d2h_bytes,
            readbacks: d2h_bytes,
            token,
            fallback_reason: None,
        }
    }
}

/// Process-relative submission timestamp in nanoseconds.
///
/// Tokens are ordered by their monotonically increasing `id`, not by this
/// timestamp; the timestamp is informational metadata for telemetry.
pub(crate) fn process_rel_ns() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(Instant::now)
        .elapsed()
        .as_nanos()
        .min(u64::MAX as u128) as u64
}

/// Platform-neutral compute backend interface for CPU, CUDA, Metal, Vulkan/WGPU,
/// and reserved NPU implementations.
pub trait ComputeBackend {
    /// Backend family identity.
    fn backend(&self) -> Backend;

    /// Device capability probe reported by this backend.
    fn probe(&self) -> DeviceProbe;

    /// Allocate (or reuse from pool) a buffer of `byte_len` bytes.
    fn allocate_buffer(
        &mut self,
        byte_len: usize,
        usage: BufferUsage,
    ) -> Result<BufferId, ComputeError>;

    /// Return a buffer to the backend's reuse pool.
    fn release_buffer(&mut self, id: BufferId) -> Result<(), ComputeError>;

    /// Copy host bytes into a managed buffer.
    fn upload_buffer(&mut self, id: BufferId, data: &[u8]) -> Result<(), ComputeError>;

    /// Copy managed buffer bytes back to host memory.
    fn download_buffer(&self, id: BufferId) -> Result<Vec<u8>, ComputeError>;

    /// Compile or fetch a cached pipeline handle for a fused pixel pipeline.
    fn get_or_compile_pipeline(
        &mut self,
        fusion: &PixelStageFusion,
    ) -> Result<PipelineHandle, ComputeError>;

    /// Block until all previously submitted device work completes.
    fn synchronize(&mut self) -> Result<(), ComputeError>;

    /// Dispatch a [`PixelStageFusion`] pipeline over an RGBA8 image in a single pass.
    fn dispatch_pixel_fusion(
        &mut self,
        input: &Image,
        fusion: &PixelStageFusion,
    ) -> Result<(Image, ExecutionReceipt), ComputeError>;

    /// Current buffer pool statistics.
    fn pool_stats(&self) -> BufferPoolStats;

    /// Current pipeline cache statistics.
    fn pipeline_cache_stats(&self) -> PipelineCacheStats;

    // ---- Unified resource and asynchronous scheduling contract -------------
    //
    // Every method below has a default implementation, so existing backends
    // (CUDA, Metal, WGPU, HIP, SYCL) keep compiling unchanged and explicitly
    // refuse capabilities they do not implement instead of pretending success.

    /// Zero-based index of the device this backend instance targets.
    fn device_index(&self) -> u32 {
        0
    }

    /// Allocate a `width x height` texture in `format`.
    fn allocate_texture(
        &mut self,
        width: u32,
        height: u32,
        format: TextureFormat,
    ) -> Result<DeviceTextureHandle, ComputeError> {
        let _ = (width, height, format);
        Err(ComputeError::BackendUnavailable(
            "this backend does not implement texture allocation",
        ))
    }

    /// Release a texture previously returned by [`Self::allocate_texture`].
    fn release_texture(&mut self, handle: DeviceTextureHandle) -> Result<(), ComputeError> {
        let _ = handle;
        Err(ComputeError::BackendUnavailable(
            "this backend does not implement texture release",
        ))
    }

    /// Copy host bytes into a texture.
    fn upload_texture(
        &mut self,
        handle: &DeviceTextureHandle,
        data: &[u8],
    ) -> Result<(), ComputeError> {
        let _ = (handle, data);
        Err(ComputeError::BackendUnavailable(
            "this backend does not implement texture upload",
        ))
    }

    /// Copy texture bytes back to host memory.
    fn download_texture(&self, handle: &DeviceTextureHandle) -> Result<Vec<u8>, ComputeError> {
        let _ = handle;
        Err(ComputeError::BackendUnavailable(
            "this backend does not implement texture download",
        ))
    }

    /// Dispatch a [`PixelStageFusion`] from one device buffer into another.
    ///
    /// Both buffers must already reside on this backend, so a router that wraps
    /// this call attributes no host transfer to it.
    fn dispatch_pixel_fusion_buffer(
        &mut self,
        src: BufferId,
        dst: BufferId,
        width: u32,
        height: u32,
        fusion: &PixelStageFusion,
    ) -> Result<ExecutionReceipt, ComputeError> {
        let _ = (src, dst, width, height, fusion);
        Err(ComputeError::BackendUnavailable(
            "this backend does not implement buffer-to-buffer pixel fusion",
        ))
    }

    /// Submit a chain of fused stages over already-resident device buffers.
    ///
    /// Every stage reads the previous stage's output buffer and writes the next
    /// one, so no intermediate result crosses the PCIe bus. The caller keeps the
    /// handles alive (or registers them with a [`ResidentResourceRegistry`])
    /// until the returned fence completes. Backends without a native chain
    /// implementation refuse explicitly; the router may fall back in
    /// `AutoFallback` mode.
    fn dispatch_chain_buffer(
        &mut self,
        steps: &[ChainDispatchStep],
    ) -> Result<ChainDispatchReceipt, ComputeError> {
        let _ = steps;
        Err(ComputeError::BackendUnavailable(
            "this backend does not implement resident chain dispatch",
        ))
    }

    /// Reconfigure the backend after a device-loss event.
    ///
    /// The default refuses so backends cannot silently reuse dead handles.
    fn rebuild_after_device_loss(&mut self) -> Result<(), ComputeError> {
        Err(ComputeError::BackendUnavailable(
            "this backend does not implement device-loss recovery",
        ))
    }

    /// Dispatch a [`PixelStageFusion`] between two device textures.
    fn dispatch_pixel_fusion_texture(
        &mut self,
        src: &DeviceTextureHandle,
        dst: &DeviceTextureHandle,
        fusion: &PixelStageFusion,
    ) -> Result<ExecutionReceipt, ComputeError> {
        let _ = (src, dst, fusion);
        Err(ComputeError::BackendUnavailable(
            "this backend does not implement texture-to-texture pixel fusion",
        ))
    }

    /// Submit a [`PixelStageFusion`] without requiring the caller to block.
    ///
    /// The eager CPU reference runs the fusion inline and returns the finished
    /// image together with a [`SubmissionToken`] that already polls
    /// [`SubmissionState::Completed`]. A deferred backend may instead report
    /// [`SubmissionState::Pending`] until the device work finishes; backends
    /// without submission tracking refuse explicitly.
    fn submit_pixel_fusion_async(
        &mut self,
        input: &Image,
        fusion: &PixelStageFusion,
    ) -> Result<(Image, SubmissionToken), ComputeError> {
        let _ = (input, fusion);
        Err(ComputeError::BackendUnavailable(
            "this backend does not implement asynchronous submission",
        ))
    }

    /// Submit a fused dispatch whose result is bound to a device resource.
    ///
    /// `output` selects a resident buffer/texture/tensor handle; the returned
    /// [`AsyncSubmissionOutput`] starts in `Pending` and exposes that handle as
    /// its output. Fence state transitions are queried with
    /// [`Self::poll_submission`]. Backends may keep `image` empty when the result
    /// stays on the device.
    fn submit_fusion_async_resident(
        &mut self,
        _input: &Image,
        _fusion: &PixelStageFusion,
        _output: AsyncOutput,
    ) -> Result<AsyncSubmissionOutput, ComputeError> {
        Err(ComputeError::BackendUnavailable(
            "this backend does not implement resident asynchronous submission",
        ))
    }

    /// Submit a fused dispatch bound to `output` while pinning resident leases.
    ///
    /// `pinned` names [`ResidentResourceRegistry`] leases (LUTs, masks,
    /// intermediates) that the submission reads. They must stay alive until the
    /// fence is terminal; the backend holds one lease per id and releases it on
    /// completion, cancellation or failure. Backends without lease pinning keep
    /// the old behaviour through this default, which ignores `pinned` and
    /// forwards to [`Self::submit_fusion_async_resident`]; callers that need a
    /// hard guarantee must use a backend that overrides it.
    fn submit_fusion_async_resident_pinned(
        &mut self,
        input: &Image,
        fusion: &PixelStageFusion,
        output: AsyncOutput,
        pinned: &[u64],
    ) -> Result<AsyncSubmissionOutput, ComputeError> {
        let _ = pinned;
        self.submit_fusion_async_resident(input, fusion, output)
    }

    /// Non-blocking completion check for a [`SubmissionToken`].
    fn poll_submission(&self, token: SubmissionToken) -> SubmissionState {
        SubmissionState::Failed(format!(
            "backend {} does not track submission {}",
            self.backend(),
            token.id
        ))
    }

    /// Non-blocking poll that also carries the bound device output and an
    /// optional host image. The default is a thin wrapper over
    /// [`Self::poll_submission`] with no bound output, so existing backends keep
    /// compiling unchanged.
    fn poll_submission_output(&self, token: SubmissionToken) -> AsyncSubmissionOutput {
        let state = self.poll_submission(token);
        AsyncSubmissionOutput::new(token, state, AsyncOutput::None)
    }

    /// Device resource produced by a submission, if it has one and is complete.
    ///
    /// This is the readback-free accessor: it never materializes an [`Image`].
    fn poll_submission_resource(&self, token: SubmissionToken) -> Option<DeviceResourceHandle> {
        let output = self.poll_submission_output(token);
        if output.state.is_completed() {
            output.resource()
        } else {
            None
        }
    }

    /// Cancel a queued submission. Returns `true` when this call performed the
    /// cancellation; already-completed or unknown tokens return `false`.
    ///
    /// Only `Pending` and `Running` fences are cancellable. Default
    /// implementations without a scheduler cannot cancel.
    fn cancel_submission(&mut self, token: SubmissionToken) -> bool {
        let _ = token;
        false
    }
}

#[derive(Debug)]
struct PooledEntry {
    data: Vec<u8>,
    usage: BufferUsage,
}

/// Host-side storage for one CPU reference texture.
#[derive(Debug)]
struct TextureEntry {
    width: u32,
    height: u32,
    format: TextureFormat,
    data: Vec<u8>,
}

/// Exact storage size of a texture, rejecting zero dimensions and overflow.
fn texture_byte_len(
    width: u32,
    height: u32,
    format: TextureFormat,
) -> Result<usize, ComputeError> {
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

/// Validate that a resident async output can hold a fused RGBA8 result.
///
/// Ownership and generation are checked here, before the submission is queued,
/// so work is never accepted against another device's memory or a resource that
/// outlived its device context. Capacity, format and write usage are checked
/// too: a submission that could never write its bound resource is refused at
/// submit time instead of failing silently at fence completion.
fn validate_resident_output(
    output: &AsyncOutput,
    input: &Image,
    owner: DeviceResourceOwner,
    generation: DeviceGeneration,
) -> Result<(), ComputeError> {
    let expected = input.pixels.len();
    match output {
        AsyncOutput::None => Ok(()),
        AsyncOutput::Buffer(handle) => {
            if handle.owner != owner || handle.generation != generation {
                return Err(ComputeError::StaleSubmission(format!(
                    "async output buffer {} is not resident on the current device context",
                    handle.id.0
                )));
            }
            if !handle.usage.is_writable() {
                return Err(ComputeError::InvalidParameter(
                    "async output buffer is not writable",
                ));
            }
            if handle.byte_len != expected {
                return Err(ComputeError::BufferSizeMismatch {
                    expected,
                    actual: handle.byte_len,
                });
            }
            Ok(())
        }
        AsyncOutput::Texture(handle) => {
            if handle.owner != owner || handle.generation != generation {
                return Err(ComputeError::StaleSubmission(format!(
                    "async output texture {} is not resident on the current device context",
                    handle.id
                )));
            }
            if handle.format != TextureFormat::Rgba8Unorm {
                return Err(ComputeError::InvalidParameter(
                    "async texture output must be Rgba8Unorm",
                ));
            }
            let actual = handle.byte_len().unwrap_or(0);
            if handle.width != input.width || handle.height != input.height || actual != expected {
                return Err(ComputeError::BufferSizeMismatch { expected, actual });
            }
            Ok(())
        }
        AsyncOutput::Tensor(handle) => {
            if handle.owner != owner || handle.generation != generation {
                return Err(ComputeError::StaleSubmission(format!(
                    "async output tensor {} is not resident on the current device context",
                    handle.id
                )));
            }
            Err(ComputeError::InvalidParameter(
                "pixel fusion cannot be written into a tensor output",
            ))
        }
    }
}

/// Deferred work retained by the CPU reference until its fence completes.
#[derive(Debug)]
struct PendingSubmissionWork {
    input: Image,
    fusion: PixelStageFusion,
    output: AsyncOutput,
}

impl PendingSubmissionWork {
    fn execute(&self) -> Result<Vec<u8>, ComputeError> {
        let mut out = vec![0u8; self.input.pixels.len()];
        self.fusion.execute_fused_into(&self.input.pixels, &mut out)?;
        Ok(out)
    }
}

/// Deterministic CPU reference implementation of [`ComputeBackend`].
///
/// Serves as the universal byte-exact ground truth across all platforms
/// (Windows x86_64/ARM64, macOS, Linux) and verifies buffer pooling, pipeline
/// caching, and single-pass stage fusion semantics without hardware dependencies.
#[derive(Debug)]
pub struct CpuComputeBackend {
    next_buffer_id: u64,
    next_pipeline_id: u64,
    active_buffers: HashMap<BufferId, PooledEntry>,
    free_pool: Vec<Vec<u8>>,
    allocations: u64,
    reuses: u64,
    pipeline_cache: HashMap<PipelineKey, PipelineHandle>,
    cache_hits: u64,
    cache_misses: u64,
    max_dimension: u32,
    next_texture_id: u64,
    textures: HashMap<u64, TextureEntry>,
    next_submission_id: u64,
    submissions: HashMap<u64, SubmissionState>,
    /// Device output bound to each asynchronous submission.
    submission_outputs: HashMap<u64, AsyncOutput>,
    /// Host image materialized on completion (deferred submissions).
    submission_images: HashMap<u64, Image>,
    /// Token that issued each live submission, so generation/version checks do
    /// not have to trust the caller's copy.
    submission_tokens: HashMap<u64, SubmissionToken>,
    /// Work retained for deferred resident submissions. It is executed when
    /// the fence completes, which is what actually populates the bound device
    /// resource; a host [`Image`] is not required.
    submission_work: HashMap<u64, PendingSubmissionWork>,
    /// Resident leases pinned by each in-flight submission.
    submission_leases: HashMap<u64, Vec<u64>>,
    /// Device context generation, bumped on device-loss rebuild.
    generation: DeviceGeneration,
    /// Fence order used to drive `Pending -> Running -> Completed` transitions.
    submission_order: Vec<u64>,
    resident: ResidentResourceRegistry,
    budget: ComputeMemoryBudget,
}

impl Default for CpuComputeBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuComputeBackend {
    pub fn new() -> Self {
        Self {
            next_buffer_id: 1,
            next_pipeline_id: 1,
            active_buffers: HashMap::new(),
            free_pool: Vec::new(),
            allocations: 0,
            reuses: 0,
            pipeline_cache: HashMap::new(),
            cache_hits: 0,
            cache_misses: 0,
            max_dimension: 32768,
            next_texture_id: 1,
            textures: HashMap::new(),
            next_submission_id: 1,
            submissions: HashMap::new(),
            submission_outputs: HashMap::new(),
            submission_images: HashMap::new(),
            submission_tokens: HashMap::new(),
            submission_work: HashMap::new(),
            submission_leases: HashMap::new(),
            generation: DeviceGeneration::INITIAL,
            submission_order: Vec::new(),
            resident: ResidentResourceRegistry::new(),
            budget: ComputeMemoryBudget::desktop(),
        }
    }

    /// Resource owner identity stamped into every handle this backend issues.
    pub fn owner(&self) -> DeviceResourceOwner {
        DeviceResourceOwner::new(Backend::Cpu, 0)
    }

    /// Self-describing handle for a live buffer, or `None` if it was released.
    pub fn buffer_handle(&self, id: BufferId) -> Option<DeviceBufferHandle> {
        self.active_buffers.get(&id).map(|entry| DeviceBufferHandle {
            id,
            owner: self.owner(),
            byte_len: entry.data.len(),
            usage: entry.usage,
            generation: self.generation,
        })
    }

    /// Clear all idle buffers retained in the reuse pool.
    pub fn trim_pool(&mut self) {
        self.free_pool.clear();
    }

    /// Drop every finished submission record from the token table.
    ///
    /// Lease pins are released before the record disappears, so pruning a
    /// completed or cancelled submission can never leak a resident lease.
    pub fn prune_finished_submissions(&mut self) {
        let finished: Vec<u64> = self
            .submissions
            .iter()
            .filter(|(_, state)| state.is_terminal())
            .map(|(id, _)| *id)
            .collect();
        for id in &finished {
            self.release_submission_pins(*id);
        }
        self.submissions.retain(|_, state| !state.is_terminal());
        self.submission_outputs
            .retain(|id, _| self.submissions.contains_key(id));
        self.submission_images
            .retain(|id, _| self.submissions.contains_key(id));
        self.submission_tokens
            .retain(|id, _| self.submissions.contains_key(id));
        self.submission_work
            .retain(|id, _| self.submissions.contains_key(id));
        self.submission_leases
            .retain(|id, _| self.submissions.contains_key(id));
        self.submission_order
            .retain(|id| self.submissions.contains_key(id));
    }

    /// Release the resident lease holders pinned by one submission and drop
    /// work retained for it. Safe to call more than once.
    fn release_submission_pins(&mut self, id: u64) {
        if let Some(leases) = self.submission_leases.remove(&id) {
            self.resident.release_holders_stale_ok(&leases);
        }
        self.submission_work.remove(&id);
    }

    /// Apply a terminal (or running) transition and release its pins.
    fn finish_submission(&mut self, id: u64, next: SubmissionState) {
        let changed = match self.submissions.get_mut(&id) {
            Some(state) => state.transition(next).is_ok(),
            None => false,
        };
        if changed {
            self.release_submission_pins(id);
        }
    }

    /// Whether `token` is the exact token this backend issued for its id.
    fn submission_token_matches(&self, token: SubmissionToken) -> bool {
        self.submission_tokens
            .get(&token.id)
            .is_some_and(|stored| stored.matches(&token))
    }

    /// Execute retained deferred work into its bound device output.
    ///
    /// A buffer/texture output stays on the device and yields no host image; an
    /// [`AsyncOutput::None`] output is the only case that materializes pixels on
    /// the host. This is what makes a device-handle submission real instead of
    /// a token that never writes its resource.
    fn execute_pending_submission(&mut self, id: u64) -> Result<Option<Image>, ComputeError> {
        let Some(work) = self.submission_work.remove(&id) else {
            return Ok(None);
        };
        let pixels = work.execute()?;
        match work.output {
            AsyncOutput::None => Ok(Some(Image {
                width: work.input.width,
                height: work.input.height,
                pixels,
            })),
            AsyncOutput::Buffer(handle) => {
                let entry = self
                    .active_buffers
                    .get_mut(&handle.id)
                    .ok_or(ComputeError::BufferNotFound(handle.id))?;
                if entry.data.len() != pixels.len() {
                    return Err(ComputeError::BufferSizeMismatch {
                        expected: pixels.len(),
                        actual: entry.data.len(),
                    });
                }
                entry.data.copy_from_slice(&pixels);
                Ok(None)
            }
            AsyncOutput::Texture(handle) => {
                let entry = self
                    .textures
                    .get_mut(&handle.id)
                    .ok_or(ComputeError::InvalidParameter("texture handle not found"))?;
                if entry.data.len() != pixels.len() {
                    return Err(ComputeError::BufferSizeMismatch {
                        expected: pixels.len(),
                        actual: entry.data.len(),
                    });
                }
                entry.data.copy_from_slice(&pixels);
                Ok(None)
            }
            AsyncOutput::Tensor(_) => Err(ComputeError::InvalidParameter(
                "pixel fusion cannot be written into a tensor output",
            )),
        }
    }

    /// Advance a pending fence to `Running` (diagnostic / host-side scheduler
    /// hook). Real deferred backends drive this from their device event.
    pub fn mark_submission_running(&mut self, token: SubmissionToken) -> bool {
        if !token.is_current(self.owner(), self.generation)
            || !self.submission_token_matches(token)
        {
            return false;
        }
        match self.submissions.get_mut(&token.id) {
            Some(state) => state.transition(SubmissionState::Running).is_ok(),
            None => false,
        }
    }

    /// Advance an active fence to `Completed`, writing the retained work into
    /// its bound device resource. Deferred backends call this after their
    /// device fence signals.
    ///
    /// `image` overrides device-side execution: a backend that already has host
    /// pixels (or a test driving the scheduler) can hand them in directly. When
    /// it is `None` and the submission bound a buffer/texture, the CPU
    /// reference executes the fusion into that resource and keeps no host
    /// image, which is the device-handle path.
    pub fn complete_submission(&mut self, token: SubmissionToken, image: Option<Image>) -> bool {
        if !token.is_current(self.owner(), self.generation)
            || !self.submission_token_matches(token)
        {
            return false;
        }
        let Some(state) = self.submissions.get(&token.id) else {
            return false;
        };
        if !state.is_active() {
            return false;
        }
        let produced = match image {
            Some(image) => Some(image),
            None => match self.execute_pending_submission(token.id) {
                Ok(image) => image,
                Err(err) => {
                    self.finish_submission(token.id, SubmissionState::Failed(err.to_string()));
                    return false;
                }
            },
        };
        if let Some(image) = produced {
            self.submission_images.insert(token.id, image);
        }
        self.finish_submission(token.id, SubmissionState::Completed);
        true
    }

    /// Current state of a submission record, by id.
    pub fn submission_state(&self, id: u64) -> Option<&SubmissionState> {
        self.submissions.get(&id)
    }

    /// Mark an active submission as failed (device error, kernel failure),
    /// releasing its retained work and pinned leases.
    ///
    /// This is the error edge of the fence state machine. It only touches an
    /// active submission issued by the current context, so a stale token can
    /// never poison newer work.
    pub fn fail_submission(&mut self, token: SubmissionToken, reason: impl Into<String>) -> bool {
        if !token.is_current(self.owner(), self.generation)
            || !self.submission_token_matches(token)
            || !self
                .submissions
                .get(&token.id)
                .is_some_and(SubmissionState::is_active)
        {
            return false;
        }
        self.finish_submission(token.id, SubmissionState::Failed(reason.into()));
        self.submissions
            .get(&token.id)
            .is_some_and(|state| matches!(state, SubmissionState::Failed(_)))
    }

    /// Cancel every active submission whose token belongs to an older device
    /// context, releasing its pinned resources.
    ///
    /// This is the generation/version sweep: expired work is discarded rather
    /// than replayed against memory it was never validated for. Returns the
    /// cancelled submission ids, in token order.
    ///
    /// [`ComputeBackend::rebuild_after_device_loss`] bumps the generation and
    /// calls this before dropping the token table, so device loss terminates
    /// expired work through this normal `Cancelled` edge (releasing its pinned
    /// leases) instead of making stored tokens silently disappear.
    pub fn cancel_expired_submissions(&mut self) -> Vec<u64> {
        let owner = self.owner();
        let generation = self.generation;
        let expired: Vec<u64> = self
            .submission_order
            .iter()
            .copied()
            .filter(|id| {
                self.submissions.get(id).is_some_and(SubmissionState::is_active)
                    && self
                        .submission_tokens
                        .get(id)
                        .is_some_and(|token| !token.is_current(owner, generation))
            })
            .collect();
        for id in &expired {
            self.finish_submission(*id, SubmissionState::Cancelled);
        }
        expired
    }

    /// Cancel older active submissions that write the same output resource as
    /// `keep`.
    ///
    /// This is the version-supersede path: when a newer submission for a frame
    /// target is queued, the older one can never be displayed and must not keep
    /// the resource pinned. Only submissions with a smaller (older) monotonic
    /// id are cancelled, so passing an old token can never abort newer work.
    /// Returns the cancelled ids in token order.
    pub fn cancel_superseded_submissions(&mut self, keep: SubmissionToken) -> Vec<u64> {
        if !keep.is_current(self.owner(), self.generation)
            || !self.submission_token_matches(keep)
        {
            return Vec::new();
        }
        let Some(keep_output) = self.submission_outputs.get(&keep.id).copied() else {
            return Vec::new();
        };
        let Some(keep_resource) = keep_output.resource_handle() else {
            return Vec::new();
        };
        let superseded: Vec<u64> = self
            .submission_order
            .iter()
            .copied()
            .filter(|id| {
                *id < keep.id
                    && self.submissions.get(id).is_some_and(SubmissionState::is_active)
                    && self
                        .submission_outputs
                        .get(id)
                        .and_then(AsyncOutput::resource_handle)
                        .is_some_and(|resource| resource == keep_resource)
            })
            .collect();
        for id in &superseded {
            self.finish_submission(*id, SubmissionState::Cancelled);
        }
        superseded
    }

    /// Whether buffer `id` is still bound to an active submission, and which
    /// one. Release is refused while this returns `Some`.
    pub fn buffer_in_flight(&self, id: BufferId) -> Option<u64> {
        self.submission_outputs
            .iter()
            .find_map(|(submission, output)| match output {
                AsyncOutput::Buffer(handle)
                    if handle.id == id
                        && self
                            .submissions
                            .get(submission)
                            .is_some_and(SubmissionState::is_active) =>
                {
                    Some(*submission)
                }
                _ => None,
            })
    }

    /// Whether texture `id` is still bound to an active submission, and which
    /// one. Release is refused while this returns `Some`.
    pub fn texture_in_flight(&self, id: u64) -> Option<u64> {
        self.submission_outputs
            .iter()
            .find_map(|(submission, output)| match output {
                AsyncOutput::Texture(handle)
                    if handle.id == id
                        && self
                            .submissions
                            .get(submission)
                            .is_some_and(SubmissionState::is_active) =>
                {
                    Some(*submission)
                }
                _ => None,
            })
    }

    /// Current device context generation of this backend.
    pub fn generation(&self) -> DeviceGeneration {
        self.generation
    }

    /// Shared resident-resource registry (masks, LUTs, intermediate images).
    pub fn resident_registry(&self) -> &ResidentResourceRegistry {
        &self.resident
    }

    /// Mutable resident-resource registry for registering/reclaiming leases.
    pub fn resident_registry_mut(&mut self) -> &mut ResidentResourceRegistry {
        &mut self.resident
    }

    /// Current memory budget enforced by this backend.
    pub fn memory_budget(&self) -> ComputeMemoryBudget {
        self.budget
    }

    pub fn set_memory_budget(&mut self, budget: ComputeMemoryBudget) {
        self.budget = budget;
    }

    /// Clear idle pooled buffers and idle resident leases under pressure.
    pub fn reclaim_memory(&mut self) -> usize {
        let leases = self.resident.reclaim_idle().len();
        let buffers = self.free_pool.len();
        self.trim_pool();
        leases + buffers
    }
}

impl ComputeBackend for CpuComputeBackend {
    fn backend(&self) -> Backend {
        Backend::Cpu
    }

    fn probe(&self) -> DeviceProbe {
        DeviceProbe {
            backend: Backend::Cpu,
            driver_ready: true,
            kernel_compiled: true,
            fp32: true,
            fp16: false,
            max_width: self.max_dimension,
            max_height: self.max_dimension,
        }
    }

    fn allocate_buffer(
        &mut self,
        byte_len: usize,
        usage: BufferUsage,
    ) -> Result<BufferId, ComputeError> {
        let active_bytes: u64 = self
            .active_buffers
            .values()
            .map(|entry| entry.data.len() as u64)
            .sum();
        if !self.budget.can_allocate(
            active_bytes.saturating_add(byte_len as u64),
            self.free_pool.iter().map(Vec::capacity).sum::<usize>() as u64,
        ) {
            return Err(ComputeError::BudgetExceeded(format!(
                "buffer allocation of {byte_len} bytes exceeds the compute memory budget"
            )));
        }

        let best_idx = self
            .free_pool
            .iter()
            .enumerate()
            .filter(|(_, buf)| buf.capacity() >= byte_len)
            .min_by_key(|(_, buf)| buf.capacity())
            .map(|(idx, _)| idx);

        let data = if let Some(idx) = best_idx {
            let mut buf = self.free_pool.swap_remove(idx);
            buf.clear();
            buf.resize(byte_len, 0);
            self.reuses += 1;
            buf
        } else {
            self.allocations += 1;
            vec![0u8; byte_len]
        };

        let id = BufferId(self.next_buffer_id);
        self.next_buffer_id += 1;
        self.active_buffers.insert(id, PooledEntry { data, usage });
        Ok(id)
    }

    fn release_buffer(&mut self, id: BufferId) -> Result<(), ComputeError> {
        if let Some(submission) = self.buffer_in_flight(id) {
            return Err(ComputeError::ResourceInUse(format!(
                "buffer {} is bound to in-flight submission {submission}",
                id.0
            )));
        }
        let entry = self
            .active_buffers
            .remove(&id)
            .ok_or(ComputeError::BufferNotFound(id))?;
        let _ = entry.usage;
        self.free_pool.push(entry.data);
        Ok(())
    }

    fn upload_buffer(&mut self, id: BufferId, data: &[u8]) -> Result<(), ComputeError> {
        let entry = self
            .active_buffers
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
            .active_buffers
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
        let key = fusion.pipeline_key();
        if let Some(&handle) = self.pipeline_cache.get(&key) {
            self.cache_hits += 1;
            return Ok(handle);
        }
        self.cache_misses += 1;
        let handle = PipelineHandle(self.next_pipeline_id);
        self.next_pipeline_id += 1;
        self.pipeline_cache.insert(key, handle);
        Ok(handle)
    }

    fn synchronize(&mut self) -> Result<(), ComputeError> {
        Ok(())
    }

    fn dispatch_pixel_fusion(
        &mut self,
        input: &Image,
        fusion: &PixelStageFusion,
    ) -> Result<(Image, ExecutionReceipt), ComputeError> {
        input.validate().map_err(ComputeError::InvalidImage)?;
        let pipeline = self.get_or_compile_pipeline(fusion)?;
        let byte_len = input.pixels.len();

        let src_id = self.allocate_buffer(byte_len, BufferUsage::StorageRead)?;
        let dst_id = match self.allocate_buffer(byte_len, BufferUsage::StorageWrite) {
            Ok(id) => id,
            Err(err) => {
                // The source is already allocated; hand it back so a rejected
                // second allocation cannot consume the budget permanently.
                let _ = self.release_buffer(src_id);
                return Err(err);
            }
        };

        let run: Result<Vec<u8>, ComputeError> = (|| {
            self.upload_buffer(src_id, &input.pixels)?;
            let run_result = {
                let src_buf = self
                    .active_buffers
                    .get(&src_id)
                    .ok_or(ComputeError::BufferNotFound(src_id))?;
                let mut tmp = vec![0u8; byte_len];
                fusion.execute_fused_into(&src_buf.data, &mut tmp)?;
                tmp
            };
            self.upload_buffer(dst_id, &run_result)?;
            self.synchronize()?;
            self.download_buffer(dst_id)
        })();

        // Scratch buffers go back to the pool on success *and* on every early
        // error return above. `allocate_buffer` charges `active_buffers`
        // against the memory budget, so leaking them here would eventually turn
        // into a permanent `BudgetExceeded` for this path.
        let src_release = self.release_buffer(src_id);
        let dst_release = self.release_buffer(dst_id);
        let out_pixels = run?;
        src_release?;
        dst_release?;

        let receipt = ExecutionReceipt {
            backend: Backend::Cpu,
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
            active_buffers: self.active_buffers.len(),
            pooled_buffers: self.free_pool.len(),
            pooled_bytes: self.free_pool.iter().map(Vec::capacity).sum(),
        }
    }

    fn pipeline_cache_stats(&self) -> PipelineCacheStats {
        PipelineCacheStats {
            hits: self.cache_hits,
            misses: self.cache_misses,
            cached_pipelines: self.pipeline_cache.len(),
        }
    }

    fn device_index(&self) -> u32 {
        0
    }

    fn allocate_texture(
        &mut self,
        width: u32,
        height: u32,
        format: TextureFormat,
    ) -> Result<DeviceTextureHandle, ComputeError> {
        if width > self.max_dimension || height > self.max_dimension {
            return Err(ComputeError::InvalidParameter(
                "texture dimensions exceed the backend maximum",
            ));
        }
        let byte_len = texture_byte_len(width, height, format)?;
        let id = self.next_texture_id;
        self.next_texture_id += 1;
        self.textures.insert(
            id,
            TextureEntry {
                width,
                height,
                format,
                data: vec![0u8; byte_len],
            },
        );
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
        if handle.owner != self.owner() {
            return Err(ComputeError::InvalidParameter(
                "texture handle belongs to another device",
            ));
        }
        if let Some(submission) = self.texture_in_flight(handle.id) {
            return Err(ComputeError::ResourceInUse(format!(
                "texture {} is bound to in-flight submission {submission}",
                handle.id
            )));
        }
        if self.textures.remove(&handle.id).is_some() {
            Ok(())
        } else {
            Err(ComputeError::InvalidParameter("texture handle not found"))
        }
    }

    fn upload_texture(
        &mut self,
        handle: &DeviceTextureHandle,
        data: &[u8],
    ) -> Result<(), ComputeError> {
        if handle.owner != self.owner() {
            return Err(ComputeError::InvalidParameter(
                "texture handle belongs to another device",
            ));
        }
        let entry = self
            .textures
            .get_mut(&handle.id)
            .ok_or(ComputeError::InvalidParameter("texture handle not found"))?;
        if entry.data.len() != data.len() {
            return Err(ComputeError::BufferSizeMismatch {
                expected: entry.data.len(),
                actual: data.len(),
            });
        }
        entry.data.copy_from_slice(data);
        Ok(())
    }

    fn download_texture(&self, handle: &DeviceTextureHandle) -> Result<Vec<u8>, ComputeError> {
        if handle.owner != self.owner() {
            return Err(ComputeError::InvalidParameter(
                "texture handle belongs to another device",
            ));
        }
        self.textures
            .get(&handle.id)
            .map(|entry| entry.data.clone())
            .ok_or(ComputeError::InvalidParameter("texture handle not found"))
    }

    fn dispatch_pixel_fusion_buffer(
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

        let source = self
            .active_buffers
            .get(&src)
            .ok_or(ComputeError::BufferNotFound(src))?;
        if source.data.len() != expected {
            return Err(ComputeError::BufferSizeMismatch {
                expected,
                actual: source.data.len(),
            });
        }
        if !source.usage.is_readable() {
            return Err(ComputeError::InvalidParameter(
                "source buffer is not readable",
            ));
        }
        let destination = self
            .active_buffers
            .get(&dst)
            .ok_or(ComputeError::BufferNotFound(dst))?;
        if destination.data.len() != expected {
            return Err(ComputeError::BufferSizeMismatch {
                expected,
                actual: destination.data.len(),
            });
        }
        if !destination.usage.is_writable() {
            return Err(ComputeError::InvalidParameter(
                "destination buffer is not writable",
            ));
        }

        let pipeline = self.get_or_compile_pipeline(fusion)?;
        let fused = {
            let src_entry = self
                .active_buffers
                .get(&src)
                .ok_or(ComputeError::BufferNotFound(src))?;
            let mut out = vec![0u8; expected];
            fusion.execute_fused_into(&src_entry.data, &mut out)?;
            out
        };
        let destination = self
            .active_buffers
            .get_mut(&dst)
            .ok_or(ComputeError::BufferNotFound(dst))?;
        destination.data.copy_from_slice(&fused);

        Ok(ExecutionReceipt {
            backend: Backend::Cpu,
            pipeline,
            fused_stages: fusion.len(),
            pixel_count: (width as usize) * (height as usize),
            memory_passes: 1,
            bytes_read: expected as u64,
            bytes_written: expected as u64,
        })
    }

    fn dispatch_pixel_fusion_texture(
        &mut self,
        src: &DeviceTextureHandle,
        dst: &DeviceTextureHandle,
        fusion: &PixelStageFusion,
    ) -> Result<ExecutionReceipt, ComputeError> {
        if fusion.is_empty() {
            return Err(ComputeError::EmptyPipeline);
        }
        let owner = self.owner();
        if src.owner != owner || dst.owner != owner {
            return Err(ComputeError::InvalidParameter(
                "texture handle belongs to another device",
            ));
        }
        // `PixelOp` is defined on normalized RGBA8 texels; wider formats are
        // allocated but must be dispatched by a backend with a native kernel
        // for them rather than silently quantized here.
        if src.format != TextureFormat::Rgba8Unorm || dst.format != TextureFormat::Rgba8Unorm {
            return Err(ComputeError::InvalidParameter(
                "CPU texture fusion requires Rgba8Unorm textures",
            ));
        }
        if src.width != dst.width || src.height != dst.height {
            return Err(ComputeError::InvalidParameter(
                "source and destination texture dimensions differ",
            ));
        }
        let expected = texture_byte_len(src.width, src.height, src.format)?;

        let pipeline = self.get_or_compile_pipeline(fusion)?;
        let fused = {
            let src_entry = self
                .textures
                .get(&src.id)
                .ok_or(ComputeError::InvalidParameter("source texture handle not found"))?;
            if src_entry.width != src.width || src_entry.height != src.height {
                return Err(ComputeError::InvalidParameter(
                    "source texture handle does not match its allocation",
                ));
            }
            if src_entry.data.len() != expected {
                return Err(ComputeError::BufferSizeMismatch {
                    expected,
                    actual: src_entry.data.len(),
                });
            }
            let mut out = vec![0u8; expected];
            fusion.execute_fused_into(&src_entry.data, &mut out)?;
            out
        };
        let destination = self
            .textures
            .get_mut(&dst.id)
            .ok_or(ComputeError::InvalidParameter(
                "destination texture handle not found",
            ))?;
        if destination.data.len() != expected {
            return Err(ComputeError::BufferSizeMismatch {
                expected,
                actual: destination.data.len(),
            });
        }
        destination.data.copy_from_slice(&fused);

        Ok(ExecutionReceipt {
            backend: Backend::Cpu,
            pipeline,
            fused_stages: fusion.len(),
            pixel_count: (src.width as usize) * (src.height as usize),
            memory_passes: 1,
            bytes_read: expected as u64,
            bytes_written: expected as u64,
        })
    }

    /// Real resident chain implementation: every step reads and writes buffers
    /// that are already in this backend's pool, so no intermediate readback to
    /// host memory occurs (all `d2h_bytes` stay zero).
    fn dispatch_chain_buffer(
        &mut self,
        steps: &[ChainDispatchStep],
    ) -> Result<ChainDispatchReceipt, ComputeError> {
        if steps.is_empty() {
            return Err(ComputeError::EmptyPipeline);
        }
        let owner = self.owner();
        let mut total_pixels = 0usize;
        let mut fused_stages = 0usize;
        let mut read_bytes = 0u64;
        let mut write_bytes = 0u64;

        // Validate the full chain before dispatching anything so a partially
        // invalid chain cannot leave a half-written intermediate image.
        let mut pinned: Vec<u64> = Vec::new();
        let validation: Result<(), ComputeError> = (|| {
            for step in steps {
                if step.width == 0 || step.height == 0 {
                    return Err(ComputeError::InvalidParameter(
                        "chain dispatch dimensions must be non-zero",
                    ));
                }
                if step.fusion.is_empty() {
                    return Err(ComputeError::EmptyPipeline);
                }
                // Collect, deduplicated: a lease shared by several steps must
                // be retained exactly once, so the single release below is
                // symmetric no matter how many steps pin it.
                for id in &step.pinned {
                    if !pinned.contains(id) {
                        pinned.push(*id);
                    }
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
                        .active_buffers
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
                let pixels = (step.width as usize) * (step.height as usize);
                total_pixels = total_pixels.saturating_add(pixels);
                fused_stages = fused_stages.saturating_add(step.fusion.len());
                read_bytes = read_bytes.saturating_add((pixels * 4) as u64);
                write_bytes = write_bytes.saturating_add((pixels * 4) as u64);
            }
            Ok(())
        })();
        if let Err(err) = validation {
            return Err(err);
        }
        // Retain each unique lease once for the whole chain. Doing this after
        // validation and before dispatch keeps every pinned resource resident
        // while any step runs, without multiplying holders for leases that
        // appear in more than one step.
        self.resident.retain(&pinned)?;

        let execution: Result<(), ComputeError> = (|| {
            for step in steps {
                let fused = {
                    let src = self
                        .active_buffers
                        .get(&step.src.id)
                        .ok_or(ComputeError::BufferNotFound(step.src.id))?;
                    let mut out = vec![0u8; src.data.len()];
                    step.fusion.execute_fused_into(&src.data, &mut out)?;
                    out
                };
                let dst = self
                    .active_buffers
                    .get_mut(&step.dst.id)
                    .ok_or(ComputeError::BufferNotFound(step.dst.id))?;
                dst.data.copy_from_slice(&fused);
            }
            Ok(())
        })();
        // Exactly one release per retained lease, on success and on every early
        // return inside the dispatch loop.
        self.resident.release_holders_stale_ok(&pinned);
        execution?;

        Ok(ChainDispatchReceipt {
            backend: Backend::Cpu,
            owner,
            chain_len: steps.len(),
            stages: steps.len(),
            fused_stages,
            pixel_count: total_pixels,
            memory_passes: steps.len(),
            bytes_read: read_bytes,
            bytes_written: write_bytes,
            d2h_bytes: 0,
            readbacks: 0,
            token: None,
            fallback_reason: None,
        })
    }

    fn rebuild_after_device_loss(&mut self) -> Result<(), ComputeError> {
        // Bump the device context first so every stored submission is seen as
        // expired relative to the new generation.
        self.generation.0 += 1;
        // Sweep expired work through the normal cancellation path while the
        // token table is still intact: this releases each submission's pinned
        // leases and retained work, and keeps `cancel_expired_submissions` a
        // live path instead of dead code that always sees an empty table.
        let _ = self.cancel_expired_submissions();
        // Drop every remaining terminal record and its auxiliary bookkeeping.
        self.prune_finished_submissions();
        self.active_buffers.clear();
        self.textures.clear();
        // `on_device_lost` drops and invalidates every lease, so pinned holders
        // no longer reference current memory.
        let _ = self.resident.on_device_lost();
        self.trim_pool();
        Ok(())
    }

    /// Eager CPU submission: the reference backend runs the fusion inline, so
    /// the returned token is already `Completed` when `poll_submission` sees it.
    /// The `Pending` state is reserved for deferred GPU submissions.
    fn submit_pixel_fusion_async(
        &mut self,
        input: &Image,
        fusion: &PixelStageFusion,
    ) -> Result<(Image, SubmissionToken), ComputeError> {
        let submitted_at_ns = process_rel_ns();
        let (image, _receipt) = self.dispatch_pixel_fusion(input, fusion)?;
        let id = self.next_submission_id;
        self.next_submission_id += 1;
        let token =
            SubmissionToken::at_generation(id, self.owner(), submitted_at_ns, self.generation);
        self.submissions.insert(id, SubmissionState::Completed);
        self.submission_tokens.insert(id, token);
        self.submission_order.push(id);
        Ok((image, token))
    }

    /// Deferred CPU-resident submission: the work is queued and only executed
    /// when [`Self::complete_submission`] runs, so the bound buffer/texture is
    /// written on the fence's completion rather than at submit time.
    ///
    /// No host [`Image`] is produced for a device output: the caller receives
    /// the [`DeviceResourceHandle`] through the returned
    /// [`AsyncSubmissionOutput`].
    fn submit_fusion_async_resident(
        &mut self,
        input: &Image,
        fusion: &PixelStageFusion,
        output: AsyncOutput,
    ) -> Result<AsyncSubmissionOutput, ComputeError> {
        self.submit_fusion_async_resident_pinned(input, fusion, output, &[])
    }

    /// Deferred resident submission that also pins resident leases until the
    /// fence is terminal. A cancelled, failed or completed submission releases
    /// exactly the holders it took.
    fn submit_fusion_async_resident_pinned(
        &mut self,
        input: &Image,
        fusion: &PixelStageFusion,
        output: AsyncOutput,
        pinned: &[u64],
    ) -> Result<AsyncSubmissionOutput, ComputeError> {
        input.validate().map_err(ComputeError::InvalidImage)?;
        if fusion.is_empty() {
            return Err(ComputeError::EmptyPipeline);
        }
        validate_resident_output(&output, input, self.owner(), self.generation)?;
        self.resident.retain(pinned)?;
        let submitted_at_ns = process_rel_ns();
        let id = self.next_submission_id;
        self.next_submission_id += 1;
        let token = SubmissionToken::at_generation(
            id,
            self.owner(),
            submitted_at_ns,
            self.generation,
        );
        self.submissions.insert(id, SubmissionState::Pending);
        self.submission_tokens.insert(id, token);
        self.submission_outputs.insert(id, output);
        self.submission_work.insert(
            id,
            PendingSubmissionWork {
                input: input.clone(),
                fusion: fusion.clone(),
                output,
            },
        );
        if !pinned.is_empty() {
            self.submission_leases.insert(id, pinned.to_vec());
        }
        self.submission_order.push(id);
        Ok(AsyncSubmissionOutput::new(token, SubmissionState::Pending, output))
    }

    fn poll_submission(&self, token: SubmissionToken) -> SubmissionState {
        if token.owner != self.owner() {
            return SubmissionState::Failed(format!(
                "submission token {} belongs to another device",
                token.id
            ));
        }
        if token.generation != self.generation
            || token.resource_generation != self.generation
        {
            return SubmissionState::Failed(format!(
                "submission token {} belongs to an older device generation",
                token.id
            ));
        }
        if !self.submissions.contains_key(&token.id) {
            return SubmissionState::Failed(format!("unknown submission token {}", token.id));
        }
        if !self.submission_token_matches(token) {
            return SubmissionState::Failed(format!(
                "submission token {} is not the token this backend issued",
                token.id
            ));
        }
        self.submissions.get(&token.id).cloned().unwrap_or_else(|| {
            SubmissionState::Failed(format!("unknown submission token {}", token.id))
        })
    }

    fn poll_submission_output(&self, token: SubmissionToken) -> AsyncSubmissionOutput {
        let mut state = self.poll_submission(token);
        let output = self
            .submission_outputs
            .get(&token.id)
            .copied()
            .unwrap_or(AsyncOutput::None);
        // A completed result whose bound resource was re-created in a newer
        // generation is not safe to consume.
        if state.is_completed() {
            if let Some(resource) = output.resource_handle() {
                if !token.accepts_resource(&resource) {
                    state = SubmissionState::Failed(format!(
                        "submission {} output belongs to an older resource generation",
                        token.id
                    ));
                }
            }
        }
        let mut result = AsyncSubmissionOutput::new(token, state, output);
        if let Some(image) = self.submission_images.get(&token.id) {
            result = result.with_image(image.clone());
        }
        result
    }

    /// Cancel a pending or running CPU-resident fence.
    ///
    /// Cancellation verifies the token's owner and both generations, so an
    /// expired token can never abort live work from the current context.
    /// Pinned leases and retained work are released when the cancellation
    /// succeeds.
    fn cancel_submission(&mut self, token: SubmissionToken) -> bool {
        if !token.is_current(self.owner(), self.generation)
            || !self.submission_token_matches(token)
        {
            return false;
        }
        let active = self
            .submissions
            .get(&token.id)
            .is_some_and(SubmissionState::is_active);
        if !active {
            return false;
        }
        self.finish_submission(token.id, SubmissionState::Cancelled);
        self.submissions
            .get(&token.id)
            .is_some_and(SubmissionState::is_cancelled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a deterministic synthetic RGBA8 image covering gradients,
    /// boundaries (0, 1, 127, 128, 254, 255), and varied alpha channels.
    fn synthetic_rgba8(width: u32, height: u32) -> Image {
        let mut pixels = Vec::with_capacity((width * height * 4) as usize);
        let boundary = [0u8, 1, 2, 63, 127, 128, 191, 253, 254, 255];
        for y in 0..height {
            for x in 0..width {
                let idx = (y * width + x) as usize;
                let (r, g, b, a) = if idx < boundary.len() {
                    let v = boundary[idx];
                    (v, 255 - v, v.wrapping_mul(37), if idx % 2 == 0 { 255 } else { 128 })
                } else {
                    let r = ((x * 29 + y * 13) % 256) as u8;
                    let g = ((x * 7 + y * 41 + 85) % 256) as u8;
                    let b = ((x * 53 + y * 19 + 170) % 256) as u8;
                    let a = ((idx * 17) % 256) as u8;
                    (r, g, b, a)
                };
                pixels.extend_from_slice(&[r, g, b, a]);
            }
        }
        Image::new(width, height, pixels).expect("valid synthetic image")
    }

    fn make_s_curve_lut1d() -> PixelOp {
        let mut r = Box::new([0u8; 256]);
        let mut g = Box::new([0u8; 256]);
        let mut b = Box::new([0u8; 256]);
        for i in 0..256 {
            let x = i as f32 / 255.0;
            let s = x * x * (3.0 - 2.0 * x);
            r[i] = quantize_u8((s * 1.04).min(1.0));
            g[i] = quantize_u8(s);
            b[i] = quantize_u8(s * 0.96);
        }
        PixelOp::Lut1D { r, g, b }
    }

    fn make_warm_lut3d(size: usize) -> PixelOp {
        let mut table = Vec::with_capacity(size * size * size);
        let denom = (size - 1) as f32;
        for bi in 0..size {
            for gi in 0..size {
                for ri in 0..size {
                    let r = ri as f32 / denom;
                    let g = gi as f32 / denom;
                    let b = bi as f32 / denom;
                    table.push([
                        (r * 1.05 + 0.02 * (1.0 - r)).clamp(0.0, 1.0),
                        (g * 1.00).clamp(0.0, 1.0),
                        (b * 0.92).clamp(0.0, 1.0),
                    ]);
                }
            }
        }
        PixelOp::Lut3D { size, table }
    }

    fn full_portrait_chain() -> PixelStageFusion {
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
            .with_stage(make_s_curve_lut1d())
            .unwrap()
            .with_stage(make_warm_lut3d(9))
            .unwrap()
    }

    #[test]
    fn fused_matches_serial_byte_exact_across_odd_even_and_boundary_sizes() {
        let fusion = full_portrait_chain();
        let mut backend = CpuComputeBackend::new();

        for (w, h) in [(1, 1), (3, 5), (16, 16), (17, 19), (64, 37)] {
            let input = synthetic_rgba8(w, h);
            let serial = fusion.execute_serial(&input).expect("serial execution");
            let fused_direct = fusion.execute_fused(&input).expect("fused execution");
            let (fused_backend, receipt) = backend
                .dispatch_pixel_fusion(&input, &fusion)
                .expect("backend fused dispatch");

            assert_eq!(
                fused_direct.pixels, serial.pixels,
                "direct fused output must have 0 byte difference vs serial for {w}x{h}"
            );
            assert_eq!(
                fused_backend.pixels, serial.pixels,
                "CpuComputeBackend fused output must have 0 byte difference vs serial for {w}x{h}"
            );
            assert_eq!(receipt.backend, Backend::Cpu);
            assert_eq!(receipt.fused_stages, 7);
            assert_eq!(receipt.memory_passes, 1);
            assert_eq!(receipt.pixel_count, (w * h) as usize);
            assert_eq!(receipt.bytes_read, (w * h * 4) as u64);
            assert_eq!(receipt.bytes_written, (w * h * 4) as u64);

            // Alpha channel must remain strictly unchanged.
            for (src_px, dst_px) in input.pixels.chunks_exact(4).zip(fused_backend.pixels.chunks_exact(4)) {
                assert_eq!(dst_px[3], src_px[3], "alpha must be preserved for {w}x{h}");
            }
        }
    }

    #[test]
    fn fused_matches_serial_byte_exact_at_extreme_parameter_levels() {
        let input = synthetic_rgba8(31, 23);

        let extremes = [
            PixelStageFusion::from_stages(vec![
                PixelOp::Brightness { delta: -1.0 },
                PixelOp::Whiten { strength: 1.0 },
                PixelOp::Rosy { strength: 1.0 },
                PixelOp::Temperature {
                    warmth: -1.0,
                    tint: 1.0,
                },
                PixelOp::Saturation { amount: -1.0 },
            ])
            .unwrap(),
            PixelStageFusion::from_stages(vec![
                PixelOp::Brightness { delta: 1.0 },
                PixelOp::Whiten { strength: 0.0 },
                PixelOp::Rosy { strength: 0.0 },
                PixelOp::Temperature {
                    warmth: 1.0,
                    tint: -1.0,
                },
                PixelOp::Saturation { amount: 1.0 },
                make_s_curve_lut1d(),
                make_warm_lut3d(5),
            ])
            .unwrap(),
            // Out-of-range values must clamp identically in both paths.
            PixelStageFusion::from_stages(vec![
                PixelOp::Brightness { delta: 5.0 },
                PixelOp::Whiten { strength: 3.5 },
                PixelOp::Rosy { strength: -2.0 },
                PixelOp::Temperature {
                    warmth: 9.0,
                    tint: -9.0,
                },
                PixelOp::Saturation { amount: 4.0 },
            ])
            .unwrap(),
        ];

        let mut backend = CpuComputeBackend::new();
        for (case_idx, fusion) in extremes.iter().enumerate() {
            let serial = fusion.execute_serial(&input).expect("serial extreme");
            let (fused, _) = backend
                .dispatch_pixel_fusion(&input, fusion)
                .expect("fused extreme");
            assert_eq!(
                fused.pixels, serial.pixels,
                "extreme parameter case #{case_idx} must have 0 byte difference"
            );
        }
    }

    #[test]
    fn cpu_backend_reuses_pooled_buffers_and_caches_pipelines() {
        let mut backend = CpuComputeBackend::new();
        let fusion = full_portrait_chain();
        let img = synthetic_rgba8(16, 16);

        let (_, receipt1) = backend.dispatch_pixel_fusion(&img, &fusion).unwrap();
        let pool_after_1 = backend.pool_stats();
        let cache_after_1 = backend.pipeline_cache_stats();
        assert_eq!(pool_after_1.allocations, 2);
        assert_eq!(pool_after_1.reuses, 0);
        assert_eq!(pool_after_1.active_buffers, 0);
        assert_eq!(pool_after_1.pooled_buffers, 2);
        assert_eq!(cache_after_1.misses, 1);
        assert_eq!(cache_after_1.hits, 0);

        let (_, receipt2) = backend.dispatch_pixel_fusion(&img, &fusion).unwrap();
        let pool_after_2 = backend.pool_stats();
        let cache_after_2 = backend.pipeline_cache_stats();
        assert_eq!(receipt1.pipeline, receipt2.pipeline);
        assert_eq!(pool_after_2.allocations, 2);
        assert_eq!(pool_after_2.reuses, 2);
        assert_eq!(cache_after_2.hits, 1);
        assert_eq!(cache_after_2.misses, 1);

        backend.trim_pool();
        assert_eq!(backend.pool_stats().pooled_buffers, 0);
    }

    #[test]
    fn failed_dispatch_returns_its_scratch_buffers_to_the_pool() {
        let mut backend = CpuComputeBackend::new();
        let image = synthetic_rgba8(4, 4);
        let byte_len = image.pixels.len();
        let fusion = PixelStageFusion::new()
            .with_stage(PixelOp::Brightness { delta: 0.1 })
            .unwrap();
        // Room for the source buffer only: the destination allocation is
        // rejected after `src` has already been allocated.
        backend.set_memory_budget(ComputeMemoryBudget::new(byte_len as u64, 0));

        assert!(matches!(
            backend.dispatch_pixel_fusion(&image, &fusion),
            Err(ComputeError::BudgetExceeded(_))
        ));
        let pool = backend.pool_stats();
        assert_eq!(
            pool.active_buffers, 0,
            "a failed dispatch must not leave a buffer allocated"
        );
        assert_eq!(
            pool.pooled_buffers, 1,
            "the already-allocated source buffer is returned to the pool"
        );

        // The budget was not charged permanently: with room for both buffers
        // the same backend dispatches normally again.
        backend.set_memory_budget(ComputeMemoryBudget::new(2 * byte_len as u64, 0));
        let (out, _) = backend
            .dispatch_pixel_fusion(&image, &fusion)
            .expect("dispatch must recover after the failed attempt");
        assert_eq!(out.pixels.len(), byte_len);
        assert_eq!(backend.pool_stats().active_buffers, 0);
    }

    #[test]
    fn backend_rejects_empty_pipeline_and_invalid_parameters() {
        let mut backend = CpuComputeBackend::new();
        let img = synthetic_rgba8(4, 4);
        let empty = PixelStageFusion::new();

        assert_eq!(
            backend.dispatch_pixel_fusion(&img, &empty),
            Err(ComputeError::EmptyPipeline)
        );
        assert_eq!(
            PixelOp::Brightness { delta: f32::NAN }.validate(),
            Err(ComputeError::InvalidParameter(
                "brightness delta must be finite"
            ))
        );
        assert_eq!(
            PixelOp::Lut3D {
                size: 2,
                table: vec![[0.0; 3]; 4],
            }
            .validate(),
            Err(ComputeError::InvalidParameter(
                "3D LUT table length must equal size^3"
            ))
        );
        assert_eq!(backend.probe().backend, Backend::Cpu);
        assert!(backend.probe().is_ready());
    }

    #[test]
    fn cpu_buffer_dispatch_is_byte_exact_against_serial_execution() {
        let mut backend = CpuComputeBackend::new();
        let fusion = full_portrait_chain();
        let (width, height) = (13, 9);
        let input = synthetic_rgba8(width, height);
        let byte_len = input.pixels.len();

        let src = backend
            .allocate_buffer(byte_len, BufferUsage::StorageRead)
            .unwrap();
        let dst = backend
            .allocate_buffer(byte_len, BufferUsage::StorageWrite)
            .unwrap();
        backend.upload_buffer(src, &input.pixels).unwrap();

        let src_handle = backend.buffer_handle(src).expect("live source handle");
        assert_eq!(src_handle.owner, DeviceResourceOwner::new(Backend::Cpu, 0));
        assert_eq!(src_handle.byte_len, byte_len);
        assert_eq!(src_handle.usage, BufferUsage::StorageRead);
        assert!(backend.buffer_handle(dst).is_some());

        let receipt = backend
            .dispatch_pixel_fusion_buffer(src, dst, width, height, &fusion)
            .expect("buffer-to-buffer fused dispatch");
        assert_eq!(receipt.backend, Backend::Cpu);
        assert_eq!(receipt.fused_stages, 7);
        assert_eq!(receipt.pixel_count, (width * height) as usize);
        assert_eq!(receipt.memory_passes, 1);
        assert_eq!(receipt.bytes_read, byte_len as u64);
        assert_eq!(receipt.bytes_written, byte_len as u64);

        let expected = fusion.execute_serial(&input).expect("serial oracle");
        let actual = backend.download_buffer(dst).unwrap();
        assert_eq!(
            actual, expected.pixels,
            "buffer dispatch must be byte-exact against serial execution"
        );
        assert_eq!(
            backend.download_buffer(src).unwrap(),
            input.pixels,
            "source must be untouched"
        );
        for (got, want) in actual.chunks_exact(4).zip(input.pixels.chunks_exact(4)) {
            assert_eq!(got[3], want[3], "alpha must be preserved");
        }

        // A second dispatch of the same topology must reuse the pooled buffers
        // and hit the pipeline cache.
        let cache_before = backend.pipeline_cache_stats();
        backend.upload_buffer(src, &input.pixels).unwrap();
        let again = backend
            .dispatch_pixel_fusion_buffer(src, dst, width, height, &fusion)
            .unwrap();
        assert_eq!(again.pipeline, receipt.pipeline);
        let cache_after = backend.pipeline_cache_stats();
        assert_eq!(cache_after.misses, cache_before.misses);
        assert_eq!(cache_after.hits, cache_before.hits + 1);
        assert_eq!(backend.download_buffer(dst).unwrap(), expected.pixels);
    }

    #[test]
    fn cpu_buffer_dispatch_validates_usage_dimensions_and_handles() {
        let mut backend = CpuComputeBackend::new();
        let fusion = full_portrait_chain();
        let input = synthetic_rgba8(8, 6);
        let byte_len = input.pixels.len();

        let src = backend
            .allocate_buffer(byte_len, BufferUsage::StorageRead)
            .unwrap();
        let dst = backend
            .allocate_buffer(byte_len, BufferUsage::StorageWrite)
            .unwrap();
        backend.upload_buffer(src, &input.pixels).unwrap();

        assert_eq!(
            backend.dispatch_pixel_fusion_buffer(src, dst, 8, 6, &PixelStageFusion::new()),
            Err(ComputeError::EmptyPipeline)
        );
        assert_eq!(
            backend.dispatch_pixel_fusion_buffer(src, dst, 0, 6, &fusion),
            Err(ComputeError::InvalidParameter(
                "buffer fusion dimensions must be non-zero"
            ))
        );
        // 7 * 6 * 4 bytes != the 8 * 6 * 4-byte buffers.
        assert_eq!(
            backend.dispatch_pixel_fusion_buffer(src, dst, 7, 6, &fusion),
            Err(ComputeError::BufferSizeMismatch {
                expected: 7 * 6 * 4,
                actual: byte_len,
            })
        );
        assert_eq!(
            backend.dispatch_pixel_fusion_buffer(BufferId(999), dst, 8, 6, &fusion),
            Err(ComputeError::BufferNotFound(BufferId(999)))
        );
        assert_eq!(
            backend.dispatch_pixel_fusion_buffer(src, BufferId(999), 8, 6, &fusion),
            Err(ComputeError::BufferNotFound(BufferId(999)))
        );

        // A write-only source and a read-only destination must be refused.
        let write_only = backend
            .allocate_buffer(byte_len, BufferUsage::StorageWrite)
            .unwrap();
        assert_eq!(
            backend.dispatch_pixel_fusion_buffer(write_only, dst, 8, 6, &fusion),
            Err(ComputeError::InvalidParameter(
                "source buffer is not readable"
            ))
        );
        assert_eq!(
            backend.dispatch_pixel_fusion_buffer(src, src, 8, 6, &fusion),
            Err(ComputeError::InvalidParameter(
                "destination buffer is not writable"
            ))
        );
        assert_eq!(backend.buffer_handle(BufferId(999)), None);
    }

    #[test]
    fn cpu_texture_handles_round_trip_and_texture_dispatch_is_byte_exact() {
        let mut backend = CpuComputeBackend::new();
        let fusion = full_portrait_chain();
        let (width, height) = (11, 7);
        let input = synthetic_rgba8(width, height);

        let src = backend
            .allocate_texture(width, height, TextureFormat::Rgba8Unorm)
            .unwrap();
        let dst = backend
            .allocate_texture(width, height, TextureFormat::Rgba8Unorm)
            .unwrap();
        assert_eq!(src.owner, DeviceResourceOwner::new(Backend::Cpu, 0));
        assert_eq!(src.format, TextureFormat::Rgba8Unorm);
        assert_ne!(src.id, dst.id);
        assert_eq!(src.byte_len(), Some(input.pixels.len()));
        assert_eq!(TextureFormat::Rgba16Unorm.bytes_per_pixel(), 8);
        assert_eq!(TextureFormat::Rgba32Float.bytes_per_pixel(), 16);

        backend.upload_texture(&src, &input.pixels).unwrap();
        assert_eq!(backend.download_texture(&src).unwrap(), input.pixels);
        assert_eq!(
            backend.upload_texture(&src, &input.pixels[..input.pixels.len() - 4]),
            Err(ComputeError::BufferSizeMismatch {
                expected: input.pixels.len(),
                actual: input.pixels.len() - 4,
            })
        );

        let receipt = backend
            .dispatch_pixel_fusion_texture(&src, &dst, &fusion)
            .expect("texture-to-texture fused dispatch");
        assert_eq!(receipt.backend, Backend::Cpu);
        assert_eq!(receipt.fused_stages, 7);
        assert_eq!(receipt.pixel_count, (width * height) as usize);
        assert_eq!(receipt.bytes_read, input.pixels.len() as u64);
        assert_eq!(receipt.bytes_written, input.pixels.len() as u64);

        let expected = fusion.execute_serial(&input).unwrap();
        let actual = backend.download_texture(&dst).unwrap();
        assert_eq!(
            actual, expected.pixels,
            "texture dispatch must be byte-exact against serial execution"
        );
        assert_eq!(
            backend.download_texture(&src).unwrap(),
            input.pixels,
            "source texture must be untouched"
        );

        // Formats the CPU kernel has no byte-exact semantics for must be
        // refused rather than silently quantized.
        let wide = backend
            .allocate_texture(2, 2, TextureFormat::Rgba32Float)
            .unwrap();
        assert_eq!(wide.byte_len(), Some(2 * 2 * 16));
        assert_eq!(
            backend.dispatch_pixel_fusion_texture(&wide, &wide, &fusion),
            Err(ComputeError::InvalidParameter(
                "CPU texture fusion requires Rgba8Unorm textures"
            ))
        );
        let other_size = backend
            .allocate_texture(width, height + 1, TextureFormat::Rgba8Unorm)
            .unwrap();
        assert_eq!(
            backend.dispatch_pixel_fusion_texture(&src, &other_size, &fusion),
            Err(ComputeError::InvalidParameter(
                "source and destination texture dimensions differ"
            ))
        );
        assert_eq!(
            backend.allocate_texture(0, 4, TextureFormat::Rgba8Unorm),
            Err(ComputeError::InvalidParameter(
                "texture dimensions must be non-zero"
            ))
        );

        backend.release_texture(src).unwrap();
        assert_eq!(
            backend.download_texture(&src),
            Err(ComputeError::InvalidParameter("texture handle not found"))
        );
        assert_eq!(
            backend.release_texture(src),
            Err(ComputeError::InvalidParameter("texture handle not found"))
        );
        backend.release_texture(dst).unwrap();
        backend.release_texture(wide).unwrap();
        backend.release_texture(other_size).unwrap();
    }

    #[test]
    fn cpu_async_submission_reports_completed_and_unknown_tokens_fail() {
        let mut backend = CpuComputeBackend::new();
        let fusion = full_portrait_chain();
        let input = synthetic_rgba8(9, 5);
        let expected = fusion.execute_serial(&input).unwrap();

        let (first_image, first) = backend
            .submit_pixel_fusion_async(&input, &fusion)
            .expect("eager CPU submission");
        assert_eq!(first.owner, DeviceResourceOwner::new(Backend::Cpu, 0));
        assert_eq!(first_image.pixels, expected.pixels);
        assert_eq!(
            backend.poll_submission(first),
            SubmissionState::Completed
        );

        let other_device = SubmissionToken {
            id: first.id,
            owner: DeviceResourceOwner::new(Backend::Cuda, 0),
            ..first
        };
        assert!(matches!(
            backend.poll_submission(other_device),
            SubmissionState::Failed(_)
        ));
        let unknown = SubmissionToken {
            owner: first.owner,
            id: first.id + 1000,
            ..first
        };
        match backend.poll_submission(unknown) {
            SubmissionState::Failed(reason) => assert!(reason.contains("unknown submission token")),
            other => panic!("unknown token must fail, got {other:?}"),
        }

        let (second_image, second) = backend
            .submit_pixel_fusion_async(&input, &fusion)
            .expect("second CPU submission");
        assert_ne!(first.id, second.id);
        assert!(
            second.submitted_at_ns >= first.submitted_at_ns,
            "submission timestamps must be monotonic"
        );
        assert_eq!(second_image.pixels, expected.pixels);
        assert_eq!(
            backend.poll_submission(second),
            SubmissionState::Completed
        );

        backend.prune_finished_submissions();
        assert!(matches!(
            backend.poll_submission(first),
            SubmissionState::Failed(_)
        ));
    }

    #[test]
    fn resident_chain_submits_all_stages_without_intermediate_readback() {
        let mut backend = CpuComputeBackend::new();
        let (width, height) = (9, 7);
        let input = synthetic_rgba8(width, height);
        let byte_len = input.pixels.len();
        let stage1 = PixelStageFusion::new()
            .with_stage(PixelOp::Brightness { delta: 0.12 })
            .unwrap();
        let stage2 = PixelStageFusion::new()
            .with_stage(PixelOp::Whiten { strength: 0.5 })
            .unwrap()
            .with_stage(make_s_curve_lut1d())
            .unwrap();

        let b0 = backend.allocate_buffer(byte_len, BufferUsage::StorageReadWrite).unwrap();
        let b1 = backend.allocate_buffer(byte_len, BufferUsage::StorageReadWrite).unwrap();
        let b2 = backend.allocate_buffer(byte_len, BufferUsage::StorageWrite).unwrap();
        backend.upload_buffer(b0, &input.pixels).unwrap();
        let h0 = backend.buffer_handle(b0).unwrap();
        let h1 = backend.buffer_handle(b1).unwrap();
        let h2 = backend.buffer_handle(b2).unwrap();

        let owner = backend.owner();
        let lease = backend.resident_registry_mut().register(ResidentKind::Lut, owner, 256 * 3);
        let steps = [
            ChainDispatchStep::new(h0, h1, width, height, stage1.clone()).with_pinned(vec![lease]),
            ChainDispatchStep::new(h1, h2, width, height, stage2.clone()).with_pinned(vec![lease]),
        ];
        let receipt = backend.dispatch_chain_buffer(&steps).expect("resident chain");
        assert!(receipt.is_resident());
        assert_eq!(receipt.d2h_bytes, 0, "no per-operator readback");
        assert_eq!(receipt.stages, 2);
        assert_eq!(receipt.memory_passes, 2);
        assert_eq!(backend.download_buffer(b0).unwrap(), input.pixels);

        let expected = stage2
            .execute_fused(&stage1.execute_fused(&input).unwrap())
            .unwrap();
        assert_eq!(backend.download_buffer(b2).unwrap(), expected.pixels);
        assert_eq!(
            backend.resident_registry().lease_count(),
            1,
            "lease survives the chain and can be reclaimed later"
        );
        assert!(backend.resident_registry().can_reclaim(lease));
    }

    #[test]
    fn chain_validation_failure_does_not_leak_a_shared_pinned_lease() {
        let mut backend = CpuComputeBackend::new();
        let (width, height) = (4, 3);
        let image = synthetic_rgba8(width, height);
        let byte_len = image.pixels.len();
        let fusion = PixelStageFusion::new()
            .with_stage(PixelOp::Brightness { delta: 0.1 })
            .unwrap();

        let src = backend
            .allocate_buffer(byte_len, BufferUsage::StorageRead)
            .unwrap();
        let dst = backend
            .allocate_buffer(byte_len, BufferUsage::StorageWrite)
            .unwrap();
        let read_only = backend
            .allocate_buffer(byte_len, BufferUsage::StorageRead)
            .unwrap();
        backend.upload_buffer(src, &image.pixels).unwrap();
        let h_src = backend.buffer_handle(src).unwrap();
        let h_dst = backend.buffer_handle(dst).unwrap();
        let h_read_only = backend.buffer_handle(read_only).unwrap();

        let owner = backend.owner();
        let lease = backend
            .resident_registry_mut()
            .register(ResidentKind::Lut, owner, 256);
        let steps = [
            ChainDispatchStep::new(h_src, h_dst, width, height, fusion.clone())
                .with_pinned(vec![lease]),
            // The same lease appears again, then the step fails validation on
            // a read-only destination.
            ChainDispatchStep::new(h_src, h_read_only, width, height, fusion)
                .with_pinned(vec![lease]),
        ];
        assert!(matches!(
            backend.dispatch_chain_buffer(&steps),
            Err(ComputeError::InvalidParameter(_))
        ));
        assert!(
            backend.resident_registry().can_reclaim(lease),
            "a lease pinned by two steps must not leak a holder on the error path"
        );
    }

    #[test]
    fn async_resident_submission_cancel_and_stale_generation_are_safe() {
        let mut backend = CpuComputeBackend::new();
        let image = synthetic_rgba8(6, 4);
        let fusion = PixelStageFusion::new()
            .with_stage(PixelOp::Brightness { delta: 0.2 })
            .unwrap();
        let output = backend
            .allocate_buffer(image.pixels.len(), BufferUsage::StorageWrite)
            .unwrap();
        let handle = backend.buffer_handle(output).unwrap();

        let pending = backend
            .submit_fusion_async_resident(&image, &fusion, AsyncOutput::Buffer(handle))
            .unwrap();
        assert_eq!(pending.state, SubmissionState::Pending);
        assert_eq!(pending.output, AsyncOutput::Buffer(handle));
        assert_eq!(backend.poll_submission(pending.token), SubmissionState::Pending);
        assert_eq!(
            backend.poll_submission_output(pending.token).output,
            AsyncOutput::Buffer(handle),
            "polling must return the bound device output"
        );
        assert!(backend.cancel_submission(pending.token));
        assert_eq!(
            backend.poll_submission(pending.token),
            SubmissionState::Cancelled
        );
        assert!(!backend.cancel_submission(pending.token));

        let running = backend
            .submit_fusion_async_resident(&image, &fusion, AsyncOutput::Buffer(handle))
            .unwrap();
        assert!(backend.mark_submission_running(running.token));
        assert_eq!(backend.poll_submission(running.token), SubmissionState::Running);
        assert!(backend.complete_submission(running.token, Some(image.clone())));
        let completed = backend.poll_submission_output(running.token);
        assert_eq!(completed.state, SubmissionState::Completed);
        assert_eq!(completed.image.as_ref(), Some(&image));

        let second = backend
            .submit_fusion_async_resident(&image, &fusion, AsyncOutput::Buffer(handle))
            .unwrap();
        let old_generation = backend.generation();
        backend.rebuild_after_device_loss().unwrap();
        assert_eq!(backend.generation().0, old_generation.0 + 1);
        match backend.poll_submission(second.token) {
            SubmissionState::Failed(reason) => assert!(reason.contains("older device generation")),
            other => panic!("stale token must be rejected, got {other:?}"),
        }
        assert!(!backend.cancel_submission(second.token));
    }

    #[test]
    fn resident_registry_never_reclaims_a_resource_with_inflight_holders() {
        let mut registry = ResidentResourceRegistry::new();
        let owner = DeviceResourceOwner::new(Backend::Cuda, 0);
        let lut = registry.register(ResidentKind::Lut, owner, 4096);
        let mask = registry.register(ResidentKind::Mask, owner, 8192);

        registry.retain(&[lut, mask]).unwrap();
        assert!(!registry.can_reclaim(lut));
        assert!(registry.unregister(lut).is_err(), "held lease must not be freed");
        assert!(registry.reclaim_idle().is_empty(), "idle reclaim must skip held leases");

        registry.release_holder(lut).unwrap();
        registry.release_holder(mask).unwrap();
        assert!(registry.can_reclaim(lut));
        let mut reclaimed = registry.reclaim_idle();
        reclaimed.sort_unstable();
        let mut expected = vec![lut, mask];
        expected.sort_unstable();
        assert_eq!(reclaimed, expected);
        assert_eq!(registry.lease_count(), 0);

        // Device loss invalidates every lease and bumps the generation.
        let stale = registry.register(ResidentKind::Intermediate, owner, 512);
        let old_gen = registry.generation();
        let new_gen = registry.on_device_lost();
        assert!(new_gen > old_gen);
        assert_eq!(registry.lease_count(), 0);
        assert!(registry.retain(&[stale]).is_err());
    }

    #[test]
    fn memory_budget_reclaims_idle_leases_and_trims_pools() {
        let mut backend = CpuComputeBackend::new();
        let image = synthetic_rgba8(8, 8);
        let fusion = PixelStageFusion::new()
            .with_stage(PixelOp::Brightness { delta: 0.1 })
            .unwrap();
        let (_out, _receipt) = backend.dispatch_pixel_fusion(&image, &fusion).unwrap();
        assert!(backend.pool_stats().pooled_buffers > 0);

        let owner = backend.owner();
        let _lease = backend
            .resident_registry_mut()
            .register(ResidentKind::Mask, owner, 1024);
        let budget = ComputeMemoryBudget::mobile().with_pressure(3);
        assert!(budget.is_pressured());
        backend.set_memory_budget(budget);
        let reclaimed = backend.reclaim_memory();
        assert!(reclaimed >= 2, "idle buffers and leases must be reclaimed");
        assert_eq!(backend.pool_stats().pooled_buffers, 0);
        assert_eq!(backend.resident_registry().lease_count(), 0);

        let tiny = ComputeMemoryBudget::new(4, 4);
        assert!(matches!(
            backend.allocate_buffer(16, BufferUsage::StorageRead),
            Err(ComputeError::BudgetExceeded(_))
        ));
        assert!(!tiny.can_allocate(8, 8));
    }

    #[test]
    fn unsupported_backends_use_backward_compatible_trait_defaults() {
        // `CudaComputeBackend::new()` never opens the driver, so this checks the
        // default trait surface on a backend that omits the new capabilities.
        let mut cuda = crate::cuda_backend::CudaComputeBackend::new();
        assert_eq!(cuda.device_index(), 0);

        assert!(matches!(
            cuda.allocate_texture(4, 4, TextureFormat::Rgba8Unorm),
            Err(ComputeError::BackendUnavailable(_))
        ));
        let texture = DeviceTextureHandle {
            id: 1,
            owner: DeviceResourceOwner::new(Backend::Cuda, 0),
            width: 4,
            height: 4,
            format: TextureFormat::Rgba8Unorm,
            generation: DeviceGeneration::INITIAL,
        };
        assert!(matches!(
            cuda.release_texture(texture),
            Err(ComputeError::BackendUnavailable(_))
        ));
        assert!(matches!(
            cuda.upload_texture(&texture, &[0u8; 64]),
            Err(ComputeError::BackendUnavailable(_))
        ));
        assert!(matches!(
            cuda.download_texture(&texture),
            Err(ComputeError::BackendUnavailable(_))
        ));

        let fusion = full_portrait_chain();
        assert!(matches!(
            cuda.dispatch_pixel_fusion_buffer(BufferId(1), BufferId(2), 4, 4, &fusion),
            Err(ComputeError::BackendUnavailable(_)
                | ComputeError::ResourceNotResident(_)
                | ComputeError::BufferNotFound(_))
        ));
        assert!(matches!(
            cuda.dispatch_pixel_fusion_texture(&texture, &texture, &fusion),
            Err(ComputeError::BackendUnavailable(_))
        ));

        let input = synthetic_rgba8(4, 4);
        assert!(matches!(
            cuda.submit_pixel_fusion_async(&input, &fusion),
            Err(ComputeError::BackendUnavailable(_))
        ));
        let token = SubmissionToken::new(7, DeviceResourceOwner::new(Backend::Cuda, 0), 0);
        assert!(matches!(cuda.poll_submission(token), SubmissionState::Failed(_)));
    }

    #[test]
    fn submission_state_machine_covers_every_legal_edge_and_rejects_regressions() {
        let mut state = SubmissionState::Pending;
        assert!(state.is_active());
        assert!(state.can_transition_to(&SubmissionState::Running));
        assert!(state.can_transition_to(&SubmissionState::Completed));
        assert!(state.can_transition_to(&SubmissionState::Cancelled));
        assert!(state.can_transition_to(&SubmissionState::Failed("device lost".into())));
        assert!(!state.can_transition_to(&SubmissionState::Pending));

        state.transition(SubmissionState::Running).unwrap();
        assert_eq!(state.state_name(), "Running");
        assert!(state.transition(SubmissionState::Completed).is_ok());
        assert!(state.is_terminal());
        assert_eq!(
            state.transition(SubmissionState::Running),
            Err(ComputeError::InvalidTransition { from: "Completed", to: "Running" })
        );

        let mut running = SubmissionState::Running;
        running.transition(SubmissionState::Cancelled).unwrap();
        assert!(running.is_cancelled());
        assert!(!running.is_active());
        assert!(!running.can_transition_to(&SubmissionState::Completed));

        let mut failing = SubmissionState::Pending;
        failing
            .transition(SubmissionState::Failed("kernel".into()))
            .unwrap();
        assert!(failing.is_terminal());
        assert!(!failing.is_completed());
    }

    #[test]
    fn device_resource_handle_round_trips_through_async_output() {
        let mut backend = CpuComputeBackend::new();
        let buffer = backend
            .allocate_buffer(64, BufferUsage::StorageReadWrite)
            .unwrap();
        let handle = backend.buffer_handle(buffer).unwrap();
        let resource = DeviceResourceHandle::from(handle);

        assert_eq!(resource.kind(), "buffer");
        assert_eq!(resource.owner(), backend.owner());
        assert_eq!(resource.generation(), backend.generation());
        assert_eq!(resource.byte_len(), Some(64));
        assert!(resource.is_valid_on(backend.owner(), backend.generation()));
        assert_eq!(resource.to_async_output(), AsyncOutput::Buffer(handle));
        assert_eq!(
            DeviceResourceHandle::try_from(AsyncOutput::Buffer(handle)).unwrap(),
            resource
        );
        assert_eq!(
            DeviceResourceHandle::try_from(AsyncOutput::None),
            Err(ComputeError::InvalidParameter("submission has no device output"))
        );
        assert!(resource.as_texture().is_none());
        assert_eq!(resource.as_buffer(), Some(&handle));
    }

    #[test]
    fn async_resident_submission_returns_device_texture_without_host_image() {
        let mut backend = CpuComputeBackend::new();
        let input = synthetic_rgba8(8, 4);
        let fusion = PixelStageFusion::new()
            .with_stage(PixelOp::Brightness { delta: 0.25 })
            .unwrap();
        let texture = backend
            .allocate_texture(8, 4, TextureFormat::Rgba8Unorm)
            .unwrap();

        let submitted = backend
            .submit_fusion_async_resident(&input, &fusion, AsyncOutput::Texture(texture))
            .expect("resident texture submission");
        assert_eq!(submitted.state, SubmissionState::Pending);
        assert!(submitted.is_device_resident());
        assert_eq!(
            submitted.resource(),
            Some(DeviceResourceHandle::Texture(texture)),
            "the submission hands back the device resource directly"
        );

        // The in-flight submission pins its output: releasing it is refused.
        assert_eq!(backend.texture_in_flight(texture.id), Some(submitted.token.id));
        assert!(matches!(
            backend.release_texture(texture),
            Err(ComputeError::ResourceInUse(_))
        ));
        assert!(backend.mark_submission_running(submitted.token));
        assert_eq!(
            backend.poll_submission(submitted.token),
            SubmissionState::Running
        );
        assert!(backend.complete_submission(submitted.token, None));

        let polled = backend.poll_submission_output(submitted.token);
        assert_eq!(polled.state, SubmissionState::Completed);
        assert!(
            polled.image.is_none(),
            "a device output must not force a CPU image"
        );
        assert_eq!(
            backend.poll_submission_resource(submitted.token),
            Some(DeviceResourceHandle::Texture(texture))
        );

        let expected = fusion.execute_serial(&input).unwrap();
        assert_eq!(
            backend.download_texture(&texture).unwrap(),
            expected.pixels,
            "completion writes the fused pixels into the bound device texture"
        );

        // A terminal submission no longer pins the texture.
        assert_eq!(backend.texture_in_flight(texture.id), None);
        backend.release_texture(texture).unwrap();
    }

    #[test]
    fn release_buffer_is_refused_while_submission_is_in_flight_and_frees_after_cancel() {
        let mut backend = CpuComputeBackend::new();
        let input = synthetic_rgba8(6, 3);
        let fusion = PixelStageFusion::new()
            .with_stage(PixelOp::Brightness { delta: -0.15 })
            .unwrap();
        let buffer = backend
            .allocate_buffer(input.pixels.len(), BufferUsage::StorageWrite)
            .unwrap();
        let handle = backend.buffer_handle(buffer).unwrap();

        let submitted = backend
            .submit_fusion_async_resident(&input, &fusion, AsyncOutput::Buffer(handle))
            .unwrap();
        assert_eq!(backend.buffer_in_flight(buffer), Some(submitted.token.id));
        assert!(matches!(
            backend.release_buffer(buffer),
            Err(ComputeError::ResourceInUse(_))
        ));

        assert!(backend.cancel_submission(submitted.token));
        assert_eq!(
            backend.poll_submission(submitted.token),
            SubmissionState::Cancelled
        );
        assert_eq!(
            backend.buffer_in_flight(buffer),
            None,
            "cancellation drops the in-flight binding"
        );
        backend.release_buffer(buffer).unwrap();

        // Completion also releases the pin, and the buffer holds the result.
        let buffer = backend
            .allocate_buffer(input.pixels.len(), BufferUsage::StorageWrite)
            .unwrap();
        let handle = backend.buffer_handle(buffer).unwrap();
        let submitted = backend
            .submit_fusion_async_resident(&input, &fusion, AsyncOutput::Buffer(handle))
            .unwrap();
        assert!(backend.complete_submission(submitted.token, None));
        assert_eq!(backend.buffer_in_flight(buffer), None);
        let expected = fusion.execute_serial(&input).unwrap();
        assert_eq!(backend.download_buffer(buffer).unwrap(), expected.pixels);
        backend.release_buffer(buffer).unwrap();
    }

    #[test]
    fn async_submission_pins_resident_leases_until_terminal() {
        let mut backend = CpuComputeBackend::new();
        let input = synthetic_rgba8(4, 4);
        let fusion = PixelStageFusion::new()
            .with_stage(PixelOp::Rosy { strength: 0.3 })
            .unwrap();
        let owner = backend.owner();
        let lease = backend
            .resident_registry_mut()
            .register(ResidentKind::Lut, owner, 768);
        let output = backend
            .allocate_buffer(input.pixels.len(), BufferUsage::StorageWrite)
            .unwrap();
        let handle = backend.buffer_handle(output).unwrap();

        let submitted = backend
            .submit_fusion_async_resident_pinned(
                &input,
                &fusion,
                AsyncOutput::Buffer(handle),
                &[lease],
            )
            .expect("pinned resident submission");
        assert!(
            !backend.resident_registry().can_reclaim(lease),
            "an in-flight submission must keep its resident lease alive"
        );

        assert!(backend.cancel_submission(submitted.token));
        assert!(
            backend.resident_registry().can_reclaim(lease),
            "cancellation releases exactly the holder it took"
        );

        // The completed path releases its holder too.
        let submitted = backend
            .submit_fusion_async_resident_pinned(
                &input,
                &fusion,
                AsyncOutput::Buffer(handle),
                &[lease],
            )
            .unwrap();
        assert!(backend.complete_submission(submitted.token, None));
        assert!(backend.resident_registry().can_reclaim(lease));
        backend.release_buffer(output).unwrap();
    }

    #[test]
    fn failed_submission_is_terminal_and_releases_pins() {
        let mut backend = CpuComputeBackend::new();
        let input = synthetic_rgba8(3, 4);
        let fusion = PixelStageFusion::new()
            .with_stage(PixelOp::Rosy { strength: 0.2 })
            .unwrap();
        let output = backend
            .allocate_buffer(input.pixels.len(), BufferUsage::StorageWrite)
            .unwrap();
        let handle = backend.buffer_handle(output).unwrap();
        let owner = backend.owner();
        let lease = backend
            .resident_registry_mut()
            .register(ResidentKind::Mask, owner, 512);
        let submitted = backend
            .submit_fusion_async_resident_pinned(
                &input,
                &fusion,
                AsyncOutput::Buffer(handle),
                &[lease],
            )
            .unwrap();

        assert!(matches!(
            backend.submission_state(submitted.token.id),
            Some(SubmissionState::Pending)
        ));
        assert!(backend.fail_submission(submitted.token, "kernel launch failed"));
        match backend.poll_submission(submitted.token) {
            SubmissionState::Failed(reason) => assert_eq!(reason, "kernel launch failed"),
            other => panic!("failed submission must stay failed, got {other:?}"),
        }
        assert!(
            !backend.complete_submission(submitted.token, None),
            "a terminal submission cannot be completed"
        );
        assert!(
            backend.resident_registry().can_reclaim(lease),
            "failure releases the pinned lease"
        );
        assert_eq!(backend.buffer_in_flight(output), None);
        backend.release_buffer(output).unwrap();
    }

    #[test]
    fn expired_tokens_are_rejected_without_touching_current_work() {
        let mut backend = CpuComputeBackend::new();
        let input = synthetic_rgba8(5, 5);
        let fusion = PixelStageFusion::new()
            .with_stage(PixelOp::Saturation { amount: 0.2 })
            .unwrap();
        let output = backend
            .allocate_buffer(input.pixels.len(), BufferUsage::StorageWrite)
            .unwrap();
        let handle = backend.buffer_handle(output).unwrap();
        let submitted = backend
            .submit_fusion_async_resident(&input, &fusion, AsyncOutput::Buffer(handle))
            .unwrap();

        let expired = SubmissionToken {
            generation: DeviceGeneration(0),
            resource_generation: DeviceGeneration(0),
            ..submitted.token
        };
        assert!(expired.is_expired(backend.generation()));
        assert!(submitted.token.is_current(backend.owner(), backend.generation()));
        assert!(
            !backend.cancel_submission(expired),
            "an expired token must not cancel current work"
        );
        assert_eq!(
            backend.poll_submission(submitted.token),
            SubmissionState::Pending,
            "the live submission is untouched"
        );
        assert!(
            backend.cancel_expired_submissions().is_empty(),
            "no stored submission belongs to an older generation"
        );

        assert!(backend.cancel_submission(submitted.token));
        backend.release_buffer(output).unwrap();
    }

    #[test]
    fn advancing_the_device_context_cancels_expired_submissions_before_dropping_them() {
        let mut backend = CpuComputeBackend::new();
        let input = synthetic_rgba8(4, 4);
        let fusion = PixelStageFusion::new()
            .with_stage(PixelOp::Rosy { strength: 0.25 })
            .unwrap();
        let owner = backend.owner();
        let lease = backend
            .resident_registry_mut()
            .register(ResidentKind::Mask, owner, 512);
        let output = backend
            .allocate_buffer(input.pixels.len(), BufferUsage::StorageWrite)
            .unwrap();
        let handle = backend.buffer_handle(output).unwrap();
        let submitted = backend
            .submit_fusion_async_resident_pinned(
                &input,
                &fusion,
                AsyncOutput::Buffer(handle),
                &[lease],
            )
            .unwrap();
        assert!(!backend.resident_registry().can_reclaim(lease));

        // `rebuild_after_device_loss` bumps the generation and sweeps expired
        // work while the token table still exists. Exercise the sweep on its
        // own so its effect is observable.
        backend.generation.0 += 1;
        let cancelled = backend.cancel_expired_submissions();
        assert_eq!(cancelled, vec![submitted.token.id]);
        assert_eq!(
            backend.submission_state(submitted.token.id),
            Some(&SubmissionState::Cancelled),
            "expired work terminates as Cancelled instead of vanishing"
        );
        assert!(
            backend.resident_registry().can_reclaim(lease),
            "the sweep releases the pins the expired submission took"
        );
        assert!(
            backend.cancel_expired_submissions().is_empty(),
            "a terminal submission is not swept twice"
        );
    }

    #[test]
    fn newer_submission_supersedes_older_ones_writing_the_same_output() {
        let mut backend = CpuComputeBackend::new();
        let input = synthetic_rgba8(6, 6);
        let fusion = PixelStageFusion::new()
            .with_stage(PixelOp::Brightness { delta: 0.1 })
            .unwrap();
        let output = backend
            .allocate_buffer(input.pixels.len(), BufferUsage::StorageWrite)
            .unwrap();
        let handle = backend.buffer_handle(output).unwrap();

        let older = backend
            .submit_fusion_async_resident(&input, &fusion, AsyncOutput::Buffer(handle))
            .unwrap();
        let newer = backend
            .submit_fusion_async_resident(&input, &fusion, AsyncOutput::Buffer(handle))
            .unwrap();
        assert!(older.token.id < newer.token.id);

        // Passing the older token must not abort the newer submission.
        assert!(backend
            .cancel_superseded_submissions(older.token)
            .is_empty());
        assert_eq!(
            backend.poll_submission(newer.token),
            SubmissionState::Pending
        );

        // The newest submission cancels the older one and keeps its own pin.
        assert_eq!(
            backend.cancel_superseded_submissions(newer.token),
            vec![older.token.id]
        );
        assert_eq!(
            backend.poll_submission(older.token),
            SubmissionState::Cancelled
        );
        assert_eq!(
            backend.poll_submission(newer.token),
            SubmissionState::Pending
        );
        assert!(
            matches!(
                backend.release_buffer(output),
                Err(ComputeError::ResourceInUse(_))
            ),
            "the winning submission still pins the output"
        );

        assert!(backend.cancel_submission(newer.token));
        backend.release_buffer(output).unwrap();
    }

    #[test]
    fn resident_submission_rejects_foreign_undersized_and_readonly_outputs() {
        let mut backend = CpuComputeBackend::new();
        let input = synthetic_rgba8(4, 3);
        let fusion = PixelStageFusion::new()
            .with_stage(PixelOp::Whiten { strength: 0.4 })
            .unwrap();
        let byte_len = input.pixels.len();

        let foreign = DeviceResourceHandle::Buffer(DeviceBufferHandle {
            id: BufferId(77),
            owner: DeviceResourceOwner::new(Backend::Cuda, 0),
            byte_len,
            usage: BufferUsage::StorageWrite,
            generation: DeviceGeneration::INITIAL,
        });
        assert!(matches!(
            backend.submit_fusion_async_resident(
                &input,
                &fusion,
                foreign.to_async_output()
            ),
            Err(ComputeError::StaleSubmission(_))
        ));

        let read_only = backend
            .allocate_buffer(byte_len, BufferUsage::StorageRead)
            .unwrap();
        let read_only_handle = backend.buffer_handle(read_only).unwrap();
        assert_eq!(
            backend.submit_fusion_async_resident(
                &input,
                &fusion,
                AsyncOutput::Buffer(read_only_handle)
            ),
            Err(ComputeError::InvalidParameter(
                "async output buffer is not writable"
            ))
        );

        let small = backend
            .allocate_buffer(4, BufferUsage::StorageWrite)
            .unwrap();
        let small_handle = backend.buffer_handle(small).unwrap();
        assert_eq!(
            backend.submit_fusion_async_resident(
                &input,
                &fusion,
                AsyncOutput::Buffer(small_handle)
            ),
            Err(ComputeError::BufferSizeMismatch {
                expected: byte_len,
                actual: 4,
            })
        );

        let wide = backend
            .allocate_texture(4, 3, TextureFormat::Rgba16Unorm)
            .unwrap();
        assert_eq!(
            backend.submit_fusion_async_resident(&input, &fusion, AsyncOutput::Texture(wide)),
            Err(ComputeError::InvalidParameter(
                "async texture output must be Rgba8Unorm"
            ))
        );

        let tensor = DeviceTensorHandle {
            id: 11,
            owner: backend.owner(),
            byte_len,
            element_bits: 8,
            generation: backend.generation(),
        };
        assert_eq!(
            backend.submit_fusion_async_resident(&input, &fusion, AsyncOutput::Tensor(tensor)),
            Err(ComputeError::InvalidParameter(
                "pixel fusion cannot be written into a tensor output"
            ))
        );

        backend.release_buffer(read_only).unwrap();
        backend.release_buffer(small).unwrap();
        backend.release_texture(wide).unwrap();
    }
}
