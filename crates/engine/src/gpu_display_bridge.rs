//! GPU direct display bridge (B06): hand a compute result to the GPUI
//! compositor without forcing a host readback.
//!
//! The compute layer (`aurora_portrait::compute_backend`) produces a
//! [`DeviceTextureHandle`] owned by a device context. GPUI needs a texture it
//! can draw. This module is the contract between the two:
//!
//! * [`plan_display`] classifies a `(compute backend, display API, format)`
//!   triple into an [`InteropPath`]. `Native` and `SharedHandle` are the
//!   zero-readback paths; `Readback` is an explicit, counted fallback;
//!   `Unsupported` is never presented.
//! * [`DisplayBridge`] registers compute textures, verifies handle ownership
//!   and device generation, tracks a frame from fence to presentation, and
//!   refuses to recycle a texture the compositor is still using.
//! * [`DisplayHandoffReceipt`] records the path actually taken, the frame size
//!   and the bytes that crossed the bus. A receipt on `Native`/`SharedHandle`
//!   must report zero readback; a `Readback` receipt reports exactly one
//!   frame copy.
//!
//! Nothing here talks to a driver. A platform adapter resolves the opaque
//! texture identity; this module only enforces the lifecycle and accounting
//! rules, so it compiles and is tested on every platform.
//!
//! # Lifecycle
//!
//! ```text
//! register_texture      (compute texture -> display handle)
//!   begin_frame         AwaitingFence while the compute token is Pending/Running
//!     update_fence      Completed -> Ready | Cancelled/Failed -> terminal
//!       present         Ready -> Presented, emits the handoff receipt
//!         end_frame     Presented -> Released, texture pin dropped
//! ```
//!
//! A late `Cancelled`/`Failed` fence observed after `present` is ignored: the
//! frame is already owned by the compositor, so only `end_frame` releases its
//! texture pin. Terminal frame records are capped so a long session cannot grow
//! the frame table without bound.
//!
//! A texture has at most one active frame. Releasing or re-framing it while a
//! frame is active is a typed error, not a silent reuse. Device loss fails
//! every in-flight frame and bumps the generation, so stale handles are refused
//! before they can reach a recycled allocation.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use aurora_portrait::compute_backend::{
    DeviceGeneration, DeviceResourceOwner, DeviceTextureHandle, SubmissionState, SubmissionToken,
    TextureFormat,
};
use aurora_portrait::device::Backend;

// ───────────────────────────── identity ─────────────────────────────

/// Identity of one [`DisplayBridge`] instance.
///
/// Handles carry it so a texture registered by one bridge can never be
/// presented or released through another, even when the underlying compute
/// texture ids collide.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DisplayBridgeId(pub u64);

impl DisplayBridgeId {
    fn allocate() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

impl fmt::Display for DisplayBridgeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "display-bridge-{}", self.0)
    }
}

/// The graphics API that owns the GPUI presentation texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DisplayApi {
    /// Apple Metal (macOS swapchain / CAMetalLayer).
    Metal,
    /// Direct3D 12 (Windows compositor).
    Dx12,
    /// Vulkan swapchain (Windows/Linux/Android).
    Vulkan,
    /// GPUI's portable wgpu renderer, which is itself backed by Metal, D3D12
    /// or Vulkan depending on the platform.
    Wgpu,
}

impl DisplayApi {
    /// Every display API the bridge models.
    pub const ALL: [Self; 4] = [Self::Metal, Self::Dx12, Self::Vulkan, Self::Wgpu];

    /// Stable lowercase identifier for receipts and diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Metal => "metal",
            Self::Dx12 => "dx12",
            Self::Vulkan => "vulkan",
            Self::Wgpu => "wgpu",
        }
    }

    /// Whether this API can present on the platform this build targets.
    ///
    /// This is a build-level answer, not a hardware probe: a Windows machine
    /// without a D3D12 device still reports `Dx12` here, and the caller must
    /// still check its own device probe before registering a texture.
    pub const fn is_supported_here(self) -> bool {
        match self {
            Self::Metal => cfg!(target_os = "macos"),
            Self::Dx12 => cfg!(windows),
            Self::Vulkan => cfg!(any(windows, target_os = "linux", target_os = "android")),
            Self::Wgpu => true,
        }
    }
}

impl fmt::Display for DisplayApi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

// ───────────────────────────── interop planning ─────────────────────────────

/// How a compute result reaches the display texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InteropPath {
    /// The compute and display APIs are the same device: pixels are written
    /// directly into the presented texture. Zero readback.
    Native,
    /// The texture crosses an OS share boundary (CUDA↔D3D12, IOSurface,
    /// Vulkan external memory, D3D12 shared handle). Zero readback.
    SharedHandle,
    /// The result must be copied to host memory and re-uploaded. The number of
    /// bytes is reported, so a "readback-free" claim can never hide here.
    Readback,
    /// No path exists on this platform/build. Nothing is presented.
    Unsupported,
}

impl InteropPath {
    /// Whether a handoff on this path copies nothing back to the CPU.
    pub const fn is_zero_readback(self) -> bool {
        matches!(self, Self::Native | Self::SharedHandle)
    }

    /// Whether pixels can reach the display without a host copy.
    pub const fn is_direct(self) -> bool {
        self.is_zero_readback()
    }

    /// Stable lowercase identifier for receipts.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::SharedHandle => "shared_handle",
            Self::Readback => "readback",
            Self::Unsupported => "unsupported",
        }
    }
}

impl fmt::Display for InteropPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Why the requested backend could not be presented directly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DisplayFallbackReason {
    /// The display API is not compiled/targeted on this platform.
    PlatformUnsupported,
    /// The compute API has no display interop (HIP/SYCL/OpenCL/NPU).
    ComputeApiNotDisplayable,
    /// The pixel format needs conversion before it can be presented.
    FormatNeedsConversion,
    /// A shared-handle path exists in principle but not between this pair of
    /// APIs on this platform.
    SharedHandleUnavailable,
    /// The device context was lost; the frame cannot be displayed.
    DeviceLost,
}

impl DisplayFallbackReason {
    /// Stable lowercase identifier for receipts and logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PlatformUnsupported => "platform_unsupported",
            Self::ComputeApiNotDisplayable => "compute_api_not_displayable",
            Self::FormatNeedsConversion => "format_needs_conversion",
            Self::SharedHandleUnavailable => "shared_handle_unavailable",
            Self::DeviceLost => "device_lost",
        }
    }
}

impl fmt::Display for DisplayFallbackReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The display handoff plan for one `(compute owner, display API, format)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DisplayPlan {
    pub compute_owner: DeviceResourceOwner,
    pub display_api: DisplayApi,
    pub path: InteropPath,
    /// `Some` when direct display was not possible, including when the chosen
    /// path is a counted readback. CPU compute is the one intentional readback
    /// path and leaves this `None`.
    pub fallback: Option<DisplayFallbackReason>,
}

impl DisplayPlan {
    /// Whether some presentation path exists.
    pub const fn is_supported(self) -> bool {
        !matches!(self.path, InteropPath::Unsupported)
    }

    /// Whether this plan presents without a CPU copy.
    pub fn is_zero_readback(self) -> bool {
        self.path.is_zero_readback() && self.fallback.is_none()
    }

    /// Whether this plan copies the frame through host memory.
    pub const fn readback_required(self) -> bool {
        matches!(self.path, InteropPath::Readback)
    }
}

impl fmt::Display for DisplayPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} -> {} via {}",
            self.compute_owner, self.display_api, self.path
        )?;
        if let Some(reason) = self.fallback {
            write!(f, " (fallback: {reason})")?;
        }
        Ok(())
    }
}

/// Whether a texture format can be presented without conversion.
///
/// Only 8-bit normalized RGBA is treated as a direct display format here. A
/// wider working format is still displayable, but the bridge reports it as a
/// readback/conversion path instead of pretending the compositor accepted it.
pub const fn format_is_displayable(format: TextureFormat) -> bool {
    matches!(format, TextureFormat::Rgba8Unorm)
}

/// Whether the compute backend itself can exist on this platform/build.
fn compute_backend_supported_here(backend: Backend) -> bool {
    match backend {
        Backend::Cpu => true,
        Backend::Cuda => cfg!(any(windows, target_os = "linux")),
        Backend::Metal => cfg!(target_os = "macos"),
        Backend::Vulkan => cfg!(
            any(windows, target_os = "linux", target_os = "android", target_os = "macos")
        ),
        Backend::Dx12 => cfg!(windows),
        Backend::Hip | Backend::Sycl => cfg!(any(windows, target_os = "linux")),
        Backend::OpenCl | Backend::Npu => true,
    }
}

/// Classify how a compute result can reach a GPUI display texture.
///
/// This function is pure and platform-aware only through `cfg!`; it never
/// probes hardware. The result is deliberately conservative: a path is
/// zero-readback only when the API pair and format are known to support it.
pub fn plan_display(
    compute_owner: DeviceResourceOwner,
    display_api: DisplayApi,
    format: TextureFormat,
) -> DisplayPlan {
    let unsupported = move |fallback: DisplayFallbackReason| DisplayPlan {
        compute_owner,
        display_api,
        path: InteropPath::Unsupported,
        fallback: Some(fallback),
    };

    if !display_api.is_supported_here() || !compute_backend_supported_here(compute_owner.backend) {
        return unsupported(DisplayFallbackReason::PlatformUnsupported);
    }

    let (path, fallback) = match compute_owner.backend {
        Backend::Cpu => (InteropPath::Readback, None),
        Backend::Cuda => match display_api {
            // CUDA↔D3D12 external-memory / shared-texture interop.
            DisplayApi::Dx12 => (InteropPath::SharedHandle, None),
            // GPUI's Windows wgpu renderer runs on D3D12, so the same shared
            // texture is importable; other wgpu backends are not guaranteed.
            DisplayApi::Wgpu if cfg!(windows) => (InteropPath::SharedHandle, None),
            _ => (
                InteropPath::Readback,
                Some(DisplayFallbackReason::SharedHandleUnavailable),
            ),
        },
        Backend::Metal => match display_api {
            DisplayApi::Metal => (InteropPath::Native, None),
            // wgpu on macOS is Metal-backed and accepts an IOSurface share.
            DisplayApi::Wgpu => (InteropPath::SharedHandle, None),
            _ => (
                InteropPath::Readback,
                Some(DisplayFallbackReason::SharedHandleUnavailable),
            ),
        },
        Backend::Vulkan => match display_api {
            DisplayApi::Vulkan => (InteropPath::Native, None),
            DisplayApi::Wgpu => (InteropPath::SharedHandle, None),
            _ => (
                InteropPath::Readback,
                Some(DisplayFallbackReason::SharedHandleUnavailable),
            ),
        },
        Backend::Dx12 => match display_api {
            DisplayApi::Dx12 => (InteropPath::Native, None),
            DisplayApi::Wgpu if cfg!(windows) => (InteropPath::SharedHandle, None),
            _ => (
                InteropPath::Readback,
                Some(DisplayFallbackReason::SharedHandleUnavailable),
            ),
        },
        // Accelerators without a display interop still produce pixels; the
        // only honest path is a counted readback.
        Backend::Hip | Backend::Sycl | Backend::OpenCl | Backend::Npu => (
            InteropPath::Readback,
            Some(DisplayFallbackReason::ComputeApiNotDisplayable),
        ),
    };

    if path.is_zero_readback() && !format_is_displayable(format) {
        return DisplayPlan {
            compute_owner,
            display_api,
            path: InteropPath::Readback,
            fallback: Some(DisplayFallbackReason::FormatNeedsConversion),
        };
    }

    DisplayPlan {
        compute_owner,
        display_api,
        path,
        fallback,
    }
}

// ───────────────────────────── errors ─────────────────────────────

/// Typed failures of the display handoff contract.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DisplayBridgeError {
    /// The handle was issued by a different [`DisplayBridge`].
    ForeignBridge {
        expected: DisplayBridgeId,
        actual: DisplayBridgeId,
    },
    /// The resource belongs to a different compute device.
    ForeignDevice {
        expected: DeviceResourceOwner,
        actual: DeviceResourceOwner,
    },
    /// The resource or frame predates the current device generation.
    StaleGeneration {
        expected: DeviceGeneration,
        actual: DeviceGeneration,
    },
    /// The submission token is expired or belongs to another device.
    StaleSubmission(String),
    /// The compute fence terminated before the frame could be presented.
    FrameRejected(String),
    UnknownTexture(u64),
    UnknownFrame(u64),
    /// The same compute texture was registered twice.
    DuplicateTexture(u64),
    /// A forged handle reused an id with different dimensions/format.
    TextureHandleMismatch(u64),
    /// The texture is still bound to an active frame.
    TextureInUse { texture: u64, frame: u64 },
    /// The frame is not in a state that permits this operation.
    FrameNotReady { frame: u64, state: FrameState },
    /// A frame transition the lifecycle forbids.
    InvalidFrameTransition { from: FrameState, to: FrameState },
    /// The display API cannot present on this platform/build.
    UnsupportedPlatform { api: DisplayApi },
    /// The device context was lost.
    DeviceLost,
}

impl fmt::Display for DisplayBridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ForeignBridge { expected, actual } => write!(
                f,
                "display handle belongs to {actual}, not {expected}"
            ),
            Self::ForeignDevice { expected, actual } => write!(
                f,
                "resource belongs to {actual}, not {expected}"
            ),
            Self::StaleGeneration { expected, actual } => write!(
                f,
                "resource generation {actual:?} is stale (current {expected:?})"
            ),
            Self::StaleSubmission(msg) => write!(f, "stale display submission: {msg}"),
            Self::FrameRejected(msg) => write!(f, "frame cannot be presented: {msg}"),
            Self::UnknownTexture(id) => write!(f, "display texture {id} is not registered"),
            Self::UnknownFrame(id) => write!(f, "display frame {id} is unknown"),
            Self::DuplicateTexture(id) => write!(f, "display texture {id} is already registered"),
            Self::TextureHandleMismatch(id) => {
                write!(f, "display texture {id} handle does not match the registration")
            }
            Self::TextureInUse { texture, frame } => write!(
                f,
                "display texture {texture} is still in use by frame {frame}"
            ),
            Self::FrameNotReady { frame, state } => {
                write!(f, "display frame {frame} is not ready (state {state})")
            }
            Self::InvalidFrameTransition { from, to } => {
                write!(f, "invalid display frame transition: {from} -> {to}")
            }
            Self::UnsupportedPlatform { api } => {
                write!(f, "display API {api} is not supported on this platform")
            }
            Self::DeviceLost => f.write_str("the display device was lost"),
        }
    }
}

impl std::error::Error for DisplayBridgeError {}

// ───────────────────────────── frames ─────────────────────────────

/// Lifecycle of one display frame.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum FrameState {
    /// Registered with the bridge; waiting for the compute fence.
    AwaitingFence,
    /// The compute fence completed; ready for GPUI to draw.
    Ready,
    /// Handed to the compositor; the texture is still pinned.
    Presented,
    /// The compositor finished with the texture; it may be recycled.
    Released,
    /// The compute work was cancelled before presentation.
    Cancelled,
    /// The frame failed (compute failure or device loss).
    Failed(String),
}

impl FrameState {
    /// Stable lowercase identifier for diagnostics.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::AwaitingFence => "awaiting_fence",
            Self::Ready => "ready",
            Self::Presented => "presented",
            Self::Released => "released",
            Self::Cancelled => "cancelled",
            Self::Failed(_) => "failed",
        }
    }

    /// Whether the texture is still pinned by this frame.
    pub const fn is_active(&self) -> bool {
        matches!(self, Self::AwaitingFence | Self::Ready | Self::Presented)
    }

    /// Whether the frame reached a terminal state.
    pub const fn is_terminal(&self) -> bool {
        !self.is_active()
    }

    /// Legal lifecycle edges.
    pub fn can_transition_to(&self, next: &Self) -> bool {
        match self {
            Self::AwaitingFence => matches!(
                next,
                Self::Ready | Self::Cancelled | Self::Failed(_)
            ),
            Self::Ready => matches!(
                next,
                Self::Presented | Self::Cancelled | Self::Failed(_)
            ),
            // Once handed to the compositor the only legal edge is release.
            // A late failure must never revoke a presented frame or drop its
            // texture pin while the compositor may still be reading it.
            Self::Presented => matches!(next, Self::Released),
            Self::Released | Self::Cancelled | Self::Failed(_) => false,
        }
    }

    fn transition(&mut self, next: Self) -> Result<(), DisplayBridgeError> {
        if !self.can_transition_to(&next) {
            return Err(DisplayBridgeError::InvalidFrameTransition {
                from: self.clone(),
                to: next,
            });
        }
        *self = next;
        Ok(())
    }
}

impl fmt::Display for FrameState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Failed(reason) => write!(f, "failed({reason})"),
            other => f.write_str(other.as_str()),
        }
    }
}

/// A compute texture registered with one [`DisplayBridge`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DisplayTextureHandle {
    /// Compute texture id, stable inside the owning device context.
    pub id: u64,
    /// Bridge that registered it.
    pub bridge: DisplayBridgeId,
    pub owner: DeviceResourceOwner,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub generation: DeviceGeneration,
}

impl DisplayTextureHandle {
    /// Storage in bytes, or `None` on dimension overflow.
    pub fn byte_len(&self) -> Option<usize> {
        (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|texels| texels.checked_mul(self.format.bytes_per_pixel()))
    }
}

/// One frame travelling from compute to the compositor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisplayFrame {
    pub id: u64,
    pub texture: DisplayTextureHandle,
    /// Compute submission whose fence guards this frame.
    pub submission: SubmissionToken,
    pub plan: DisplayPlan,
    pub state: FrameState,
}

impl DisplayFrame {
    /// Frame size in bytes, when the texture dimensions are valid.
    pub fn frame_bytes(&self) -> u64 {
        self.texture.byte_len().unwrap_or(0) as u64
    }

    /// Whether this frame's plan avoids a host copy.
    pub fn is_zero_readback(&self) -> bool {
        self.plan.is_zero_readback()
    }
}

/// What actually happened for one presented frame.
///
/// `readback_bytes` is the honest counter: zero for `Native`/`SharedHandle`,
/// exactly one frame for `Readback`. A receipt is only produced after the
/// compute fence completed and the frame was passed to the compositor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisplayHandoffReceipt {
    pub bridge: DisplayBridgeId,
    pub frame: u64,
    pub texture: DisplayTextureHandle,
    pub submission: SubmissionToken,
    pub plan: DisplayPlan,
    pub frame_bytes: u64,
    pub readback_bytes: u64,
}

impl DisplayHandoffReceipt {
    /// Whether the handoff copied nothing through host memory.
    pub fn is_zero_readback(&self) -> bool {
        self.plan.is_zero_readback() && self.readback_bytes == 0
    }

    /// Whether a display path existed at all.
    pub fn is_supported(&self) -> bool {
        self.plan.is_supported()
    }

    /// Fallback marker, if direct display was not possible.
    pub fn fallback(&self) -> Option<DisplayFallbackReason> {
        self.plan.fallback
    }

    /// Readback volume as a fraction of the frame (`0.0` for direct paths).
    pub fn readback_ratio(&self) -> f32 {
        if self.frame_bytes == 0 {
            0.0
        } else {
            self.readback_bytes as f32 / self.frame_bytes as f32
        }
    }
}

// ───────────────────────────── bridge ─────────────────────────────

#[derive(Clone, Debug)]
struct TextureEntry {
    handle: DisplayTextureHandle,
    /// The compute texture this handle wraps.
    source: DeviceTextureHandle,
    /// Frame currently pinning the texture, if any.
    in_use_by: Option<u64>,
}

/// How many terminal frame records are kept for diagnostics before the oldest
/// are dropped. Without a bound the `frames` table grows by one permanent entry
/// per presented frame for the lifetime of the bridge.
const MAX_TERMINAL_FRAME_RECORDS: usize = 32;

#[derive(Clone, Debug)]
struct FrameEntry {
    frame: DisplayFrame,
    fence: SubmissionState,
    readback_bytes: u64,
}

impl FrameEntry {
    fn receipt(&self) -> DisplayHandoffReceipt {
        DisplayHandoffReceipt {
            bridge: self.frame.texture.bridge,
            frame: self.frame.id,
            texture: self.frame.texture,
            submission: self.frame.submission,
            plan: self.frame.plan,
            frame_bytes: self.frame.frame_bytes(),
            readback_bytes: self.readback_bytes,
        }
    }
}

/// Tracks compute textures and frames handed to the GPUI compositor.
///
/// The bridge is deliberately single-threaded (`&mut self`): presentation is
/// ordered per view, and the compositor owns its own synchronization. Use one
/// bridge per display device.
#[derive(Debug)]
pub struct DisplayBridge {
    id: DisplayBridgeId,
    compute_owner: DeviceResourceOwner,
    display_api: DisplayApi,
    generation: DeviceGeneration,
    next_frame_id: u64,
    textures: HashMap<u64, TextureEntry>,
    frames: HashMap<u64, FrameEntry>,
}

impl DisplayBridge {
    /// Create a bridge for `display_api` serving textures from `compute_owner`.
    pub fn new(
        compute_owner: DeviceResourceOwner,
        display_api: DisplayApi,
        generation: DeviceGeneration,
    ) -> Self {
        Self {
            id: DisplayBridgeId::allocate(),
            compute_owner,
            display_api,
            generation,
            next_frame_id: 1,
            textures: HashMap::new(),
            frames: HashMap::new(),
        }
    }

    /// Bridge identity stamped into every handle and receipt.
    pub fn id(&self) -> DisplayBridgeId {
        self.id
    }

    /// Compute device whose textures this bridge accepts.
    pub fn compute_owner(&self) -> DeviceResourceOwner {
        self.compute_owner
    }

    /// Display API this bridge presents through.
    pub fn display_api(&self) -> DisplayApi {
        self.display_api
    }

    /// Current device context generation.
    pub fn generation(&self) -> DeviceGeneration {
        self.generation
    }

    /// Number of registered textures.
    pub fn texture_count(&self) -> usize {
        self.textures.len()
    }

    /// Number of frames whose texture is still pinned.
    pub fn active_frame_count(&self) -> usize {
        self.frames
            .values()
            .filter(|entry| entry.frame.state.is_active())
            .count()
    }

    /// One frame by id.
    pub fn frame(&self, frame_id: u64) -> Option<&DisplayFrame> {
        self.frames.get(&frame_id).map(|entry| &entry.frame)
    }

    /// Last compute-fence state observed for a frame.
    pub fn frame_fence(&self, frame_id: u64) -> Option<&SubmissionState> {
        self.frames.get(&frame_id).map(|entry| &entry.fence)
    }

    /// The display plan this bridge would use for `format`.
    pub fn plan_for(&self, format: TextureFormat) -> DisplayPlan {
        plan_display(self.compute_owner, self.display_api, format)
    }

    /// Register a compute texture for display.
    ///
    /// Refuses a texture from another device, from an older generation, an
    /// already registered id, or a platform with no presentation path.
    pub fn register_texture(
        &mut self,
        texture: DeviceTextureHandle,
    ) -> Result<DisplayTextureHandle, DisplayBridgeError> {
        if texture.owner != self.compute_owner {
            return Err(DisplayBridgeError::ForeignDevice {
                expected: self.compute_owner,
                actual: texture.owner,
            });
        }
        if texture.generation != self.generation {
            return Err(DisplayBridgeError::StaleGeneration {
                expected: self.generation,
                actual: texture.generation,
            });
        }
        if self
            .textures
            .get(&texture.id)
            .is_some_and(|entry| entry.handle.generation == self.generation)
        {
            return Err(DisplayBridgeError::DuplicateTexture(texture.id));
        }
        let plan = self.plan_for(texture.format);
        if !plan.is_supported() {
            return Err(DisplayBridgeError::UnsupportedPlatform { api: self.display_api });
        }
        let handle = DisplayTextureHandle {
            id: texture.id,
            bridge: self.id,
            owner: texture.owner,
            width: texture.width,
            height: texture.height,
            format: texture.format,
            generation: texture.generation,
        };
        self.textures.insert(
            texture.id,
            TextureEntry {
                handle,
                source: texture,
                in_use_by: None,
            },
        );
        Ok(handle)
    }

    /// Release a registered texture. Refused while a frame still pins it.
    pub fn release_texture(
        &mut self,
        handle: &DisplayTextureHandle,
    ) -> Result<(), DisplayBridgeError> {
        if handle.bridge != self.id {
            return Err(DisplayBridgeError::ForeignBridge {
                expected: self.id,
                actual: handle.bridge,
            });
        }
        let entry = self
            .textures
            .get(&handle.id)
            .ok_or(DisplayBridgeError::UnknownTexture(handle.id))?;
        if entry.handle.generation != self.generation {
            return Err(DisplayBridgeError::StaleGeneration {
                expected: self.generation,
                actual: entry.handle.generation,
            });
        }
        if entry.handle != *handle {
            return Err(DisplayBridgeError::TextureHandleMismatch(handle.id));
        }
        if let Some(frame) = entry.in_use_by {
            return Err(DisplayBridgeError::TextureInUse {
                texture: handle.id,
                frame,
            });
        }
        self.textures.remove(&handle.id);
        Ok(())
    }

    /// Begin a frame for `texture`, guarded by the compute `token`.
    ///
    /// `fence` is the compute submission's state at handoff:
    ///
    /// * `Pending`/`Running` → `AwaitingFence`; the texture is pinned and the
    ///   frame cannot be presented until [`Self::update_fence`] reports
    ///   completion.
    /// * `Completed` → `Ready` immediately.
    /// * `Cancelled`/`Failed` → refused; a terminated submission has no pixels
    ///   to show.
    pub fn begin_frame(
        &mut self,
        texture: &DisplayTextureHandle,
        token: SubmissionToken,
        fence: &SubmissionState,
    ) -> Result<DisplayFrame, DisplayBridgeError> {
        self.verify_token(token)?;
        let (plan, in_use) = {
            let entry = self.verify_texture(texture)?;
            (
                self.plan_for(entry.handle.format),
                entry.in_use_by,
            )
        };
        if !plan.is_supported() {
            return Err(DisplayBridgeError::UnsupportedPlatform { api: self.display_api });
        }
        if let Some(frame) = in_use {
            return Err(DisplayBridgeError::TextureInUse {
                texture: texture.id,
                frame,
            });
        }
        let state = match fence {
            SubmissionState::Pending | SubmissionState::Running => FrameState::AwaitingFence,
            SubmissionState::Completed => FrameState::Ready,
            SubmissionState::Cancelled => {
                return Err(DisplayBridgeError::FrameRejected(
                    "the compute submission was cancelled".into(),
                ))
            }
            SubmissionState::Failed(reason) => {
                return Err(DisplayBridgeError::FrameRejected(format!(
                    "the compute submission failed: {reason}"
                )))
            }
        };

        let id = self.next_frame_id;
        self.next_frame_id += 1;
        let frame = DisplayFrame {
            id,
            texture: *texture,
            submission: token,
            plan,
            state,
        };
        let readback_bytes = if frame.plan.readback_required() {
            frame.frame_bytes()
        } else {
            0
        };
        if let Some(entry) = self.textures.get_mut(&texture.id) {
            entry.in_use_by = Some(id);
        }
        self.frames.insert(
            id,
            FrameEntry {
                frame: frame.clone(),
                fence: fence.clone(),
                readback_bytes,
            },
        );
        Ok(frame)
    }

    /// Update a frame from its compute fence.
    ///
    /// Returns the resulting [`FrameState`]. `Completed` moves an
    /// `AwaitingFence` frame to `Ready`; `Cancelled`/`Failed` terminate it and
    /// drop the texture pin. A regression (for example `Ready -> AwaitingFence`)
    /// is an error, so a late poll cannot reopen a frame the compositor owns.
    /// Once a frame is `Presented` (or `Released`), a late `Cancelled`/`Failed`
    /// poll is ignored: the handoff already happened, and the texture pin stays
    /// until [`Self::end_frame`].
    pub fn update_fence(
        &mut self,
        frame_id: u64,
        fence: &SubmissionState,
    ) -> Result<FrameState, DisplayBridgeError> {
        self.verify_frame_generation(frame_id)?;
        let next = match fence {
            SubmissionState::Pending | SubmissionState::Running => FrameState::AwaitingFence,
            SubmissionState::Completed => FrameState::Ready,
            SubmissionState::Cancelled => FrameState::Cancelled,
            SubmissionState::Failed(reason) => FrameState::Failed(reason.clone()),
        };

        let (result, terminal) = {
            let entry = self
                .frames
                .get_mut(&frame_id)
                .ok_or(DisplayBridgeError::UnknownFrame(frame_id))?;
            let current = entry.frame.state.clone();
            if current == next {
                entry.fence = fence.clone();
                (current, false)
            } else if matches!(current, FrameState::Presented | FrameState::Released)
                && !matches!(next, FrameState::AwaitingFence)
            {
                // A frame the compositor already owns is not reopened or
                // revoked by a late fence poll: `Completed` agrees with the
                // lifecycle, and a late `Cancelled`/`Failed` arrives after the
                // handoff, so it must not drop the texture pin (only
                // `end_frame` releases a presented frame).
                entry.fence = fence.clone();
                (current, false)
            } else if current.can_transition_to(&next) {
                let terminal = next.is_terminal();
                entry.frame.state = next.clone();
                entry.fence = fence.clone();
                if terminal {
                    entry.readback_bytes = 0;
                }
                (next, terminal)
            } else {
                return Err(DisplayBridgeError::InvalidFrameTransition {
                    from: current,
                    to: next,
                });
            }
        };
        if terminal {
            self.release_texture_pin(frame_id);
            self.prune_terminal_frames();
        }
        Ok(result)
    }

    /// Present a `Ready` frame to GPUI and emit its handoff receipt.
    ///
    /// The texture stays pinned until [`Self::end_frame`] reports that the
    /// compositor is done with it.
    pub fn present(&mut self, frame_id: u64) -> Result<DisplayHandoffReceipt, DisplayBridgeError> {
        self.verify_frame_generation(frame_id)?;
        let entry = self
            .frames
            .get_mut(&frame_id)
            .ok_or(DisplayBridgeError::UnknownFrame(frame_id))?;
        if entry.frame.state != FrameState::Ready {
            return Err(DisplayBridgeError::FrameNotReady {
                frame: frame_id,
                state: entry.frame.state.clone(),
            });
        }
        entry.frame.state.transition(FrameState::Presented)?;
        Ok(entry.receipt())
    }

    /// Finish a presented frame and drop its texture pin.
    pub fn end_frame(
        &mut self,
        frame_id: u64,
    ) -> Result<DisplayHandoffReceipt, DisplayBridgeError> {
        self.verify_frame_generation(frame_id)?;
        let state = self
            .frames
            .get(&frame_id)
            .ok_or(DisplayBridgeError::UnknownFrame(frame_id))?
            .frame
            .state
            .clone();
        if state != FrameState::Presented {
            return Err(DisplayBridgeError::FrameNotReady {
                frame: frame_id,
                state,
            });
        }
        {
            let entry = self
                .frames
                .get_mut(&frame_id)
                .ok_or(DisplayBridgeError::UnknownFrame(frame_id))?;
            entry.frame.state.transition(FrameState::Released)?;
        }
        self.release_texture_pin(frame_id);
        let receipt = self
            .frames
            .get(&frame_id)
            .ok_or(DisplayBridgeError::UnknownFrame(frame_id))?
            .receipt();
        self.prune_terminal_frames();
        Ok(receipt)
    }

    /// Cancel a frame before it is presented, dropping its texture pin.
    pub fn cancel_frame(&mut self, frame_id: u64) -> Result<(), DisplayBridgeError> {
        self.verify_frame_generation(frame_id)?;
        let state = self
            .frames
            .get(&frame_id)
            .ok_or(DisplayBridgeError::UnknownFrame(frame_id))?
            .frame
            .state
            .clone();
        match state {
            FrameState::AwaitingFence | FrameState::Ready => {
                {
                    let entry = self
                        .frames
                        .get_mut(&frame_id)
                        .ok_or(DisplayBridgeError::UnknownFrame(frame_id))?;
                    entry
                        .frame
                        .state
                        .transition(FrameState::Cancelled)?;
                    entry.readback_bytes = 0;
                }
                self.release_texture_pin(frame_id);
                self.prune_terminal_frames();
                Ok(())
            }
            other => Err(DisplayBridgeError::InvalidFrameTransition {
                from: other,
                to: FrameState::Cancelled,
            }),
        }
    }

    /// Device loss: fail every in-flight frame and bump the generation.
    ///
    /// Registered textures stay recorded as diagnostics but their handles are
    /// stale, so neither `release_texture` nor `begin_frame` can touch memory
    /// from the old context. New work must register textures from the rebuilt
    /// device.
    pub fn on_device_lost(&mut self) -> DeviceGeneration {
        self.generation.0 += 1;
        let active: Vec<u64> = self
            .frames
            .iter()
            .filter(|(_, entry)| entry.frame.state.is_active())
            .map(|(id, _)| *id)
            .collect();
        for id in &active {
            if let Some(entry) = self.frames.get_mut(id) {
                entry.frame.state = FrameState::Failed("device lost".into());
                entry.fence = SubmissionState::Failed("device lost".into());
                entry.readback_bytes = 0;
            }
            self.release_texture_pin(*id);
        }
        self.prune_terminal_frames();
        self.generation
    }

    fn verify_texture(
        &self,
        handle: &DisplayTextureHandle,
    ) -> Result<&TextureEntry, DisplayBridgeError> {
        if handle.bridge != self.id {
            return Err(DisplayBridgeError::ForeignBridge {
                expected: self.id,
                actual: handle.bridge,
            });
        }
        let entry = self
            .textures
            .get(&handle.id)
            .ok_or(DisplayBridgeError::UnknownTexture(handle.id))?;
        if entry.handle.generation != self.generation || handle.generation != self.generation {
            return Err(DisplayBridgeError::StaleGeneration {
                expected: self.generation,
                actual: handle.generation,
            });
        }
        if entry.handle != *handle {
            return Err(DisplayBridgeError::TextureHandleMismatch(handle.id));
        }
        Ok(entry)
    }

    fn verify_token(&self, token: SubmissionToken) -> Result<(), DisplayBridgeError> {
        if token.owner != self.compute_owner {
            return Err(DisplayBridgeError::ForeignDevice {
                expected: self.compute_owner,
                actual: token.owner,
            });
        }
        if !token.is_current(self.compute_owner, self.generation) {
            return Err(DisplayBridgeError::StaleSubmission(format!(
                "submission {} belongs to an older device generation",
                token.id
            )));
        }
        Ok(())
    }

    fn verify_frame_generation(&self, frame_id: u64) -> Result<(), DisplayBridgeError> {
        let entry = self
            .frames
            .get(&frame_id)
            .ok_or(DisplayBridgeError::UnknownFrame(frame_id))?;
        if entry.frame.texture.generation != self.generation {
            return Err(DisplayBridgeError::StaleGeneration {
                expected: self.generation,
                actual: entry.frame.texture.generation,
            });
        }
        Ok(())
    }

    fn release_texture_pin(&mut self, frame_id: u64) {
        let Some(entry) = self.frames.get(&frame_id) else {
            return;
        };
        let texture = entry.frame.texture.id;
        if let Some(texture_entry) = self.textures.get_mut(&texture) {
            if texture_entry.in_use_by == Some(frame_id) {
                texture_entry.in_use_by = None;
            }
        }
    }

    /// Drop the oldest terminal frame records once more than
    /// [`MAX_TERMINAL_FRAME_RECORDS`] have accumulated.
    ///
    /// Only frames whose texture pin is already gone are eligible, so pruning
    /// can never release a texture the compositor still uses. Recent terminal
    /// records stay available for diagnostics.
    fn prune_terminal_frames(&mut self) {
        let mut terminal: Vec<u64> = self
            .frames
            .iter()
            .filter(|(id, entry)| {
                entry.frame.state.is_terminal()
                    && self.textures.get(&entry.frame.texture.id).is_none_or(
                        |texture| texture.in_use_by != Some(**id),
                    )
            })
            .map(|(id, _)| *id)
            .collect();
        if terminal.len() <= MAX_TERMINAL_FRAME_RECORDS {
            return;
        }
        terminal.sort_unstable();
        let excess = terminal.len() - MAX_TERMINAL_FRAME_RECORDS;
        for id in terminal.into_iter().take(excess) {
            self.frames.remove(&id);
        }
    }

    /// The compute texture behind a display handle, for a platform adapter.
    pub fn source_texture(&self, handle: &DisplayTextureHandle) -> Option<DeviceTextureHandle> {
        self.textures
            .get(&handle.id)
            .filter(|entry| entry.handle == *handle)
            .map(|entry| entry.source)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn owner(backend: Backend) -> DeviceResourceOwner {
        DeviceResourceOwner::new(backend, 0)
    }

    fn texture(id: u64, owner: DeviceResourceOwner, generation: DeviceGeneration) -> DeviceTextureHandle {
        DeviceTextureHandle {
            id,
            owner,
            width: 64,
            height: 32,
            format: TextureFormat::Rgba8Unorm,
            generation,
        }
    }

    fn token(id: u64, owner: DeviceResourceOwner, generation: DeviceGeneration) -> SubmissionToken {
        SubmissionToken::at_generation(id, owner, 0, generation)
    }

    /// Vulkan compute + wgpu display is a shared-handle path on every platform
    /// this build targets, so lifecycle tests do not depend on the host OS.
    fn direct_bridge() -> (DisplayBridge, DeviceTextureHandle) {
        let generation = DeviceGeneration::INITIAL;
        let compute = owner(Backend::Vulkan);
        let bridge = DisplayBridge::new(compute, DisplayApi::Wgpu, generation);
        let handle = bridge
            .plan_for(TextureFormat::Rgba8Unorm);
        assert_eq!(handle.path, InteropPath::SharedHandle);
        (bridge, texture(1, compute, generation))
    }

    fn registered(bridge: &mut DisplayBridge, source: DeviceTextureHandle) -> DisplayTextureHandle {
        bridge.register_texture(source).expect("register display texture")
    }

    #[test]
    fn display_plans_cover_native_shared_readback_and_unsupported() {
        let generation = DeviceGeneration::INITIAL;

        // CPU compute is an intentional, counted readback with no error marker.
        let cpu = plan_display(owner(Backend::Cpu), DisplayApi::Wgpu, TextureFormat::Rgba8Unorm);
        assert_eq!(cpu.path, InteropPath::Readback);
        assert_eq!(cpu.fallback, None);
        assert!(!cpu.is_zero_readback());

        // Vulkan -> wgpu shares a texture without a readback.
        let shared =
            plan_display(owner(Backend::Vulkan), DisplayApi::Wgpu, TextureFormat::Rgba8Unorm);
        assert_eq!(shared.path, InteropPath::SharedHandle);
        assert!(shared.is_zero_readback());
        assert!(shared.is_supported());

        // A wider format forces conversion even on a direct API pair.
        let wide =
            plan_display(owner(Backend::Vulkan), DisplayApi::Wgpu, TextureFormat::Rgba32Float);
        assert_eq!(wide.path, InteropPath::Readback);
        assert_eq!(wide.fallback, Some(DisplayFallbackReason::FormatNeedsConversion));
        assert!(!wide.is_zero_readback());

        // Accelerators without display interop still produce pixels.
        let npu = plan_display(
            DeviceResourceOwner::new(Backend::Npu, generation.0 as u32),
            DisplayApi::Wgpu,
            TextureFormat::Rgba8Unorm,
        );
        assert_eq!(npu.path, InteropPath::Readback);
        assert_eq!(
            npu.fallback,
            Some(DisplayFallbackReason::ComputeApiNotDisplayable)
        );

        // A display API that this build does not target is explicitly refused.
        for api in DisplayApi::ALL {
            let plan = plan_display(owner(Backend::Cpu), api, TextureFormat::Rgba8Unorm);
            if api.is_supported_here() {
                assert!(plan.is_supported(), "{api} should be supported");
            } else {
                assert_eq!(plan.path, InteropPath::Unsupported);
                assert_eq!(plan.fallback, Some(DisplayFallbackReason::PlatformUnsupported));
            }
        }
    }

    #[test]
    fn registering_rejects_foreign_owner_stale_generation_and_duplicates() {
        let generation = DeviceGeneration::INITIAL;
        let compute = owner(Backend::Vulkan);
        let mut bridge = DisplayBridge::new(compute, DisplayApi::Wgpu, generation);

        let foreign = texture(1, owner(Backend::Cuda), generation);
        assert_eq!(
            bridge.register_texture(foreign),
            Err(DisplayBridgeError::ForeignDevice {
                expected: compute,
                actual: owner(Backend::Cuda),
            })
        );

        let stale = texture(2, compute, DeviceGeneration(0));
        assert_eq!(
            bridge.register_texture(stale),
            Err(DisplayBridgeError::StaleGeneration {
                expected: generation,
                actual: DeviceGeneration(0),
            })
        );

        let handle = registered(&mut bridge, texture(3, compute, generation));
        assert_eq!(handle.bridge, bridge.id());
        assert_eq!(handle.owner, compute);
        assert_eq!(handle.byte_len(), Some(64 * 32 * 4));
        assert_eq!(
            bridge.register_texture(texture(3, compute, generation)),
            Err(DisplayBridgeError::DuplicateTexture(3))
        );
        assert_eq!(bridge.texture_count(), 1);
        assert_eq!(bridge.source_texture(&handle), Some(texture(3, compute, generation)));
    }

    #[test]
    fn foreign_bridge_handles_are_rejected_everywhere() {
        let (mut first, source) = direct_bridge();
        let handle = registered(&mut first, source);
        let mut second = DisplayBridge::new(
            owner(Backend::Vulkan),
            DisplayApi::Wgpu,
            DeviceGeneration::INITIAL,
        );

        let expected = DisplayBridgeError::ForeignBridge {
            expected: second.id(),
            actual: first.id(),
        };
        assert_eq!(second.release_texture(&handle), Err(expected.clone()));
        assert_eq!(
            second.begin_frame(
                &handle,
                token(1, owner(Backend::Vulkan), DeviceGeneration::INITIAL),
                &SubmissionState::Completed,
            ),
            Err(expected)
        );
        assert_eq!(second.texture_count(), 0);
    }

    #[test]
    fn fence_lifecycle_pins_the_texture_until_end_frame() {
        let (mut bridge, source) = direct_bridge();
        let handle = registered(&mut bridge, source);
        let generation = DeviceGeneration::INITIAL;
        let compute = owner(Backend::Vulkan);

        let frame = bridge
            .begin_frame(
                &handle,
                token(7, compute, generation),
                &SubmissionState::Pending,
            )
            .expect("begin frame");
        assert_eq!(frame.state, FrameState::AwaitingFence);
        assert!(frame.is_zero_readback());
        assert_eq!(bridge.active_frame_count(), 1);

        // Not ready yet: no presentation, no release.
        assert_eq!(
            bridge.present(frame.id),
            Err(DisplayBridgeError::FrameNotReady {
                frame: frame.id,
                state: FrameState::AwaitingFence,
            })
        );
        assert_eq!(
            bridge.release_texture(&handle),
            Err(DisplayBridgeError::TextureInUse {
                texture: handle.id,
                frame: frame.id,
            })
        );

        // A late poll cannot regress a presented frame; the fence completes it.
        assert_eq!(
            bridge.update_fence(frame.id, &SubmissionState::Completed),
            Ok(FrameState::Ready)
        );
        let receipt = bridge.present(frame.id).expect("present ready frame");
        assert_eq!(receipt.frame, frame.id);
        assert_eq!(receipt.plan.path, InteropPath::SharedHandle);
        assert_eq!(receipt.readback_bytes, 0);
        assert!(receipt.is_zero_readback());
        assert_eq!(receipt.readback_ratio(), 0.0);
        assert_eq!(receipt.frame_bytes, 64 * 32 * 4);
        assert_eq!(bridge.frame(frame.id).unwrap().state, FrameState::Presented);

        // Presented frames cannot be re-presented, but they can be ended.
        assert_eq!(
            bridge.present(frame.id),
            Err(DisplayBridgeError::FrameNotReady {
                frame: frame.id,
                state: FrameState::Presented,
            })
        );
        let ended = bridge.end_frame(frame.id).expect("end frame");
        assert_eq!(ended.readback_bytes, 0);
        assert_eq!(bridge.active_frame_count(), 0);
        assert_eq!(bridge.frame(frame.id).unwrap().state, FrameState::Released);
        // A late completed poll agrees with the lifecycle instead of failing.
        assert_eq!(
            bridge.update_fence(frame.id, &SubmissionState::Completed),
            Ok(FrameState::Released)
        );

        // Only after the compositor is done may the texture be recycled.
        bridge.release_texture(&handle).expect("release texture");
        assert_eq!(bridge.texture_count(), 0);
    }

    #[test]
    fn a_ready_frame_cannot_regress_when_a_stale_fence_arrives_late() {
        let (mut bridge, source) = direct_bridge();
        let handle = registered(&mut bridge, source);
        let generation = DeviceGeneration::INITIAL;
        let compute = owner(Backend::Vulkan);
        let frame = bridge
            .begin_frame(
                &handle,
                token(11, compute, generation),
                &SubmissionState::Completed,
            )
            .expect("frame ready at handoff");
        assert_eq!(frame.state, FrameState::Ready);

        assert_eq!(
            bridge.update_fence(frame.id, &SubmissionState::Running),
            Err(DisplayBridgeError::InvalidFrameTransition {
                from: FrameState::Ready,
                to: FrameState::AwaitingFence,
            })
        );
        assert_eq!(bridge.frame(frame.id).unwrap().state, FrameState::Ready);
    }

    #[test]
    fn cancelled_and_failed_frames_drop_the_pin_and_cannot_present() {
        let (mut bridge, source) = direct_bridge();
        let handle = registered(&mut bridge, source);
        let generation = DeviceGeneration::INITIAL;
        let compute = owner(Backend::Vulkan);

        let cancelled = bridge
            .begin_frame(
                &handle,
                token(21, compute, generation),
                &SubmissionState::Pending,
            )
            .unwrap();
        assert_eq!(
            bridge.update_fence(cancelled.id, &SubmissionState::Cancelled),
            Ok(FrameState::Cancelled)
        );
        assert_eq!(bridge.active_frame_count(), 0);
        assert!(matches!(
            bridge.present(cancelled.id),
            Err(DisplayBridgeError::FrameNotReady { .. })
        ));
        bridge.release_texture(&handle).expect("texture is free again");

        // Failed frames are terminal and also release the texture.
        let handle = registered(&mut bridge, source);
        let failed = bridge
            .begin_frame(
                &handle,
                token(22, compute, generation),
                &SubmissionState::Running,
            )
            .unwrap();
        assert_eq!(
            bridge.update_fence(failed.id, &SubmissionState::Failed("kernel".into())),
            Ok(FrameState::Failed("kernel".into()))
        );
        assert_eq!(bridge.active_frame_count(), 0);
        assert_eq!(
            bridge.update_fence(failed.id, &SubmissionState::Completed),
            Err(DisplayBridgeError::InvalidFrameTransition {
                from: FrameState::Failed("kernel".into()),
                to: FrameState::Ready,
            })
        );
        bridge.release_texture(&handle).expect("release after failure");
    }

    #[test]
    fn a_late_failure_cannot_revoke_a_presented_frame() {
        let (mut bridge, source) = direct_bridge();
        let handle = registered(&mut bridge, source);
        let generation = DeviceGeneration::INITIAL;
        let compute = owner(Backend::Vulkan);
        let frame = bridge
            .begin_frame(
                &handle,
                token(23, compute, generation),
                &SubmissionState::Pending,
            )
            .unwrap();
        bridge
            .update_fence(frame.id, &SubmissionState::Completed)
            .unwrap();
        bridge.present(frame.id).unwrap();

        // The compute fence reports failure only after the compositor already
        // owns the frame: the presentation stands and the texture stays pinned.
        assert_eq!(
            bridge.update_fence(frame.id, &SubmissionState::Failed("late".into())),
            Ok(FrameState::Presented)
        );
        assert_eq!(
            bridge.frame(frame.id).unwrap().state,
            FrameState::Presented
        );
        assert_eq!(
            bridge.release_texture(&handle),
            Err(DisplayBridgeError::TextureInUse {
                texture: handle.id,
                frame: frame.id,
            })
        );

        // `end_frame` remains the only path that releases the pin.
        bridge.end_frame(frame.id).unwrap();
        bridge.release_texture(&handle).unwrap();
    }

    #[test]
    fn released_frame_records_are_pruned_once_the_history_is_full() {
        let (mut bridge, source) = direct_bridge();
        let handle = registered(&mut bridge, source);
        let generation = DeviceGeneration::INITIAL;
        let compute = owner(Backend::Vulkan);

        let mut ids = Vec::new();
        for index in 0..(MAX_TERMINAL_FRAME_RECORDS + 2) {
            let frame = bridge
                .begin_frame(
                    &handle,
                    token(100 + index as u64, compute, generation),
                    &SubmissionState::Completed,
                )
                .unwrap();
            bridge.present(frame.id).unwrap();
            bridge.end_frame(frame.id).unwrap();
            ids.push(frame.id);
        }

        assert_eq!(
            bridge.frames.len(),
            MAX_TERMINAL_FRAME_RECORDS,
            "terminal frame history must stay bounded"
        );
        assert!(
            ids.iter().take(2).all(|id| bridge.frame(*id).is_none()),
            "the oldest released records are dropped first"
        );
        assert_eq!(
            bridge
                .frame(*ids.last().unwrap())
                .map(|frame| frame.state.clone()),
            Some(FrameState::Released),
            "recent released records stay available for diagnostics"
        );
        bridge.release_texture(&handle).unwrap();
    }

    #[test]
    fn terminated_submissions_are_refused_at_begin_frame() {
        let (mut bridge, source) = direct_bridge();
        let handle = registered(&mut bridge, source);
        let generation = DeviceGeneration::INITIAL;
        let compute = owner(Backend::Vulkan);

        assert!(matches!(
            bridge.begin_frame(
                &handle,
                token(31, compute, generation),
                &SubmissionState::Cancelled,
            ),
            Err(DisplayBridgeError::FrameRejected(_))
        ));
        assert!(matches!(
            bridge.begin_frame(
                &handle,
                token(32, compute, generation),
                &SubmissionState::Failed("device lost".into()),
            ),
            Err(DisplayBridgeError::FrameRejected(_))
        ));
        assert_eq!(bridge.active_frame_count(), 0);
        bridge.release_texture(&handle).unwrap();
    }

    #[test]
    fn one_active_frame_per_texture_and_stale_tokens_are_rejected() {
        let (mut bridge, source) = direct_bridge();
        let handle = registered(&mut bridge, source);
        let generation = DeviceGeneration::INITIAL;
        let compute = owner(Backend::Vulkan);

        let frame = bridge
            .begin_frame(
                &handle,
                token(41, compute, generation),
                &SubmissionState::Pending,
            )
            .unwrap();
        assert_eq!(
            bridge.begin_frame(
                &handle,
                token(42, compute, generation),
                &SubmissionState::Pending,
            ),
            Err(DisplayBridgeError::TextureInUse {
                texture: handle.id,
                frame: frame.id,
            })
        );

        // A token from another device, or an older generation, is rejected.
        assert_eq!(
            bridge.begin_frame(
                &handle,
                token(43, owner(Backend::Cuda), generation),
                &SubmissionState::Pending,
            ),
            Err(DisplayBridgeError::ForeignDevice {
                expected: compute,
                actual: owner(Backend::Cuda),
            })
        );
        let expired = SubmissionToken {
            generation: DeviceGeneration(0),
            resource_generation: DeviceGeneration(0),
            ..token(44, compute, generation)
        };
        assert!(matches!(
            bridge.begin_frame(&handle, expired, &SubmissionState::Pending),
            Err(DisplayBridgeError::StaleSubmission(_))
        ));

        bridge.cancel_frame(frame.id).unwrap();
        bridge.release_texture(&handle).unwrap();
    }

    #[test]
    fn readback_paths_report_the_frame_copy_in_the_receipt() {
        let generation = DeviceGeneration::INITIAL;
        let compute = owner(Backend::Cpu);
        let mut bridge = DisplayBridge::new(compute, DisplayApi::Wgpu, generation);
        let source = texture(5, compute, generation);
        let handle = registered(&mut bridge, source);

        let frame = bridge
            .begin_frame(
                &handle,
                token(51, compute, generation),
                &SubmissionState::Completed,
            )
            .unwrap();
        assert_eq!(frame.plan.path, InteropPath::Readback);
        let receipt = bridge.present(frame.id).unwrap();
        assert!(!receipt.is_zero_readback());
        assert_eq!(receipt.readback_bytes, receipt.frame_bytes);
        assert_eq!(receipt.readback_bytes, 64 * 32 * 4);
        assert_eq!(receipt.readback_ratio(), 1.0);
        bridge.end_frame(frame.id).unwrap();
        bridge.release_texture(&handle).unwrap();
    }

    #[test]
    fn device_loss_fails_frames_and_rejects_stale_handles() {
        let (mut bridge, source) = direct_bridge();
        let handle = registered(&mut bridge, source);
        let generation = DeviceGeneration::INITIAL;
        let compute = owner(Backend::Vulkan);
        let frame = bridge
            .begin_frame(
                &handle,
                token(61, compute, generation),
                &SubmissionState::Pending,
            )
            .unwrap();

        let next = bridge.on_device_lost();
        assert_eq!(next, DeviceGeneration(generation.0 + 1));
        assert_eq!(
            bridge.frame(frame.id).unwrap().state,
            FrameState::Failed("device lost".into())
        );
        assert_eq!(bridge.active_frame_count(), 0);

        // The old texture handle and its token cannot address the new context.
        assert_eq!(
            bridge.release_texture(&handle),
            Err(DisplayBridgeError::StaleGeneration {
                expected: next,
                actual: generation,
            })
        );
        assert!(matches!(
            bridge.begin_frame(
                &handle,
                token(62, compute, next),
                &SubmissionState::Completed,
            ),
            Err(DisplayBridgeError::StaleGeneration { .. })
        ));

        // Work from the rebuilt context registers normally, even when the
        // rebuilt device reuses the old texture id.
        let rebuilt = texture(1, compute, next);
        let handle = registered(&mut bridge, rebuilt);
        let frame = bridge
            .begin_frame(
                &handle,
                token(63, compute, next),
                &SubmissionState::Completed,
            )
            .unwrap();
        bridge.present(frame.id).unwrap();
        bridge.end_frame(frame.id).unwrap();
        bridge.release_texture(&handle).unwrap();
    }

    #[test]
    fn forged_handle_with_same_id_is_rejected() {
        let (mut bridge, source) = direct_bridge();
        let handle = registered(&mut bridge, source);
        let mut forged = handle;
        forged.width = 1;

        assert_eq!(
            bridge.release_texture(&forged),
            Err(DisplayBridgeError::TextureHandleMismatch(handle.id))
        );
        assert_eq!(
            bridge.begin_frame(
                &forged,
                token(71, owner(Backend::Vulkan), DeviceGeneration::INITIAL),
                &SubmissionState::Completed,
            ),
            Err(DisplayBridgeError::TextureHandleMismatch(handle.id))
        );
    }

    #[test]
    fn frame_state_machine_rejects_terminal_regressions() {
        assert!(FrameState::AwaitingFence.can_transition_to(&FrameState::Ready));
        assert!(FrameState::Ready.can_transition_to(&FrameState::Presented));
        assert!(FrameState::Presented.can_transition_to(&FrameState::Released));
        assert!(
            !FrameState::Presented.can_transition_to(&FrameState::Failed("late".into())),
            "a presented frame must not be revoked by a late failure"
        );
        assert!(!FrameState::Released.can_transition_to(&FrameState::Presented));
        assert!(!FrameState::Cancelled.can_transition_to(&FrameState::Ready));
        assert!(!FrameState::Failed("x".into()).can_transition_to(&FrameState::Ready));
        assert!(!FrameState::Ready.can_transition_to(&FrameState::AwaitingFence));

        assert!(FrameState::AwaitingFence.is_active());
        assert!(FrameState::Presented.is_active());
        assert!(FrameState::Released.is_terminal());
        assert!(FrameState::Failed("x".into()).is_terminal());
    }
}
