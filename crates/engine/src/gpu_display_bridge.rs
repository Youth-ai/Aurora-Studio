//! GPU display bridge (B06): the lifecycle and accounting contract between a
//! compute result and the GPUI compositor.
//!
//! # What the pinned GPUI backend can actually do
//!
//! The pinned GPUI (`gpui-pre 0.3.11`) exposes **no way to import an external
//! compute texture** into its scene:
//!
//! * Windows draws with **D3D11 + a DXGI swap chain + DirectComposition**
//!   (`gpui-pre-windows`), not D3D12/Vulkan/wgpu. There is no
//!   `OpenSharedHandle`, keyed-mutex or fence-import API.
//! * macOS draws with Metal, but the only external content entry is
//!   `Window::paint_surface` with an NV12 full-range `CVPixelBuffer`
//!   (`gpui-pre-apple`), not an arbitrary `MTLTexture`.
//!
//! Consequently **no external-handle zero-copy path is available today**.
//! [`plan_display`] therefore marks every GPU compute pair with an
//! [`ExternalHandleStatus`] of `UnsupportedByGpuiBackend` or `Unverified` and
//! routes it through the counted staged readback path. A native/shared-handle
//! handoff must not be reported as implemented until a GPUI fork or upstream
//! API provides texture import plus fence synchronization.
//!
//! # The implemented fallback
//!
//! [`StagedReadbackPath`] is the minimal-copy display path available on the
//! pinned backend: exactly one device→host staged readback, a BGRA8 channel
//! swap into a reusable buffer, and a host-side frame that the caller wraps in
//! `RenderImage` (`image::RgbaImage::from_raw(width, height, pixels)`
//! followed by `RenderImage::new`). It records the real `cpu_readback_count`
//! and transferred byte count, and drops superseded or stale-generation frames
//! before they can overwrite a newer frame.
//!
//! [`DisplayBridge`] models the frame lifecycle around either path: it
//! registers compute textures, verifies handle ownership and device
//! generation, tracks a frame from fence to presentation, and refuses to
//! recycle a texture the compositor is still using.
//!
//! [`DisplayHandoffReceipt`] records the path actually taken, the frame size,
//! the number of host readbacks and the bytes that crossed the bus. A receipt
//! only reports zero readback (and zero readbacks) when a verified external
//! handle was used; today that never happens.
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
use std::sync::Arc;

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
///
/// This is the *display* API, so it names what the pinned GPUI renderer uses,
/// not every API that exists on the platform. Windows GPUI is D3D11, macOS GPUI
/// is Metal, and the wgpu renderer is Linux-only; there is no D3D12 or Vulkan
/// display backend in pinned GPUI.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DisplayApi {
    /// Direct3D 11 (Windows GPUI: DXGI swap chain + DirectComposition).
    D3d11,
    /// Apple Metal (macOS GPUI: CAMetalLayer).
    Metal,
    /// GPUI's portable wgpu renderer, used only by the Linux backend.
    Wgpu,
}

impl DisplayApi {
    /// Every display API the bridge models.
    pub const ALL: [Self; 3] = [Self::D3d11, Self::Metal, Self::Wgpu];

    /// Stable lowercase identifier for receipts and diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::D3d11 => "d3d11",
            Self::Metal => "metal",
            Self::Wgpu => "wgpu",
        }
    }

    /// Whether this is the display backend the pinned GPUI uses on the
    /// platform this build targets.
    ///
    /// This is a build-level answer, not a hardware probe: a Windows machine
    /// without a D3D11 device still reports `D3d11` here, and the caller must
    /// still check its own device probe before registering a texture.
    pub const fn is_supported_here(self) -> bool {
        match self {
            Self::D3d11 => cfg!(windows),
            Self::Metal => cfg!(target_os = "macos"),
            Self::Wgpu => cfg!(target_os = "linux"),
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
///
/// There is intentionally no `Native`/`SharedHandle` variant yet: pinned GPUI
/// has no import API for an external compute texture, so claiming one would be
/// a false zero-copy report. [`ExternalHandleStatus`] records whether such a
/// path exists *in principle* and whether it has been verified.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InteropPath {
    /// A compute texture is imported by the display backend without any host
    /// copy. Not produced by [`plan_display`] on pinned GPUI; it may only be
    /// reported once [`ExternalHandleStatus::Verified`] has real hardware
    /// evidence.
    ExternalHandle,
    /// Exactly one device→host staged readback followed by a BGRA8 channel swap
    /// into a reusable host buffer, which becomes the `RenderImage` pixels. The
    /// minimal-copy path that is actually implemented.
    StagedReadback,
    /// A counted host readback that additionally needs a format conversion
    /// (for example a wide 16-bit or float working format).
    Readback,
    /// No path exists on this platform/build. Nothing is presented.
    Unsupported,
}

impl InteropPath {
    /// Whether a handoff on this path copies nothing back to the CPU.
    ///
    /// Only an actually imported external handle is zero-readback; no plan
    /// returns that today.
    pub const fn is_zero_readback(self) -> bool {
        matches!(self, Self::ExternalHandle)
    }

    /// Whether pixels can reach the display without a host copy.
    pub const fn is_direct(self) -> bool {
        self.is_zero_readback()
    }

    /// Whether the path can produce a presentable frame at all.
    pub const fn is_presentable(self) -> bool {
        matches!(self, Self::ExternalHandle | Self::StagedReadback | Self::Readback)
    }

    /// How many host readbacks one handoff on this path performs.
    pub const fn readback_copy_count(self) -> u64 {
        match self {
            Self::StagedReadback | Self::Readback => 1,
            Self::ExternalHandle | Self::Unsupported => 0,
        }
    }

    /// Stable lowercase identifier for receipts.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExternalHandle => "external_handle",
            Self::StagedReadback => "staged_readback",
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

/// Whether a zero-copy external-handle handoff is available for a pair.
///
/// This is the honest replacement for the old `Native`/`SharedHandle` claims.
/// It never returns [`Self::Verified`] today: the pinned GPUI backend has no
/// texture-import API on any desktop platform.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExternalHandleStatus {
    /// A hardware-verified zero-copy import exists for this pair. Never
    /// returned on pinned GPUI; reserved for a future GPUI fork/upstream API.
    Verified,
    /// The only conceivable route is a same-device texture handoff (for example
    /// Metal compute → Metal compositor), but pinned GPUI's only surface entry
    /// is an NV12 `CVPixelBuffer`, the engine does not produce one, and no
    /// hardware evidence exists. UNVERIFIED: not zero-copy.
    Unverified,
    /// A shared-handle import would be required, but the pinned GPUI display
    /// backend does not expose one (Windows D3D11/DirectComposition; macOS only
    /// accepts NV12 `CVPixelBuffer`, not arbitrary `MTLTexture`).
    UnsupportedByGpuiBackend,
    /// The compute API has no display interop at all (CPU/HIP/SYCL/OpenCL/NPU).
    NotApplicable,
}

impl ExternalHandleStatus {
    /// Stable lowercase identifier for diagnostics and receipts.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Verified => "verified",
            Self::Unverified => "unverified",
            Self::UnsupportedByGpuiBackend => "unsupported_by_gpui_backend",
            Self::NotApplicable => "not_applicable",
        }
    }

    /// Whether a zero-copy handoff may be claimed on this status.
    pub const fn is_verified_zero_copy(self) -> bool {
        matches!(self, Self::Verified)
    }
}

impl fmt::Display for ExternalHandleStatus {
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
    /// The ideal path is an external shared handle, but the pinned GPUI display
    /// backend exposes no import API.
    ExternalHandleUnsupportedByGpui,
    /// A same-device external handoff might be possible but has never been
    /// verified on hardware, so it is not claimed as zero-copy.
    ExternalHandleUnverified,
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
            Self::ExternalHandleUnsupportedByGpui => "external_handle_unsupported_by_gpui",
            Self::ExternalHandleUnverified => "external_handle_unverified",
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
    /// The path that will actually be used. Never [`InteropPath::ExternalHandle`]
    /// on pinned GPUI; GPU compute uses [`InteropPath::StagedReadback`].
    pub path: InteropPath,
    /// Honest status of the zero-copy external-handle alternative.
    pub external_handle: ExternalHandleStatus,
    /// `Some` when direct display was not possible, including when the chosen
    /// path is a counted readback. CPU compute is the one intentional readback
    /// path and leaves this `None` for an 8-bit frame.
    pub fallback: Option<DisplayFallbackReason>,
}

impl DisplayPlan {
    /// Whether some presentation path exists.
    pub const fn is_supported(self) -> bool {
        self.path.is_presentable()
    }

    /// Whether this plan presents without a CPU copy.
    ///
    /// Requires both the external-handle path *and* a verified status; a plan
    /// that merely claims [`InteropPath::ExternalHandle`] while unverified is
    /// not zero-readback.
    pub fn is_zero_readback(self) -> bool {
        self.path == InteropPath::ExternalHandle
            && self.external_handle.is_verified_zero_copy()
            && self.fallback.is_none()
    }

    /// Whether this plan copies the frame through host memory.
    pub const fn readback_required(self) -> bool {
        matches!(
            self.path,
            InteropPath::StagedReadback | InteropPath::Readback
        )
    }

    /// Number of host readbacks this plan performs per handoff.
    pub const fn readback_copy_count(self) -> u64 {
        self.path.readback_copy_count()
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
        if self.external_handle != ExternalHandleStatus::NotApplicable {
            write!(f, " (external handle: {})", self.external_handle)?;
        }
        Ok(())
    }
}

/// Whether a texture format can feed the staged readback path.
///
/// GPUI's image atlas is **BGRA8**, while the compute pipeline produces
/// `Rgba8Unorm`. The staged path therefore performs exactly one R/B channel
/// swap on the host; this predicate means "8-bit source that needs only that
/// swap", not "directly displayable by the compositor". A wider working format
/// is counted as a [`InteropPath::Readback`] with a format conversion instead
/// of pretending the compositor accepted it.
pub const fn format_supports_staged_readback(format: TextureFormat) -> bool {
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

/// Classify whether a zero-copy external-handle handoff is available.
///
/// Pure and platform-agnostic: it describes the API pair, while
/// [`plan_display`] additionally checks that both APIs exist on this build.
pub const fn external_handle_status(
    backend: Backend,
    display_api: DisplayApi,
) -> ExternalHandleStatus {
    match backend {
        // Host memory is already accessible; there is no device handle to import.
        Backend::Cpu | Backend::Hip | Backend::Sycl | Backend::OpenCl | Backend::Npu => {
            ExternalHandleStatus::NotApplicable
        }
        // CUDA has no import route into GPUI's D3D11/DirectComposition Windows
        // backend, and no route into the macOS Metal surface either.
        Backend::Cuda => ExternalHandleStatus::UnsupportedByGpuiBackend,
        // Metal is the macOS display API, so a same-device handoff is
        // conceivable in principle, but GPUI only accepts an NV12
        // CVPixelBuffer and this path has never been verified on hardware.
        Backend::Metal => match display_api {
            DisplayApi::Metal => ExternalHandleStatus::Unverified,
            DisplayApi::D3d11 | DisplayApi::Wgpu => ExternalHandleStatus::UnsupportedByGpuiBackend,
        },
        // GPUI exposes no Vulkan display backend, and its Linux wgpu renderer
        // does not publish a texture-import API.
        Backend::Vulkan => ExternalHandleStatus::UnsupportedByGpuiBackend,
        // Windows GPUI is D3D11, not D3D12, and exposes no shared-handle import.
        Backend::Dx12 => ExternalHandleStatus::UnsupportedByGpuiBackend,
    }
}

/// Classify how a compute result can reach a GPUI display texture.
///
/// This function is pure and platform-aware only through `cfg!`; it never
/// probes hardware. The result is deliberately conservative: on pinned GPUI no
/// external handle can be imported, so GPU compute is always routed through the
/// counted [`InteropPath::StagedReadback`] fallback and the plan records why the
/// zero-copy alternative is unavailable.
pub fn plan_display(
    compute_owner: DeviceResourceOwner,
    display_api: DisplayApi,
    format: TextureFormat,
) -> DisplayPlan {
    if !display_api.is_supported_here() || !compute_backend_supported_here(compute_owner.backend) {
        return DisplayPlan {
            compute_owner,
            display_api,
            path: InteropPath::Unsupported,
            external_handle: ExternalHandleStatus::NotApplicable,
            fallback: Some(DisplayFallbackReason::PlatformUnsupported),
        };
    }

    let external_handle = external_handle_status(compute_owner.backend, display_api);
    let (path, fallback) = match compute_owner.backend {
        // CPU pixels are already host-resident; posting them costs an R/B swap
        // and one atlas upload, which is the baseline display path.
        Backend::Cpu => (InteropPath::Readback, None),
        // Accelerators without a display interop still produce pixels; the only
        // honest path is a counted readback.
        Backend::Hip | Backend::Sycl | Backend::OpenCl | Backend::Npu => (
            InteropPath::Readback,
            Some(DisplayFallbackReason::ComputeApiNotDisplayable),
        ),
        // GPU compute: the ideal zero-copy route is an external handle, which
        // pinned GPUI cannot import. Use the staged readback and say why.
        Backend::Cuda | Backend::Metal | Backend::Vulkan | Backend::Dx12 => {
            if format_supports_staged_readback(format) {
                let reason = match external_handle {
                    ExternalHandleStatus::Unverified => {
                        DisplayFallbackReason::ExternalHandleUnverified
                    }
                    _ => DisplayFallbackReason::ExternalHandleUnsupportedByGpui,
                };
                (InteropPath::StagedReadback, Some(reason))
            } else {
                (
                    InteropPath::Readback,
                    Some(DisplayFallbackReason::FormatNeedsConversion),
                )
            }
        }
    };

    DisplayPlan {
        compute_owner,
        display_api,
        path,
        external_handle,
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
/// `readback_bytes` and `readback_count` are the honest counters: zero only for
/// a verified external handle, exactly one frame copy for the staged readback
/// and readback paths. A receipt is only produced after the compute fence
/// completed and the frame was passed to the compositor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisplayHandoffReceipt {
    pub bridge: DisplayBridgeId,
    pub frame: u64,
    pub texture: DisplayTextureHandle,
    pub submission: SubmissionToken,
    pub plan: DisplayPlan,
    pub frame_bytes: u64,
    pub readback_bytes: u64,
    /// Number of counted host readbacks/copies this handoff performed. Always 1
    /// for [`InteropPath::StagedReadback`] and [`InteropPath::Readback`], 0 for a
    /// verified external handle.
    pub readback_count: u64,
}

impl DisplayHandoffReceipt {
    /// Whether the handoff copied nothing through host memory.
    pub fn is_zero_readback(&self) -> bool {
        self.plan.is_zero_readback() && self.readback_bytes == 0 && self.readback_count == 0
    }

    /// Whether a display path existed at all.
    pub fn is_supported(&self) -> bool {
        self.plan.is_supported()
    }

    /// Fallback marker, if direct display was not possible.
    pub fn fallback(&self) -> Option<DisplayFallbackReason> {
        self.plan.fallback
    }

    /// Honest status of the zero-copy external-handle alternative.
    pub fn external_handle(&self) -> ExternalHandleStatus {
        self.plan.external_handle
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

// ─────────────────────── staged readback display path ───────────────────────

/// Byte order of a readback buffer as produced by the compute backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PixelByteOrder {
    /// Straight RGBA with 8 bits per channel: the compute pipeline's format.
    Rgba,
    /// Straight BGRA with 8 bits per channel: already the GPUI atlas order.
    Bgra,
}

impl PixelByteOrder {
    /// Stable lowercase identifier for diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rgba => "rgba",
            Self::Bgra => "bgra",
        }
    }
}

/// A host-resident **BGRA8** frame ready to become a GPUI `RenderImage`.
///
/// The engine cannot depend on GPUI, so this type carries the pixels and
/// dimensions; the app wraps them with
/// `image::RgbaImage::from_raw(width, height, pixels)` and
/// `RenderImage::new(vec![image::Frame::new(..)])`.
///
/// After an accepted [`StagedReadbackPath::publish`], the path drops its own
/// reference, so [`Self::into_pixels`] usually moves the `Vec` into the
/// `RenderImage` with **no second host copy**. A frame that is shared with a
/// published copy falls back to one clone, which is reported honestly by the
/// caller's own accounting.
#[derive(Clone, Debug)]
pub struct Bgra8Frame {
    generation: DeviceGeneration,
    sequence: u64,
    width: u32,
    height: u32,
    pixels: Arc<Vec<u8>>,
    buffer_reused: bool,
}

impl Bgra8Frame {
    /// Device generation this frame belongs to.
    pub fn generation(&self) -> DeviceGeneration {
        self.generation
    }

    /// Monotonic frame sequence used for stale-frame dropping.
    pub fn sequence(&self) -> u64 {
        self.sequence
    }

    /// Frame width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Frame height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Bytes per frame (`width * height * 4`), or `None` on overflow.
    pub fn byte_len(&self) -> Option<usize> {
        (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|texels| texels.checked_mul(4))
    }

    /// BGRA8 pixels.
    pub fn pixels(&self) -> &[u8] {
        self.pixels.as_slice()
    }

    /// Shared handle to the BGRA8 pixels, for callers that cannot move them.
    pub fn pixels_arc(&self) -> Arc<Vec<u8>> {
        Arc::clone(&self.pixels)
    }

    /// Move the BGRA8 pixels out without copying when this frame is the sole
    /// owner; otherwise clone once.
    pub fn into_pixels(self) -> Vec<u8> {
        match Arc::try_unwrap(self.pixels) {
            Ok(pixels) => pixels,
            Err(shared) => shared.as_ref().clone(),
        }
    }

    /// Whether the staging allocation was recycled from a previously dropped
    /// frame instead of freshly allocated.
    pub fn buffer_reused(&self) -> bool {
        self.buffer_reused
    }
}

/// Why a staged frame could not be published.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StagedReadbackError {
    /// The frame belongs to an older device/render generation.
    StaleGeneration {
        expected: DeviceGeneration,
        actual: DeviceGeneration,
    },
    /// A newer frame was already published, so this one must not overwrite it.
    Superseded { published: u64, arrived: u64 },
    /// Only 8-bit RGBA can use the single-swap staged path.
    UnsupportedFormat(TextureFormat),
    /// The readback slice length does not match the declared dimensions.
    BufferSizeMismatch { expected: usize, actual: usize },
    /// `width * height * 4` overflowed `usize`.
    DimensionOverflow { width: u32, height: u32 },
}

impl fmt::Display for StagedReadbackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StaleGeneration { expected, actual } => write!(
                f,
                "staged frame generation {actual:?} is stale (current {expected:?})"
            ),
            Self::Superseded { published, arrived } => {
                write!(f, "staged frame {arrived} is older than published frame {published}")
            }
            Self::UnsupportedFormat(format) => {
                write!(f, "staged readback does not accept {format}")
            }
            Self::BufferSizeMismatch { expected, actual } => write!(
                f,
                "staged readback length {actual} does not match {expected}"
            ),
            Self::DimensionOverflow { width, height } => {
                write!(f, "staged readback dimensions {width}x{height} overflow")
            }
        }
    }
}

impl std::error::Error for StagedReadbackError {}

/// The implemented minimal-copy display path on pinned GPUI.
///
/// Each [`Self::stage`] performs exactly one device→host readback into a BGRA8
/// buffer (an R/B swap for RGBA source, a straight copy for BGRA source) and
/// records the real `cpu_readback_count` and transferred bytes. [`Self::publish`]
/// then drops stale-generation or superseded frames before they can overwrite a
/// newer frame. A rejected frame keeps its allocation in the pool, so the next
/// stage can reuse the buffer instead of allocating again; an accepted frame
/// hands the allocation to the caller for the `RenderImage`, and
/// [`Self::recycle`] returns it to the pool once the display is done with it.
#[derive(Debug)]
pub struct StagedReadbackPath {
    generation: DeviceGeneration,
    /// Buffer retained after a stage that was not published, so a retry can
    /// reuse the allocation. Only recycled when no frame still shares it.
    pool: Option<Arc<Vec<u8>>>,
    last_published: Option<u64>,
    cpu_readback_count: u64,
    readback_bytes: u64,
    published_frames: u64,
    dropped_frames: u64,
    reused_buffers: u64,
}

impl StagedReadbackPath {
    /// Create a path for `generation`.
    pub fn new(generation: DeviceGeneration) -> Self {
        Self {
            generation,
            pool: None,
            last_published: None,
            cpu_readback_count: 0,
            readback_bytes: 0,
            published_frames: 0,
            dropped_frames: 0,
            reused_buffers: 0,
        }
    }

    /// Current device generation.
    pub fn generation(&self) -> DeviceGeneration {
        self.generation
    }

    /// Real device→host readbacks performed by [`Self::stage`].
    pub fn cpu_readback_count(&self) -> u64 {
        self.cpu_readback_count
    }

    /// Real bytes transferred by those readbacks.
    pub fn readback_bytes(&self) -> u64 {
        self.readback_bytes
    }

    /// Frames accepted by [`Self::publish`].
    pub fn published_frames(&self) -> u64 {
        self.published_frames
    }

    /// Frames refused as stale or superseded.
    pub fn dropped_frames(&self) -> u64 {
        self.dropped_frames
    }

    /// Stages that recycled a dropped frame's allocation.
    pub fn reused_buffers(&self) -> u64 {
        self.reused_buffers
    }

    /// Device loss: bump the generation, drop the pooled buffer and forget the
    /// last published sequence. Counters stay for diagnostics.
    pub fn on_device_lost(&mut self) -> DeviceGeneration {
        self.generation.0 += 1;
        self.pool = None;
        self.last_published = None;
        self.generation
    }

    /// Convert one readback into a reusable BGRA8 frame.
    ///
    /// `source` is the bytes the backend already copied out of device memory;
    /// this call performs the single channel swap/copy into the display buffer
    /// and counts it. A stale generation is refused before touching the buffer.
    pub fn stage(
        &mut self,
        generation: DeviceGeneration,
        sequence: u64,
        width: u32,
        height: u32,
        format: TextureFormat,
        source_order: PixelByteOrder,
        source: &[u8],
    ) -> Result<Bgra8Frame, StagedReadbackError> {
        let expected = self.check_stage(generation, width, height, format, source.len())?;

        let (mut buffer, buffer_reused) = self.take_buffer(expected);
        match source_order {
            PixelByteOrder::Bgra => buffer.copy_from_slice(source),
            PixelByteOrder::Rgba => {
                for (dst, src) in buffer
                    .chunks_exact_mut(4)
                    .zip(source.chunks_exact(4))
                {
                    dst[0] = src[2];
                    dst[1] = src[1];
                    dst[2] = src[0];
                    dst[3] = src[3];
                }
            }
        }

        self.cpu_readback_count = self.cpu_readback_count.saturating_add(1);
        self.readback_bytes = self.readback_bytes.saturating_add(expected as u64);
        if buffer_reused {
            self.reused_buffers = self.reused_buffers.saturating_add(1);
        }

        let pixels = Arc::new(buffer);
        self.pool = Some(Arc::clone(&pixels));
        Ok(Bgra8Frame {
            generation,
            sequence,
            width,
            height,
            pixels,
            buffer_reused,
        })
    }

    /// The minimal-copy variant: take ownership of the backend readback buffer.
    ///
    /// RGBA source is swapped to BGRA **in place** and BGRA source is used as
    /// is, so no additional host allocation or copy is made beyond the one
    /// device→host readback the backend already performed.
    pub fn stage_owned(
        &mut self,
        generation: DeviceGeneration,
        sequence: u64,
        width: u32,
        height: u32,
        format: TextureFormat,
        source_order: PixelByteOrder,
        source: Vec<u8>,
    ) -> Result<Bgra8Frame, StagedReadbackError> {
        let expected = self.check_stage(generation, width, height, format, source.len())?;
        let mut buffer = source;
        if source_order == PixelByteOrder::Rgba {
            for chunk in buffer.chunks_exact_mut(4) {
                chunk.swap(0, 2);
            }
        }

        self.cpu_readback_count = self.cpu_readback_count.saturating_add(1);
        self.readback_bytes = self.readback_bytes.saturating_add(expected as u64);

        let pixels = Arc::new(buffer);
        self.pool = Some(Arc::clone(&pixels));
        Ok(Bgra8Frame {
            generation,
            sequence,
            width,
            height,
            pixels,
            // The caller supplied the allocation; it was not recycled by us.
            buffer_reused: false,
        })
    }

    fn check_stage(
        &mut self,
        generation: DeviceGeneration,
        width: u32,
        height: u32,
        format: TextureFormat,
        source_len: usize,
    ) -> Result<usize, StagedReadbackError> {
        if generation != self.generation {
            self.dropped_frames = self.dropped_frames.saturating_add(1);
            return Err(StagedReadbackError::StaleGeneration {
                expected: self.generation,
                actual: generation,
            });
        }
        if !format_supports_staged_readback(format) {
            return Err(StagedReadbackError::UnsupportedFormat(format));
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|texels| texels.checked_mul(4))
            .ok_or(StagedReadbackError::DimensionOverflow { width, height })?;
        if source_len != expected {
            return Err(StagedReadbackError::BufferSizeMismatch {
                expected,
                actual: source_len,
            });
        }
        Ok(expected)
    }

    /// Accept `frame` only if it is newer than the last published frame and
    /// still on the current generation.
    ///
    /// `frame` is consumed: a refused frame is stale/superseded and is meant to
    /// be discarded anyway. On success the path drops its pooled reference and
    /// returns the same `Bgra8Frame`, so the caller can move its pixels into a
    /// `RenderImage` without any clone.
    pub fn publish(&mut self, frame: Bgra8Frame) -> Result<Bgra8Frame, StagedReadbackError> {
        if frame.generation != self.generation {
            self.dropped_frames = self.dropped_frames.saturating_add(1);
            return Err(StagedReadbackError::StaleGeneration {
                expected: self.generation,
                actual: frame.generation,
            });
        }
        if let Some(published) = self.last_published {
            if frame.sequence <= published {
                self.dropped_frames = self.dropped_frames.saturating_add(1);
                return Err(StagedReadbackError::Superseded {
                    published,
                    arrived: frame.sequence,
                });
            }
        }
        self.last_published = Some(frame.sequence);
        self.published_frames = self.published_frames.saturating_add(1);
        // Hand ownership to the caller: the published pixels are the display's
        // buffer now, so it must not be overwritten by a later stage.
        if self
            .pool
            .as_ref()
            .is_some_and(|pool| Arc::ptr_eq(pool, &frame.pixels))
        {
            self.pool = None;
        }
        Ok(frame)
    }

    /// Return a buffer obtained from an accepted frame after the display no
    /// longer needs it, so the next [`Self::stage`] can reuse the allocation.
    ///
    /// This is how a published `RenderImage`'s pixels join the pool once the
    /// atlas upload is done. The next stage resizes the buffer if the frame
    /// dimensions changed.
    pub fn recycle(&mut self, buffer: Vec<u8>) {
        if !buffer.is_empty() {
            self.pool = Some(Arc::new(buffer));
        }
    }

    fn take_buffer(&mut self, expected: usize) -> (Vec<u8>, bool) {
        if let Some(pool) = self.pool.take() {
            if Arc::strong_count(&pool) == 1 {
                if let Ok(mut buffer) = Arc::try_unwrap(pool) {
                    buffer.resize(expected, 0);
                    return (buffer, true);
                }
            }
        }
        (vec![0u8; expected], false)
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
            readback_count: self.frame.plan.readback_copy_count(),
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
    /// Real device→host readbacks this bridge has presented.
    cpu_readback_count: u64,
    /// Real bytes that crossed the bus for those readbacks.
    total_readback_bytes: u64,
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
            cpu_readback_count: 0,
            total_readback_bytes: 0,
        }
    }

    /// Real device→host readbacks performed by presented frames.
    pub fn cpu_readback_count(&self) -> u64 {
        self.cpu_readback_count
    }

    /// Real bytes transferred through host memory by presented frames.
    pub fn total_readback_bytes(&self) -> u64 {
        self.total_readback_bytes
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
    /// compositor is done with it. Presenting counts the real host readbacks
    /// the plan performs, so the bridge totals never hide a copy.
    pub fn present(&mut self, frame_id: u64) -> Result<DisplayHandoffReceipt, DisplayBridgeError> {
        self.verify_frame_generation(frame_id)?;
        let (receipt, readbacks, readback_bytes) = {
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
            (
                entry.receipt(),
                entry.frame.plan.readback_copy_count(),
                entry.readback_bytes,
            )
        };
        self.cpu_readback_count = self.cpu_readback_count.saturating_add(readbacks);
        self.total_readback_bytes = self.total_readback_bytes.saturating_add(readback_bytes);
        Ok(receipt)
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

    /// The display API the pinned GPUI uses on this build.
    fn native_display() -> DisplayApi {
        if cfg!(windows) {
            DisplayApi::D3d11
        } else if cfg!(target_os = "macos") {
            DisplayApi::Metal
        } else {
            DisplayApi::Wgpu
        }
    }

    /// A GPU compute backend supported on this build, paired with the display
    /// API GPUI actually uses. No pair is zero-copy; all go through the staged
    /// readback, so lifecycle tests do not depend on the host OS.
    fn gpu_pair() -> (DeviceResourceOwner, DisplayApi) {
        if cfg!(windows) {
            (owner(Backend::Dx12), DisplayApi::D3d11)
        } else if cfg!(target_os = "macos") {
            (owner(Backend::Metal), DisplayApi::Metal)
        } else {
            (owner(Backend::Vulkan), DisplayApi::Wgpu)
        }
    }

    fn staged_bridge() -> (DisplayBridge, DeviceTextureHandle) {
        let generation = DeviceGeneration::INITIAL;
        let (compute, display) = gpu_pair();
        let bridge = DisplayBridge::new(compute, display, generation);
        let plan = bridge.plan_for(TextureFormat::Rgba8Unorm);
        assert_eq!(plan.path, InteropPath::StagedReadback);
        assert!(!plan.is_zero_readback(), "pinned GPUI has no zero-copy path");
        assert!(plan.is_supported());
        (bridge, texture(1, compute, generation))
    }

    fn registered(bridge: &mut DisplayBridge, source: DeviceTextureHandle) -> DisplayTextureHandle {
        bridge.register_texture(source).expect("register display texture")
    }

    #[test]
    fn display_plans_never_claim_zero_copy_and_route_gpu_through_staged_readback() {
        let generation = DeviceGeneration::INITIAL;

        // CPU compute is an intentional, counted readback with no error marker.
        let cpu = plan_display(owner(Backend::Cpu), native_display(), TextureFormat::Rgba8Unorm);
        assert_eq!(cpu.path, InteropPath::Readback);
        assert_eq!(cpu.fallback, None);
        assert_eq!(cpu.external_handle, ExternalHandleStatus::NotApplicable);
        assert!(!cpu.is_zero_readback());

        // GPU compute would need an external handle, which pinned GPUI cannot
        // import. It is routed through the staged readback, never labelled
        // zero-copy.
        let (gpu_owner, display) = gpu_pair();
        let staged = plan_display(gpu_owner, display, TextureFormat::Rgba8Unorm);
        assert_eq!(staged.path, InteropPath::StagedReadback);
        assert!(staged.is_supported());
        assert!(!staged.is_zero_readback());
        assert!(!staged.external_handle.is_verified_zero_copy());
        assert!(matches!(
            staged.fallback,
            Some(
                DisplayFallbackReason::ExternalHandleUnsupportedByGpui
                    | DisplayFallbackReason::ExternalHandleUnverified
            )
        ));

        // A wider format forces conversion even on the staged path.
        let wide = plan_display(gpu_owner, display, TextureFormat::Rgba32Float);
        assert_eq!(wide.path, InteropPath::Readback);
        assert_eq!(wide.fallback, Some(DisplayFallbackReason::FormatNeedsConversion));
        assert!(!wide.is_zero_readback());

        // Accelerators without display interop still produce pixels.
        let npu = plan_display(
            DeviceResourceOwner::new(Backend::Npu, generation.0 as u32),
            native_display(),
            TextureFormat::Rgba8Unorm,
        );
        assert_eq!(npu.path, InteropPath::Readback);
        assert_eq!(
            npu.fallback,
            Some(DisplayFallbackReason::ComputeApiNotDisplayable)
        );
        assert_eq!(npu.external_handle, ExternalHandleStatus::NotApplicable);

        // A display API that this build does not target is explicitly refused.
        for api in DisplayApi::ALL {
            let plan = plan_display(owner(Backend::Cpu), api, TextureFormat::Rgba8Unorm);
            if api.is_supported_here() {
                assert!(plan.is_supported(), "{api} should be supported");
                assert!(!plan.is_zero_readback());
            } else {
                assert_eq!(plan.path, InteropPath::Unsupported);
                assert_eq!(plan.fallback, Some(DisplayFallbackReason::PlatformUnsupported));
            }
        }
    }

    #[test]
    fn external_handle_status_is_never_verified_on_pinned_gpui() {
        // Windows CUDA/D3D12 shared handles cannot be imported by GPUI's
        // D3D11 + DirectComposition backend.
        assert_eq!(
            external_handle_status(Backend::Cuda, DisplayApi::D3d11),
            ExternalHandleStatus::UnsupportedByGpuiBackend
        );
        assert_eq!(
            external_handle_status(Backend::Dx12, DisplayApi::D3d11),
            ExternalHandleStatus::UnsupportedByGpuiBackend
        );
        // macOS: an arbitrary MTLTexture is not accepted; only an NV12
        // CVPixelBuffer surface is, and that route is unverified.
        assert_eq!(
            external_handle_status(Backend::Metal, DisplayApi::Metal),
            ExternalHandleStatus::Unverified
        );
        assert_eq!(
            external_handle_status(Backend::Cuda, DisplayApi::Metal),
            ExternalHandleStatus::UnsupportedByGpuiBackend
        );
        for backend in [Backend::Cpu, Backend::Npu, Backend::OpenCl] {
            assert_eq!(
                external_handle_status(backend, DisplayApi::Wgpu),
                ExternalHandleStatus::NotApplicable
            );
        }
        // No status ever authorizes a zero-copy claim today.
        for backend in [
            Backend::Cpu,
            Backend::Cuda,
            Backend::Metal,
            Backend::Vulkan,
            Backend::Dx12,
            Backend::Hip,
            Backend::Sycl,
            Backend::OpenCl,
            Backend::Npu,
        ] {
            for api in DisplayApi::ALL {
                assert_ne!(
                    external_handle_status(backend, api),
                    ExternalHandleStatus::Verified,
                    "{backend} -> {api} must not claim verified zero-copy"
                );
            }
        }
    }

    #[test]
    fn registering_rejects_foreign_owner_stale_generation_and_duplicates() {
        let generation = DeviceGeneration::INITIAL;
        let (compute, display) = gpu_pair();
        let mut bridge = DisplayBridge::new(compute, display, generation);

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
        let (mut first, source) = staged_bridge();
        let handle = registered(&mut first, source);
        let (compute, display) = gpu_pair();
        let mut second = DisplayBridge::new(compute, display, DeviceGeneration::INITIAL);

        let expected = DisplayBridgeError::ForeignBridge {
            expected: second.id(),
            actual: first.id(),
        };
        assert_eq!(second.release_texture(&handle), Err(expected.clone()));
        assert_eq!(
            second.begin_frame(
                &handle,
                token(1, compute, DeviceGeneration::INITIAL),
                &SubmissionState::Completed,
            ),
            Err(expected)
        );
        assert_eq!(second.texture_count(), 0);
    }

    #[test]
    fn fence_lifecycle_pins_the_texture_until_end_frame() {
        let (mut bridge, source) = staged_bridge();
        let handle = registered(&mut bridge, source);
        let generation = DeviceGeneration::INITIAL;
        let compute = bridge.compute_owner();

        let frame = bridge
            .begin_frame(
                &handle,
                token(7, compute, generation),
                &SubmissionState::Pending,
            )
            .expect("begin frame");
        assert_eq!(frame.state, FrameState::AwaitingFence);
        assert!(
            !frame.is_zero_readback(),
            "GPU compute is staged-readback on pinned GPUI"
        );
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
        assert_eq!(receipt.plan.path, InteropPath::StagedReadback);
        assert_eq!(receipt.readback_count, 1);
        assert_eq!(receipt.readback_bytes, 64 * 32 * 4);
        assert!(!receipt.is_zero_readback());
        assert_eq!(receipt.readback_ratio(), 1.0);
        assert_eq!(receipt.frame_bytes, 64 * 32 * 4);
        assert!(!receipt.external_handle().is_verified_zero_copy());
        assert_eq!(bridge.cpu_readback_count(), 1);
        assert_eq!(bridge.total_readback_bytes(), 64 * 32 * 4);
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
        assert_eq!(ended.readback_bytes, 64 * 32 * 4);
        assert_eq!(ended.readback_count, 1);
        assert!(!ended.is_zero_readback());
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
        let (mut bridge, source) = staged_bridge();
        let handle = registered(&mut bridge, source);
        let generation = DeviceGeneration::INITIAL;
        let compute = bridge.compute_owner();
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
        let (mut bridge, source) = staged_bridge();
        let handle = registered(&mut bridge, source);
        let generation = DeviceGeneration::INITIAL;
        let compute = bridge.compute_owner();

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
        let (mut bridge, source) = staged_bridge();
        let handle = registered(&mut bridge, source);
        let generation = DeviceGeneration::INITIAL;
        let compute = bridge.compute_owner();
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
        let (mut bridge, source) = staged_bridge();
        let handle = registered(&mut bridge, source);
        let generation = DeviceGeneration::INITIAL;
        let compute = bridge.compute_owner();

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
        let (mut bridge, source) = staged_bridge();
        let handle = registered(&mut bridge, source);
        let generation = DeviceGeneration::INITIAL;
        let compute = bridge.compute_owner();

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
        let (mut bridge, source) = staged_bridge();
        let handle = registered(&mut bridge, source);
        let generation = DeviceGeneration::INITIAL;
        let compute = bridge.compute_owner();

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
        let mut bridge = DisplayBridge::new(compute, native_display(), generation);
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
        assert_eq!(receipt.readback_count, 1);
        assert_eq!(receipt.readback_bytes, receipt.frame_bytes);
        assert_eq!(receipt.readback_bytes, 64 * 32 * 4);
        assert_eq!(receipt.readback_ratio(), 1.0);
        assert_eq!(bridge.cpu_readback_count(), 1);
        assert_eq!(bridge.total_readback_bytes(), 64 * 32 * 4);
        bridge.end_frame(frame.id).unwrap();
        bridge.release_texture(&handle).unwrap();
    }

    #[test]
    fn device_loss_fails_frames_and_rejects_stale_handles() {
        let (mut bridge, source) = staged_bridge();
        let handle = registered(&mut bridge, source);
        let generation = DeviceGeneration::INITIAL;
        let compute = bridge.compute_owner();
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
        let (mut bridge, source) = staged_bridge();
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
                token(71, bridge.compute_owner(), DeviceGeneration::INITIAL),
                &SubmissionState::Completed,
            ),
            Err(DisplayBridgeError::TextureHandleMismatch(handle.id))
        );
    }

    #[test]
    fn only_a_verified_external_handle_plan_is_zero_readback() {
        let generation = DeviceGeneration::INITIAL;
        let mut plan = plan_display(owner(Backend::Cuda), native_display(), TextureFormat::Rgba8Unorm);
        assert!(!plan.is_zero_readback());

        // Even a plan that names the external-handle path is not zero-readback
        // until the status is Verified, so an accidental label cannot slip
        // through while the GPUI import API does not exist.
        plan.path = InteropPath::ExternalHandle;
        plan.external_handle = ExternalHandleStatus::Unverified;
        plan.fallback = None;
        assert!(!plan.is_zero_readback());
        assert_eq!(plan.readback_copy_count(), 0);

        plan.external_handle = ExternalHandleStatus::Verified;
        assert!(plan.is_zero_readback());
        plan.fallback = Some(DisplayFallbackReason::ExternalHandleUnverified);
        assert!(!plan.is_zero_readback(), "a fallback marker always means a copy");
    }

    #[test]
    fn staged_readback_swaps_rgba_to_bgra_and_counts_one_copy() {
        let generation = DeviceGeneration::INITIAL;
        let mut path = StagedReadbackPath::new(generation);
        let source = [10u8, 20, 30, 40];

        let frame = path
            .stage(
                generation,
                1,
                1,
                1,
                TextureFormat::Rgba8Unorm,
                PixelByteOrder::Rgba,
                &source,
            )
            .expect("stage one pixel");
        assert_eq!(frame.pixels(), &[30u8, 20, 10, 40], "R/B swapped in place");
        assert_eq!(frame.byte_len(), Some(4));
        assert_eq!(frame.width(), 1);
        assert_eq!(frame.height(), 1);
        assert!(!frame.buffer_reused());
        assert_eq!(path.cpu_readback_count(), 1);
        assert_eq!(path.readback_bytes(), 4);
        assert_eq!(path.published_frames(), 0);

        let published = path.publish(frame).expect("first frame publishes");
        assert_eq!(published.sequence(), 1);
        assert_eq!(path.published_frames(), 1);
        // The path dropped its pooled reference on publish, so the caller can
        // move the BGRA8 buffer into a RenderImage without a second copy.
        assert_eq!(published.into_pixels(), vec![30u8, 20, 10, 40]);
    }

    #[test]
    fn staged_readback_owned_source_swaps_in_place_and_counts_one_copy() {
        let generation = DeviceGeneration::INITIAL;
        let mut path = StagedReadbackPath::new(generation);

        // The backend's readback buffer is taken over directly; RGBA is swapped
        // in place with no extra allocation beyond the device readback itself.
        let frame = path
            .stage_owned(
                generation,
                1,
                2,
                1,
                TextureFormat::Rgba8Unorm,
                PixelByteOrder::Rgba,
                vec![1, 2, 3, 4, 5, 6, 7, 8],
            )
            .expect("stage owned readback");
        assert_eq!(frame.pixels(), &[3u8, 2, 1, 4, 7, 6, 5, 8]);
        assert!(!frame.buffer_reused());
        assert_eq!(path.cpu_readback_count(), 1);
        assert_eq!(path.readback_bytes(), 8);
        path.publish(frame).unwrap();

        // BGRA source is used unchanged.
        let frame = path
            .stage_owned(
                generation,
                2,
                1,
                1,
                TextureFormat::Rgba8Unorm,
                PixelByteOrder::Bgra,
                vec![9, 10, 11, 12],
            )
            .unwrap();
        assert_eq!(frame.pixels(), &[9u8, 10, 11, 12]);
        assert_eq!(path.cpu_readback_count(), 2);
        assert_eq!(path.readback_bytes(), 12);
        path.publish(frame).unwrap();
    }

    #[test]
    fn staged_readback_drops_stale_generations_and_superseded_sequences() {
        let generation = DeviceGeneration::INITIAL;
        let mut path = StagedReadbackPath::new(generation);
        let pixel = [1u8, 2, 3, 255];

        let first = path
            .stage(
                generation,
                5,
                1,
                1,
                TextureFormat::Rgba8Unorm,
                PixelByteOrder::Bgra,
                &pixel,
            )
            .unwrap();
        path.publish(first).unwrap();

        // An older sequence must not overwrite the newer published frame.
        let old = path
            .stage(
                generation,
                4,
                1,
                1,
                TextureFormat::Rgba8Unorm,
                PixelByteOrder::Bgra,
                &pixel,
            )
            .unwrap();
        assert_eq!(
            path.publish(old).unwrap_err(),
            StagedReadbackError::Superseded {
                published: 5,
                arrived: 4,
            }
        );
        assert_eq!(path.dropped_frames(), 1);
        assert_eq!(path.published_frames(), 1);
        // The device→host copy still happened, and is still counted honestly.
        assert_eq!(path.cpu_readback_count(), 2);

        // A new sequence is accepted.
        let newer = path
            .stage(
                generation,
                6,
                1,
                1,
                TextureFormat::Rgba8Unorm,
                PixelByteOrder::Bgra,
                &pixel,
            )
            .unwrap();
        path.publish(newer.clone()).unwrap();
        assert_eq!(path.published_frames(), 2);

        // After device loss an old frame (and old stage) is refused.
        let next = path.on_device_lost();
        assert_eq!(next, DeviceGeneration(generation.0 + 1));
        assert_eq!(
            path.publish(newer).unwrap_err(),
            StagedReadbackError::StaleGeneration {
                expected: next,
                actual: generation,
            }
        );
        assert_eq!(path.dropped_frames(), 2);
        assert!(matches!(
            path.stage(
                generation,
                7,
                1,
                1,
                TextureFormat::Rgba8Unorm,
                PixelByteOrder::Bgra,
                &pixel,
            ),
            Err(StagedReadbackError::StaleGeneration { .. })
        ));
        assert!(path
            .stage(
                next,
                7,
                1,
                1,
                TextureFormat::Rgba8Unorm,
                PixelByteOrder::Bgra,
                &pixel,
            )
            .is_ok());
    }

    #[test]
    fn staged_readback_recycles_a_dropped_frames_buffer() {
        let generation = DeviceGeneration::INITIAL;
        let mut path = StagedReadbackPath::new(generation);
        let pixel = [9u8, 8, 7, 255];

        let dropped = path
            .stage(
                generation,
                1,
                1,
                1,
                TextureFormat::Rgba8Unorm,
                PixelByteOrder::Bgra,
                &pixel,
            )
            .unwrap();
        assert!(!dropped.buffer_reused());
        // Drop the unpublished frame: the pool then holds the only reference,
        // so the next stage can reuse the allocation instead of allocating.
        drop(dropped);

        let reused = path
            .stage(
                generation,
                2,
                1,
                1,
                TextureFormat::Rgba8Unorm,
                PixelByteOrder::Bgra,
                &pixel,
            )
            .unwrap();
        assert!(reused.buffer_reused());
        assert_eq!(path.reused_buffers(), 1);
        assert_eq!(path.cpu_readback_count(), 2);
        assert_eq!(path.readback_bytes(), 8);
        path.publish(reused).unwrap();
    }

    #[test]
    fn staged_readback_recycles_a_returned_display_buffer() {
        let generation = DeviceGeneration::INITIAL;
        let mut path = StagedReadbackPath::new(generation);
        let pixel = [5u8, 6, 7, 255];

        let frame = path
            .stage(
                generation,
                1,
                1,
                1,
                TextureFormat::Rgba8Unorm,
                PixelByteOrder::Bgra,
                &pixel,
            )
            .unwrap();
        let displayed = path.publish(frame).unwrap();
        // A published frame is the sole owner, so moving its pixels out is
        // copy-free; returning them to the pool makes the next stage reuse the
        // same allocation.
        let pixels = displayed.into_pixels();
        path.recycle(pixels);

        let next = path
            .stage(
                generation,
                2,
                1,
                1,
                TextureFormat::Rgba8Unorm,
                PixelByteOrder::Bgra,
                &pixel,
            )
            .unwrap();
        assert!(next.buffer_reused());
        assert_eq!(path.reused_buffers(), 1);
        path.publish(next).unwrap();
    }

    #[test]
    fn staged_readback_refuses_bad_format_and_shape_without_counting() {
        let generation = DeviceGeneration::INITIAL;
        let mut path = StagedReadbackPath::new(generation);
        let pixel = [0u8; 4];

        assert_eq!(
            path.stage(
                generation,
                1,
                1,
                1,
                TextureFormat::Rgba16Unorm,
                PixelByteOrder::Rgba,
                &pixel,
            )
            .unwrap_err(),
            StagedReadbackError::UnsupportedFormat(TextureFormat::Rgba16Unorm)
        );
        assert_eq!(
            path.stage(
                generation,
                1,
                2,
                2,
                TextureFormat::Rgba8Unorm,
                PixelByteOrder::Rgba,
                &pixel,
            )
            .unwrap_err(),
            StagedReadbackError::BufferSizeMismatch {
                expected: 16,
                actual: 4,
            }
        );
        assert_eq!(path.cpu_readback_count(), 0);
        assert_eq!(path.readback_bytes(), 0);
        assert_eq!(path.dropped_frames(), 0);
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
