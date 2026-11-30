//! Stable C ABI for mobile hosts (iOS/iPadOS, Android, HarmonyOS NEXT).
//!
//! The ABI is intentionally small and platform-neutral: callers own all pixel
//! memory, receive opaque integer handles, and never need to link Rust std
//! types. Every `extern "C"` entry point is wrapped in `catch_unwind`; a Rust
//! panic is converted into `AURORA_STATUS_PANIC` and never crosses the FFI
//! boundary.
//!
//! # Status of the bridge
//!
//! This is a designed + synthetic-tested bridge. No NPU, photo, or
//! vendor-parity claim is made here.
//!
//! `aurora_process_rgba8` starts from the ordered fused stage chain and then
//! chooses a pixel path from the recorded plan:
//!
//! * a plan that selected Metal, declared by the host through
//!   [`aurora_portrait_declare_backend`], runs the real
//!   [`crate::metal_backend`] device executor (`native/metal/pixel_fusion.metal`)
//!   and records `executed_backend = metal` with `AuroraReceipt::backend = 1`;
//! * a CPU plan (the declared baseline, or an explicit CPU request) runs the
//!   byte-exact CPU reference from [`crate::compute_backend`];
//! * a Vulkan/QNN/NNRT plan has no device executor in this bridge: AutoFallback
//!   runs the CPU reference and records why, while Strict refuses it.
//!
//! When the Metal executor cannot run — non-Apple host, no device, kernel
//! compile or pipeline failure, a chain deeper than the kernel's 16
//! descriptors, or a staging budget that cannot hold the frame — Strict mode
//! returns [`AuroraStatus::StrictRejected`] instead of substituting CPU, while
//! AutoFallback runs the CPU reference and records
//! [`AuroraDispatchReason::FallbackUnavailable`] /
//! [`AuroraDispatchReason::FallbackMemory`]. Strict applies the same rule to
//! the recorded plan itself: a rejected plan, a plan AutoFallback already
//! rewrote to CPU, and a Vulkan/QNN/NNRT plan all return
//! [`AuroraStatus::StrictRejected`] before any CPU pixel runs. The device call
//! is synchronous on the calling thread: the cancel token is sampled before
//! it, and mid-kernel cancellation is not supported by the current kernel.
//!
//! # Device-aware dispatch
//!
//! Hosts report their real accelerator capability with
//! [`aurora_portrait_declare_backend`] (never inferred from an OS name) and ask
//! [`aurora_portrait_select_backend`] for a plan each frame. The plan honours
//! `ExecutionMode::Strict` by refusing, with
//! [`AuroraStatus::StrictRejected`], any hardware request it cannot satisfy —
//! it never substitutes CPU silently — while `ExecutionMode::AutoFallback`
//! degrades along the declared Metal/Vulkan/QNN/NNRt order and records why.
//! Thermal state and memory pressure gate accelerators and scale the dispatch
//! budget ([`AuroraDispatchInfo`]); [`aurora_portrait_last_dispatch_info`]
//! exposes both the plan *and* the backend that actually ran, so a plan is
//! never mistaken for hardware execution.
//!
//! # Wiring note
//!
//! The owning agent declares `pub mod mobile_ffi;` in `crates/portrait/src/lib.rs`.
//! This file does not edit that file or `Cargo.toml`.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::os::raw::{c_char, c_int};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::autotune::{ExecutionMode, ResourceBudget};
use crate::compute_backend::{PixelOp, PixelStageFusion};

// ---------------------------------------------------------------------------
// Status / enum codes (mirrored exactly in native/include/aurora_portrait_ffi.h)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum AuroraStatus {
    Ok = 0,
    NullPointer = 1,
    InvalidHandle = 2,
    InvalidArgument = 3,
    BufferTooSmall = 4,
    StrictRejected = 5,
    Cancelled = 6,
    ModeUnsupported = 7,
    Panic = 8,
    Internal = 9,
    BudgetExhausted = 10,
}

impl AuroraStatus {
    pub const fn code(self) -> i32 {
        self as i32
    }
}

pub const AURORA_MODE_SESSION_DEFAULT: i32 = -1;
pub const AURORA_MODE_STRICT: i32 = 0;
pub const AURORA_MODE_AUTO_FALLBACK: i32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum AuroraThermalState {
    Nominal = 0,
    Fair = 1,
    Serious = 2,
    Critical = 3,
}

impl AuroraThermalState {
    pub const fn from_i32(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Nominal),
            1 => Some(Self::Fair),
            2 => Some(Self::Serious),
            3 => Some(Self::Critical),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nominal => "nominal",
            Self::Fair => "fair",
            Self::Serious => "serious",
            Self::Critical => "critical",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum AuroraMemoryPressure {
    Normal = 0,
    Warning = 1,
    Critical = 2,
}

impl AuroraMemoryPressure {
    pub const fn from_i32(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Normal),
            1 => Some(Self::Warning),
            2 => Some(Self::Critical),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Warning => "warning",
            Self::Critical => "critical",
        }
    }
}

// ---------------------------------------------------------------------------
// Device-aware dispatch plan
// ---------------------------------------------------------------------------
//
// The host declares which accelerators it can actually use (Metal / Vulkan /
// QNN / NNRt); this module never probes hardware and never infers availability
// from an OS name, matching [`crate::device`]. The plan is a *dispatch
// decision*: Metal plans run the real device executor in
// [`crate::metal_backend`], while Vulkan/QNN/NNRT plans have no device executor
// in this bridge and are refused by `ExecutionMode::Strict` rather than being
// silently degraded to the CPU reference.
// [`AuroraDispatchInfo::executed_backend`] records what actually ran.

/// `preferred_backend` value meaning "no explicit request".
pub const AURORA_BACKEND_AUTO: i32 = -1;

/// Target backend codes shared with the native hosts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum AuroraBackend {
    /// Byte-exact CPU reference path; always declared available.
    Cpu = 0,
    /// Apple Metal (iOS/iPadOS).
    Metal = 1,
    /// Vulkan / WGPU Compute (Android Adreno/Mali, HarmonyOS, desktop).
    Vulkan = 2,
    /// Qualcomm QAIRT / QNN HTP (Hexagon NPU).
    Qnn = 3,
    /// HarmonyOS NNRt (with CANN behind it where the device exposes it).
    Nnrt = 4,
}

/// Bit for [`AuroraBackend::Cpu`] in `available_mask`. The CPU reference path
/// exists by construction, so this bit is always set and cannot be cleared.
pub const AURORA_BACKEND_CPU_BIT: u32 = 1;

impl AuroraBackend {
    pub const fn from_i32(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Cpu),
            1 => Some(Self::Metal),
            2 => Some(Self::Vulkan),
            3 => Some(Self::Qnn),
            4 => Some(Self::Nnrt),
            _ => None,
        }
    }

    pub const fn code(self) -> i32 {
        self as i32
    }

    pub const fn bit(self) -> u32 {
        1u32 << (self as u32)
    }

    /// Metal and Vulkan are the heat/power-hungry raster-class accelerators.
    pub const fn is_gpu(self) -> bool {
        matches!(self, Self::Metal | Self::Vulkan)
    }

    pub const fn is_accelerator(self) -> bool {
        !matches!(self, Self::Cpu)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Metal => "metal",
            Self::Vulkan => "vulkan",
            Self::Qnn => "qnn",
            Self::Nnrt => "nnrt",
        }
    }

    /// Declared preference order for automatic selection. This is a policy
    /// order, not a hardware ranking: on Apple platforms only Metal is ever
    /// declared; on Android Adreno both Vulkan and QNN may be declared.
    pub const AUTO_ORDER: [AuroraBackend; 4] = [
        AuroraBackend::Metal,
        AuroraBackend::Vulkan,
        AuroraBackend::Qnn,
        AuroraBackend::Nnrt,
    ];
}

/// Why the dispatch plan chose (or refused) a backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum AuroraDispatchReason {
    /// Strict/AutoFallback: the explicitly requested backend was selected.
    SelectedRequested = 0,
    /// AutoFallback with no request: highest-priority declared accelerator.
    SelectedAutoPriority = 1,
    /// No accelerator was declared; CPU is the reference baseline, not a
    /// silent fallback.
    CpuReferenceBaseline = 2,
    /// AutoFallback: requested backend was not declared available.
    FallbackUnavailable = 3,
    /// AutoFallback: requested backend was heat-limited by the thermal policy.
    FallbackThermal = 4,
    /// AutoFallback: requested backend was limited by memory pressure.
    FallbackMemory = 5,
    /// Strict: requested backend was not declared available.
    RejectedUnavailable = 6,
    /// Strict: requested backend was heat-limited by the thermal policy.
    RejectedThermal = 7,
    /// Strict: requested backend was limited by memory pressure.
    RejectedMemory = 8,
}

impl AuroraDispatchReason {
    pub const fn code(self) -> i32 {
        self as i32
    }

    pub const fn from_i32(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::SelectedRequested),
            1 => Some(Self::SelectedAutoPriority),
            2 => Some(Self::CpuReferenceBaseline),
            3 => Some(Self::FallbackUnavailable),
            4 => Some(Self::FallbackThermal),
            5 => Some(Self::FallbackMemory),
            6 => Some(Self::RejectedUnavailable),
            7 => Some(Self::RejectedThermal),
            8 => Some(Self::RejectedMemory),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SelectedRequested => "selected_requested",
            Self::SelectedAutoPriority => "selected_auto_priority",
            Self::CpuReferenceBaseline => "cpu_reference_baseline",
            Self::FallbackUnavailable => "fallback_unavailable",
            Self::FallbackThermal => "fallback_thermal",
            Self::FallbackMemory => "fallback_memory",
            Self::RejectedUnavailable => "rejected_unavailable",
            Self::RejectedThermal => "rejected_thermal",
            Self::RejectedMemory => "rejected_memory",
        }
    }

    pub const fn is_rejection(self) -> bool {
        matches!(
            self,
            Self::RejectedUnavailable | Self::RejectedThermal | Self::RejectedMemory
        )
    }

    /// The AutoFallback counterpart of a gating rejection.
    const fn as_fallback(self) -> Self {
        match self {
            Self::RejectedUnavailable => Self::FallbackUnavailable,
            Self::RejectedThermal => Self::FallbackThermal,
            Self::RejectedMemory => Self::FallbackMemory,
            other => other,
        }
    }

    /// The Strict counterpart of a recorded fallback. Used when a Strict frame
    /// meets a plan that AutoFallback already rewrote to the CPU reference:
    /// the same condition that caused the fallback must be refused, not
    /// silently accepted as a CPU frame.
    const fn as_rejection(self) -> Self {
        match self {
            Self::FallbackUnavailable => Self::RejectedUnavailable,
            Self::FallbackThermal => Self::RejectedThermal,
            Self::FallbackMemory => Self::RejectedMemory,
            other => other,
        }
    }
}

/// One dispatch decision, merged with the session's current thermal/memory
/// state when read. `-1` means "no backend".
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuroraDispatchInfo {
    /// `AURORA_BACKEND_*` or `AURORA_BACKEND_AUTO`.
    pub requested_backend: i32,
    /// Planned backend, or -1 when the plan was rejected.
    pub selected_backend: i32,
    /// Backend that actually executed pixels, or -1 if nothing ran yet. A
    /// Metal plan reports `1` only after the device executor produced output;
    /// a Vulkan/QNN/NNRT plan still reports `0` because no device executor is
    /// wired for those backends in this bridge.
    pub executed_backend: i32,
    /// `AuroraDispatchReason` code.
    pub reason: i32,
    pub thermal: i32,
    pub memory_pressure: i32,
    /// 1 when the recorded decision/execution ran in Strict mode.
    pub strict: u32,
    /// 1 when the requested backend was not the selected one.
    pub fallback_used: u32,
    /// 1 when thermal/memory state reduced the dispatch budget below 100%.
    pub throttled: u32,
    /// 0..100 share of the declared budget usable under current conditions.
    pub budget_percent: u32,
    /// Maximum concurrent dispatches allowed under the current budget (>= 1).
    pub max_inflight: u32,
    /// Bit per `AURORA_BACKEND_*` declared by the host. CPU's bit is always set.
    pub available_mask: u32,
}

impl AuroraDispatchInfo {
    const fn baseline() -> Self {
        Self {
            requested_backend: AURORA_BACKEND_AUTO,
            selected_backend: -1,
            executed_backend: -1,
            reason: AuroraDispatchReason::CpuReferenceBaseline.code(),
            thermal: AuroraThermalState::Nominal as i32,
            memory_pressure: AuroraMemoryPressure::Normal as i32,
            strict: 0,
            fallback_used: 0,
            throttled: 0,
            budget_percent: 100,
            max_inflight: 1,
            available_mask: AURORA_BACKEND_CPU_BIT,
        }
    }
}

/// Pixel stage tags. Alpha is preserved by every stage, as in
/// [`crate::compute_backend::PixelOp`].
pub const AURORA_STAGE_BRIGHTNESS: u32 = 0;
pub const AURORA_STAGE_WHITEN: u32 = 1;
pub const AURORA_STAGE_ROSY: u32 = 2;
pub const AURORA_STAGE_TEMPERATURE: u32 = 3;
pub const AURORA_STAGE_SATURATION: u32 = 4;
pub const AURORA_STAGE_LUT1D: u32 = 5;
pub const AURORA_STAGE_LUT3D: u32 = 6;

pub const AURORA_ABI_VERSION: u32 = 1;
pub const AURORA_MAX_STAGES: u32 = 64;

// ---------------------------------------------------------------------------
// repr(C) data structures
// ---------------------------------------------------------------------------

/// One fused pixel-stage descriptor. `lut_ptr` borrows caller memory only for
/// the duration of the call; Rust never retains it.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AuroraPixelStage {
    pub kind: u32,
    pub a: f32,
    pub b: f32,
    pub lut_ptr: *const u8,
    pub lut_len: u32,
    pub lut_size: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AuroraFusionRequest {
    pub width: u32,
    pub height: u32,
    pub stage_count: u32,
    pub stages: *const AuroraPixelStage,
    /// 0 means no cancellation token.
    pub cancel_token: u64,
    /// `AURORA_MODE_*`; use `AURORA_MODE_SESSION_DEFAULT` for the session mode.
    pub mode: i32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AuroraBudget {
    pub max_vram_bytes: u64,
    pub max_staging_bytes: u64,
    pub max_shared_mem_bytes: u32,
    pub max_threads_per_group: u32,
    pub max_concurrent_dispatches: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AuroraReceipt {
    pub fused_stages: u32,
    pub pixel_count: u64,
    pub memory_passes: u32,
    /// 1 when the bounded-staging tiled path was used.
    pub tiled_fallback: u32,
    /// Backend that produced these pixels: 0 is the CPU reference path, 1 is
    /// the Metal device executor. This is execution evidence, not a plan.
    pub backend: u32,
    pub status_code: i32,
    pub reserved: u32,
}

// ---------------------------------------------------------------------------
// Session / token registry
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct CancelState {
    cancelled: AtomicBool,
}

impl CancelState {
    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }
}

#[derive(Debug)]
struct SessionState {
    mode: ExecutionMode,
    thermal: AuroraThermalState,
    pressure: AuroraMemoryPressure,
    budget: AuroraBudget,
    last_receipt: AuroraReceipt,
    /// Caller-declared accelerator availability bits. CPU is always declared.
    available: u32,
    /// Last dispatch plan; thermal/pressure/budget fields are refreshed on read.
    last_dispatch: AuroraDispatchInfo,
}

#[derive(Debug)]
struct Session {
    base: ResourceBudget,
    state: Mutex<SessionState>,
}

struct Registry {
    next_handle: u64,
    next_token: u64,
    sessions: HashMap<u64, Arc<Session>>,
    tokens: HashMap<u64, Arc<CancelState>>,
}

impl Default for Registry {
    fn default() -> Self {
        Self {
            next_handle: 1,
            next_token: 1,
            sessions: HashMap::new(),
            tokens: HashMap::new(),
        }
    }
}

fn registry() -> &'static Mutex<Registry> {
    static REGISTRY: OnceLock<Mutex<Registry>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(Registry::default()))
}

fn get_session(handle: u64) -> Result<Arc<Session>, AuroraStatus> {
    let guard = registry().lock().map_err(|_| AuroraStatus::Internal)?;
    guard
        .sessions
        .get(&handle)
        .cloned()
        .ok_or(AuroraStatus::InvalidHandle)
}

fn get_token(token: u64) -> Result<Arc<CancelState>, AuroraStatus> {
    let guard = registry().lock().map_err(|_| AuroraStatus::Internal)?;
    guard
        .tokens
        .get(&token)
        .cloned()
        .ok_or(AuroraStatus::InvalidHandle)
}

/// Generic panic firewall: every exported function supplies its own neutral
/// value so no `Err(Box<dyn Any>)` and no unwind ever reaches the caller.
fn guard<T, F: FnOnce() -> T>(f: F, on_panic: T) -> T {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(value) => value,
        Err(_) => on_panic,
    }
}

#[cfg(test)]
static FORCE_PANIC: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
fn boundary_probe() {
    if FORCE_PANIC.load(Ordering::SeqCst) {
        panic!("forced panic inside FFI boundary probe");
    }
}

#[cfg(not(test))]
fn boundary_probe() {}

// ---------------------------------------------------------------------------
// Budget policy
// ---------------------------------------------------------------------------

fn recompute_budget(
    base: &ResourceBudget,
    thermal: AuroraThermalState,
    pressure: AuroraMemoryPressure,
) -> AuroraBudget {
    let (vram_pct, staging_pct) = match pressure {
        AuroraMemoryPressure::Normal => (100u64, 100u64),
        AuroraMemoryPressure::Warning => (35, 25),
        AuroraMemoryPressure::Critical => (10, 5),
    };
    let (threads, dispatches, shared) = match thermal {
        AuroraThermalState::Nominal => (256u32, u32::MAX, 16 * 1024u32),
        AuroraThermalState::Fair => (128, 2, 16 * 1024),
        AuroraThermalState::Serious => (64, 1, 8 * 1024),
        AuroraThermalState::Critical => (32, 1, 4 * 1024),
    };
    AuroraBudget {
        max_vram_bytes: base.max_vram_bytes * vram_pct / 100,
        max_staging_bytes: base.max_staging_bytes * staging_pct / 100,
        max_shared_mem_bytes: base.max_shared_mem_bytes.min(shared),
        max_threads_per_group: base.max_threads_per_group.min(threads),
        max_concurrent_dispatches: base.max_concurrent_dispatches.min(dispatches.max(1)),
        reserved: 0,
    }
}

fn parse_mode(value: i32) -> Option<ExecutionMode> {
    match value {
        AURORA_MODE_STRICT => Some(ExecutionMode::Strict),
        AURORA_MODE_AUTO_FALLBACK => Some(ExecutionMode::AutoFallback),
        _ => None,
    }
}

fn mode_str(mode: ExecutionMode) -> &'static str {
    match mode {
        ExecutionMode::Strict => "strict",
        ExecutionMode::AutoFallback => "auto_fallback",
    }
}

// ---------------------------------------------------------------------------
// Backend selection policy
// ---------------------------------------------------------------------------

/// Thermal/memory gate for one backend. `None` means the backend may run under
/// the current conditions. GPU-class work stops at `Serious`; NPU-class work
/// (lower sustained power) is allowed until `Critical`; CPU is never gated.
fn acceleration_gate(
    backend: AuroraBackend,
    thermal: AuroraThermalState,
    pressure: AuroraMemoryPressure,
) -> Option<AuroraDispatchReason> {
    if !backend.is_accelerator() {
        return None;
    }
    if thermal == AuroraThermalState::Critical {
        return Some(AuroraDispatchReason::RejectedThermal);
    }
    if pressure == AuroraMemoryPressure::Critical {
        return Some(AuroraDispatchReason::RejectedMemory);
    }
    if thermal == AuroraThermalState::Serious && backend.is_gpu() {
        return Some(AuroraDispatchReason::RejectedThermal);
    }
    None
}

/// Fraction of the declared budget that stays usable. Both inputs are
/// independent multipliers so a hot *and* memory-pressured device degrades
/// faster than either condition alone.
fn dispatch_budget_percent(
    thermal: AuroraThermalState,
    pressure: AuroraMemoryPressure,
) -> u32 {
    let thermal_pct = match thermal {
        AuroraThermalState::Nominal => 100u32,
        AuroraThermalState::Fair => 80,
        AuroraThermalState::Serious => 50,
        AuroraThermalState::Critical => 25,
    };
    let pressure_pct = match pressure {
        AuroraMemoryPressure::Normal => 100u32,
        AuroraMemoryPressure::Warning => 60,
        AuroraMemoryPressure::Critical => 25,
    };
    // Rounded down; the product of two 0..100 factors cannot overflow u32.
    thermal_pct * pressure_pct / 100
}

fn dispatch_max_inflight(percent: u32, base: u32) -> u32 {
    let base = base.max(1);
    if percent >= 90 {
        base
    } else if percent >= 50 {
        base.min(2)
    } else {
        1
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BackendPlan {
    backend: AuroraBackend,
    reason: AuroraDispatchReason,
    fallback: bool,
    rejected: bool,
}

impl BackendPlan {
    const fn selected(backend: AuroraBackend, reason: AuroraDispatchReason) -> Self {
        Self {
            backend,
            reason,
            fallback: false,
            rejected: false,
        }
    }

    const fn rejected(reason: AuroraDispatchReason) -> Self {
        Self {
            backend: AuroraBackend::Cpu,
            reason,
            fallback: false,
            rejected: true,
        }
    }
}

/// Pure decision function: no session lock, no I/O, no hardware probing.
///
/// Strict contract:
/// - an explicitly requested accelerator is selected exactly, or rejected;
/// - with no request, the highest-priority *declared* accelerator is selected,
///   or rejected when thermal/memory policy forbids it;
/// - CPU is the declared baseline, so "no accelerator declared" is not a
///   silent fallback and selects CPU with [`AuroraDispatchReason::CpuReferenceBaseline`].
///
/// AutoFallback contract: try the request first, then the declared priority
/// order, and end at CPU while recording why the request was not honored.
fn plan_backend(
    requested: Option<AuroraBackend>,
    mode: ExecutionMode,
    thermal: AuroraThermalState,
    pressure: AuroraMemoryPressure,
    available: u32,
) -> BackendPlan {
    let strict = mode == ExecutionMode::Strict;
    let declared = |backend: AuroraBackend| available & backend.bit() != 0;

    // An explicit CPU request is always honourable: the reference path exists.
    if requested == Some(AuroraBackend::Cpu) {
        return BackendPlan::selected(AuroraBackend::Cpu, AuroraDispatchReason::SelectedRequested);
    }

    let fallback_from = |reason: AuroraDispatchReason| -> BackendPlan {
        for backend in AuroraBackend::AUTO_ORDER {
            if !declared(backend) || acceleration_gate(backend, thermal, pressure).is_some() {
                continue;
            }
            return BackendPlan {
                backend,
                reason,
                fallback: true,
                rejected: false,
            };
        }
        BackendPlan {
            backend: AuroraBackend::Cpu,
            reason,
            fallback: true,
            rejected: false,
        }
    };

    if let Some(backend) = requested {
        let reason = if !declared(backend) {
            Some(AuroraDispatchReason::RejectedUnavailable)
        } else {
            acceleration_gate(backend, thermal, pressure)
        };
        if let Some(reason) = reason {
            return if strict {
                BackendPlan::rejected(reason)
            } else {
                fallback_from(reason.as_fallback())
            };
        }
        return BackendPlan::selected(backend, AuroraDispatchReason::SelectedRequested);
    }

    // No explicit request: walk the declared priority order.
    for backend in AuroraBackend::AUTO_ORDER {
        if !declared(backend) {
            continue;
        }
        if let Some(reason) = acceleration_gate(backend, thermal, pressure) {
            if strict {
                return BackendPlan::rejected(reason);
            }
            continue;
        }
        return BackendPlan::selected(backend, AuroraDispatchReason::SelectedAutoPriority);
    }

    BackendPlan::selected(AuroraBackend::Cpu, AuroraDispatchReason::CpuReferenceBaseline)
}

/// Merge the stored plan with the session's live thermal/memory/budget state.
fn refresh_dispatch_info(state: &SessionState) -> AuroraDispatchInfo {
    let percent = dispatch_budget_percent(state.thermal, state.pressure);
    let mut info = state.last_dispatch;
    info.thermal = state.thermal as i32;
    info.memory_pressure = state.pressure as i32;
    info.throttled = u32::from(percent < 100);
    info.budget_percent = percent;
    info.max_inflight = dispatch_max_inflight(percent, state.budget.max_concurrent_dispatches);
    info.available_mask = state.available;
    info
}

fn json_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn capability_json(state: &SessionState) -> String {
    let b = state.budget;
    let planned = AuroraBackend::from_i32(state.last_dispatch.selected_backend)
        .map_or("none", AuroraBackend::as_str);
    let reason = AuroraDispatchReason::from_i32(state.last_dispatch.reason)
        .map_or("unknown", AuroraDispatchReason::as_str);
    format!(
        concat!(
            "{{\"abi\":\"aurora-portrait-ffi/1\",\"version\":{},",
            "\"mode\":\"{}\",\"thermal\":\"{}\",\"memory_pressure\":\"{}\",",
            "\"budget\":{{\"max_vram_bytes\":{},\"max_staging_bytes\":{},",
            "\"max_shared_mem_bytes\":{},\"max_threads_per_group\":{},",
            "\"max_concurrent_dispatches\":{}}},",
            "\"declared_backends_mask\":{},\"dispatch_budget_percent\":{},",
            "\"planned_backend\":\"{}\",\"dispatch_reason\":\"{}\",",
            "\"features\":[\"rgba8_fusion\",\"cancel_token\",\"strict_mode\",",
            "\"thermal_budget\",\"memory_pressure_budget\",\"device_dispatch_plan\",",
            "\"thermal_dispatch_throttle\"],",
            "\"metal_executor\":\"{}\",",
            "\"pixel_status\":\"DESIGNED\",\"name\":\"{}\"}}"
        ),
        AURORA_ABI_VERSION,
        mode_str(state.mode),
        state.thermal.as_str(),
        state.pressure.as_str(),
        b.max_vram_bytes,
        b.max_staging_bytes,
        b.max_shared_mem_bytes,
        b.max_threads_per_group,
        b.max_concurrent_dispatches,
        state.available,
        dispatch_budget_percent(state.thermal, state.pressure),
        planned,
        reason,
        metal_exec::host_status(),
        json_escape("Aurora Portrait mobile bridge"),
    )
}

// ---------------------------------------------------------------------------
// Real Metal executor
// ---------------------------------------------------------------------------
//
// The plan is a decision; this module turns a Metal decision into a device
// call. `MetalComputeBackend::open()` resolves the Apple frameworks at runtime
// and compiles `native/metal/pixel_fusion.metal`; on any other host it returns
// `ComputeError::BackendUnavailable`. A successful open is cached for the
// process, and pooled device buffers are dropped on memory pressure/heat.

/// Outcome of one Metal attempt inside `aurora_process_rgba8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MetalAttempt {
    /// The fused chain ran on the Metal device and wrote `dst`.
    Executed,
    /// The caller's cancel token fired before the device call.
    Cancelled,
    /// No device executor: non-Apple host, missing device, kernel/pipeline
    /// failure, or a chain deeper than the kernel's descriptor array.
    Unavailable,
    /// The current thermal/memory budget cannot stage the frame on the device.
    StagingBlocked,
}

mod metal_exec {
    //! Thin bridge from the mobile plan to [`crate::metal_backend`].
    //!
    //! Nothing here probes an OS name and nothing substitutes CPU: a failure is
    //! returned to the caller, which maps it onto a Strict refusal or an
    //! explicit AutoFallback record.
    //!
    //! The device backend is cached per process and guarded by one mutex, so
    //! concurrent hosts (and concurrent sessions) serialise their device calls
    //! instead of sharing a command queue and buffer pool unsynchronised.

    use std::sync::{Mutex, OnceLock};

    use crate::compute_backend::{ComputeBackend, PixelStageFusion};
    use crate::metal_backend::MetalComputeBackend;
    use crate::Image;

    static EXECUTOR: OnceLock<Mutex<Option<MetalComputeBackend>>> = OnceLock::new();

    fn slot() -> &'static Mutex<Option<MetalComputeBackend>> {
        EXECUTOR.get_or_init(|| Mutex::new(None))
    }

    /// Whether this build can reach an Apple Metal device at all.
    pub const fn host_supported() -> bool {
        cfg!(any(target_os = "macos", target_os = "ios"))
    }

    /// Stable capability-JSON value for this build: whether the device executor
    /// is compiled in, not whether a device exists or ran pixels.
    pub const fn host_status() -> &'static str {
        if host_supported() {
            "compiled"
        } else {
            "unavailable"
        }
    }

    /// Runs one fused chain on the Metal device and writes `dst` on success.
    ///
    /// The source is staged through an [`Image`] because the shared backend API
    /// owns its input; that copy is deliberate rather than aliasing caller
    /// memory into a device buffer pool.
    pub fn dispatch(
        fusion: &PixelStageFusion,
        width: u32,
        height: u32,
        src: &[u8],
        dst: &mut [u8],
    ) -> Result<(), ()> {
        if !host_supported() {
            return Err(());
        }
        let mut guard = slot().lock().map_err(|_| ())?;
        if guard.is_none() {
            *guard = Some(MetalComputeBackend::open().map_err(|_| ())?);
        }
        let backend = guard.as_mut().ok_or(())?;
        let input = Image::new(width, height, src.to_vec()).ok_or(())?;
        let (output, _receipt) = backend
            .dispatch_pixel_fusion(&input, fusion)
            .map_err(|_| ())?;
        if output.width != width
            || output.height != height
            || output.pixels.len() != dst.len()
        {
            return Err(());
        }
        dst.copy_from_slice(&output.pixels);
        Ok(())
    }

    // Reclaiming device memory is intentionally not attempted here: the
    // compiled pipeline and the MTLBuffer cache live in `metal_backend`'s
    // process-wide `MetalContext`, which does not expose a release entry point.
    // Memory pressure is honoured by shrinking the reject/tiling budget and by
    // the host suspending or cancelling work, not by a fake "trim" that would
    // leave the device cache untouched.
}

// ---------------------------------------------------------------------------
// Stage decoding and pixel execution
// ---------------------------------------------------------------------------

fn decode_stage(raw: &AuroraPixelStage) -> Result<PixelOp, AuroraStatus> {
    let invalid = Err(AuroraStatus::InvalidArgument);
    match raw.kind {
        AURORA_STAGE_BRIGHTNESS => Ok(PixelOp::Brightness { delta: raw.a }),
        AURORA_STAGE_WHITEN => Ok(PixelOp::Whiten { strength: raw.a }),
        AURORA_STAGE_ROSY => Ok(PixelOp::Rosy { strength: raw.a }),
        AURORA_STAGE_TEMPERATURE => Ok(PixelOp::Temperature {
            warmth: raw.a,
            tint: raw.b,
        }),
        AURORA_STAGE_SATURATION => Ok(PixelOp::Saturation { amount: raw.a }),
        AURORA_STAGE_LUT1D => {
            if raw.lut_ptr.is_null() || raw.lut_len < 768 {
                return invalid;
            }
            let bytes = unsafe { std::slice::from_raw_parts(raw.lut_ptr, 768) };
            let mut r = Box::new([0u8; 256]);
            let mut g = Box::new([0u8; 256]);
            let mut b = Box::new([0u8; 256]);
            r.copy_from_slice(&bytes[0..256]);
            g.copy_from_slice(&bytes[256..512]);
            b.copy_from_slice(&bytes[512..768]);
            Ok(PixelOp::Lut1D { r, g, b })
        }
        AURORA_STAGE_LUT3D => {
            let size = raw.lut_size as usize;
            if size < 2 || raw.lut_ptr.is_null() {
                return invalid;
            }
            let cells = size
                .checked_mul(size)
                .and_then(|v| v.checked_mul(size))
                .ok_or(AuroraStatus::InvalidArgument)?;
            let byte_len = cells
                .checked_mul(12)
                .ok_or(AuroraStatus::InvalidArgument)?;
            if raw.lut_len as usize != byte_len {
                return invalid;
            }
            let bytes = unsafe { std::slice::from_raw_parts(raw.lut_ptr, byte_len) };
            let mut table = Vec::with_capacity(cells);
            for chunk in bytes.chunks_exact(12) {
                let f = |at: usize| -> f32 {
                    f32::from_le_bytes([chunk[at], chunk[at + 1], chunk[at + 2], chunk[at + 3]])
                };
                table.push([f(0), f(4), f(8)]);
            }
            Ok(PixelOp::Lut3D { size, table })
        }
        _ => invalid,
    }
}

const CANCEL_CHECK_PIXELS: usize = 4096;

/// Byte-exact single-pass traversal. Cancellation is sampled at a bounded
/// cadence so a large frame can be stopped without waiting for completion.
fn run_fused(
    fusion: &PixelStageFusion,
    src: &[u8],
    dst: &mut [u8],
    cancel: Option<&CancelState>,
) -> Result<(), AuroraStatus> {
    if src.len() != dst.len() || src.len() % 4 != 0 {
        return Err(AuroraStatus::InvalidArgument);
    }
    let mut until_check = 0usize;
    for (in_px, out_px) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
        if until_check == 0 {
            if cancel.is_some_and(CancelState::is_cancelled) {
                return Err(AuroraStatus::Cancelled);
            }
            until_check = CANCEL_CHECK_PIXELS;
        }
        until_check -= 1;
        let mut px = [in_px[0], in_px[1], in_px[2], in_px[3]];
        for stage in fusion.stages() {
            px = stage.apply_pixel(px);
        }
        out_px.copy_from_slice(&px);
    }
    Ok(())
}

fn execute_rgba8(
    req: &AuroraFusionRequest,
    fusion: &PixelStageFusion,
    src: &[u8],
    dst: &mut [u8],
    cancel: Option<&CancelState>,
    budget: &AuroraBudget,
    mode: ExecutionMode,
    tiled: &mut bool,
) -> Result<(), AuroraStatus> {
    let full_staging = src
        .len()
        .checked_mul(2)
        .ok_or(AuroraStatus::BudgetExhausted)? as u64;
    if full_staging <= budget.max_staging_bytes {
        return run_fused(fusion, src, dst, cancel);
    }

    // Strict mode must fail explicitly rather than silently degrading.
    if mode == ExecutionMode::Strict {
        return Err(AuroraStatus::StrictRejected);
    }

    // AutoFallback: bounded-staging tiled traversal. Source and destination
    // remain caller-owned; only one row pair is treated as working staging.
    *tiled = true;
    let row_bytes = req.width as usize * 4;
    let row_pair = row_bytes
        .checked_mul(2)
        .ok_or(AuroraStatus::BudgetExhausted)?;
    let max_rows = (budget.max_staging_bytes as usize / row_pair).max(1);
    let height = req.height as usize;
    let mut y = 0usize;
    while y < height {
        let rows = max_rows.min(height - y);
        let offset = y * row_bytes;
        let len = rows * row_bytes;
        run_fused(
            fusion,
            &src[offset..offset + len],
            &mut dst[offset..offset + len],
            cancel,
        )?;
        y += rows;
    }
    Ok(())
}

fn store_receipt(session: &Session, receipt: AuroraReceipt) {
    if let Ok(mut state) = session.state.lock() {
        state.last_receipt = receipt;
    }
}

/// Records that pixels actually ran on `backend`. A previously rejected plan
/// leaves `selected_backend` at -1; the first real execution then becomes the
/// CPU baseline so the info never reads "nothing selected, something ran".
fn record_execution(session: &Session, backend: AuroraBackend) {
    if let Ok(mut state) = session.state.lock() {
        let strict = u32::from(state.mode == ExecutionMode::Strict);
        let info = &mut state.last_dispatch;
        info.strict = strict;
        if info.selected_backend < 0 {
            info.requested_backend = AURORA_BACKEND_AUTO;
            info.selected_backend = backend.code();
            info.reason = AuroraDispatchReason::CpuReferenceBaseline.code();
            info.fallback_used = 0;
        }
        info.executed_backend = backend.code();
    }
}

/// Records that an AutoFallback device miss degraded to the CPU reference. The
/// plan is rewritten to CPU and the reason kept visible, so telemetry never
/// reads "Metal selected" after a CPU pass. `executed_backend` deliberately
/// stays -1 until the CPU pass actually completes.
fn record_fallback_plan(session: &Session, reason: AuroraDispatchReason) {
    if let Ok(mut state) = session.state.lock() {
        let strict = u32::from(state.mode == ExecutionMode::Strict);
        let info = &mut state.last_dispatch;
        info.selected_backend = AuroraBackend::Cpu.code();
        info.executed_backend = -1;
        info.reason = reason.code();
        info.fallback_used = 1;
        info.strict = strict;
    }
}

/// Records that a planned dispatch was refused by the Strict contract.
/// Nothing ran (`executed_backend` stays -1), but the plan itself is kept: the
/// next frame re-evaluates it, so a Strict session keeps refusing instead of
/// silently falling through to the CPU reference and can recover if the device
/// or the thermal/memory policy becomes usable again.
fn record_execution_refusal(session: &Session, reason: AuroraDispatchReason) {
    if let Ok(mut state) = session.state.lock() {
        let strict = u32::from(state.mode == ExecutionMode::Strict);
        let info = &mut state.last_dispatch;
        info.executed_backend = -1;
        info.reason = reason.code();
        info.fallback_used = 0;
        info.strict = strict;
    }
}

/// Whether a Strict frame must refuse before any CPU pixel runs.
///
/// The recorded plan is the host's hardware intent. In Strict mode the CPU
/// reference may only run when it *is* the plan: the declared baseline (no
/// plan made yet, or no accelerator declared) or an explicit CPU request. A
/// rejected plan, an AutoFallback record already rewritten to CPU, and a
/// Vulkan/QNN/NNRT plan (no device executor in this bridge) are refused here
/// rather than quietly executed on the CPU.
///
/// A Metal plan always returns `None`: the device attempt below owns that
/// decision, so a transient failure recorded on a previous frame is retried
/// instead of being frozen into an early refusal.
fn strict_plan_refusal(
    selected: i32,
    reason: AuroraDispatchReason,
    fallback_used: bool,
) -> Option<AuroraDispatchReason> {
    match AuroraBackend::from_i32(selected) {
        // The Metal attempt below distinguishes unavailable from staging-blocked
        // and keeps the plan so the next frame can retry the device.
        Some(AuroraBackend::Metal) => None,
        // CPU is the plan, but only an explicit/baseline one is honourable: a
        // rejection or a fallback rewrite means a hardware request was not
        // satisfied.
        Some(AuroraBackend::Cpu) => {
            if reason.is_rejection() {
                Some(reason)
            } else if fallback_used {
                let rejection = reason.as_rejection();
                Some(if rejection.is_rejection() {
                    rejection
                } else {
                    AuroraDispatchReason::RejectedUnavailable
                })
            } else {
                None
            }
        }
        // Declared accelerator without a device executor in this bridge.
        Some(_) => Some(if reason.is_rejection() {
            reason
        } else {
            AuroraDispatchReason::RejectedUnavailable
        }),
        // `-1`: a refused plan keeps its rejection; a pristine baseline is the
        // declared CPU reference, not a silent fallback.
        None => {
            if reason.is_rejection() {
                Some(reason)
            } else {
                None
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Exported C ABI
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn aurora_session_create(mode: c_int, out_handle: *mut u64) -> i32 {
    guard(
        || {
            if out_handle.is_null() {
                return AuroraStatus::NullPointer.code();
            }
            let Some(mode) = parse_mode(mode) else {
                return AuroraStatus::InvalidArgument.code();
            };
            let base = ResourceBudget::conservative_mobile();
            let initial = recompute_budget(
                &base,
                AuroraThermalState::Nominal,
                AuroraMemoryPressure::Normal,
            );
            let mut dispatch = AuroraDispatchInfo::baseline();
            dispatch.strict = u32::from(mode == ExecutionMode::Strict);
            let session = Arc::new(Session {
                base,
                state: Mutex::new(SessionState {
                    mode,
                    thermal: AuroraThermalState::Nominal,
                    pressure: AuroraMemoryPressure::Normal,
                    budget: initial,
                    last_receipt: AuroraReceipt::default(),
                    available: AURORA_BACKEND_CPU_BIT,
                    last_dispatch: dispatch,
                }),
            });
            let mut reg = match registry().lock() {
                Ok(guard) => guard,
                Err(_) => return AuroraStatus::Internal.code(),
            };
            let handle = reg.next_handle;
            reg.next_handle = reg.next_handle.wrapping_add(1);
            reg.sessions.insert(handle, session);
            unsafe { *out_handle = handle };
            AuroraStatus::Ok.code()
        },
        AuroraStatus::Panic.code(),
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn aurora_session_destroy(handle: u64) -> i32 {
    guard(
        || {
            let mut reg = match registry().lock() {
                Ok(guard) => guard,
                Err(_) => return AuroraStatus::Internal.code(),
            };
            if reg.sessions.remove(&handle).is_some() {
                AuroraStatus::Ok.code()
            } else {
                AuroraStatus::InvalidHandle.code()
            }
        },
        AuroraStatus::Panic.code(),
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn aurora_session_set_mode(handle: u64, mode: c_int) -> i32 {
    guard(
        || {
            let Some(mode) = parse_mode(mode) else {
                return AuroraStatus::InvalidArgument.code();
            };
            let session = match get_session(handle) {
                Ok(s) => s,
                Err(code) => return code.code(),
            };
            match session.state.lock() {
                Ok(mut state) => {
                    state.mode = mode;
                    state.last_dispatch.strict = u32::from(mode == ExecutionMode::Strict);
                    AuroraStatus::Ok.code()
                }
                Err(_) => AuroraStatus::Internal.code(),
            }
        },
        AuroraStatus::Panic.code(),
    )
}

/// Declares whether the host can actually use `backend`. This is a
/// caller-reported capability, never an OS-name inference. CPU is the
/// reference baseline and cannot be undeclared.
#[unsafe(no_mangle)]
pub extern "C" fn aurora_portrait_declare_backend(
    handle: u64,
    backend: c_int,
    available: u32,
) -> i32 {
    guard(
        || {
            let Some(backend) = AuroraBackend::from_i32(backend) else {
                return AuroraStatus::InvalidArgument.code();
            };
            if available > 1 {
                return AuroraStatus::InvalidArgument.code();
            }
            if !backend.is_accelerator() && available == 0 {
                return AuroraStatus::InvalidArgument.code();
            }
            let session = match get_session(handle) {
                Ok(s) => s,
                Err(code) => return code.code(),
            };
            match session.state.lock() {
                Ok(mut state) => {
                    if available == 1 {
                        state.available |= backend.bit();
                    } else {
                        state.available &= !backend.bit();
                    }
                    state.available |= AURORA_BACKEND_CPU_BIT;
                    AuroraStatus::Ok.code()
                }
                Err(_) => AuroraStatus::Internal.code(),
            }
        },
        AuroraStatus::Panic.code(),
    )
}

/// Plans the dispatch target for the next frame.
///
/// `preferred_backend` is an `AURORA_BACKEND_*` code or `AURORA_BACKEND_AUTO`.
/// `mode` is `AURORA_MODE_STRICT`, `AURORA_MODE_AUTO_FALLBACK`, or
/// `AURORA_MODE_SESSION_DEFAULT` to reuse the session's mode.
///
/// On rejection `*out_backend_code` is set to -1 and
/// `AURORA_STATUS_STRICT_REJECTED` is returned; the reason is available from
/// [`aurora_portrait_last_dispatch_info`]. This function never executes
/// pixels.
#[unsafe(no_mangle)]
pub extern "C" fn aurora_portrait_select_backend(
    handle: u64,
    preferred_backend: c_int,
    mode: c_int,
    out_backend_code: *mut c_int,
) -> i32 {
    guard(
        || {
            if out_backend_code.is_null() {
                return AuroraStatus::NullPointer.code();
            }
            let requested_mode = if mode == AURORA_MODE_SESSION_DEFAULT {
                None
            } else {
                match parse_mode(mode) {
                    Some(mode) => Some(mode),
                    None => return AuroraStatus::ModeUnsupported.code(),
                }
            };
            let requested = if preferred_backend == AURORA_BACKEND_AUTO {
                None
            } else {
                match AuroraBackend::from_i32(preferred_backend) {
                    Some(backend) => Some(backend),
                    None => return AuroraStatus::InvalidArgument.code(),
                }
            };
            let session = match get_session(handle) {
                Ok(s) => s,
                Err(code) => return code.code(),
            };
            match session.state.lock() {
                Ok(mut state) => {
                    let mode = requested_mode.unwrap_or(state.mode);
                    let plan = plan_backend(
                        requested,
                        mode,
                        state.thermal,
                        state.pressure,
                        state.available,
                    );
                    state.last_dispatch.requested_backend = preferred_backend;
                    state.last_dispatch.selected_backend = if plan.rejected {
                        -1
                    } else {
                        plan.backend.code()
                    };
                    state.last_dispatch.executed_backend = -1;
                    state.last_dispatch.reason = plan.reason.code();
                    state.last_dispatch.fallback_used = u32::from(plan.fallback);
                    state.last_dispatch.strict = u32::from(mode == ExecutionMode::Strict);
                    let selected = state.last_dispatch.selected_backend;
                    unsafe { *out_backend_code = selected };
                    if plan.rejected {
                        AuroraStatus::StrictRejected.code()
                    } else {
                        AuroraStatus::Ok.code()
                    }
                }
                Err(_) => AuroraStatus::Internal.code(),
            }
        },
        AuroraStatus::Panic.code(),
    )
}

/// Reports the last dispatch plan merged with live thermal/memory/budget state.
#[unsafe(no_mangle)]
pub extern "C" fn aurora_portrait_last_dispatch_info(
    handle: u64,
    out_info: *mut AuroraDispatchInfo,
) -> i32 {
    guard(
        || {
            if out_info.is_null() {
                return AuroraStatus::NullPointer.code();
            }
            let session = match get_session(handle) {
                Ok(s) => s,
                Err(code) => return code.code(),
            };
            match session.state.lock() {
                Ok(state) => {
                    unsafe { *out_info = refresh_dispatch_info(&state) };
                    AuroraStatus::Ok.code()
                }
                Err(_) => AuroraStatus::Internal.code(),
            }
        },
        AuroraStatus::Panic.code(),
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn aurora_cancel_token_create(out_token: *mut u64) -> i32 {
    guard(
        || {
            if out_token.is_null() {
                return AuroraStatus::NullPointer.code();
            }
            let token = Arc::new(CancelState {
                cancelled: AtomicBool::new(false),
            });
            let mut reg = match registry().lock() {
                Ok(guard) => guard,
                Err(_) => return AuroraStatus::Internal.code(),
            };
            let id = reg.next_token;
            reg.next_token = reg.next_token.wrapping_add(1);
            reg.tokens.insert(id, token);
            unsafe { *out_token = id };
            AuroraStatus::Ok.code()
        },
        AuroraStatus::Panic.code(),
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn aurora_cancel_token_cancel(token: u64) -> i32 {
    guard(
        || match get_token(token) {
            Ok(state) => {
                state.cancelled.store(true, Ordering::SeqCst);
                AuroraStatus::Ok.code()
            }
            Err(code) => code.code(),
        },
        AuroraStatus::Panic.code(),
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn aurora_cancel_token_is_cancelled(token: u64, out_flag: *mut u32) -> i32 {
    guard(
        || {
            if out_flag.is_null() {
                return AuroraStatus::NullPointer.code();
            }
            match get_token(token) {
                Ok(state) => {
                    unsafe { *out_flag = u32::from(state.is_cancelled()) };
                    AuroraStatus::Ok.code()
                }
                Err(code) => code.code(),
            }
        },
        AuroraStatus::Panic.code(),
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn aurora_cancel_token_destroy(token: u64) -> i32 {
    guard(
        || {
            let mut reg = match registry().lock() {
                Ok(guard) => guard,
                Err(_) => return AuroraStatus::Internal.code(),
            };
            if reg.tokens.remove(&token).is_some() {
                AuroraStatus::Ok.code()
            } else {
                AuroraStatus::InvalidHandle.code()
            }
        },
        AuroraStatus::Panic.code(),
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn aurora_notify_thermal_state(handle: u64, state: c_int) -> i32 {
    guard(
        || {
            let Some(thermal) = AuroraThermalState::from_i32(state) else {
                return AuroraStatus::InvalidArgument.code();
            };
            let session = match get_session(handle) {
                Ok(s) => s,
                Err(code) => return code.code(),
            };
            match session.state.lock() {
                Ok(mut inner) => {
                    inner.thermal = thermal;
                    // Heat gates the plan and shrinks the budget; the device
                    // buffer cache itself is owned by `metal_backend` and is
                    // not released from this ABI.
                    inner.budget = recompute_budget(&session.base, thermal, inner.pressure);
                    AuroraStatus::Ok.code()
                }
                Err(_) => AuroraStatus::Internal.code(),
            }
        },
        AuroraStatus::Panic.code(),
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn aurora_notify_memory_pressure(handle: u64, pressure: c_int) -> i32 {
    guard(
        || {
            let Some(pressure) = AuroraMemoryPressure::from_i32(pressure) else {
                return AuroraStatus::InvalidArgument.code();
            };
            let session = match get_session(handle) {
                Ok(s) => s,
                Err(code) => return code.code(),
            };
            match session.state.lock() {
                Ok(mut inner) => {
                    inner.pressure = pressure;
                    // Pressure shrinks the staging budget, which is what blocks
                    // or degrades the next device frame; the host is also
                    // expected to release its own buffers.
                    inner.budget = recompute_budget(&session.base, inner.thermal, pressure);
                    AuroraStatus::Ok.code()
                }
                Err(_) => AuroraStatus::Internal.code(),
            }
        },
        AuroraStatus::Panic.code(),
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn aurora_budget_snapshot(handle: u64, out_budget: *mut AuroraBudget) -> i32 {
    guard(
        || {
            let session = match get_session(handle) {
                Ok(s) => s,
                Err(code) => return code.code(),
            };
            if out_budget.is_null() {
                return AuroraStatus::NullPointer.code();
            }
            match session.state.lock() {
                Ok(inner) => {
                    unsafe { *out_budget = inner.budget };
                    AuroraStatus::Ok.code()
                }
                Err(_) => AuroraStatus::Internal.code(),
            }
        },
        AuroraStatus::Panic.code(),
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn aurora_last_receipt(handle: u64, out_receipt: *mut AuroraReceipt) -> i32 {
    guard(
        || {
            if out_receipt.is_null() {
                return AuroraStatus::NullPointer.code();
            }
            let session = match get_session(handle) {
                Ok(s) => s,
                Err(code) => return code.code(),
            };
            match session.state.lock() {
                Ok(inner) => {
                    unsafe { *out_receipt = inner.last_receipt };
                    AuroraStatus::Ok.code()
                }
                Err(_) => AuroraStatus::Internal.code(),
            }
        },
        AuroraStatus::Panic.code(),
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn aurora_capabilities_json(
    handle: u64,
    out_json: *mut c_char,
    capacity: usize,
    out_len: *mut usize,
) -> i32 {
    guard(
        || {
            let session = match get_session(handle) {
                Ok(s) => s,
                Err(code) => return code.code(),
            };
            let json = match session.state.lock() {
                Ok(inner) => capability_json(&inner),
                Err(_) => return AuroraStatus::Internal.code(),
            };
            let needed = json.len().saturating_add(1);
            if !out_len.is_null() {
                unsafe { *out_len = needed };
            }
            if out_json.is_null() || capacity < needed {
                return AuroraStatus::BufferTooSmall.code();
            }
            unsafe {
                ptr::copy_nonoverlapping(json.as_ptr() as *const c_char, out_json, json.len());
                *out_json.add(json.len()) = 0;
            }
            AuroraStatus::Ok.code()
        },
        AuroraStatus::Panic.code(),
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn aurora_process_rgba8(
    handle: u64,
    request: *const AuroraFusionRequest,
    src_rgba8: *const u8,
    dst_rgba8: *mut u8,
) -> i32 {
    guard(
        || {
            boundary_probe();

            if request.is_null() || src_rgba8.is_null() || dst_rgba8.is_null() {
                return AuroraStatus::NullPointer.code();
            }
            let req = unsafe { *request };
            if req.width == 0 || req.height == 0 || req.stage_count > AURORA_MAX_STAGES {
                return AuroraStatus::InvalidArgument.code();
            }
            if req.stage_count > 0 && req.stages.is_null() {
                return AuroraStatus::NullPointer.code();
            }
            let pixel_count = match (req.width as usize).checked_mul(req.height as usize) {
                Some(v) => v,
                None => return AuroraStatus::InvalidArgument.code(),
            };
            let byte_len = match pixel_count.checked_mul(4) {
                Some(v) => v,
                None => return AuroraStatus::InvalidArgument.code(),
            };

            let session = match get_session(handle) {
                Ok(s) => s,
                Err(code) => return code.code(),
            };
            // The recorded plan carries the host's hardware intent: which
            // backend was selected, why, and whether the selection was a
            // fallback. Strict mode consults it below before the CPU reference
            // may run.
            let (
                mode,
                budget,
                selected_backend,
                planned_reason,
                planned_fallback,
                metal_declared,
            ) = match session.state.lock() {
                Ok(inner) => {
                    let mode = if req.mode == AURORA_MODE_SESSION_DEFAULT {
                        inner.mode
                    } else {
                        match parse_mode(req.mode) {
                            Some(m) => m,
                            None => return AuroraStatus::ModeUnsupported.code(),
                        }
                    };
                    let reason = AuroraDispatchReason::from_i32(inner.last_dispatch.reason)
                        .unwrap_or(AuroraDispatchReason::CpuReferenceBaseline);
                    (
                        mode,
                        inner.budget,
                        inner.last_dispatch.selected_backend,
                        reason,
                        inner.last_dispatch.fallback_used != 0,
                        inner.available & AuroraBackend::Metal.bit() != 0,
                    )
                }
                Err(_) => return AuroraStatus::Internal.code(),
            };

            let cancel = if req.cancel_token == 0 {
                None
            } else {
                match get_token(req.cancel_token) {
                    Ok(token) => Some(token),
                    Err(code) => return code.code(),
                }
            };

            let mut ops = Vec::with_capacity(req.stage_count as usize);
            for index in 0..req.stage_count as usize {
                let raw = unsafe { *req.stages.add(index) };
                match decode_stage(&raw) {
                    Ok(op) => ops.push(op),
                    Err(code) => return code.code(),
                }
            }
            let fusion = match PixelStageFusion::from_stages(ops) {
                Ok(fusion) => fusion,
                Err(_) => return AuroraStatus::InvalidArgument.code(),
            };

            let src = unsafe { std::slice::from_raw_parts(src_rgba8, byte_len) };
            let dst = unsafe { std::slice::from_raw_parts_mut(dst_rgba8, byte_len) };

            // `Some(declared)` means the recorded plan selected Metal; the
            // bool says whether the host still declares it.
            let metal_plan = if selected_backend == AuroraBackend::Metal.code() {
                Some(metal_declared)
            } else {
                None
            };

            // An empty chain is a passthrough copy, so there is no device work
            // to schedule even when the plan named Metal.
            let metal_plan = metal_plan.filter(|_| !fusion.is_empty());

            // Strict must never substitute the CPU reference for a hardware
            // plan it cannot satisfy: a rejected plan, an AutoFallback record
            // rewritten to CPU, and a Vulkan/QNN/NNRT plan (no device executor
            // in this bridge) are refused here instead of falling through to
            // the CPU path below. A Metal plan continues into the device
            // attempt, which applies its own Strict refusal.
            if mode == ExecutionMode::Strict {
                if let Some(reason) =
                    strict_plan_refusal(selected_backend, planned_reason, planned_fallback)
                {
                    record_execution_refusal(&session, reason);
                    let receipt = AuroraReceipt {
                        fused_stages: fusion.len() as u32,
                        pixel_count: pixel_count as u64,
                        memory_passes: 1,
                        tiled_fallback: 0,
                        backend: 0,
                        status_code: AuroraStatus::StrictRejected.code(),
                        reserved: 0,
                    };
                    store_receipt(&session, receipt);
                    return AuroraStatus::StrictRejected.code();
                }
            }

            // A Metal plan runs on the real device executor. Every other plan
            // (CPU, and Vulkan/QNN/NNRT which have no executor here) stays on
            // the CPU reference below in AutoFallback mode.
            if let Some(declared) = metal_plan {
                let staging_needed = (byte_len as u64).saturating_mul(2);
                let staging_blocked = staging_needed > budget.max_staging_bytes
                    || staging_needed > budget.max_vram_bytes;
                let cancelled =
                    cancel.as_deref().is_some_and(CancelState::is_cancelled);
                let attempt = if cancelled {
                    MetalAttempt::Cancelled
                } else if staging_blocked {
                    MetalAttempt::StagingBlocked
                } else if !declared {
                    MetalAttempt::Unavailable
                } else if metal_exec::dispatch(&fusion, req.width, req.height, src, dst).is_ok()
                {
                    MetalAttempt::Executed
                } else {
                    MetalAttempt::Unavailable
                };

                match attempt {
                    MetalAttempt::Executed => {
                        let receipt = AuroraReceipt {
                            fused_stages: fusion.len() as u32,
                            pixel_count: pixel_count as u64,
                            memory_passes: 1,
                            tiled_fallback: 0,
                            backend: AuroraBackend::Metal.code() as u32,
                            status_code: AuroraStatus::Ok.code(),
                            reserved: 0,
                        };
                        record_execution(&session, AuroraBackend::Metal);
                        store_receipt(&session, receipt);
                        return AuroraStatus::Ok.code();
                    }
                    MetalAttempt::Cancelled => {
                        let receipt = AuroraReceipt {
                            fused_stages: fusion.len() as u32,
                            pixel_count: pixel_count as u64,
                            memory_passes: 1,
                            tiled_fallback: 0,
                            backend: 0,
                            status_code: AuroraStatus::Cancelled.code(),
                            reserved: 0,
                        };
                        store_receipt(&session, receipt);
                        return AuroraStatus::Cancelled.code();
                    }
                    MetalAttempt::Unavailable | MetalAttempt::StagingBlocked => {
                        let blocked = attempt == MetalAttempt::StagingBlocked;
                        if mode == ExecutionMode::Strict {
                            let reason = if blocked {
                                AuroraDispatchReason::RejectedMemory
                            } else {
                                AuroraDispatchReason::RejectedUnavailable
                            };
                            record_execution_refusal(&session, reason);
                            let receipt = AuroraReceipt {
                                fused_stages: fusion.len() as u32,
                                pixel_count: pixel_count as u64,
                                memory_passes: 1,
                                tiled_fallback: 0,
                                backend: 0,
                                status_code: AuroraStatus::StrictRejected.code(),
                                reserved: 0,
                            };
                            store_receipt(&session, receipt);
                            return AuroraStatus::StrictRejected.code();
                        }
                        let reason = if blocked {
                            AuroraDispatchReason::FallbackMemory
                        } else {
                            AuroraDispatchReason::FallbackUnavailable
                        };
                        record_fallback_plan(&session, reason);
                        // AutoFallback: fall through to the CPU reference.
                    }
                }
            }

            let mut tiled = false;
            let outcome = execute_rgba8(
                &req,
                &fusion,
                src,
                dst,
                cancel.as_deref(),
                &budget,
                mode,
                &mut tiled,
            );
            let mut receipt = AuroraReceipt {
                fused_stages: fusion.len() as u32,
                pixel_count: pixel_count as u64,
                memory_passes: 1,
                tiled_fallback: u32::from(tiled),
                backend: 0,
                status_code: AuroraStatus::Ok.code(),
                reserved: 0,
            };
            match outcome {
                Ok(()) => {
                    // CPU reference completion: the planned CPU path, or an
                    // AutoFallback after a Metal miss. Vulkan/QNN/NNRT plans
                    // reach it only in AutoFallback because no device executor
                    // is wired for them; Strict refused them above.
                    //
                    // A rejection recorded by an earlier Strict frame is a
                    // fallback on this AutoFallback pass: record why before the
                    // CPU execution is stamped, so the info never reads
                    // "rejected" over pixels that actually ran.
                    if mode == ExecutionMode::AutoFallback && planned_reason.is_rejection() {
                        record_fallback_plan(&session, planned_reason.as_fallback());
                    }
                    record_execution(&session, AuroraBackend::Cpu);
                    store_receipt(&session, receipt);
                    AuroraStatus::Ok.code()
                }
                Err(code) => {
                    receipt.status_code = code.code();
                    store_receipt(&session, receipt);
                    code.code()
                }
            }
        },
        AuroraStatus::Panic.code(),
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn aurora_status_name(code: c_int) -> *const c_char {
    guard(
        || {
            let name: &'static [u8] = match code {
                c if c == AuroraStatus::Ok.code() => b"OK\0",
                c if c == AuroraStatus::NullPointer.code() => b"NULL_POINTER\0",
                c if c == AuroraStatus::InvalidHandle.code() => b"INVALID_HANDLE\0",
                c if c == AuroraStatus::InvalidArgument.code() => b"INVALID_ARGUMENT\0",
                c if c == AuroraStatus::BufferTooSmall.code() => b"BUFFER_TOO_SMALL\0",
                c if c == AuroraStatus::StrictRejected.code() => b"STRICT_REJECTED\0",
                c if c == AuroraStatus::Cancelled.code() => b"CANCELLED\0",
                c if c == AuroraStatus::ModeUnsupported.code() => b"MODE_UNSUPPORTED\0",
                c if c == AuroraStatus::Panic.code() => b"PANIC\0",
                c if c == AuroraStatus::Internal.code() => b"INTERNAL\0",
                c if c == AuroraStatus::BudgetExhausted.code() => b"BUDGET_EXHAUSTED\0",
                _ => b"UNKNOWN\0",
            };
            name.as_ptr() as *const c_char
        },
        b"UNKNOWN\0".as_ptr() as *const c_char,
    )
}

// ---------------------------------------------------------------------------
// Host verification (synthetic only; no real device is probed)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    fn brightness(delta: f32) -> AuroraPixelStage {
        AuroraPixelStage {
            kind: AURORA_STAGE_BRIGHTNESS,
            a: delta,
            b: 0.0,
            lut_ptr: ptr::null(),
            lut_len: 0,
            lut_size: 0,
            reserved: 0,
        }
    }

    fn request(width: u32, height: u32, stage: *const AuroraPixelStage) -> AuroraFusionRequest {
        AuroraFusionRequest {
            width,
            height,
            stage_count: 1,
            stages: stage,
            cancel_token: 0,
            mode: AURORA_MODE_SESSION_DEFAULT,
            reserved: 0,
        }
    }

    fn budget(handle: u64) -> AuroraBudget {
        let mut out = AuroraBudget::default();
        assert_eq!(
            aurora_budget_snapshot(handle, &mut out),
            AuroraStatus::Ok.code()
        );
        out
    }

    #[test]
    fn create_destroy_and_invalid_handles() {
        let mut handle = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_STRICT, ptr::null_mut()),
            AuroraStatus::NullPointer.code()
        );
        assert_eq!(
            aurora_session_create(99, &mut handle),
            AuroraStatus::InvalidArgument.code()
        );
        assert_eq!(
            aurora_session_create(AURORA_MODE_STRICT, &mut handle),
            AuroraStatus::Ok.code()
        );
        assert_ne!(handle, 0);
        assert_eq!(aurora_session_destroy(handle), AuroraStatus::Ok.code());
        assert_eq!(
            aurora_session_destroy(handle),
            AuroraStatus::InvalidHandle.code()
        );
        assert_eq!(
            aurora_budget_snapshot(handle, ptr::null_mut()),
            AuroraStatus::InvalidHandle.code()
        );
        assert_eq!(
            aurora_session_destroy(u64::MAX),
            AuroraStatus::InvalidHandle.code()
        );
    }

    #[test]
    fn strict_mode_rejects_while_auto_fallback_uses_bounded_tiling() {
        let mut strict = 0u64;
        let mut auto = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_STRICT, &mut strict),
            AuroraStatus::Ok.code()
        );
        assert_eq!(
            aurora_session_create(AURORA_MODE_AUTO_FALLBACK, &mut auto),
            AuroraStatus::Ok.code()
        );

        let nominal = budget(strict);
        assert_eq!(
            aurora_notify_memory_pressure(strict, AuroraMemoryPressure::Critical as i32),
            AuroraStatus::Ok.code()
        );
        let tight = budget(strict);
        assert!(tight.max_staging_bytes < nominal.max_staging_bytes);
        assert_eq!(
            aurora_notify_thermal_state(strict, AuroraThermalState::Critical as i32),
            AuroraStatus::Ok.code()
        );
        let cooled = budget(strict);
        assert!(cooled.max_threads_per_group < nominal.max_threads_per_group);
        assert_eq!(
            aurora_notify_memory_pressure(strict, AuroraMemoryPressure::Normal as i32),
            AuroraStatus::Ok.code()
        );
        assert_eq!(budget(strict).max_staging_bytes, nominal.max_staging_bytes);

        // 1024x1024 RGBA8 needs 8 MiB of full-frame staging; the critical
        // pressure cap is 5% of the 64 MiB mobile budget (3.2 MiB).
        assert_eq!(
            aurora_notify_memory_pressure(strict, AuroraMemoryPressure::Critical as i32),
            AuroraStatus::Ok.code()
        );
        assert_eq!(
            aurora_notify_memory_pressure(auto, AuroraMemoryPressure::Critical as i32),
            AuroraStatus::Ok.code()
        );

        let stage = brightness(0.05);
        let req = request(1024, 1024, &stage);
        let src = vec![64u8; 1024 * 1024 * 4];
        let mut strict_dst = vec![0u8; src.len()];
        let mut auto_dst = vec![0u8; src.len()];

        assert_eq!(
            aurora_process_rgba8(strict, &req, src.as_ptr(), strict_dst.as_mut_ptr()),
            AuroraStatus::StrictRejected.code()
        );
        assert_eq!(
            aurora_process_rgba8(auto, &req, src.as_ptr(), auto_dst.as_mut_ptr()),
            AuroraStatus::Ok.code()
        );

        let mut receipt = AuroraReceipt::default();
        assert_eq!(
            aurora_last_receipt(auto, &mut receipt),
            AuroraStatus::Ok.code()
        );
        assert_eq!(receipt.tiled_fallback, 1);
        assert_eq!(receipt.pixel_count, 1024 * 1024);
        assert_eq!(receipt.fused_stages, 1);
        assert_eq!(receipt.memory_passes, 1);

        let mut strict_receipt = AuroraReceipt::default();
        assert_eq!(
            aurora_last_receipt(strict, &mut strict_receipt),
            AuroraStatus::Ok.code()
        );
        assert_eq!(strict_receipt.status_code, AuroraStatus::StrictRejected.code());

        aurora_session_destroy(strict);
        aurora_session_destroy(auto);
    }

    #[test]
    fn cancel_token_stops_dispatch_and_reports_state() {
        let mut session = 0u64;
        let mut token = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_AUTO_FALLBACK, &mut session),
            AuroraStatus::Ok.code()
        );
        assert_eq!(aurora_cancel_token_create(&mut token), AuroraStatus::Ok.code());
        assert_eq!(aurora_cancel_token_cancel(token), AuroraStatus::Ok.code());
        assert_eq!(aurora_cancel_token_cancel(token), AuroraStatus::Ok.code());
        let mut flag = 0u32;
        assert_eq!(
            aurora_cancel_token_is_cancelled(token, &mut flag),
            AuroraStatus::Ok.code()
        );
        assert_eq!(flag, 1);
        assert_eq!(
            aurora_cancel_token_is_cancelled(u64::MAX, &mut flag),
            AuroraStatus::InvalidHandle.code()
        );

        let stage = brightness(0.1);
        let mut req = request(16, 16, &stage);
        req.cancel_token = token;
        let src = vec![10u8; 16 * 16 * 4];
        let mut dst = vec![0u8; src.len()];
        assert_eq!(
            aurora_process_rgba8(session, &req, src.as_ptr(), dst.as_mut_ptr()),
            AuroraStatus::Cancelled.code()
        );
        assert!(dst.iter().all(|&v| v == 0), "cancelled dispatch must not write pixels");

        req.cancel_token = u64::MAX;
        assert_eq!(
            aurora_process_rgba8(session, &req, src.as_ptr(), dst.as_mut_ptr()),
            AuroraStatus::InvalidHandle.code()
        );

        assert_eq!(aurora_cancel_token_destroy(token), AuroraStatus::Ok.code());
        assert_eq!(
            aurora_cancel_token_destroy(token),
            AuroraStatus::InvalidHandle.code()
        );
        aurora_session_destroy(session);
    }

    #[test]
    fn concurrent_calls_share_handles_safely() {
        let mut session = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_AUTO_FALLBACK, &mut session),
            AuroraStatus::Ok.code()
        );

        let threads: Vec<_> = (0..8u8)
            .map(|seed| {
                let handle = session;
                thread::spawn(move || {
                    let stage = brightness(seed as f32 / 100.0);
                    let req = request(32, 32, &stage);
                    let src = vec![seed; 32 * 32 * 4];
                    let mut dst = vec![0u8; src.len()];
                    let code = aurora_process_rgba8(handle, &req, src.as_ptr(), dst.as_mut_ptr());
                    assert_eq!(code, AuroraStatus::Ok.code());
                    let op = PixelOp::Brightness {
                        delta: seed as f32 / 100.0,
                    };
                    let expected = op.apply_pixel([seed, seed, seed, seed]);
                    assert_eq!(&dst[0..4], &expected);
                })
            })
            .collect();
        for worker in threads {
            worker.join().expect("worker thread must not panic");
        }
        aurora_session_destroy(session);
    }

    #[test]
    fn panic_never_unwinds_across_the_abi() {
        let mut session = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_STRICT, &mut session),
            AuroraStatus::Ok.code()
        );
        let stage = brightness(0.0);
        let req = request(4, 4, &stage);
        let src = vec![0u8; 64];
        let mut dst = vec![0u8; 64];

        FORCE_PANIC.store(true, Ordering::SeqCst);
        let code = aurora_process_rgba8(session, &req, src.as_ptr(), dst.as_mut_ptr());
        FORCE_PANIC.store(false, Ordering::SeqCst);
        assert_eq!(code, AuroraStatus::Panic.code());
        // The session registry remains usable after a contained panic.
        assert_eq!(
            aurora_process_rgba8(session, &req, src.as_ptr(), dst.as_mut_ptr()),
            AuroraStatus::Ok.code()
        );
        aurora_session_destroy(session);
    }

    #[test]
    fn capability_json_reports_budget_and_states() {
        let mut session = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_STRICT, &mut session),
            AuroraStatus::Ok.code()
        );
        let mut len = 0usize;
        assert_eq!(
            aurora_capabilities_json(session, ptr::null_mut(), 0, &mut len),
            AuroraStatus::BufferTooSmall.code()
        );
        assert!(len > 64);
        let mut buffer = vec![0u8; len];
        assert_eq!(
            aurora_capabilities_json(
                session,
                buffer.as_mut_ptr() as *mut c_char,
                buffer.len(),
                &mut len
            ),
            AuroraStatus::Ok.code()
        );
        let text = std::ffi::CStr::from_bytes_with_nul(&buffer)
            .expect("NUL-terminated capability JSON")
            .to_str()
            .expect("ASCII JSON")
            .to_string();
        assert!(text.contains("\"abi\":\"aurora-portrait-ffi/1\""));
        assert!(text.contains("\"mode\":\"strict\""));
        assert!(text.contains("\"thermal\":\"nominal\""));
        assert!(text.contains("\"max_staging_bytes\":"));
        assert!(text.contains("\"pixel_status\":\"DESIGNED\""));

        assert_eq!(
            aurora_capabilities_json(u64::MAX, ptr::null_mut(), 0, &mut len),
            AuroraStatus::InvalidHandle.code()
        );
        aurora_session_destroy(session);
    }

    #[test]
    fn lut_stage_decoding_matches_reference_pipeline() {
        let mut session = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_STRICT, &mut session),
            AuroraStatus::Ok.code()
        );
        let mut lut = vec![0u8; 768];
        for (index, byte) in lut.iter_mut().enumerate() {
            *byte = (index % 256) as u8;
        }
        let stage = AuroraPixelStage {
            kind: AURORA_STAGE_LUT1D,
            a: 0.0,
            b: 0.0,
            lut_ptr: lut.as_ptr(),
            lut_len: lut.len() as u32,
            lut_size: 0,
            reserved: 0,
        };
        let req = request(4, 4, &stage);
        let src = vec![17u8; 64];
        let mut dst = vec![0u8; 64];
        assert_eq!(
            aurora_process_rgba8(session, &req, src.as_ptr(), dst.as_mut_ptr()),
            AuroraStatus::Ok.code()
        );
        let mut g = Box::new([0u8; 256]);
        g.copy_from_slice(&lut[256..512]);
        let fusion = PixelStageFusion::from_stages(vec![PixelOp::Lut1D {
            r: Box::new({
                let mut r = [0u8; 256];
                r.copy_from_slice(&lut[0..256]);
                r
            }),
            g,
            b: Box::new({
                let mut b = [0u8; 256];
                b.copy_from_slice(&lut[512..768]);
                b
            }),
        }])
        .unwrap();
        let expected = fusion.execute_fused(&crate::Image::new(4, 4, src.clone()).unwrap()).unwrap();
        assert_eq!(dst, expected.pixels);

        // Truncated LUT must be rejected, not read out of bounds.
        let mut bad = stage;
        bad.lut_len = 767;
        let req = request(4, 4, &bad);
        assert_eq!(
            aurora_process_rgba8(session, &req, src.as_ptr(), dst.as_mut_ptr()),
            AuroraStatus::InvalidArgument.code()
        );
        aurora_session_destroy(session);
    }

    // -- device-aware dispatch plan (synthetic; no hardware is probed) ------

    fn declare(handle: u64, backend: AuroraBackend, available: bool) -> i32 {
        aurora_portrait_declare_backend(handle, backend.code(), u32::from(available))
    }

    fn select(handle: u64, preferred: i32, mode: i32) -> (i32, i32) {
        let mut out = -99i32;
        let code = aurora_portrait_select_backend(handle, preferred, mode, &mut out);
        (code, out)
    }

    fn dispatch_info(handle: u64) -> AuroraDispatchInfo {
        let mut info = AuroraDispatchInfo::baseline();
        assert_eq!(
            aurora_portrait_last_dispatch_info(handle, &mut info),
            AuroraStatus::Ok.code()
        );
        info
    }

    #[test]
    fn declared_accelerators_drive_automatic_selection() {
        let mut session = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_AUTO_FALLBACK, &mut session),
            AuroraStatus::Ok.code()
        );

        // Nothing declared yet: CPU is the declared baseline, not a fallback.
        let (code, out) = select(session, AURORA_BACKEND_AUTO, AURORA_MODE_AUTO_FALLBACK);
        assert_eq!(code, AuroraStatus::Ok.code());
        assert_eq!(out, AuroraBackend::Cpu.code());
        let info = dispatch_info(session);
        assert_eq!(
            info.reason,
            AuroraDispatchReason::CpuReferenceBaseline.code()
        );
        assert_eq!(info.available_mask, AURORA_BACKEND_CPU_BIT);
        assert_eq!(info.fallback_used, 0);
        assert_eq!(info.executed_backend, -1);

        // Vulkan only: automatic selection lands on Vulkan.
        assert_eq!(declare(session, AuroraBackend::Vulkan, true), AuroraStatus::Ok.code());
        let (code, out) = select(session, AURORA_BACKEND_AUTO, AURORA_MODE_AUTO_FALLBACK);
        assert_eq!(code, AuroraStatus::Ok.code());
        assert_eq!(out, AuroraBackend::Vulkan.code());

        // Metal joins: declared priority order puts Metal first.
        assert_eq!(declare(session, AuroraBackend::Metal, true), AuroraStatus::Ok.code());
        let (code, out) = select(session, AURORA_BACKEND_AUTO, AURORA_MODE_STRICT);
        assert_eq!(code, AuroraStatus::Ok.code());
        assert_eq!(out, AuroraBackend::Metal.code());
        assert_eq!(
            dispatch_info(session).reason,
            AuroraDispatchReason::SelectedAutoPriority.code()
        );

        // Explicit request wins over the priority order in both modes.
        for mode in [AURORA_MODE_STRICT, AURORA_MODE_AUTO_FALLBACK] {
            let (code, out) = select(session, AuroraBackend::Vulkan.code(), mode);
            assert_eq!(code, AuroraStatus::Ok.code());
            assert_eq!(out, AuroraBackend::Vulkan.code());
            let info = dispatch_info(session);
            assert_eq!(info.reason, AuroraDispatchReason::SelectedRequested.code());
            assert_eq!(info.strict, u32::from(mode == AURORA_MODE_STRICT));
        }

        // Undeclaring an accelerator removes it from the plan.
        assert_eq!(declare(session, AuroraBackend::Metal, false), AuroraStatus::Ok.code());
        let (code, out) = select(session, AURORA_BACKEND_AUTO, AURORA_MODE_AUTO_FALLBACK);
        assert_eq!(code, AuroraStatus::Ok.code());
        assert_eq!(out, AuroraBackend::Vulkan.code());

        // Argument validation.
        assert_eq!(
            aurora_portrait_select_backend(session, AURORA_BACKEND_AUTO, AURORA_MODE_STRICT, ptr::null_mut()),
            AuroraStatus::NullPointer.code()
        );
        assert_eq!(
            select(session, AURORA_BACKEND_AUTO, 5).0,
            AuroraStatus::ModeUnsupported.code()
        );
        assert_eq!(
            select(session, 42, AURORA_MODE_STRICT).0,
            AuroraStatus::InvalidArgument.code()
        );
        assert_eq!(
            aurora_portrait_declare_backend(session, 42, 1),
            AuroraStatus::InvalidArgument.code()
        );
        assert_eq!(
            aurora_portrait_declare_backend(session, AuroraBackend::Vulkan.code(), 2),
            AuroraStatus::InvalidArgument.code()
        );
        assert_eq!(declare(session, AuroraBackend::Cpu, false), AuroraStatus::InvalidArgument.code());
        assert_eq!(declare(session, AuroraBackend::Cpu, true), AuroraStatus::Ok.code());
        assert_eq!(
            aurora_portrait_select_backend(u64::MAX, AURORA_BACKEND_AUTO, AURORA_MODE_STRICT, &mut 0i32),
            AuroraStatus::InvalidHandle.code()
        );

        aurora_session_destroy(session);
    }

    #[test]
    fn strict_mode_rejects_unavailable_hardware_backend() {
        let mut strict = 0u64;
        let mut auto = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_STRICT, &mut strict),
            AuroraStatus::Ok.code()
        );
        assert_eq!(
            aurora_session_create(AURORA_MODE_AUTO_FALLBACK, &mut auto),
            AuroraStatus::Ok.code()
        );

        // No accelerator is declared: Strict must refuse, never run QNN pixels
        // and never quietly substitute CPU for a hardware request.
        let (code, out) = select(strict, AuroraBackend::Qnn.code(), AURORA_MODE_STRICT);
        assert_eq!(code, AuroraStatus::StrictRejected.code());
        assert_eq!(out, -1, "rejection must not hand back a usable backend code");
        let info = dispatch_info(strict);
        assert_eq!(info.selected_backend, -1);
        assert_eq!(info.executed_backend, -1);
        assert_eq!(info.reason, AuroraDispatchReason::RejectedUnavailable.code());
        assert_eq!(info.strict, 1);
        assert_eq!(info.requested_backend, AuroraBackend::Qnn.code());

        // AutoFallback honors the same request by degrading to CPU and saying why.
        let (code, out) = select(auto, AuroraBackend::Qnn.code(), AURORA_MODE_AUTO_FALLBACK);
        assert_eq!(code, AuroraStatus::Ok.code());
        assert_eq!(out, AuroraBackend::Cpu.code());
        let info = dispatch_info(auto);
        assert_eq!(info.reason, AuroraDispatchReason::FallbackUnavailable.code());
        assert_eq!(info.fallback_used, 1);

        // Once the host declares QNN, Strict selects it exactly.
        assert_eq!(declare(strict, AuroraBackend::Qnn, true), AuroraStatus::Ok.code());
        let (code, out) = select(strict, AuroraBackend::Qnn.code(), AURORA_MODE_STRICT);
        assert_eq!(code, AuroraStatus::Ok.code());
        assert_eq!(out, AuroraBackend::Qnn.code());

        // AURORA_MODE_SESSION_DEFAULT inherits the session's Strict mode.
        let (code, out) = select(strict, AuroraBackend::Qnn.code(), AURORA_MODE_SESSION_DEFAULT);
        assert_eq!(code, AuroraStatus::Ok.code());
        assert_eq!(out, AuroraBackend::Qnn.code());
        assert_eq!(dispatch_info(strict).strict, 1);

        // Heat: NPU work is allowed while Serious, refused at Critical.
        assert_eq!(
            aurora_notify_thermal_state(strict, AuroraThermalState::Serious as i32),
            AuroraStatus::Ok.code()
        );
        let (code, out) = select(strict, AuroraBackend::Qnn.code(), AURORA_MODE_STRICT);
        assert_eq!(code, AuroraStatus::Ok.code());
        assert_eq!(out, AuroraBackend::Qnn.code());
        assert_eq!(
            aurora_notify_thermal_state(strict, AuroraThermalState::Critical as i32),
            AuroraStatus::Ok.code()
        );
        let (code, out) = select(strict, AuroraBackend::Qnn.code(), AURORA_MODE_STRICT);
        assert_eq!(code, AuroraStatus::StrictRejected.code());
        assert_eq!(out, -1);
        assert_eq!(
            dispatch_info(strict).reason,
            AuroraDispatchReason::RejectedThermal.code()
        );

        // CPU is never heat-gated: the reference path remains available.
        let (code, out) = select(strict, AuroraBackend::Cpu.code(), AURORA_MODE_STRICT);
        assert_eq!(code, AuroraStatus::Ok.code());
        assert_eq!(out, AuroraBackend::Cpu.code());

        aurora_session_destroy(strict);
        aurora_session_destroy(auto);
    }

    #[test]
    fn thermal_and_memory_pressure_limit_dispatch_budget() {
        let mut session = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_AUTO_FALLBACK, &mut session),
            AuroraStatus::Ok.code()
        );
        assert_eq!(declare(session, AuroraBackend::Vulkan, true), AuroraStatus::Ok.code());

        let base_inflight = budget(session).max_concurrent_dispatches;
        let nominal = dispatch_info(session);
        assert_eq!(nominal.budget_percent, 100);
        assert_eq!(nominal.throttled, 0);
        assert_eq!(nominal.max_inflight, base_inflight);

        // Serious heat halves the dispatch budget and blocks GPU-class work.
        assert_eq!(
            aurora_notify_thermal_state(session, AuroraThermalState::Serious as i32),
            AuroraStatus::Ok.code()
        );
        let hot = dispatch_info(session);
        assert_eq!(hot.budget_percent, 50);
        assert_eq!(hot.throttled, 1);
        // Serious also drops the recomputed budget to a single dispatch.
        assert_eq!(hot.max_inflight, 1);
        let (code, out) = select(session, AuroraBackend::Vulkan.code(), AURORA_MODE_AUTO_FALLBACK);
        assert_eq!(code, AuroraStatus::Ok.code());
        assert_eq!(out, AuroraBackend::Cpu.code());
        assert_eq!(
            dispatch_info(session).reason,
            AuroraDispatchReason::FallbackThermal.code()
        );
        // The same GPU request is refused, not downgraded, under Strict.
        assert_eq!(
            select(session, AuroraBackend::Vulkan.code(), AURORA_MODE_STRICT).0,
            AuroraStatus::StrictRejected.code()
        );

        // Fair + memory warning: 80% * 60% = 48%, single in-flight dispatch.
        assert_eq!(
            aurora_notify_thermal_state(session, AuroraThermalState::Fair as i32),
            AuroraStatus::Ok.code()
        );
        assert_eq!(
            aurora_notify_memory_pressure(session, AuroraMemoryPressure::Warning as i32),
            AuroraStatus::Ok.code()
        );
        let warm = dispatch_info(session);
        assert_eq!(warm.budget_percent, 48);
        assert_eq!(warm.throttled, 1);
        assert_eq!(warm.max_inflight, 1);

        // Memory critical blocks every accelerator.
        assert_eq!(
            aurora_notify_memory_pressure(session, AuroraMemoryPressure::Critical as i32),
            AuroraStatus::Ok.code()
        );
        assert_eq!(
            select(session, AuroraBackend::Vulkan.code(), AURORA_MODE_STRICT).0,
            AuroraStatus::StrictRejected.code()
        );
        assert_eq!(
            dispatch_info(session).reason,
            AuroraDispatchReason::RejectedMemory.code()
        );

        // Recovery restores the full budget.
        assert_eq!(
            aurora_notify_memory_pressure(session, AuroraMemoryPressure::Normal as i32),
            AuroraStatus::Ok.code()
        );
        assert_eq!(
            aurora_notify_thermal_state(session, AuroraThermalState::Nominal as i32),
            AuroraStatus::Ok.code()
        );
        let cool = dispatch_info(session);
        assert_eq!(cool.budget_percent, 100);
        assert_eq!(cool.throttled, 0);
        assert_eq!(cool.max_inflight, base_inflight);

        aurora_session_destroy(session);
    }

    #[test]
    fn dispatch_info_records_cpu_execution_behind_accelerator_plan() {
        let mut session = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_AUTO_FALLBACK, &mut session),
            AuroraStatus::Ok.code()
        );
        assert_eq!(declare(session, AuroraBackend::Vulkan, true), AuroraStatus::Ok.code());
        let (code, out) = select(session, AuroraBackend::Vulkan.code(), AURORA_MODE_AUTO_FALLBACK);
        assert_eq!(code, AuroraStatus::Ok.code());
        assert_eq!(out, AuroraBackend::Vulkan.code());

        let stage = brightness(0.02);
        let req = request(8, 8, &stage);
        let src = vec![32u8; 8 * 8 * 4];
        let mut dst = vec![0u8; src.len()];
        assert_eq!(
            aurora_process_rgba8(session, &req, src.as_ptr(), dst.as_mut_ptr()),
            AuroraStatus::Ok.code()
        );

        // The plan stays Vulkan, but the pixel path is the CPU reference and
        // the info says so instead of implying hardware execution.
        let info = dispatch_info(session);
        assert_eq!(info.selected_backend, AuroraBackend::Vulkan.code());
        assert_eq!(info.executed_backend, AuroraBackend::Cpu.code());
        assert_eq!(info.reason, AuroraDispatchReason::SelectedRequested.code());

        let mut receipt = AuroraReceipt::default();
        assert_eq!(
            aurora_last_receipt(session, &mut receipt),
            AuroraStatus::Ok.code()
        );
        assert_eq!(receipt.backend, 0, "receipt backend 0 = CPU reference path");

        aurora_session_destroy(session);
    }

    #[test]
    fn strict_refuses_a_rejected_plan_instead_of_running_cpu() {
        let mut session = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_STRICT, &mut session),
            AuroraStatus::Ok.code()
        );
        // QNN was never declared: the planner rejects the request by name and
        // records selected_backend = -1.
        let (code, out) = select(session, AuroraBackend::Qnn.code(), AURORA_MODE_STRICT);
        assert_eq!(code, AuroraStatus::StrictRejected.code());
        assert_eq!(out, -1);

        let stage = brightness(0.05);
        let req = request(8, 8, &stage);
        let src = vec![64u8; 8 * 8 * 4];
        let mut dst = vec![0u8; src.len()];
        assert_eq!(
            aurora_process_rgba8(session, &req, src.as_ptr(), dst.as_mut_ptr()),
            AuroraStatus::StrictRejected.code(),
            "a rejected plan must not silently run the CPU reference"
        );
        assert!(dst.iter().all(|&value| value == 0));

        let info = dispatch_info(session);
        assert_eq!(info.selected_backend, -1);
        assert_eq!(info.executed_backend, -1);
        assert_eq!(
            info.reason,
            AuroraDispatchReason::RejectedUnavailable.code()
        );

        let mut receipt = AuroraReceipt::default();
        assert_eq!(
            aurora_last_receipt(session, &mut receipt),
            AuroraStatus::Ok.code()
        );
        assert_eq!(receipt.status_code, AuroraStatus::StrictRejected.code());
        assert_eq!(receipt.backend, 0);

        // The refusal is per frame: the same request in AutoFallback mode still
        // degrades to the CPU reference, and the info records the fallback
        // instead of keeping the stale rejection.
        let mut fallback_req = req;
        fallback_req.mode = AURORA_MODE_AUTO_FALLBACK;
        let mut fallback_dst = vec![0u8; src.len()];
        assert_eq!(
            aurora_process_rgba8(
                session,
                &fallback_req,
                src.as_ptr(),
                fallback_dst.as_mut_ptr()
            ),
            AuroraStatus::Ok.code()
        );
        let info = dispatch_info(session);
        assert_eq!(info.selected_backend, AuroraBackend::Cpu.code());
        assert_eq!(info.executed_backend, AuroraBackend::Cpu.code());
        assert_eq!(info.fallback_used, 1);
        assert_eq!(
            info.reason,
            AuroraDispatchReason::FallbackUnavailable.code()
        );

        aurora_session_destroy(session);
    }

    #[test]
    fn strict_refuses_a_declared_accelerator_without_a_device_executor() {
        // Vulkan can be declared and planned exactly, but this bridge has no
        // Vulkan executor; Strict must refuse instead of substituting the CPU
        // reference for the hardware request.
        let mut session = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_STRICT, &mut session),
            AuroraStatus::Ok.code()
        );
        assert_eq!(declare(session, AuroraBackend::Vulkan, true), AuroraStatus::Ok.code());
        let (code, out) = select(session, AuroraBackend::Vulkan.code(), AURORA_MODE_STRICT);
        assert_eq!(code, AuroraStatus::Ok.code());
        assert_eq!(out, AuroraBackend::Vulkan.code());

        let stage = brightness(0.05);
        let req = request(8, 8, &stage);
        let src = vec![64u8; 8 * 8 * 4];
        let mut dst = vec![0u8; src.len()];
        assert_eq!(
            aurora_process_rgba8(session, &req, src.as_ptr(), dst.as_mut_ptr()),
            AuroraStatus::StrictRejected.code()
        );
        assert!(dst.iter().all(|&value| value == 0));

        let info = dispatch_info(session);
        assert_eq!(info.selected_backend, AuroraBackend::Vulkan.code());
        assert_eq!(info.executed_backend, -1);
        assert_eq!(
            info.reason,
            AuroraDispatchReason::RejectedUnavailable.code()
        );

        aurora_session_destroy(session);
    }

    #[test]
    fn strict_refuses_after_an_auto_fallback_rewrote_the_plan_to_cpu() {
        let mut session = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_AUTO_FALLBACK, &mut session),
            AuroraStatus::Ok.code()
        );
        assert_eq!(declare(session, AuroraBackend::Metal, true), AuroraStatus::Ok.code());
        let (code, out) = select(session, AuroraBackend::Metal.code(), AURORA_MODE_AUTO_FALLBACK);
        assert_eq!(code, AuroraStatus::Ok.code());
        assert_eq!(out, AuroraBackend::Metal.code());

        // Critical memory pressure blocks device staging, so this frame is an
        // explicit AutoFallback recorded as FallbackMemory.
        assert_eq!(
            aurora_notify_memory_pressure(session, AuroraMemoryPressure::Critical as i32),
            AuroraStatus::Ok.code()
        );
        let stage = brightness(0.05);
        let req = request(1024, 1024, &stage);
        let src = vec![64u8; 1024 * 1024 * 4];
        let mut dst = vec![0u8; src.len()];
        assert_eq!(
            aurora_process_rgba8(session, &req, src.as_ptr(), dst.as_mut_ptr()),
            AuroraStatus::Ok.code()
        );
        let info = dispatch_info(session);
        assert_eq!(info.selected_backend, AuroraBackend::Cpu.code());
        assert_eq!(info.fallback_used, 1);
        assert_eq!(info.reason, AuroraDispatchReason::FallbackMemory.code());

        // The same session in Strict mode must refuse instead of treating the
        // fallback record as a legitimate CPU plan.
        assert_eq!(
            aurora_session_set_mode(session, AURORA_MODE_STRICT),
            AuroraStatus::Ok.code()
        );
        let mut strict_dst = vec![0u8; src.len()];
        assert_eq!(
            aurora_process_rgba8(session, &req, src.as_ptr(), strict_dst.as_mut_ptr()),
            AuroraStatus::StrictRejected.code()
        );
        assert!(strict_dst.iter().all(|&value| value == 0));

        let info = dispatch_info(session);
        assert_eq!(info.selected_backend, AuroraBackend::Cpu.code());
        assert_eq!(info.executed_backend, -1);
        assert_eq!(info.fallback_used, 0);
        assert_eq!(info.reason, AuroraDispatchReason::RejectedMemory.code());

        aurora_session_destroy(session);
    }

    #[test]
    fn lut3d_stage_decoding_matches_reference_pipeline() {
        let mut session = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_STRICT, &mut session),
            AuroraStatus::Ok.code()
        );
        let table: Vec<[f32; 3]> = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ];
        let mut bytes = Vec::with_capacity(table.len() * 12);
        for entry in &table {
            for channel in entry {
                bytes.extend_from_slice(&channel.to_le_bytes());
            }
        }
        let stage = AuroraPixelStage {
            kind: AURORA_STAGE_LUT3D,
            a: 0.0,
            b: 0.0,
            lut_ptr: bytes.as_ptr(),
            lut_len: bytes.len() as u32,
            lut_size: 2,
            reserved: 0,
        };
        let req = request(2, 2, &stage);
        let src = vec![
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 128, 64, 32, 200,
        ];
        let mut dst = vec![0u8; src.len()];
        assert_eq!(
            aurora_process_rgba8(session, &req, src.as_ptr(), dst.as_mut_ptr()),
            AuroraStatus::Ok.code()
        );

        let fusion = PixelStageFusion::from_stages(vec![PixelOp::Lut3D {
            size: 2,
            table: table.clone(),
        }])
        .unwrap();
        let expected = fusion
            .execute_fused(&crate::Image::new(2, 2, src.clone()).unwrap())
            .unwrap();
        assert_eq!(dst, expected.pixels);

        // A byte length that does not equal size^3 * 12 is rejected instead of
        // being read out of bounds.
        let mut bad = stage;
        bad.lut_len = bytes.len() as u32 - 12;
        let req = request(2, 2, &bad);
        assert_eq!(
            aurora_process_rgba8(session, &req, src.as_ptr(), dst.as_mut_ptr()),
            AuroraStatus::InvalidArgument.code()
        );
        aurora_session_destroy(session);
    }

    // -- real Metal executor wiring (a device runs only on Apple hosts) -----
    //
    // These tests assert the contract on every host: a Metal plan either runs on
    // the device and says so, or is refused / recorded as a fallback. They do
    // not and cannot verify device pixels on the Windows host.

    fn capabilities(handle: u64) -> String {
        let mut len = 0usize;
        assert_eq!(
            aurora_capabilities_json(handle, ptr::null_mut(), 0, &mut len),
            AuroraStatus::BufferTooSmall.code()
        );
        let mut buffer = vec![0u8; len];
        assert_eq!(
            aurora_capabilities_json(
                handle,
                buffer.as_mut_ptr() as *mut c_char,
                buffer.len(),
                &mut len
            ),
            AuroraStatus::Ok.code()
        );
        std::ffi::CStr::from_bytes_with_nul(&buffer)
            .expect("NUL-terminated capability JSON")
            .to_str()
            .expect("ASCII JSON")
            .to_string()
    }

    #[test]
    fn metal_plan_executes_on_device_or_refuses_without_a_cpu_substitution() {
        let mut session = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_STRICT, &mut session),
            AuroraStatus::Ok.code()
        );
        assert_eq!(declare(session, AuroraBackend::Metal, true), AuroraStatus::Ok.code());
        let (code, out) = select(session, AuroraBackend::Metal.code(), AURORA_MODE_STRICT);
        assert_eq!(code, AuroraStatus::Ok.code());
        assert_eq!(out, AuroraBackend::Metal.code());

        let stage = brightness(0.05);
        let req = request(8, 8, &stage);
        let src = vec![64u8; 8 * 8 * 4];
        let mut dst = vec![0u8; src.len()];
        let code = aurora_process_rgba8(session, &req, src.as_ptr(), dst.as_mut_ptr());

        let mut receipt = AuroraReceipt::default();
        assert_eq!(
            aurora_last_receipt(session, &mut receipt),
            AuroraStatus::Ok.code()
        );
        let info = dispatch_info(session);

        if code == AuroraStatus::Ok.code() {
            // A real Apple device ran the fused MSL kernel.
            assert_eq!(receipt.backend, AuroraBackend::Metal.code() as u32);
            assert_eq!(receipt.status_code, AuroraStatus::Ok.code());
            assert_eq!(info.executed_backend, AuroraBackend::Metal.code());
            assert_eq!(info.reason, AuroraDispatchReason::SelectedRequested.code());
            assert_eq!(info.fallback_used, 0);
            assert!(
                dst.iter().any(|&value| value != 64),
                "a successful Metal pass must write pixels"
            );
            for px in dst.chunks_exact(4) {
                assert_eq!(px[3], 64, "alpha must survive the Metal path");
            }
        } else {
            // No device executor on this host: Strict refuses, never CPU.
            assert_eq!(code, AuroraStatus::StrictRejected.code());
            assert_eq!(receipt.status_code, AuroraStatus::StrictRejected.code());
            assert_eq!(receipt.backend, 0);
            assert_eq!(info.executed_backend, -1);
            // The plan is kept so the next frame retries the device.
            assert_eq!(info.selected_backend, AuroraBackend::Metal.code());
            assert_eq!(
                info.reason,
                AuroraDispatchReason::RejectedUnavailable.code()
            );
            assert!(dst.iter().all(|&value| value == 0));
        }
        aurora_session_destroy(session);
    }

    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    #[test]
    fn auto_fallback_runs_the_cpu_reference_when_no_metal_device_exists() {
        let mut session = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_AUTO_FALLBACK, &mut session),
            AuroraStatus::Ok.code()
        );
        assert_eq!(declare(session, AuroraBackend::Metal, true), AuroraStatus::Ok.code());
        let (code, out) = select(
            session,
            AuroraBackend::Metal.code(),
            AURORA_MODE_AUTO_FALLBACK,
        );
        assert_eq!(code, AuroraStatus::Ok.code());
        assert_eq!(out, AuroraBackend::Metal.code());

        let stage = brightness(0.05);
        let req = request(8, 8, &stage);
        let src = vec![64u8; 8 * 8 * 4];
        let mut dst = vec![0u8; src.len()];
        assert_eq!(
            aurora_process_rgba8(session, &req, src.as_ptr(), dst.as_mut_ptr()),
            AuroraStatus::Ok.code()
        );

        let info = dispatch_info(session);
        assert_eq!(info.selected_backend, AuroraBackend::Cpu.code());
        assert_eq!(info.executed_backend, AuroraBackend::Cpu.code());
        assert_eq!(info.fallback_used, 1);
        assert_eq!(
            info.reason,
            AuroraDispatchReason::FallbackUnavailable.code()
        );

        let mut receipt = AuroraReceipt::default();
        assert_eq!(
            aurora_last_receipt(session, &mut receipt),
            AuroraStatus::Ok.code()
        );
        assert_eq!(receipt.backend, 0);
        assert_eq!(receipt.status_code, AuroraStatus::Ok.code());
        assert_eq!(receipt.tiled_fallback, 0);

        let fusion =
            PixelStageFusion::from_stages(vec![PixelOp::Brightness { delta: 0.05 }]).unwrap();
        let mut expected = vec![0u8; src.len()];
        fusion.execute_fused_into(&src, &mut expected).unwrap();
        assert_eq!(dst, expected);

        aurora_session_destroy(session);
    }

    #[test]
    fn undeclaring_metal_after_the_plan_refuses_strict_execution() {
        let mut session = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_STRICT, &mut session),
            AuroraStatus::Ok.code()
        );
        assert_eq!(declare(session, AuroraBackend::Metal, true), AuroraStatus::Ok.code());
        let (code, _) = select(session, AuroraBackend::Metal.code(), AURORA_MODE_STRICT);
        assert_eq!(code, AuroraStatus::Ok.code());
        assert_eq!(declare(session, AuroraBackend::Metal, false), AuroraStatus::Ok.code());

        let stage = brightness(0.05);
        let req = request(8, 8, &stage);
        let src = vec![64u8; 8 * 8 * 4];
        let mut dst = vec![0u8; src.len()];
        assert_eq!(
            aurora_process_rgba8(session, &req, src.as_ptr(), dst.as_mut_ptr()),
            AuroraStatus::StrictRejected.code()
        );
        let info = dispatch_info(session);
        assert_eq!(info.executed_backend, -1);
        assert_eq!(
            info.reason,
            AuroraDispatchReason::RejectedUnavailable.code()
        );
        assert!(dst.iter().all(|&value| value == 0));
        aurora_session_destroy(session);
    }

    #[test]
    fn metal_plan_refuses_when_the_budget_cannot_stage_the_frame() {
        // Strict: an explicit refusal, not a CPU substitution.
        let mut strict = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_STRICT, &mut strict),
            AuroraStatus::Ok.code()
        );
        assert_eq!(declare(strict, AuroraBackend::Metal, true), AuroraStatus::Ok.code());
        let (code, out) = select(strict, AuroraBackend::Metal.code(), AURORA_MODE_STRICT);
        assert_eq!(code, AuroraStatus::Ok.code());
        assert_eq!(out, AuroraBackend::Metal.code());

        // AutoFallback: the same plan degrades to the bounded-staging CPU path.
        let mut auto = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_AUTO_FALLBACK, &mut auto),
            AuroraStatus::Ok.code()
        );
        assert_eq!(declare(auto, AuroraBackend::Metal, true), AuroraStatus::Ok.code());
        let (code, out) = select(auto, AuroraBackend::Metal.code(), AURORA_MODE_AUTO_FALLBACK);
        assert_eq!(code, AuroraStatus::Ok.code());
        assert_eq!(out, AuroraBackend::Metal.code());

        for handle in [strict, auto] {
            assert_eq!(
                aurora_notify_memory_pressure(
                    handle,
                    AuroraMemoryPressure::Critical as i32
                ),
                AuroraStatus::Ok.code()
            );
        }

        // 1024x1024 RGBA8 needs 8 MiB of device staging; critical pressure caps
        // the mobile staging budget at 5% of 64 MiB (3.2 MiB).
        let stage = brightness(0.05);
        let req = request(1024, 1024, &stage);
        let src = vec![64u8; 1024 * 1024 * 4];
        let mut dst = vec![0u8; src.len()];

        assert_eq!(
            aurora_process_rgba8(strict, &req, src.as_ptr(), dst.as_mut_ptr()),
            AuroraStatus::StrictRejected.code()
        );
        let info = dispatch_info(strict);
        assert_eq!(info.selected_backend, AuroraBackend::Metal.code());
        assert_eq!(info.executed_backend, -1);
        assert_eq!(info.reason, AuroraDispatchReason::RejectedMemory.code());
        let mut receipt = AuroraReceipt::default();
        assert_eq!(
            aurora_last_receipt(strict, &mut receipt),
            AuroraStatus::Ok.code()
        );
        assert_eq!(receipt.status_code, AuroraStatus::StrictRejected.code());

        assert_eq!(
            aurora_process_rgba8(auto, &req, src.as_ptr(), dst.as_mut_ptr()),
            AuroraStatus::Ok.code()
        );
        let info = dispatch_info(auto);
        assert_eq!(info.selected_backend, AuroraBackend::Cpu.code());
        assert_eq!(info.executed_backend, AuroraBackend::Cpu.code());
        assert_eq!(info.fallback_used, 1);
        assert_eq!(info.reason, AuroraDispatchReason::FallbackMemory.code());
        assert_eq!(
            aurora_last_receipt(auto, &mut receipt),
            AuroraStatus::Ok.code()
        );
        assert_eq!(receipt.backend, 0);
        assert_eq!(receipt.tiled_fallback, 1);

        aurora_session_destroy(strict);
        aurora_session_destroy(auto);
    }

    #[test]
    fn metal_plan_degrades_a_chain_deeper_than_the_device_kernel() {
        // The MSL `pixel_fusion` kernel holds 16 descriptors, while the ABI
        // accepts 64 stages. A 17-stage Metal plan cannot run on the device, so
        // Strict must refuse and AutoFallback must run the CPU reference.
        let stages: Vec<AuroraPixelStage> = (0..17i32)
            .map(|index| brightness(index as f32 * 0.01))
            .collect();
        let req = AuroraFusionRequest {
            width: 4,
            height: 4,
            stage_count: stages.len() as u32,
            stages: stages.as_ptr(),
            cancel_token: 0,
            mode: AURORA_MODE_SESSION_DEFAULT,
            reserved: 0,
        };
        let src = vec![48u8; 4 * 4 * 4];

        let mut strict = 0u64;
        let mut auto = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_STRICT, &mut strict),
            AuroraStatus::Ok.code()
        );
        assert_eq!(
            aurora_session_create(AURORA_MODE_AUTO_FALLBACK, &mut auto),
            AuroraStatus::Ok.code()
        );
        assert_eq!(declare(strict, AuroraBackend::Metal, true), AuroraStatus::Ok.code());
        assert_eq!(declare(auto, AuroraBackend::Metal, true), AuroraStatus::Ok.code());
        assert_eq!(
            select(strict, AuroraBackend::Metal.code(), AURORA_MODE_STRICT).0,
            AuroraStatus::Ok.code()
        );
        assert_eq!(
            select(auto, AuroraBackend::Metal.code(), AURORA_MODE_AUTO_FALLBACK).0,
            AuroraStatus::Ok.code()
        );

        let mut strict_dst = vec![0u8; src.len()];
        assert_eq!(
            aurora_process_rgba8(strict, &req, src.as_ptr(), strict_dst.as_mut_ptr()),
            AuroraStatus::StrictRejected.code()
        );
        assert_eq!(
            dispatch_info(strict).reason,
            AuroraDispatchReason::RejectedUnavailable.code()
        );
        assert!(strict_dst.iter().all(|&value| value == 0));

        let mut auto_dst = vec![0u8; src.len()];
        assert_eq!(
            aurora_process_rgba8(auto, &req, src.as_ptr(), auto_dst.as_mut_ptr()),
            AuroraStatus::Ok.code()
        );
        let info = dispatch_info(auto);
        assert_eq!(info.reason, AuroraDispatchReason::FallbackUnavailable.code());
        assert_eq!(info.fallback_used, 1);
        assert_eq!(info.executed_backend, AuroraBackend::Cpu.code());

        let ops: Vec<PixelOp> = (0..17i32)
            .map(|index| PixelOp::Brightness {
                delta: index as f32 * 0.01,
            })
            .collect();
        let fusion = PixelStageFusion::from_stages(ops).unwrap();
        let mut expected = vec![0u8; src.len()];
        fusion.execute_fused_into(&src, &mut expected).unwrap();
        assert_eq!(auto_dst, expected);

        aurora_session_destroy(strict);
        aurora_session_destroy(auto);
    }

    #[test]
    fn thermal_and_memory_notifications_validate_and_reach_the_report() {
        let mut session = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_AUTO_FALLBACK, &mut session),
            AuroraStatus::Ok.code()
        );

        for bad in [-1, 4, 99] {
            assert_eq!(
                aurora_notify_thermal_state(session, bad),
                AuroraStatus::InvalidArgument.code()
            );
            assert_eq!(
                aurora_notify_memory_pressure(session, bad),
                AuroraStatus::InvalidArgument.code()
            );
        }

        assert_eq!(
            aurora_notify_thermal_state(session, AuroraThermalState::Serious as i32),
            AuroraStatus::Ok.code()
        );
        assert_eq!(
            aurora_notify_memory_pressure(session, AuroraMemoryPressure::Warning as i32),
            AuroraStatus::Ok.code()
        );
        let info = dispatch_info(session);
        assert_eq!(info.thermal, AuroraThermalState::Serious as i32);
        assert_eq!(info.memory_pressure, AuroraMemoryPressure::Warning as i32);
        // Serious 50% * Warning 60% = 30%.
        assert_eq!(info.budget_percent, 30);
        assert_eq!(info.throttled, 1);
        assert_eq!(info.max_inflight, 1);

        let json = capabilities(session);
        assert!(json.contains("\"thermal\":\"serious\""));
        assert!(json.contains("\"memory_pressure\":\"warning\""));
        assert!(json.contains("\"dispatch_budget_percent\":30"));
        let executor = if cfg!(any(target_os = "macos", target_os = "ios")) {
            "\"metal_executor\":\"compiled\""
        } else {
            "\"metal_executor\":\"unavailable\""
        };
        assert!(json.contains(executor), "capability JSON: {json}");

        assert_eq!(
            aurora_notify_thermal_state(session, AuroraThermalState::Nominal as i32),
            AuroraStatus::Ok.code()
        );
        assert_eq!(
            aurora_notify_memory_pressure(session, AuroraMemoryPressure::Normal as i32),
            AuroraStatus::Ok.code()
        );
        let cool = dispatch_info(session);
        assert_eq!(cool.budget_percent, 100);
        assert_eq!(cool.throttled, 0);

        aurora_session_destroy(session);
        assert_eq!(
            aurora_notify_thermal_state(session, AuroraThermalState::Nominal as i32),
            AuroraStatus::InvalidHandle.code()
        );
        assert_eq!(
            aurora_notify_memory_pressure(session, AuroraMemoryPressure::Normal as i32),
            AuroraStatus::InvalidHandle.code()
        );
    }

    #[test]
    fn cancel_token_signalled_from_another_thread_stops_the_dispatch() {
        let mut session = 0u64;
        let mut token = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_AUTO_FALLBACK, &mut session),
            AuroraStatus::Ok.code()
        );
        assert_eq!(aurora_cancel_token_create(&mut token), AuroraStatus::Ok.code());

        let canceller = thread::spawn(move || aurora_cancel_token_cancel(token));
        assert_eq!(canceller.join().expect("canceller must not panic"), AuroraStatus::Ok.code());

        let mut flag = 0u32;
        assert_eq!(
            aurora_cancel_token_is_cancelled(token, &mut flag),
            AuroraStatus::Ok.code()
        );
        assert_eq!(flag, 1);

        let stage = brightness(0.1);
        let mut req = request(512, 512, &stage);
        req.cancel_token = token;
        let src = vec![10u8; 512 * 512 * 4];
        let mut dst = vec![0u8; src.len()];
        assert_eq!(
            aurora_process_rgba8(session, &req, src.as_ptr(), dst.as_mut_ptr()),
            AuroraStatus::Cancelled.code()
        );
        assert!(
            dst.iter().all(|&value| value == 0),
            "a cancelled dispatch must not write pixels"
        );

        assert_eq!(aurora_cancel_token_destroy(token), AuroraStatus::Ok.code());
        aurora_session_destroy(session);
    }

    #[test]
    fn one_session_pressure_does_not_change_another_session() {
        let mut first = 0u64;
        let mut second = 0u64;
        assert_eq!(
            aurora_session_create(AURORA_MODE_AUTO_FALLBACK, &mut first),
            AuroraStatus::Ok.code()
        );
        assert_eq!(
            aurora_session_create(AURORA_MODE_AUTO_FALLBACK, &mut second),
            AuroraStatus::Ok.code()
        );
        assert_eq!(declare(first, AuroraBackend::Metal, true), AuroraStatus::Ok.code());
        assert_eq!(declare(second, AuroraBackend::Metal, true), AuroraStatus::Ok.code());
        assert_eq!(
            select(first, AURORA_BACKEND_AUTO, AURORA_MODE_AUTO_FALLBACK).1,
            AuroraBackend::Metal.code()
        );

        assert_eq!(
            aurora_notify_memory_pressure(first, AuroraMemoryPressure::Critical as i32),
            AuroraStatus::Ok.code()
        );
        assert_eq!(
            aurora_notify_thermal_state(first, AuroraThermalState::Critical as i32),
            AuroraStatus::Ok.code()
        );

        let cold = dispatch_info(second);
        assert_eq!(cold.memory_pressure, AuroraMemoryPressure::Normal as i32);
        assert_eq!(cold.thermal, AuroraThermalState::Nominal as i32);
        assert_eq!(cold.budget_percent, 100);
        let (code, out) = select(second, AURORA_BACKEND_AUTO, AURORA_MODE_AUTO_FALLBACK);
        assert_eq!(code, AuroraStatus::Ok.code());
        assert_eq!(out, AuroraBackend::Metal.code());

        assert_eq!(
            dispatch_info(first).memory_pressure,
            AuroraMemoryPressure::Critical as i32
        );

        aurora_session_destroy(first);
        aurora_session_destroy(second);
    }
}
