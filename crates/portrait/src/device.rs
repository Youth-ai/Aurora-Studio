//! Explicit backend selection from caller-supplied device probe results.
//!
//! This module never probes hardware and never infers availability from OS or
//! device names. A GPU or accelerator is usable only when the caller says so
//! and the selected effect's precision, kernel, and input shape are supported.
//!
//! Three layers live here, deliberately separate:
//!
//! * [`select_with_mode`] applies an [`ExecutionMode`]: `Strict` may only run
//!   the explicitly requested backend and never substitutes the CPU reference;
//!   `AutoFallback` may walk the documented priority order but records why.
//! * [`OperatorCapabilityRegistry`] keeps *operator-level* evidence. A ready
//!   device is not a ready algorithm: `driver_ready`, `kernel_compiled`,
//!   `real_executed`, `numeric_verified` and `perf_verified` are five stored
//!   states, and only a real execution receipt or an explicit verification can
//!   promote the later ones.
//! * [`ExecutionReceipt`] is the one-way record of a dispatch: requested and
//!   actual backend, who owned the resources, bytes moved, allocation and
//!   synchronisation counts, elapsed time and the recorded fallback reason.
//!   A field that was not measured stays `None`; it is never filled with zero.

use std::fmt;

use crate::autotune::ExecutionMode;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Backend {
    Cpu,
    Cuda,
    Metal,
    /// Cross-platform Vulkan / WGPU Compute (AMD/Intel discrete & integrated
    /// GPUs, Qualcomm Snapdragon Adreno, Linux/Windows/Android/HarmonyOS).
    Vulkan,
    /// Windows Direct3D 12 Compute (NVIDIA/AMD/Intel/Qualcomm Windows on ARM).
    Dx12,
    /// AMD HIP / ROCm Compute (RDNA dGPU & APU).
    Hip,
    /// Intel oneAPI SYCL / Level Zero Compute (UHD/Iris Xe/Arc/Core Ultra).
    Sycl,
    /// OpenCL Compute (legacy / RAW Z6III path).
    OpenCl,
    /// Reserved NPU accelerator extension point (Qualcomm Hexagon, Apple ANE,
    /// Intel NPU, Ryzen AI, HarmonyOS NNRt/CANN).
    Npu,
}

impl Backend {
    /// Stable lowercase identifier for diagnostics and telemetry.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Metal => "metal",
            Self::Vulkan => "vulkan",
            Self::Dx12 => "dx12",
            Self::Hip => "hip",
            Self::Sycl => "sycl",
            Self::OpenCl => "opencl",
            Self::Npu => "npu",
        }
    }

    /// Whether this backend is a GPU compute backend eligible for automatic
    /// GPU selection.
    pub const fn is_gpu(self) -> bool {
        matches!(
            self,
            Self::Cuda | Self::Metal | Self::Vulkan | Self::Dx12 | Self::Hip | Self::Sycl | Self::OpenCl
        )
    }

    /// Whether this backend offloads work off the CPU (GPU or NPU).
    pub const fn is_accelerator(self) -> bool {
        !matches!(self, Self::Cpu)
    }
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Default automatic GPU preference order before falling back to [`Backend::Cpu`].
pub const AUTO_GPU_PRIORITY: [Backend; 3] = [Backend::Cuda, Backend::Metal, Backend::Vulkan];

/// Extended GPU selection order across all supported native and portable APIs.
pub const EXTENDED_GPU_PRIORITY: [Backend; 7] = [
    Backend::Cuda,
    Backend::Metal,
    Backend::Vulkan,
    Backend::Dx12,
    Backend::Hip,
    Backend::Sycl,
    Backend::OpenCl,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Precision {
    Fp32,
    Fp16,
}

pub use crate::Access;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceProbe {
    pub backend: Backend,
    pub driver_ready: bool,
    pub kernel_compiled: bool,
    pub fp32: bool,
    pub fp16: bool,
    pub max_width: u32,
    pub max_height: u32,
}

impl DeviceProbe {
    /// Returns whether this probe reports a ready driver and compiled kernel.
    pub const fn is_ready(&self) -> bool {
        self.driver_ready && self.kernel_compiled
    }

    /// Returns whether this probe supports the requested precision.
    pub const fn supports_precision(&self, precision: Precision) -> bool {
        match precision {
            Precision::Fp32 => self.fp32,
            Precision::Fp16 => self.fp16,
        }
    }

    /// Returns whether this probe can accept a non-empty `(width, height)` frame.
    pub const fn supports_shape(&self, shape: (u32, u32)) -> bool {
        shape.0 > 0 && shape.1 > 0 && shape.0 <= self.max_width && shape.1 <= self.max_height
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeviceRefusal {
    BackendUnavailable(&'static str),
    KernelMissing,
    PrecisionUnsupported(Precision),
    ShapeUnsupported,
    SourceUnavailable,
    EffectUnsupported,
}

impl fmt::Display for DeviceRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BackendUnavailable(reason) => write!(f, "backend unavailable: {reason}"),
            Self::KernelMissing => f.write_str("backend kernel is not compiled or missing"),
            Self::PrecisionUnsupported(precision) => {
                write!(f, "precision {precision:?} is not supported by selected backend")
            }
            Self::ShapeUnsupported => {
                f.write_str("frame shape is empty or exceeds backend dimensions")
            }
            Self::SourceUnavailable => f.write_str("source pixels are unavailable"),
            Self::EffectUnsupported => {
                f.write_str("effect is not supported on the requested backend")
            }
        }
    }
}

impl std::error::Error for DeviceRefusal {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Selection {
    Selected(Backend),
    Refused(DeviceRefusal),
}

#[derive(Clone)]
pub struct DeviceRequest<'a> {
    pub backend: Option<Backend>,
    pub effect_access: Access,
    pub effect_gpu_ready: bool,
    pub source_ok: bool,
    pub shape: (u32, u32),
    pub precision: Precision,
    pub probes: &'a [DeviceProbe],
}

/// Legacy hybrid selection: an explicit request is honoured or refused (strict
/// in effect), while an absent request walks the automatic order and may end on
/// the CPU reference without recording why.
///
/// New call sites should use [`select_with_mode`], which splits those two
/// behaviours into [`ExecutionMode::Strict`] and
/// [`ExecutionMode::AutoFallback`] and never lets an automatic CPU choice go
/// unrecorded.
pub fn select(request: DeviceRequest<'_>) -> Selection {
    let Some(backend) = request.backend else {
        if !request.source_ok || request.shape.0 == 0 || request.shape.1 == 0 {
            return Selection::Refused(refusal(&request, Backend::Cpu));
        }
        // Automatic selection priority: Cuda -> Metal -> Vulkan -> Cpu.
        // Npu is a reserved extension point and requires explicit selection.
        for backend in AUTO_GPU_PRIORITY {
            if usable(&request, backend).is_some() {
                return Selection::Selected(backend);
            }
        }
        if usable(&request, Backend::Cpu).is_some() {
            return Selection::Selected(Backend::Cpu);
        }
        // Report the backend that owns the effect: a CPU-accessible effect
        // fails on CPU rules; otherwise report the first probed GPU in priority
        // order so callers see the concrete blocker (e.g. Vulkan driver/kernel),
        // falling back to CUDA when no GPU probe was supplied.
        let home = if request.effect_access == Access::Cpu {
            Backend::Cpu
        } else {
            AUTO_GPU_PRIORITY
                .into_iter()
                .find(|candidate| request.probes.iter().any(|probe| probe.backend == *candidate))
                .unwrap_or(Backend::Cuda)
        };
        return Selection::Refused(refusal(&request, home));
    };

    if !request.source_ok || request.shape.0 == 0 || request.shape.1 == 0 {
        return Selection::Refused(refusal(&request, backend));
    }
    if usable(&request, backend).is_some() {
        return Selection::Selected(backend);
    }
    Selection::Refused(refusal(&request, backend))
}

fn usable(request: &DeviceRequest<'_>, backend: Backend) -> Option<()> {
    if request.effect_access == Access::Refused {
        return None;
    }
    if backend == Backend::Cpu {
        return (request.effect_access == Access::Cpu && request.precision == Precision::Fp32)
            .then_some(());
    }
    if !request.effect_gpu_ready {
        return None;
    }
    let probe = request.probes.iter().find(|probe| probe.backend == backend)?;
    if !probe.is_ready() || !probe.supports_precision(request.precision) {
        return None;
    }
    probe.supports_shape(request.shape).then_some(())
}

fn refusal(request: &DeviceRequest<'_>, backend: Backend) -> DeviceRefusal {
    if !request.source_ok {
        return DeviceRefusal::SourceUnavailable;
    }
    if request.shape.0 == 0 || request.shape.1 == 0 {
        return DeviceRefusal::ShapeUnsupported;
    }
    if request.effect_access == Access::Refused {
        return DeviceRefusal::EffectUnsupported;
    }
    if backend == Backend::Cpu {
        return if request.effect_access != Access::Cpu {
            DeviceRefusal::EffectUnsupported
        } else if request.precision != Precision::Fp32 {
            DeviceRefusal::PrecisionUnsupported(request.precision)
        } else {
            DeviceRefusal::EffectUnsupported
        };
    }
    if !request.effect_gpu_ready {
        return DeviceRefusal::EffectUnsupported;
    }
    // `usable` lets an Access::Cpu effect take a GPU/NPU stage when the caller says
    // that stage is ready, so the refusal must not reject it before the probe.
    let Some(probe) = request.probes.iter().find(|probe| probe.backend == backend) else {
        return DeviceRefusal::BackendUnavailable(match backend {
            Backend::Cuda => "no caller-probe reports NVIDIA CUDA",
            Backend::Metal => "no caller-probe reports Apple Metal",
            Backend::Vulkan => "no caller-probe reports Vulkan/WGPU compute",
            Backend::Dx12 => "no caller-probe reports Direct3D 12 compute",
            Backend::Hip => "no caller-probe reports AMD HIP/ROCm compute",
            Backend::Sycl => "no caller-probe reports Intel SYCL/Level Zero compute",
            Backend::OpenCl => "no caller-probe reports OpenCL compute",
            Backend::Npu => "no caller-probe reports NPU accelerator (Hexagon/ANE)",
            Backend::Cpu => unreachable!(),
        });
    };
    if !probe.driver_ready {
        return DeviceRefusal::BackendUnavailable("driver not ready");
    }
    if !probe.kernel_compiled {
        return DeviceRefusal::KernelMissing;
    }
    match request.precision {
        Precision::Fp32 if !probe.fp32 => DeviceRefusal::PrecisionUnsupported(Precision::Fp32),
        Precision::Fp16 if !probe.fp16 => DeviceRefusal::PrecisionUnsupported(Precision::Fp16),
        _ if !probe.supports_shape(request.shape) => DeviceRefusal::ShapeUnsupported,
        _ => DeviceRefusal::EffectUnsupported,
    }
}

// ---------------------------------------------------------------------------
// Execution policy: strict versus auto-fallback
// ---------------------------------------------------------------------------

/// Why a dispatch or a selection left the backend the caller named.
///
/// This is a category, not a diagnostic message. The requested/actual pair
/// travels in the [`PolicySelection`] or [`ExecutionReceipt`] that carries this
/// value, and a request that could not run at all is reported as a refused
/// selection holding the concrete [`DeviceRefusal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FallbackCause {
    /// No backend was requested; the automatic priority order chose this lane.
    AutomaticSelection,
    /// The explicitly requested lane could not run the request.
    RequestedUnavailable,
    /// No accelerator could run the request; the CPU reference lane served it.
    CpuReference,
}

impl FallbackCause {
    /// Stable identifier for diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AutomaticSelection => "automatic_selection",
            Self::RequestedUnavailable => "requested_unavailable",
            Self::CpuReference => "cpu_reference",
        }
    }
}

impl fmt::Display for FallbackCause {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Result of a mode-aware device selection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PolicySelection {
    /// The lane that will run the request, plus why it is not the requested one.
    Selected {
        /// Backend that will execute the request.
        backend: Backend,
        /// `None` only when the selected backend *is* the explicitly requested one.
        fallback: Option<FallbackCause>,
    },
    /// Nothing may run under this request and policy.
    Refused {
        /// The concrete blocker, named by the same vocabulary as [`select`].
        refusal: DeviceRefusal,
    },
    /// Strict mode was asked to choose on its own. An automatic order is itself
    /// an implicit fallback, so strict mode refuses instead of picking one.
    NoRequestedBackend,
}

impl PolicySelection {
    /// Selected backend, when one was chosen.
    pub fn backend(&self) -> Option<Backend> {
        match self {
            Self::Selected { backend, .. } => Some(*backend),
            Self::Refused { .. } | Self::NoRequestedBackend => None,
        }
    }

    /// Concrete refusal, when the request was refused.
    pub fn refusal(&self) -> Option<&DeviceRefusal> {
        match self {
            Self::Refused { refusal } => Some(refusal),
            Self::Selected { .. } | Self::NoRequestedBackend => None,
        }
    }

    /// Recorded fallback cause, when a different backend was used.
    pub fn fallback(&self) -> Option<FallbackCause> {
        match self {
            Self::Selected { fallback, .. } => *fallback,
            Self::Refused { .. } | Self::NoRequestedBackend => None,
        }
    }

    /// Whether a backend was selected.
    pub fn is_selected(&self) -> bool {
        matches!(self, Self::Selected { .. })
    }

    /// Whether the CPU reference lane will run the request.
    pub fn used_cpu_reference(&self) -> bool {
        self.backend() == Some(Backend::Cpu)
    }
}

/// Select a backend under an explicit [`ExecutionMode`].
///
/// `Strict` requires an explicit request and only ever accepts that request:
/// when it cannot run, the result is a refusal, **never** a CPU substitution or
/// an automatic pick. `AutoFallback` walks the requested backend first, then
/// the documented priority order and finally the CPU reference lane; every
/// selection that is not the explicit request carries the reason.
pub fn select_with_mode(request: DeviceRequest<'_>, mode: ExecutionMode) -> PolicySelection {
    if !request.source_ok || request.shape.0 == 0 || request.shape.1 == 0 {
        let home = request.backend.unwrap_or(Backend::Cpu);
        return PolicySelection::Refused {
            refusal: refusal(&request, home),
        };
    }

    match mode {
        ExecutionMode::Strict => {
            let Some(backend) = request.backend else {
                return PolicySelection::NoRequestedBackend;
            };
            if usable(&request, backend).is_some() {
                PolicySelection::Selected {
                    backend,
                    fallback: None,
                }
            } else {
                PolicySelection::Refused {
                    refusal: refusal(&request, backend),
                }
            }
        }
        ExecutionMode::AutoFallback => {
            let mut candidates = Vec::with_capacity(AUTO_GPU_PRIORITY.len() + 2);
            if let Some(requested) = request.backend {
                candidates.push(requested);
            }
            for backend in AUTO_GPU_PRIORITY {
                if !candidates.contains(&backend) {
                    candidates.push(backend);
                }
            }
            if !candidates.contains(&Backend::Cpu) {
                candidates.push(Backend::Cpu);
            }
            for (index, backend) in candidates.iter().copied().enumerate() {
                if usable(&request, backend).is_none() {
                    continue;
                }
                let fallback = match request.backend {
                    // Index zero is the explicit request itself.
                    Some(_) if index > 0 => Some(FallbackCause::RequestedUnavailable),
                    Some(_) => None,
                    None if backend == Backend::Cpu => Some(FallbackCause::CpuReference),
                    None => Some(FallbackCause::AutomaticSelection),
                };
                return PolicySelection::Selected { backend, fallback };
            }
            let home = request.backend.unwrap_or_else(|| {
                if request.effect_access == Access::Cpu {
                    Backend::Cpu
                } else {
                    AUTO_GPU_PRIORITY
                        .into_iter()
                        .find(|candidate| {
                            request.probes.iter().any(|probe| probe.backend == *candidate)
                        })
                        .unwrap_or(Backend::Cuda)
                }
            });
            PolicySelection::Refused {
                refusal: refusal(&request, home),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Operator-level capability evidence
// ---------------------------------------------------------------------------

/// Stable identity of one algorithm/operator inside the portrait pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OperatorId {
    /// One registered portrait effect row, keyed by its PF number.
    Effect(u32),
    /// A named stage, model or kernel that is not a PF row.
    Named(&'static str),
}

impl OperatorId {
    /// Identity of a portrait effect row.
    pub const fn effect(pf: u32) -> Self {
        Self::Effect(pf)
    }

    /// Identity of a named non-row operator.
    pub const fn named(name: &'static str) -> Self {
        Self::Named(name)
    }
}

impl fmt::Display for OperatorId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Effect(pf) => write!(f, "PF{pf}"),
            Self::Named(name) => f.write_str(name),
        }
    }
}

/// Five independent evidence states for one operator on one backend.
///
/// The fields are stored, never derived from one another: driver readiness
/// does not compile a kernel, a compiled kernel does not prove execution, and
/// execution proves neither numeric agreement nor performance. A device probe
/// can promote at most [`Self::driver_ready`] (via
/// [`OperatorEvidence::from_device_probe`]); the registries that own the other
/// four states are execution receipts and explicit verification records.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct OperatorEvidence {
    /// The runtime/driver for this backend loaded and answered.
    pub driver_ready: bool,
    /// This operator's kernel image exists for the backend.
    pub kernel_compiled: bool,
    /// A real dispatch of this operator produced output on the backend.
    pub real_executed: bool,
    /// The output matched a reference numerically.
    pub numeric_verified: bool,
    /// The operator's performance was measured and accepted.
    pub perf_verified: bool,
}

impl OperatorEvidence {
    /// No evidence at all.
    pub const fn none() -> Self {
        Self {
            driver_ready: false,
            kernel_compiled: false,
            real_executed: false,
            numeric_verified: false,
            perf_verified: false,
        }
    }

    /// Explicit declaration of the two build-time states.
    pub const fn declared(driver_ready: bool, kernel_compiled: bool) -> Self {
        Self {
            driver_ready,
            kernel_compiled,
            real_executed: false,
            numeric_verified: false,
            perf_verified: false,
        }
    }

    /// Evidence a device probe alone can supply.
    ///
    /// Only the driver answer is carried over. `DeviceProbe::kernel_compiled`
    /// describes one probed stage, not every operator on the device, so it is
    /// deliberately **not** promoted here: a present device is not a present
    /// algorithm.
    pub fn from_device_probe(probe: &DeviceProbe) -> Self {
        Self::declared(probe.driver_ready, false)
    }

    /// Set the driver state only.
    pub const fn with_driver_ready(mut self, value: bool) -> Self {
        self.driver_ready = value;
        self
    }

    /// Set this operator's compile state only.
    pub const fn with_kernel_compiled(mut self, value: bool) -> Self {
        self.kernel_compiled = value;
        self
    }

    /// Record a real dispatch of this operator only.
    pub const fn with_real_executed(mut self, value: bool) -> Self {
        self.real_executed = value;
        self
    }

    /// Record numeric verification only.
    pub const fn with_numeric_verified(mut self, value: bool) -> Self {
        self.numeric_verified = value;
        self
    }

    /// Record performance verification only.
    pub const fn with_perf_verified(mut self, value: bool) -> Self {
        self.perf_verified = value;
        self
    }

    /// Whether the driver answered for this backend.
    pub const fn is_device_ready(self) -> bool {
        self.driver_ready
    }

    /// Whether this operator may be attempted: driver ready *and* its own
    /// kernel compiled. This is not an execution claim.
    pub const fn is_executable(self) -> bool {
        self.driver_ready && self.kernel_compiled
    }

    /// Whether a real dispatch of this operator was observed.
    pub const fn has_real_execution(self) -> bool {
        self.real_executed
    }

    /// Whether numeric agreement with a reference was proven.
    pub const fn is_numerically_verified(self) -> bool {
        self.numeric_verified
    }

    /// Whether performance was measured and accepted.
    pub const fn is_perf_verified(self) -> bool {
        self.perf_verified
    }

    /// Both verification axes, on an operator that really executed.
    ///
    /// Verification states are independent to *store*, not to *fabricate*: a
    /// built value carrying both flags without `real_executed` is not proof of
    /// anything and is reported as unverified here.
    pub const fn is_fully_verified(self) -> bool {
        self.real_executed && self.numeric_verified && self.perf_verified
    }

    /// Reject a combination no honest producer can create. Independence is not
    /// licence to fabricate: a later state never exists without its premise.
    pub fn validate(&self) -> Result<(), OperatorEvidenceViolation> {
        if self.kernel_compiled && !self.driver_ready {
            return Err(OperatorEvidenceViolation::KernelWithoutDriver);
        }
        if self.real_executed && !self.is_executable() {
            return Err(OperatorEvidenceViolation::ExecutionWithoutKernel);
        }
        if self.numeric_verified && !self.real_executed {
            return Err(OperatorEvidenceViolation::NumericVerificationWithoutExecution);
        }
        if self.perf_verified && !self.real_executed {
            return Err(OperatorEvidenceViolation::PerformanceVerificationWithoutExecution);
        }
        Ok(())
    }
}

/// An impossible [`OperatorEvidence`] combination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OperatorEvidenceViolation {
    /// A kernel was claimed without a ready driver.
    KernelWithoutDriver,
    /// Execution was claimed without a compiled operator kernel.
    ExecutionWithoutKernel,
    /// Numeric verification was claimed without a real execution.
    NumericVerificationWithoutExecution,
    /// Performance verification was claimed without a real execution.
    PerformanceVerificationWithoutExecution,
}

impl fmt::Display for OperatorEvidenceViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::KernelWithoutDriver => {
                f.write_str("operator kernel claimed without a ready driver")
            }
            Self::ExecutionWithoutKernel => {
                f.write_str("operator execution claimed without a compiled kernel")
            }
            Self::NumericVerificationWithoutExecution => {
                f.write_str("numeric verification claimed without a real execution")
            }
            Self::PerformanceVerificationWithoutExecution => {
                f.write_str("performance verification claimed without a real execution")
            }
        }
    }
}

impl std::error::Error for OperatorEvidenceViolation {}

/// Device-level presence. It is recorded next to operator evidence but is never
/// read as operator readiness.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BackendPresence {
    /// Backend family.
    pub backend: Backend,
    /// The runtime/driver answered.
    pub driver_ready: bool,
}

/// One operator's evidence on one backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OperatorCapability {
    /// Backend the evidence belongs to.
    pub backend: Backend,
    /// Operator the evidence is about.
    pub operator: OperatorId,
    /// The five stored states.
    pub evidence: OperatorEvidence,
}

/// Operator-level hardware capability ledger.
///
/// The registry answers "can *this operator* run on *this backend*", never
/// "does the device exist". Registering a device lane or a ready
/// [`DeviceProbe`] changes only [`BackendPresence`]; an operator becomes
/// executable only through an explicit [`Self::declare`], and any state after
/// `kernel_compiled` only through [`Self::record_receipt`] or the explicit
/// verification markers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OperatorCapabilityRegistry {
    backends: Vec<BackendPresence>,
    operators: Vec<OperatorCapability>,
}

impl OperatorCapabilityRegistry {
    /// Empty registry: no device lane, no operator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record whether a backend lane is present. This never touches operators.
    pub fn register_backend(&mut self, backend: Backend, driver_ready: bool) {
        let presence = BackendPresence {
            backend,
            driver_ready,
        };
        if let Some(existing) = self.backends.iter_mut().find(|entry| entry.backend == backend) {
            *existing = presence;
            return;
        }
        self.backends.push(presence);
    }

    /// Record a device probe. Only its driver answer is kept: the probe's
    /// device-level kernel flag is not any operator's kernel.
    pub fn register_probe(&mut self, probe: &DeviceProbe) {
        self.register_backend(probe.backend, probe.driver_ready);
    }

    /// Device-level presence for `backend`.
    pub fn backend_presence(&self, backend: Backend) -> Option<BackendPresence> {
        self.backends
            .iter()
            .copied()
            .find(|entry| entry.backend == backend)
    }

    /// Declare (or replace) one operator's evidence, returning the previous
    /// value when the entry existed.
    pub fn declare(
        &mut self,
        backend: Backend,
        operator: OperatorId,
        evidence: OperatorEvidence,
    ) -> Option<OperatorEvidence> {
        if let Some(entry) = self
            .operators
            .iter_mut()
            .find(|entry| entry.backend == backend && entry.operator == operator)
        {
            return Some(std::mem::replace(&mut entry.evidence, evidence));
        }
        self.operators.push(OperatorCapability {
            backend,
            operator,
            evidence,
        });
        None
    }

    /// Evidence for one operator, when it was declared.
    pub fn evidence(&self, backend: Backend, operator: OperatorId) -> Option<&OperatorEvidence> {
        self.operators
            .iter()
            .find(|entry| entry.backend == backend && entry.operator == operator)
            .map(|entry| &entry.evidence)
    }

    /// Whether this operator may be attempted on this backend. A declared
    /// operator with a compiled kernel is the *only* way this is true; a device
    /// lane alone never is.
    pub fn operator_usable(&self, backend: Backend, operator: OperatorId) -> bool {
        self.evidence(backend, operator)
            .is_some_and(|evidence| evidence.is_executable())
    }

    /// Whether a real dispatch of this operator on this backend was recorded.
    pub fn operator_executed(&self, backend: Backend, operator: OperatorId) -> bool {
        self.evidence(backend, operator)
            .is_some_and(|evidence| evidence.has_real_execution())
    }

    /// Every declared operator.
    pub fn operators(&self) -> impl Iterator<Item = &OperatorCapability> {
        self.operators.iter()
    }

    /// Declared operator entries.
    pub fn declared_count(&self) -> usize {
        self.operators.len()
    }

    /// Entries with a ready driver and a compiled kernel.
    pub fn executable_count(&self) -> usize {
        self.operators
            .iter()
            .filter(|entry| entry.evidence.is_executable())
            .count()
    }

    /// Entries with a recorded real execution.
    pub fn executed_count(&self) -> usize {
        self.operators
            .iter()
            .filter(|entry| entry.evidence.has_real_execution())
            .count()
    }

    /// Entries with numeric verification.
    pub fn numeric_verified_count(&self) -> usize {
        self.operators
            .iter()
            .filter(|entry| entry.evidence.is_numerically_verified())
            .count()
    }

    /// Entries with performance verification.
    pub fn perf_verified_count(&self) -> usize {
        self.operators
            .iter()
            .filter(|entry| entry.evidence.is_perf_verified())
            .count()
    }

    /// Validate every entry's evidence relationships.
    pub fn validate(&self) -> Result<(), OperatorEvidenceViolation> {
        for entry in &self.operators {
            entry.evidence.validate()?;
        }
        Ok(())
    }

    /// Fold one real dispatch receipt into the operator it actually ran.
    ///
    /// A real execution proves the driver answered and the kernel existed, so
    /// those two states are set together with `real_executed` for *that*
    /// operator and *that* backend only. Numeric and performance verification
    /// are never touched: a dispatch is not a correctness or speed claim.
    ///
    /// Only an operator that was explicitly [`Self::declare`]d on the executing
    /// backend can be promoted. A receipt is evidence about a known lane, never
    /// a way to introduce one: an undeclared `(backend, operator)` pair is
    /// rejected with [`OperatorUpdateError::UnknownOperator`] instead of being
    /// created, so no receipt can unlock an operator the registry never
    /// admitted.
    ///
    /// Callers are responsible for validating the receipt against the
    /// [`ExecutionMode`] it was produced under (`ExecutionReceipt::validate`)
    /// before handing it over.
    pub fn record_receipt(
        &mut self,
        receipt: &ExecutionReceipt,
    ) -> Result<(), OperatorUpdateError> {
        let backend = receipt.actual_backend;
        let operator = receipt.operator;
        let entry = self
            .operators
            .iter_mut()
            .find(|entry| entry.backend == backend && entry.operator == operator)
            .ok_or(OperatorUpdateError::UnknownOperator)?;
        let evidence = &mut entry.evidence;
        evidence.driver_ready = true;
        evidence.kernel_compiled = true;
        evidence.real_executed = true;
        Ok(())
    }

    /// Record numeric verification for an operator that already really ran.
    pub fn mark_numeric_verified(
        &mut self,
        backend: Backend,
        operator: OperatorId,
    ) -> Result<(), OperatorUpdateError> {
        let entry = self
            .operators
            .iter_mut()
            .find(|entry| entry.backend == backend && entry.operator == operator)
            .ok_or(OperatorUpdateError::UnknownOperator)?;
        if !entry.evidence.real_executed {
            return Err(OperatorUpdateError::NotExecuted);
        }
        entry.evidence.numeric_verified = true;
        Ok(())
    }

    /// Record performance verification for an operator that already really ran.
    pub fn mark_perf_verified(
        &mut self,
        backend: Backend,
        operator: OperatorId,
    ) -> Result<(), OperatorUpdateError> {
        let entry = self
            .operators
            .iter_mut()
            .find(|entry| entry.backend == backend && entry.operator == operator)
            .ok_or(OperatorUpdateError::UnknownOperator)?;
        if !entry.evidence.real_executed {
            return Err(OperatorUpdateError::NotExecuted);
        }
        entry.evidence.perf_verified = true;
        Ok(())
    }
}

/// Why an operator evidence update was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OperatorUpdateError {
    /// The operator was never declared on this backend.
    UnknownOperator,
    /// Verification cannot be recorded before a real execution.
    NotExecuted,
}

impl fmt::Display for OperatorUpdateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownOperator => f.write_str("no operator evidence entry for this backend"),
            Self::NotExecuted => {
                f.write_str("verification requires a recorded real execution first")
            }
        }
    }
}

impl std::error::Error for OperatorUpdateError {}

// ---------------------------------------------------------------------------
// Real execution receipts
// ---------------------------------------------------------------------------

/// Bytes moved for one dispatch, by direction.
///
/// Each direction is measured separately, so "not measured" is `None` — never a
/// zero-filled value. `Some(0)` is a *measured* zero; a total is only available
/// when both directions were measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TransferBytes {
    /// Host-to-device (or host-to-accelerator) bytes, when measured.
    pub host_to_device: Option<u64>,
    /// Device-to-host bytes, when measured.
    pub device_to_host: Option<u64>,
}

impl TransferBytes {
    /// Nothing was measured in either direction.
    pub const fn unmeasured() -> Self {
        Self {
            host_to_device: None,
            device_to_host: None,
        }
    }

    /// A measured zero volume: nothing moved.
    pub const ZERO: Self = Self {
        host_to_device: Some(0),
        device_to_host: Some(0),
    };

    /// Construct a fully measured volume from both directions.
    pub const fn new(host_to_device: u64, device_to_host: u64) -> Self {
        Self {
            host_to_device: Some(host_to_device),
            device_to_host: Some(device_to_host),
        }
    }

    /// Total bytes, when both directions were measured. `None` means a
    /// direction was not measured, or the measured sum overflowed `u64`.
    pub fn total(self) -> Option<u64> {
        self.host_to_device?.checked_add(self.device_to_host?)
    }

    /// Whether a fully measured volume overflowed `u64`.
    pub fn overflowed(self) -> bool {
        matches!(
            (self.host_to_device, self.device_to_host),
            (Some(host), Some(device)) if host.checked_add(device).is_none()
        )
    }
}

impl Default for TransferBytes {
    /// Fully unmeasured — the opposite of zero.
    fn default() -> Self {
        Self::unmeasured()
    }
}

/// Where the dispatch's resources physically live.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResourceResidency {
    /// Pageable host RAM.
    HostMemory,
    /// Device-local memory.
    DeviceMemory,
    /// One physical pool shared by CPU and accelerator.
    UnifiedMemory,
    /// Residency was not reported.
    Unknown,
}

/// Who owned the buffers/textures/tensors during a dispatch.
///
/// This is kept separate from the executing backend: an accelerator can own
/// the resources while the CPU executes, or vice versa, and the receipt must
/// say so.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ResourceOwner {
    /// Backend whose memory the dispatch used.
    pub backend: Backend,
    /// Zero-based device index owned by that backend.
    pub device_index: u32,
    /// Physical residency of the resources.
    pub residency: ResourceResidency,
}

/// One dispatch's real execution receipt.
///
/// This is the `aurora-portrait` half of the AAPE dispatch receipt: it carries
/// the same axes as `aurora_performance_contracts::DispatchReceipt` —
/// requested/actual backend, transfer volume, elapsed time and a fallback
/// reason — plus allocation/synchronisation counters and a
/// [`ResourceOwner`] kept separate from the executing backend. The portable
/// performance-contract crate stays dependency-free, so the vocabulary is
/// mirrored here rather than imported.
///
/// Every field is a fact, not an intention. Counters and timings are
/// [`Option`], and so is each transfer direction: `None` means "not measured",
/// never zero, and a consumer must not substitute a default.
/// `requested_backend` is `None` only when the policy was allowed to choose
/// (auto-fallback).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionReceipt {
    /// Operator that was dispatched.
    pub operator: OperatorId,
    /// Backend the caller asked for, when it asked for one.
    pub requested_backend: Option<Backend>,
    /// Backend that actually executed (or refused) the work.
    pub actual_backend: Backend,
    /// Backend and memory that owned the resources.
    pub resource_owner: ResourceOwner,
    /// Bytes moved in each direction; an unmeasured direction stays `None`.
    pub transfer_bytes: TransferBytes,
    /// Allocations made, when measured.
    pub alloc_count: Option<u64>,
    /// Synchronisation points, when measured.
    pub sync_count: Option<u64>,
    /// End-to-end elapsed nanoseconds, when measured.
    pub elapsed_ns: Option<u64>,
    /// Why execution did not happen on the requested backend.
    pub fallback_reason: Option<FallbackCause>,
}

impl ExecutionReceipt {
    /// Total transferred bytes, when both directions were measured.
    ///
    /// `None` means a direction was not measured, or the measured sum overflowed
    /// `u64`; [`Self::validate`] is what tells those two apart.
    pub fn transfer_total(&self) -> Option<u64> {
        self.transfer_bytes.total()
    }

    /// Whether the work landed on the requested backend. A policy-driven
    /// selection (`requested_backend == None`) never counts as requested.
    pub fn executed_as_requested(&self) -> bool {
        self.requested_backend == Some(self.actual_backend)
    }

    /// Validate the receipt against the policy it was produced under.
    ///
    /// `Strict` allows only the explicitly requested backend and no recorded
    /// fallback. `AutoFallback` allows any backend, but a receipt that moved
    /// away from the request must say why.
    pub fn validate(&self, mode: ExecutionMode) -> Result<(), ReceiptViolation> {
        // An unmeasured direction is legitimate, an overflowing sum is not.
        if self.transfer_bytes.overflowed() {
            return Err(ReceiptViolation::TransferOverflow);
        }
        if self.resource_owner.backend == Backend::Cpu
            && self.resource_owner.residency == ResourceResidency::DeviceMemory
        {
            return Err(ReceiptViolation::CpuOwnerOnDeviceMemory);
        }
        match mode {
            ExecutionMode::Strict => {
                let Some(requested) = self.requested_backend else {
                    return Err(ReceiptViolation::MissingRequestedBackend);
                };
                if requested != self.actual_backend {
                    return Err(ReceiptViolation::BackendSubstituted {
                        requested,
                        actual: self.actual_backend,
                    });
                }
                if self.fallback_reason.is_some() {
                    return Err(ReceiptViolation::FallbackRecordedUnderStrict {
                        requested,
                        actual: self.actual_backend,
                    });
                }
            }
            ExecutionMode::AutoFallback => {
                let moved = self.requested_backend != Some(self.actual_backend);
                if moved && self.fallback_reason.is_none() {
                    return Err(ReceiptViolation::UnrecordedFallback {
                        requested: self.requested_backend,
                        actual: self.actual_backend,
                    });
                }
            }
        }
        Ok(())
    }
}

/// Typed refusal from [`ExecutionReceipt::validate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReceiptViolation {
    /// Strict mode requires an explicit requested backend.
    MissingRequestedBackend,
    /// Strict mode executed on a backend other than the requested one.
    BackendSubstituted {
        /// Requested backend.
        requested: Backend,
        /// Backend that executed.
        actual: Backend,
    },
    /// Strict mode recorded a fallback even though it executed as requested.
    FallbackRecordedUnderStrict {
        /// Requested backend.
        requested: Backend,
        /// Backend that executed.
        actual: Backend,
    },
    /// Auto-fallback moved away from the request without recording why.
    UnrecordedFallback {
        /// Requested backend, when one was given.
        requested: Option<Backend>,
        /// Backend that executed.
        actual: Backend,
    },
    /// The measured transfer byte sum overflowed `u64`.
    TransferOverflow,
    /// A CPU-owned resource was reported as device-local memory.
    CpuOwnerOnDeviceMemory,
}

impl fmt::Display for ReceiptViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingRequestedBackend => {
                f.write_str("strict execution requires an explicitly requested backend")
            }
            Self::BackendSubstituted { requested, actual } => write!(
                f,
                "strict execution requested {requested}, but {actual} executed"
            ),
            Self::FallbackRecordedUnderStrict { requested, actual } => write!(
                f,
                "strict execution on {requested}/{actual} must not record a fallback"
            ),
            Self::UnrecordedFallback { requested, actual } => match requested {
                Some(requested) => write!(
                    f,
                    "execution moved from {requested} to {actual} without a recorded fallback reason"
                ),
                None => write!(
                    f,
                    "an automatic selection ran on {actual} without a recorded fallback reason"
                ),
            },
            Self::TransferOverflow => f.write_str("transfer byte count overflowed u64"),
            Self::CpuOwnerOnDeviceMemory => {
                f.write_str("a CPU-owned resource cannot reside in device memory")
            }
        }
    }
}

impl std::error::Error for ReceiptViolation {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autotune::ExecutionMode;

    const GOOD: DeviceProbe = DeviceProbe {
        backend: Backend::Cuda,
        driver_ready: true,
        kernel_compiled: true,
        fp32: true,
        fp16: true,
        max_width: 8192,
        max_height: 8192,
    };

    const METAL: DeviceProbe = DeviceProbe {
        backend: Backend::Metal,
        driver_ready: true,
        kernel_compiled: true,
        fp32: true,
        fp16: true,
        max_width: 4096,
        max_height: 4096,
    };

    fn request<'a>(backend: Option<Backend>, probes: &'a [DeviceProbe]) -> DeviceRequest<'a> {
        DeviceRequest {
            backend,
            effect_access: Access::GpuPlanned,
            effect_gpu_ready: true,
            source_ok: true,
            shape: (4096, 4096),
            precision: Precision::Fp16,
            probes,
        }
    }

    #[test]
    fn real_good_probe_with_ready_selects_cuda_or_metal() {
        assert_eq!(select(request(None, &[GOOD])), Selection::Selected(Backend::Cuda));
        assert_eq!(select(request(None, &[METAL])), Selection::Selected(Backend::Metal));
        assert_eq!(select(request(Some(Backend::Cuda), &[GOOD])), Selection::Selected(Backend::Cuda));
        assert_eq!(select(request(Some(Backend::Metal), &[METAL])), Selection::Selected(Backend::Metal));
    }

    #[test]
    fn gpu_ready_alone_is_not_sufficient() {
        assert!(matches!(select(request(Some(Backend::Cuda), &[])), Selection::Refused(_)));
        let mut bad = GOOD;
        bad.driver_ready = false;
        assert!(matches!(select(request(Some(Backend::Cuda), &[bad])), Selection::Refused(_)));
        bad.driver_ready = true;
        bad.kernel_compiled = false;
        assert!(matches!(select(request(Some(Backend::Cuda), &[bad])), Selection::Refused(_)));
        bad.kernel_compiled = true;
        bad.fp16 = false;
        assert!(matches!(select(request(Some(Backend::Cuda), &[bad])), Selection::Refused(_)));
        let mut refused = request(Some(Backend::Cuda), &[GOOD]);
        refused.effect_access = Access::Refused;
        assert!(matches!(select(refused), Selection::Refused(_)));
    }

    #[test]
    fn ready_false_rejects_even_good_probe() {
        let mut no_ready = request(Some(Backend::Cuda), &[GOOD]);
        no_ready.effect_gpu_ready = false;
        assert!(matches!(select(no_ready), Selection::Refused(_)));
    }

    #[test]
    fn cpu_requires_cpu_access_and_fp32() {
        let mut cpu_request = request(Some(Backend::Cpu), &[]);
        cpu_request.effect_access = Access::Cpu;
        cpu_request.precision = Precision::Fp32;
        assert_eq!(select(cpu_request.clone()), Selection::Selected(Backend::Cpu));
        cpu_request.precision = Precision::Fp16;
        assert!(matches!(select(cpu_request.clone()), Selection::Refused(_)));
    }

    #[test]
    fn auto_rejects_invalid_requests() {
        let mut missing = request(None, &[GOOD]);
        missing.source_ok = false;
        assert!(matches!(select(missing), Selection::Refused(DeviceRefusal::SourceUnavailable)));
        let mut refused = request(None, &[GOOD]);
        refused.effect_access = Access::Refused;
        assert!(matches!(select(refused), Selection::Refused(_)));
        let mut empty = request(None, &[GOOD]);
        empty.shape = (0, 4096);
        assert!(matches!(select(empty), Selection::Refused(DeviceRefusal::ShapeUnsupported)));
    }

    /// A CPU-recovered effect whose GPU stage is ready. `usable` allows this on
    /// a GPU, so every refusal below must name the real blocker, never
    /// `EffectUnsupported`.
    fn cpu_stage<'a>(backend: Backend, probes: &'a [DeviceProbe]) -> DeviceRequest<'a> {
        let mut req = request(Some(backend), probes);
        req.effect_access = Access::Cpu;
        req.precision = Precision::Fp32;
        req
    }

    #[test]
    fn cpu_effect_takes_a_gpu_stage() {
        assert_eq!(
            select(cpu_stage(Backend::Cuda, &[GOOD])),
            Selection::Selected(Backend::Cuda)
        );
        assert_eq!(
            select(cpu_stage(Backend::Metal, &[METAL])),
            Selection::Selected(Backend::Metal)
        );
        // Auto prefers the GPU stage over CPU when both are usable.
        let mut auto = request(None, &[GOOD]);
        auto.effect_access = Access::Cpu;
        auto.precision = Precision::Fp32;
        assert_eq!(
            select(auto),
            Selection::Selected(Backend::Cuda)
        );
    }

    #[test]
    fn cpu_stage_refusal_names_the_missing_probe() {
        assert_eq!(
            select(cpu_stage(Backend::Cuda, &[])),
            Selection::Refused(DeviceRefusal::BackendUnavailable(
                "no caller-probe reports NVIDIA CUDA"
            ))
        );
        assert_eq!(
            select(cpu_stage(Backend::Metal, &[])),
            Selection::Refused(DeviceRefusal::BackendUnavailable(
                "no caller-probe reports Apple Metal"
            ))
        );
    }

    #[test]
    fn cpu_stage_refusal_names_driver_kernel_precision_shape() {
        let mut no_driver = GOOD;
        no_driver.driver_ready = false;
        assert_eq!(
            select(cpu_stage(Backend::Cuda, &[no_driver])),
            Selection::Refused(DeviceRefusal::BackendUnavailable("driver not ready"))
        );

        let mut no_kernel = GOOD;
        no_kernel.kernel_compiled = false;
        assert_eq!(
            select(cpu_stage(Backend::Cuda, &[no_kernel])),
            Selection::Refused(DeviceRefusal::KernelMissing)
        );

        let mut no_fp32 = GOOD;
        no_fp32.fp32 = false;
        assert_eq!(
            select(cpu_stage(Backend::Cuda, &[no_fp32])),
            Selection::Refused(DeviceRefusal::PrecisionUnsupported(Precision::Fp32))
        );

        let mut small = GOOD;
        small.max_width = 1024;
        assert_eq!(
            select(cpu_stage(Backend::Cuda, &[small])),
            Selection::Refused(DeviceRefusal::ShapeUnsupported)
        );
    }

    #[test]
    fn cpu_refusal_names_precision_and_access() {
        let mut fp16 = request(Some(Backend::Cpu), &[]);
        fp16.effect_access = Access::Cpu;
        fp16.precision = Precision::Fp16;
        assert_eq!(
            select(fp16),
            Selection::Refused(DeviceRefusal::PrecisionUnsupported(Precision::Fp16))
        );

        // A GPU-only effect asked for CPU is an effect/backend mismatch.
        let mut gpu_only = request(Some(Backend::Cpu), &[GOOD]);
        gpu_only.precision = Precision::Fp32;
        assert_eq!(
            select(gpu_only),
            Selection::Refused(DeviceRefusal::EffectUnsupported)
        );
    }

    #[test]
    fn auto_reporting_cpu_effect_names_the_cpu_blocker() {
        let mut req = request(None, &[]);
        req.effect_access = Access::Cpu;
        req.effect_gpu_ready = false;
        req.precision = Precision::Fp16;
        assert_eq!(
            select(req),
            Selection::Refused(DeviceRefusal::PrecisionUnsupported(Precision::Fp16))
        );
    }

    const VULKAN: DeviceProbe = DeviceProbe {
        backend: Backend::Vulkan,
        driver_ready: true,
        kernel_compiled: true,
        fp32: true,
        fp16: true,
        max_width: 8192,
        max_height: 8192,
    };

    const NPU: DeviceProbe = DeviceProbe {
        backend: Backend::Npu,
        driver_ready: true,
        kernel_compiled: true,
        fp32: true,
        fp16: true,
        max_width: 4096,
        max_height: 4096,
    };

    #[test]
    fn auto_priority_orders_cuda_metal_vulkan_cpu() {
        // All three GPU backends available -> CUDA wins.
        assert_eq!(
            select(request(None, &[VULKAN, METAL, GOOD])),
            Selection::Selected(Backend::Cuda)
        );
        // CUDA absent, Metal & Vulkan available -> Metal wins.
        assert_eq!(
            select(request(None, &[VULKAN, METAL])),
            Selection::Selected(Backend::Metal)
        );
        // Only Vulkan available (AMD/Intel/Snapdragon Adreno) -> Vulkan wins.
        assert_eq!(
            select(request(None, &[VULKAN])),
            Selection::Selected(Backend::Vulkan)
        );
        // No GPU available for CPU-capable FP32 effect -> falls back to CPU.
        let mut cpu_fallback = request(None, &[]);
        cpu_fallback.effect_access = Access::Cpu;
        cpu_fallback.precision = Precision::Fp32;
        assert_eq!(select(cpu_fallback), Selection::Selected(Backend::Cpu));
    }

    #[test]
    fn vulkan_and_npu_explicit_selection_and_refusals() {
        assert_eq!(
            select(request(Some(Backend::Vulkan), &[VULKAN])),
            Selection::Selected(Backend::Vulkan)
        );
        assert_eq!(
            select(request(Some(Backend::Npu), &[NPU])),
            Selection::Selected(Backend::Npu)
        );
        assert_eq!(
            select(cpu_stage(Backend::Vulkan, &[])),
            Selection::Refused(DeviceRefusal::BackendUnavailable(
                "no caller-probe reports Vulkan/WGPU compute"
            ))
        );
        assert_eq!(
            select(cpu_stage(Backend::Npu, &[])),
            Selection::Refused(DeviceRefusal::BackendUnavailable(
                "no caller-probe reports NPU accelerator (Hexagon/ANE)"
            ))
        );

        let mut broken_vk = VULKAN;
        broken_vk.kernel_compiled = false;
        assert_eq!(
            select(request(Some(Backend::Vulkan), &[broken_vk])),
            Selection::Refused(DeviceRefusal::KernelMissing)
        );

        let mut no_fp16_npu = NPU;
        no_fp16_npu.fp16 = false;
        assert_eq!(
            select(request(Some(Backend::Npu), &[no_fp16_npu])),
            Selection::Refused(DeviceRefusal::PrecisionUnsupported(Precision::Fp16))
        );
    }

    #[test]
    fn auto_falls_back_from_unusable_vulkan_to_cpu_or_reports_vulkan_blocker() {
        let mut broken_vk = VULKAN;
        broken_vk.driver_ready = false;
        let probes = [broken_vk];

        // CPU-capable FP32 effect degrades cleanly from unusable Vulkan to CPU.
        let mut cpu_req = request(None, &probes);
        cpu_req.effect_access = Access::Cpu;
        cpu_req.precision = Precision::Fp32;
        assert_eq!(select(cpu_req), Selection::Selected(Backend::Cpu));

        // GPU-only effect reports the actual Vulkan driver blocker rather than
        // claiming CUDA is missing.
        let gpu_only = request(None, &probes);
        assert_eq!(
            select(gpu_only),
            Selection::Refused(DeviceRefusal::BackendUnavailable("driver not ready"))
        );
    }

    #[test]
    fn npu_is_reserved_and_not_auto_selected_without_explicit_request() {
        let mut cpu_req = request(None, &[NPU]);
        cpu_req.effect_access = Access::Cpu;
        cpu_req.precision = Precision::Fp32;
        assert_eq!(select(cpu_req), Selection::Selected(Backend::Cpu));
        assert!(Backend::Vulkan.is_gpu());
        assert!(!Backend::Npu.is_gpu());
        assert!(Backend::Npu.is_accelerator());
        assert_eq!(Backend::Vulkan.as_str(), "vulkan");
        assert_eq!(Backend::Npu.as_str(), "npu");
    }

    // -----------------------------------------------------------------------
    // A03: strict policy versus auto-fallback
    // -----------------------------------------------------------------------

    #[test]
    fn strict_mode_never_substitutes_the_cpu_reference() {
        // The CPU lane can serve this effect, but the caller asked for CUDA and
        // no CUDA device answered: strict refuses instead of downgrading.
        let req = cpu_stage(Backend::Cuda, &[]);
        assert_eq!(
            select_with_mode(req.clone(), ExecutionMode::Strict),
            PolicySelection::Refused {
                refusal: DeviceRefusal::BackendUnavailable(
                    "no caller-probe reports NVIDIA CUDA"
                )
            }
        );

        // The same request under auto-fallback may take the CPU lane, but only
        // with the reason recorded.
        assert_eq!(
            select_with_mode(req, ExecutionMode::AutoFallback),
            PolicySelection::Selected {
                backend: Backend::Cpu,
                fallback: Some(FallbackCause::RequestedUnavailable),
            }
        );

        // Strict does not pick a backend on its own either: an automatic order
        // is itself an implicit fallback.
        let mut auto_request = request(None, &[GOOD]);
        auto_request.effect_access = Access::Cpu;
        auto_request.precision = Precision::Fp32;
        assert_eq!(
            select_with_mode(auto_request, ExecutionMode::Strict),
            PolicySelection::NoRequestedBackend
        );

        // With the requested lane really usable, strict selects it and records
        // no fallback at all.
        let explicit = request(Some(Backend::Cuda), &[GOOD]);
        assert_eq!(
            select_with_mode(explicit, ExecutionMode::Strict),
            PolicySelection::Selected {
                backend: Backend::Cuda,
                fallback: None,
            }
        );
    }

    #[test]
    fn auto_fallback_records_every_non_requested_lane() {
        let auto_gpu = request(None, &[GOOD]);
        let selection = select_with_mode(auto_gpu, ExecutionMode::AutoFallback);
        assert_eq!(
            selection,
            PolicySelection::Selected {
                backend: Backend::Cuda,
                fallback: Some(FallbackCause::AutomaticSelection),
            }
        );
        assert!(!selection.used_cpu_reference());

        let mut cpu_only = request(None, &[]);
        cpu_only.effect_access = Access::Cpu;
        cpu_only.precision = Precision::Fp32;
        let selection = select_with_mode(cpu_only, ExecutionMode::AutoFallback);
        assert_eq!(
            selection,
            PolicySelection::Selected {
                backend: Backend::Cpu,
                fallback: Some(FallbackCause::CpuReference),
            }
        );
        assert!(selection.used_cpu_reference());
        assert_eq!(selection.fallback(), Some(FallbackCause::CpuReference));

        // A requested lane that works is not a fallback.
        let requested = select_with_mode(
            request(Some(Backend::Cuda), &[GOOD]),
            ExecutionMode::AutoFallback,
        );
        assert_eq!(
            requested,
            PolicySelection::Selected {
                backend: Backend::Cuda,
                fallback: None,
            }
        );
        assert_eq!(requested.backend(), Some(Backend::Cuda));
        assert!(requested.is_selected());
    }

    // -----------------------------------------------------------------------
    // A02: operator-level capability evidence
    // -----------------------------------------------------------------------

    #[test]
    fn a_ready_probe_does_not_unlock_an_operator() {
        let mut registry = OperatorCapabilityRegistry::new();
        registry.register_probe(&GOOD);
        assert!(
            registry
                .backend_presence(Backend::Cuda)
                .is_some_and(|presence| presence.driver_ready)
        );

        let whitening = OperatorId::effect(90005);
        assert_eq!(registry.declared_count(), 0);
        assert!(
            !registry.operator_usable(Backend::Cuda, whitening),
            "a ready device is not a ready algorithm"
        );
        assert!(!registry.operator_executed(Backend::Cuda, whitening));

        // Only an explicit operator declaration makes it executable, and even
        // then it is not an execution claim.
        registry.declare(
            Backend::Cuda,
            whitening,
            OperatorEvidence::declared(true, true),
        );
        assert!(registry.operator_usable(Backend::Cuda, whitening));
        assert!(
            !registry.operator_executed(Backend::Cuda, whitening),
            "a compiled kernel is not a real execution"
        );

        // A probe can promote the driver state at most; its per-stage kernel
        // flag must not leak into every operator.
        let from_probe = OperatorEvidence::from_device_probe(&GOOD);
        assert!(from_probe.is_device_ready());
        assert!(
            !from_probe.is_executable(),
            "the probe's kernel flag belongs to one stage, not to this operator"
        );
    }

    #[test]
    fn operator_states_are_independent_and_promotions_are_gated() {
        let mut registry = OperatorCapabilityRegistry::new();
        let whitening = OperatorId::effect(90005);
        registry.declare(
            Backend::Cuda,
            whitening,
            OperatorEvidence::declared(true, true),
        );

        // Verification cannot precede execution on this operator.
        assert_eq!(
            registry.mark_numeric_verified(Backend::Cuda, whitening),
            Err(OperatorUpdateError::NotExecuted)
        );
        assert_eq!(
            registry.mark_perf_verified(Backend::Cuda, whitening),
            Err(OperatorUpdateError::NotExecuted)
        );
        assert_eq!(
            registry.mark_numeric_verified(Backend::Cuda, OperatorId::effect(1)),
            Err(OperatorUpdateError::UnknownOperator)
        );

        // A receipt proves execution for its own operator only, and promotes
        // neither verification axis.
        registry
            .record_receipt(&sample_receipt(Some(Backend::Cuda), Backend::Cuda))
            .unwrap();
        assert!(registry.operator_executed(Backend::Cuda, whitening));
        assert_eq!(
            registry.evidence(Backend::Cuda, whitening),
            Some(&OperatorEvidence::declared(true, true).with_real_executed(true))
        );
        assert_eq!(registry.numeric_verified_count(), 0);
        assert_eq!(registry.perf_verified_count(), 0);

        registry
            .mark_numeric_verified(Backend::Cuda, whitening)
            .unwrap();
        assert_eq!(registry.numeric_verified_count(), 1);
        assert_eq!(
            registry.perf_verified_count(),
            0,
            "numeric agreement is not a performance claim"
        );
        registry.mark_perf_verified(Backend::Cuda, whitening).unwrap();
        assert!(registry
            .evidence(Backend::Cuda, whitening)
            .is_some_and(|evidence| evidence.is_fully_verified()));

        // Impossible combinations are rejected rather than silently accepted.
        assert_eq!(
            OperatorEvidence::none().with_kernel_compiled(true).validate(),
            Err(OperatorEvidenceViolation::KernelWithoutDriver)
        );
        assert_eq!(
            OperatorEvidence::none().with_real_executed(true).validate(),
            Err(OperatorEvidenceViolation::ExecutionWithoutKernel)
        );
        assert_eq!(
            OperatorEvidence::declared(true, true)
                .with_numeric_verified(true)
                .validate(),
            Err(OperatorEvidenceViolation::NumericVerificationWithoutExecution)
        );
        assert_eq!(
            OperatorEvidence::declared(true, true)
                .with_perf_verified(true)
                .validate(),
            Err(OperatorEvidenceViolation::PerformanceVerificationWithoutExecution)
        );
        assert!(registry.validate().is_ok());

        // A receipt for a pair that was never declared must not create it.
        let mut undeclared = OperatorCapabilityRegistry::new();
        assert_eq!(
            undeclared.record_receipt(&sample_receipt(Some(Backend::Cuda), Backend::Cuda)),
            Err(OperatorUpdateError::UnknownOperator)
        );
        assert_eq!(undeclared.declared_count(), 0);
        assert!(!undeclared.operator_executed(Backend::Cuda, whitening));

        // Both verification flags without execution are not "fully verified".
        assert!(!OperatorEvidence::declared(true, true)
            .with_numeric_verified(true)
            .with_perf_verified(true)
            .is_fully_verified());
    }

    // -----------------------------------------------------------------------
    // A06: unified real execution receipt
    // -----------------------------------------------------------------------

    fn sample_receipt(requested: Option<Backend>, actual: Backend) -> ExecutionReceipt {
        ExecutionReceipt {
            operator: OperatorId::effect(90005),
            requested_backend: requested,
            actual_backend: actual,
            resource_owner: ResourceOwner {
                backend: actual,
                device_index: 0,
                residency: if actual == Backend::Cpu {
                    ResourceResidency::HostMemory
                } else {
                    ResourceResidency::DeviceMemory
                },
            },
            transfer_bytes: TransferBytes::new(32 * 1024 * 1024, 8 * 1024 * 1024),
            alloc_count: Some(9),
            sync_count: Some(2),
            elapsed_ns: Some(19_000_000),
            fallback_reason: match requested {
                Some(requested) if requested == actual => None,
                Some(_) => Some(FallbackCause::RequestedUnavailable),
                None => Some(FallbackCause::AutomaticSelection),
            },
        }
    }

    #[test]
    fn a_receipt_records_every_axis_and_validates_against_the_mode() {
        let exact = sample_receipt(Some(Backend::Cuda), Backend::Cuda);
        assert_eq!(exact.transfer_total(), Some(40 * 1024 * 1024));
        assert_eq!(exact.alloc_count, Some(9));
        assert_eq!(exact.sync_count, Some(2));
        assert_eq!(exact.elapsed_ns, Some(19_000_000));
        assert_eq!(exact.resource_owner.backend, Backend::Cuda);
        assert_eq!(exact.resource_owner.residency, ResourceResidency::DeviceMemory);
        assert!(exact.executed_as_requested());
        assert_eq!(exact.validate(ExecutionMode::Strict), Ok(()));
        assert_eq!(exact.validate(ExecutionMode::AutoFallback), Ok(()));

        // Strict never accepts substitution or a recorded fallback.
        let substituted = sample_receipt(Some(Backend::Cuda), Backend::Cpu);
        assert_eq!(
            substituted.validate(ExecutionMode::Strict),
            Err(ReceiptViolation::BackendSubstituted {
                requested: Backend::Cuda,
                actual: Backend::Cpu,
            })
        );
        assert_eq!(substituted.validate(ExecutionMode::AutoFallback), Ok(()));
        assert!(!substituted.executed_as_requested());
        assert_eq!(
            substituted.fallback_reason,
            Some(FallbackCause::RequestedUnavailable)
        );

        // Auto-fallback must always say why it moved.
        let silent = ExecutionReceipt {
            fallback_reason: None,
            ..substituted.clone()
        };
        assert_eq!(
            silent.validate(ExecutionMode::AutoFallback),
            Err(ReceiptViolation::UnrecordedFallback {
                requested: Some(Backend::Cuda),
                actual: Backend::Cpu,
            })
        );
        let strict_with_fallback = ExecutionReceipt {
            fallback_reason: Some(FallbackCause::RequestedUnavailable),
            ..exact.clone()
        };
        assert_eq!(
            strict_with_fallback.validate(ExecutionMode::Strict),
            Err(ReceiptViolation::FallbackRecordedUnderStrict {
                requested: Backend::Cuda,
                actual: Backend::Cuda,
            })
        );

        // A policy-driven selection has no requested backend, which strict
        // refuses outright.
        let automatic = sample_receipt(None, Backend::Cuda);
        assert_eq!(automatic.validate(ExecutionMode::AutoFallback), Ok(()));
        assert_eq!(
            automatic.validate(ExecutionMode::Strict),
            Err(ReceiptViolation::MissingRequestedBackend)
        );

        // Byte overflow and an impossible owner are typed refusals, not zeros.
        let overflow = ExecutionReceipt {
            transfer_bytes: TransferBytes::new(u64::MAX, 1),
            ..exact.clone()
        };
        assert_eq!(
            overflow.validate(ExecutionMode::AutoFallback),
            Err(ReceiptViolation::TransferOverflow)
        );
        let bad_owner = ExecutionReceipt {
            resource_owner: ResourceOwner {
                backend: Backend::Cpu,
                device_index: 0,
                residency: ResourceResidency::DeviceMemory,
            },
            ..exact
        };
        assert_eq!(
            bad_owner.validate(ExecutionMode::AutoFallback),
            Err(ReceiptViolation::CpuOwnerOnDeviceMemory)
        );
    }

    #[test]
    fn unmeasured_receipt_fields_stay_unknown() {
        let receipt = ExecutionReceipt {
            transfer_bytes: TransferBytes::unmeasured(),
            alloc_count: None,
            sync_count: None,
            elapsed_ns: None,
            ..sample_receipt(Some(Backend::Cuda), Backend::Cuda)
        };
        assert_eq!(receipt.transfer_bytes.host_to_device, None);
        assert_eq!(receipt.transfer_bytes.device_to_host, None);
        assert_eq!(
            receipt.transfer_total(),
            None,
            "an unmeasured volume is not a zero volume"
        );
        assert_eq!(receipt.alloc_count, None);
        assert_eq!(receipt.sync_count, None);
        assert_eq!(receipt.elapsed_ns, None);
        assert!(
            receipt.validate(ExecutionMode::Strict).is_ok(),
            "an unmeasured counter is not an invalid receipt"
        );

        // A half-measured volume has no total: summing only the known direction
        // would understate the traffic.
        let half = ExecutionReceipt {
            transfer_bytes: TransferBytes {
                host_to_device: Some(4096),
                device_to_host: None,
            },
            ..receipt.clone()
        };
        assert_eq!(half.transfer_total(), None);
        assert!(half.validate(ExecutionMode::Strict).is_ok());

        // A measured zero is a different fact from "not measured".
        let measured_zero = ExecutionReceipt {
            transfer_bytes: TransferBytes::ZERO,
            ..receipt
        };
        assert_eq!(measured_zero.transfer_total(), Some(0));
        assert!(measured_zero.validate(ExecutionMode::Strict).is_ok());
    }
}
