//! Engine-level cross-platform capability probe, policy installation, and
//! unified AutoTune candidate registry.

use std::fmt;

use aurora_portrait::autotune::{
    AdapterProbeRecord, CandidateSpec, ExecutionMode, TimingSummary, VerificationStatus,
};
use aurora_portrait::device::Backend as PortraitBackend;
use aurora_portrait::platform_runtime::{all_autotune_candidates, probe_all_backends};

use crate::compute::device::{
    Backend as ComputeDeviceBackend, Capabilities, GpuInfo, Precision as ComputePrecision,
};
use crate::compute::mode::ComputeMode as ProductComputeMode;
use crate::compute::policy::install_capabilities;
use crate::contracts::compute::{
    diagnose_backend_selection, BackendCapability, BackendDiagnostic, BackendKind, BackendPolicy,
    FallbackReason, Precision as ContractPrecision,
};
#[cfg(feature = "wgpu-backend")]
use crate::gpu_crossplatform::CrossPlatformGpuEngine;

/// Complete cross-platform probe snapshot combining portrait compute adapters,
/// wgpu cross-platform engine adapters, ONNX Runtime providers, and policy
/// diagnostics.
#[derive(Clone, Debug)]
pub struct PlatformCapabilityReport {
    pub portrait_probes: Vec<AdapterProbeRecord>,
    pub contract_capabilities: Vec<BackendCapability>,
    pub ort_providers: Vec<&'static str>,
    pub auto_diagnostic: BackendDiagnostic,
    pub strict_gpu_diagnostic: BackendDiagnostic,
    /// Structured warnings about conflicting render vs inference environment
    /// switches. Empty when the configuration is consistent.
    pub env_conflicts: Vec<String>,
}

impl PlatformCapabilityReport {
    /// Compatibility alias for [`Self::env_conflicts`].
    pub fn env_conflict_warnings(&self) -> &[String] {
        &self.env_conflicts
    }

    /// Honest per-adapter evidence, one record per probe.
    ///
    /// `driver_ready`, `device_available`, `kernel_compiled` and
    /// `execution_verified` are kept independent: a driver that answered is not
    /// evidence that this stage's kernel compiled, and neither of them is
    /// evidence that a real dispatch succeeded.
    pub fn backend_truth_records(&self) -> Vec<BackendTruthRecord> {
        self.portrait_probes
            .iter()
            .map(BackendTruthRecord::from_probe_record)
            .collect()
    }

    /// Just the independent evidence levels, in probe order.
    pub fn execution_evidence(&self) -> Vec<AdapterExecutionEvidence> {
        self.portrait_probes
            .iter()
            .map(AdapterExecutionEvidence::from_probe_record)
            .collect()
    }

    /// First probe that maps onto `identity`, if the host reported one.
    ///
    /// This is the only channel-safe lookup: `Backend::Metal` has two records
    /// (native MSL and `wgpu` Metal) and they are never interchangeable.
    pub fn probe_for_identity(&self, identity: BackendIdentity) -> Option<&AdapterProbeRecord> {
        self.portrait_probes
            .iter()
            .find(|probe| BackendIdentity::from_probe_record(probe) == identity)
    }
}

/// One logical environment switch affecting compute, with its raw value.
#[derive(Clone, Debug, PartialEq, Eq)]
struct EnvVarSnapshot {
    name: &'static str,
    value: Option<String>,
}

impl EnvVarSnapshot {
    fn capture(name: &'static str) -> Self {
        Self { name, value: std::env::var(name).ok() }
    }

    fn value(&self) -> Option<&str> {
        self.value.as_deref()
    }

    fn is_off(&self) -> bool {
        self.value().is_some_and(|raw| {
            let trimmed = raw.trim();
            matches!(trimmed, "" | "0" | "false" | "FALSE" | "False" | "off" | "OFF")
        })
    }

    fn is_cpu(&self) -> bool {
        self.value()
            .is_some_and(|raw| raw.trim().eq_ignore_ascii_case("cpu"))
    }

    /// `true` when the value explicitly names a GPU backend.
    fn implies_gpu(&self) -> bool {
        self.value().is_some_and(|raw| {
            matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "cuda" | "metal" | "vulkan" | "dx12" | "hip" | "sycl" | "opencl" | "npu" | "gpu"
            )
        })
    }
}

fn ort_providers_use_gpu(providers: Option<&str>) -> bool {
    providers.is_some_and(|raw| {
        raw.split(',').any(|part| {
            matches!(
                part.trim().to_ascii_lowercase().as_str(),
                "cuda" | "tensorrt" | "directml" | "dml" | "coreml"
            )
        })
    })
}

fn ort_providers_use_cpu_only(providers: Option<&str>) -> bool {
    providers.is_some_and(|raw| {
        let mut saw_any = false;
        let mut cpu_only = true;
        for part in raw.split(',') {
            let token = part.trim().to_ascii_lowercase();
            if token.is_empty() {
                continue;
            }
            saw_any = true;
            if token != "cpu" {
                cpu_only = false;
            }
        }
        saw_any && cpu_only
    })
}

fn compute_mode_is_cpu_only(value: Option<&str>) -> bool {
    value.is_some_and(|raw| {
        raw.trim().eq_ignore_ascii_case("cpu")
            || matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "cpu_only" | "cpu-only" | "cpuonly"
            )
            || ProductComputeMode::parse(raw) == Some(ProductComputeMode::CpuOnly)
    })
}

fn compute_mode_requires_gpu(value: Option<&str>) -> bool {
    value.is_some_and(|raw| {
        raw.trim().eq_ignore_ascii_case("gpu")
            || matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "strict_gpu" | "strict-gpu" | "strictgpu" | "gpu_only" | "gpu-only"
            )
            || ProductComputeMode::parse(raw) == Some(ProductComputeMode::StrictGpu)
    })
}

/// Direction a group of environment switches asks for.
///
/// Render switches (`AURORA_GPU`, `AURORA_PORTRAIT_FORCE_CPU`,
/// `AURORA_COMPUTE_MODE`) and inference switches (`AURORA_ORT_PROVIDERS`)
/// are parsed into the same vocabulary, so the two halves of the process can
/// be compared without one of them owning a special case.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConfigDirection {
    /// No switch carries a direction.
    Unspecified,
    /// The switches ask for the CPU reference only.
    CpuOnly,
    /// The switches prefer an accelerator, but may still fall back.
    GpuPreferred,
    /// The switches require an accelerator (`strict_gpu` semantics).
    GpuRequired,
}

impl ConfigDirection {
    /// Stable lowercase identifier for logs and telemetry.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unspecified => "unspecified",
            Self::CpuOnly => "cpu_only",
            Self::GpuPreferred => "gpu_preferred",
            Self::GpuRequired => "gpu_required",
        }
    }

    /// Whether this direction forbids accelerators.
    pub const fn is_cpu_only(self) -> bool {
        matches!(self, Self::CpuOnly)
    }

    /// Whether this direction asks for an accelerator.
    pub const fn is_gpu(self) -> bool {
        matches!(self, Self::GpuPreferred | Self::GpuRequired)
    }

    /// Whether this direction forbids any downgrade to the CPU.
    pub const fn is_required_gpu(self) -> bool {
        matches!(self, Self::GpuRequired)
    }
}

impl fmt::Display for ConfigDirection {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Typed reason a render/inference configuration is contradictory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BackendConfigViolationKind {
    /// Rendering is CPU-only while inference asks for GPU providers.
    RenderCpuVsInferenceGpu,
    /// Rendering asks for a GPU while inference forces the CPU EP.
    RenderGpuVsInferenceCpu,
    /// `strict_gpu` rendering while `AURORA_PORTRAIT_FORCE_CPU` is set.
    StrictRenderWithForceCpu,
    /// `strict_gpu` rendering while native CUDA graph execution is disabled.
    StrictRenderWithCudaGraphDisabled,
    /// GPU inference while native CUDA graph execution is disabled.
    InferenceGpuWithCudaGraphDisabled,
}

impl BackendConfigViolationKind {
    /// Stable lowercase identifier for logs and telemetry.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RenderCpuVsInferenceGpu => "render_cpu_vs_inference_gpu",
            Self::RenderGpuVsInferenceCpu => "render_gpu_vs_inference_cpu",
            Self::StrictRenderWithForceCpu => "strict_render_with_force_cpu",
            Self::StrictRenderWithCudaGraphDisabled => "strict_render_with_cuda_graph_disabled",
            Self::InferenceGpuWithCudaGraphDisabled => "inference_gpu_with_cuda_graph_disabled",
        }
    }
}

impl fmt::Display for BackendConfigViolationKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One contradictory switch combination, with its human-readable explanation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendConfigViolation {
    /// Stable machine-readable cause.
    pub kind: BackendConfigViolationKind,
    /// The same sentence [`detect_compute_env_conflicts`] reports.
    pub message: String,
}

/// Unified render/inference configuration report.
///
/// `requested_execution_mode` is what the switches asked for and
/// `effective_execution_mode` is what a dispatcher must use. The two are always
/// equal: a `strict_gpu` request is never rewritten to `AutoFallback` merely
/// because a contradictory switch is also set — that contradiction is reported
/// as a violation instead.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendConfigReport {
    /// Execution mode the environment requested.
    pub requested_execution_mode: ExecutionMode,
    /// Execution mode a dispatcher must honour.
    pub effective_execution_mode: ExecutionMode,
    /// What the render switches ask for.
    pub render_direction: ConfigDirection,
    /// What the inference switches ask for.
    pub inference_direction: ConfigDirection,
    /// Contradictions, typed and never silently resolved.
    pub violations: Vec<BackendConfigViolation>,
    /// Compatibility view of [`Self::violations`] for the existing detector.
    pub warnings: Vec<String>,
}

impl BackendConfigReport {
    /// `true` when render and inference agree.
    pub fn is_consistent(&self) -> bool {
        self.violations.is_empty()
    }

    /// `true` when a strict request survived validation as strict.
    pub fn strict_preserved(&self) -> bool {
        !(self.requested_execution_mode == ExecutionMode::Strict
            && self.effective_execution_mode != ExecutionMode::Strict)
    }

    /// The violation messages, in report order.
    pub fn violation_messages(&self) -> impl Iterator<Item = &str> + '_ {
        self.violations.iter().map(|violation| violation.message.as_str())
    }
}

/// Detects contradictory compute environment switches.
///
/// The render side is `AURORA_GPU`, `AURORA_PORTRAIT_FORCE_CPU` and
/// `AURORA_COMPUTE_MODE`; the inference side is `AURORA_ORT_PROVIDERS` and
/// `AURORA_NATIVE_CUDA_GRAPH`. A conflict means the two halves of the process
/// would make opposite CPU/GPU choices for the same workload, so it is reported
/// as a structured warning rather than silently resolved here. This function
/// never changes the environment and never dispatches work.
///
/// Spelling notes: render switches accept `cpu`, `cpu_only`, `gpu` and
/// `strict_gpu` (the `ComputeMode::parse` spellings), and a set
/// `AURORA_PORTRAIT_FORCE_CPU` other than `0`/`false` means CPU. Inference
/// providers are read as a comma-separated list; any CUDA/TensorRT/DirectML/
/// CoreML provider means GPU, a list of only `cpu` means CPU. An unset switch
/// carries no direction, so the default host is never reported as a conflict.
pub fn detect_compute_env_conflicts() -> Vec<String> {
    detect_compute_env_conflicts_from(&capture_compute_env())
}

/// Captures the five switches that decide render and inference direction.
fn capture_compute_env() -> [EnvVarSnapshot; 5] {
    [
        EnvVarSnapshot::capture("AURORA_GPU"),
        EnvVarSnapshot::capture("AURORA_PORTRAIT_FORCE_CPU"),
        EnvVarSnapshot::capture("AURORA_COMPUTE_MODE"),
        EnvVarSnapshot::capture("AURORA_ORT_PROVIDERS"),
        EnvVarSnapshot::capture("AURORA_NATIVE_CUDA_GRAPH"),
    ]
}

/// Validates the live render/inference configuration.
pub fn validate_backend_configuration() -> BackendConfigReport {
    validate_backend_configuration_from(&capture_compute_env())
}

fn detect_compute_env_conflicts_from(vars: &[EnvVarSnapshot]) -> Vec<String> {
    validate_backend_configuration_from(vars).warnings
}

/// Single source of truth for render/inference switch semantics.
///
/// Both [`detect_compute_env_conflicts_from`] and
/// [`validate_backend_configuration`] are views of this function, so the string
/// warnings and the typed violations can never drift apart.
fn validate_backend_configuration_from(vars: &[EnvVarSnapshot]) -> BackendConfigReport {
    let gpu = vars.iter().find(|v| v.name == "AURORA_GPU");
    let force_cpu = vars.iter().find(|v| v.name == "AURORA_PORTRAIT_FORCE_CPU");
    let mode = vars.iter().find(|v| v.name == "AURORA_COMPUTE_MODE");
    let ort = vars.iter().find(|v| v.name == "AURORA_ORT_PROVIDERS");
    let cuda_graph = vars.iter().find(|v| v.name == "AURORA_NATIVE_CUDA_GRAPH");

    let mode_requires_gpu = mode.is_some_and(|v| compute_mode_requires_gpu(v.value()));
    let mode_cpu_only = mode.is_some_and(|v| compute_mode_is_cpu_only(v.value()));
    let force_cpu_on = force_cpu.is_some_and(|v| v.value().is_some() && !v.is_off());
    let render_cpu_only = mode_cpu_only || force_cpu_on || gpu.is_some_and(EnvVarSnapshot::is_cpu);
    let render_gpu = gpu.is_some_and(EnvVarSnapshot::implies_gpu) || mode_requires_gpu;
    let ort_gpu = ort.is_some_and(|v| ort_providers_use_gpu(v.value()));
    let ort_cpu_only = ort.is_some_and(|v| ort_providers_use_cpu_only(v.value()));
    let graph_off = cuda_graph.is_some_and(EnvVarSnapshot::is_off);

    // A required GPU keeps its direction even when a contradictory switch also
    // asks for the CPU: the contradiction is a violation, not a downgrade.
    let render_direction = if mode_requires_gpu {
        ConfigDirection::GpuRequired
    } else if render_cpu_only {
        ConfigDirection::CpuOnly
    } else if gpu.is_some_and(EnvVarSnapshot::implies_gpu) {
        ConfigDirection::GpuPreferred
    } else {
        ConfigDirection::Unspecified
    };
    let inference_direction = if ort_gpu {
        ConfigDirection::GpuPreferred
    } else if ort_cpu_only {
        ConfigDirection::CpuOnly
    } else {
        ConfigDirection::Unspecified
    };

    let requested_execution_mode = if mode_requires_gpu {
        ExecutionMode::Strict
    } else {
        ExecutionMode::AutoFallback
    };
    let effective_execution_mode = guard_execution_mode(
        requested_execution_mode,
        execution_mode_for_policy(if mode_requires_gpu {
            BackendPolicy::StrictGpu
        } else {
            BackendPolicy::Auto
        }),
    );

    let mut warnings = Vec::new();
    let mut violations = Vec::new();
    let mut push = |kind: BackendConfigViolationKind, message: String| {
        violations.push(BackendConfigViolation { kind, message: message.clone() });
        warnings.push(message);
    };

    if render_cpu_only && ort_gpu {
        push(
            BackendConfigViolationKind::RenderCpuVsInferenceGpu,
            format!(
                "AURORA_GPU/AURORA_PORTRAIT_FORCE_CPU/AURORA_COMPUTE_MODE request CPU-only rendering, but AURORA_ORT_PROVIDERS={} selects GPU inference providers",
                ort.and_then(EnvVarSnapshot::value).unwrap_or("")
            ),
        );
    }
    if render_gpu && ort_cpu_only {
        push(
            BackendConfigViolationKind::RenderGpuVsInferenceCpu,
            format!(
                "AURORA_GPU/AURORA_COMPUTE_MODE request GPU rendering, but AURORA_ORT_PROVIDERS={} forces CPU inference",
                ort.and_then(EnvVarSnapshot::value).unwrap_or("")
            ),
        );
    }
    if mode_requires_gpu && force_cpu_on {
        push(
            BackendConfigViolationKind::StrictRenderWithForceCpu,
            "AURORA_COMPUTE_MODE=strict_gpu requires a GPU, but AURORA_PORTRAIT_FORCE_CPU is set"
                .to_owned(),
        );
    }
    if graph_off && mode_requires_gpu {
        push(
            BackendConfigViolationKind::StrictRenderWithCudaGraphDisabled,
            "AURORA_COMPUTE_MODE=strict_gpu requires a GPU, but AURORA_NATIVE_CUDA_GRAPH disables native CUDA graph execution"
                .to_owned(),
        );
    }
    if graph_off && ort_gpu {
        push(
            BackendConfigViolationKind::InferenceGpuWithCudaGraphDisabled,
            "AURORA_ORT_PROVIDERS selects GPU providers, but AURORA_NATIVE_CUDA_GRAPH disables native CUDA graph execution"
                .to_owned(),
        );
    }

    BackendConfigReport {
        requested_execution_mode,
        effective_execution_mode,
        render_direction,
        inference_direction,
        violations,
        warnings,
    }
}

/// The concrete execution channel behind a portrait [`PortraitBackend`].
///
/// `aurora_portrait::device::Backend::Metal` names a *family*, not a channel:
/// the native Objective-C / MSL bridge ([`Self::NativeMetal`]) and the `wgpu`
/// Metal backend ([`Self::WgpuOnMetal`]) both report `Backend::Metal`. Treating
/// them as one backend hides which pipeline actually ran (hand-written MSL vs.
/// WGSL compiled by `wgpu`), so every evidence, truth and receipt record here
/// names the channel explicitly.
///
/// [`Self::Vulkan`] and [`Self::Dx12`] name the graphics API; in this tree both
/// are reached through `wgpu`. [`Self::Wgpu`] is the escape hatch for a `wgpu`
/// adapter whose API is none of Vulkan, Direct3D 12 or Metal, so an unknown
/// adapter is never labelled as a native lane it does not have.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BackendIdentity {
    /// The CPU reference / SIMD implementation.
    Cpu,
    /// NVIDIA CUDA through the driver API and a loaded PTX module.
    Cuda,
    /// Apple Metal through the native Objective-C / MSL bridge.
    NativeMetal,
    /// Apple Metal through the `wgpu` Metal backend (WGSL over Metal).
    WgpuOnMetal,
    /// Vulkan compute.
    Vulkan,
    /// Direct3D 12 compute.
    Dx12,
    /// AMD HIP / ROCm.
    Hip,
    /// Intel SYCL / Level Zero.
    Sycl,
    /// A `wgpu` adapter whose native API is not Vulkan, Direct3D 12 or Metal.
    Wgpu,
    /// OpenCL.
    OpenCl,
    /// An NPU accelerator family.
    Npu,
}

impl BackendIdentity {
    /// Stable lowercase identifier for diagnostics, logs and receipts.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::NativeMetal => "native_metal",
            Self::WgpuOnMetal => "wgpu_on_metal",
            Self::Vulkan => "vulkan",
            Self::Dx12 => "dx12",
            Self::Hip => "hip",
            Self::Sycl => "sycl",
            Self::Wgpu => "wgpu",
            Self::OpenCl => "opencl",
            Self::Npu => "npu",
        }
    }

    /// Contract family this channel belongs to.
    ///
    /// `NativeMetal` and `WgpuOnMetal` deliberately share [`BackendKind::Metal`]:
    /// the contract speaks families, while this value carries the channel.
    /// `Wgpu` maps to `None` because its graphics API is unknown.
    pub const fn backend_kind(self) -> Option<BackendKind> {
        match self {
            Self::Cpu => Some(BackendKind::Cpu),
            Self::Cuda => Some(BackendKind::Cuda),
            Self::NativeMetal | Self::WgpuOnMetal => Some(BackendKind::Metal),
            Self::Vulkan => Some(BackendKind::Vulkan),
            Self::Dx12 => Some(BackendKind::Dx12),
            Self::Hip => Some(BackendKind::Hip),
            Self::Sycl => Some(BackendKind::Sycl),
            Self::Wgpu => None,
            Self::OpenCl => Some(BackendKind::OpenCl),
            Self::Npu => Some(BackendKind::Npu),
        }
    }

    /// True only for the native MSL channel, not for `wgpu`'s Metal backend.
    pub const fn is_native_metal(self) -> bool {
        matches!(self, Self::NativeMetal)
    }

    /// True when the channel is hosted by `wgpu`.
    pub const fn is_wgpu_hosted(self) -> bool {
        matches!(self, Self::WgpuOnMetal | Self::Vulkan | Self::Dx12 | Self::Wgpu)
    }

    /// Whether opening this channel already compiles the stage's kernel.
    ///
    /// - CPU kernels are compiled into the binary.
    /// - CUDA readiness loads the compiled PTX module (`device_available()`
    ///   calls `open_pixel_fusion()`).
    /// - Native Metal readiness compiles `pixel_fusion.metal` while opening.
    /// - `wgpu` only opens a device during a probe; its WGSL pipelines are
    ///   created lazily on first dispatch, so a probe proves nothing about
    ///   kernel compilation.
    pub const fn compiles_kernels_on_open(self) -> bool {
        matches!(self, Self::Cpu | Self::Cuda | Self::NativeMetal)
    }

    /// Classifies one [`AdapterProbeRecord`] into a channel.
    ///
    /// The two Metal producers are told apart by the record the native probe
    /// emits: its API is `MSL` and its driver is `Metal.framework`. A `wgpu`
    /// adapter reports the driver string of the `wgpu` backend instead.
    pub fn from_probe_record(record: &AdapterProbeRecord) -> Self {
        match record.backend {
            PortraitBackend::Cpu => Self::Cpu,
            PortraitBackend::Cuda => Self::Cuda,
            PortraitBackend::Metal => {
                if record.api_version.trim().eq_ignore_ascii_case("MSL")
                    || record
                        .driver_version
                        .trim()
                        .eq_ignore_ascii_case("Metal.framework")
                {
                    Self::NativeMetal
                } else {
                    Self::WgpuOnMetal
                }
            }
            PortraitBackend::Vulkan => Self::Vulkan,
            PortraitBackend::Dx12 => Self::Dx12,
            PortraitBackend::Hip => Self::Hip,
            PortraitBackend::Sycl => Self::Sycl,
            PortraitBackend::OpenCl => Self::OpenCl,
            PortraitBackend::Npu => Self::Npu,
        }
    }
}

impl fmt::Display for BackendIdentity {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// `true` when a probe names a concrete device instead of the `"none"` marker.
fn record_has_real_device(record: &AdapterProbeRecord) -> bool {
    let name = record.device_name.trim();
    !name.is_empty() && !name.eq_ignore_ascii_case("none")
}

/// Four independent capability levels for one adapter channel.
///
/// These fields must never be derived from one another:
///
/// - `driver_ready`: the runtime loaded and answered.
/// - `device_available`: a concrete device was enumerated / opened.
/// - `kernel_compiled`: this stage's kernel image exists for that device.
/// - `execution_verified`: a real dispatch ran on the device.
///
/// A probe enumerates and opens devices but never dispatches work, so
/// [`Self::from_probe_record`] always reports `execution_verified == false`,
/// no matter how ready the driver is. Callers that actually dispatched can
/// promote the field explicitly with [`Self::with_execution_verified`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdapterExecutionEvidence {
    /// Concrete channel the evidence belongs to.
    pub identity: BackendIdentity,
    /// The runtime/driver loaded and answered the probe.
    pub driver_ready: bool,
    /// A concrete device was enumerated or opened.
    pub device_available: bool,
    /// This stage's kernel image is compiled/loaded for the device.
    pub kernel_compiled: bool,
    /// A real device dispatch produced a result.
    pub execution_verified: bool,
}

impl AdapterExecutionEvidence {
    /// No evidence at all for `identity`.
    pub const fn none(identity: BackendIdentity) -> Self {
        Self {
            identity,
            driver_ready: false,
            device_available: false,
            kernel_compiled: false,
            execution_verified: false,
        }
    }

    /// Derives the four independent levels from one probe record.
    ///
    /// Driver readiness alone never sets `kernel_compiled`, and neither of
    /// them ever sets `execution_verified`.
    pub fn from_probe_record(record: &AdapterProbeRecord) -> Self {
        let identity = BackendIdentity::from_probe_record(record);
        let driver_ready = record.driver_ready;
        let device_available = driver_ready && record_has_real_device(record);
        let kernel_compiled = device_available && identity.compiles_kernels_on_open();
        // A probe is not an execution: keep the claim honest instead of
        // promoting the driver's answer to a dispatch success.
        let execution_verified = false;
        Self {
            identity,
            driver_ready,
            device_available,
            kernel_compiled,
            execution_verified,
        }
    }

    /// Promotes kernel compilation with evidence from a real pipeline build.
    pub fn with_kernel_compiled(mut self, kernel_compiled: bool) -> Self {
        self.kernel_compiled = kernel_compiled;
        self
    }

    /// Promotes execution with evidence from a real dispatch receipt.
    pub fn with_execution_verified(mut self, execution_verified: bool) -> Self {
        self.execution_verified = execution_verified;
        self
    }

    /// Device present and this stage's kernel ready.
    pub const fn is_executable(self) -> bool {
        self.device_available && self.kernel_compiled
    }

    /// Executable and proven by a real dispatch.
    pub const fn is_dispatch_verified(self) -> bool {
        self.is_executable() && self.execution_verified
    }
}

impl From<&AdapterProbeRecord> for AdapterExecutionEvidence {
    fn from(record: &AdapterProbeRecord) -> Self {
        Self::from_probe_record(record)
    }
}

/// Honest capability record for one adapter channel.
///
/// Unlike [`AdapterProbeRecord`], the four evidence levels are carried
/// independently, so a report can say "driver ready, device present, kernel
/// not compiled, execution not verified" without inventing a promotion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendTruthRecord {
    /// Independent evidence levels and channel identity.
    pub evidence: AdapterExecutionEvidence,
    /// Verification ladder status claimed by the probe record.
    pub verification: VerificationStatus,
    /// Driver version reported by the adapter.
    pub driver_version: String,
    /// API / driver-info string reported by the adapter.
    pub api_version: String,
    /// Free-form adapter notes, kept verbatim.
    pub notes: String,
}

impl BackendTruthRecord {
    /// Builds a truth record from a probe without promoting any level.
    pub fn from_probe_record(record: &AdapterProbeRecord) -> Self {
        Self {
            evidence: AdapterExecutionEvidence::from_probe_record(record),
            verification: record.status,
            driver_version: record.driver_version.clone(),
            api_version: record.api_version.clone(),
            notes: record.notes.clone(),
        }
    }

    /// Channel this truth record describes.
    pub fn identity(&self) -> BackendIdentity {
        self.evidence.identity
    }

    /// Replaces the evidence, for callers that hold real compile/run proof.
    pub fn with_evidence(mut self, evidence: AdapterExecutionEvidence) -> Self {
        self.evidence = evidence;
        self
    }

    /// `true` only when a real dispatch proved this channel.
    pub fn is_dispatch_verified(&self) -> bool {
        self.evidence.is_dispatch_verified()
    }
}

impl From<&AdapterProbeRecord> for BackendTruthRecord {
    fn from(record: &AdapterProbeRecord) -> Self {
        Self::from_probe_record(record)
    }
}

/// Provenance of one execution receipt.
///
/// Three backends can differ inside a single dispatch and must never be
/// collapsed into one field:
///
/// - `requested_backend`: what the caller asked for.
/// - `resource_owner_backend`: which device owns the buffers/textures/tensors.
/// - `actual_executed_backend`: which device actually ran the kernel.
///
/// A `wgpu` Metal pipeline can, for example, own a buffer while the caller
/// asked for native Metal, and a refused accelerator can leave resources where
/// they are while the CPU executes the work.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionReceiptProvenance {
    /// Backend the caller requested, if any.
    pub requested_backend: Option<BackendIdentity>,
    /// Backend that owns the resources used by the dispatch.
    pub resource_owner_backend: BackendIdentity,
    /// Backend that actually executed the dispatch.
    pub actual_executed_backend: BackendIdentity,
    /// Recorded reason when execution did not happen on the requested backend.
    pub fallback_reason: Option<FallbackReason>,
}

impl ExecutionReceiptProvenance {
    /// Constructs a provenance with no fallback recorded.
    pub const fn new(
        requested_backend: Option<BackendIdentity>,
        resource_owner_backend: BackendIdentity,
        actual_executed_backend: BackendIdentity,
    ) -> Self {
        Self {
            requested_backend,
            resource_owner_backend,
            actual_executed_backend,
            fallback_reason: None,
        }
    }

    /// Provenance for a dispatch with no explicit request.
    pub const fn requested_only(identity: BackendIdentity) -> Self {
        Self::new(Some(identity), identity, identity)
    }

    /// Records why execution moved away from the requested backend.
    pub fn with_fallback_reason(mut self, reason: FallbackReason) -> Self {
        self.fallback_reason = Some(reason);
        self
    }

    /// `true` when execution landed on the requested backend (or none was
    /// requested).
    pub fn executed_as_requested(&self) -> bool {
        self.requested_backend
            .is_none_or(|requested| requested == self.actual_executed_backend)
    }

    /// `true` when resources were owned by a different channel than the one
    /// that executed, i.e. a cross-backend staging copy was required.
    pub fn resources_moved(&self) -> bool {
        self.resource_owner_backend != self.actual_executed_backend
    }

    /// `true` when a Metal request was served by the other Metal channel.
    ///
    /// Both channels report `Backend::Metal`, so this substitution is invisible
    /// in a family-level receipt; this method makes it explicit.
    pub fn is_metal_channel_substitution(&self) -> bool {
        matches!(
            (self.requested_backend, self.actual_executed_backend),
            (Some(BackendIdentity::NativeMetal), BackendIdentity::WgpuOnMetal)
                | (Some(BackendIdentity::WgpuOnMetal), BackendIdentity::NativeMetal)
        )
    }

    /// Validates the receipt against `mode`.
    ///
    /// Strict mode refuses substitution and any recorded fallback. Auto-fallback
    /// mode allows substitution only when a reason was recorded, so a fallback
    /// is never silent.
    pub fn validate(&self, mode: ExecutionMode) -> Result<(), StrictExecutionViolation> {
        match mode {
            ExecutionMode::Strict => {
                let Some(requested) = self.requested_backend else {
                    return Err(StrictExecutionViolation::MissingRequestedBackend);
                };
                if requested != self.actual_executed_backend {
                    return Err(StrictExecutionViolation::BackendSubstituted {
                        requested,
                        actual: self.actual_executed_backend,
                    });
                }
                if self.fallback_reason.is_some() {
                    return Err(StrictExecutionViolation::FallbackRecordedUnderStrict {
                        requested,
                        actual: self.actual_executed_backend,
                    });
                }
                Ok(())
            }
            ExecutionMode::AutoFallback => {
                if let Some(requested) = self.requested_backend {
                    if requested != self.actual_executed_backend && self.fallback_reason.is_none() {
                        return Err(StrictExecutionViolation::UnrecordedFallback {
                            requested,
                            actual: self.actual_executed_backend,
                        });
                    }
                }
                Ok(())
            }
        }
    }
}

/// Typed refusal from [`ExecutionReceiptProvenance::validate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrictExecutionViolation {
    /// Strict mode requires an explicit requested backend.
    MissingRequestedBackend,
    /// Strict mode executed on a channel other than the requested one.
    BackendSubstituted {
        /// Channel the caller requested.
        requested: BackendIdentity,
        /// Channel that actually executed.
        actual: BackendIdentity,
    },
    /// Strict mode recorded a fallback even though it executed as requested.
    FallbackRecordedUnderStrict {
        /// Channel the caller requested.
        requested: BackendIdentity,
        /// Channel that actually executed.
        actual: BackendIdentity,
    },
    /// Auto-fallback substituted a backend without recording why.
    UnrecordedFallback {
        /// Channel the caller requested.
        requested: BackendIdentity,
        /// Channel that actually executed.
        actual: BackendIdentity,
    },
}

impl fmt::Display for StrictExecutionViolation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingRequestedBackend => {
                formatter.write_str("strict execution requires a requested backend")
            }
            Self::BackendSubstituted { requested, actual } => write!(
                formatter,
                "strict execution requested {requested}, but {actual} executed"
            ),
            Self::FallbackRecordedUnderStrict { requested, actual } => write!(
                formatter,
                "strict execution on {requested}/{actual} must not record a fallback"
            ),
            Self::UnrecordedFallback { requested, actual } => write!(
                formatter,
                "execution moved from {requested} to {actual} without a recorded fallback reason"
            ),
        }
    }
}

impl std::error::Error for StrictExecutionViolation {}

/// Maps a contract policy onto the AutoTune execution mode.
///
/// Only [`BackendPolicy::StrictGpu`] demands strict mode. `CpuOnly` is not a
/// fallback policy either, but it never reaches a GPU dispatcher; callers still
/// pass it through [`guard_execution_mode`].
pub const fn execution_mode_for_policy(policy: BackendPolicy) -> ExecutionMode {
    match policy {
        BackendPolicy::StrictGpu => ExecutionMode::Strict,
        _ => ExecutionMode::AutoFallback,
    }
}

/// Whether `mode` may substitute another backend.
pub const fn fallback_permitted(mode: ExecutionMode) -> bool {
    matches!(mode, ExecutionMode::AutoFallback)
}

/// Strict is absorbing: no later decision may rewrite it to `AutoFallback`.
///
/// Both the requested and proposed modes are considered so a strict request
/// from either the render half or the inference half survives the merge.
pub const fn guard_execution_mode(
    requested: ExecutionMode,
    proposed: ExecutionMode,
) -> ExecutionMode {
    if matches!(requested, ExecutionMode::Strict) || matches!(proposed, ExecutionMode::Strict) {
        ExecutionMode::Strict
    } else {
        ExecutionMode::AutoFallback
    }
}

/// Resolves one mode for both halves of the process.
///
/// Render and inference each state their own requirement; a strict request in
/// either half (or from `policy`) wins, so strictness cannot be lost by
/// merging them.
pub fn resolve_backend_mode(
    render_requested: ExecutionMode,
    inference_requested: ExecutionMode,
    policy: BackendPolicy,
) -> ExecutionMode {
    guard_execution_mode(
        guard_execution_mode(render_requested, inference_requested),
        execution_mode_for_policy(policy),
    )
}

/// Maps the portrait device vocabulary to the contract [`BackendKind`].
///
/// Kept here (not in `compute_bridge`, which is Windows-only) so the probe works
/// on every platform. Must stay in sync with `compute_bridge::from_portrait_backend`.
const fn from_portrait_backend(backend: PortraitBackend) -> BackendKind {
    match backend {
        PortraitBackend::Cpu => BackendKind::Cpu,
        PortraitBackend::Cuda => BackendKind::Cuda,
        PortraitBackend::Metal => BackendKind::Metal,
        PortraitBackend::Vulkan => BackendKind::Vulkan,
        PortraitBackend::Dx12 => BackendKind::Dx12,
        PortraitBackend::Hip => BackendKind::Hip,
        PortraitBackend::Sycl => BackendKind::Sycl,
        PortraitBackend::OpenCl => BackendKind::OpenCl,
        PortraitBackend::Npu => BackendKind::Npu,
    }
}

fn to_compute_backend(backend: PortraitBackend) -> ComputeDeviceBackend {
    match backend {
        PortraitBackend::Cpu => ComputeDeviceBackend::Cpu,
        PortraitBackend::Cuda => ComputeDeviceBackend::Cuda(0),
        PortraitBackend::Metal => ComputeDeviceBackend::Metal(0),
        PortraitBackend::Vulkan => ComputeDeviceBackend::Vulkan(0),
        PortraitBackend::Dx12 => ComputeDeviceBackend::Dx12(0),
        PortraitBackend::Hip => ComputeDeviceBackend::Hip(0),
        PortraitBackend::Sycl => ComputeDeviceBackend::Sycl(0),
        PortraitBackend::OpenCl => ComputeDeviceBackend::OpenCl(0),
        PortraitBackend::Npu => ComputeDeviceBackend::Npu(0),
    }
}

/// Builds a live [`Capabilities`] record from probed host adapters without
/// guessing or fabricating hardware capabilities.
///
/// `kernel_compiled` comes from [`AdapterExecutionEvidence`], never from
/// `driver_ready`: a `wgpu` adapter that merely opened a device reports
/// `kernel_compiled = false`, while CUDA and native Metal report `true` only
/// because opening them actually loads/compiles the stage kernel.
pub fn host_compute_capabilities() -> Capabilities {
    capabilities_from_probes(&probe_all_backends())
}

/// Pure form of [`host_compute_capabilities`], so evidence mapping is testable
/// without touching the host's real adapters.
fn capabilities_from_probes(probes: &[AdapterProbeRecord]) -> Capabilities {
    let mut caps = Capabilities::none();
    for probe in probes {
        if probe.backend == PortraitBackend::Cpu {
            continue;
        }
        let evidence = AdapterExecutionEvidence::from_probe_record(probe);
        // `Backend::Wgpu` has no contract family; never place it in a slot by
        // guessing which API it would have been.
        if evidence.identity.backend_kind().is_none() {
            continue;
        }
        let dev_backend = to_compute_backend(probe.backend);
        let dev_kind = dev_backend.kind();
        let name: &'static str = Box::leak(probe.device_name.clone().into_boxed_str());
        let incoming = GpuInfo {
            backend: dev_backend,
            name,
            driver_ready: evidence.driver_ready,
            kernel_compiled: evidence.kernel_compiled,
            fp32: probe.supports_fp32,
            fp16: probe.supports_fp16,
            vram_bytes: probe.vram_bytes,
        };
        // Never let a weaker channel overwrite a usable device record. The two
        // Metal channels share `BackendKind::Metal`, so this also stops a
        // driver-ready wgpu adapter from clobbering a usable native one.
        let already_usable = caps.gpu(dev_kind).is_some_and(GpuInfo::usable);
        if already_usable && !incoming.usable() {
            continue;
        }
        caps = caps.with_gpu(incoming);
    }
    caps
}

/// Probes the host once and installs live capabilities into
/// `crate::compute::policy`.
pub fn install_host_capabilities() {
    install_capabilities(host_compute_capabilities());
}

/// Orders two capabilities for the same family: an available one always wins,
/// and between two available channels the native MSL channel is preferred over
/// `wgpu`'s Metal backend.
fn capability_strength(capability: &BackendCapability, identity: BackendIdentity) -> (bool, u8) {
    (capability.available, u8::from(identity.is_native_metal()))
}

/// Produces a truthful capability and diagnostic report for the current host.
pub fn probe_host_platform(policy: BackendPolicy) -> PlatformCapabilityReport {
    let portrait_probes = probe_all_backends();
    // The contract can only name a family, so two Metal channels collapse into
    // one entry here. Keep the stronger one (native MSL when both are present)
    // and expose the untouched channels through `backend_truth_records`.
    let mut entries: Vec<(BackendCapability, BackendIdentity)> = Vec::new();
    for probe in &portrait_probes {
        let evidence = AdapterExecutionEvidence::from_probe_record(probe);
        let capability = BackendCapability {
            kind: evidence
                .identity
                .backend_kind()
                .unwrap_or_else(|| from_portrait_backend(probe.backend)),
            available: evidence.device_available,
            device: record_has_real_device(probe).then(|| probe.device_name.clone()),
            compute_capability: None,
            precision: if probe.supports_fp16 && probe.supports_fp32 {
                ContractPrecision::Mixed
            } else if probe.supports_fp16 {
                ContractPrecision::F16
            } else {
                ContractPrecision::F32
            },
        };
        let index = entries
            .iter()
            .position(|(existing, _)| existing.kind == capability.kind);
        match index {
            Some(index) => {
                let (existing, existing_identity) = &mut entries[index];
                if capability_strength(&capability, evidence.identity)
                    > capability_strength(existing, *existing_identity)
                {
                    *existing = capability;
                    *existing_identity = evidence.identity;
                }
            }
            None => entries.push((capability, evidence.identity)),
        }
    }
    let mut contract_capabilities: Vec<BackendCapability> =
        entries.into_iter().map(|(capability, _)| capability).collect();

    #[cfg(feature = "wgpu-backend")]
    {
        for wgpu_cap in
            CrossPlatformGpuEngine::probe_capabilities(CrossPlatformGpuEngine::NATIVE_BACKENDS)
        {
            if !contract_capabilities
                .iter()
                .any(|c| c.kind == wgpu_cap.kind && c.available)
            {
                contract_capabilities.push(wgpu_cap);
            }
        }
    }

    let ort_providers = crate::aimask::ort::Runtime::get()
        .map(|rt| rt.provider_plan().labels())
        .unwrap_or_default();

    let auto_diagnostic = diagnose_backend_selection(policy, &contract_capabilities);
    let strict_gpu_diagnostic =
        diagnose_backend_selection(BackendPolicy::StrictGpu, &contract_capabilities);
    let env_conflicts = detect_compute_env_conflicts();

    PlatformCapabilityReport {
        portrait_probes,
        contract_capabilities,
        ort_providers,
        auto_diagnostic,
        strict_gpu_diagnostic,
        env_conflicts,
    }
}

/// Aggregates all AutoTune `CandidateSpec` entries across `aurora-portrait` and
/// `aurora-engine`.
pub fn engine_autotune_candidates() -> Vec<CandidateSpec> {
    let mut specs = all_autotune_candidates();
    #[cfg(feature = "wgpu-backend")]
    if let Ok(engine) =
        CrossPlatformGpuEngine::new(aurora_portrait::autotune::ExecutionMode::Strict)
    {
        specs.extend(engine.candidate_specs());
    }
    specs
}

/// Summarizes warm nanosecond timing samples into P50/P95/P99 milliseconds.
pub fn summarize_timings_ms(samples_ns: &[u64]) -> Option<TimingSummary> {
    TimingSummary::from_nanos(samples_ns)
}

#[allow(dead_code)]
fn _assert_precision_used(_: ComputePrecision) {}
#[allow(dead_code)]
fn _assert_kind_used(_: BackendKind) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_platform_report_lists_truthful_backends_and_candidates() {
        let report = probe_host_platform(BackendPolicy::Auto);
        assert!(
            report
                .contract_capabilities
                .iter()
                .any(|c| c.kind == BackendKind::Cpu && c.available),
            "CPU capability must always be available"
        );
        assert!(!report.auto_diagnostic.summary.is_empty());
        let caps = host_compute_capabilities();
        let _ = caps.any_gpu();
        let candidates = engine_autotune_candidates();
        assert!(candidates.len() >= 18);
    }

    #[test]
    fn env_conflict_detection_reports_opposite_cpu_gpu_directions() {
        // The detector reads CPU/GPU intent from named switches: `cpu`,
        // `cpu_only`, `strict_gpu`, a force-CPU flag, and provider lists.
        use super::{EnvVarSnapshot, detect_compute_env_conflicts_from};

        let warnings = detect_compute_env_conflicts_from(&[
            EnvVarSnapshot { name: "AURORA_GPU", value: Some("cpu".to_owned()) },
            EnvVarSnapshot { name: "AURORA_PORTRAIT_FORCE_CPU", value: None },
            EnvVarSnapshot { name: "AURORA_COMPUTE_MODE", value: None },
            EnvVarSnapshot { name: "AURORA_ORT_PROVIDERS", value: None },
            EnvVarSnapshot { name: "AURORA_NATIVE_CUDA_GRAPH", value: None },
        ]);
        assert!(
            warnings.is_empty(),
            "CPU render with no inference override is consistent"
        );

        let warnings = detect_compute_env_conflicts_from(&[
            EnvVarSnapshot { name: "AURORA_GPU", value: None },
            EnvVarSnapshot { name: "AURORA_PORTRAIT_FORCE_CPU", value: Some("1".to_owned()) },
            EnvVarSnapshot { name: "AURORA_COMPUTE_MODE", value: None },
            EnvVarSnapshot {
                name: "AURORA_ORT_PROVIDERS",
                value: Some("tensorrt,cuda,cpu".to_owned()),
            },
            EnvVarSnapshot { name: "AURORA_NATIVE_CUDA_GRAPH", value: None },
        ]);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("AURORA_ORT_PROVIDERS"));
        assert!(warnings[0].contains("CPU-only"));

        let warnings = detect_compute_env_conflicts_from(&[
            EnvVarSnapshot { name: "AURORA_GPU", value: Some("cuda".to_owned()) },
            EnvVarSnapshot { name: "AURORA_PORTRAIT_FORCE_CPU", value: None },
            EnvVarSnapshot { name: "AURORA_COMPUTE_MODE", value: None },
            EnvVarSnapshot { name: "AURORA_ORT_PROVIDERS", value: Some("cpu".to_owned()) },
            EnvVarSnapshot { name: "AURORA_NATIVE_CUDA_GRAPH", value: Some("0".to_owned()) },
        ]);
        assert!(
            warnings.iter().any(|w| w.contains("forces CPU inference")),
            "render GPU vs inference CPU must be reported"
        );
        assert!(
            !warnings.iter().any(|w| w.contains("native CUDA graph")),
            "CPU inference does not need a CUDA graph"
        );

        let warnings = detect_compute_env_conflicts_from(&[
            EnvVarSnapshot { name: "AURORA_GPU", value: None },
            EnvVarSnapshot { name: "AURORA_PORTRAIT_FORCE_CPU", value: None },
            EnvVarSnapshot { name: "AURORA_COMPUTE_MODE", value: Some("strict_gpu".to_owned()) },
            EnvVarSnapshot { name: "AURORA_ORT_PROVIDERS", value: Some("cuda".to_owned()) },
            EnvVarSnapshot { name: "AURORA_NATIVE_CUDA_GRAPH", value: Some("0".to_owned()) },
        ]);
        assert_eq!(warnings.len(), 2);
        assert!(warnings.iter().all(|w| w.contains("native CUDA graph")));
    }

    #[test]
    fn env_conflict_detection_ignores_consistent_or_unset_switches() {
        use super::{
            EnvVarSnapshot, detect_compute_env_conflicts, detect_compute_env_conflicts_from,
        };

        assert!(detect_compute_env_conflicts_from(&[]).is_empty());
        assert!(detect_compute_env_conflicts_from(&[
            EnvVarSnapshot { name: "AURORA_GPU", value: Some("cuda".to_owned()) },
            EnvVarSnapshot { name: "AURORA_PORTRAIT_FORCE_CPU", value: None },
            EnvVarSnapshot { name: "AURORA_COMPUTE_MODE", value: Some("prefer_gpu".to_owned()) },
            EnvVarSnapshot {
                name: "AURORA_ORT_PROVIDERS",
                value: Some("cuda,cpu".to_owned()),
            },
            EnvVarSnapshot { name: "AURORA_NATIVE_CUDA_GRAPH", value: Some("1".to_owned()) },
        ])
        .is_empty());
        // Force-CPU with CPU inference is consistent.
        assert!(detect_compute_env_conflicts_from(&[
            EnvVarSnapshot { name: "AURORA_GPU", value: Some("cpu".to_owned()) },
            EnvVarSnapshot { name: "AURORA_PORTRAIT_FORCE_CPU", value: Some("1".to_owned()) },
            EnvVarSnapshot { name: "AURORA_COMPUTE_MODE", value: Some("cpu_only".to_owned()) },
            EnvVarSnapshot { name: "AURORA_ORT_PROVIDERS", value: Some("cpu".to_owned()) },
            EnvVarSnapshot { name: "AURORA_NATIVE_CUDA_GRAPH", value: Some("0".to_owned()) },
        ])
        .is_empty());
        // Strict GPU with CoreML inference is consistent as long as the native
        // CUDA graph path is not explicitly disabled.
        assert!(detect_compute_env_conflicts_from(&[
            EnvVarSnapshot { name: "AURORA_GPU", value: None },
            EnvVarSnapshot { name: "AURORA_PORTRAIT_FORCE_CPU", value: None },
            EnvVarSnapshot { name: "AURORA_COMPUTE_MODE", value: Some("strict_gpu".to_owned()) },
            EnvVarSnapshot { name: "AURORA_ORT_PROVIDERS", value: Some("coreml".to_owned()) },
            EnvVarSnapshot { name: "AURORA_NATIVE_CUDA_GRAPH", value: None },
        ])
        .is_empty());
        // Unset AURORA_COMPUTE_MODE never implies CPU-only: that would flag
        // every default host configuration as a conflict.
        assert!(detect_compute_env_conflicts_from(&[
            EnvVarSnapshot { name: "AURORA_GPU", value: None },
            EnvVarSnapshot { name: "AURORA_PORTRAIT_FORCE_CPU", value: None },
            EnvVarSnapshot { name: "AURORA_COMPUTE_MODE", value: None },
            EnvVarSnapshot { name: "AURORA_ORT_PROVIDERS", value: Some("cuda,cpu".to_owned()) },
            EnvVarSnapshot { name: "AURORA_NATIVE_CUDA_GRAPH", value: None },
        ])
        .is_empty());

        // Public entry point reads the live environment and never mutates it.
        let before = detect_compute_env_conflicts();
        let report = probe_host_platform(BackendPolicy::Auto);
        assert_eq!(
            report.env_conflicts, before,
            "report must expose the same warnings as the detector"
        );
        assert!(
            report.env_conflict_warnings() == report.env_conflicts.as_slice(),
            "alias must expose the same warnings"
        );
    }

    fn probe_record(
        backend: PortraitBackend,
        api_version: &str,
        driver_version: &str,
        device_name: &str,
        driver_ready: bool,
        status: VerificationStatus,
    ) -> AdapterProbeRecord {
        AdapterProbeRecord {
            backend,
            platform: "test",
            device_name: device_name.to_owned(),
            driver_version: driver_version.to_owned(),
            api_version: api_version.to_owned(),
            driver_ready,
            supports_fp32: driver_ready,
            supports_fp16: driver_ready,
            supports_int8: false,
            supports_subgroup: false,
            max_workgroup_size: [0, 0, 0],
            max_shared_mem_bytes: 0,
            vram_bytes: 0,
            status,
            notes: String::new(),
        }
    }

    fn native_metal_probe() -> AdapterProbeRecord {
        probe_record(
            PortraitBackend::Metal,
            "MSL",
            "Metal.framework",
            "Apple Metal Device",
            true,
            VerificationStatus::DeviceOk,
        )
    }

    fn wgpu_metal_probe() -> AdapterProbeRecord {
        probe_record(
            PortraitBackend::Metal,
            "Apple driver 1.0",
            "Apple",
            "Apple M3",
            true,
            VerificationStatus::DeviceOk,
        )
    }

    #[test]
    fn execution_evidence_keeps_driver_device_kernel_and_execution_independent() {
        // A wgpu adapter that opened a device must not be reported as having a
        // compiled kernel, and no probe may claim a verified dispatch.
        let wgpu = AdapterExecutionEvidence::from_probe_record(&wgpu_metal_probe());
        assert_eq!(wgpu.identity, BackendIdentity::WgpuOnMetal);
        assert!(wgpu.driver_ready);
        assert!(wgpu.device_available);
        assert!(
            !wgpu.kernel_compiled,
            "wgpu opens a device but compiles WGSL pipelines lazily"
        );
        assert!(
            !wgpu.execution_verified,
            "a capability probe never dispatches work"
        );

        // CUDA readiness loads the compiled PTX module, which is genuine
        // kernel evidence, but still not execution evidence.
        let cuda = probe_record(
            PortraitBackend::Cuda,
            "PTX",
            "cuda-driver-api",
            "NVIDIA CUDA Device 0",
            true,
            VerificationStatus::DeviceOk,
        );
        let cuda_evidence = AdapterExecutionEvidence::from_probe_record(&cuda);
        assert!(cuda_evidence.driver_ready);
        assert!(cuda_evidence.kernel_compiled);
        assert!(!cuda_evidence.execution_verified);
        assert!(cuda_evidence.is_executable());
        assert!(!cuda_evidence.is_dispatch_verified());

        // A driver-ready record with no real device still lacks every level.
        let no_device = probe_record(
            PortraitBackend::Cuda,
            "PTX",
            "unavailable",
            "none",
            true,
            VerificationStatus::Unverified,
        );
        let no_device_evidence = AdapterExecutionEvidence::from_probe_record(&no_device);
        assert!(no_device_evidence.driver_ready);
        assert!(!no_device_evidence.device_available);
        assert!(!no_device_evidence.kernel_compiled);
        assert!(!no_device_evidence.execution_verified);

        // Only real compile/run proof may promote the two higher levels.
        let promoted = cuda_evidence
            .with_kernel_compiled(true)
            .with_execution_verified(true);
        assert!(promoted.is_dispatch_verified());

        // The capability install path uses the same honest mapping.
        let caps = capabilities_from_probes(&[wgpu_metal_probe()]);
        let metal = caps
            .gpu(ComputeDeviceBackend::Metal(0).kind())
            .expect("Metal slot is filled");
        assert!(metal.driver_ready);
        assert!(
            !metal.kernel_compiled,
            "driver readiness must not become kernel compilation"
        );
        assert!(!metal.usable());

        // Native Metal genuinely compiles pixel_fusion.metal while opening.
        let caps = capabilities_from_probes(&[wgpu_metal_probe(), native_metal_probe()]);
        let metal = caps
            .gpu(ComputeDeviceBackend::Metal(0).kind())
            .expect("Metal slot is filled");
        assert!(metal.kernel_compiled);
        assert!(metal.usable());

        // A wgpu record arriving last must not clobber the usable native one.
        let caps = capabilities_from_probes(&[native_metal_probe(), wgpu_metal_probe()]);
        let metal = caps
            .gpu(ComputeDeviceBackend::Metal(0).kind())
            .expect("Metal slot is filled");
        assert!(metal.usable());
    }

    #[test]
    fn backend_identities_separate_metal_channels_and_every_accelerator() {
        assert_eq!(
            BackendIdentity::from_probe_record(&native_metal_probe()),
            BackendIdentity::NativeMetal
        );
        assert_eq!(
            BackendIdentity::from_probe_record(&wgpu_metal_probe()),
            BackendIdentity::WgpuOnMetal
        );
        assert_ne!(BackendIdentity::NativeMetal, BackendIdentity::WgpuOnMetal);
        // Both are Metal at the contract family level; only the identity
        // distinguishes the native MSL channel from wgpu's Metal backend.
        assert_eq!(
            BackendIdentity::NativeMetal.backend_kind(),
            BackendIdentity::WgpuOnMetal.backend_kind()
        );
        assert_eq!(
            BackendIdentity::NativeMetal.backend_kind(),
            Some(BackendKind::Metal)
        );

        for (backend, expected) in [
            (PortraitBackend::Cpu, BackendIdentity::Cpu),
            (PortraitBackend::Cuda, BackendIdentity::Cuda),
            (PortraitBackend::Vulkan, BackendIdentity::Vulkan),
            (PortraitBackend::Dx12, BackendIdentity::Dx12),
            (PortraitBackend::Hip, BackendIdentity::Hip),
            (PortraitBackend::Sycl, BackendIdentity::Sycl),
            (PortraitBackend::OpenCl, BackendIdentity::OpenCl),
            (PortraitBackend::Npu, BackendIdentity::Npu),
        ] {
            let record = probe_record(backend, "api", "driver", "device", true, VerificationStatus::DeviceOk);
            assert_eq!(BackendIdentity::from_probe_record(&record), expected, "{backend}");
        }

        // `wgpu` is its own identity and never invents a native family.
        assert_eq!(BackendIdentity::Wgpu.backend_kind(), None);
        assert_eq!(BackendIdentity::Wgpu.as_str(), "wgpu");
        assert!(BackendIdentity::Vulkan.is_wgpu_hosted());
        assert!(BackendIdentity::Dx12.is_wgpu_hosted());
        assert!(!BackendIdentity::NativeMetal.is_wgpu_hosted());
        assert!(BackendIdentity::NativeMetal.compiles_kernels_on_open());
        assert!(!BackendIdentity::WgpuOnMetal.compiles_kernels_on_open());
        assert!(!BackendIdentity::Hip.compiles_kernels_on_open());
        assert!(!BackendIdentity::Sycl.compiles_kernels_on_open());
    }

    #[test]
    fn truth_records_expose_channel_evidence_without_promotion() {
        let truth = BackendTruthRecord::from_probe_record(&wgpu_metal_probe());
        assert_eq!(truth.identity(), BackendIdentity::WgpuOnMetal);
        assert_eq!(truth.verification, VerificationStatus::DeviceOk);
        assert!(truth.evidence.driver_ready);
        assert!(truth.evidence.device_available);
        assert!(!truth.evidence.kernel_compiled);
        assert!(!truth.is_dispatch_verified());

        let promoted = truth.clone().with_evidence(
            truth
                .evidence
                .with_kernel_compiled(true)
                .with_execution_verified(true),
        );
        assert!(promoted.is_dispatch_verified());
        assert_eq!(promoted.identity(), BackendIdentity::WgpuOnMetal);
    }

    #[test]
    fn receipt_provenance_separates_requested_owner_and_actual_backend() {
        use BackendIdentity::{Cpu, NativeMetal, Vulkan, WgpuOnMetal};

        // Same family, different channel: requested native MSL, executed wgpu.
        let substituted = ExecutionReceiptProvenance::new(
            Some(NativeMetal),
            NativeMetal,
            WgpuOnMetal,
        );
        assert!(!substituted.executed_as_requested());
        assert!(substituted.resources_moved());
        assert!(substituted.is_metal_channel_substitution());
        assert_eq!(
            substituted.validate(ExecutionMode::Strict),
            Err(StrictExecutionViolation::BackendSubstituted {
                requested: NativeMetal,
                actual: WgpuOnMetal,
            })
        );
        // Auto fallback permits the substitution only with a recorded reason.
        assert_eq!(
            substituted.validate(ExecutionMode::AutoFallback),
            Err(StrictExecutionViolation::UnrecordedFallback {
                requested: NativeMetal,
                actual: WgpuOnMetal,
            })
        );
        let recorded = substituted
            .clone()
            .with_fallback_reason(FallbackReason::Unsupported);
        assert_eq!(recorded.validate(ExecutionMode::AutoFallback), Ok(()));
        assert!(recorded.validate(ExecutionMode::Strict).is_err());

        // Resources stay on the GPU while the CPU executes the work.
        let migrated = ExecutionReceiptProvenance::new(Some(Vulkan), Vulkan, Cpu)
            .with_fallback_reason(FallbackReason::ExecutionError);
        assert!(migrated.resources_moved());
        assert!(!migrated.executed_as_requested());
        assert!(migrated.validate(ExecutionMode::Strict).is_err());
        assert_eq!(migrated.validate(ExecutionMode::AutoFallback), Ok(()));

        // A faithful strict dispatch is accepted.
        let faithful = ExecutionReceiptProvenance::new(Some(Vulkan), Vulkan, Vulkan);
        assert!(faithful.executed_as_requested());
        assert!(!faithful.resources_moved());
        assert_eq!(faithful.validate(ExecutionMode::Strict), Ok(()));

        // Strict must state what it asked for.
        assert_eq!(
            ExecutionReceiptProvenance::new(None, Cpu, Cpu).validate(ExecutionMode::Strict),
            Err(StrictExecutionViolation::MissingRequestedBackend)
        );
    }

    #[test]
    fn strict_mode_is_absorbing_and_never_downgraded_to_auto_fallback() {
        assert_eq!(
            execution_mode_for_policy(BackendPolicy::StrictGpu),
            ExecutionMode::Strict
        );
        assert_eq!(
            execution_mode_for_policy(BackendPolicy::Auto),
            ExecutionMode::AutoFallback
        );
        assert_eq!(
            execution_mode_for_policy(BackendPolicy::CpuOnly),
            ExecutionMode::AutoFallback
        );

        // Strict wins from either side, never the other way round.
        assert_eq!(
            guard_execution_mode(ExecutionMode::Strict, ExecutionMode::AutoFallback),
            ExecutionMode::Strict
        );
        assert_eq!(
            guard_execution_mode(ExecutionMode::AutoFallback, ExecutionMode::Strict),
            ExecutionMode::Strict
        );
        assert_eq!(
            guard_execution_mode(ExecutionMode::AutoFallback, ExecutionMode::AutoFallback),
            ExecutionMode::AutoFallback
        );
        assert!(!fallback_permitted(ExecutionMode::Strict));
        assert!(fallback_permitted(ExecutionMode::AutoFallback));

        // Merging render and inference requirements can only tighten the mode.
        for render in [ExecutionMode::Strict, ExecutionMode::AutoFallback] {
            for inference in [ExecutionMode::Strict, ExecutionMode::AutoFallback] {
                for policy in [
                    BackendPolicy::Auto,
                    BackendPolicy::CpuOnly,
                    BackendPolicy::PreferGpu,
                    BackendPolicy::StrictGpu,
                ] {
                    let resolved = resolve_backend_mode(render, inference, policy);
                    let expects_strict = render == ExecutionMode::Strict
                        || inference == ExecutionMode::Strict
                        || policy == BackendPolicy::StrictGpu;
                    assert_eq!(
                        resolved == ExecutionMode::Strict,
                        expects_strict,
                        "render={render:?} inference={inference:?} policy={policy:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn unified_config_validation_preserves_strict_and_matches_conflict_detector() {
        use BackendConfigViolationKind as Kind;

        let strict_conflict = [
            EnvVarSnapshot { name: "AURORA_GPU", value: None },
            EnvVarSnapshot {
                name: "AURORA_PORTRAIT_FORCE_CPU",
                value: Some("1".to_owned()),
            },
            EnvVarSnapshot {
                name: "AURORA_COMPUTE_MODE",
                value: Some("strict_gpu".to_owned()),
            },
            EnvVarSnapshot {
                name: "AURORA_ORT_PROVIDERS",
                value: Some("cuda".to_owned()),
            },
            EnvVarSnapshot { name: "AURORA_NATIVE_CUDA_GRAPH", value: None },
        ];
        let report = validate_backend_configuration_from(&strict_conflict);
        assert_eq!(report.requested_execution_mode, ExecutionMode::Strict);
        assert_eq!(
            report.effective_execution_mode,
            ExecutionMode::Strict,
            "a contradictory switch must not rewrite strict to auto fallback"
        );
        assert!(report.strict_preserved());
        assert_eq!(report.render_direction, ConfigDirection::GpuRequired);
        assert_eq!(report.inference_direction, ConfigDirection::GpuPreferred);
        assert!(report
            .violations
            .iter()
            .any(|violation| violation.kind == Kind::StrictRenderWithForceCpu));
        assert!(report
            .violations
            .iter()
            .any(|violation| violation.kind == Kind::RenderCpuVsInferenceGpu));
        assert!(!report.is_consistent());
        assert_eq!(report.warnings.len(), 2);
        assert_eq!(
            detect_compute_env_conflicts_from(&strict_conflict),
            report.warnings,
            "the string detector and the typed report must share one source"
        );

        // A consistent strict configuration stays strict and quiet.
        let strict_consistent = [
            EnvVarSnapshot { name: "AURORA_GPU", value: None },
            EnvVarSnapshot { name: "AURORA_PORTRAIT_FORCE_CPU", value: None },
            EnvVarSnapshot {
                name: "AURORA_COMPUTE_MODE",
                value: Some("strict_gpu".to_owned()),
            },
            EnvVarSnapshot {
                name: "AURORA_ORT_PROVIDERS",
                value: Some("cuda,cpu".to_owned()),
            },
            EnvVarSnapshot { name: "AURORA_NATIVE_CUDA_GRAPH", value: Some("1".to_owned()) },
        ];
        let report = validate_backend_configuration_from(&strict_consistent);
        assert!(report.is_consistent());
        assert!(report.strict_preserved());
        assert_eq!(report.effective_execution_mode, ExecutionMode::Strict);
        assert!(report.warnings.is_empty());
        assert_eq!(
            detect_compute_env_conflicts_from(&strict_consistent),
            report.warnings
        );

        // Render CPU-only vs GPU inference is typed, not just a string.
        let render_cpu = [
            EnvVarSnapshot { name: "AURORA_GPU", value: Some("cpu".to_owned()) },
            EnvVarSnapshot { name: "AURORA_PORTRAIT_FORCE_CPU", value: None },
            EnvVarSnapshot { name: "AURORA_COMPUTE_MODE", value: None },
            EnvVarSnapshot {
                name: "AURORA_ORT_PROVIDERS",
                value: Some("tensorrt,cuda".to_owned()),
            },
            EnvVarSnapshot { name: "AURORA_NATIVE_CUDA_GRAPH", value: None },
        ];
        let report = validate_backend_configuration_from(&render_cpu);
        assert_eq!(report.render_direction, ConfigDirection::CpuOnly);
        assert_eq!(report.inference_direction, ConfigDirection::GpuPreferred);
        assert_eq!(
            report.violations.first().map(|violation| violation.kind),
            Some(Kind::RenderCpuVsInferenceGpu)
        );
        assert_eq!(
            report.effective_execution_mode,
            ExecutionMode::AutoFallback
        );
        assert!(report.strict_preserved());
    }

    #[test]
    #[ignore = "Release hardware benchmark: run with --release -- --ignored --nocapture"]
    fn bench_crossplatform_1080p_and_4k() {
        use std::collections::HashMap;
        use std::time::Instant;

        use aurora_portrait::autotune::ExecutionMode;
        use aurora_portrait::compute_backend::{
            ComputeBackend, CpuComputeBackend, PixelOp, PixelStageFusion,
        };
        use aurora_portrait::native_infer_cuda::execute_graph_cuda;
        use aurora_portrait::native_infer_graph::{
            execute_graph, Graph, Node, OpKind, TensorBuffer, TensorShape,
        };
        use aurora_portrait::platform_runtime::FusionRouter;
        use aurora_portrait::simd_ops::execute_fused_simd;
        use aurora_portrait::Image;

        use crate::gpu_crossplatform::{
            demosaic_bayer_cpu_ref, detail_histogram_cpu_ref, develop_cpu_ref, CfaPattern,
            DevelopParams,
        };

        let report = probe_host_platform(BackendPolicy::Auto);
        println!("BENCH_HOST_SUMMARY: {}", report.auto_diagnostic.summary);
        for p in &report.portrait_probes {
            println!(
                "BENCH_PROBE backend={} ready={} device={} api={} status={}",
                p.backend, p.driver_ready, p.device_name, p.api_version, p.status
            );
        }

        let fusion = PixelStageFusion::new()
            .with_stage(PixelOp::Brightness { delta: 0.08 })
            .unwrap()
            .with_stage(PixelOp::Whiten { strength: 0.45 })
            .unwrap()
            .with_stage(PixelOp::Rosy { strength: 0.25 })
            .unwrap()
            .with_stage(PixelOp::Temperature {
                warmth: 0.12,
                tint: -0.05,
            })
            .unwrap()
            .with_stage(PixelOp::Saturation { amount: 0.15 })
            .unwrap();

        let mut router = FusionRouter::new();
        let mut cpu = CpuComputeBackend::new();

        for (label, w, h, iters) in [("1080p", 1920u32, 1080u32, 15usize), ("4K", 3840u32, 2160u32, 10usize)] {
            let mut pixels = vec![0u8; (w * h * 4) as usize];
            for (idx, chunk) in pixels.chunks_exact_mut(4).enumerate() {
                chunk[0] = ((idx * 17) % 256) as u8;
                chunk[1] = ((idx * 31) % 256) as u8;
                chunk[2] = ((idx * 43) % 256) as u8;
                chunk[3] = 255;
            }
            let img = Image::new(w, h, pixels).unwrap();
            let mp = (w as f64 * h as f64) / 1_000_000.0;

            // Scalar CPU
            let _ = cpu.dispatch_pixel_fusion(&img, &fusion).unwrap();
            let mut ns = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                let _ = cpu.dispatch_pixel_fusion(&img, &fusion).unwrap();
                ns.push(t0.elapsed().as_nanos() as u64);
            }
            let s = TimingSummary::from_nanos(&ns).unwrap();
            println!(
                "BENCH_FUSION size={label} backend=cpu_scalar p50_ms={:.3} p95_ms={:.3} p99_ms={:.3} mp_per_s={:.2}",
                s.p50_ms, s.p95_ms, s.p99_ms, mp * 1000.0 / s.p50_ms
            );

            // SIMD CPU
            let mut dst = vec![0u8; img.pixels.len()];
            execute_fused_simd(&fusion, &img.pixels, &mut dst).unwrap();
            ns.clear();
            for _ in 0..iters {
                let t0 = Instant::now();
                execute_fused_simd(&fusion, &img.pixels, &mut dst).unwrap();
                ns.push(t0.elapsed().as_nanos() as u64);
            }
            let s = TimingSummary::from_nanos(&ns).unwrap();
            println!(
                "BENCH_FUSION size={label} backend=cpu_simd p50_ms={:.3} p95_ms={:.3} p99_ms={:.3} mp_per_s={:.2}",
                s.p50_ms, s.p95_ms, s.p99_ms, mp * 1000.0 / s.p50_ms
            );

            // CUDA, Metal, WGPU Vulkan, WGPU DX12
            for b in [
                aurora_portrait::device::Backend::Cuda,
                aurora_portrait::device::Backend::Metal,
                aurora_portrait::device::Backend::Vulkan,
                aurora_portrait::device::Backend::Dx12,
            ] {
                if router
                    .dispatch_pixel_fusion(&img, &fusion, ExecutionMode::Strict, Some(b))
                    .is_ok()
                {
                    ns.clear();
                    let mut h2d = 0u64;
                    let mut d2h = 0u64;
                    for _ in 0..iters {
                        let t0 = Instant::now();
                        let res = router
                            .dispatch_pixel_fusion(&img, &fusion, ExecutionMode::Strict, Some(b))
                            .unwrap();
                        ns.push(t0.elapsed().as_nanos() as u64);
                        h2d = res.timing.h2d_bytes;
                        d2h = res.timing.d2h_bytes;
                    }
                    let s = TimingSummary::from_nanos(&ns).unwrap();
                    println!(
                        "BENCH_FUSION size={label} backend={b} p50_ms={:.3} p95_ms={:.3} p99_ms={:.3} mp_per_s={:.2} h2d_bytes={h2d} d2h_bytes={d2h}",
                        s.p50_ms, s.p95_ms, s.p99_ms, mp * 1000.0 / s.p50_ms
                    );
                }
            }
        }

        // CrossPlatformGpuEngine: demosaic, develop, detail+histogram at 1080p
        #[cfg(feature = "wgpu-backend")]
        if let Ok(mut gpu) = CrossPlatformGpuEngine::new(ExecutionMode::Strict) {
            let (w, h, iters) = (1920u32, 1080u32, 8usize);
            let bayer: Vec<f32> = (0..(w * h) as usize).map(|i| ((i % 256) as f32) / 255.0).collect();
            let dev_params = DevelopParams {
                wb: [1.1, 1.0, 1.2],
                exposure_ev: 0.25,
                highlights: 0.1,
                shadows: 0.1,
                contrast: 0.1,
                saturation: 0.1,
            };

            let rgba_lin = demosaic_bayer_cpu_ref(&bayer, w as usize, h as usize, CfaPattern::Rggb);
            let mut ns = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                let _ = demosaic_bayer_cpu_ref(&bayer, w as usize, h as usize, CfaPattern::Rggb);
                ns.push(t0.elapsed().as_nanos() as u64);
            }
            let s = TimingSummary::from_nanos(&ns).unwrap();
            println!(
                "BENCH_ENGINE stage=demosaic size=1080p backend=cpu_ref p50_ms={:.3} p95_ms={:.3}",
                s.p50_ms, s.p95_ms
            );

            let _ = gpu.demosaic(&bayer, w, h, CfaPattern::Rggb).unwrap();
            ns.clear();
            for _ in 0..iters {
                let t0 = Instant::now();
                let _ = gpu.demosaic(&bayer, w, h, CfaPattern::Rggb).unwrap();
                ns.push(t0.elapsed().as_nanos() as u64);
            }
            let s = TimingSummary::from_nanos(&ns).unwrap();
            println!(
                "BENCH_ENGINE stage=demosaic size=1080p backend=wgpu_vulkan p50_ms={:.3} p95_ms={:.3}",
                s.p50_ms, s.p95_ms
            );

            ns.clear();
            for _ in 0..iters {
                let t0 = Instant::now();
                let _ = develop_cpu_ref(&rgba_lin, &dev_params);
                ns.push(t0.elapsed().as_nanos() as u64);
            }
            let s = TimingSummary::from_nanos(&ns).unwrap();
            println!(
                "BENCH_ENGINE stage=develop size=1080p backend=cpu_ref p50_ms={:.3} p95_ms={:.3}",
                s.p50_ms, s.p95_ms
            );

            let dev_u8 = gpu.develop(&rgba_lin, &dev_params).unwrap();
            ns.clear();
            for _ in 0..iters {
                let t0 = Instant::now();
                let _ = gpu.develop(&rgba_lin, &dev_params).unwrap();
                ns.push(t0.elapsed().as_nanos() as u64);
            }
            let s = TimingSummary::from_nanos(&ns).unwrap();
            println!(
                "BENCH_ENGINE stage=develop size=1080p backend=wgpu_vulkan p50_ms={:.3} p95_ms={:.3}",
                s.p50_ms, s.p95_ms
            );

            ns.clear();
            for _ in 0..iters {
                let t0 = Instant::now();
                let _ = detail_histogram_cpu_ref(&dev_u8, w as usize, h as usize, 0.35);
                ns.push(t0.elapsed().as_nanos() as u64);
            }
            let s = TimingSummary::from_nanos(&ns).unwrap();
            println!(
                "BENCH_ENGINE stage=detail_hist size=1080p backend=cpu_ref p50_ms={:.3} p95_ms={:.3}",
                s.p50_ms, s.p95_ms
            );

            let _ = gpu.detail_histogram(&dev_u8, w, h, 0.35).unwrap();
            ns.clear();
            for _ in 0..iters {
                let t0 = Instant::now();
                let _ = gpu.detail_histogram(&dev_u8, w, h, 0.35).unwrap();
                ns.push(t0.elapsed().as_nanos() as u64);
            }
            let s = TimingSummary::from_nanos(&ns).unwrap();
            println!(
                "BENCH_ENGINE stage=detail_hist size=1080p backend=wgpu_vulkan p50_ms={:.3} p95_ms={:.3}",
                s.p50_ms, s.p95_ms
            );
        }

        // NativeInferGraph Conv2D + SiLU benchmark (1x16x256x256 -> 1x16x256x256)
        let in_shape = TensorShape::new(1, 16, 256, 256);
        let w_shape = TensorShape::new(16, 16, 3, 3);
        let mut g = Graph::new();
        let x_id = g.fresh_id();
        g.declare_runtime_input(x_id);
        let w_id = g.add_constant(
            TensorBuffer::from_f32(w_shape, &vec![0.01f32; w_shape.numel()]).unwrap(),
        );
        let conv_out = g.fresh_id();
        g.add_node(Node::new(
            OpKind::Conv2d {
                stride: (1, 1),
                pad: (1, 1, 1, 1),
                dilation: (1, 1),
                weight: w_id,
                bias: None,
            },
            vec![x_id],
            conv_out,
            "conv",
        ));
        let silu_out = g.fresh_id();
        g.add_node(Node::new(OpKind::SiLU, vec![conv_out], silu_out, "silu"));
        g.set_outputs(vec![silu_out]);
        let mut runtime_inputs = HashMap::new();
        runtime_inputs.insert(
            x_id,
            TensorBuffer::from_f32(in_shape, &vec![0.5f32; in_shape.numel()]).unwrap(),
        );

        let _ = execute_graph(&g, &runtime_inputs).unwrap();
        let mut ns = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            let _ = execute_graph(&g, &runtime_inputs).unwrap();
            ns.push(t0.elapsed().as_nanos() as u64);
        }
        let s = TimingSummary::from_nanos(&ns).unwrap();
        println!(
            "BENCH_INFER shape=1x16x256x256 backend=cpu_ref p50_ms={:.3} p95_ms={:.3}",
            s.p50_ms, s.p95_ms
        );

        if execute_graph_cuda(&g, &runtime_inputs, ExecutionMode::Strict).is_ok() {
            ns.clear();
            for _ in 0..5 {
                let t0 = Instant::now();
                let _ = execute_graph_cuda(&g, &runtime_inputs, ExecutionMode::Strict).unwrap();
                ns.push(t0.elapsed().as_nanos() as u64);
            }
            let s = TimingSummary::from_nanos(&ns).unwrap();
            println!(
                "BENCH_INFER shape=1x16x256x256 backend=cuda p50_ms={:.3} p95_ms={:.3}",
                s.p50_ms, s.p95_ms
            );
        }
    }
}
