//! # aurora-performance-contracts
//!
//! The stable, dependency-light vocabulary that the engine, `aurora-portrait`,
//! the application shell and the Dot tuning profile agree on. It is the
//! **contract** half of AAPE: pure data, no device handles, no scheduling and
//! no allocation of device memory.
//!
//! Six envelopes cover the whole loop:
//!
//! * [`HardwareCapabilities`] — what the machine actually reports.
//! * [`RuntimePressureSnapshot`] — what the machine is doing right now.
//! * [`ResourceBudgetSnapshot`] — how much every cache and queue may use.
//! * [`WorkloadDescriptor`] — what one job needs.
//! * [`ExecutionPolicy`] — which backend/kernel/geometry to try and how it may
//!   fall back.
//! * [`DispatchReceipt`] — what actually ran, with real device identity,
//!   transfer volume, whole-output time and correctness evidence.
//!
//! ## Unknown is a value, not a guess
//!
//! Every field that cannot always be measured is an [`Option`] or a
//! [`MeasuredValue`]. [`MeasuredValue::Unknown`] serializes explicitly as
//! `{"state":"unknown"}` so a downstream consumer can tell "we measured zero"
//! from "we did not measure". This crate never fills a field with a plausible
//! default on the producer side; defaults belong to the consumer's policy.
//!
//! ## Versioning
//!
//! [`CONTRACT_VERSION`] is the wire version of every envelope in this crate.
//! Each envelope carries a `contract_version` string and exposes
//! `validate_version`; nested types are versionless because they only exist
//! inside a validated envelope. Use [`ContractVersioned`] to validate
//! generically.
//!
//! ```
//! use aurora_performance_contracts::{ResourceBudgetSnapshot, CONTRACT_VERSION};
//!
//! let budget = ResourceBudgetSnapshot::minimal();
//! assert!(budget.validate_version().is_ok());
//! assert_eq!(CONTRACT_VERSION, "aape.contracts.v1");
//! ```

#![forbid(unsafe_code)]

use std::fmt;

use serde::{Deserialize, Serialize};

/// Wire version of every envelope in this crate.
pub const CONTRACT_VERSION: &str = "aape.contracts.v1";

/// Failure to decode or validate a contract value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContractError {
    /// The envelope was produced by a different contract version.
    UnsupportedVersion {
        /// Version found on the envelope.
        found: String,
        /// Version this crate produces and accepts.
        expected: &'static str,
    },
    /// A field violates the contract's stated range or invariant.
    InvalidField {
        /// Field name, stable for diagnostics.
        field: &'static str,
        /// Human-readable reason.
        detail: String,
    },
    /// Checked arithmetic overflowed while validating or deriving a value.
    Overflow {
        /// What overflowed, stable for diagnostics.
        field: &'static str,
    },
    /// A value needed to derive a contract record was not measured. The
    /// producer refuses instead of substituting a plausible default.
    MissingInput {
        /// Which input was not measured.
        field: &'static str,
    },
}

impl fmt::Display for ContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedVersion { found, expected } => write!(
                f,
                "unsupported performance contract version {found:?}, expected {expected:?}"
            ),
            Self::InvalidField { field, detail } => write!(f, "invalid field {field}: {detail}"),
            Self::Overflow { field } => write!(f, "overflow while computing {field}"),
            Self::MissingInput { field } => {
                write!(f, "required input {field} was not measured")
            }
        }
    }
}

impl std::error::Error for ContractError {}

/// Check one envelope's `contract_version` against [`CONTRACT_VERSION`].
pub fn check_contract_version(version: &str) -> Result<(), ContractError> {
    if version == CONTRACT_VERSION {
        Ok(())
    } else {
        Err(ContractError::UnsupportedVersion {
            found: version.to_owned(),
            expected: CONTRACT_VERSION,
        })
    }
}

/// Generic version check shared by every contract envelope.
pub trait ContractVersioned {
    /// The envelope's declared contract version.
    fn contract_version(&self) -> &str;

    /// Validate the declared version against [`CONTRACT_VERSION`].
    fn validate_version(&self) -> Result<(), ContractError> {
        check_contract_version(self.contract_version())
    }

    /// Convenience predicate for call sites that only need a boolean.
    fn is_current_version(&self) -> bool {
        self.validate_version().is_ok()
    }
}

macro_rules! impl_current_version {
    ($($ty:ty),+ $(,)?) => {$(
        impl ContractVersioned for $ty {
            fn contract_version(&self) -> &str {
                CONTRACT_VERSION
            }
        }
    )+};
}

// ---------------------------------------------------------------------------
// Measured values and small shared vocabularies
// ---------------------------------------------------------------------------

/// A value that may genuinely be unknown.
///
/// `Unknown` is serialized explicitly (`{"state":"unknown"}`), never as a
/// numeric zero or a fabricated default.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", content = "value", rename_all = "snake_case")]
pub enum MeasuredValue<T> {
    /// The value was measured or explicitly supplied by the device owner.
    Known(T),
    /// The value was not measured. The consumer must decide how to proceed.
    Unknown,
}

impl<T> Default for MeasuredValue<T> {
    fn default() -> Self {
        Self::Unknown
    }
}

/// `Eq` follows the inner type: a `MeasuredValue<Known(f32)>` is only
/// `Eq` when `f32` is, which it is not. Auto traits stay granular per `T`.
impl<T: Eq> Eq for MeasuredValue<T> {}

impl<T> MeasuredValue<T> {
    /// Wrap a measured value.
    pub const fn known(value: T) -> Self {
        Self::Known(value)
    }

    /// An explicitly unmeasured value.
    pub const fn unknown() -> Self {
        Self::Unknown
    }

    /// Whether a value is present.
    pub const fn is_known(&self) -> bool {
        matches!(self, Self::Known(_))
    }

    /// Whether the value is unknown.
    pub const fn is_unknown(&self) -> bool {
        matches!(self, Self::Unknown)
    }

    /// Borrow the inner value, if present.
    pub const fn value(&self) -> Option<&T> {
        match self {
            Self::Known(value) => Some(value),
            Self::Unknown => None,
        }
    }

    /// Copy the inner value, if present and cheap to copy.
    pub fn copied(&self) -> Option<T>
    where
        T: Copy,
    {
        self.value().copied()
    }

    /// Consume the value, if present.
    pub fn into_value(self) -> Option<T> {
        match self {
            Self::Known(value) => Some(value),
            Self::Unknown => None,
        }
    }

    /// A borrowed view, preserving `Unknown`.
    pub fn as_ref(&self) -> MeasuredValue<&T> {
        match self {
            Self::Known(value) => MeasuredValue::Known(value),
            Self::Unknown => MeasuredValue::Unknown,
        }
    }

    /// Map a known value, preserving `Unknown` without calling `f`.
    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> MeasuredValue<U> {
        match self {
            Self::Known(value) => MeasuredValue::Known(f(value)),
            Self::Unknown => MeasuredValue::Unknown,
        }
    }
}

impl<T> ContractVersioned for MeasuredValue<T> {
    fn contract_version(&self) -> &str {
        CONTRACT_VERSION
    }
}

/// Numeric precision a backend or candidate can execute.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    /// 64-bit IEEE float.
    F64,
    /// 32-bit IEEE float.
    F32,
    /// 16-bit IEEE float.
    F16,
    /// Brain float 16.
    Bf16,
    /// 8-bit float, E4M3.
    #[serde(rename = "fp8_e4m3")]
    Fp8E4M3,
    /// 8-bit float, E5M2.
    #[serde(rename = "fp8_e5m2")]
    Fp8E5M2,
    /// Signed 8-bit integer.
    I8,
    /// Unsigned 8-bit integer.
    U8,
    /// Signed 4-bit integer.
    I4,
    /// Mixed precision across stages; the policy names the stage precision.
    Mixed,
    /// Precision was not reported.
    Unknown,
}

impl Precision {
    /// Whether this is an IEEE-style floating-point precision.
    pub const fn is_float(self) -> bool {
        matches!(
            self,
            Self::F64 | Self::F32 | Self::F16 | Self::Bf16 | Self::Fp8E4M3 | Self::Fp8E5M2
        )
    }

    /// Stable wire identifier. This is exactly the serde name, so a JSON
    /// consumer and a Rust caller never disagree about one precision.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F64 => "f64",
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::Fp8E4M3 => "fp8_e4m3",
            Self::Fp8E5M2 => "fp8_e5m2",
            Self::I8 => "i8",
            Self::U8 => "u8",
            Self::I4 => "i4",
            Self::Mixed => "mixed",
            Self::Unknown => "unknown",
        }
    }

    /// Parse a stable identifier, accepting the portrait vocabulary aliases
    /// `fp32`/`fp16` so a producer that names precision from the kernel side
    /// does not need a translation table of its own. Case-insensitive.
    pub fn from_stable_str(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "f64" | "fp64" => Some(Self::F64),
            "f32" | "fp32" | "float32" => Some(Self::F32),
            "f16" | "fp16" | "float16" | "half" => Some(Self::F16),
            "bf16" | "bfloat16" => Some(Self::Bf16),
            "fp8_e4m3" | "e4m3" => Some(Self::Fp8E4M3),
            "fp8_e5m2" | "e5m2" => Some(Self::Fp8E5M2),
            "i8" | "int8" => Some(Self::I8),
            "u8" | "uint8" => Some(Self::U8),
            "i4" | "int4" => Some(Self::I4),
            "mixed" => Some(Self::Mixed),
            "unknown" => Some(Self::Unknown),
            _ => None,
        }
    }
}

impl fmt::Display for Precision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for Precision {
    type Err = ContractError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::from_stable_str(value).ok_or_else(|| ContractError::InvalidField {
            field: "precision",
            detail: format!("unknown precision identifier {value:?}"),
        })
    }
}

/// Backend family identity. Kept independent of any engine enum so every crate
/// can use these contracts without depending on the engine runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendId {
    /// CPU reference implementation.
    Cpu,
    /// NVIDIA CUDA.
    Cuda,
    /// Apple Metal.
    Metal,
    /// Vulkan / portable WGPU compute.
    Vulkan,
    /// Direct3D 12 compute.
    Dx12,
    /// AMD HIP / ROCm.
    Hip,
    /// Intel oneAPI SYCL / Level Zero.
    Sycl,
    /// OpenCL.
    #[serde(rename = "opencl")]
    OpenCl,
    /// NPU / vendor AI accelerator.
    Npu,
    /// Backend not reported.
    Unknown,
}

impl BackendId {
    /// Every concrete backend, in the order used by the portrait/engine
    /// priority lists. `Unknown` is deliberately excluded: it is a diagnostic
    /// value, never a selectable backend.
    pub const ALL: [BackendId; 9] = [
        Self::Cpu,
        Self::Cuda,
        Self::Metal,
        Self::Vulkan,
        Self::Dx12,
        Self::Hip,
        Self::Sycl,
        Self::OpenCl,
        Self::Npu,
    ];

    /// Stable wire identifier. This is the same lowercase spelling as
    /// `aurora_portrait::device::Backend::as_str`, which is the bridge key
    /// between the portrait ABI and these contracts.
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
            Self::Unknown => "unknown",
        }
    }

    /// Parse a stable identifier. Case-insensitive; the legacy serde spelling
    /// `open_cl` is accepted so older rows still decode.
    pub fn from_stable_str(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "cpu" => Some(Self::Cpu),
            "cuda" => Some(Self::Cuda),
            "metal" => Some(Self::Metal),
            "vulkan" | "wgpu" => Some(Self::Vulkan),
            "dx12" | "d3d12" | "directx12" => Some(Self::Dx12),
            "hip" | "rocm" => Some(Self::Hip),
            "sycl" | "oneapi" | "level_zero" | "levelzero" => Some(Self::Sycl),
            "opencl" | "open_cl" => Some(Self::OpenCl),
            "npu" => Some(Self::Npu),
            "unknown" => Some(Self::Unknown),
            _ => None,
        }
    }

    /// Whether this backend runs on the CPU reference implementation.
    pub const fn is_cpu(self) -> bool {
        matches!(self, Self::Cpu)
    }

    /// Whether this backend is a GPU compute API.
    pub const fn is_gpu(self) -> bool {
        matches!(
            self,
            Self::Cuda
                | Self::Metal
                | Self::Vulkan
                | Self::Dx12
                | Self::Hip
                | Self::Sycl
                | Self::OpenCl
        )
    }
}

impl fmt::Display for BackendId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for BackendId {
    type Err = ContractError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::from_stable_str(value).ok_or_else(|| ContractError::InvalidField {
            field: "backend",
            detail: format!("unknown backend identifier {value:?}"),
        })
    }
}

/// How much trust to place in a telemetry or capability record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    /// Read directly from the device or operating system.
    Measured,
    /// Derived or interpolated from measured inputs.
    Estimated,
    /// No measurement was available.
    Unknown,
}

impl Confidence {
    /// Whether the record may be used for admission decisions without a
    /// lower-confidence fallback.
    pub const fn is_trusted(self) -> bool {
        matches!(self, Self::Measured)
    }
}

/// Application lifecycle phase at the telemetry instant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AppLifecycle {
    /// Visible and accepting user input.
    Foreground,
    /// Visible but idle.
    Idle,
    /// Running a user-visible export.
    Exporting,
    /// Hidden or minimized.
    Background,
    /// Unknown lifecycle.
    Unknown,
}

/// Relative priority of one unit of work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskPriority {
    /// Blocking interactive feedback (preview drag).
    Interactive,
    /// Visible but not directly under the pointer.
    Visible,
    /// Background prefetch or cache warm-up.
    Background,
    /// Export or batch work.
    Export,
    /// Priority not reported.
    Unknown,
}

/// Quality tier requested by a workload or preserved by an execution policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualityTier {
    /// Temporary draft quality for a fast first response.
    Draft,
    /// Interactive preview quality.
    Preview,
    /// Standard output quality.
    Standard,
    /// Full-resolution final quality.
    Final,
    /// Diagnostic output that need not be presentation quality.
    Diagnostic,
    /// Tier not reported.
    Unknown,
}

/// Where a workload's inputs or outputs currently reside.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DataResidency {
    /// Host pageable memory.
    CpuRam,
    /// Device-local memory.
    GpuVram,
    /// A single physical pool shared by CPU and GPU.
    SharedUma,
    /// Still on disk and not yet decoded.
    DiskBacked,
    /// Residency not known.
    Unknown,
}

/// Fallback behaviour allowed by an execution policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FallbackMode {
    /// Refuse instead of silently changing backend or geometry.
    Strict,
    /// Try the next candidate and record why the preferred one was not used.
    AutoFallback,
}

impl FallbackMode {
    /// Stable identifier (the serde name).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::AutoFallback => "auto_fallback",
        }
    }

    /// Bridge from `aurora_portrait::autotune::ExecutionMode`'s Rust spelling.
    /// `None` for anything else; an unrecognised mode is never treated as
    /// strict.
    pub fn from_execution_mode(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "strict" => Some(Self::Strict),
            "autofallback" | "auto_fallback" | "auto" => Some(Self::AutoFallback),
            _ => None,
        }
    }
}

/// Terminal (or pending) state of one dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionStatus {
    /// Submitted but not yet finished.
    Pending,
    /// Finished successfully.
    Completed,
    /// Refused before execution (budget, capability, strictness).
    Refused,
    /// Executed but failed.
    Failed,
    /// Cancelled before completion.
    Cancelled,
}

impl ExecutionStatus {
    /// Whether this is a successful terminal state.
    pub const fn is_success(self) -> bool {
        matches!(self, Self::Completed)
    }

    /// Whether the work reached a terminal state.
    pub const fn is_terminal(self) -> bool {
        !matches!(self, Self::Pending)
    }
}

/// Evidence level attached to a correctness claim.
///
/// These mirror the repository's capability ladder
/// (`aurora_portrait::autotune::VerificationStatus` and the engine's
/// `VerificationStatus`) one level per level, including `Unsupported` and
/// `ProductionWired`. A lower level never implies a higher one, and neither
/// `Unsupported` nor `Unverified` is ever a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceStatus {
    /// The device or kernel cannot run this workload at all.
    Unsupported,
    /// No correctness evidence was collected.
    Unverified,
    /// Interface designed only.
    Designed,
    /// Implementation exists but was not executed.
    Implemented,
    /// Compiles only.
    Compiled,
    /// Ran on synthetic input.
    SyntheticOk,
    /// Ran on a real device.
    DeviceOk,
    /// Matched a reference implementation numerically.
    ParityOk,
    /// Accepted on real photographs.
    PhotoOk,
    /// Wired into the production pipeline.
    ProductionWired,
    /// Wired into production and measured.
    PerfOk,
}

impl EvidenceStatus {
    /// Stable lowercase identifier (the serde name).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unsupported => "unsupported",
            Self::Unverified => "unverified",
            Self::Designed => "designed",
            Self::Implemented => "implemented",
            Self::Compiled => "compiled",
            Self::SyntheticOk => "synthetic_ok",
            Self::DeviceOk => "device_ok",
            Self::ParityOk => "parity_ok",
            Self::PhotoOk => "photo_ok",
            Self::ProductionWired => "production_wired",
            Self::PerfOk => "perf_ok",
        }
    }

    /// Map an `aurora_portrait::autotune::VerificationStatus::as_str()` value
    /// onto this ladder. The two vocabularies are one-to-one here, so no
    /// level is silently promoted or downgraded.
    pub fn from_verification_status(value: &str) -> Option<Self> {
        match value.trim().to_ascii_uppercase().as_str() {
            "UNSUPPORTED" => Some(Self::Unsupported),
            "UNVERIFIED" => Some(Self::Unverified),
            "DESIGNED" => Some(Self::Designed),
            "IMPLEMENTED" => Some(Self::Implemented),
            "COMPILED" => Some(Self::Compiled),
            "SYNTHETIC_OK" => Some(Self::SyntheticOk),
            "DEVICE_OK" => Some(Self::DeviceOk),
            "PARITY_OK" => Some(Self::ParityOk),
            "PHOTO_OK" => Some(Self::PhotoOk),
            "PRODUCTION_WIRED" => Some(Self::ProductionWired),
            "PERF_OK" => Some(Self::PerfOk),
            _ => None,
        }
    }
}

/// Why an execution policy did not use its first choice.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FallbackReason {
    /// The requested backend or candidate is unavailable on this device.
    Unavailable {
        /// Device- or adapter-reported detail.
        detail: String,
    },
    /// The candidate exceeded the admitted resource budget.
    BudgetExceeded {
        /// Which budget component was exceeded.
        detail: String,
    },
    /// The precision or geometry is unsupported by the device.
    Unsupported {
        /// Device- or adapter-reported detail.
        detail: String,
    },
    /// The device was lost or the driver failed during execution.
    DeviceLost {
        /// Driver-reported detail.
        detail: String,
    },
    /// Correctness evidence rejected the first candidate.
    CorrectnessRejected {
        /// Which check failed.
        detail: String,
    },
    /// Strict policy refused rather than fall back.
    StrictRefused {
        /// What was refused.
        detail: String,
    },
    /// Any other reason, recorded verbatim rather than categorised wrongly.
    Other {
        /// Free-form reason.
        detail: String,
    },
}

impl_current_version!(
    FallbackReason
);

// ---------------------------------------------------------------------------
// HardwareCapabilities
// ---------------------------------------------------------------------------

/// CPU core topology. `performance_cores` and `efficiency_cores` are only
/// present on hybrid designs; on a symmetric CPU both may be `Unknown` while
/// `logical_cores` is `Known`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuTopology {
    /// Total physical cores, if the OS exposes the distinction.
    pub physical_cores: MeasuredValue<u32>,
    /// Total logical processors.
    pub logical_cores: MeasuredValue<u32>,
    /// Performance cores on a hybrid CPU.
    pub performance_cores: MeasuredValue<u32>,
    /// Efficiency cores on a hybrid CPU.
    pub efficiency_cores: MeasuredValue<u32>,
}

impl CpuTopology {
    /// Best available total core count: logical, else physical, else `Unknown`.
    pub fn best_total(&self) -> MeasuredValue<u32> {
        if self.logical_cores.is_known() {
            self.logical_cores.clone()
        } else {
            self.physical_cores.clone()
        }
    }

    /// Check only the relationships that are knowable. Unknown components are
    /// not guessed; they simply do not participate.
    pub fn validate(&self) -> Result<(), ContractError> {
        let logical = self.logical_cores.value().copied();
        let physical = self.physical_cores.value().copied();
        let performance = self.performance_cores.value().copied();
        let efficiency = self.efficiency_cores.value().copied();

        if let (Some(logical), Some(physical)) = (logical, physical) {
            if physical > logical {
                return Err(ContractError::InvalidField {
                    field: "physical_cores",
                    detail: format!("physical {physical} exceeds logical {logical}"),
                });
            }
        }
        if let (Some(performance), Some(efficiency), Some(logical)) =
            (performance, efficiency, logical)
        {
            let hybrid = performance.checked_add(efficiency).ok_or(ContractError::Overflow {
                field: "performance_cores + efficiency_cores",
            })?;
            if hybrid > logical {
                return Err(ContractError::InvalidField {
                    field: "performance_cores + efficiency_cores",
                    detail: format!("hybrid core count {hybrid} exceeds logical {logical}"),
                });
            }
        }
        Ok(())
    }
}

/// CPU capability record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuCapabilities {
    /// Vendor string as reported by the OS or CPUID.
    pub vendor: MeasuredValue<String>,
    /// Model/brand string.
    pub model: MeasuredValue<String>,
    /// Physical/logical/hybrid topology.
    pub topology: CpuTopology,
    /// Precisions the CPU kernels may use.
    pub supported_precisions: Vec<Precision>,
    /// Named ISA features the runtime actually detected (`avx2`, `neon`, ...).
    pub features: Vec<String>,
}

impl_current_version!(CpuTopology, CpuCapabilities);

/// Workgroup / threadgroup and buffer limits.
///
/// All values are device-reported. A consumer that needs a limit this record
/// does not know must treat it as unavailable, never substitute a guess.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceLimits {
    /// Maximum invocations in one workgroup/threadgroup.
    pub max_threadgroup_threads: MeasuredValue<u32>,
    /// Maximum workgroup size per dimension `[x, y, z]`.
    pub max_threadgroup_dim: [MeasuredValue<u32>; 3],
    /// Maximum workgroup/threadgroup local memory in bytes.
    pub max_threadgroup_memory_bytes: MeasuredValue<u64>,
    /// Maximum bytes in one buffer or allocation.
    pub max_buffer_bytes: MeasuredValue<u64>,
    /// Maximum 2D texture dimension `[width, height]`.
    pub max_texture_dimension: [MeasuredValue<u32>; 2],
    /// Maximum registers per thread, when exposed by the driver.
    pub max_registers_per_thread: MeasuredValue<u32>,
    /// Maximum concurrent dispatches admitted by the runtime.
    pub max_in_flight_dispatches: MeasuredValue<u32>,
    /// Maximum CPU workers the runtime is willing to use.
    pub max_cpu_workers: MeasuredValue<u32>,
}

impl DeviceLimits {
    /// Reject a limit that was reported as zero; a device that reports a
    /// zero limit cannot execute anything and must not be registered.
    pub fn validate(&self) -> Result<(), ContractError> {
        for (field, value) in [
            ("max_threadgroup_threads", &self.max_threadgroup_threads),
            ("max_in_flight_dispatches", &self.max_in_flight_dispatches),
            ("max_cpu_workers", &self.max_cpu_workers),
        ] {
            if value.value().copied() == Some(0) {
                return Err(invalid(field, "reported as zero"));
            }
        }
        if self.max_buffer_bytes.value().copied() == Some(0) {
            return Err(invalid("max_buffer_bytes", "reported as zero"));
        }
        for (axis, value) in self.max_threadgroup_dim.iter().enumerate() {
            if value.value().copied() == Some(0) {
                return Err(invalid(
                    "max_threadgroup_dim",
                    format!("axis {axis} reported as zero"),
                ));
            }
        }
        for (axis, value) in self.max_texture_dimension.iter().enumerate() {
            if value.value().copied() == Some(0) {
                return Err(invalid(
                    "max_texture_dimension",
                    format!("axis {axis} reported as zero"),
                ));
            }
        }
        Ok(())
    }
}

impl_current_version!(DeviceLimits);

/// GPU capability record for one device index.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuCapabilities {
    /// Zero-based device index as enumerated by the backend.
    pub device_index: u32,
    /// Adapter name.
    pub name: MeasuredValue<String>,
    /// Adapter vendor.
    pub vendor: MeasuredValue<String>,
    /// Architecture name reported by the driver (`ada`, `rdna3`, `gen-g14`, ...).
    pub architecture: MeasuredValue<String>,
    /// Driver version.
    pub driver_version: MeasuredValue<String>,
    /// Device-local VRAM, when the device has dedicated memory.
    pub vram_bytes: MeasuredValue<u64>,
    /// Whether CPU and GPU share one physical pool.
    pub unified_memory: bool,
    /// Compute units / SMs, when reported.
    pub compute_units: MeasuredValue<u32>,
    /// Precisions this device can execute.
    pub supported_precisions: Vec<Precision>,
    /// Device-reported limits.
    pub limits: DeviceLimits,
    /// Backends that can reach this device on this platform.
    pub backend_hints: Vec<BackendId>,
}

impl_current_version!(GpuCapabilities);

/// NPU / vendor AI accelerator record.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NpuCapabilities {
    /// Zero-based device index.
    pub device_index: u32,
    /// Accelerator name.
    pub name: MeasuredValue<String>,
    /// Accelerator vendor.
    pub vendor: MeasuredValue<String>,
    /// Architecture or IP block name.
    pub architecture: MeasuredValue<String>,
    /// Runtime/SDK version used to reach the accelerator.
    pub runtime_version: MeasuredValue<String>,
    /// Advertised peak throughput in trillions of operations per second.
    pub tops: MeasuredValue<f32>,
    /// Precisions the accelerator can execute.
    pub supported_precisions: Vec<Precision>,
    /// Backends that can reach this accelerator.
    pub backend_hints: Vec<BackendId>,
}

impl_current_version!(NpuCapabilities);

/// RAM / VRAM / UMA topology.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryCapabilities {
    /// System RAM in bytes.
    pub ram_bytes: MeasuredValue<u64>,
    /// Discrete VRAM in bytes.
    pub vram_bytes: MeasuredValue<u64>,
    /// True when CPU and GPU draw from one physical pool (UMA).
    pub uma_shared_pool: bool,
    /// Largest single address range the process may allocate, if reported.
    pub total_addressable_bytes: MeasuredValue<u64>,
}

impl MemoryCapabilities {
    /// Check only relationships between values the producer actually reported.
    /// Unknown components do not participate and are never filled in.
    pub fn validate_relationships(&self) -> Result<(), ContractError> {
        if let (Some(ram), Some(addressable)) = (
            self.ram_bytes.value().copied(),
            self.total_addressable_bytes.value().copied(),
        ) {
            if ram > addressable {
                return Err(invalid(
                    "total_addressable_bytes",
                    format!("system RAM {ram} exceeds the addressable range {addressable}"),
                ));
            }
        }
        Ok(())
    }
}

impl_current_version!(MemoryCapabilities);

/// Driver, SDK and OS versions relevant to compute.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DriverVersions {
    /// Operating-system version string.
    pub os: MeasuredValue<String>,
    /// GPU driver version.
    pub gpu_driver: MeasuredValue<String>,
    /// Compute SDK version (CUDA, Metal, Vulkan, oneAPI, ...).
    pub compute_sdk: MeasuredValue<String>,
    /// NPU runtime version.
    pub npu_runtime: MeasuredValue<String>,
}

impl_current_version!(DriverVersions);

/// Ring-buffer-free telemetry timestamp.
///
/// `monotonic_ms` is always available from the process clock; wall-clock time
/// may be absent in sandboxed or offline contexts and is therefore measured.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelemetryStamp {
    /// Process monotonic milliseconds.
    pub monotonic_ms: u64,
    /// Unix epoch milliseconds, when a wall clock is trusted.
    pub unix_ms: MeasuredValue<u64>,
    /// Which component produced the stamp.
    pub source: MeasuredValue<String>,
}

impl TelemetryStamp {
    /// A stamp with only the monotonic clock available.
    pub const fn monotonic_only(monotonic_ms: u64) -> Self {
        Self {
            monotonic_ms,
            unix_ms: MeasuredValue::Unknown,
            source: MeasuredValue::Unknown,
        }
    }
}

impl_current_version!(TelemetryStamp);

/// What the machine reports it can do.
///
/// Every element is either measured or explicitly unknown. The record does not
/// claim that a listed backend is wired into the product pipeline; that is the
/// capability registry's job.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HardwareCapabilities {
    /// Contract wire version.
    pub contract_version: String,
    /// CPU record.
    pub cpu: CpuCapabilities,
    /// Enumerated GPUs. Empty when no GPU was found, not when probing failed
    /// (probing failure is recorded in `confidence`).
    pub gpus: Vec<GpuCapabilities>,
    /// Enumerated NPUs.
    pub npus: Vec<NpuCapabilities>,
    /// Memory topology.
    pub memory: MemoryCapabilities,
    /// Driver and OS versions.
    pub drivers: DriverVersions,
    /// Union of precisions the runtime may use across its devices.
    pub supported_precisions: Vec<Precision>,
    /// Device-independent limits (the strictest safe envelope).
    pub limits: DeviceLimits,
    /// How much of this record is measured versus unknown.
    pub confidence: Confidence,
}

impl HardwareCapabilities {
    /// Validate the wire version.
    pub fn validate_version(&self) -> Result<(), ContractError> {
        check_contract_version(&self.contract_version)
    }

    /// Validate version plus the knowable CPU topology invariants.
    pub fn validate(&self) -> Result<(), ContractError> {
        self.validate_version()?;
        self.cpu.topology.validate()?;
        self.limits.validate()?;
        self.memory.validate_relationships()?;
        // A capability record with no confidence claim is not actionable: it
        // cannot tell a consumer whether the values were measured or guessed.
        if self.confidence == Confidence::Unknown {
            return Err(invalid("confidence", "capability record has no confidence claim"));
        }
        // A precision advertised only in the union but by no device would let a
        // policy admit a workload no device can execute. Check the union against
        // the actual CPU/GPU/NPU declarations.
        for precision in &self.supported_precisions {
            if *precision == Precision::Unknown {
                return Err(invalid("supported_precisions", "must not contain Unknown"));
            }
            if !self.cpu.supported_precisions.contains(precision)
                && !self
                    .gpus
                    .iter()
                    .any(|gpu| gpu.supported_precisions.contains(precision))
                && !self
                    .npus
                    .iter()
                    .any(|npu| npu.supported_precisions.contains(precision))
            {
                return Err(invalid(
                    "supported_precisions",
                    format!("{precision} is not reported by any device"),
                ));
            }
        }
        for (index, gpu) in self.gpus.iter().enumerate() {
            gpu.limits.validate()?;
            if gpu.device_index == u32::MAX {
                return Err(invalid("gpus", "device index is reserved as unknown"));
            }
            if self.gpus[..index]
                .iter()
                .any(|earlier| earlier.device_index == gpu.device_index)
            {
                return Err(invalid(
                    "gpus",
                    format!("device index {} is enumerated twice", gpu.device_index),
                ));
            }
        }
        for (index, npu) in self.npus.iter().enumerate() {
            if npu.device_index == u32::MAX {
                return Err(invalid("npus", "device index is reserved as unknown"));
            }
            if self.npus[..index]
                .iter()
                .any(|earlier| earlier.device_index == npu.device_index)
            {
                return Err(invalid(
                    "npus",
                    format!("device index {} is enumerated twice", npu.device_index),
                ));
            }
            if let Some(tops) = npu.tops.value() {
                if !tops.is_finite() || *tops < 0.0 {
                    return Err(invalid("tops", "must be a finite non-negative value"));
                }
            }
        }
        Ok(())
    }

    /// Backends this record says are reachable. The CPU reference is always
    /// available; a GPU or NPU is listed only when a device advertises it.
    /// No backend is inferred from the operating system or a device name.
    pub fn available_backends(&self) -> Vec<BackendId> {
        let mut backends = vec![BackendId::Cpu];
        for gpu in &self.gpus {
            for backend in &gpu.backend_hints {
                if !backends.contains(backend) {
                    backends.push(*backend);
                }
            }
        }
        for npu in &self.npus {
            for backend in &npu.backend_hints {
                if !backends.contains(backend) {
                    backends.push(*backend);
                }
            }
        }
        backends
    }

    /// Whether any device in this record advertises `precision`.
    pub fn supports_precision(&self, precision: Precision) -> bool {
        if precision == Precision::Unknown {
            return false;
        }
        self.supported_precisions.contains(&precision)
            || self.cpu.supported_precisions.contains(&precision)
            || self
                .gpus
                .iter()
                .any(|gpu| gpu.supported_precisions.contains(&precision))
            || self
                .npus
                .iter()
                .any(|npu| npu.supported_precisions.contains(&precision))
    }

    /// Limits reported by the first GPU reachable through `backend`.
    pub fn device_limits_for(&self, backend: BackendId) -> Option<&DeviceLimits> {
        self.gpus
            .iter()
            .find(|gpu| gpu.backend_hints.contains(&backend))
            .map(|gpu| &gpu.limits)
    }

    /// Whether any enumerated GPU or NPU has a unified memory pool.
    pub fn has_uma_device(&self) -> bool {
        self.memory.uma_shared_pool
            || self.gpus.iter().any(|gpu| gpu.unified_memory)
    }
}

impl ContractVersioned for HardwareCapabilities {
    fn contract_version(&self) -> &str {
        &self.contract_version
    }
}

// ---------------------------------------------------------------------------
// RuntimePressureSnapshot
// ---------------------------------------------------------------------------

/// Memory pressure at one instant.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PressureMemory {
    /// Bytes the process may still allocate before pressure handling engages.
    pub available_bytes: MeasuredValue<u64>,
    /// Resident system RAM in use, process-wide or system-wide as labelled by
    /// the producer.
    pub ram_used_bytes: MeasuredValue<u64>,
    /// Total system RAM.
    pub ram_total_bytes: MeasuredValue<u64>,
    /// Device VRAM in use.
    pub vram_used_bytes: MeasuredValue<u64>,
    /// Total device VRAM. On UMA this is the shared pool if reported.
    pub vram_total_bytes: MeasuredValue<u64>,
    /// Whether RAM and VRAM are the same physical pool in this snapshot.
    pub uma_shared_pool: bool,
}

impl PressureMemory {
    /// Check only relationships between values the producer actually reported.
    /// A used/Total pair that exceeds its total is not a snapshot of that pool.
    pub fn validate_relationships(&self) -> Result<(), ContractError> {
        if let (Some(used), Some(total)) = (
            self.ram_used_bytes.value().copied(),
            self.ram_total_bytes.value().copied(),
        ) {
            if used > total {
                return Err(invalid(
                    "ram_used_bytes",
                    format!("used {used} exceeds total {total}"),
                ));
            }
        }
        if let (Some(used), Some(total)) = (
            self.vram_used_bytes.value().copied(),
            self.vram_total_bytes.value().copied(),
        ) {
            if used > total {
                return Err(invalid(
                    "vram_used_bytes",
                    format!("used {used} exceeds total {total}"),
                ));
            }
        }
        Ok(())
    }
}

impl_current_version!(PressureMemory);

/// Instantaneous device utilisation, each `0.0 ..= 1.0`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Utilization {
    /// CPU load fraction.
    pub cpu: MeasuredValue<f32>,
    /// GPU load fraction.
    pub gpu: MeasuredValue<f32>,
    /// NPU load fraction.
    pub npu: MeasuredValue<f32>,
}

impl Utilization {
    /// Reject fractions outside `0.0 ..= 1.0`. Unknown values are accepted.
    pub fn validate(&self) -> Result<(), ContractError> {
        for (field, value) in [
            ("cpu", &self.cpu),
            ("gpu", &self.gpu),
            ("npu", &self.npu),
        ] {
            if let Some(fraction) = value.value() {
                if !(0.0..=1.0).contains(fraction) {
                    return Err(ContractError::InvalidField {
                        field,
                        detail: format!("utilisation {fraction} outside 0.0..=1.0"),
                    });
                }
            }
        }
        Ok(())
    }
}

impl_current_version!(Utilization);

/// Queue occupancy and wait.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QueuePressure {
    /// Tasks accepted but not started.
    pub waiting_tasks: MeasuredValue<u32>,
    /// Tasks executing or submitted to a device.
    pub in_flight_tasks: MeasuredValue<u32>,
    /// Decode jobs waiting for admission.
    pub decode_waiting: MeasuredValue<u32>,
    /// Export jobs waiting for admission.
    pub export_waiting: MeasuredValue<u32>,
    /// Average wait before execution starts.
    pub average_wait_ms: MeasuredValue<f32>,
}

impl_current_version!(QueuePressure);

/// Interactive latency samples.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InteractionLatency {
    /// Most recent input-to-present latency.
    pub last_input_to_present_ms: MeasuredValue<f32>,
    /// p95 input-to-present latency over the recent window.
    pub p95_input_to_present_ms: MeasuredValue<f32>,
}

impl_current_version!(InteractionLatency);

/// Cache hit fractions, each `0.0 ..= 1.0`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CacheHitRates {
    /// Source cache hit fraction.
    pub source_cache: MeasuredValue<f32>,
    /// Preview cache hit fraction.
    pub preview_cache: MeasuredValue<f32>,
    /// Tile cache hit fraction.
    pub tile_cache: MeasuredValue<f32>,
    /// Portrait cache hit fraction.
    pub portrait_cache: MeasuredValue<f32>,
    /// Model/session cache hit fraction.
    pub model_cache: MeasuredValue<f32>,
}

impl_current_version!(CacheHitRates);

/// Thermal and power state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThermalPowerState {
    /// Temperature in degrees Celsius.
    pub temperature_c: MeasuredValue<f32>,
    /// Whether the platform reports active thermal throttling.
    pub throttling: MeasuredValue<bool>,
    /// Power source label (`ac`, `battery`, `unknown`, or vendor text).
    pub power_source: MeasuredValue<String>,
    /// Battery charge fraction `0.0 ..= 1.0`, when on battery.
    pub battery_percent: MeasuredValue<f32>,
}

impl_current_version!(ThermalPowerState);

/// What the machine is doing right now.
///
/// This is a point-in-time record. It is not smoothed and it makes no
/// prediction; consumers decide their own hysteresis.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RuntimePressureSnapshot {
    /// Contract wire version.
    pub contract_version: String,
    /// When the snapshot was taken.
    pub telemetry: TelemetryStamp,
    /// How trustworthy the snapshot is.
    pub confidence: Confidence,
    /// Application lifecycle phase.
    pub app_lifecycle: AppLifecycle,
    /// Memory pressure.
    pub memory: PressureMemory,
    /// Device utilisation.
    pub utilization: Utilization,
    /// Queue occupancy.
    pub queues: QueuePressure,
    /// Interactive latency.
    pub interaction: InteractionLatency,
    /// Cache effectiveness.
    pub caches: CacheHitRates,
    /// Thermal and power state.
    pub thermal: ThermalPowerState,
}

impl RuntimePressureSnapshot {
    /// Validate the wire version.
    pub fn validate_version(&self) -> Result<(), ContractError> {
        check_contract_version(&self.contract_version)
    }

    /// Validate version, all fractions, thermal ranges and memory relationships.
    pub fn validate(&self) -> Result<(), ContractError> {
        self.validate_version()?;
        self.utilization.validate()?;
        check_fraction("caches.source_cache", &self.caches.source_cache)?;
        check_fraction("caches.preview_cache", &self.caches.preview_cache)?;
        check_fraction("caches.tile_cache", &self.caches.tile_cache)?;
        check_fraction("caches.portrait_cache", &self.caches.portrait_cache)?;
        check_fraction("caches.model_cache", &self.caches.model_cache)?;
        check_fraction("thermal.battery_percent", &self.thermal.battery_percent)?;
        // A negative temperature is not a Celsius reading. Unknown is accepted.
        if let Some(temperature) = self.thermal.temperature_c.value().copied() {
            if !temperature.is_finite() || temperature < 0.0 {
                return Err(invalid(
                    "thermal.temperature_c",
                    "must be a finite non-negative Celsius value",
                ));
            }
        }
        check_finite_non_negative(
            "interaction.last_input_to_present_ms",
            &self.interaction.last_input_to_present_ms,
        )?;
        check_finite_non_negative(
            "interaction.p95_input_to_present_ms",
            &self.interaction.p95_input_to_present_ms,
        )?;
        check_finite_non_negative("queues.average_wait_ms", &self.queues.average_wait_ms)?;
        self.memory.validate_relationships()
    }

    /// True when the snapshot reports pressure a governor should react to.
    pub fn under_pressure(&self) -> bool {
        let high_utilisation = [&self.utilization.cpu, &self.utilization.gpu, &self.utilization.npu]
            .into_iter()
            .filter_map(|value| value.value().copied())
            .any(|fraction| fraction >= 0.90);
        let throttling = matches!(self.thermal.throttling, MeasuredValue::Known(true));
        let stalled_queue = self
            .queues
            .average_wait_ms
            .value()
            .is_some_and(|wait| *wait >= 100.0);
        high_utilisation || throttling || stalled_queue
    }
}

impl ContractVersioned for RuntimePressureSnapshot {
    fn contract_version(&self) -> &str {
        &self.contract_version
    }
}

// ---------------------------------------------------------------------------
// ResourceBudgetSnapshot
// ---------------------------------------------------------------------------

/// Background prefetch policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackgroundPrefetchBudget {
    /// Whether speculative prefetch is allowed.
    pub enabled: bool,
    /// Bytes prefetch may occupy.
    pub max_bytes: u64,
    /// Concurrent prefetch tasks.
    pub max_concurrent: u32,
}

impl_current_version!(BackgroundPrefetchBudget);

/// Every bounded resource account the runtime keeps.
///
/// `uma_shared_pool` is the important one: when true, the CPU and GPU cache
/// byte accounts draw from **one** physical pool. Consumers must never add a
/// "CPU available" and a "GPU available" number on such a device.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceBudgetSnapshot {
    /// Contract wire version.
    pub contract_version: String,
    /// Whether CPU and GPU share one physical memory pool.
    pub uma_shared_pool: bool,
    /// Byte capacity of the decoded source cache.
    pub source_cache_bytes: u64,
    /// Byte capacity of the preview cache.
    pub preview_cache_bytes: u64,
    /// Byte capacity of the cross-image tile cache.
    pub tile_cache_bytes: u64,
    /// Byte capacity of the portrait intermediate cache.
    pub portrait_cache_bytes: u64,
    /// Byte capacity of the model/session cache.
    pub model_cache_bytes: u64,
    /// Byte capacity of the tensor scratch arena.
    pub tensor_arena_bytes: u64,
    /// Byte capacity of the GPU buffer pool.
    pub gpu_buffer_pool_bytes: u64,
    /// Byte capacity of the GPU texture pool.
    pub gpu_texture_pool_bytes: u64,
    /// CPU worker slots.
    pub cpu_workers: u32,
    /// GPU dispatches allowed in flight.
    pub gpu_in_flight: u32,
    /// Concurrent decode admissions.
    pub decode_admission: u32,
    /// Concurrent export admissions.
    pub export_admission: u32,
    /// Background prefetch policy.
    pub background_prefetch: BackgroundPrefetchBudget,
}

impl ResourceBudgetSnapshot {
    /// A zero-byte, zero-slot budget. Useful as a strict starting point; it is
    /// not a recommendation.
    pub fn minimal() -> Self {
        Self {
            contract_version: CONTRACT_VERSION.to_owned(),
            uma_shared_pool: false,
            source_cache_bytes: 0,
            preview_cache_bytes: 0,
            tile_cache_bytes: 0,
            portrait_cache_bytes: 0,
            model_cache_bytes: 0,
            tensor_arena_bytes: 0,
            gpu_buffer_pool_bytes: 0,
            gpu_texture_pool_bytes: 0,
            cpu_workers: 0,
            gpu_in_flight: 0,
            decode_admission: 0,
            export_admission: 0,
            background_prefetch: BackgroundPrefetchBudget {
                enabled: false,
                max_bytes: 0,
                max_concurrent: 0,
            },
        }
    }

    /// Validate the wire version.
    pub fn validate_version(&self) -> Result<(), ContractError> {
        check_contract_version(&self.contract_version)
    }

    /// Sum the cache byte accounts, checked.
    pub fn cache_total_bytes(&self) -> Result<u64, ContractError> {
        [
            self.source_cache_bytes,
            self.preview_cache_bytes,
            self.tile_cache_bytes,
            self.portrait_cache_bytes,
            self.model_cache_bytes,
            self.tensor_arena_bytes,
        ]
        .into_iter()
        .try_fold(0u64, |acc, value| {
            acc.checked_add(value)
                .ok_or(ContractError::Overflow { field: "cache_total_bytes" })
        })
    }

    /// Sum the GPU pool byte accounts, checked.
    pub fn gpu_pool_total_bytes(&self) -> Result<u64, ContractError> {
        self.gpu_buffer_pool_bytes
            .checked_add(self.gpu_texture_pool_bytes)
            .ok_or(ContractError::Overflow { field: "gpu_pool_total_bytes" })
    }

    /// Validate version and checked byte sums.
    pub fn validate(&self) -> Result<(), ContractError> {
        self.validate_version()?;
        self.cache_total_bytes()?;
        self.gpu_pool_total_bytes()?;
        Ok(())
    }
}

impl ContractVersioned for ResourceBudgetSnapshot {
    fn contract_version(&self) -> &str {
        &self.contract_version
    }
}

// ---------------------------------------------------------------------------
// WorkloadDescriptor
// ---------------------------------------------------------------------------

/// Input geometry for one workload.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputSize {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Interleaved channels.
    pub channels: u8,
    /// Bytes per channel sample.
    pub bytes_per_sample: u8,
}

impl InputSize {
    /// Pixel count, checked.
    pub fn pixel_count(&self) -> Result<u64, ContractError> {
        u64::from(self.width)
            .checked_mul(u64::from(self.height))
            .ok_or(ContractError::Overflow { field: "pixel_count" })
    }

    /// Total tightly packed bytes, checked. Zero dimensions are invalid.
    pub fn total_bytes(&self) -> Result<u64, ContractError> {
        if self.width == 0 {
            return Err(ContractError::InvalidField {
                field: "width",
                detail: "must be greater than zero".to_owned(),
            });
        }
        if self.height == 0 {
            return Err(ContractError::InvalidField {
                field: "height",
                detail: "must be greater than zero".to_owned(),
            });
        }
        if self.channels == 0 {
            return Err(ContractError::InvalidField {
                field: "channels",
                detail: "must be greater than zero".to_owned(),
            });
        }
        if self.bytes_per_sample == 0 {
            return Err(ContractError::InvalidField {
                field: "bytes_per_sample",
                detail: "must be greater than zero".to_owned(),
            });
        }
        let samples = self
            .pixel_count()?
            .checked_mul(u64::from(self.channels))
            .ok_or(ContractError::Overflow { field: "channel_samples" })?;
        samples
            .checked_mul(u64::from(self.bytes_per_sample))
            .ok_or(ContractError::Overflow { field: "input_bytes" })
    }
}

impl_current_version!(InputSize);

/// Quality expectations for one workload.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QualityRequirement {
    /// Requested output tier.
    pub tier: QualityTier,
    /// Minimum acceptable PSNR against the reference, when a reference exists.
    pub min_psnr_db: MeasuredValue<f32>,
    /// Whether a temporary draft result may be presented first.
    pub allow_draft: bool,
}

impl QualityRequirement {
    /// Reject a non-finite or negative PSNR floor.
    pub fn validate(&self) -> Result<(), ContractError> {
        check_finite_non_negative("min_psnr_db", &self.min_psnr_db)
    }
}

impl_current_version!(QualityRequirement);

/// Where each part of a workload lives before execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidencyRequirement {
    /// Input residency.
    pub input: DataResidency,
    /// Intermediate/model residency.
    pub working_set: DataResidency,
    /// Requested output residency.
    pub output: DataResidency,
}

impl_current_version!(ResidencyRequirement);

/// Estimated demand declared by the producer. Estimates are explicitly allowed
/// to be wrong; the governor treats them as admissions input, not truth.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EstimatedDemand {
    /// Host RAM bytes.
    pub ram_bytes: MeasuredValue<u64>,
    /// Device VRAM bytes.
    pub vram_bytes: MeasuredValue<u64>,
    /// Tensor arena bytes.
    pub tensor_arena_bytes: MeasuredValue<u64>,
    /// CPU workers.
    pub cpu_workers: MeasuredValue<u32>,
    /// GPU dispatches.
    pub gpu_in_flight: MeasuredValue<u32>,
}

impl_current_version!(EstimatedDemand);

/// What one unit of work needs, independent of how it will run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkloadDescriptor {
    /// Contract wire version.
    pub contract_version: String,
    /// Stable algorithm identity.
    pub algorithm_id: String,
    /// Input geometry.
    pub input: InputSize,
    /// Requested working precision.
    pub precision: Precision,
    /// Quality expectation.
    pub quality: QualityRequirement,
    /// Where inputs/working set/output live.
    pub residency: ResidencyRequirement,
    /// Relative priority.
    pub priority: TaskPriority,
    /// Producer's resource estimate.
    pub estimated: EstimatedDemand,
}

impl WorkloadDescriptor {
    /// Validate the wire version.
    pub fn validate_version(&self) -> Result<(), ContractError> {
        check_contract_version(&self.contract_version)
    }

    /// Validate version, input geometry, algorithm identity and demand counts.
    pub fn validate(&self) -> Result<(), ContractError> {
        self.validate_version()?;
        if self.algorithm_id.trim().is_empty() {
            return Err(ContractError::InvalidField {
                field: "algorithm_id",
                detail: "must not be empty".to_owned(),
            });
        }
        self.input.total_bytes()?;
        self.quality.validate()?;
        // Unknown demand components count as zero here: this is a lower bound
        // on what the producer declared, not a guess about what it needs.
        self.declared_demand_total_bytes()?;
        // A measured demand of zero workers/in-flight dispatches is a claim that
        // no device is needed, which contradicts a non-CPU residency request.
        // Unknown stays unknown and does not participate.
        if self.estimated.cpu_workers.value().copied() == Some(0)
            && self.estimated.gpu_in_flight.value().copied() == Some(0)
            && (self.residency.working_set == DataResidency::GpuVram
                || self.residency.output == DataResidency::GpuVram)
        {
            return Err(invalid(
                "estimated",
                "GPU residency declared with zero workers and zero in-flight dispatches",
            ));
        }
        Ok(())
    }

    /// Upper bound of the declared demand, checked. Unknown components count
    /// as zero; this is a lower bound when values are unknown, not a guess.
    pub fn declared_demand_total_bytes(&self) -> Result<u64, ContractError> {
        let sum = |values: [&MeasuredValue<u64>; 3]| {
            values.into_iter().filter_map(|value| value.value().copied()).try_fold(
                0u64,
                |acc, value| {
                    acc.checked_add(value)
                        .ok_or(ContractError::Overflow { field: "declared_demand_total_bytes" })
                },
            )
        };
        sum([
            &self.estimated.ram_bytes,
            &self.estimated.vram_bytes,
            &self.estimated.tensor_arena_bytes,
        ])
    }
}

impl ContractVersioned for WorkloadDescriptor {
    fn contract_version(&self) -> &str {
        &self.contract_version
    }
}

// ---------------------------------------------------------------------------
// ExecutionPolicy
// ---------------------------------------------------------------------------

/// Three-dimensional workgroup/block geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkgroupSize {
    /// X dimension.
    pub x: u32,
    /// Y dimension.
    pub y: u32,
    /// Z dimension.
    pub z: u32,
}

impl WorkgroupSize {
    /// Total invocations, checked.
    pub fn total_invocations(&self) -> Result<u64, ContractError> {
        u64::from(self.x)
            .checked_mul(u64::from(self.y))
            .and_then(|xy| xy.checked_mul(u64::from(self.z)))
            .ok_or(ContractError::Overflow { field: "workgroup_total_invocations" })
    }

    /// Reject a zero dimension.
    pub fn validate(&self) -> Result<(), ContractError> {
        if self.x == 0 || self.y == 0 || self.z == 0 {
            return Err(ContractError::InvalidField {
                field: "workgroup",
                detail: "dimensions must be greater than zero".to_owned(),
            });
        }
        Ok(())
    }
}

impl_current_version!(WorkgroupSize);

/// Block geometry. Mirrors [`WorkgroupSize`] with a separate name so a policy
/// can distinguish a workgroup from a thread-block on APIs that expose both.
pub type BlockSize = WorkgroupSize;

/// Tile geometry for tiled execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileGeometry {
    /// Tile width in pixels.
    pub width: u32,
    /// Tile height in pixels.
    pub height: u32,
    /// Overlap in pixels on each interior edge.
    pub overlap_px: u32,
}

impl TileGeometry {
    /// Reject zero tile dimensions.
    pub fn validate(&self) -> Result<(), ContractError> {
        if self.width == 0 || self.height == 0 {
            return Err(ContractError::InvalidField {
                field: "tile",
                detail: "dimensions must be greater than zero".to_owned(),
            });
        }
        Ok(())
    }
}

impl_current_version!(TileGeometry);

/// Backend request and ordered candidate list.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendPreference {
    /// Backend the caller wants.
    pub requested: BackendId,
    /// Ordered fallback candidates. Empty with `Strict` means "requested only".
    pub candidates: Vec<BackendId>,
}

impl_current_version!(BackendPreference);

/// Concurrency limits carried with a policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConcurrencyPolicy {
    /// Maximum parallel tasks sharing this policy.
    pub max_parallel_tasks: u32,
    /// Maximum queued tasks.
    pub max_queued_tasks: u32,
}

impl_current_version!(ConcurrencyPolicy);

/// How one workload should be executed, and how it may fall back.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExecutionPolicy {
    /// Contract wire version.
    pub contract_version: String,
    /// Policy schema/runtime version (monotonic per producer).
    pub policy_version: String,
    /// Requested backend and candidates.
    pub backend: BackendPreference,
    /// Workgroup/threadgroup geometry to request.
    pub workgroup: WorkgroupSize,
    /// Block geometry to request.
    pub block: BlockSize,
    /// Tile geometry to request.
    pub tile: TileGeometry,
    /// Vector width in elements.
    pub vector_width: u32,
    /// Thread count requested from the CPU runtime.
    pub thread_count: u32,
    /// Temporary draft quality permitted while the full result renders.
    pub draft_quality: QualityTier,
    /// Concurrency limits.
    pub concurrency: ConcurrencyPolicy,
    /// Resource budget in force when the policy was built.
    pub budget: ResourceBudgetSnapshot,
    /// Strict or auto-fallback.
    pub fallback: FallbackMode,
}

impl ExecutionPolicy {
    /// Validate the wire version of this policy and its nested budget.
    pub fn validate_version(&self) -> Result<(), ContractError> {
        check_contract_version(&self.contract_version)?;
        self.budget.validate_version()
    }

    /// Validate version plus geometry and concurrency invariants.
    pub fn validate(&self) -> Result<(), ContractError> {
        self.validate_version()?;
        if self.policy_version.trim().is_empty() {
            return Err(ContractError::InvalidField {
                field: "policy_version",
                detail: "must not be empty".to_owned(),
            });
        }
        self.workgroup.validate()?;
        self.block.validate()?;
        self.tile.validate()?;
        if self.vector_width == 0 {
            return Err(ContractError::InvalidField {
                field: "vector_width",
                detail: "must be greater than zero".to_owned(),
            });
        }
        if self.thread_count == 0 {
            return Err(ContractError::InvalidField {
                field: "thread_count",
                detail: "must be greater than zero".to_owned(),
            });
        }
        if self.concurrency.max_parallel_tasks == 0 {
            return Err(ContractError::InvalidField {
                field: "max_parallel_tasks",
                detail: "must be greater than zero".to_owned(),
            });
        }
        if self.fallback == FallbackMode::Strict && !self.backend.candidates.is_empty() {
            return Err(ContractError::InvalidField {
                field: "candidates",
                detail: "a Strict policy must not carry fallback candidates".to_owned(),
            });
        }
        self.budget.validate()?;
        // A zero-parallelism policy can never admit a job, and a queue ceiling
        // below the parallel ceiling would let more tasks run than are queued.
        check_positive("max_parallel_tasks", self.concurrency.max_parallel_tasks)?;
        if self.concurrency.max_queued_tasks < self.concurrency.max_parallel_tasks {
            return Err(invalid(
                "max_queued_tasks",
                "queue ceiling must be at least the parallel task ceiling",
            ));
        }
        if self.backend.requested == BackendId::Unknown {
            return Err(invalid("requested", "policy must name a requested backend"));
        }
        for candidate in &self.backend.candidates {
            if *candidate == BackendId::Unknown {
                return Err(invalid("candidates", "must not contain Unknown"));
            }
        }
        Ok(())
    }

    /// Whether this policy forbids substitution.
    pub const fn is_strict(&self) -> bool {
        matches!(self.fallback, FallbackMode::Strict)
    }

    /// Refuse a policy that is not Strict. This is the gate the strict entry
    /// point calls before it considers a dispatch.
    pub fn require_strict(&self) -> Result<(), ContractError> {
        if self.is_strict() {
            Ok(())
        } else {
            Err(ContractError::InvalidField {
                field: "fallback",
                detail: "strict execution requires FallbackMode::Strict".to_owned(),
            })
        }
    }

    /// Project the policy's requested geometry into a dispatch request.
    pub fn dispatch_request(&self, algorithm_id: impl Into<String>) -> DispatchRequest {
        DispatchRequest {
            policy_version: self.policy_version.clone(),
            algorithm_id: algorithm_id.into(),
            requested_backend: self.backend.requested,
            parameters: RequestedParameters {
                workgroup: self.workgroup,
                block: self.block,
                tile: self.tile,
                vector_width: self.vector_width,
                thread_count: self.thread_count,
            },
        }
    }

    /// Check the requested geometry against the limits a device actually
    /// reported. Unknown limits do not participate; they are never guessed.
    pub fn validate_against_limits(&self, limits: &DeviceLimits) -> Result<(), ContractError> {
        self.validate()?;
        if let Some(threads) = limits.max_threadgroup_threads.value().copied() {
            if self.workgroup.total_invocations()? > u64::from(threads) {
                return Err(invalid(
                    "workgroup",
                    format!("requested invocations exceed device limit {threads}"),
                ));
            }
        }
        for (axis, (requested, limit)) in [
            (self.workgroup.x, &limits.max_threadgroup_dim[0]),
            (self.workgroup.y, &limits.max_threadgroup_dim[1]),
            (self.workgroup.z, &limits.max_threadgroup_dim[2]),
        ]
        .into_iter()
        .enumerate()
        {
            if let Some(limit) = limit.value().copied() {
                if requested > limit {
                    return Err(invalid(
                        "workgroup",
                        format!("axis {axis} requests {requested}, device allows {limit}"),
                    ));
                }
            }
        }
        if let Some(workers) = limits.max_cpu_workers.value().copied() {
            if self.thread_count > workers {
                return Err(invalid(
                    "thread_count",
                    format!("requests {workers} workers or fewer"),
                ));
            }
        }
        Ok(())
    }

    /// Pre-execution legality gate for one workload against this policy and
    /// the hardware record.
    ///
    /// This answers exactly one question — "may this policy run this workload
    /// as written on this machine?" — and, when the answer is yes, reports
    /// which of the policy's *already ordered* backends that check landed on.
    ///
    /// It is **not** an AutoTune search and does not replace Dot's decision
    /// policy. It never scores, benchmarks, ranks or explores candidates, never
    /// changes the requested geometry or precision, and never builds a
    /// different policy. Which backends to try, in which order, and when to
    /// re-tune stays entirely with Dot's AutoTune; this method only refuses
    /// what is already known to be illegal (an unsupported precision, a Strict
    /// policy that would have to substitute, or declared demand above the
    /// budget).
    pub fn admit(
        &self,
        workload: &WorkloadDescriptor,
        hardware: &HardwareCapabilities,
    ) -> Result<AdmissionDecision, FallbackReason> {
        self.validate().map_err(|error| FallbackReason::Other {
            detail: format!("invalid policy: {error}"),
        })?;
        workload.validate().map_err(|error| FallbackReason::Other {
            detail: format!("invalid workload: {error}"),
        })?;

        if !hardware.supports_precision(workload.precision) {
            return Err(FallbackReason::Unsupported {
                detail: format!(
                    "no device reports the requested precision {}",
                    workload.precision
                ),
            });
        }

        let available = hardware.available_backends();
        let admitted = self
            .candidate_order()
            .into_iter()
            .find(|backend| available.contains(backend));
        let Some(admitted) = admitted else {
            if self.is_strict() {
                return Err(FallbackReason::StrictRefused {
                    detail: format!(
                        "requested {} is unavailable and Strict forbids substituting another backend",
                        self.backend.requested
                    ),
                });
            }
            return Err(FallbackReason::Unavailable {
                detail: "no requested backend is reachable on this device".to_owned(),
            });
        };
        if admitted != self.backend.requested && self.is_strict() {
            return Err(FallbackReason::StrictRefused {
                detail: format!(
                    "requested {} is unavailable and Strict forbids falling back to {}",
                    self.backend.requested, admitted
                ),
            });
        }

        let declared = workload.declared_demand_total_bytes().map_err(|error| {
            FallbackReason::Other {
                detail: format!("invalid demand: {error}"),
            }
        })?;
        let ram = workload
            .estimated
            .ram_bytes
            .value()
            .copied()
            .unwrap_or(0)
            .checked_add(
                workload
                    .estimated
                    .tensor_arena_bytes
                    .value()
                    .copied()
                    .unwrap_or(0),
            )
            .ok_or(FallbackReason::Other {
                detail: "declared RAM demand overflows".to_owned(),
            })?;
        let vram = workload
            .estimated
            .vram_bytes
            .value()
            .copied()
            .unwrap_or(0);
        let budget = &self.budget;
        let cache_bytes = budget.cache_total_bytes().map_err(|error| {
            FallbackReason::Other {
                detail: format!("budget overflow: {error}"),
            }
        })?;
        let gpu_pool_bytes = budget.gpu_pool_total_bytes().map_err(|error| {
            FallbackReason::Other {
                detail: format!("budget overflow: {error}"),
            }
        })?;
        if budget.uma_shared_pool {
            let capacity = cache_bytes
                .checked_add(gpu_pool_bytes)
                .ok_or(FallbackReason::Other {
                    detail: "budget overflow: shared pool".to_owned(),
                })?;
            if ram.checked_add(vram).unwrap_or(u64::MAX) > capacity {
                return Err(FallbackReason::BudgetExceeded {
                    detail: format!("declared {declared} bytes exceed the shared pool {capacity}"),
                });
            }
        } else {
            if ram > cache_bytes {
                return Err(FallbackReason::BudgetExceeded {
                    detail: "declared RAM demand exceeds the cache accounts".to_owned(),
                });
            }
            if vram > gpu_pool_bytes {
                return Err(FallbackReason::BudgetExceeded {
                    detail: "declared VRAM demand exceeds the GPU pool accounts".to_owned(),
                });
            }
        }
        if let Some(workers) = workload.estimated.cpu_workers.value().copied() {
            if workers > budget.cpu_workers {
                return Err(FallbackReason::BudgetExceeded {
                    detail: format!("demand asks {workers} workers, budget allows {}", budget.cpu_workers),
                });
            }
        }
        if let Some(in_flight) = workload.estimated.gpu_in_flight.value().copied() {
            if in_flight > budget.gpu_in_flight {
                return Err(FallbackReason::BudgetExceeded {
                    detail: format!(
                        "demand asks {in_flight} in-flight dispatches, budget allows {}",
                        budget.gpu_in_flight
                    ),
                });
            }
        }

        let fallback = (admitted != self.backend.requested).then(|| FallbackReason::Unavailable {
            detail: format!(
                "requested {} unavailable; admitted {}",
                self.backend.requested, admitted
            ),
        });
        Ok(AdmissionDecision {
            backend: admitted,
            fallback,
            declared_demand_bytes: declared,
        })
    }

    /// Ordered execution candidates: the requested backend first, then the
    /// explicit candidates, deduplicated, and never empty.
    ///
    /// This mirrors the order the policy already declares; it does not produce
    /// a preference of its own. Choosing or reordering candidates is Dot's
    /// AutoTune decision, not a contract-level one.
    pub fn candidate_order(&self) -> Vec<BackendId> {
        let mut order = Vec::with_capacity(self.backend.candidates.len() + 1);
        order.push(self.backend.requested);
        for candidate in &self.backend.candidates {
            if !order.contains(candidate) {
                order.push(*candidate);
            }
        }
        order
    }
}

impl ContractVersioned for ExecutionPolicy {
    fn contract_version(&self) -> &str {
        &self.contract_version
    }
}

/// What [`ExecutionPolicy::admit`] decided.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdmissionDecision {
    /// Backend the policy order lands on.
    pub backend: BackendId,
    /// Why that is not the requested backend, when it is not. A Strict policy
    /// never produces this: it refuses instead.
    pub fallback: Option<FallbackReason>,
    /// Declared demand the decision was checked against (unknown components
    /// count as zero, so this is a lower bound).
    pub declared_demand_bytes: u64,
}

impl_current_version!(AdmissionDecision);

// ---------------------------------------------------------------------------
// DispatchReceipt
// ---------------------------------------------------------------------------

/// Parameters the caller asked for.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestedParameters {
    /// Workgroup geometry requested.
    pub workgroup: WorkgroupSize,
    /// Block geometry requested.
    pub block: BlockSize,
    /// Tile geometry requested.
    pub tile: TileGeometry,
    /// Vector width requested.
    pub vector_width: u32,
    /// Thread count requested.
    pub thread_count: u32,
}

impl_current_version!(RequestedParameters);

/// The request side of a dispatch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DispatchRequest {
    /// Policy version in force when the request was formed.
    pub policy_version: String,
    /// Algorithm identity.
    pub algorithm_id: String,
    /// Backend the caller requested.
    pub requested_backend: BackendId,
    /// Requested geometry and counts.
    pub parameters: RequestedParameters,
}

impl DispatchRequest {
    /// Check that the requested backend and geometry are legal before dispatch.
    /// A request must name a real backend; `Unknown` is not a request.
    pub fn validate(&self) -> Result<(), ContractError> {
        if self.policy_version.trim().is_empty() {
            return Err(invalid("policy_version", "must not be empty"));
        }
        if self.algorithm_id.trim().is_empty() {
            return Err(invalid("algorithm_id", "must not be empty"));
        }
        if self.requested_backend == BackendId::Unknown {
            return Err(invalid("requested_backend", "must name a real backend"));
        }
        self.parameters.validate()
    }
}

impl_current_version!(DispatchRequest);

impl RequestedParameters {
    /// Validate requested geometry and counts. All values must be positive and
    /// must not exceed the bridge's own safety ceiling.
    pub fn validate(&self) -> Result<(), ContractError> {
        self.workgroup.validate()?;
        self.block.validate()?;
        self.tile.validate()?;
        check_positive("vector_width", self.vector_width)?;
        check_positive("thread_count", self.thread_count)?;
        if self.vector_width > TuningParameters::MAX_WORKGROUP_DIM
            || self.thread_count > TuningParameters::MAX_WORKGROUP_DIM
        {
            return Err(invalid(
                "parameters",
                "vector width or thread count exceeds the contract ceiling",
            ));
        }
        Ok(())
    }
}

impl EffectiveParameters {
    /// Validate the parameters that actually took effect. Precision and backend
    /// are mandatory; geometry must be real and positive.
    pub fn validate(&self) -> Result<(), ContractError> {
        if self.backend == BackendId::Unknown {
            return Err(invalid("backend", "must name a real backend"));
        }
        if self.precision == Precision::Unknown {
            return Err(invalid("precision", "must name a real precision"));
        }
        RequestedParameters {
            workgroup: self.workgroup,
            block: self.block,
            tile: self.tile,
            vector_width: self.vector_width,
            thread_count: self.thread_count,
        }
        .validate()
    }
}

/// Parameters that actually took effect.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EffectiveParameters {
    /// Backend that received the work.
    pub backend: BackendId,
    /// Workgroup geometry actually used.
    pub workgroup: WorkgroupSize,
    /// Block geometry actually used.
    pub block: BlockSize,
    /// Tile geometry actually used.
    pub tile: TileGeometry,
    /// Vector width actually used.
    pub vector_width: u32,
    /// Thread count actually used.
    pub thread_count: u32,
    /// Precision actually used.
    pub precision: Precision,
    /// Draft quality actually used, when the result is a draft.
    pub draft_quality: QualityTier,
}

impl_current_version!(EffectiveParameters);

/// Real device identity for a dispatch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceIdentity {
    /// Backend that owns the device.
    pub backend: BackendId,
    /// Zero-based device index.
    pub device_index: u32,
    /// Adapter name as reported to the process.
    pub name: MeasuredValue<String>,
    /// Adapter architecture as reported to the process.
    pub architecture: MeasuredValue<String>,
    /// Driver version.
    pub driver_version: MeasuredValue<String>,
}

impl_current_version!(DeviceIdentity);

/// Bytes moved for a dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransferVolume {
    /// Host-to-device bytes.
    pub host_to_device_bytes: u64,
    /// Device-to-host bytes.
    pub device_to_host_bytes: u64,
}

impl TransferVolume {
    /// Total transferred bytes, checked.
    pub fn total_bytes(&self) -> Result<u64, ContractError> {
        self.host_to_device_bytes
            .checked_add(self.device_to_host_bytes)
            .ok_or(ContractError::Overflow { field: "transfer_total_bytes" })
    }
}

impl_current_version!(TransferVolume);

/// Whole-output timing. Kernel time is optional; total output time is
/// mandatory because it is the number a user actually experiences.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElapsedTime {
    /// End-to-end elapsed microseconds from submit to presentable output.
    pub total_output_us: u64,
    /// Device kernel time, when available.
    pub kernel_us: MeasuredValue<u64>,
    /// Transfer time, when available.
    pub transfer_us: MeasuredValue<u64>,
}

impl_current_version!(ElapsedTime);

/// Resources observed during a dispatch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceUsage {
    /// Peak host RAM bytes.
    pub peak_ram_bytes: MeasuredValue<u64>,
    /// Peak device VRAM bytes.
    pub peak_vram_bytes: MeasuredValue<u64>,
    /// Peak tensor arena bytes.
    pub peak_tensor_arena_bytes: MeasuredValue<u64>,
    /// CPU workers used.
    pub cpu_workers: MeasuredValue<u32>,
    /// GPU dispatches in flight at peak.
    pub gpu_in_flight: MeasuredValue<u32>,
}

impl_current_version!(ResourceUsage);

/// What was checked to justify calling the output correct.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CorrectnessEvidence {
    /// Evidence ladder level.
    pub status: EvidenceStatus,
    /// Reference implementation or fixture identity.
    pub reference: MeasuredValue<String>,
    /// Maximum absolute error against the reference.
    pub max_abs_error: MeasuredValue<f32>,
    /// PSNR against the reference.
    pub psnr_db: MeasuredValue<f32>,
    /// Samples compared.
    pub compared_samples: MeasuredValue<u64>,
}

impl_current_version!(CorrectnessEvidence);

/// What actually ran.
///
/// This is a one-way telemetry record: it reports facts, not intentions. A
/// receipt with `status == Refused` never claims the output exists.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DispatchReceipt {
    /// Contract wire version.
    pub contract_version: String,
    /// What was requested.
    pub request: DispatchRequest,
    /// What actually took effect.
    pub effective: EffectiveParameters,
    /// Backend the caller requested.
    pub requested_backend: BackendId,
    /// Backend that actually ran (or refused) the work.
    pub actual_backend: BackendId,
    /// Real device identity.
    pub device: DeviceIdentity,
    /// Terminal or pending state.
    pub status: ExecutionStatus,
    /// Data moved.
    pub transfers: TransferVolume,
    /// Whole-output timing.
    pub elapsed: ElapsedTime,
    /// Observed resource use.
    pub resources: ResourceUsage,
    /// Why a different backend was used, when it was.
    pub fallback_reason: Option<FallbackReason>,
    /// Correctness evidence for this dispatch.
    pub correctness: CorrectnessEvidence,
}

impl DispatchReceipt {
    /// Validate the wire version.
    pub fn validate_version(&self) -> Result<(), ContractError> {
        check_contract_version(&self.contract_version)
    }

    /// Validate version, transfer arithmetic and the fallback invariant: a
    /// successful dispatch that used a backend other than the requested one
    /// must say why. A refused or failed dispatch may have no fallback.
    ///
    /// A `Refused` receipt is additionally held to the zero-cost invariant:
    /// no transferred bytes, no `total_output_us`, and no measured
    /// `kernel_us`/`transfer_us`. `Unknown` timing is allowed there because
    /// nothing ran to measure.
    pub fn validate(&self) -> Result<(), ContractError> {
        self.validate_version()?;
        self.request.validate()?;
        self.effective.validate()?;
        self.transfers.total_bytes()?;
        if self.device.backend == BackendId::Unknown {
            return Err(invalid("device.backend", "must name a real backend"));
        }
        if self.request.requested_backend != self.requested_backend {
            return Err(invalid(
                "requested_backend",
                "disagrees with request.requested_backend",
            ));
        }
        if self.status.is_success() && self.effective.backend != self.actual_backend {
            return Err(invalid(
                "effective.backend",
                "a successful dispatch must report the backend that ran",
            ));
        }
        if self.status.is_success()
            && self.actual_backend != self.requested_backend
            && self.fallback_reason.is_none()
        {
            return Err(ContractError::InvalidField {
                field: "fallback_reason",
                detail: "a successful dispatch on a non-requested backend must record why"
                    .to_owned(),
            });
        }
        if self.status == ExecutionStatus::Refused {
            if self.transfers.total_bytes()? != 0 {
                return Err(invalid(
                    "transfers",
                    "a refused dispatch must not report data movement",
                ));
            }
            if self.elapsed.total_output_us != 0 {
                return Err(invalid(
                    "elapsed.total_output_us",
                    "a refused dispatch must not report output time",
                ));
            }
            // Zero cost is an invariant of a refusal, not merely a convention
            // of `refused()`. `Unknown` is accepted (nothing ran, so there may
            // be nothing to report); a measured non-zero value is not.
            for (field, value) in [
                ("elapsed.kernel_us", &self.elapsed.kernel_us),
                ("elapsed.transfer_us", &self.elapsed.transfer_us),
            ] {
                if value.value().copied().is_some_and(|micros| micros != 0) {
                    return Err(invalid(
                        field,
                        "a refused dispatch must not report elapsed device or transfer time",
                    ));
                }
            }
            if self.fallback_reason.is_none() {
                return Err(invalid(
                    "fallback_reason",
                    "a refused dispatch must record why it was refused",
                ));
            }
            if self.has_parity_evidence() {
                return Err(invalid(
                    "correctness.status",
                    "a refused dispatch cannot carry parity evidence",
                ));
            }
        }
        check_finite_non_negative("correctness.psnr_db", &self.correctness.psnr_db)?;
        check_finite_non_negative("correctness.max_abs_error", &self.correctness.max_abs_error)?;
        Ok(())
    }

    /// Build the receipt for a dispatch refused before anything ran.
    ///
    /// Zeros here are facts, not placeholders: nothing was transferred and no
    /// output was produced. Correctness is explicitly `Unverified`.
    pub fn refused(
        request: DispatchRequest,
        device: DeviceIdentity,
        reason: FallbackReason,
        effective: EffectiveParameters,
    ) -> Self {
        let requested_backend = request.requested_backend;
        let actual_backend = device.backend;
        Self {
            contract_version: CONTRACT_VERSION.to_owned(),
            request,
            effective,
            requested_backend,
            actual_backend,
            device,
            status: ExecutionStatus::Refused,
            transfers: TransferVolume {
                host_to_device_bytes: 0,
                device_to_host_bytes: 0,
            },
            elapsed: ElapsedTime {
                total_output_us: 0,
                kernel_us: MeasuredValue::Unknown,
                transfer_us: MeasuredValue::Unknown,
            },
            resources: ResourceUsage {
                peak_ram_bytes: MeasuredValue::Unknown,
                peak_vram_bytes: MeasuredValue::Unknown,
                peak_tensor_arena_bytes: MeasuredValue::Unknown,
                cpu_workers: MeasuredValue::Unknown,
                gpu_in_flight: MeasuredValue::Unknown,
            },
            fallback_reason: Some(reason),
            correctness: CorrectnessEvidence {
                status: EvidenceStatus::Unverified,
                reference: MeasuredValue::Unknown,
                max_abs_error: MeasuredValue::Unknown,
                psnr_db: MeasuredValue::Unknown,
                compared_samples: MeasuredValue::Unknown,
            },
        }
    }

    /// Whether the receipt is internally consistent with a strict request:
    /// the algorithm and backend agree and a successful run used exactly the
    /// requested backend with no fallback record.
    pub fn validate_against_request(
        &self,
        request: &StrictExecutionRequest,
    ) -> Result<(), ContractError> {
        self.validate()?;
        request.validate()?;
        if self.request.algorithm_id != request.algorithm_id {
            return Err(invalid(
                "algorithm_id",
                "receipt and strict request disagree",
            ));
        }
        if self.requested_backend != request.backend {
            return Err(invalid("requested_backend", "receipt and strict request disagree"));
        }
        if self.status.is_success() {
            if self.actual_backend != request.backend || self.fallback_reason.is_some() {
                return Err(invalid(
                    "status",
                    "a strict run that fell back is a refusal, not a success",
                ));
            }
            if self.effective.precision != request.precision
                && request.precision != Precision::Mixed
                && self.effective.precision != Precision::Mixed
            {
                return Err(invalid(
                    "effective.precision",
                    "receipt reports a precision the request did not ask for",
                ));
            }
        }
        Ok(())
    }

    /// Whether the receipt describes a successful dispatch.
    pub fn is_success(&self) -> bool {
        self.status.is_success()
    }

    /// Whether the receipt carries at least parity-level correctness evidence.
    pub fn has_parity_evidence(&self) -> bool {
        self.correctness.status >= EvidenceStatus::ParityOk
    }
}

impl ContractVersioned for DispatchReceipt {
    fn contract_version(&self) -> &str {
        &self.contract_version
    }
}

// ---------------------------------------------------------------------------
// Numeric validation helpers
// ---------------------------------------------------------------------------

/// Reject a non-finite or negative scalar. `Unknown` is accepted: not knowing
/// a value is not the same as measuring an impossible one.
pub fn check_finite_non_negative(
    field: &'static str,
    value: &MeasuredValue<f32>,
) -> Result<(), ContractError> {
    let Some(value) = value.value().copied() else {
        return Ok(());
    };
    if !value.is_finite() {
        return Err(ContractError::InvalidField {
            field,
            detail: format!("must be finite, got {value}"),
        });
    }
    if value < 0.0 {
        return Err(ContractError::InvalidField {
            field,
            detail: format!("must be non-negative, got {value}"),
        });
    }
    Ok(())
}

/// Reject a fraction outside `0.0 ..= 1.0` (including NaN).
pub fn check_fraction(
    field: &'static str,
    value: &MeasuredValue<f32>,
) -> Result<(), ContractError> {
    let Some(value) = value.value().copied() else {
        return Ok(());
    };
    if !(0.0..=1.0).contains(&value) {
        return Err(ContractError::InvalidField {
            field,
            detail: format!("fraction {value} outside 0.0..=1.0"),
        });
    }
    Ok(())
}

/// Reject a zero count where a positive one is required.
pub fn check_positive(field: &'static str, value: u32) -> Result<(), ContractError> {
    if value == 0 {
        return Err(ContractError::InvalidField {
            field,
            detail: "must be greater than zero".to_owned(),
        });
    }
    Ok(())
}

fn invalid(field: &'static str, detail: impl Into<String>) -> ContractError {
    ContractError::InvalidField {
        field,
        detail: detail.into(),
    }
}

// ---------------------------------------------------------------------------
// ResourceBudget (candidate-side limits)
// ---------------------------------------------------------------------------

/// Per-dispatch limits handed to a kernel candidate.
///
/// This is the contract-side mirror of `aurora_portrait::autotune::ResourceBudget`
/// so Dot can reason about a candidate without linking the portrait crate. It
/// is deliberately separate from [`ResourceBudgetSnapshot`]: that one is the
/// engine's cache/queue ledger, this one is the ceiling for one launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceBudget {
    /// Device-local bytes one dispatch may allocate.
    pub max_vram_bytes: u64,
    /// Host staging bytes one dispatch may allocate.
    pub max_staging_bytes: u64,
    /// Workgroup/threadgroup local bytes one dispatch may use.
    pub max_shared_memory_bytes: u32,
    /// Threads per workgroup/threadgroup.
    pub max_threads_per_group: u32,
    /// Dispatches admitted concurrently.
    pub max_concurrent_dispatches: u32,
}

impl ResourceBudget {
    /// Conservative mobile preset. Matches the portrait crate's numbers so the
    /// two vocabularies cannot drift apart silently.
    pub const fn conservative_mobile() -> Self {
        Self {
            max_vram_bytes: 512 * 1024 * 1024,
            max_staging_bytes: 64 * 1024 * 1024,
            max_shared_memory_bytes: 16 * 1024,
            max_threads_per_group: 256,
            max_concurrent_dispatches: 2,
        }
    }

    /// Desktop preset. Matches the portrait crate's numbers.
    pub const fn desktop_default() -> Self {
        Self {
            max_vram_bytes: 2048 * 1024 * 1024,
            max_staging_bytes: 256 * 1024 * 1024,
            max_shared_memory_bytes: 48 * 1024,
            max_threads_per_group: 1024,
            max_concurrent_dispatches: 8,
        }
    }

    /// Reject a budget that cannot admit anything.
    pub fn validate(&self) -> Result<(), ContractError> {
        check_positive("max_threads_per_group", self.max_threads_per_group)?;
        check_positive("max_concurrent_dispatches", self.max_concurrent_dispatches)?;
        if self.max_shared_memory_bytes == 0 {
            return Err(invalid(
                "max_shared_memory_bytes",
                "must be greater than zero",
            ));
        }
        Ok(())
    }

    /// Derive a per-dispatch budget from the engine's snapshot plus the device
    /// limits. Limits the device did not report are refused, never guessed.
    pub fn from_snapshot(
        snapshot: &ResourceBudgetSnapshot,
        limits: &DeviceLimits,
    ) -> Result<Self, ContractError> {
        let shared = limits
            .max_threadgroup_memory_bytes
            .value()
            .copied()
            .ok_or(ContractError::MissingInput {
                field: "max_threadgroup_memory_bytes",
            })?;
        let max_shared_memory_bytes =
            u32::try_from(shared).map_err(|_| ContractError::Overflow {
                field: "max_threadgroup_memory_bytes",
            })?;
        let max_threads_per_group = limits
            .max_threadgroup_threads
            .value()
            .copied()
            .ok_or(ContractError::MissingInput {
                field: "max_threadgroup_threads",
            })?;
        if snapshot.gpu_in_flight == 0 {
            return Err(invalid("gpu_in_flight", "snapshot admits no dispatches"));
        }
        Ok(Self {
            max_vram_bytes: snapshot.gpu_pool_total_bytes()?,
            max_staging_bytes: snapshot.tensor_arena_bytes,
            max_shared_memory_bytes,
            max_threads_per_group,
            max_concurrent_dispatches: snapshot.gpu_in_flight,
        })
    }

    /// Check this budget against the limits a device actually reports.
    /// A limit the device did not report does not participate; it is never
    /// replaced by a guess.
    pub fn within_device_limits(&self, limits: &DeviceLimits) -> Result<(), ContractError> {
        if let Some(threads) = limits.max_threadgroup_threads.value().copied() {
            if self.max_threads_per_group > threads {
                return Err(invalid(
                    "max_threads_per_group",
                    format!("budget {threads} below device limit"),
                ));
            }
        }
        if let Some(bytes) = limits.max_threadgroup_memory_bytes.value().copied() {
            if u64::from(self.max_shared_memory_bytes) > bytes {
                return Err(invalid(
                    "max_shared_memory_bytes",
                    format!("budget exceeds device shared memory {bytes}"),
                ));
            }
        }
        if let Some(in_flight) = limits.max_in_flight_dispatches.value().copied() {
            if self.max_concurrent_dispatches > in_flight {
                return Err(invalid(
                    "max_concurrent_dispatches",
                    format!("budget exceeds device in-flight limit {in_flight}"),
                ));
            }
        }
        if let Some(buffer) = limits.max_buffer_bytes.value().copied() {
            if self.max_staging_bytes > buffer {
                return Err(invalid(
                    "max_staging_bytes",
                    format!("budget exceeds device buffer limit {buffer}"),
                ));
            }
        }
        Ok(())
    }

    /// Check that the snapshot's byte accounts can fund this budget. Only the
    /// accounts the snapshot models are compared; concurrency is a device
    /// limit, not a cache capacity.
    pub fn fits_within(&self, snapshot: &ResourceBudgetSnapshot) -> Result<(), ContractError> {
        if self.max_vram_bytes > snapshot.gpu_pool_total_bytes()? {
            return Err(invalid(
                "max_vram_bytes",
                "budget exceeds the snapshot's GPU pool accounts",
            ));
        }
        if self.max_staging_bytes > snapshot.tensor_arena_bytes {
            return Err(invalid(
                "max_staging_bytes",
                "budget exceeds the snapshot's tensor arena account",
            ));
        }
        Ok(())
    }

    /// The tighter of two budgets, component by component. Applying a device
    /// ceiling must not mutate the caller's preset.
    pub const fn tightened(&self, other: &ResourceBudget) -> ResourceBudget {
        ResourceBudget {
            max_vram_bytes: min_u64(self.max_vram_bytes, other.max_vram_bytes),
            max_staging_bytes: min_u64(self.max_staging_bytes, other.max_staging_bytes),
            max_shared_memory_bytes: min_u32(
                self.max_shared_memory_bytes,
                other.max_shared_memory_bytes,
            ),
            max_threads_per_group: min_u32(
                self.max_threads_per_group,
                other.max_threads_per_group,
            ),
            max_concurrent_dispatches: min_u32(
                self.max_concurrent_dispatches,
                other.max_concurrent_dispatches,
            ),
        }
    }

    /// Whether a registered candidate's declared geometry fits this budget.
    /// Both the shared-memory and thread ceilings participate.
    pub fn admits_candidate(&self, candidate: &CandidateRegistration) -> bool {
        candidate.max_shared_memory_bytes <= self.max_shared_memory_bytes
            && candidate.max_threads_per_group <= self.max_threads_per_group
    }
}

const fn min_u64(a: u64, b: u64) -> u64 {
    if a < b { a } else { b }
}

const fn min_u32(a: u32, b: u32) -> u32 {
    if a < b { a } else { b }
}

impl ContractVersioned for ResourceBudget {
    fn contract_version(&self) -> &str {
        CONTRACT_VERSION
    }
}

// ---------------------------------------------------------------------------
// Candidate registry and parameter ranges
// ---------------------------------------------------------------------------

/// Legal range of one tunable candidate parameter.
///
/// Mirrors `aurora_portrait::autotune::ParamBound`; the serde `kind` strings
/// (`u32_range`, `discrete_u32`, `bool_flag`, `enum_choice`) are the bridge
/// vocabulary the portrait crate emits. `step == 0` means "any step" exactly
/// as on the portrait side.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ParamRange {
    /// Inclusive `min ..= max`, stepping from `min`.
    U32Range {
        /// Parameter name.
        name: String,
        /// Smallest accepted value.
        min: u32,
        /// Largest accepted value.
        max: u32,
        /// Step from `min`; `0` means any value in range.
        step: u32,
    },
    /// An explicit set of accepted values.
    DiscreteU32 {
        /// Parameter name.
        name: String,
        /// Accepted values.
        values: Vec<u32>,
    },
    /// A boolean flag encoded as `0` or `1`.
    BoolFlag {
        /// Parameter name.
        name: String,
    },
    /// An index into `choices`.
    EnumChoice {
        /// Parameter name.
        name: String,
        /// Accepted choice names, index = value.
        choices: Vec<String>,
    },
}

impl ParamRange {
    /// Parameter name.
    pub fn name(&self) -> &str {
        match self {
            Self::U32Range { name, .. }
            | Self::DiscreteU32 { name, .. }
            | Self::BoolFlag { name }
            | Self::EnumChoice { name, .. } => name,
        }
    }

    /// Stable serde `kind` identifier.
    pub const fn kind_id(&self) -> &'static str {
        match self {
            Self::U32Range { .. } => "u32_range",
            Self::DiscreteU32 { .. } => "discrete_u32",
            Self::BoolFlag { .. } => "bool_flag",
            Self::EnumChoice { .. } => "enum_choice",
        }
    }

    /// Whether `value` is legal for this range.
    pub fn accepts_u32(&self, value: u32) -> bool {
        match self {
            Self::U32Range {
                min, max, step, ..
            } => {
                value >= *min
                    && value <= *max
                    && (*step == 0 || (value - *min) % *step == 0)
            }
            Self::DiscreteU32 { values, .. } => values.contains(&value),
            Self::BoolFlag { .. } => value <= 1,
            Self::EnumChoice { choices, .. } => (value as usize) < choices.len(),
        }
    }

    /// Nearest value this range's hardware step allows, or `None` when the
    /// range declares no values.
    ///
    /// This is step alignment only: it clamps into `min ..= max` and rounds
    /// onto the declared `step`/discrete grid so a value cannot be dispatched
    /// in a shape the device cannot execute. It is **not** a tuning decision
    /// and does not replace Dot's AutoTune search — it has no notion of speed,
    /// quality, budget or candidate ranking, and the caller still owns the
    /// choice of which legal value to try. Use [`ParamRange::accepts_u32`] to
    /// test legality without changing the value.
    pub fn snap_u32(&self, value: u32) -> Option<u32> {
        match self {
            Self::U32Range {
                min, max, step, ..
            } => {
                if min > max {
                    return None;
                }
                let clamped = value.clamp(*min, *max);
                if *step == 0 {
                    return Some(clamped);
                }
                let offset = clamped - *min;
                let snapped = min + (offset / *step) * *step;
                Some(snapped.min(*max))
            }
            Self::DiscreteU32 { values, .. } => values
                .iter()
                .copied()
                .min_by_key(|candidate| candidate.abs_diff(value)),
            Self::BoolFlag { .. } => Some(value.min(1)),
            Self::EnumChoice { choices, .. } => {
                if choices.is_empty() {
                    None
                } else {
                    Some(value.min((choices.len() - 1) as u32))
                }
            }
        }
    }

    /// Self-consistency of the declared range.
    pub fn validate(&self) -> Result<(), ContractError> {
        if self.name().trim().is_empty() {
            return Err(invalid("parameter", "parameter name must not be empty"));
        }
        match self {
            Self::U32Range { min, max, step, .. } => {
                if min > max {
                    return Err(invalid(
                        "parameter",
                        format!("{} declares min {min} above max {max}", self.name()),
                    ));
                }
                if *step > 0 && *max - *min < *step {
                    return Err(invalid(
                        "parameter",
                        format!("{} declares a step above its span", self.name()),
                    ));
                }
            }
            Self::DiscreteU32 { values, .. } => {
                if values.is_empty() {
                    return Err(invalid(
                        "parameter",
                        format!("{} declares no accepted values", self.name()),
                    ));
                }
            }
            Self::EnumChoice { choices, .. } => {
                if choices.is_empty() {
                    return Err(invalid(
                        "parameter",
                        format!("{} declares no choices", self.name()),
                    ));
                }
                for (index, choice) in choices.iter().enumerate() {
                    if choice.trim().is_empty() {
                        return Err(invalid(
                            "parameter",
                            format!("{} choice {index} is empty", self.name()),
                        ));
                    }
                    if choices[..index].contains(choice) {
                        return Err(invalid(
                            "parameter",
                            format!("{} repeats choice {choice:?}", self.name()),
                        ));
                    }
                }
            }
            Self::BoolFlag { .. } => {}
        }
        Ok(())
    }
}

impl_current_version!(ParamRange);

/// One registered kernel candidate.
///
/// Mirrors `aurora_portrait::autotune::CandidateSpec`. Registration says the
/// candidate *can* run; it says nothing about which candidate Dot should pick.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateRegistration {
    /// Stable candidate id.
    pub id: String,
    /// Stable algorithm identity.
    pub algorithm_id: String,
    /// Backend that hosts the kernel.
    pub backend: BackendId,
    /// Kernel entry point name (an identifier, never a filesystem path).
    pub kernel_entry: String,
    /// Precision the kernel executes.
    pub precision: Precision,
    /// Declared legal parameter ranges.
    pub params: Vec<ParamRange>,
    /// Shared memory the kernel needs per workgroup.
    pub max_shared_memory_bytes: u32,
    /// Threads per workgroup the kernel requires at most.
    pub max_threads_per_group: u32,
    /// Strongest evidence collected for this candidate.
    pub evidence: EvidenceStatus,
}

impl CandidateRegistration {
    /// Validate identity, geometry and the declared parameter space.
    pub fn validate(&self) -> Result<(), ContractError> {
        if self.id.trim().is_empty() {
            return Err(invalid("candidate_id", "must not be empty"));
        }
        if self.algorithm_id.trim().is_empty() {
            return Err(invalid("algorithm_id", "must not be empty"));
        }
        if self.kernel_entry.trim().is_empty() {
            return Err(invalid("kernel_entry", "must not be empty"));
        }
        if self.kernel_entry.contains('/') || self.kernel_entry.contains('\\') {
            return Err(invalid(
                "kernel_entry",
                "must be an identifier, not a filesystem path",
            ));
        }
        if self.backend == BackendId::Unknown {
            return Err(invalid("backend", "a candidate must name its backend"));
        }
        if self.precision == Precision::Unknown {
            return Err(invalid(
                "precision",
                "a candidate must name the precision it executes",
            ));
        }
        check_positive("max_threads_per_group", self.max_threads_per_group)?;
        for (index, param) in self.params.iter().enumerate() {
            param.validate()?;
            if self.params[..index]
                .iter()
                .any(|earlier| earlier.name() == param.name())
            {
                return Err(invalid(
                    "parameter",
                    format!("{} is declared twice", param.name()),
                ));
            }
        }
        Ok(())
    }

    /// Look up one declared parameter.
    pub fn param(&self, name: &str) -> Option<&ParamRange> {
        self.params.iter().find(|param| param.name() == name)
    }

    /// Reject a tuning that leaves the declared ranges or the geometry the
    /// candidate requires. Parameters this contract does not know are ignored:
    /// the candidate's own entry point decides what they mean.
    pub fn accepts_tuning(&self, tuning: &TuningParameters) -> Result<(), ContractError> {
        tuning.validate()?;
        for param in &self.params {
            if let Some(value) = tuning.named_u32(param.name()) {
                if !param.accepts_u32(value) {
                    return Err(invalid(
                        "tuning",
                        format!(
                            "candidate {} rejects {}={value} (kind {})",
                            self.id,
                            param.name(),
                            param.kind_id()
                        ),
                    ));
                }
            }
        }
        if tuning.threads_per_workgroup()? > self.max_threads_per_group {
            return Err(invalid(
                "tuning",
                format!(
                    "candidate {} allows {} threads per workgroup",
                    self.id, self.max_threads_per_group
                ),
            ));
        }
        Ok(())
    }

    /// Whether this candidate fits inside a dispatch budget.
    pub fn fits_budget(&self, budget: &ResourceBudget) -> bool {
        self.max_shared_memory_bytes <= budget.max_shared_memory_bytes
            && self.max_threads_per_group <= budget.max_threads_per_group
    }

    /// Whether the candidate carries at least the requested evidence level.
    /// `Unsupported` never passes, whatever the threshold.
    pub fn meets_evidence(&self, minimum: EvidenceStatus) -> bool {
        self.evidence != EvidenceStatus::Unsupported && self.evidence >= minimum
    }
}

impl_current_version!(CandidateRegistration);

/// One concrete tunable configuration for a strict run.
///
/// Mirrors the tuning fields of `aurora_engine::hardware_diag::AutoTuneCandidateInvocation`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TuningParameters {
    /// Workgroup X dimension.
    pub workgroup_x: u32,
    /// Workgroup Y dimension.
    pub workgroup_y: u32,
    /// Elements loaded per thread (vector width of the launch).
    pub block_size: u32,
    /// Rows processed per tile.
    pub tile_rows: u32,
    /// CPU threads or backend thread count.
    pub thread_count: u32,
}

impl TuningParameters {
    /// Largest accepted workgroup dimension on this bridge.
    pub const MAX_WORKGROUP_DIM: u32 = 4096;
    /// Largest accepted CPU/backend thread count on this bridge.
    pub const MAX_THREAD_COUNT: u32 = 256;
    /// Largest accepted tile height on this bridge.
    pub const MAX_TILE_ROWS: u32 = 65_536;

    /// Reject zero or out-of-range geometry before any work is submitted.
    pub fn validate(&self) -> Result<(), ContractError> {
        for (field, value) in [
            ("workgroup_x", self.workgroup_x),
            ("workgroup_y", self.workgroup_y),
            ("block_size", self.block_size),
            ("tile_rows", self.tile_rows),
            ("thread_count", self.thread_count),
        ] {
            check_positive(field, value)?;
        }
        if self.workgroup_x > Self::MAX_WORKGROUP_DIM || self.workgroup_y > Self::MAX_WORKGROUP_DIM
        {
            return Err(invalid(
                "workgroup",
                format!(
                    "dimensions must not exceed {}",
                    Self::MAX_WORKGROUP_DIM
                ),
            ));
        }
        if self.thread_count > Self::MAX_THREAD_COUNT {
            return Err(invalid(
                "thread_count",
                format!("must not exceed {}", Self::MAX_THREAD_COUNT),
            ));
        }
        if self.tile_rows > Self::MAX_TILE_ROWS {
            return Err(invalid(
                "tile_rows",
                format!("must not exceed {}", Self::MAX_TILE_ROWS),
            ));
        }
        Ok(())
    }

    /// Threads launched per workgroup (`workgroup_x * workgroup_y`).
    pub fn threads_per_workgroup(&self) -> Result<u32, ContractError> {
        self.workgroup_x
            .checked_mul(self.workgroup_y)
            .ok_or(ContractError::Overflow {
                field: "threads_per_workgroup",
            })
    }

    /// Value of `name` if this tuning carries one. Uses the same names as the
    /// portrait candidate bounds; `workgroup` is the thread product.
    pub fn named_u32(&self, name: &str) -> Option<u32> {
        match name {
            "workgroup_x" | "block_x" => Some(self.workgroup_x),
            "workgroup_y" | "block_y" => Some(self.workgroup_y),
            "block_size" | "vector_load" => Some(self.block_size),
            "tile_rows" => Some(self.tile_rows),
            "thread_count" => Some(self.thread_count),
            "workgroup" | "threads_per_workgroup" => {
                Some(self.workgroup_x.saturating_mul(self.workgroup_y))
            }
            _ => None,
        }
    }
}

impl_current_version!(TuningParameters);

/// Ordered set of candidates registered by the backends.
///
/// This is a lookup table, not a ranking: insertion order is preserved, no
/// candidate is scored and no candidate is chosen. Selection is Dot's job.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateRegistry {
    /// Registered candidates, in registration order.
    pub candidates: Vec<CandidateRegistration>,
}

impl CandidateRegistry {
    /// An empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Validate and reject duplicate ids.
    pub fn from_candidates(
        candidates: Vec<CandidateRegistration>,
    ) -> Result<Self, ContractError> {
        let registry = Self { candidates };
        registry.validate()?;
        Ok(registry)
    }

    /// Add one candidate. Duplicate ids are refused rather than replaced.
    pub fn register(&mut self, candidate: CandidateRegistration) -> Result<(), ContractError> {
        candidate.validate()?;
        if self.get(&candidate.id).is_some() {
            return Err(invalid(
                "candidate_id",
                format!("{} is already registered", candidate.id),
            ));
        }
        self.candidates.push(candidate);
        Ok(())
    }

    /// Validate every entry and the uniqueness of ids.
    pub fn validate(&self) -> Result<(), ContractError> {
        for (index, candidate) in self.candidates.iter().enumerate() {
            candidate.validate()?;
            if self.candidates[..index]
                .iter()
                .any(|earlier| earlier.id == candidate.id)
            {
                return Err(invalid(
                    "candidate_id",
                    format!("{} is registered twice", candidate.id),
                ));
            }
        }
        Ok(())
    }

    /// Look up one candidate by id.
    pub fn get(&self, id: &str) -> Option<&CandidateRegistration> {
        self.candidates.iter().find(|candidate| candidate.id == id)
    }

    /// Number of registered candidates.
    pub fn len(&self) -> usize {
        self.candidates.len()
    }

    /// Whether the registry is empty.
    pub fn is_empty(&self) -> bool {
        self.candidates.is_empty()
    }

    /// Candidates registered for one algorithm, in registration order.
    pub fn for_algorithm(&self, algorithm_id: &str) -> Vec<&CandidateRegistration> {
        self.candidates
            .iter()
            .filter(|candidate| candidate.algorithm_id == algorithm_id)
            .collect()
    }

    /// Candidates hosted by one backend, in registration order.
    pub fn for_backend(&self, backend: BackendId) -> Vec<&CandidateRegistration> {
        self.candidates
            .iter()
            .filter(|candidate| candidate.backend == backend)
            .collect()
    }

    /// Candidates at or above an evidence level. `Unsupported` is excluded.
    pub fn executable(&self, minimum: EvidenceStatus) -> Vec<&CandidateRegistration> {
        self.candidates
            .iter()
            .filter(|candidate| candidate.meets_evidence(minimum))
            .collect()
    }
}

impl ContractVersioned for CandidateRegistry {
    fn contract_version(&self) -> &str {
        CONTRACT_VERSION
    }
}

// ---------------------------------------------------------------------------
// Strict execution entry
// ---------------------------------------------------------------------------

/// One request to execute exactly one registered candidate, without fallback.
///
/// This is the contract the strict entry point consumes: it names the candidate
/// and tuning and nothing else. There is no candidate list and no policy
/// choice inside it, because the strict entry must never substitute another
/// backend, precision or geometry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrictExecutionRequest {
    /// Contract wire version.
    pub contract_version: String,
    /// Policy version the request was formed under.
    pub policy_version: String,
    /// Registered candidate to execute.
    pub candidate_id: String,
    /// Algorithm the candidate implements.
    pub algorithm_id: String,
    /// Backend the caller expects the candidate to run on.
    pub backend: BackendId,
    /// Zero-based device index.
    pub device_index: u32,
    /// Requested precision.
    pub precision: Precision,
    /// Concrete tuning.
    pub tuning: TuningParameters,
    /// Input geometry.
    pub input: InputSize,
    /// Wall-clock ceiling, when the caller sets one.
    pub timeout_ms: MeasuredValue<u64>,
}

impl StrictExecutionRequest {
    /// Validate version, identity, geometry and timeout.
    pub fn validate(&self) -> Result<(), ContractError> {
        self.validate_version()?;
        if self.policy_version.trim().is_empty() {
            return Err(invalid("policy_version", "must not be empty"));
        }
        if self.candidate_id.trim().is_empty() {
            return Err(invalid("candidate_id", "must not be empty"));
        }
        if self.algorithm_id.trim().is_empty() {
            return Err(invalid("algorithm_id", "must not be empty"));
        }
        if self.backend == BackendId::Unknown {
            return Err(invalid("backend", "a strict request must name its backend"));
        }
        self.tuning.validate()?;
        self.input.total_bytes()?;
        if let Some(timeout) = self.timeout_ms.value().copied() {
            if timeout == 0 {
                return Err(invalid("timeout_ms", "must be greater than zero"));
            }
        }
        Ok(())
    }

    /// Validate this request against the candidate it names. A request that
    /// disagrees with the registration is refused, never silently corrected.
    pub fn validate_against(
        &self,
        candidate: &CandidateRegistration,
    ) -> Result<(), ContractError> {
        self.validate()?;
        candidate.validate()?;
        if candidate.algorithm_id != self.algorithm_id {
            return Err(invalid(
                "algorithm_id",
                format!(
                    "candidate {} implements {}, not {}",
                    candidate.id, candidate.algorithm_id, self.algorithm_id
                ),
            ));
        }
        if candidate.backend != self.backend {
            return Err(invalid(
                "backend",
                format!(
                    "candidate {} is registered for {}, request names {}",
                    candidate.id, candidate.backend, self.backend
                ),
            ));
        }
        if candidate.evidence == EvidenceStatus::Unsupported {
            return Err(invalid(
                "candidate_id",
                format!("candidate {} is not executable on this device", candidate.id),
            ));
        }
        if self.precision != Precision::Mixed
            && candidate.precision != Precision::Mixed
            && self.precision != candidate.precision
        {
            return Err(invalid(
                "precision",
                format!(
                    "candidate {} executes {}, request asks {}",
                    candidate.id, candidate.precision, self.precision
                ),
            ));
        }
        candidate.accepts_tuning(&self.tuning)
    }
}

impl ContractVersioned for StrictExecutionRequest {
    fn contract_version(&self) -> &str {
        &self.contract_version
    }
}

// ---------------------------------------------------------------------------
// Strict candidate lifecycle (E02/E03)
// ---------------------------------------------------------------------------
//
// The contract crate owns the vocabulary and the legality checks; the host owns
// the actual device handles, allocations and work. No type here can execute,
// allocate or claim that a run happened. A candidate is only executable when a
// real entry point, a version hash and a correctness gate are all present and
// mutually consistent.

/// What kind of adapter actually services a backend request.
///
/// A software Vulkan/DX12/Metal/Metal-like adapter is still a CPU implementation.
/// It must never be reported as hardware acceleration, even when the wire
/// receipt's backend family says `cuda`/`vulkan`/`dx12`/`metal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdapterAcceleration {
    /// Physical accelerator (discrete or integrated GPU, NPU).
    Hardware,
    /// CPU-backed compatibility adapter (WARP, SwiftShader, llvmpipe, ...).
    Software,
    /// The native CPU reference path.
    Cpu,
    /// The host did not supply adapter evidence.
    Unknown,
}

impl AdapterAcceleration {
    /// Whether this claim may be presented as hardware acceleration.
    pub const fn is_hardware(self) -> bool {
        matches!(self, Self::Hardware)
    }

    /// Whether this claim is a CPU execution path, including a software adapter
    /// that merely speaks a GPU API.
    pub const fn is_software_path(self) -> bool {
        matches!(self, Self::Software | Self::Cpu)
    }
}

/// Correctness gate a candidate must pass before it may be executed strictly.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CorrectnessGate {
    /// Minimum evidence level collected for this exact candidate/backend.
    pub minimum_evidence: EvidenceStatus,
    /// Whether a named reference implementation/fixture is mandatory.
    pub require_reference: bool,
    /// Maximum absolute error allowed against the reference, when measured.
    pub max_abs_error: MeasuredValue<f32>,
    /// Minimum PSNR allowed against the reference, when measured.
    pub min_psnr_db: MeasuredValue<f32>,
}

impl CorrectnessGate {
    /// Check the gate's own consistency. A gate that demands parity evidence
    /// without a reference identity can never be satisfied.
    pub fn validate(&self) -> Result<(), ContractError> {
        check_finite_non_negative("max_abs_error", &self.max_abs_error)?;
        check_finite_non_negative("min_psnr_db", &self.min_psnr_db)?;
        if self.require_reference
            && self.minimum_evidence >= EvidenceStatus::ParityOk
            && self.max_abs_error.is_unknown()
            && self.min_psnr_db.is_unknown()
        {
            return Err(invalid(
                "max_abs_error",
                "a parity gate must name at least one measured error bound",
            ));
        }
        Ok(())
    }

    /// Whether a receipt's correctness evidence clears this gate.
    pub fn admits(&self, evidence: &CorrectnessEvidence) -> bool {
        if evidence.status < self.minimum_evidence || evidence.status == EvidenceStatus::Unsupported {
            return false;
        }
        if self.require_reference && evidence.reference.is_unknown() {
            return false;
        }
        if let (Some(limit), Some(actual)) = (
            self.max_abs_error.value().copied(),
            evidence.max_abs_error.value().copied(),
        ) {
            if actual > limit {
                return false;
            }
        }
        if let (Some(limit), Some(actual)) = (
            self.min_psnr_db.value().copied(),
            evidence.psnr_db.value().copied(),
        ) {
            if actual < limit {
                return false;
            }
        }
        true
    }
}

impl_current_version!(CorrectnessGate);

/// A registered candidate plus the executable identity needed to run it strictly.
///
/// This extends [`CandidateRegistration`] without changing that public type, so
/// existing Dot wire records keep decoding unchanged. Every field is a fact
/// supplied by the host; none is inferred from a backend name or ordinal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StrictCandidateDescriptor {
    /// The ordinary registry row (identity, backend, precision, params).
    pub registration: CandidateRegistration,
    /// Hash of the exact implementation (kernel/module/model artifact).
    /// 64 lowercase hex digits; not a device identity or a path.
    pub implementation_hash: String,
    /// Fully qualified real execution entry symbol, not a file path.
    pub execution_entry: String,
    /// Correctness gate required before this candidate is eligible.
    pub correctness_gate: CorrectnessGate,
    /// Resource ceiling for one launch of this candidate.
    pub resource_constraints: ResourceBudget,
    /// What actually services this candidate on a conforming host.
    pub acceleration: AdapterAcceleration,
}

impl StrictCandidateDescriptor {
    /// Validate the descriptor and every nested contract value.
    pub fn validate(&self) -> Result<(), ContractError> {
        self.registration.validate()?;
        self.correctness_gate.validate()?;
        self.resource_constraints.validate()?;
        if self.implementation_hash.len() != 64
            || !self
                .implementation_hash
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
        {
            return Err(invalid(
                "implementation_hash",
                "must be exactly 64 lowercase hexadecimal digits",
            ));
        }
        if self.execution_entry.trim().is_empty()
            || self.execution_entry.contains('/')
            || self.execution_entry.contains('\\')
        {
            return Err(invalid(
                "execution_entry",
                "must name a real symbol, not a filesystem path",
            ));
        }
        Ok(())
    }

    /// Whether a strict request names exactly this candidate and its backend.
    pub fn matches_request(&self, request: &StrictExecutionRequest) -> Result<(), ContractError> {
        self.validate()?;
        if self.registration.id != request.candidate_id {
            return Err(invalid("candidate_id", "request names another candidate"));
        }
        if self.registration.backend != request.backend {
            return Err(invalid("backend", "request names another backend"));
        }
        if self.registration.algorithm_id != request.algorithm_id {
            return Err(invalid("algorithm_id", "request names another algorithm"));
        }
        if self.registration.precision != request.precision
            && request.precision != Precision::Mixed
            && self.registration.precision != Precision::Mixed
        {
            return Err(invalid("precision", "request names another precision"));
        }
        if !self.registration.meets_evidence(self.correctness_gate.minimum_evidence) {
            return Err(invalid("evidence", "candidate has not met its correctness gate"));
        }
        self.registration.accepts_tuning(&request.tuning)
    }

    /// Refuse a descriptor that claims hardware acceleration while its own
    /// declaration says the path is software or CPU.
    pub fn require_hardware(&self) -> Result<(), ContractError> {
        self.validate()?;
        if self.registration.backend.is_cpu() || self.acceleration.is_software_path() {
            return Err(invalid(
                "acceleration",
                "software adapter or CPU path cannot be presented as hardware acceleration",
            ));
        }
        if self.acceleration != AdapterAcceleration::Hardware {
            return Err(invalid(
                "acceleration",
                "hardware acceleration was not observed for this candidate",
            ));
        }
        Ok(())
    }
}

/// Registered strict candidates with unique ids and executable identities.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StrictCandidateRegistry {
    /// Candidates in registration order.
    pub candidates: Vec<StrictCandidateDescriptor>,
}

impl StrictCandidateRegistry {
    /// An empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Validate the registry: every candidate must be well formed, no id or
    /// implementation identity may be reused.
    pub fn validate(&self) -> Result<(), ContractError> {
        for (index, candidate) in self.candidates.iter().enumerate() {
            candidate.validate()?;
            if self.candidates[..index]
                .iter()
                .any(|earlier| earlier.registration.id == candidate.registration.id)
            {
                return Err(invalid(
                    "candidate_id",
                    format!("{} is registered twice", candidate.registration.id),
                ));
            }
            if self.candidates[..index].iter().any(|earlier| {
                earlier.implementation_hash == candidate.implementation_hash
                    && earlier.registration.backend == candidate.registration.backend
            }) {
                return Err(invalid(
                    "implementation_hash",
                    "the same implementation hash is registered twice on one backend",
                ));
            }
        }
        Ok(())
    }

    /// Look up one descriptor by its unique candidate id.
    pub fn get(&self, id: &str) -> Option<&StrictCandidateDescriptor> {
        self.candidates
            .iter()
            .find(|candidate| candidate.registration.id == id)
    }

    /// Number of registered candidates.
    pub fn len(&self) -> usize {
        self.candidates.len()
    }

    /// Whether the registry is empty.
    pub fn is_empty(&self) -> bool {
        self.candidates.is_empty()
    }

    /// Candidates for one algorithm, in registration order.
    pub fn for_algorithm(&self, algorithm_id: &str) -> Vec<&StrictCandidateDescriptor> {
        self.candidates
            .iter()
            .filter(|candidate| candidate.registration.algorithm_id == algorithm_id)
            .collect()
    }
}

impl_current_version!(StrictCandidateRegistry);

/// A strict lifecycle phase. Transitions only move forward; refusal cancels a
/// job, and cancellation/refusal are terminal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LifecyclePhase {
    Enumerated,
    ParametersValidated,
    ResourcesEstimated,
    ResourcesAcquired,
    Executing,
    AwaitingOutput,
    OutputValidated,
    ReceiptCollected,
    ResourcesReleased,
    Cancelled,
    Refused,
}

impl LifecyclePhase {
    /// Whether this phase is terminal.
    pub const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::ResourcesReleased | Self::Cancelled | Self::Refused
        )
    }

    /// Whether `next` is a legal successor of this phase.
    pub fn permits(self, next: Self) -> bool {
        use LifecyclePhase as P;
        match self {
            P::Enumerated => matches!(next, P::ParametersValidated | P::Cancelled | P::Refused),
            P::ParametersValidated => {
                matches!(next, P::ResourcesEstimated | P::Cancelled | P::Refused)
            }
            P::ResourcesEstimated => {
                matches!(next, P::ResourcesAcquired | P::Cancelled | P::Refused)
            }
            P::ResourcesAcquired => matches!(next, P::Executing | P::Cancelled | P::Refused),
            P::Executing => matches!(next, P::AwaitingOutput | P::Cancelled | P::Refused),
            P::AwaitingOutput => {
                matches!(next, P::OutputValidated | P::Cancelled | P::Refused)
            }
            P::OutputValidated => matches!(next, P::ReceiptCollected | P::Cancelled | P::Refused),
            P::ReceiptCollected => matches!(next, P::ResourcesReleased | P::Cancelled),
            P::ResourcesReleased | P::Cancelled | P::Refused => false,
        }
    }
}

/// Why the strict lifecycle refused work or a transition was rejected.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LifecycleError {
    /// The named candidate is not registered or its descriptor is invalid.
    UnknownCandidate(String),
    /// The request does not name exactly the registered candidate.
    RequestMismatch(String),
    /// A parameter is outside the candidate's declared legal range.
    InvalidParameters(String),
    /// The declared demand exceeds the budget or device limits.
    ResourceEstimate(String),
    /// Resource acquisition failed; nothing was submitted.
    ResourceAcquisition(String),
    /// Strict execution cannot continue with the supplied adapter evidence.
    InadmissibleAdapter(String),
    /// A software adapter or CPU path was presented as hardware acceleration.
    SoftwareAdapterAsHardware(String),
    /// The lifecycle phase does not permit this call.
    InvalidPhase { from: LifecyclePhase, to: LifecyclePhase },
    /// Execution failed on the actual device.
    Execution(String),
    /// The output did not pass the candidate's correctness gate.
    OutputRejected(String),
    /// The receipt disagrees with the request or with observed execution.
    ReceiptMismatch(String),
    /// Cancellation was requested or the operation is no longer current.
    Cancelled,
}

impl fmt::Display for LifecycleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownCandidate(value) => write!(f, "unknown candidate: {value}"),
            Self::RequestMismatch(value) => write!(f, "request mismatch: {value}"),
            Self::InvalidParameters(value) => write!(f, "invalid parameters: {value}"),
            Self::ResourceEstimate(value) => write!(f, "resource estimate refused: {value}"),
            Self::ResourceAcquisition(value) => write!(f, "resource acquisition failed: {value}"),
            Self::InadmissibleAdapter(value) => write!(f, "inadmissible adapter: {value}"),
            Self::SoftwareAdapterAsHardware(value) => {
                write!(f, "software adapter presented as hardware: {value}")
            }
            Self::InvalidPhase { from, to } => write!(f, "illegal lifecycle transition {from:?} -> {to:?}"),
            Self::Execution(value) => write!(f, "execution failed: {value}"),
            Self::OutputRejected(value) => write!(f, "output rejected: {value}"),
            Self::ReceiptMismatch(value) => write!(f, "receipt mismatch: {value}"),
            Self::Cancelled => f.write_str("cancelled"),
        }
    }
}

impl std::error::Error for LifecycleError {}

/// Checked resource estimate for one strict launch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceEstimate {
    /// Host RAM bytes the launch will charge.
    pub host_bytes: u64,
    /// Device-local bytes the launch will charge.
    pub device_bytes: u64,
    /// CPU workers the launch will occupy.
    pub cpu_workers: u32,
    /// GPU dispatches the launch will occupy.
    pub gpu_in_flight: u32,
    /// Upper bound on output-ready microseconds, when the caller supplied one.
    pub ready_deadline_ms: MeasuredValue<u64>,
}

impl ResourceEstimate {
    /// Validate that every component is bounded and the demand is non-empty.
    pub fn validate(&self) -> Result<(), ContractError> {
        if self.host_bytes == 0 && self.device_bytes == 0 {
            return Err(invalid("resource_estimate", "a launch must charge at least one memory pool"));
        }
        if self.cpu_workers == 0 && self.gpu_in_flight == 0 {
            return Err(invalid("resource_estimate", "a launch must use at least one worker slot"));
        }
        if let Some(deadline) = self.ready_deadline_ms.value().copied() {
            if deadline == 0 {
                return Err(invalid("ready_deadline_ms", "must be greater than zero"));
            }
        }
        Ok(())
    }

    /// Whether the estimate fits inside a candidate's resource ceiling and the
    /// live snapshot's pool accounts.
    pub fn fits(&self, budget: &ResourceBudget, snapshot: &ResourceBudgetSnapshot) -> bool {
        self.device_bytes <= budget.max_vram_bytes.min(snapshot.gpu_pool_total_bytes().unwrap_or(0))
            && self.host_bytes <= budget.max_staging_bytes.min(snapshot.tensor_arena_bytes)
            && self.cpu_workers <= snapshot.cpu_workers
            && self.gpu_in_flight <= budget.max_concurrent_dispatches.min(snapshot.gpu_in_flight)
    }
}

/// An acquired, non-transferable resource charge. The host must keep the
/// reservation live until [`LifecyclePhase::ResourcesReleased`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceGrant {
    /// Opaque, host-minted local token; never a device serial or path.
    pub token: String,
    /// The exact estimate this grant funds.
    pub estimate: ResourceEstimate,
    /// Candidate id the grant is bound to.
    pub candidate_id: String,
}

impl ResourceGrant {
    /// Validate the grant's shape.
    pub fn validate(&self) -> Result<(), ContractError> {
        if self.token.trim().is_empty() {
            return Err(invalid("token", "must not be empty"));
        }
        if self.candidate_id.trim().is_empty() {
            return Err(invalid("candidate_id", "must not be empty"));
        }
        self.estimate.validate()
    }
}

/// Host-observed output evidence for one strict run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StrictOutputEvidence {
    /// Correctness evidence gathered from the actual output.
    pub correctness: CorrectnessEvidence,
    /// Adapter that actually serviced the run.
    pub acceleration: AdapterAcceleration,
    /// Terminal status reported by the device/host.
    pub status: ExecutionStatus,
}

impl StrictOutputEvidence {
    /// Validate the evidence shape.
    pub fn validate(&self) -> Result<(), ContractError> {
        check_finite_non_negative("correctness.psnr_db", &self.correctness.psnr_db)?;
        check_finite_non_negative("correctness.max_abs_error", &self.correctness.max_abs_error)?;
        Ok(())
    }
}

/// A full strict lifecycle record: the phases the job actually passed through.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrictLifecycle {
    /// Candidate that was selected; nothing else may be substituted.
    pub candidate_id: String,
    /// Current phase.
    pub phase: LifecyclePhase,
    /// Phases already completed, in order.
    pub history: Vec<LifecyclePhase>,
}

impl StrictLifecycle {
    /// Begin a lifecycle at `Enumerated`.
    pub fn begin(candidate_id: impl Into<String>) -> Self {
        Self {
            candidate_id: candidate_id.into(),
            phase: LifecyclePhase::Enumerated,
            history: vec![LifecyclePhase::Enumerated],
        }
    }

    /// Advance to `next`, refusing an out-of-order or repeated transition.
    pub fn advance(&mut self, next: LifecyclePhase) -> Result<(), LifecycleError> {
        if !self.phase.permits(next) {
            return Err(LifecycleError::InvalidPhase {
                from: self.phase,
                to: next,
            });
        }
        self.phase = next;
        self.history.push(next);
        Ok(())
    }

    /// Refuse the job, terminal from any non-terminal phase.
    pub fn refuse(&mut self) -> Result<(), LifecycleError> {
        if self.phase.is_terminal() {
            return Err(LifecycleError::InvalidPhase {
                from: self.phase,
                to: LifecyclePhase::Refused,
            });
        }
        self.advance(LifecyclePhase::Refused)
    }

    /// Cancel the job; a receipt already collected cannot be cancelled away.
    pub fn cancel(&mut self) -> Result<(), LifecycleError> {
        if self.phase == LifecyclePhase::ReceiptCollected {
            return Err(LifecycleError::InvalidPhase {
                from: self.phase,
                to: LifecyclePhase::Cancelled,
            });
        }
        if self.phase.is_terminal() {
            return Err(LifecycleError::InvalidPhase {
                from: self.phase,
                to: LifecyclePhase::Cancelled,
            });
        }
        self.advance(LifecyclePhase::Cancelled)
    }
}

/// Validate a strict receipt against the descriptor and observed output.
///
/// A strict run that fell back, used a software adapter while claiming hardware,
/// or produced output the gate rejects is a refusal, never a success.
pub fn validate_strict_lifecycle_receipt(
    receipt: &DispatchReceipt,
    request: &StrictExecutionRequest,
    descriptor: &StrictCandidateDescriptor,
    output: &StrictOutputEvidence,
) -> Result<(), LifecycleError> {
    descriptor
        .matches_request(request)
        .map_err(|error| LifecycleError::RequestMismatch(error.to_string()))?;
    receipt
        .validate_against_request(request)
        .map_err(|error| LifecycleError::ReceiptMismatch(error.to_string()))?;
    output
        .validate()
        .map_err(|error| LifecycleError::ReceiptMismatch(error.to_string()))?;
    if receipt.actual_backend != receipt.requested_backend
        || receipt.fallback_reason.is_some()
        || receipt.device.backend != receipt.requested_backend
    {
        return Err(LifecycleError::ReceiptMismatch(
            "a strict run cannot change backend or fall back".to_owned(),
        ));
    }
    if output.status != ExecutionStatus::Completed || !receipt.status.is_success() {
        return Err(LifecycleError::Execution(
            "strict lifecycle requires completed execution".to_owned(),
        ));
    }
    if !descriptor.correctness_gate.admits(&output.correctness)
        || !descriptor.correctness_gate.admits(&receipt.correctness)
    {
        return Err(LifecycleError::OutputRejected(
            "correctness gate did not pass".to_owned(),
        ));
    }
    // A C++ software adapter can still report a GPU-family backend on the wire.
    // The host's independent acceleration observation is authoritative here;
    // the backend family in the receipt is not.
    if output.acceleration == AdapterAcceleration::Unknown {
        return Err(LifecycleError::InadmissibleAdapter(
            "no adapter acceleration observation was supplied".to_owned(),
        ));
    }
    if descriptor.acceleration == AdapterAcceleration::Hardware
        && !output.acceleration.is_hardware()
    {
        return Err(LifecycleError::SoftwareAdapterAsHardware(
            descriptor.registration.id.clone(),
        ));
    }
    if descriptor.acceleration == AdapterAcceleration::Cpu
        && !matches!(output.acceleration, AdapterAcceleration::Cpu | AdapterAcceleration::Software)
    {
        return Err(LifecycleError::InadmissibleAdapter(
            "candidate is a CPU path but the adapter claimed a physical accelerator".to_owned(),
        ));
    }
    Ok(())
}

/// Strict candidate execution lifecycle interface.
///
/// This is the contract half of E03: every stage is named and typed, but the
/// implementation owns the device handles, allocations and real dispatch. A
/// conforming host must implement every stage without substitution: the
/// candidate enumerated for a job is the candidate executed, and an adapter
/// observed as software or CPU can never satisfy a hardware candidate.
///
/// `aurora_portrait::platform_runtime::StrictCandidateRuntime` mirrors this
/// interface stage for stage. It is deliberately **not** a Rust `impl` of this
/// trait: `aurora-portrait` does not depend on this crate, so the two sides
/// stay in step through the same stable string vocabulary rather than through
/// the type system. The contract therefore cannot prove the two `permits`
/// tables agree; each side must keep its own compile-time vocabulary test.
pub trait StrictCandidateLifecycle {
    /// Host-observed output evidence type (correctness + acceleration).
    type OutputEvidence;

    /// 1. `enumerate_candidates`: list candidates at or above `minimum`.
    fn enumerate_candidates(
        &self,
        registry: &StrictCandidateRegistry,
        minimum: EvidenceStatus,
    ) -> Result<Vec<CandidateRegistration>, LifecycleError>;

    /// 2. `validate_parameters`: check a request against a candidate's ranges.
    fn validate_parameters(
        &self,
        descriptor: &StrictCandidateDescriptor,
        request: &StrictExecutionRequest,
    ) -> Result<(), LifecycleError>;

    /// 3. `estimate_resources`: compute the launch demand without allocating.
    fn estimate_resources(
        &self,
        descriptor: &StrictCandidateDescriptor,
        workload: &WorkloadDescriptor,
        budget: &ResourceBudgetSnapshot,
    ) -> Result<ResourceEstimate, LifecycleError>;

    /// 4. `acquire_resources`: reserve the checked demand.
    fn acquire_resources(
        &mut self,
        descriptor: &StrictCandidateDescriptor,
        estimate: ResourceEstimate,
    ) -> Result<ResourceGrant, LifecycleError>;

    /// 5. `execute_strict`: submit exactly the selected candidate.
    fn execute_strict(
        &mut self,
        descriptor: &StrictCandidateDescriptor,
        request: &StrictExecutionRequest,
        grant: &ResourceGrant,
    ) -> Result<(), LifecycleError>;

    /// 6. `await_output`: observe the presentable output boundary.
    fn await_output(
        &mut self,
        lifecycle: &StrictLifecycle,
    ) -> Result<Self::OutputEvidence, LifecycleError>;

    /// 7. `validate_output`: apply the correctness gate to the observation.
    fn validate_output(
        &self,
        descriptor: &StrictCandidateDescriptor,
        lifecycle: &StrictLifecycle,
        output: &Self::OutputEvidence,
    ) -> Result<(), LifecycleError>;

    /// 8. `collect_receipt`: publish the strict receipt.
    fn collect_receipt(
        &mut self,
        lifecycle: &mut StrictLifecycle,
        receipt: DispatchReceipt,
    ) -> Result<DispatchReceipt, LifecycleError>;

    /// 9. `cancel`: abort a non-terminal job.
    fn cancel(&mut self, lifecycle: &mut StrictLifecycle) -> Result<(), LifecycleError>;

    /// 10. `release_resources`: free a live grant.
    fn release_resources(
        &mut self,
        lifecycle: &mut StrictLifecycle,
        grant: ResourceGrant,
    ) -> Result<(), LifecycleError>;
}

/// Pure helper for stage 1: candidates at or above `minimum`, in registry order.
/// `Unsupported` is excluded by [`CandidateRegistration::meets_evidence`].
pub fn enumerate_candidates(
    registry: &StrictCandidateRegistry,
    minimum: EvidenceStatus,
) -> Result<Vec<CandidateRegistration>, LifecycleError> {
    registry
        .validate()
        .map_err(|error| LifecycleError::InvalidParameters(format!("invalid registry: {error}")))?;
    Ok(registry
        .candidates
        .iter()
        .filter(|candidate| candidate.registration.meets_evidence(minimum))
        .map(|candidate| candidate.registration.clone())
        .collect())
}

/// Pure helper for stage 2. Delegates to the descriptor's strict request check.
pub fn validate_parameters(
    descriptor: &StrictCandidateDescriptor,
    request: &StrictExecutionRequest,
) -> Result<(), LifecycleError> {
    descriptor
        .matches_request(request)
        .map_err(|error| LifecycleError::InvalidParameters(error.to_string()))
}

/// Pure helper for stage 3: derive a bounded estimate from the workload's
/// declared demand and refuse it when it does not fit.
///
/// Unknown components are charged as zero, so the derived estimate is a lower
/// bound rather than a guess. That lower bound is still checked against both
/// the candidate's declared resource ceiling and the live budget snapshot via
/// [`ResourceEstimate::fits`]; a helper that only produced a number would let a
/// conforming implementation skip the budget check entirely. Callers that need
/// extra headroom must pass a budget snapshot with headroom — this helper never
/// invents it.
pub fn estimate_resources(
    descriptor: &StrictCandidateDescriptor,
    workload: &WorkloadDescriptor,
    budget: &ResourceBudgetSnapshot,
) -> Result<ResourceEstimate, LifecycleError> {
    descriptor
        .validate()
        .map_err(|error| LifecycleError::ResourceEstimate(error.to_string()))?;
    workload
        .validate()
        .map_err(|error| LifecycleError::ResourceEstimate(error.to_string()))?;
    let estimate = ResourceEstimate {
        host_bytes: workload
            .estimated
            .ram_bytes
            .value()
            .copied()
            .unwrap_or(0)
            .saturating_add(
                workload
                    .estimated
                    .tensor_arena_bytes
                    .value()
                    .copied()
                    .unwrap_or(0),
            ),
        device_bytes: workload
            .estimated
            .vram_bytes
            .value()
            .copied()
            .unwrap_or(0),
        cpu_workers: workload
            .estimated
            .cpu_workers
            .value()
            .copied()
            .unwrap_or(1),
        gpu_in_flight: workload
            .estimated
            .gpu_in_flight
            .value()
            .copied()
            .unwrap_or(0),
        ready_deadline_ms: MeasuredValue::Unknown,
    };
    estimate
        .validate()
        .map_err(|error| LifecycleError::ResourceEstimate(error.to_string()))?;
    if !estimate.fits(&descriptor.resource_constraints, budget) {
        return Err(LifecycleError::ResourceEstimate(
            "declared demand exceeds the candidate resource ceiling or the live budget".to_owned(),
        ));
    }
    Ok(estimate)
}

/// Pure helper for stage 7: whether the observation clears the gate.
pub fn validate_output(
    descriptor: &StrictCandidateDescriptor,
    output: &StrictOutputEvidence,
) -> Result<(), LifecycleError> {
    output
        .validate()
        .map_err(|error| LifecycleError::OutputRejected(error.to_string()))?;
    if !descriptor.correctness_gate.admits(&output.correctness) {
        return Err(LifecycleError::OutputRejected(
            "correctness gate did not pass".to_owned(),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Hardware registry sharing policy (privacy)
// ---------------------------------------------------------------------------

/// Text written in place of a value that looked private.
pub const REDACTED_TEXT: &str = "[redacted]";

/// Explicit opt-in state for sharing anything with a remote registry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SharingConsent {
    /// The user has not been asked. Nothing may be shared.
    #[default]
    NotAsked,
    /// The user declined. Nothing may be shared.
    Denied,
    /// The user explicitly opted in.
    Granted,
}

impl SharingConsent {
    /// Stable identifier (the serde name).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotAsked => "not_asked",
            Self::Denied => "denied",
            Self::Granted => "granted",
        }
    }

    /// Whether anything may leave the machine.
    pub const fn is_granted(self) -> bool {
        matches!(self, Self::Granted)
    }
}

/// One class of data that could appear in a hardware registry row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShareableField {
    /// Backend family (`cuda`, `metal`, ...).
    BackendFamily,
    /// Precision and limits.
    CapabilityLimits,
    /// Memory totals.
    MemoryTotals,
    /// Evidence level.
    EvidenceLevel,
    /// Adapter model string.
    DeviceModel,
    /// Driver version string.
    DriverVersion,
    /// Operating-system version string.
    OsVersion,
    /// Device serial number.
    DeviceSerial,
    /// Machine id / UUID.
    MachineIdentifier,
    /// Local filesystem path.
    LocalPath,
    /// User/account name.
    AccountIdentifier,
    /// Photo pixels or thumbnails.
    PhotoContent,
    /// Source file name.
    FileName,
}

impl ShareableField {
    /// Stable identifier (the serde name).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BackendFamily => "backend_family",
            Self::CapabilityLimits => "capability_limits",
            Self::MemoryTotals => "memory_totals",
            Self::EvidenceLevel => "evidence_level",
            Self::DeviceModel => "device_model",
            Self::DriverVersion => "driver_version",
            Self::OsVersion => "os_version",
            Self::DeviceSerial => "device_serial",
            Self::MachineIdentifier => "machine_identifier",
            Self::LocalPath => "local_path",
            Self::AccountIdentifier => "account_identifier",
            Self::PhotoContent => "photo_content",
            Self::FileName => "file_name",
        }
    }

    /// Classes that may never be uploaded, whatever the consent says. Photo
    /// pixels, private paths, serials, machine ids, accounts and file names
    /// are never necessary to rank a kernel.
    pub const fn is_never_shareable(self) -> bool {
        matches!(
            self,
            Self::DeviceSerial
                | Self::MachineIdentifier
                | Self::LocalPath
                | Self::AccountIdentifier
                | Self::PhotoContent
                | Self::FileName
        )
    }

    /// Classes that are capability metadata: necessary for tuning and never
    /// identifying by themselves.
    pub const fn is_capability_metadata(self) -> bool {
        matches!(
            self,
            Self::BackendFamily
                | Self::CapabilityLimits
                | Self::MemoryTotals
                | Self::EvidenceLevel
        )
    }
}

/// What may be shared, and only after an explicit opt-in.
///
/// Every flag defaults to off and consent defaults to [`SharingConsent::NotAsked`],
/// so a default-constructed policy authorises nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareSharingPolicy {
    /// Explicit opt-in state. Uploads require [`SharingConsent::Granted`].
    pub consent: SharingConsent,
    /// Include the adapter model string.
    pub include_device_model: bool,
    /// Include the driver version string.
    pub include_driver_version: bool,
    /// Include the operating-system version string.
    pub include_os_version: bool,
}

impl HardwareSharingPolicy {
    /// A policy that shares nothing. This is the default and the safe floor.
    pub const fn local_only() -> Self {
        Self {
            consent: SharingConsent::NotAsked,
            include_device_model: false,
            include_driver_version: false,
            include_os_version: false,
        }
    }

    /// Whether any upload is authorised at all.
    pub const fn authorizes_upload(&self) -> bool {
        self.consent.is_granted()
    }

    /// Whether one class of data may be included. Never-shareable classes are
    /// refused regardless of consent or the include flags.
    pub const fn permits(&self, field: ShareableField) -> bool {
        if field.is_never_shareable() || !self.consent.is_granted() {
            return false;
        }
        match field {
            ShareableField::BackendFamily
            | ShareableField::CapabilityLimits
            | ShareableField::MemoryTotals
            | ShareableField::EvidenceLevel => true,
            ShareableField::DeviceModel => self.include_device_model,
            ShareableField::DriverVersion => self.include_driver_version,
            ShareableField::OsVersion => self.include_os_version,
            ShareableField::DeviceSerial
            | ShareableField::MachineIdentifier
            | ShareableField::LocalPath
            | ShareableField::AccountIdentifier
            | ShareableField::PhotoContent
            | ShareableField::FileName => false,
        }
    }
}

/// Why a free-form string is not safe to publish.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrivateTextKind {
    /// A local absolute path.
    LocalPath,
    /// A device serial / machine id marker.
    DeviceSerial,
    /// A user or account marker.
    AccountIdentifier,
    /// An environment variable reference.
    EnvironmentReference,
}

impl PrivateTextKind {
    /// Stable identifier (the serde name).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LocalPath => "local_path",
            Self::DeviceSerial => "device_serial",
            Self::AccountIdentifier => "account_identifier",
            Self::EnvironmentReference => "environment_reference",
        }
    }
}

/// Classify a free-form string that is about to be shared.
///
/// This is the contract-level guard used by the registry path. The engine's
/// `sanitize_perf_report` remains the authoritative scrubber; this check only
/// makes the contract refuse obviously private text.
pub fn looks_private_text(text: &str) -> Option<PrivateTextKind> {
    if text.is_empty() {
        return None;
    }
    let lower = text.to_ascii_lowercase();
    if contains_local_path(&lower) {
        Some(PrivateTextKind::LocalPath)
    } else if contains_serial_marker(&lower) {
        Some(PrivateTextKind::DeviceSerial)
    } else if contains_env_reference(text) {
        Some(PrivateTextKind::EnvironmentReference)
    } else if contains_account_marker(&lower) {
        Some(PrivateTextKind::AccountIdentifier)
    } else {
        None
    }
}

/// Replace a string that looks private; keep a safe one unchanged.
pub fn redact_private_text(text: &str) -> String {
    if looks_private_text(text).is_some() {
        REDACTED_TEXT.to_owned()
    } else {
        text.to_owned()
    }
}

fn contains_local_path(lower: &str) -> bool {
    let bytes = lower.as_bytes();
    for index in 0..bytes.len().saturating_sub(2) {
        let drive = bytes[index];
        if drive.is_ascii_alphabetic()
            && bytes[index + 1] == b':'
            && (bytes[index + 2] == b'\\' || bytes[index + 2] == b'/')
        {
            let previous_is_word = index > 0
                && (bytes[index - 1].is_ascii_alphanumeric() || bytes[index - 1] == b'_');
            if !previous_is_word {
                return true;
            }
        }
    }
    if lower.starts_with("\\\\") {
        return true;
    }
    const MARKERS: &[&str] = &[
        "/users/",
        "/home/",
        "/root/",
        "/private/",
        "/volumes/",
        "~/",
        "\\users\\",
        "\\home\\",
    ];
    MARKERS.iter().any(|marker| lower.contains(marker))
}

fn contains_serial_marker(lower: &str) -> bool {
    const MARKERS: &[&str] = &[
        "serial_number",
        "serialnumber",
        "serial_no",
        "serial no",
        "serial=",
        "serial:",
        "s/n",
        "sn=",
        "sn:",
        "device_serial",
        "device serial",
        "device_uuid",
        "udid",
        "machine_id",
        "machine-id",
    ];
    MARKERS.iter().any(|marker| lower.contains(marker))
}

fn contains_account_marker(lower: &str) -> bool {
    const MARKERS: &[&str] = &[
        "username",
        "user_name",
        "userprofile",
        "user_profile",
        "home_dir",
        "homedir",
        "account_name",
        "accountname",
        "user=",
        "user:",
        "user id",
        "user_id",
        "uid=",
        "login=",
    ];
    MARKERS.iter().any(|marker| lower.contains(marker))
}

fn contains_env_reference(text: &str) -> bool {
    if let Some(open) = text.find('%') {
        if let Some(close) = text[open + 1..].find('%') {
            if is_env_name(&text[open + 1..open + 1 + close]) {
                return true;
            }
        }
    }
    if let Some(open) = text.find("${") {
        if let Some(close) = text[open + 2..].find('}') {
            if is_env_name(&text[open + 2..open + 2 + close]) {
                return true;
            }
        }
    }
    let bytes = text.as_bytes();
    for index in 0..bytes.len() {
        if bytes[index] == b'$' {
            let name: String = text[index + 1..]
                .chars()
                .take_while(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == '_')
                .collect();
            if is_env_name(&name) {
                return true;
            }
        }
    }
    false
}

fn is_env_name(name: &str) -> bool {
    let len = name.len();
    if !(2..=64).contains(&len) {
        return false;
    }
    let mut chars = name.chars();
    let first = chars.next().unwrap_or('_');
    (first.is_ascii_uppercase() || first == '_')
        && chars.all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
}

/// One hardware registry row that a user may opt in to sharing.
///
/// It carries capability metadata only. Model/driver/OS strings are present
/// but [`HardwareRegistryEntry::redacted_for`] clears them unless the policy
/// explicitly permits each one, and always clears anything that looks like a
/// path, serial, account or environment reference.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HardwareRegistryEntry {
    /// Contract wire version.
    pub contract_version: String,
    /// Backend family.
    pub backend: BackendId,
    /// Precision the row was measured with.
    pub precision: Precision,
    /// Zero-based device index local to this machine.
    pub device_index: u32,
    /// Adapter model string, when the policy allows it.
    pub device_model: MeasuredValue<String>,
    /// Driver version, when the policy allows it.
    pub driver_version: MeasuredValue<String>,
    /// Operating-system version, when the policy allows it.
    pub os_version: MeasuredValue<String>,
    /// Device limits.
    pub limits: DeviceLimits,
    /// Memory topology.
    pub memory: MemoryCapabilities,
    /// Evidence level of the measurements.
    pub evidence: EvidenceStatus,
}

impl HardwareRegistryEntry {
    /// Validate version, limits and the privacy of every free-form string.
    pub fn validate(&self) -> Result<(), ContractError> {
        self.validate_version()?;
        self.limits.validate()?;
        self.validate_privacy()
    }

    /// Refuse any string that looks like a path, serial, account or
    /// environment reference. Run this before serializing for upload.
    pub fn validate_privacy(&self) -> Result<(), ContractError> {
        for (field, value) in [
            ("device_model", &self.device_model),
            ("driver_version", &self.driver_version),
            ("os_version", &self.os_version),
        ] {
            if let Some(text) = value.value() {
                if let Some(kind) = looks_private_text(text) {
                    return Err(invalid(
                        field,
                        format!("contains a private {}; redact before sharing", kind.as_str()),
                    ));
                }
            }
        }
        if self.evidence == EvidenceStatus::Unsupported {
            return Err(invalid(
                "evidence",
                "an unsupported candidate must not be published as a registry row",
            ));
        }
        Ok(())
    }

    /// Apply a sharing policy: clear every string the policy does not permit,
    /// and clear anything that looks private even when it is permitted.
    pub fn redacted_for(&self, policy: &HardwareSharingPolicy) -> Self {
        let keep = |field: ShareableField,
                    value: &MeasuredValue<String>|
         -> MeasuredValue<String> {
            if !policy.permits(field) {
                return MeasuredValue::Unknown;
            }
            match value.value() {
                Some(text) if looks_private_text(text).is_none() => {
                    MeasuredValue::Known(text.clone())
                }
                _ => MeasuredValue::Unknown,
            }
        };
        let mut redacted = self.clone();
        redacted.device_model = keep(ShareableField::DeviceModel, &self.device_model);
        redacted.driver_version = keep(ShareableField::DriverVersion, &self.driver_version);
        redacted.os_version = keep(ShareableField::OsVersion, &self.os_version);
        redacted
    }
}

impl ContractVersioned for HardwareRegistryEntry {
    fn contract_version(&self) -> &str {
        &self.contract_version
    }
}

// ---------------------------------------------------------------------------
// Serialization helpers
// ---------------------------------------------------------------------------

/// Serialize any contract value to compact JSON.
///
/// The helper exists so consumers do not each pick a different encoding for
/// receipts and telemetry records.
pub fn to_json<T: Serialize>(value: &T) -> Result<String, serde_json::Error> {
    serde_json::to_string(value)
}

/// Deserialize a contract value from JSON.
pub fn from_json<'a, T: Deserialize<'a>>(json: &'a str) -> Result<T, serde_json::Error> {
    serde_json::from_str(json)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_limits() -> DeviceLimits {
        DeviceLimits {
            max_threadgroup_threads: MeasuredValue::Known(1024),
            max_threadgroup_dim: [
                MeasuredValue::Known(1024),
                MeasuredValue::Known(1024),
                MeasuredValue::Known(64),
            ],
            max_threadgroup_memory_bytes: MeasuredValue::Known(48 * 1024),
            max_buffer_bytes: MeasuredValue::Known(2 * 1024 * 1024 * 1024),
            max_texture_dimension: [MeasuredValue::Known(16384), MeasuredValue::Known(16384)],
            max_registers_per_thread: MeasuredValue::Unknown,
            max_in_flight_dispatches: MeasuredValue::Known(8),
            max_cpu_workers: MeasuredValue::Known(16),
        }
    }

    fn sample_budget() -> ResourceBudgetSnapshot {
        ResourceBudgetSnapshot {
            contract_version: CONTRACT_VERSION.to_owned(),
            uma_shared_pool: false,
            source_cache_bytes: 1536 * 1024 * 1024,
            preview_cache_bytes: 512 * 1024 * 1024,
            tile_cache_bytes: 768 * 1024 * 1024,
            portrait_cache_bytes: 512 * 1024 * 1024,
            model_cache_bytes: 512 * 1024 * 1024,
            tensor_arena_bytes: 512 * 1024 * 1024,
            gpu_buffer_pool_bytes: 2560 * 1024 * 1024,
            gpu_texture_pool_bytes: 512 * 1024 * 1024,
            cpu_workers: 8,
            gpu_in_flight: 2,
            decode_admission: 2,
            export_admission: 1,
            background_prefetch: BackgroundPrefetchBudget {
                enabled: true,
                max_bytes: 128 * 1024 * 1024,
                max_concurrent: 1,
            },
        }
    }

    fn sample_workgroup() -> WorkgroupSize {
        WorkgroupSize { x: 16, y: 16, z: 1 }
    }

    fn sample_tile() -> TileGeometry {
        TileGeometry { width: 512, height: 512, overlap_px: 16 }
    }

    fn sample_policy() -> ExecutionPolicy {
        ExecutionPolicy {
            contract_version: CONTRACT_VERSION.to_owned(),
            policy_version: "dot.policy.1".to_owned(),
            backend: BackendPreference {
                requested: BackendId::Cuda,
                candidates: vec![BackendId::Vulkan, BackendId::Cpu],
            },
            workgroup: sample_workgroup(),
            block: sample_workgroup(),
            tile: sample_tile(),
            vector_width: 4,
            thread_count: 8,
            draft_quality: QualityTier::Draft,
            concurrency: ConcurrencyPolicy {
                max_parallel_tasks: 4,
                max_queued_tasks: 16,
            },
            budget: sample_budget(),
            fallback: FallbackMode::AutoFallback,
        }
    }

    fn sample_receipt() -> DispatchReceipt {
        DispatchReceipt {
            contract_version: CONTRACT_VERSION.to_owned(),
            request: DispatchRequest {
                policy_version: "dot.policy.1".to_owned(),
                algorithm_id: "portrait.skin".to_owned(),
                requested_backend: BackendId::Cuda,
                parameters: RequestedParameters {
                    workgroup: sample_workgroup(),
                    block: sample_workgroup(),
                    tile: sample_tile(),
                    vector_width: 4,
                    thread_count: 8,
                },
            },
            effective: EffectiveParameters {
                backend: BackendId::Cuda,
                workgroup: sample_workgroup(),
                block: sample_workgroup(),
                tile: sample_tile(),
                vector_width: 4,
                thread_count: 8,
                precision: Precision::F16,
                draft_quality: QualityTier::Final,
            },
            requested_backend: BackendId::Cuda,
            actual_backend: BackendId::Cuda,
            device: DeviceIdentity {
                backend: BackendId::Cuda,
                device_index: 0,
                name: MeasuredValue::Known("NVIDIA RTX".to_owned()),
                architecture: MeasuredValue::Known("ada".to_owned()),
                driver_version: MeasuredValue::Known("551.00".to_owned()),
            },
            status: ExecutionStatus::Completed,
            transfers: TransferVolume {
                host_to_device_bytes: 32 * 1024 * 1024,
                device_to_host_bytes: 8 * 1024 * 1024,
            },
            elapsed: ElapsedTime {
                total_output_us: 19_000,
                kernel_us: MeasuredValue::Known(12_000),
                transfer_us: MeasuredValue::Known(4_000),
            },
            resources: ResourceUsage {
                peak_ram_bytes: MeasuredValue::Known(256 * 1024 * 1024),
                peak_vram_bytes: MeasuredValue::Known(512 * 1024 * 1024),
                peak_tensor_arena_bytes: MeasuredValue::Unknown,
                cpu_workers: MeasuredValue::Known(2),
                gpu_in_flight: MeasuredValue::Known(1),
            },
            fallback_reason: None,
            correctness: CorrectnessEvidence {
                status: EvidenceStatus::ParityOk,
                reference: MeasuredValue::Known("cpu.reference".to_owned()),
                max_abs_error: MeasuredValue::Known(1.0e-4),
                psnr_db: MeasuredValue::Known(48.0),
                compared_samples: MeasuredValue::Known(12_000_000),
            },
        }
    }

    #[test]
    fn version_is_pinned() {
        assert_eq!(CONTRACT_VERSION, "aape.contracts.v1");
    }

    #[test]
    fn unknown_serializes_explicitly() {
        let value = MeasuredValue::<u64>::Unknown;
        let json = to_json(&value).unwrap();
        assert_eq!(json, r#"{"state":"unknown"}"#);
        let decoded: MeasuredValue<u64> = from_json(&json).unwrap();
        assert_eq!(decoded, MeasuredValue::Unknown);
    }

    #[test]
    fn measured_value_round_trips() {
        let value = MeasuredValue::Known(42u64);
        let json = to_json(&value).unwrap();
        assert_eq!(json, r#"{"state":"known","value":42}"#);
        assert_eq!(from_json::<MeasuredValue<u64>>(&json).unwrap(), value);
    }

    #[test]
    fn every_envelope_round_trips_and_validates() {
        let hardware = HardwareCapabilities {
            contract_version: CONTRACT_VERSION.to_owned(),
            cpu: CpuCapabilities {
                vendor: MeasuredValue::Known("GenuineIntel".to_owned()),
                model: MeasuredValue::Known("Example".to_owned()),
                topology: CpuTopology {
                    physical_cores: MeasuredValue::Known(8),
                    logical_cores: MeasuredValue::Known(16),
                    performance_cores: MeasuredValue::Known(8),
                    efficiency_cores: MeasuredValue::Known(8),
                },
                supported_precisions: vec![Precision::F32, Precision::F16],
                features: vec!["avx2".to_owned()],
            },
            gpus: Vec::new(),
            npus: Vec::new(),
            memory: MemoryCapabilities {
                ram_bytes: MeasuredValue::Known(32 * 1024 * 1024 * 1024),
                vram_bytes: MeasuredValue::Unknown,
                uma_shared_pool: false,
                total_addressable_bytes: MeasuredValue::Unknown,
            },
            drivers: DriverVersions {
                os: MeasuredValue::Known("Windows 11".to_owned()),
                gpu_driver: MeasuredValue::Unknown,
                compute_sdk: MeasuredValue::Unknown,
                npu_runtime: MeasuredValue::Unknown,
            },
            supported_precisions: vec![Precision::F32],
            limits: sample_limits(),
            confidence: Confidence::Measured,
        };
        hardware.validate().unwrap();

        let pressure = RuntimePressureSnapshot {
            contract_version: CONTRACT_VERSION.to_owned(),
            telemetry: TelemetryStamp::monotonic_only(1_000),
            confidence: Confidence::Estimated,
            app_lifecycle: AppLifecycle::Foreground,
            memory: PressureMemory {
                available_bytes: MeasuredValue::Known(4 * 1024 * 1024 * 1024),
                ram_used_bytes: MeasuredValue::Known(28 * 1024 * 1024 * 1024),
                ram_total_bytes: MeasuredValue::Known(32 * 1024 * 1024 * 1024),
                vram_used_bytes: MeasuredValue::Unknown,
                vram_total_bytes: MeasuredValue::Unknown,
                uma_shared_pool: false,
            },
            utilization: Utilization {
                cpu: MeasuredValue::Known(0.42),
                gpu: MeasuredValue::Unknown,
                npu: MeasuredValue::Unknown,
            },
            queues: QueuePressure {
                waiting_tasks: MeasuredValue::Known(2),
                in_flight_tasks: MeasuredValue::Known(1),
                decode_waiting: MeasuredValue::Known(0),
                export_waiting: MeasuredValue::Known(0),
                average_wait_ms: MeasuredValue::Known(4.0),
            },
            interaction: InteractionLatency {
                last_input_to_present_ms: MeasuredValue::Known(16.0),
                p95_input_to_present_ms: MeasuredValue::Known(22.0),
            },
            caches: CacheHitRates {
                source_cache: MeasuredValue::Known(0.9),
                preview_cache: MeasuredValue::Known(0.7),
                tile_cache: MeasuredValue::Unknown,
                portrait_cache: MeasuredValue::Unknown,
                model_cache: MeasuredValue::Known(1.0),
            },
            thermal: ThermalPowerState {
                temperature_c: MeasuredValue::Known(55.0),
                throttling: MeasuredValue::Known(false),
                power_source: MeasuredValue::Known("ac".to_owned()),
                battery_percent: MeasuredValue::Unknown,
            },
        };
        pressure.validate().unwrap();

        let workload = WorkloadDescriptor {
            contract_version: CONTRACT_VERSION.to_owned(),
            algorithm_id: "portrait.skin".to_owned(),
            input: InputSize {
                width: 6000,
                height: 4000,
                channels: 3,
                bytes_per_sample: 4,
            },
            precision: Precision::F16,
            quality: QualityRequirement {
                tier: QualityTier::Final,
                min_psnr_db: MeasuredValue::Known(40.0),
                allow_draft: true,
            },
            residency: ResidencyRequirement {
                input: DataResidency::CpuRam,
                working_set: DataResidency::GpuVram,
                output: DataResidency::CpuRam,
            },
            priority: TaskPriority::Interactive,
            estimated: EstimatedDemand {
                ram_bytes: MeasuredValue::Known(512 * 1024 * 1024),
                vram_bytes: MeasuredValue::Known(768 * 1024 * 1024),
                tensor_arena_bytes: MeasuredValue::Unknown,
                cpu_workers: MeasuredValue::Known(4),
                gpu_in_flight: MeasuredValue::Known(1),
            },
        };
        workload.validate().unwrap();
        assert_eq!(workload.input.total_bytes().unwrap(), 6000 * 4000 * 3 * 4);

        let policy = sample_policy();
        policy.validate().unwrap();
        assert_eq!(
            policy.candidate_order(),
            vec![BackendId::Cuda, BackendId::Vulkan, BackendId::Cpu]
        );

        let receipt = sample_receipt();
        receipt.validate().unwrap();
        assert!(receipt.is_success());
        assert!(receipt.has_parity_evidence());

        for json in [
            to_json(&hardware).unwrap(),
            to_json(&pressure).unwrap(),
            to_json(&sample_budget()).unwrap(),
            to_json(&workload).unwrap(),
            to_json(&policy).unwrap(),
            to_json(&receipt).unwrap(),
        ] {
            assert!(!json.is_empty());
        }
        let decoded: DispatchReceipt = from_json(&to_json(&receipt).unwrap()).unwrap();
        assert_eq!(decoded, receipt);
    }

    #[test]
    fn version_mismatch_is_rejected() {
        let mut budget = sample_budget();
        budget.contract_version = "aape.contracts.v0".to_owned();
        assert!(matches!(
            budget.validate_version(),
            Err(ContractError::UnsupportedVersion { .. })
        ));
        assert!(!budget.is_current_version());
    }

    #[test]
    fn topology_rejects_impossible_counts() {
        let topology = CpuTopology {
            physical_cores: MeasuredValue::Known(20),
            logical_cores: MeasuredValue::Known(16),
            performance_cores: MeasuredValue::Unknown,
            efficiency_cores: MeasuredValue::Unknown,
        };
        assert!(topology.validate().is_err());
    }

    #[test]
    fn mismatched_backend_requires_fallback_reason() {
        let mut receipt = sample_receipt();
        receipt.actual_backend = BackendId::Vulkan;
        receipt.effective.backend = BackendId::Vulkan;
        assert!(receipt.validate().is_err());
        receipt.fallback_reason = Some(FallbackReason::Unavailable {
            detail: "no CUDA device".to_owned(),
        });
        receipt.validate().unwrap();
    }

    #[test]
    fn zero_input_is_invalid() {
        let input = InputSize {
            width: 0,
            height: 100,
            channels: 3,
            bytes_per_sample: 4,
        };
        assert!(input.total_bytes().is_err());
    }

    #[test]
    fn uma_is_reported_not_inferred() {
        let mut hardware = HardwareCapabilities {
            contract_version: CONTRACT_VERSION.to_owned(),
            cpu: CpuCapabilities {
                vendor: MeasuredValue::Unknown,
                model: MeasuredValue::Unknown,
                topology: CpuTopology {
                    physical_cores: MeasuredValue::Unknown,
                    logical_cores: MeasuredValue::Known(8),
                    performance_cores: MeasuredValue::Unknown,
                    efficiency_cores: MeasuredValue::Unknown,
                },
                supported_precisions: Vec::new(),
                features: Vec::new(),
            },
            gpus: Vec::new(),
            npus: Vec::new(),
            memory: MemoryCapabilities {
                ram_bytes: MeasuredValue::Unknown,
                vram_bytes: MeasuredValue::Unknown,
                uma_shared_pool: true,
                total_addressable_bytes: MeasuredValue::Unknown,
            },
            drivers: DriverVersions {
                os: MeasuredValue::Unknown,
                gpu_driver: MeasuredValue::Unknown,
                compute_sdk: MeasuredValue::Unknown,
                npu_runtime: MeasuredValue::Unknown,
            },
            supported_precisions: Vec::new(),
            limits: sample_limits(),
            confidence: Confidence::Measured,
        };
        assert!(hardware.has_uma_device());
        hardware.memory.uma_shared_pool = false;
        assert!(!hardware.has_uma_device());
    }
}

/// Tests for the Dot-facing contract surface: stable identifiers, the
/// candidate registry, strict execution entry, numeric validation and the
/// hardware-registry privacy policy.
#[cfg(test)]
mod dot_contract_tests {
    use super::*;

    fn limits() -> DeviceLimits {
        DeviceLimits {
            max_threadgroup_threads: MeasuredValue::Known(1024),
            max_threadgroup_dim: [
                MeasuredValue::Known(1024),
                MeasuredValue::Known(1024),
                MeasuredValue::Known(64),
            ],
            max_threadgroup_memory_bytes: MeasuredValue::Known(48 * 1024),
            max_buffer_bytes: MeasuredValue::Known(2 * 1024 * 1024 * 1024),
            max_texture_dimension: [MeasuredValue::Known(16384), MeasuredValue::Known(16384)],
            max_registers_per_thread: MeasuredValue::Unknown,
            max_in_flight_dispatches: MeasuredValue::Known(8),
            max_cpu_workers: MeasuredValue::Known(16),
        }
    }

    fn sample_budget() -> ResourceBudgetSnapshot {
        ResourceBudgetSnapshot {
            contract_version: CONTRACT_VERSION.to_owned(),
            uma_shared_pool: false,
            source_cache_bytes: 512 * 1024 * 1024,
            preview_cache_bytes: 256 * 1024 * 1024,
            tile_cache_bytes: 256 * 1024 * 1024,
            portrait_cache_bytes: 64 * 1024 * 1024,
            model_cache_bytes: 64 * 1024 * 1024,
            tensor_arena_bytes: 256 * 1024 * 1024,
            gpu_buffer_pool_bytes: 512 * 1024 * 1024,
            gpu_texture_pool_bytes: 128 * 1024 * 1024,
            cpu_workers: 8,
            gpu_in_flight: 2,
            decode_admission: 1,
            export_admission: 1,
            background_prefetch: BackgroundPrefetchBudget {
                enabled: false,
                max_bytes: 0,
                max_concurrent: 0,
            },
        }
    }

    fn sample_workload() -> WorkloadDescriptor {
        WorkloadDescriptor {
            contract_version: CONTRACT_VERSION.to_owned(),
            algorithm_id: "pixel_stage_fusion".to_owned(),
            input: InputSize {
                width: 1024,
                height: 768,
                channels: 3,
                bytes_per_sample: 4,
            },
            precision: Precision::F16,
            quality: QualityRequirement {
                tier: QualityTier::Preview,
                min_psnr_db: MeasuredValue::Known(40.0),
                allow_draft: false,
            },
            residency: ResidencyRequirement {
                input: DataResidency::CpuRam,
                working_set: DataResidency::GpuVram,
                output: DataResidency::CpuRam,
            },
            priority: TaskPriority::Interactive,
            estimated: EstimatedDemand {
                ram_bytes: MeasuredValue::Known(64 * 1024 * 1024),
                vram_bytes: MeasuredValue::Known(128 * 1024 * 1024),
                tensor_arena_bytes: MeasuredValue::Known(32 * 1024 * 1024),
                cpu_workers: MeasuredValue::Known(2),
                gpu_in_flight: MeasuredValue::Unknown,
            },
        }
    }

    fn sample_hardware(backends: &[BackendId]) -> HardwareCapabilities {
        let gpus = if backends.is_empty() {
            Vec::new()
        } else {
            vec![GpuCapabilities {
                device_index: 0,
                name: MeasuredValue::Known("test adapter".to_owned()),
                vendor: MeasuredValue::Known("test".to_owned()),
                architecture: MeasuredValue::Known("test".to_owned()),
                driver_version: MeasuredValue::Known("1.0".to_owned()),
                vram_bytes: MeasuredValue::Known(2 * 1024 * 1024 * 1024),
                unified_memory: false,
                compute_units: MeasuredValue::Unknown,
                supported_precisions: vec![Precision::F16, Precision::F32],
                limits: limits(),
                backend_hints: backends.to_vec(),
            }]
        };
        HardwareCapabilities {
            contract_version: CONTRACT_VERSION.to_owned(),
            cpu: CpuCapabilities {
                vendor: MeasuredValue::Known("test".to_owned()),
                model: MeasuredValue::Known("test".to_owned()),
                topology: CpuTopology {
                    physical_cores: MeasuredValue::Known(8),
                    logical_cores: MeasuredValue::Known(16),
                    performance_cores: MeasuredValue::Unknown,
                    efficiency_cores: MeasuredValue::Unknown,
                },
                supported_precisions: vec![Precision::F32],
                features: vec!["avx2".to_owned()],
            },
            gpus,
            npus: Vec::new(),
            memory: MemoryCapabilities {
                ram_bytes: MeasuredValue::Known(32 * 1024 * 1024 * 1024),
                vram_bytes: MeasuredValue::Known(2 * 1024 * 1024 * 1024),
                uma_shared_pool: false,
                total_addressable_bytes: MeasuredValue::Unknown,
            },
            drivers: DriverVersions {
                os: MeasuredValue::Known("test-os".to_owned()),
                gpu_driver: MeasuredValue::Known("1.0".to_owned()),
                compute_sdk: MeasuredValue::Unknown,
                npu_runtime: MeasuredValue::Unknown,
            },
            supported_precisions: vec![Precision::F16, Precision::F32],
            limits: limits(),
            confidence: Confidence::Measured,
        }
    }

    fn sample_candidate() -> CandidateRegistration {
        CandidateRegistration {
            id: "test.candidate".to_owned(),
            algorithm_id: "pixel_stage_fusion".to_owned(),
            backend: BackendId::Cuda,
            kernel_entry: "pixel_fusion".to_owned(),
            precision: Precision::F16,
            params: vec![
                ParamRange::U32Range {
                    name: "workgroup_x".to_owned(),
                    min: 8,
                    max: 64,
                    step: 8,
                },
                ParamRange::U32Range {
                    name: "workgroup_y".to_owned(),
                    min: 1,
                    max: 16,
                    step: 1,
                },
                ParamRange::DiscreteU32 {
                    name: "tile_rows".to_owned(),
                    values: vec![16, 32, 64],
                },
                ParamRange::BoolFlag {
                    name: "use_shared".to_owned(),
                },
                ParamRange::EnumChoice {
                    name: "memory_strategy".to_owned(),
                    choices: vec!["usm_shared".to_owned(), "usm_device".to_owned()],
                },
            ],
            max_shared_memory_bytes: 48 * 1024,
            max_threads_per_group: 1024,
            evidence: EvidenceStatus::ParityOk,
        }
    }

    fn sample_strict_request() -> StrictExecutionRequest {
        StrictExecutionRequest {
            contract_version: CONTRACT_VERSION.to_owned(),
            policy_version: "dot.policy.1".to_owned(),
            candidate_id: "test.candidate".to_owned(),
            algorithm_id: "pixel_stage_fusion".to_owned(),
            backend: BackendId::Cuda,
            device_index: 0,
            precision: Precision::F16,
            tuning: TuningParameters {
                workgroup_x: 16,
                workgroup_y: 16,
                block_size: 1,
                tile_rows: 32,
                thread_count: 2,
            },
            input: InputSize {
                width: 1024,
                height: 768,
                channels: 3,
                bytes_per_sample: 4,
            },
            timeout_ms: MeasuredValue::Known(5_000),
        }
    }

    fn strict_policy(requested: BackendId) -> ExecutionPolicy {
        ExecutionPolicy {
            contract_version: CONTRACT_VERSION.to_owned(),
            policy_version: "dot.policy.strict.1".to_owned(),
            backend: BackendPreference {
                requested,
                candidates: Vec::new(),
            },
            workgroup: WorkgroupSize { x: 16, y: 16, z: 1 },
            block: WorkgroupSize { x: 16, y: 16, z: 1 },
            tile: TileGeometry {
                width: 512,
                height: 512,
                overlap_px: 0,
            },
            vector_width: 1,
            thread_count: 2,
            draft_quality: QualityTier::Preview,
            concurrency: ConcurrencyPolicy {
                max_parallel_tasks: 1,
                max_queued_tasks: 4,
            },
            budget: sample_budget(),
            fallback: FallbackMode::Strict,
        }
    }

    #[test]
    fn stable_ids_round_trip_and_match_serde_names() {
        for backend in BackendId::ALL {
            assert_eq!(BackendId::from_stable_str(backend.as_str()), Some(backend));
            assert_eq!(
                to_json(&backend).unwrap(),
                format!("\"{}\"", backend.as_str())
            );
        }
        assert_eq!(BackendId::from_stable_str("opencl"), Some(BackendId::OpenCl));
        assert_eq!(BackendId::from_stable_str("open_cl"), Some(BackendId::OpenCl));
        assert_eq!(to_json(&BackendId::OpenCl).unwrap(), "\"opencl\"");
        assert_eq!(BackendId::from_stable_str("nonsense"), None);

        for precision in [
            Precision::F64,
            Precision::F32,
            Precision::F16,
            Precision::Bf16,
            Precision::Fp8E4M3,
            Precision::Fp8E5M2,
            Precision::I8,
            Precision::U8,
            Precision::I4,
            Precision::Mixed,
            Precision::Unknown,
        ] {
            assert_eq!(
                Precision::from_stable_str(precision.as_str()),
                Some(precision)
            );
            assert_eq!(
                to_json(&precision).unwrap(),
                format!("\"{}\"", precision.as_str())
            );
        }
        assert_eq!(Precision::from_stable_str("fp32"), Some(Precision::F32));
        assert_eq!(Precision::from_stable_str("FP16"), Some(Precision::F16));

        assert_eq!(
            FallbackMode::from_execution_mode("Strict"),
            Some(FallbackMode::Strict)
        );
        assert_eq!(
            FallbackMode::from_execution_mode("AutoFallback"),
            Some(FallbackMode::AutoFallback)
        );
        assert_eq!(FallbackMode::from_execution_mode("bogus"), None);
    }

    #[test]
    fn evidence_ladder_mirrors_the_portrait_statuses() {
        let pairs = [
            ("UNSUPPORTED", EvidenceStatus::Unsupported),
            ("UNVERIFIED", EvidenceStatus::Unverified),
            ("DESIGNED", EvidenceStatus::Designed),
            ("IMPLEMENTED", EvidenceStatus::Implemented),
            ("COMPILED", EvidenceStatus::Compiled),
            ("SYNTHETIC_OK", EvidenceStatus::SyntheticOk),
            ("DEVICE_OK", EvidenceStatus::DeviceOk),
            ("PARITY_OK", EvidenceStatus::ParityOk),
            ("PHOTO_OK", EvidenceStatus::PhotoOk),
            ("PRODUCTION_WIRED", EvidenceStatus::ProductionWired),
            ("PERF_OK", EvidenceStatus::PerfOk),
        ];
        for (raw, expected) in pairs {
            assert_eq!(
                EvidenceStatus::from_verification_status(raw),
                Some(expected)
            );
            assert_eq!(
                to_json(&expected).unwrap(),
                format!("\"{}\"", expected.as_str())
            );
        }
        assert_eq!(EvidenceStatus::from_verification_status("nonsense"), None);
        assert!(EvidenceStatus::Unsupported < EvidenceStatus::Unverified);
        assert!(EvidenceStatus::ProductionWired < EvidenceStatus::PerfOk);
    }

    #[test]
    fn parameter_ranges_enforce_legal_values() {
        let range = ParamRange::U32Range {
            name: "workgroup_x".to_owned(),
            min: 8,
            max: 64,
            step: 8,
        };
        assert!(range.accepts_u32(8));
        assert!(range.accepts_u32(16));
        assert!(!range.accepts_u32(20));
        assert!(!range.accepts_u32(72));
        assert_eq!(range.snap_u32(20), Some(16));
        assert_eq!(range.snap_u32(100), Some(64));
        range.validate().unwrap();

        let discrete = ParamRange::DiscreteU32 {
            name: "tile_rows".to_owned(),
            values: vec![16, 32, 64],
        };
        assert!(discrete.accepts_u32(32));
        assert!(!discrete.accepts_u32(48));
        assert_eq!(discrete.snap_u32(40), Some(32));

        let empty = ParamRange::DiscreteU32 {
            name: "x".to_owned(),
            values: Vec::new(),
        };
        assert!(empty.validate().is_err());
        assert_eq!(empty.snap_u32(1), None);

        let inverted = ParamRange::U32Range {
            name: "x".to_owned(),
            min: 10,
            max: 1,
            step: 1,
        };
        assert!(inverted.validate().is_err());
    }

    #[test]
    fn candidate_registry_rejects_duplicates_and_bad_rows() {
        let mut registry = CandidateRegistry::new();
        registry.register(sample_candidate()).unwrap();

        let mut duplicate = sample_candidate();
        duplicate.kernel_entry = "other_fusion".to_owned();
        assert!(registry.register(duplicate).is_err());

        assert_eq!(registry.for_algorithm("pixel_stage_fusion").len(), 1);
        assert_eq!(registry.for_backend(BackendId::Cuda).len(), 1);
        assert_eq!(registry.executable(EvidenceStatus::ParityOk).len(), 1);
        assert!(registry.executable(EvidenceStatus::PerfOk).is_empty());
        registry.validate().unwrap();

        let mut dark = sample_candidate();
        dark.id = "dark.candidate".to_owned();
        dark.evidence = EvidenceStatus::Unsupported;
        assert!(!dark.meets_evidence(EvidenceStatus::Unsupported));

        let mut path_entry = sample_candidate();
        path_entry.kernel_entry = "C:\\kernels\\pixel.spv".to_owned();
        assert!(path_entry.validate().is_err());

        let mut duplicate_param = sample_candidate();
        duplicate_param.params.push(ParamRange::BoolFlag {
            name: "workgroup_x".to_owned(),
        });
        assert!(duplicate_param.validate().is_err());

        let from_list = CandidateRegistry::from_candidates(vec![sample_candidate()]).unwrap();
        assert_eq!(from_list.len(), 1);
        assert!(!from_list.is_empty());
    }

    #[test]
    fn strict_request_refuses_mismatches() {
        let candidate = sample_candidate();
        let request = sample_strict_request();
        request.validate_against(&candidate).unwrap();

        let mut wrong_backend = request.clone();
        wrong_backend.backend = BackendId::Vulkan;
        assert!(wrong_backend.validate_against(&candidate).is_err());

        let mut wrong_precision = request.clone();
        wrong_precision.precision = Precision::F32;
        assert!(wrong_precision.validate_against(&candidate).is_err());

        let mut off_grid = request.clone();
        off_grid.tuning.workgroup_x = 20;
        assert!(off_grid.validate_against(&candidate).is_err());

        let mut unsupported = candidate.clone();
        unsupported.evidence = EvidenceStatus::Unsupported;
        assert!(request.validate_against(&unsupported).is_err());

        let mut zero_threads = request.clone();
        zero_threads.tuning.thread_count = 0;
        assert!(zero_threads.validate().is_err());

        let mut huge = request.clone();
        huge.tuning.workgroup_x = TuningParameters::MAX_WORKGROUP_DIM + 1;
        assert!(huge.validate().is_err());

        let mut zero_channels = request;
        zero_channels.input.channels = 0;
        assert!(zero_channels.validate().is_err());
    }

    #[test]
    fn resource_budget_checks_device_and_snapshot() {
        let budget = ResourceBudget::conservative_mobile();
        budget.validate().unwrap();
        budget.within_device_limits(&limits()).unwrap();
        budget.fits_within(&sample_budget()).unwrap();

        let too_many_threads = ResourceBudget {
            max_threads_per_group: 2048,
            ..budget
        };
        assert!(too_many_threads.within_device_limits(&limits()).is_err());

        let too_much_vram = ResourceBudget {
            max_vram_bytes: 4096 * 1024 * 1024,
            ..budget
        };
        assert!(too_much_vram.fits_within(&sample_budget()).is_err());

        // The desktop preset is legal for the device but larger than this
        // snapshot's GPU accounts; it must not be silently accepted.
        let desktop = ResourceBudget::desktop_default();
        desktop.within_device_limits(&limits()).unwrap();
        assert!(desktop.fits_within(&sample_budget()).is_err());

        // Snapshot + device limits derive a budget without guessing.
        let derived = ResourceBudget::from_snapshot(&sample_budget(), &limits()).unwrap();
        derived.validate().unwrap();
        derived.within_device_limits(&limits()).unwrap();
        assert_eq!(derived.max_threads_per_group, 1024);
        assert_eq!(derived.max_concurrent_dispatches, 2);

        let mut blind = limits();
        blind.max_threadgroup_memory_bytes = MeasuredValue::Unknown;
        assert!(matches!(
            ResourceBudget::from_snapshot(&sample_budget(), &blind),
            Err(ContractError::MissingInput { .. })
        ));
    }

    #[test]
    fn execution_policy_admits_or_refuses() {
        let workload = sample_workload();
        let decision = strict_policy(BackendId::Cuda)
            .admit(&workload, &sample_hardware(&[BackendId::Cuda]))
            .unwrap();
        assert_eq!(decision.backend, BackendId::Cuda);
        assert!(decision.fallback.is_none());
        assert!(decision.declared_demand_bytes > 0);

        // Strict refuses rather than substituting a reachable backend.
        assert!(matches!(
            strict_policy(BackendId::Cuda).admit(&workload, &sample_hardware(&[BackendId::Vulkan])),
            Err(FallbackReason::StrictRefused { .. })
        ));

        // Auto fallback admits Vulkan and records why.
        let mut auto = strict_policy(BackendId::Cuda);
        auto.fallback = FallbackMode::AutoFallback;
        auto.backend.candidates = vec![BackendId::Vulkan];
        let decision = auto
            .admit(&workload, &sample_hardware(&[BackendId::Vulkan]))
            .unwrap();
        assert_eq!(decision.backend, BackendId::Vulkan);
        assert!(decision.fallback.is_some());

        // A precision no device reports is refused, not downgraded.
        let mut i8_workload = workload.clone();
        i8_workload.precision = Precision::I8;
        assert!(matches!(
            strict_policy(BackendId::Cuda).admit(&i8_workload, &sample_hardware(&[BackendId::Cuda])),
            Err(FallbackReason::Unsupported { .. })
        ));

        // An empty budget refuses before anything runs.
        let mut tight = strict_policy(BackendId::Cuda);
        tight.budget = ResourceBudgetSnapshot::minimal();
        assert!(matches!(
            tight.admit(&workload, &sample_hardware(&[BackendId::Cuda])),
            Err(FallbackReason::BudgetExceeded { .. })
        ));

        // A Strict policy may not carry fallback candidates.
        let mut contradictory = strict_policy(BackendId::Cuda);
        contradictory.backend.candidates = vec![BackendId::Cpu];
        assert!(contradictory.validate().is_err());
    }

    #[test]
    fn refused_receipt_is_consistent() {
        let policy = strict_policy(BackendId::Cuda);
        let request = policy.dispatch_request("pixel_stage_fusion");
        let device = DeviceIdentity {
            backend: BackendId::Cuda,
            device_index: 0,
            name: MeasuredValue::Unknown,
            architecture: MeasuredValue::Unknown,
            driver_version: MeasuredValue::Unknown,
        };
        let effective = EffectiveParameters {
            backend: BackendId::Cuda,
            workgroup: policy.workgroup,
            block: policy.block,
            tile: policy.tile,
            vector_width: policy.vector_width,
            thread_count: policy.thread_count,
            precision: Precision::F16,
            draft_quality: QualityTier::Preview,
        };
        let receipt = DispatchReceipt::refused(
            request,
            device,
            FallbackReason::StrictRefused {
                detail: "no device".to_owned(),
            },
            effective,
        );
        receipt.validate().unwrap();
        receipt.validate_against_request(&sample_strict_request()).unwrap();

        let mut lying = receipt.clone();
        lying.transfers.host_to_device_bytes = 1;
        assert!(lying.validate().is_err());

        let mut overclaiming = receipt.clone();
        overclaiming.correctness.status = EvidenceStatus::ParityOk;
        assert!(overclaiming.validate().is_err());

        // Zero cost is an invariant: a hand-built Refused receipt that claims
        // device or transfer time must not validate.
        let mut kernel_time = receipt.clone();
        kernel_time.elapsed.kernel_us = MeasuredValue::Known(999_999);
        assert!(kernel_time.validate().is_err());

        let mut transfer_time = receipt.clone();
        transfer_time.elapsed.transfer_us = MeasuredValue::Known(999);
        assert!(transfer_time.validate().is_err());

        // An explicitly measured zero is consistent with a refusal.
        let mut zero_is_known = receipt.clone();
        zero_is_known.elapsed.kernel_us = MeasuredValue::Known(0);
        zero_is_known.elapsed.transfer_us = MeasuredValue::Known(0);
        zero_is_known.validate().unwrap();

        let mut silent = receipt;
        silent.fallback_reason = None;
        assert!(silent.validate().is_err());
    }

    #[test]
    fn hardware_sharing_is_off_by_default() {
        let policy = HardwareSharingPolicy::default();
        assert!(!policy.authorizes_upload());
        assert!(!policy.permits(ShareableField::BackendFamily));
        assert!(!policy.permits(ShareableField::CapabilityLimits));

        let granted = HardwareSharingPolicy {
            consent: SharingConsent::Granted,
            ..HardwareSharingPolicy::local_only()
        };
        assert!(granted.authorizes_upload());
        assert!(granted.permits(ShareableField::BackendFamily));
        assert!(granted.permits(ShareableField::CapabilityLimits));
        assert!(granted.permits(ShareableField::MemoryTotals));
        assert!(granted.permits(ShareableField::EvidenceLevel));
        assert!(!granted.permits(ShareableField::DeviceModel));
        assert!(!granted.permits(ShareableField::DriverVersion));
        assert!(!granted.permits(ShareableField::OsVersion));
        assert!(!granted.permits(ShareableField::DeviceSerial));
        assert!(!granted.permits(ShareableField::MachineIdentifier));
        assert!(!granted.permits(ShareableField::LocalPath));
        assert!(!granted.permits(ShareableField::PhotoContent));
        assert!(!granted.permits(ShareableField::FileName));

        let full = HardwareSharingPolicy {
            consent: SharingConsent::Granted,
            include_device_model: true,
            include_driver_version: true,
            include_os_version: true,
        };
        assert!(full.permits(ShareableField::DeviceModel));
        assert!(full.permits(ShareableField::DriverVersion));
        assert!(full.permits(ShareableField::OsVersion));
        assert!(!full.permits(ShareableField::DeviceSerial));

        let denied = HardwareSharingPolicy {
            consent: SharingConsent::Denied,
            ..full
        };
        assert!(!denied.authorizes_upload());
        assert!(!denied.permits(ShareableField::DeviceModel));
    }

    #[test]
    fn registry_entry_redacts_identifiers() {
        let entry = HardwareRegistryEntry {
            contract_version: CONTRACT_VERSION.to_owned(),
            backend: BackendId::Cuda,
            precision: Precision::F16,
            device_index: 0,
            device_model: MeasuredValue::Known("NVIDIA GeForce RTX 4090".to_owned()),
            driver_version: MeasuredValue::Known("551.00".to_owned()),
            os_version: MeasuredValue::Known("Windows 11".to_owned()),
            limits: limits(),
            memory: MemoryCapabilities {
                ram_bytes: MeasuredValue::Known(64 * 1024 * 1024 * 1024),
                vram_bytes: MeasuredValue::Known(24 * 1024 * 1024 * 1024),
                uma_shared_pool: false,
                total_addressable_bytes: MeasuredValue::Unknown,
            },
            evidence: EvidenceStatus::ParityOk,
        };
        entry.validate().unwrap();

        let local = entry.redacted_for(&HardwareSharingPolicy::default());
        assert!(local.device_model.is_unknown());
        assert!(local.driver_version.is_unknown());
        assert!(local.os_version.is_unknown());
        assert_eq!(local.backend, BackendId::Cuda);
        local.validate().unwrap();

        let full = HardwareSharingPolicy {
            consent: SharingConsent::Granted,
            include_device_model: true,
            include_driver_version: true,
            include_os_version: true,
        };
        let shared = entry.redacted_for(&full);
        assert_eq!(
            shared.device_model.value().map(String::as_str),
            Some("NVIDIA GeForce RTX 4090")
        );

        let mut poisoned = entry.clone();
        poisoned.device_model =
            MeasuredValue::Known("C:\\Program Files\\GPU\\icd.json".to_owned());
        assert!(poisoned.validate().is_err());
        let redacted = poisoned.redacted_for(&full);
        assert!(redacted.device_model.is_unknown());

        let mut serial = entry;
        serial.driver_version = MeasuredValue::Known("serial_number=ABC123".to_owned());
        assert!(serial.validate().is_err());
    }

    #[test]
    fn private_text_detection_covers_paths_serials_accounts_env() {
        assert_eq!(
            looks_private_text("C:\\Users\\alice\\Pictures\\a.NEF"),
            Some(PrivateTextKind::LocalPath)
        );
        assert_eq!(
            looks_private_text("/home/alice/photo.raw"),
            Some(PrivateTextKind::LocalPath)
        );
        assert_eq!(
            looks_private_text("device_serial=XYZ"),
            Some(PrivateTextKind::DeviceSerial)
        );
        assert_eq!(
            looks_private_text("username: alice"),
            Some(PrivateTextKind::AccountIdentifier)
        );
        assert_eq!(
            looks_private_text("%USERPROFILE%\\x"),
            Some(PrivateTextKind::EnvironmentReference)
        );
        assert_eq!(looks_private_text("NVIDIA GeForce RTX 4090"), None);
        assert_eq!(looks_private_text("551.00"), None);
        assert_eq!(redact_private_text("C:\\x"), REDACTED_TEXT);
        assert_eq!(redact_private_text("Windows 11"), "Windows 11");
    }
}

// ---------------------------------------------------------------------------
// E01/E03 tests: envelope completeness and strict candidate lifecycle
// ---------------------------------------------------------------------------

#[cfg(test)]
mod e01_e03_tests {
    use super::*;

    fn nz_hash(byte: u8) -> String {
        (0..32).map(|_| format!("{byte:02x}")).collect::<Vec<_>>().join("")
    }

    fn gate() -> CorrectnessGate {
        CorrectnessGate {
            minimum_evidence: EvidenceStatus::ParityOk,
            require_reference: true,
            max_abs_error: MeasuredValue::Known(1.0),
            min_psnr_db: MeasuredValue::Unknown,
        }
    }

    fn descriptor() -> StrictCandidateDescriptor {
        let mut params = Vec::new();
        for name in ["workgroup_x", "workgroup_y", "block_size", "tile_rows", "thread_count"] {
            params.push(ParamRange::DiscreteU32 {
                name: name.to_owned(),
                values: vec![1, 4, 8, 16],
            });
        }
        StrictCandidateDescriptor {
            registration: CandidateRegistration {
                id: "raw.color.v1".to_owned(),
                algorithm_id: "raw_base_color".to_owned(),
                backend: BackendId::Cuda,
                kernel_entry: "raw_base_color_f32".to_owned(),
                precision: Precision::F32,
                params,
                max_shared_memory_bytes: 16 * 1024,
                max_threads_per_group: 256,
                evidence: EvidenceStatus::ParityOk,
            },
            implementation_hash: nz_hash(0xab),
            execution_entry: "aurora::raw::base_color::dispatch_cuda".to_owned(),
            correctness_gate: gate(),
            resource_constraints: ResourceBudget::conservative_mobile(),
            acceleration: AdapterAcceleration::Hardware,
        }
    }

    fn request() -> StrictExecutionRequest {
        StrictExecutionRequest {
            contract_version: CONTRACT_VERSION.to_owned(),
            policy_version: "strict.1".to_owned(),
            candidate_id: "raw.color.v1".to_owned(),
            algorithm_id: "raw_base_color".to_owned(),
            backend: BackendId::Cuda,
            device_index: 0,
            precision: Precision::F32,
            tuning: TuningParameters {
                workgroup_x: 8,
                workgroup_y: 8,
                block_size: 4,
                tile_rows: 16,
                thread_count: 4,
            },
            input: InputSize {
                width: 64,
                height: 64,
                channels: 4,
                bytes_per_sample: 1,
            },
            timeout_ms: MeasuredValue::Unknown,
        }
    }

    fn evidence() -> StrictOutputEvidence {
        StrictOutputEvidence {
            correctness: CorrectnessEvidence {
                status: EvidenceStatus::ParityOk,
                reference: MeasuredValue::Known("cpu.reference".to_owned()),
                max_abs_error: MeasuredValue::Known(0.5),
                psnr_db: MeasuredValue::Unknown,
                compared_samples: MeasuredValue::Known(4096),
            },
            acceleration: AdapterAcceleration::Hardware,
            status: ExecutionStatus::Completed,
        }
    }

    fn receipt() -> DispatchReceipt {
        let req = request();
        DispatchReceipt {
            contract_version: CONTRACT_VERSION.to_owned(),
            request: DispatchRequest {
                policy_version: req.policy_version.clone(),
                algorithm_id: req.algorithm_id.clone(),
                requested_backend: req.backend,
                parameters: RequestedParameters {
                    workgroup: WorkgroupSize { x: 8, y: 8, z: 1 },
                    block: WorkgroupSize { x: 8, y: 8, z: 1 },
                    tile: TileGeometry { width: 64, height: 16, overlap_px: 0 },
                    vector_width: 4,
                    thread_count: 4,
                },
            },
            effective: EffectiveParameters {
                backend: BackendId::Cuda,
                workgroup: WorkgroupSize { x: 8, y: 8, z: 1 },
                block: WorkgroupSize { x: 8, y: 8, z: 1 },
                tile: TileGeometry { width: 64, height: 16, overlap_px: 0 },
                vector_width: 4,
                thread_count: 4,
                precision: Precision::F32,
                draft_quality: QualityTier::Final,
            },
            requested_backend: BackendId::Cuda,
            actual_backend: BackendId::Cuda,
            device: DeviceIdentity {
                backend: BackendId::Cuda,
                device_index: 0,
                name: MeasuredValue::Unknown,
                architecture: MeasuredValue::Unknown,
                driver_version: MeasuredValue::Unknown,
            },
            status: ExecutionStatus::Completed,
            transfers: TransferVolume { host_to_device_bytes: 16, device_to_host_bytes: 16 },
            elapsed: ElapsedTime {
                total_output_us: 100,
                kernel_us: MeasuredValue::Known(50),
                transfer_us: MeasuredValue::Unknown,
            },
            resources: ResourceUsage {
                peak_ram_bytes: MeasuredValue::Unknown,
                peak_vram_bytes: MeasuredValue::Unknown,
                peak_tensor_arena_bytes: MeasuredValue::Unknown,
                cpu_workers: MeasuredValue::Unknown,
                gpu_in_flight: MeasuredValue::Unknown,
            },
            fallback_reason: None,
            correctness: evidence().correctness,
        }
    }

    #[test]
    fn envelopes_reject_inconsistent_reported_relationships() {
        let mut memory = MemoryCapabilities {
            ram_bytes: MeasuredValue::Known(64),
            vram_bytes: MeasuredValue::Unknown,
            uma_shared_pool: false,
            total_addressable_bytes: MeasuredValue::Known(32),
        };
        assert!(memory.validate_relationships().is_err());
        memory.total_addressable_bytes = MeasuredValue::Unknown;
        assert!(memory.validate_relationships().is_ok());

        let mut pressure = PressureMemory {
            available_bytes: MeasuredValue::Unknown,
            ram_used_bytes: MeasuredValue::Known(20),
            ram_total_bytes: MeasuredValue::Known(16),
            vram_used_bytes: MeasuredValue::Unknown,
            vram_total_bytes: MeasuredValue::Unknown,
            uma_shared_pool: false,
        };
        assert!(pressure.validate_relationships().is_err());
        pressure.ram_total_bytes = MeasuredValue::Known(32);
        assert!(pressure.validate_relationships().is_ok());
    }

    #[test]
    fn dispatch_envelopes_validate_identity_and_geometry() {
        let mut request = DispatchRequest {
            policy_version: "p.1".to_owned(),
            algorithm_id: "algorithm".to_owned(),
            requested_backend: BackendId::Unknown,
            parameters: RequestedParameters {
                workgroup: WorkgroupSize { x: 8, y: 8, z: 1 },
                block: WorkgroupSize { x: 8, y: 8, z: 1 },
                tile: TileGeometry { width: 64, height: 64, overlap_px: 0 },
                vector_width: 1,
                thread_count: 1,
            },
        };
        assert!(request.validate().is_err());
        request.requested_backend = BackendId::Cuda;
        assert!(request.validate().is_ok());
        request.parameters.workgroup.x = 0;
        assert!(request.validate().is_err());

        let mut receipt = receipt();
        assert!(receipt.validate().is_ok());
        receipt.device.backend = BackendId::Unknown;
        assert!(receipt.validate().is_err());
    }

    #[test]
    fn strict_candidates_carry_executable_identity_and_gate() {
        let mut descriptor = descriptor();
        descriptor.validate().unwrap();
        let req = request();
        descriptor.matches_request(&req).unwrap();
        descriptor.require_hardware().unwrap();

        let mut bad = descriptor.clone();
        bad.implementation_hash = "ABC".to_owned();
        assert!(bad.validate().is_err());
        let mut path = descriptor.clone();
        path.execution_entry = "C:\\kernels\\x".to_owned();
        assert!(path.validate().is_err());
        let mut other = descriptor.clone();
        other.registration.id = "other".to_owned();
        assert!(other.matches_request(&req).is_err());
        let mut soft = descriptor.clone();
        soft.acceleration = AdapterAcceleration::Software;
        assert!(soft.require_hardware().is_err());

        let mut registry = StrictCandidateRegistry::new();
        registry.candidates.push(descriptor.clone());
        registry.validate().unwrap();
        registry.candidates.push(descriptor);
        assert!(registry.validate().is_err());
        assert_eq!(registry.for_algorithm("raw_base_color").len(), 2);
    }

    #[test]
    fn lifecycle_advances_only_forward_and_terminal_states_are_sticky() {
        let mut lifecycle = StrictLifecycle::begin("raw.color.v1");
        assert_eq!(lifecycle.phase, LifecyclePhase::Enumerated);
        lifecycle.advance(LifecyclePhase::ParametersValidated).unwrap();
        assert!(lifecycle.advance(LifecyclePhase::ReceiptCollected).is_err());
        for phase in [
            LifecyclePhase::ResourcesEstimated,
            LifecyclePhase::ResourcesAcquired,
            LifecyclePhase::Executing,
            LifecyclePhase::AwaitingOutput,
            LifecyclePhase::OutputValidated,
            LifecyclePhase::ReceiptCollected,
            LifecyclePhase::ResourcesReleased,
        ] {
            lifecycle.advance(phase).unwrap();
        }
        assert!(lifecycle.phase.is_terminal());
        assert!(lifecycle.cancel().is_err());
        assert!(lifecycle.advance(LifecyclePhase::Enumerated).is_err());
        assert_eq!(lifecycle.history.len(), 9);
    }

    #[test]
    fn strict_receipt_validation_refuses_fallback_and_software_adapter() {
        let descriptor = descriptor();
        let req = request();
        let rec = receipt();
        let out = evidence();
        validate_strict_lifecycle_receipt(&rec, &req, &descriptor, &out).unwrap();

        let mut fallback = rec.clone();
        fallback.fallback_reason = Some(FallbackReason::Unavailable {
            detail: "software fallback".to_owned(),
        });
        assert!(matches!(
            validate_strict_lifecycle_receipt(&fallback, &req, &descriptor, &out),
            Err(LifecycleError::ReceiptMismatch(_))
        ));

        let mut software = out.clone();
        software.acceleration = AdapterAcceleration::Software;
        assert!(matches!(
            validate_strict_lifecycle_receipt(&rec, &req, &descriptor, &software),
            Err(LifecycleError::SoftwareAdapterAsHardware(_))
        ));

        let mut missing = out.clone();
        missing.acceleration = AdapterAcceleration::Unknown;
        assert!(matches!(
            validate_strict_lifecycle_receipt(&rec, &req, &descriptor, &missing),
            Err(LifecycleError::InadmissibleAdapter(_))
        ));

        let mut weak = out.clone();
        weak.correctness.max_abs_error = MeasuredValue::Known(100.0);
        assert!(matches!(
            validate_strict_lifecycle_receipt(&rec, &req, &descriptor, &weak),
            Err(LifecycleError::OutputRejected(_))
        ));

        let estimate = ResourceEstimate {
            host_bytes: 1024,
            device_bytes: 4096,
            cpu_workers: 1,
            gpu_in_flight: 1,
            ready_deadline_ms: MeasuredValue::Unknown,
        };
        estimate.validate().unwrap();
        let budget = ResourceBudget::conservative_mobile();
        let mut snapshot = ResourceBudgetSnapshot::minimal();
        snapshot.tensor_arena_bytes = 4096;
        snapshot.gpu_buffer_pool_bytes = 8192;
        snapshot.cpu_workers = 2;
        snapshot.gpu_in_flight = 2;
        assert!(estimate.fits(&budget, &snapshot));
        assert!(!estimate.fits(&budget, &ResourceBudgetSnapshot::minimal()));
    }
    #[test]
    fn resource_budget_tightens_and_admits_candidate_geometry() {
        let mobile = ResourceBudget::conservative_mobile();
        let desktop = ResourceBudget::desktop_default();
        let tightened = desktop.tightened(&mobile);
        assert_eq!(tightened.max_threads_per_group, 256);
        assert_eq!(tightened.max_concurrent_dispatches, 2);
        assert_eq!(tightened.max_shared_memory_bytes, 16 * 1024);

        // The descriptor's registration fits the mobile preset.
        let candidate = descriptor().registration;
        assert!(mobile.admits_candidate(&candidate));
        let tiny = ResourceBudget {
            max_shared_memory_bytes: 1,
            max_threads_per_group: 1,
            ..mobile
        };
        assert!(!tiny.admits_candidate(&candidate));
    }


}
