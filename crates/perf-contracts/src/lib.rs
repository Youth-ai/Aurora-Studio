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
    Fp8E4M3,
    /// 8-bit float, E5M2.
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
    OpenCl,
    /// NPU / vendor AI accelerator.
    Npu,
    /// Backend not reported.
    Unknown,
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
/// These mirror the repository's capability ladder. A lower level never
/// implies a higher one, and `Unverified` is never a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceStatus {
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
    /// Wired into production and measured.
    PerfOk,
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
        self.cpu.topology.validate()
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

    /// Validate version plus utilisation ranges.
    pub fn validate(&self) -> Result<(), ContractError> {
        self.validate_version()?;
        self.utilization.validate()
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

    /// Validate version, input geometry and algorithm identity.
    pub fn validate(&self) -> Result<(), ContractError> {
        self.validate_version()?;
        if self.algorithm_id.trim().is_empty() {
            return Err(ContractError::InvalidField {
                field: "algorithm_id",
                detail: "must not be empty".to_owned(),
            });
        }
        self.input.total_bytes()?;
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
        Ok(())
    }

    /// Ordered execution candidates: the requested backend first, then the
    /// explicit candidates, deduplicated, and never empty.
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

impl_current_version!(DispatchRequest);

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
    pub fn validate(&self) -> Result<(), ContractError> {
        self.validate_version()?;
        self.transfers.total_bytes()?;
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
