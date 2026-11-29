//! Shared AutoTune interface, candidate registry types, execution policy, and
//! verification status vocabulary (`DESIGNED` -> `PERF_OK`) for all compute
//! and AI inference backends.
//!
//! This module does **not** implement the AutoTune search engine itself; it
//! exposes bounded parameter spaces, strict vs. fallback dispatch rules,
//! resource budgets, timing receipts, and hardware probe records so the
//! standalone AutoTune subsystem and capability matrix consume a uniform ABI.

use std::fmt;

use crate::device::{Backend, Precision};

/// Verification ladder mandated by the platform adaptation specification.
/// Each level must be backed by real evidence; skipped tests or CPU fallbacks
/// must never be promoted to a higher hardware status.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VerificationStatus {
    Unsupported,
    Unverified,
    Designed,
    Implemented,
    Compiled,
    SyntheticOk,
    DeviceOk,
    ParityOk,
    PhotoOk,
    ProductionWired,
    PerfOk,
}

impl VerificationStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unsupported => "UNSUPPORTED",
            Self::Unverified => "UNVERIFIED",
            Self::Designed => "DESIGNED",
            Self::Implemented => "IMPLEMENTED",
            Self::Compiled => "COMPILED",
            Self::SyntheticOk => "SYNTHETIC_OK",
            Self::DeviceOk => "DEVICE_OK",
            Self::ParityOk => "PARITY_OK",
            Self::PhotoOk => "PHOTO_OK",
            Self::ProductionWired => "PRODUCTION_WIRED",
            Self::PerfOk => "PERF_OK",
        }
    }
}

impl fmt::Display for VerificationStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Strictness policy for candidate dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExecutionMode {
    /// Fail explicitly if the requested backend/candidate cannot execute.
    Strict,
    /// Allow controlled fallback to another verified backend and record why.
    AutoFallback,
}

/// Bounded tunable parameter exposed by a backend candidate to AutoTune.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParamBound {
    U32Range {
        name: &'static str,
        min: u32,
        max: u32,
        step: u32,
    },
    DiscreteU32 {
        name: &'static str,
        values: &'static [u32],
    },
    BoolFlag {
        name: &'static str,
    },
    EnumChoice {
        name: &'static str,
        choices: &'static [&'static str],
    },
}

impl ParamBound {
    pub const fn name(&self) -> &'static str {
        match self {
            Self::U32Range { name, .. }
            | Self::DiscreteU32 { name, .. }
            | Self::BoolFlag { name }
            | Self::EnumChoice { name, .. } => name,
        }
    }

    /// Validates that an integer parameter falls within declared bounds.
    pub fn accepts_u32(&self, value: u32) -> bool {
        match self {
            Self::U32Range { min, max, step, .. } => {
                value >= *min && value <= *max && (*step == 0 || (value - *min) % *step == 0)
            }
            Self::DiscreteU32 { values, .. } => values.contains(&value),
            Self::BoolFlag { .. } => value <= 1,
            Self::EnumChoice { choices, .. } => (value as usize) < choices.len(),
        }
    }
}

/// Resource limits enforced on candidate execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceBudget {
    pub max_vram_bytes: u64,
    pub max_staging_bytes: u64,
    pub max_shared_mem_bytes: u32,
    pub max_threads_per_group: u32,
    pub max_concurrent_dispatches: u32,
}

impl ResourceBudget {
    pub const fn conservative_mobile() -> Self {
        Self {
            max_vram_bytes: 512 * 1024 * 1024,
            max_staging_bytes: 64 * 1024 * 1024,
            max_shared_mem_bytes: 16 * 1024,
            max_threads_per_group: 256,
            max_concurrent_dispatches: 2,
        }
    }

    pub const fn desktop_default() -> Self {
        Self {
            max_vram_bytes: 2048 * 1024 * 1024,
            max_staging_bytes: 256 * 1024 * 1024,
            max_shared_mem_bytes: 48 * 1024,
            max_threads_per_group: 1024,
            max_concurrent_dispatches: 8,
        }
    }
}

/// Static descriptor of one tunable kernel/operator candidate variant.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateSpec {
    pub id: &'static str,
    pub algorithm_id: &'static str,
    pub backend: Backend,
    pub kernel_entry: &'static str,
    pub precision: Precision,
    pub params: &'static [ParamBound],
    pub max_shared_mem_bytes: u32,
    pub max_threads_per_group: u32,
    pub status: VerificationStatus,
}

impl CandidateSpec {
    /// Checks whether this candidate fits inside the given hardware budget.
    pub const fn fits_budget(&self, budget: &ResourceBudget) -> bool {
        self.max_shared_mem_bytes <= budget.max_shared_mem_bytes
            && self.max_threads_per_group <= budget.max_threads_per_group
    }
}

/// Fine-grained execution timing and data movement telemetry for one dispatch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BackendTiming {
    pub queue_submit_ns: u64,
    pub device_exec_ns: u64,
    pub wall_ns: u64,
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
}

/// Detailed hardware capability probe exported for capability/hardware matrices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterProbeRecord {
    pub backend: Backend,
    pub platform: &'static str,
    pub device_name: String,
    pub driver_version: String,
    pub api_version: String,
    pub driver_ready: bool,
    pub supports_fp32: bool,
    pub supports_fp16: bool,
    pub supports_int8: bool,
    pub supports_subgroup: bool,
    pub max_workgroup_size: [u32; 3],
    pub max_shared_mem_bytes: u32,
    pub vram_bytes: u64,
    pub status: VerificationStatus,
    pub notes: String,
}

/// Percentile summary computed over warm benchmark samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimingSummary {
    pub samples: usize,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
}

impl TimingSummary {
    pub fn from_nanos(samples_ns: &[u64]) -> Option<Self> {
        if samples_ns.is_empty() {
            return None;
        }
        let mut sorted: Vec<u64> = samples_ns.to_vec();
        sorted.sort_unstable();
        let pct = |p: f64| -> f64 {
            let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
            sorted[idx.min(sorted.len() - 1)] as f64 / 1_000_000.0
        };
        Some(Self {
            samples: sorted.len(),
            p50_ms: pct(0.50),
            p95_ms: pct(0.95),
            p99_ms: pct(0.99),
            min_ms: sorted[0] as f64 / 1_000_000.0,
            max_ms: sorted[sorted.len() - 1] as f64 / 1_000_000.0,
        })
    }
}

// ---------------------------------------------------------------------------
// Stable contract identifiers (bridge to aurora-performance-contracts)
// ---------------------------------------------------------------------------
//
// The contract crate is dependency-free and this crate must stay free of a
// dependency on it, so the bridge is a stable string vocabulary. Each function
// below returns exactly the serde identifier of the matching contract type
// (`BackendId`, `Precision`, `FallbackMode`, `EvidenceStatus`); the contract
// crate parses the same strings with `from_stable_str` / `from_verification_status`.

/// Backend identifier shared with the AAPE `BackendId` contract.
pub const fn contract_backend_id(backend: Backend) -> &'static str {
    backend.as_str()
}

/// Precision identifier shared with the AAPE `Precision` contract.
pub const fn contract_precision_id(precision: Precision) -> &'static str {
    match precision {
        Precision::Fp32 => "f32",
        Precision::Fp16 => "f16",
    }
}

/// Parse a contract precision identifier.
pub fn contract_precision_from_id(value: &str) -> Option<Precision> {
    match value.trim().to_ascii_lowercase().as_str() {
        "f32" | "fp32" | "float32" => Some(Precision::Fp32),
        "f16" | "fp16" | "float16" | "half" => Some(Precision::Fp16),
        _ => None,
    }
}

/// Fallback-mode identifier shared with the AAPE `FallbackMode` contract.
pub const fn contract_fallback_id(mode: ExecutionMode) -> &'static str {
    match mode {
        ExecutionMode::Strict => "strict",
        ExecutionMode::AutoFallback => "auto_fallback",
    }
}

/// Parse a contract fallback-mode identifier. An unknown string is never
/// treated as strict.
pub fn contract_fallback_from_id(value: &str) -> Option<ExecutionMode> {
    match value.trim().to_ascii_lowercase().as_str() {
        "strict" => Some(ExecutionMode::Strict),
        "auto_fallback" | "autofallback" | "auto" => Some(ExecutionMode::AutoFallback),
        _ => None,
    }
}

/// Evidence identifier shared with the AAPE `EvidenceStatus` contract. The two
/// ladders are one-to-one, so no level is promoted or dropped.
pub const fn contract_evidence_id(status: VerificationStatus) -> &'static str {
    match status {
        VerificationStatus::Unsupported => "unsupported",
        VerificationStatus::Unverified => "unverified",
        VerificationStatus::Designed => "designed",
        VerificationStatus::Implemented => "implemented",
        VerificationStatus::Compiled => "compiled",
        VerificationStatus::SyntheticOk => "synthetic_ok",
        VerificationStatus::DeviceOk => "device_ok",
        VerificationStatus::ParityOk => "parity_ok",
        VerificationStatus::PhotoOk => "photo_ok",
        VerificationStatus::ProductionWired => "production_wired",
        VerificationStatus::PerfOk => "perf_ok",
    }
}

/// Parse a contract evidence identifier (lowercase or the uppercase portrait
/// spelling).
pub fn contract_evidence_from_id(value: &str) -> Option<VerificationStatus> {
    match value.trim().to_ascii_uppercase().as_str() {
        "UNSUPPORTED" => Some(VerificationStatus::Unsupported),
        "UNVERIFIED" => Some(VerificationStatus::Unverified),
        "DESIGNED" => Some(VerificationStatus::Designed),
        "IMPLEMENTED" => Some(VerificationStatus::Implemented),
        "COMPILED" => Some(VerificationStatus::Compiled),
        "SYNTHETIC_OK" => Some(VerificationStatus::SyntheticOk),
        "DEVICE_OK" => Some(VerificationStatus::DeviceOk),
        "PARITY_OK" => Some(VerificationStatus::ParityOk),
        "PHOTO_OK" => Some(VerificationStatus::PhotoOk),
        "PRODUCTION_WIRED" => Some(VerificationStatus::ProductionWired),
        "PERF_OK" => Some(VerificationStatus::PerfOk),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Strict parameter validation
// ---------------------------------------------------------------------------

/// Why one supplied tuning value is not legal for a candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamRefusal {
    /// The candidate does not declare this parameter at all.
    NotDeclared { name: &'static str },
    /// A `U32Range` value is outside `min..=max` or off the step grid.
    OutOfRange {
        name: &'static str,
        value: u32,
        min: u32,
        max: u32,
        step: u32,
    },
    /// A `DiscreteU32` value is not in the declared set.
    NotInSet {
        name: &'static str,
        value: u32,
        allowed: usize,
    },
    /// A `BoolFlag` received something other than `0` or `1`.
    NotBoolean { name: &'static str, value: u32 },
    /// An `EnumChoice` index is outside the declared choices.
    ChoiceOutOfRange {
        name: &'static str,
        value: u32,
        choices: usize,
    },
    /// The workgroup asks for more threads than the candidate allows.
    TooManyThreads { candidate: &'static str, threads: u32, allowed: u32 },
}

impl fmt::Display for ParamRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotDeclared { name } => {
                write!(f, "candidate does not declare parameter {name}")
            }
            Self::OutOfRange {
                name,
                value,
                min,
                max,
                step,
            } => write!(
                f,
                "{name}={value} outside {min}..={max} step {step}"
            ),
            Self::NotInSet {
                name,
                value,
                allowed,
            } => write!(f, "{name}={value} not one of {allowed} accepted values"),
            Self::NotBoolean { name, value } => write!(f, "{name}={value} is not 0 or 1"),
            Self::ChoiceOutOfRange {
                name,
                value,
                choices,
            } => write!(f, "{name}={value} outside {choices} choices"),
            Self::TooManyThreads {
                candidate,
                threads,
                allowed,
            } => write!(
                f,
                "candidate {candidate} allows {allowed} threads per workgroup, got {threads}"
            ),
        }
    }
}

impl std::error::Error for ParamRefusal {}

impl ParamBound {
    /// Stable range-kind identifier shared with the AAPE `ParamRange` contract
    /// (`u32_range`, `discrete_u32`, `bool_flag`, `enum_choice`).
    pub const fn contract_kind(&self) -> &'static str {
        match self {
            Self::U32Range { .. } => "u32_range",
            Self::DiscreteU32 { .. } => "discrete_u32",
            Self::BoolFlag { .. } => "bool_flag",
            Self::EnumChoice { .. } => "enum_choice",
        }
    }

    /// Reject a declaration that cannot describe a legal parameter space.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.name().trim().is_empty() {
            return Err("parameter name must not be empty");
        }
        match self {
            Self::U32Range {
                min, max, step, ..
            } => {
                if min > max {
                    return Err("u32_range declares min above max");
                }
                if *step > 0 && *max - *min < *step {
                    return Err("u32_range step exceeds the declared span");
                }
            }
            Self::DiscreteU32 { values, .. } => {
                if values.is_empty() {
                    return Err("discrete_u32 declares no values");
                }
                for (index, value) in values.iter().enumerate() {
                    if values[..index].contains(value) {
                        return Err("discrete_u32 repeats a value");
                    }
                }
            }
            Self::BoolFlag { .. } => {}
            Self::EnumChoice { choices, .. } => {
                if choices.is_empty() {
                    return Err("enum_choice declares no choices");
                }
                for (index, choice) in choices.iter().enumerate() {
                    if choice.trim().is_empty() {
                        return Err("enum_choice has an empty choice");
                    }
                    if choices[..index].contains(choice) {
                        return Err("enum_choice repeats a choice");
                    }
                }
            }
        }
        Ok(())
    }

    /// Strict numeric validation with a typed refusal reason.
    ///
    /// Unlike [`Self::accepts_u32`] this reports *why* a value was rejected, so
    /// Dot can log a decision instead of guessing.
    pub fn check_u32(&self, value: u32) -> Result<(), ParamRefusal> {
        match self {
            Self::U32Range {
                name,
                min,
                max,
                step,
            } => {
                let on_grid = *step == 0 || (value >= *min && (value - *min) % *step == 0);
                if value < *min || value > *max || !on_grid {
                    return Err(ParamRefusal::OutOfRange {
                        name: *name,
                        value,
                        min: *min,
                        max: *max,
                        step: *step,
                    });
                }
                Ok(())
            }
            Self::DiscreteU32 { name, values } => {
                if values.contains(&value) {
                    Ok(())
                } else {
                    Err(ParamRefusal::NotInSet {
                        name: *name,
                        value,
                        allowed: values.len(),
                    })
                }
            }
            Self::BoolFlag { name } => {
                if value <= 1 {
                    Ok(())
                } else {
                    Err(ParamRefusal::NotBoolean { name: *name, value })
                }
            }
            Self::EnumChoice { name, choices } => {
                if (value as usize) < choices.len() {
                    Ok(())
                } else {
                    Err(ParamRefusal::ChoiceOutOfRange {
                        name: *name,
                        value,
                        choices: choices.len(),
                    })
                }
            }
        }
    }

    /// First legal value, for callers that need a starting point.
    pub fn default_u32(&self) -> Option<u32> {
        match self {
            Self::U32Range { min, .. } => Some(*min),
            Self::DiscreteU32 { values, .. } => {
                if values.is_empty() {
                    None
                } else {
                    Some(values[0])
                }
            }
            Self::BoolFlag { .. } => Some(0),
            Self::EnumChoice { choices, .. } => {
                if choices.is_empty() {
                    None
                } else {
                    Some(0)
                }
            }
        }
    }
}

impl ResourceBudget {
    /// Reject a budget that cannot admit anything.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.max_threads_per_group == 0 {
            return Err("max_threads_per_group must be greater than zero");
        }
        if self.max_concurrent_dispatches == 0 {
            return Err("max_concurrent_dispatches must be greater than zero");
        }
        if self.max_shared_mem_bytes == 0 {
            return Err("max_shared_mem_bytes must be greater than zero");
        }
        Ok(())
    }

    /// The tighter of two budgets, component by component. Used to apply a
    /// device ceiling without mutating the caller's preset.
    pub const fn tightened(&self, other: &ResourceBudget) -> ResourceBudget {
        ResourceBudget {
            max_vram_bytes: min_u64(self.max_vram_bytes, other.max_vram_bytes),
            max_staging_bytes: min_u64(self.max_staging_bytes, other.max_staging_bytes),
            max_shared_mem_bytes: min_u32(self.max_shared_mem_bytes, other.max_shared_mem_bytes),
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
}

const fn min_u64(a: u64, b: u64) -> u64 {
    if a < b { a } else { b }
}

const fn min_u32(a: u32, b: u32) -> u32 {
    if a < b { a } else { b }
}

impl CandidateSpec {
    /// Validate the registration entry itself: identity, geometry and the
    /// declared parameter space must all be consistent.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.id.trim().is_empty() {
            return Err("candidate id must not be empty");
        }
        if self.algorithm_id.trim().is_empty() {
            return Err("algorithm id must not be empty");
        }
        if self.kernel_entry.trim().is_empty() {
            return Err("kernel entry must not be empty");
        }
        if self.kernel_entry.contains('/') || self.kernel_entry.contains('\\') {
            return Err("kernel entry must be an identifier, not a filesystem path");
        }
        if self.max_threads_per_group == 0 {
            return Err("max_threads_per_group must be greater than zero");
        }
        for (index, param) in self.params.iter().enumerate() {
            param.validate()?;
            if self.params[..index]
                .iter()
                .any(|earlier| earlier.name() == param.name())
            {
                return Err("candidate declares a parameter twice");
            }
        }
        Ok(())
    }

    /// Strict numeric validation of a supplied tuning. Every supplied name
    /// must be declared and every value must be legal for its range.
    pub fn check_parameters(
        &self,
        values: &[(&'static str, u32)],
    ) -> Result<(), ParamRefusal> {
        for (name, value) in values {
            let Some(bound) = self.params.iter().find(|bound| bound.name() == *name) else {
                return Err(ParamRefusal::NotDeclared { name: *name });
            };
            bound.check_u32(*value)?;
        }
        Ok(())
    }

    /// Whether this candidate carries at least the requested evidence.
    /// `Unsupported` never passes, whatever the threshold.
    pub const fn meets_verification(&self, minimum: VerificationStatus) -> bool {
        !matches!(self.status, VerificationStatus::Unsupported)
            && self.status.as_u8() >= minimum.as_u8()
    }
}

impl VerificationStatus {
    const fn as_u8(self) -> u8 {
        match self {
            Self::Unsupported => 0,
            Self::Unverified => 1,
            Self::Designed => 2,
            Self::Implemented => 3,
            Self::Compiled => 4,
            Self::SyntheticOk => 5,
            Self::DeviceOk => 6,
            Self::ParityOk => 7,
            Self::PhotoOk => 8,
            Self::ProductionWired => 9,
            Self::PerfOk => 10,
        }
    }
}

impl ExecutionMode {
    /// Whether substitution is forbidden.
    pub const fn is_strict(self) -> bool {
        matches!(self, Self::Strict)
    }

    /// Whether another candidate may be tried.
    pub const fn allows_fallback(self) -> bool {
        matches!(self, Self::AutoFallback)
    }

    /// Refuse a call that requires strict execution but got a permissive mode.
    pub fn require_strict(self) -> Result<(), &'static str> {
        if self.is_strict() {
            Ok(())
        } else {
            Err("strict execution requires ExecutionMode::Strict")
        }
    }
}

impl BackendTiming {
    /// Total bytes moved, checked.
    pub fn total_transfer_bytes(&self) -> Option<u64> {
        self.h2d_bytes.checked_add(self.d2h_bytes)
    }

    /// Whole-dispatch wall time in microseconds.
    pub fn elapsed_us(&self) -> u64 {
        self.wall_ns / 1_000
    }

    /// Reject a timing record whose parts exceed the wall time it reports.
    /// Zero wall times are accepted only when no part was measured either,
    /// because a zero is then an explicit "not measured", not a claim.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.wall_ns == 0 {
            if self.queue_submit_ns != 0 || self.device_exec_ns != 0 {
                return Err("wall_ns is zero but submit/execution time was measured");
            }
        } else {
            if self.queue_submit_ns > self.wall_ns {
                return Err("queue_submit_ns exceeds wall_ns");
            }
            if self.device_exec_ns > self.wall_ns {
                return Err("device_exec_ns exceeds wall_ns");
            }
        }
        self.total_transfer_bytes()
            .map(|_| ())
            .ok_or("transfer byte counters overflow")
    }
}

impl AdapterProbeRecord {
    /// Validate the record's geometry.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.max_workgroup_size.iter().any(|axis| *axis == 0) {
            return Err("max_workgroup_size must be non-zero on every axis");
        }
        Ok(())
    }

    /// Whether any free-form field looks like a private path, serial, account
    /// or environment reference. Those fields are never necessary for tuning
    /// and must not reach a remote hardware registry.
    pub fn contains_private_identifier(&self) -> bool {
        [
            self.device_name.as_str(),
            self.driver_version.as_str(),
            self.api_version.as_str(),
            self.notes.as_str(),
        ]
        .iter()
        .any(|text| contains_private_identifier(text))
    }

    /// A copy safe to hand to the hardware registry: free-form strings are
    /// replaced when they look private, and the free-form `notes` field is
    /// always dropped (it is diagnostic text, not capability data).
    pub fn redacted_for_sharing(&self) -> Self {
        let mut redacted = self.clone();
        if contains_private_identifier(&redacted.device_name) {
            redacted.device_name = REDACTED_DEVICE_FIELD.to_owned();
        }
        if contains_private_identifier(&redacted.driver_version) {
            redacted.driver_version = REDACTED_DEVICE_FIELD.to_owned();
        }
        if contains_private_identifier(&redacted.api_version) {
            redacted.api_version = REDACTED_DEVICE_FIELD.to_owned();
        }
        redacted.notes = String::new();
        redacted
    }
}

/// Placeholder written in place of a private device string.
pub const REDACTED_DEVICE_FIELD: &str = "[redacted]";

/// Conservative detector for text that must not leave the machine.
///
/// Mirrors the contract crate's `looks_private_text`; kept independent so the
/// portrait crate stays dependency-free.
pub fn contains_private_identifier(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    if has_drive_path(&lower) || lower.starts_with("\\\\") {
        return true;
    }
    const PATH_MARKERS: &[&str] = &[
        "/users/",
        "/home/",
        "/root/",
        "/private/",
        "/volumes/",
        "~/",
        "\\users\\",
        "\\home\\",
    ];
    if PATH_MARKERS.iter().any(|marker| lower.contains(marker)) {
        return true;
    }
    const IDENTITY_MARKERS: &[&str] = &[
        "serial_number",
        "serialnumber",
        "serial_no",
        "serial=",
        "s/n",
        "device_serial",
        "device_uuid",
        "udid",
        "machine_id",
        "machine-id",
        "username",
        "user_name",
        "userprofile",
        "account_name",
        "home_dir",
        "homedir",
    ];
    if IDENTITY_MARKERS.iter().any(|marker| lower.contains(marker)) {
        return true;
    }
    has_env_reference(text)
}

fn has_drive_path(lower: &str) -> bool {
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
    false
}

fn has_env_reference(text: &str) -> bool {
    if let Some(open) = text.find('%') {
        if let Some(close) = text[open + 1..].find('%') {
            if env_name(&text[open + 1..open + 1 + close]) {
                return true;
            }
        }
    }
    if let Some(open) = text.find("${") {
        if let Some(close) = text[open + 2..].find('}') {
            if env_name(&text[open + 2..open + 2 + close]) {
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
            if env_name(&name) {
                return true;
            }
        }
    }
    false
}

fn env_name(name: &str) -> bool {
    let len = name.len();
    if !(2..=64).contains(&len) {
        return false;
    }
    let mut chars = name.chars();
    let first = chars.next().unwrap_or('_');
    (first.is_ascii_uppercase() || first == '_')
        && chars.all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
}

// ---------------------------------------------------------------------------
// Candidate registry
// ---------------------------------------------------------------------------

/// Ordered registry of executable candidates.
///
/// This is a lookup table over statically declared `CandidateSpec` entries. It
/// never ranks, scores or chooses a candidate; that is Dot's job.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CandidateRegistry {
    candidates: Vec<CandidateSpec>,
}

impl CandidateRegistry {
    /// An empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add one candidate. Duplicate ids and invalid entries are refused.
    pub fn register(&mut self, candidate: CandidateSpec) -> Result<(), &'static str> {
        candidate.validate()?;
        if self.get(candidate.id).is_some() {
            return Err("candidate id is already registered");
        }
        self.candidates.push(candidate);
        Ok(())
    }

    /// Add every candidate from an iterator, stopping at the first refusal.
    pub fn register_all(
        &mut self,
        candidates: impl IntoIterator<Item = CandidateSpec>,
    ) -> Result<(), &'static str> {
        for candidate in candidates {
            self.register(candidate)?;
        }
        Ok(())
    }

    /// Look up one candidate by id.
    pub fn get(&self, id: &str) -> Option<&CandidateSpec> {
        self.candidates.iter().find(|candidate| candidate.id == id)
    }

    /// Candidates for one algorithm, in registration order.
    pub fn for_algorithm(&self, algorithm_id: &str) -> Vec<&CandidateSpec> {
        self.candidates
            .iter()
            .filter(|candidate| candidate.algorithm_id == algorithm_id)
            .collect()
    }

    /// Candidates hosted by one backend, in registration order.
    pub fn for_backend(&self, backend: Backend) -> Vec<&CandidateSpec> {
        self.candidates
            .iter()
            .filter(|candidate| candidate.backend == backend)
            .collect()
    }

    /// Candidates at or above an evidence level. `Unsupported` never passes.
    pub fn executable(&self, minimum: VerificationStatus) -> Vec<&CandidateSpec> {
        self.candidates
            .iter()
            .filter(|candidate| candidate.meets_verification(minimum))
            .collect()
    }

    /// Number of registered candidates.
    pub fn len(&self) -> usize {
        self.candidates.len()
    }

    /// Whether the registry is empty.
    pub fn is_empty(&self) -> bool {
        self.candidates.is_empty()
    }

    /// Validate every entry and id uniqueness.
    pub fn validate(&self) -> Result<(), &'static str> {
        for (index, candidate) in self.candidates.iter().enumerate() {
            candidate.validate()?;
            if self.candidates[..index]
                .iter()
                .any(|earlier| earlier.id == candidate.id)
            {
                return Err("candidate id is registered twice");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn param_bounds_validate_ranges_and_discrete_sets() {
        let wg = ParamBound::DiscreteU32 {
            name: "workgroup_x",
            values: &[64, 128, 256],
        };
        assert!(wg.accepts_u32(128));
        assert!(!wg.accepts_u32(96));

        let tile = ParamBound::U32Range {
            name: "tile_size",
            min: 64,
            max: 512,
            step: 64,
        };
        assert!(tile.accepts_u32(256));
        assert!(!tile.accepts_u32(100));
        assert!(!tile.accepts_u32(1024));
    }

    #[test]
    fn timing_summary_percentiles_are_ordered() {
        let s = TimingSummary::from_nanos(&[5_000_000, 1_000_000, 3_000_000, 2_000_000, 4_000_000])
            .unwrap();
        assert_eq!(s.samples, 5);
        assert!((s.min_ms - 1.0).abs() < 1e-6);
        assert!((s.p50_ms - 3.0).abs() < 1e-6);
        assert!((s.max_ms - 5.0).abs() < 1e-6);
    }
}

/// Tests for the Dot-facing execution interface: stable contract identifiers,
/// parameter-range validation, the candidate registry, budgets, receipts and
/// hardware-registry privacy.
#[cfg(test)]
mod dot_interface_tests {
    use super::*;

    fn sample_params() -> &'static [ParamBound] {
        const PARAMS: &[ParamBound] = &[
            ParamBound::U32Range {
                name: "workgroup_x",
                min: 8,
                max: 64,
                step: 8,
            },
            ParamBound::DiscreteU32 {
                name: "tile_rows",
                values: &[16, 32, 64],
            },
            ParamBound::BoolFlag {
                name: "use_shared",
            },
            ParamBound::EnumChoice {
                name: "memory_strategy",
                choices: &["usm_shared", "usm_device"],
            },
        ];
        PARAMS
    }

    fn sample_spec() -> CandidateSpec {
        CandidateSpec {
            id: "test.cuda",
            algorithm_id: "pixel_stage_fusion",
            backend: Backend::Cuda,
            kernel_entry: "pixel_fusion",
            precision: Precision::Fp16,
            params: sample_params(),
            max_shared_mem_bytes: 48 * 1024,
            max_threads_per_group: 1024,
            status: VerificationStatus::ParityOk,
        }
    }

    fn sample_probe() -> AdapterProbeRecord {
        AdapterProbeRecord {
            backend: Backend::Cuda,
            platform: "windows",
            device_name: "NVIDIA GeForce RTX 4090".to_owned(),
            driver_version: "551.00".to_owned(),
            api_version: "12.4".to_owned(),
            driver_ready: true,
            supports_fp32: true,
            supports_fp16: true,
            supports_int8: false,
            supports_subgroup: true,
            max_workgroup_size: [1024, 1024, 64],
            max_shared_mem_bytes: 48 * 1024,
            vram_bytes: 24 * 1024 * 1024 * 1024,
            status: VerificationStatus::DeviceOk,
            notes: String::new(),
        }
    }

    #[test]
    fn contract_ids_match_the_aape_vocabulary() {
        for (backend, id) in [
            (Backend::Cpu, "cpu"),
            (Backend::Cuda, "cuda"),
            (Backend::Metal, "metal"),
            (Backend::Vulkan, "vulkan"),
            (Backend::Dx12, "dx12"),
            (Backend::Hip, "hip"),
            (Backend::Sycl, "sycl"),
            (Backend::OpenCl, "opencl"),
            (Backend::Npu, "npu"),
        ] {
            assert_eq!(contract_backend_id(backend), id);
        }

        assert_eq!(contract_precision_id(Precision::Fp32), "f32");
        assert_eq!(contract_precision_id(Precision::Fp16), "f16");
        assert_eq!(contract_precision_from_id("fp32"), Some(Precision::Fp32));
        assert_eq!(contract_precision_from_id("FP16"), Some(Precision::Fp16));
        assert_eq!(contract_precision_from_id("int8"), None);

        assert_eq!(contract_fallback_id(ExecutionMode::Strict), "strict");
        assert_eq!(
            contract_fallback_id(ExecutionMode::AutoFallback),
            "auto_fallback"
        );
        assert_eq!(
            contract_fallback_from_id("STRICT"),
            Some(ExecutionMode::Strict)
        );
        assert_eq!(contract_fallback_from_id("nonsense"), None);

        assert_eq!(
            contract_evidence_id(VerificationStatus::Unsupported),
            "unsupported"
        );
        assert_eq!(
            contract_evidence_id(VerificationStatus::ProductionWired),
            "production_wired"
        );
        assert_eq!(
            contract_evidence_from_id("PARITY_OK"),
            Some(VerificationStatus::ParityOk)
        );
        assert_eq!(contract_evidence_from_id("nonsense"), None);
    }

    #[test]
    fn param_ranges_reject_invalid_declarations_and_values() {
        let inverted = ParamBound::U32Range {
            name: "x",
            min: 10,
            max: 1,
            step: 1,
        };
        assert!(inverted.validate().is_err());

        let oversized_step = ParamBound::U32Range {
            name: "x",
            min: 0,
            max: 10,
            step: 20,
        };
        assert!(oversized_step.validate().is_err());

        let empty_set = ParamBound::DiscreteU32 {
            name: "x",
            values: &[],
        };
        assert!(empty_set.validate().is_err());

        let duplicate_set = ParamBound::DiscreteU32 {
            name: "x",
            values: &[1, 1],
        };
        assert!(duplicate_set.validate().is_err());

        let flag = ParamBound::BoolFlag { name: "flag" };
        flag.validate().unwrap();
        assert_eq!(flag.check_u32(1), Ok(()));
        assert!(matches!(
            flag.check_u32(2),
            Err(ParamRefusal::NotBoolean { .. })
        ));

        let range = ParamBound::U32Range {
            name: "wg",
            min: 8,
            max: 64,
            step: 8,
        };
        range.validate().unwrap();
        assert_eq!(range.check_u32(16), Ok(()));
        assert!(matches!(
            range.check_u32(20),
            Err(ParamRefusal::OutOfRange { .. })
        ));
        assert_eq!(range.default_u32(), Some(8));

        let choice = ParamBound::EnumChoice {
            name: "strategy",
            choices: &["a", "b"],
        };
        assert!(matches!(
            choice.check_u32(2),
            Err(ParamRefusal::ChoiceOutOfRange { .. })
        ));
        assert_eq!(choice.contract_kind(), "enum_choice");
    }

    #[test]
    fn candidates_validate_and_register() {
        let spec = sample_spec();
        spec.validate().unwrap();
        assert!(spec.meets_verification(VerificationStatus::DeviceOk));
        assert!(!spec.meets_verification(VerificationStatus::PerfOk));

        assert_eq!(spec.check_parameters(&[("workgroup_x", 16)]), Ok(()));
        assert!(matches!(
            spec.check_parameters(&[("workgroup_x", 20)]),
            Err(ParamRefusal::OutOfRange { .. })
        ));
        assert!(matches!(
            spec.check_parameters(&[("undeclared", 1)]),
            Err(ParamRefusal::NotDeclared { .. })
        ));

        let mut registry = CandidateRegistry::new();
        registry.register(sample_spec()).unwrap();
        assert!(registry.register(sample_spec()).is_err());
        assert_eq!(registry.len(), 1);
        assert!(registry.get("test.cuda").is_some());
        assert_eq!(registry.for_algorithm("pixel_stage_fusion").len(), 1);
        assert_eq!(registry.for_backend(Backend::Cuda).len(), 1);
        assert_eq!(
            registry.executable(VerificationStatus::ParityOk).len(),
            1
        );
        assert!(registry.executable(VerificationStatus::PerfOk).is_empty());
        registry.validate().unwrap();

        let mut path_entry = sample_spec();
        path_entry.kernel_entry = "C:\\kernels\\pixel.spv";
        assert!(path_entry.validate().is_err());

        let mut duplicate_param = sample_spec();
        const DUPLICATE_PARAMS: &[ParamBound] = &[
            ParamBound::BoolFlag {
                name: "workgroup_x",
            },
            ParamBound::BoolFlag {
                name: "workgroup_x",
            },
        ];
        duplicate_param.params = DUPLICATE_PARAMS;
        assert!(duplicate_param.validate().is_err());

        let mut unsupported = sample_spec();
        unsupported.status = VerificationStatus::Unsupported;
        assert!(!unsupported.meets_verification(VerificationStatus::Unsupported));

        let mut from_list = CandidateRegistry::new();
        from_list
            .register_all([sample_spec(), sample_spec()])
            .unwrap_err();
        assert_eq!(from_list.len(), 1);
    }

    #[test]
    fn resource_budgets_validate_and_tighten() {
        let mobile = ResourceBudget::conservative_mobile();
        mobile.validate().unwrap();
        let desktop = ResourceBudget::desktop_default();
        let tightened = mobile.tightened(&desktop);
        assert_eq!(tightened.max_threads_per_group, 256);
        assert_eq!(tightened.max_vram_bytes, 512 * 1024 * 1024);
        assert_eq!(tightened.max_concurrent_dispatches, 2);

        let empty_threads = ResourceBudget {
            max_threads_per_group: 0,
            ..mobile
        };
        assert!(empty_threads.validate().is_err());
        let empty_shared = ResourceBudget {
            max_shared_mem_bytes: 0,
            ..mobile
        };
        assert!(empty_shared.validate().is_err());
    }

    #[test]
    fn execution_mode_helpers_are_strict_by_default() {
        assert!(ExecutionMode::Strict.is_strict());
        assert!(!ExecutionMode::Strict.allows_fallback());
        assert!(ExecutionMode::AutoFallback.allows_fallback());
        assert_eq!(ExecutionMode::Strict.require_strict(), Ok(()));
        assert!(ExecutionMode::AutoFallback.require_strict().is_err());
    }

    #[test]
    fn timing_receipts_reject_impossible_records() {
        let timing = BackendTiming {
            queue_submit_ns: 100,
            device_exec_ns: 900,
            wall_ns: 1_000,
            h2d_bytes: 10,
            d2h_bytes: 5,
        };
        timing.validate().unwrap();
        assert_eq!(timing.total_transfer_bytes(), Some(15));
        assert_eq!(timing.elapsed_us(), 1);

        let impossible = BackendTiming {
            device_exec_ns: 2_000,
            ..timing
        };
        assert!(impossible.validate().is_err());

        let overflow = BackendTiming {
            h2d_bytes: u64::MAX,
            d2h_bytes: 1,
            ..timing
        };
        assert_eq!(overflow.total_transfer_bytes(), None);
        assert!(overflow.validate().is_err());
    }

    #[test]
    fn probe_records_redact_private_identifiers() {
        let probe = sample_probe();
        probe.validate().unwrap();
        assert!(!probe.contains_private_identifier());

        let mut leaking = probe.clone();
        leaking.notes = "C:\\Users\\alice\\AppData\\trace.txt".to_owned();
        assert!(leaking.contains_private_identifier());
        let redacted = leaking.redacted_for_sharing();
        assert!(redacted.notes.is_empty());
        assert_eq!(redacted.device_name, probe.device_name);
        assert!(!redacted.contains_private_identifier());

        let mut serial = probe;
        serial.device_name = "device_serial=ABC123".to_owned();
        assert!(serial.contains_private_identifier());
        assert_eq!(
            serial.redacted_for_sharing().device_name,
            REDACTED_DEVICE_FIELD
        );

        let mut bad_geometry = sample_probe();
        bad_geometry.max_workgroup_size = [0, 1024, 64];
        assert!(bad_geometry.validate().is_err());
    }

    #[test]
    fn private_identifier_detection_covers_common_cases() {
        assert!(contains_private_identifier("C:\\Users\\alice\\a.NEF"));
        assert!(contains_private_identifier("/home/alice/photo.raw"));
        assert!(contains_private_identifier("device_serial=XYZ"));
        assert!(contains_private_identifier("username: alice"));
        assert!(contains_private_identifier("%USERPROFILE%\\x"));
        assert!(!contains_private_identifier("NVIDIA GeForce RTX 4090"));
        assert!(!contains_private_identifier("551.00"));
    }
}
