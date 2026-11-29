//! §8 — unified performance report protocol (`aurora.perf_report.v1`).
//!
//! This module owns the *wire format* shared by AutoTune, the export lane and
//! the platform adapters. It is deliberately IO-free: it defines the schema,
//! a strict privacy sanitizer, a validator, and a `v0 -> v1` migration. Writing
//! or reading files, uploading reports and creating directories all stay with
//! the caller.
//!
//! # Null means "not measured", never "zero"
//!
//! Every performance metric is an `Option` and is serialized as JSON `null`
//! when the platform cannot support it or the run did not measure it. Such a
//! `null` **must** be explained by an entry in
//! [`PerfExecutionRecord::missing_reasons`]; for example an integrated GPU has
//! no `peak_vram_bytes` and a CPU-only run has no `kernel_execution_ms`.
//! [`validate_perf_report`] enforces both directions of that contract:
//!
//! * metric is `None` -> a non-empty `missing_reasons` entry is required;
//! * metric is `Some` -> a `missing_reasons` entry is rejected;
//! * every `missing_reasons` key must be one of [`PERF_METRIC_FIELDS`].
//!
//! # Privacy
//!
//! Reports travel between machines and vendors, so they must never carry the
//! operator's filesystem layout, device serial numbers, account names,
//! environment variables or RAW/face payloads. The intended pipeline is:
//!
//! ```text
//! JSON -> parse_perf_report_json (migrates v0) -> sanitize_perf_report
//!      -> validate_perf_report -> persist / upload
//! ```
//!
//! [`sanitize_perf_report`] redacts paths, serials, accounts and environment
//! references and drops privacy-sensitive free-form keys. [`validate_perf_report`]
//! is the gate: it rejects anything the sanitizer would have had to touch, so a
//! report that passes validation is safe to share.
//!
//! # Versioning
//!
//! [`PERF_REPORT_SCHEMA_VERSION`] is the only accepted current version.
//! [`parse_perf_report_json`] additionally accepts the legacy
//! [`PERF_REPORT_SCHEMA_VERSION_V0`] envelope and upgrades it in memory (the
//! private v0 mirror below documents the field-by-field mapping). Unknown or
//! future versions are rejected rather than guessed.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Current wire schema identifier. Bumping this is a breaking change and
/// requires a migration path plus a `vN -> vN+1` test.
pub const PERF_REPORT_SCHEMA_VERSION: &str = "aurora.perf_report.v1";

/// Legacy schema identifier. Accepted only by [`parse_perf_report_json`],
/// which upgrades it to [`PERF_REPORT_SCHEMA_VERSION`].
pub const PERF_REPORT_SCHEMA_VERSION_V0: &str = "aurora.perf_report.v0";

/// Default reason written into [`PerfExecutionRecord::missing_reasons`] when a
/// metric was not measured (as opposed to being measured as zero).
pub const MISSING_REASON_NOT_MEASURED: &str = "not_measured";

/// Canonical names of the optional performance metrics. The order matches the
/// struct field order and the record's presence table.
pub const PERF_METRIC_FIELDS: [&str; 15] = [
    "cold_latency_ms",
    "warm_latency_ms",
    "p50_ms",
    "p95_ms",
    "p99_ms",
    "kernel_execution_ms",
    "output_ready_ms",
    "interaction_latency_ms",
    "throughput_mp_s",
    "peak_ram_bytes",
    "peak_vram_bytes",
    "transfer_bytes",
    "sync_count",
    "temperature_c",
    "power_watts",
];

// ───────────────────────────── public schema ────────────────────────────────

/// One exported performance report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PerfReport {
    /// Wire schema identifier; must equal [`PERF_REPORT_SCHEMA_VERSION`] after
    /// migration. Kept as a string (not a `u32`) so the version namespace can
    /// evolve independently of on-disk catalog schema numbers.
    pub schema_version: String,
    pub build_identity: BuildIdentity,
    pub device_info: DeviceInfo,
    /// One entry per executed (or attempted) algorithm on this device.
    #[serde(default)]
    pub records: Vec<PerfExecutionRecord>,
}

/// Everything that identifies *which* software produced the measurements.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuildIdentity {
    pub aurora_version: String,
    pub git_sha: String,
    pub autotune_version: String,
    pub build_number: String,
    pub test_suite_version: String,
    /// Algorithm id -> kernel hash (e.g. `sha256:...`). Sorted by the
    /// `BTreeMap`, so serialization is deterministic. Values are identifiers,
    /// never raw kernel paths.
    #[serde(default)]
    pub algorithm_kernel_hashes: BTreeMap<String, String>,
}

/// Hardware and OS identity of the *machine* that produced the report.
///
/// Empty `gpu_model` / `npu_model` means "not present", while an unavailable
/// optional memory size is `None` (JSON `null`). `ram_bytes` is always known.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceInfo {
    pub cpu_model: String,
    pub gpu_model: String,
    pub npu_model: String,
    pub arch: String,
    pub os_version: String,
    /// GPU/NPU driver version; may be empty for CPU-only devices.
    pub driver_version: String,
    #[serde(default)]
    pub instruction_sets: Vec<String>,
    pub ram_bytes: u64,
    /// Discrete VRAM; `None` on unified-memory machines and CPU-only hosts.
    #[serde(default)]
    pub vram_bytes: Option<u64>,
    /// Memory shared with the CPU; `None` when the platform has no such pool.
    #[serde(default)]
    pub shared_mem_bytes: Option<u64>,
    #[serde(default)]
    pub supported_apis: Vec<String>,
}

/// Execution evidence plus measurements for one algorithm on one device.
///
/// The first block (algorithm/backend/status/parity) is *evidence*: it explains
/// what ran. The second block is performance data and is optional by design.
/// `missing_reasons` must explain every `null` in the second block.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PerfExecutionRecord {
    // ── execution evidence ────────────────────────────────────────────────
    pub algorithm_id: String,
    /// Backend the policy asked for (`auto`, `cuda`, `metal`, `cpu`, ...).
    pub requested_backend: String,
    /// Backend that actually executed (`auto` must never appear here).
    pub actual_backend: String,
    /// Effective tuning parameters after AutoTune resolution. Free-form, but
    /// privacy-sensitive keys are stripped by [`sanitize_perf_report`].
    #[serde(default)]
    pub effective_params: BTreeMap<String, String>,
    pub execution_status: ExecutionStatus,
    /// Set iff `execution_status == Failed`. Classifies the failure so callers
    /// never have to parse error strings.
    #[serde(default)]
    pub failure_kind: Option<PerfFailureKind>,
    /// Why a fallback happened (e.g. `vram budget exhausted`). Sanitized
    /// before export; must not contain paths, serials or account names.
    #[serde(default)]
    pub fallback_reason: Option<String>,
    #[serde(default)]
    pub parity_passed: Option<bool>,
    #[serde(default)]
    pub parity_max_diff: Option<f64>,
    /// Number of samples backing the statistics. Must be non-zero for a
    /// `Succeeded` record.
    pub sample_count: u32,

    // ── performance data: `None` == JSON `null` == "not measured" ─────────
    #[serde(default)]
    pub cold_latency_ms: Option<f64>,
    #[serde(default)]
    pub warm_latency_ms: Option<f64>,
    #[serde(default)]
    pub p50_ms: Option<f64>,
    #[serde(default)]
    pub p95_ms: Option<f64>,
    #[serde(default)]
    pub p99_ms: Option<f64>,
    /// Device-side kernel time only (excludes transfers and sync).
    #[serde(default)]
    pub kernel_execution_ms: Option<f64>,
    /// Time until the output plane is complete and readable.
    #[serde(default)]
    pub output_ready_ms: Option<f64>,
    /// End-to-end time until the UI may accept the next interaction.
    #[serde(default)]
    pub interaction_latency_ms: Option<f64>,
    /// Megapixels per second.
    #[serde(default)]
    pub throughput_mp_s: Option<f64>,
    #[serde(default)]
    pub peak_ram_bytes: Option<u64>,
    #[serde(default)]
    pub peak_vram_bytes: Option<u64>,
    #[serde(default)]
    pub transfer_bytes: Option<u64>,
    #[serde(default)]
    pub sync_count: Option<u64>,
    #[serde(default)]
    pub temperature_c: Option<f64>,
    #[serde(default)]
    pub power_watts: Option<f64>,

    /// Metric name -> non-empty explanation for its `null` value. Keys must be
    /// members of [`PERF_METRIC_FIELDS`]; [`PerfExecutionRecord::new`] seeds it
    /// with [`MISSING_REASON_NOT_MEASURED`] for all metrics.
    #[serde(default)]
    pub missing_reasons: BTreeMap<String, String>,
}

/// Outcome of one attempted execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionStatus {
    Succeeded,
    Failed,
    /// Deliberately not run (unsupported stage/backend on this device).
    Skipped,
}

impl ExecutionStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            ExecutionStatus::Succeeded => "succeeded",
            ExecutionStatus::Failed => "failed",
            ExecutionStatus::Skipped => "skipped",
        }
    }
}

/// Stable failure taxonomy for performance records.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PerfFailureKind {
    CompileFailed,
    InitFailed,
    ExecutionFailed,
    DeviceLost,
    OutOfMemory,
    TimeoutOrCancelled,
    CorrectnessFailed,
}

impl PerfFailureKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            PerfFailureKind::CompileFailed => "compile_failed",
            PerfFailureKind::InitFailed => "init_failed",
            PerfFailureKind::ExecutionFailed => "execution_failed",
            PerfFailureKind::DeviceLost => "device_lost",
            PerfFailureKind::OutOfMemory => "out_of_memory",
            PerfFailureKind::TimeoutOrCancelled => "timeout_or_cancelled",
            PerfFailureKind::CorrectnessFailed => "correctness_failed",
        }
    }
}

// ───────────────────────────── public impls ─────────────────────────────────

impl PerfReport {
    /// Build an empty report for the current schema.
    pub fn new(
        build_identity: BuildIdentity,
        device_info: DeviceInfo,
        records: Vec<PerfExecutionRecord>,
    ) -> Self {
        Self {
            schema_version: PERF_REPORT_SCHEMA_VERSION.to_string(),
            build_identity,
            device_info,
            records,
        }
    }

    pub fn is_current_schema(&self) -> bool {
        self.schema_version == PERF_REPORT_SCHEMA_VERSION
    }

    /// Pretty JSON for persistence. Serialization only; this module never
    /// touches the filesystem.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Compact JSON for transport.
    pub fn to_json_compact(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    /// Parse a *current-schema* report. Version checks happen in
    /// [`validate_perf_report`]; use [`parse_perf_report_json`] when the input
    /// may still be `v0`.
    pub fn from_json(text: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(text)
    }

    /// Parse and, when needed, migrate a legacy envelope to the current
    /// schema. Sanitization and validation are left explicit so callers can
    /// observe what was redacted/rejected.
    pub fn from_json_migrating(text: &str) -> Result<Self, Vec<String>> {
        parse_perf_report_json(text)
    }
}

impl PerfExecutionRecord {
    /// Create a record whose metrics are all `None` and whose
    /// `missing_reasons` are all [`MISSING_REASON_NOT_MEASURED`].
    ///
    /// Callers fill in measurements and call [`Self::mark_measured`] for each
    /// one; this keeps the `null`/reason invariant true by construction.
    pub fn new(
        algorithm_id: impl Into<String>,
        requested_backend: impl Into<String>,
        actual_backend: impl Into<String>,
    ) -> Self {
        let mut missing_reasons = BTreeMap::new();
        for field in PERF_METRIC_FIELDS.iter().copied() {
            missing_reasons.insert(field.to_string(), MISSING_REASON_NOT_MEASURED.to_string());
        }
        Self {
            algorithm_id: algorithm_id.into(),
            requested_backend: requested_backend.into(),
            actual_backend: actual_backend.into(),
            effective_params: BTreeMap::new(),
            execution_status: ExecutionStatus::Succeeded,
            failure_kind: None,
            fallback_reason: None,
            parity_passed: None,
            parity_max_diff: None,
            sample_count: 0,
            cold_latency_ms: None,
            warm_latency_ms: None,
            p50_ms: None,
            p95_ms: None,
            p99_ms: None,
            kernel_execution_ms: None,
            output_ready_ms: None,
            interaction_latency_ms: None,
            throughput_mp_s: None,
            peak_ram_bytes: None,
            peak_vram_bytes: None,
            transfer_bytes: None,
            sync_count: None,
            temperature_c: None,
            power_watts: None,
            missing_reasons,
        }
    }

    /// Declare `field` measured, removing its `missing_reasons` entry.
    /// Returns `false` for names outside [`PERF_METRIC_FIELDS`].
    pub fn mark_measured(&mut self, field: &str) -> bool {
        if !PERF_METRIC_FIELDS.contains(&field) {
            return false;
        }
        self.missing_reasons.remove(field);
        true
    }

    /// Declare `field` missing with an explicit reason. Returns `false` for
    /// names outside [`PERF_METRIC_FIELDS`].
    pub fn mark_missing(&mut self, field: &str, reason: impl Into<String>) -> bool {
        if !PERF_METRIC_FIELDS.contains(&field) {
            return false;
        }
        self.missing_reasons.insert(field.to_string(), reason.into());
        true
    }

    /// `(metric name, measured?)` in [`PERF_METRIC_FIELDS`] order.
    fn metric_presence(&self) -> [(&str, bool); 15] {
        let f = &PERF_METRIC_FIELDS;
        [
            (f[0], self.cold_latency_ms.is_some()),
            (f[1], self.warm_latency_ms.is_some()),
            (f[2], self.p50_ms.is_some()),
            (f[3], self.p95_ms.is_some()),
            (f[4], self.p99_ms.is_some()),
            (f[5], self.kernel_execution_ms.is_some()),
            (f[6], self.output_ready_ms.is_some()),
            (f[7], self.interaction_latency_ms.is_some()),
            (f[8], self.throughput_mp_s.is_some()),
            (f[9], self.peak_ram_bytes.is_some()),
            (f[10], self.peak_vram_bytes.is_some()),
            (f[11], self.transfer_bytes.is_some()),
            (f[12], self.sync_count.is_some()),
            (f[13], self.temperature_c.is_some()),
            (f[14], self.power_watts.is_some()),
        ]
    }
}

// ───────────────────────────── version migration ────────────────────────────

/// Parse any report this build understands, upgrading legacy envelopes.
///
/// Accepted versions:
/// * [`PERF_REPORT_SCHEMA_VERSION`] — parsed directly;
/// * [`PERF_REPORT_SCHEMA_VERSION_V0`] — migrated in memory (see below);
/// * anything else — rejected, including future versions.
pub fn parse_perf_report_json(text: &str) -> Result<PerfReport, Vec<String>> {
    let document: serde_json::Value = serde_json::from_str(text)
        .map_err(|error| vec![format!("invalid performance report JSON: {error}")])?;

    let version = document
        .get("schema_version")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| {
            vec!["performance report has no string `schema_version` field".to_string()]
        })?;

    match version.as_str() {
        PERF_REPORT_SCHEMA_VERSION => serde_json::from_value::<PerfReport>(document)
            .map_err(|error| vec![format!("invalid `{PERF_REPORT_SCHEMA_VERSION}` report: {error}")]),
        PERF_REPORT_SCHEMA_VERSION_V0 => {
            let legacy: PerfReportV0 = serde_json::from_value(document).map_err(|error| {
                vec![format!("invalid `{PERF_REPORT_SCHEMA_VERSION_V0}` report: {error}")]
            })?;
            Ok(legacy.into_current())
        }
        other => Err(vec![format!(
            "unsupported performance report schema version `{other}` \
             (expected `{PERF_REPORT_SCHEMA_VERSION}` or `{PERF_REPORT_SCHEMA_VERSION_V0}`)"
        )]),
    }
}

// v0 envelope. It is intentionally *not* public: callers migrate through
// `parse_perf_report_json`. Differences from v1:
//   * `build_identity.build_id` -> `build_number`
//   * `device_info.{cpu,gpu,npu,os}` -> `{cpu_model,gpu_model,npu_model,os_version}`
//   * records carry a single `backend` -> requested == actual
//   * records carry `status` / `error` -> `execution_status` / `failure_kind`
//   * records carry one `latency_ms` -> `warm_latency_ms`; all other metrics
//     default to "not measured".

#[derive(Debug, Default, Deserialize)]
struct PerfReportV0 {
    #[serde(default)]
    build_identity: BuildIdentityV0,
    #[serde(default)]
    device_info: DeviceInfoV0,
    #[serde(default)]
    records: Vec<PerfExecutionRecordV0>,
}

#[derive(Debug, Default, Deserialize)]
struct BuildIdentityV0 {
    #[serde(default)]
    aurora_version: String,
    #[serde(default)]
    git_sha: String,
    #[serde(default)]
    autotune_version: String,
    #[serde(default, alias = "build_number")]
    build_id: String,
    #[serde(default)]
    test_suite_version: String,
    #[serde(default)]
    algorithm_kernel_hashes: BTreeMap<String, String>,
}

#[derive(Debug, Default, Deserialize)]
struct DeviceInfoV0 {
    #[serde(default, alias = "cpu_model")]
    cpu: String,
    #[serde(default, alias = "gpu_model")]
    gpu: String,
    #[serde(default, alias = "npu_model")]
    npu: String,
    #[serde(default)]
    arch: String,
    #[serde(default, alias = "os_version")]
    os: String,
    #[serde(default)]
    driver_version: String,
    #[serde(default)]
    instruction_sets: Vec<String>,
    #[serde(default)]
    ram_bytes: u64,
    #[serde(default)]
    vram_bytes: Option<u64>,
    #[serde(default)]
    shared_mem_bytes: Option<u64>,
    #[serde(default)]
    supported_apis: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
struct PerfExecutionRecordV0 {
    #[serde(default)]
    algorithm_id: String,
    #[serde(default, alias = "actual_backend")]
    backend: String,
    #[serde(default)]
    effective_params: BTreeMap<String, String>,
    #[serde(default, alias = "execution_status")]
    status: String,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    latency_ms: Option<f64>,
    #[serde(default)]
    sample_count: u32,
}

impl PerfReportV0 {
    fn into_current(self) -> PerfReport {
        let PerfReportV0 {
            build_identity,
            device_info,
            records,
        } = self;
        let BuildIdentityV0 {
            aurora_version,
            git_sha,
            autotune_version,
            build_id,
            test_suite_version,
            algorithm_kernel_hashes,
        } = build_identity;
        let DeviceInfoV0 {
            cpu,
            gpu,
            npu,
            arch,
            os,
            driver_version,
            instruction_sets,
            ram_bytes,
            vram_bytes,
            shared_mem_bytes,
            supported_apis,
        } = device_info;

        PerfReport {
            schema_version: PERF_REPORT_SCHEMA_VERSION.to_string(),
            build_identity: BuildIdentity {
                aurora_version: filled(aurora_version),
                git_sha: filled(git_sha),
                autotune_version: filled(autotune_version),
                build_number: filled(build_id),
                test_suite_version: filled(test_suite_version),
                algorithm_kernel_hashes,
            },
            device_info: DeviceInfo {
                cpu_model: filled(cpu),
                gpu_model: gpu.trim().to_string(),
                npu_model: npu.trim().to_string(),
                arch: filled(arch),
                os_version: filled(os),
                driver_version: driver_version.trim().to_string(),
                instruction_sets,
                ram_bytes,
                vram_bytes,
                shared_mem_bytes,
                supported_apis,
            },
            records: records
                .into_iter()
                .map(PerfExecutionRecordV0::into_current)
                .collect(),
        }
    }
}

impl PerfExecutionRecordV0 {
    fn into_current(self) -> PerfExecutionRecord {
        let PerfExecutionRecordV0 {
            algorithm_id,
            backend,
            effective_params,
            status,
            error,
            latency_ms,
            sample_count,
        } = self;

        let execution_status = parse_legacy_status(&status);
        let error = error.unwrap_or_default();
        let failure_kind = (execution_status == ExecutionStatus::Failed)
            .then(|| classify_legacy_error(&error));

        let mut record = PerfExecutionRecord::new(
            filled(algorithm_id),
            filled(backend.clone()),
            filled(backend),
        );
        record.effective_params = effective_params;
        record.execution_status = execution_status;
        record.failure_kind = failure_kind;
        record.fallback_reason = (!error.trim().is_empty()).then_some(error);
        record.sample_count = sample_count;
        if let Some(latency) = latency_ms {
            record.warm_latency_ms = Some(latency);
            record.mark_measured("warm_latency_ms");
        }
        record
    }
}

fn filled(value: String) -> String {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        "unknown".to_string()
    } else {
        trimmed.to_string()
    }
}

fn parse_legacy_status(raw: &str) -> ExecutionStatus {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "ok" | "success" | "succeeded" | "pass" | "passed" => ExecutionStatus::Succeeded,
        "skip" | "skipped" | "not_run" | "not-run" | "unsupported" | "not_applicable" => {
            ExecutionStatus::Skipped
        }
        _ => ExecutionStatus::Failed,
    }
}

fn classify_legacy_error(error: &str) -> PerfFailureKind {
    let error = error.to_ascii_lowercase();
    if error.contains("out of memory")
        || error.contains("out-of-memory")
        || error.contains("oom")
        || error.contains("vram exhausted")
    {
        PerfFailureKind::OutOfMemory
    } else if error.contains("device lost")
        || error.contains("device_lost")
        || error.contains("device removed")
    {
        PerfFailureKind::DeviceLost
    } else if error.contains("compile")
        || error.contains("shader")
        || error.contains("kernel build")
    {
        PerfFailureKind::CompileFailed
    } else if error.contains("timeout")
        || error.contains("timed out")
        || error.contains("cancel")
    {
        PerfFailureKind::TimeoutOrCancelled
    } else if error.contains("parity")
        || error.contains("correctness")
        || error.contains("mismatch")
    {
        PerfFailureKind::CorrectnessFailed
    } else if error.contains("init") || error.contains("setup") || error.contains("create context")
    {
        PerfFailureKind::InitFailed
    } else {
        PerfFailureKind::ExecutionFailed
    }
}

// ───────────────────────────── privacy sanitizer ────────────────────────────

/// Placeholder written when a whole value looked like a local path.
pub(crate) const REDACTED_PATH: &str = "[redacted:path]";
/// Placeholder written when a value looked like a device serial number.
pub(crate) const REDACTED_SERIAL: &str = "[redacted:serial]";
/// Placeholder written when a value looked like a user/account identifier.
pub(crate) const REDACTED_USER: &str = "[redacted:user]";
/// Placeholder written when a value referenced an environment variable.
pub(crate) const REDACTED_ENV: &str = "[redacted:env]";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sensitivity {
    Path,
    Serial,
    UserAccount,
    EnvironmentVariable,
}

impl Sensitivity {
    fn description(self) -> &'static str {
        match self {
            Sensitivity::Path => "local file path",
            Sensitivity::Serial => "device serial number",
            Sensitivity::UserAccount => "user account",
            Sensitivity::EnvironmentVariable => "environment variable reference",
        }
    }

    fn placeholder(self) -> &'static str {
        match self {
            Sensitivity::Path => REDACTED_PATH,
            Sensitivity::Serial => REDACTED_SERIAL,
            Sensitivity::UserAccount => REDACTED_USER,
            Sensitivity::EnvironmentVariable => REDACTED_ENV,
        }
    }
}

/// Scrub every free-form string in `report` in place.
///
/// * Values containing a local path, serial marker, account marker or
///   environment reference are replaced with a typed placeholder.
/// * Keys in `effective_params` / `missing_reasons` that look
///   privacy-sensitive are dropped; RAW/face/identity payload fields never
///   survive sanitization. Algorithm ids in `algorithm_kernel_hashes` are kept
///   as identifiers and only their values are scalar-checked.
/// * Hardware model strings are sanitized too, because a misbehaving probe can
///   put a device path or serial into them.
///
/// This function is idempotent: sanitizing twice yields the same report.
pub fn sanitize_perf_report(report: &mut PerfReport) {
    let identity = &mut report.build_identity;
    identity.aurora_version = redact_scalar(&identity.aurora_version);
    identity.git_sha = redact_scalar(&identity.git_sha);
    identity.autotune_version = redact_scalar(&identity.autotune_version);
    identity.build_number = redact_scalar(&identity.build_number);
    identity.test_suite_version = redact_scalar(&identity.test_suite_version);
    sanitize_identifier_map(&mut identity.algorithm_kernel_hashes);

    let device = &mut report.device_info;
    device.cpu_model = redact_scalar(&device.cpu_model);
    device.gpu_model = redact_scalar(&device.gpu_model);
    device.npu_model = redact_scalar(&device.npu_model);
    device.arch = redact_scalar(&device.arch);
    device.os_version = redact_scalar(&device.os_version);
    device.driver_version = redact_scalar(&device.driver_version);
    device.instruction_sets = sanitize_string_list(std::mem::take(&mut device.instruction_sets));
    device.supported_apis = sanitize_string_list(std::mem::take(&mut device.supported_apis));

    for record in &mut report.records {
        record.algorithm_id = redact_scalar(&record.algorithm_id);
        record.requested_backend = redact_scalar(&record.requested_backend);
        record.actual_backend = redact_scalar(&record.actual_backend);
        sanitize_param_map(&mut record.effective_params);
        if let Some(reason) = record.fallback_reason.take() {
            record.fallback_reason = Some(redact_scalar(&reason));
        }
        sanitize_param_map(&mut record.missing_reasons);
    }
}

fn redact_scalar(text: &str) -> String {
    match detect_sensitive(text) {
        Some(sensitivity) => sensitivity.placeholder().to_string(),
        None => text.to_string(),
    }
}

fn sanitize_string_list(values: Vec<String>) -> Vec<String> {
    let mut sanitized = Vec::with_capacity(values.len());
    for value in values {
        if detect_sensitive(&value).is_some() {
            continue;
        }
        let trimmed = value.trim().to_string();
        if !trimmed.is_empty() && !sanitized.contains(&trimmed) {
            sanitized.push(trimmed);
        }
    }
    sanitized
}

/// `effective_params` / `missing_reasons`: drop privacy-sensitive keys and
/// scrub sensitive values.
fn sanitize_param_map(map: &mut BTreeMap<String, String>) {
    if map.is_empty() {
        return;
    }
    let original = std::mem::take(map);
    for (key, value) in original {
        if key.trim().is_empty() || key_is_privacy_sensitive(&key) {
            continue;
        }
        if detect_sensitive(&key).is_some() {
            continue;
        }
        map.insert(key, redact_scalar(&value));
    }
}

/// `algorithm_kernel_hashes`: keys are algorithm ids (legitimate names may
/// contain words like `face` or `raw`), so only scalar redaction is applied.
fn sanitize_identifier_map(map: &mut BTreeMap<String, String>) {
    if map.is_empty() {
        return;
    }
    let original = std::mem::take(map);
    for (key, value) in original {
        if key.trim().is_empty() || detect_sensitive(&key).is_some() {
            continue;
        }
        map.insert(key, redact_scalar(&value));
    }
}

fn detect_sensitive(text: &str) -> Option<Sensitivity> {
    if text.is_empty() {
        return None;
    }
    let lower = text.to_ascii_lowercase();
    if contains_local_path(&lower) {
        Some(Sensitivity::Path)
    } else if contains_serial_marker(&lower) {
        Some(Sensitivity::Serial)
    } else if contains_env_reference(text) {
        // Checked before the account markers so `%USERPROFILE%` / `$HOME`
        // report the more precise "environment variable" category.
        Some(Sensitivity::EnvironmentVariable)
    } else if contains_user_marker(&lower) {
        Some(Sensitivity::UserAccount)
    } else {
        None
    }
}

fn contains_local_path(lower: &str) -> bool {
    // Windows drive-absolute path. The "preceded by a word character" guard
    // keeps URL schemes such as `https://` from looking like `s:/`.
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
    const POSIX_MARKERS: &[&str] = &[
        "/users/",
        "/home/",
        "/root/",
        "/var/folders/",
        "/private/",
        "/volumes/",
        "/tmp/",
        "~/",
        "\\users\\",
        "\\home\\",
    ];
    POSIX_MARKERS.iter().any(|&marker| lower.contains(marker))
}

fn contains_serial_marker(lower: &str) -> bool {
    const SERIAL_MARKERS: &[&str] = &[
        "serial_number",
        "serialnumber",
        "serial_no",
        "serial no",
        "serial=",
        "serial:",
        "serial #",
        "serial#",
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
    SERIAL_MARKERS.iter().any(|&marker| lower.contains(marker))
}

fn contains_user_marker(lower: &str) -> bool {
    const USER_MARKERS: &[&str] = &[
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
        "uid:",
        "login=",
        "login:",
    ];
    USER_MARKERS.iter().any(|&marker| lower.contains(marker))
}

fn contains_env_reference(text: &str) -> bool {
    // `%NAME%`
    if let Some(open) = text.find('%') {
        if let Some(close_rel) = text[open + 1..].find('%') {
            let name = &text[open + 1..open + 1 + close_rel];
            if is_env_name(name) {
                return true;
            }
        }
    }
    // `${NAME}`
    if let Some(open) = text.find("${") {
        if let Some(close_rel) = text[open + 2..].find('}') {
            let name = &text[open + 2..open + 2 + close_rel];
            if is_env_name(name) {
                return true;
            }
        }
    }
    // `$NAME`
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
    // `NAME=value` with an env-style (upper-case) name.
    for token in text.split(|c: char| {
        c.is_whitespace() || matches!(c, ';' | ',' | '&' | '"' | '\'' | '(' | ')')
    }) {
        if let Some(equal) = token.find('=') {
            if is_env_name(&token[..equal]) {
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

/// Prefixes that mark RAW/face/identity material regardless of the rest of the
/// key. Applied only to free-form parameter maps, never to algorithm ids.
const PRIVACY_KEY_PREFIXES: &[&str] = &[
    "raw",
    "face",
    "facial",
    "portrait",
    "skin",
    "biometric",
    "iris",
    "pupil",
    "landmark",
    "person",
    "identity",
    "subject",
    "mask",
    "thumbnail",
    "embedding",
];

/// Whole key segments that are private on their own (paths, accounts, device
/// identity, location).
const PRIVACY_KEY_SEGMENTS: &[&str] = &[
    "gps",
    "latitude",
    "longitude",
    "geo",
    "exif",
    "serial",
    "sn",
    "udid",
    "uuid",
    "hostname",
    "host",
    "username",
    "user",
    "account",
    "owner",
    "email",
    "phone",
    "address",
    "path",
    "filepath",
    "file",
    "dir",
    "directory",
    "home",
    "env",
    "environment",
];

fn key_is_privacy_sensitive(key: &str) -> bool {
    let lower = key.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    if PRIVACY_KEY_PREFIXES
        .iter()
        .any(|&prefix| lower.starts_with(prefix))
    {
        return true;
    }
    let segments: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|part| !part.is_empty())
        .collect();
    segments
        .iter()
        .any(|segment| PRIVACY_KEY_SEGMENTS.contains(segment))
}

// ─────────────────────────────── validator ──────────────────────────────────

/// Validate schema shape, numeric sanity, the `null`/`missing_reasons`
/// invariant, and privacy.
///
/// Returns every problem found (never just the first) so a report author can
/// fix a batch in one pass. An empty `Ok(())` means the report is current
/// schema, internally consistent and safe to publish.
pub fn validate_perf_report(report: &PerfReport) -> Result<(), Vec<String>> {
    let mut errors = Vec::new();

    if report.schema_version != PERF_REPORT_SCHEMA_VERSION {
        if report.schema_version == PERF_REPORT_SCHEMA_VERSION_V0 {
            errors.push(format!(
                "schema_version `{PERF_REPORT_SCHEMA_VERSION_V0}` must be migrated with \
                 `parse_perf_report_json` before validation"
            ));
        } else {
            errors.push(format!(
                "unsupported schema_version `{}` (expected `{PERF_REPORT_SCHEMA_VERSION}`)",
                report.schema_version
            ));
        }
    }

    validate_build_identity(&report.build_identity, &mut errors);
    validate_device_info(&report.device_info, &mut errors);
    for (index, record) in report.records.iter().enumerate() {
        validate_record(index, record, &mut errors);
    }
    validate_privacy(report, &mut errors);

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn require_non_empty(errors: &mut Vec<String>, location: &str, value: &str) {
    if value.trim().is_empty() {
        errors.push(format!("{location} must not be empty"));
    }
}

fn validate_build_identity(identity: &BuildIdentity, errors: &mut Vec<String>) {
    require_non_empty(
        errors,
        "build_identity.aurora_version",
        &identity.aurora_version,
    );
    require_non_empty(errors, "build_identity.git_sha", &identity.git_sha);
    require_non_empty(
        errors,
        "build_identity.autotune_version",
        &identity.autotune_version,
    );
    require_non_empty(errors, "build_identity.build_number", &identity.build_number);
    require_non_empty(
        errors,
        "build_identity.test_suite_version",
        &identity.test_suite_version,
    );

    for (algorithm, hash) in &identity.algorithm_kernel_hashes {
        if algorithm.trim().is_empty() {
            errors.push(
                "build_identity.algorithm_kernel_hashes contains an empty algorithm id".to_string(),
            );
        }
        if hash.trim().is_empty() {
            errors.push(format!(
                "build_identity.algorithm_kernel_hashes[{algorithm}] must not be empty"
            ));
        }
    }
}

fn validate_device_info(device: &DeviceInfo, errors: &mut Vec<String>) {
    require_non_empty(errors, "device_info.cpu_model", &device.cpu_model);
    require_non_empty(errors, "device_info.arch", &device.arch);
    require_non_empty(errors, "device_info.os_version", &device.os_version);
    if device.ram_bytes == 0 {
        errors.push("device_info.ram_bytes must be non-zero".to_string());
    }
    if device.vram_bytes == Some(0) {
        errors.push(
            "device_info.vram_bytes must be null (absent) rather than zero".to_string(),
        );
    }
    if device.shared_mem_bytes == Some(0) {
        errors.push(
            "device_info.shared_mem_bytes must be null (absent) rather than zero".to_string(),
        );
    }
    if device.instruction_sets.is_empty() {
        errors.push("device_info.instruction_sets must not be empty".to_string());
    }
    for (index, instruction_set) in device.instruction_sets.iter().enumerate() {
        require_non_empty(
            errors,
            &format!("device_info.instruction_sets[{index}]"),
            instruction_set,
        );
    }
    if device.supported_apis.is_empty() {
        errors.push("device_info.supported_apis must not be empty".to_string());
    }
    for (index, api) in device.supported_apis.iter().enumerate() {
        require_non_empty(errors, &format!("device_info.supported_apis[{index}]"), api);
    }
}

fn validate_record(index: usize, record: &PerfExecutionRecord, errors: &mut Vec<String>) {
    let at = |field: &str| format!("records[{index}].{field}");

    require_non_empty(errors, &at("algorithm_id"), &record.algorithm_id);
    require_non_empty(
        errors,
        &at("requested_backend"),
        &record.requested_backend,
    );
    require_non_empty(errors, &at("actual_backend"), &record.actual_backend);

    if record.actual_backend.trim().eq_ignore_ascii_case("auto") {
        errors.push(format!(
            "{} must name the resolved backend, not `auto`",
            at("actual_backend")
        ));
    }

    match record.execution_status {
        ExecutionStatus::Succeeded | ExecutionStatus::Skipped => {
            if record.failure_kind.is_some() {
                errors.push(format!(
                    "{} must be null when execution_status is `{}`",
                    at("failure_kind"),
                    record.execution_status.as_str()
                ));
            }
        }
        ExecutionStatus::Failed => {
            if record.failure_kind.is_none() {
                errors.push(format!(
                    "{} is required when execution_status is `failed`",
                    at("failure_kind")
                ));
            }
        }
    }
    if record.execution_status == ExecutionStatus::Succeeded && record.sample_count == 0 {
        errors.push(format!(
            "{} must be greater than zero for a succeeded record",
            at("sample_count")
        ));
    }

    // Numeric sanity.
    for (field, value) in [
        ("cold_latency_ms", record.cold_latency_ms),
        ("warm_latency_ms", record.warm_latency_ms),
        ("p50_ms", record.p50_ms),
        ("p95_ms", record.p95_ms),
        ("p99_ms", record.p99_ms),
        ("kernel_execution_ms", record.kernel_execution_ms),
        ("output_ready_ms", record.output_ready_ms),
        ("interaction_latency_ms", record.interaction_latency_ms),
        ("throughput_mp_s", record.throughput_mp_s),
        ("power_watts", record.power_watts),
    ] {
        if let Some(value) = value {
            check_non_negative(errors, &at(field), value);
        }
    }
    if let Some(value) = record.temperature_c {
        if !value.is_finite() {
            errors.push(format!("{} must be finite, got {value}", at("temperature_c")));
        } else if !(-100.0..=300.0).contains(&value) {
            errors.push(format!(
                "{} must be within -100..=300 degrees Celsius, got {value}",
                at("temperature_c")
            ));
        }
    }
    if let Some(value) = record.parity_max_diff {
        check_non_negative(errors, &at("parity_max_diff"), value);
    }

    if let (Some(p50), Some(p95)) = (record.p50_ms, record.p95_ms) {
        if p50 > p95 {
            errors.push(format!(
                "{} ({p50}) must not exceed p95_ms ({p95})",
                at("p50_ms")
            ));
        }
    }
    if let (Some(p95), Some(p99)) = (record.p95_ms, record.p99_ms) {
        if p95 > p99 {
            errors.push(format!(
                "{} ({p95}) must not exceed p99_ms ({p99})",
                at("p95_ms")
            ));
        }
    }
    if let (Some(p50), Some(p99)) = (record.p50_ms, record.p99_ms) {
        if p50 > p99 {
            errors.push(format!(
                "{} ({p50}) must not exceed p99_ms ({p99})",
                at("p50_ms")
            ));
        }
    }

    // `null` <-> `missing_reasons` invariant.
    for (field, measured) in record.metric_presence() {
        match (measured, record.missing_reasons.get(field)) {
            (false, None) => errors.push(format!(
                "{} is null but has no missing_reasons entry",
                at(field)
            )),
            (false, Some(reason)) if reason.trim().is_empty() => errors.push(format!(
                "{} has an empty missing_reasons entry",
                at(field)
            )),
            (true, Some(_)) => errors.push(format!(
                "{} is measured but still listed in missing_reasons",
                at(field)
            )),
            _ => {}
        }
    }
    for key in record.missing_reasons.keys() {
        if !PERF_METRIC_FIELDS.contains(&key.as_str()) {
            errors.push(format!(
                "{} is not a known performance metric",
                at(&format!("missing_reasons[{key}]"))
            ));
        }
    }

    for key in record.effective_params.keys() {
        if key.trim().is_empty() {
            errors.push(format!(
                "{} contains an empty parameter name",
                at("effective_params")
            ));
        }
    }
}

fn check_non_negative(errors: &mut Vec<String>, location: &str, value: f64) {
    if !value.is_finite() {
        errors.push(format!("{location} must be finite, got {value}"));
    } else if value < 0.0 {
        errors.push(format!("{location} must be non-negative, got {value}"));
    }
}

fn validate_privacy(report: &PerfReport, errors: &mut Vec<String>) {
    let identity = &report.build_identity;
    for (field, value) in [
        ("aurora_version", &identity.aurora_version),
        ("git_sha", &identity.git_sha),
        ("autotune_version", &identity.autotune_version),
        ("build_number", &identity.build_number),
        ("test_suite_version", &identity.test_suite_version),
    ] {
        check_text_field(errors, &format!("build_identity.{field}"), value);
    }
    check_identifier_map(
        errors,
        "build_identity.algorithm_kernel_hashes",
        &identity.algorithm_kernel_hashes,
    );

    let device = &report.device_info;
    for (field, value) in [
        ("cpu_model", &device.cpu_model),
        ("gpu_model", &device.gpu_model),
        ("npu_model", &device.npu_model),
        ("arch", &device.arch),
        ("os_version", &device.os_version),
        ("driver_version", &device.driver_version),
    ] {
        check_text_field(errors, &format!("device_info.{field}"), value);
    }
    for (index, value) in device.instruction_sets.iter().enumerate() {
        check_text_field(
            errors,
            &format!("device_info.instruction_sets[{index}]"),
            value,
        );
    }
    for (index, value) in device.supported_apis.iter().enumerate() {
        check_text_field(errors, &format!("device_info.supported_apis[{index}]"), value);
    }

    for (index, record) in report.records.iter().enumerate() {
        let at = |field: &str| format!("records[{index}].{field}");
        check_text_field(errors, &at("algorithm_id"), &record.algorithm_id);
        check_text_field(errors, &at("requested_backend"), &record.requested_backend);
        check_text_field(errors, &at("actual_backend"), &record.actual_backend);
        if let Some(reason) = &record.fallback_reason {
            check_text_field(errors, &at("fallback_reason"), reason);
        }
        check_param_map(errors, &at("effective_params"), &record.effective_params);
        check_param_map(errors, &at("missing_reasons"), &record.missing_reasons);
    }
}

fn check_text_field(errors: &mut Vec<String>, location: &str, text: &str) {
    if let Some(sensitivity) = detect_sensitive(text) {
        errors.push(format!(
            "{location} contains an unsanitized {}: run `sanitize_perf_report` before publishing",
            sensitivity.description()
        ));
    }
}

fn check_identifier_map(
    errors: &mut Vec<String>,
    location: &str,
    map: &BTreeMap<String, String>,
) {
    for (key, value) in map {
        let field = format!("{location}[{key}]");
        check_text_field(errors, &field, key);
        check_text_field(errors, &field, value);
    }
}

fn check_param_map(errors: &mut Vec<String>, location: &str, map: &BTreeMap<String, String>) {
    for (key, value) in map {
        let field = format!("{location}[{key}]");
        if key_is_privacy_sensitive(key) {
            errors.push(format!(
                "{field} is a privacy-sensitive field (RAW/face/identity) and must be removed"
            ));
            continue;
        }
        check_text_field(errors, &field, key);
        check_text_field(errors, &field, value);
    }
}

// ───────────────────────────────── tests ────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_build_identity() -> BuildIdentity {
        BuildIdentity {
            aurora_version: "0.3.0".to_string(),
            git_sha: "9f2c1a7b4d6e8f0a1b3c5d7e9f1a2b4c6d8e0f1a".to_string(),
            autotune_version: "autotune-4".to_string(),
            build_number: "2026.11.29-1042".to_string(),
            test_suite_version: "suite-12".to_string(),
            algorithm_kernel_hashes: BTreeMap::from([(
                "ai_denoise".to_string(),
                "sha256:00112233445566778899aabbccddeeff".to_string(),
            )]),
        }
    }

    fn sample_device_info() -> DeviceInfo {
        DeviceInfo {
            cpu_model: "AMD Ryzen 9 7950X".to_string(),
            gpu_model: "NVIDIA GeForce RTX 4090".to_string(),
            npu_model: String::new(),
            arch: "x86_64".to_string(),
            os_version: "Windows 11 26200".to_string(),
            driver_version: "551.23".to_string(),
            instruction_sets: vec!["avx2".to_string(), "fma".to_string()],
            ram_bytes: 64 * 1024 * 1024 * 1024,
            vram_bytes: Some(24 * 1024 * 1024 * 1024),
            shared_mem_bytes: None,
            supported_apis: vec![
                "cuda".to_string(),
                "directml".to_string(),
                "cpu".to_string(),
            ],
        }
    }

    fn sample_record() -> PerfExecutionRecord {
        let mut record = PerfExecutionRecord::new("ai_denoise", "auto", "cuda");
        record.sample_count = 32;
        record.parity_passed = Some(true);
        record.parity_max_diff = Some(0.0004);
        record.cold_latency_ms = Some(21.4);
        record.mark_measured("cold_latency_ms");
        record.warm_latency_ms = Some(9.8);
        record.mark_measured("warm_latency_ms");
        record.p50_ms = Some(9.5);
        record.mark_measured("p50_ms");
        record.p95_ms = Some(11.2);
        record.mark_measured("p95_ms");
        record.p99_ms = Some(12.0);
        record.mark_measured("p99_ms");
        record
    }

    fn sample_report() -> PerfReport {
        PerfReport::new(
            sample_build_identity(),
            sample_device_info(),
            vec![sample_record()],
        )
    }

    #[test]
    fn schema_version_constants_are_stable() {
        assert_eq!(PERF_REPORT_SCHEMA_VERSION, "aurora.perf_report.v1");
        assert_eq!(PERF_REPORT_SCHEMA_VERSION_V0, "aurora.perf_report.v0");
        assert_eq!(PERF_METRIC_FIELDS.len(), 15);
    }

    #[test]
    fn well_formed_report_passes_validation() {
        validate_perf_report(&sample_report()).expect("sample report should be valid");
    }

    #[test]
    fn report_round_trips_through_json() {
        let report = sample_report();
        let json = report.to_json().expect("serialize");
        let parsed = PerfReport::from_json(&json).expect("deserialize");
        assert_eq!(report, parsed);
        validate_perf_report(&parsed).expect("round-tripped report should be valid");
    }

    #[test]
    fn unmeasured_metrics_serialize_as_null_and_keep_reasons() {
        let mut record = PerfExecutionRecord::new("hdr_merge", "cuda", "cpu");
        record.execution_status = ExecutionStatus::Failed;
        record.failure_kind = Some(PerfFailureKind::OutOfMemory);
        record.fallback_reason = Some("vram budget exhausted".to_string());
        record.sample_count = 0;

        let json = serde_json::to_string(&record).expect("serialize");
        assert!(json.contains("\"cold_latency_ms\":null"));
        assert!(json.contains("\"p99_ms\":null"));
        assert!(json.contains("\"peak_vram_bytes\":null"));
        assert!(json.contains("\"missing_reasons\""));

        let parsed: PerfExecutionRecord = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(parsed.cold_latency_ms, None);
        assert_eq!(
            parsed
                .missing_reasons
                .get("cold_latency_ms")
                .map(String::as_str),
            Some(MISSING_REASON_NOT_MEASURED)
        );
        assert_eq!(
            parsed.missing_reasons.get("peak_vram_bytes").map(String::as_str),
            Some(MISSING_REASON_NOT_MEASURED)
        );
    }

    #[test]
    fn validation_rejects_null_metric_without_reason() {
        let mut report = sample_report();
        // `mark_measured` removed the reason; nulling the value now leaves the
        // record inconsistent.
        report.records[0].warm_latency_ms = None;
        let errors = validate_perf_report(&report).expect_err("must reject");
        assert!(
            errors
                .iter()
                .any(|error| error.contains("warm_latency_ms") && error.contains("missing_reasons")),
            "{errors:?}"
        );
    }

    #[test]
    fn validation_rejects_reason_for_measured_metric() {
        let mut report = sample_report();
        report.records[0].mark_missing("p50_ms", "re-measured after calibration");
        let errors = validate_perf_report(&report).expect_err("must reject");
        assert!(
            errors.iter().any(|error| error.contains("p50_ms")
                && error.contains("still listed in missing_reasons")),
            "{errors:?}"
        );
    }

    #[test]
    fn validation_rejects_unknown_missing_reason_key() {
        let mut report = sample_report();
        report.records[0]
            .missing_reasons
            .insert("mystery_metric".to_string(), "n/a".to_string());
        let errors = validate_perf_report(&report).expect_err("must reject");
        assert!(
            errors
                .iter()
                .any(|error| error.contains("mystery_metric")
                    && error.contains("not a known performance metric")),
            "{errors:?}"
        );
    }

    #[test]
    fn validation_rejects_inverted_percentiles() {
        let mut report = sample_report();
        report.records[0].p95_ms = Some(5.0);
        let errors = validate_perf_report(&report).expect_err("must reject");
        assert!(
            errors.iter().any(|error| error.contains("p95_ms")),
            "{errors:?}"
        );
    }

    #[test]
    fn failure_kind_serializes_snake_case() {
        let json = serde_json::to_string(&PerfFailureKind::TimeoutOrCancelled).expect("serialize");
        assert_eq!(json, "\"timeout_or_cancelled\"");
        let parsed: PerfFailureKind = serde_json::from_str("\"out_of_memory\"").expect("parse");
        assert_eq!(parsed, PerfFailureKind::OutOfMemory);
    }

    #[test]
    fn sanitizer_redacts_paths_in_free_form_fields() {
        let mut report = sample_report();
        report.records[0].effective_params.insert(
            "model_cache".to_string(),
            "C:\\Users\\alice\\AppData\\Local\\Aurora\\cache.bin".to_string(),
        );
        report.records[0].fallback_reason =
            Some("/home/alice/models/denoise.onnx was missing".to_string());

        // The unsafe report must be rejected before sanitization.
        let errors = validate_perf_report(&report).expect_err("unsanitized report must fail");
        assert!(
            errors
                .iter()
                .any(|error| error.contains("local file path")),
            "{errors:?}"
        );

        sanitize_perf_report(&mut report);

        assert_eq!(
            report.records[0]
                .effective_params
                .get("model_cache")
                .map(String::as_str),
            Some(REDACTED_PATH)
        );
        assert_eq!(
            report.records[0].fallback_reason.as_deref(),
            Some(REDACTED_PATH)
        );
        let json = report.to_json_compact().expect("serialize");
        assert!(!json.contains("alice"));
        assert!(!json.contains("AppData"));
        assert!(!json.contains("/home/"));
        validate_perf_report(&report).expect("sanitized report must validate");
    }

    #[test]
    fn sanitizer_drops_raw_face_and_serial_fields() {
        let mut report = sample_report();
        let record = &mut report.records[0];
        record
            .effective_params
            .insert("face_landmark_model".to_string(), "landmark_v3".to_string());
        record
            .effective_params
            .insert("raw_data".to_string(), "0xdeadbeef".to_string());
        record
            .effective_params
            .insert("device_serial".to_string(), "SN-123456789".to_string());
        record
            .effective_params
            .insert("camera_id".to_string(), "serial=SN-987654321".to_string());
        record
            .effective_params
            .insert("strength".to_string(), "0.7".to_string());

        sanitize_perf_report(&mut report);

        let params = &report.records[0].effective_params;
        assert!(!params.contains_key("face_landmark_model"));
        assert!(!params.contains_key("raw_data"));
        assert!(!params.contains_key("device_serial"));
        assert_eq!(params.get("camera_id").map(String::as_str), Some(REDACTED_SERIAL));
        assert_eq!(params.get("strength").map(String::as_str), Some("0.7"));
        validate_perf_report(&report).expect("sanitized report must validate");
    }

    #[test]
    fn validation_rejects_privacy_sensitive_parameter_key() {
        let mut report = sample_report();
        report.records[0]
            .effective_params
            .insert("face_embedding".to_string(), "v1".to_string());
        let errors = validate_perf_report(&report).expect_err("must reject");
        assert!(
            errors.iter().any(|error| error.contains("privacy-sensitive")),
            "{errors:?}"
        );
    }

    #[test]
    fn sanitizer_redacts_environment_references() {
        let mut report = sample_report();
        report.records[0].effective_params.insert(
            "model_root_hint".to_string(),
            "%USERPROFILE%\\aurora\\models".to_string(),
        );
        report.records[0].effective_params.insert(
            "backend_override".to_string(),
            "CUDA_VISIBLE_DEVICES=0".to_string(),
        );

        sanitize_perf_report(&mut report);

        let params = &report.records[0].effective_params;
        assert_eq!(
            params.get("model_root_hint").map(String::as_str),
            Some(REDACTED_ENV)
        );
        assert_eq!(
            params.get("backend_override").map(String::as_str),
            Some(REDACTED_ENV)
        );
        validate_perf_report(&report).expect("sanitized report must validate");
    }

    #[test]
    fn sanitizer_covers_build_identity_and_device_strings() {
        let mut report = sample_report();
        report.build_identity.git_sha = "C:\\Users\\alice\\repo".to_string();
        report.device_info.gpu_model = "GPU serial=SN-42".to_string();
        report
            .device_info
            .supported_apis
            .push("/home/alice/sdk/libcuda.so".to_string());

        sanitize_perf_report(&mut report);

        assert_eq!(report.build_identity.git_sha, REDACTED_PATH);
        assert_eq!(report.device_info.gpu_model, REDACTED_SERIAL);
        assert!(
            report
                .device_info
                .supported_apis
                .iter()
                .all(|api| !api.contains("alice")),
            "{:?}",
            report.device_info.supported_apis
        );
        validate_perf_report(&report).expect("sanitized report must validate");
    }

    #[test]
    fn sanitizer_is_idempotent() {
        let mut report = sample_report();
        report.records[0].effective_params.insert(
            "model_cache".to_string(),
            "C:\\Users\\alice\\cache.bin".to_string(),
        );
        sanitize_perf_report(&mut report);
        let once = report.clone();
        sanitize_perf_report(&mut report);
        assert_eq!(once, report);
    }

    #[test]
    fn v0_report_migrates_to_v1() {
        let legacy = serde_json::json!({
            "schema_version": "aurora.perf_report.v0",
            "build_identity": {
                "aurora_version": "0.2.9",
                "git_sha": "abcdef1234567890abcdef1234567890abcdef12",
                "autotune_version": "autotune-3",
                "build_id": "2026.11.01-900",
                "test_suite_version": "suite-11",
                "algorithm_kernel_hashes": { "ai_denoise": "sha256:0011" }
            },
            "device_info": {
                "cpu": "Intel Core i9-13900K",
                "gpu": "NVIDIA GeForce RTX 4080",
                "npu": "",
                "arch": "x86_64",
                "os": "Windows 11 26100",
                "driver_version": "546.33",
                "instruction_sets": ["avx2"],
                "ram_bytes": 34359738368u64,
                "vram_bytes": 17179869184u64,
                "shared_mem_bytes": null,
                "supported_apis": ["cuda"]
            },
            "records": [{
                "algorithm_id": "ai_denoise",
                "backend": "cuda",
                "effective_params": { "strength": "0.6" },
                "status": "failed",
                "error": "device lost during kernel",
                "latency_ms": 14.2,
                "sample_count": 4
            }]
        });

        let report =
            parse_perf_report_json(&legacy.to_string()).expect("v0 report should migrate");

        assert_eq!(report.schema_version, PERF_REPORT_SCHEMA_VERSION);
        assert!(report.is_current_schema());
        assert_eq!(report.build_identity.build_number, "2026.11.01-900");
        assert_eq!(report.device_info.cpu_model, "Intel Core i9-13900K");
        assert_eq!(report.device_info.os_version, "Windows 11 26100");

        let record = &report.records[0];
        assert_eq!(record.requested_backend, "cuda");
        assert_eq!(record.actual_backend, "cuda");
        assert_eq!(record.execution_status, ExecutionStatus::Failed);
        assert_eq!(record.failure_kind, Some(PerfFailureKind::DeviceLost));
        assert_eq!(record.warm_latency_ms, Some(14.2));
        assert!(!record.missing_reasons.contains_key("warm_latency_ms"));
        assert_eq!(record.missing_reasons.len(), PERF_METRIC_FIELDS.len() - 1);

        validate_perf_report(&report).expect("migrated report must validate");
    }

    #[test]
    fn validation_rejects_unmigrated_v0_report() {
        let mut report = sample_report();
        report.schema_version = PERF_REPORT_SCHEMA_VERSION_V0.to_string();
        let errors = validate_perf_report(&report).expect_err("must reject");
        assert!(
            errors.iter().any(|error| error.contains("must be migrated")),
            "{errors:?}"
        );
    }

    #[test]
    fn parse_rejects_unknown_schema_version() {
        let json = serde_json::json!({
            "schema_version": "aurora.perf_report.v99",
            "build_identity": {},
            "device_info": {},
            "records": []
        });
        let errors = parse_perf_report_json(&json.to_string()).expect_err("must reject");
        assert!(
            errors[0].contains("unsupported performance report schema version"),
            "{errors:?}"
        );
    }

    #[test]
    fn parse_rejects_missing_schema_version() {
        let json = r#"{"build_identity":{},"device_info":{},"records":[]}"#;
        let errors = parse_perf_report_json(json).expect_err("must reject");
        assert!(errors[0].contains("schema_version"), "{errors:?}");
    }
}
