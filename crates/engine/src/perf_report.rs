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
//!
//! # Interaction latency chain (I01)
//!
//! [`PerfReport`] answers "how fast is one algorithm on one device". The
//! interactive viewer needs the other half: where a single gesture spends its
//! time from the pointer event to the presented frame. [`LatencyChain`] stamps
//! seven ordered boundaries — [`LatencyStage::UserInput`], request queued,
//! compute start, GPU complete, result received, texture upload and present —
//! and derives two numbers that must never be conflated:
//!
//! * [`LatencyChain::operator_nanos`] — compute start to result received, the
//!   pure operator/engine cost (GPU work included, queueing excluded);
//! * [`LatencyChain::perceived_nanos`] — user input to present, the latency the
//!   operator actually feels.
//!
//! [`LatencyRecorder`] keeps a bounded ring of finished chains and
//! [`LatencySummary`] reports nearest-rank P50/P95/P99 for every segment, with
//! `null` for a segment no chain observed (a CPU-only path has no
//! `gpu_ms`, exactly like the `null`-means-not-measured rule above). The
//! [`LATENCY_CHAIN_SCHEMA_VERSION`] envelope is versioned separately so a
//! renderer can publish frame latency without fabricating a device record.
//! Chains carry only numbers: no paths, pixels or identity data.
//!
//! The frame-level extension ([`FrameTrace`], [`FrameLatencyRecorder`],
//! [`FrameInteractionSummary`]) widens that to the whole interaction pipeline —
//! input, queue/coalesce, CPU prepare, GPU submit/complete, transfer, output,
//! texture upload, compositor submit and (only when really observable) present
//! — and joins every stage by one [`FrameId`]. Request input/coalesce/cancel/
//! drop counters are part of the ledger, and an unobservable present is marked
//! [`PresentSource::PresentProxy`] instead of being reported as presentation
//! latency.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};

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

// ───────────────────── interaction latency chain (I01) ──────────────────────

/// Wire schema identifier for the standalone interaction-latency envelope.
/// It is versioned independently of [`PERF_REPORT_SCHEMA_VERSION`] because it
/// describes frames, not algorithm/device executions.
pub const LATENCY_CHAIN_SCHEMA_VERSION: &str = "aurora.latency_chain.v1";

/// The fixed boundaries of one interactive request.
///
/// Declaration order is chronological order: [`LatencyChain::mark`] rejects a
/// stamp that would place a stage before an already recorded earlier stage (or
/// after a later one), and the derived segments rely on this order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum LatencyStage {
    /// The gesture produced a new value (timestamp of the pointer/key event).
    UserInput = 0,
    /// The request entered the engine queue.
    RequestQueued = 1,
    /// A worker picked the request up and started decoding/rendering/compute.
    ComputeStart = 2,
    /// The GPU kernel(s) signalled completion. A CPU-only path has no such
    /// boundary, so the segment stays `null` rather than reporting the CPU
    /// time under a GPU name.
    GpuComplete = 3,
    /// The engine handed the finished pixels back to the caller.
    ResultReceived = 4,
    /// The frame's pixels reached a GPU texture.
    TextureUpload = 5,
    /// The compositor presented the frame on screen.
    Present = 6,
}

impl LatencyStage {
    /// Every stage, in chronological order.
    pub const ALL: [Self; 7] = [
        Self::UserInput,
        Self::RequestQueued,
        Self::ComputeStart,
        Self::GpuComplete,
        Self::ResultReceived,
        Self::TextureUpload,
        Self::Present,
    ];

    /// Number of boundaries in a chain.
    pub const COUNT: usize = Self::ALL.len();

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UserInput => "user_input",
            Self::RequestQueued => "request_queued",
            Self::ComputeStart => "compute_start",
            Self::GpuComplete => "gpu_complete",
            Self::ResultReceived => "result_received",
            Self::TextureUpload => "texture_upload",
            Self::Present => "present",
        }
    }

    /// The next boundary in the chain, or `None` after [`Self::Present`].
    pub const fn next(self) -> Option<Self> {
        match self {
            Self::UserInput => Some(Self::RequestQueued),
            Self::RequestQueued => Some(Self::ComputeStart),
            Self::ComputeStart => Some(Self::GpuComplete),
            Self::GpuComplete => Some(Self::ResultReceived),
            Self::ResultReceived => Some(Self::TextureUpload),
            Self::TextureUpload => Some(Self::Present),
            Self::Present => None,
        }
    }
}

/// The timestamps of one interactive request, as monotonic nanosecond offsets
/// from the gesture that created it.
///
/// A stage that the current path did not observe stays `None`; nothing is ever
/// estimated. Two stages may share a timestamp (a present without an explicit
/// upload step), which keeps the chain valid but makes that segment zero.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatencyChain {
    /// Indexed by [`LatencyStage::index`]. Serialized in full, so a consumer
    /// sees every boundary, including the ones this path did not observe.
    marks_nanos: [Option<u64>; LatencyStage::COUNT],
}

impl Default for LatencyChain {
    fn default() -> Self {
        // A manual impl because `[T; N]: Default` is not guaranteed for every
        // array length the standard library could later support.
        Self {
            marks_nanos: [None; LatencyStage::COUNT],
        }
    }
}

impl LatencyChain {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record `stage` at `at_nanos` (an absolute monotonic offset).
    ///
    /// Returns `false` and leaves the chain unchanged when the stamp would
    /// break chronological order: earlier recorded stages must be `<=` it and
    /// later recorded stages must be `>=` it. Equal timestamps are accepted.
    pub fn mark(&mut self, stage: LatencyStage, at_nanos: u64) -> bool {
        if !self.fits(stage, at_nanos) {
            return false;
        }
        self.marks_nanos[stage.index()] = Some(at_nanos);
        true
    }

    fn fits(&self, stage: LatencyStage, at_nanos: u64) -> bool {
        let index = stage.index();
        self.marks_nanos[..index]
            .iter()
            .flatten()
            .all(|&earlier| at_nanos >= earlier)
            && self.marks_nanos[index + 1..]
                .iter()
                .flatten()
                .all(|&later| at_nanos <= later)
    }

    /// The raw stamp of `stage`, if it was observed.
    pub fn stage_nanos(&self, stage: LatencyStage) -> Option<u64> {
        self.marks_nanos[stage.index()]
    }

    pub fn has(&self, stage: LatencyStage) -> bool {
        self.stage_nanos(stage).is_some()
    }

    /// No boundary was observed.
    pub fn is_empty(&self) -> bool {
        self.marks_nanos.iter().all(Option::is_none)
    }

    /// Every boundary, including the GPU-only one, was observed.
    pub fn is_complete(&self) -> bool {
        self.marks_nanos.iter().all(Option::is_some)
    }

    /// Nanoseconds between two observed boundaries, or `None` when either is
    /// missing or `to` precedes `from`.
    pub fn duration_nanos(&self, from: LatencyStage, to: LatencyStage) -> Option<u64> {
        if from > to {
            return None;
        }
        Some(self.stage_nanos(to)?.checked_sub(self.stage_nanos(from)?)?)
    }

    /// Pointer event to queue insertion.
    pub fn input_to_queue_nanos(&self) -> Option<u64> {
        self.duration_nanos(LatencyStage::UserInput, LatencyStage::RequestQueued)
    }

    /// Queue insertion to the worker starting the request.
    pub fn queue_wait_nanos(&self) -> Option<u64> {
        self.duration_nanos(LatencyStage::RequestQueued, LatencyStage::ComputeStart)
    }

    /// Compute start to result received: the engine/operator cost. This
    /// includes GPU execution but excludes queueing, readback-to-texture hand-off
    /// and present. Use [`Self::perceived_nanos`] for what the user feels.
    pub fn operator_nanos(&self) -> Option<u64> {
        self.duration_nanos(LatencyStage::ComputeStart, LatencyStage::ResultReceived)
    }

    /// Compute start to GPU completion. `None` on a CPU-only path.
    pub fn gpu_nanos(&self) -> Option<u64> {
        self.duration_nanos(LatencyStage::ComputeStart, LatencyStage::GpuComplete)
    }

    /// GPU completion to the engine returning the pixels.
    pub fn readback_nanos(&self) -> Option<u64> {
        self.duration_nanos(LatencyStage::GpuComplete, LatencyStage::ResultReceived)
    }

    /// Result hand-off to a GPU texture.
    pub fn texture_upload_nanos(&self) -> Option<u64> {
        self.duration_nanos(LatencyStage::ResultReceived, LatencyStage::TextureUpload)
    }

    /// Texture upload to on-screen present.
    pub fn present_nanos(&self) -> Option<u64> {
        self.duration_nanos(LatencyStage::TextureUpload, LatencyStage::Present)
    }

    /// Pointer event to on-screen present: the end-to-end perceived latency.
    pub fn perceived_nanos(&self) -> Option<u64> {
        self.duration_nanos(LatencyStage::UserInput, LatencyStage::Present)
    }

    /// Queue insertion to present: perceived latency without the input
    /// coalescing delay before the request existed.
    pub fn queued_to_present_nanos(&self) -> Option<u64> {
        self.duration_nanos(LatencyStage::RequestQueued, LatencyStage::Present)
    }

    /// Work that sits outside the operator: perceived latency minus operator
    /// time (queueing, hand-off, upload, compositor). `None` unless both the
    /// operator and the present boundary were observed.
    pub fn presentation_overhead_nanos(&self) -> Option<u64> {
        Some(self.perceived_nanos()?.checked_sub(self.operator_nanos()?)?)
    }
}

/// Nearest-rank statistics of one duration series, in milliseconds.
///
/// Ordering is guaranteed by construction (`p50 <= p95 <= p99`), because the
/// percentile function is monotonic in `p`. Samples are the subset of recorded
/// chains that observed both endpoints of the segment.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatencyPercentiles {
    pub samples: u32,
    pub min_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
    pub mean_ms: f64,
}

impl LatencyPercentiles {
    /// `None` for an empty series, so "not measured" never becomes zero.
    pub fn from_nanos(samples: &[u64]) -> Option<Self> {
        if samples.is_empty() {
            return None;
        }
        let mut sorted: Vec<f64> = samples
            .iter()
            .map(|&nanos| nanos as f64 / 1_000_000.0)
            .collect();
        sorted.sort_by(f64::total_cmp);
        let mean_ms = sorted.iter().sum::<f64>() / sorted.len() as f64;
        Some(Self {
            samples: u32::try_from(sorted.len()).unwrap_or(u32::MAX),
            min_ms: sorted[0],
            p50_ms: nearest_rank(&sorted, 50.0),
            p95_ms: nearest_rank(&sorted, 95.0),
            p99_ms: nearest_rank(&sorted, 99.0),
            max_ms: sorted[sorted.len() - 1],
            mean_ms,
        })
    }
}

/// Nearest-rank percentile: the `ceil(p/100 * n)`-th smallest value (1-based),
/// clamped to `[1, n]`. Monotone in `p`, so `p50 <= p95 <= p99` holds.
fn nearest_rank(sorted: &[f64], percent: f64) -> f64 {
    let n = sorted.len();
    let rank = ((percent / 100.0) * n as f64).ceil() as usize;
    sorted[rank.clamp(1, n) - 1]
}

/// P50/P95/P99 for every segment of the chain.
///
/// Each field is `None` when no recorded chain observed both of its endpoints
/// (for example a CPU-only run has no `gpu_ms`). The summary never substitutes
/// a neighbouring segment or a zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LatencySummary {
    /// Chains in the recorder.
    #[serde(default)]
    pub total_chains: u32,
    /// Chains that observed every boundary, `Present` included.
    #[serde(default)]
    pub complete_chains: u32,
    #[serde(default)]
    pub input_to_queue_ms: Option<LatencyPercentiles>,
    #[serde(default)]
    pub queue_wait_ms: Option<LatencyPercentiles>,
    /// Operator cost: compute start to result received.
    #[serde(default)]
    pub operator_ms: Option<LatencyPercentiles>,
    #[serde(default)]
    pub gpu_ms: Option<LatencyPercentiles>,
    #[serde(default)]
    pub readback_ms: Option<LatencyPercentiles>,
    #[serde(default)]
    pub texture_upload_ms: Option<LatencyPercentiles>,
    #[serde(default)]
    pub present_ms: Option<LatencyPercentiles>,
    /// End-to-end perceived latency: user input to present.
    #[serde(default)]
    pub perceived_ms: Option<LatencyPercentiles>,
    /// Perceived latency minus operator cost.
    #[serde(default)]
    pub presentation_overhead_ms: Option<LatencyPercentiles>,
}

impl LatencySummary {
    /// `(name, percentiles)` for every segment, in reporting order.
    pub fn segments(&self) -> [(&'static str, Option<LatencyPercentiles>); 9] {
        [
            ("input_to_queue_ms", self.input_to_queue_ms),
            ("queue_wait_ms", self.queue_wait_ms),
            ("operator_ms", self.operator_ms),
            ("gpu_ms", self.gpu_ms),
            ("readback_ms", self.readback_ms),
            ("texture_upload_ms", self.texture_upload_ms),
            ("present_ms", self.present_ms),
            ("perceived_ms", self.perceived_ms),
            ("presentation_overhead_ms", self.presentation_overhead_ms),
        ]
    }
}

/// Versioned envelope for one latency summary, mirroring [`PerfReport`]'s
/// schema field so consumers never have to guess a shape.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatencyReport {
    pub schema_version: String,
    pub summary: LatencySummary,
}

impl LatencyReport {
    pub fn new(summary: LatencySummary) -> Self {
        Self {
            schema_version: LATENCY_CHAIN_SCHEMA_VERSION.to_string(),
            summary,
        }
    }

    pub fn is_current_schema(&self) -> bool {
        self.schema_version == LATENCY_CHAIN_SCHEMA_VERSION
    }

    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn from_json(text: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(text)
    }
}

/// Bounded ring of finished chains.
///
/// Not internally synchronized: each request is recorded by the thread that
/// owns the chain, and the ring is read when a summary is taken. The bound is
/// what keeps a long session from growing without limit.
#[derive(Clone, Debug)]
pub struct LatencyRecorder {
    capacity: usize,
    chains: VecDeque<LatencyChain>,
}

impl LatencyRecorder {
    /// `capacity` is clamped to at least one chain.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            chains: VecDeque::new(),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.chains.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chains.is_empty()
    }

    pub fn clear(&mut self) {
        self.chains.clear();
    }

    /// Keep `chain`, evicting the oldest when full. A chain with no marks is
    /// ignored (it cannot contribute to any segment) and returns `false`.
    pub fn record(&mut self, chain: LatencyChain) -> bool {
        if chain.is_empty() {
            return false;
        }
        if self.chains.len() == self.capacity {
            self.chains.pop_front();
        }
        self.chains.push_back(chain);
        true
    }

    /// Oldest first.
    pub fn chains(&self) -> impl ExactSizeIterator<Item = &LatencyChain> + '_ {
        self.chains.iter()
    }

    /// Nearest-rank P50/P95/P99 for every segment over the retained chains.
    pub fn summary(&self) -> LatencySummary {
        fn percentiles(
            chains: &VecDeque<LatencyChain>,
            segment: fn(&LatencyChain) -> Option<u64>,
        ) -> Option<LatencyPercentiles> {
            let samples: Vec<u64> = chains.iter().filter_map(segment).collect();
            LatencyPercentiles::from_nanos(&samples)
        }

        LatencySummary {
            total_chains: u32::try_from(self.chains.len()).unwrap_or(u32::MAX),
            complete_chains: u32::try_from(
                self.chains
                    .iter()
                    .filter(|chain| chain.is_complete())
                    .count(),
            )
            .unwrap_or(u32::MAX),
            input_to_queue_ms: percentiles(&self.chains, LatencyChain::input_to_queue_nanos),
            queue_wait_ms: percentiles(&self.chains, LatencyChain::queue_wait_nanos),
            operator_ms: percentiles(&self.chains, LatencyChain::operator_nanos),
            gpu_ms: percentiles(&self.chains, LatencyChain::gpu_nanos),
            readback_ms: percentiles(&self.chains, LatencyChain::readback_nanos),
            texture_upload_ms: percentiles(&self.chains, LatencyChain::texture_upload_nanos),
            present_ms: percentiles(&self.chains, LatencyChain::present_nanos),
            perceived_ms: percentiles(&self.chains, LatencyChain::perceived_nanos),
            presentation_overhead_ms: percentiles(
                &self.chains,
                LatencyChain::presentation_overhead_nanos,
            ),
        }
    }
}

/// Stamps a [`LatencyChain`] from one monotonic origin.
///
/// Construct it where the input event is received, call [`Self::mark`] at each
/// boundary, and hand [`Self::into_chain`] to a [`LatencyRecorder`] once the
/// frame is presented (or dropped).
#[derive(Clone, Debug)]
pub struct LatencyProbe {
    origin: std::time::Instant,
    chain: LatencyChain,
}

impl LatencyProbe {
    /// Starts the chain now, stamping [`LatencyStage::UserInput`] at zero.
    pub fn start() -> Self {
        Self::start_at(std::time::Instant::now())
    }

    /// Starts the chain from a caller-supplied origin, so the input timestamp
    /// can be the event's own arrival time rather than this call's.
    pub fn start_at(origin: std::time::Instant) -> Self {
        let mut chain = LatencyChain::new();
        let _ = chain.mark(LatencyStage::UserInput, 0);
        Self { origin, chain }
    }

    /// Stamp `stage` with the elapsed time since the origin. Returns `false`
    /// when that would break chronological order.
    pub fn mark(&mut self, stage: LatencyStage) -> bool {
        self.mark_elapsed(stage, self.origin.elapsed())
    }

    /// Stamp `stage` with an explicit elapsed time since the origin.
    pub fn mark_elapsed(&mut self, stage: LatencyStage, since_origin: std::time::Duration) -> bool {
        let nanos = u64::try_from(since_origin.as_nanos()).unwrap_or(u64::MAX);
        self.chain.mark(stage, nanos)
    }

    pub fn chain(&self) -> &LatencyChain {
        &self.chain
    }

    pub fn into_chain(self) -> LatencyChain {
        self.chain
    }
}

/// Validate a [`LatencySummary`] before it is published.
///
/// Mirrors [`validate_perf_report`]'s rules: counts must be consistent, every
/// present statistic must be finite and non-negative, and the rank ordering
/// (`min <= p50 <= p95 <= p99 <= max`, mean inside the range) must hold.
/// Returns every problem, so a producer can fix a batch in one pass.
pub fn validate_latency_summary(summary: &LatencySummary) -> Result<(), Vec<String>> {
    let mut errors = Vec::new();

    if summary.complete_chains > summary.total_chains {
        errors.push(format!(
            "complete_chains ({}) must not exceed total_chains ({})",
            summary.complete_chains, summary.total_chains
        ));
    }

    for (name, percentiles) in summary.segments() {
        let Some(percentiles) = percentiles else {
            continue;
        };
        if percentiles.samples == 0 {
            errors.push(format!("{name}.samples must be greater than zero"));
        }
        for (field, value) in [
            ("min_ms", percentiles.min_ms),
            ("p50_ms", percentiles.p50_ms),
            ("p95_ms", percentiles.p95_ms),
            ("p99_ms", percentiles.p99_ms),
            ("max_ms", percentiles.max_ms),
            ("mean_ms", percentiles.mean_ms),
        ] {
            if !value.is_finite() {
                errors.push(format!("{name}.{field} must be finite, got {value}"));
            } else if value < 0.0 {
                errors.push(format!("{name}.{field} must be non-negative, got {value}"));
            }
        }
        if percentiles.p50_ms > percentiles.p95_ms
            || percentiles.p95_ms > percentiles.p99_ms
        {
            errors.push(format!(
                "{name} percentiles are not ordered: p50={} p95={} p99={}",
                percentiles.p50_ms, percentiles.p95_ms, percentiles.p99_ms
            ));
        }
        if percentiles.min_ms > percentiles.p50_ms {
            errors.push(format!(
                "{name}.min_ms ({}) must not exceed p50_ms ({})",
                percentiles.min_ms, percentiles.p50_ms
            ));
        }
        if percentiles.p99_ms > percentiles.max_ms {
            errors.push(format!(
                "{name}.p99_ms ({}) must not exceed max_ms ({})",
                percentiles.p99_ms, percentiles.max_ms
            ));
        }
        if percentiles.mean_ms < percentiles.min_ms || percentiles.mean_ms > percentiles.max_ms {
            errors.push(format!(
                "{name}.mean_ms ({}) must lie within [min_ms, max_ms]",
                percentiles.mean_ms
            ));
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

// ───────────────── frame-level interaction chain (A04) ──────────────────────
//
// [`LatencyChain`] above is the original seven-boundary viewer probe. The
// product interaction path needs more: one gesture may be coalesced with newer
// input, prepared on the CPU, submitted to and completed on the GPU, copied
// between CPU and GPU, handed off as an output plane, uploaded as a texture,
// submitted to the compositor and only then actually presented. This section
// models that full path, ties every frame to a [`FrameId`], and keeps the
// request accounting (input / coalesce / cancel / drop) explicit so a low P95
// cannot be manufactured by silently throwing requests away.
//
// A host that cannot observe the real screen-presentation timestamp must leave
// [`FrameStage::Present`] unmarked and declare a [`PresentSource::PresentProxy`]
// with a note. Proxy frames are summarised separately in
// [`FrameInteractionSummary::perceived_proxy_ms`]; they never enter
// `present_ms` or `perceived_measured_ms`.

/// Current wire schema identifier for the frame-level interaction trace.
pub const INTERACTION_FRAME_SCHEMA_VERSION: &str = "aurora.interaction_frame.v1";

/// Stable identity of one interactive frame.
///
/// The id is assigned when the input event that will produce the frame arrives
/// and is carried through every stage, so CPU, GPU, transfer, upload and
/// compositor records can be joined without matching on timestamps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct FrameId(pub u64);

impl FrameId {
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

impl std::fmt::Display for FrameId {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "frame#{}", self.0)
    }
}

/// The ordered boundaries of one interactive frame.
///
/// Declaration order is chronological order. A stage the current path does not
/// have (for example [`FrameStage::GpuSubmit`] on a CPU-only render) stays
/// `None`; nothing is estimated. Coalescing and cancellation are *counts*, not
/// timestamps, and live in [`RequestAccounting`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum FrameStage {
    /// The pointer/key event that produced this frame.
    UserInput = 0,
    /// The request entered the engine queue.
    RequestQueued = 1,
    /// The worker began CPU-side preparation (decode, develop setup, uniforms).
    CpuPrepare = 2,
    /// Work was submitted to the GPU.
    GpuSubmit = 3,
    /// The GPU signalled completion.
    GpuComplete = 4,
    /// CPU<->GPU transfer finished (readback of the output plane).
    TransferComplete = 5,
    /// The engine handed the finished output plane back to the caller.
    OutputReady = 6,
    /// The output plane reached a GPU texture.
    TextureUpload = 7,
    /// The compositor accepted the frame for the next display cycle.
    CompositorSubmit = 8,
    /// The frame was actually presented on screen. Only valid when the host can
    /// observe the real presentation timestamp; otherwise the chain stays at
    /// [`FrameStage::CompositorSubmit`] and uses a proxy.
    Present = 9,
}

impl FrameStage {
    /// Every boundary, in chronological order.
    pub const ALL: [Self; 10] = [
        Self::UserInput,
        Self::RequestQueued,
        Self::CpuPrepare,
        Self::GpuSubmit,
        Self::GpuComplete,
        Self::TransferComplete,
        Self::OutputReady,
        Self::TextureUpload,
        Self::CompositorSubmit,
        Self::Present,
    ];

    /// Number of boundaries in a frame chain.
    pub const COUNT: usize = Self::ALL.len();

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UserInput => "user_input",
            Self::RequestQueued => "request_queued",
            Self::CpuPrepare => "cpu_prepare",
            Self::GpuSubmit => "gpu_submit",
            Self::GpuComplete => "gpu_complete",
            Self::TransferComplete => "transfer_complete",
            Self::OutputReady => "output_ready",
            Self::TextureUpload => "texture_upload",
            Self::CompositorSubmit => "compositor_submit",
            Self::Present => "present",
        }
    }

    /// The next boundary, or `None` after [`Self::Present`].
    pub const fn next(self) -> Option<Self> {
        match self {
            Self::UserInput => Some(Self::RequestQueued),
            Self::RequestQueued => Some(Self::CpuPrepare),
            Self::CpuPrepare => Some(Self::GpuSubmit),
            Self::GpuSubmit => Some(Self::GpuComplete),
            Self::GpuComplete => Some(Self::TransferComplete),
            Self::TransferComplete => Some(Self::OutputReady),
            Self::OutputReady => Some(Self::TextureUpload),
            Self::TextureUpload => Some(Self::CompositorSubmit),
            Self::CompositorSubmit => Some(Self::Present),
            Self::Present => None,
        }
    }
}

/// How the end of the chain was observed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PresentSource {
    /// A real on-screen presentation timestamp was observed.
    Measured,
    /// The host can only observe the compositor hand-off. This is explicitly
    /// *not* a presentation latency and must be reported separately.
    PresentProxy,
    /// No presentation boundary was observed at all.
    #[default]
    NotPresented,
}

impl PresentSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Measured => "measured",
            Self::PresentProxy => "present_proxy",
            Self::NotPresented => "not_presented",
        }
    }

    pub const fn is_measured(self) -> bool {
        matches!(self, Self::Measured)
    }

    pub const fn is_proxy(self) -> bool {
        matches!(self, Self::PresentProxy)
    }
}

/// Per-frame request accounting.
///
/// These counters are the anti-cheat half of the chain: a producer that
/// discards inputs or in-flight requests to make the latency look small has to
/// leave the evidence here, and [`InteractionCounters`] surfaces it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RequestAccounting {
    /// Raw input events folded into this frame (at least one).
    pub input_events: u32,
    /// Of `input_events`, how many arrived while the request was already queued
    /// and were merged into it (newest value wins).
    pub coalesced_inputs: u32,
    /// Requests cancelled/superseded while this frame was being produced.
    pub cancelled_requests: u32,
    /// Input events that belonged to those cancelled requests.
    pub cancelled_input_events: u32,
    /// Queue insertions this frame went through (normally one).
    pub queue_entries: u32,
}

impl Default for RequestAccounting {
    fn default() -> Self {
        Self {
            input_events: 1,
            coalesced_inputs: 0,
            cancelled_requests: 0,
            cancelled_input_events: 0,
            queue_entries: 1,
        }
    }
}

impl RequestAccounting {
    pub fn new() -> Self {
        Self::default()
    }

    /// Turn one input event into a request: `input_events = 1`, one queue entry.
    pub const fn single_input() -> Self {
        Self {
            input_events: 1,
            coalesced_inputs: 0,
            cancelled_requests: 0,
            cancelled_input_events: 0,
            queue_entries: 1,
        }
    }

    /// Validate the accounting of one frame.
    pub fn validate(&self) -> Result<(), Vec<String>> {
        let mut errors = Vec::new();
        if self.input_events == 0 {
            errors.push("input_events must be at least one".to_string());
        }
        if self.queue_entries == 0 {
            errors.push("queue_entries must be at least one".to_string());
        }
        if self.coalesced_inputs > self.input_events {
            errors.push(format!(
                "coalesced_inputs ({}) must not exceed input_events ({})",
                self.coalesced_inputs, self.input_events
            ));
        }
        if self.cancelled_input_events < self.cancelled_requests {
            errors.push(format!(
                "cancelled_input_events ({}) must cover every cancelled request ({})",
                self.cancelled_input_events, self.cancelled_requests
            ));
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }
}

/// Marks for one frame, keyed by [`FrameStage`], plus its request accounting and
/// presentation evidence.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameTrace {
    pub frame_id: FrameId,
    #[serde(default)]
    pub request: RequestAccounting,
    #[serde(default = "empty_frame_marks")]
    marks_nanos: [Option<u64>; FrameStage::COUNT],
    #[serde(default)]
    pub present: PresentSource,
    #[serde(default)]
    pub present_note: Option<String>,
}

fn empty_frame_marks() -> [Option<u64>; FrameStage::COUNT] {
    [None; FrameStage::COUNT]
}

impl FrameTrace {
    /// A frame with the default accounting (one input, one queue entry).
    pub fn new(frame_id: FrameId) -> Self {
        Self {
            frame_id,
            request: RequestAccounting::default(),
            marks_nanos: empty_frame_marks(),
            present: PresentSource::NotPresented,
            present_note: None,
        }
    }

    pub fn with_request(frame_id: FrameId, request: RequestAccounting) -> Self {
        Self {
            frame_id,
            request,
            marks_nanos: empty_frame_marks(),
            present: PresentSource::NotPresented,
            present_note: None,
        }
    }

    /// Record `stage` at `at_nanos`, an absolute monotonic offset.
    ///
    /// Returns `false` and leaves the trace unchanged when the stamp would
    /// break chronological order. [`FrameStage::Present`] is additionally
    /// rejected unless [`Self::declare_present_measured`] was called first:
    /// a present timestamp cannot be recorded by accident.
    pub fn mark(&mut self, stage: FrameStage, at_nanos: u64) -> bool {
        if stage == FrameStage::Present && self.present != PresentSource::Measured {
            return false;
        }
        if !self.fits(stage, at_nanos) {
            return false;
        }
        self.marks_nanos[stage.index()] = Some(at_nanos);
        true
    }

    fn fits(&self, stage: FrameStage, at_nanos: u64) -> bool {
        let index = stage.index();
        self.marks_nanos[..index]
            .iter()
            .flatten()
            .all(|&earlier| at_nanos >= earlier)
            && self.marks_nanos[index + 1..]
                .iter()
                .flatten()
                .all(|&later| at_nanos <= later)
    }

    /// Declare that the host really observed the presentation timestamp. Must
    /// be called before marking [`FrameStage::Present`].
    pub fn declare_present_measured(&mut self) -> bool {
        if self.stage_nanos(FrameStage::Present).is_some() {
            return false;
        }
        self.present = PresentSource::Measured;
        self.present_note = None;
        true
    }

    /// Declare that only a proxy (compositor hand-off) is observable. A note is
    /// required and is retained verbatim.
    pub fn declare_present_proxy(&mut self, note: impl Into<String>) -> bool {
        let note = note.into();
        if note.trim().is_empty() || self.stage_nanos(FrameStage::Present).is_some() {
            return false;
        }
        self.present = PresentSource::PresentProxy;
        self.present_note = Some(note);
        true
    }

    /// Declare that no presentation boundary was observable.
    pub fn declare_not_presented(&mut self, note: impl Into<String>) -> bool {
        if self.stage_nanos(FrameStage::Present).is_some() {
            return false;
        }
        self.present = PresentSource::NotPresented;
        let note = note.into();
        self.present_note = (!note.trim().is_empty()).then_some(note);
        true
    }

    pub fn present_source(&self) -> PresentSource {
        self.present
    }

    pub fn present_note(&self) -> Option<&str> {
        self.present_note.as_deref()
    }

    pub fn stage_nanos(&self, stage: FrameStage) -> Option<u64> {
        self.marks_nanos[stage.index()]
    }

    pub fn has(&self, stage: FrameStage) -> bool {
        self.stage_nanos(stage).is_some()
    }

    pub fn is_empty(&self) -> bool {
        self.marks_nanos.iter().all(Option::is_none)
    }

    /// Every boundary, including a *measured* present, was observed.
    pub fn is_complete(&self) -> bool {
        self.present == PresentSource::Measured
            && self.marks_nanos.iter().all(Option::is_some)
    }

    /// Nanoseconds between two observed boundaries; `None` when either is
    /// missing or `to` precedes `from`.
    pub fn duration_nanos(&self, from: FrameStage, to: FrameStage) -> Option<u64> {
        if from > to {
            return None;
        }
        Some(self.stage_nanos(to)?.checked_sub(self.stage_nanos(from)?)?)
    }

    /// The latest marked stage of `candidates`, if any.
    fn latest_marked(&self, candidates: &[FrameStage]) -> Option<FrameStage> {
        candidates
            .iter()
            .copied()
            .filter(|stage| self.has(*stage))
            .max()
    }

    /// Pointer event to queue insertion.
    pub fn input_to_queue_nanos(&self) -> Option<u64> {
        self.duration_nanos(FrameStage::UserInput, FrameStage::RequestQueued)
    }

    /// Queue insertion to the worker starting CPU preparation.
    pub fn queue_wait_nanos(&self) -> Option<u64> {
        self.duration_nanos(FrameStage::RequestQueued, FrameStage::CpuPrepare)
    }

    /// CPU preparation to GPU submit. `None` on a CPU-only path, which has no
    /// GPU submit boundary to measure against.
    pub fn cpu_prepare_nanos(&self) -> Option<u64> {
        self.duration_nanos(FrameStage::CpuPrepare, FrameStage::GpuSubmit)
    }

    /// GPU submit to GPU completion.
    pub fn gpu_execute_nanos(&self) -> Option<u64> {
        self.duration_nanos(FrameStage::GpuSubmit, FrameStage::GpuComplete)
    }

    /// GPU completion to CPU<->GPU transfer completion.
    pub fn transfer_nanos(&self) -> Option<u64> {
        self.duration_nanos(FrameStage::GpuComplete, FrameStage::TransferComplete)
    }

    /// CPU preparation to output ready: the whole engine/operator cost.
    pub fn operator_nanos(&self) -> Option<u64> {
        self.duration_nanos(FrameStage::CpuPrepare, FrameStage::OutputReady)
    }

    /// The last engine-side boundary (CPU prepare, GPU completion or transfer)
    /// to output ready, whichever is latest on this path.
    pub fn engine_to_output_nanos(&self) -> Option<u64> {
        let from = self.latest_marked(&[
            FrameStage::CpuPrepare,
            FrameStage::GpuComplete,
            FrameStage::TransferComplete,
        ])?;
        self.duration_nanos(from, FrameStage::OutputReady)
    }

    /// Output ready to GPU texture.
    pub fn texture_upload_nanos(&self) -> Option<u64> {
        self.duration_nanos(FrameStage::OutputReady, FrameStage::TextureUpload)
    }

    /// Texture upload to compositor submit.
    pub fn compositor_submit_nanos(&self) -> Option<u64> {
        self.duration_nanos(FrameStage::TextureUpload, FrameStage::CompositorSubmit)
    }

    /// Compositor submit to *measured* on-screen presentation. Always `None`
    /// for a proxy or unobserved present, so a proxy can never be reported
    /// under this name.
    pub fn present_nanos(&self) -> Option<u64> {
        if !self.present.is_measured() {
            return None;
        }
        self.duration_nanos(FrameStage::CompositorSubmit, FrameStage::Present)
    }

    /// Pointer event to measured on-screen presentation.
    pub fn perceived_nanos(&self) -> Option<u64> {
        if !self.present.is_measured() {
            return None;
        }
        self.duration_nanos(FrameStage::UserInput, FrameStage::Present)
    }

    /// Pointer event to the last observable boundary before actual presentation
    /// (compositor submit, falling back to upload/output). This is a proxy and
    /// is only defined when [`Self::present_source`] is
    /// [`PresentSource::PresentProxy`]; a measured or unobserved present yields
    /// `None` so the proxy never mixes with real presentation latency.
    pub fn perceived_proxy_nanos(&self) -> Option<u64> {
        if !self.present.is_proxy() {
            return None;
        }
        let to = self.latest_marked(&[
            FrameStage::CompositorSubmit,
            FrameStage::TextureUpload,
            FrameStage::OutputReady,
        ])?;
        self.duration_nanos(FrameStage::UserInput, to)
    }

    /// Measured perceived latency minus operator cost.
    pub fn presentation_overhead_nanos(&self) -> Option<u64> {
        Some(self.perceived_nanos()?.checked_sub(self.operator_nanos()?)?)
    }

    /// Validate ordering and the presentation contract.
    pub fn validate(&self) -> Result<(), Vec<String>> {
        let mut errors = Vec::new();
        if let Err(mut inner) = self.request.validate() {
            errors.append(&mut inner);
        }

        let mut previous: Option<u64> = None;
        for mark in self.marks_nanos.iter().flatten() {
            if let Some(previous) = previous {
                if *mark < previous {
                    errors.push(format!(
                        "{} has out-of-order timestamps",
                        self.frame_id
                    ));
                    break;
                }
            }
            previous = Some(*mark);
        }

        let present_marked = self.has(FrameStage::Present);
        match self.present {
            PresentSource::Measured if !present_marked => errors.push(format!(
                "{} declares a measured present but never stamped `present`",
                self.frame_id
            )),
            PresentSource::Measured => {}
            PresentSource::PresentProxy => {
                if present_marked {
                    errors.push(format!(
                        "{} stamped `present` but only has a proxy",
                        self.frame_id
                    ));
                }
                if self.present_note.as_deref().map_or(true, |note| note.trim().is_empty()) {
                    errors.push(format!(
                        "{} uses a present proxy without explaining it",
                        self.frame_id
                    ));
                }
            }
            PresentSource::NotPresented if present_marked => errors.push(format!(
                "{} stamped `present` without declaring a measured present",
                self.frame_id
            )),
            PresentSource::NotPresented => {}
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }
}

/// Session-wide request ledger accumulated from recorded frames.
///
/// [`Self::unaccounted_requests`] is the number of queued requests that are
/// neither recorded, cancelled nor explicitly dropped. It is normally zero
/// only once a session is quiescent; a producer must never lower latency by
/// letting it grow without bound.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InteractionCounters {
    /// Raw input events, including events folded into queued requests.
    pub input_events: u64,
    /// Requests inserted into the engine queue.
    pub queued_requests: u64,
    /// Input events merged into an already-queued request.
    pub coalesced_inputs: u64,
    /// Requests cancelled or superseded before completing.
    pub cancelled_requests: u64,
    /// Completed results discarded because a newer generation superseded them.
    pub dropped_results: u64,
    /// Frames recorded over the whole session, whether still retained or already
    /// evicted from the bounded ring (and by [`FrameLatencyRecorder::clear`]).
    pub recorded_frames: u64,
    /// Frames evicted from the ring or dropped by [`FrameLatencyRecorder::clear`].
    /// `recorded_frames == retained + evicted` holds at all times, so a session
    /// longer than the ring capacity still validates.
    #[serde(default)]
    pub evicted_frames: u64,
}

impl InteractionCounters {
    /// Queued requests that are neither recorded, cancelled nor dropped. A
    /// quiescent session must report zero.
    pub fn unaccounted_requests(&self) -> u64 {
        self.queued_requests.saturating_sub(
            self.recorded_frames
                .saturating_add(self.cancelled_requests)
                .saturating_add(self.dropped_results),
        )
    }

    pub fn is_fully_accounted(&self) -> bool {
        self.unaccounted_requests() == 0
    }

    pub fn validate(&self) -> Result<(), Vec<String>> {
        let mut errors = Vec::new();
        if self.coalesced_inputs > self.input_events {
            errors.push(format!(
                "coalesced_inputs ({}) must not exceed input_events ({})",
                self.coalesced_inputs, self.input_events
            ));
        }
        if self.recorded_frames > self.queued_requests {
            errors.push(format!(
                "recorded_frames ({}) must not exceed queued_requests ({})",
                self.recorded_frames, self.queued_requests
            ));
        }
        if self.evicted_frames > self.recorded_frames {
            errors.push(format!(
                "evicted_frames ({}) must not exceed recorded_frames ({})",
                self.evicted_frames, self.recorded_frames
            ));
        }
        let accounted = self
            .recorded_frames
            .saturating_add(self.cancelled_requests)
            .saturating_add(self.dropped_results);
        if accounted > self.queued_requests {
            errors.push(format!(
                "recorded+cancelled+dropped ({accounted}) must not exceed queued_requests ({})",
                self.queued_requests
            ));
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }
}

/// P50/P95/P99 for every segment of the frame chain. Each field is `None` when
/// no retained frame observed both endpoints.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameLatencySegments {
    #[serde(default)]
    pub input_to_queue_ms: Option<LatencyPercentiles>,
    #[serde(default)]
    pub queue_wait_ms: Option<LatencyPercentiles>,
    #[serde(default)]
    pub cpu_prepare_ms: Option<LatencyPercentiles>,
    #[serde(default)]
    pub gpu_execute_ms: Option<LatencyPercentiles>,
    #[serde(default)]
    pub transfer_ms: Option<LatencyPercentiles>,
    #[serde(default)]
    pub engine_to_output_ms: Option<LatencyPercentiles>,
    #[serde(default)]
    pub texture_upload_ms: Option<LatencyPercentiles>,
    #[serde(default)]
    pub compositor_submit_ms: Option<LatencyPercentiles>,
    /// Compositor submit to *measured* present. Proxy frames never contribute.
    #[serde(default)]
    pub present_ms: Option<LatencyPercentiles>,
    #[serde(default)]
    pub operator_ms: Option<LatencyPercentiles>,
    #[serde(default)]
    pub presentation_overhead_ms: Option<LatencyPercentiles>,
}

impl FrameLatencySegments {
    /// `(name, percentiles)` for every segment, in reporting order.
    pub fn segments(&self) -> [(&'static str, Option<LatencyPercentiles>); 11] {
        [
            ("input_to_queue_ms", self.input_to_queue_ms),
            ("queue_wait_ms", self.queue_wait_ms),
            ("cpu_prepare_ms", self.cpu_prepare_ms),
            ("gpu_execute_ms", self.gpu_execute_ms),
            ("transfer_ms", self.transfer_ms),
            ("engine_to_output_ms", self.engine_to_output_ms),
            ("texture_upload_ms", self.texture_upload_ms),
            ("compositor_submit_ms", self.compositor_submit_ms),
            ("present_ms", self.present_ms),
            ("operator_ms", self.operator_ms),
            ("presentation_overhead_ms", self.presentation_overhead_ms),
        ]
    }
}

/// Summary of one frame-level interaction session.
///
/// Measured and proxy presentation latencies are kept in two different fields;
/// there is no single "present" number that silently mixes them.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameInteractionSummary {
    /// Frames the bounded ring still retains (not the session's total; see
    /// [`InteractionCounters::recorded_frames`]).
    pub total_frames: u32,
    /// Frames that observed every boundary including a measured present.
    pub complete_frames: u32,
    pub measured_present_frames: u32,
    pub present_proxy_frames: u32,
    pub not_presented_frames: u32,
    pub counters: InteractionCounters,
    pub segments: FrameLatencySegments,
    /// User input to measured present, over measured-present frames only.
    #[serde(default)]
    pub perceived_measured_ms: Option<LatencyPercentiles>,
    /// User input to the last observable boundary, over proxy frames only.
    /// Explicitly a proxy: it must never be published as presentation latency.
    #[serde(default)]
    pub perceived_proxy_ms: Option<LatencyPercentiles>,
}

impl FrameInteractionSummary {
    /// Whether any frame's presentation latency is a proxy rather than real.
    pub fn uses_present_proxy(&self) -> bool {
        self.present_proxy_frames > 0
    }
}

/// Versioned envelope for one frame-level interaction summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrameInteractionReport {
    pub schema_version: String,
    pub summary: FrameInteractionSummary,
}

impl FrameInteractionReport {
    pub fn new(summary: FrameInteractionSummary) -> Self {
        Self {
            schema_version: INTERACTION_FRAME_SCHEMA_VERSION.to_string(),
            summary,
        }
    }

    pub fn is_current_schema(&self) -> bool {
        self.schema_version == INTERACTION_FRAME_SCHEMA_VERSION
    }

    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn from_json(text: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(text)
    }
}

/// Bounded ring of finished [`FrameTrace`]s plus the session request ledger.
#[derive(Clone, Debug)]
pub struct FrameLatencyRecorder {
    capacity: usize,
    frames: VecDeque<FrameTrace>,
    counters: InteractionCounters,
}

impl FrameLatencyRecorder {
    /// `capacity` is clamped to at least one frame.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            frames: VecDeque::new(),
            counters: InteractionCounters::default(),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Drop every retained frame. The session ledger is kept, so the evicted
    /// count grows by exactly what was retained and the totals still reconcile.
    pub fn clear(&mut self) {
        self.counters.evicted_frames = self
            .counters
            .evicted_frames
            .saturating_add(u64::try_from(self.frames.len()).unwrap_or(u64::MAX));
        self.frames.clear();
    }

    pub fn counters(&self) -> InteractionCounters {
        self.counters
    }

    /// Oldest first.
    pub fn frames(&self) -> impl ExactSizeIterator<Item = &FrameTrace> + '_ {
        self.frames.iter()
    }

    /// Keep `frame`, evicting the oldest when full.
    ///
    /// Returns `false` for an empty or invalid frame; an invalid trace is never
    /// allowed to distort the ledger. Validity includes chronological order and
    /// the present-proxy contract.
    pub fn record(&mut self, frame: FrameTrace) -> bool {
        if frame.is_empty() || frame.validate().is_err() {
            return false;
        }
        if self.frames.len() == self.capacity {
            self.frames.pop_front();
            self.counters.evicted_frames = self.counters.evicted_frames.saturating_add(1);
        }
        self.counters.input_events = self
            .counters
            .input_events
            .saturating_add(u64::from(frame.request.input_events))
            .saturating_add(u64::from(frame.request.cancelled_input_events));
        self.counters.queued_requests = self
            .counters
            .queued_requests
            .saturating_add(u64::from(frame.request.queue_entries))
            .saturating_add(u64::from(frame.request.cancelled_requests));
        self.counters.coalesced_inputs = self
            .counters
            .coalesced_inputs
            .saturating_add(u64::from(frame.request.coalesced_inputs));
        self.counters.cancelled_requests = self
            .counters
            .cancelled_requests
            .saturating_add(u64::from(frame.request.cancelled_requests));
        self.counters.recorded_frames = self.counters.recorded_frames.saturating_add(1);
        self.frames.push_back(frame);
        true
    }

    /// Record a request cancelled before it produced a frame.
    pub fn record_cancelled_request(&mut self, input_events: u32) {
        self.counters.queued_requests = self.counters.queued_requests.saturating_add(1);
        self.counters.cancelled_requests = self.counters.cancelled_requests.saturating_add(1);
        self.counters.input_events = self
            .counters
            .input_events
            .saturating_add(u64::from(input_events));
    }

    /// Record a completed result that was discarded because a newer generation
    /// superseded it. Dropping it is allowed, but it must stay visible.
    pub fn record_dropped_result(&mut self, input_events: u32) {
        self.counters.queued_requests = self.counters.queued_requests.saturating_add(1);
        self.counters.dropped_results = self.counters.dropped_results.saturating_add(1);
        self.counters.input_events = self
            .counters
            .input_events
            .saturating_add(u64::from(input_events));
    }

    /// Nearest-rank statistics over the retained frames.
    pub fn summary(&self) -> FrameInteractionSummary {
        fn percentiles<F>(frames: &VecDeque<FrameTrace>, segment: F) -> Option<LatencyPercentiles>
        where
            F: Fn(&FrameTrace) -> Option<u64>,
        {
            let samples: Vec<u64> = frames.iter().filter_map(segment).collect();
            LatencyPercentiles::from_nanos(&samples)
        }

        let measured_present_frames = self
            .frames
            .iter()
            .filter(|frame| frame.present == PresentSource::Measured)
            .count();
        let present_proxy_frames = self
            .frames
            .iter()
            .filter(|frame| frame.present.is_proxy())
            .count();
        let not_presented_frames = self
            .frames
            .iter()
            .filter(|frame| frame.present == PresentSource::NotPresented)
            .count();

        fn measured_only(
            segment: fn(&FrameTrace) -> Option<u64>,
        ) -> impl Fn(&FrameTrace) -> Option<u64> {
            move |frame: &FrameTrace| {
                if frame.present.is_measured() {
                    segment(frame)
                } else {
                    None
                }
            }
        }

        FrameInteractionSummary {
            total_frames: u32::try_from(self.frames.len()).unwrap_or(u32::MAX),
            complete_frames: u32::try_from(
                self.frames.iter().filter(|frame| frame.is_complete()).count(),
            )
            .unwrap_or(u32::MAX),
            measured_present_frames: u32::try_from(measured_present_frames).unwrap_or(u32::MAX),
            present_proxy_frames: u32::try_from(present_proxy_frames).unwrap_or(u32::MAX),
            not_presented_frames: u32::try_from(not_presented_frames).unwrap_or(u32::MAX),
            counters: self.counters,
            segments: FrameLatencySegments {
                input_to_queue_ms: percentiles(&self.frames, FrameTrace::input_to_queue_nanos),
                queue_wait_ms: percentiles(&self.frames, FrameTrace::queue_wait_nanos),
                cpu_prepare_ms: percentiles(&self.frames, FrameTrace::cpu_prepare_nanos),
                gpu_execute_ms: percentiles(&self.frames, FrameTrace::gpu_execute_nanos),
                transfer_ms: percentiles(&self.frames, FrameTrace::transfer_nanos),
                engine_to_output_ms: percentiles(
                    &self.frames,
                    FrameTrace::engine_to_output_nanos,
                ),
                texture_upload_ms: percentiles(
                    &self.frames,
                    FrameTrace::texture_upload_nanos,
                ),
                compositor_submit_ms: percentiles(
                    &self.frames,
                    FrameTrace::compositor_submit_nanos,
                ),
                present_ms: percentiles(&self.frames, FrameTrace::present_nanos),
                operator_ms: percentiles(&self.frames, FrameTrace::operator_nanos),
                presentation_overhead_ms: percentiles(
                    &self.frames,
                    FrameTrace::presentation_overhead_nanos,
                ),
            },
            perceived_measured_ms: percentiles(
                &self.frames,
                measured_only(FrameTrace::perceived_nanos),
            ),
            perceived_proxy_ms: percentiles(
                &self.frames,
                FrameTrace::perceived_proxy_nanos,
            ),
        }
    }
}

/// Validate a [`FrameInteractionSummary`] before it is published.
///
/// Enforces consistent frame counts, ordered percentiles, and a consistent
/// request ledger. A present proxy count is allowed, but it must be reported
/// separately from measured presentation.
pub fn validate_frame_interaction_summary(
    summary: &FrameInteractionSummary,
) -> Result<(), Vec<String>> {
    let mut errors = Vec::new();

    let classified = summary
        .measured_present_frames
        .saturating_add(summary.present_proxy_frames)
        .saturating_add(summary.not_presented_frames);
    if classified != summary.total_frames {
        errors.push(format!(
            "measured/proxy/not-presented frames ({classified}) must equal total_frames ({})",
            summary.total_frames
        ));
    }
    if summary.complete_frames > summary.measured_present_frames {
        errors.push(format!(
            "complete_frames ({}) must not exceed measured_present_frames ({})",
            summary.complete_frames, summary.measured_present_frames
        ));
    }
    // The ledger counts every frame ever recorded; `total_frames` is only what
    // the bounded ring still retains. Their difference must be exactly the
    // frames the recorder reports as evicted, or the session is inconsistent.
    let retained_plus_evicted = u64::from(summary.total_frames)
        .saturating_add(summary.counters.evicted_frames);
    if summary.counters.recorded_frames != retained_plus_evicted {
        errors.push(format!(
            "counters.recorded_frames ({}) must equal retained ({}) + evicted ({})",
            summary.counters.recorded_frames, summary.total_frames, summary.counters.evicted_frames
        ));
    }
    if let Err(mut inner) = summary.counters.validate() {
        errors.append(&mut inner);
    }

    for (name, percentiles) in summary.segments.segments() {
        validate_percentiles(name, percentiles, &mut errors);
    }
    validate_percentiles("perceived_measured_ms", summary.perceived_measured_ms, &mut errors);
    validate_percentiles("perceived_proxy_ms", summary.perceived_proxy_ms, &mut errors);

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn validate_percentiles(
    name: &str,
    percentiles: Option<LatencyPercentiles>,
    errors: &mut Vec<String>,
) {
    let Some(percentiles) = percentiles else {
        return;
    };
    if percentiles.samples == 0 {
        errors.push(format!("{name}.samples must be greater than zero"));
    }
    for (field, value) in [
        ("min_ms", percentiles.min_ms),
        ("p50_ms", percentiles.p50_ms),
        ("p95_ms", percentiles.p95_ms),
        ("p99_ms", percentiles.p99_ms),
        ("max_ms", percentiles.max_ms),
        ("mean_ms", percentiles.mean_ms),
    ] {
        if !value.is_finite() {
            errors.push(format!("{name}.{field} must be finite, got {value}"));
        } else if value < 0.0 {
            errors.push(format!("{name}.{field} must be non-negative, got {value}"));
        }
    }
    if percentiles.p50_ms > percentiles.p95_ms
        || percentiles.p95_ms > percentiles.p99_ms
    {
        errors.push(format!(
            "{name} percentiles are not ordered: p50={} p95={} p99={}",
            percentiles.p50_ms, percentiles.p95_ms, percentiles.p99_ms
        ));
    }
    if percentiles.min_ms > percentiles.p50_ms {
        errors.push(format!(
            "{name}.min_ms ({}) must not exceed p50_ms ({})",
            percentiles.min_ms, percentiles.p50_ms
        ));
    }
    if percentiles.p99_ms > percentiles.max_ms {
        errors.push(format!(
            "{name}.p99_ms ({}) must not exceed max_ms ({})",
            percentiles.p99_ms, percentiles.max_ms
        ));
    }
    if percentiles.mean_ms < percentiles.min_ms || percentiles.mean_ms > percentiles.max_ms {
        errors.push(format!(
            "{name}.mean_ms ({}) must lie within [min_ms, max_ms]",
            percentiles.mean_ms
        ));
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

    // ── Interaction latency chain (I01) ────────────────────────────────

    fn full_chain() -> LatencyChain {
        let mut chain = LatencyChain::new();
        for (stage, at_nanos) in [
            (LatencyStage::UserInput, 0),
            (LatencyStage::RequestQueued, 1_000_000),
            (LatencyStage::ComputeStart, 4_000_000),
            (LatencyStage::GpuComplete, 9_000_000),
            (LatencyStage::ResultReceived, 10_000_000),
            (LatencyStage::TextureUpload, 12_000_000),
            (LatencyStage::Present, 15_000_000),
        ] {
            assert!(chain.mark(stage, at_nanos), "{stage:?}");
        }
        chain
    }

    #[test]
    fn latency_chain_derives_every_segment() {
        let chain = full_chain();
        assert!(chain.is_complete());
        assert_eq!(chain.input_to_queue_nanos(), Some(1_000_000));
        assert_eq!(chain.queue_wait_nanos(), Some(3_000_000));
        assert_eq!(chain.operator_nanos(), Some(6_000_000));
        assert_eq!(chain.gpu_nanos(), Some(5_000_000));
        assert_eq!(chain.readback_nanos(), Some(1_000_000));
        assert_eq!(chain.texture_upload_nanos(), Some(2_000_000));
        assert_eq!(chain.present_nanos(), Some(3_000_000));
        assert_eq!(chain.perceived_nanos(), Some(15_000_000));
        assert_eq!(chain.queued_to_present_nanos(), Some(14_000_000));
        // 15 ms felt, 6 ms in the operator: 9 ms is queueing/hand-off/present.
        assert_eq!(chain.presentation_overhead_nanos(), Some(9_000_000));
    }

    #[test]
    fn latency_chain_rejects_out_of_order_marks() {
        let mut chain = LatencyChain::new();
        assert!(chain.mark(LatencyStage::Present, 10));
        assert!(
            !chain.mark(LatencyStage::UserInput, 20),
            "an input after a present must be rejected"
        );
        assert!(
            !chain.mark(LatencyStage::ComputeStart, 11),
            "a compute start after a present must be rejected"
        );
        assert!(chain.mark(LatencyStage::UserInput, 0));
        assert!(
            chain.mark(LatencyStage::ComputeStart, 10),
            "equal timestamps are legal (an immediate present)"
        );
        assert_eq!(chain.stage_nanos(LatencyStage::UserInput), Some(0));
    }

    #[test]
    fn unobserved_segments_stay_null() {
        let mut chain = LatencyChain::new();
        assert!(chain.mark(LatencyStage::UserInput, 0));
        assert!(chain.mark(LatencyStage::ComputeStart, 1_000_000));
        assert!(chain.mark(LatencyStage::ResultReceived, 3_000_000));
        assert_eq!(chain.operator_nanos(), Some(2_000_000));
        assert_eq!(chain.gpu_nanos(), None, "a CPU path has no GPU segment");
        assert_eq!(chain.perceived_nanos(), None, "nothing was presented");
        assert_eq!(chain.presentation_overhead_nanos(), None);
        assert!(!chain.is_complete());
    }

    #[test]
    fn percentiles_use_nearest_rank() {
        let nanos: Vec<u64> = (1..=100).map(|millis| millis * 1_000_000).collect();
        let percentiles = LatencyPercentiles::from_nanos(&nanos).expect("samples");
        assert_eq!(percentiles.samples, 100);
        assert_eq!(percentiles.min_ms, 1.0);
        assert_eq!(percentiles.max_ms, 100.0);
        assert_eq!(percentiles.p50_ms, 50.0);
        assert_eq!(percentiles.p95_ms, 95.0);
        assert_eq!(percentiles.p99_ms, 99.0);
        assert_eq!(percentiles.mean_ms, 50.5);

        assert_eq!(LatencyPercentiles::from_nanos(&[]), None);
        // Two samples: rank(50) = 1 -> the lower median.
        let two = LatencyPercentiles::from_nanos(&[10_000_000, 20_000_000]).unwrap();
        assert_eq!(two.p50_ms, 10.0);
        assert_eq!(two.p95_ms, 20.0);
        assert_eq!(two.p99_ms, 20.0);
    }

    #[test]
    fn recorder_reports_p50_p95_p99_per_segment() {
        let mut recorder = LatencyRecorder::new(8);
        // Same operator cost on every chain; only the presentation tail grows.
        for tail_millis in [0u64, 5, 15, 85] {
            let mut chain = LatencyChain::new();
            for (stage, at_nanos) in [
                (LatencyStage::UserInput, 0),
                (LatencyStage::RequestQueued, 1_000_000),
                (LatencyStage::ComputeStart, 4_000_000),
                (LatencyStage::GpuComplete, 9_000_000),
                (LatencyStage::ResultReceived, 10_000_000),
                (LatencyStage::TextureUpload, 12_000_000),
                (LatencyStage::Present, 15_000_000 + tail_millis * 1_000_000),
            ] {
                assert!(chain.mark(stage, at_nanos), "{stage:?}");
            }
            assert!(recorder.record(chain));
        }

        let summary = recorder.summary();
        assert_eq!(summary.total_chains, 4);
        assert_eq!(summary.complete_chains, 4);
        validate_latency_summary(&summary).expect("summary must validate");

        let perceived = summary.perceived_ms.expect("perceived measured");
        assert_eq!(perceived.samples, 4);
        assert_eq!(perceived.p50_ms, 20.0);
        assert_eq!(perceived.p95_ms, 100.0);
        assert_eq!(perceived.p99_ms, 100.0);
        assert_eq!(perceived.min_ms, 15.0);
        assert_eq!(perceived.max_ms, 100.0);

        let operator = summary.operator_ms.expect("operator measured");
        assert_eq!(operator.samples, 4);
        assert_eq!(operator.p50_ms, 6.0);

        let gpu = summary.gpu_ms.expect("GPU completion observed");
        assert_eq!(gpu.p50_ms, 5.0);
        assert_eq!(summary.input_to_queue_ms.unwrap().p50_ms, 1.0);
    }

    #[test]
    fn unobserved_segments_are_absent_from_a_mixed_summary() {
        let mut recorder = LatencyRecorder::new(8);
        // A CPU path: no GpuComplete, no texture upload.
        let mut cpu = LatencyChain::new();
        assert!(cpu.mark(LatencyStage::UserInput, 0));
        assert!(cpu.mark(LatencyStage::ComputeStart, 1_000_000));
        assert!(cpu.mark(LatencyStage::ResultReceived, 5_000_000));
        assert!(cpu.mark(LatencyStage::Present, 40_000_000));
        assert!(recorder.record(cpu));

        let summary = recorder.summary();
        assert_eq!(summary.gpu_ms, None);
        assert_eq!(summary.texture_upload_ms, None);
        assert_eq!(summary.complete_chains, 0);
        assert_eq!(summary.operator_ms.unwrap().p50_ms, 4.0);
        assert_eq!(summary.perceived_ms.unwrap().p50_ms, 40.0);
        validate_latency_summary(&summary).expect("summary must validate");
    }

    #[test]
    fn recorder_bounds_its_ring_and_ignores_empty_chains() {
        let mut recorder = LatencyRecorder::new(2);
        assert!(!recorder.record(LatencyChain::new()));
        assert!(recorder.is_empty());

        for millis in [1u64, 2, 3] {
            let mut chain = LatencyChain::new();
            assert!(chain.mark(LatencyStage::UserInput, 0));
            assert!(chain.mark(LatencyStage::Present, millis * 1_000_000));
            assert!(recorder.record(chain));
        }
        assert_eq!(recorder.len(), 2);
        let oldest = recorder.chains().next().expect("oldest retained");
        assert_eq!(oldest.perceived_nanos(), Some(2_000_000));
        assert_eq!(recorder.summary().perceived_ms.unwrap().p50_ms, 2.0);
        recorder.clear();
        assert!(recorder.is_empty());
    }

    #[test]
    fn probe_stamps_stages_from_one_origin() {
        use std::time::Duration;

        let origin = std::time::Instant::now();
        let mut probe = LatencyProbe::start_at(origin);
        assert!(probe.mark_elapsed(LatencyStage::RequestQueued, Duration::from_micros(250)));
        assert!(probe.mark_elapsed(LatencyStage::ComputeStart, Duration::from_micros(300)));
        assert!(probe.mark_elapsed(LatencyStage::ResultReceived, Duration::from_micros(900)));
        // A stamp that would land after an already recorded later stage is
        // refused rather than silently reordered.
        assert!(!probe.mark_elapsed(LatencyStage::RequestQueued, Duration::from_micros(500)));
        assert_eq!(
            probe.chain().stage_nanos(LatencyStage::RequestQueued),
            Some(250_000),
            "the refused stamp must not overwrite the recorded one"
        );

        let chain = probe.into_chain();
        assert!(chain.has(LatencyStage::UserInput));
        assert_eq!(chain.stage_nanos(LatencyStage::UserInput), Some(0));
        assert_eq!(chain.queue_wait_nanos(), Some(50_000));
        assert_eq!(chain.operator_nanos(), Some(600_000));
        assert_eq!(chain.perceived_nanos(), None);

        // `LatencyProbe::start` stamps the input boundary at zero as well.
        let started = LatencyProbe::start();
        assert_eq!(
            started.chain().stage_nanos(LatencyStage::UserInput),
            Some(0)
        );
        assert!(!started.chain().is_empty());
    }

    #[test]
    fn latency_report_round_trips_and_carries_the_schema() {
        let mut recorder = LatencyRecorder::new(4);
        recorder.record(full_chain());
        let report = LatencyReport::new(recorder.summary());
        assert!(report.is_current_schema());
        let json = report.to_json().expect("serialize");
        assert!(json.contains(LATENCY_CHAIN_SCHEMA_VERSION));
        assert!(json.contains("\"perceived_ms\""));
        let parsed = LatencyReport::from_json(&json).expect("deserialize");
        assert_eq!(parsed, report);
    }

    #[test]
    fn summary_validation_rejects_inconsistent_statistics() {
        let samples = LatencyPercentiles {
            samples: 4,
            min_ms: 5.0,
            p50_ms: 9.0,
            p95_ms: 8.0,
            p99_ms: 12.0,
            max_ms: 12.0,
            mean_ms: 8.5,
        };
        let summary = LatencySummary {
            total_chains: 1,
            complete_chains: 2,
            perceived_ms: Some(samples),
            ..Default::default()
        };
        let errors = validate_latency_summary(&summary).expect_err("must reject");
        assert!(
            errors
                .iter()
                .any(|error| error.contains("complete_chains") && error.contains("total_chains")),
            "{errors:?}"
        );
        assert!(
            errors
                .iter()
                .any(|error| error.contains("percentiles are not ordered")),
            "{errors:?}"
        );

        let mut negative = samples;
        negative.p95_ms = 10.0;
        negative.p99_ms = 12.0;
        negative.min_ms = -1.0;
        negative.mean_ms = 9.0;
        let summary = LatencySummary {
            total_chains: 4,
            complete_chains: 4,
            perceived_ms: Some(negative),
            ..Default::default()
        };
        let errors = validate_latency_summary(&summary).expect_err("must reject");
        assert!(
            errors.iter().any(|error| error.contains("non-negative")),
            "{errors:?}"
        );
        assert!(
            !errors
                .iter()
                .any(|error| error.contains("percentiles are not ordered")),
            "the percentile ordering itself is fine here: {errors:?}"
        );

        let mut zero_samples = samples;
        zero_samples.p95_ms = 10.0;
        zero_samples.p99_ms = 12.0;
        zero_samples.mean_ms = 9.0;
        zero_samples.samples = 0;
        let summary = LatencySummary {
            total_chains: 1,
            complete_chains: 1,
            perceived_ms: Some(zero_samples),
            ..Default::default()
        };
        let errors = validate_latency_summary(&summary).expect_err("must reject");
        assert!(
            errors.iter().any(|error| error.contains("samples")),
            "{errors:?}"
        );
    }

    // ── A04: frame-level interaction chain ──────────────────────────────

    fn measured_frame(id: u64, base_nanos: u64) -> FrameTrace {
        let mut frame = FrameTrace::new(FrameId(id));
        assert!(frame.declare_present_measured());
        for (index, stage) in FrameStage::ALL.iter().enumerate() {
            assert!(
                frame.mark(*stage, base_nanos + index as u64 * 1_000_000),
                "stage {} must be markable in order",
                stage.as_str()
            );
        }
        frame
    }

    fn proxy_frame(id: u64, base_nanos: u64) -> FrameTrace {
        let mut frame = FrameTrace::new(FrameId(id));
        assert!(frame.declare_present_proxy(
            "host cannot observe the on-screen timestamp; compositor hand-off is the proxy"
        ));
        for (index, stage) in [
            FrameStage::UserInput,
            FrameStage::RequestQueued,
            FrameStage::CpuPrepare,
            FrameStage::GpuSubmit,
            FrameStage::GpuComplete,
            FrameStage::TransferComplete,
            FrameStage::OutputReady,
            FrameStage::TextureUpload,
            FrameStage::CompositorSubmit,
        ]
        .iter()
        .enumerate()
        {
            assert!(frame.mark(*stage, base_nanos + index as u64 * 1_000_000));
        }
        frame
    }

    #[test]
    fn frame_chain_joins_every_stage_under_one_frame_id() {
        let mut recorder = FrameLatencyRecorder::new(8);
        assert!(recorder.record(measured_frame(42, 10_000_000)));

        let frame = recorder.frames().next().expect("frame retained");
        assert_eq!(frame.frame_id, FrameId(42));
        assert_eq!(frame.frame_id.get(), 42);
        for stage in FrameStage::ALL {
            assert!(frame.has(stage), "missing {}", stage.as_str());
        }

        let summary = recorder.summary();
        assert_eq!(summary.total_frames, 1);
        assert_eq!(summary.measured_present_frames, 1);
        assert_eq!(summary.present_proxy_frames, 0);
        assert_eq!(summary.complete_frames, 1);
        assert!(summary.segments.cpu_prepare_ms.is_some());
        assert!(summary.segments.gpu_execute_ms.is_some());
        assert!(summary.segments.transfer_ms.is_some());
        assert!(summary.segments.texture_upload_ms.is_some());
        assert!(summary.segments.compositor_submit_ms.is_some());
        assert!(summary.segments.present_ms.is_some());
        assert!(summary.perceived_measured_ms.is_some());
        assert!(summary.perceived_proxy_ms.is_none());
        validate_frame_interaction_summary(&summary).expect("measured frame is consistent");
    }

    #[test]
    fn present_cannot_be_stamped_without_a_measured_timestamp() {
        let mut frame = FrameTrace::new(FrameId(1));
        assert!(frame.mark(FrameStage::UserInput, 0));
        assert!(
            !frame.mark(FrameStage::Present, 10),
            "an undeclared present must be rejected"
        );
        assert!(frame.declare_present_proxy("proxy only"));
        assert!(
            !frame.mark(FrameStage::Present, 10),
            "a proxy must never produce a present stamp"
        );
        assert!(frame.declare_present_measured());
        assert!(
            frame.mark(FrameStage::Present, 10),
            "an explicitly measured present is allowed"
        );
        assert_eq!(frame.present_source(), PresentSource::Measured);
    }

    #[test]
    fn present_proxy_is_summarised_separately_from_measured_present() {
        let mut recorder = FrameLatencyRecorder::new(8);
        assert!(recorder.record(proxy_frame(7, 0)));

        let summary = recorder.summary();
        assert_eq!(summary.measured_present_frames, 0);
        assert_eq!(summary.present_proxy_frames, 1);
        assert_eq!(summary.not_presented_frames, 0);
        assert!(summary.uses_present_proxy());
        assert!(
            summary.segments.present_ms.is_none(),
            "a proxy must never populate measured present_ms"
        );
        assert!(summary.perceived_measured_ms.is_none());
        assert!(
            summary.perceived_proxy_ms.is_some(),
            "the proxy endpoint must still be reported, under its own name"
        );
        validate_frame_interaction_summary(&summary).expect("proxy summary is consistent");
    }

    #[test]
    fn coalesced_and_cancelled_inputs_stay_visible() {
        let mut frame = FrameTrace::with_request(
            FrameId(9),
            RequestAccounting {
                input_events: 3,
                coalesced_inputs: 2,
                cancelled_requests: 1,
                cancelled_input_events: 1,
                queue_entries: 1,
            },
        );
        assert!(frame.declare_present_proxy("proxy"));
        for (index, stage) in [
            FrameStage::UserInput,
            FrameStage::RequestQueued,
            FrameStage::CpuPrepare,
            FrameStage::OutputReady,
            FrameStage::TextureUpload,
            FrameStage::CompositorSubmit,
        ]
        .iter()
        .enumerate()
        {
            assert!(frame.mark(*stage, index as u64 * 1_000_000));
        }
        frame.validate().expect("frame accounting is coherent");

        let mut recorder = FrameLatencyRecorder::new(4);
        assert!(recorder.record(frame));
        let counters = recorder.counters();
        assert_eq!(counters.input_events, 4, "3 folded inputs + 1 cancelled input");
        assert_eq!(counters.coalesced_inputs, 2);
        assert_eq!(counters.cancelled_requests, 1);
        assert_eq!(counters.queued_requests, 2, "one recorded + one cancelled");
        assert_eq!(counters.recorded_frames, 1);
        assert_eq!(counters.unaccounted_requests(), 0);
        assert!(counters.is_fully_accounted());
    }

    #[test]
    fn vanished_requests_are_detected_by_the_ledger() {
        let counters = InteractionCounters {
            input_events: 10,
            queued_requests: 10,
            coalesced_inputs: 0,
            cancelled_requests: 0,
            dropped_results: 0,
            recorded_frames: 2,
            evicted_frames: 0,
        };
        assert_eq!(counters.unaccounted_requests(), 8);
        assert!(!counters.is_fully_accounted());
        assert!(
            counters.validate().is_ok(),
            "under-reporting is surfaced by unaccounted_requests, not a shape error"
        );

        let overcounted = InteractionCounters {
            input_events: 1,
            queued_requests: 1,
            coalesced_inputs: 2,
            cancelled_requests: 0,
            dropped_results: 0,
            recorded_frames: 1,
            evicted_frames: 0,
        };
        assert!(overcounted.validate().is_err());
    }

    #[test]
    fn a_session_longer_than_the_ring_still_validates() {
        // Capacity 4, but 10 frames recorded: the oldest 6 are evicted. The
        // ledger must reconcile recorded == retained + evicted, otherwise every
        // real session (which always outgrows its ring) would fail validation.
        let mut recorder = FrameLatencyRecorder::new(4);
        for index in 0..10u64 {
            assert!(recorder.record(measured_frame(index, index * 1_000_000_000)));
        }
        assert_eq!(recorder.len(), 4, "ring keeps only the newest frames");
        let counters = recorder.counters();
        assert_eq!(counters.recorded_frames, 10);
        assert_eq!(counters.evicted_frames, 6);

        let summary = recorder.summary();
        assert_eq!(summary.total_frames, 4);
        assert_eq!(summary.counters.recorded_frames, 10);
        validate_frame_interaction_summary(&summary)
            .expect("an evicting session must still validate");

        // Clearing retains the ledger: everything still held becomes evicted.
        recorder.clear();
        assert!(recorder.is_empty());
        let cleared = recorder.summary();
        assert_eq!(cleared.total_frames, 0);
        assert_eq!(cleared.counters.evicted_frames, 10);
        validate_frame_interaction_summary(&cleared).expect("cleared session reconciles");
    }

    #[test]
    fn out_of_order_and_invalid_frames_are_rejected() {
        let mut frame = FrameTrace::new(FrameId(3));
        assert!(frame.mark(FrameStage::CpuPrepare, 5_000_000));
        assert!(
            !frame.mark(FrameStage::UserInput, 6_000_000),
            "an earlier stage cannot be stamped after a later one"
        );
        assert!(!frame.mark(FrameStage::RequestQueued, 7_000_000));
        assert!(frame.validate().is_ok(), "the recorded prefix is ordered");

        let invalid = FrameTrace::with_request(
            FrameId(4),
            RequestAccounting {
                input_events: 1,
                coalesced_inputs: 2,
                ..RequestAccounting::default()
            },
        );
        let mut recorder = FrameLatencyRecorder::new(4);
        assert!(
            !recorder.record(invalid),
            "a frame whose accounting is impossible must not enter the ledger"
        );
        assert_eq!(recorder.len(), 0);
        assert_eq!(recorder.counters().queued_requests, 0);
    }

    #[test]
    fn frame_interaction_report_round_trips_and_keeps_numeric_frame_ids() {
        let mut recorder = FrameLatencyRecorder::new(8);
        assert!(recorder.record(measured_frame(11, 0)));
        assert!(recorder.record(proxy_frame(12, 100_000_000)));
        recorder.record_dropped_result(1);
        let report = FrameInteractionReport::new(recorder.summary());

        assert!(report.is_current_schema());
        let json = report.to_json().expect("serialize");
        assert!(json.contains(INTERACTION_FRAME_SCHEMA_VERSION));
        assert!(json.contains("perceived_proxy_ms"));
        let parsed = FrameInteractionReport::from_json(&json).expect("deserialize");
        assert_eq!(parsed, report);
        validate_frame_interaction_summary(&parsed.summary).expect("round trip stays valid");

        let frame_json = serde_json::to_string(&measured_frame(7, 0)).expect("serialize frame");
        assert!(frame_json.contains("\"frame_id\":7"), "{frame_json}");
    }
}
