//! Offline-first performance-report client for the Aurora Hardware Registry.
//!
//! This module is deliberately dependency-light: it only uses the standard
//! library, `serde`, `serde_json` and `log`, so it can be linked into the
//! engine on every platform without pulling a TLS stack or an async runtime.
//!
//! # Privacy contract
//!
//! * **Nothing leaves the machine unless the user opted in.** Every method that
//!   could possibly transmit checks [`RegistryClientConfig::consent_enabled`]
//!   *first* and returns [`RegistryClientError::ConsentRequired`] without
//!   opening a socket. That type is the UI's signal to show the consent sheet.
//! * Uploads carry a **strict field whitelist**. Unknown top-level keys, unknown
//!   nested keys, free-form correctness messages, raw machine identifiers and
//!   looks-like-a-path / e-mail / IP strings never leave the process. See
//!   [`RegistryClient::prepare_report`] and [`RegistryClient::preview_report`].
//! * Reports are queued locally as plain JSON; the queue can be inspected and
//!   deleted at any time with [`RegistryClient::delete_local_reports`].
//!
//! # Report schema (`schema_version: 1`)
//!
//! A report is a JSON object. The client accepts whatever `serde` value the
//! performance-report producer hands it (for example a `crate::perf_report::
//! PerfReport` serialized with `serde_json::to_value`) and keeps only:
//!
//! ```json
//! {
//!   "schema_version": 1,
//!   "report_id": "<uuid>",
//!   "created_at_unix_ms": 1700000000000,
//!   "client":        { "name": "...", "schema": 1 },
//!   "app":           { "version": "0.1.0", "channel": "stable", "build": "...", "platform": "..." },
//!   "device":        { "model": "...", "os": "windows", "arch": "x86_64", "device_class": "nvidia-rtx-40",
//!                      "gpu_model": "...", "gpu_driver": "...", "gpu_backend": "...", "npu_model": "...",
//!                      "cpu_model": "...", "cpu_cores": 16, "ram_gb": 32, "device_id": "<hex>" },
//!   "backend":       "cuda",
//!   "acceleration":  { "requested_backend": "cuda", "executed_backend": "cuda",
//!                      "fallback": false, "fallback_reason": "..." },
//!   "timings":       [ { "stage": "...", "boundary": "stage_wall", "backend": "cuda",
//!                        "p50_ms": 12.5, "p95_ms": 18.0, "samples": 30 } ],
//!   "correctness":   { "ok": true, "failures": [ { "stage": "...", "kind": "..." } ] },
//!   "autotune":      { "samples": [ { "algorithm": "dot_demosaic", "algorithm_version": "3",
//!                                     "backend": "cuda", "input": { "width": 6048, "height": 4024 },
//!                                     "quality": "high", "timing_boundary": "kernel_only",
//!                                     "p50_ms": 7.1, "p95_ms": 7.9, "samples": 40,
//!                                     "correctness_ok": true } ] },
//!   "environment":   { "os_family": "windows", "os_build": "22631", "power_profile": "balanced" }
//! }
//! ```
//!
//! `device_id` must be a **pseudonymous** hex token (16..=128 hex chars) that the
//! caller already hashed; anything else is dropped.
//!
//! # Transport
//!
//! Plain HTTP/1.1 over a native `std::net::TcpStream` (`POST` +
//! `Content-Length`, `Connection: close`). HTTPS is rejected with a typed error
//! because no TLS crate is linked into the engine; point the client at a local
//! loopback reverse proxy when TLS is required.

use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

/// Schema version understood by this client (and by the registry server).
pub const REPORT_SCHEMA_VERSION: u64 = 1;
/// Hard upper bound for a single report body (matches the server's limit).
pub const MAX_REPORT_BYTES: usize = 2 * 1024 * 1024;
/// Reply body cap for the registry's acknowledgements.
const MAX_RESPONSE_BYTES: usize = 1024 * 1024;
const QUEUE_FILE_NAME: &str = "pending_reports.json";
const SAVED_DIR_NAME: &str = "saved";
const QUEUE_SCHEMA: u32 = 1;
const REDACTED: &str = "<redacted>";
const MAX_QUEUE_ATTEMPTS_CAP: u32 = 100;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Typed client failures. `kind()` returns a stable machine-readable code that
/// the interface can map to localized copy.
#[derive(Debug, Clone)]
pub enum RegistryClientError {
    /// The user has not granted consent. **No network request was made.**
    ConsentRequired,
    /// Consent exists but no endpoint is configured.
    EndpointNotConfigured,
    /// The endpoint URL is malformed or uses an unsupported scheme.
    InvalidEndpoint(String),
    /// The report declares a schema version this client cannot emit.
    UnsupportedSchemaVersion { found: u64, supported: u64 },
    /// The report is structurally invalid (for example malformed autotune data).
    InvalidReport(String),
    /// The report is larger than the configured/server limit.
    PayloadTooLarge { bytes: usize, limit: usize },
    /// The local queue file could not be read/written.
    QueueIo { path: PathBuf, message: String },
    /// A socket-level failure.
    Network(String),
    /// The registry answered with a non-success status.
    HttpStatus {
        status: u16,
        code: Option<String>,
        message: String,
    },
    /// The registry answered with something that is not a valid HTTP response.
    ResponseParse(String),
    /// Retries were exhausted.
    RetriesExhausted { attempts: u32, last: String },
    /// Local file-system failure.
    Io(String),
}

impl RegistryClientError {
    /// Stable identifier for UI mapping and tests.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::ConsentRequired => "consent_required",
            Self::EndpointNotConfigured => "endpoint_not_configured",
            Self::InvalidEndpoint(_) => "invalid_endpoint",
            Self::UnsupportedSchemaVersion { .. } => "unsupported_schema_version",
            Self::InvalidReport(_) => "invalid_report",
            Self::PayloadTooLarge { .. } => "payload_too_large",
            Self::QueueIo { .. } => "queue_io",
            Self::Network(_) => "network",
            Self::HttpStatus { .. } => "http_status",
            Self::ResponseParse(_) => "response_parse",
            Self::RetriesExhausted { .. } => "retries_exhausted",
            Self::Io(_) => "io",
        }
    }

    /// True when this is the privacy gate refusing to transmit.
    pub fn is_consent_required(&self) -> bool {
        matches!(self, Self::ConsentRequired)
    }
}

impl std::fmt::Display for RegistryClientError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ConsentRequired => write!(
                f,
                "performance report upload requires explicit user consent"
            ),
            Self::EndpointNotConfigured => write!(f, "no registry endpoint is configured"),
            Self::InvalidEndpoint(m) => write!(f, "invalid registry endpoint: {m}"),
            Self::UnsupportedSchemaVersion { found, supported } => write!(
                f,
                "report schema version {found} is not supported (this client emits {supported})"
            ),
            Self::InvalidReport(m) => write!(f, "invalid performance report: {m}"),
            Self::PayloadTooLarge { bytes, limit } => {
                write!(f, "report is {bytes} bytes, limit is {limit} bytes")
            }
            Self::QueueIo { path, message } => {
                write!(f, "queue file {}: {message}", path.display())
            }
            Self::Network(m) => write!(f, "network error: {m}"),
            Self::HttpStatus {
                status,
                code,
                message,
            } => match code {
                Some(code) => write!(f, "registry returned HTTP {status} ({code}): {message}"),
                None => write!(f, "registry returned HTTP {status}: {message}"),
            },
            Self::ResponseParse(m) => write!(f, "invalid registry response: {m}"),
            Self::RetriesExhausted { attempts, last } => write!(
                f,
                "upload failed after {attempts} attempts; last error: {last}"
            ),
            Self::Io(m) => write!(f, "local I/O error: {m}"),
        }
    }
}

impl std::error::Error for RegistryClientError {}

impl From<std::io::Error> for RegistryClientError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value.to_string())
    }
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Client configuration.
///
/// The two privacy switches default to **off**; construct with
/// `..RegistryClientConfig::default()` so future fields stay defaulted.
#[derive(Debug, Clone)]
pub struct RegistryClientConfig {
    /// Registry endpoint, for example `http://127.0.0.1:8787/api/v1/reports`.
    /// `None` means fully offline: uploads fail with `EndpointNotConfigured`
    /// even after consent.
    pub endpoint_url: Option<String>,
    /// Explicit opt-in. **Default `false`.** While false every upload path
    /// returns [`RegistryClientError::ConsentRequired`] and never touches the
    /// network.
    pub consent_enabled: bool,
    /// When consent is granted, immediately try to flush the offline queue.
    /// **Default `false`.**
    pub auto_upload_after_consent: bool,
    /// Number of *retries* after the first attempt for one upload
    /// (`0` means a single attempt).
    pub max_retries: u32,
    /// Directory holding `pending_reports.json` and `saved/`.
    pub queue_dir: PathBuf,
    /// TCP connect timeout.
    pub connect_timeout: Duration,
    /// Per-socket read/write timeout.
    pub io_timeout: Duration,
    /// Base delay for exponential backoff between retries.
    pub retry_backoff: Duration,
    /// Maximum number of queued reports; the oldest are evicted first.
    pub max_queue_entries: usize,
    /// Client-side body limit (never above [`MAX_REPORT_BYTES`]).
    pub max_payload_bytes: usize,
}

impl Default for RegistryClientConfig {
    fn default() -> Self {
        Self {
            endpoint_url: None,
            consent_enabled: false,
            auto_upload_after_consent: false,
            max_retries: 3,
            queue_dir: std::env::temp_dir().join("aurora-perf-report-queue"),
            connect_timeout: Duration::from_secs(3),
            io_timeout: Duration::from_secs(10),
            retry_backoff: Duration::from_millis(250),
            max_queue_entries: 50,
            max_payload_bytes: MAX_REPORT_BYTES,
        }
    }
}

impl RegistryClientConfig {
    /// Reads the endpoint and queue directory from the environment.
    ///
    /// Consent is **never** read from the environment: it can only be granted by
    /// the user through [`RegistryClient::grant_consent`], so a stray variable
    /// can never turn uploads on.
    pub fn from_env() -> Self {
        let mut config = Self::default();
        if let Ok(value) = std::env::var("AURORA_REGISTRY_ENDPOINT") {
            if !value.trim().is_empty() {
                config.endpoint_url = Some(value);
            }
        }
        if let Ok(value) = std::env::var("AURORA_REGISTRY_QUEUE_DIR") {
            if !value.trim().is_empty() {
                config.queue_dir = PathBuf::from(value);
            }
        }
        config
    }

    fn effective_payload_limit(&self) -> usize {
        self.max_payload_bytes.min(MAX_REPORT_BYTES).max(1)
    }

    fn max_attempts(&self) -> u32 {
        self.max_retries.saturating_add(1).clamp(1, MAX_QUEUE_ATTEMPTS_CAP)
    }
}

// ---------------------------------------------------------------------------
// Public result types
// ---------------------------------------------------------------------------

/// A report that passed the whitelist/redaction pass and is ready to upload.
#[derive(Debug, Clone)]
pub struct PreparedReport {
    pub report_id: String,
    pub payload: Value,
    pub bytes: usize,
    pub redactions: usize,
    pub dropped_fields: Vec<String>,
    pub warnings: Vec<String>,
    /// Exact Dot AutoTune grouping keys contained in this report, if any.
    pub autotune_group_keys: Vec<String>,
}

/// Privacy-safe preview: field *names* and counts only, never values.
#[derive(Debug, Clone, Serialize)]
pub struct ReportPreview {
    pub report_id: String,
    pub schema_version: u64,
    pub created_at_unix_ms: u64,
    pub bytes: usize,
    pub within_size_limit: bool,
    pub size_limit_bytes: usize,
    pub consent_enabled: bool,
    pub endpoint_configured: bool,
    pub fields: Vec<String>,
    pub dropped_fields: Vec<String>,
    pub redactions: usize,
    pub autotune_group_keys: Vec<String>,
    pub warnings: Vec<String>,
}

/// Server acknowledgement.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct UploadReceipt {
    pub status: u16,
    pub report_id: String,
    pub accepted: bool,
    pub duplicate: bool,
    pub attempts: u32,
    pub server_message: Option<String>,
}

/// One queued report, without exposing it again in logs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueuedReport {
    pub report_id: String,
    pub created_at_unix_ms: u64,
    pub queued_at_unix_ms: u64,
    pub attempts: u32,
    pub exhausted: bool,
    pub last_error: Option<String>,
    pub payload: Value,
}

/// Queue listing entry.
#[derive(Debug, Clone, Serialize)]
pub struct QueuedReportSummary {
    pub report_id: String,
    pub created_at_unix_ms: u64,
    pub queued_at_unix_ms: u64,
    pub attempts: u32,
    pub exhausted: bool,
    pub last_error: Option<String>,
    pub payload_bytes: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct EnqueueOutcome {
    pub report_id: String,
    pub queue_len: usize,
    pub evicted: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct FlushOutcome {
    pub uploaded: Vec<UploadReceipt>,
    pub failed: usize,
    pub exhausted: usize,
    pub remaining: usize,
}

/// Result of a "try upload, keep it locally if the network is down" call.
#[derive(Debug, Clone, Serialize)]
pub struct UploadAttempt {
    pub report_id: String,
    pub receipt: Option<UploadReceipt>,
    pub queued: bool,
    pub error: Option<String>,
    pub error_kind: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ConsentOutcome {
    pub consent_enabled: bool,
    pub auto_upload_attempted: bool,
    pub uploaded: usize,
    pub remaining: usize,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DeleteOutcome {
    pub removed_saved_files: usize,
    pub removed_queue_file: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct QueueFile {
    schema: u32,
    entries: Vec<QueuedReport>,
}

impl QueueFile {
    fn empty() -> Self {
        Self {
            schema: QUEUE_SCHEMA,
            entries: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// HTTP endpoint
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct Endpoint {
    host: String,
    port: u16,
    path: String,
}

impl Endpoint {
    fn host_header(&self) -> String {
        if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else if self.port == 80 {
            self.host.clone()
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }
}

fn parse_endpoint(raw: &str) -> Result<Endpoint, RegistryClientError> {
    let raw = raw.trim();
    if raw.is_empty() {
        return Err(RegistryClientError::EndpointNotConfigured);
    }
    if raw.contains('\r') || raw.contains('\n') || raw.contains(' ') || raw.contains('\t') {
        return Err(RegistryClientError::InvalidEndpoint(
            "endpoint contains whitespace or control characters".into(),
        ));
    }
    let lower = raw.to_ascii_lowercase();
    if lower.starts_with("https://") {
        return Err(RegistryClientError::InvalidEndpoint(
            "https is not supported (no TLS crate is linked); use a local HTTP loopback/proxy"
                .into(),
        ));
    }
    let rest = match lower.strip_prefix("http://") {
        Some(rest) => &raw[raw.len() - rest.len()..],
        None => {
            return Err(RegistryClientError::InvalidEndpoint(
                "only http:// endpoints are supported".into(),
            ))
        }
    };
    if rest.contains('@') {
        return Err(RegistryClientError::InvalidEndpoint(
            "userinfo in the endpoint URL is not allowed".into(),
        ));
    }
    let (authority, path) = match rest.find('/') {
        Some(index) => (&rest[..index], &rest[index..]),
        None => (rest, "/"),
    };
    if authority.is_empty() {
        return Err(RegistryClientError::InvalidEndpoint(
            "endpoint has no host".into(),
        ));
    }
    if path.contains('#') {
        return Err(RegistryClientError::InvalidEndpoint(
            "fragments are not allowed in the endpoint URL".into(),
        ));
    }
    let (host, port) = if let Some(stripped) = authority.strip_prefix('[') {
        let (host, tail) = stripped.split_once(']').ok_or_else(|| {
            RegistryClientError::InvalidEndpoint("unterminated IPv6 literal".into())
        })?;
        let port = match tail.strip_prefix(':') {
            Some(port) => port
                .parse::<u16>()
                .map_err(|_| RegistryClientError::InvalidEndpoint("invalid port".into()))?,
            None if tail.is_empty() => 80,
            None => {
                return Err(RegistryClientError::InvalidEndpoint(
                    "invalid IPv6 authority".into(),
                ))
            }
        };
        (host.to_string(), port)
    } else {
        match authority.rsplit_once(':') {
            Some((host, port)) => {
                let port = port
                    .parse::<u16>()
                    .map_err(|_| RegistryClientError::InvalidEndpoint("invalid port".into()))?;
                (host.to_string(), port)
            }
            None => (authority.to_string(), 80),
        }
    };
    if host.is_empty() {
        return Err(RegistryClientError::InvalidEndpoint(
            "endpoint has no host".into(),
        ));
    }
    // The path is placed verbatim on the request line, so only printable,
    // non-space ASCII is allowed (this also rules out header injection).
    if path.len() > 2048 || !path.bytes().all(|byte| byte.is_ascii_graphic()) {
        return Err(RegistryClientError::InvalidEndpoint(
            "endpoint path contains invalid characters".into(),
        ));
    }
    Ok(Endpoint {
        host,
        port,
        path: path.to_string(),
    })
}

struct RawResponse {
    status: u16,
    body: Vec<u8>,
    content_type: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RegistryAck {
    #[serde(default)]
    accepted: Option<bool>,
    #[serde(default)]
    duplicate: Option<bool>,
    #[serde(default)]
    report_id: Option<String>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    message: Option<String>,
}

// ---------------------------------------------------------------------------
// Redaction helpers
// ---------------------------------------------------------------------------

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis().min(u64::MAX as u128) as u64)
        .unwrap_or(0)
}

/// Returns true for a canonical `8-4-4-4-12` hexadecimal UUID.
pub fn is_uuid(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.len() != 36 {
        return false;
    }
    for (index, byte) in bytes.iter().enumerate() {
        if matches!(index, 8 | 13 | 18 | 23) {
            if *byte != b'-' {
                return false;
            }
        } else if !byte.is_ascii_hexdigit() {
            return false;
        }
    }
    true
}

/// Generates a version-4 UUID without a `uuid` crate.
pub fn generate_report_id() -> String {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut x = nanos
        ^ ((std::process::id() as u64) << 32)
        ^ SEQUENCE.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x |= 1;
    let mut bytes = [0u8; 16];
    for slot in bytes.iter_mut() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *slot = (x >> 24) as u8;
    }
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let mut hex = String::with_capacity(32);
    for byte in bytes {
        hex.push_str(&format!("{byte:02x}"));
    }
    format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

fn looks_like_ipv4(value: &str) -> bool {
    let is_ipv4_token = |token: &str| -> bool {
        let parts: Vec<&str> = token.split('.').collect();
        if parts.len() != 4 {
            return false;
        }
        parts.iter().all(|part| {
            !part.is_empty()
                && part.len() <= 3
                && part.chars().all(|c| c.is_ascii_digit())
                && part.parse::<u16>().map(|n| n <= 255).unwrap_or(false)
        })
    };
    value
        .split(|c: char| !c.is_ascii_digit() && c != '.')
        .any(is_ipv4_token)
}

fn looks_like_email(value: &str) -> bool {
    if value.contains(' ') {
        return false;
    }
    match value.split_once('@') {
        Some((local, domain)) => {
            !local.is_empty()
                && domain.contains('.')
                && !domain.starts_with('.')
                && !domain.ends_with('.')
                && !domain.contains('@')
        }
        None => false,
    }
}

/// Detects values that look like personal filesystem paths, e-mail addresses or
/// IP addresses. Such values are replaced wholesale rather than "cleaned".
fn looks_sensitive(value: &str) -> bool {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.starts_with('/') || trimmed.starts_with('\\') {
        return true;
    }
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && matches!(bytes[2], b'\\' | b'/')
    {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    for needle in [
        "\\users\\",
        "/users/",
        "/home/",
        "/var/folders/",
        "\\appdata\\",
        "file://",
        "/volumes/",
        "c:\\",
        "d:\\",
    ] {
        if lower.contains(needle) {
            return true;
        }
    }
    looks_like_email(trimmed) || looks_like_ipv4(trimmed)
}

fn sanitize_text(value: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(value.len().min(max_chars * 4));
    let mut count = 0usize;
    let mut last_space = false;
    for ch in value.chars() {
        if count >= max_chars {
            break;
        }
        let ch = if ch.is_control() { ' ' } else { ch };
        if ch == ' ' {
            if out.is_empty() || last_space {
                continue;
            }
            last_space = true;
        } else {
            last_space = false;
        }
        out.push(ch);
        count += 1;
    }
    out.trim().to_string()
}

fn sanitize_label(value: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(value.len().min(max_chars * 2));
    let mut count = 0usize;
    let mut last_space = false;
    for ch in value.chars() {
        if count >= max_chars {
            break;
        }
        if ch.is_control() {
            continue;
        }
        let allowed = ch.is_ascii_alphanumeric()
            || matches!(
                ch,
                ' ' | '_' | '-' | '.' | '+' | ':' | '/' | '(' | ')' | '%' | ',' | '&'
            );
        if !allowed {
            continue;
        }
        if ch == ' ' {
            if out.is_empty() || last_space {
                continue;
            }
            last_space = true;
        } else {
            last_space = false;
        }
        out.push(ch);
        count += 1;
    }
    out.trim().to_string()
}

fn sanitize_token(value: &str, max_chars: usize) -> String {
    value
        .trim()
        .chars()
        .filter(|ch| {
            ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.' | '+' | ':' | '/')
        })
        .take(max_chars)
        .collect()
}

fn is_hex_token(value: &str) -> bool {
    let len = value.len();
    (16..=128).contains(&len) && value.chars().all(|c| c.is_ascii_hexdigit())
}

fn number_in(value: Option<&Value>, min: f64, max: f64) -> Option<f64> {
    let number = value?.as_f64()?;
    if number.is_finite() && number >= min && number <= max {
        Some(number)
    } else {
        None
    }
}

fn int_in(value: Option<&Value>, min: u64, max: u64) -> Option<u64> {
    let number = value?.as_u64()?;
    (number >= min && number <= max).then_some(number)
}

/// Deterministic, collision-resistant group key for Dot AutoTune rows.
///
/// Every dimension that must never be mixed is part of the key (and escaped so
/// that an embedded separator cannot forge a different key).
pub fn autotune_group_key(
    algorithm: &str,
    algorithm_version: &str,
    backend: &str,
    width: u64,
    height: u64,
    quality: &str,
    timing_boundary: &str,
) -> String {
    fn escape(part: &str) -> String {
        part.replace('%', "%25")
            .replace('|', "%7C")
            .replace('x', "%78")
    }
    format!(
        "{}|{}|{}|{}x{}|{}|{}",
        escape(algorithm),
        escape(algorithm_version),
        escape(backend),
        width,
        height,
        escape(quality),
        escape(timing_boundary)
    )
}

#[derive(Default)]
struct Redactor {
    redactions: usize,
    dropped: Vec<String>,
    warnings: Vec<String>,
}

impl Redactor {
    fn drop_field(&mut self, path: &str) {
        if self.dropped.len() < 64 && !self.dropped.iter().any(|entry| entry == path) {
            self.dropped.push(path.to_string());
        }
    }

    fn warn(&mut self, message: impl Into<String>) {
        if self.warnings.len() < 32 {
            self.warnings.push(message.into());
        }
    }

    fn note_truncated(&mut self, path: &str) {
        self.redactions += 1;
        self.warn(format!("{path} was truncated to the field limit"));
    }

    fn text(&mut self, raw: &str, path: &str, max_chars: usize) -> Option<String> {
        if looks_sensitive(raw) {
            self.redactions += 1;
            self.warn(format!("{path} looked like a personal path/address and was redacted"));
            return Some(REDACTED.to_string());
        }
        if raw.chars().count() > max_chars {
            self.note_truncated(path);
        }
        let cleaned = sanitize_text(raw, max_chars);
        if cleaned.is_empty() {
            self.drop_field(path);
            None
        } else {
            Some(cleaned)
        }
    }

    fn label(&mut self, raw: &str, path: &str, max_chars: usize) -> Option<String> {
        if looks_sensitive(raw) {
            self.redactions += 1;
            self.warn(format!("{path} looked like a personal path/address and was redacted"));
            return Some(REDACTED.to_string());
        }
        if raw.chars().count() > max_chars {
            self.note_truncated(path);
        }
        let cleaned = sanitize_label(raw, max_chars);
        if cleaned.is_empty() {
            self.drop_field(path);
            None
        } else {
            Some(cleaned)
        }
    }

    fn token(&mut self, raw: &str, path: &str, max_chars: usize) -> Option<String> {
        if looks_sensitive(raw) {
            self.redactions += 1;
            self.warn(format!("{path} looked like a personal path/address and was redacted"));
            return None;
        }
        if raw.chars().count() > max_chars {
            self.note_truncated(path);
        }
        let cleaned = sanitize_token(raw, max_chars);
        if cleaned.is_empty() {
            self.drop_field(path);
            None
        } else {
            Some(cleaned)
        }
    }
}

fn put(map: &mut Map<String, Value>, key: &str, value: Option<String>) {
    if let Some(value) = value {
        map.insert(key.to_string(), Value::String(value));
    }
}

const APP_FIELDS: &[&str] = &["version", "channel", "build", "platform"];
const DEVICE_FIELDS: &[&str] = &[
    "model",
    "os",
    "os_version",
    "arch",
    "device_class",
    "gpu_model",
    "gpu_driver",
    "gpu_backend",
    "npu_model",
    "cpu_model",
    "cpu_cores",
    "ram_gb",
    "device_id",
    "form_factor",
];
const ACCELERATION_FIELDS: &[&str] = &[
    "requested_backend",
    "executed_backend",
    "fallback",
    "fallback_reason",
    "adapter",
];
const ENVIRONMENT_FIELDS: &[&str] = &["os_family", "os_build", "power_profile"];

fn drop_unknown_keys(map: &Map<String, Value>, allowed: &[&str], prefix: &str, r: &mut Redactor) {
    for key in map.keys() {
        if !allowed.contains(&key.as_str()) {
            r.drop_field(&format!("{prefix}.{key}"));
        }
    }
}

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

/// Consent-gated, offline-first report client.
#[derive(Debug, Clone)]
pub struct RegistryClient {
    config: RegistryClientConfig,
}

impl RegistryClient {
    pub fn new(config: RegistryClientConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &RegistryClientConfig {
        &self.config
    }

    pub fn consent_enabled(&self) -> bool {
        self.config.consent_enabled
    }

    /// Points the client at another registry (or `None` for pure offline mode).
    pub fn set_endpoint(&mut self, endpoint_url: Option<String>) {
        self.config.endpoint_url = endpoint_url.filter(|value| !value.trim().is_empty());
    }

    /// Records the user's opt-in. When `auto_upload_after_consent` is set, the
    /// offline queue is flushed immediately; errors are reported in
    /// [`ConsentOutcome::error`] but consent stays granted.
    pub fn grant_consent(&mut self) -> ConsentOutcome {
        self.config.consent_enabled = true;
        let remaining_before = self.pending_reports().map(|q| q.len()).unwrap_or(0);
        if !self.config.auto_upload_after_consent {
            return ConsentOutcome {
                consent_enabled: true,
                auto_upload_attempted: false,
                uploaded: 0,
                remaining: remaining_before,
                error: None,
            };
        }
        match self.flush_queue() {
            Ok(outcome) => ConsentOutcome {
                consent_enabled: true,
                auto_upload_attempted: true,
                uploaded: outcome.uploaded.len(),
                remaining: outcome.remaining,
                error: None,
            },
            Err(error) => ConsentOutcome {
                consent_enabled: true,
                auto_upload_attempted: true,
                uploaded: 0,
                remaining: remaining_before,
                error: Some(error.to_string()),
            },
        }
    }

    /// Withdraws consent. Nothing already on disk is deleted (use
    /// [`RegistryClient::delete_local_reports`] for that), but every future
    /// upload is refused again.
    pub fn revoke_consent(&mut self) {
        self.config.consent_enabled = false;
    }

    /// Path of the persisted queue file.
    pub fn queue_path(&self) -> PathBuf {
        self.config.queue_dir.join(QUEUE_FILE_NAME)
    }

    fn saved_dir(&self) -> PathBuf {
        self.config.queue_dir.join(SAVED_DIR_NAME)
    }

    fn ensure_can_transmit(&self) -> Result<(), RegistryClientError> {
        // Privacy gate first: no endpoint parsing, no DNS, no sockets.
        if !self.config.consent_enabled {
            return Err(RegistryClientError::ConsentRequired);
        }
        if self
            .config
            .endpoint_url
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .is_none()
        {
            return Err(RegistryClientError::EndpointNotConfigured);
        }
        Ok(())
    }

    fn endpoint(&self) -> Result<Endpoint, RegistryClientError> {
        match self.config.endpoint_url.as_deref() {
            Some(url) => parse_endpoint(url),
            None => Err(RegistryClientError::EndpointNotConfigured),
        }
    }

    // -- redaction / preview -------------------------------------------------

    /// Applies the field whitelist and privacy redaction to a serialized report.
    ///
    /// This is the only place a report becomes uploadable, so no caller can
    /// bypass the whitelist by using another method.
    pub fn prepare_report(&self, raw: &Value) -> Result<PreparedReport, RegistryClientError> {
        let prepared = redact_report(raw)?;
        let bytes = serde_json::to_vec(&prepared.payload)
            .map_err(|error| RegistryClientError::InvalidReport(error.to_string()))?;
        let limit = self.config.effective_payload_limit();
        if bytes.len() > limit {
            return Err(RegistryClientError::PayloadTooLarge {
                bytes: bytes.len(),
                limit,
            });
        }
        Ok(PreparedReport {
            report_id: prepared.report_id,
            payload: prepared.payload,
            bytes: bytes.len(),
            redactions: prepared.redactions,
            dropped_fields: prepared.dropped_fields,
            warnings: prepared.warnings,
            autotune_group_keys: prepared.autotune_group_keys,
        })
    }

    /// Convenience for a `crate::perf_report::PerfReport`-like value: anything
    /// implementing `Serialize` can be prepared without naming its type here.
    pub fn prepare_from_serializable<T: Serialize>(
        &self,
        report: &T,
    ) -> Result<PreparedReport, RegistryClientError> {
        let value = serde_json::to_value(report)
            .map_err(|error| RegistryClientError::InvalidReport(error.to_string()))?;
        self.prepare_report(&value)
    }

    /// Field names, byte size, redaction count and Autotune group keys — never
    /// the values themselves.
    pub fn preview_report(&self, raw: &Value) -> Result<ReportPreview, RegistryClientError> {
        let prepared = self.prepare_report(raw)?;
        let mut fields: Vec<String> = Vec::new();
        collect_paths(&prepared.payload, "", &mut fields);
        fields.sort();
        fields.dedup();
        fields.truncate(256);
        let report_id = prepared.report_id.clone();
        let schema_version = prepared
            .payload
            .get("schema_version")
            .and_then(Value::as_u64)
            .unwrap_or(REPORT_SCHEMA_VERSION);
        let created_at_unix_ms = prepared
            .payload
            .get("created_at_unix_ms")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        Ok(ReportPreview {
            report_id,
            schema_version,
            created_at_unix_ms,
            bytes: prepared.bytes,
            within_size_limit: prepared.bytes <= self.config.effective_payload_limit(),
            size_limit_bytes: self.config.effective_payload_limit(),
            consent_enabled: self.config.consent_enabled,
            endpoint_configured: self.config.endpoint_url.is_some(),
            fields,
            dropped_fields: prepared.dropped_fields,
            redactions: prepared.redactions,
            autotune_group_keys: prepared.autotune_group_keys,
            warnings: prepared.warnings,
        })
    }

    // -- local queue ---------------------------------------------------------

    /// Redacts and appends a report to the persisted offline queue.
    ///
    /// Queuing is local-only and therefore allowed before consent; nothing is
    /// transmitted until consent is granted and an upload is requested.
    pub fn enqueue_report(&self, raw: &Value) -> Result<EnqueueOutcome, RegistryClientError> {
        let prepared = self.prepare_report(raw)?;
        self.enqueue_prepared(prepared)
    }

    pub fn enqueue_from_serializable<T: Serialize>(
        &self,
        report: &T,
    ) -> Result<EnqueueOutcome, RegistryClientError> {
        let prepared = self.prepare_from_serializable(report)?;
        self.enqueue_prepared(prepared)
    }

    fn enqueue_prepared(
        &self,
        prepared: PreparedReport,
    ) -> Result<EnqueueOutcome, RegistryClientError> {
        let path = self.queue_path();
        let mut queue = load_queue(&path)?;
        let created_at_unix_ms = prepared
            .payload
            .get("created_at_unix_ms")
            .and_then(Value::as_u64)
            .unwrap_or_else(now_unix_ms);
        let queued_at_unix_ms = now_unix_ms();
        queue
            .entries
            .retain(|entry| entry.report_id != prepared.report_id);
        queue.entries.push(QueuedReport {
            report_id: prepared.report_id.clone(),
            created_at_unix_ms,
            queued_at_unix_ms,
            attempts: 0,
            exhausted: false,
            last_error: None,
            payload: prepared.payload,
        });
        queue
            .entries
            .sort_by_key(|entry| (entry.queued_at_unix_ms, entry.report_id.clone()));
        let mut evicted = 0usize;
        let limit = self.config.max_queue_entries.max(1);
        while queue.entries.len() > limit {
            queue.entries.remove(0);
            evicted += 1;
        }
        save_queue(&path, &queue)?;
        Ok(EnqueueOutcome {
            report_id: prepared.report_id,
            queue_len: queue.entries.len(),
            evicted,
        })
    }

    /// Lists the offline queue.
    pub fn pending_reports(&self) -> Result<Vec<QueuedReportSummary>, RegistryClientError> {
        let queue = load_queue(&self.queue_path())?;
        Ok(queue
            .entries
            .iter()
            .map(|entry| QueuedReportSummary {
                report_id: entry.report_id.clone(),
                created_at_unix_ms: entry.created_at_unix_ms,
                queued_at_unix_ms: entry.queued_at_unix_ms,
                attempts: entry.attempts,
                exhausted: entry.exhausted,
                last_error: entry.last_error.clone(),
                payload_bytes: serde_json::to_vec(&entry.payload)
                    .map(|bytes| bytes.len())
                    .unwrap_or(0),
            })
            .collect())
    }

    /// Number of queued reports.
    pub fn queue_len(&self) -> Result<usize, RegistryClientError> {
        Ok(load_queue(&self.queue_path())?.entries.len())
    }

    // -- uploads -------------------------------------------------------------

    /// Uploads a report now. Requires consent; never queues.
    pub fn upload_report(&self, raw: &Value) -> Result<UploadReceipt, RegistryClientError> {
        self.ensure_can_transmit()?;
        let prepared = self.prepare_report(raw)?;
        self.send_prepared(&prepared)
    }

    pub fn upload_from_serializable<T: Serialize>(
        &self,
        report: &T,
    ) -> Result<UploadReceipt, RegistryClientError> {
        self.ensure_can_transmit()?;
        let prepared = self.prepare_from_serializable(report)?;
        self.send_prepared(&prepared)
    }

    /// Uploads, and keeps the report in the local queue when the failure looks
    /// transient. Refusals (consent, schema, 4xx) are returned as errors.
    pub fn upload_or_queue(&self, raw: &Value) -> Result<UploadAttempt, RegistryClientError> {
        self.ensure_can_transmit()?;
        let prepared = self.prepare_report(raw)?;
        let report_id = prepared.report_id.clone();
        match self.send_prepared(&prepared) {
            Ok(receipt) => Ok(UploadAttempt {
                report_id: receipt.report_id.clone(),
                receipt: Some(receipt),
                queued: false,
                error: None,
                error_kind: None,
            }),
            Err(error) if is_transient(&error) => {
                self.enqueue_prepared(prepared)?;
                Ok(UploadAttempt {
                    report_id,
                    receipt: None,
                    queued: true,
                    error: Some(error.to_string()),
                    error_kind: Some(error.kind().to_string()),
                })
            }
            Err(error) => Err(error),
        }
    }

    /// Flushes the offline queue with the persisted, bounded retry budget.
    ///
    /// Consent is checked before the queue is even opened.
    pub fn flush_queue(&self) -> Result<FlushOutcome, RegistryClientError> {
        self.ensure_can_transmit()?;
        let path = self.queue_path();
        let mut queue = load_queue(&path)?;
        if queue.entries.is_empty() {
            return Ok(FlushOutcome {
                uploaded: Vec::new(),
                failed: 0,
                exhausted: 0,
                remaining: 0,
            });
        }
        let max_attempts = self.config.max_attempts();
        let mut uploaded = Vec::new();
        let mut failed = 0usize;
        let mut exhausted = 0usize;
        let mut index = 0usize;
        while index < queue.entries.len() {
            if queue.entries[index].exhausted || queue.entries[index].attempts >= max_attempts {
                queue.entries[index].exhausted = true;
                exhausted += 1;
                index += 1;
                continue;
            }
            let body = match serde_json::to_vec(&queue.entries[index].payload) {
                Ok(body) => body,
                Err(error) => {
                    queue.entries[index].exhausted = true;
                    queue.entries[index].last_error = Some(error.to_string());
                    exhausted += 1;
                    failed += 1;
                    index += 1;
                    save_queue(&path, &queue)?;
                    continue;
                }
            };
            let report_id = queue.entries[index].report_id.clone();
            let remaining_attempts = max_attempts.saturating_sub(queue.entries[index].attempts);
            let (result, used) = self.post_with_retries(&body, &report_id, remaining_attempts);
            queue.entries[index].attempts = queue.entries[index].attempts.saturating_add(used.max(1));
            match result {
                Ok(receipt) => {
                    uploaded.push(receipt);
                    queue.entries.remove(index);
                }
                Err(error) => {
                    let entry = &mut queue.entries[index];
                    entry.last_error = Some(error.to_string());
                    if entry.attempts >= max_attempts || !is_transient(&error) {
                        entry.exhausted = true;
                        exhausted += 1;
                    }
                    failed += 1;
                    index += 1;
                }
            }
            // Persist after every entry so a crash cannot re-send endlessly
            // without accounting for the attempts already spent.
            save_queue(&path, &queue)?;
        }
        Ok(FlushOutcome {
            uploaded,
            failed,
            exhausted,
            remaining: queue.entries.len(),
        })
    }

    /// Deletes one queued report by id (for a "forget this report" UI action).
    pub fn delete_pending_report(&self, report_id: &str) -> Result<bool, RegistryClientError> {
        let path = self.queue_path();
        let mut queue = load_queue(&path)?;
        let before = queue.entries.len();
        queue.entries.retain(|entry| entry.report_id != report_id);
        let removed = queue.entries.len() != before;
        if removed {
            save_queue(&path, &queue)?;
        }
        Ok(removed)
    }

    /// Number of local reports currently persisted (queue entries plus saved
    /// exports), useful for a "clear my data" confirmation dialog.
    pub fn local_report_count(&self) -> usize {
        let queued = self.pending_reports().map(|entries| entries.len()).unwrap_or(0);
        let saved = match fs::read_dir(self.saved_dir()) {
            Ok(entries) => entries.flatten().count(),
            Err(_) => 0,
        };
        queued + saved
    }

    /// Uploads one queued report by id.
    pub fn upload_pending(&self, report_id: &str) -> Result<UploadReceipt, RegistryClientError> {
        self.ensure_can_transmit()?;
        let path = self.queue_path();
        let mut queue = load_queue(&path)?;
        let index = queue
            .entries
            .iter()
            .position(|entry| entry.report_id == report_id)
            .ok_or_else(|| {
                RegistryClientError::InvalidReport(format!("no queued report with id {report_id}"))
            })?;
        if queue.entries[index].exhausted {
            return Err(RegistryClientError::RetriesExhausted {
                attempts: queue.entries[index].attempts,
                last: queue.entries[index]
                    .last_error
                    .clone()
                    .unwrap_or_else(|| "retry budget exhausted".into()),
            });
        }
        let body = serde_json::to_vec(&queue.entries[index].payload)
            .map_err(|error| RegistryClientError::InvalidReport(error.to_string()))?;
        let max_attempts = self
            .config
            .max_attempts()
            .saturating_sub(queue.entries[index].attempts)
            .max(1);
        let (result, used) = self.post_with_retries(&body, report_id, max_attempts);
        queue.entries[index].attempts = queue.entries[index].attempts.saturating_add(used.max(1));
        match result {
            Ok(receipt) => {
                queue.entries.remove(index);
                save_queue(&path, &queue)?;
                Ok(receipt)
            }
            Err(error) => {
                let entry = &mut queue.entries[index];
                entry.last_error = Some(error.to_string());
                if entry.attempts >= self.config.max_attempts() || !is_transient(&error) {
                    entry.exhausted = true;
                }
                save_queue(&path, &queue)?;
                Err(error)
            }
        }
    }

    fn send_prepared(
        &self,
        prepared: &PreparedReport,
    ) -> Result<UploadReceipt, RegistryClientError> {
        // Defence in depth: even an internal caller cannot bypass consent.
        self.ensure_can_transmit()?;
        let body = serde_json::to_vec(&prepared.payload)
            .map_err(|error| RegistryClientError::InvalidReport(error.to_string()))?;
        let (result, _attempts) =
            self.post_with_retries(&body, &prepared.report_id, self.config.max_attempts());
        result
    }

    fn backoff(&self, attempt: u32) {
        let base = self.config.retry_backoff.as_millis() as u64;
        if base == 0 {
            return;
        }
        let factor = 1u64 << attempt.min(5);
        let delay = base.saturating_mul(factor).min(5_000);
        std::thread::sleep(Duration::from_millis(delay));
    }

    fn post_with_retries(
        &self,
        body: &[u8],
        report_id: &str,
        max_attempts: u32,
    ) -> (Result<UploadReceipt, RegistryClientError>, u32) {
        let endpoint = match self.endpoint() {
            Ok(endpoint) => endpoint,
            Err(error) => return (Err(error), 0),
        };
        let max_attempts = max_attempts.clamp(1, MAX_QUEUE_ATTEMPTS_CAP);
        let mut attempts = 0u32;
        let mut last_error = String::new();
        while attempts < max_attempts {
            attempts += 1;
            match self.post_once(&endpoint, body, report_id) {
                Ok(raw) => match receipt_from_response(raw, report_id, attempts) {
                    Ok(receipt) => return (Ok(receipt), attempts),
                    Err(error) => {
                        if is_retryable_status_error(&error) && attempts < max_attempts {
                            last_error = error.to_string();
                            self.backoff(attempts);
                            continue;
                        }
                        return (Err(error), attempts);
                    }
                },
                Err(error) => {
                    if attempts < max_attempts {
                        last_error = error.to_string();
                        self.backoff(attempts);
                        continue;
                    }
                    return (
                        Err(RegistryClientError::RetriesExhausted {
                            attempts,
                            last: error.to_string(),
                        }),
                        attempts,
                    );
                }
            }
        }
        (
            Err(RegistryClientError::RetriesExhausted {
                attempts,
                last: last_error,
            }),
            attempts,
        )
    }

    fn post_once(
        &self,
        endpoint: &Endpoint,
        body: &[u8],
        report_id: &str,
    ) -> Result<RawResponse, RegistryClientError> {
        let addresses: Vec<SocketAddr> = (endpoint.host.as_str(), endpoint.port)
            .to_socket_addrs()
            .map_err(|error| {
                RegistryClientError::Network(format!("resolve {}: {error}", endpoint.host))
            })?
            .collect();
        if addresses.is_empty() {
            return Err(RegistryClientError::Network(format!(
                "{} resolved to no addresses",
                endpoint.host
            )));
        }
        let mut last_error = None;
        let mut stream = None;
        for address in addresses {
            match TcpStream::connect_timeout(&address, self.config.connect_timeout) {
                Ok(candidate) => {
                    stream = Some(candidate);
                    break;
                }
                Err(error) => last_error = Some(error),
            }
        }
        let mut stream = stream.ok_or_else(|| {
            RegistryClientError::Network(format!(
                "connect {}:{}: {}",
                endpoint.host,
                endpoint.port,
                last_error
                    .map(|error| error.to_string())
                    .unwrap_or_else(|| "no route".into())
            ))
        })?;
        let _ = stream.set_nodelay(true);
        stream
            .set_read_timeout(Some(self.config.io_timeout))
            .map_err(|error| RegistryClientError::Network(error.to_string()))?;
        stream
            .set_write_timeout(Some(self.config.io_timeout))
            .map_err(|error| RegistryClientError::Network(error.to_string()))?;

        let mut request = String::with_capacity(256);
        request.push_str(&format!("POST {} HTTP/1.1\r\n", endpoint.path));
        request.push_str(&format!("Host: {}\r\n", endpoint.host_header()));
        request.push_str("User-Agent: aurora-registry-client/1.0\r\n");
        request.push_str("Accept: application/json\r\n");
        request.push_str("Content-Type: application/json\r\n");
        request.push_str(&format!(
            "X-Aurora-Schema-Version: {REPORT_SCHEMA_VERSION}\r\n"
        ));
        request.push_str(&format!("X-Aurora-Report-Id: {report_id}\r\n"));
        request.push_str(&format!("Content-Length: {}\r\n", body.len()));
        request.push_str("Connection: close\r\n\r\n");
        stream
            .write_all(request.as_bytes())
            .and_then(|_| stream.write_all(body))
            .and_then(|_| stream.flush())
            .map_err(|error| RegistryClientError::Network(error.to_string()))?;
        read_http_response(&mut stream)
    }

    // -- local files ---------------------------------------------------------

    /// Writes one redacted report under `<queue_dir>/saved/`.
    pub fn save_report_locally(&self, raw: &Value) -> Result<PathBuf, RegistryClientError> {
        let prepared = self.prepare_report(raw)?;
        let dir = self.saved_dir();
        fs::create_dir_all(&dir).map_err(|error| RegistryClientError::QueueIo {
            path: dir.clone(),
            message: error.to_string(),
        })?;
        let path = dir.join(format!("{}.json", prepared.report_id));
        let bytes = serde_json::to_vec_pretty(&prepared.payload)
            .map_err(|error| RegistryClientError::InvalidReport(error.to_string()))?;
        fs::write(&path, bytes).map_err(|error| RegistryClientError::QueueIo {
            path: path.clone(),
            message: error.to_string(),
        })?;
        Ok(path)
    }

    /// Deletes every local trace: the queue file, its temp file and saved reports.
    pub fn delete_local_reports(&self) -> Result<DeleteOutcome, RegistryClientError> {
        let mut removed_saved_files = 0usize;
        let saved = self.saved_dir();
        if saved.is_dir() {
            if let Ok(entries) = fs::read_dir(&saved) {
                removed_saved_files = entries.flatten().count();
            }
            fs::remove_dir_all(&saved).map_err(|error| RegistryClientError::QueueIo {
                path: saved.clone(),
                message: error.to_string(),
            })?;
        }
        let queue = self.queue_path();
        let removed_queue_file = match fs::remove_file(&queue) {
            Ok(()) => true,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
            Err(error) => {
                return Err(RegistryClientError::QueueIo {
                    path: queue,
                    message: error.to_string(),
                })
            }
        };
        let temp = queue.with_file_name(format!("{QUEUE_FILE_NAME}.tmp"));
        let _ = fs::remove_file(temp);
        Ok(DeleteOutcome {
            removed_saved_files,
            removed_queue_file,
        })
    }

    /// Exports the offline queue as a self-describing JSON envelope.
    pub fn export_local_json(&self, out_path: &Path) -> Result<usize, RegistryClientError> {
        let queue = load_queue(&self.queue_path())?;
        let reports: Vec<&Value> = queue
            .entries
            .iter()
            .map(|entry| &entry.payload)
            .collect();
        let envelope = json!({
            "schema": "aurora.perf-report.queue/1",
            "schema_version": REPORT_SCHEMA_VERSION,
            "exported_at_unix_ms": now_unix_ms(),
            "count": reports.len(),
            "reports": reports,
        });
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|error| RegistryClientError::QueueIo {
                    path: parent.to_path_buf(),
                    message: error.to_string(),
                })?;
            }
        }
        let bytes = serde_json::to_vec_pretty(&envelope)
            .map_err(|error| RegistryClientError::InvalidReport(error.to_string()))?;
        fs::write(out_path, bytes).map_err(|error| RegistryClientError::QueueIo {
            path: out_path.to_path_buf(),
            message: error.to_string(),
        })?;
        Ok(reports.len())
    }
}

// ---------------------------------------------------------------------------
// Report redaction
// ---------------------------------------------------------------------------

struct Redacted {
    report_id: String,
    payload: Value,
    redactions: usize,
    dropped_fields: Vec<String>,
    warnings: Vec<String>,
    autotune_group_keys: Vec<String>,
}

fn redact_report(raw: &Value) -> Result<Redacted, RegistryClientError> {
    let object = raw.as_object().ok_or_else(|| {
        RegistryClientError::InvalidReport("report must be a JSON object".into())
    })?;
    let schema_version = object
        .get("schema_version")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            RegistryClientError::InvalidReport(
                "schema_version (integer) is required at the top level".into(),
            )
        })?;
    if schema_version != REPORT_SCHEMA_VERSION {
        return Err(RegistryClientError::UnsupportedSchemaVersion {
            found: schema_version,
            supported: REPORT_SCHEMA_VERSION,
        });
    }

    // Anything not explicitly copied below is dropped by construction.
    let mut r = Redactor::default();
    let report_id = match object.get("report_id").and_then(Value::as_str) {
        Some(id) if is_uuid(id) => id.to_ascii_lowercase(),
        Some(_) => {
            r.drop_field("report_id");
            r.warn("report_id was not a canonical UUID; a fresh id was generated");
            generate_report_id()
        }
        None => generate_report_id(),
    };
    let created_at_unix_ms = object
        .get("created_at_unix_ms")
        .and_then(Value::as_u64)
        .filter(|value| *value > 0)
        .unwrap_or_else(|| {
            r.warn("created_at_unix_ms was missing; the current time was used");
            now_unix_ms()
        });

    let mut payload = Map::new();
    payload.insert("schema_version".into(), json!(REPORT_SCHEMA_VERSION));
    payload.insert("report_id".into(), json!(report_id));
    payload.insert("created_at_unix_ms".into(), json!(created_at_unix_ms));
    payload.insert(
        "client".into(),
        json!({
            "name": "aurora-studio",
            "component": "registry_client",
            "schema": REPORT_SCHEMA_VERSION,
        }),
    );

    // -- app -------------------------------------------------------------
    let mut app = Map::new();
    match object.get("app").and_then(Value::as_object) {
        Some(source) => {
            drop_unknown_keys(source, APP_FIELDS, "app", &mut r);
            put(
                &mut app,
                "version",
                source
                    .get("version")
                    .and_then(Value::as_str)
                    .and_then(|value| r.token(value, "app.version", 64)),
            );
            put(
                &mut app,
                "channel",
                source
                    .get("channel")
                    .and_then(Value::as_str)
                    .and_then(|value| r.token(value, "app.channel", 32)),
            );
            put(
                &mut app,
                "build",
                source
                    .get("build")
                    .and_then(Value::as_str)
                    .and_then(|value| r.token(value, "app.build", 64)),
            );
            put(
                &mut app,
                "platform",
                source
                    .get("platform")
                    .and_then(Value::as_str)
                    .and_then(|value| r.token(value, "app.platform", 32)),
            );
        }
        None => {
            if object.contains_key("app") {
                r.drop_field("app");
            }
            r.warn("app metadata was missing; version recorded as unknown");
        }
    }
    if !app.contains_key("version") {
        app.insert("version".into(), Value::String("unknown".into()));
    }
    payload.insert("app".into(), Value::Object(app));

    // -- device ----------------------------------------------------------
    let mut device = Map::new();
    match object.get("device").and_then(Value::as_object) {
        Some(source) => {
            drop_unknown_keys(source, DEVICE_FIELDS, "device", &mut r);
            put(
                &mut device,
                "model",
                source
                    .get("model")
                    .and_then(Value::as_str)
                    .and_then(|value| r.label(value, "device.model", 128)),
            );
            for (key, max) in [
                ("os", 32usize),
                ("arch", 32),
                ("device_class", 48),
                ("gpu_driver", 64),
                ("gpu_backend", 32),
                ("form_factor", 32),
                ("os_version", 32),
            ] {
                put(
                    &mut device,
                    key,
                    source
                        .get(key)
                        .and_then(Value::as_str)
                        .and_then(|value| r.token(value, &format!("device.{key}"), max)),
                );
            }
            for (key, max) in [
                ("gpu_model", 128usize),
                ("npu_model", 128),
                ("cpu_model", 128),
            ] {
                put(
                    &mut device,
                    key,
                    source
                        .get(key)
                        .and_then(Value::as_str)
                        .and_then(|value| r.label(value, &format!("device.{key}"), max)),
                );
            }
            if let Some(cores) = int_in(source.get("cpu_cores"), 1, 1024) {
                device.insert("cpu_cores".into(), json!(cores));
            }
            if let Some(ram) = int_in(source.get("ram_gb"), 1, 4096) {
                device.insert("ram_gb".into(), json!(ram));
            }
            // A raw machine identifier is a privacy hazard: only accept an
            // already-pseudonymous hex token, never anything else.
            match source.get("device_id").and_then(Value::as_str) {
                Some(value) if is_hex_token(value) => {
                    device.insert(
                        "device_id".into(),
                        Value::String(value.to_ascii_lowercase()),
                    );
                }
                Some(_) => {
                    r.drop_field("device.device_id");
                    r.warn("device_id was not a pseudonymous hex token and was dropped");
                }
                None => {}
            }
        }
        None => {
            if object.contains_key("device") {
                r.drop_field("device");
            }
            r.warn("device metadata was missing; model recorded as unknown");
        }
    }
    if !device.contains_key("model") {
        device.insert("model".into(), Value::String("unknown".into()));
    }
    payload.insert("device".into(), Value::Object(device));

    // -- backend ---------------------------------------------------------
    let backend = object
        .get("backend")
        .and_then(Value::as_str)
        .and_then(|value| r.token(value, "backend", 32))
        .unwrap_or_else(|| {
            r.warn("backend was missing; recorded as unknown");
            "unknown".into()
        });
    payload.insert("backend".into(), Value::String(backend.clone()));

    // -- acceleration / fallback -----------------------------------------
    let mut acceleration = Map::new();
    if let Some(source) = object.get("acceleration").and_then(Value::as_object) {
        drop_unknown_keys(source, ACCELERATION_FIELDS, "acceleration", &mut r);
        put(
            &mut acceleration,
            "requested_backend",
            source
                .get("requested_backend")
                .and_then(Value::as_str)
                .and_then(|value| r.token(value, "acceleration.requested_backend", 32)),
        );
        put(
            &mut acceleration,
            "executed_backend",
            source
                .get("executed_backend")
                .and_then(Value::as_str)
                .and_then(|value| r.token(value, "acceleration.executed_backend", 32)),
        );
        put(
            &mut acceleration,
            "fallback_reason",
            source
                .get("fallback_reason")
                .and_then(Value::as_str)
                .and_then(|value| r.label(value, "acceleration.fallback_reason", 128)),
        );
        put(
            &mut acceleration,
            "adapter",
            source
                .get("adapter")
                .and_then(Value::as_str)
                .and_then(|value| r.label(value, "acceleration.adapter", 128)),
        );
        if let Some(flag) = source.get("fallback").and_then(Value::as_bool) {
            acceleration.insert("fallback".into(), json!(flag));
        }
    } else if object.contains_key("acceleration") {
        r.drop_field("acceleration");
    }
    let requested = acceleration
        .get("requested_backend")
        .and_then(Value::as_str)
        .map(str::to_string);
    let executed = acceleration
        .get("executed_backend")
        .and_then(Value::as_str)
        .map(str::to_string);
    if acceleration.get("fallback").is_none() {
        let inferred = matches!((&requested, &executed), (Some(a), Some(b)) if a != b);
        acceleration.insert("fallback".into(), json!(inferred));
    }
    if !acceleration.is_empty() {
        payload.insert("acceleration".into(), Value::Object(acceleration));
    }

    // -- timings ---------------------------------------------------------
    let mut timings: Vec<Value> = Vec::new();
    let timing_source = object.get("timings").or_else(|| object.get("stages"));
    match timing_source.and_then(Value::as_array) {
        Some(items) => {
            let truncated = items.len() > 256;
            for (index, item) in items.iter().take(256).enumerate() {
                let Some(entry) = item.as_object() else {
                    r.drop_field(&format!("timings[{index}]"));
                    continue;
                };
                let stage = entry
                    .get("stage")
                    .or_else(|| entry.get("name"))
                    .and_then(Value::as_str)
                    .and_then(|value| r.label(value, &format!("timings[{index}].stage"), 64));
                let boundary = entry
                    .get("boundary")
                    .or_else(|| entry.get("timing_boundary"))
                    .and_then(Value::as_str)
                    .and_then(|value| {
                        r.token(value, &format!("timings[{index}].boundary"), 48)
                    });
                let p50 = number_in(
                    entry.get("p50_ms").or_else(|| entry.get("ms")),
                    0.0,
                    86_400_000.0,
                );
                let p95 = number_in(entry.get("p95_ms"), 0.0, 86_400_000.0);
                let samples = int_in(entry.get("samples"), 1, 1_000_000);
                let backend_of_stage = entry
                    .get("backend")
                    .and_then(Value::as_str)
                    .and_then(|value| r.token(value, &format!("timings[{index}].backend"), 32));
                match (stage, boundary, p50) {
                    (Some(stage), Some(boundary), Some(p50)) => {
                        timings.push(json!({
                            "stage": stage,
                            "boundary": boundary,
                            "backend": backend_of_stage.unwrap_or_else(|| backend.clone()),
                            "p50_ms": p50,
                            "p95_ms": p95.unwrap_or(p50),
                            "samples": samples.unwrap_or(1),
                        }));
                    }
                    _ => {
                        r.drop_field(&format!("timings[{index}]"));
                    }
                }
            }
            if truncated {
                r.drop_field("timings[256..]");
                r.warn("timings were truncated to 256 entries");
            }
        }
        None if timing_source.is_some() => {
            r.drop_field("timings");
            r.warn("timings was not an array and was dropped");
        }
        None => {}
    }
    if !timings.is_empty() {
        payload.insert("timings".into(), Value::Array(timings));
    }

    // -- correctness -----------------------------------------------------
    if let Some(source) = object.get("correctness").and_then(Value::as_object) {
        let ok = source.get("ok").and_then(Value::as_bool).unwrap_or(true);
        let mut failures: Vec<Value> = Vec::new();
        if let Some(items) = source.get("failures").and_then(Value::as_array) {
            for (index, item) in items.iter().take(64).enumerate() {
                let Some(entry) = item.as_object() else {
                    r.drop_field(&format!("correctness.failures[{index}]"));
                    continue;
                };
                let stage = entry
                    .get("stage")
                    .and_then(Value::as_str)
                    .and_then(|value| {
                        r.label(value, &format!("correctness.failures[{index}].stage"), 64)
                    })
                    .unwrap_or_else(|| "unknown".into());
                let kind = entry
                    .get("kind")
                    .and_then(Value::as_str)
                    .and_then(|value| {
                        r.token(value, &format!("correctness.failures[{index}].kind"), 64)
                    })
                    .unwrap_or_else(|| "unspecified".into());
                failures.push(json!({ "stage": stage, "kind": kind }));
            }
        }
        // Free-form diagnostics can contain user paths; they are never uploaded.
        for key in source.keys() {
            if key != "ok" && key != "failures" {
                r.drop_field(&format!("correctness.{key}"));
            }
        }
        if !ok && failures.is_empty() {
            failures.push(json!({ "stage": "unknown", "kind": "reported_not_ok" }));
        }
        payload.insert(
            "correctness".into(),
            json!({ "ok": ok, "failures": failures }),
        );
    } else if object.contains_key("correctness") {
        r.drop_field("correctness");
    }

    // -- Dot AutoTune samples --------------------------------------------
    let mut autotune_group_keys: Vec<String> = Vec::new();
    if let Some(source) = object.get("autotune") {
        let tune = source.as_object().ok_or_else(|| {
            RegistryClientError::InvalidReport("autotune must be a JSON object".into())
        })?;
        let samples = tune
            .get("samples")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                RegistryClientError::InvalidReport(
                    "autotune.samples must be an array of benchmark samples".into(),
                )
            })?;
        if samples.is_empty() {
            return Err(RegistryClientError::InvalidReport(
                "autotune.samples must not be empty".into(),
            ));
        }
        if samples.len() > 512 {
            return Err(RegistryClientError::InvalidReport(
                "autotune.samples exceeds 512 entries".into(),
            ));
        }
        let mut clean_samples: Vec<Value> = Vec::with_capacity(samples.len());
        for (index, item) in samples.iter().enumerate() {
            let entry = item.as_object().ok_or_else(|| {
                RegistryClientError::InvalidReport(format!(
                    "autotune.samples[{index}] must be an object"
                ))
            })?;
            let algorithm = require_token(entry, "algorithm", index, 64)?;
            let algorithm_version = require_token(entry, "algorithm_version", index, 48)?;
            let backend_of_sample = match entry.get("backend").and_then(Value::as_str) {
                Some(value) => sanitize_token(value, 32),
                None => backend.clone(),
            };
            if backend_of_sample.is_empty() {
                return Err(RegistryClientError::InvalidReport(format!(
                    "autotune.samples[{index}].backend must be a non-empty token"
                )));
            }
            let input = entry.get("input").and_then(Value::as_object).ok_or_else(|| {
                RegistryClientError::InvalidReport(format!(
                    "autotune.samples[{index}].input must be an object with width/height"
                ))
            })?;
            let width = int_in(input.get("width"), 1, 65_536).ok_or_else(|| {
                RegistryClientError::InvalidReport(format!(
                    "autotune.samples[{index}].input.width must be 1..=65536"
                ))
            })?;
            let height = int_in(input.get("height"), 1, 65_536).ok_or_else(|| {
                RegistryClientError::InvalidReport(format!(
                    "autotune.samples[{index}].input.height must be 1..=65536"
                ))
            })?;
            let quality = require_token(entry, "quality", index, 48)?;
            let timing_boundary = require_token(entry, "timing_boundary", index, 48)?;
            let p50 = number_in(entry.get("p50_ms"), 0.0, 86_400_000.0).ok_or_else(|| {
                RegistryClientError::InvalidReport(format!(
                    "autotune.samples[{index}].p50_ms must be a non-negative number"
                ))
            })?;
            let p95 = number_in(entry.get("p95_ms"), 0.0, 86_400_000.0).unwrap_or(p50);
            let samples_count = int_in(entry.get("samples"), 1, 1_000_000).unwrap_or(1);
            let correctness_ok = entry
                .get("correctness_ok")
                .and_then(Value::as_bool)
                .ok_or_else(|| {
                    RegistryClientError::InvalidReport(format!(
                        "autotune.samples[{index}].correctness_ok must be a boolean"
                    ))
                })?;
            autotune_group_keys.push(autotune_group_key(
                &algorithm,
                &algorithm_version,
                &backend_of_sample,
                width,
                height,
                &quality,
                &timing_boundary,
            ));
            clean_samples.push(json!({
                "algorithm": algorithm,
                "algorithm_version": algorithm_version,
                "backend": backend_of_sample,
                "input": { "width": width, "height": height },
                "quality": quality,
                "timing_boundary": timing_boundary,
                "p50_ms": p50,
                "p95_ms": p95,
                "samples": samples_count,
                "correctness_ok": correctness_ok,
            }));
        }
        payload.insert("autotune".into(), json!({ "samples": clean_samples }));
    }

    // -- environment -----------------------------------------------------
    if let Some(source) = object.get("environment").and_then(Value::as_object) {
        let mut environment = Map::new();
        drop_unknown_keys(source, ENVIRONMENT_FIELDS, "environment", &mut r);
        for (key, max) in [
            ("os_family", 32usize),
            ("os_build", 32),
            ("power_profile", 32),
        ] {
            put(
                &mut environment,
                key,
                source
                    .get(key)
                    .and_then(Value::as_str)
                    .and_then(|value| r.token(value, &format!("environment.{key}"), max)),
            );
        }
        if !environment.is_empty() {
            payload.insert("environment".into(), Value::Object(environment));
        }
    } else if object.contains_key("environment") {
        r.drop_field("environment");
    }

    // Explicitly account for every remaining top-level key: none is forwarded.
    const TOP_LEVEL_ALLOWED: &[&str] = &[
        "schema_version",
        "report_id",
        "created_at_unix_ms",
        "app",
        "device",
        "backend",
        "acceleration",
        "timings",
        "stages",
        "correctness",
        "autotune",
        "environment",
    ];
    for key in object.keys() {
        if !TOP_LEVEL_ALLOWED.contains(&key.as_str()) {
            r.drop_field(key);
        }
    }

    autotune_group_keys.sort();
    autotune_group_keys.dedup();
    Ok(Redacted {
        report_id,
        payload: Value::Object(payload),
        redactions: r.redactions,
        dropped_fields: r.dropped,
        warnings: r.warnings,
        autotune_group_keys,
    })
}

fn require_token(
    entry: &Map<String, Value>,
    key: &str,
    index: usize,
    max_chars: usize,
) -> Result<String, RegistryClientError> {
    entry
        .get(key)
        .and_then(Value::as_str)
        .filter(|value| !looks_sensitive(value))
        .map(|value| sanitize_token(value, max_chars))
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            RegistryClientError::InvalidReport(format!(
                "autotune.samples[{index}].{key} must be a non-empty token"
            ))
        })
}

fn collect_paths(value: &Value, prefix: &str, out: &mut Vec<String>) {
    if out.len() > 256 {
        return;
    }
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                let path = if prefix.is_empty() {
                    key.clone()
                } else {
                    format!("{prefix}.{key}")
                };
                collect_paths(child, &path, out);
            }
        }
        Value::Array(items) => {
            let path = format!("{prefix}[]");
            if items.is_empty() {
                out.push(path);
            } else {
                collect_paths(&items[0], &path, out);
            }
        }
        _ => out.push(prefix.to_string()),
    }
}

// ---------------------------------------------------------------------------
// Queue persistence
// ---------------------------------------------------------------------------

fn load_queue(path: &Path) -> Result<QueueFile, RegistryClientError> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(QueueFile::empty()),
        Err(error) => {
            return Err(RegistryClientError::QueueIo {
                path: path.to_path_buf(),
                message: error.to_string(),
            })
        }
    };
    match serde_json::from_slice::<QueueFile>(&bytes) {
        Ok(queue) if queue.schema == QUEUE_SCHEMA => Ok(queue),
        Ok(queue) => {
            quarantine_queue(path, &format!("unsupported queue schema {}", queue.schema));
            Ok(QueueFile::empty())
        }
        Err(error) => {
            quarantine_queue(path, &error.to_string());
            Ok(QueueFile::empty())
        }
    }
}

/// Moves an unreadable queue aside instead of silently overwriting it, so the
/// user can still recover or inspect it.
fn quarantine_queue(path: &Path, reason: &str) {
    let destination = path.with_file_name(format!(
        "{QUEUE_FILE_NAME}.corrupt-{}",
        now_unix_ms()
    ));
    match fs::rename(path, &destination) {
        Ok(()) => log::warn!(
            "registry_client: queue {} was unreadable ({reason}); moved to {}",
            path.display(),
            destination.display()
        ),
        Err(error) => log::warn!(
            "registry_client: queue {} was unreadable ({reason}) and could not be moved: {error}",
            path.display()
        ),
    }
}

fn save_queue(path: &Path, queue: &QueueFile) -> Result<(), RegistryClientError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|error| RegistryClientError::QueueIo {
                path: parent.to_path_buf(),
                message: error.to_string(),
            })?;
        }
    }
    let bytes = serde_json::to_vec_pretty(queue)
        .map_err(|error| RegistryClientError::InvalidReport(error.to_string()))?;
    let temp = path.with_file_name(format!("{QUEUE_FILE_NAME}.tmp"));
    fs::write(&temp, &bytes).map_err(|error| RegistryClientError::QueueIo {
        path: temp.clone(),
        message: error.to_string(),
    })?;
    // Best-effort durability: a queue is a convenience, not a journal.
    if let Ok(file) = fs::OpenOptions::new().write(true).open(&temp) {
        let _ = file.sync_all();
    }
    fs::rename(&temp, path).map_err(|error| RegistryClientError::QueueIo {
        path: path.to_path_buf(),
        message: error.to_string(),
    })
}

// ---------------------------------------------------------------------------
// Response decoding
// ---------------------------------------------------------------------------

fn is_transient(error: &RegistryClientError) -> bool {
    match error {
        RegistryClientError::Network(_) | RegistryClientError::RetriesExhausted { .. } => true,
        RegistryClientError::HttpStatus { status, .. } => {
            *status == 408 || *status == 425 || *status == 429 || *status >= 500
        }
        _ => false,
    }
}

fn is_retryable_status_error(error: &RegistryClientError) -> bool {
    matches!(error, RegistryClientError::HttpStatus { status, .. } if *status == 408 || *status == 425 || *status == 429 || *status >= 500)
}

fn receipt_from_response(
    raw: RawResponse,
    report_id: &str,
    attempts: u32,
) -> Result<UploadReceipt, RegistryClientError> {
    let ack: Option<RegistryAck> = if raw.body.is_empty() {
        None
    } else {
        serde_json::from_slice(&raw.body).ok()
    };
    let message = ack
        .as_ref()
        .and_then(|ack| ack.message.clone().or_else(|| ack.error.clone()))
        .or_else(|| {
            (!raw.body.is_empty()).then(|| {
                String::from_utf8_lossy(&raw.body)
                    .chars()
                    .take(240)
                    .collect::<String>()
            })
        });
    let success = (200..300).contains(&raw.status);
    if !success {
        return Err(RegistryClientError::HttpStatus {
            status: raw.status,
            code: ack.as_ref().and_then(|ack| ack.error.clone()),
            message: message.unwrap_or_else(|| "request rejected".into()),
        });
    }
    if ack.as_ref().and_then(|ack| ack.accepted) == Some(false) {
        return Err(RegistryClientError::HttpStatus {
            status: raw.status,
            code: ack.as_ref().and_then(|ack| ack.error.clone()),
            message: message.unwrap_or_else(|| "registry did not accept the report".into()),
        });
    }
    Ok(UploadReceipt {
        status: raw.status,
        report_id: ack
            .as_ref()
            .and_then(|ack| ack.report_id.clone())
            .filter(|value| is_uuid(value))
            .unwrap_or_else(|| report_id.to_string()),
        accepted: true,
        duplicate: ack.as_ref().and_then(|ack| ack.duplicate).unwrap_or(false),
        attempts,
        server_message: message,
    })
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn read_http_response(stream: &mut TcpStream) -> Result<RawResponse, RegistryClientError> {
    let mut buffer = Vec::with_capacity(2048);
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        if let Some(position) = find_bytes(&buffer, b"\r\n\r\n") {
            break position;
        }
        if buffer.len() > MAX_RESPONSE_BYTES {
            return Err(RegistryClientError::ResponseParse(
                "response headers exceeded the size limit".into(),
            ));
        }
        let read = stream
            .read(&mut chunk)
            .map_err(|error| RegistryClientError::Network(error.to_string()))?;
        if read == 0 {
            return Err(RegistryClientError::ResponseParse(
                "connection closed before response headers completed".into(),
            ));
        }
        buffer.extend_from_slice(&chunk[..read]);
    };

    let head = std::str::from_utf8(&buffer[..header_end])
        .map_err(|error| RegistryClientError::ResponseParse(error.to_string()))?;
    let mut lines = head.split("\r\n");
    let status_line = lines
        .next()
        .ok_or_else(|| RegistryClientError::ResponseParse("missing status line".into()))?;
    let mut parts = status_line.split_whitespace();
    let version = parts.next().unwrap_or("");
    if !version.starts_with("HTTP/1.") {
        return Err(RegistryClientError::ResponseParse(format!(
            "unexpected status line {status_line:?}"
        )));
    }
    let status: u16 = parts
        .next()
        .and_then(|value| value.parse().ok())
        .ok_or_else(|| RegistryClientError::ResponseParse("missing HTTP status code".into()))?;

    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    let mut content_type = None;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let name = name.trim().to_ascii_lowercase();
        let value = value.trim();
        match name.as_str() {
            "content-length" => content_length = value.parse::<usize>().ok(),
            "transfer-encoding" if value.to_ascii_lowercase().contains("chunked") => {
                chunked = true
            }
            "content-type" => content_type = Some(value.to_string()),
            _ => {}
        }
    }

    let mut body = buffer.split_off(header_end + 4);
    if chunked {
        // Read the full chunked stream before decoding.
        while body.len() < MAX_RESPONSE_BYTES {
            let read = stream
                .read(&mut chunk)
                .map_err(|error| RegistryClientError::Network(error.to_string()))?;
            if read == 0 {
                break;
            }
            body.extend_from_slice(&chunk[..read]);
        }
        if body.len() >= MAX_RESPONSE_BYTES {
            return Err(RegistryClientError::ResponseParse(
                "chunked response exceeded the size limit".into(),
            ));
        }
        body = decode_chunked(&body)?;
    } else {
        let wanted = content_length.unwrap_or(usize::MAX);
        if body.len() > wanted {
            body.truncate(wanted);
        } else {
            while body.len() < wanted.min(MAX_RESPONSE_BYTES) {
                let read = stream
                    .read(&mut chunk)
                    .map_err(|error| RegistryClientError::Network(error.to_string()))?;
                if read == 0 {
                    break;
                }
                body.extend_from_slice(&chunk[..read]);
            }
        }
        if body.len() > MAX_RESPONSE_BYTES {
            return Err(RegistryClientError::ResponseParse(
                "response body exceeded the size limit".into(),
            ));
        }
    }
    Ok(RawResponse {
        status,
        body,
        content_type,
    })
}

fn decode_chunked(data: &[u8]) -> Result<Vec<u8>, RegistryClientError> {
    let mut rest = data;
    let mut out: Vec<u8> = Vec::new();
    loop {
        let Some(line_end) = find_bytes(rest, b"\r\n") else {
            return Err(RegistryClientError::ResponseParse(
                "truncated chunk header".into(),
            ));
        };
        let size_text = std::str::from_utf8(&rest[..line_end])
            .map_err(|error| RegistryClientError::ResponseParse(error.to_string()))?;
        let size_text = size_text.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_text, 16).map_err(|_| {
            RegistryClientError::ResponseParse(format!("invalid chunk size {size_text:?}"))
        })?;
        rest = &rest[line_end + 2..];
        if size == 0 {
            break;
        }
        if rest.len() < size + 2 {
            return Err(RegistryClientError::ResponseParse(
                "truncated chunk body".into(),
            ));
        }
        out.extend_from_slice(&rest[..size]);
        if out.len() > MAX_RESPONSE_BYTES {
            return Err(RegistryClientError::ResponseParse(
                "chunked response exceeded the size limit".into(),
            ));
        }
        rest = &rest[size + 2..];
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};

    const TEST_ID_1: &str = "11111111-1111-4111-8111-111111111111";
    const TEST_ID_2: &str = "22222222-2222-4222-8222-222222222222";

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "aurora-registry-client-test-{tag}-{}-{}",
                std::process::id(),
                now_unix_ms()
            ));
            fs::create_dir_all(&path).expect("create test directory");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[derive(Debug, Clone)]
    struct CapturedRequest {
        method: String,
        path: String,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    }

    struct MockRegistry {
        addr: SocketAddr,
        connections: Arc<AtomicUsize>,
        captured: Arc<Mutex<Vec<CapturedRequest>>>,
        stop: Arc<AtomicBool>,
        handle: Option<JoinHandle<()>>,
    }

    impl MockRegistry {
        fn start(responses: Vec<(u16, &'static str)>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock registry");
            listener.set_nonblocking(true).expect("nonblocking");
            let addr = listener.local_addr().expect("local addr");
            let connections = Arc::new(AtomicUsize::new(0));
            let captured = Arc::new(Mutex::new(Vec::new()));
            let stop = Arc::new(AtomicBool::new(false));
            let connections_thread = Arc::clone(&connections);
            let captured_thread = Arc::clone(&captured);
            let stop_thread = Arc::clone(&stop);
            let handle = thread::spawn(move || {
                let mut index = 0usize;
                while !stop_thread.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
                            connections_thread.fetch_add(1, Ordering::Relaxed);
                            let request = read_mock_request(&mut stream);
                            if let Some(request) = request {
                                captured_thread.lock().unwrap().push(request);
                            }
                            let (status, body) = responses
                                .get(index)
                                .copied()
                                .unwrap_or((200, "{\"accepted\":true}"));
                            index += 1;
                            let response = format!(
                                "HTTP/1.1 {status} MOCK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                body.len(),
                                body
                            );
                            let _ = stream.write_all(response.as_bytes());
                            let _ = stream.flush();
                        }
                        Err(ref error)
                            if error.kind() == std::io::ErrorKind::WouldBlock =>
                        {
                            thread::sleep(Duration::from_millis(2));
                        }
                        Err(_) => thread::sleep(Duration::from_millis(5)),
                    }
                }
            });
            Self {
                addr,
                connections,
                captured,
                stop,
                handle: Some(handle),
            }
        }

        fn endpoint(&self) -> String {
            format!("http://{}/api/v1/reports", self.addr)
        }

        fn connection_count(&self) -> usize {
            self.connections.load(Ordering::Relaxed)
        }

        fn requests(&self) -> Vec<CapturedRequest> {
            self.captured.lock().unwrap().clone()
        }
    }

    impl Drop for MockRegistry {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    fn read_mock_request(stream: &mut TcpStream) -> Option<CapturedRequest> {
        let mut buffer = Vec::new();
        let mut chunk = [0u8; 4096];
        let header_end = loop {
            if let Some(position) = find_bytes(&buffer, b"\r\n\r\n") {
                break position;
            }
            let read = stream.read(&mut chunk).ok()?;
            if read == 0 {
                return None;
            }
            buffer.extend_from_slice(&chunk[..read]);
        };
        let head = String::from_utf8_lossy(&buffer[..header_end]).to_string();
        let mut lines = head.split("\r\n");
        let mut request_line = lines.next()?.split_whitespace();
        let method = request_line.next()?.to_string();
        let path = request_line.next()?.to_string();
        let mut headers = Vec::new();
        let mut content_length = 0usize;
        for line in lines {
            if let Some((name, value)) = line.split_once(':') {
                let name = name.trim().to_ascii_lowercase();
                let value = value.trim().to_string();
                if name == "content-length" {
                    content_length = value.parse().unwrap_or(0);
                }
                headers.push((name, value));
            }
        }
        let mut body = buffer.split_off(header_end + 4);
        while body.len() < content_length {
            let read = stream.read(&mut chunk).ok()?;
            if read == 0 {
                break;
            }
            body.extend_from_slice(&chunk[..read]);
        }
        body.truncate(content_length);
        Some(CapturedRequest {
            method,
            path,
            headers,
            body,
        })
    }

    fn test_config(dir: &Path) -> RegistryClientConfig {
        RegistryClientConfig {
            queue_dir: dir.to_path_buf(),
            max_retries: 1,
            retry_backoff: Duration::from_millis(0),
            connect_timeout: Duration::from_secs(2),
            io_timeout: Duration::from_secs(3),
            max_queue_entries: 50,
            ..Default::default()
        }
    }

    fn sample_report(report_id: &str) -> Value {
        json!({
            "schema_version": 1,
            "report_id": report_id,
            "created_at_unix_ms": now_unix_ms(),
            "app": { "version": "0.1.0", "channel": "dev" },
            "device": {
                "model": "Test Rig",
                "os": "windows",
                "arch": "x86_64",
                "gpu_model": "RTX 4070",
                "device_class": "nvidia-rtx-40",
                "device_id": "0011223344556677"
            },
            "backend": "cuda",
            "timings": [
                { "stage": "develop", "boundary": "stage_wall", "p50_ms": 12.0, "p95_ms": 18.0, "samples": 30 }
            ],
            "correctness": { "ok": true, "failures": [] },
            "acceleration": { "requested_backend": "cuda", "executed_backend": "cuda", "fallback": false },
            "autotune": {
                "samples": [{
                    "algorithm": "dot_demosaic",
                    "algorithm_version": "3",
                    "backend": "cuda",
                    "input": { "width": 6048, "height": 4024 },
                    "quality": "high",
                    "timing_boundary": "kernel_only",
                    "p50_ms": 7.1,
                    "p95_ms": 7.9,
                    "samples": 40,
                    "correctness_ok": true
                }]
            }
        })
    }

    #[test]
    fn consent_required_never_touches_the_network() {
        let server = MockRegistry::start(Vec::new());
        let dir = TempDir::new("consent");
        let client = RegistryClient::new(RegistryClientConfig {
            endpoint_url: Some(server.endpoint()),
            ..test_config(dir.path())
        });
        let report = sample_report(TEST_ID_1);

        let errors = [
            client.upload_report(&report).unwrap_err(),
            client.upload_or_queue(&report).unwrap_err(),
            client.flush_queue().unwrap_err(),
            client.upload_pending(TEST_ID_1).unwrap_err(),
        ];
        for error in errors {
            assert!(
                matches!(error, RegistryClientError::ConsentRequired),
                "unexpected error: {error:?}"
            );
            assert_eq!(error.kind(), "consent_required");
            assert!(error.is_consent_required());
        }
        thread::sleep(Duration::from_millis(30));
        assert_eq!(server.connection_count(), 0);
        assert!(client.pending_reports().unwrap().is_empty());
    }

    #[test]
    fn consent_without_endpoint_is_typed_and_offline() {
        let dir = TempDir::new("no-endpoint");
        let mut client = RegistryClient::new(test_config(dir.path()));
        let outcome = client.grant_consent();
        assert!(outcome.consent_enabled);
        assert!(!outcome.auto_upload_attempted);
        let error = client.upload_report(&sample_report(TEST_ID_1)).unwrap_err();
        assert!(matches!(
            error,
            RegistryClientError::EndpointNotConfigured
        ));
        assert_eq!(error.kind(), "endpoint_not_configured");
    }

    #[test]
    fn preview_redacts_paths_emails_ips_and_unknown_fields() {
        let dir = TempDir::new("redaction");
        let client = RegistryClient::new(test_config(dir.path()));
        let mut report = sample_report(TEST_ID_1);
        let object = report.as_object_mut().unwrap();
        object.insert(
            "notes".into(),
            json!("opened C:\\Users\\alice\\Pictures\\frame.nef"),
        );
        object.insert("hostname".into(), json!("alice-workstation"));
        let device = object.get_mut("device").unwrap().as_object_mut().unwrap();
        device.insert("cpu_model".into(), json!("Intel Core i9"));
        device.insert("serial".into(), json!("SN-12345"));
        device.insert("gpu_model".into(), json!("RTX 4070 at 10.0.0.7"));
        device.insert("device_id".into(), json!("raw-machine-id"));
        let correctness = object.get_mut("correctness").unwrap();
        correctness
            .as_object_mut()
            .unwrap()
            .insert("message".into(), json!("/home/alice/secret.log"));
        object.insert(
            "environment".into(),
            json!({ "os_build": "22631", "user": "alice", "email": "alice@example.com" }),
        );

        let prepared = client.prepare_report(&report).unwrap();
        let payload = &prepared.payload;
        assert_eq!(payload["schema_version"], json!(1));
        assert_eq!(payload["report_id"], json!(TEST_ID_1));
        assert_eq!(payload["device"]["model"], json!("Test Rig"));
        assert!(payload["device"].get("device_id").is_none());
        assert!(payload["device"].get("serial").is_none());
        assert_eq!(payload["device"]["gpu_model"], json!(REDACTED));
        assert!(payload.get("notes").is_none());
        assert!(payload.get("hostname").is_none());
        assert_eq!(payload["correctness"]["ok"], json!(true));
        assert!(payload["correctness"].get("message").is_none());
        assert_eq!(payload["environment"]["os_build"], json!("22631"));
        assert!(payload["environment"].get("user").is_none());
        assert!(payload["environment"].get("email").is_none());
        // The serialized payload never contains the original sensitive values.
        let serialized = serde_json::to_string(payload).unwrap();
        for needle in [
            "alice",
            "C:\\Users",
            "/home/",
            "raw-machine-id",
            "SN-12345",
            "10.0.0.7",
        ] {
            assert!(
                !serialized.contains(needle),
                "payload leaked {needle:?}: {serialized}"
            );
        }
        assert!(prepared.redactions >= 1);
        assert!(prepared.redactions + prepared.dropped_fields.len() >= 3);
        assert!(
            prepared
                .dropped_fields
                .iter()
                .any(|field| field == "notes" || field == "device.serial")
        );

        let preview = client.preview_report(&report).unwrap();
        assert!(preview.fields.iter().any(|field| field == "device.model"));
        assert!(preview
            .fields
            .iter()
            .any(|field| field == "timings[].boundary"));
        assert!(!preview
            .fields
            .iter()
            .any(|field| field.contains("serial")));
        assert!(preview.within_size_limit);
        assert!(!preview.consent_enabled);
    }

    #[test]
    fn queue_persists_is_bounded_and_recovers_from_corruption() {
        let dir = TempDir::new("queue");
        let client = RegistryClient::new(RegistryClientConfig {
            max_queue_entries: 3,
            ..test_config(dir.path())
        });
        for index in 0..5u8 {
            let id = format!("0000000{index}-1111-4111-8111-11111111111{index}");
            assert!(is_uuid(&id), "generated invalid test id: {id}");
            client.enqueue_report(&sample_report(&id)).unwrap();
        }
        let pending = client.pending_reports().unwrap();
        assert_eq!(pending.len(), 3);
        assert_eq!(client.queue_len().unwrap(), 3);

        // A fresh client over the same directory sees the same queue.
        let reopened = RegistryClient::new(RegistryClientConfig {
            max_queue_entries: 3,
            ..test_config(dir.path())
        });
        assert_eq!(reopened.pending_reports().unwrap().len(), 3);

        // Queueing never transmits.
        assert_eq!(reopened.pending_reports().unwrap()[0].attempts, 0);

        // Corrupt queue is quarantined, not silently destroyed.
        fs::write(reopened.queue_path(), b"{not json").unwrap();
        assert!(reopened.pending_reports().unwrap().is_empty());
        let quarantined = fs::read_dir(dir.path())
            .unwrap()
            .flatten()
            .any(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .contains("pending_reports.json.corrupt-")
            });
        assert!(quarantined, "corrupt queue should be moved aside");
    }

    #[test]
    fn grant_consent_auto_uploads_the_queue() {
        let server = MockRegistry::start(vec![(200, "{\"accepted\":true}")]);
        let dir = TempDir::new("auto-upload");
        let mut client = RegistryClient::new(RegistryClientConfig {
            endpoint_url: Some(server.endpoint()),
            auto_upload_after_consent: true,
            ..test_config(dir.path())
        });
        client.enqueue_report(&sample_report(TEST_ID_1)).unwrap();
        client.enqueue_report(&sample_report(TEST_ID_2)).unwrap();
        assert_eq!(client.queue_len().unwrap(), 2);

        let outcome = client.grant_consent();
        assert!(outcome.consent_enabled);
        assert!(outcome.auto_upload_attempted);
        assert_eq!(outcome.error, None);
        assert_eq!(outcome.uploaded, 2);
        assert_eq!(outcome.remaining, 0);
        assert!(client.pending_reports().unwrap().is_empty());
        assert_eq!(server.connection_count(), 2);

        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].method, "POST");
        assert_eq!(requests[0].path, "/api/v1/reports");
        assert!(requests[0]
            .headers
            .iter()
            .any(|(name, value)| name == "content-type" && value == "application/json"));
        let body: Value = serde_json::from_slice(&requests[0].body).unwrap();
        assert_eq!(body["report_id"], json!(TEST_ID_1));
        assert_eq!(body["schema_version"], json!(1));
    }

    #[test]
    fn revoked_consent_blocks_again_immediately() {
        let server = MockRegistry::start(vec![(200, "{\"accepted\":true}")]);
        let dir = TempDir::new("revoke");
        let mut client = RegistryClient::new(RegistryClientConfig {
            endpoint_url: Some(server.endpoint()),
            ..test_config(dir.path())
        });
        client.grant_consent();
        let receipt = client.upload_report(&sample_report(TEST_ID_1)).unwrap();
        assert_eq!(receipt.status, 200);
        assert!(!receipt.duplicate);
        assert_eq!(server.connection_count(), 1);

        client.revoke_consent();
        let error = client.upload_report(&sample_report(TEST_ID_2)).unwrap_err();
        assert!(matches!(error, RegistryClientError::ConsentRequired));
        assert_eq!(server.connection_count(), 1);
    }

    #[test]
    fn duplicate_acknowledgement_is_surfaced() {
        let server = MockRegistry::start(vec![(
            200,
            "{\"accepted\":true,\"duplicate\":true,\"report_id\":\"11111111-1111-4111-8111-111111111111\"}",
        )]);
        let dir = TempDir::new("duplicate");
        let mut client = RegistryClient::new(RegistryClientConfig {
            endpoint_url: Some(server.endpoint()),
            ..test_config(dir.path())
        });
        client.grant_consent();
        let receipt = client.upload_report(&sample_report(TEST_ID_1)).unwrap();
        assert!(receipt.accepted);
        assert!(receipt.duplicate);
        assert_eq!(receipt.report_id, TEST_ID_1);
    }

    #[test]
    fn retries_are_bounded_and_http_errors_are_typed() {
        let server = MockRegistry::start(vec![
            (500, "{\"error\":\"storage_error\"}"),
            (500, "{\"error\":\"storage_error\"}"),
        ]);
        let dir = TempDir::new("retry");
        let mut client = RegistryClient::new(RegistryClientConfig {
            endpoint_url: Some(server.endpoint()),
            max_retries: 1,
            ..test_config(dir.path())
        });
        client.grant_consent();
        let error = client.upload_report(&sample_report(TEST_ID_1)).unwrap_err();
        match &error {
            RegistryClientError::HttpStatus { status, .. } => assert_eq!(*status, 500),
            other => panic!("expected HTTP status error, got {other:?}"),
        }
        assert_eq!(server.connection_count(), 2, "max_retries + 1 attempts");

        // A closed port exhausts the budget without hanging.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let closed = listener.local_addr().unwrap();
        drop(listener);
        let dir2 = TempDir::new("retry-closed");
        let mut offline = RegistryClient::new(RegistryClientConfig {
            endpoint_url: Some(format!("http://{closed}/api/v1/reports")),
            max_retries: 1,
            ..test_config(dir2.path())
        });
        offline.grant_consent();
        let error = offline
            .upload_report(&sample_report(TEST_ID_2))
            .unwrap_err();
        assert_eq!(error.kind(), "retries_exhausted");
    }

    #[test]
    fn queue_retry_budget_is_persisted_between_flushes() {
        let server = MockRegistry::start(vec![
            (500, "{\"error\":\"storage_error\"}"),
            (500, "{\"error\":\"storage_error\"}"),
        ]);
        let dir = TempDir::new("queue-retry");
        let mut client = RegistryClient::new(RegistryClientConfig {
            endpoint_url: Some(server.endpoint()),
            max_retries: 1,
            ..test_config(dir.path())
        });
        client.enqueue_report(&sample_report(TEST_ID_1)).unwrap();
        client.grant_consent();
        let first = client.flush_queue().unwrap();
        assert!(first.uploaded.is_empty());
        assert_eq!(first.failed, 1);
        assert_eq!(first.remaining, 1);
        assert!(first.exhausted >= 1);
        let pending = client.pending_reports().unwrap();
        assert_eq!(pending[0].attempts, 2);
        assert!(pending[0].exhausted);
        assert!(pending[0].last_error.is_some());
        let connections_after_first = server.connection_count();

        // An exhausted entry is not retried again.
        let second = client.flush_queue().unwrap();
        assert_eq!(second.exhausted, 1);
        assert_eq!(second.failed, 0);
        assert_eq!(server.connection_count(), connections_after_first);
    }

    #[test]
    fn local_export_and_delete_cover_all_traces() {
        let dir = TempDir::new("export");
        let client = RegistryClient::new(test_config(dir.path()));
        client.enqueue_report(&sample_report(TEST_ID_1)).unwrap();
        client.enqueue_report(&sample_report(TEST_ID_2)).unwrap();
        let saved = client
            .save_report_locally(&sample_report(TEST_ID_1))
            .unwrap();
        assert!(saved.is_file());

        let out = dir.path().join("export").join("reports.json");
        let count = client.export_local_json(&out).unwrap();
        assert_eq!(count, 2);
        let exported: Value = serde_json::from_slice(&fs::read(&out).unwrap()).unwrap();
        assert_eq!(exported["count"], json!(2));
        assert_eq!(exported["reports"].as_array().unwrap().len(), 2);
        assert_eq!(exported["schema"], json!("aurora.perf-report.queue/1"));

        let outcome = client.delete_local_reports().unwrap();
        assert!(outcome.removed_queue_file);
        assert_eq!(outcome.removed_saved_files, 1);
        assert!(client.pending_reports().unwrap().is_empty());
        assert!(!client.queue_path().exists());
        assert!(!saved.exists());
    }

    #[test]
    fn autotune_samples_enforce_group_integrity() {
        let dir = TempDir::new("autotune");
        let client = RegistryClient::new(test_config(dir.path()));
        let mut report = sample_report(TEST_ID_1);
        let second = report["autotune"]["samples"][0].clone();
        let mut second = second;
        second.as_object_mut().unwrap().insert("quality".into(), json!("ultra"));
        report["autotune"]["samples"]
            .as_array_mut()
            .unwrap()
            .push(second);
        let prepared = client.prepare_report(&report).unwrap();
        assert_eq!(prepared.autotune_group_keys.len(), 2);
        assert_ne!(
            prepared.autotune_group_keys[0],
            prepared.autotune_group_keys[1]
        );
        let preview = client.preview_report(&report).unwrap();
        assert_eq!(preview.autotune_group_keys.len(), 2);

        // Missing timing_boundary is an integrity error: it could mix groups.
        let mut broken = report.clone();
        broken["autotune"]["samples"][0]
            .as_object_mut()
            .unwrap()
            .remove("timing_boundary");
        let error = client.prepare_report(&broken).unwrap_err();
        assert_eq!(error.kind(), "invalid_report");
        assert!(error.to_string().contains("timing_boundary"));
    }

    #[test]
    fn payload_limit_and_schema_version_are_enforced() {
        let dir = TempDir::new("limits");
        let client = RegistryClient::new(RegistryClientConfig {
            max_payload_bytes: 256,
            ..test_config(dir.path())
        });
        let error = client
            .prepare_report(&sample_report(TEST_ID_1))
            .unwrap_err();
        assert!(matches!(
            error,
            RegistryClientError::PayloadTooLarge { .. }
        ));

        let mut future = sample_report(TEST_ID_2);
        future["schema_version"] = json!(9);
        let error = client.prepare_report(&future).unwrap_err();
        assert!(matches!(
            error,
            RegistryClientError::UnsupportedSchemaVersion { found: 9, supported: 1 }
        ));
    }

    #[test]
    fn endpoint_parsing_rejects_unsafe_urls() {
        assert_eq!(
            parse_endpoint("http://127.0.0.1:8787/api/v1/reports")
                .unwrap()
                .path,
            "/api/v1/reports"
        );
        assert!(matches!(
            parse_endpoint("https://example.com/api"),
            Err(RegistryClientError::InvalidEndpoint(_))
        ));
        assert!(matches!(
            parse_endpoint("http://user:pass@example.com/api"),
            Err(RegistryClientError::InvalidEndpoint(_))
        ));
        assert!(matches!(
            parse_endpoint("http://example.com/a\r\nX-Injected: 1"),
            Err(RegistryClientError::InvalidEndpoint(_))
        ));
        let ipv6 = parse_endpoint("http://[::1]:9000/api").unwrap();
        assert_eq!(ipv6.host, "::1");
        assert_eq!(ipv6.port, 9000);
        assert_eq!(ipv6.host_header(), "[::1]:9000");
    }

    #[test]
    fn serializable_perf_report_bridge_works() {
        #[derive(Serialize)]
        struct FakePerfReport {
            schema_version: u64,
            report_id: String,
            created_at_unix_ms: u64,
            app: Value,
            device: Value,
            backend: String,
        }
        let dir = TempDir::new("bridge");
        let client = RegistryClient::new(test_config(dir.path()));
        let report = FakePerfReport {
            schema_version: 1,
            report_id: TEST_ID_1.to_string(),
            created_at_unix_ms: now_unix_ms(),
            app: json!({ "version": "0.2.0" }),
            device: json!({ "model": "Bridge Rig" }),
            backend: "metal".into(),
        };
        let prepared = client.prepare_from_serializable(&report).unwrap();
        assert_eq!(prepared.report_id, TEST_ID_1);
        assert_eq!(prepared.payload["backend"], json!("metal"));
        let queued = client.enqueue_from_serializable(&report).unwrap();
        assert_eq!(queued.queue_len, 1);
    }
}
