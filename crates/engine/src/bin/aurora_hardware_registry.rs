//! Aurora Hardware Registry: performance-report collector, admin API and Web Console.
//!
//! ```text
//! cargo run --locked -p aurora-engine --bin aurora_hardware_registry
//! ```
//!
//! Configuration (environment only — no credentials are ever compiled in):
//!
//! * `AURORA_REGISTRY_ADMIN_TOKEN` — shared secret for admin routes. When unset,
//!   **all** admin routes are disabled (return 404).
//! * `AURORA_REGISTRY_LISTEN` — socket address, default `127.0.0.1:8787`.
//! * `AURORA_REGISTRY_DB` — SQLite file, default `aurora-hardware-registry.db`.
//! * `AURORA_REGISTRY_BACKUP_DIR` — directory for `VACUUM INTO` backups.
//! * `AURORA_REGISTRY_MAX_BODY_BYTES` — request body limit, default 2 MiB.
//! * `AURORA_REGISTRY_RATE_LIMIT` — requests per IP per window, default 120.
//! * `AURORA_REGISTRY_RATE_WINDOW_SECS` — window length, default 60.
//!
//! All incoming report bodies are treated as **untrusted data**: they are parsed
//! into `serde_json::Value`, validated against a strict whitelist, parameterized
//! into SQLite and rendered as escaped text in the console. No report content is
//! ever interpreted as code, SQL, HTML, a file path or a command.

use std::collections::{HashMap, HashSet, VecDeque};
use std::env;
use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::{json, Map, Value};

const SUPPORTED_SCHEMA: u64 = 1;
const DEFAULT_MAX_BODY: usize = 2 * 1024 * 1024;
const BACKUP_SCHEMA_VERSION: u32 = 1;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct RegistryConfig {
    listen: String,
    db_path: PathBuf,
    backup_dir: PathBuf,
    admin_token: Option<String>,
    max_body_bytes: usize,
    rate_limit: usize,
    rate_window: Duration,
    read_timeout: Duration,
    write_timeout: Duration,
    max_headers: usize,
    max_header_bytes: usize,
}

impl RegistryConfig {
    fn from_env() -> Self {
        Self {
            listen: env::var("AURORA_REGISTRY_LISTEN")
                .ok()
                .filter(|v| !v.trim().is_empty())
                .unwrap_or_else(|| "127.0.0.1:8787".into()),
            db_path: PathBuf::from(
                env::var("AURORA_REGISTRY_DB")
                    .ok()
                    .filter(|v| !v.trim().is_empty())
                    .unwrap_or_else(|| "aurora-hardware-registry.db".into()),
            ),
            backup_dir: PathBuf::from(
                env::var("AURORA_REGISTRY_BACKUP_DIR")
                    .ok()
                    .filter(|v| !v.trim().is_empty())
                    .unwrap_or_else(|| "aurora-registry-backups".into()),
            ),
            admin_token: env::var("AURORA_REGISTRY_ADMIN_TOKEN")
                .ok()
                .filter(|v| !v.is_empty()),
            max_body_bytes: env::var("AURORA_REGISTRY_MAX_BODY_BYTES")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|v| *v > 0)
                .unwrap_or(DEFAULT_MAX_BODY),
            rate_limit: env::var("AURORA_REGISTRY_RATE_LIMIT")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|v| *v > 0)
                .unwrap_or(120),
            rate_window: Duration::from_secs(
                env::var("AURORA_REGISTRY_RATE_WINDOW_SECS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .filter(|v| *v > 0)
                    .unwrap_or(60),
            ),
            read_timeout: Duration::from_secs(10),
            write_timeout: Duration::from_secs(10),
            max_headers: 100,
            max_header_bytes: 32 * 1024,
        }
    }

    fn test_config(db_path: PathBuf) -> Self {
        Self {
            listen: "127.0.0.1:0".into(),
            db_path: db_path.clone(),
            backup_dir: db_path.parent().unwrap_or(Path::new(".")).join("backups"),
            admin_token: Some("test-admin-token".into()),
            max_body_bytes: DEFAULT_MAX_BODY,
            rate_limit: 120,
            rate_window: Duration::from_secs(60),
            read_timeout: Duration::from_secs(3),
            write_timeout: Duration::from_secs(3),
            max_headers: 100,
            max_header_bytes: 32 * 1024,
        }
    }
}

// ---------------------------------------------------------------------------
// Errors / HTTP types
// ---------------------------------------------------------------------------

#[derive(Debug)]
enum ApiError {
    BadRequest(String),
    Unauthorized,
    NotFound,
    PayloadTooLarge { bytes: usize, limit: usize },
    Conflict(String),
    TooManyRequests { retry_after: u64 },
    Internal(String),
}

impl ApiError {
    fn status(&self) -> u16 {
        match self {
            Self::BadRequest(_) => 400,
            Self::Unauthorized => 401,
            Self::NotFound => 404,
            Self::PayloadTooLarge { .. } => 413,
            Self::Conflict(_) => 409,
            Self::TooManyRequests { .. } => 429,
            Self::Internal(_) => 500,
        }
    }

    fn code(&self) -> &'static str {
        match self {
            Self::BadRequest(_) => "invalid_request",
            Self::Unauthorized => "unauthorized",
            Self::NotFound => "not_found",
            Self::PayloadTooLarge { .. } => "payload_too_large",
            Self::Conflict(_) => "unsupported_schema_version",
            Self::TooManyRequests { .. } => "rate_limited",
            Self::Internal(_) => "internal_error",
        }
    }

    fn message(&self) -> String {
        match self {
            Self::BadRequest(message) => message.clone(),
            Self::Unauthorized => "admin token is required".into(),
            Self::NotFound => "resource not found".into(),
            Self::PayloadTooLarge { bytes, limit } => {
                format!("request body is {bytes} bytes; limit is {limit} bytes")
            }
            Self::Conflict(message) => message.clone(),
            Self::TooManyRequests { retry_after } => {
                format!("too many requests; retry after {retry_after}s")
            }
            Self::Internal(message) => message.clone(),
        }
    }
}

#[derive(Debug)]
struct Request {
    method: String,
    path: String,
    query: Vec<(String, String)>,
    headers: HashMap<String, String>,
    body: Vec<u8>,
    peer: IpAddr,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(&name.to_ascii_lowercase()).map(String::as_str)
    }

    fn query_param(&self, key: &str) -> Option<&str> {
        self.query
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value.as_str())
            .filter(|value| !value.is_empty())
    }
}

#[derive(Debug)]
struct Response {
    status: u16,
    content_type: &'static str,
    body: Vec<u8>,
    extra_headers: Vec<(String, String)>,
    /// Set when the connection must not be kept alive after this response.
    close: bool,
}

impl Response {
    fn json(status: u16, value: Value) -> Self {
        let body = serde_json::to_vec(&value).unwrap_or_else(|_| b"{}".to_vec());
        Self::bytes(status, "application/json; charset=utf-8", body)
    }

    fn bytes(status: u16, content_type: &'static str, body: Vec<u8>) -> Self {
        Self {
            status,
            content_type,
            body,
            extra_headers: Vec::new(),
            close: false,
        }
    }

    fn html(status: u16, body: String) -> Self {
        Self::bytes(status, "text/html; charset=utf-8", body.into_bytes())
    }

    fn text(status: u16, body: String) -> Self {
        Self::bytes(status, "text/plain; charset=utf-8", body.into_bytes())
    }

    fn error(error: &ApiError) -> Self {
        let value = json!({
            "error": error.code(),
            "message": error.message(),
        });
        let mut response = Self::json(error.status(), value);
        if let ApiError::TooManyRequests { retry_after } = error {
            response
                .extra_headers
                .push(("Retry-After".into(), retry_after.to_string()));
        }
        if matches!(error, ApiError::Unauthorized) {
            response
                .extra_headers
                .push(("WWW-Authenticate".into(), "Bearer".into()));
        }
        response.close = true;
        response
    }

    fn write_http1(&self, stream: &mut TcpStream) -> std::io::Result<()> {
        let reason = match self.status {
            200 => "OK",
            201 => "Created",
            202 => "Accepted",
            204 => "No Content",
            400 => "Bad Request",
            401 => "Unauthorized",
            403 => "Forbidden",
            404 => "Not Found",
            405 => "Method Not Allowed",
            409 => "Conflict",
            413 => "Payload Too Large",
            429 => "Too Many Requests",
            500 => "Internal Server Error",
            _ => "Status",
        };
        let mut head = format!(
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\n",
            self.status,
            reason,
            self.content_type,
            self.body.len()
        );
        head.push_str("Cache-Control: no-store\r\n");
        head.push_str("X-Content-Type-Options: nosniff\r\n");
        head.push_str("Referrer-Policy: no-referrer\r\n");
        for (name, value) in &self.extra_headers {
            if is_safe_header(name) && is_safe_header(value) {
                head.push_str(&format!("{name}: {value}\r\n"));
            }
        }
        if self.close {
            head.push_str("Connection: close\r\n");
        } else {
            head.push_str("Connection: keep-alive\r\n");
            head.push_str("Keep-Alive: timeout=5, max=64\r\n");
        }
        head.push_str("\r\n");
        stream.write_all(head.as_bytes())?;
        stream.write_all(&self.body)?;
        stream.flush()
    }
}

fn is_safe_header(value: &str) -> bool {
    !value.is_empty() && value.chars().all(|c| !c.is_control())
}

// ---------------------------------------------------------------------------
// Rate limiter (per-IP sliding window)
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct RateState {
    hits: VecDeque<Instant>,
    last_rejected: Option<Instant>,
}

#[derive(Debug, Default)]
struct RateLimiter {
    entries: HashMap<IpAddr, RateState>,
    last_sweep: Option<Instant>,
}

impl RateLimiter {
    fn check(&mut self, ip: IpAddr, limit: usize, window: Duration, now: Instant) -> Option<u64> {
        if self
            .last_sweep
            .map(|last| now.duration_since(last) >= window)
            .unwrap_or(false)
        {
            self.entries.retain(|_, state| {
                state
                    .hits
                    .back()
                    .map(|hit| now.duration_since(*hit) < window.mul_f64(2.0))
                    .unwrap_or(false)
            });
            self.last_sweep = Some(now);
        }
        if self.last_sweep.is_none() {
            self.last_sweep = Some(now);
        }
        let state = self.entries.entry(ip).or_default();
        while state
            .hits
            .front()
            .map(|hit| now.duration_since(*hit) >= window)
            .unwrap_or(false)
        {
            state.hits.pop_front();
        }
        if state.hits.len() >= limit {
            state.last_rejected = Some(now);
            let retry_after = state
                .hits
                .front()
                .map(|hit| window.saturating_sub(now.duration_since(*hit)).as_secs() + 1)
                .unwrap_or(1);
            return Some(retry_after.max(1));
        }
        state.hits.push_back(now);
        None
    }
}

// ---------------------------------------------------------------------------
// Database
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ReportRow {
    report_id: String,
    created_at_unix_ms: u64,
    received_at_unix_ms: u64,
    schema_version: u64,
    app_version: String,
    app_channel: String,
    app_platform: String,
    device_model: String,
    device_class: String,
    os: String,
    arch: String,
    gpu_model: String,
    gpu_driver: String,
    gpu_backend: String,
    backend: String,
    device_id: String,
    requested_backend: String,
    executed_backend: String,
    fallback: bool,
    fallback_reason: String,
    correctness_ok: bool,
    correctness_failures: usize,
    timings_json: String,
    autotune_json: String,
    environment_json: String,
    raw_json: String,
    source_ip: String,
}

struct Database {
    conn: rusqlite::Connection,
}

impl Database {
    fn open(path: &Path) -> Result<Self, ApiError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|error| {
                    ApiError::Internal(format!("cannot create database directory: {error}"))
                })?;
            }
        }
        let conn = rusqlite::Connection::open(path)
            .map_err(|error| ApiError::Internal(format!("cannot open database: {error}")))?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             PRAGMA foreign_keys=ON;
             PRAGMA busy_timeout=5000;
             CREATE TABLE IF NOT EXISTS reports (
                 report_id TEXT PRIMARY KEY,
                 created_at_unix_ms INTEGER NOT NULL,
                 received_at_unix_ms INTEGER NOT NULL,
                 schema_version INTEGER NOT NULL,
                 app_version TEXT NOT NULL,
                 app_channel TEXT NOT NULL,
                 app_platform TEXT NOT NULL,
                 device_model TEXT NOT NULL,
                 device_class TEXT NOT NULL,
                 os TEXT NOT NULL,
                 arch TEXT NOT NULL,
                 gpu_model TEXT NOT NULL,
                 gpu_driver TEXT NOT NULL,
                 gpu_backend TEXT NOT NULL,
                 backend TEXT NOT NULL,
                 device_id TEXT NOT NULL,
                 requested_backend TEXT NOT NULL,
                 executed_backend TEXT NOT NULL,
                 fallback INTEGER NOT NULL,
                 fallback_reason TEXT NOT NULL,
                 correctness_ok INTEGER NOT NULL,
                 correctness_failures INTEGER NOT NULL,
                 timings_json TEXT NOT NULL,
                 autotune_json TEXT NOT NULL,
                 environment_json TEXT NOT NULL,
                 raw_json TEXT NOT NULL,
                 source_ip TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS reports_device_idx ON reports(device_model);
             CREATE INDEX IF NOT EXISTS reports_backend_idx ON reports(backend);
             CREATE INDEX IF NOT EXISTS reports_received_idx ON reports(received_at_unix_ms);
             CREATE TABLE IF NOT EXISTS admin_audit (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 at_unix_ms INTEGER NOT NULL,
                 action TEXT NOT NULL,
                 detail TEXT NOT NULL
             );",
        )
        .map_err(|error| ApiError::Internal(format!("cannot initialize database: {error}")))?;
        Ok(Self { conn })
    }

    fn insert_report(
        &self,
        row: &ReportRow,
        now_ms: u64,
    ) -> Result<InsertOutcome, ApiError> {
        // Idempotency: the report id is the PRIMARY KEY. A duplicate never
        // overwrites the original and is reported as `duplicate: true`.
        let exists: Option<String> = self
            .conn
            .query_row(
                "SELECT report_id FROM reports WHERE report_id = ?1",
                rusqlite::params![row.report_id],
                |row| row.get(0),
            )
            .optional()
            .map_err(|error| ApiError::Internal(format!("dedup check failed: {error}")))?;
        if exists.is_some() {
            return Ok(InsertOutcome::Duplicate);
        }
        let result = self.conn.execute(
            "INSERT INTO reports (
                 report_id, created_at_unix_ms, received_at_unix_ms, schema_version,
                 app_version, app_channel, app_platform, device_model, device_class,
                 os, arch, gpu_model, gpu_driver, gpu_backend, backend, device_id,
                 requested_backend, executed_backend, fallback, fallback_reason,
                 correctness_ok, correctness_failures, timings_json, autotune_json,
                 environment_json, raw_json, source_ip
             ) VALUES (
                 ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15,
                 ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24, ?25, ?26, ?27
             )",
            rusqlite::params![
                row.report_id,
                row.created_at_unix_ms,
                now_ms,
                row.schema_version,
                row.app_version,
                row.app_channel,
                row.app_platform,
                row.device_model,
                row.device_class,
                row.os,
                row.arch,
                row.gpu_model,
                row.gpu_driver,
                row.gpu_backend,
                row.backend,
                row.device_id,
                row.requested_backend,
                row.executed_backend,
                i64::from(row.fallback),
                row.fallback_reason,
                i64::from(row.correctness_ok),
                row.correctness_failures as i64,
                row.timings_json,
                row.autotune_json,
                row.environment_json,
                row.raw_json,
                row.source_ip,
            ],
        );
        match result {
            Ok(_) => Ok(InsertOutcome::Inserted),
            Err(rusqlite::Error::SqliteFailure(ref error, _))
                if error.code == rusqlite::ErrorCode::ConstraintViolation =>
            {
                Ok(InsertOutcome::Duplicate)
            }
            Err(error) => Err(ApiError::Internal(format!(
                "cannot store report: {error}"
            ))),
        }
    }

    fn list(
        &self,
        device: Option<&str>,
        backend: Option<&str>,
        version: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Value>, ApiError> {
        let mut sql = String::from(
            "SELECT report_id, created_at_unix_ms, received_at_unix_ms, schema_version,
                    app_version, app_channel, app_platform, device_model, device_class,
                    os, arch, gpu_model, gpu_driver, gpu_backend, backend, device_id,
                    requested_backend, executed_backend, fallback, fallback_reason,
                    correctness_ok, correctness_failures, timings_json, autotune_json,
                    environment_json, raw_json, source_ip
             FROM reports WHERE 1=1",
        );
        let mut params: Vec<String> = Vec::new();
        if let Some(device) = device {
            sql.push_str(" AND device_model = ?");
            params.push(device.to_string());
        }
        if let Some(backend) = backend {
            sql.push_str(" AND backend = ?");
            params.push(backend.to_string());
        }
        if let Some(version) = version {
            sql.push_str(" AND app_version = ?");
            params.push(version.to_string());
        }
        sql.push_str(" ORDER BY received_at_unix_ms DESC LIMIT ?");
        let limit_text = limit.to_string();
        params.push(limit_text);
        let mut statement = self
            .conn
            .prepare(&sql)
            .map_err(|error| ApiError::Internal(format!("cannot query reports: {error}")))?;
        let rows = statement
            .query_map(rusqlite::params_from_iter(params.iter().map(String::as_str)), |row| {
                let row = row_from_sqlite(row)?;
                Ok(report_json(&row))
            })
            .map_err(|error| ApiError::Internal(format!("cannot query reports: {error}")))?;
        let mut out: Vec<Value> = Vec::new();
        for row in rows {
            out.push(row.map_err(|error| {
                ApiError::Internal(format!("cannot decode report: {error}"))
            })?);
        }
        Ok(out)
    }

    fn all_rows(&self) -> Result<Vec<ReportRow>, ApiError> {
        let mut statement = self.conn.prepare(
            "SELECT report_id, created_at_unix_ms, received_at_unix_ms, schema_version,
                    app_version, app_channel, app_platform, device_model, device_class,
                    os, arch, gpu_model, gpu_driver, gpu_backend, backend, device_id,
                    requested_backend, executed_backend, fallback, fallback_reason,
                    correctness_ok, correctness_failures, timings_json, autotune_json,
                    environment_json, raw_json, source_ip
             FROM reports ORDER BY received_at_unix_ms DESC",
        ).map_err(|error| ApiError::Internal(format!("cannot query reports: {error}")))?;
        let rows = statement
            .query_map([], row_from_sqlite)
            .map_err(|error| ApiError::Internal(format!("cannot query reports: {error}")))?;
        let mut out: Vec<ReportRow> = Vec::new();
        for row in rows {
            out.push(row.map_err(|error| {
                ApiError::Internal(format!("cannot decode report: {error}"))
            })?);
        }
        Ok(out)
    }

    fn delete_report(&self, report_id: &str) -> Result<bool, ApiError> {
        let changed = self
            .conn
            .execute(
                "DELETE FROM reports WHERE report_id = ?1",
                rusqlite::params![report_id],
            )
            .map_err(|error| ApiError::Internal(format!("cannot delete report: {error}")))?;
        Ok(changed > 0)
    }

    fn retention(&self, days: u64) -> Result<usize, ApiError> {
        // Retention is applied as an upper time boundary on `received_at`:
        // reports older than `days` are removed.
        let cutoff = now_unix_ms().saturating_sub(days.saturating_mul(86_400_000));
        let changed = self
            .conn
            .execute(
                "DELETE FROM reports WHERE received_at_unix_ms < ?1",
                rusqlite::params![cutoff as i64],
            )
            .map_err(|error| ApiError::Internal(format!("retention failed: {error}")))?;
        Ok(changed)
    }

    fn backup(&self, dir: &Path, stamp: u64) -> Result<PathBuf, ApiError> {
        std::fs::create_dir_all(dir).map_err(|error| {
            ApiError::Internal(format!("cannot create backup directory: {error}"))
        })?;
        let path = dir.join(format!("registry-{stamp}.sqlite3"));
        // Extra defence in depth: reject a backup path containing a quote,
        // which could terminate the SQL string literal in VACUUM INTO.
        let path_text = path.to_string_lossy();
        if path_text.contains('\'') {
            return Err(ApiError::Internal(
                "backup path contains an unsupported character".into(),
            ));
        }
        let target = path_text.to_string();
        // `VACUUM INTO` always writes a fresh, consistent snapshot. The target
        // is generated server-side; no request data is interpolated here.
        self.conn
            .execute(&format!("VACUUM INTO '{target}'"), [])
            .map_err(|error| ApiError::Internal(format!("backup failed: {error}")))?;
        Ok(path)
    }

    fn audit(&self, action: &str, detail: &str) {
        let detail = sanitize_token(detail, 240);
        if let Err(error) = self.conn.execute(
            "INSERT INTO admin_audit (at_unix_ms, action, detail) VALUES (?1, ?2, ?3)",
            rusqlite::params![now_unix_ms() as i64, action, detail],
        ) {
            log::warn!("registry: cannot write admin audit entry: {error}");
        }
    }
}

enum InsertOutcome {
    Inserted,
    Duplicate,
}

trait OptionalExt<T> {
    fn optional(self) -> Result<Option<T>, rusqlite::Error>;
}

impl<T> OptionalExt<T> for Result<T, rusqlite::Error> {
    fn optional(self) -> Result<Option<T>, rusqlite::Error> {
        match self {
            Ok(value) => Ok(Some(value)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(error) => Err(error),
        }
    }
}

fn row_from_sqlite(row: &rusqlite::Row<'_>) -> rusqlite::Result<ReportRow> {
    Ok(ReportRow {
        report_id: row.get(0)?,
        created_at_unix_ms: row.get::<_, i64>(1)? as u64,
        received_at_unix_ms: row.get::<_, i64>(2)? as u64,
        schema_version: row.get::<_, i64>(3)? as u64,
        app_version: row.get(4)?,
        app_channel: row.get(5)?,
        app_platform: row.get(6)?,
        device_model: row.get(7)?,
        device_class: row.get(8)?,
        os: row.get(9)?,
        arch: row.get(10)?,
        gpu_model: row.get(11)?,
        gpu_driver: row.get(12)?,
        gpu_backend: row.get(13)?,
        backend: row.get(14)?,
        device_id: row.get(15)?,
        requested_backend: row.get(16)?,
        executed_backend: row.get(17)?,
        fallback: row.get::<_, i64>(18)? != 0,
        fallback_reason: row.get(19)?,
        correctness_ok: row.get::<_, i64>(20)? != 0,
        correctness_failures: row.get::<_, i64>(21)? as usize,
        timings_json: row.get(22)?,
        autotune_json: row.get(23)?,
        environment_json: row.get(24)?,
        raw_json: row.get(25)?,
        source_ip: row.get(26)?,
    })
}

fn parse_json_column(raw: &str) -> Value {
    serde_json::from_str(raw).unwrap_or(Value::Null)
}

fn report_json(row: &ReportRow) -> Value {
    json!({
        "report_id": row.report_id,
        "schema_version": row.schema_version,
        "created_at_unix_ms": row.created_at_unix_ms,
        "received_at_unix_ms": row.received_at_unix_ms,
        "app": {
            "version": row.app_version,
            "channel": row.app_channel,
            "platform": row.app_platform,
        },
        "device": {
            "model": row.device_model,
            "device_class": row.device_class,
            "os": row.os,
            "arch": row.arch,
            "gpu_model": row.gpu_model,
            "gpu_driver": row.gpu_driver,
            "gpu_backend": row.gpu_backend,
            "device_id": row.device_id,
        },
        "backend": row.backend,
        "acceleration": {
            "requested_backend": row.requested_backend,
            "executed_backend": row.executed_backend,
            "fallback": row.fallback,
            "fallback_reason": row.fallback_reason,
        },
        "correctness": {
            "ok": row.correctness_ok,
            "failures": row.correctness_failures,
        },
        "timings": parse_json_column(&row.timings_json),
        "autotune": parse_json_column(&row.autotune_json),
        "environment": parse_json_column(&row.environment_json),
    })
}

// ---------------------------------------------------------------------------
// Report validation (strict, untrusted input)
// ---------------------------------------------------------------------------

fn sanitize_token(value: &str, max_chars: usize) -> String {
    value
        .trim()
        .chars()
        .filter(|ch| {
            ch.is_ascii_alphanumeric()
                || matches!(ch, '_' | '-' | '.' | '+' | ':' | '/' | '(' | ')' | ' ' | ',')
        })
        .take(max_chars)
        .collect::<String>()
        .trim()
        .to_string()
}

fn is_uuid(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.len() != 36 {
        return false;
    }
    bytes.iter().enumerate().all(|(index, byte)| {
        if matches!(index, 8 | 13 | 18 | 23) {
            *byte == b'-'
        } else {
            byte.is_ascii_hexdigit()
        }
    })
}

fn map_string(map: &Map<String, Value>, key: &str, max: usize) -> String {
    map.get(key)
        .and_then(Value::as_str)
        .map(|value| sanitize_token(value, max))
        .unwrap_or_default()
}

fn positive_int(value: Option<&Value>, max: u64) -> Option<u64> {
    value?
        .as_u64()
        .filter(|value| *value > 0 && *value <= max)
}

fn finite_number(value: Option<&Value>) -> Option<f64> {
    value?
        .as_f64()
        .filter(|value| value.is_finite() && *value >= 0.0 && *value <= 86_400_000.0)
}

/// Validates one untrusted JSON object into a normalized storage row.
///
/// Unknown keys are ignored, free-form strings are reduced to a safe token
/// subset, and no field is interpreted as executable content.
fn validate_report(value: &Value, now_ms: u64, source_ip: &str) -> Result<ReportRow, ApiError> {
    let object = value.as_object().ok_or_else(|| {
        ApiError::BadRequest("report must be a JSON object".into())
    })?;

    let schema_version = object
        .get("schema_version")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            ApiError::BadRequest("schema_version (integer) is required".into())
        })?;
    if schema_version != SUPPORTED_SCHEMA {
        return Err(ApiError::Conflict(format!(
            "schema_version {schema_version} is not supported; expected {SUPPORTED_SCHEMA}"
        )));
    }

    let report_id = object
        .get("report_id")
        .and_then(Value::as_str)
        .filter(|value| is_uuid(value))
        .map(str::to_ascii_lowercase)
        .ok_or_else(|| {
            ApiError::BadRequest("report_id must be a canonical UUID".into())
        })?;

    let created_at_unix_ms = object
        .get("created_at_unix_ms")
        .and_then(Value::as_u64)
        .filter(|value| *value > 0 && *value <= now_ms.saturating_add(86_400_000))
        .ok_or_else(|| {
            ApiError::BadRequest("created_at_unix_ms must be a valid timestamp".into())
        })?;

    let app = object
        .get("app")
        .and_then(Value::as_object)
        .ok_or_else(|| ApiError::BadRequest("app must be an object".into()))?;
    let app_version = map_string(app, "version", 64);
    if app_version.is_empty() {
        return Err(ApiError::BadRequest(
            "app.version must be a non-empty string".into(),
        ));
    }

    let device = object
        .get("device")
        .and_then(Value::as_object)
        .ok_or_else(|| ApiError::BadRequest("device must be an object".into()))?;
    let device_model = map_string(device, "model", 128);
    if device_model.is_empty() {
        return Err(ApiError::BadRequest(
            "device.model must be a non-empty string".into(),
        ));
    }

    let backend = object
        .get("backend")
        .and_then(Value::as_str)
        .map(|value| sanitize_token(value, 32))
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            ApiError::BadRequest("backend must be a non-empty string".into())
        })?;

    let acceleration = object.get("acceleration").and_then(Value::as_object);
    let requested_backend = acceleration
        .map(|map| map_string(map, "requested_backend", 32))
        .unwrap_or_default();
    let executed_backend = acceleration
        .map(|map| map_string(map, "executed_backend", 32))
        .unwrap_or_else(|| backend.clone());
    let fallback = acceleration
        .and_then(|map| map.get("fallback").and_then(Value::as_bool))
        .unwrap_or_else(|| !requested_backend.is_empty() && requested_backend != executed_backend);
    let fallback_reason = acceleration
        .map(|map| map_string(map, "fallback_reason", 128))
        .unwrap_or_default();

    let correctness = object.get("correctness").and_then(Value::as_object);
    let correctness_ok = correctness
        .and_then(|map| map.get("ok").and_then(Value::as_bool))
        .unwrap_or(true);
    let correctness_failures = correctness
        .and_then(|map| map.get("failures").and_then(Value::as_array))
        .map(|items| items.len().min(1024))
        .unwrap_or(0);

    let timings_json = validate_timings(object.get("timings"), &backend)?;
    let autotune_json = validate_autotune(object.get("autotune"))?;
    let environment_json = object
        .get("environment")
        .filter(|value| value.is_object())
        .map(|value| value.to_string())
        .unwrap_or_else(|| "{}".into());
    let raw_json = value.to_string();

    Ok(ReportRow {
        report_id,
        created_at_unix_ms,
        received_at_unix_ms: now_ms,
        schema_version,
        app_version,
        app_channel: map_string(app, "channel", 32),
        app_platform: map_string(app, "platform", 32),
        device_model,
        device_class: map_string(device, "device_class", 48),
        os: map_string(device, "os", 32),
        arch: map_string(device, "arch", 32),
        gpu_model: map_string(device, "gpu_model", 128),
        gpu_driver: map_string(device, "gpu_driver", 64),
        gpu_backend: map_string(device, "gpu_backend", 32),
        backend,
        device_id: map_string(device, "device_id", 128),
        requested_backend,
        executed_backend,
        fallback,
        fallback_reason,
        correctness_ok,
        correctness_failures,
        timings_json,
        autotune_json,
        environment_json,
        raw_json,
        source_ip: source_ip.to_string(),
    })
}

fn validate_timings(value: Option<&Value>, backend: &str) -> Result<String, ApiError> {
    let Some(value) = value else {
        return Ok("[]".into());
    };
    let items = value.as_array().ok_or_else(|| {
        ApiError::BadRequest("timings must be an array".into())
    })?;
    if items.len() > 512 {
        return Err(ApiError::BadRequest(
            "timings must not contain more than 512 entries".into(),
        ));
    }
    let mut out: Vec<Value> = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let entry = item.as_object().ok_or_else(|| {
            ApiError::BadRequest(format!("timings[{index}] must be an object"))
        })?;
        let stage = map_string(entry, "stage", 64);
        let boundary = map_string(entry, "boundary", 48);
        let p50 = finite_number(entry.get("p50_ms")).ok_or_else(|| {
            ApiError::BadRequest(format!("timings[{index}].p50_ms must be a number"))
        })?;
        if stage.is_empty() || boundary.is_empty() {
            return Err(ApiError::BadRequest(format!(
                "timings[{index}] requires stage and boundary"
            )));
        }
        let stage_backend = map_string(entry, "backend", 32);
        out.push(json!({
            "stage": stage,
            "boundary": boundary,
            "backend": if stage_backend.is_empty() { backend.to_string() } else { stage_backend },
            "p50_ms": p50,
            "p95_ms": finite_number(entry.get("p95_ms")).unwrap_or(p50),
            "samples": positive_int(entry.get("samples"), 1_000_000).unwrap_or(1),
        }));
    }
    Ok(serde_json::to_string(&out).unwrap_or_else(|_| "[]".into()))
}

fn validate_autotune(value: Option<&Value>) -> Result<String, ApiError> {
    let Some(value) = value else {
        return Ok(json!({"samples": []}).to_string());
    };
    let object = value
        .as_object()
        .ok_or_else(|| ApiError::BadRequest("autotune must be an object".into()))?;
    let samples = object
        .get("samples")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            ApiError::BadRequest("autotune.samples must be an array".into())
        })?;
    if samples.len() > 1024 {
        return Err(ApiError::BadRequest(
            "autotune.samples must not contain more than 1024 entries".into(),
        ));
    }
    let mut out: Vec<Value> = Vec::with_capacity(samples.len());
    for (index, item) in samples.iter().enumerate() {
        let entry = item.as_object().ok_or_else(|| {
            ApiError::BadRequest(format!("autotune.samples[{index}] must be an object"))
        })?;
        let algorithm = required_token(entry, "algorithm", index)?;
        let algorithm_version = required_token(entry, "algorithm_version", index)?;
        let backend = required_token(entry, "backend", index)?;
        let quality = required_token(entry, "quality", index)?;
        let timing_boundary = required_token(entry, "timing_boundary", index)?;
        let input = entry
            .get("input")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                ApiError::BadRequest(format!(
                    "autotune.samples[{index}].input must be an object"
                ))
            })?;
        let width = positive_int(input.get("width"), 65_536).ok_or_else(|| {
            ApiError::BadRequest(format!(
                "autotune.samples[{index}].input.width must be 1..=65536"
            ))
        })?;
        let height = positive_int(input.get("height"), 65_536).ok_or_else(|| {
            ApiError::BadRequest(format!(
                "autotune.samples[{index}].input.height must be 1..=65536"
            ))
        })?;
        let p50 = finite_number(entry.get("p50_ms")).ok_or_else(|| {
            ApiError::BadRequest(format!(
                "autotune.samples[{index}].p50_ms must be a number"
            ))
        })?;
        let correctness_ok = entry
            .get("correctness_ok")
            .and_then(Value::as_bool)
            .ok_or_else(|| {
                ApiError::BadRequest(format!(
                    "autotune.samples[{index}].correctness_ok must be a boolean"
                ))
            })?;
        out.push(json!({
            "algorithm": algorithm,
            "algorithm_version": algorithm_version,
            "backend": backend,
            "input": { "width": width, "height": height },
            "quality": quality,
            "timing_boundary": timing_boundary,
            "p50_ms": p50,
            "p95_ms": finite_number(entry.get("p95_ms")).unwrap_or(p50),
            "samples": positive_int(entry.get("samples"), 1_000_000).unwrap_or(1),
            "correctness_ok": correctness_ok,
        }));
    }
    Ok(serde_json::to_string(&json!({ "samples": out }))
        .unwrap_or_else(|_| "{\"samples\":[]}".into()))
}

fn required_token(entry: &Map<String, Value>, key: &str, index: usize) -> Result<String, ApiError> {
    entry
        .get(key)
        .and_then(Value::as_str)
        .map(|value| sanitize_token(value, 64))
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            ApiError::BadRequest(format!(
                "autotune.samples[{index}].{key} must be a non-empty string"
            ))
        })
}

// ---------------------------------------------------------------------------
// Dot AutoTune read-only grouped export
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
struct AutotuneGroup {
    algorithm: String,
    algorithm_version: String,
    backend: String,
    input_width: u64,
    input_height: u64,
    quality: String,
    timing_boundary: String,
    group_key: String,
    report_count: usize,
    sample_count: usize,
    correctness_failures: usize,
    p50_ms_min: f64,
    p50_ms_median: f64,
    p50_ms_max: f64,
    p95_ms_max: f64,
}

fn autotune_group_key(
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

/// Builds strictly grouped AutoTune aggregates. Every grouping dimension is
/// part of the key and every output row repeats all of them, so calling code
/// cannot accidentally mix algorithm versions, input sizes, quality levels or
/// timing boundaries.
fn build_autotune_groups(rows: &[ReportRow]) -> Vec<AutotuneGroup> {
    #[derive(Default)]
    struct Accumulator {
        samples: usize,
        correctness_failures: usize,
        p50: Vec<f64>,
        p95_max: f64,
        report_ids: HashSet<String>,
    }

    let mut groups: HashMap<(String, [String; 5]), Accumulator> = HashMap::new();
    for row in rows {
        let autotune = parse_json_column(&row.autotune_json);
        let Some(samples) = autotune.get("samples").and_then(Value::as_array) else {
            continue;
        };
        for sample in samples {
            let Some(entry) = sample.as_object() else {
                continue;
            };
            let algorithm = map_string(entry, "algorithm", 64);
            let algorithm_version = map_string(entry, "algorithm_version", 48);
            let backend = map_string(entry, "backend", 32);
            let quality = map_string(entry, "quality", 48);
            let timing_boundary = map_string(entry, "timing_boundary", 48);
            let input = entry.get("input").and_then(Value::as_object);
            let width = input
                .and_then(|map| positive_int(map.get("width"), 65_536))
                .unwrap_or(0);
            let height = input
                .and_then(|map| positive_int(map.get("height"), 65_536))
                .unwrap_or(0);
            let p50 = finite_number(entry.get("p50_ms")).unwrap_or(0.0);
            let p95 = finite_number(entry.get("p95_ms")).unwrap_or(p50);
            let ok = entry
                .get("correctness_ok")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            // Incomplete records are stored but never mixed into an aggregate.
            if algorithm.is_empty()
                || algorithm_version.is_empty()
                || backend.is_empty()
                || quality.is_empty()
                || timing_boundary.is_empty()
                || width == 0
                || height == 0
                || p50 <= 0.0
            {
                continue;
            }
            let key = autotune_group_key(
                &algorithm,
                &algorithm_version,
                &backend,
                width,
                height,
                &quality,
                &timing_boundary,
            );
            // Keep the original values: an escaped group key is for identity,
            // not for reconstructing display fields.
            let fields = [
                algorithm,
                algorithm_version,
                backend,
                quality,
                timing_boundary,
            ];
            let accumulator = groups.entry((key, fields)).or_default();
            accumulator.samples += 1;
            accumulator.p50.push(p50);
            accumulator.p95_max = accumulator.p95_max.max(p95);
            if !ok {
                accumulator.correctness_failures += 1;
            }
            accumulator.report_ids.insert(row.report_id.clone());
        }
    }

    let mut out: Vec<AutotuneGroup> = groups
        .into_iter()
        .map(|((key, fields), accumulator)| {
            let mut p50 = accumulator.p50;
            p50.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let median = p50[p50.len() / 2];
            let minimum = p50[0];
            let maximum = p50[p50.len() - 1];
            let fragments: Vec<&str> = key.split('|').collect();
            AutotuneGroup {
                algorithm: fields[0].clone(),
                algorithm_version: fields[1].clone(),
                backend: fields[2].clone(),
                input_width: width_from_key(&fragments[3]),
                input_height: height_from_key(&fragments[3]),
                quality: fields[3].clone(),
                timing_boundary: fields[4].clone(),
                group_key: key,
                report_count: accumulator.report_ids.len(),
                sample_count: accumulator.samples,
                correctness_failures: accumulator.correctness_failures,
                p50_ms_min: minimum,
                p50_ms_median: median,
                p50_ms_max: maximum,
                p95_ms_max: accumulator.p95_max,
            }
        })
        .collect();
    out.sort_by(|a, b| {
        a.group_key
            .cmp(&b.group_key)
            .then_with(|| a.p50_ms_median.partial_cmp(&b.p50_ms_median).unwrap_or(std::cmp::Ordering::Equal))
    });
    out
}

fn width_from_key(pair: &str) -> u64 {
    pair.split('x').next().and_then(|value| value.parse().ok()).unwrap_or(0)
}

fn height_from_key(pair: &str) -> u64 {
    pair.rsplit('x').next().and_then(|value| value.parse().ok()).unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Web Console (built-in HTML)
// ---------------------------------------------------------------------------

fn escape_html(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ if ch.is_control() => out.push(' '),
            _ => out.push(ch),
        }
    }
    out
}

fn html_table(headers: &[&str], rows: &[[String; 8]]) -> String {
    let mut out = String::from("<table><thead><tr>");
    for header in headers {
        out.push_str(&format!("<th>{}</th>", escape_html(header)));
    }
    out.push_str("</tr></thead><tbody>");
    for row in rows {
        out.push_str("<tr>");
        for cell in row.iter().take(headers.len()) {
            out.push_str(&format!("<td>{}</td>", escape_html(cell)));
        }
        out.push_str("</tr>");
    }
    out.push_str("</tbody></table>");
    out
}

fn console_page(rows: &[ReportRow], autotune: &[AutotuneGroup], admin_enabled: bool) -> String {
    // Device coverage matrix.
    let mut device_backends: HashMap<String, HashSet<String>> = HashMap::new();
    let mut backend_status: HashMap<String, (usize, usize, usize)> = HashMap::new();
    let mut correctness_failures: Vec<[String; 8]> = Vec::new();
    let mut fallback_stats: HashMap<String, (usize, usize)> = HashMap::new();
    let mut anomalies: Vec<String> = Vec::new();
    let mut p50_values: Vec<f64> = Vec::new();

    for row in rows {
        device_backends
            .entry(row.device_model.clone())
            .or_default()
            .insert(row.backend.clone());
        let status = backend_status
            .entry(row.backend.clone())
            .or_insert((0, 0, 0));
        status.0 += 1;
        if row.correctness_ok {
            status.1 += 1;
        } else {
            status.2 += 1;
        }
        let fallback = fallback_stats
            .entry(row.executed_backend.clone())
            .or_insert((0, 0));
        fallback.0 += 1;
        if row.fallback {
            fallback.1 += 1;
        }
        if !row.correctness_ok {
            correctness_failures.push([
                row.report_id.clone(),
                row.device_model.clone(),
                row.backend.clone(),
                row.app_version.clone(),
                row.correctness_failures.to_string(),
                row.fallback_reason.clone(),
                row.created_at_unix_ms.to_string(),
                "correctness".to_string(),
            ]);
        }
        timings_from_row(row, &mut p50_values);
        if row.fallback && row.fallback_reason.is_empty() {
            anomalies.push(format!(
                "{}: {} 回退到 {} 但未记录原因",
                row.report_id, row.requested_backend, row.executed_backend
            ));
        }
    }

    let mut coverage_rows: Vec<[String; 8]> = device_backends
        .iter()
        .map(|(device, backends)| {
            let mut cells = backends.iter().cloned().collect::<Vec<_>>();
            cells.sort();
            [
                device.clone(),
                cells.len().to_string(),
                cells.join(", "),
                "—".into(),
                "—".into(),
                "—".into(),
                "—".into(),
                "—".into(),
            ]
        })
        .collect();
    coverage_rows.sort_by(|a, b| a[0].cmp(&b[0]));

    let mut backend_rows: Vec<[String; 8]> = backend_status
        .iter()
        .map(|(backend, (total, ok, failed))| {
            [
                backend.clone(),
                total.to_string(),
                ok.to_string(),
                failed.to_string(),
                "—".into(),
                "—".into(),
                "—".into(),
                "—".into(),
            ]
        })
        .collect();
    backend_rows.sort_by(|a, b| a[0].cmp(&b[0]));

    let mut fallback_rows: Vec<[String; 8]> = fallback_stats
        .iter()
        .map(|(backend, (total, fallbacks))| {
            let ratio = if *total == 0 {
                0.0
            } else {
                *fallbacks as f64 / *total as f64 * 100.0
            };
            [
                backend.clone(),
                total.to_string(),
                fallbacks.to_string(),
                format!("{ratio:.1}%"),
                "—".into(),
                "—".into(),
                "—".into(),
                "—".into(),
            ]
        })
        .collect();
    fallback_rows.sort_by(|a, b| a[0].cmp(&b[0]));

    let mut uncovered: Vec<String> = Vec::new();
    for device in [
        "Windows / CUDA",
        "Windows / D3D12",
        "macOS / Metal",
        "Linux / Vulkan",
        "Linux / ROCm",
        "Android / Vulkan",
        "Android / QNN",
        "HarmonyOS / NPU",
        "iOS / Metal",
    ] {
        let (os, backend) = device.split_once(" / ").unwrap_or((device, ""));
        if !rows.iter().any(|row| {
            row.os.eq_ignore_ascii_case(os)
                && (row.gpu_backend.eq_ignore_ascii_case(backend)
                    || row.backend.eq_ignore_ascii_case(backend))
        }) {
            uncovered.push(device.to_string());
        }
    }
    if !device_backends.is_empty() && uncovered.is_empty() {
        uncovered.push("（已覆盖全部预设平台）".into());
    }

    let mut autotune_rows: Vec<[String; 8]> = autotune
        .iter()
        .map(|group| {
            [
                group.algorithm.clone(),
                group.algorithm_version.clone(),
                group.backend.clone(),
                format!("{}×{}", group.input_width, group.input_height),
                group.quality.clone(),
                group.timing_boundary.clone(),
                format!(
                    "p50 {:.3}/{:.3}/{:.3} ms (min/med/max), n={}",
                    group.p50_ms_min,
                    group.p50_ms_median,
                    group.p50_ms_max,
                    group.sample_count
                ),
                format!("正确率失败 {}", group.correctness_failures),
            ]
        })
        .collect();
    autotune_rows.sort_by(|a, b| a[0].cmp(&b[0]));

    p50_values.sort_by(|age, b| age.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let percentile = |p: f64| -> f64 {
        if p50_values.is_empty() {
            0.0
        } else {
            let index = ((p50_values.len() - 1) as f64 * p).round() as usize;
            p50_values[index.min(p50_values.len() - 1)]
        }
    };
    let distribution = if p50_values.is_empty() {
        "暂无样本".into()
    } else {
        format!(
            "n={}  min={:.3}  p50={:.3}  p95={:.3}  max={:.3} ms",
            p50_values.len(),
            p50_values[0],
            percentile(0.5),
            percentile(0.95),
            p50_values[p50_values.len() - 1]
        )
    };

    if anomalies.len() > 200 {
        anomalies.truncate(200);
        anomalies.push("（异常记录过多，仅显示前 200 条）".into());
    }
    let anomalies_html = if anomalies.is_empty() {
        "<p class=\"ok\">未发现异常。</p>".into()
    } else {
        format!(
            "<ul>{}</ul>",
            anomalies
                .iter()
                .map(|item| format!("<li>{}</li>", escape_html(item)))
                .collect::<String>()
        )
    };

    format!(
        r#"<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Aurora Hardware Registry · 性能管理后台</title>
<style>
:root{{color-scheme:dark;--bg:#11151b;--panel:#1b212a;--line:#2e3744;--fg:#e6edf3;--muted:#9aa7b8;--accent:#66d9ef;--bad:#ff7b72}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--fg);font:14px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}}
header{{padding:22px 28px;border-bottom:1px solid var(--line);background:var(--panel)}}
h1{{margin:0;font-size:20px}}h2{{font-size:16px;margin:0 0 12px;color:var(--accent)}}
main{{padding:24px 28px;max-width:1600px;margin:auto}}
section{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:18px;margin-bottom:18px;overflow-x:auto}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:18px}}
table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{border-bottom:1px solid var(--line);padding:8px 10px;text-align:left;vertical-align:top}}
th{{color:var(--muted);font-weight:600;white-space:nowrap}}td{{word-break:break-word}}
.muted{{color:var(--muted)}}.ok{{color:#7ee787}}.bad{{color:var(--bad)}}
code{{font-family:ui-monospace,Consolas,monospace;color:var(--accent)}}
a{{color:var(--accent)}}.stat{{font-size:22px;font-weight:700}}
</style></head><body>
<header><h1>Aurora Hardware Registry · 性能管理后台</h1>
<p class="muted">只读数据视图 · 全部内容来自已上报报告 · 管理令牌仅通过服务端环境变量校验</p></header>
<main>
<div class="grid">
<section><h2>报告总数</h2><div class="stat">{}</div></section>
<section><h2>设备覆盖</h2><div class="stat">{}</div></section>
<section><h2>性能分布（stage p50）</h2><p>{}</p></section>
<section><h2>管理接口</h2><p class="{}">{}</p><p class="muted"><code>/api/v1/export.json</code> · <code>/api/v1/export.csv</code> · <code>/api/v1/autotune/export</code></p></section>
</div>
<section><h2>设备覆盖矩阵</h2>{}<p class="muted">未覆盖设备清单：{}</p></section>
<section><h2>各硬件后端执行状态</h2>{}</section>
<section><h2>GPU / NPU 回退统计</h2>{}</section>
<section><h2>正确性失败记录</h2>{}</section>
<section><h2>Dot AutoTune 聚合（严格按算法版本 / 输入尺寸 / 画质 / 计时边界分组）</h2>{}</section>
<section><h2>异常汇总</h2>{}</section>
</main></body></html>"#,
        rows.len(),
        device_backends.len(),
        escape_html(&distribution),
        if admin_enabled { "ok" } else { "bad" },
        if admin_enabled { "管理令牌已配置" } else { "管理令牌未配置，管理接口已禁用" },
        html_table(
            &["设备", "后端数", "已覆盖后端", "", "", "", "", ""],
            &coverage_rows
        ),
        uncovered.iter().map(|item| escape_html(item)).collect::<Vec<_>>().join("、"),
        html_table(&["后端", "报告数", "通过", "失败", "", "", "", ""], &backend_rows),
        html_table(&["执行后端", "报告数", "回退数", "回退率", "", "", "", ""], &fallback_rows),
        if correctness_failures.is_empty() {
            "<p class=\"ok\">无正确性失败记录。</p>".into()
        } else {
            html_table(
                &["报告 ID", "设备", "后端", "版本", "失败数", "回退原因", "时间", "类别"],
                &correctness_failures,
            )
        },
        if autotune_rows.is_empty() {
            "<p class=\"muted\">暂无 AutoTune 样本。</p>".into()
        } else {
            html_table(
                &["算法", "版本", "后端", "输入尺寸", "画质", "计时边界", "性能", "正确性"],
                &autotune_rows,
            )
        },
        anomalies_html,
    )
}

fn timings_from_row(row: &ReportRow, out: &mut Vec<f64>) {
    let timings = parse_json_column(&row.timings_json);
    if let Some(items) = timings.as_array() {
        for item in items {
            if let Some(p50) = finite_number(item.get("p50_ms")) {
                out.push(p50);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// CSV export
// ---------------------------------------------------------------------------

fn csv_escape(value: &str) -> String {
    if value.contains(',') || value.contains('"') || value.contains('\n') || value.contains('\r') {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_string()
    }
}

fn export_csv(rows: &[ReportRow]) -> String {
    let header = [
        "report_id",
        "schema_version",
        "created_at_unix_ms",
        "received_at_unix_ms",
        "app_version",
        "app_channel",
        "app_platform",
        "device_model",
        "device_class",
        "os",
        "arch",
        "gpu_model",
        "gpu_backend",
        "backend",
        "requested_backend",
        "executed_backend",
        "fallback",
        "fallback_reason",
        "correctness_ok",
        "correctness_failures",
    ];
    let mut out = header.join(",") + "\n";
    for row in rows {
        let values = [
            row.report_id.clone(),
            row.schema_version.to_string(),
            row.created_at_unix_ms.to_string(),
            row.received_at_unix_ms.to_string(),
            row.app_version.clone(),
            row.app_channel.clone(),
            row.app_platform.clone(),
            row.device_model.clone(),
            row.device_class.clone(),
            row.os.clone(),
            row.arch.clone(),
            row.gpu_model.clone(),
            row.gpu_backend.clone(),
            row.backend.clone(),
            row.requested_backend.clone(),
            row.executed_backend.clone(),
            row.fallback.to_string(),
            row.fallback_reason.clone(),
            row.correctness_ok.to_string(),
            row.correctness_failures.to_string(),
        ];
        let cells: Vec<String> = values.iter().map(|value| csv_escape(value)).collect();
        out.push_str(&cells.join(","));
        out.push('\n');
    }
    out
}

// ---------------------------------------------------------------------------
// Routing
// ---------------------------------------------------------------------------

struct Registry {
    config: RegistryConfig,
    db: Arc<Mutex<Database>>,
    rate: Arc<Mutex<RateLimiter>>,
    started_at: Instant,
}

impl Registry {
    fn new(config: RegistryConfig) -> Result<Self, ApiError> {
        Ok(Self {
            db: Arc::new(Mutex::new(Database::open(&config.db_path)?)),
            config,
            rate: Arc::new(Mutex::new(RateLimiter::default())),
            started_at: Instant::now(),
        })
    }

    fn handle(&self, request: &Request) -> Result<Response, ApiError> {
        let path = request.path.as_str();
        match (request.method.as_str(), path) {
            ("GET", "/") => Ok(Response::html(200, self.console())),
            ("GET", "/healthz") => Ok(Response::json(
                200,
                json!({
                    "status": "ok",
                    "uptime_secs": self.started_at.elapsed().as_secs(),
                    "schema_version": SUPPORTED_SCHEMA,
                }),
            )),
            ("POST", "/api/v1/reports") => self.post_report(request),
            ("GET", "/api/v1/reports") => self.get_reports(request),
            ("GET", "/api/v1/export.json") => self.export_json(request),
            ("GET", "/api/v1/export.csv") => self.export_csv(request),
            ("GET", "/api/v1/autotune/export") => self.export_autotune(),
            _ if path.starts_with("/api/v1/reports/") && request.method == "DELETE" => {
                let id = &path["/api/v1/reports/".len()..];
                self.delete_report(request, id)
            }
            ("POST", "/api/v1/admin/retention") => self.retention(request),
            _ => Err(ApiError::NotFound),
        }
    }

    fn console(&self) -> String {
        let db = self.db.lock().unwrap();
        let rows = db.all_rows().unwrap_or_default();
        let autotune = build_autotune_groups(&rows);
        console_page(&rows, &autotune, self.config.admin_token.is_some())
    }

    fn authorize(&self, request: &Request) -> Result<(), ApiError> {
        let Some(expected) = self.config.admin_token.as_ref() else {
            // No token configured -> admin surface does not exist at all.
            return Err(ApiError::NotFound);
        };
        let header = request.header("authorization").unwrap_or("");
        let provided = if let Some(token) = header.strip_prefix("Bearer ") {
            token.trim()
        } else if let Some(token) = header.strip_prefix("bearer ") {
            token.trim()
        } else {
            request.header("x-admin-token").unwrap_or("")
        };
        if !constant_time_eq(provided.as_bytes(), expected.as_bytes()) {
            return Err(ApiError::Unauthorized);
        }
        Ok(())
    }

    fn post_report(&self, request: &Request) -> Result<Response, ApiError> {
        if request.body.len() > self.config.max_body_bytes {
            return Err(ApiError::PayloadTooLarge {
                bytes: request.body.len(),
                limit: self.config.max_body_bytes,
            });
        }
        let value: Value = serde_json::from_slice(&request.body).map_err(|error| {
            ApiError::BadRequest(format!("invalid JSON body: {error}"))
        })?;
        // Strict whitelist: forward nothing the schema does not declare.
        let value = whitelist_report(&value);
        let now_ms = now_unix_ms();
        let row = validate_report(&value, now_ms, &request.peer.to_string())?;
        let result = {
            let db = self.db.lock().unwrap();
            db.insert_report(&row, now_ms)?
        };
        let duplicate = matches!(result, InsertOutcome::Duplicate);
        Ok(Response::json(
            201,
            json!({
                "status": "accepted",
                "accepted": true,
                "duplicate": duplicate,
                "report_id": row.report_id,
                "message": if duplicate { "already present" } else { "stored" },
            }),
        ))
    }

    fn get_reports(&self, request: &Request) -> Result<Response, ApiError> {
        let limit = request
            .query_param("limit")
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|value| *value > 0)
            .unwrap_or(200)
            .min(1000);
        let db = self.db.lock().unwrap();
        let reports = db.list(
            request.query_param("device"),
            request.query_param("backend"),
            request.query_param("version"),
            limit,
        )?;
        Ok(Response::json(
            200,
            json!({
                "schema_version": SUPPORTED_SCHEMA,
                "count": reports.len(),
                "reports": reports,
            }),
        ))
    }

    fn export_json(&self, request: &Request) -> Result<Response, ApiError> {
        let db = self.db.lock().unwrap();
        let reports = db.list(
            request.query_param("device"),
            request.query_param("backend"),
            request.query_param("version"),
            1000,
        )?;
        Ok(Response::json(
            200,
            json!({
                "schema": "aurora.hardware-registry.export/1",
                "schema_version": SUPPORTED_SCHEMA,
                "exported_at_unix_ms": now_unix_ms(),
                "count": reports.len(),
                "reports": reports,
            }),
        ))
    }

    fn export_csv(&self, request: &Request) -> Result<Response, ApiError> {
        let db = self.db.lock().unwrap();
        let rows = db.all_rows()?;
        let filtered: Vec<ReportRow> = rows
            .into_iter()
            .filter(|row| {
                request
                    .query_param("device")
                    .map(|value| row.device_model == value)
                    .unwrap_or(true)
                    && request
                        .query_param("backend")
                        .map(|value| row.backend == value)
                        .unwrap_or(true)
                    && request
                        .query_param("version")
                        .map(|value| row.app_version == value)
                        .unwrap_or(true)
            })
            .collect();
        let body = export_csv(&filtered).into_bytes();
        let mut response = Response::bytes(200, "text/csv; charset=utf-8", body);
        response
            .extra_headers
            .push(("Content-Disposition".into(), "attachment; filename=aurora-reports.csv".into()));
        Ok(response)
    }

    fn export_autotune(&self) -> Result<Response, ApiError> {
        let db = self.db.lock().unwrap();
        let rows = db.all_rows()?;
        let groups = build_autotune_groups(&rows);
        // A top-level `grouping` declaration makes accidental cross-group
        // aggregation obvious to the Dot AutoTune consumer.
        Ok(Response::json(
            200,
            json!({
                "schema": "aurora.autotune.aggregate/1",
                "read_only": true,
                "grouping": [
                    "algorithm",
                    "algorithm_version",
                    "backend",
                    "input.width",
                    "input.height",
                    "quality",
                    "timing_boundary"
                ],
                "group_count": groups.len(),
                "groups": groups,
            }),
        ))
    }

    fn delete_report(&self, request: &Request, report_id: &str) -> Result<Response, ApiError> {
        self.authorize(request)?;
        if !is_uuid(report_id) {
            return Err(ApiError::BadRequest(
                "report id must be a canonical UUID".into(),
            ));
        }
        let deleted = {
            let db = self.db.lock().unwrap();
            let deleted = db.delete_report(report_id)?;
            db.audit("delete_report", report_id);
            deleted
        };
        Ok(Response::json(
            200,
            json!({ "deleted": deleted, "report_id": report_id }),
        ))
    }

    fn retention(&self, request: &Request) -> Result<Response, ApiError> {
        self.authorize(request)?;
        let body: Value = serde_json::from_slice(&request.body)
            .map_err(|error| ApiError::BadRequest(format!("invalid JSON body: {error}")))?;
        let object = body.as_object().ok_or_else(|| {
            ApiError::BadRequest("retention request must be a JSON object".into())
        })?;
        let days = object
            .get("retention_days")
            .and_then(Value::as_u64)
            .filter(|value| *value >= 1 && *value <= 3650)
            .ok_or_else(|| {
                ApiError::BadRequest("retention_days must be between 1 and 3650".into())
            })?;
        let backup = object
            .get("backup")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let backup_path = if backup {
            Some({
                let db = self.db.lock().unwrap();
                db.backup(&self.config.backup_dir, now_unix_ms())?
            })
        } else {
            None
        };
        let deleted = {
            let db = self.db.lock().unwrap();
            let deleted = db.retention(days)?;
            db.audit("retention", &format!("{days} days"));
            deleted
        };
        Ok(Response::json(
            200,
            json!({
                "status": "ok",
                "retention_days": days,
                "deleted": deleted,
                "backup": backup_path.map(|path| path.to_string_lossy().to_string()),
                "backup_schema": if backup { BACKUP_SCHEMA_VERSION } else { 0 },
            }),
        ))
    }
}

/// Removes keys not declared by the wire schema before validation/storage.
/// Values are still untrusted; this is a shape filter, not an execution step.
fn whitelist_report(value: &Value) -> Value {
    let Some(object) = value.as_object() else {
        return value.clone();
    };
    let mut out = Map::new();
    const TOP: &[&str] = &[
        "schema_version",
        "report_id",
        "created_at_unix_ms",
        "app",
        "device",
        "backend",
        "acceleration",
        "timings",
        "correctness",
        "autotune",
        "environment",
    ];
    for key in TOP {
        if let Some(child) = object.get(*key) {
            out.insert((*key).to_string(), child.clone());
        }
    }
    if let Some(app) = out.get_mut("app").and_then(Value::as_object_mut) {
        retain_keys(app, &["version", "channel", "platform", "build"]);
    }
    if let Some(device) = out.get_mut("device").and_then(Value::as_object_mut) {
        retain_keys(
            device,
            &[
                "model",
                "os",
                "arch",
                "device_class",
                "gpu_model",
                "gpu_driver",
                "gpu_backend",
                "npu_model",
                "cpu_model",
                "device_id",
            ],
        );
    }
    if let Some(acceleration) = out.get_mut("acceleration").and_then(Value::as_object_mut) {
        retain_keys(
            acceleration,
            &[
                "requested_backend",
                "executed_backend",
                "fallback",
                "fallback_reason",
            ],
        );
    }
    if let Some(correctness) = out.get_mut("correctness").and_then(Value::as_object_mut) {
        retain_keys(correctness, &["ok", "failures"]);
        if let Some(failures) = correctness.get_mut("failures").and_then(Value::as_array_mut) {
            for failure in failures.iter_mut() {
                if let Some(entry) = failure.as_object_mut() {
                    retain_keys(entry, &["stage", "kind"]);
                }
            }
        }
    }
    if let Some(environment) = out.get_mut("environment").and_then(Value::as_object_mut) {
        retain_keys(environment, &["os_family", "os_build", "power_profile"]);
    }
    if let Some(timings) = out.get_mut("timings").and_then(Value::as_array_mut) {
        for timing in timings.iter_mut() {
            if let Some(entry) = timing.as_object_mut() {
                retain_keys(
                    entry,
                    &["stage", "boundary", "backend", "p50_ms", "p95_ms", "samples"],
                );
            }
        }
    }
    if let Some(autotune) = out.get_mut("autotune").and_then(Value::as_object_mut) {
        retain_keys(autotune, &["samples"]);
        if let Some(samples) = autotune.get_mut("samples").and_then(Value::as_array_mut) {
            for sample in samples.iter_mut() {
                if let Some(entry) = sample.as_object_mut() {
                    retain_keys(
                        entry,
                        &[
                            "algorithm",
                            "algorithm_version",
                            "backend",
                            "input",
                            "quality",
                            "timing_boundary",
                            "p50_ms",
                            "p95_ms",
                            "samples",
                            "correctness_ok",
                        ],
                    );
                    if let Some(input) = entry.get_mut("input").and_then(Value::as_object_mut) {
                        retain_keys(input, &["width", "height"]);
                    }
                }
            }
        }
    }
    Value::Object(out)
}

fn retain_keys(map: &mut Map<String, Value>, allowed: &[&str]) {
    let removed: Vec<String> = map
        .keys()
        .filter(|key| !allowed.contains(&key.as_str()))
        .cloned()
        .collect();
    for key in removed {
        map.remove(&key);
    }
}

fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let mut difference = 0u8;
    for (a, b) in left.iter().zip(right) {
        difference |= a ^ b;
    }
    difference == 0
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis().min(u64::MAX as u128) as u64)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// HTTP/1.1 connection handling
// ---------------------------------------------------------------------------

fn parse_request_head(
    head: &str,
) -> Result<(String, String, HashMap<String, String>, String), ApiError> {
    let mut lines = head.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| ApiError::BadRequest("empty request line".into()))?;
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| ApiError::BadRequest("missing method".into()))?
        .to_string();
    let target = parts
        .next()
        .ok_or_else(|| ApiError::BadRequest("missing request target".into()))?
        .to_string();
    let version = parts.next().unwrap_or("");
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err(ApiError::BadRequest("unsupported HTTP version".into()));
    }
    if !matches!(
        method.as_str(),
        "GET" | "POST" | "DELETE" | "HEAD" | "OPTIONS" | "PUT" | "PATCH"
    ) {
        return Err(ApiError::BadRequest("unsupported HTTP method".into()));
    }
    let (path, query) = match target.find('?') {
        Some(index) => (&target[..index], &target[index + 1..]),
        None => (target.as_str(), ""),
    };
    if path.is_empty()
        || !path.starts_with('/')
        || !path.bytes().all(|byte| byte.is_ascii_graphic())
    {
        return Err(ApiError::BadRequest("invalid request target".into()));
    }
    let mut headers = HashMap::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(ApiError::BadRequest("invalid header line".into()));
        };
        let name = name.trim().to_ascii_lowercase();
        if name.is_empty() || !name.bytes().all(|byte| byte.is_ascii_alphanumeric() || byte == b'-') {
            return Err(ApiError::BadRequest("invalid header name".into()));
        }
        if headers.insert(name, value.trim().to_string()).is_some() {
            return Err(ApiError::BadRequest("duplicate header".into()));
        }
    }
    Ok((method, path.to_string(), headers, query.to_string()))
}

fn parse_query(query: &str) -> Vec<(String, String)> {
    if query.is_empty() {
        return Vec::new();
    }
    query
        .split('&')
        .filter_map(|pair| {
            let (name, value) = pair.split_once('=').unwrap_or((pair, ""));
            Some((percent_decode(name), percent_decode(value)))
        })
        .collect()
}

fn percent_decode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' && index + 2 < bytes.len() {
            let hex = &value[index + 1..index + 3];
            if let Ok(byte) = u8::from_str_radix(hex, 16) {
                out.push(byte);
                index += 3;
                continue;
            }
        }
        out.push(bytes[index]);
        index += 1;
    }
    String::from_utf8_lossy(&out).chars().take(256).collect()
}

fn read_request(
    stream: &mut TcpStream,
    config: &RegistryConfig,
    peer: IpAddr,
    keep_alive: &mut bool,
) -> Result<Option<Request>, ApiError> {
    let mut buffer = Vec::with_capacity(4096);
    let mut chunk = [0u8; 8192];
    let header_end = loop {
        if let Some(position) = find_bytes(&buffer, b"\r\n\r\n") {
            break position;
        }
        if buffer.len() > config.max_header_bytes {
            return Err(ApiError::PayloadTooLarge {
                bytes: buffer.len(),
                limit: config.max_header_bytes,
            });
        }
        let read = stream.read(&mut chunk).map_err(|error| {
            ApiError::BadRequest(format!("cannot read request: {error}"))
        })?;
        if read == 0 {
            if buffer.is_empty() {
                return Ok(None);
            }
            return Err(ApiError::BadRequest("incomplete request headers".into()));
        }
        buffer.extend_from_slice(&chunk[..read]);
    };
    if header_end > config.max_header_bytes {
        return Err(ApiError::PayloadTooLarge {
            bytes: header_end,
            limit: config.max_header_bytes,
        });
    }
    let head = std::str::from_utf8(&buffer[..header_end])
        .map_err(|_| ApiError::BadRequest("request headers are not UTF-8".into()))?;
    let (method, path, mut headers, query) = parse_request_head(head)?;
    if headers.len() > config.max_headers {
        return Err(ApiError::BadRequest("too many request headers".into()));
    }
    let connection = headers
        .get("connection")
        .map(String::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    *keep_alive = !connection.contains("close");

    let content_length: usize = match headers.get("content-length") {
        Some(value) => value
            .parse::<usize>()
            .map_err(|_| ApiError::BadRequest("invalid Content-Length".into()))?,
        None => 0,
    };
    if content_length > config.max_body_bytes {
        // Drain a small prefix only; the connection is closed immediately.
        let _ = stream.read(&mut chunk);
        *keep_alive = false;
        return Err(ApiError::PayloadTooLarge {
            bytes: content_length,
            limit: config.max_body_bytes,
        });
    }
    if headers.contains_key("transfer-encoding") {
        *keep_alive = false;
        return Err(ApiError::BadRequest(
            "Transfer-Encoding is not supported".into(),
        ));
    }
    let mut body = buffer.split_off(header_end + 4);
    while body.len() < content_length {
        let read = stream
            .read(&mut chunk)
            .map_err(|error| ApiError::BadRequest(format!("cannot read body: {error}")))?;
        if read == 0 {
            return Err(ApiError::BadRequest("incomplete request body".into()));
        }
        body.extend_from_slice(&chunk[..read]);
    }
    body.truncate(content_length);
    Ok(Some(Request {
        method,
        path,
        query: parse_query(&query),
        headers,
        body,
        peer,
    }))
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|window| window == needle)
}

fn serve_connection(stream: &mut TcpStream, registry: &Registry) {
    let peer = match stream.peer_addr() {
        Ok(address) => address.ip(),
        Err(_) => return,
    };
    let mut keep_alive = true;
    for round in 0..64 {
        let request = match read_request(stream, &registry.config, peer, &mut keep_alive) {
            Ok(Some(request)) => request,
            Ok(None) => break,
            Err(error) => {
                let response = Response::error(&error);
                let _ = response.write_http1(stream);
                break;
            }
        };
        let rate_limited = {
            let mut rate = registry.rate.lock().unwrap();
            rate.check(peer, registry.config.rate_limit, registry.config.rate_window, Instant::now())
        };
        let response = if let Some(retry_after) = rate_limited {
            Response::error(&ApiError::TooManyRequests { retry_after })
        } else {
            match registry.handle(&request) {
                Ok(response) => response,
                Err(error) => Response::error(&error),
            }
        };
        if response.write_http1(stream).is_err() || !keep_alive || round == 63 {
            break;
        }
    }
}

struct ServerHandle {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
}

impl ServerHandle {
    fn start(config: RegistryConfig) -> Result<Self, ApiError> {
        let addr = config
            .listen
            .parse::<SocketAddr>()
            .map_err(|error| ApiError::Internal(format!("invalid listen address: {error}")))?;
        let listener = TcpListener::bind(addr)
            .map_err(|error| ApiError::Internal(format!("cannot bind {addr}: {error}")))?;
        let bound = listener.local_addr().map_err(|error| {
            ApiError::Internal(format!("cannot query bound address: {error}"))
        })?;
        let registry = Arc::new(Registry::new(config)?);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = Arc::clone(&stop);
        let handle = thread::spawn(move || {
            listener
                .set_nonblocking(true)
                .expect("set listener nonblocking");
            while !stop_thread.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let registry = Arc::clone(&registry);
                        let _ = stream.set_nodelay(true);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
                        let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
                        thread::spawn(move || serve_connection(&mut stream, &registry));
                    }
                    Err(ref error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                    }
                    Err(error) => {
                        log::warn!("registry: accept failed: {error}");
                        thread::sleep(Duration::from_millis(10));
                    }
                }
            }
        });
        Ok(Self {
            addr: bound,
            stop,
            thread: Some(handle),
        })
    }

    fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

fn main() {
    let config = RegistryConfig::from_env();
    let addr = config.listen.clone();
    let server = match ServerHandle::start(config) {
        Ok(server) => server,
        Err(error) => {
            eprintln!("aurora-hardware-registry: {error:?}");
            std::process::exit(1);
        }
    };
    println!("Aurora Hardware Registry listening on {}", server.url());
    println!("Web Console: {}/", server.url());
    println!(
        "Admin token: {}",
        if std::env::var("AURORA_REGISTRY_ADMIN_TOKEN")
            .ok()
            .filter(|value| !value.is_empty())
            .is_some()
        {
            "configured (env AURORA_REGISTRY_ADMIN_TOKEN)"
        } else {
            "NOT configured — admin routes disabled"
        }
    );
    println!("Bound from configuration: {addr}");
    // Ctrl-C terminates the listener thread on drop.
    loop {
        thread::sleep(Duration::from_secs(3600));
    }
}

// ---------------------------------------------------------------------------
// Tests: end-to-end HTTP with a real 127.0.0.1:0 listener
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    static TEST_ID_COUNTER: AtomicU64 = AtomicU64::new(1);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "aurora-registry-server-test-{tag}-{}-{}",
                std::process::id(),
                now_unix_ms()
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn test_id() -> String {
        let sequence = TEST_ID_COUNTER.fetch_add(1, Ordering::Relaxed);
        format!("aaaa{sequence:04}-1111-4111-8111-111111111111")
    }

    fn report(report_id: &str) -> Value {
        json!({
            "schema_version": 1,
            "report_id": report_id,
            "created_at_unix_ms": now_unix_ms(),
            "app": { "version": "0.1.0", "channel": "dev", "platform": "windows" },
            "device": {
                "model": "Test Rig",
                "os": "windows",
                "arch": "x86_64",
                "device_class": "nvidia-rtx-40",
                "gpu_model": "RTX 4070",
                "gpu_backend": "cuda",
                "device_id": "0011223344556677"
            },
            "backend": "cuda",
            "acceleration": {
                "requested_backend": "cuda",
                "executed_backend": "cuda",
                "fallback": false
            },
            "timings": [{
                "stage": "develop",
                "boundary": "stage_wall",
                "backend": "cuda",
                "p50_ms": 12.0,
                "p95_ms": 18.0,
                "samples": 30
            }],
            "correctness": { "ok": true, "failures": [] },
            "environment": { "os_family": "windows", "os_build": "22631" },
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

    struct RawResponse {
        status: u16,
        headers: HashMap<String, String>,
        body: Vec<u8>,
    }

    fn send(
        addr: SocketAddr,
        method: &str,
        path: &str,
        body: &[u8],
        headers: &[(&str, &str)],
    ) -> RawResponse {
        let mut stream = TcpStream::connect(addr).expect("connect to registry");
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
        let mut request = format!(
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n"
        );
        if !body.is_empty() {
            request.push_str(&format!("Content-Length: {}\r\n", body.len()));
            request.push_str("Content-Type: application/json\r\n");
        }
        for (name, value) in headers {
            request.push_str(&format!("{name}: {value}\r\n"));
        }
        request.push_str("\r\n");
        stream.write_all(request.as_bytes()).unwrap();
        stream.write_all(body).unwrap();
        stream.flush().unwrap();
        let mut bytes = Vec::new();
        stream.read_to_end(&mut bytes).unwrap();

        let header_end = find_bytes(&bytes, b"\r\n\r\n").expect("HTTP headers");
        let head = String::from_utf8_lossy(&bytes[..header_end]).to_string();
        let mut lines = head.split("\r\n");
        let status = lines
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let mut parsed_headers = HashMap::new();
        for line in lines {
            if let Some((name, value)) = line.split_once(':') {
                parsed_headers.insert(
                    name.trim().to_ascii_lowercase(),
                    value.trim().to_string(),
                );
            }
        }
        RawResponse {
            status,
            headers: parsed_headers,
            body: bytes[header_end + 4..].to_vec(),
        }
    }

    /// Sends only a request header declaring an oversized `Content-Length`,
    /// so the server rejects it without waiting for 2 MiB to arrive.
    fn send_without_body(
        addr: SocketAddr,
        method: &str,
        path: &str,
        content_length: usize,
        headers: &[(&str, &str)],
    ) -> RawResponse {
        let mut stream = TcpStream::connect(addr).expect("connect to registry");
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let mut request = format!(
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Length: {content_length}\r\n"
        );
        for (name, value) in headers {
            request.push_str(&format!("{name}: {value}\r\n"));
        }
        request.push_str("\r\n");
        stream.write_all(request.as_bytes()).unwrap();
        let mut bytes = Vec::new();
        stream.read_to_end(&mut bytes).unwrap();
        let header_end = find_bytes(&bytes, b"\r\n\r\n").expect("HTTP headers");
        let head = String::from_utf8_lossy(&bytes[..header_end]).to_string();
        let status = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        RawResponse {
            status,
            headers: HashMap::new(),
            body: bytes[header_end + 4..].to_vec(),
        }
    }

    fn json_body(response: &RawResponse) -> Value {
        serde_json::from_slice(&response.body).unwrap_or_else(|error| {
            panic!(
                "expected JSON response, got {:?}: {error}",
                String::from_utf8_lossy(&response.body)
            )
        })
    }

    fn start_server(dir: &Path) -> ServerHandle {
        ServerHandle::start(RegistryConfig::test_config(dir.join("registry.db"))).unwrap()
    }

    #[test]
    fn server_starts_stops_and_serves_console() {
        let dir = TempDir::new("lifecycle");
        let mut server = start_server(dir.path());
        assert!(server.url().starts_with("http://127.0.0.1:"));
        let response = send(server.addr, "GET", "/", b"", &[]);
        assert_eq!(response.status, 200);
        let html = String::from_utf8_lossy(&response.body);
        assert!(html.contains("Aurora Hardware Registry"));
        assert!(html.contains("设备覆盖矩阵"));
        assert!(html.contains("各硬件后端执行状态"));
        assert!(html.contains("正确性失败记录"));
        assert!(html.contains("性能分布"));
        assert!(html.contains("回退统计"));
        assert!(html.contains("异常汇总"));
        assert!(html.contains("未覆盖设备清单"));
        let bound = server.addr;
        server.stop();
        // The listener thread has exited and the port is released.
        assert!(TcpStream::connect(bound).is_err());
    }

    #[test]
    fn post_validate_query_export_and_dedup() {
        let dir = TempDir::new("post");
        let server = start_server(dir.path());
        let id = test_id();
        let body = serde_json::to_vec(&report(&id)).unwrap();
        let first = send(server.addr, "POST", "/api/v1/reports", &body, &[]);
        assert_eq!(first.status, 201);
        assert_eq!(json_body(&first)["duplicate"], json!(false));

        let second = send(server.addr, "POST", "/api/v1/reports", &body, &[]);
        assert_eq!(second.status, 201);
        assert_eq!(json_body(&second)["duplicate"], json!(true));
        assert_eq!(json_body(&second)["report_id"], json!(id));

        let list = send(
            server.addr,
            "GET",
            "/api/v1/reports?device=Test%20Rig&backend=cuda&version=0.1.0",
            b"",
            &[],
        );
        assert_eq!(list.status, 200);
        let list = json_body(&list);
        assert_eq!(list["count"], json!(1));
        assert_eq!(list["reports"][0]["report_id"], json!(id));

        let filtered = send(
            server.addr,
            "GET",
            "/api/v1/reports?device=No%20Such%20Device",
            b"",
            &[],
        );
        assert_eq!(json_body(&filtered)["count"], json!(0));

        let json_export = send(server.addr, "GET", "/api/v1/export.json", b"", &[]);
        assert_eq!(json_export.status, 200);
        assert_eq!(json_body(&json_export)["count"], json!(1));

        let csv = send(server.addr, "GET", "/api/v1/export.csv", b"", &[]);
        assert_eq!(csv.status, 200);
        let csv = String::from_utf8_lossy(&csv.body);
        assert!(csv.contains("report_id"));
        assert!(csv.contains(&id));

        let mut invalid = report(&test_id());
        invalid.as_object_mut().unwrap().remove("backend");
        let invalid = send(
            server.addr,
            "POST",
            "/api/v1/reports",
            &serde_json::to_vec(&invalid).unwrap(),
            &[],
        );
        assert_eq!(invalid.status, 400);
        assert_eq!(json_body(&invalid)["error"], json!("invalid_request"));

        let mut wrong_version = report(&test_id());
        wrong_version["schema_version"] = json!(9);
        let wrong_version = send(
            server.addr,
            "POST",
            "/api/v1/reports",
            &serde_json::to_vec(&wrong_version).unwrap(),
            &[],
        );
        assert_eq!(wrong_version.status, 409);
        assert_eq!(
            json_body(&wrong_version)["error"],
            json!("unsupported_schema_version")
        );

        let oversized = send_without_body(
            server.addr,
            "POST",
            "/api/v1/reports",
            2 * 1024 * 1024 + 1,
            &[],
        );
        assert_eq!(oversized.status, 413);
        assert_eq!(json_body(&oversized)["error"], json!("payload_too_large"));
    }

    #[test]
    fn rate_limit_rejects_excess_requests_per_ip() {
        let dir = TempDir::new("rate");
        let mut config = RegistryConfig::test_config(dir.path().join("registry.db"));
        config.rate_limit = 3;
        let server = ServerHandle::start(config).unwrap();
        for _ in 0..3 {
            assert_eq!(send(server.addr, "GET", "/healthz", b"", &[]).status, 200);
        }
        let limited = send(server.addr, "GET", "/healthz", b"", &[]);
        assert_eq!(limited.status, 429);
        assert!(limited.headers.contains_key("retry-after"));
        assert_eq!(json_body(&limited)["error"], json!("rate_limited"));
    }

    #[test]
    fn admin_routes_require_environment_token() {
        let dir = TempDir::new("admin");
        let server = start_server(dir.path());
        let id = test_id();
        let body = serde_json::to_vec(&report(&id)).unwrap();
        assert_eq!(
            send(server.addr, "POST", "/api/v1/reports", &body, &[]).status,
            201
        );

        let unauthorized = send(
            server.addr,
            "DELETE",
            &format!("/api/v1/reports/{id}"),
            b"",
            &[],
        );
        assert_eq!(unauthorized.status, 401);
        assert_eq!(json_body(&unauthorized)["error"], json!("unauthorized"));
        assert_eq!(
            json_body(&send(server.addr, "GET", "/api/v1/reports", b"", &[]))["count"],
            json!(1)
        );

        let authorized = send(
            server.addr,
            "DELETE",
            &format!("/api/v1/reports/{id}"),
            b"",
            &[("Authorization", "Bearer test-admin-token")],
        );
        assert_eq!(authorized.status, 200);
        assert_eq!(json_body(&authorized)["deleted"], json!(true));
        assert_eq!(
            json_body(&send(server.addr, "GET", "/api/v1/reports", b"", &[]))["count"],
            json!(0)
        );

        let retention_unauthorized = send(
            server.addr,
            "POST",
            "/api/v1/admin/retention",
            br#"{"retention_days":30,"backup":false}"#,
            &[],
        );
        assert_eq!(retention_unauthorized.status, 401);

        // With no configured token the whole admin surface is hidden (404).
        let mut config = RegistryConfig::test_config(dir.path().join("registry2.db"));
        config.admin_token = None;
        let no_token = ServerHandle::start(config).unwrap();
        let hidden = send(
            no_token.addr,
            "POST",
            "/api/v1/admin/retention",
            br#"{"retention_days":30,"backup":false}"#,
            &[("Authorization", "Bearer anything")],
        );
        assert_eq!(hidden.status, 404);
    }

    #[test]
    fn retention_deletes_old_rows_and_backs_up_database() {
        let dir = TempDir::new("retention");
        let mut config = RegistryConfig::test_config(dir.path().join("registry.db"));
        config.backup_dir = dir.path().join("backups");
        let server = ServerHandle::start(config).unwrap();
        let id = test_id();
        let body = serde_json::to_vec(&report(&id)).unwrap();
        assert_eq!(
            send(server.addr, "POST", "/api/v1/reports", &body, &[]).status,
            201
        );
        let response = send(
            server.addr,
            "POST",
            "/api/v1/admin/retention",
            br#"{"retention_days":1,"backup":true}"#,
            &[("Authorization", "Bearer test-admin-token")],
        );
        assert_eq!(response.status, 200);
        let value = json_body(&response);
        assert_eq!(value["deleted"], json!(0));
        assert!(value["backup"].as_str().unwrap().ends_with(".sqlite3"));
        assert!(Path::new(value["backup"].as_str().unwrap()).is_file());
        assert_eq!(
            json_body(&send(server.addr, "GET", "/api/v1/reports", b"", &[]))["count"],
            json!(1)
        );

        // Make the row look old by editing the timestamp through SQLite.
        {
            let db = Database::open(&dir.path().join("registry.db")).unwrap();
            db.conn
                .execute(
                    "UPDATE reports SET received_at_unix_ms = 1 WHERE report_id = ?1",
                    rusqlite::params![id],
                )
                .unwrap();
        }
        // A fresh server reads the updated row from SQLite.
        let mut server2 = ServerHandle::start(RegistryConfig::test_config(
            dir.path().join("registry.db"),
        ))
        .unwrap();
        let response = send(
            server2.addr,
            "POST",
            "/api/v1/admin/retention",
            br#"{"retention_days":1,"backup":false}"#,
            &[("Authorization", "Bearer test-admin-token")],
        );
        assert_eq!(response.status, 200);
        assert_eq!(json_body(&response)["deleted"], json!(1));
        assert_eq!(
            json_body(&send(server2.addr, "GET", "/api/v1/reports", b"", &[]))["count"],
            json!(0)
        );
        server2.stop();
    }

    #[test]
    fn autotune_export_never_mixes_grouping_dimensions() {
        let dir = TempDir::new("autotune");
        let server = start_server(dir.path());

        // Same algorithm/backend but different versions, input sizes, quality
        // and timing boundaries. Each report must remain a separate group.
        let cases = [
            ("3", 6048, 4024, "high", "kernel_only"),
            ("4", 6048, 4024, "high", "kernel_only"),
            ("3", 3024, 2012, "high", "kernel_only"),
            ("3", 6048, 4024, "ultra", "kernel_only"),
            ("3", 6048, 4024, "high", "stage_wall"),
        ];
        for (version, width, height, quality, boundary) in cases {
            let mut value = report(&test_id());
            value["autotune"]["samples"][0]["algorithm_version"] = json!(version);
            value["autotune"]["samples"][0]["input"]["width"] = json!(width);
            value["autotune"]["samples"][0]["input"]["height"] = json!(height);
            value["autotune"]["samples"][0]["quality"] = json!(quality);
            value["autotune"]["samples"][0]["timing_boundary"] = json!(boundary);
            value["autotune"]["samples"][0]["p50_ms"] = json!(width as f64 / 1000.0);
            let response = send(
                server.addr,
                "POST",
                "/api/v1/reports",
                &serde_json::to_vec(&value).unwrap(),
                &[],
            );
            assert_eq!(response.status, 201, "{:?}", json_body(&response));
        }

        let response = send(server.addr, "GET", "/api/v1/autotune/export", b"", &[]);
        assert_eq!(response.status, 200);
        let value = json_body(&response);
        assert_eq!(value["read_only"], json!(true));
        let groups = value["groups"].as_array().unwrap();
        assert_eq!(groups.len(), 5, "one group per distinct dimension set");
        let mut keys = HashSet::new();
        for group in groups {
            let key = group["group_key"].as_str().unwrap();
            assert!(keys.insert(key.to_string()), "duplicate group key {key}");
            assert_eq!(group["sample_count"], json!(1));
            assert_eq!(group["report_count"], json!(1));
            assert_eq!(
                group["algorithm_version"].as_str().unwrap(),
                group["group_key"].as_str().unwrap().split('|').nth(1).unwrap()
            );
            assert!(
                group["input_width"].as_u64().unwrap() > 0
                    && group["input_height"].as_u64().unwrap() > 0
            );
            assert!(group["quality"].as_str().unwrap().len() > 0);
            assert!(group["timing_boundary"].as_str().unwrap().len() > 0);
            // Every group repeats all grouping dimensions, so a consumer can
            // never mistake two different boundaries for one distribution.
            let expected = autotune_group_key(
                group["algorithm"].as_str().unwrap(),
                group["algorithm_version"].as_str().unwrap(),
                group["backend"].as_str().unwrap(),
                group["input_width"].as_u64().unwrap(),
                group["input_height"].as_u64().unwrap(),
                group["quality"].as_str().unwrap(),
                group["timing_boundary"].as_str().unwrap(),
            );
            assert_eq!(key, expected);
        }

        // Two samples in one group aggregate together; they must not be mixed
        // with a different algorithm version.
        let mut value = report(&test_id());
        value["autotune"]["samples"][0]["algorithm_version"] = json!("3");
        let response = send(
            server.addr,
            "POST",
            "/api/v1/reports",
            &serde_json::to_vec(&value).unwrap(),
            &[],
        );
        assert_eq!(response.status, 201);
        let value = json_body(&send(server.addr, "GET", "/api/v1/autotune/export", b"", &[]));
        let groups = value["groups"].as_array().unwrap();
        let target = groups
            .iter()
            .find(|group| {
                group["group_key"].as_str().unwrap().split('|').nth(1) == Some("3")
                    && group["input_width"].as_u64() == Some(6048)
                    && group["quality"].as_str() == Some("high")
                    && group["timing_boundary"].as_str() == Some("kernel_only")
            })
            .unwrap();
        assert_eq!(target["sample_count"], json!(2));
        assert_eq!(target["report_count"], json!(2));
    }

    #[test]
    fn report_content_is_never_executed_as_html_or_sql() {
        let dir = TempDir::new("untrusted");
        let server = start_server(dir.path());
        let mut value = report(&test_id());
        value["device"]["model"] = json!("<script>alert('xss')</script>");
        value["app"]["version"] = json!("0.1.0' OR '1'='1");
        value["autotune"]["samples"][0]["algorithm"] = json!("'); DROP TABLE reports; --");
        let response = send(
            server.addr,
            "POST",
            "/api/v1/reports",
            &serde_json::to_vec(&value).unwrap(),
            &[],
        );
        assert_eq!(response.status, 201);

        let console = send(server.addr, "GET", "/", b"", &[]);
        let html = String::from_utf8_lossy(&console.body);
        // The token filter removes angle brackets and quotes before storage,
        // and escape_html() escapes anything that remains. Either way the
        // payload can never become an executable script element.
        assert!(!html.contains("<script"));
        assert!(!html.contains("<script>alert"));

        let list = json_body(&send(server.addr, "GET", "/api/v1/reports", b"", &[]));
        assert_eq!(list["count"], json!(1));
        // The report row still exists: the SQL-looking text was data only.
        let autotune = json_body(&send(server.addr, "GET", "/api/v1/autotune/export", b"", &[]));
        assert_eq!(autotune["group_count"], json!(1));
    }
}
