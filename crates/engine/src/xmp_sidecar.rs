//! Non-destructive XMP sidecar write-back, external-change detection and
//! library-database maintenance.
//!
//! ## Sidecars
//!
//! A sidecar is `<image stem>.xmp` next to the image. This module owns three
//! things [`crate::xmp`] deliberately leaves to its callers:
//!
//! * **A baseline.** [`SidecarFingerprint`] records the SHA-256, length and
//!   mtime of the bytes last seen. SHA-256 is authoritative; mtime is recorded
//!   for diagnostics and cheap "did anything touch this file" checks.
//! * **Conflict detection.** [`detect_change`] compares the current file with a
//!   baseline and reports [`ExternalChange::Modified`],
//!   [`ExternalChange::Deleted`] (the sidecar vanished) or
//!   [`ExternalChange::Created`] (a sidecar appeared where there was none).
//!   A rewrite with identical bytes is not a conflict even when the mtime
//!   moved.
//! * **Resolutions.** [`ConflictResolution::KeepLocal`] merges the local
//!   [`XmpMeta`] into the packet currently on disk (so foreign `crs:`,
//!   `photoshop:` and `tiff:` properties survive), [`ConflictResolution::KeepExternal`]
//!   writes nothing at all, and [`ConflictResolution::SaveBoth`] writes the
//!   local packet to the sidecar while preserving the external packet verbatim
//!   as `<stem>.external.xmp` (then `<stem>.external-2.xmp`, ... so nothing is
//!   ever overwritten).
//!
//! Every write goes to a fresh temporary file in the destination directory,
//! is flushed with `sync_all`, and is published with an atomic rename. A
//! malformed packet is parsed before any file is touched, so a damaged sidecar
//! is never truncated or replaced. Paths inside a Capture One bundle
//! (`.cocatalogdb`, `.cosessiondb`, `.cocatalog`) are refused, matching
//! [`XmpMeta::save`].
//!
//! ## Library database
//!
//! The library is a WAL-mode SQLite file. [`backup_database`] uses
//! `VACUUM INTO` for a consistent online snapshot (committed WAL frames
//! included, no checkpoint required), verifies the copy with
//! `PRAGMA integrity_check`, then atomically publishes it. [`integrity_check`]
//! and [`checkpoint_wal`] expose the maintenance primitives; the destination of
//! a backup is never overwritten and a failed backup leaves no partial file
//! behind.

use std::ffi::OsStr;
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use anyhow::{anyhow, bail, Context, Result};
use rusqlite::{Connection, OpenFlags};

use crate::XmpMeta;

/// How long a maintenance connection waits for a lock held by the live app.
const BUSY_TIMEOUT: Duration = Duration::from_secs(5);

/// The bytes of a sidecar as last seen by Aurora, used as a write-back
/// baseline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SidecarFingerprint {
    /// SHA-256 of the whole packet, byte for byte.
    pub sha256: [u8; 32],
    /// Packet length in bytes.
    pub len: u64,
    /// Last modification time, when the filesystem reports one.
    pub modified: Option<SystemTime>,
}

impl SidecarFingerprint {
    /// Hashes `bytes` and records the mtime of `path` when it exists.
    ///
    /// `path` is the sidecar the bytes came from (or were just written to);
    /// a missing metadata entry is not an error, it only leaves `modified`
    /// as `None`.
    pub fn of_bytes(path: &Path, bytes: &[u8]) -> Self {
        Self {
            sha256: crate::sha256_32(bytes),
            len: bytes.len() as u64,
            modified: fs::metadata(path).ok().and_then(|meta| meta.modified().ok()),
        }
    }

    /// Whether two fingerprints describe the same bytes.
    ///
    /// The hash decides; a changed mtime with unchanged bytes is not a change.
    pub fn same_content(&self, other: &Self) -> bool {
        self.sha256 == other.sha256 && self.len == other.len
    }

    /// Lower-case hexadecimal SHA-256, convenient for logs and persisted
    /// baselines.
    pub fn sha256_hex(&self) -> String {
        let mut out = String::with_capacity(64);
        for byte in self.sha256 {
            out.push(char::from_digit(u32::from(byte >> 4), 16).expect("nibble"));
            out.push(char::from_digit(u32::from(byte & 0x0f), 16).expect("nibble"));
        }
        out
    }
}

/// A sidecar read from disk, with the baseline needed to write it back safely.
#[derive(Clone, Debug)]
pub struct SidecarSnapshot {
    /// The sidecar file this snapshot was read from.
    pub path: PathBuf,
    /// The packet exactly as stored.
    pub bytes: Vec<u8>,
    /// The parsed view [`XmpMeta`] exposes.
    pub meta: XmpMeta,
    /// The baseline to keep until the next write.
    pub fingerprint: SidecarFingerprint,
}

/// What happened to a sidecar since the caller captured its baseline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExternalChange {
    /// Same bytes as the baseline, or no file on both sides.
    None,
    /// A sidecar the baseline recorded no longer exists.
    Deleted,
    /// No baseline had a sidecar, but one exists now.
    Created,
    /// The bytes on disk differ from the baseline.
    Modified,
}

impl ExternalChange {
    /// Whether the caller has to choose a [`ConflictResolution`].
    pub fn is_conflict(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// How to settle a sidecar that changed outside Aurora.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConflictResolution {
    /// Merge the local metadata into the external packet and write it. Unknown
    /// external properties are preserved; fields Aurora owns are overwritten.
    KeepLocal,
    /// When the sidecar changed externally, leave it untouched and report the
    /// situation through [`WriteAction::KeptExternal`].
    KeepExternal,
    /// Write the local packet, after preserving the external packet verbatim
    /// as a sibling `*.external.xmp` file.
    SaveBoth,
}

/// What [`write_sidecar`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteAction {
    /// The merged packet was published.
    Written,
    /// The merged packet was already on disk byte for byte; nothing was
    /// touched.
    Unchanged,
    /// `KeepExternal` was requested; the sidecar was not written.
    KeptExternal,
}

/// The result of [`write_sidecar`].
#[derive(Clone, Debug)]
pub struct WriteOutcome {
    /// The sidecar this outcome describes.
    pub path: PathBuf,
    /// Whether anything was written.
    pub action: WriteAction,
    /// New baseline, or the external baseline for `KeepExternal`. `None` only
    /// when `KeepExternal` keeps a deletion.
    pub fingerprint: Option<SidecarFingerprint>,
    /// The sibling holding the preserved external packet for `SaveBoth`.
    pub preserved_external: Option<PathBuf>,
}

/// `<image stem>.xmp`, the sidecar path Aurora uses.
pub fn sidecar_path(image: &Path) -> PathBuf {
    XmpMeta::sidecar_path(image)
}

/// Reads the sidecar of `image`. `Ok(None)` when there is no sidecar.
///
/// The returned [`SidecarSnapshot`] carries the baseline to pass back to
/// [`write_sidecar`].
pub fn read_sidecar(image: &Path) -> Result<Option<SidecarSnapshot>> {
    read_sidecar_at(&sidecar_path(image))
}

/// [`read_sidecar`] for an explicit sidecar path.
pub fn read_sidecar_at(path: &Path) -> Result<Option<SidecarSnapshot>> {
    let Some(bytes) = read_optional(path)? else {
        return Ok(None);
    };
    let text = std::str::from_utf8(&bytes)
        .with_context(|| format!("{} is not a UTF-8 XMP packet", path.display()))?;
    let meta = XmpMeta::parse(text).with_context(|| format!("parsing {}", path.display()))?;
    let fingerprint = SidecarFingerprint::of_bytes(path, &bytes);
    Ok(Some(SidecarSnapshot { path: path.to_path_buf(), bytes, meta, fingerprint }))
}

/// Fingerprints the sidecar of `image`, or returns `None` when it is absent.
pub fn fingerprint(image: &Path) -> Result<Option<SidecarFingerprint>> {
    fingerprint_at(&sidecar_path(image))
}

/// [`fingerprint`] for an explicit sidecar path.
pub fn fingerprint_at(path: &Path) -> Result<Option<SidecarFingerprint>> {
    Ok(read_optional(path)?.map(|bytes| SidecarFingerprint::of_bytes(path, &bytes)))
}

/// Compares the sidecar of `image` with `baseline`.
pub fn detect_change(image: &Path, baseline: Option<&SidecarFingerprint>) -> Result<ExternalChange> {
    detect_change_at(&sidecar_path(image), baseline)
}

/// [`detect_change`] for an explicit sidecar path.
pub fn detect_change_at(
    path: &Path,
    baseline: Option<&SidecarFingerprint>,
) -> Result<ExternalChange> {
    let current = fingerprint_at(path)?;
    Ok(classify(baseline, current.as_ref()))
}

/// Writes `meta` to the sidecar of `image`, settling an external edit
/// according to `resolution`.
///
/// `baseline` is the fingerprint returned by [`read_sidecar`] (or by the
/// previous write). A `None` baseline means "we have not read this sidecar";
/// an existing file is then reported as [`ExternalChange::Created`] and needs
/// a resolution.
pub fn write_sidecar(
    image: &Path,
    meta: &XmpMeta,
    baseline: Option<&SidecarFingerprint>,
    resolution: ConflictResolution,
) -> Result<WriteOutcome> {
    write_sidecar_at(&sidecar_path(image), meta, baseline, resolution)
}

/// [`write_sidecar`] for an explicit sidecar path.
pub fn write_sidecar_at(
    path: &Path,
    meta: &XmpMeta,
    baseline: Option<&SidecarFingerprint>,
    resolution: ConflictResolution,
) -> Result<WriteOutcome> {
    if in_c1_bundle(path) {
        bail!("refusing to write an XMP sidecar inside a Capture One bundle: {}", path.display());
    }

    let current_bytes = read_optional(path)?;
    let current = current_bytes.as_deref().map(|bytes| SidecarFingerprint::of_bytes(path, bytes));
    let change = classify(baseline, current.as_ref());

    // KeepExternal never needs to parse or touch anything.
    if change.is_conflict() && resolution == ConflictResolution::KeepExternal {
        return Ok(WriteOutcome {
            path: path.to_path_buf(),
            action: WriteAction::KeptExternal,
            fingerprint: current,
            preserved_external: None,
        });
    }

    // Merge before touching the file: a damaged packet must not be replaced.
    let existing_text = match current_bytes.as_deref() {
        Some(bytes) => Some(
            std::str::from_utf8(bytes)
                .with_context(|| format!("{} is not a UTF-8 XMP packet", path.display()))?,
        ),
        None => None,
    };
    let packet = meta
        .render(existing_text)
        .with_context(|| format!("merging the local metadata into {}", path.display()))?;
    let packet_bytes = packet.as_bytes();

    // SaveBoth preserves the external bytes first, so an interrupted write
    // cannot lose them. Identical bytes need no copy.
    let preserved_external = if change.is_conflict() && resolution == ConflictResolution::SaveBoth {
        match current_bytes.as_deref() {
            Some(bytes) if bytes != packet_bytes => Some(preserve_external(path, bytes)?),
            _ => None,
        }
    } else {
        None
    };

    if current_bytes.as_deref() == Some(packet_bytes) {
        return Ok(WriteOutcome {
            path: path.to_path_buf(),
            action: WriteAction::Unchanged,
            fingerprint: current,
            preserved_external,
        });
    }

    write_atomic(path, packet_bytes)?;
    Ok(WriteOutcome {
        path: path.to_path_buf(),
        action: WriteAction::Written,
        fingerprint: Some(SidecarFingerprint::of_bytes(path, packet_bytes)),
        preserved_external,
    })
}

/// Publishes `bytes` at `path` without ever truncating the old file in place.
///
/// The bytes go to a unique `create_new` temporary in the same directory, are
/// flushed with `sync_all`, and the temporary is renamed over `path`. The
/// parent directory is synced on Unix after the rename.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = parent_dir(path);
    fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;

    let (tmp, mut file) = loop {
        let name = format!(
            ".aurora-xmp-{}-{}.tmp",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let tmp = dir.join(name);
        match fs::OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(file) => break (tmp, file),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("creating a temporary beside {}", path.display()));
            }
        }
    };

    let written = file.write_all(bytes).and_then(|()| file.sync_all());
    // Windows cannot rename an open file; close the handle before publishing.
    drop(file);
    if let Err(error) = written {
        let _ = fs::remove_file(&tmp);
        return Err(error).with_context(|| format!("writing {}", path.display()));
    }
    if let Err(error) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(error).with_context(|| format!("replacing {}", path.display()));
    }
    sync_parent(dir);
    Ok(())
}

/// One row of `PRAGMA integrity_check`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntegrityReport {
    /// True when SQLite answered a single `ok`.
    pub ok: bool,
    /// `"ok"`, or every diagnostic row the pragma returned.
    pub messages: Vec<String>,
}

impl IntegrityReport {
    /// A single line suitable for a receipt or log.
    pub fn verdict(&self) -> String {
        if self.ok {
            "ok".to_owned()
        } else if self.messages.is_empty() {
            "integrity_check returned no verdict".to_owned()
        } else {
            self.messages.join("; ")
        }
    }
}

/// Runs `PRAGMA integrity_check` on an open connection.
pub fn integrity_check(conn: &Connection) -> Result<IntegrityReport> {
    let mut statement = conn.prepare("PRAGMA integrity_check").context("PRAGMA integrity_check")?;
    let rows = statement
        .query_map([], |row| row.get::<_, String>(0))
        .context("PRAGMA integrity_check")?;
    let mut messages = Vec::new();
    for row in rows {
        messages.push(row.context("PRAGMA integrity_check")?);
    }
    let ok = messages.len() == 1 && messages[0].eq_ignore_ascii_case("ok");
    Ok(IntegrityReport { ok, messages })
}

/// Runs `PRAGMA integrity_check` on a database file, opened read-only.
///
/// Intended for finished backups; a live WAL database should be checked through
/// an open connection with [`integrity_check`].
pub fn integrity_check_path(path: &Path) -> Result<IntegrityReport> {
    if !path.is_file() {
        bail!("{} is not a SQLite database file", path.display());
    }
    let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .with_context(|| format!("opening {} read-only", path.display()))?;
    conn.busy_timeout(BUSY_TIMEOUT)?;
    integrity_check(&conn)
}

/// The mode passed to `PRAGMA wal_checkpoint`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointMode {
    Passive,
    Full,
    Restart,
    Truncate,
}

impl CheckpointMode {
    fn pragma(self) -> &'static str {
        match self {
            Self::Passive => "PRAGMA wal_checkpoint(PASSIVE)",
            Self::Full => "PRAGMA wal_checkpoint(FULL)",
            Self::Restart => "PRAGMA wal_checkpoint(RESTART)",
            Self::Truncate => "PRAGMA wal_checkpoint(TRUNCATE)",
        }
    }
}

/// The three integers `PRAGMA wal_checkpoint` returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointReport {
    /// A writer or reader prevented the checkpoint from finishing.
    pub busy: bool,
    /// Frames in the WAL before the checkpoint (-1 when not in WAL mode).
    pub log_frames: i64,
    /// Frames moved into the database (-1 when not in WAL mode).
    pub checkpointed_frames: i64,
}

/// Runs `PRAGMA wal_checkpoint(<mode>)` on an open connection.
pub fn checkpoint_wal(conn: &Connection, mode: CheckpointMode) -> Result<CheckpointReport> {
    let (busy, log_frames, checkpointed_frames) = conn
        .query_row(mode.pragma(), [], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, i64>(1)?,
                row.get::<_, i64>(2)?,
            ))
        })
        .with_context(|| mode.pragma().to_owned())?;
    Ok(CheckpointReport { busy: busy != 0, log_frames, checkpointed_frames })
}

/// [`checkpoint_wal`] for a database file opened read-write.
pub fn checkpoint_path(path: &Path, mode: CheckpointMode) -> Result<CheckpointReport> {
    let conn = open_read_write(path)?;
    checkpoint_wal(&conn, mode)
}

/// Runs `PRAGMA optimize`, SQLite's recommended close-time maintenance.
pub fn optimize(conn: &Connection) -> Result<()> {
    conn.execute_batch("PRAGMA optimize").context("PRAGMA optimize")?;
    Ok(())
}

/// The combined result of [`maintain_database`].
#[derive(Clone, Debug)]
pub struct MaintenanceReport {
    pub checkpoint: CheckpointReport,
    pub integrity: IntegrityReport,
}

/// Checkpoints the WAL, runs `PRAGMA optimize` and verifies the database.
///
/// The connection is opened read-write with a busy timeout, so this is safe
/// while the app is running as long as it does not hold a write transaction
/// longer than [`BUSY_TIMEOUT`].
pub fn maintain_database(path: &Path, mode: CheckpointMode) -> Result<MaintenanceReport> {
    let conn = open_read_write(path)?;
    optimize(&conn)?;
    let checkpoint = checkpoint_wal(&conn, mode)?;
    let integrity = integrity_check(&conn)?;
    Ok(MaintenanceReport { checkpoint, integrity })
}

/// A finished, verified online backup.
#[derive(Clone, Debug)]
pub struct BackupReport {
    /// Where the verified copy was published.
    pub destination: PathBuf,
    /// Size of the published copy.
    pub bytes: u64,
    /// `PRAGMA integrity_check` of the published copy.
    pub integrity: IntegrityReport,
}

/// Backs up a live library database with `VACUUM INTO`.
///
/// The snapshot includes committed WAL frames, so no checkpoint is needed
/// first. The copy is written to a temporary sibling, flushed, verified with
/// [`integrity_check_path`], and only then renamed into place. An existing
/// destination is refused rather than overwritten; a failed backup leaves no
/// partial file behind.
pub fn backup_database(source: &Path, destination: &Path) -> Result<BackupReport> {
    if !source.is_file() {
        bail!("{} is not a SQLite database file", source.display());
    }
    if same_path(source, destination) {
        bail!("refusing to back up {} onto itself", source.display());
    }
    let conn = open_read_write(source)?;
    backup_connection(&conn, destination)
}

/// [`backup_database`] for an already-open library connection.
pub fn backup_connection(conn: &Connection, destination: &Path) -> Result<BackupReport> {
    if destination.exists() {
        bail!("refusing to overwrite the existing backup {}", destination.display());
    }
    if destination.is_dir() {
        bail!("backup destination {} is a directory", destination.display());
    }
    let parent = parent_dir(destination);
    fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;

    let temporary = fresh_backup_sibling(destination)?;
    match backup_into(conn, &temporary, destination) {
        Ok(report) => Ok(report),
        Err(error) => {
            let _ = fs::remove_file(&temporary);
            Err(error)
        }
    }
}

fn backup_into(conn: &Connection, temporary: &Path, destination: &Path) -> Result<BackupReport> {
    let absolute = std::path::absolute(temporary)
        .with_context(|| format!("resolving {}", temporary.display()))?;
    let target = absolute
        .to_str()
        .ok_or_else(|| anyhow!("backup path {} is not valid UTF-8", absolute.display()))?;

    conn.execute("VACUUM INTO ?1", rusqlite::params![target])
        .with_context(|| format!("VACUUM INTO {}", absolute.display()))?;

    // VACUUM INTO finishes its own file; flush it before publishing so a crash
    // cannot leave a renamed-but-empty backup.
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&absolute)
        .with_context(|| format!("opening {} for flush", absolute.display()))?;
    file.sync_all()
        .with_context(|| format!("flushing {}", absolute.display()))?;
    drop(file);

    let integrity = integrity_check_path(&absolute)?;
    if !integrity.ok {
        bail!("backup failed PRAGMA integrity_check: {}", integrity.verdict());
    }

    let bytes = fs::metadata(&absolute)
        .with_context(|| format!("reading {}", absolute.display()))?
        .len();

    // Re-check after the (potentially slow) vacuum: never clobber a file that
    // appeared while we were working.
    if destination.exists() {
        bail!("refusing to overwrite the existing backup {}", destination.display());
    }
    fs::rename(&absolute, destination)
        .with_context(|| format!("publishing the backup at {}", destination.display()))?;
    sync_parent(parent_dir(destination));
    Ok(BackupReport { destination: destination.to_path_buf(), bytes, integrity })
}

fn open_read_write(path: &Path) -> Result<Connection> {
    if !path.is_file() {
        bail!("{} is not a SQLite database file", path.display());
    }
    let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_WRITE)
        .with_context(|| format!("opening {}", path.display()))?;
    conn.busy_timeout(BUSY_TIMEOUT)?;
    Ok(conn)
}

fn classify(
    baseline: Option<&SidecarFingerprint>,
    current: Option<&SidecarFingerprint>,
) -> ExternalChange {
    match (baseline, current) {
        (None, None) => ExternalChange::None,
        (None, Some(_)) => ExternalChange::Created,
        (Some(_), None) => ExternalChange::Deleted,
        (Some(baseline), Some(current)) if baseline.same_content(current) => ExternalChange::None,
        (Some(_), Some(_)) => ExternalChange::Modified,
    }
}

fn read_optional(path: &Path) -> Result<Option<Vec<u8>>> {
    match fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error).with_context(|| format!("reading {}", path.display())),
    }
}

/// Saves the external packet verbatim beside the sidecar.
fn preserve_external(path: &Path, bytes: &[u8]) -> Result<PathBuf> {
    let copy = conflict_copy_path(path);
    write_atomic(&copy, bytes)
        .with_context(|| format!("preserving the external packet at {}", copy.display()))?;
    Ok(copy)
}

fn conflict_copy_path(path: &Path) -> PathBuf {
    let dir = parent_dir(path);
    let stem = path.file_stem().unwrap_or_else(|| OsStr::new("sidecar"));
    let extension = path
        .extension()
        .and_then(OsStr::to_str)
        .filter(|extension| !extension.is_empty())
        .unwrap_or("xmp");
    let mut index = 1u32;
    loop {
        let suffix = if index == 1 {
            format!(".external.{extension}")
        } else {
            format!(".external-{index}.{extension}")
        };
        let mut name = stem.to_os_string();
        name.push(suffix);
        let candidate = dir.join(name);
        if !candidate.exists() {
            return candidate;
        }
        index += 1;
    }
}

fn fresh_backup_sibling(destination: &Path) -> Result<PathBuf> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = parent_dir(destination);
    let name = destination
        .file_name()
        .ok_or_else(|| anyhow!("backup destination {} has no file name", destination.display()))?;
    for _ in 0..1024 {
        let mut candidate = name.to_os_string();
        candidate.push(format!(
            ".aurora-backup-{}-{}.tmp",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let candidate = dir.join(candidate);
        if !candidate.exists() {
            return Ok(candidate);
        }
    }
    bail!("could not find a free temporary name beside {}", destination.display())
}

fn same_path(left: &Path, right: &Path) -> bool {
    match (fs::canonicalize(left), fs::canonicalize(right)) {
        (Ok(left), Ok(right)) => left == right,
        _ => match (std::path::absolute(left), std::path::absolute(right)) {
            (Ok(left), Ok(right)) => left == right,
            _ => left == right,
        },
    }
}

fn parent_dir(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

fn in_c1_bundle(path: &Path) -> bool {
    path.components().any(|component| match component {
        Component::Normal(name) => {
            let name = name.to_string_lossy().to_ascii_lowercase();
            name.ends_with(".cocatalogdb")
                || name.ends_with(".cosessiondb")
                || name.ends_with(".cocatalog")
        }
        _ => false,
    })
}

#[cfg(unix)]
fn sync_parent(dir: &Path) {
    if let Ok(handle) = fs::File::open(dir) {
        let _ = handle.sync_all();
    }
}

#[cfg(not(unix))]
fn sync_parent(_dir: &Path) {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    /// A fresh temporary folder, removed when the guard is dropped.
    struct TempFolder(PathBuf);

    impl TempFolder {
        fn new() -> Self {
            let id = COUNTER.fetch_add(1, Ordering::SeqCst);
            let path = std::env::temp_dir().join(format!(
                "aurora-xmp-sidecar-test-{}-{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }

        fn image(&self, name: &str) -> PathBuf {
            let path = self.0.join(name);
            fs::write(&path, b"pixels").unwrap();
            path
        }
    }

    impl Drop for TempFolder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn sample() -> XmpMeta {
        XmpMeta {
            rating: 4,
            label: "Red".into(),
            keywords: vec!["wedding".into(), "hero & co".into()],
            ..Default::default()
        }
    }

    fn other() -> XmpMeta {
        XmpMeta {
            rating: 2,
            label: "Blue".into(),
            keywords: vec!["street".into()],
            ..Default::default()
        }
    }

    /// A packet written by another application, with owned and foreign fields.
    const FOREIGN: &str = r#"<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
    xmp:Rating="5"
    crs:Exposure2012="+0.75">
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"#;

    fn temporary_files(dir: &Path) -> Vec<String> {
        fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name.ends_with(".tmp"))
            .collect()
    }

    fn sqlite_sibling(path: &Path, suffix: &str) -> PathBuf {
        let mut name = path.as_os_str().to_os_string();
        name.push(suffix);
        PathBuf::from(name)
    }

    fn create_database(path: &Path, rows: usize) {
        let conn = Connection::open(path).unwrap();
        conn.execute_batch("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT NOT NULL);")
            .unwrap();
        for index in 0..rows {
            conn.execute("INSERT INTO items (name) VALUES (?1)", [format!("row-{index}")])
                .unwrap();
        }
    }

    // ---------------------------------------------------------------- sidecars

    #[test]
    fn missing_sidecar_reads_as_none() {
        let temp = TempFolder::new();
        let image = temp.image("IMG_0001.CR3");
        assert!(read_sidecar(&image).unwrap().is_none());
        assert!(fingerprint(&image).unwrap().is_none());
        assert_eq!(detect_change(&image, None).unwrap(), ExternalChange::None);
    }

    #[test]
    fn writes_a_new_sidecar_and_leaves_no_temporary_files() {
        let temp = TempFolder::new();
        let image = temp.image("IMG_0002.CR3");

        let outcome = write_sidecar(&image, &sample(), None, ConflictResolution::KeepLocal).unwrap();
        assert_eq!(outcome.action, WriteAction::Written);
        assert_eq!(outcome.path, sidecar_path(&image));
        assert!(outcome.preserved_external.is_none());

        let snapshot = read_sidecar(&image).unwrap().expect("sidecar");
        assert_eq!(snapshot.meta, sample());
        assert_eq!(snapshot.fingerprint.len, outcome.fingerprint.unwrap().len);
        assert!(temporary_files(temp.path()).is_empty());
    }

    #[test]
    fn merges_into_the_external_packet_and_keeps_foreign_properties() {
        let temp = TempFolder::new();
        let image = temp.image("shot.CR3");
        let path = sidecar_path(&image);
        fs::write(&path, FOREIGN).unwrap();

        // No baseline plus an existing file is a conflict; KeepLocal is the
        // explicit instruction to merge the local metadata over it.
        let outcome = write_sidecar(&image, &sample(), None, ConflictResolution::KeepLocal).unwrap();
        assert_eq!(outcome.action, WriteAction::Written);

        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("crs:Exposure2012=\"+0.75\""), "{text}");
        assert!(text.contains("xmp:Rating=\"4\""), "{text}");
        assert!(text.contains("xmp:Label=\"Red\""), "{text}");
        assert_eq!(XmpMeta::parse(&text).unwrap(), sample());
    }

    #[test]
    fn rewriting_the_same_state_is_unchanged() {
        let temp = TempFolder::new();
        let image = temp.image("a.jpg");
        let first = write_sidecar(&image, &sample(), None, ConflictResolution::KeepLocal).unwrap();
        let second =
            write_sidecar(&image, &sample(), first.fingerprint.as_ref(), ConflictResolution::KeepLocal)
                .unwrap();
        let baseline = second.fingerprint.unwrap();
        let third = write_sidecar(&image, &sample(), Some(&baseline), ConflictResolution::KeepLocal)
            .unwrap();
        assert_eq!(third.action, WriteAction::Unchanged);
        assert_eq!(third.fingerprint.unwrap().sha256, baseline.sha256);
    }

    #[test]
    fn identical_bytes_with_a_new_mtime_are_not_a_conflict() {
        let temp = TempFolder::new();
        let image = temp.image("b.jpg");
        let outcome = write_sidecar(&image, &sample(), None, ConflictResolution::KeepLocal).unwrap();
        let baseline = outcome.fingerprint.unwrap();
        assert_eq!(detect_change(&image, Some(&baseline)).unwrap(), ExternalChange::None);

        // Rewrite identical bytes; the content hash decides, not the mtime.
        let path = sidecar_path(&image);
        let bytes = fs::read(&path).unwrap();
        fs::write(&path, &bytes).unwrap();
        assert_eq!(detect_change(&image, Some(&baseline)).unwrap(), ExternalChange::None);
    }

    #[test]
    fn different_bytes_are_a_modification() {
        let temp = TempFolder::new();
        let image = temp.image("c.jpg");
        let outcome = write_sidecar(&image, &sample(), None, ConflictResolution::KeepLocal).unwrap();
        let baseline = outcome.fingerprint.unwrap();

        fs::write(sidecar_path(&image), FOREIGN).unwrap();
        assert_eq!(
            detect_change(&image, Some(&baseline)).unwrap(),
            ExternalChange::Modified
        );
    }

    #[test]
    fn keep_external_leaves_the_external_packet_untouched() {
        let temp = TempFolder::new();
        let image = temp.image("keep.jpg");
        let first = write_sidecar(&image, &sample(), None, ConflictResolution::KeepLocal).unwrap();
        let baseline = first.fingerprint.unwrap();
        let path = sidecar_path(&image);
        fs::write(&path, FOREIGN).unwrap();
        let before = fs::read(&path).unwrap();

        let outcome =
            write_sidecar(&image, &other(), Some(&baseline), ConflictResolution::KeepExternal).unwrap();
        assert_eq!(outcome.action, WriteAction::KeptExternal);
        assert_eq!(fs::read(&path).unwrap(), before);
        assert_eq!(
            outcome.fingerprint.unwrap().sha256,
            SidecarFingerprint::of_bytes(&path, &before).sha256
        );
    }

    #[test]
    fn keep_local_overwrites_owned_fields_but_keeps_foreign_ones() {
        let temp = TempFolder::new();
        let image = temp.image("local.jpg");
        let first = write_sidecar(&image, &sample(), None, ConflictResolution::KeepLocal).unwrap();
        let baseline = first.fingerprint.unwrap();
        let path = sidecar_path(&image);
        fs::write(&path, FOREIGN).unwrap();

        let outcome =
            write_sidecar(&image, &other(), Some(&baseline), ConflictResolution::KeepLocal).unwrap();
        assert_eq!(outcome.action, WriteAction::Written);

        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("xmp:Rating=\"2\""), "{text}");
        assert!(text.contains("crs:Exposure2012=\"+0.75\""), "{text}");
        assert_eq!(XmpMeta::parse(&text).unwrap(), other());
    }

    #[test]
    fn save_both_preserves_the_external_packet_under_a_unique_name() {
        let temp = TempFolder::new();
        let image = temp.image("both.jpg");
        let first = write_sidecar(&image, &sample(), None, ConflictResolution::KeepLocal).unwrap();
        let baseline = first.fingerprint.unwrap();
        let path = sidecar_path(&image);
        fs::write(&path, FOREIGN).unwrap();

        let outcome =
            write_sidecar(&image, &other(), Some(&baseline), ConflictResolution::SaveBoth).unwrap();
        assert_eq!(outcome.action, WriteAction::Written);
        let copy = outcome.preserved_external.clone().expect("conflict copy");
        assert_eq!(copy, temp.path().join("both.external.xmp"));
        assert_eq!(fs::read(&copy).unwrap(), FOREIGN.as_bytes());

        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("xmp:Rating=\"2\""), "{text}");

        // A second conflict gets its own name; the first copy is untouched.
        let baseline = outcome.fingerprint.unwrap();
        fs::write(&path, FOREIGN).unwrap();
        let again =
            write_sidecar(&image, &other(), Some(&baseline), ConflictResolution::SaveBoth).unwrap();
        let copy2 = again.preserved_external.expect("second conflict copy");
        assert_eq!(copy2, temp.path().join("both.external-2.xmp"));
        assert_eq!(fs::read(&copy).unwrap(), FOREIGN.as_bytes());
        assert_eq!(fs::read(&copy2).unwrap(), FOREIGN.as_bytes());
    }

    #[test]
    fn a_deleted_sidecar_is_an_external_change() {
        let temp = TempFolder::new();
        let image = temp.image("gone.jpg");
        let first = write_sidecar(&image, &sample(), None, ConflictResolution::KeepLocal).unwrap();
        let baseline = first.fingerprint.unwrap();
        let path = sidecar_path(&image);
        fs::remove_file(&path).unwrap();

        assert_eq!(
            detect_change(&image, Some(&baseline)).unwrap(),
            ExternalChange::Deleted
        );

        let kept =
            write_sidecar(&image, &sample(), Some(&baseline), ConflictResolution::KeepExternal).unwrap();
        assert_eq!(kept.action, WriteAction::KeptExternal);
        assert!(kept.fingerprint.is_none());
        assert!(!path.exists());

        let written =
            write_sidecar(&image, &sample(), Some(&baseline), ConflictResolution::KeepLocal).unwrap();
        assert_eq!(written.action, WriteAction::Written);
        assert!(path.is_file());
    }

    #[test]
    fn a_created_sidecar_without_a_baseline_is_a_conflict() {
        let temp = TempFolder::new();
        let image = temp.image("appeared.jpg");
        let path = sidecar_path(&image);
        fs::write(&path, FOREIGN).unwrap();

        assert_eq!(detect_change(&image, None).unwrap(), ExternalChange::Created);

        let kept = write_sidecar(&image, &sample(), None, ConflictResolution::KeepExternal).unwrap();
        assert_eq!(kept.action, WriteAction::KeptExternal);
        assert_eq!(fs::read(&path).unwrap(), FOREIGN.as_bytes());

        let both = write_sidecar(&image, &sample(), None, ConflictResolution::SaveBoth).unwrap();
        assert!(both.preserved_external.is_some());
    }

    #[test]
    fn a_damaged_packet_is_never_overwritten() {
        let temp = TempFolder::new();
        let image = temp.image("broken.jpg");
        let path = sidecar_path(&image);
        fs::write(&path, "<x:xmpmeta>broken").unwrap();
        let baseline = fingerprint_at(&path).unwrap().unwrap();

        let error =
            write_sidecar(&image, &sample(), Some(&baseline), ConflictResolution::KeepLocal).unwrap_err();
        assert!(format!("{error:#}").contains("invalid XMP"), "{error:#}");
        assert_eq!(fs::read(&path).unwrap(), b"<x:xmpmeta>broken");
    }

    #[test]
    fn refuses_to_write_inside_a_capture_one_bundle() {
        let temp = TempFolder::new();
        let bundle = temp.path().join("Session.cocatalogdb");
        fs::create_dir_all(&bundle).unwrap();
        let image = bundle.join("shot.jpg");
        fs::write(&image, b"pixels").unwrap();

        let error =
            write_sidecar(&image, &sample(), None, ConflictResolution::KeepLocal).unwrap_err();
        assert!(error.to_string().contains("Capture One"), "{error}");
        assert!(!sidecar_path(&image).exists());
    }

    #[test]
    fn atomic_write_replaces_bytes_without_temporaries() {
        let temp = TempFolder::new();
        let path = temp.path().join("plain.xmp");
        write_atomic(&path, b"first").unwrap();
        write_atomic(&path, b"second").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"second");
        assert!(temporary_files(temp.path()).is_empty());
    }

    #[test]
    fn fingerprint_hex_is_the_sha256_of_the_bytes() {
        let fingerprint = SidecarFingerprint::of_bytes(Path::new("absent.xmp"), b"abc");
        assert_eq!(fingerprint.len, 3);
        assert_eq!(
            fingerprint.sha256_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    // -------------------------------------------------------------- database

    #[test]
    fn integrity_check_accepts_a_healthy_database() {
        let temp = TempFolder::new();
        let path = temp.path().join("library.db");
        create_database(&path, 25);

        let report = integrity_check_path(&path).unwrap();
        assert!(report.ok, "{:?}", report.messages);
        assert_eq!(report.verdict(), "ok");
    }

    #[test]
    fn backup_copies_rows_and_verifies_the_copy() {
        let temp = TempFolder::new();
        let source = temp.path().join("library.db");
        create_database(&source, 40);
        let destination = temp.path().join("backup.db");

        let report = backup_database(&source, &destination).unwrap();
        assert!(report.integrity.ok, "{:?}", report.integrity.messages);
        assert!(report.bytes > 0);
        assert_eq!(report.destination, destination);
        assert!(destination.is_file());
        assert!(temporary_files(temp.path()).is_empty());

        let conn = Connection::open(&destination).unwrap();
        let count: i64 = conn.query_row("SELECT COUNT(*) FROM items", [], |row| row.get(0)).unwrap();
        assert_eq!(count, 40);
    }

    #[test]
    fn backup_includes_committed_wal_frames_while_the_writer_is_open() {
        let temp = TempFolder::new();
        let source = temp.path().join("wal-library.db");
        let writer = Connection::open(&source).unwrap();
        writer
            .execute_batch("PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL;")
            .unwrap();
        writer
            .execute_batch("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT NOT NULL);")
            .unwrap();
        writer.execute("INSERT INTO items (name) VALUES (?1)", ["in-wal"]).unwrap();

        let destination = temp.path().join("wal-backup.db");
        let report = backup_database(&source, &destination).unwrap();
        assert!(report.integrity.ok, "{:?}", report.integrity.messages);

        let backup = Connection::open(&destination).unwrap();
        let name: String =
            backup.query_row("SELECT name FROM items WHERE id = 1", [], |row| row.get(0)).unwrap();
        assert_eq!(name, "in-wal");
    }

    #[test]
    fn backup_from_an_open_connection_works() {
        let temp = TempFolder::new();
        let source = temp.path().join("open.db");
        create_database(&source, 10);
        let conn = open_read_write(&source).unwrap();
        let destination = temp.path().join("open-backup.db");

        let report = backup_connection(&conn, &destination).unwrap();
        assert!(report.integrity.ok);
        let backup = Connection::open(&destination).unwrap();
        let count: i64 = backup.query_row("SELECT COUNT(*) FROM items", [], |row| row.get(0)).unwrap();
        assert_eq!(count, 10);
    }

    #[test]
    fn backup_refuses_to_overwrite_an_existing_file() {
        let temp = TempFolder::new();
        let source = temp.path().join("library.db");
        create_database(&source, 5);
        let destination = temp.path().join("keep.db");
        fs::write(&destination, b"keep me").unwrap();

        let error = backup_database(&source, &destination).unwrap_err();
        assert!(error.to_string().contains("refusing"), "{error}");
        assert_eq!(fs::read(&destination).unwrap(), b"keep me");
    }

    #[test]
    fn backup_creates_missing_parent_directories() {
        let temp = TempFolder::new();
        let source = temp.path().join("library.db");
        create_database(&source, 5);
        let destination = temp.path().join("nested").join("backups").join("backup.db");

        let report = backup_database(&source, &destination).unwrap();
        assert!(report.destination.is_file());
        assert!(report.integrity.ok);
    }

    #[test]
    fn backup_of_a_missing_database_is_an_error() {
        let temp = TempFolder::new();
        let destination = temp.path().join("out.db");
        let error = backup_database(&temp.path().join("absent.db"), &destination).unwrap_err();
        assert!(error.to_string().contains("not a SQLite database file"), "{error}");
        assert!(!destination.exists());
    }

    #[test]
    fn backup_refuses_to_write_over_its_source() {
        let temp = TempFolder::new();
        let source = temp.path().join("library.db");
        create_database(&source, 5);
        let before = fs::read(&source).unwrap();

        let error = backup_database(&source, &source).unwrap_err();
        assert!(error.to_string().contains("onto itself"), "{error}");
        assert_eq!(fs::read(&source).unwrap(), before);
    }

    #[test]
    fn integrity_check_reports_damage() {
        let temp = TempFolder::new();
        let path = temp.path().join("damaged.db");
        create_database(&path, 300);

        let mut bytes = fs::read(&path).unwrap();
        assert!(bytes.len() > 4096 + 128, "database is too small to damage a second page");
        // Give the second page an impossible b-tree page type.
        bytes[4096] = 0;
        bytes[4097] = 0;
        fs::write(&path, &bytes).unwrap();

        // A structurally broken page can also make the pragma fail outright;
        // either a non-ok verdict or an error counts as detection.
        if let Ok(report) = integrity_check_path(&path) {
            assert!(!report.ok, "damage went unnoticed: {:?}", report.messages);
        }
    }

    #[test]
    fn checkpoint_truncates_the_write_ahead_log() {
        let temp = TempFolder::new();
        let path = temp.path().join("wal.db");
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch("PRAGMA journal_mode = WAL;").unwrap();
        conn.execute_batch("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT NOT NULL);")
            .unwrap();
        for index in 0..64 {
            conn.execute("INSERT INTO items (name) VALUES (?1)", [format!("row-{index}")])
                .unwrap();
        }

        let wal = sqlite_sibling(&path, "-wal");
        assert!(fs::metadata(&wal).map(|meta| meta.len() > 0).unwrap_or(false), "WAL not created");

        // PASSIVE reports the frames it moved without truncating the log...
        let passive = checkpoint_wal(&conn, CheckpointMode::Passive).unwrap();
        assert!(!passive.busy, "{passive:?}");
        assert!(passive.log_frames >= 1, "{passive:?}");
        assert!(passive.checkpointed_frames >= 1, "{passive:?}");

        // ...whereas TRUNCATE zeroes the log before reporting, so the durable
        // guarantee to check is that the frames landed in the database.
        let report = checkpoint_wal(&conn, CheckpointMode::Truncate).unwrap();
        assert!(!report.busy, "{report:?}");
        let wal_len = fs::metadata(&wal).map(|meta| meta.len()).unwrap_or(0);
        assert_eq!(wal_len, 0, "TRUNCATE should leave an empty WAL");
        let count: i64 =
            conn.query_row("SELECT COUNT(*) FROM items", [], |row| row.get(0)).unwrap();
        assert_eq!(count, 64, "checkpointed frames must not be dropped");
    }

    #[test]
    fn maintenance_checkpoints_and_verifies() {
        let temp = TempFolder::new();
        let path = temp.path().join("maintenance.db");
        create_database(&path, 15);

        let report = maintain_database(&path, CheckpointMode::Truncate).unwrap();
        assert!(!report.checkpoint.busy, "{:?}", report.checkpoint);
        assert!(report.integrity.ok, "{:?}", report.integrity.messages);
    }

    #[test]
    fn integrity_check_of_a_missing_file_is_an_error() {
        let temp = TempFolder::new();
        let error = integrity_check_path(&temp.path().join("absent.db")).unwrap_err();
        assert!(error.to_string().contains("not a SQLite database file"), "{error}");
    }
}
