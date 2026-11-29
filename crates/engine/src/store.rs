//! On-disk persistence for a Portrait catalog folder.
//!
//! Everything the user changes lives in `<folder>/.portrait`:
//!
//! * `catalog.json` - one entry per image (rating, tag, keywords, variant).
//! * `adjust/<hash>.json` - the [`AdjustmentSet`] of one image, keyed by a
//!   stable hash of the image's path relative to the folder.
//!
//! Nothing outside `.portrait` is written except an XMP sidecar, and only through
//! [`Store::save_xmp`] or [`Store::save_metadata`]. Rating, label and keywords
//! live in both places: `save_metadata` keeps them in step, and loading prefers
//! the sidecar when somebody edited it after Portrait's last write. Adjustments
//! never touch XMP. Every write is atomic (write `.tmp`, `sync_all`, then
//! rename) so a crash cannot leave a half-written file.

use std::fmt;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::adjust::AdjustmentSet;
use crate::aurora_store::{AuroraDb, DiskThumbCache, LibraryProfile};
use crate::catalog::ColorTag;

/// Version of the on-disk format this build writes.
pub const SCHEMA_VERSION: u32 = 1;

/// Name of the hidden directory inside the catalog folder.
pub const AURORA_DIR: &str = ".portrait";

/// Everything that can go wrong in the store.
#[derive(Debug)]
pub enum StoreError {
    /// The file on disk was written by a newer version of Portrait. Read-only.
    Newer { found: u32 },
    /// A relative path was absolute, empty, or escaped the catalog folder.
    InvalidPath(String),
    Io(std::io::Error),
    Json(serde_json::Error),
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StoreError::Newer { found } => {
                write!(f, "catalog was written by a newer Portrait (schema {found}); read-only")
            }
            StoreError::InvalidPath(p) => write!(f, "invalid image path: {p}"),
            StoreError::Io(e) => write!(f, "store I/O error: {e}"),
            StoreError::Json(e) => write!(f, "store JSON error: {e}"),
        }
    }
}

impl std::error::Error for StoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            StoreError::Io(e) => Some(e),
            StoreError::Json(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for StoreError {
    fn from(e: std::io::Error) -> Self {
        StoreError::Io(e)
    }
}

impl From<serde_json::Error> for StoreError {
    fn from(e: serde_json::Error) -> Self {
        StoreError::Json(e)
    }
}

/// One image's metadata as stored on disk.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    /// Path of the image relative to the catalog folder, using `/` separators.
    pub rel_path: String,
    /// 0 ..= 5 stars; -1 means rejected.
    pub rating: i8,
    /// Index into `catalog::ColorTag::ALL` (0 = none, 1 = red, ...).
    pub color_tag: i8,
    pub keywords: Vec<String>,
    /// Variant number within the file; 1 is the original.
    pub variant: u32,
    /// Unix seconds of the last change.
    pub updated_at: i64,
    /// Soft-deleted; the file is still on disk.
    pub trashed: bool,
}

/// Which copy of the metadata [`Store::load_metadata`] returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetadataSource {
    /// `.portrait/catalog.json`, Portrait's own record.
    Index,
    /// The `.xmp` sidecar beside the image.
    Xmp,
}

/// Rating, label and keywords of one image, with where they came from.
#[derive(Clone, Debug, PartialEq)]
pub struct Metadata {
    pub rating: i8,
    pub label: String,
    pub keywords: Vec<String>,
    pub source: MetadataSource,
}

/// The whole index of one catalog folder.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Catalog {
    pub schema_version: u32,
    pub images: Vec<Entry>,
}

impl Default for Catalog {
    fn default() -> Self {
        Catalog { schema_version: SCHEMA_VERSION, images: Vec::new() }
    }
}

impl Catalog {
    pub fn entry(&self, rel_path: &str) -> Option<&Entry> {
        self.images.iter().find(|e| e.rel_path == rel_path)
    }

    pub fn upsert(&mut self, entry: Entry) {
        match self.images.iter_mut().find(|e| e.rel_path == entry.rel_path) {
            Some(slot) => *slot = entry,
            None => self.images.push(entry),
        }
    }

    pub fn remove(&mut self, rel_path: &str) -> bool {
        let before = self.images.len();
        self.images.retain(|e| e.rel_path != rel_path);
        self.images.len() != before
    }
}

/// A folder of images plus everything Portrait remembers about them.
///
/// The handle is just the catalog root, so cloning is cheap and both handles
/// address the same files. The queued save path hands a clone to its single
/// writer thread instead of sharing a catalog lock across file I/O.
#[derive(Clone, Debug)]
pub struct Store {
    root: PathBuf,
    db: AuroraDb,
    thumb_cache: DiskThumbCache,
}

/// Shape of `catalog.json` on disk.
#[derive(Serialize)]
struct IndexFile<'a> {
    schema_version: u32,
    images: &'a [Entry],
}

/// Shape of one `adjust/<hash>.json` file on disk.
#[derive(Serialize)]
struct AdjustFile<'a> {
    schema_version: u32,
    adjustments: &'a AdjustmentSet,
}

impl Store {
    /// Opens (and creates) the store of one catalog folder.
    pub fn open(folder: &Path) -> Result<Self> {
        let root = folder.join(AURORA_DIR);
        fs::create_dir_all(root.join("adjust"))
            .with_context(|| format!("creating store directory {}", root.join("adjust").display()))?;
        let db = AuroraDb::open(folder)?;
        let meta_dir = db.meta_dir().to_path_buf();
        let thumb_cache = DiskThumbCache::new(&meta_dir);
        let store = Store { root, db, thumb_cache };
        store.migrate_legacy_json_if_needed();
        Ok(store)
    }

    pub fn db(&self) -> &AuroraDb {
        &self.db
    }

    pub fn thumb_cache(&self) -> &DiskThumbCache {
        &self.thumb_cache
    }

    pub fn library_profile(&self) -> Result<LibraryProfile> {
        self.db.profile()
    }

    fn migrate_legacy_json_if_needed(&self) {
        if self.db.image_count().unwrap_or(0) == 0 && self.index_path().is_file() {
            if let Ok(legacy) = self.load_legacy_index() {
                if !legacy.images.is_empty() {
                    let _ = self.db.save_catalog(&legacy);
                }
            }
        }
    }

    /// The `.portrait` directory of this store.
    pub fn root(&self) -> &Path {
        &self.root
    }

    fn index_path(&self) -> PathBuf {
        self.root.join("catalog.json")
    }

    fn excluded_path(&self) -> PathBuf {
        self.root.join("excluded.json")
    }

    fn soft_proof_path(&self) -> PathBuf {
        self.root.join("soft_proof.json")
    }

    fn adjust_path(&self, rel_path: &str) -> Result<PathBuf> {
        validate_rel_path(rel_path)?;
        Ok(self.root.join("adjust").join(format!("{}.json", fnv1a_hex(rel_path))))
    }

    /// Reads the index. Prefers SQLite WAL (`aurora.db`) after checking the
    /// legacy `catalog.json` schema version guard.
    pub fn load_index(&self) -> Result<Catalog> {
        self.guard_newer_index()?;
        if let Ok(cat) = self.db.load_catalog() {
            if !cat.images.is_empty() {
                return Ok(cat);
            }
        }
        self.load_legacy_index()
    }

    fn load_legacy_index(&self) -> Result<Catalog> {
        let path = self.index_path();
        let text = match fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Catalog::default()),
            Err(e) => return Err(StoreError::Io(e).into()),
        };
        let value: Value = match serde_json::from_str(&text) {
            Ok(v) => v,
            Err(_) => return Ok(Catalog::default()),
        };
        let version = value.get("schema_version").and_then(Value::as_u64).unwrap_or(1) as u32;
        if version > SCHEMA_VERSION {
            return Err(StoreError::Newer { found: version }.into());
        }
        let mut images = Vec::new();
        if let Some(items) = value.get("images").and_then(Value::as_array) {
            for item in items {
                if let Some(entry) = parse_entry(item) {
                    images.push(entry);
                }
            }
        }
        Ok(Catalog { schema_version: SCHEMA_VERSION, images })
    }

    /// Writes the index to SQLite WAL and legacy `catalog.json` atomically.
    pub fn save_index(&self, catalog: &Catalog) -> Result<()> {
        self.guard_newer_index()?;
        self.db.save_catalog(catalog)?;
        let file = IndexFile { schema_version: SCHEMA_VERSION, images: &catalog.images };
        let bytes = serde_json::to_vec_pretty(&file)?;
        write_atomic(&self.index_path(), &bytes)
    }

    /// Fast incremental SQLite-only commit used by background save queues to
    /// avoid full-catalog JSON serialization on every edit.
    pub fn save_index_db_only(&self, catalog: &Catalog) -> Result<()> {
        self.guard_newer_index()?;
        self.db.save_catalog(catalog)
    }

    /// Incremental single-image upsert in SQLite WAL.
    pub fn upsert_entry_db(&self, entry: &Entry) -> Result<()> {
        self.db.upsert_entry(entry)
    }

    /// Reads the adjustments of one image. A missing or damaged file yields
    /// the default set rather than an error.
    pub fn load_adjustments(&self, rel_path: &str) -> Result<AdjustmentSet> {
        let path = self.adjust_path(rel_path)?;
        let text = match fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(AdjustmentSet::default()),
            Err(e) => return Err(StoreError::Io(e).into()),
        };
        let value: Value = match serde_json::from_str(&text) {
            Ok(v) => v,
            Err(_) => return Ok(AdjustmentSet::default()),
        };
        if let Some(version) = value.get("schema_version").and_then(Value::as_u64) {
            if version as u32 > SCHEMA_VERSION {
                return Err(StoreError::Newer { found: version as u32 }.into());
            }
        }
        let adjustments = value.get("adjustments").unwrap_or(&value);
        let mut adjustments = adjustments.clone();
        // A wrapper-level `schema_version` on a legacy flat file is document
        // metadata, not a vendor extension. Unknown top-level keys are otherwise
        // preserved verbatim (see `AdjustmentSet::extensions`), so strip only
        // this known key to avoid re-emitting it inside `adjustments`.
        if let Some(object) = adjustments.as_object_mut() {
            object.remove("schema_version");
        }
        Ok(serde_json::from_value::<AdjustmentSet>(adjustments).unwrap_or_default())
    }

    /// Writes the adjustments of one image atomically.
    pub fn save_adjustments(&self, rel_path: &str, adjustments: &AdjustmentSet) -> Result<()> {
        let path = self.adjust_path(rel_path)?;
        let file = AdjustFile { schema_version: SCHEMA_VERSION, adjustments };
        let bytes = serde_json::to_vec_pretty(&file)?;
        write_atomic(&path, &bytes)
    }

    /// Removes an adjustment record, for a Forget or a move that changed the
    /// relative key. A missing record is not an error.
    pub fn remove_adjustments(&self, rel_path: &str) -> Result<()> {
        let path = self.adjust_path(rel_path)?;
        match fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(StoreError::Io(e).into()),
        }
    }

    /// Absolute source paths that `Forget` removed from the catalog. `rescan`
    /// skips them so a forgotten file does not come back on reopen.
    pub fn load_excluded(&self) -> Vec<PathBuf> {
        let Ok(text) = fs::read_to_string(self.excluded_path()) else {
            return Vec::new();
        };
        serde_json::from_str(&text).unwrap_or_default()
    }

    /// Persists the exclusion list. Duplicates are removed and the list is
    /// sorted so repeated Forget calls produce stable bytes.
    pub fn save_excluded(&self, paths: &[PathBuf]) -> Result<()> {
        let mut paths = paths.to_vec();
        paths.sort();
        paths.dedup();
        let bytes = serde_json::to_vec_pretty(&paths)?;
        write_atomic(&self.excluded_path(), &bytes)
    }

    /// Soft-proof profile and rendering intent for this library. A missing or
    /// damaged file falls back to no proofing rather than failing the open.
    pub fn load_soft_proof(&self) -> Result<crate::SoftProofSettings> {
        let text = match fs::read_to_string(self.soft_proof_path()) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(crate::SoftProofSettings::default());
            }
            Err(error) => return Err(StoreError::Io(error).into()),
        };
        Ok(serde_json::from_str(&text).unwrap_or_default())
    }

    /// Persists soft-proof settings atomically.
    pub fn save_soft_proof(&self, settings: &crate::SoftProofSettings) -> Result<()> {
        let bytes = serde_json::to_vec_pretty(settings)?;
        write_atomic(&self.soft_proof_path(), &bytes)
    }

    /// `<stem>.xmp` next to the image, never inside `.portrait`.
    pub fn xmp_path(&self, rel_path: &str) -> Result<PathBuf> {
        validate_rel_path(rel_path)?;
        let folder = self.root.parent().ok_or_else(|| StoreError::InvalidPath(rel_path.to_string()))?;
        Ok(crate::XmpMeta::sidecar_path(&folder.join(rel_path)))
    }

    /// Reads the XMP sidecar of one image; `Ok(None)` when there is none.
    pub fn load_xmp(&self, rel_path: &str) -> Result<Option<crate::XmpMeta>> {
        let sidecar = self.xmp_path(rel_path)?;
        if let Some(meta) = crate::XmpMeta::load(&sidecar)? {
            return Ok(Some(meta));
        }
        let image = {
            validate_rel_path(rel_path)?;
            let folder = self
                .root
                .parent()
                .ok_or_else(|| StoreError::InvalidPath(rel_path.to_string()))?;
            folder.join(rel_path)
        };
        if matches!(
            image
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.to_ascii_lowercase())
                .as_deref(),
            Some("heic" | "heif")
        ) {
            if let Some(packet) = crate::heif::read_xmp(&image) {
                return crate::XmpMeta::parse(&packet)
                    .map(Some)
                    .with_context(|| format!("parsing embedded XMP in {}", image.display()));
            }
        }
        Ok(None)
    }

    /// Writes rating, label and keywords to the image's XMP sidecar. Callers
    /// opt in; nothing is ever written to XMP implicitly.
    pub fn save_xmp(&self, rel_path: &str, meta: &crate::XmpMeta) -> Result<()> {
        let image = {
            validate_rel_path(rel_path)?;
            let folder = self.root.parent().ok_or_else(|| StoreError::InvalidPath(rel_path.to_string()))?;
            folder.join(rel_path)
        };
        if !image.is_file() {
            return Err(StoreError::InvalidPath(rel_path.to_string()).into());
        }
        meta.save(&image)?;
        Ok(())
    }

    /// Writes rating, label and keywords to the index and the sidecar in one
    /// go. The sidecar goes first and the index last; if either step fails the
    /// sidecar is put back, so a failure never leaves the two disagreeing.
    pub fn save_metadata(
        &self,
        rel_path: &str,
        rating: i8,
        label: &str,
        keywords: &[String],
    ) -> Result<()> {
        let rating = rating.clamp(-1, 5);
        let label = label.trim();
        let sidecar = self.xmp_path(rel_path)?;
        let previous = match fs::read(&sidecar) {
            Ok(bytes) => Some(bytes),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(StoreError::Io(e).into()),
        };

        let meta =
            crate::XmpMeta { rating, label: label.to_string(), keywords: keywords.to_vec(), ..Default::default() };
        // Refuses missing images and Capture One bundles before anything is written.
        self.save_xmp(rel_path, &meta)?;

        let index = (|| -> Result<()> {
            let mut catalog = self.load_index()?;
            let mut entry = catalog.entry(rel_path).cloned().unwrap_or_else(|| Entry {
                rel_path: rel_path.to_string(),
                variant: 1,
                ..Entry::default()
            });
            entry.rating = rating;
            entry.color_tag = tag_from_label(label);
            entry.keywords = keywords.to_vec();
            entry.updated_at = now_secs();
            catalog.upsert(entry);
            self.save_index(&catalog)
        })();

        if let Err(err) = index {
            match previous {
                Some(bytes) => {
                    let _ = write_atomic(&sidecar, &bytes);
                }
                None => {
                    let _ = fs::remove_file(&sidecar);
                }
            }
            return Err(err);
        }
        Ok(())
    }

    /// Reads rating, label and keywords. A missing or damaged sidecar leaves
    /// the index untouched and usable.
    ///
    /// Conflict rule: when the two disagree and the sidecar was modified after
    /// Portrait last wrote the index (`Entry::updated_at`), the sidecar wins —
    /// that is the only way an edit made in Capture One or Lightroom reaches
    /// Portrait. Otherwise the index wins, because Portrait's own write is the newer
    /// intent.
    pub fn load_metadata(&self, rel_path: &str) -> Result<Metadata> {
        validate_rel_path(rel_path)?;
        let entry = self.load_index()?.entry(rel_path).cloned().unwrap_or_else(|| Entry {
            rel_path: rel_path.to_string(),
            variant: 1,
            ..Entry::default()
        });
        let index = Metadata {
            rating: entry.rating,
            label: tag_label(entry.color_tag),
            keywords: entry.keywords.clone(),
            source: MetadataSource::Index,
        };
        let xmp = match self.load_xmp(rel_path) {
            Ok(Some(meta)) => meta,
            _ => return Ok(index),
        };
        if xmp.rating == index.rating && xmp.label == index.label && xmp.keywords == index.keywords
        {
            return Ok(index);
        }
        if self.sidecar_newer_than(rel_path, entry.updated_at) {
            return Ok(Metadata {
                rating: xmp.rating,
                label: xmp.label,
                keywords: xmp.keywords,
                source: MetadataSource::Xmp,
            });
        }
        Ok(index)
    }

    fn sidecar_newer_than(&self, rel_path: &str, updated_at: i64) -> bool {
        let Ok(path) = self.xmp_path(rel_path) else { return false };
        let Ok(modified) = fs::metadata(path).and_then(|m| m.modified()) else { return false };
        modified
            .duration_since(UNIX_EPOCH)
            .map(|age| age > Duration::from_secs(updated_at.max(0) as u64))
            .unwrap_or(false)
    }

    /// Drops everything Portrait knows about one image: its index entry and its
    /// adjustment file.
    pub fn forget(&self, rel_path: &str) -> Result<()> {
        let path = self.adjust_path(rel_path)?;
        let _ = self.db.remove_entry(rel_path);
        self.thumb_cache.invalidate(rel_path);
        let mut catalog = self.load_index()?;
        let removed = catalog.remove(rel_path);
        if removed {
            self.save_index(&catalog)?;
        }
        match fs::remove_file(&path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(StoreError::Io(e).into()),
        }
        Ok(())
    }

    fn collections_path(&self) -> PathBuf {
        self.root.join("collections.json")
    }

    /// Stores the user's albums, projects and groups as one JSON array.
    pub fn save_user_collections(&self, collections: &[crate::UserCollection]) -> Result<()> {
        let bytes = serde_json::to_vec_pretty(collections)?;
        write_atomic(&self.collections_path(), &bytes)
    }

    /// Reads them back; a missing or damaged file yields an empty list.
    pub fn load_user_collections(&self) -> Vec<crate::UserCollection> {
        let Ok(text) = fs::read_to_string(self.collections_path()) else { return Vec::new() };
        serde_json::from_str(&text).unwrap_or_default()
    }

    /// Errors when the catalog on disk was written by a newer Portrait.
    fn guard_newer_index(&self) -> Result<()> {
        let path = self.index_path();
        let text = match fs::read_to_string(&path) {
            Ok(t) => t,
            Err(_) => return Ok(()),
        };
        let value: Value = match serde_json::from_str(&text) {
            Ok(v) => v,
            Err(_) => return Ok(()),
        };
        if let Some(version) = value.get("schema_version").and_then(Value::as_u64) {
            if version as u32 > SCHEMA_VERSION {
                return Err(StoreError::Newer { found: version as u32 }.into());
            }
        }
        Ok(())
    }
}

/// Reads one index record, filling in defaults and clamping numbers.
/// Returns `None` for a record that cannot be used at all.
fn parse_entry(item: &Value) -> Option<Entry> {
    let object = item.as_object()?;
    let rel_path = object.get("rel_path").and_then(Value::as_str)?.to_string();
    validate_rel_path(&rel_path).ok()?;
    let rating = object.get("rating").and_then(Value::as_i64).unwrap_or(0).clamp(-1, 5) as i8;
    let color_tag = object.get("color_tag").and_then(Value::as_i64).unwrap_or(0).clamp(0, 7) as i8;
    let keywords = object
        .get("keywords")
        .and_then(Value::as_array)
        .map(|items| {
            items.iter().filter_map(Value::as_str).map(str::to_string).collect::<Vec<String>>()
        })
        .unwrap_or_default();
    let variant = object.get("variant").and_then(Value::as_u64).unwrap_or(1).max(1) as u32;
    let updated_at = object.get("updated_at").and_then(Value::as_i64).unwrap_or(0);
    let trashed = object.get("trashed").and_then(Value::as_bool).unwrap_or(false);
    Some(Entry { rel_path, rating, color_tag, keywords, variant, updated_at, trashed })
}

/// The `xmp:Label` name of a stored colour tag; empty for none or a bad index.
fn tag_label(color_tag: i8) -> String {
    ColorTag::ALL
        .get(color_tag.max(0) as usize)
        .map(|tag| tag.label().to_string())
        .unwrap_or_default()
}

/// Index of a colour tag given its XMP label; unknown labels read as none.
fn tag_from_label(label: &str) -> i8 {
    ColorTag::ALL.iter().position(|tag| tag.label().eq_ignore_ascii_case(label)).unwrap_or(0) as i8
}

fn now_secs() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

/// Rejects absolute paths and anything that could escape the catalog folder.
fn validate_rel_path(rel_path: &str) -> Result<()> {
    let path = Path::new(rel_path);
    let bad = if rel_path.is_empty() || path.is_absolute() {
        true
    } else {
        path.components()
            .any(|c| matches!(c, Component::ParentDir | Component::RootDir | Component::Prefix(_)))
    };
    if bad {
        return Err(StoreError::InvalidPath(rel_path.to_string()).into());
    }
    Ok(())
}

/// Stable FNV-1a 64-bit hash of a relative path, as 16 hex digits.
fn fnv1a_hex(value: &str) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in value.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// Publishes one complete file by renaming a same-directory temporary. Independent
/// writers (including separate desktop instances) must never share a temporary.
/// The bytes are flushed with `sync_all` before the rename and the parent
/// directory is synced afterwards on Unix, so the published file survives a
/// crash. Windows has no directory fsync through `std`; NTFS journaling makes
/// the rename durable once the file itself is flushed. This guarantees atomic
/// visibility and power-loss durability, not conflict merging.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::{ErrorKind, Write};
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    fs::create_dir_all(dir)?;
    let (tmp, mut file) = loop {
        let name = format!(".aurora-{}-{}.tmp", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed));
        let tmp = dir.join(name);
        match fs::OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(file) => break (tmp, file),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e).with_context(|| format!("creating a temporary beside {}", path.display())),
        }
    };
    // Flush the bytes to stable storage before the rename publishes them; a
    // crash between rename and flush could otherwise expose an empty or torn
    // file under the final name.
    let written = file.write_all(bytes).and_then(|()| file.sync_all());
    // Windows cannot rename an open file; close the handle before publishing.
    drop(file);
    if let Err(e) = written {
        let _ = fs::remove_file(&tmp);
        return Err(StoreError::Io(e).into());
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(StoreError::Io(e).into());
    }
    // Best effort: the bytes are already published, so a failed directory sync
    // weakens the crash guarantee but must not make the caller retry a write
    // that actually succeeded. Sync the directory that now holds `path` (the
    // rename target), which is also the temporary's parent. `sync_parent` is a
    // no-op off Unix, where `std` exposes no directory fsync.
    crate::output::sync_parent(path);
    Ok(())
}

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
            let path = std::env::temp_dir()
                .join(format!("portrait-store-test-{}-{id}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            TempFolder(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempFolder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn sample_entry() -> Entry {
        Entry {
            rel_path: "shoot/img_001.cr3".into(),
            rating: 4,
            color_tag: 2,
            keywords: vec!["wedding".into(), "hero".into()],
            variant: 1,
            updated_at: 1_700_000_000,
            trashed: false,
        }
    }

    fn sample_adjustments() -> AdjustmentSet {
        let mut set = AdjustmentSet::default();
        set.exposure.exposure = 0.75;
        set.white_balance.kelvin = 6200.0;
        set.style = Some("Portrait".into());
        set
    }

    #[test]
    fn round_trips_index_and_adjustments() {
        let temp = TempFolder::new();
        let store = Store::open(temp.path()).unwrap();

        let mut catalog = Catalog::default();
        catalog.upsert(sample_entry());
        store.save_index(&catalog).unwrap();
        store.save_adjustments("shoot/img_001.cr3", &sample_adjustments()).unwrap();

        let loaded = store.load_index().unwrap();
        assert_eq!(loaded.schema_version, SCHEMA_VERSION);
        assert_eq!(loaded.images.len(), 1);
        assert_eq!(loaded.images[0], sample_entry());
        assert_eq!(store.load_adjustments("shoot/img_001.cr3").unwrap(), sample_adjustments());
    }

    #[test]
    fn unknown_top_level_keys_survive_a_save_and_reload() {
        let temp = TempFolder::new();
        let store = Store::open(temp.path()).unwrap();
        let path = store.adjust_path("shoot/img_001.cr3").unwrap();
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(
            &path,
            br#"{"schema_version":1,"adjustments":{"exposure":{"ev":0.5},"VendorWidget":{"gain":0.25}}}"#,
        )
        .unwrap();

        let loaded = store.load_adjustments("shoot/img_001.cr3").unwrap();
        assert_eq!(
            loaded.extensions.get("VendorWidget").and_then(|v| v.get("gain")),
            Some(&serde_json::json!(0.25))
        );
        store.save_adjustments("shoot/img_001.cr3", &loaded).unwrap();

        let text = fs::read_to_string(&path).unwrap();
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["adjustments"]["VendorWidget"]["gain"], 0.25);
        assert!(value["adjustments"].get("extensions").is_none());
    }

    #[test]
    fn legacy_flat_schema_version_is_not_a_document_extension() {
        let temp = TempFolder::new();
        let store = Store::open(temp.path()).unwrap();
        let path = store.adjust_path("shoot/img_001.cr3").unwrap();
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        // Older/foreign flat shape: the document fields and `schema_version` sit
        // at the top level instead of under `adjustments`.
        fs::write(
            &path,
            br#"{"schema_version":1,"exposure":{"exposure":0.5},"VendorWidget":7}"#,
        )
        .unwrap();

        let loaded = store.load_adjustments("shoot/img_001.cr3").unwrap();
        assert_eq!(loaded.exposure.exposure, 0.5);
        assert_eq!(loaded.extensions.get("VendorWidget"), Some(&serde_json::json!(7)));
        assert!(
            !loaded.extensions.contains_key("schema_version"),
            "wrapper metadata must not land in document extensions"
        );
    }

    #[test]
    fn round_trips_user_collections() {
        use crate::catalog::{CollectionKind, ImageId, SmartRule, UserCollection};
        let temp = TempFolder::new();
        let store = Store::open(temp.path()).unwrap();
        let albums = vec![UserCollection {
            id: 1 << 40 | 3,
            parent: None,
            name: "Picks".into(),
            kind: CollectionKind::SmartAlbum,
            images: vec![ImageId(4)],
            rules: vec![SmartRule::RatingAtLeast(4), SmartRule::Edited(true)],
            match_all: true,
        }];
        store.save_user_collections(&albums).unwrap();
        assert_eq!(store.load_user_collections(), albums);
    }

    #[test]
    fn missing_or_damaged_collections_read_as_empty() {
        let temp = TempFolder::new();
        let store = Store::open(temp.path()).unwrap();
        assert!(store.load_user_collections().is_empty());
        fs::write(store.root().join("collections.json"), "{ not json").unwrap();
        assert!(store.load_user_collections().is_empty());
    }

    #[test]
    fn skips_bad_records() {
        let temp = TempFolder::new();
        let store = Store::open(temp.path()).unwrap();
        fs::write(
            store.root().join("catalog.json"),
            r#"{"schema_version":1,"images":[
                {"rel_path":"a.cr3","rating":9,"color_tag":99,"variant":0,"updated_at":"x"},
                {"no_path":true},
                {"rel_path":"../escape.cr3"},
                {"rel_path":"b.cr3","keywords":["keep",7]}
            ]}"#,
        )
        .unwrap();

        let catalog = store.load_index().unwrap();
        assert_eq!(catalog.images.len(), 2);
        assert_eq!(catalog.images[0].rel_path, "a.cr3");
        assert_eq!(catalog.images[0].rating, 5, "rating is clamped to 5 stars");
        assert_eq!(catalog.images[0].color_tag, 7, "color tag is clamped to the tag range");
        assert_eq!(catalog.images[0].variant, 1);
        assert_eq!(catalog.images[0].updated_at, 0);
        assert_eq!(catalog.images[1].keywords, vec!["keep".to_string()]);
    }

    #[test]
    fn missing_fields_get_defaults() {
        let temp = TempFolder::new();
        let store = Store::open(temp.path()).unwrap();
        fs::write(store.root().join("catalog.json"), r#"{"images":[{"rel_path":"a.cr3"}]}"#).unwrap();

        let catalog = store.load_index().unwrap();
        let entry = &catalog.images[0];
        assert_eq!(entry.rating, 0);
        assert_eq!(entry.color_tag, 0);
        assert!(entry.keywords.is_empty());
        assert_eq!(entry.variant, 1);
        assert_eq!(entry.updated_at, 0);
    }

    #[test]
    fn newer_schema_is_read_only() {
        let temp = TempFolder::new();
        let store = Store::open(temp.path()).unwrap();
        let path = store.root().join("catalog.json");
        let newer = r#"{"schema_version":2,"images":[]}"#;
        fs::write(&path, newer).unwrap();

        let err = store.load_index().unwrap_err();
        assert!(matches!(err.downcast_ref::<StoreError>(), Some(StoreError::Newer { found: 2 })));

        let err = store.save_index(&Catalog::default()).unwrap_err();
        assert!(matches!(err.downcast_ref::<StoreError>(), Some(StoreError::Newer { .. })));
        assert_eq!(fs::read_to_string(&path).unwrap(), newer, "newer catalog is left untouched");
    }

    #[test]
    fn atomic_writers_publish_whole_files_without_touching_foreign_temps() {
        let temp = TempFolder::new();
        let path = temp.path().join("settings.json");
        let other = temp.path().join("settings.json.tmp");
        fs::write(&other, b"not ours").unwrap();
        let start = std::sync::Barrier::new(4);
        std::thread::scope(|s| {
            for n in 1..=4u8 {
                let (start, path) = (&start, &path);
                s.spawn(move || {
                    let payload = vec![n; 65_536];
                    start.wait();
                    for _ in 0..8 { write_atomic(path, &payload).unwrap(); }
                });
            }
        });
        let bytes = fs::read(&path).unwrap();
        assert_eq!(bytes.len(), 65_536);
        assert!(bytes.iter().all(|b| *b == bytes[0]));
        assert_eq!(fs::read(other).unwrap(), b"not ours");
        assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 2);
    }

    #[test]
    fn atomic_write_publishes_exact_bytes_and_overwrites_shorter_payloads() {
        let temp = TempFolder::new();
        let path = temp.path().join("data.json");
        let long = vec![b'a'; 4096];
        write_atomic(&path, &long).unwrap();
        assert_eq!(fs::read(&path).unwrap(), long);

        // A shorter payload must fully replace the old file, not leave a tail.
        write_atomic(&path, b"short").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"short");

        // Nothing but the target remains in the folder.
        let names: Vec<_> = fs::read_dir(temp.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        assert_eq!(names, vec!["data.json".to_string()]);
    }

    #[test]
    fn atomic_write_creates_missing_parent_directories() {
        let temp = TempFolder::new();
        let path = temp.path().join("nested").join("deeper").join("file.txt");
        assert!(!path.parent().unwrap().exists());
        write_atomic(&path, b"payload").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"payload");
    }

    #[test]
    fn atomic_write_failure_keeps_previous_file_and_cleans_up() {
        let temp = TempFolder::new();
        // A directory at the target name makes the rename fail deterministically.
        let path = temp.path().join("blocked");
        fs::create_dir(&path).unwrap();
        fs::write(path.join("keep"), b"intact").unwrap();

        let err = write_atomic(&path, b"new bytes").unwrap_err();
        assert!(err.downcast_ref::<StoreError>().is_some());
        assert!(path.is_dir(), "the existing directory is untouched");
        assert_eq!(fs::read(path.join("keep")).unwrap(), b"intact");
        // The temporary that failed to publish is removed.
        assert!(
            fs::read_dir(temp.path())
                .unwrap()
                .all(|e| !e.unwrap().file_name().to_string_lossy().ends_with(".tmp")),
            "a failed write must not leave a temporary behind"
        );
    }

    #[test]
    fn atomic_write_leaves_no_tmp_files() {
        let temp = TempFolder::new();
        let store = Store::open(temp.path()).unwrap();
        let mut catalog = Catalog::default();
        catalog.upsert(sample_entry());
        store.save_index(&catalog).unwrap();
        store.save_adjustments("shoot/img_001.cr3", &sample_adjustments()).unwrap();

        for dir in [store.root().to_path_buf(), store.root().join("adjust")] {
            for entry in fs::read_dir(&dir).unwrap() {
                let name = entry.unwrap().file_name().to_string_lossy().to_string();
                assert!(!name.ends_with(".tmp"), "leftover temp file: {name}");
            }
        }
        assert!(store.root().join("catalog.json").exists());
        assert!(store.root().join("adjust").exists());
    }

    #[test]
    fn rejects_paths_that_escape() {
        let temp = TempFolder::new();
        let store = Store::open(temp.path()).unwrap();
        for bad in ["../evil.cr3", "sub/../../evil.cr3", "", "/abs/evil.cr3"] {
            let err = store.save_adjustments(bad, &AdjustmentSet::default()).unwrap_err();
            assert!(err.downcast_ref::<StoreError>().is_some(), "{bad} should be rejected");
            assert!(store.load_adjustments(bad).is_err(), "{bad} should be rejected");
        }
        assert!(fs::read_dir(store.root().join("adjust")).unwrap().next().is_none());
    }

    #[test]
    fn writes_only_inside_portrait_dir() {
        let temp = TempFolder::new();
        let store = Store::open(temp.path()).unwrap();
        let mut catalog = Catalog::default();
        catalog.upsert(sample_entry());
        store.save_index(&catalog).unwrap();
        store.save_adjustments("shoot/img_001.cr3", &sample_adjustments()).unwrap();

        let mut names: Vec<String> = fs::read_dir(temp.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        names.sort();
        assert_eq!(
            names,
            vec![
                crate::aurora_store::AURORA_META_DIR.to_string(),
                AURORA_DIR.to_string(),
            ]
        );
    }

    #[test]
    fn forget_removes_entry_and_file() {
        let temp = TempFolder::new();
        let store = Store::open(temp.path()).unwrap();
        let mut catalog = Catalog::default();
        catalog.upsert(sample_entry());
        store.save_index(&catalog).unwrap();
        store.save_adjustments("shoot/img_001.cr3", &sample_adjustments()).unwrap();

        store.forget("shoot/img_001.cr3").unwrap();
        assert!(store.load_index().unwrap().images.is_empty());
        assert!(store.load_adjustments("shoot/img_001.cr3").unwrap().is_default());
    }

    #[test]
    fn damaged_adjustments_fall_back_to_default() {
        let temp = TempFolder::new();
        let store = Store::open(temp.path()).unwrap();
        let path = store.root().join("adjust").join(format!("{}.json", fnv1a_hex("a.cr3")));
        fs::write(&path, "{not json").unwrap();
        assert!(store.load_adjustments("a.cr3").unwrap().is_default());
    }

    #[test]
    fn xmp_round_trip_beside_the_image() {
        let temp = TempFolder::new();
        let store = Store::open(temp.path()).unwrap();
        fs::write(temp.path().join("img_001.cr3"), b"pixels").unwrap();
        assert_eq!(store.load_xmp("img_001.cr3").unwrap(), None);

        let meta = crate::XmpMeta { rating: 5, label: "Blue".into(), keywords: vec!["portrait".into()], ..Default::default() };
        store.save_xmp("img_001.cr3", &meta).unwrap();
        assert!(temp.path().join("img_001.xmp").exists());
        assert_eq!(store.load_xmp("img_001.cr3").unwrap(), Some(meta));
        assert!(!temp.path().join("img_001.xmp.tmp").exists());
    }

    #[test]
    fn loads_embedded_heif_xmp_when_there_is_no_sidecar() {
        if !crate::heif_write::available() {
            return;
        }
        let temp = TempFolder::new();
        let image = temp.path().join("shot.heic");
        let meta = crate::XmpMeta {
            rating: 5,
            label: "Green".into(),
            keywords: vec!["portrait".into()],
            ..Default::default()
        };
        crate::heif_write::encode(
            &image,
            &vec![90u8; 16 * 12 * 4],
            16,
            12,
            80,
            None,
            None,
            Some(meta.packet().as_bytes()),
        )
        .unwrap();
        let store = Store::open(temp.path()).unwrap();
        assert_eq!(store.load_xmp("shot.heic").unwrap(), Some(meta));
        std::fs::remove_file(&image).unwrap();
    }

    #[test]
    fn xmp_refuses_unknown_images_and_escaping_paths() {
        let temp = TempFolder::new();
        let store = Store::open(temp.path()).unwrap();
        let meta = crate::XmpMeta::default();
        assert!(store.save_xmp("../evil.cr3", &meta).is_err());
        assert!(store.save_xmp("missing.cr3", &meta).is_err());
        assert!(store.load_xmp("../evil.cr3").is_err());
    }

    fn image(temp: &TempFolder, rel_path: &str) {
        let path = temp.path().join(rel_path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, b"pixels").unwrap();
    }

    fn keywords(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn metadata_writes_index_and_sidecar_together() {
        let temp = TempFolder::new();
        let store = Store::open(temp.path()).unwrap();
        image(&temp, "shoot/img_001.cr3");

        store.save_metadata("shoot/img_001.cr3", 4, "Red", &keywords(&["wedding", "hero"])).unwrap();

        let entry = store.load_index().unwrap().entry("shoot/img_001.cr3").cloned().unwrap();
        assert_eq!(entry.rating, 4);
        assert_eq!(entry.color_tag, 1, "Red is tag index 1");
        assert_eq!(entry.keywords, keywords(&["wedding", "hero"]));
        assert_eq!(entry.variant, 1, "a new entry is a normal variant");
        assert!(entry.updated_at > 0);

        let sidecar =
            crate::XmpMeta { rating: 4, label: "Red".into(), keywords: keywords(&["wedding", "hero"]), ..Default::default() };
        assert_eq!(store.load_xmp("shoot/img_001.cr3").unwrap(), Some(sidecar.clone()));

        let meta = store.load_metadata("shoot/img_001.cr3").unwrap();
        assert_eq!(meta.source, MetadataSource::Index, "equal copies need no conflict");
        assert_eq!(meta.rating, 4);
        assert_eq!(meta.label, "Red");
        assert_eq!(meta.keywords, sidecar.keywords);
    }

    #[test]
    fn sidecar_edited_alone_wins_when_newer() {
        let temp = TempFolder::new();
        let store = Store::open(temp.path()).unwrap();
        image(&temp, "shoot/img_001.cr3");
        store.save_metadata("shoot/img_001.cr3", 2, "Blue", &keywords(&["old"])).unwrap();

        // Pretend the index was written a minute ago, then edit only the XMP.
        let mut catalog = store.load_index().unwrap();
        catalog.images[0].updated_at = now_secs() - 60;
        store.save_index(&catalog).unwrap();
        let edited = crate::XmpMeta { rating: 5, label: "Green".into(), keywords: keywords(&["solo"]), ..Default::default() };
        store.save_xmp("shoot/img_001.cr3", &edited).unwrap();

        let meta = store.load_metadata("shoot/img_001.cr3").unwrap();
        assert_eq!(meta.source, MetadataSource::Xmp);
        assert_eq!(meta.rating, 5);
        assert_eq!(meta.label, "Green");
        assert_eq!(meta.keywords, keywords(&["solo"]));
        assert_eq!(
            store.load_index().unwrap().images[0].rating,
            2,
            "loading never rewrites the index"
        );
    }

    #[test]
    fn damaged_sidecar_leaves_the_index_readable() {
        let temp = TempFolder::new();
        let store = Store::open(temp.path()).unwrap();
        image(&temp, "shoot/img_001.cr3");
        store.save_metadata("shoot/img_001.cr3", 3, "Yellow", &keywords(&["keep"])).unwrap();
        fs::write(store.xmp_path("shoot/img_001.cr3").unwrap(), "<not xml").unwrap();

        let meta = store.load_metadata("shoot/img_001.cr3").unwrap();
        assert_eq!(meta.source, MetadataSource::Index);
        assert_eq!(meta.rating, 3);
        assert_eq!(meta.label, "Yellow");
        assert_eq!(meta.keywords, keywords(&["keep"]));
        assert_eq!(store.load_index().unwrap().images[0].rating, 3);
    }

    #[test]
    fn failed_index_write_rolls_the_sidecar_back() {
        let temp = TempFolder::new();
        let store = Store::open(temp.path()).unwrap();
        image(&temp, "shoot/img_001.cr3");
        store.save_metadata("shoot/img_001.cr3", 1, "Pink", &keywords(&["first"])).unwrap();
        let before = fs::read(store.xmp_path("shoot/img_001.cr3").unwrap()).unwrap();

        // A newer catalog makes save_index refuse, after the sidecar was written.
        let newer = r#"{"schema_version":2,"images":[]}"#;
        fs::write(store.root().join("catalog.json"), newer).unwrap();

        let err = store
            .save_metadata("shoot/img_001.cr3", 5, "Purple", &keywords(&["second"]))
            .unwrap_err();
        assert!(matches!(err.downcast_ref::<StoreError>(), Some(StoreError::Newer { found: 2 })));
        assert_eq!(
            fs::read(store.xmp_path("shoot/img_001.cr3").unwrap()).unwrap(),
            before,
            "the previous sidecar is restored"
        );
        assert_eq!(fs::read_to_string(store.root().join("catalog.json")).unwrap(), newer);
        assert!(!store.xmp_path("shoot/img_001.cr3").unwrap().with_extension("xmp.tmp").exists());
    }

    #[test]
    fn failed_index_write_leaves_no_new_sidecar() {
        let temp = TempFolder::new();
        let store = Store::open(temp.path()).unwrap();
        image(&temp, "shoot/img_001.cr3");
        fs::write(store.root().join("catalog.json"), r#"{"schema_version":2,"images":[]}"#).unwrap();

        assert!(store.save_metadata("shoot/img_001.cr3", 5, "Red", &keywords(&["x"])).is_err());
        assert!(!store.xmp_path("shoot/img_001.cr3").unwrap().exists());
    }

    #[test]
    fn save_adjustments_never_touches_xmp() {
        let temp = TempFolder::new();
        let store = Store::open(temp.path()).unwrap();
        image(&temp, "shoot/img_001.cr3");

        store.save_adjustments("shoot/img_001.cr3", &sample_adjustments()).unwrap();
        assert!(!store.xmp_path("shoot/img_001.cr3").unwrap().exists());

        store.save_metadata("shoot/img_001.cr3", 2, "Blue", &keywords(&["meta"])).unwrap();
        let before = fs::read(store.xmp_path("shoot/img_001.cr3").unwrap()).unwrap();
        store.save_adjustments("shoot/img_001.cr3", &sample_adjustments()).unwrap();
        assert_eq!(fs::read(store.xmp_path("shoot/img_001.cr3").unwrap()).unwrap(), before);
    }

    #[test]
    fn metadata_refuses_capture_one_bundles() {
        let temp = TempFolder::new();
        let store = Store::open(temp.path()).unwrap();
        image(&temp, "Shoot.cocatalogdb/a.CR3");

        assert!(store.save_metadata("Shoot.cocatalogdb/a.CR3", 5, "Red", &keywords(&["x"])).is_err());
        assert!(!temp.path().join("Shoot.cocatalogdb").join("a.xmp").exists());
        assert!(store.load_index().unwrap().images.is_empty());
    }

    #[test]
    fn save_adjustments_reports_an_unwritable_adjust_directory() {
        let temp = TempFolder::new();
        let store = Store::open(temp.path()).unwrap();
        // Replacing `adjust/` with a regular file makes every write fail
        // deterministically (also when the test runs as root, unlike a
        // read-only permission bit).
        let adjust = store.root().join("adjust");
        fs::remove_dir_all(&adjust).unwrap();
        fs::write(&adjust, b"not a directory").unwrap();

        let err = store
            .save_adjustments("shoot/img_001.cr3", &sample_adjustments())
            .expect_err("write into a file-as-directory must fail");
        assert!(!format!("{err:#}").is_empty());

        // Leave a clean folder for the guard's cleanup.
        fs::remove_file(&adjust).unwrap();
    }
}
