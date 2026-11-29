//! Where the open catalog comes from: a folder of photos, a Capture One catalog
//! or session, or the built-in demo images shown behind the welcome screen.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use aurora_engine::{FileEngine, ImageEngine, MockEngine};

use crate::i18n::t;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// Procedural images; nothing on disk.
    Demo,
    Folder(PathBuf),
    Catalog(PathBuf),
}

impl Source {
    pub fn path(&self) -> Option<&Path> {
        match self {
            Source::Demo => None,
            Source::Folder(p) | Source::Catalog(p) => Some(p),
        }
    }

    /// Short name for the title bar: the folder or catalog name.
    pub fn title(&self) -> String {
        match self {
            Source::Demo => t("Demo images", "演示图像").into(),
            Source::Folder(p) | Source::Catalog(p) => display_name(p),
        }
    }
}

pub fn display_name(path: &Path) -> String {
    path.file_stem().or_else(|| path.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| path.display().to_string())
}

/// Capture One catalogs and sessions open through the C1 importer.
pub fn is_catalog(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| ["cocatalog", "cocatalogdb", "cosessiondb", "cos", "lrcat"].contains(&e.to_ascii_lowercase().as_str()))
}

/// The three ways Aurora keeps photos, as the user chooses between them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LibraryType {
    /// One library for photos from many folders (Capture One / Lightroom catalog).
    Catalog,
    /// One shoot in one folder: Capture, Selects, Output, Trash (Capture One session).
    Session,
    /// A folder opened as it is, to look through and adjust.
    Folder,
}

impl LibraryType {
    pub const ALL: [LibraryType; 3] = [LibraryType::Catalog, LibraryType::Session, LibraryType::Folder];

    pub fn label(self) -> &'static str {
        match self {
            LibraryType::Catalog => t("Catalog", "目录"),
            LibraryType::Session => t("Session", "会话"),
            LibraryType::Folder => t("Folder", "文件夹"),
        }
    }

    pub fn icon(self) -> gpui_kit::assets::IconName {
        use gpui_kit::assets::IconName;
        match self {
            LibraryType::Catalog => IconName::Database,
            LibraryType::Session => IconName::Film,
            LibraryType::Folder => IconName::FolderOpen,
        }
    }

    /// One line on what this kind of library is for.
    pub fn hint(self) -> &'static str {
        match self {
            LibraryType::Catalog => t("Photos from many folders in one library", "把多个文件夹的照片管理在一个图库里"),
            LibraryType::Session => t("One shoot in one folder: Capture · Selects · Output · Trash", "一次拍摄一个文件夹：拍摄 · 精选 · 输出 · 废纸篓"),
            LibraryType::Folder => t("Open a folder as it is and adjust its photos", "直接打开文件夹，调整里面的照片"),
        }
    }
}

/// Which application a library was made by; foreign ones open read-only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LibraryOrigin {
    Aurora,
    CaptureOne,
    Lightroom,
}

impl LibraryOrigin {
    /// Shown after a foreign library's type, e.g. "Catalog · Capture One".
    pub fn note(self) -> Option<&'static str> {
        match self {
            LibraryOrigin::Aurora => None,
            LibraryOrigin::CaptureOne => Some("Capture One"),
            LibraryOrigin::Lightroom => Some("Lightroom"),
        }
    }
}

pub fn library_kind_type(kind: aurora_engine::LibraryKind) -> LibraryType {
    match kind {
        aurora_engine::LibraryKind::Catalog => LibraryType::Catalog,
        aurora_engine::LibraryKind::Session => LibraryType::Session,
        aurora_engine::LibraryKind::Folder => LibraryType::Folder,
    }
}

/// What `path` is, read from its name and, for an Aurora library, from its
/// database without changing it. Cheap enough for a menu of recent items.
pub fn classify(path: &Path) -> (LibraryType, LibraryOrigin) {
    let ext = path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some("cosessiondb" | "cos") => return (LibraryType::Session, LibraryOrigin::CaptureOne),
        Some("cocatalog" | "cocatalogdb") => return (LibraryType::Catalog, LibraryOrigin::CaptureOne),
        Some("lrcat") => return (LibraryType::Catalog, LibraryOrigin::Lightroom),
        _ => {}
    }
    let kind = aurora_engine::peek_library_kind(path).map(library_kind_type).unwrap_or_else(|| {
        if aurora_engine::is_aurora_session_path(path) {
            LibraryType::Session
        } else if aurora_engine::is_aurora_catalog_path(path) {
            LibraryType::Catalog
        } else {
            LibraryType::Folder
        }
    });
    (kind, LibraryOrigin::Aurora)
}

/// [`classify`] remembered per path, for lists drawn every frame (the welcome
/// screen animates). A library's kind is fixed once it is made.
pub fn classify_cached(path: &Path) -> (LibraryType, LibraryOrigin) {
    thread_local! {
        static KINDS: std::cell::RefCell<std::collections::HashMap<PathBuf, (LibraryType, LibraryOrigin)>> = Default::default();
    }
    if let Some(k) = KINDS.with(|m| m.borrow().get(path).copied()) {
        return k;
    }
    let k = classify(path);
    KINDS.with(|m| m.borrow_mut().insert(path.to_path_buf(), k));
    k
}

impl super::AppState {
    /// What the open library is: the engine's own profile for an Aurora
    /// library, the file type for a foreign one. `None` for the demo.
    pub fn library_type(&self) -> Option<(LibraryType, LibraryOrigin)> {
        self.library_kind
    }

    /// Asks the engine once, when the window opens: the answer is a database
    /// read and does not change while the library is open.
    pub(super) fn read_library_type(&self) -> Option<(LibraryType, LibraryOrigin)> {
        match &self.source {
            Source::Demo => None,
            Source::Catalog(path) => Some(classify(path)),
            Source::Folder(path) => Some(match self.engine.library_profile() {
                Some(profile) => (library_kind_type(profile.kind), LibraryOrigin::Aurora),
                None => classify(path),
            }),
        }
    }
}

/// Opens `path` with the engine that reads it. Runs off the main thread: a
/// folder is scanned before this returns.
pub fn open(path: &Path) -> anyhow::Result<(Arc<dyn ImageEngine>, Source)> {
    if is_catalog(path) {
        Ok((Arc::new(FileEngine::open_catalog(path)?), Source::Catalog(path.to_path_buf())))
    } else if path.is_dir() {
        Ok((Arc::new(FileEngine::open(path)?), Source::Folder(path.to_path_buf())))
    } else {
        anyhow::bail!("{}", t("not a folder or a Capture One catalog", "不是文件夹或 Capture One 目录"))
    }
}

/// A CLI/Open-With request. A loose photo belongs to a persistent folder
/// library, never the procedural demo or the last unrelated catalog.
#[derive(Debug, PartialEq, Eq)]
pub struct OpenRequest {
    pub root: PathBuf,
    pub photos: Vec<PathBuf>,
}

pub fn requests(paths: &[PathBuf]) -> anyhow::Result<Vec<OpenRequest>> {
    use anyhow::Context as _;
    let mut out = Vec::<OpenRequest>::new();
    let mut photos = Vec::new();
    for path in paths {
        let path = std::path::absolute(path)?;
        let meta = path.metadata().with_context(|| format!("{}: {}", t("Cannot open", "打开失败"), path.display()))?;
        if meta.is_dir() || is_catalog(&path) {
            if !out.iter().any(|r| r.root == path) { out.push(OpenRequest { root: path, photos: vec![] }); }
        } else if meta.is_file() && aurora_engine::supports_photo_path(&path) {
            photos.push(path);
        } else {
            anyhow::bail!("{}: {}", t("Unsupported image format", "不支持的图像格式"), path.display());
        }
    }
    for path in photos {
        let parent = path.parent().context("photo has no parent directory")?;
        let request = if let Some(i) = out.iter().position(|r| !is_catalog(&r.root) && path.starts_with(&r.root)) {
            &mut out[i]
        } else {
            out.push(OpenRequest { root: parent.to_owned(), photos: vec![] });
            out.last_mut().unwrap()
        };
        if !request.photos.contains(&path) { request.photos.push(path); }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_library_is_told_apart_by_its_name_and_its_database() {
        let dir = std::env::temp_dir().join(format!("aurora-classify-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (session, catalog, plain) = (dir.join("shoot"), dir.join("archive"), dir.join("photos"));
        create_session(&session, None).unwrap();
        create_catalog(&catalog, None).unwrap();
        std::fs::create_dir_all(&plain).unwrap();
        assert_eq!(classify(&session), (LibraryType::Session, LibraryOrigin::Aurora));
        assert_eq!(classify(&catalog), (LibraryType::Catalog, LibraryOrigin::Aurora));
        assert_eq!(classify(&plain), (LibraryType::Folder, LibraryOrigin::Aurora));
        assert_eq!(classify(Path::new("x/Wedding.cosessiondb")), (LibraryType::Session, LibraryOrigin::CaptureOne));
        assert_eq!(classify(Path::new("x/Archive.cocatalog")), (LibraryType::Catalog, LibraryOrigin::CaptureOne));
        assert_eq!(classify(Path::new("x/Lightroom Catalog.lrcat")), (LibraryType::Catalog, LibraryOrigin::Lightroom));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn explicit_photos_use_a_real_library_and_keep_selection_order() {
        let dir = std::env::temp_dir().join(format!("aurora-open-request-{}", std::process::id()));
        let other = dir.join("two");
        std::fs::create_dir_all(&other).unwrap();
        let a = dir.join("z.png"); let b = dir.join("a.nef"); let c = other.join("x.jpg");
        for p in [&a, &b, &c] { std::fs::write(p, []).unwrap(); }
        let single = requests(std::slice::from_ref(&a)).unwrap();
        assert_eq!(single, vec![OpenRequest { root: dir.clone(), photos: vec![a.clone()] }]);
        let list = requests(&[a.clone(), b.clone(), a.clone(), c.clone(), dir.clone()]).unwrap();
        assert_eq!(list, vec![OpenRequest { root: dir.clone(), photos: vec![a, b, c] }]);
        assert!(requests(&[dir.join("missing.png")]).is_err());
        let unsupported = dir.join("notes.txt"); std::fs::write(&unsupported, []).unwrap();
        assert!(requests(&[unsupported]).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }
}

pub fn create_session(path: &Path, name: Option<&str>) -> anyhow::Result<(Arc<dyn ImageEngine>, Source)> {
    let engine = FileEngine::create_session(path, name)?;
    Ok((Arc::new(engine), Source::Folder(path.to_path_buf())))
}

pub fn create_catalog(path: &Path, name: Option<&str>) -> anyhow::Result<(Arc<dyn ImageEngine>, Source)> {
    let engine = FileEngine::create_catalog(path, name)?;
    Ok((Arc::new(engine), Source::Folder(path.to_path_buf())))
}

pub fn demo() -> (Arc<dyn ImageEngine>, Source) {
    (Arc::new(MockEngine::new()), Source::Demo)
}
