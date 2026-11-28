//! Ties the Import workspace to the open library: where copies go by default,
//! which library folders can be chosen, which folder a capture belongs in by
//! date, and what the app shows once an import has finished.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use aurora_engine::{CollectionKind, ImageId, LibraryKind, SessionFolderRole};
use gpui_kit::Context;

use super::collections::flatten;
use super::files::folder_dir;
use super::{AppState, CollNode, Stage};

/// What the library offers the Import workspace.
#[derive(Clone, Debug, Default)]
pub struct ImportContext {
    pub root: Option<PathBuf>,
    /// Default copy destination: a session's Capture folder, else the root.
    pub default_dest: Option<PathBuf>,
    /// Existing library folders, root first, sorted.
    pub folders: Vec<PathBuf>,
}

/// True when `path` is `root` or lies below it (lexical; no file system access).
pub fn is_inside(root: &Path, path: &Path) -> bool {
    path.starts_with(root)
}

/// Whether a source defaults to "copy into library": only when a library root
/// exists and the source is not already inside it.
pub fn default_copy(root: Option<&Path>, source: Option<&Path>) -> bool {
    match (root, source) {
        (Some(root), Some(source)) => !is_inside(root, source),
        _ => false,
    }
}

/// The default copy destination: the session's Capture folder when it has one,
/// otherwise the library root.
pub fn default_dest(root: Option<&Path>, capture: Option<&Path>) -> Option<PathBuf> {
    capture.or(root).map(Path::to_path_buf)
}

/// A destination shown relative to the library root (`/` separators); the root
/// itself is `None`, and a path outside the root is returned whole.
pub fn relative_label(root: &Path, dest: &Path) -> Option<String> {
    let rel = dest.strip_prefix(root).ok()?;
    let s = rel.to_string_lossy().replace('\\', "/");
    Some(s)
}

/// Library folders as absolute directories from folder node names (relative to
/// the root, or absolute for files imported from outside it). Folders outside
/// the root are not offered as destinations.
pub fn library_folders(root: &Path, names: &[&str]) -> Vec<PathBuf> {
    let mut out = vec![root.to_path_buf()];
    for name in names {
        let dir = if name.is_empty() || Path::new(name) == root { root.to_path_buf() } else { folder_dir(root, name) };
        if is_inside(root, &dir) && !out.contains(&dir) {
            out.push(dir);
        }
    }
    out[1..].sort();
    out
}

/// "YYYY-MM-DD" for a Unix time in seconds (UTC).
pub fn iso_date(secs: i64) -> String {
    // Civil date from days since the epoch (Howard Hinnant's algorithm).
    let z = secs.div_euclid(86_400) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}

/// The date part of an EXIF capture time such as `2026-09-13T19:26:24`, when valid.
fn exif_day(captured_at: &str) -> Option<String> {
    let day = captured_at.get(..10)?;
    let b = day.as_bytes();
    let digits = |r: std::ops::Range<usize>| b[r].iter().all(u8::is_ascii_digit);
    if !(digits(0..4) && b[4] == b'-' && digits(5..7) && b[7] == b'-' && digits(8..10)) {
        return None;
    }
    let (year, month, d): (u32, u32, u32) = (day[..4].parse().ok()?, day[5..7].parse().ok()?, day[8..].parse().ok()?);
    ((1900..=2200).contains(&year) && (1..=12).contains(&month) && (1..=31).contains(&d)).then(|| day.to_string())
}

/// Name of the per-date subfolder for one file: the EXIF capture date, else the
/// file's modified time, else `today`.
pub fn date_folder(captured_at: Option<&str>, modified: Option<SystemTime>, today: &str) -> String {
    if let Some(day) = captured_at.and_then(exif_day) {
        return day;
    }
    if let Some(secs) = modified.and_then(|m| m.duration_since(SystemTime::UNIX_EPOCH).ok()).map(|d| d.as_secs() as i64) {
        return iso_date(secs);
    }
    today.to_string()
}

/// The folder (relative to `root`, `/` separators) when every path lies in the
/// same directory inside the root; `None` otherwise or for no paths.
pub fn common_library_dir(root: &Path, paths: &[PathBuf]) -> Option<String> {
    let mut common: Option<String> = None;
    for p in paths {
        let rel = p.strip_prefix(root).ok()?;
        let dir = rel.parent()?.to_string_lossy().replace('\\', "/");
        match &common {
            Some(c) if *c != dir => return None,
            _ => common = Some(dir),
        }
    }
    common
}

impl AppState {
    /// The library's root, default destination and folders for the Import view.
    pub fn import_context(&self) -> ImportContext {
        let Some(root) = self.engine.library_root() else { return ImportContext::default() };
        let capture = self
            .engine
            .library_profile()
            .filter(|p| p.kind == LibraryKind::Session)
            .and_then(|p| p.role_path(SessionFolderRole::Capture).cloned());
        let names: Vec<&str> = self.nodes.iter().filter(|n| n.kind == CollectionKind::Folder).map(|n| n.name.as_str()).collect();
        ImportContext { default_dest: default_dest(Some(&root), capture.as_deref()), folders: library_folders(&root, &names), root: Some(root) }
    }

    /// After an import: refresh the folder tree, show the new images and go to Cull.
    pub(super) fn finish_import(&mut self, ids: &[ImageId], stage_at_start: Stage, cx: &mut Context<Self>) {
        let user_nodes: Vec<CollNode> = self.nodes.iter().filter(|n| n.user).cloned().collect();
        let mut nodes = flatten(self.engine.as_ref(), &self.engine.collections());
        nodes.extend(user_nodes);
        self.nodes = nodes;
        self.library.files_rev += 1;

        // A single library folder is the most specific place to show the files.
        let folder = self.engine.library_root().and_then(|root| {
            let paths: Vec<PathBuf> = ids.iter().filter_map(|id| self.library.images.iter().find(|i| i.id == *id)).map(|i| i.path.clone()).collect();
            common_library_dir(&root, &paths).filter(|d| !d.is_empty())
        });
        let target = folder
            .and_then(|dir| self.nodes.iter().find(|n| n.kind == CollectionKind::Folder && n.name == dir))
            .or_else(|| self.nodes.iter().find(|n| n.kind == CollectionKind::RecentImports))
            .map(|n| n.id);
        if let Some(id) = target {
            self.set_active_collection(id, cx);
        }
        if let Some(first) = ids.first() {
            self.select(*first, false, false, cx);
        }
        if self.stage() == stage_at_start {
            self.enter_stage(Stage::Cull, cx);
        } else {
            cx.notify();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn copy_is_the_default_only_for_sources_outside_the_library() {
        let root = Path::new("/lib");
        assert!(!default_copy(Some(root), Some(Path::new("/lib/2026/a"))));
        assert!(default_copy(Some(root), Some(Path::new("/media/card/DCIM"))));
        assert!(default_copy(Some(root), Some(Path::new("/library-other"))), "a sibling with a common prefix is outside");
        assert!(!default_copy(None, Some(Path::new("/media/card"))), "no library root: nothing to copy into");
        assert!(!default_copy(Some(root), None));
    }

    #[test]
    fn destination_prefers_the_session_capture_folder() {
        let root = Path::new("/s");
        assert_eq!(default_dest(Some(root), Some(Path::new("/s/Capture"))), Some(PathBuf::from("/s/Capture")));
        assert_eq!(default_dest(Some(root), None), Some(PathBuf::from("/s")));
        assert_eq!(default_dest(None, None), None);
    }

    #[test]
    fn inside_and_outside_the_root() {
        let root = Path::new("/lib");
        assert!(is_inside(root, Path::new("/lib")));
        assert!(is_inside(root, Path::new("/lib/a/b")));
        assert!(!is_inside(root, Path::new("/lib2/a")));
        assert_eq!(relative_label(root, Path::new("/lib/a/b")).as_deref(), Some("a/b"));
        assert_eq!(relative_label(root, Path::new("/lib")).as_deref(), Some(""));
        assert_eq!(relative_label(root, Path::new("/x")), None);
    }

    #[test]
    fn folder_choices_skip_outside_folders_and_duplicates() {
        let root = Path::new("/lib");
        let got = library_folders(root, &["b", "a/c", "/media/card", "b", "/lib"]);
        assert_eq!(got, vec![PathBuf::from("/lib"), PathBuf::from("/lib/a/c"), PathBuf::from("/lib/b")]);
    }

    #[test]
    fn date_folder_prefers_exif_then_modified_then_today() {
        assert_eq!(date_folder(Some("2026-09-13T19:26:24"), None, "2030-01-01"), "2026-09-13");
        assert_eq!(date_folder(Some("0000-00-00T00:00:00"), None, "2030-01-01"), "2030-01-01");
        assert_eq!(date_folder(Some("garbage"), None, "2030-01-01"), "2030-01-01");
        let modified = SystemTime::UNIX_EPOCH + Duration::from_secs(86_400 * 365);
        assert_eq!(date_folder(None, Some(modified), "2030-01-01"), "1971-01-01");
        assert_eq!(date_folder(Some("2026-13-01T00:00:00"), Some(modified), "x"), "1971-01-01");
        assert_eq!(date_folder(None, None, "2030-01-01"), "2030-01-01");
    }

    #[test]
    fn iso_date_handles_leap_days() {
        assert_eq!(iso_date(0), "1970-01-01");
        assert_eq!(iso_date(1_709_164_800), "2024-02-29");
    }

    #[test]
    fn common_dir_needs_one_folder_inside_the_root() {
        let root = Path::new("/lib");
        let p = |s: &str| PathBuf::from(s);
        assert_eq!(common_library_dir(root, &[p("/lib/d/a.jpg"), p("/lib/d/b.jpg")]).as_deref(), Some("d"));
        assert_eq!(common_library_dir(root, &[p("/lib/d/a.jpg"), p("/lib/e/b.jpg")]), None);
        assert_eq!(common_library_dir(root, &[p("/lib/d/a.jpg"), p("/x/b.jpg")]), None);
        assert_eq!(common_library_dir(root, &[]), None);
    }
}
