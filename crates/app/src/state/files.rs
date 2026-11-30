//! File operations on the library: rename, move, copy, remove from the
//! library, move to the system trash, locate missing files and synchronize.
//!
//! The engine does the work (`ImageEngine::manage_files`); this module runs it
//! off the UI thread, then refreshes the image list, the folder tree and the
//! selection from what the engine reports.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use aurora_engine::*;
use gpui_kit::{AppContext as _, Context, PathPromptOptions};

use super::collections::flatten;
use super::{AppState, CollNode, Edit};
use crate::i18n::t;

/// Whether this build can send files to the system trash. The engine only
/// implements it on Windows; elsewhere the action is disabled, never turned
/// into a permanent delete.
pub const fn system_trash_supported() -> bool {
    cfg!(windows)
}

/// Why file actions are unavailable for this engine, or `None` when they work.
pub fn unsupported_reason(root: Option<&Path>) -> Option<&'static str> {
    root.is_none().then(|| t("This library does not support file operations", "此图库不支持文件操作"))
}

/// Checks a single file name typed by the user. Mirrors the engine's rules
/// closely enough to explain the mistake before a round trip.
pub fn validate_file_name(name: &str) -> Result<(), &'static str> {
    if name.trim().is_empty() {
        return Err(t("The name is empty", "名称不能为空"));
    }
    if name != name.trim() || name.ends_with('.') {
        return Err(t("The name cannot start or end with a space, or end with a dot", "名称不能以空格开头或结尾，也不能以点结尾"));
    }
    if name == "." || name == ".." || name.chars().any(|c| c < ' ' || "<>:\"/\\|?*".contains(c)) {
        return Err(t("The name contains characters that are not allowed", "名称含有不允许的字符"));
    }
    if name.encode_utf16().count() > 255 {
        return Err(t("The name is too long", "名称过长"));
    }
    Ok(())
}

/// Expands a batch rename pattern for one file. `{name}` is the original stem,
/// `{n}` the 1-based position padded to three digits; the extension is kept.
pub fn expand_rename(pattern: &str, stem: &str, ext: Option<&str>, index: usize) -> String {
    let base = pattern.replace("{name}", stem).replace("{n}", &format!("{:03}", index + 1));
    match ext {
        Some(e) if !e.is_empty() => format!("{base}.{e}"),
        _ => base,
    }
}

/// Keeps the ids that still exist.
pub fn prune_ids(ids: &BTreeSet<ImageId>, alive: &HashSet<ImageId>) -> BTreeSet<ImageId> {
    ids.iter().copied().filter(|id| alive.contains(id)).collect()
}

/// Absolute directory of a folder node. The engine names a folder by its path
/// relative to the library root, and the root itself by its full path.
pub fn folder_dir(root: &Path, node_name: &str) -> PathBuf {
    let named = Path::new(node_name);
    if named.is_absolute() { named.to_path_buf() } else { root.join(node_name) }
}

/// How long a file-existence answer is trusted. Checking every visible
/// thumbnail on every frame would hit the disk (or a dead network share) far
/// too often, so answers are cached per path and re-checked at most this often.
const OFFLINE_TTL: Duration = Duration::from_secs(5);

static OFFLINE: LazyLock<Mutex<HashMap<PathBuf, (Instant, bool)>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// True when the image file is missing from disk (cached, see [`OFFLINE_TTL`]).
pub fn is_offline(path: &Path) -> bool {
    let now = Instant::now();
    if let Ok(cache) = OFFLINE.lock()
        && let Some((at, offline)) = cache.get(path)
        && now.duration_since(*at) < OFFLINE_TTL
    {
        return *offline;
    }
    let offline = !path.exists();
    if let Ok(mut cache) = OFFLINE.lock() {
        cache.insert(path.to_path_buf(), (now, offline));
    }
    offline
}

/// Forgets every cached answer, after an action that may have changed files.
fn clear_offline_cache() {
    if let Ok(mut cache) = OFFLINE.lock() {
        cache.clear();
    }
}

/// What a finished engine action hands back to the UI thread.
struct Outcome {
    images: Vec<ImageInfo>,
    /// Adjustments of images that were not in the list before (copies).
    fresh: Vec<(ImageId, AdjustmentSet)>,
}

impl AppState {
    /// The library root when file actions work, else why they do not.
    fn file_root(&mut self, cx: &mut Context<Self>) -> Option<PathBuf> {
        let root = self.engine.library_root();
        if let Some(reason) = unsupported_reason(root.as_deref()) {
            self.notify(reason, cx);
            return None;
        }
        root
    }

    /// True when the library supports file actions (for menu enabling).
    pub fn supports_file_actions(&self) -> bool {
        self.engine.library_root().is_some()
    }

    /// The folder a collection node stands for, if it is a folder.
    pub fn folder_path(&self, node: &CollNode) -> Option<PathBuf> {
        if node.kind != CollectionKind::Folder {
            return None;
        }
        let root = self.engine.library_root()?;
        Some(folder_dir(&root, &node.name))
    }

    /// Makes `id` the selection unless it already belongs to it, so a context
    /// menu on an unselected thumbnail acts on that thumbnail.
    pub fn ensure_selected(&mut self, id: ImageId, cx: &mut Context<Self>) {
        if !self.library.is_selected(id) {
            self.select(id, false, false, cx);
        }
    }

    fn selection_list(&self) -> Vec<ImageId> {
        self.library.selection.iter().copied().collect()
    }

    /// Runs one engine action in the background and applies the result.
    fn run_file_action(&mut self, action: LibraryAction, done: String, cx: &mut Context<Self>) {
        if self.file_root(cx).is_none() {
            return;
        }
        let engine = self.engine.clone();
        let known: HashSet<ImageId> = self.library.images.iter().map(|i| i.id).collect();
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_spawn(async move {
                    // Edits still queued for the old path must land before the file moves.
                    let _ = engine.flush_pending_saves(Duration::from_secs(2));
                    engine.manage_files(action)?;
                    // Some actions return only the images they touched; the
                    // full list is always what the UI needs.
                    let images = engine.images();
                    let fresh_ids: Vec<ImageId> =
                        images.iter().filter(|i| !known.contains(&i.id) && i.has_adjustments).map(|i| i.id).collect();
                    let fresh = if fresh_ids.is_empty() { Vec::new() } else { engine.load_adjustments_batch(&fresh_ids) };
                    anyhow::Ok(Outcome { images, fresh })
                })
                .await;
            this.update(cx, |this, cx| match result {
                Ok(outcome) => {
                    this.apply_file_outcome(outcome, cx);
                    this.notify(done, cx);
                }
                Err(err) => {
                    log::warn!("file action: {err:#}");
                    this.notify(format!("{}: {err}", t("File operation failed", "文件操作失败")), cx);
                }
            })
            .ok();
        })
        .detach();
    }

    fn apply_file_outcome(&mut self, outcome: Outcome, cx: &mut Context<Self>) {
        let Outcome { images, fresh } = outcome;
        let old: HashSet<ImageId> = self.library.images.iter().map(|i| i.id).collect();
        let alive: HashSet<ImageId> = images.iter().map(|i| i.id).collect();
        let added: Vec<ImageId> = images.iter().map(|i| i.id).filter(|id| !old.contains(id)).collect();
        for (id, adj) in fresh {
            self.editor.edits.entry(id).or_insert_with(|| Edit { adj, ..Edit::default() });
        }
        for id in old.iter().filter(|id| !alive.contains(id)) {
            self.editor.edits.remove(id);
            self.thumb_failed.remove(id);
            if let Some(img) = self.preview_state.thumbs.remove(id) {
                cx.drop_image(img, None);
            }
            self.preview_state.thumbs_version = self.preview_state.thumbs_version.wrapping_add(1);
        }
        let lib = &mut self.library;
        lib.images = images;
        lib.selection = prune_ids(&lib.selection, &alive);
        lib.recent_imports = prune_ids(&lib.recent_imports, &alive);
        lib.recent_captures = prune_ids(&lib.recent_captures, &alive);
        lib.trash = prune_ids(&lib.trash, &alive);
        lib.trash_rev = lib.trash_rev.wrapping_add(1);
        lib.custom_order.retain(|id| alive.contains(id));
        for stack in &mut lib.stacks {
            stack.ids.retain(|id| alive.contains(id));
        }
        lib.stacks.retain(|s| s.ids.len() > 1);
        lib.open_stacks.retain(|id| alive.contains(id));
        lib.annotations.retain(|id, _| alive.contains(id));
        lib.files_rev += 1;

        let user_nodes: Vec<CollNode> = self.nodes.iter().filter(|n| n.user).cloned().collect();
        let mut nodes = flatten(self.engine.as_ref(), &self.engine.collections());
        nodes.extend(user_nodes);
        self.nodes = nodes;
        clear_offline_cache();

        // Folder ids are positional, so the browsed folder may be gone.
        let active = self.library.active_collection;
        if self.node(active).is_none() {
            self.set_active_collection(1, cx);
        }
        if self.library.current.is_some_and(|c| !alive.contains(&c)) {
            self.library.current = None;
            let next = self.library.selection.iter().next().copied().or_else(|| self.visible_images().first().map(|i| i.id));
            if let Some(next) = next {
                self.select(next, false, false, cx);
            }
        }
        if !added.is_empty() {
            self.queue_thumbs(added, cx);
        }
        cx.notify();
    }

    /// Renames one image's file. `name` includes the extension.
    pub fn rename_image(&mut self, id: ImageId, name: String, cx: &mut Context<Self>) {
        if let Err(reason) = validate_file_name(&name) {
            self.notify(format!("{}: {reason}", t("Rename failed", "重命名失败")), cx);
            return;
        }
        let done = format!("{} {name}", t("Renamed to", "已重命名为"));
        self.run_file_action(LibraryAction::Rename { image: id, name }, done, cx);
    }

    /// Renames the selection with a pattern (see [`expand_rename`]), in the
    /// order of the visible list. A pattern without `{n}` and `{name}` would
    /// give every file one name, so it is rejected for more than one file.
    pub fn rename_selection(&mut self, pattern: String, cx: &mut Context<Self>) {
        let selected = self.library.selection.clone();
        let ordered: Vec<&ImageInfo> = self.visible_images().into_iter().filter(|i| selected.contains(&i.id)).collect();
        if ordered.is_empty() {
            return;
        }
        if ordered.len() > 1 && !pattern.contains("{n}") && !pattern.contains("{name}") {
            self.notify(t("Use {n} or {name} in the pattern so each file gets its own name", "模式中请包含 {n} 或 {name}，使每个文件名唯一"), cx);
            return;
        }
        let mut names = Vec::new();
        for (index, info) in ordered.iter().enumerate() {
            let path = Path::new(&info.file_name);
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or(&info.file_name);
            let ext = path.extension().and_then(|s| s.to_str());
            let name = expand_rename(&pattern, stem, ext, index);
            if let Err(reason) = validate_file_name(&name) {
                self.notify(format!("{} ({name}): {reason}", t("Rename failed", "重命名失败")), cx);
                return;
            }
            names.push((info.id, name));
        }
        let done = format!("{} {} {}", t("Renamed", "已重命名"), names.len(), t("files", "个文件"));
        self.run_file_action(LibraryAction::RenameMany { names }, done, cx);
    }

    pub fn move_selection_to(&mut self, destination: PathBuf, cx: &mut Context<Self>) {
        let images = self.selection_list();
        if images.is_empty() {
            return;
        }
        let done = format!("{} {} {} {}", t("Moved", "已移动"), images.len(), t("images to", "张图像到"), destination.display());
        self.run_file_action(LibraryAction::Move { images, destination }, done, cx);
    }

    pub fn copy_selection_to(&mut self, destination: PathBuf, cx: &mut Context<Self>) {
        let images = self.selection_list();
        if images.is_empty() {
            return;
        }
        let done = format!("{} {} {} {}", t("Copied", "已复制"), images.len(), t("images to", "张图像到"), destination.display());
        self.run_file_action(LibraryAction::Copy { images, destination }, done, cx);
    }

    /// Sends the selected originals (and sidecars) to the system trash. Never
    /// permanent; on platforms without trash support nothing happens.
    pub fn delete_selection_to_system_trash(&mut self, cx: &mut Context<Self>) {
        if !system_trash_supported() {
            self.notify(t("Moving to the system trash is not supported on this platform yet", "此平台暂不支持移入系统回收站"), cx);
            return;
        }
        let images = self.selection_list();
        if images.is_empty() {
            return;
        }
        let done = format!("{} {} {}", t("Moved", "已将"), images.len(), t("images to the system trash", "张图像移入系统回收站"));
        self.run_file_action(LibraryAction::Delete { images, permanent: false }, done, cx);
    }

    /// Removes the selection from the library; the files stay on disk.
    pub fn forget_selection(&mut self, cx: &mut Context<Self>) {
        let images = self.selection_list();
        if images.is_empty() {
            return;
        }
        let done = format!("{} {} {}", t("Removed", "已从图库移除"), images.len(), t("images from the library (files kept)", "张图像（文件保留）"));
        self.run_file_action(LibraryAction::Forget { images }, done, cx);
    }

    pub fn locate_image(&mut self, id: ImageId, new_path: PathBuf, cx: &mut Context<Self>) {
        let done = t("File located", "已重新定位文件").to_string();
        self.run_file_action(LibraryAction::LocateImage { image: id, to: new_path }, done, cx);
    }

    pub fn locate_folder(&mut self, from: PathBuf, to: PathBuf, cx: &mut Context<Self>) {
        let done = t("Folder located", "已重新定位文件夹").to_string();
        self.run_file_action(LibraryAction::Locate { from, to }, done, cx);
    }

    pub fn synchronize_folder(&mut self, folder: PathBuf, recursive: bool, cx: &mut Context<Self>) {
        let done = t("Folder synchronized", "文件夹已同步").to_string();
        self.run_file_action(LibraryAction::Synchronize { folder, recursive }, done, cx);
    }

    pub fn create_folder(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let done = t(
            "Folder created (it appears in the tree once it holds images)",
            "文件夹已创建（放入图像后才会出现在目录树中）",
        )
        .to_string();
        self.run_file_action(LibraryAction::CreateFolder { path }, done, cx);
    }

    /// Opens the system picker, then calls `then` with the chosen path.
    fn pick_path(
        &mut self,
        directories: bool,
        cx: &mut Context<Self>,
        then: impl FnOnce(&mut AppState, PathBuf, &mut Context<AppState>) + 'static,
    ) {
        if self.file_root(cx).is_none() {
            return;
        }
        let rx = cx.prompt_for_paths(PathPromptOptions { files: !directories, directories, multiple: false, prompt: None });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = rx.await
                && let Some(path) = paths.into_iter().next()
            {
                this.update(cx, |this, cx| then(this, path, cx)).ok();
            }
        })
        .detach();
    }

    pub fn pick_and_move_selection(&mut self, cx: &mut Context<Self>) {
        self.pick_path(true, cx, |s, dir, cx| s.move_selection_to(dir, cx));
    }

    pub fn pick_and_copy_selection(&mut self, cx: &mut Context<Self>) {
        self.pick_path(true, cx, |s, dir, cx| s.copy_selection_to(dir, cx));
    }

    pub fn pick_and_locate_image(&mut self, id: ImageId, cx: &mut Context<Self>) {
        self.pick_path(false, cx, move |s, file, cx| s.locate_image(id, file, cx));
    }

    pub fn pick_and_locate_folder(&mut self, from: PathBuf, cx: &mut Context<Self>) {
        self.pick_path(true, cx, move |s, dir, cx| s.locate_folder(from, dir, cx));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_validated() {
        assert!(validate_file_name("IMG_0001.CR3").is_ok());
        assert!(validate_file_name("").is_err());
        assert!(validate_file_name("  ").is_err());
        assert!(validate_file_name("a/b.jpg").is_err());
        assert!(validate_file_name("a:b").is_err());
        assert!(validate_file_name("..").is_err());
        assert!(validate_file_name("trailing.").is_err());
        assert!(validate_file_name(" lead.jpg").is_err());
        assert!(validate_file_name(&"x".repeat(256)).is_err());
    }

    #[test]
    fn rename_pattern_keeps_extension() {
        assert_eq!(expand_rename("{name}_edit", "IMG_1", Some("jpg"), 0), "IMG_1_edit.jpg");
        assert_eq!(expand_rename("shoot-{n}", "IMG_1", Some("CR3"), 11), "shoot-012.CR3");
        assert_eq!(expand_rename("plain", "IMG_1", None, 0), "plain");
    }

    #[test]
    fn pruning_drops_missing_ids() {
        let ids: BTreeSet<ImageId> = [1, 2, 3].into_iter().map(ImageId).collect();
        let alive: HashSet<ImageId> = [2, 3, 9].into_iter().map(ImageId).collect();
        let kept = prune_ids(&ids, &alive);
        assert_eq!(kept.into_iter().map(|i| i.0).collect::<Vec<_>>(), vec![2, 3]);
    }

    #[test]
    fn folder_names_resolve_against_the_root() {
        let root = std::env::temp_dir().join("lib-root");
        assert_eq!(folder_dir(&root, "2024/shoot"), root.join("2024/shoot"));
        assert_eq!(folder_dir(&root, &root.display().to_string()), root);
    }

    #[test]
    fn offline_answers_are_cached() {
        let missing = std::env::temp_dir().join("aurora-offline-test-missing-file");
        assert!(is_offline(&missing));
        assert!(!is_offline(&std::env::temp_dir()));
    }

    #[test]
    fn missing_root_disables_actions() {
        assert!(unsupported_reason(None).is_some());
        assert!(unsupported_reason(Some(Path::new("/x"))).is_none());
    }
}
