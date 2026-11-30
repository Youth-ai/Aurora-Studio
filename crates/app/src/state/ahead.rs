//! Actions whose interface is built ahead of the engine (`crate::planned`):
//! importing Capture One styles, merging HDR and panoramas, cancelling an
//! export. Each runs off the UI thread and reports what happened, including
//! "not connected yet" while the engine lacks the call.

use std::path::PathBuf;

use gpui_kit::{AppContext as _, Context};
use aurora_engine::{ImageId, JobStatus, StyleImportErrorKind};

use super::{AppState, Edit};
use crate::i18n::t;
use crate::planned::{self, HdrOptions, PanoramaOptions};

/// Which merge the dialog runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MergeKind {
    Hdr,
    Panorama,
}

impl MergeKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Hdr => t("Merge to HDR", "合并为 HDR"),
            Self::Panorama => t("Merge to Panorama", "合并为全景"),
        }
    }
}

impl AppState {
    /// Reads Capture One `.costyle` / `.copreset` and Lightroom `.xmp` files into the styles list.
    pub fn import_styles(&mut self, paths: Vec<PathBuf>, cx: &mut Context<Self>) {
        if paths.is_empty() {
            return;
        }
        let engine = self.engine.clone();
        cx.spawn(async move |this, cx| {
            let results = cx
                .background_spawn(async move {
                    paths
                        .into_iter()
                        .map(|p| {
                            let res = planned::import_style(engine.as_ref(), &p);
                            (p, res)
                        })
                        .collect::<Vec<_>>()
                })
                .await;
            this.update(cx, |this, cx| this.finish_style_imports(results, cx)).ok();
        })
        .detach();
    }

    /// Recursively scans `dir` for `.xmp`, `.costyle`, and `.copreset` files and imports them.
    pub fn import_style_folder(&mut self, dir: PathBuf, cx: &mut Context<Self>) {
        let engine = self.engine.clone();
        cx.spawn(async move |this, cx| {
            let results = cx
                .background_spawn(async move {
                    let mut paths = Vec::new();
                    collect_style_files(&dir, &mut paths);
                    paths.sort();
                    paths
                        .into_iter()
                        .map(|p| {
                            let res = planned::import_style(engine.as_ref(), &p);
                            (p, res)
                        })
                        .collect::<Vec<_>>()
                })
                .await;
            this.update(cx, |this, cx| {
                if results.is_empty() {
                    this.notify(
                        t("No .xmp, .costyle, or .copreset files found in folder", "文件夹中未找到 .xmp / .costyle / .copreset 文件"),
                        cx,
                    );
                    return;
                }
                this.finish_style_imports(results, cx);
            })
            .ok();
        })
        .detach();
    }

    /// Re-scans the dedicated presets directories (`bundled_presets_dir()` and `presets_dir()`) and reloads presets.
    pub fn reload_presets_dir(&mut self, cx: &mut Context<Self>) {
        let Some(dir) = super::settings::presets_dir() else { return };
        let bundled = super::settings::bundled_presets_dir();
        let _ = std::fs::create_dir_all(&dir);
        let engine = self.engine.clone();
        let saved_paths = self.prefs.settings.imported_styles.clone();
        cx.spawn(async move |this, cx| {
            let (base_styles, extra_styles, dir_count) = cx
                .background_spawn(async move {
                    let mut dir_files = Vec::new();
                    if let Some(b) = bundled {
                        collect_style_files(&b, &mut dir_files);
                    }
                    let mut user_files = Vec::new();
                    collect_style_files(&dir, &mut user_files);
                    user_files.sort();
                    dir_files.extend(user_files);
                    let dir_count = dir_files.len();
                    let base = engine.styles();
                    let mut extra = Vec::new();
                    for p in dir_files.iter().chain(saved_paths.iter()) {
                        if let Ok(style) = planned::import_style(engine.as_ref(), p) {
                            extra.push(style);
                        }
                    }
                    (base, extra, dir_count)
                })
                .await;
            this.update(cx, |this, cx| {
                this.styles = base_styles;
                let mut loaded = 0usize;
                for style in extra_styles {
                    this.styles.retain(|s| !(s.group == style.group && s.name == style.name));
                    this.styles.push(style);
                    loaded += 1;
                }
                this.notify(
                    format!(
                        "{} ({dir_count} {}, {loaded} {})",
                        t("Presets reloaded", "已刷新预设目录"),
                        t("files", "个文件"),
                        t("loaded", "个已加载"),
                    ),
                    cx,
                );
            })
            .ok();
        })
        .detach();
    }

    fn finish_style_imports(
        &mut self,
        results: Vec<(PathBuf, anyhow::Result<aurora_engine::StyleInfo>)>,
        cx: &mut Context<Self>,
    ) {
        let mut added = 0;
        let mut first_err = None;
        for (path, r) in results {
            match r {
                Ok(style) => {
                    self.styles.retain(|s| !(s.group == style.group && s.name == style.name));
                    self.styles.push(style);
                    if !self.prefs.settings.imported_styles.contains(&path) {
                        self.prefs.settings.imported_styles.push(path);
                    }
                    added += 1;
                }
                Err(err) => {
                    log::warn!("style import: {err:#}");
                    let reason = match StyleImportErrorKind::of(&err) {
                        StyleImportErrorKind::NotAStyle => t(
                            "the file is not a Capture One style or Lightroom .xmp preset",
                            "文件不是 Capture One 风格或 Lightroom .xmp 预设",
                        ),
                        StyleImportErrorKind::Io => t("the file could not be read", "文件无法读取"),
                        StyleImportErrorKind::Unsupported => {
                            t("the style uses unsupported settings", "该风格包含不支持的设置")
                        }
                        StyleImportErrorKind::Other => t("see the log for details", "详情见日志"),
                    };
                    first_err.get_or_insert(reason.to_string());
                }
            }
        }
        if added > 0 {
            self.prefs.settings.save();
        }
        let msg = match first_err {
            Some(err) if added == 0 => format!("{}: {err}", t("Style import failed", "风格导入失败")),
            Some(err) => format!("{} {added} · {err}", t("Imported", "已导入")),
            None => format!("{} {added} {}", t("Imported", "已导入"), t("styles", "个风格")),
        };
        self.notify(msg, cx);
    }

    /// Merges the selected images into one new image, cataloged next to them.
    pub fn merge_selection(&mut self, kind: MergeKind, hdr: HdrOptions, pano: PanoramaOptions, cx: &mut Context<Self>) {
        let ids: Vec<ImageId> = self.library.images.iter().map(|i| i.id).filter(|id| self.library.selection.contains(id)).collect();
        if ids.len() < 2 {
            self.notify(t("Select at least two images to merge", "请至少选择两张图像进行合并"), cx);
            return;
        }
        let engine = self.engine.clone();
        self.notify(format!("{} · {} {}", kind.label(), ids.len(), t("images…", "张…")), cx);
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_spawn(async move {
                    match kind {
                        MergeKind::Hdr => planned::merge_hdr(engine.as_ref(), &ids, &hdr),
                        MergeKind::Panorama => planned::merge_panorama(engine.as_ref(), &ids, &pano),
                    }
                })
                .await;
            this.update(cx, |this, cx| match result {
                Ok(info) => {
                    let id = info.id;
                    this.editor.edits.insert(id, Edit::default());
                    this.insert_library_image(info, None);
                    this.queue_thumbs(vec![id], cx);
                    this.select(id, false, false, cx);
                    this.notify(format!("{} · {}", kind.label(), t("done", "完成")), cx);
                }
                Err(err) => this.notify(format!("{}: {err}", kind.label()), cx),
            })
            .ok();
        })
        .detach();
    }

    pub fn cancel_job(&mut self, job: u64, cx: &mut Context<Self>) {
        match planned::cancel_job(self.engine.as_ref(), job) {
            Ok(()) => {
                self.tasks.finish_job(job, JobStatus::Failed { message: t("Cancelled", "已取消").into() });
                cx.notify();
            }
            Err(err) => self.notify(err.to_string(), cx),
        }
    }
}

pub(crate) fn collect_style_files(dir: &std::path::Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == "__MACOSX" || name_str.starts_with("._") {
            continue;
        }
        if path.is_dir() {
            collect_style_files(&path, out);
        } else if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            if ext.eq_ignore_ascii_case("xmp")
                || ext.eq_ignore_ascii_case("costyle")
                || ext.eq_ignore_ascii_case("copreset")
            {
                out.push(path);
            }
        }
    }
}
