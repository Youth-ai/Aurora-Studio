//! Library tab: collections, filters and catalog information.

use gpui_kit::assets::IconName;
use gpui_kit::base::MotionReveal;
use gpui_kit::component::{
    Disableable as _, Icon, Sizable as _,
    button::{Button, ButtonVariants as _},
    menu::{ContextMenuExt as _, DropdownMenu as _, PopupMenuItem},
    h_flex, v_flex,
};
use gpui_kit::{
    AnyElement, App, Entity, InteractiveElement, IntoElement, ParentElement, SharedString, StatefulInteractiveElement,
    Styled, Window, div, prelude::FluentBuilder as _, px, radians,
};
use aurora_engine::*;

use crate::i18n::t;
use crate::motion;
use crate::state::{AppState, CollNode, LibraryOrigin, LibraryType};
use crate::ui::collections::{DraggedImages, rename, smart_rules};
use crate::theme::{hex, pal};
use crate::widgets::*;

/// One panel of this tab by id, for the Quick and user tabs.
pub fn panel(id: &str, state: &Entity<AppState>, window: &mut Window, cx: &mut App) -> Option<AnyElement> {
    match id {
        "collections" => Some(collections_panel(state, window, cx).into_any_element()),
        "filters" => Some(filters_panel(state, window, cx).into_any_element()),
        "catalog" => Some(catalog_panel(state, cx).into_any_element()),
        _ => None,
    }
}

pub fn render(state: &Entity<AppState>, window: &mut Window, cx: &mut App) -> AnyElement {
    PanelStack::new(state)
        .panel("collections", collections_panel(state, window, cx))
        .panel("filters", filters_panel(state, window, cx))
        .panel("catalog", catalog_panel(state, cx))
        .render(cx)
}

fn kind_icon(k: CollectionKind) -> IconName {
    match k {
        CollectionKind::AllImages => IconName::Images,
        CollectionKind::RecentImports => IconName::ImageDown,
        CollectionKind::RecentCaptures => IconName::Camera,
        CollectionKind::Trash => IconName::Trash,
        CollectionKind::Folder => IconName::Folder,
        CollectionKind::Album => IconName::BookImage,
        CollectionKind::SmartAlbum => IconName::Sparkles,
        CollectionKind::Project => IconName::Briefcase,
        CollectionKind::Group => IconName::FolderTree,
    }
}

fn node(state: &Entity<AppState>, c: &CollNode, depth: usize, window: &mut Window, cx: &mut App) -> AnyElement {
    let p = pal(cx).clone();
    let s = state.read(cx);
    let active = s.library.active_collection == c.id;
    let count = s.collection_count(c.id);
    let children: Vec<CollNode> = s.child_nodes(Some(c.id)).into_iter().cloned().collect();
    let has_children = !children.is_empty();
    let selection: Vec<ImageId> = s.library.selection.iter().copied().collect();
    let open_state = window.use_keyed_state(SharedString::from(format!("coll-open-{}", c.id)), cx, |_, _| true);
    let open = *open_state.read(cx);
    let progress = motion::toggle(motion::key(format!("coll-{}", c.id), "open"), open, motion::PANEL, window, cx);
    let st = state.clone();
    let id = c.id;
    let kind = c.kind;
    let user = c.user;
    let name: SharedString = if c.user { c.name.clone() } else { crate::i18n::builtin(&c.name) }.into();
    let toggle = open_state.clone();
    let st_menu = state.clone();
    let menu_name = c.name.clone();
    // A folder is shown in the file manager by one of its images, since the
    // collection tree only knows folder names.
    let reveal_target: Option<std::path::PathBuf> = (kind == CollectionKind::Folder)
        .then(|| {
            let members = c.members.as_ref()?;
            state.read(cx).library.images.iter().find(|i| members.contains(&i.id)).map(|i| i.path.clone())
        })
        .flatten();
    // The folder on disk and whether it is gone, for the file actions below.
    let folder_dir: Option<std::path::PathBuf> = state.read(cx).folder_path(c);
    let folder_missing = folder_dir.as_deref().is_some_and(crate::state::files::is_offline);
    let files_ok = state.read(cx).supports_file_actions();
    let row = h_flex()
        .id(SharedString::from(format!("coll-{}", c.id)))
        .h(px(26.0))
        .mx_2()
        .pl(px(8.0 + depth as f32 * 14.0))
        .pr_2()
        .gap_1p5()
        .rounded(px(5.0))
        .cursor_pointer()
        .when(active, |d| d.bg(p.accent_soft))
        .hover(|d| d.bg(p.hover))
        .when(kind == CollectionKind::Album, |d| {
            let st = state.clone();
            d.drag_over::<DraggedImages>(move |style, _, _, cx| style.bg(pal(cx).accent.opacity(0.35)))
                .on_drop(move |drag: &DraggedImages, _, cx| st.update(cx, |s, cx| s.add_to_album(id, &drag.0, cx)))
        })
        .on_click({
            let name = name.clone();
            move |e: &gpui_kit::ClickEvent, window, cx| {
                if e.click_count() >= 2 && user {
                    rename(&st, id, name.to_string(), window, cx);
                    return;
                }
                st.update(cx, |s, cx| s.set_active_collection(id, cx))
            }
        })
        .child(
            div()
                .id(SharedString::from(format!("coll-chev-{}", c.id)))
                .size(px(14.0))
                .flex()
                .items_center()
                .justify_center()
                .when(has_children, |d| {
                    d.child(Icon::new(IconName::ChevronRight).xsmall().text_color(p.text_subtle).rotate(radians(std::f32::consts::FRAC_PI_2 * progress)))
                        .on_click(move |_, _, cx| {
                            cx.stop_propagation();
                            toggle.update(cx, |o, cx| {
                                *o = !*o;
                                cx.notify();
                            })
                        })
                }),
        )
        .child(Icon::new(kind_icon(kind)).xsmall().text_color(if active { p.accent } else { p.text_muted }))
        .child(div().flex_1().text_xs().text_color(if active { p.text } else { p.text_muted }).overflow_hidden().whitespace_nowrap().text_ellipsis().child(name))
        .child(div().text_xs().text_color(p.text_subtle).child(format!("{count}")))
        .context_menu(move |mut menu, _, _| {
            let st = st_menu.clone();
            let container = matches!(kind, CollectionKind::Project | CollectionKind::Group);
            if container {
                for (k, label) in [
                    (CollectionKind::Album, t("New Album inside", "在其中新建相册")),
                    (CollectionKind::SmartAlbum, t("New Smart Album inside", "在其中新建智能相册")),
                    (CollectionKind::Project, t("New Project inside", "在其中新建项目")),
                    (CollectionKind::Group, t("New Group inside", "在其中新建组")),
                ] {
                    if k == CollectionKind::Project && kind == CollectionKind::Project {
                        continue;
                    }
                    let st = st.clone();
                    menu = menu.item(PopupMenuItem::new(label).on_click(move |_, _, cx| {
                        st.update(cx, |s, cx| {
                            s.create_collection(Some(id), k, None, cx);
                        })
                    }));
                }
                menu = menu.separator();
            }
            if kind == CollectionKind::Album {
                let (a, b) = (st.clone(), st.clone());
                let sel = selection.clone();
                let sel2 = selection.clone();
                menu = menu
                    .item(PopupMenuItem::new(format!("{} ({})", t("Add selected images", "加入所选图像"), sel.len())).on_click(move |_, _, cx| a.update(cx, |s, cx| s.add_to_album(id, &sel, cx))))
                    .item(PopupMenuItem::new(t("Remove selected images", "移出所选图像")).on_click(move |_, _, cx| b.update(cx, |s, cx| s.remove_from_album(id, &sel2, cx))))
                    .separator();
            }
            if kind == CollectionKind::SmartAlbum {
                let st = st.clone();
                menu = menu.item(PopupMenuItem::new(t("Edit rules…", "编辑规则…")).on_click(move |_, window, cx| smart_rules(&st, id, window, cx))).separator();
            }
            if kind == CollectionKind::Trash {
                let st = st.clone();
                menu = menu.item(PopupMenuItem::new(t("Empty Trash", "清空废纸篓")).on_click(move |_, _, cx| st.update(cx, |s, cx| s.empty_trash(cx))));
            }
            if user {
                let (a, b) = (st.clone(), st.clone());
                let n = menu_name.clone();
                menu = menu
                    .item(PopupMenuItem::new(t("Rename…", "重命名…")).on_click(move |_, window, cx| rename(&a, id, n.clone(), window, cx)))
                    .item(PopupMenuItem::new(t("Delete", "删除")).on_click(move |_, _, cx| b.update(cx, |s, cx| s.delete_collection(id, cx))));
            }
            if kind == CollectionKind::Folder {
                let target = reveal_target.clone();
                menu = menu.item(
                    PopupMenuItem::new(reveal_label())
                        .disabled(target.is_none())
                        .on_click(move |_, _, _| {
                            if let Some(path) = &target {
                                reveal(path);
                            }
                        }),
                );
                let (a, b, d) = (st.clone(), st.clone(), st.clone());
                let (dir_sync, dir_new, dir_loc) = (folder_dir.clone(), folder_dir.clone(), folder_dir.clone());
                menu = menu
                    .separator()
                    .item(PopupMenuItem::new(t("Synchronize Folder", "同步文件夹")).disabled(!files_ok || dir_sync.is_none() || folder_missing).on_click(move |_, _, cx| {
                        if let Some(dir) = dir_sync.clone() {
                            a.update(cx, |s, cx| s.synchronize_folder(dir, true, cx));
                        }
                    }))
                    .item(PopupMenuItem::new(t("New Subfolder…", "新建子文件夹…")).disabled(!files_ok || dir_new.is_none() || folder_missing).on_click(move |_, window, cx| {
                        if let Some(dir) = dir_new.clone() {
                            crate::ui::file_dialogs::new_folder(&b, dir, window, cx);
                        }
                    }))
                    .item(
                        PopupMenuItem::new(if folder_missing { t("Locate Folder…", "重新定位文件夹…") } else { t("Locate Folder… (folder is present)", "重新定位文件夹…（文件夹存在）") })
                            .disabled(!files_ok || !folder_missing)
                            .on_click(move |_, _, cx| {
                                if let Some(dir) = dir_loc.clone() {
                                    d.update(cx, |s, cx| s.pick_and_locate_folder(dir, cx));
                                }
                            }),
                    );
            }
            menu
        });

    let mut col = v_flex().w_full().child(row);
    if has_children {
        let kids: Vec<AnyElement> = children.iter().map(|ch| node(state, ch, depth + 1, window, cx)).collect();
        col = col.child(MotionReveal::new(SharedString::from(format!("coll-reveal-{}", c.id)), progress, v_flex().w_full().children(kids).into_any_element()));
    }
    col.into_any_element()
}

fn collections_panel(state: &Entity<AppState>, window: &mut Window, cx: &mut App) -> impl IntoElement + use<> {
    let roots: Vec<CollNode> = state.read(cx).child_nodes(None).into_iter().cloned().collect();
    let p = pal(cx).clone();
    let is_catalog = |c: &CollNode| {
        matches!(c.kind, CollectionKind::AllImages | CollectionKind::RecentImports | CollectionKind::RecentCaptures | CollectionKind::Trash)
    };
    let section = |label: &'static str| div().px_3().pt_2().pb_1().text_xs().text_color(p.text_subtle).child(label);
    let builtin_title = match state.read(cx).library_type().map(|(k, _)| k) {
        Some(LibraryType::Session) => t("Session Collections", "会话集合"),
        Some(LibraryType::Folder) => t("Folder Collections", "文件夹集合"),
        _ => t("Catalog Collections", "目录集合"),
    };
    let catalog: Vec<AnyElement> = roots.iter().filter(|c| is_catalog(c)).map(|c| node(state, c, 0, window, cx)).collect();
    let user: Vec<AnyElement> = roots.iter().filter(|c| !is_catalog(c) && c.kind != CollectionKind::Folder).map(|c| node(state, c, 0, window, cx)).collect();
    let folders: Vec<AnyElement> = roots.iter().filter(|c| c.kind == CollectionKind::Folder).map(|c| node(state, c, 0, window, cx)).collect();
    let st_new = state.clone();
    let new_menu = Button::new("coll-new")
        .xsmall()
        .ghost()
        .icon(Icon::new(IconName::Plus))
        .dropdown_menu(move |mut menu, _, _| {
            for (k, label) in [
                (CollectionKind::Album, t("New Album", "新建相册")),
                (CollectionKind::SmartAlbum, t("New Smart Album", "新建智能相册")),
                (CollectionKind::Project, t("New Project", "新建项目")),
                (CollectionKind::Group, t("New Group", "新建组")),
            ] {
                let st = st_new.clone();
                menu = menu.item(PopupMenuItem::new(label).on_click(move |_, window, cx| {
                    let id = st.update(cx, |s, cx| s.create_collection(None, k, None, cx));
                    let name = st.read(cx).node(id).map(|n| n.name.clone()).unwrap_or_default();
                    if k == CollectionKind::SmartAlbum {
                        smart_rules(&st, id, window, cx);
                    } else {
                        rename(&st, id, name, window, cx);
                    }
                }));
            }
            menu
        });
    let switcher = library_switcher(state, cx);
    ToolPanel::new(state, "collections", t("Library", "图库"))
        .action(HeaderAction::new("import", IconName::ImageDown, t("Import images", "导入图像"), |window, cx| {
            window.dispatch_action(Box::new(crate::actions::Import), cx)
        }))
        .child(div().px_2().pb_1().child(switcher))
        .child(section(builtin_title))
        .children(catalog)
        .child(h_flex().pr_2().child(div().flex_1().child(section(t("User Collections", "用户集合")))).child(new_menu))
        .children(user)
        .child(div().px_3().py_1().text_xs().text_color(p.text_disabled).child(t("Drag thumbnails onto an album to add them · right-click for more", "将缩略图拖到相册即可加入 · 右键查看更多")))
        .child(section(t("Folders", "文件夹")))
        .children(folders)
}

/// The colour that tells the three kinds of library apart wherever they are listed.
pub(crate) fn library_tint(kind: LibraryType, cx: &App) -> gpui_kit::Hsla {
    let p = pal(cx);
    match kind {
        LibraryType::Catalog => p.accent,
        LibraryType::Session => p.success,
        LibraryType::Folder => p.text_muted,
    }
}

/// A small tag naming the library's kind: "Session", "Catalog · Capture One".
pub(crate) fn library_chip(kind: LibraryType, origin: LibraryOrigin, cx: &App) -> impl IntoElement + use<> {
    let tint = library_tint(kind, cx);
    let label = match origin.note() {
        Some(app) => format!("{} · {app}", kind.label()),
        None => kind.label().to_string(),
    };
    h_flex()
        .flex_shrink_0()
        .gap_1()
        .px_1p5()
        .h(px(18.0))
        .rounded(px(4.0))
        .bg(tint.opacity(0.16))
        .text_size(px(10.0))
        .text_color(tint)
        .child(Icon::new(kind.icon()).size(px(11.0)))
        .child(label)
}

/// Top of the Library panel: what is open (its kind, name and place) and a
/// menu that lists the recent catalogs, sessions and folders apart, with the
/// commands to make or open each kind.
fn library_switcher(state: &Entity<AppState>, cx: &mut App) -> AnyElement {
    let p = pal(cx).clone();
    let s = state.read(cx);
    let current = s.source.path().map(|p| p.to_path_buf());
    let kind = s.library_type();
    let (name, parent): (String, String) = match &current {
        Some(path) => (crate::state::open::display_name(path), path.parent().map(|d| d.display().to_string()).unwrap_or_default()),
        None => (t("Demo images", "演示图像").to_string(), t("Generated examples, nothing on disk", "程序生成的示例，不在磁盘上").to_string()),
    };
    let recent: Vec<(usize, std::path::PathBuf)> =
        s.prefs.settings.recent.iter().cloned().enumerate().filter(|(_, r)| Some(r) != current.as_ref()).take(12).collect();
    let (tile_icon, tint) = match kind {
        Some((k, _)) => (k.icon(), library_tint(k, cx)),
        None => (IconName::Sparkles, p.text_subtle),
    };
    Button::new("library-switch")
        .ghost()
        .w_full()
        .h(px(40.0))
        .tooltip(t("Switch catalog, session or folder · opens in a new window", "切换目录、会话或文件夹（在新窗口中打开）"))
        .child(
            h_flex()
                .w_full()
                .gap_2()
                .items_center()
                .child(div().size(px(26.0)).flex_shrink_0().rounded(px(6.0)).bg(tint.opacity(0.16)).flex().items_center().justify_center().child(Icon::new(tile_icon).small().text_color(tint)))
                .child(
                    v_flex()
                        .flex_1()
                        .min_w_0()
                        .items_start()
                        .child(
                            h_flex()
                                .w_full()
                                .gap_1p5()
                                .child(div().min_w_0().overflow_hidden().text_ellipsis().whitespace_nowrap().text_sm().text_color(p.text).child(name))
                                .when_some(kind, |d, (k, o)| d.child(library_chip(k, o, cx))),
                        )
                        .child(div().w_full().overflow_hidden().text_ellipsis().whitespace_nowrap().text_xs().text_color(p.text_subtle).child(parent)),
                )
                .child(Icon::new(IconName::ChevronDown).xsmall().text_color(p.text_subtle)),
        )
        .dropdown_menu(move |mut menu, _, cx| {
            menu = menu.min_w(px(300.0)).max_h(px(520.0)).scrollable(true);
            // Read each recent item's kind when the menu opens, not every frame.
            let typed: Vec<(usize, std::path::PathBuf, LibraryType, LibraryOrigin)> =
                recent.iter().map(|(i, path)| { let (k, o) = crate::state::open::classify(path); (*i, path.clone(), k, o) }).collect();
            let p = pal(cx).clone();
            for kind in LibraryType::ALL {
                let rows: Vec<_> = typed.iter().filter(|(.., k, _)| *k == kind).cloned().collect();
                if rows.is_empty() {
                    continue;
                }
                menu = menu.label(match kind {
                    LibraryType::Catalog => t("Recent catalogs", "最近的目录"),
                    LibraryType::Session => t("Recent sessions", "最近的会话"),
                    LibraryType::Folder => t("Recent folders", "最近的文件夹"),
                });
                for (i, path, k, origin) in rows {
                    let exists = path.exists();
                    let name = crate::state::open::display_name(&path);
                    let place = if exists { path.parent().map(|d| d.display().to_string()).unwrap_or_default() } else { t("Not found", "已不存在").to_string() };
                    let (text, subtle, tint) = (p.text, p.text_subtle, library_tint(k, cx));
                    let note = origin.note();
                    menu = menu.item(
                        PopupMenuItem::element(move |_, _| {
                            h_flex()
                                .gap_2()
                                .py_0p5()
                                .child(Icon::new(k.icon()).small().text_color(if exists { tint } else { subtle }))
                                .child(
                                    v_flex()
                                        .min_w_0()
                                        .child(
                                            h_flex()
                                                .gap_1p5()
                                                .child(div().text_sm().text_color(if exists { text } else { subtle }).child(name.clone()))
                                                .when_some(note, |d, n| d.child(div().text_size(px(10.0)).text_color(subtle).child(n))),
                                        )
                                        .child(div().max_w(px(260.0)).overflow_hidden().text_ellipsis().whitespace_nowrap().text_xs().text_color(subtle).child(place.clone())),
                                )
                        })
                        .disabled(!exists)
                        .on_click(move |_, window, cx| window.dispatch_action(Box::new(crate::actions::OpenRecent(i)), cx)),
                    );
                }
                menu = menu.separator();
            }
            menu.item(PopupMenuItem::new(t("New Catalog…", "新建目录…")).icon(Icon::new(IconName::Database)).on_click(|_, window, cx| {
                window.dispatch_action(Box::new(crate::actions::NewCatalog), cx)
            }))
            .item(PopupMenuItem::new(t("New Session…", "新建会话…")).icon(Icon::new(IconName::Film)).on_click(|_, window, cx| {
                window.dispatch_action(Box::new(crate::actions::NewSession), cx)
            }))
            .separator()
            .item(PopupMenuItem::new(t("Open Catalog or Session…", "打开目录或会话…")).icon(Icon::new(IconName::Library)).on_click(|_, window, cx| {
                window.dispatch_action(Box::new(crate::actions::OpenCatalog), cx)
            }))
            .item(PopupMenuItem::new(t("Open Folder…", "打开文件夹…")).icon(Icon::new(IconName::FolderOpen)).on_click(|_, window, cx| {
                window.dispatch_action(Box::new(crate::actions::OpenFolder), cx)
            }))
        })
        .into_any_element()
}

fn filters_panel(state: &Entity<AppState>, window: &mut Window, cx: &mut App) -> impl IntoElement + use<> {
    let s = state.read(cx);
    let p = pal(cx).clone();
    let f = s.filter.clone();
    let counts: Vec<usize> = (-1..=5).map(|r| s.library.images.iter().filter(|i| i.rating == r).count()).collect();
    let tag_counts: Vec<usize> = ColorTag::ALL.iter().map(|t| s.library.images.iter().filter(|i| i.color_tag == *t).count()).collect();
    let (st, st2, st3) = (state.clone(), state.clone(), state.clone());
    let search = text_field(
        "lib-search",
        f.search.clone(),
        t("Search", "搜索"),
        move |text, _, cx| {
            st3.update(cx, |s, cx| {
                s.filter.search = text;
                cx.notify();
            })
        },
        window,
        cx,
    );
    let rating_rows = (-1..=5i8).rev().map(|r| {
        let st = state.clone();
        let active = f.min_rating == r && r != -1;
        h_flex()
            .id(SharedString::from(format!("rf-{r}")))
            .h(px(22.0))
            .mx_2()
            .px_2()
            .gap_2()
            .rounded(px(4.0))
            .cursor_pointer()
            .when(active, |d| d.bg(p.accent_soft))
            .hover(|d| d.bg(p.hover))
            .on_click(move |_, _, cx| {
                st.update(cx, |s, cx| {
                    s.filter.min_rating = if s.filter.min_rating == r { -1 } else { r };
                    cx.notify();
                })
            })
            .child(match r {
                -1 => h_flex().text_color(p.text_muted).child(Icon::new(IconName::X).xsmall().text_color(p.danger)).child(div().ml_1().text_xs().child(t("Rejected", "已拒绝"))).into_any_element(),
                0 => div().text_xs().text_color(p.text_muted).child(t("Unrated and up", "未评级及以上")).into_any_element(),
                n => h_flex()
                    .gap(px(1.0))
                    .children((1..=5).map(move |i| div().text_color(if i <= n { p.warning } else { p.text_disabled }).child(Icon::new(IconName::Star).size(px(10.0)))))
                    .into_any_element(),
            })
            .child(div().flex_1())
            .child(div().text_xs().text_color(p.text_subtle).child(format!("{}", counts[(r + 1) as usize])))
    });
    ToolPanel::new(state, "filters", t("Filters", "筛选器"))
        .modified(f != crate::state::Filter::default())
        .on_reset(move |_, cx| {
            st.update(cx, |s, cx| {
                s.filter = Default::default();
                cx.notify();
            })
        })
        .child(div().px_3().pb_2().child(search))
        .child(caption(t("Rating", "评级"), cx))
        .children(rating_rows)
        .child(caption(t("Color Tag", "色标"), cx))
        .child(h_flex().px_3().gap_1().flex_wrap().children(ColorTag::ALL.iter().enumerate().map(|(i, tag)| {
            let tag = *tag;
            let st = state.clone();
            let on = f.color_tag == Some(tag);
            h_flex()
                .id(SharedString::from(format!("tf-{i}")))
                .gap_1()
                .px_1p5()
                .h(px(20.0))
                .rounded(px(10.0))
                .cursor_pointer()
                .bg(if on { p.pressed } else { p.well })
                .child(div().size(px(9.0)).rounded_full().when(tag == ColorTag::None, |d| d.border_1().border_color(p.text_subtle)).when(tag != ColorTag::None, |d| d.bg(hex(tag.rgb()))))
                .child(div().text_xs().text_color(p.text_muted).child(format!("{}", tag_counts[i])))
                .on_click(move |_, _, cx| {
                    st.update(cx, |s, cx| {
                        s.filter.color_tag = if s.filter.color_tag == Some(tag) { None } else { Some(tag) };
                        cx.notify();
                    })
                })
        })))
        .child(div().h(px(4.0)))
        .child(switch_row("edited-only", t("Edited images only", "仅已编辑图像"), f.edited_only, move |v, _, cx| {
            st2.update(cx, |s, cx| {
                s.filter.edited_only = v;
                cx.notify();
            })
        }, cx))
}

fn catalog_panel(state: &Entity<AppState>, cx: &App) -> impl IntoElement + use<> {
    let s = state.read(cx);
    let p = pal(cx).clone();
    let total = s.library.images.len();
    let edited = s.library.images.iter().filter(|i| i.has_adjustments).count();
    let bytes: u64 = s.library.images.iter().map(|i| i.file_size).sum();
    let picked = s.library.images.iter().filter(|i| i.rating >= 4).count();
    let kind = s.library_type();
    let mode_label = match kind {
        Some((k, o)) => match o.note() {
            Some(app) => format!("{} · {app}", k.label()),
            None => k.label().to_string(),
        },
        None => t("Demo, not saved", "演示，不保存").to_string(),
    };
    let is_session = kind.is_some_and(|(k, o)| k == LibraryType::Session && o == LibraryOrigin::Aurora);
    let title = match kind.map(|(k, _)| k) {
        Some(LibraryType::Session) => t("Session Info", "会话信息"),
        Some(LibraryType::Folder) => t("Folder Info", "文件夹信息"),
        _ => t("Catalog Info", "目录信息"),
    };
    let has_selection = !s.library.selection.is_empty();
    let (st_selects, st_trash) = (state.clone(), state.clone());
    let line = |k: &'static str, v: String| h_flex().px_3().h(px(20.0)).text_xs().child(div().flex_1().text_color(p.text_subtle).child(k)).child(div().text_color(p.text_muted).child(v));
    ToolPanel::new(state, "catalog", title)
        .child(line(t("Type", "类型"), mode_label))
        .when_some(kind, |panel, (k, _)| panel.child(div().px_3().pb_1().text_xs().text_color(p.text_disabled).child(k.hint())))
        .child(line(t("Collection", "当前集合"), s.library.active_collection_name.to_string()))
        .child(line(t("Images", "图像"), format!("{total}")))
        .child(line(t("Edited", "已编辑"), format!("{edited}")))
        .child(line(t("Rated 4★+", "4 星及以上"), format!("{picked}")))
        .child(line(t("Size on disk", "磁盘占用"), file_size(bytes)))
        .when(is_session, |panel| {
            panel
                .child(caption(t("Session Workflow", "Session 流转"), cx))
                .child(
                    h_flex()
                        .px_3()
                        .gap_1p5()
                        .child(
                            Button::new("session-to-selects")
                                .xsmall()
                                .outline()
                                .disabled(!has_selection)
                                .label(t("Move to Selects", "移入精选 (Selects)"))
                                .on_click(move |_, _, cx| {
                                    st_selects.update(cx, |s, cx| s.move_selection_to_session_role(SessionFolderRole::Selects, cx));
                                }),
                        )
                        .child(
                            Button::new("session-to-trash")
                                .xsmall()
                                .outline()
                                .disabled(!has_selection)
                                .label(t("Move to Trash", "移入废纸篓 (Trash)"))
                                .on_click(move |_, _, cx| {
                                    st_trash.update(cx, |s, cx| s.move_selection_to_session_role(SessionFolderRole::Trash, cx));
                                }),
                        ),
                )
        })
        .child(div().px_3().pt_1().child(Button::new("lib-import").xsmall().outline().icon(Icon::new(IconName::ImageDown)).label(t("Import images…", "导入图像…")).on_click(|_, window, cx| {
            window.dispatch_action(Box::new(crate::actions::Import), cx)
        })))
}

/// A byte count in the largest unit that keeps it at or above one.
fn file_size(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut v = bytes as f64;
    let mut unit = 0;
    while v >= 1000.0 && unit + 1 < UNITS.len() {
        v /= 1000.0;
        unit += 1;
    }
    if unit == 0 { format!("{bytes} B") } else { format!("{v:.1} {}", UNITS[unit]) }
}

pub(crate) fn reveal_label() -> &'static str {
    if cfg!(windows) {
        t("Show in Explorer", "在资源管理器中显示")
    } else if cfg!(target_os = "macos") {
        t("Show in Finder", "在访达中显示")
    } else {
        t("Show in File Manager", "在文件管理器中显示")
    }
}

/// Opens the system file manager at `file`, selected where the platform can.
pub(crate) fn reveal(file: &std::path::Path) {
    use std::process::Command;
    #[cfg(windows)]
    let spawned = {
        use std::os::windows::process::CommandExt as _;
        // explorer.exe parses its own command line, so `/select,` and the path go as one raw argument.
        Command::new("explorer.exe").raw_arg(format!("/select,\"{}\"", file.display())).spawn()
    };
    #[cfg(target_os = "macos")]
    let spawned = Command::new("open").arg("-R").arg(file).spawn();
    #[cfg(not(any(windows, target_os = "macos")))]
    let spawned = Command::new("xdg-open").arg(file.parent().unwrap_or(file)).spawn();
    if let Err(e) = spawned {
        log::warn!("could not open the file manager: {e}");
    }
}

#[cfg(test)]
mod size_tests {
    use super::file_size;

    #[test]
    fn sizes_pick_a_readable_unit() {
        assert_eq!(file_size(0), "0 B");
        assert_eq!(file_size(950), "950 B");
        assert_eq!(file_size(48_200), "48.2 KB");
        assert_eq!(file_size(25_300_000), "25.3 MB");
        assert_eq!(file_size(3_400_000_000), "3.4 GB");
    }
}
