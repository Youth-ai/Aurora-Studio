//! The side panels of the Cull and Export stages.
//!
//! Develop keeps the tool inspector. Cull and Export put the same viewer and
//! browser between two sidebars made for their step of the work: Cull has the
//! catalog and filters on the left and the verdict on the current image on the
//! right; Export has what to export on the left and the recipes and queue on
//! the right.

use gpui_kit::component::{h_flex, scroll::ScrollableElement as _};
use gpui_kit::component::v_flex;
use gpui_kit::{
    AnyElement, App, Entity, InteractiveElement, IntoElement, ParentElement, SharedString, StatefulInteractiveElement as _,
    Styled, Window, div, prelude::FluentBuilder as _, px,
};

use crate::i18n::t;
use crate::motion;
use crate::state::{AppState, Stage};
use crate::theme::pal;
use crate::tools;
use crate::widgets::*;
use aurora_engine::ColorTag;
use gpui_kit::component::{
    Disableable as _, Sizable as _,
    button::{Button, ButtonVariants as _},
};

pub const LEFT_W: f32 = 280.0;
pub const RIGHT_W: f32 = 300.0;

/// A titled, scrolling sidebar.
fn sidebar(id: &'static str, title: &'static str, width: f32, body: AnyElement, left: bool, cx: &App) -> AnyElement {
    let p = pal(cx).clone();
    v_flex()
        .h_full()
        .w(px(width))
        .flex_shrink_0()
        .bg(p.panel)
        .border_color(p.divider)
        .map(|d| if left { d.border_r_1() } else { d.border_l_1() })
        .child(
            h_flex()
                .h(px(32.0))
                .flex_shrink_0()
                .px_3()
                .bg(p.chrome)
                .border_b_1()
                .border_color(p.divider)
                .child(div().text_sm().font_weight(gpui_kit::FontWeight::SEMIBOLD).text_color(p.text).child(title)),
        )
        .child(
            div()
                .id(SharedString::from(format!("{id}-scroll")))
                .flex_1()
                .min_h_0()
                .overflow_y_scrollbar()
                .child(motion::enter(SharedString::from(format!("{id}-content")), v_flex().w_full().pb_8().child(body), 8.0)),
        )
        .into_any_element()
}

/// Panels by id, skipping any the current state cannot show.
fn stack(state: &Entity<AppState>, ids: &[&'static str], window: &mut Window, cx: &mut App) -> PanelStack {
    let mut s = PanelStack::new(state);
    for &id in ids {
        if let Some(el) = stage_panel(id, state, window, cx) {
            s = s.panel(id, el);
        }
    }
    s
}

/// A stage's own panels first, then the shared tool panels.
fn stage_panel(id: &str, state: &Entity<AppState>, window: &mut Window, cx: &mut App) -> Option<AnyElement> {
    match id {
        "cull-progress" => Some(cull_progress(state, cx)),
        "cull-verdict" => Some(cull_verdict(state, cx)),
        "cull-actions" => Some(cull_actions(state, cx)),
        "export-scope" => Some(export_scope(state, cx)),
        "batch-queue" => Some(tools::output::render_batch(state, window, cx)),
        _ => tools::render_panel(id, state, window, cx),
    }
}

fn empty(id: &'static str, cx: &App) -> AnyElement {
    let _ = cx;
    div()
        .p_4()
        .child(ely_core::feedback::EmptyState::new(id, ely_core::primitives::IconName::Image, t("No image selected", "未选择图像")))
        .into_any_element()
}

/// The (left, right) sidebars of a stage, or `None` for Develop and Import.
pub fn sidebars(stage: Stage, state: &Entity<AppState>, window: &mut Window, cx: &mut App) -> Option<(AnyElement, AnyElement)> {
    let has_image = state.read(cx).current_info().is_some();
    match stage {
        Stage::Cull => {
            let left = stack(state, &["cull-progress", "cull-actions", "collections", "filters"], window, cx).render(cx);
            let right = if has_image {
                stack(state, &["cull-verdict", "exif", "keywords", "file"], window, cx).render(cx)
            } else {
                empty("cull-empty", cx)
            };
            Some((
                sidebar("cull-left", t("Library", "图库"), LEFT_W, left, true, cx),
                sidebar("cull-right", t("Verdict", "评片"), RIGHT_W, right, false, cx),
            ))
        }
        Stage::Export => {
            let left = stack(state, &["export-scope", "collections", "filters"], window, cx).render(cx);
            let right = stack(state, &["recipes", "recipe", "summary", "batch-queue"], window, cx).render(cx);
            Some((
                sidebar("export-left", t("Source", "导出范围"), LEFT_W, left, true, cx),
                sidebar("export-right", t("Output", "输出"), RIGHT_W, right, false, cx),
            ))
        }
        Stage::Develop | Stage::Import => None,
    }
}

fn line(k: &'static str, v: String, cx: &App) -> impl IntoElement + use<> {
    let p = pal(cx).clone();
    h_flex()
        .px_3()
        .h(px(20.0))
        .text_xs()
        .child(div().flex_1().text_color(p.text_subtle).child(k))
        .child(div().text_color(p.text_muted).child(v))
}

/// How far culling of the visible images has got.
fn cull_progress(state: &Entity<AppState>, cx: &App) -> AnyElement {
    let s = state.read(cx);
    let p = pal(cx).clone();
    let shown = s.visible_images();
    let total = shown.len();
    let rejected = shown.iter().filter(|i| i.rating < 0).count();
    let rated = shown.iter().filter(|i| i.rating > 0).count();
    let picks = shown.iter().filter(|i| i.rating >= 4).count();
    let left = total - rated - rejected;
    let done = if total == 0 { 0.0 } else { (rated + rejected) as f32 / total as f32 };
    ToolPanel::new(state, "cull-progress", t("Progress", "选片进度"))
        .badge(format!("{}%", (done * 100.0).round()))
        .child(
            div().px_3().pb_1().child(
                div().h(px(4.0)).w_full().rounded(px(2.0)).bg(p.well).child(div().h_full().w(gpui_kit::relative(done)).rounded(px(2.0)).bg(p.accent)),
            ),
        )
        .child(line(t("Shown", "当前显示"), format!("{total}"), cx))
        .child(line(t("Rated", "已评级"), format!("{rated}"), cx))
        .child(line(t("Picks (4★+)", "精选 (4★+)"), format!("{picks}"), cx))
        .child(line(t("Rejected", "已拒绝"), format!("{rejected}"), cx))
        .child(line(t("Still to rate", "待评"), format!("{left}"), cx))
        .into_any_element()
}

/// What an export run will take: the selection, or the current image.
fn export_scope(state: &Entity<AppState>, cx: &App) -> AnyElement {
    let s = state.read(cx);
    let selected = s.library.selection.len();
    let current = s.current_info().map(|i| i.file_name.clone());
    let shown = s.visible_images().len();
    let recipes = s.recipes.iter().filter(|r| r.enabled).count();
    let target = if selected > 0 { format!("{selected}") } else if current.is_some() { "1".into() } else { "0".into() };
    ToolPanel::new(state, "export-scope", t("Export Scope", "导出范围"))
        .badge(target.clone())
        .child(line(t("Selected", "已选择"), format!("{selected}"), cx))
        .child(line(t("Current", "当前图像"), current.unwrap_or_else(|| "—".into()), cx))
        .child(line(t("Shown", "当前显示"), format!("{shown}"), cx))
        .child(line(t("Enabled recipes", "启用的配方"), format!("{recipes}"), cx))
        .into_any_element()
}

/// Verdict on the current image, or on the whole selection.
fn cull_verdict(state: &Entity<AppState>, cx: &App) -> AnyElement {
    let s = state.read(cx);
    let p = pal(cx).clone();
    let targets = s.verdict_targets();
    let n = targets.len();
    let ratings: Vec<i8> = targets.iter().filter_map(|id| s.info(*id).map(|i| i.rating)).collect();
    let common = ratings.first().copied().filter(|r| ratings.iter().all(|x| x == r));
    let tags: Vec<ColorTag> = targets.iter().filter_map(|id| s.info(*id).map(|i| i.color_tag)).collect();
    let tag = tags.first().copied().filter(|c| tags.iter().all(|x| x == c));
    let closed = targets.iter().filter(|id| s.eyes.get(id).is_some_and(|r| r.closed > 0)).count();
    let checked = targets.iter().filter(|id| s.eyes.contains_key(id)).count();

    let verdict = |id: &'static str, label: String, tip: String, want: i8, on: bool| {
        let st = state.clone();
        let b = Button::new(id).small().w_full().label(label).tooltip(tip).on_click(move |_, _, cx| st.update(cx, |s, cx| s.cull_verdict(want, cx)));
        if on { b.primary() } else { b.outline() }
    };
    let mut panel = ToolPanel::new(state, "cull-verdict", t("Verdict", "评片"));
    if n > 1 {
        panel = panel.badge(format!("{} {n}", t("Editing", "正在编辑")));
    }
    panel
        .child(
            h_flex()
                .px_3()
                .gap_1p5()
                .child(div().flex_1().child(verdict("cull-reject", format!("{} (-)", t("Reject", "拒绝")), format!("{} (-)", t("Reject", "拒绝")), -1, common == Some(-1))))
                .child(div().flex_1().child(verdict("cull-clear", format!("{} (0)", t("Clear", "清除")), format!("{} (0)", t("Clear rating", "清除评级")), 0, common == Some(0)))),
        )
        .child(
            h_flex().px_3().pt_1p5().gap_1().children((1..=5i8).map(|r| {
                div().flex_1().child(verdict(
                    ["cull-star-1", "cull-star-2", "cull-star-3", "cull-star-4", "cull-star-5"][r as usize - 1],
                    format!("{r}\u{2605}"),
                    format!("{} {r} ({r})", t("Rating", "评级")),
                    r,
                    common == Some(r),
                ))
            })),
        )
        .child(
            h_flex().px_3().pt_2().gap_1().children(ColorTag::ALL.iter().map(|c| {
                let c = *c;
                let st = state.clone();
                let idx = ColorTag::ALL.iter().position(|x| *x == c).unwrap_or(0);
                let name = if c == ColorTag::None { t("No color tag", "无色标").to_string() } else { format!("{} (Alt+{idx})", t("Color tag", "色标")) };
                div()
                    .id(SharedString::from(format!("cull-tag-{c:?}")))
                    .size(px(20.0))
                    .rounded_full()
                    .cursor_pointer()
                    .border_2()
                    .border_color(if Some(c) == tag { p.text } else { p.panel })
                    .when(c == ColorTag::None, |d| d.bg(p.well))
                    .when(c != ColorTag::None, |d| d.bg(crate::theme::hex(c.rgb())))
                    .tooltip(move |w, cx| gpui_kit::component::tooltip::Tooltip::new(name.clone()).build(w, cx))
                    .on_click(move |_, _, cx| st.update(cx, |s, cx| s.set_color_tag(c, cx)))
            })),
        )
        .when(closed > 0, |d| {
            d.child(
                div().px_3().pt_2().text_xs().text_color(p.warning).child(if n > 1 {
                    format!("{} {closed}/{n}", t("Closed eyes?", "闭眼？"))
                } else {
                    t("Closed eyes?", "闭眼？").to_string()
                }),
            )
        })
        .when(checked < n && n > 0, |d| {
            let st = state.clone();
            d.child(
                div().px_3().pt_2().child(
                    Button::new("cull-eyes").xsmall().outline().label(t("Check closed eyes", "检查闭眼")).on_click(move |_, _, cx| st.update(cx, |s, cx| s.check_closed_eyes(cx))),
                ),
            )
        })
        .into_any_element()
}

/// Batch actions on the rejected images and the picks.
fn cull_actions(state: &Entity<AppState>, cx: &App) -> AnyElement {
    let s = state.read(cx);
    let (rejected, picks) = (s.cull_rejected().len(), s.cull_picks().len());
    let (st_a, st_b, st_c) = (state.clone(), state.clone(), state.clone());
    let btn = |id: &'static str, label: String, count: usize, tip: String| Button::new(id).xsmall().outline().w_full().disabled(count == 0).label(label).tooltip(tip);
    ToolPanel::new(state, "cull-actions", t("Batch Actions", "批量操作"))
        .child(
            v_flex()
                .px_3()
                .gap_1p5()
                .child(
                    btn("cull-select-rejected", format!("{} ({rejected})", t("Select rejected", "选择已拒绝")), rejected, t("Select every rejected image shown", "选择当前显示的所有已拒绝图像").to_string())
                        .on_click(move |_, _, cx| st_a.update(cx, |s, cx| s.select_rejected(cx))),
                )
                .child(
                    btn("cull-trash-rejected", format!("{} ({rejected})", t("Move rejected to Trash", "已拒绝移到废纸篓")), rejected, t("Library trash only; restore from the Trash collection. Files on disk are untouched", "仅图库废纸篓，可在废纸篓集合中恢复，磁盘文件不受影响").to_string())
                        .on_click(move |_, _, cx| st_b.update(cx, |s, cx| s.trash_rejected(cx))),
                )
                .child(
                    btn("cull-album-picks", format!("{} ({picks})", t("New album from picks", "用精选新建相册")), picks, t("Images rated 4 stars or more", "评级 4 星及以上的图像").to_string())
                        .on_click(move |_, _, cx| st_c.update(cx, |s, cx| s.album_from_picks(cx))),
                ),
        )
        .into_any_element()
}
