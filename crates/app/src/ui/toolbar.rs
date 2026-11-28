//! The top toolbar: catalog commands, history, adjustment clipboard, cursor tools,
//! view toggles and zoom.

use gpui_kit::assets::IconName;
use gpui_kit::component::{
    Disableable as _, Selectable as _, Sizable as _,
    button::{Button, ButtonVariants as _},
    h_flex,
    menu::{DropdownMenu as _, PopupMenuItem},
};
use gpui_kit::{App, Entity, IntoElement, ParentElement, Styled, Window, div, prelude::FluentBuilder as _, px};
use aurora_engine::AutoTarget;

use crate::actions;
use crate::i18n::t;
use crate::state::{AppState, BrowserMode, CompareMode, CursorTool, Stage};
use crate::theme::{metrics, pal};
use crate::widgets::IconBtn;

fn sep(cx: &App) -> impl IntoElement + use<> {
    div().w(px(1.0)).h(px(20.0)).mx_1p5().bg(pal(cx).divider)
}

fn group(cx: &App) -> gpui_kit::Div {
    h_flex().gap_0p5().p(px(2.0)).rounded(px(6.0)).bg(pal(cx).well.opacity(0.6))
}

/// Import · Cull · Develop · Export as one segmented control of icons (Ctrl+Alt+1…4);
/// the tooltip names the stage.
fn stage_switcher(current: Stage, cx: &App) -> impl IntoElement + use<> {
    let shortcut = if cfg!(target_os = "macos") { "⌘⌥" } else { "Ctrl+Alt+" };
    group(cx).children(Stage::ALL.iter().enumerate().map(|(i, &stage)| {
        // Full-size targets: the stage is the first thing the eye and hand look for.
        Button::new(format!("stage-{}", stage.id()))
            .large()
            .ghost()
            .icon(stage.icon())
            .selected(stage == current)
            .tooltip(format!("{} ({shortcut}{})", stage.label(), i + 1))
            .on_click(move |_, window, cx| window.dispatch_action(Box::new(actions::SetStage(i as u8)), cx))
    }))
}

/// The command each stage leads with: full-screen culling, or the export dialog.
fn stage_action(stage: Stage, has_image: bool) -> Option<gpui_kit::AnyElement> {
    let button = |id: &'static str, icon: IconName, label: &'static str, action: Box<dyn gpui_kit::Action>| {
        Button::new(id)
            .xsmall()
            .primary()
            .icon(icon)
            .label(label)
            .disabled(!has_image)
            .on_click(move |_, window, cx| window.dispatch_action(action.boxed_clone(), cx))
            .into_any_element()
    };
    match stage {
        Stage::Cull => Some(button("stage-cull-full", IconName::Maximize, t("Full-screen cull", "全屏选片"), Box::new(actions::CullMode))),
        Stage::Export => Some(button("stage-export-run", IconName::Upload, t("Export…", "导出…"), Box::new(actions::OpenExportDialog))),
        Stage::Import | Stage::Develop => None,
    }
}

pub const CURSOR_TOOLS: [CursorTool; 15] = [
    CursorTool::Select,
    CursorTool::Pan,
    CursorTool::Zoom,
    CursorTool::Crop,
    CursorTool::Straighten,
    CursorTool::Keystone,
    CursorTool::Spot,
    CursorTool::Brush,
    CursorTool::Eraser,
    CursorTool::LinearGradient,
    CursorTool::RadialGradient,
    CursorTool::ColorPicker,
    CursorTool::WhiteBalance,
    CursorTool::Annotate,
    CursorTool::Loupe,
];

pub fn toolbar(state: &Entity<AppState>, _window: &mut Window, cx: &App) -> impl IntoElement + use<> {
    let p = pal(cx).clone();
    let s = state.read(cx);
    let has_image = s.library.current.is_some();
    let stage = s.stage();
    let develop = stage == Stage::Develop;
    let import = stage == Stage::Import;
    let cursor = s.cursor;
    let view = s.prefs.view.clone();
    let zoom_pct = (s.effective_scale() / s.device.scale_factor.max(0.5) * 100.0).round();
    let fit = s.preview_state.zoom.scale.is_none();
    let can_undo = s.can_undo();
    let camera_ready = s.camera_ready();
    let tether_note = s.tether_note();
    let can_redo = s.can_redo();
    // Name the step, so undo is never a guess.
    let (undo_steps, redo_steps) = s.history();
    let undo_tip = match undo_steps.last() {
        Some(step) => format!("{} · {step}", t("Undo", "撤销")),
        None => t("Undo", "撤销").to_string(),
    };
    let redo_tip = match redo_steps.last() {
        Some(step) => format!("{} · {step}", t("Redo", "重做")),
        None => t("Redo", "重做").to_string(),
    };
    let has_clip = s.editor.clipboard.is_some();

    let st = state.clone();
    let tool = move |tool: CursorTool| {
        let st = st.clone();
        IconBtn::new(format!("cursor-{tool:?}"), tool.icon(), tool.label())
            .shortcut(tool.key())
            .active(cursor == tool)
            .disabled(!has_image)
            .on_click(move |_, cx| st.update(cx, |s, cx| s.set_cursor(tool, cx)))
    };

    let dispatch = |id: &'static str, icon: IconName, tip: &'static str, key: &'static str, action: Box<dyn gpui_kit::Action>| {
        IconBtn::new(id, icon, tip).shortcut(key).on_click(move |window, cx| window.dispatch_action(action.boxed_clone(), cx))
    };

    let st = state.clone();
    let zoom_menu = Button::new("zoom-menu")
        .xsmall()
        .ghost()
        .label(if fit { format!("{} · {zoom_pct}%", t("Fit", "适合")) } else { format!("{zoom_pct}%") })
        .dropdown_caret(true)
        .dropdown_menu(move |mut menu, _, _| {
            let st2 = st.clone();
            menu = menu.item(PopupMenuItem::new(t("Fit", "适合窗口")).checked(fit).on_click(move |_, _, cx| {
                st2.update(cx, |s, cx| s.set_zoom(None, None, cx))
            }));
            for pct in [25.0, 50.0, 100.0, 200.0, 400.0, 800.0] {
                let st = st.clone();
                menu = menu.item(PopupMenuItem::new(format!("{pct:.0}%")).checked(!fit && (zoom_pct - pct).abs() < 0.5).on_click(
                    move |_, _, cx| {
                        st.update(cx, |s, cx| {
                            let sf = s.device.scale_factor;
                            let c = s.preview_state.zoom.center;
                            s.set_zoom(Some(pct / 100.0 * sf), Some(c), cx)
                        })
                    },
                ));
            }
            menu
        });

    let st_auto = state.clone();
    let st_browser = state.clone();
    let browser_btn = |mode: BrowserMode, icon: IconName, tip: &'static str| {
        let st = st_browser.clone();
        IconBtn::new(format!("browser-{mode:?}"), icon, tip)
            .active(view.browser == mode)
            .on_click(move |_, cx| {
                st.update(cx, |s, cx| {
                    s.prefs.view.browser = if s.prefs.view.browser == mode { BrowserMode::Hidden } else { mode };
                    cx.notify();
                })
            })
    };
    let st_view = state.clone();
    let view_toggle = |id: &'static str, icon: IconName, tip: &'static str, key: &'static str, on: bool, f: fn(&mut AppState)| {
        let st = st_view.clone();
        IconBtn::new(id, icon, tip).shortcut(key).active(on).on_click(move |_, cx| {
            st.update(cx, |s, cx| {
                f(s);
                s.preview_state.preview.before_dirty = true;
                s.request_render(aurora_engine::RenderQuality::Final, cx);
                cx.notify();
            })
        })
    };

    let undo_group = group(cx)
        .child(
            IconBtn::new("tb-undo", IconName::Undo2, undo_tip)
                .shortcut("Ctrl+Z")
                .disabled(!can_undo)
                .on_click(|window, cx| window.dispatch_action(Box::new(actions::Undo), cx)),
        )
        .child(
            IconBtn::new("tb-redo", IconName::Redo2, redo_tip)
                .shortcut("Ctrl+Y")
                .disabled(!can_redo)
                .on_click(|window, cx| window.dispatch_action(Box::new(actions::Redo), cx)),
        );

    // Develop's own commands: the tethered shutter, the adjustment clipboard and the cursor tools.
    let develop_tools = develop.then(|| {
        h_flex()
            .gap_1()
            .child(group(cx).child(if camera_ready {
                dispatch("tb-capture", IconName::Camera, t("Capture", "拍摄"), "Ctrl+K", Box::new(actions::Capture))
            } else {
                IconBtn::new("tb-capture", IconName::CameraOff, tether_note).disabled(true)
            }))
            .child(sep(cx))
            .child(undo_group)
            .child(
                group(cx)
                    .child(dispatch("tb-reset", IconName::RotateCcw, t("Reset adjustments", "复位调整"), "Ctrl+R", Box::new(actions::ResetAdjustments)))
                    .child(
                        IconBtn::new("tb-auto", IconName::WandSparkles, t("Auto adjust", "自动调整"))
                            .shortcut("Ctrl+L")
                            .disabled(!has_image)
                            .on_click(move |_, cx| st_auto.update(cx, |s, cx| s.auto_adjust(AutoTarget::All, cx))),
                    )
                    .child(dispatch("tb-copy", IconName::Copy, t("Copy adjustments", "拷贝调整"), "Ctrl+Shift+C", Box::new(actions::CopyAdjustments)))
                    .child(
                        IconBtn::new("tb-apply", IconName::ClipboardPaste, t("Apply adjustments", "应用调整"))
                            .shortcut("Ctrl+Shift+V")
                            .disabled(!has_clip)
                            .on_click(|window, cx| window.dispatch_action(Box::new(actions::ApplyAdjustments), cx)),
                    ),
            )
            .child(sep(cx))
            .child(group(cx).children(CURSOR_TOOLS[..3].iter().map(|t| tool(*t))))
            .child(group(cx).children(CURSOR_TOOLS[3..6].iter().map(|t| tool(*t))))
            .child(group(cx).children(CURSOR_TOOLS[6..11].iter().map(|t| tool(*t))))
            .child(group(cx).children(CURSOR_TOOLS[11..].iter().map(|t| tool(*t))))
    });
    let cull = stage == Stage::Cull;

    h_flex()
        .h(px(metrics::TOOLBAR))
        .px_2()
        .gap_1()
        .bg(p.chrome)
        .border_b_1()
        .border_color(p.divider)
        // Workflow stage, then the stage's own full-screen or main command.
        .child(stage_switcher(stage, cx))
        .children(stage_action(stage, has_image))
        .children(develop_tools)
        // Cull and Export: undo still takes back a rating or a recipe change.
        .when(!develop && !import, |d| d.child(sep(cx)).child(undo_group_plain(state, cx)))
        .child(div().flex_1())
        .when(develop || cull, |d| {
            d.child(
                group(cx)
                    .when(develop, |g| {
                        g.child(view_toggle("tb-compare", IconName::Columns2, t("Before / after", "前后对比"), "Y", view.compare != CompareMode::Off, |s| {
                            s.prefs.view.compare = if s.prefs.view.compare == CompareMode::Off { CompareMode::Split } else { CompareMode::Off }
                        }))
                    })
                    .child(view_toggle("tb-exposure", IconName::TriangleAlert, t("Exposure warning", "曝光警告"), "Alt+E", view.exposure_warning, |s| {
                        s.prefs.view.exposure_warning = !s.prefs.view.exposure_warning
                    }))
                    .when(cull, |g| {
                        g.child(view_toggle("tb-survey", IconName::Columns2, t("Compare selected side by side", "并排比较所选图像"), "N", view.multi, |s| {
                            s.prefs.view.multi = !s.prefs.view.multi
                        }))
                    })
                    .child(view_toggle("tb-focus", IconName::Focus, t("Focus mask", "焦点蒙版"), "", view.focus_mask, |s| s.prefs.view.focus_mask = !s.prefs.view.focus_mask))
                    .when(develop, |g| {
                        g.child(view_toggle("tb-grid", IconName::Grid3x3, t("Grid overlay", "网格叠加"), "Alt+G", view.grid, |s| s.prefs.view.grid = !s.prefs.view.grid))
                            .child(view_toggle("tb-proof", IconName::Frame, t("Proof margin", "校样边距"), "Alt+P", view.proof, |s| s.prefs.view.proof = !s.prefs.view.proof))
                    }),
            )
            .child(sep(cx))
        })
        .when(!import, |d| {
            d.child(
                group(cx)
                    .child(browser_btn(BrowserMode::Filmstrip, IconName::PanelBottom, t("Filmstrip", "胶片条")))
                    .child(browser_btn(BrowserMode::Grid, IconName::LayoutGrid, t("Grid browser", "网格浏览")))
                    .child(browser_btn(BrowserMode::List, IconName::List, t("List browser", "列表浏览")))
                    .when(develop, |g| {
                        g.child(view_toggle("tb-inspector", IconName::PanelLeft, t("Show tools", "显示工具"), "Ctrl+T", view.show_inspector, |s| {
                            s.prefs.view.show_inspector = !s.prefs.view.show_inspector
                        }))
                    }),
            )
            .child(sep(cx))
            .child(zoom_menu)
        })
}

/// Undo and redo on their own, for the stages without the adjustment tools.
fn undo_group_plain(state: &Entity<AppState>, cx: &App) -> impl IntoElement + use<> {
    let s = state.read(cx);
    let (can_undo, can_redo) = (s.can_undo(), s.can_redo());
    group(cx)
        .child(
            IconBtn::new("tb-undo", IconName::Undo2, t("Undo", "撤销"))
                .shortcut("Ctrl+Z")
                .disabled(!can_undo)
                .on_click(|window, cx| window.dispatch_action(Box::new(actions::Undo), cx)),
        )
        .child(
            IconBtn::new("tb-redo", IconName::Redo2, t("Redo", "重做"))
                .shortcut("Ctrl+Y")
                .disabled(!can_redo)
                .on_click(|window, cx| window.dispatch_action(Box::new(actions::Redo), cx)),
        )
}
