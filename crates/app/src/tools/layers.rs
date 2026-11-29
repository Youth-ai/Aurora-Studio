//! Nodes tab: the node editor, the selected node's masks (brush, gradients,
//! AI, luma range) and brush settings.

use gpui_kit::assets::IconName;
use gpui_kit::component::{
    Disableable as _, Icon, Sizable as _, WindowExt as _,
    button::{Button, ButtonVariants as _},
    h_flex,
    input::{Input, InputState},
    tooltip::Tooltip,
    spinner::Spinner,
    v_flex,
};
use gpui_kit::{
    AnyElement, App, AppContext as _, Entity, Focusable as _, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, prelude::FluentBuilder as _, px,
};
use aurora_engine::*;

use crate::i18n::t;
use crate::layer_field;
use crate::state::{AppState, CursorTool};
use crate::theme::pal;
use crate::widgets::*;

pub(crate) fn rename(state: &Entity<AppState>, id: u64, current: String, window: &mut Window, cx: &mut App) {
    let input = cx.new(|cx| InputState::new(window, cx).default_value(current));
    let st = state.clone();
    window.open_dialog(cx, move |dialog, window, cx| {
        let input2 = input.clone();
        let st = st.clone();
        input.read(cx).focus_handle(cx).focus(window, cx);
        dialog
            .title(t("Rename node", "重命名节点"))
            .w(px(360.0))
            .child(Input::new(&input))
            .footer(
                h_flex().gap_2().justify_end().child(Button::new("rename-ok").primary().label(t("Rename", "重命名")).on_click(move |_, window, cx| {
                    let name = input2.read(cx).value().to_string();
                    st.update(cx, |s, cx| s.edit_layer(t("Rename node", "重命名节点"), id, false, |l| l.name = name, cx));
                    window.close_dialog(cx);
                })),
            )
    });
}

/// One row of the layer list: the node's switch and number, its name with
/// the symbols of its mask, and under them the tools it grades.
fn layer_row(state: &Entity<AppState>, layer: &Layer, number: Option<usize>, selected: bool, cx: &App) -> AnyElement {
    let p = pal(cx).clone();
    let id = layer.id;
    let marks = super::node_summary::mask_marks(&layer.mask);
    let mask_line = super::node_summary::mask_line(&layer.mask);
    let effect = super::node_summary::effect_line(layer);
    let tip = format!("{}\n{}: {mask_line}\n{}: {effect}", layer.name, t("Mask", "蒙版"), t("Adjusts", "调整"));
    let (st_eye, st_pick, name) = (state.clone(), state.clone(), layer.name.clone());
    let live = number.is_some();
    h_flex()
        .id(SharedString::from(format!("layer-row-{id}")))
        .h(px(38.0))
        .pl(px(6.0))
        .pr_2()
        .gap_1p5()
        .rounded(px(5.0))
        .cursor_pointer()
        .border_l_2()
        .border_color(if selected { p.accent } else { gpui_kit::transparent_black() })
        .when(selected, |d| d.bg(p.accent_soft))
        .when(!selected, |d| d.hover(|s| s.bg(p.hover)))
        .child(
            IconBtn::new(SharedString::from(format!("layer-on-{id}")), if layer.enabled { IconName::Power } else { IconName::PowerOff }, t("Enable / disable node", "启用 / 停用节点"))
                .active(layer.enabled)
                .size(20.0)
                .on_click(move |_, cx| st_eye.update(cx, |s, cx| s.toggle_node(id, cx))),
        )
        .child(
            div()
                .w(px(16.0))
                .flex_shrink_0()
                .text_xs()
                .text_color(if selected { p.accent } else { p.text_subtle })
                .child(number.map(|i| format!("{i:02}")).unwrap_or_else(|| "—".into())),
        )
        .child(
            v_flex()
                .flex_1()
                .min_w_0()
                .gap(px(1.0))
                .when(!layer.enabled || !live, |d| d.opacity(0.5))
                .child(
                    h_flex()
                        .gap_1()
                        .child(div().flex_1().min_w_0().truncate().text_xs().text_color(p.text).child(layer.name.clone()))
                        .children(marks.iter().take(3).map(|m| Icon::new(m.icon).xsmall().text_color(if m.subtract { p.danger } else { p.text_muted })))
                        .when(layer.mask.invert, |d| d.child(Icon::new(IconName::Contrast).xsmall().text_color(p.text_muted)))
                        .when(layer.opacity < 99.5, |d| d.child(div().text_size(px(10.0)).text_color(p.text_subtle).child(format!("{:.0}%", layer.opacity)))),
                )
                .child(
                    div()
                        .truncate()
                        .text_size(px(10.0))
                        .text_color(p.text_subtle)
                        .child(if live { effect } else { t("Not connected", "未连接").to_string() }),
                ),
        )
        .tooltip(move |window, cx| Tooltip::new(tip.clone()).build(window, cx))
        .on_click(move |e, window, cx| {
            if e.click_count() >= 2 {
                rename(&st_pick, id, name.clone(), window, cx);
            } else {
                st_pick.update(cx, |s, cx| s.select_node(id, cx));
            }
        })
        .into_any_element()
}

/// The base row on top of the list: the global grade every node works on.
fn base_row(state: &Entity<AppState>, selected: bool, cx: &App) -> AnyElement {
    let p = pal(cx).clone();
    let st = state.clone();
    h_flex()
        .id("layer-row-base")
        .h(px(30.0))
        .pl(px(6.0))
        .pr_2()
        .gap_1p5()
        .rounded(px(5.0))
        .cursor_pointer()
        .border_l_2()
        .border_color(if selected { p.accent } else { gpui_kit::transparent_black() })
        .when(selected, |d| d.bg(p.accent_soft))
        .when(!selected, |d| d.hover(|s| s.bg(p.hover)))
        .child(div().w(px(20.0)).flex().justify_center().child(Icon::new(IconName::LogIn).xsmall().text_color(p.text_muted)))
        .child(div().text_xs().text_color(p.text).child(t("Base", "基础")))
        .child(div().text_size(px(10.0)).text_color(p.text_subtle).child(t("global grading", "全局调色")))
        .on_click(move |_, _, cx| st.update(cx, |s, cx| s.select_node(aurora_engine::NodeGraph::INPUT, cx)))
        .into_any_element()
}

/// The nodes as a list, in the order they apply; nodes not wired to the output
/// follow, marked. The graph itself opens under the viewer.
fn layer_list(state: &Entity<AppState>, cx: &App) -> AnyElement {
    let s = state.read(cx);
    let graph = s.node_graph();
    let sel = s.selected_node();
    let order = graph.render_order();
    let layers = s.adj().layers.clone();
    let mut rows = vec![base_row(state, sel == aurora_engine::NodeGraph::INPUT, cx)];
    for (i, lid) in order.iter().enumerate() {
        if let Some(l) = layers.iter().find(|l| l.id == *lid) {
            rows.push(layer_row(state, l, Some(i + 1), sel == l.id, cx));
        }
    }
    for l in layers.iter().filter(|l| !order.contains(&l.id)) {
        rows.push(layer_row(state, l, None, sel == l.id, cx));
    }
    v_flex().px_2().gap_0p5().children(rows).into_any_element()
}

/// The nodes panel. In the sidebar it lists the nodes, each saying what it
/// does; the graph opens under the viewer from the toolbar. Floated, where it
/// has room of its own, it shows the graph.
pub(crate) fn node_panel(state: &Entity<AppState>, floating: bool, window: &mut Window, cx: &mut App) -> impl IntoElement + use<> {
    let s = state.read(cx);
    let p = pal(cx).clone();
    let docked = s.prefs.view.node_dock;
    let count = s.adj().layers.len();
    let sel = s.selected_node();
    let graph = s.node_graph();
    let kind = graph.node(sel).map(|n| n.kind);
    let layer = s.active_layer_ref().cloned();
    let body = if floating {
        div().px_2().child(super::nodes::editor(state, "node-editor", 220.0, window, cx)).into_any_element()
    } else {
        layer_list(state, cx)
    };
    let note = |text: &'static str| div().px_3().pt_2().text_xs().text_color(p.text_subtle).child(text).into_any_element();
    let selected = match (kind, layer) {
        (Some(NodeKind::Layer), Some(l)) => {
            let id = l.id;
            v_flex().pt_1().child(param_c1(state, format!("layer-opacity-{id}"), "LayerOpacity", layer_field!(id, opacity), cx)).into_any_element()
        }
        (Some(NodeKind::Parallel), _) => note(t("Parallel mixer: blends branches that grade the same image.", "并行混合器：混合对同一图像调色的各分支。")),
        (Some(NodeKind::LayerMixer), _) => note(t("Layer mixer: stacks its inputs, the lowest on top.", "图层混合器：叠加各输入，越靠下的越在上层。")),
        (Some(NodeKind::Output), _) => note(t("Output: what reaches it is the image.", "输出：到达这里的就是最终图像。")),
        _ if count == 0 => note(t("Add a node to grade part of the image.", "添加一个节点，即可对画面局部调色。")),
        _ => div().into_any_element(),
    };
    ToolPanel::new(state, "nodes", t("Layers (Nodes)", "图层（节点）"))
        .status(crate::contract::NODE_GRAPH)
        .badge(format!("{count}"))
        .child(super::nodes::toolbar(state, docked, cx))
        .child(body)
        .child(selected)
}

use super::node_summary::ai_name;

pub(crate) fn mask_panel(state: &Entity<AppState>, layer: &Layer, cx: &App) -> impl IntoElement + use<> {
    let s = state.read(cx);
    let p = pal(cx).clone();
    let id = layer.id;
    let cursor = s.cursor;
    let overlay = s.prefs.panels.mask_overlay;
    let busy = s.tasks.ai_busy;
    let mask = layer.mask.clone();

    let tool = |tool: CursorTool| {
        let st = state.clone();
        IconBtn::new(SharedString::from(format!("mask-tool-{tool:?}")), tool.icon(), tool.label())
            .shortcut(tool.key())
            .active(cursor == tool)
            .on_click(move |_, cx| {
                st.update(cx, |s, cx| {
                    let next = if s.cursor == tool { CursorTool::Select } else { tool };
                    s.set_cursor(next, cx)
                })
            })
    };
    let cmd = |key: &'static str, icon: IconName, tip: &'static str, f: fn(&mut Mask)| {
        let st = state.clone();
        IconBtn::new(SharedString::from(format!("mask-{key}")), icon, tip).on_click(move |_, cx| st.update(cx, |s, cx| s.edit_layer(tip, id, false, |l| f(&mut l.mask), cx)))
    };
    let st_overlay = state.clone();

    // AI masks: tick any number of kinds, then create them in one go.
    let (ai_failed, pick) = {
        let s = state.read(cx);
        (s.ai_unavailable.clone(), s.prefs.panels.ai_pick.clone())
    };
    let chips = AiMaskKind::ALL.into_iter().map(|k| {
        let on = pick.contains(&k);
        let failed = ai_failed.contains(&k);
        let st = state.clone();
        h_flex()
            .id(SharedString::from(format!("ai-pick-{k:?}")))
            .h(px(22.0))
            .px_2()
            .gap_1()
            .rounded(px(11.0))
            .border_1()
            .text_xs()
            .cursor_pointer()
            .when(on, |d| d.bg(p.accent_soft).border_color(p.accent).text_color(p.accent))
            .when(!on, |d| d.border_color(p.edge).text_color(if failed { p.text_disabled } else { p.text_muted }).hover(|s| s.bg(p.hover).text_color(p.text)))
            .when(busy, |d| d.opacity(0.5))
            .when(on, |d| d.child(Icon::new(IconName::Check).xsmall()))
            .child(ai_name(k))
            // A kind the engine refused this session stays pickable, marked, so the
            // reason can be read again by trying it.
            .when(failed, |d| {
                d.child(Icon::new(IconName::TriangleAlert).xsmall().text_color(p.warning))
                    .tooltip(|window, cx| Tooltip::new(t("Unavailable last time; pick it to try again", "上次不可用，勾选可重试")).build(window, cx))
            })
            .when(!busy, |d| d.on_click(move |_, _, cx| st.update(cx, |s, cx| s.toggle_ai_pick(k, cx))))
    });
    let n = pick.len();
    let (st_go, st_clear) = (state.clone(), state.clone());
    let ai_row = v_flex()
        .px_3()
        .py_1()
        .gap_1p5()
        .child(
            h_flex()
                .gap_1()
                .text_xs()
                .text_color(p.text_subtle)
                .child(Icon::new(IconName::Sparkles).xsmall())
                .child(div().flex_1().child(t("AI Mask — pick one or more", "AI 蒙版 · 可多选")))
                .when(n > 0 && !busy, |d| {
                    d.child(
                        div()
                            .id("ai-pick-clear")
                            .cursor_pointer()
                            .hover(|s| s.text_color(p.text))
                            .child(t("Clear", "清除"))
                            .on_click(move |_, _, cx| st_clear.update(cx, |s, cx| {
                                s.prefs.panels.ai_pick.clear();
                                cx.notify();
                            })),
                    )
                }),
        )
        .child(h_flex().flex_wrap().gap_1().children(chips))
        .child(
            h_flex().gap_2().child(
                Button::new("ai-mask-create")
                    .xsmall()
                    .primary()
                    .icon(Icon::new(IconName::Sparkles))
                    .label(if n > 0 { format!("{} ({n})", t("Create", "生成")) } else { t("Create", "生成").to_string() })
                    .loading(busy)
                    .disabled(busy || n == 0)
                    .tooltip(crate::contract::AI_MASK.note().unwrap_or_default())
                    .on_click(move |_, _, cx| st_go.update(cx, |s, cx| {
                        let kinds = s.prefs.panels.ai_pick.clone();
                        s.compute_ai_masks(kinds, cx)
                    })),
            )
            .when(busy, |d| d.child(h_flex().gap_1().text_xs().text_color(p.text_muted).child(Spinner::new().xsmall()).child(t("Analyzing…", "正在分析…")))),
        );

    let shapes = mask.shapes.iter().enumerate().map(|(i, shape)| {
        let (icon, label) = match shape {
            MaskShape::Brush(b) => (if b.op == MaskOp::Add { IconName::Brush } else { IconName::Eraser }, format!("{} · {} {}", t("Brush", "画笔"), b.points.len(), t("pts", "点"))),
            MaskShape::Linear(_) => (IconName::Blend, t("Linear gradient", "线性渐变").to_string()),
            MaskShape::Radial(_) if crate::state::is_full(&mask) => (IconName::Square, t("Whole frame", "整幅画面").to_string()),
            MaskShape::Radial(_) => (IconName::CircleDot, t("Radial gradient", "径向渐变").to_string()),
            MaskShape::Ai(a) => (IconName::Sparkles, format!("AI · {}", ai_name(a.kind))),
            MaskShape::Raster(r) => (IconName::Square, format!("{} · {}×{}", t("Raster mask", "栅格蒙版"), r.width, r.height)),
            MaskShape::Copy { .. } => (IconName::Copy, t("Copied mask", "复制的蒙版").to_string()),
        };
        let st = state.clone();
        h_flex()
            .h(px(22.0))
            .px_3()
            .gap_2()
            .text_xs()
            .text_color(p.text_muted)
            .child(Icon::new(icon).xsmall())
            .child(div().flex_1().child(label))
            .child(IconBtn::new(SharedString::from(format!("shape-del-{id}-{i}")), IconName::X, t("Remove", "移除")).size(18.0).on_click(move |_, cx| {
                st.update(cx, |s, cx| {
                    s.edit_layer(t("Remove mask shape", "移除蒙版形状"), id, false, |l| {
                        if i < l.mask.shapes.len() {
                            l.mask.shapes.remove(i);
                        }
                    }, cx)
                })
            }))
    });

    ToolPanel::new(state, "mask", t("Mask", "蒙版"))
        .status(crate::contract::LOCAL_ADJUSTMENTS)
        .modified(!mask.shapes.is_empty() || mask.invert || mask.luma_range.is_some() || mask.color_range.is_some())
        .child(
            h_flex()
                .px_2()
                .gap_0p5()
                .child(tool(CursorTool::Brush))
                .child(tool(CursorTool::Eraser))
                .child(tool(CursorTool::LinearGradient))
                .child(tool(CursorTool::RadialGradient))
                .child(div().w(px(1.0)).h(px(18.0)).mx_1().bg(p.divider))
                .child(cmd("fill", IconName::PaintBucket, t("Fill mask", "填充蒙版"), |m| {
                    m.shapes = vec![MaskShape::Radial(RadialGradient { op: MaskOp::Add, center: [0.5, 0.5], radius: [2.0, 2.0], rotation: 0.0, feather: 0.0, inverted: false })]
                }))
                .child(cmd("clear", IconName::Eraser, t("Clear mask", "清除蒙版"), |m| m.shapes.clear()))
                .child(cmd("invert", IconName::Contrast, t("Invert mask", "反相蒙版"), |m| m.invert = !m.invert))
                .child(div().flex_1())
                .child(
                    IconBtn::new("mask-overlay", IconName::ScanEye, t("Display mask", "显示蒙版"))
                        .shortcut("M")
                        .active(overlay)
                        .on_click(move |_, cx| {
                            st_overlay.update(cx, |s, cx| {
                                s.prefs.panels.mask_overlay = !s.prefs.panels.mask_overlay;
                                s.request_render(RenderQuality::Final, cx);
                                cx.notify();
                            })
                        }),
                ),
        )
        // The brush's own settings show only while a brush is in hand.
        .when(matches!(cursor, CursorTool::Brush | CursorTool::Eraser), |d| d.child(brush_settings(state, cx)))
        .child(ai_row)
        .children(shapes)
        .child(div().h(px(4.0)))
        .child(param(state, format!("mask-feather-{id}"), t("Feather", "羽化"), layer_field!(id, mask.feather), 0.0, 1000.0, cx).unit(" px"))
        .child(param(state, format!("mask-refine-{id}"), t("Refine Edge", "精修边缘"), layer_field!(id, mask.refine), 0.0, 100.0, cx))
        .child(param(state, format!("mask-density-{id}"), t("Density", "密度"), layer_field!(id, mask.density), 0.0, 100.0, cx).default_value(100.0).unit("%"))
        .child(refine_row(state, &mask, id, cx))
        .when(mask.luma_range.is_some(), |d| d.child(luma_fields(state, layer, cx)))
        .when(mask.color_range.is_some(), |d| d.child(color_range_fields(state, layer, cx)))
}

/// Limits on the mask, as switches: each one, once on, opens its sliders below.
fn refine_row(state: &Entity<AppState>, mask: &Mask, id: u64, cx: &App) -> impl IntoElement + use<> {
    let p = pal(cx).clone();
    let chip = |key: &'static str, icon: IconName, label: &'static str, on: bool, f: fn(&mut Mask, bool)| {
        let st = state.clone();
        h_flex()
            .id(SharedString::from(format!("mask-limit-{key}-{id}")))
            .h(px(22.0))
            .px_2()
            .gap_1()
            .rounded(px(11.0))
            .border_1()
            .text_xs()
            .cursor_pointer()
            .when(on, |d| d.bg(p.accent_soft).border_color(p.accent).text_color(p.accent))
            .when(!on, |d| d.border_color(p.edge).text_color(p.text_muted).hover(|s| s.bg(p.hover).text_color(p.text)))
            .child(Icon::new(icon).xsmall())
            .child(label)
            .on_click(move |_, _, cx| st.update(cx, |s, cx| s.edit_layer(label, id, false, |l| f(&mut l.mask, !on), cx)))
    };
    h_flex()
        .px_3()
        .pt_2()
        .pb_1()
        .gap_1()
        .child(div().w(px(52.0)).text_xs().text_color(p.text_subtle).child(t("Limit", "细化")))
        .child(chip("luma", IconName::SunMedium, t("Luma Range", "亮度范围"), mask.luma_range.is_some(), |m, on| m.luma_range = on.then(LumaRange::default)))
        .child(chip("color", IconName::Pipette, t("Color Range", "颜色范围"), mask.color_range.is_some(), |m, on| m.color_range = on.then(ColorRange::default)))
}

/// The luma range's sliders, shown in the mask panel while the limit is on.
fn luma_fields(state: &Entity<AppState>, layer: &Layer, cx: &App) -> impl IntoElement + use<> {
    let id = layer.id;
    let range = layer.mask.luma_range;
    let field = |label: &'static str, key: &'static str, get: fn(&LumaRange) -> f32, set: fn(&mut LumaRange, f32)| {
        let binding = crate::state::Binding::new(
            move |a: &AdjustmentSet| a.layers.iter().find(|l| l.id == id).and_then(|l| l.mask.luma_range).map(|r| get(&r) * 255.0).unwrap_or_default(),
            move |a: &mut AdjustmentSet, v: f32| {
                if let Some(l) = a.layers.iter_mut().find(|l| l.id == id) {
                    set(l.mask.luma_range.get_or_insert_default(), v / 255.0);
                }
            },
        );
        param(state, format!("luma-{key}-{id}"), label, binding, 0.0, 255.0, cx).disabled(range.is_none())
    };
    v_flex()
        .child(sub_head(IconName::SunMedium, t("Luma Range", "亮度范围"), cx))
        .child(field(t("Shadow Falloff", "阴影衰减"), "lo", |r| r.low_outer, |r, v| r.low_outer = v.min(r.low_inner)))
        .child(field(t("Shadows", "阴影"), "li", |r| r.low_inner, |r, v| r.low_inner = v.clamp(r.low_outer, r.high_inner)))
        .child(field(t("Highlights", "高光"), "hi", |r| r.high_inner, |r, v| r.high_inner = v.clamp(r.low_inner, r.high_outer)))
        .child(field(t("Highlight Falloff", "高光衰减"), "ho", |r| r.high_outer, |r, v| r.high_outer = v.max(r.high_inner)))
}

/// Restricts the mask to a hue band, as Capture One's color range masks do;
/// shown in the mask panel while the limit is on.
fn color_range_fields(state: &Entity<AppState>, layer: &Layer, cx: &App) -> impl IntoElement + use<> {
    let id = layer.id;
    let range = layer.mask.color_range.clone();
    let off = range.is_none();
    let field = |label: &'static str, key: &'static str, min: f32, max: f32, get: fn(&ColorRange) -> f32, set: fn(&mut ColorRange, f32)| {
        let binding = crate::state::Binding::new(
            move |a: &AdjustmentSet| a.layers.iter().find(|l| l.id == id).and_then(|l| l.mask.color_range.as_ref()).map(get).unwrap_or_default(),
            move |a: &mut AdjustmentSet, v: f32| {
                if let Some(l) = a.layers.iter_mut().find(|l| l.id == id) {
                    set(l.mask.color_range.get_or_insert_default(), v);
                }
            },
        );
        param(state, format!("mcr-{key}-{id}"), label, binding, min, max, cx).disabled(off)
    };
    v_flex()
        .child(sub_head(IconName::Pipette, t("Color Range", "颜色范围"), cx))
        .when_some(range, |d, r| d.child(div().px_3().pb_1().child(crate::tools::color::hue_range_bar(&r, cx))))
        .child(field(t("Center", "中心"), "hue", 0.0, 360.0, |r| r.hue, |r, v| r.hue = v).unit("°").track(Track::Gradient(crate::tools::color::hue_stops())))
        .child(field(t("Range", "范围"), "w", 5.0, 180.0, |r| r.width, |r, v| r.width = v).unit("°").default_value(40.0))
        .child(field(t("Smoothness", "平滑度"), "sm", 0.0, 60.0, |r| r.smoothness, |r, v| r.smoothness = v).default_value(15.0))
        .child(field(t("Min. Saturation", "最低饱和度"), "ms", 0.0, 1.0, |r| r.min_saturation, |r, v| r.min_saturation = v).decimals(2))
}

/// A small heading inside the mask panel for the sliders of one limit.
fn sub_head(icon: IconName, label: &'static str, cx: &App) -> impl IntoElement + use<> {
    let p = pal(cx).clone();
    h_flex().px_3().pt_2().pb_0p5().gap_1().text_xs().text_color(p.text_muted).child(Icon::new(icon).xsmall()).child(label)
}

/// Brush size, hardness, opacity and flow, shown under the mask tools while
/// the brush or the eraser is in hand.
fn brush_settings(state: &Entity<AppState>, cx: &App) -> impl IntoElement + use<> {
    let pr = state.read(cx).prefs.panels.clone();
    let slider = |id: &'static str, label: &'static str, value: f32, min: f32, max: f32, default: f32, unit: &'static str, f: fn(&mut crate::state::PanelPrefs, f32)| {
        let st = state.clone();
        ParamSlider::new(id, label, value, min, max).default_value(default).unit(unit).on_change(move |v, _, cx| {
            st.update(cx, |s, cx| {
                f(&mut s.prefs.panels, v);
                cx.notify();
            })
        })
    };
    let st = state.clone();
    v_flex()
        .pb_1()
        .child(slider("brush-size", t("Size", "大小"), pr.brush_size * 100.0, 0.5, 40.0, 5.0, "%", |p, v| p.brush_size = v / 100.0).decimals(1))
        .child(slider("brush-hard", t("Hardness", "硬度"), pr.brush_hardness, 0.0, 100.0, 50.0, "", |p, v| p.brush_hardness = v))
        .child(slider("brush-opacity", t("Opacity", "不透明度"), pr.brush_opacity, 1.0, 100.0, 100.0, "%", |p, v| p.brush_opacity = v))
        .child(slider("brush-flow", t("Flow", "流量"), pr.brush_flow, 1.0, 100.0, 100.0, "%", |p, v| p.brush_flow = v))
        .child(switch_row("brush-auto", t("Auto Mask", "自动蒙版"), pr.brush_auto_mask, move |v, _, cx| {
            st.update(cx, |s, cx| {
                s.prefs.panels.brush_auto_mask = v;
                cx.notify();
            })
        }, cx))
}
