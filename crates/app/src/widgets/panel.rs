//! A collapsible tool panel with a header of tool actions, as in Capture One's
//! tool tabs. Opening and closing animate the measured height with a spring.

use std::rc::Rc;

use gpui_kit::assets::IconName;
use gpui_kit::base::MotionReveal;
use gpui_kit::component::{
    Icon, Sizable as _, h_flex,
    scroll::ScrollableElement as _,
    menu::{ContextMenuExt as _, PopupMenuItem},
    tooltip::Tooltip,
    v_flex,
};
use gpui_kit::AppContext as _;
use gpui_kit::{
    AnyElement, App, Entity, InteractiveElement, IntoElement, ParentElement, RenderOnce, SharedString,
    StatefulInteractiveElement, Styled, Window, div, prelude::FluentBuilder as _, px, radians,
};

use crate::motion;
use crate::state::AppState;
use crate::state::panel_order::{DropAt, before_for};
use crate::theme::{metrics, pal};

type Handler = Rc<dyn Fn(&mut Window, &mut App)>;

/// A tool panel being dragged by its header to a new place in its tab; also its drag image.
#[derive(Clone)]
pub struct DraggedPanel {
    pub id: &'static str,
    title: SharedString,
}

impl gpui_kit::Render for DraggedPanel {
    fn render(&mut self, _: &mut Window, cx: &mut gpui_kit::Context<Self>) -> impl IntoElement {
        let p = pal(cx).clone();
        h_flex()
            .gap_1p5()
            .w(px(220.0))
            .h(px(metrics::panel_header()))
            .px_2()
            .rounded(px(4.0))
            .bg(p.raised)
            .border_1()
            .border_color(p.accent)
            .shadow_md()
            .text_xs()
            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
            .text_color(p.text)
            .child(Icon::new(IconName::GripVertical).xsmall().text_color(p.text_subtle))
            .child(self.title.clone())
    }
}

pub struct HeaderAction {
    id: &'static str,
    icon: IconName,
    tip: SharedString,
    active: bool,
    on_click: Handler,
}

impl HeaderAction {
    pub fn new(id: &'static str, icon: IconName, tip: impl Into<SharedString>, f: impl Fn(&mut Window, &mut App) + 'static) -> Self {
        Self { id, icon, tip: tip.into(), active: false, on_click: Rc::new(f) }
    }

    pub fn active(mut self, active: bool) -> Self {
        self.active = active;
        self
    }
}

#[derive(IntoElement)]
pub struct ToolPanel {
    state: Entity<AppState>,
    id: &'static str,
    title: SharedString,
    badge: Option<SharedString>,
    status: crate::contract::Status,
    force_open: bool,
    modified: bool,
    actions: Vec<HeaderAction>,
    content: Vec<AnyElement>,
    padded: bool,
}

impl ToolPanel {
    pub fn new(state: &Entity<AppState>, id: &'static str, title: impl Into<SharedString>) -> Self {
        Self {
            state: state.clone(),
            id,
            title: title.into(),
            badge: None,
            status: crate::contract::Status::Ready,
            force_open: false,
            modified: false,
            actions: Vec::new(),
            content: Vec::new(),
            padded: true,
        }
    }

    /// Marks that the tool differs from its defaults; shows a dot in the header.
    pub fn modified(mut self, modified: bool) -> Self {
        self.modified = modified;
        self
    }

    pub fn badge(mut self, badge: impl Into<SharedString>) -> Self {
        self.badge = Some(badge.into());
        self
    }

    /// Shows how far the engine implements this tool (`catalog.md`), with the
    /// gap as a tooltip.
    pub fn status(mut self, status: crate::contract::Status) -> Self {
        self.status = status;
        self
    }

    /// Shows the content regardless of the remembered collapsed state, e.g. while searching.
    pub fn force_open(mut self, force: bool) -> Self {
        self.force_open = force;
        self
    }

    pub fn action(mut self, action: HeaderAction) -> Self {
        self.actions.push(action);
        self
    }

    /// Adds the standard reset action.
    pub fn on_reset(self, f: impl Fn(&mut Window, &mut App) + 'static) -> Self {
        self.action(HeaderAction::new("reset", IconName::RotateCcw, crate::i18n::t("Reset", "复位"), f))
    }

    /// Adds the standard auto action.
    pub fn on_auto(self, f: impl Fn(&mut Window, &mut App) + 'static) -> Self {
        self.action(HeaderAction::new("auto", IconName::Sparkles, crate::i18n::t("Auto", "自动"), f))
    }

    pub fn child(mut self, child: impl IntoElement) -> Self {
        self.content.push(child.into_any_element());
        self
    }

    pub fn children(mut self, children: impl IntoIterator<Item = impl IntoElement>) -> Self {
        self.content.extend(children.into_iter().map(|c| c.into_any_element()));
        self
    }
}

impl ToolPanel {
    /// The panel floated over the window: its header moves it and can put it
    /// back; the content is always open and scrolls under the header.
    fn render_floating(self, cx: &App) -> AnyElement {
        let p = pal(cx).clone();
        let id = self.id;
        let st = self.state.clone();
        let button = |key: &str, icon: IconName, tip: SharedString, active: bool, f: Handler| {
            div()
                .id(SharedString::from(format!("float-{id}-{key}")))
                .size(px(20.0))
                .flex()
                .items_center()
                .justify_center()
                .rounded(px(3.0))
                .text_color(if active { p.accent } else { p.text_subtle })
                .hover(|s| s.bg(p.pressed).text_color(p.text))
                .tooltip(move |window, cx| Tooltip::new(tip.clone()).build(window, cx))
                // Buttons in the header do not start a move.
                .on_mouse_down(gpui_kit::MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .on_click(move |_, window, cx| {
                    cx.stop_propagation();
                    f(window, cx)
                })
                .child(Icon::new(icon).xsmall())
        };
        let header = h_flex()
            .id(SharedString::from(format!("float-{id}-header")))
            .h(px(metrics::panel_header() + 2.0))
            .flex_shrink_0()
            .px_2()
            .gap_1p5()
            .bg(p.raised)
            .border_b_1()
            .border_color(p.divider)
            .cursor_grab()
            .child(Icon::new(IconName::GripVertical).xsmall().text_color(p.text_subtle))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .whitespace_nowrap()
                    .text_ellipsis()
                    .text_xs()
                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                    .text_color(p.text)
                    .child(self.title.clone()),
            )
            .when_some(self.badge.clone(), |this, b| {
                this.child(div().px_1().rounded(px(3.0)).bg(p.well).text_xs().text_color(p.text_muted).child(b))
            })
            .children(self.actions.into_iter().map(|a| button(a.id, a.icon, a.tip.clone(), a.active, a.on_click.clone())))
            .child(button(
                "dock",
                IconName::PanelRightClose,
                crate::i18n::t("Put Back in Sidebar", "放回侧栏").into(),
                false,
                Rc::new(move |_, cx| st.update(cx, |s, cx| s.dock_panel(id, cx))),
            ));
        let header = crate::ui::floating::header_drag(header, &self.state, id);
        v_flex()
            .size_full()
            .child(header)
            .child(
                div()
                    .id(SharedString::from(format!("float-{id}-scroll")))
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scrollbar()
                    .child(v_flex().w_full().when(self.padded, |this| this.py_1p5()).bg(p.panel).children(self.content)),
            )
            .into_any_element()
    }
}

impl RenderOnce for ToolPanel {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let p = pal(cx).clone();
        if crate::tools::floatable(self.id).is_some() && self.state.read(cx).panel_floating(self.id) {
            return self.render_floating(cx);
        }
        let floatable = crate::tools::floatable(self.id).is_some();
        let open = self.force_open || !self.state.read(cx).prefs.panels.collapsed.contains(self.id);
        let progress = motion::toggle(motion::key(self.id, "open"), open, motion::PANEL, window, cx);
        let id = self.id;
        let state = self.state.clone();
        let dot = motion::toggle(motion::key(id, "dot"), self.modified, motion::FLOW, window, cx);

        let pinned = self.state.read(cx).panel_pinned(id);
        let group = SharedString::from(format!("panel-g-{id}"));
        let title = self.title.clone();
        let header = h_flex()
            .id(SharedString::from(format!("panel-{id}-header")))
            .group(group.clone())
            .h(px(metrics::panel_header()))
            .px_2()
            .gap_1p5()
            .bg(p.raised)
            .border_t_1()
            .border_color(p.edge)
            .cursor_pointer()
            .hover(|s| s.bg(p.hover))
            // Drag the header to move the panel within its tab.
            .on_drag(DraggedPanel { id, title }, {
                let state = self.state.clone();
                move |d, _, _, cx| {
                    state.update(cx, |s, cx| s.start_drag(Some(d.id), cx));
                    let d = d.clone();
                    cx.new(|_| d)
                }
            })
            .on_click(move |e: &gpui_kit::ClickEvent, _, cx| {
                // Alt-click keeps only this panel open, as in Capture One.
                let solo = e.modifiers().alt && crate::tools::QUICK_PANELS.contains(&id);
                state.update(cx, |s, cx| if solo { s.solo_panel(id, cx) } else { s.toggle_panel(id, cx) })
            })
            .child(
                Icon::new(IconName::ChevronRight)
                    .xsmall()
                    .text_color(p.text_subtle)
                    .rotate(radians(std::f32::consts::FRAC_PI_2 * progress)),
            )
            .child(
                // Long titles truncate so the header's buttons stay on screen in a narrow inspector.
                div()
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .whitespace_nowrap()
                    .text_ellipsis()
                    .text_xs()
                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                    .text_color(p.text)
                    .child(self.title.clone()),
            )
            .when(dot > 0.02, |this| {
                // The "changed" dot pops in and out instead of blinking.
                this.child(div().size(px(5.0)).flex().items_center().justify_center().child(div().size(px(5.0 * dot.min(1.2))).rounded_full().bg(p.accent.opacity(dot.min(1.0)))))
            })
            .when_some(self.badge.clone(), |this, b| {
                this.child(div().px_1().rounded(px(3.0)).bg(p.well).text_xs().text_color(p.text_muted).child(b))
            })
            .when_some(self.status.chip().zip(self.status.note()), |this, (chip, note)| {
                let color = match self.status {
                    crate::contract::Status::Partial(..) => p.warning,
                    crate::contract::Status::Pending(..) => p.accent,
                    _ => p.text_subtle,
                };
                this.child(
                    div()
                        .id(SharedString::from(format!("panel-{id}-status")))
                        .px_1()
                        .rounded(px(3.0))
                        .border_1()
                        .border_color(color.opacity(0.45))
                        .text_size(px(10.0))
                        .text_color(color)
                        .child(chip)
                        .tooltip(move |window, cx| Tooltip::new(note).build(window, cx)),
                )
            })
            .children(self.actions.into_iter().map(|a| {
                let f = a.on_click.clone();
                let tip = a.tip.clone();
                div()
                    .id(SharedString::from(format!("panel-{id}-{}", a.id)))
                    .size(px(20.0))
                    .flex()
                    .items_center()
                    .justify_center()
                    .rounded(px(3.0))
                    .text_color(if a.active { p.accent } else { p.text_subtle })
                    .hover(|s| s.bg(p.pressed).text_color(p.text))
                    .tooltip(move |window, cx| Tooltip::new(tip.clone()).build(window, cx))
                    .on_click(move |_, window, cx| {
                        cx.stop_propagation();
                        f(window, cx)
                    })
                    .child(Icon::new(a.icon).xsmall())
            }))
            .child({
                // Pinned panels show the pin; the rest show it on hover only.
                let st = self.state.clone();
                div()
                    .id(SharedString::from(format!("panel-{id}-pin")))
                    .size(px(20.0))
                    .flex()
                    .items_center()
                    .justify_center()
                    .rounded(px(3.0))
                    .text_color(if pinned { p.accent } else { p.text_subtle })
                    .when(!pinned, |d| d.opacity(0.0).group_hover(group.clone(), |s| s.opacity(1.0)))
                    .hover(|s| s.bg(p.pressed).text_color(p.text))
                    .tooltip(move |window, cx| {
                        Tooltip::new(if pinned { crate::i18n::t("Unpin", "取消置顶") } else { crate::i18n::t("Pin to Top", "置顶") }).build(window, cx)
                    })
                    .on_click(move |_, _, cx| {
                        cx.stop_propagation();
                        st.update(cx, |s, cx| s.toggle_pin(id, cx))
                    })
                    .child(Icon::new(IconName::Pin).xsmall())
            })
            .when(floatable, |this| {
                // Float the panel over the window; shown on hover like the pin.
                let st = self.state.clone();
                this.child(
                    div()
                        .id(SharedString::from(format!("panel-{id}-float")))
                        .size(px(20.0))
                        .flex()
                        .items_center()
                        .justify_center()
                        .rounded(px(3.0))
                        .text_color(p.text_subtle)
                        .opacity(0.0)
                        .group_hover(group.clone(), |s| s.opacity(1.0))
                        .hover(|s| s.bg(p.pressed).text_color(p.text))
                        .tooltip(|window, cx| Tooltip::new(crate::i18n::t("Float Panel", "浮动面板")).build(window, cx))
                        .on_click(move |_, _, cx| {
                            cx.stop_propagation();
                            st.update(cx, |s, cx| s.float_panel(id, cx))
                        })
                        .child(Icon::new(IconName::ExternalLink).xsmall()),
                )
            });

        // Right-click: pin, fold the others, or put this panel on the Quick tab.
        let header = {
            let st = self.state.clone();
            let quickable = crate::tools::tab_panel(id).is_some();
            header
                .context_menu(move |menu, window, cx| {
                    let s = st.read(cx);
                    let pinned = s.panel_pinned(id);
                    let current = s.tool_tab;
                    let in_current = s.tab_panels(current).iter().any(|p| p == id);
                    let (d, e, f, g, h) = (st.clone(), st.clone(), st.clone(), st.clone(), st.clone());
                    let fl = st.clone();
                    let menu = menu
                        .item(
                            PopupMenuItem::new(if pinned { crate::i18n::t("Unpin", "取消置顶") } else { crate::i18n::t("Pin to Top", "置顶") })
                                .on_click(move |_, _, cx| g.update(cx, |s, cx| s.toggle_pin(id, cx))),
                        )
                        .when(floatable, |m| {
                            m.item(PopupMenuItem::new(crate::i18n::t("Float Panel", "浮动面板")).on_click(move |_, _, cx| fl.update(cx, |s, cx| s.float_panel(id, cx))))
                        });
                    if !quickable {
                        return menu;
                    }
                    let tabs = st.clone();
                    menu.separator()
                        .item(PopupMenuItem::new(crate::i18n::t("Show Only This Panel  (Alt-click)", "仅展开此面板（Alt+单击）")).on_click(move |_, _, cx| d.update(cx, |s, cx| s.solo_panel(id, cx))))
                        .item(PopupMenuItem::new(crate::i18n::t("Expand All Panels", "展开全部面板")).on_click(move |_, _, cx| e.update(cx, |s, cx| s.set_all_panels(true, cx))))
                        .item(PopupMenuItem::new(crate::i18n::t("Collapse All Panels", "折叠全部面板")).on_click(move |_, _, cx| f.update(cx, |s, cx| s.set_all_panels(false, cx))))
                        .separator()
                        // Capture One lets any tool go on any tab; here that is
                        // the Quick tab and the tabs the user made.
                        .submenu(crate::i18n::t("Add to Tab", "添加到页签"), window, cx, move |mut sub, _, cx| {
                            let s = tabs.read(cx);
                            for tab in s.panel_tabs() {
                                let on = s.tab_panels(tab).iter().any(|p| p == id);
                                let st = tabs.clone();
                                sub = sub.item(
                                    PopupMenuItem::new(s.tab_name(tab))
                                        .checked(on)
                                        .on_click(move |_, _, cx| st.update(cx, |s, cx| s.toggle_tab_panel(tab, id, cx))),
                                );
                            }
                            let st = tabs.clone();
                            sub.separator().item(PopupMenuItem::new(crate::i18n::t("New Tab with This Panel…", "用此面板新建页签…")).on_click(
                                move |_, window, cx| crate::ui::workspaces::new_tab_dialog(&st, vec![id.to_string()], window, cx),
                            ))
                        })
                        .when(in_current, |m| {
                            m.item(
                                PopupMenuItem::new(crate::i18n::t("Remove from This Tab", "从此页签移除"))
                                    .on_click(move |_, _, cx| h.update(cx, |s, cx| s.toggle_tab_panel(current, id, cx))),
                            )
                        })
                })
                .into_any_element()
        };

        let body = v_flex()
            .w_full()
            .when(self.padded, |this| this.py_1p5())
            .bg(p.panel)
            .children(self.content)
            .into_any_element();

        v_flex()
            .w_full()
            .border_b_1()
            .border_color(p.divider)
            .child(header)
            .child(MotionReveal::new(SharedString::from(format!("panel-{id}-reveal")), progress, body))
            .into_any_element()
    }
}

/// A labeled row for non-slider controls inside a panel.
pub fn row(label: impl Into<SharedString>, control: impl IntoElement, cx: &App) -> AnyElement {
    let p = pal(cx);
    h_flex()
        .min_h(px(metrics::row() + 2.0))
        .px_3()
        .gap_2()
        .child(div().w(px(metrics::LABEL_W)).flex_shrink_0().text_xs().text_color(p.text_muted).child(label.into()))
        .child(div().flex_1().min_w_0().child(control))
        .into_any_element()
}

/// A small caption separating groups inside a panel.
pub fn caption(text: impl Into<SharedString>, cx: &App) -> AnyElement {
    let p = pal(cx);
    h_flex()
        .px_3()
        .pt_2()
        .pb_0p5()
        .gap_2()
        .text_xs()
        .text_color(p.text_subtle)
        .child(div().flex_shrink_0().child(text.into()))
        .child(div().flex_1().h(px(1.0)).bg(p.edge))
        .into_any_element()
}

/// The panels of one tab in the user's order: pinned panels first, then the
/// order they were dragged into. Each panel is a drop target that puts the
/// dragged panel in front of it; the space under the last one takes it to the end.
pub struct PanelStack {
    state: Entity<AppState>,
    head: Vec<AnyElement>,
    items: Vec<(&'static str, AnyElement)>,
    /// A section with another stack under it: a short drop zone and no reset link.
    inner: bool,
    /// Panels of earlier sections in the same tab, so the reset link covers them too.
    also: Vec<&'static str>,
}

impl PanelStack {
    pub fn new(state: &Entity<AppState>) -> Self {
        Self { state: state.clone(), head: Vec::new(), items: Vec::new(), inner: false, also: Vec::new() }
    }

    /// Marks this as a section followed by another stack in the same tab.
    pub fn inner(mut self) -> Self {
        self.inner = true;
        self
    }

    /// Panel ids of earlier sections of this tab, reset along with this one.
    pub fn also_resets(mut self, ids: impl IntoIterator<Item = &'static str>) -> Self {
        self.also.extend(ids);
        self
    }

    /// The panel ids this stack holds, in built-in order.
    pub fn ids(&self) -> Vec<&'static str> {
        self.items.iter().map(|(id, _)| *id).collect()
    }

    /// Content above the panels that does not move (a search field, a note).
    pub fn head(mut self, el: impl IntoElement) -> Self {
        self.head.push(el.into_any_element());
        self
    }

    /// A panel by the id its `ToolPanel` uses, in its built-in place.
    pub fn panel(mut self, id: &'static str, el: impl IntoElement) -> Self {
        self.items.push((id, el.into_any_element()));
        self
    }

    pub fn panel_when(self, cond: bool, id: &'static str, el: impl FnOnce() -> AnyElement) -> Self {
        if cond { self.panel(id, el()) } else { self }
    }

    pub fn render(self, cx: &App) -> AnyElement {
        let p = pal(cx).clone();
        let natural: Vec<&'static str> = self.items.iter().map(|(id, _)| *id).collect();
        let order = self.state.read(cx).arranged_panels(&natural);
        let all: Vec<&'static str> = order.iter().chain(self.also.iter()).copied().collect();
        let custom = !self.inner && self.state.read(cx).panel_order_custom(&all);
        let pins = order.iter().take_while(|id| self.state.read(cx).panel_pinned(id)).count();
        let shown: Rc<Vec<&'static str>> = Rc::new(order.clone());
        let mut items = self.items;
        let drag = self.state.read(cx).panel_drag.clone();
        let dragging = cx.has_active_drag() && drag.dragged.is_some();
        // The drop line floats over the gap between panels, so nothing moves
        // under the pointer while the user looks for the place.
        let line = move |top: bool| {
            div()
                .absolute()
                .left(px(4.0))
                .right(px(4.0))
                .h(px(2.0))
                .rounded(px(1.0))
                .bg(p.accent)
                .when(top, |d| d.top(px(-1.0)))
                .when(!top, |d| d.bottom(px(-1.0)))
        };
        let mut col = v_flex().w_full().children(self.head);
        for (i, id) in order.into_iter().enumerate() {
            // A floated panel is over the window, not in the sidebar.
            if self.state.read(cx).panel_floating(id) {
                continue;
            }
            let Some(at) = items.iter().position(|(n, _)| *n == id) else { continue };
            let (_, el) = items.swap_remove(at);
            let (st, st_drop, shown) = (self.state.clone(), self.state.clone(), shown.clone());
            let source = dragging && drag.dragged == Some(id);
            let marked = match drag.at {
                DropAt::Panel(at, after) if dragging && at == id => Some(after),
                _ => None,
            };
            let wrapper = div()
                .id(SharedString::from(format!("stack-{id}")))
                .relative()
                .w_full()
                .when(source, |d| d.opacity(0.4))
                .on_drag_move::<DraggedPanel>(move |e, _, cx| {
                    if e.bounds.contains(&e.event.position) {
                        let after = e.event.position.y > e.bounds.center().y;
                        let dragged = e.drag(cx).id;
                        st.update(cx, |s, cx| s.hover_panel_drop(dragged, DropAt::Panel(id, after), cx));
                    } else {
                        st.update(cx, |s, cx| s.leave_panel_drop(|at| matches!(at, DropAt::Panel(p, _) if p == id), cx));
                    }
                })
                .on_drop(move |d: &DraggedPanel, _, cx| {
                    st_drop.update(cx, |s, cx| {
                        let after = s.panel_drag.at == DropAt::Panel(id, true);
                        let before = if after { before_for(&shown, d.id, id, true) } else { Some(id) };
                        s.drop_panel(&shown, d.id, before, cx)
                    })
                })
                .child(el)
                .when_some(marked, |d, after| d.child(line(!after)));
            col = match drag.just_moved {
                Some((moved, generation)) if moved == id && !dragging => {
                    use gpui_kit::{Animation, AnimationExt as _, ease_out_quint};
                    let ms = (360.0 * motion::speed()).max(1.0) as u64;
                    col.child(wrapper.with_animation(
                        SharedString::from(format!("stack-moved-{id}-{generation}")),
                        Animation::new(std::time::Duration::from_millis(ms)).with_easing(ease_out_quint()),
                        |d, t| d.opacity(0.4 + 0.6 * t),
                    ))
                }
                _ => col.child(wrapper),
            };
            // A thin accent rule under the last pinned panel marks the pinned group.
            if pins > 0 && i + 1 == pins {
                col = col.child(div().w_full().h(px(2.0)).bg(p.accent.opacity(0.35)));
            }
        }
        let (st, st_hover, st_reset, shown_reset) = (self.state.clone(), self.state.clone(), self.state.clone(), Rc::new(all));
        let end_key = shown.first().copied().unwrap_or("");
        let end_marked = dragging && drag.at == DropAt::End(end_key);
        let end = SharedString::from(format!("stack-end-{end_key}"));
        col.child(
            v_flex()
                .id(end)
                .relative()
                .w_full()
                .min_h(px(if self.inner { 12.0 } else { 40.0 }))
                .when(!self.inner, |d| d.pt_2())
                .items_center()
                .on_drag_move::<DraggedPanel>(move |e, _, cx| {
                    if e.bounds.contains(&e.event.position) {
                        let dragged = e.drag(cx).id;
                        st_hover.update(cx, |s, cx| s.hover_panel_drop(dragged, DropAt::End(end_key), cx));
                    } else {
                        st_hover.update(cx, |s, cx| s.leave_panel_drop(|at| at == DropAt::End(end_key), cx));
                    }
                })
                .on_drop(move |d: &DraggedPanel, _, cx| st.update(cx, |s, cx| s.drop_panel(&shown, d.id, None, cx)))
                .when(end_marked, |d| d.child(line(true)))
                .when(custom, |d| {
                    d.child(
                        h_flex()
                            .id("stack-reset")
                            .gap_1()
                            .px_2()
                            .py_0p5()
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .text_size(px(10.0))
                            .text_color(p.text_subtle)
                            .hover(|s| s.bg(p.hover).text_color(p.text))
                            .on_click(move |_, _, cx| st_reset.update(cx, |s, cx| s.reset_panel_order(&shown_reset, cx)))
                            .child(Icon::new(IconName::ListRestart).xsmall())
                            .child(crate::i18n::t("Reset panel order and pins", "复位面板顺序与置顶")),
                    )
                }),
        )
        .into_any_element()
    }
}
