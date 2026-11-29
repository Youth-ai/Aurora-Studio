//! Tool panels floated over the window, as in Adobe's apps. Each one keeps its
//! own header (title, reset, put back), is moved by that header, resized by
//! its corner, and stays on screen across stages and tabs.
//!
//! They live inside the main window rather than in windows of their own: on
//! Windows a second top-level window drops behind the main one as soon as the
//! main one is clicked, which defeats a panel meant to stay in view.

use std::cell::Cell;

use gpui_kit::assets::IconName;
use gpui_kit::component::{Icon, Sizable as _, v_flex};
use gpui_kit::{
    AnyElement, App, AppContext as _, Entity, InteractiveElement, IntoElement, MouseButton, ParentElement, Render, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use crate::state::AppState;
use crate::state::floating::clamp_into;
use crate::theme::pal;

/// A floating panel being moved by its header. `grab` is where in the header
/// the pointer took hold, so the panel does not jump to the pointer.
pub struct FloatMove {
    pub id: &'static str,
    pub grab: Cell<(f32, f32)>,
}

/// A floating panel being resized by its corner.
pub struct FloatResize {
    id: &'static str,
    origin: (f32, f32),
}

/// The drag image: nothing, since the panel itself follows the pointer.
pub struct NoDragImage;

impl Render for NoDragImage {
    fn render(&mut self, _: &mut Window, _: &mut gpui_kit::Context<Self>) -> impl IntoElement {
        div()
    }
}

/// Starts moving a floating panel from its header; see `ToolPanel`.
pub fn header_drag<E: StatefulInteractiveElement>(header: E, state: &Entity<AppState>, id: &'static str) -> E {
    let st = state.clone();
    let save = state.clone();
    let save_out = state.clone();
    header
        .on_drag(FloatMove { id, grab: Cell::new((0.0, 0.0)) }, move |d, offset, _, cx| {
            d.grab.set((f32::from(offset.x), f32::from(offset.y)));
            cx.new(|_| NoDragImage)
        })
        .on_drag_move::<FloatMove>(move |e, _, cx| {
            let d = e.drag(cx);
            let (id, (gx, gy)) = (d.id, d.grab.get());
            let (x, y) = (f32::from(e.event.position.x) - gx, f32::from(e.event.position.y) - gy);
            st.update(cx, |s, cx| s.move_floating(id, x, y, cx));
        })
        .on_mouse_up(MouseButton::Left, move |_, _, cx| save.update(cx, |s, _| s.save_floating()))
        .on_mouse_up_out(MouseButton::Left, move |_, _, cx| save_out.update(cx, |s, _| s.save_floating()))
}

/// The floating panels, back to front, positioned in window pixels.
pub fn layer(state: &Entity<AppState>, window: &mut Window, cx: &mut App) -> Vec<AnyElement> {
    let p = pal(cx).clone();
    let view = window.viewport_size();
    let view = (f32::from(view.width), f32::from(view.height));
    let panels = state.read(cx).floating_panels().to_vec();
    panels
        .iter()
        .filter_map(|f| {
            let id = crate::tools::floatable(&f.id)?;
            let body = crate::tools::render_floating(id, state, window, cx)?;
            let (x, y, w, h) = clamp_into(f, view);
            let (raise, resize, save, save_out) = (state.clone(), state.clone(), state.clone(), state.clone());
            // Fades in when floated, and again when its stage comes back.
            Some(crate::motion::enter(
                SharedString::from(format!("float-{id}-in")),
                v_flex()
                    .id(SharedString::from(format!("float-{id}")))
                    .absolute()
                    .left(px(x))
                    .top(px(y))
                    .w(px(w))
                    .h(px(h))
                    .rounded(px(6.0))
                    .overflow_hidden()
                    .bg(p.panel)
                    .border_1()
                    .border_color(p.edge)
                    .shadow_lg()
                    // Nothing under a floating panel takes its clicks or scrolls.
                    .occlude()
                    .on_mouse_down(MouseButton::Left, move |_, _, cx| raise.update(cx, |s, cx| s.raise_floating(id, cx)))
                    // The panel's own header moves it; its content scrolls under it.
                    .child(div().flex_1().min_h_0().child(body))
                    .child(
                        // Resize from the bottom-right corner.
                        div()
                            .id(SharedString::from(format!("float-{id}-resize")))
                            .absolute()
                            .right_0()
                            .bottom_0()
                            .size(px(14.0))
                            .flex()
                            .items_center()
                            .justify_center()
                            .cursor_nwse_resize()
                            .text_color(p.text_subtle)
                            .child(Icon::new(IconName::GripVertical).xsmall().opacity(0.6))
                            .on_drag(FloatResize { id, origin: (x, y) }, |_, _, _, cx| cx.new(|_| NoDragImage))
                            .on_drag_move::<FloatResize>(move |e, _, cx| {
                                let d = e.drag(cx);
                                let (id, (ox, oy)) = (d.id, d.origin);
                                let (w, h) = (f32::from(e.event.position.x) - ox, f32::from(e.event.position.y) - oy);
                                resize.update(cx, |s, cx| s.resize_floating(id, w, h, cx));
                            })
                            .on_mouse_up(MouseButton::Left, move |_, _, cx| save.update(cx, |s, _| s.save_floating()))
                            .on_mouse_up_out(MouseButton::Left, move |_, _, cx| save_out.update(cx, |s, _| s.save_floating())),
                    ),
                0.0,
            )
            .into_any_element())
        })
        .collect()
}
