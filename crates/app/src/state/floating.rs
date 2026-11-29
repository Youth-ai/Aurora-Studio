//! Tool panels floated over the window, as in Adobe's apps: a panel such as
//! History or Nodes can leave its sidebar and stay on screen across stages and
//! tabs. The list lives in the workspace layout, so it is saved with it.

use gpui_kit::Context;

use super::{AppState, FloatingPanel};

/// Smallest and largest floating panel, in window pixels.
pub const MIN_W: f32 = 220.0;
pub const MAX_W: f32 = 900.0;
pub const MIN_H: f32 = 120.0;
pub const MAX_H: f32 = 1400.0;
/// Space kept between a panel pulled in from the right and the window edge.
const EDGE: f32 = 12.0;
/// Each new panel opens this far below and right of the last, so none hides another.
const CASCADE: f32 = 28.0;

thread_local! {
    /// Set by a move or resize, cleared once it is saved, so the mouse-up that
    /// ends any other click does not write the settings file.
    static UNSAVED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Where the next floated panel goes, given the ones already out.
fn next_place(out: &[FloatingPanel]) -> FloatingPanel {
    let base = FloatingPanel::default();
    let n = out.len() as f32;
    FloatingPanel { y: base.y + n * CASCADE, ..base }
}

impl AppState {
    pub fn floating_panels(&self) -> &[FloatingPanel] {
        &self.prefs.settings.workspace.floating
    }

    pub fn panel_floating(&self, id: &str) -> bool {
        self.floating_panels().iter().any(|f| f.id == id)
    }

    /// Takes a panel out of its sidebar and floats it, open, over the window.
    pub fn float_panel(&mut self, id: &str, cx: &mut Context<Self>) {
        if self.panel_floating(id) {
            self.raise_floating(id, cx);
            return;
        }
        let out = &mut self.prefs.settings.workspace.floating;
        let place = next_place(out);
        out.push(FloatingPanel { id: id.to_string(), ..place });
        self.prefs.panels.collapsed.retain(|c| *c != id);
        self.save_settings();
        cx.notify();
    }

    /// Puts a floating panel back in its sidebar.
    pub fn dock_panel(&mut self, id: &str, cx: &mut Context<Self>) {
        self.prefs.settings.workspace.floating.retain(|f| f.id != id);
        self.save_settings();
        cx.notify();
    }

    /// Brings a floating panel in front of the others.
    pub fn raise_floating(&mut self, id: &str, cx: &mut Context<Self>) {
        let out = &mut self.prefs.settings.workspace.floating;
        if let Some(i) = out.iter().position(|f| f.id == id)
            && i + 1 != out.len()
        {
            let f = out.remove(i);
            out.push(f);
            cx.notify();
        }
    }

    /// Moves a floating panel while it is dragged; `save_floating` writes it out on release.
    pub fn move_floating(&mut self, id: &str, x: f32, y: f32, cx: &mut Context<Self>) {
        if let Some(f) = self.prefs.settings.workspace.floating.iter_mut().find(|f| f.id == id) {
            f.x = x;
            f.y = y;
            UNSAVED.set(true);
            cx.notify();
        }
    }

    pub fn resize_floating(&mut self, id: &str, w: f32, h: f32, cx: &mut Context<Self>) {
        if let Some(f) = self.prefs.settings.workspace.floating.iter_mut().find(|f| f.id == id) {
            f.w = w.clamp(MIN_W, MAX_W);
            f.h = h.clamp(MIN_H, MAX_H);
            UNSAVED.set(true);
            cx.notify();
        }
    }

    /// Saves where the floating panels are once a move or resize ends.
    pub fn save_floating(&mut self) {
        if UNSAVED.replace(false) {
            self.save_settings();
        }
    }
}

/// Keeps a panel's title bar reachable inside a window of `view` size.
pub fn clamp_into(f: &FloatingPanel, view: (f32, f32)) -> (f32, f32, f32, f32) {
    let w = f.w.clamp(MIN_W, MAX_W).min(view.0.max(MIN_W));
    let h = f.h.clamp(MIN_H, MAX_H).min((view.1 - 40.0).max(MIN_H));
    let x = f.x.clamp(0.0, (view.0 - w - EDGE).max(0.0));
    let y = f.y.clamp(32.0, (view.1 - 40.0).max(32.0));
    (x, y, w, h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_panels_cascade() {
        let a = next_place(&[]);
        let b = next_place(&[FloatingPanel { id: "history".into(), ..a.clone() }]);
        assert_eq!((b.x, b.y - a.y), (a.x, CASCADE));
    }

    #[test]
    fn a_panel_dragged_off_screen_keeps_its_title_bar_in_view() {
        let f = FloatingPanel { id: "nodes".into(), x: 5000.0, y: -300.0, w: 300.0, h: 360.0 };
        let (x, y, w, _) = clamp_into(&f, (1600.0, 1000.0));
        assert_eq!((x, y, w), (1600.0 - 300.0 - EDGE, 32.0, 300.0));
        let f = FloatingPanel { y: 5000.0, ..f };
        assert_eq!(clamp_into(&f, (1600.0, 1000.0)).1, 960.0);
    }
}
