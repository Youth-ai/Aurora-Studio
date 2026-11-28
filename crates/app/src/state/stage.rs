//! Workflow stages: Import → Cull → Develop → Export.
//!
//! A stage is a way of arranging the window for one step of the work, not a
//! separate mode with its own data: every stage edits the same catalog. Import
//! is the in-window Import workspace (`AppState::importing`). The other three
//! each remember their own view arrangement (browser, tools, tab), so going back
//! to a stage puts things where the user left them.

use gpui_kit::Context;
use gpui_kit::assets::IconName;
use serde::{Deserialize, Serialize};

use super::settings::{browser_from, browser_name, tab_from, tab_id};
use super::{AppState, BrowserMode, ToolTab};
use crate::i18n::t;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Stage {
    Import,
    Cull,
    #[default]
    Develop,
    Export,
}

impl Stage {
    pub const ALL: [Stage; 4] = [Stage::Import, Stage::Cull, Stage::Develop, Stage::Export];

    pub fn id(self) -> &'static str {
        match self {
            Stage::Import => "import",
            Stage::Cull => "cull",
            Stage::Develop => "develop",
            Stage::Export => "export",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Stage::Import => t("Import", "导入"),
            Stage::Cull => t("Cull", "选片"),
            Stage::Develop => t("Develop", "调色"),
            Stage::Export => t("Export", "导出"),
        }
    }

    pub fn icon(self) -> IconName {
        match self {
            Stage::Import => IconName::ImageDown,
            Stage::Cull => IconName::LayoutGrid,
            Stage::Develop => IconName::Palette,
            Stage::Export => IconName::Upload,
        }
    }

    pub fn from_index(i: u8) -> Option<Stage> {
        Stage::ALL.get(i as usize).copied()
    }

    /// The arrangement a stage starts with before the user changes it.
    fn default_view(self) -> Option<StageView> {
        // Cull and Export have their own sidebars; only the browser layout matters.
        let view = |browser: BrowserMode| StageView {
            browser: browser_name(browser).into(),
            show_inspector: true,
            tab: tab_id(ToolTab::Library),
            multi: false,
        };
        match self {
            // Several selected images show side by side, the way culling compares near-duplicates.
            Stage::Cull => Some(StageView { multi: true, ..view(BrowserMode::Grid) }),
            Stage::Export => Some(view(BrowserMode::Filmstrip)),
            // Develop starts from whatever the window shows; Import has its own view.
            Stage::Develop | Stage::Import => None,
        }
    }
}

/// What a stage remembers. Tab customisation (order, hidden and user tabs)
/// belongs to the workspace and is shared by every stage.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StageView {
    pub browser: String,
    pub show_inspector: bool,
    pub tab: String,
    pub multi: bool,
}

impl AppState {
    /// The stage the window shows. Import wins while its workspace is open.
    pub fn stage(&self) -> Stage {
        if self.importing { Stage::Import } else { self.stage }
    }

    fn stage_view(&self) -> StageView {
        StageView {
            browser: browser_name(self.prefs.view.browser).into(),
            show_inspector: self.prefs.view.show_inspector,
            tab: tab_id(self.tool_tab),
            multi: self.prefs.view.multi,
        }
    }

    fn load_stage_view(&mut self, to: Stage, v: &StageView) {
        self.prefs.view.browser = browser_from(&v.browser);
        self.prefs.view.multi = v.multi;
        // The tool inspector and its tab belong to Develop alone.
        if to != Stage::Develop {
            return;
        }
        self.prefs.view.show_inspector = v.show_inspector;
        if let Some(tab) = tab_from(&v.tab)
            && !self.tab_hidden(tab)
        {
            self.tool_tab = tab;
        }
    }

    /// Switches among Cull, Develop and Export. Opening Import needs the
    /// workspace's Import view, so the window does that and then calls this
    /// only to close it (`to` is never `Import` here).
    pub fn enter_stage(&mut self, to: Stage, cx: &mut Context<Self>) {
        debug_assert!(to != Stage::Import);
        self.importing = false;
        if to != self.stage {
            let leaving = self.stage_view();
            self.prefs.settings.stage_views.insert(self.stage.id().into(), leaving);
            let next = self.prefs.settings.stage_views.get(to.id()).cloned().or_else(|| to.default_view());
            if let Some(v) = next {
                self.load_stage_view(to, &v);
            }
            self.stage = to;
            self.save_settings();
        }
        cx.notify();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stages_keep_their_toolbar_order_and_ids() {
        let ids: Vec<_> = Stage::ALL.iter().map(|s| s.id()).collect();
        assert_eq!(ids, ["import", "cull", "develop", "export"]);
        for (i, s) in Stage::ALL.iter().enumerate() {
            assert_eq!(Stage::from_index(i as u8), Some(*s));
        }
        assert_eq!(Stage::from_index(4), None);
    }

    #[test]
    fn cull_starts_on_the_grid_and_export_on_the_filmstrip() {
        let cull = Stage::Cull.default_view().unwrap();
        assert_eq!(cull.browser, browser_name(BrowserMode::Grid));
        assert!(cull.multi);
        let export = Stage::Export.default_view().unwrap();
        assert_eq!(export.browser, browser_name(BrowserMode::Filmstrip));
        assert!(Stage::Develop.default_view().is_none());
    }

    #[test]
    fn a_saved_view_survives_a_settings_round_trip() {
        let v = StageView { browser: "grid".into(), show_inspector: false, tab: "Output".into(), multi: true };
        let json = serde_json::to_string(&v).unwrap();
        assert_eq!(serde_json::from_str::<StageView>(&json).unwrap(), v);
    }
}
