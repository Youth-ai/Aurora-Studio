//! Batch actions of the Cull page: verdicts on the selection, picking out the
//! rejects and the picks. Ratings stay the catalog's own (`ImageInfo::rating`,
//! -1 rejected); there is no separate pick flag, so a pick is 4 stars or more,
//! as the progress panel counts them.

use std::collections::BTreeSet;

use aurora_engine::{CollectionKind, CullFilterCriteria, CullScore, ImageId};
use gpui_kit::Context;

use super::AppState;
use crate::i18n::t;

/// Rating at which an image counts as a pick.
pub const PICK_MIN: i8 = 4;

/// Ids of the rejected images in `images` (id, rating), in order.
pub fn rejected_ids(images: &[(ImageId, i8)]) -> Vec<ImageId> {
    images.iter().filter(|(_, r)| *r < 0).map(|(id, _)| *id).collect()
}

/// Ids of the picks in `images` (id, rating), in order.
pub fn pick_ids(images: &[(ImageId, i8)]) -> Vec<ImageId> {
    images.iter().filter(|(_, r)| *r >= PICK_MIN).map(|(id, _)| *id).collect()
}

/// The rating to write for a click on `want`: the same verdict on every image
/// clears it, anything else sets it.
pub fn verdict_rating(current: &[i8], want: i8) -> i8 {
    if want != 0 && !current.is_empty() && current.iter().all(|r| *r == want) { 0 } else { want }
}

/// Name of the album made from picks: the source collection and the date.
pub fn picks_album_name(collection: &str, date: &str) -> String {
    let base = if collection.trim().is_empty() { t("Picks", "精选").to_string() } else { format!("{} {}", t("Picks", "精选"), collection.trim()) };
    format!("{base} {date}")
}

impl AppState {
    fn visible_ratings(&self) -> Vec<(ImageId, i8)> {
        self.visible_images().iter().map(|i| (i.id, i.rating)).collect()
    }

    /// Visible rejected images that are not in the trash yet.
    pub fn cull_rejected(&self) -> Vec<ImageId> {
        let mut v = rejected_ids(&self.visible_ratings());
        v.retain(|id| !self.library.trash.contains(id));
        v
    }

    pub fn cull_picks(&self) -> Vec<ImageId> {
        pick_ids(&self.visible_ratings())
    }

    /// The images a verdict applies to: the selection, or the current image.
    pub fn verdict_targets(&self) -> Vec<ImageId> {
        let mut ids: Vec<ImageId> = self.library.images.iter().map(|i| i.id).filter(|id| self.library.selection.contains(id)).collect();
        if ids.is_empty() {
            ids.extend(self.library.current);
        }
        ids
    }

    /// Rates (1 ..= 5), rejects (-1) or clears (0) the verdict targets. Clicking
    /// the verdict they all already carry clears it. Moves on after a single
    /// image when the culling auto-advance preference is on.
    pub fn cull_verdict(&mut self, want: i8, cx: &mut Context<Self>) {
        let targets = self.verdict_targets();
        if targets.is_empty() {
            return;
        }
        let current: Vec<i8> = targets.iter().filter_map(|id| self.info(*id).map(|i| i.rating)).collect();
        let new = verdict_rating(&current, want);
        self.library.selection = targets.iter().copied().collect();
        self.set_rating(new, cx);
        if targets.len() == 1 && new != 0 && self.prefs.settings.cull_auto_advance {
            self.step(1, cx);
        }
    }

    /// Selects every visible rejected image.
    pub fn select_rejected(&mut self, cx: &mut Context<Self>) {
        let ids = self.cull_rejected();
        if ids.is_empty() {
            return;
        }
        let first = ids[0];
        self.library.selection = ids.into_iter().collect::<BTreeSet<_>>();
        // Show a rejected image, so the current one is never outside the selection.
        if self.library.current.is_none_or(|c| !self.library.selection.contains(&c)) {
            self.set_current(first, cx);
        }
        cx.notify();
    }

    /// Moves the visible rejected images to the library trash (not the disk);
    /// they come back from the Trash collection.
    pub fn trash_rejected(&mut self, cx: &mut Context<Self>) {
        let ids = self.cull_rejected();
        if ids.is_empty() {
            return;
        }
        self.library.selection = ids.into_iter().collect::<BTreeSet<_>>();
        self.toggle_trash_selection(cx);
    }

    /// Puts the visible picks in a new album and stays in the current collection.
    pub fn album_from_picks(&mut self, cx: &mut Context<Self>) {
        let ids = self.cull_picks();
        if ids.is_empty() {
            return;
        }
        let prev = self.library.active_collection;
        let source = self.node(prev).map(|n| if n.user { n.name.clone() } else { crate::i18n::builtin(&n.name) }).unwrap_or_default();
        let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
        let name = picks_album_name(&source, &super::import_link::iso_date(secs));
        let album = self.create_collection(None, CollectionKind::Album, Some(name), cx);
        self.add_to_album(album, &ids, cx);
        self.set_active_collection(prev, cx);
    }

    /// Evaluates Assisted Culling scores for visible images not yet scored.
    pub fn evaluate_cull_scores(&mut self, cx: &mut Context<Self>) {
        let targets: Vec<ImageId> = self
            .visible_images()
            .into_iter()
            .map(|i| i.id)
            .filter(|id| !self.cull_scores.contains_key(id))
            .collect();
        for id in targets {
            let adj = self.editor.edits.get(&id).map(|e| e.adj.clone()).unwrap_or_default();
            let Ok(thumb) = self.engine.thumbnail(id, &adj, 320) else {
                continue;
            };
            let eyes = self.eyes.get(&id).copied();
            let score = aurora_engine::evaluate_cull_score(
                &thumb.pixels,
                thumb.width,
                thumb.height,
                eyes,
            );
            self.cull_scores.insert(id, score);
        }
        cx.notify();
    }

    /// Selects visible images flagged as rejects by AI culling criteria,
    /// respecting manual `user_select` overrides.
    pub fn select_ai_rejects(&mut self, criteria: CullFilterCriteria, cx: &mut Context<Self>) {
        self.evaluate_cull_scores(cx);
        let ids: Vec<ImageId> = self
            .visible_images()
            .into_iter()
            .map(|i| i.id)
            .filter(|id| !self.library.trash.contains(id))
            .filter(|id| {
                self.cull_scores
                    .get(id)
                    .is_some_and(|s| s.is_rejected_by(&criteria))
            })
            .collect();
        if ids.is_empty() {
            self.notify(t("AI Culling: no rejects found", "AI 选片：未发现废片"), cx);
            return;
        }
        let count = ids.len();
        let first = ids[0];
        self.library.selection = ids.into_iter().collect::<BTreeSet<_>>();
        if self.library.current.is_none_or(|c| !self.library.selection.contains(&c)) {
            self.set_current(first, cx);
        }
        self.notify(format!("{} {count} {}", t("Selected", "已选中"), t("AI-flagged rejects", "张 AI 建议废片")), cx);
    }

    /// Records a manual `userSelect` override for the current image's culling score.
    pub fn set_cull_user_override(&mut self, keep: bool, cx: &mut Context<Self>) {
        if let Some(id) = self.library.current {
            self.cull_scores
                .entry(id)
                .or_insert_with(CullScore::default)
                .user_select = Some(keep);
            cx.notify();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(n: u64) -> ImageId {
        ImageId(n)
    }

    #[test]
    fn rejects_and_picks_are_told_apart() {
        let imgs = [(id(1), -1), (id(2), 0), (id(3), 4), (id(4), 5), (id(5), 3), (id(6), -1)];
        assert_eq!(rejected_ids(&imgs), vec![id(1), id(6)]);
        assert_eq!(pick_ids(&imgs), vec![id(3), id(4)]);
        assert!(pick_ids(&[]).is_empty());
    }

    #[test]
    fn a_repeated_verdict_clears_it() {
        assert_eq!(verdict_rating(&[3], 3), 0);
        assert_eq!(verdict_rating(&[3, 3], 3), 0);
        assert_eq!(verdict_rating(&[3, 2], 3), 3);
        assert_eq!(verdict_rating(&[-1], -1), 0);
        assert_eq!(verdict_rating(&[2], 0), 0);
        assert_eq!(verdict_rating(&[], 4), 4);
    }

    #[test]
    fn the_album_name_uses_the_collection_and_date() {
        let n = picks_album_name("Wedding", "2026-11-28");
        assert!(n.contains("Wedding") && n.ends_with("2026-11-28"));
        assert!(!picks_album_name("  ", "2026-11-28").contains("  "));
    }
}
