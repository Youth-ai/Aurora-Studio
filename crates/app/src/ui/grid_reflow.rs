//! Reflow animation for the library grid when its column count changes.
//!
//! Cells never fly across rows. A cell that stays on the same screen row slides
//! along it to its new column. Which rows share a screen row depends on what
//! the grid holds still (see [`Pin`]): the current image's row while a zoom
//! keeps it centered, the top or the bottom when the scroll is pinned there.
//! A cell pushed to another row slides off the end of its old row (a fading
//! copy, the "ghost") while it slides into its new row from the opposite side:
//! zooming in, the last cell of a row is pushed out to the right and comes in
//! from the left on the row below, so the rows read as one strip being wrapped.
//!
//! Offsets are in columns, so they stay right while the cell size itself is
//! still springing during a Ctrl+wheel zoom.

use std::collections::HashMap;
use std::time::Instant;

use aurora_engine::ImageId;

/// How long a slide takes, in seconds, before Preferences' motion speed.
const RUN: f32 = 0.28;
/// Rows either side of the anchor that animate; farther ones are off screen.
const REACH: isize = 24;

/// A cell drawn `from` columns away from its place, easing back to it.
#[derive(Clone, Copy, Debug)]
struct Shift {
    from: f32,
    start: Instant,
}

/// A copy of a cell sliding out of the row it was pushed out of.
#[derive(Clone, Copy, Debug)]
pub struct Ghost {
    pub id: ImageId,
    /// Row of the new layout it is drawn on: the screen row the cell left.
    pub row: usize,
    from: f32,
    to: f32,
    start: Instant,
}

/// The rows that stay put on screen while the column count changes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pin {
    /// The grid is scrolled to its top (or fits): row `n` stays row `n`.
    Top,
    /// A zoom keeps this image's row centered.
    Image(ImageId),
    /// The grid is scrolled to its end: the last rows line up.
    Bottom,
}

#[derive(Default)]
pub struct Reflow {
    /// Columns and order last drawn.
    layout: Option<(usize, Vec<ImageId>)>,
    shifts: HashMap<ImageId, Shift>,
    ghosts: Vec<Ghost>,
}

fn progress(start: Instant, now: Instant) -> f32 {
    let run = RUN * crate::motion::speed();
    if run <= 0.0 { 1.0 } else { (now.saturating_duration_since(start).as_secs_f32() / run).min(1.0) }
}

/// Ease-out cubic: starts with the push, settles without overshoot.
fn ease(t: f32) -> f32 {
    1.0 - (1.0 - t).powi(3)
}

impl Reflow {
    /// Takes the layout about to be drawn. A new column count over the same
    /// images starts the slides; anything else (a filter, a sort) just snaps.
    pub fn update(&mut self, ids: &[ImageId], per_row: usize, pin: Pin, now: Instant) {
        self.shifts.retain(|_, s| progress(s.start, now) < 1.0);
        self.ghosts.retain(|g| progress(g.start, now) < 1.0);
        let same_images = self.layout.as_ref().is_some_and(|(_, old)| old.as_slice() == ids);
        match self.layout.as_ref().map(|(n, _)| *n) {
            Some(old) if old == per_row && same_images => return,
            Some(old) if same_images && crate::motion::speed() > 0.0 => self.plan(old, per_row, ids, pin, now),
            _ => {
                self.shifts.clear();
                self.ghosts.clear();
            }
        }
        self.layout = Some((per_row, ids.to_vec()));
    }

    fn plan(&mut self, a: usize, b: usize, ids: &[ImageId], pin: Pin, now: Instant) {
        let (a, b) = (a.max(1), b.max(1));
        // The old and the new row drawn at the same place on screen. Taking the
        // current image's row while the scroll is pinned to the top would count
        // every row above it as moved, and the top row would slide in whole.
        let last = |n: usize| (ids.len().max(1) - 1) / n;
        let (r0c, r1c) = match pin {
            Pin::Top => (0, 0),
            Pin::Bottom => (last(a) as isize, last(b) as isize),
            Pin::Image(c) => {
                let ci = ids.iter().position(|i| *i == c).unwrap_or(0);
                ((ci / a) as isize, (ci / b) as isize)
            }
        };
        for (i, id) in ids.iter().enumerate() {
            let (r0, c0) = ((i / a) as isize, (i % a) as f32);
            let (r1, c1) = ((i / b) as isize, (i % b) as f32);
            let (rel0, rel1) = (r0 - r0c, r1 - r1c);
            if rel0.abs() > REACH && rel1.abs() > REACH {
                self.shifts.remove(id);
                continue;
            }
            // Where it is on screen now, in columns, if it was still sliding.
            let seen = c0 + self.offset(*id, now);
            if rel0 == rel1 {
                let from = seen - c1;
                if from.abs() > 1e-3 {
                    self.shifts.insert(*id, Shift { from, start: now });
                } else {
                    self.shifts.remove(id);
                }
                continue;
            }
            // Pushed down a row (zoom in): out to the right, in from the left.
            // Pulled up a row (zoom out): out to the left, in from the right.
            let down = rel1 > rel0;
            let ghost_row = r1c + rel0;
            if ghost_row >= 0 {
                let to = if down { b as f32 } else { -1.0 };
                self.ghosts.retain(|g| g.id != *id);
                self.ghosts.push(Ghost { id: *id, row: ghost_row as usize, from: seen, to, start: now });
            }
            let enter = if down { -1.0 } else { b as f32 };
            self.shifts.insert(*id, Shift { from: enter - c1, start: now });
        }
    }

    /// How many columns `id` is drawn away from its place.
    pub fn offset(&self, id: ImageId, now: Instant) -> f32 {
        self.shifts.get(&id).map_or(0.0, |s| s.from * (1.0 - ease(progress(s.start, now))))
    }

    /// Cells sliding out of `row`: id, column (fractional) and opacity.
    pub fn ghosts_in(&self, row: usize, now: Instant) -> impl Iterator<Item = (ImageId, f32, f32)> + '_ {
        self.ghosts.iter().filter(move |g| g.row == row).map(move |g| {
            let e = ease(progress(g.start, now));
            (g.id, g.from + (g.to - g.from) * e, 1.0 - e)
        })
    }

    pub fn active(&self) -> bool {
        !self.shifts.is_empty() || !self.ghosts.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(n: u64) -> Vec<ImageId> {
        // Another test may have turned motion off for the whole process.
        crate::motion::set_speed(1.0);
        (0..n).map(ImageId).collect()
    }

    #[test]
    fn zooming_in_pushes_row_ends_down_and_shifts_the_rest_along_their_row() {
        let order = ids(200);
        let mut r = Reflow::default();
        let t0 = Instant::now();
        r.update(&order, 10, Pin::Image(ImageId(95)), t0);
        assert!(!r.active(), "first layout snaps");
        r.update(&order, 9, Pin::Image(ImageId(95)), t0);
        // Anchor row: 90 stays at column 0, 95 stays at column 5.
        assert_eq!(r.offset(ImageId(90), t0), 0.0);
        assert_eq!(r.offset(ImageId(95), t0), 0.0);
        // 99 was the end of the anchor row; now it starts the next one,
        // entering from just left of column 0 ...
        assert_eq!(r.offset(ImageId(99), t0), -1.0);
        // ... while a copy leaves the anchor row (row 10 now) to the right.
        let out: Vec<_> = r.ghosts_in(10, t0).collect();
        assert_eq!(out, vec![(ImageId(99), 9.0, 1.0)]);
        // The row above slides left by one: 89 goes from column 9 to 8.
        assert_eq!(r.offset(ImageId(89), t0), 1.0);
    }

    #[test]
    fn zooming_out_pulls_row_starts_up_from_the_right() {
        let order = ids(200);
        let mut r = Reflow::default();
        let t0 = Instant::now();
        r.update(&order, 9, Pin::Image(ImageId(95)), t0);
        r.update(&order, 10, Pin::Image(ImageId(95)), t0);
        // 99 was column 0 of the row below the anchor; now it ends the anchor row.
        assert_eq!(r.offset(ImageId(99), t0), 10.0 - 9.0);
        let out: Vec<_> = r.ghosts_in(10, t0).collect();
        assert_eq!(out, vec![(ImageId(99), 0.0, 1.0)]);
    }

    #[test]
    fn at_the_top_only_row_ends_wrap_and_the_first_row_holds_still() {
        // The grid cannot center a current image near its top, so rows keep
        // their place from the top down whatever image is current.
        let order = ids(40);
        let mut r = Reflow::default();
        let t0 = Instant::now();
        r.update(&order, 10, Pin::Top, t0);
        r.update(&order, 9, Pin::Top, t0);
        for i in 0..9 {
            assert_eq!(r.offset(ImageId(i), t0), 0.0, "image {i} of the first row stays");
        }
        assert_eq!(r.offset(ImageId(9), t0), -1.0, "only its last image wraps to the next row");
        assert_eq!(r.ghosts_in(0, t0).map(|g| g.0).collect::<Vec<_>>(), vec![ImageId(9)]);
        assert_eq!(r.offset(ImageId(10), t0), -1.0, "row two slides right by one");

        // Pinning a current image on the last row instead moves the whole first
        // row but its last image: what the browser must not pick while
        // scrolled to the top.
        let mut wrong = Reflow::default();
        wrong.update(&order, 10, Pin::Image(ImageId(36)), t0);
        wrong.update(&order, 9, Pin::Image(ImageId(36)), t0);
        assert!((0..9).all(|i| wrong.offset(ImageId(i), t0) != 0.0));
    }

    #[test]
    fn at_the_bottom_the_last_rows_line_up() {
        let order = ids(40);
        let mut r = Reflow::default();
        let t0 = Instant::now();
        r.update(&order, 10, Pin::Bottom, t0);
        r.update(&order, 9, Pin::Bottom, t0);
        // Old last row 30..39 is new row 4 (36..39) plus the end of row 3.
        assert_eq!(r.offset(ImageId(39), t0), 9.0 - 3.0, "the last image slides along the last row");
        assert!(r.ghosts_in(4, t0).count() > 0, "images pulled up leave the last row");
    }

    #[test]
    fn slides_settle_and_a_new_filter_snaps() {
        let order = ids(50);
        let mut r = Reflow::default();
        let t0 = Instant::now();
        r.update(&order, 5, Pin::Top, t0);
        r.update(&order, 4, Pin::Top, t0);
        assert!(r.active());
        let later = t0 + std::time::Duration::from_secs(2);
        r.update(&order, 4, Pin::Top, later);
        assert!(!r.active(), "finished slides are dropped");
        r.update(&order, 3, Pin::Top, later);
        r.update(&order[..10], 2, Pin::Top, later);
        assert!(!r.active(), "a different set of images does not animate");
    }
}
