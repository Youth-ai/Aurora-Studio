//! Drag-to-select in the thumbnail grid: where each cell sits, and which cells
//! a dragged rectangle touches.
//!
//! Positions are in the grid's content space (origin at the list's top-left,
//! past its padding, before scrolling), so a rectangle keeps its start while
//! the grid scrolls under it and cells scrolled out of view stay selectable.

use std::rc::Rc;

use aurora_engine::ImageId;

/// The grid as last laid out: one entry per visible image, row by row.
#[derive(Clone, Debug, Default)]
pub struct GridGeom {
    pub ids: Rc<Vec<ImageId>>,
    pub per_row: usize,
    /// Left edge of the first column.
    pub inset: f32,
    /// Distance from one column to the next.
    pub pitch: f32,
    pub cell_w: f32,
    /// Top of each row and its height (cells sit on the row's bottom).
    pub row_tops: Vec<f32>,
    pub row_heights: Vec<f32>,
    /// Space under each row's cells.
    pub row_bottom: f32,
    /// Height of each image's cell, in `ids` order.
    pub cell_heights: Vec<f32>,
}

/// An axis-aligned rectangle as `(left, top, right, bottom)`.
pub type Rect = (f32, f32, f32, f32);

pub fn rect_between(a: (f32, f32), b: (f32, f32)) -> Rect {
    (a.0.min(b.0), a.1.min(b.1), a.0.max(b.0), a.1.max(b.1))
}

fn overlaps(a: Rect, b: Rect) -> bool {
    a.0 < b.2 && b.0 < a.2 && a.1 < b.3 && b.1 < a.3
}

impl GridGeom {
    /// Where the `i`-th image's cell is.
    pub fn cell_rect(&self, i: usize) -> Option<Rect> {
        let per_row = self.per_row.max(1);
        let (row, col) = (i / per_row, i % per_row);
        let (top, h) = (*self.row_tops.get(row)?, *self.row_heights.get(row)?);
        let bottom = top + h - self.row_bottom;
        let left = self.inset + col as f32 * self.pitch;
        Some((left, bottom - self.cell_heights.get(i).copied().unwrap_or(h), left + self.cell_w, bottom))
    }

    /// The image whose cell is under `p`, if any; gaps between cells are empty.
    pub fn hit(&self, p: (f32, f32)) -> Option<ImageId> {
        (0..self.ids.len()).find(|i| self.cell_rect(*i).is_some_and(|r| p.0 >= r.0 && p.0 < r.2 && p.1 >= r.1 && p.1 < r.3)).map(|i| self.ids[i])
    }

    /// Every image whose cell the rectangle touches, in grid order.
    pub fn within(&self, r: Rect) -> Vec<ImageId> {
        let per_row = self.per_row.max(1);
        let mut out = Vec::new();
        for (row, (top, h)) in self.row_tops.iter().zip(&self.row_heights).enumerate() {
            if top + h <= r.1 || *top >= r.3 {
                continue;
            }
            let end = ((row + 1) * per_row).min(self.ids.len());
            for i in row * per_row..end {
                if self.cell_rect(i).is_some_and(|c| overlaps(c, r)) {
                    out.push(self.ids[i]);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geom() -> GridGeom {
        // Two rows of three 100px cells, 8px apart; the second row is shorter.
        GridGeom {
            ids: Rc::new((1..=5).map(ImageId).collect()),
            per_row: 3,
            inset: 10.0,
            pitch: 108.0,
            cell_w: 100.0,
            row_tops: vec![0.0, 150.0],
            row_heights: vec![150.0, 120.0],
            row_bottom: 4.0,
            cell_heights: vec![146.0, 100.0, 146.0, 116.0, 116.0],
        }
    }

    #[test]
    fn a_dragged_rectangle_takes_the_cells_it_touches_and_not_the_gaps() {
        let g = geom();
        assert_eq!(g.hit((15.0, 10.0)), Some(ImageId(1)));
        assert_eq!(g.hit((113.0, 10.0)), None, "the gap between columns is empty");
        assert_eq!(g.hit((150.0, 20.0)), None, "above a short cell is empty");
        assert_eq!(g.hit((150.0, 60.0)), Some(ImageId(2)));
        assert_eq!(g.hit((300.0, 200.0)), None, "the second row has no third cell");

        assert_eq!(g.within(rect_between((0.0, 0.0), (5.0, 400.0))), Vec::<ImageId>::new(), "left of the first column");
        assert_eq!(g.within(rect_between((200.0, 140.0), (50.0, 160.0))), vec![ImageId(1), ImageId(2), ImageId(4), ImageId(5)]);
        assert_eq!(g.within(rect_between((112.0, 0.0), (114.0, 400.0))), Vec::<ImageId>::new(), "a sliver inside the gap");
        assert_eq!(g.within(rect_between((150.0, 0.0), (151.0, 1.0))), Vec::<ImageId>::new(), "above the short second cell");
    }
}
