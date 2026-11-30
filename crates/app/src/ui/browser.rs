//! The image browser: filmstrip, grid and list, with sorting, filtering and search.
//! Every mode virtualizes, so catalogs of any size scroll at full frame rate.

use std::collections::BTreeSet;
use std::rc::Rc;

use gpui_kit::assets::IconName;
use gpui_kit::component::{
    Icon, Sizable as _, VirtualListScrollHandle, h_flex, h_virtual_list,
    input::{Input, InputEvent, InputState},
    menu::{ContextMenuExt as _, PopupMenuItem},
    scroll::{ScrollableElement as _, ScrollbarHandle as _},
    tooltip::Tooltip,
    v_flex, v_virtual_list,
};
use gpui_kit::{
    AppContext as _, ClickEvent, Context, DispatchPhase, Entity, InteractiveElement, IntoElement, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, ObjectFit, ParentElement, Pixels, Point, Render, ScrollEvent, SharedString, StatefulInteractiveElement, Styled, StyledImage as _, Subscription, Window, div,
    img, point, prelude::FluentBuilder as _, px, size,
};
use aurora_engine::{ColorTag, ImageId, ImageInfo};

use super::marquee::{GridGeom, Rect, rect_between};
use crate::i18n::t;
use crate::state::{AppState, BrowserMode, SortKey};
use crate::theme::{hex, hexa, pal};
use crate::widgets::{IconBtn, select};

#[derive(Clone, PartialEq)]
struct BrowserSnapshot {
    images_len: usize,
    current: Option<ImageId>,
    selection_len: usize,
    active_collection: u64,
    filter: crate::state::Filter,
    sort: SortKey,
    sort_desc: bool,
    mode: BrowserMode,
    thumb_size_bits: u32,
    filmstrip_h_bits: u32,
    thumbs_len: usize,
    thumbs_version: u64,
    stacks_len: usize,
    folded_len: usize,
    files_rev: u64,
}

impl BrowserSnapshot {
    fn from_state(s: &AppState) -> Self {
        Self {
            images_len: s.library.images.len(),
            current: s.library.current,
            selection_len: s.library.selection.len(),
            active_collection: s.library.active_collection,
            filter: s.filter.clone(),
            sort: s.sort,
            sort_desc: s.sort_desc,
            mode: s.prefs.view.browser,
            thumb_size_bits: s.prefs.view.thumb_size.to_bits(),
            filmstrip_h_bits: s.prefs.view.filmstrip_height.to_bits(),
            thumbs_len: s.preview_state.thumbs.len(),
            thumbs_version: s.preview_state.thumbs_version,
            stacks_len: s.library.stacks.len(),
            folded_len: s.library.open_stacks.len(),
            files_rev: s.library.files_rev,
        }
    }
}

/// A rectangle dragged across empty grid space; every cell it touches is
/// selected. Shift or Ctrl (Cmd on macOS) adds to what was selected before.
struct Marquee {
    /// Where the drag started, in grid content space.
    start: (f32, f32),
    /// The pointer in the window; the grid may scroll under it.
    pointer: Point<Pixels>,
    /// The selection before the drag.
    base: BTreeSet<ImageId>,
    additive: bool,
    /// Past a few pixels of travel; until then it is a click.
    moved: bool,
    /// When the grid last scrolled under it, so the speed is per second.
    scrolled_at: Option<std::time::Instant>,
}

pub struct Browser {
    state: Entity<AppState>,
    search: Entity<InputState>,
    scroll: VirtualListScrollHandle,
    width: f32,
    height: f32,
    /// The current image the grid last kept in view, so a new one is scrolled to.
    shown_current: Option<ImageId>,
    /// Set by a zoom: keeps the current image centered while cells resize.
    zoom_anchor: bool,
    /// Cells sliding along their rows after the column count changed.
    reflow: super::grid_reflow::Reflow,
    /// Per-row aspect factors reused across grid-size and transition frames.
    grid_layout: GridLayoutCache,
    /// Visible id list reused across frames whose inputs are unchanged.
    visible_ids: VisibleIdsCache,
    /// The grid as last laid out, for drag-to-select.
    grid: GridGeom,
    /// Top-left of the browser body in the window.
    body_origin: (f32, f32),
    /// A drag-to-select in progress.
    marquee: Option<Marquee>,
    last_snapshot: Option<BrowserSnapshot>,
    _subs: Vec<Subscription>,
}

/// Smallest grid cell; the largest is one photo filling the grid.
pub const GRID_MIN: f32 = 80.0;
/// Space a grid cell needs around its image: padding, name and rating rows.
const CELL_PAD_W: f32 = 8.0;
const CELL_PAD_H: f32 = 34.0;
/// Space under each grid row, between its names and the next row's photos.
const CELL_BOTTOM: f32 = 4.0;

fn grid_columns(width: f32, thumb: f32) -> usize {
    ((width - 16.0) / (thumb + CELL_PAD_W)).floor().max(1.0) as usize
}

/// Height of each grid row: its tallest photo (a square slot while a thumbnail
/// is still loading) plus the cell's padding and name rows.
fn grid_row_heights(ids: &[ImageId], per_row: usize, thumb: f32, photo_h: impl Fn(ImageId) -> Option<f32>) -> Vec<f32> {
    let slot = thumb - 8.0;
    ids.chunks(per_row.max(1))
        .map(|row| row.iter().map(|id| photo_h(*id).unwrap_or(slot)).fold(0.0, f32::max) + 8.0 + CELL_PAD_H + CELL_BOTTOM)
        .collect()
}

/// Cached per-row max aspect factor, so a grid-size glide (thumb-size drag) or a
/// Grid<->Filmstrip transition re-scales row heights from cached factors instead
/// of hashing every thumbnail and refitting each cell every frame. The factor
/// map is rebuilt when the list order, column count, thumbnails or files change
/// — `thumbs_version` bumps on every thumbnail insert/replace/remove, so even a
/// same-count replacement (crop) invalidates it. A pure size glide reuses it.
#[derive(Default)]
struct GridLayoutCache {
    ids: Vec<ImageId>,
    per_row: usize,
    thumbs_version: u64,
    files_rev: u64,
    row_max: Vec<f32>,
    hits: u64,
    misses: u64,
}

impl GridLayoutCache {
    /// One height per grid row. `slot` is the square cell size (`thumb - 8`);
    /// `factor_of` yields each photo's fitted height at a unit slot
    /// (`min(h/w, 1)`, or `1.0` while its thumbnail still loads), so a row is
    /// `slot * max(factor) + pad`.
    fn heights<F: Fn(ImageId) -> f32>(
        &mut self,
        ids: &[ImageId],
        per_row: usize,
        slot: f32,
        thumbs_version: u64,
        files_rev: u64,
        factor_of: F,
    ) -> Vec<f32> {
        let per_row = per_row.max(1);
        let rebuild = self.ids != ids
            || self.per_row != per_row
            || self.thumbs_version != thumbs_version
            || self.files_rev != files_rev;
        if rebuild {
            self.ids = ids.to_vec();
            self.per_row = per_row;
            self.thumbs_version = thumbs_version;
            self.files_rev = files_rev;
            self.row_max.clear();
            self.row_max.extend(
                ids.chunks(per_row)
                    .map(|row| row.iter().map(|id| factor_of(*id)).fold(0.0_f32, f32::max)),
            );
            self.misses += 1;
        } else {
            self.hits += 1;
        }
        let pad = 8.0 + CELL_PAD_H + CELL_BOTTOM;
        self.row_max.iter().map(|m| slot * *m + pad).collect()
    }
}

/// Cached visible id list, keyed by [`visible_signature`]. Rebuilds and resorts
/// the whole list only when an input that determines it changes; a grid-size
/// glide, a Grid<->Filmstrip transition or a scroll repaint otherwise pays the
/// full `visible_images()` filter+sort cost every frame (twice per transition).
#[derive(Default)]
pub(crate) struct VisibleIdsCache {
    sig: Option<u64>,
    ids: Rc<Vec<ImageId>>,
    hits: u64,
    misses: u64,
}

impl VisibleIdsCache {
    fn get<F: FnOnce() -> Vec<ImageId>>(&mut self, sig: u64, build: F) -> Rc<Vec<ImageId>> {
        if self.sig == Some(sig) {
            self.hits += 1;
            return self.ids.clone();
        }
        let ids = Rc::new(build());
        self.ids = ids.clone();
        self.sig = Some(sig);
        self.misses += 1;
        ids
    }
}

/// The only collection whose visible list we cache: the built-in All Images
/// collection (`members == None`, derived purely from `library.images` minus
/// trashed plus the filter/sort we fingerprint). Any explicit-members album,
/// smart album, folder, project/group or recent/trash collection has membership
/// that can change under a stable `active_collection` id (add/remove, rule edit,
/// rating/edit affecting a smart query), so it must rebuild every frame.
fn cacheable_collection(s: &AppState) -> bool {
    use aurora_engine::CollectionKind;
    s.node(s.library.active_collection)
        .is_some_and(|n| n.kind == CollectionKind::AllImages && n.members.is_none())
}

/// A fingerprint of every input `AppState::visible_images` reads for the cached
/// All Images case: filter, sort, the active collection, the file-list revision
/// and the trash membership revision, plus stack counts. It deliberately does
/// NOT loop per image; the only per-image metadata that can reorder this list
/// (rating / color tag / edited) is excluded by [`vis_cache_bypass`].
pub(crate) fn visible_signature(s: &AppState) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut h = DefaultHasher::new();
    s.filter.min_rating.hash(&mut h);
    s.filter.color_tag.map(|c| c as u8).hash(&mut h);
    (s.sort as u8).hash(&mut h);
    s.sort_desc.hash(&mut h);
    s.library.active_collection.hash(&mut h);
    s.library.files_rev.hash(&mut h);
    s.library.trash_rev.hash(&mut h);
    s.library.stacks.len().hash(&mut h);
    s.library.open_stacks.len().hash(&mut h);
    h.finish()
}

/// Skip the visible-list cache whenever its result is not fully covered by the
/// O(1) signature: non-All-Images collections (membership/rules can change under
/// the same id), live text search, edited-only, rating/color sort or filter, and
/// stacks whose fold membership isn't in the signature. Rebuilding every frame
/// in those cases is the safe conservative default.
pub(crate) fn vis_cache_bypass(s: &AppState) -> bool {
    !cacheable_collection(s)
        || s.filter.edited_only
        || !s.filter.search.is_empty()
        || matches!(s.sort, SortKey::Custom | SortKey::Rating | SortKey::ColorTag)
        || s.filter.min_rating > -1
        || s.filter.color_tag.is_some()
        || !s.library.stacks.is_empty()
}

/// The visible id list for one `Browser` frame: reuse the cache when the O(1)
/// signature is unchanged, otherwise rebuild from `visible_images`. Shared by
/// the renderer and the regression tests so both exercise the same decision.
pub(crate) fn cached_visible_ids(s: &AppState, cache: &mut VisibleIdsCache) -> Rc<Vec<ImageId>> {
    if vis_cache_bypass(s) {
        return Rc::new(s.visible_images().iter().map(|i| i.id).collect::<Vec<_>>());
    }
    let sig = visible_signature(s);
    cache.get(sig, || s.visible_images().iter().map(|i| i.id).collect())
}

/// The cell size at which one photo fills a grid of this size.
fn grid_fill(width: f32, height: f32, aspect: f32) -> f32 {
    let (w, h) = (width - 16.0 - CELL_PAD_W, height - CELL_PAD_H - 16.0);
    // The cell is a square slot the photo fits inside: a landscape frame fills
    // the width before the height, a portrait one the height before the width.
    let side = if aspect >= 1.0 { w.min(h * aspect) } else { h.min(w / aspect) };
    side.max(GRID_MIN)
}

/// Space above the grid's first row and below its last.
const GRID_PAD_Y: f32 = 8.0;

/// Which rows a column change leaves in place on screen. A zoom centers the
/// current image's row, unless the scroll can't go that far and stops at an
/// end; anything else keeps the scroll position, so rows keep their place
/// from the top, or from the bottom when the grid is scrolled to its end.
fn grid_pin(row_heights: &[f32], current: Option<(usize, ImageId)>, zoom: bool, view_h: f32, scrolled: f32) -> super::grid_reflow::Pin {
    use super::grid_reflow::Pin;
    let content: f32 = row_heights.iter().sum::<f32>() + 2.0 * GRID_PAD_Y;
    let max = (content - view_h).max(0.0);
    let at = match current {
        Some((row, id)) if zoom => {
            let top = GRID_PAD_Y + row_heights[..row.min(row_heights.len())].iter().sum::<f32>();
            let h = row_heights.get(row).copied().unwrap_or(0.0);
            let at = (top + h / 2.0 - view_h / 2.0).clamp(0.0, max);
            if at > 0.5 && at < max - 0.5 {
                return Pin::Image(id);
            }
            at
        }
        _ => scrolled.clamp(0.0, max),
    };
    if max > 0.5 && at >= max - 0.5 { Pin::Bottom } else { Pin::Top }
}

/// One Ctrl+wheel step: the cell grows or shrinks by a ratio, so each notch
/// feels the same at any size.
fn zoomed(size: f32, wheel_px: f32, fill: f32) -> f32 {
    wheel_zoom(size.min(fill), wheel_px, GRID_MIN, fill)
}

/// Scales `size` by Ctrl+wheel travel within `min..=max`; shared with the import grid.
pub fn wheel_zoom(size: f32, wheel_px: f32, min: f32, max: f32) -> f32 {
    (size * (wheel_px / 360.0).exp()).clamp(min, max)
}

impl Browser {
    /// A window position in grid content space.
    fn to_content(&self, p: Point<Pixels>) -> (f32, f32) {
        let off = self.scroll.offset();
        (f32::from(p.x) - self.body_origin.0 - f32::from(off.x), f32::from(p.y) - self.body_origin.1 - GRID_PAD_Y - f32::from(off.y))
    }

    /// The dragged rectangle, in content space, once it is a drag.
    fn marquee_rect(&self) -> Option<Rect> {
        let m = self.marquee.as_ref().filter(|m| m.moved)?;
        Some(rect_between(m.start, self.to_content(m.pointer)))
    }

    /// A press on the grid: on empty space it starts a drag-to-select; on a
    /// cell the cell takes it (click, or drag to a collection).
    fn marquee_begin(&mut self, e: &MouseDownEvent, cx: &mut Context<Self>) {
        let p = self.to_content(e.position);
        if e.click_count > 1 || self.grid.hit(p).is_some() {
            return;
        }
        let m = e.modifiers;
        let base = self.state.read(cx).library.selection.clone();
        self.marquee = Some(Marquee { start: p, pointer: e.position, base, additive: m.shift || m.control || m.platform, moved: false, scrolled_at: None });
    }

    fn marquee_drag(&mut self, pointer: Point<Pixels>, cx: &mut Context<Self>) {
        let end = self.to_content(pointer);
        let grid = &self.grid;
        let Some(m) = self.marquee.as_mut() else { return };
        m.pointer = pointer;
        if !m.moved && (end.0 - m.start.0).abs().max((end.1 - m.start.1).abs()) < 4.0 {
            return;
        }
        m.moved = true;
        let mut sel = if m.additive { m.base.clone() } else { BTreeSet::new() };
        sel.extend(grid.within(rect_between(m.start, end)));
        self.state.update(cx, |s, cx| s.set_selection(sel, cx));
        cx.notify();
    }

    /// Ends a drag-to-select. A plain click on empty space keeps only the
    /// current image; a drag that left the current image out makes the first
    /// selected image current, without scrolling to it.
    fn marquee_end(&mut self, cx: &mut Context<Self>) {
        let Some(m) = self.marquee.take() else { return };
        if !m.moved {
            if !m.additive {
                self.state.update(cx, |s, cx| s.set_selection(BTreeSet::new(), cx));
            }
            return;
        }
        let next = {
            let s = self.state.read(cx);
            let left_out = s.library.current.is_none_or(|c| !s.library.selection.contains(&c));
            left_out.then(|| self.grid.ids.iter().copied().find(|id| s.library.selection.contains(id))).flatten()
        };
        if let Some(id) = next {
            self.shown_current = Some(id);
            self.state.update(cx, |s, cx| s.set_current(id, cx));
        }
        cx.notify();
    }

    /// While a drag-to-select is held above or below the grid, scrolls it
    /// toward the pointer, faster the farther out the pointer is.
    fn marquee_autoscroll(&mut self, cx: &mut Context<Self>) {
        let (top, bottom) = (self.body_origin.1, self.body_origin.1 + self.height);
        let Some(m) = self.marquee.as_mut().filter(|m| m.moved) else { return };
        let (pointer, y) = (m.pointer, f32::from(m.pointer.y));
        let past = if y < top { (y - top).max(-120.0) } else if y > bottom { (y - bottom).min(120.0) } else { 0.0 };
        let now = std::time::Instant::now();
        let dt = m.scrolled_at.map_or(1.0 / 60.0, |t| now.duration_since(t).as_secs_f32().min(0.1));
        m.scrolled_at = (past != 0.0).then_some(now);
        if past == 0.0 {
            return;
        }
        // 15 px/s for every pixel past the edge: a slow creep near it, a page a second far out.
        let step = past * 15.0 * dt;
        let content = self.grid.row_heights.iter().sum::<f32>() + 2.0 * GRID_PAD_Y;
        let min = -(content - self.height).max(0.0);
        let off = self.scroll.offset();
        let next = (f32::from(off.y) - step).clamp(min, 0.0);
        if (next - f32::from(off.y)).abs() < 0.01 {
            return;
        }
        self.scroll.set_offset(point(off.x, px(next)));
        self.marquee_drag(pointer, cx);
        cx.notify();
    }

    /// The largest grid cell: the current photo filling the grid on its own.
    fn fill(&self, cx: &gpui_kit::App) -> f32 {
        let s = self.state.read(cx);
        let aspect = s.library.current.and_then(|id| s.preview_state.thumbs.get(&id)).map_or(1.0, |t| {
            let size = t.size(0);
            size.width.0.max(1) as f32 / size.height.0.max(1) as f32
        });
        grid_fill(self.width, self.height, aspect)
    }

    /// Images per grid row as laid out now; `None` outside the grid.
    pub fn grid_row_len(&self, cx: &gpui_kit::App) -> Option<usize> {
        let s = self.state.read(cx);
        (s.prefs.view.browser == BrowserMode::Grid).then(|| grid_columns(self.width, s.prefs.view.thumb_size.min(self.fill(cx))))
    }

    pub fn new(state: &Entity<AppState>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let search = cx.new(|cx| InputState::new(window, cx).placeholder(t("Search name or keyword", "搜索文件名或关键词")));
        let initial_snap = BrowserSnapshot::from_state(state.read(cx));
        let subs = vec![
            cx.observe(state, |this, state, cx| {
                // Skip full browser re-render during live slider drags when
                // catalog / selection / filter / thumbnails did not change.
                let next = BrowserSnapshot::from_state(state.read(cx));
                if this.last_snapshot.as_ref() != Some(&next) {
                    this.last_snapshot = Some(next);
                    cx.notify();
                }
            }),
            cx.subscribe_in(&search, window, |this, input, e: &InputEvent, _, cx| {
                if let InputEvent::Change = e {
                    let text = input.read(cx).value().to_string();
                    this.state.update(cx, |s, cx| {
                        s.filter.search = text;
                        cx.notify();
                    });
                }
            }),
        ];
        Self {
            state: state.clone(),
            search,
            scroll: VirtualListScrollHandle::new(),
            width: 800.0,
            height: 600.0,
            shown_current: None,
            zoom_anchor: false,
            reflow: Default::default(),
            grid_layout: Default::default(),
            visible_ids: Default::default(),
            grid: GridGeom::default(),
            body_origin: (0.0, 0.0),
            marquee: None,
            last_snapshot: Some(initial_snap),
            _subs: subs,
        }
    }

    fn header(&self, mode: BrowserMode, shown: usize, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let p = pal(cx).clone();
        let s = self.state.read(cx);
        let total = s.library.images.len();
        let selected = s.library.selection.len();
        let filter = s.filter.clone();
        let sort = s.sort;
        let desc = s.sort_desc;
        let thumb = s.prefs.view.thumb_size;
        let fill = self.fill(cx);
        let (st1, st2, st3, st4, st5) = (self.state.clone(), self.state.clone(), self.state.clone(), self.state.clone(), self.state.clone());
        let sorts = vec![
            (SortKey::Name, t("Name", "名称").into()),
            (SortKey::CaptureDate, t("Capture date", "拍摄日期").into()),
            (SortKey::Rating, t("Rating", "评级").into()),
            (SortKey::ColorTag, t("Color tag", "色标").into()),
            (SortKey::FileSize, t("File size", "文件大小").into()),
            (SortKey::Custom, t("Custom", "自定义").into()),
        ];
        let ratings: Vec<(i8, SharedString)> = vec![
            (-1, t("All", "全部").into()),
            (0, t("Unrated+", "未评级及以上").into()),
            (1, "★+".into()),
            (2, "★★+".into()),
            (3, "★★★+".into()),
            (4, "★★★★+".into()),
            (5, "★★★★★".into()),
        ];
        h_flex()
            .h(px(30.0))
            .flex_shrink_0()
            .px_2()
            .gap_2()
            .bg(p.chrome)
            .border_b_1()
            .border_color(p.divider)
            .child(div().text_xs().text_color(p.text_muted).child(if selected > 1 {
                format!("{shown}/{total} · {} {selected}", t("selected", "已选"))
            } else {
                format!("{shown}/{total}")
            }))
            .child(div().w(px(130.0)).child(select("sort", sorts, sort, move |k, _, cx| {
                st1.update(cx, |s, cx| {
                    s.sort = k;
                    cx.notify();
                })
            })))
            .child(
                IconBtn::new("sort-dir", if desc { IconName::ArrowDownWideNarrow } else { IconName::ArrowUpNarrowWide }, t("Sort direction", "排序方向"))
                    .size(22.0)
                    .on_click(move |_, cx| {
                        st2.update(cx, |s, cx| {
                            s.sort_desc = !s.sort_desc;
                            cx.notify();
                        })
                    }),
            )
            .child(div().w(px(110.0)).child(select("rating-filter", ratings, filter.min_rating, move |r, _, cx| {
                st3.update(cx, |s, cx| {
                    s.filter.min_rating = r;
                    cx.notify();
                })
            })))
            .child(h_flex().gap_0p5().children(ColorTag::ALL.iter().map(|tag| {
                let tag = *tag;
                let on = filter.color_tag == Some(tag);
                let st = st4.clone();
                div()
                    .id(SharedString::from(format!("tagf-{tag:?}")))
                    .size(px(14.0))
                    .rounded_full()
                    .cursor_pointer()
                    .border_2()
                    .border_color(if on { p.text } else { gpui_kit::transparent_black() })
                    .when(tag == ColorTag::None, |d| d.bg(p.well).child(div().m(px(3.0)).size(px(4.0)).rounded_full().bg(p.text_subtle)))
                    .when(tag != ColorTag::None, |d| d.bg(hex(tag.rgb())))
                    .on_click(move |_, _, cx| {
                        st.update(cx, |s, cx| {
                            s.filter.color_tag = if s.filter.color_tag == Some(tag) { None } else { Some(tag) };
                            cx.notify();
                        })
                    })
            })))
            .child(div().flex_1())
            .when(mode == BrowserMode::Grid, |this| {
                this.child(
                    // Label (64) + value (46) + padding and gaps take ~150 px, so
                    // anything near that leaves the track no width to drag.
                    div().w(px(250.0)).flex_shrink_0().child(
                        crate::widgets::ParamSlider::new("thumb-size", t("Size", "大小"), thumb.min(fill), GRID_MIN, fill.max(GRID_MIN + 1.0))
                            .compact_label()
                            .on_change(move |v, _, cx| {
                                st5.update(cx, |s, cx| {
                                    s.prefs.view.thumb_size = v;
                                    cx.notify();
                                })
                            }),
                    ),
                )
            })
            .child(div().w(px(200.0)).child(Input::new(&self.search).xsmall().cleanable(true).prefix(Icon::new(IconName::Search).xsmall())))
    }
}

/// One thumbnail cell.
/// A cell leaving a grid row during a reflow: the photo and its name only,
/// drawn at `x` in the row and fading with `opacity`.
fn ghost_cell(image: std::sync::Arc<gpui_kit::RenderImage>, name: SharedString, box_size: f32, x: f32, opacity: f32) -> impl IntoElement {
    let (w, h) = fit(&image, box_size - 8.0);
    v_flex()
        .absolute()
        .left(px(x))
        .bottom(px(CELL_BOTTOM))
        .w(px(box_size))
        .p(px(4.0))
        .gap_1()
        .items_center()
        .opacity(opacity)
        .child(img(image).w(px(w)).h(px(h)).rounded(px(2.0)).border_1().border_color(hexa(0x000000, 0.6)))
        .child(div().h(px(12.0)))
        .child(div().w_full().text_center().overflow_hidden().whitespace_nowrap().text_ellipsis().text_size(px(10.0)).child(name))
}

/// The size of an image fitted into a `side` x `side` slot at its own aspect ratio.
fn fit(data: &gpui_kit::RenderImage, side: f32) -> (f32, f32) {
    fit_in(data, side, side)
}

/// The size of an image fitted into a `max_w` x `max_h` slot at its own aspect ratio.
fn fit_in(data: &gpui_kit::RenderImage, max_w: f32, max_h: f32) -> (f32, f32) {
    let size = data.size(0);
    let (w, h) = (size.width.0.max(1) as f32, size.height.0.max(1) as f32);
    let k = (max_w / w).min(max_h / h);
    (w * k, h * k)
}

/// Filmstrip frames share one height and take their width from the photo;
/// a panorama is cut down to this many heights wide, a tall frame up to the floor.
const STRIP_ASPECT: (f32, f32) = (0.5, 2.4);
/// Assumed for a photo whose size is not known yet (the common 3:2 frame).
/// How strongly a cell in a multiple selection is tinted with the accent:
/// enough to tell at a glance which frames a batch command will touch.
const SELECTED_FILL: f32 = 0.28;
const STRIP_DEFAULT_ASPECT: f32 = 1.5;

/// Width of a filmstrip cell whose photo is `photo_h` tall: the thumbnail's
/// aspect once it is decoded, the catalog's until then.
fn strip_cell_w(photo_h: f32, thumb: Option<&gpui_kit::RenderImage>, info: Option<&ImageInfo>) -> f32 {
    let aspect = thumb
        .map(|t| {
            let size = t.size(0);
            size.width.0.max(1) as f32 / size.height.0.max(1) as f32
        })
        .or_else(|| info.filter(|i| i.width > 0 && i.height > 0).map(|i| i.aspect()))
        .unwrap_or(STRIP_DEFAULT_ASPECT);
    photo_h * aspect.clamp(STRIP_ASPECT.0, STRIP_ASPECT.1) + 8.0
}

/// One thumbnail cell, `box_w` x `box_h` around its photo (4 px padding each side).
fn cell(
    state: &Entity<AppState>,
    info: &ImageInfo,
    box_w: f32,
    box_h: f32,
    with_name: bool,
    window: &mut gpui_kit::Window,
    cx: &mut gpui_kit::App,
) -> impl IntoElement + use<> {
    let p = pal(cx).clone();
    let (current, selected, multi) = {
        let s = state.read(cx);
        (s.library.current == Some(info.id), s.library.is_selected(info.id), s.library.selection.len() > 1)
    };
    // Selection answers a click, so it eases in rather than switching. With
    // several images selected, every one of them, the current one included,
    // carries the accent outline; the current one adds its white frame.
    let key = format!("thumb-{}", info.id.0);
    let sel_t = crate::motion::toggle(crate::motion::key(&key, "sel"), selected && multi, crate::motion::QUICK, window, cx);
    let cur_t = crate::motion::toggle(crate::motion::key(&key, "cur"), current, crate::motion::QUICK, window, cx);
    let s = state.read(cx);
    let id = info.id;
    // Past the thumbnail's own resolution, the current image shows its
    // full preview instead, so a grid zoomed to one photo stays sharp.
    let big = box_w.max(box_h) * window.scale_factor() > 380.0;
    let thumb = s
        .preview_state
        .preview
        .frame
        .as_ref()
        .filter(|f| big && f.image_id == id)
        .map(|f| f.image.clone())
        .or_else(|| s.preview_state.thumbs.get(&id).cloned());
    let thumb_failed = thumb.is_none() && s.thumb_failed.contains(&id);
    // A landscape photo gets a shorter cell rather than empty space in a square
    // one, so the cell's highlight and the name hug the picture.
    // The filmstrip's frames all take the strip's height: its cell is already
    // as wide as the photo, and a panorama past `STRIP_ASPECT` loses its ends.
    let strip = !with_name;
    let fit_size = thumb.as_ref().map(|t| if strip { (box_w - 8.0, box_h - 8.0) } else { fit_in(t, box_w - 8.0, box_h - 8.0) });
    let slot_h = fit_size.map_or(box_h - 8.0, |(_, h)| h);
    // Until the thumbnail arrives, a well the size of the slot holds its place.
    let well = (box_w.min(box_h * 1.5) * 0.7, box_h * 0.7);
    let eyes_closed = s.eyes.get(&id).map(|r| r.closed).filter(|n| *n > 0);
    let edited = info.has_adjustments;
    let offline = crate::state::files::is_offline(&info.path);
    let st = state.clone();
    let rating = info.rating;
    let tag = info.color_tag;
    let name: SharedString = info.file_name.clone().into();
    let variant = info.variant;
    let dragged: Vec<ImageId> = if selected { s.library.selection.iter().copied().collect() } else { vec![id] };
    // Stack: the pick carries a badge with the count; open members sit on a well.
    let stack = s.stack_of(id).map(|st| (st.pick() == id, st.ids.len(), s.stack_open(st.pick()), st.pick()));
    let member = stack.is_some_and(|(pick, ..)| !pick);
    let (st_drop, st_badge, st_menu) = (state.clone(), state.clone(), state.clone());
    let accent = p.accent;

    // Small cells cut long names short; the full name shows on hover.
    let tip_name = name.clone();
    v_flex()
        .id(SharedString::from(format!("thumb-{}", id.0)))
        // Dropping images here puts them in front of this one (custom order).
        .drag_over::<crate::ui::collections::DraggedImages>(move |d, _, _, _| d.border_l_2().border_color(accent))
        .on_drop(move |d: &crate::ui::collections::DraggedImages, _, cx| {
            let ids = d.0.clone();
            st_drop.update(cx, |s, cx| s.move_images(ids, Some(id), cx))
        })
        .w(px(box_w))
        // A 1px border inside the 4px inset, so outlining a cell never moves its photo.
        .p(px(3.0))
        .border_1()
        .border_color((if member { p.divider } else { gpui_kit::transparent_black() }).blend(accent.opacity(sel_t)))
        .gap_1()
        .rounded(px(6.0))
        .cursor_pointer()
        .bg(p.pressed.opacity(p.pressed.a * cur_t).blend(accent.opacity(SELECTED_FILL * sel_t)))
        .hover(|d| d.bg(p.hover))
        .on_drag(crate::ui::collections::DraggedImages(dragged), {
            let st = state.clone();
            move |d, _, _, cx| {
                st.update(cx, |s, cx| s.start_drag(None, cx));
                let count = d.0.len();
                cx.new(|_| crate::ui::collections::DragCard { count })
            }
        })
        .on_click(move |e: &ClickEvent, _, cx| {
            let m = e.modifiers();
            let double = e.click_count() >= 2;
            st.update(cx, |s, cx| {
                s.select(id, m.control || m.platform, m.shift, cx);
                if double && s.prefs.view.browser == BrowserMode::Grid {
                    s.prefs.view.browser = BrowserMode::Filmstrip;
                    cx.notify();
                }
            })
        })
        .child(
            div()
                .relative()
                .w_full()
                .h(px(slot_h))
                .flex()
                .items_center()
                .justify_center()
                .child(match thumb {
                    Some(img_data) => crate::motion::enter(
                        SharedString::from(format!("thumb-img-{}", id.0)),
                        div()
                            .size_full()
                            .flex()
                            .items_center()
                            .justify_center()
                            .child(
                                // Sized to the photo, so its frame and the current
                                // image's outline hug the picture, not the square slot.
                                img(img_data)
                                    .w(px(fit_size.map_or(0.0, |(w, _)| w)))
                                    .h(px(slot_h))
                                    .object_fit(if strip { ObjectFit::Cover } else { ObjectFit::Contain })
                                    .rounded(px(2.0))
                                    .border_1()
                                    .border_color(hexa(0x000000, 0.6).blend(accent.opacity(sel_t)).blend(gpui_kit::white().opacity(cur_t))),
                            ),
                        0.0,
                    )
                    .into_any_element(),
                    None if thumb_failed => v_flex()
                        .w(px(well.0))
                        .h(px(well.1))
                        .rounded(px(3.0))
                        .bg(p.well)
                        .items_center()
                        .justify_center()
                        .gap_1()
                        .text_color(p.warning)
                        .child(Icon::new(IconName::TriangleAlert).small())
                        .child(div().text_xs().text_color(p.text_subtle).child(t("Cannot read", "无法读取")))
                        .into_any_element(),
                    None => div().w(px(well.0)).h(px(well.1)).rounded(px(3.0)).bg(p.well).into_any_element(),
                })
                .when_some(eyes_closed, |d, n| {
                    d.child(
                        h_flex()
                            .absolute()
                            .top(px(16.0))
                            .right(px(3.0))
                            .gap_0p5()
                            .px_1()
                            .rounded(px(3.0))
                            .bg(p.warning)
                            .text_xs()
                            .text_color(hexa(0x000000, 0.85))
                            .child(Icon::new(IconName::ScanEye).xsmall())
                            .when(n > 1, |d| d.child(format!("{n}"))),
                    )
                })
                .when(tag != ColorTag::None, |d| {
                    d.child(div().absolute().top(px(4.0)).right(px(4.0)).size(px(9.0)).rounded_full().border_1().border_color(hexa(0x000000, 0.4)).bg(hex(tag.rgb())))
                })
                .when(edited, |d| {
                    d.child(
                        div()
                            .absolute()
                            .top(px(3.0))
                            .left(px(4.0))
                            .px_1()
                            .rounded(px(3.0))
                            .bg(hexa(0x000000, 0.55))
                            .text_color(hexa(0xffffff, 0.85))
                            .child(Icon::new(IconName::SlidersHorizontal).xsmall()),
                    )
                })
                .when(offline, |d| {
                    d.child(
                        div()
                            .id(SharedString::from(format!("offline-{}", id.0)))
                            .absolute()
                            .top(px(20.0))
                            .left(px(4.0))
                            .px_1()
                            .rounded(px(3.0))
                            .bg(p.warning)
                            .text_color(hexa(0x000000, 0.85))
                            .child(Icon::new(IconName::TriangleAlert).xsmall())
                            .tooltip(|window, cx| Tooltip::new(offline_tip()).build(window, cx)),
                    )
                })
                .when_some(stack.filter(|(pick, ..)| *pick), |d, (_, count, open, pick)| {
                    d.child(
                        h_flex()
                            .id(SharedString::from(format!("stack-badge-{}", id.0)))
                            .absolute()
                            .bottom(px(3.0))
                            .right(px(4.0))
                            .gap_0p5()
                            .px_1()
                            .rounded(px(3.0))
                            .bg(if open { p.accent } else { hexa(0x000000, 0.65) })
                            .text_xs()
                            .text_color(hexa(0xffffff, 0.92))
                            .cursor_pointer()
                            .child(Icon::new(IconName::Layers).xsmall())
                            .child(format!("{count}"))
                            .on_click(move |_, _, cx| {
                                cx.stop_propagation();
                                st_badge.update(cx, |s, cx| s.toggle_stack(pick, cx))
                            }),
                    )
                })
                .when(variant > 1, |d| {
                    d.child(
                        div()
                            .absolute()
                            .bottom(px(3.0))
                            .left(px(4.0))
                            .px_1()
                            .rounded(px(3.0))
                            .bg(hexa(0x000000, 0.55))
                            .text_xs()
                            .text_color(hexa(0xffffff, 0.85))
                            .child(format!("{variant}")),
                    )
                }),
        )
        // Only a rating that was given shows: five empty stars under every
        // unrated frame read as noise. Rejected frames show a red cross.
        .child({
            let marks = h_flex()
                .flex_shrink_0()
                .gap(px(1.0))
                .when(rating < 0, |d| d.text_color(p.danger).child(Icon::new(IconName::X).xsmall()))
                .when(rating > 0, |d| {
                    // One star and the count, so the file name keeps the room.
                    d.items_center()
                        .text_color(p.warning)
                        .text_size(px(10.0))
                        .child(Icon::new(IconName::Star).size(px(9.0)))
                        .child(format!("{rating}"))
                });
            // The full name shows on hovering the name itself, not the whole cell:
            // a tooltip over the photo would sit on top of its context menu.
            let label = div()
                .id(SharedString::from(format!("thumb-name-{}", id.0)))
                .tooltip(move |window, cx| Tooltip::new(tip_name.clone()).build(window, cx))
                .min_w_0()
                .overflow_hidden()
                .whitespace_nowrap()
                .text_ellipsis()
                .text_size(px(10.0))
                .text_color(if current || (selected && multi) { p.text } else { p.text_muted })
                .child(name);
            if with_name {
                // Grid: the rating line keeps its height so rows stay even, the name under it.
                v_flex()
                    .w_full()
                    .gap_0p5()
                    .child(h_flex().h(px(12.0)).justify_center().child(marks))
                    .child(label.w_full().text_center())
                    .into_any_element()
            } else {
                // Filmstrip: the name and the rating share one line, as in Capture One.
                h_flex().h(px(12.0)).w_full().gap_1().px_0p5().child(label.flex_1()).child(marks).into_any_element()
            }
        })
        .context_menu(move |menu, _, cx| {
            let s = st_menu.read(cx);
            let in_stack = s.stack_of(id).is_some();
            let is_pick = s.stack_of(id).is_some_and(|st| st.pick() == id);
            let st = st_menu.clone();
            let menu = menu.item(PopupMenuItem::new(t("Stack Selected", "堆叠所选")).on_click(|_, window, cx| window.dispatch_action(Box::new(crate::actions::StackSelected), cx)))
                .when(in_stack, |m| {
                    m.item(PopupMenuItem::new(t("Unstack", "取消堆叠")).on_click(|_, window, cx| window.dispatch_action(Box::new(crate::actions::UnstackSelected), cx)))
                })
                .when(in_stack && !is_pick, move |m| {
                    m.item(PopupMenuItem::new(t("Make Stack Pick", "设为堆叠首选")).on_click(move |_, _, cx| st.update(cx, |s, cx| s.set_stack_pick(id, cx))))
                })
                .item(PopupMenuItem::new(t("Auto Stack by Capture Time", "按拍摄时间自动堆叠")).on_click(|_, window, cx| window.dispatch_action(Box::new(crate::actions::AutoStack), cx)))
                .separator();
            file_menu_items(menu, &st_menu, id, cx)
        })
}

/// File actions in the image context menu. Every handler first makes `id` part
/// of the selection, so right-clicking an unselected thumbnail acts on it.
fn file_menu_items(
    menu: gpui_kit::component::menu::PopupMenu,
    state: &Entity<AppState>,
    id: ImageId,
    cx: &mut gpui_kit::App,
) -> gpui_kit::component::menu::PopupMenu {
    let s = state.read(cx);
    let enabled = s.supports_file_actions();
    let path = s.library.info(id).map(|i| i.path.clone());
    let missing = path.as_deref().is_some_and(crate::state::files::is_offline);
    let trash_ok = enabled && crate::state::files::system_trash_supported();
    let (a, b, c, d, e, f) = (state.clone(), state.clone(), state.clone(), state.clone(), state.clone(), state.clone());
    menu.item(PopupMenuItem::new(t("Rename…", "重命名…")).disabled(!enabled).on_click(move |_, window, cx| {
        a.update(cx, |s, cx| s.ensure_selected(id, cx));
        crate::ui::file_dialogs::rename(&a, id, window, cx);
    }))
    .item(PopupMenuItem::new(t("Move to Folder…", "移动到文件夹…")).disabled(!enabled).on_click(move |_, _, cx| {
        b.update(cx, |s, cx| {
            s.ensure_selected(id, cx);
            s.pick_and_move_selection(cx);
        })
    }))
    .item(PopupMenuItem::new(t("Copy to Folder…", "复制到文件夹…")).disabled(!enabled).on_click(move |_, _, cx| {
        c.update(cx, |s, cx| {
            s.ensure_selected(id, cx);
            s.pick_and_copy_selection(cx);
        })
    }))
    .item(PopupMenuItem::new(crate::tools::library::reveal_label()).disabled(path.is_none()).on_click({
        let path = path.clone();
        move |_, _, _| {
            if let Some(p) = &path {
                crate::tools::library::reveal(p);
            }
        }
    }))
    .item(
        PopupMenuItem::new(if missing { t("Locate…", "重新定位…") } else { t("Locate… (file is present)", "重新定位…（文件存在）") })
            .disabled(!enabled || !missing)
            .on_click(move |_, _, cx| d.update(cx, |s, cx| s.pick_and_locate_image(id, cx))),
    )
    .separator()
    .item(PopupMenuItem::new(t("Remove from Library", "从图库移除（保留文件）")).disabled(!enabled).on_click(move |_, _, cx| {
        e.update(cx, |s, cx| {
            s.ensure_selected(id, cx);
            s.forget_selection(cx);
        })
    }))
    .item(
        PopupMenuItem::new(if trash_ok || !enabled {
            t("Delete to System Trash…", "移入系统回收站…")
        } else {
            t("Delete to System Trash… (not supported on this platform)", "移入系统回收站…（此平台暂不支持）")
        })
        .disabled(!trash_ok)
        .on_click(move |_, window, cx| {
            f.update(cx, |s, cx| s.ensure_selected(id, cx));
            crate::ui::file_dialogs::confirm_trash(&f, window, cx);
        }),
    )
}

fn list_row(state: &Entity<AppState>, info: &ImageInfo, cx: &gpui_kit::App) -> impl IntoElement + use<> {
    let p = pal(cx).clone();
    let s = state.read(cx);
    let id: ImageId = info.id;
    let current = s.library.current == Some(id);
    let selected = s.library.is_selected(id);
    let thumb = s.preview_state.thumbs.get(&id).cloned();
    let st = state.clone();
    let e = &info.exif;
    let heif_tip = info.heif.as_ref().map(heif_tip);
    let col = |w: f32, text: String| div().w(px(w)).flex_shrink_0().overflow_hidden().whitespace_nowrap().text_ellipsis().child(text);
    h_flex()
        .id(SharedString::from(format!("row-{}", id.0)))
        .h(px(36.0))
        .px_2()
        .gap_3()
        .text_xs()
        .text_color(if current { p.text } else { p.text_muted })
        .cursor_pointer()
        .border_b_1()
        .border_color(p.divider)
        .when(selected, |d| d.bg(p.accent_soft))
        .hover(|d| d.bg(p.hover))
        .on_click(move |ev: &ClickEvent, _, cx| {
            let m = ev.modifiers();
            st.update(cx, |s, cx| s.select(id, m.control || m.platform, m.shift, cx))
        })
        .child(div().w(px(44.0)).h(px(30.0)).flex().items_center().justify_center().when_some(thumb, |d, t| d.child(img(t).max_w_full().max_h_full().object_fit(ObjectFit::Contain))))
        .child(
            h_flex()
                .w(px(240.0))
                .flex_shrink_0()
                .gap_1()
                .items_center()
                .child(col(222.0, info.file_name.clone()).text_color(p.text))
                .when(crate::state::files::is_offline(&info.path), |d| {
                    d.child(
                        div()
                            .id(SharedString::from(format!("row-offline-{}", id.0)))
                            .flex_shrink_0()
                            .text_color(p.warning)
                            .child(Icon::new(IconName::TriangleAlert).xsmall())
                            .tooltip(|window, cx| Tooltip::new(offline_tip()).build(window, cx)),
                    )
                }),
        )
        .child(col(150.0, e.captured_at.clone().unwrap_or_default().replace('T', " ").chars().take(16).collect()))
        .child(col(160.0, format!("{} {}", e.camera_make.clone().unwrap_or_default(), e.camera_model.clone().unwrap_or_default())))
        .child(col(70.0, e.iso.map(|i| format!("ISO {i}")).unwrap_or_default()))
        .child(col(70.0, e.shutter.map(|s| if s >= 1.0 { format!("{s:.0}s") } else { format!("1/{:.0}", 1.0 / s) }).unwrap_or_default()))
        .child(col(60.0, e.aperture.map(|a| format!("f/{a:.1}")).unwrap_or_default()))
        .child(col(80.0, if info.rating < 0 { "✕".into() } else { "★".repeat(info.rating as usize) }).text_color(p.warning))
        .child(div().w(px(12.0)).h(px(12.0)).rounded_full().when(info.color_tag != ColorTag::None, |d| d.bg(hex(info.color_tag.rgb()))))
        .child(col(80.0, format!("{:.1} MB", info.file_size as f64 / 1_000_000.0)))
        .child(
            col(120.0, match &info.heif {
                Some(heif) => format!("{}×{} · HEIF {}", info.width, info.height, heif.aux_label()),
                None => format!("{} × {}", info.width, info.height),
            })
            .id(SharedString::from(format!("dims-{}", id.0)))
            .when_some(heif_tip, |d, tip| {
                d.tooltip(move |window, cx| Tooltip::new(tip.clone()).build(window, cx))
            }),
        )
}

fn offline_tip() -> &'static str {
    t("File is offline / missing — right-click › Locate…", "文件已离线 / 丢失 — 右键 › 重新定位…")
}

fn heif_tip(heif: &aurora_engine::HeifInfo) -> String {
    format!(
        "{} {} · {} {} · {}",
        heif.thumbnails,
        t("thumbnails", "缩略图"),
        heif.depth_images,
        t("depth images", "深度图"),
        if heif.uses_embedded_thumbnail() {
            t("embedded thumbnail used when unedited", "无调整时使用内嵌缩略图")
        } else {
            t("no embedded thumbnail", "无内嵌缩略图")
        }
    )
}

#[cfg(test)]
mod tests {
    use super::heif_tip;

    #[test]
    fn heif_tooltip_reports_both_counts() {
        let tip = heif_tip(&aurora_engine::HeifInfo { thumbnails: 2, depth_images: 3 });
        assert!(tip.contains('2') && tip.contains('3'), "{tip}");
        let none = heif_tip(&aurora_engine::HeifInfo::default());
        assert!(none.contains('0'), "{none}");
    }

    use super::{grid_row_heights, GridLayoutCache, VisibleIdsCache};

    #[test]
    fn grid_layout_cache_matches_direct_rows() {
        use aurora_engine::ImageId;
        let ids: Vec<ImageId> = (0..7u64).map(ImageId).collect();
        let factors = [0.5f32, 1.0, 0.75, 0.5, 1.0, 0.5, 0.75];
        let slot = 192.0f32;
        let per_row = 3usize;
        let mut cache = GridLayoutCache::default();
        let fa = |id: ImageId| factors[id.0 as usize];
        let h1 = cache.heights(&ids, per_row, slot, 0, 0, fa);
        let direct = grid_row_heights(&ids, per_row, slot + 8.0, |id| Some(slot * factors[id.0 as usize]));
        assert_eq!(h1.len(), direct.len());
        for (a, b) in h1.iter().zip(direct.iter()) {
            assert!((a - b).abs() < 1e-3, "cached {a} vs direct {b}");
        }
        assert_eq!((cache.hits, cache.misses), (0, 1), "first call must rebuild");
        let h2 = cache.heights(&ids, per_row, slot, 0, 0, fa);
        assert_eq!(h1, h2, "unchanged inputs must return the same rows");
        assert_eq!((cache.hits, cache.misses), (1, 1), "second call must hit");
        let h3 = cache.heights(&ids, 2, slot, 0, 0, fa);
        assert_eq!(cache.misses, 2, "column change must rebuild");
        assert_ne!(h3.len(), h1.len(), "a different column count changes row count");
    }

    #[test]
    fn grid_cache_invalidates_on_same_count_replacement() {
        use aurora_engine::ImageId;
        let ids: Vec<ImageId> = (0..6u64).map(ImageId).collect();
        let slot = 100.0f32;
        let mut cache = GridLayoutCache::default();
        let h_old = cache.heights(&ids, 3, slot, 0, 0, |_id: ImageId| 0.5f32);
        let h_new = cache.heights(&ids, 3, slot, 1, 0, |id: ImageId| if id.0 == 2 { 1.0 } else { 0.5 });
        assert_eq!(cache.misses, 2, "same-count replacement must rebuild");
        assert!((h_new[0] - h_old[0]).abs() > 1.0, "stale row height after replacement");
    }

    #[test]
    fn visible_ids_cache_hits_and_rebuilds() {
        use aurora_engine::ImageId;
        use std::rc::Rc;
        let mut cache = VisibleIdsCache::default();
        let a = cache.get(7, || (0..4u64).map(ImageId).collect());
        assert_eq!((cache.hits, cache.misses), (0, 1));
        let b = cache.get(7, || -> Vec<ImageId> { panic!("must not rebuild on hit") });
        assert!(Rc::ptr_eq(&a, &b), "hit must reuse the same Rc");
        assert_eq!((cache.hits, cache.misses), (1, 1));
        let c = cache.get(8, || (0..6u64).map(ImageId).collect());
        assert_eq!(c.len(), 6, "signature change rebuilds");
        assert_eq!((cache.hits, cache.misses), (1, 2));
    }

    #[test]
    fn grid_rows_take_the_height_of_their_tallest_photo() {
        use aurora_engine::ImageId;
        let ids: Vec<ImageId> = (0..5).map(ImageId).collect();
        // 0, 1 landscape; 2 portrait; 3 still loading; 4 landscape.
        let h = |id: ImageId| match id.0 {
            2 => Some(192.0),
            3 => None,
            _ => Some(128.0),
        };
        let pad = 8.0 + super::CELL_PAD_H + super::CELL_BOTTOM;
        assert_eq!(super::grid_row_heights(&ids, 2, 200.0, h), vec![128.0 + pad, 192.0 + pad, 128.0 + pad]);
        assert_eq!(super::grid_row_heights(&ids, 3, 200.0, h), vec![192.0 + pad, 192.0 + pad]);
    }

    #[test]
    fn a_column_change_holds_the_rows_the_scroll_keeps_in_place() {
        use crate::ui::grid_reflow::Pin;
        let rows = vec![100.0; 20];
        let id = aurora_engine::ImageId(7);
        // Zooming near the top: the current row can't be centered, rows stay from the top.
        assert_eq!(super::grid_pin(&rows, Some((1, id)), true, 600.0, 0.0), Pin::Top);
        assert_eq!(super::grid_pin(&rows, Some((10, id)), true, 600.0, 0.0), Pin::Image(id));
        assert_eq!(super::grid_pin(&rows, Some((19, id)), true, 600.0, 0.0), Pin::Bottom);
        // Everything fits: always the top.
        assert_eq!(super::grid_pin(&rows[..3], Some((2, id)), true, 600.0, 0.0), Pin::Top);
        // Not zooming (a resize): the scroll position decides.
        assert_eq!(super::grid_pin(&rows, Some((10, id)), false, 600.0, 500.0), Pin::Top);
        assert_eq!(super::grid_pin(&rows, Some((10, id)), false, 600.0, 1416.0), Pin::Bottom);
    }

    #[test]
    fn grid_zoom_steps_by_ratio_and_stops_at_one_photo() {
        let fill = super::grid_fill(1200.0, 700.0, 1.0);
        assert_eq!(fill, 700.0 - super::CELL_PAD_H - 16.0);
        // A 3:2 landscape frame grows past the grid's height until it fills
        // the width or the height, whichever comes first; a 2:3 portrait stops
        // at the height.
        assert_eq!(super::grid_fill(1200.0, 700.0, 1.5), (700.0 - super::CELL_PAD_H - 16.0) * 1.5);
        assert_eq!(super::grid_fill(1200.0, 900.0, 1.5), 1200.0 - 16.0 - super::CELL_PAD_W);
        assert_eq!(super::grid_fill(1200.0, 700.0, 2.0 / 3.0), fill);
        assert_eq!(super::grid_columns(1200.0, fill), 1);
        let up = super::zoomed(200.0, 360.0, fill);
        let down = super::zoomed(up, -360.0, fill);
        assert!((down - 200.0).abs() < 0.01, "{down}");
        assert_eq!(super::zoomed(600.0, 10_000.0, fill), fill);
        assert_eq!(super::zoomed(100.0, -10_000.0, fill), super::GRID_MIN);
    }

    #[test]
    fn filmstrip_frames_share_a_height_and_take_their_width_from_the_photo() {
        use aurora_engine::{ColorTag, Exif, FileKind, ImageId, ImageInfo, Iptc};
        let info = |width, height| ImageInfo {
            id: ImageId(1),
            path: "a.jpg".into(),
            file_name: "a.jpg".into(),
            kind: FileKind::Jpeg,
            width,
            height,
            file_size: 0,
            exif: Exif::default(),
            iptc: Iptc::default(),
            keywords: Vec::new(),
            rating: 0,
            color_tag: ColorTag::None,
            variant: 1,
            has_adjustments: false,
            trashed: false,
            heif: None,
        };
        let w = |i: Option<&ImageInfo>| super::strip_cell_w(100.0, None, i);
        let near = |got: f32, want: f32, what: &str| assert!((got - want).abs() < 1e-3, "{what}: {got} != {want}");
        near(w(Some(&info(6000, 4000))), 150.0 + 8.0, "3:2 landscape");
        near(w(Some(&info(4000, 6000))), 100.0 * 2.0 / 3.0 + 8.0, "2:3 portrait");
        near(w(Some(&info(12000, 2000))), 240.0 + 8.0, "a panorama is cut down");
        near(w(Some(&info(0, 0))), 150.0 + 8.0, "unknown size: 3:2");
        near(w(None), 150.0 + 8.0, "no info");
    }
}

impl Render for Browser {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = pal(cx).clone();
        let s = self.state.read(cx);
        let mode = s.prefs.view.browser;
        let height = s.prefs.view.filmstrip_height;
        let thumb = s.prefs.view.thumb_size;
        // Reuse the visible id list across frames whose inputs are unchanged; a
        // grid-size glide, a Grid<->Filmstrip transition or a scroll repaint would
        // otherwise rebuild and resort every visible entry each frame. Non-All-
        // Images collections bypass the cache (see `cached_visible_ids`).
        let ids = cached_visible_ids(&s, &mut self.visible_ids);
        let count = ids.len();
        let filtered = s.filter_active();
        let header = self.header(mode, count, cx);
        let this = cx.entity();
        let width_probe = {
            let this = this.clone();
            move |bounds: gpui_kit::Bounds<gpui_kit::Pixels>, _: &mut Window, cx: &mut gpui_kit::App| {
                let (w, h) = (f32::from(bounds.size.width), f32::from(bounds.size.height));
                let origin = (f32::from(bounds.origin.x), f32::from(bounds.origin.y));
                let b = this.read(cx);
                let resized = (b.width - w).abs() > 1.0 || (b.height - h).abs() > 1.0;
                if resized || b.body_origin != origin {
                    this.update(cx, |b, cx| {
                        b.body_origin = origin;
                        if resized {
                            b.width = w;
                            b.height = h;
                            cx.notify();
                        }
                    });
                }
            }
        };
        if mode != BrowserMode::Grid {
            self.marquee = None;
        }

        let body = match mode {
            BrowserMode::Filmstrip | BrowserMode::Hidden => {
                // Every frame is as tall as the strip allows; its width follows the photo.
                let box_size = (height - 58.0).max(60.0);
                let widths: Rc<Vec<f32>> = {
                    let s = self.state.read(cx);
                    Rc::new(ids.iter().map(|id| strip_cell_w(box_size - 8.0, s.preview_state.thumbs.get(id).map(|t| &**t), s.info(*id))).collect())
                };
                let sizes = Rc::new(widths.iter().map(|w| size(px(w + 4.0), px(box_size))).collect::<Vec<_>>());
                let ids = ids.clone();
                h_virtual_list(this.clone(), "filmstrip", sizes, move |b, range, window, cx| {
                    range
                        .filter_map(|i| {
                            let id = ids[i];
                            let info = b.state.read(cx).info(id)?.clone();
                            Some(div().px(px(2.0)).child(cell(&b.state, &info, widths[i], box_size, false, window, cx)))
                        })
                        .collect()
                })
                .track_scroll(&self.scroll)
                .px_1()
                .py_1()
                .size_full()
                .into_any_element()
            }
            BrowserMode::Grid => {
                // Zooming springs to the new size; the largest fills the grid with one photo.
                let fill = self.fill(cx);
                let target = thumb.min(fill);
                let thumb = crate::motion::value(crate::motion::key("browser", "grid-size"), target, crate::motion::GLIDE, window, cx);
                let per_row = grid_columns(self.width, thumb);
                // Each row is as tall as its tallest photo, so a row of landscape
                // frames is not spaced out like a row of portraits.
                let (row_heights, cell_heights) = {
                    let s = self.state.read(cx);
                    let photo_h = |id: ImageId| s.preview_state.thumbs.get(&id).map(|t| fit(t, thumb - 8.0).1);
                    let cells = ids.iter().map(|id| photo_h(*id).unwrap_or(thumb - 8.0) + 8.0 + CELL_PAD_H).collect::<Vec<_>>();
                    let rows = self.grid_layout.heights(
                        &ids,
                        per_row,
                        thumb - 8.0,
                        s.preview_state.thumbs_version,
                        s.library.files_rev,
                        |id| s.preview_state.thumbs.get(&id).map(|t| fit(t, 1.0).1).unwrap_or(1.0),
                    );
                    (rows, cells)
                };
                // Center the block of columns; the space left over sits on both
                // sides, and glides when a column comes or goes.
                let inset = 8.0 + ((self.width - 16.0 - per_row as f32 * (thumb + CELL_PAD_W)) / 2.0).max(0.0);
                let inset = crate::motion::value(crate::motion::key("browser", "grid-inset"), inset, crate::motion::GLIDE, window, cx);
                // Keep the current image in view: centered while a zoom settles,
                // and scrolled to (only if off screen) when it changes.
                let current = self.state.read(cx).library.current;
                let row_of = current.and_then(|c| ids.iter().position(|i| *i == c)).map(|i| i / per_row);
                // A new column count slides cells along their rows; see `grid_reflow`.
                let pin = grid_pin(&row_heights, row_of.zip(current), self.zoom_anchor, self.height, -f32::from(self.scroll.offset().y));
                self.reflow.update(&ids, per_row, pin, std::time::Instant::now());
                if self.reflow.active() {
                    window.request_animation_frame();
                }
                let pitch = thumb + CELL_PAD_W;
                self.grid = GridGeom {
                    ids: ids.clone(),
                    per_row,
                    inset,
                    pitch,
                    cell_w: thumb,
                    row_tops: row_heights.iter().scan(0.0, |y, h| Some(std::mem::replace(y, *y + h))).collect(),
                    row_heights: row_heights.clone(),
                    row_bottom: CELL_BOTTOM,
                    cell_heights,
                };
                // Held past the grid's edge, a drag-to-select keeps scrolling.
                if self.marquee.as_ref().is_some_and(|m| m.moved) {
                    cx.on_next_frame(window, |this, _, cx| this.marquee_autoscroll(cx));
                }
                if let Some(row) = row_of {
                    if self.zoom_anchor {
                        self.scroll.scroll_to_item(row, gpui_kit::ScrollStrategy::Center);
                    } else if self.shown_current != current {
                        self.scroll.scroll_to_item(row, gpui_kit::ScrollStrategy::Nearest);
                    }
                }
                self.shown_current = current;
                if (thumb - target).abs() < 0.5 {
                    self.zoom_anchor = false;
                }
                let sizes = Rc::new(row_heights.iter().map(|h| size(px(self.width), px(*h))).collect::<Vec<_>>());
                let ids = ids.clone();
                v_virtual_list(this.clone(), "grid", sizes, move |b, range, window, cx| {
                    range
                        .map(|r| {
                            let start = r * per_row;
                            let end = (start + per_row).min(ids.len());
                            let now = std::time::Instant::now();
                            // Cells of different heights line up on their name rows.
                            h_flex()
                                .relative()
                                .h_full()
                                .items_end()
                                .pl(px(inset))
                                .pb(px(CELL_BOTTOM))
                                .gap_2()
                                .children((start..end).filter_map(|i| {
                                    let info = b.state.read(cx).info(ids[i])?.clone();
                                    let shift = b.reflow.offset(info.id, now) * pitch;
                                    Some(div().relative().left(px(shift)).child(cell(&b.state, &info, thumb, thumb, true, window, cx)))
                                }))
                                // Cells pushed out of this row slide off its end.
                                .children(b.reflow.ghosts_in(r, now).filter_map(|(id, col, opacity)| {
                                    let s = b.state.read(cx);
                                    let name: SharedString = s.info(id)?.file_name.clone().into();
                                    let image = s.preview_state.thumbs.get(&id)?.clone();
                                    Some(ghost_cell(image, name, thumb, inset + col * pitch, opacity))
                                }))
                        })
                        .collect()
                })
                .track_scroll(&self.scroll)
                .py(px(GRID_PAD_Y))
                .size_full()
                .into_any_element()
            }
            BrowserMode::List => {
                let sizes = Rc::new(vec![size(px(self.width), px(36.0)); count]);
                let ids = ids.clone();
                v_virtual_list(this.clone(), "list", sizes, move |b, range, _, cx| {
                    range.filter_map(|i| Some(list_row(&b.state, &b.state.read(cx).info(ids[i])?.clone(), cx))).collect()
                })
                .track_scroll(&self.scroll)
                .size_full()
                .into_any_element()
            }
        };

        let filmstrip = mode == BrowserMode::Filmstrip;
        // The drag-to-select rectangle in the body's space, kept inside it.
        let marquee_box = self.marquee_rect().map(|r| {
            let off = self.scroll.offset();
            let dy = GRID_PAD_Y + f32::from(off.y);
            let (top, bottom) = ((r.1 + dy).max(-1.0), (r.3 + dy).min(self.height + 1.0));
            (r.0 + f32::from(off.x), top, r.2 - r.0, (bottom - top).max(0.0))
        });
        use gpui_kit::base::ElementExt as _;
        v_flex()
            .size_full()
            .bg(p.panel)
            .child(header)
            .child(
                div()
                    .id("browser-body")
                    .relative()
                    .flex_1()
                    .min_h_0()
                    .min_w_0()
                    .child(body)
                    .when(filmstrip && count > 0, |d| {
                        d.horizontal_scrollbar(&self.scroll).on_scroll(cx.listener(
                            |this, e: &ScrollEvent, _, cx| {
                                if this.state.read(cx).prefs.view.browser != BrowserMode::Filmstrip {
                                    return;
                                }
                                let delta = e.delta.pixel_delta(px(72.0));
                                let dx = f32::from(delta.x);
                                let dy = f32::from(delta.y);
                                if dx.abs() < 0.01 && dy.abs() > 0.01 {
                                    let cur = this.scroll.offset();
                                    let content_w = f32::from(this.scroll.content_size().width);
                                    let view_w = f32::from(this.scroll.viewport_bounds().size.width).max(this.width);
                                    let min_x = -(content_w - view_w).max(0.0);
                                    let next_x = (f32::from(cur.x) + dy).clamp(min_x, 0.0);
                                    this.scroll.set_offset(point(px(next_x), cur.y));
                                    cx.notify();
                                    cx.stop_propagation();
                                }
                            },
                        ))
                    })
                    .on_prepaint(width_probe)
                    .when(mode == BrowserMode::Grid && count > 0, |d| {
                        // Ctrl+wheel (Cmd on macOS) and a trackpad pinch zoom the
                        // grid. Taken in the capture phase, before the list scrolls.
                        let fill = self.fill(cx);
                        let (st, this) = (self.state.clone(), cx.entity());
                        let (st_pinch, this_pinch) = (self.state.clone(), cx.entity());
                        let this_drag = cx.entity();
                        d.on_mouse_down(MouseButton::Left, cx.listener(|this, e: &MouseDownEvent, _, cx| this.marquee_begin(e, cx)))
                        .child(
                            gpui_kit::canvas(
                                |_, _, _| {},
                                move |bounds, _, window, _| {
                                    // A drag-to-select follows the pointer anywhere in the
                                    // window and ends wherever the button comes up.
                                    let this_up = this_drag.clone();
                                    window.on_mouse_event(move |e: &MouseMoveEvent, phase, _, cx| {
                                        if phase != DispatchPhase::Bubble || this_drag.read(cx).marquee.is_none() {
                                            return;
                                        }
                                        this_drag.update(cx, |b, cx| {
                                            if e.pressed_button == Some(MouseButton::Left) { b.marquee_drag(e.position, cx) } else { b.marquee_end(cx) }
                                        });
                                    });
                                    window.on_mouse_event(move |e: &MouseUpEvent, phase, _, cx| {
                                        if phase == DispatchPhase::Bubble && e.button == MouseButton::Left && this_up.read(cx).marquee.is_some() {
                                            this_up.update(cx, |b, cx| b.marquee_end(cx));
                                        }
                                    });
                                    let (st, this) = (st.clone(), this.clone());
                                    window.on_mouse_event(move |e: &ScrollEvent, phase, _, cx| {
                                        if phase != gpui_kit::DispatchPhase::Capture || !bounds.contains(&e.position) || !e.modifiers.secondary(cx) {
                                            return;
                                        }
                                        let dy = f32::from(e.delta.pixel_delta(px(40.0)).y);
                                        if dy.abs() < 0.01 {
                                            return;
                                        }
                                        this.update(cx, |b, _| b.zoom_anchor = true);
                                        st.update(cx, |s, cx| {
                                            s.prefs.view.thumb_size = zoomed(s.prefs.view.thumb_size, dy, fill);
                                            cx.notify();
                                        });
                                        cx.stop_propagation();
                                    });
                                },
                            )
                            .absolute()
                            .top_0()
                            .left_0()
                            .size_full(),
                        )
                        .on_pinch(move |e: &gpui_kit::PinchEvent, _, cx| {
                            this_pinch.update(cx, |b, _| b.zoom_anchor = true);
                            st_pinch.update(cx, |s, cx| {
                                s.prefs.view.thumb_size = (s.prefs.view.thumb_size.min(fill) * (1.0 + e.delta)).clamp(GRID_MIN, fill);
                                cx.notify();
                            });
                        })
                    })
                    .when_some(marquee_box, |d, (x, y, w, h)| {
                        d.child(
                            div()
                                .absolute()
                                .left(px(x))
                                .top(px(y))
                                .w(px(w))
                                .h(px(h))
                                .rounded(px(2.0))
                                .border_1()
                                .border_color(p.accent.opacity(0.9))
                                .bg(p.accent.opacity(0.12)),
                        )
                    })
                    .when(count == 0, |d| {
                        let st = self.state.clone();
                        d.child(div().absolute().top_0().left_0().size_full().child(crate::motion::enter(
                            if filtered { "browser-empty-filter" } else { "browser-empty" },
                            v_flex()
                                .size_full()
                                .items_center()
                                .justify_center()
                                .gap_1p5()
                                .text_xs()
                                .text_color(p.text_subtle)
                                .child(if filtered {
                                    t("No images match the filter", "没有符合筛选条件的图像")
                                } else {
                                    t("Nothing here yet", "这里还没有图像")
                                })
                                .child(if filtered {
                                    gpui_kit::component::button::Button::new("browser-clear-filter")
                                        .xsmall()
                                        .outline()
                                        .label(t("Clear Filter", "清除筛选"))
                                        .on_click(move |_, _, cx| st.update(cx, |s, cx| s.clear_filter(cx)))
                                } else {
                                    gpui_kit::component::button::Button::new("browser-import")
                                        .xsmall()
                                        .outline()
                                        .label(t("Import…", "导入…"))
                                        .on_click(|_, window, cx| window.dispatch_action(Box::new(crate::actions::Import), cx))
                                }),
                            4.0,
                        )))
                    }),
            )
    }
}
