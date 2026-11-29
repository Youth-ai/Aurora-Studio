//! Horizontal panorama stitch (translation only, no rotation, perspective or
//! deghosting).
//!
//! Each neighbouring pair is aligned by a 1-D search over column offsets; the
//! shift with the smallest mean absolute difference over the overlap wins. The
//! second frame is also searched +/-10 % of the frame height for vertical
//! misalignment. Per-channel gains computed from the overlap means match the
//! second frame's exposure and white balance to the first. The frames are then
//! pasted left to right (and up/down by the found offset) and the overlap is
//! cross-faded with a linear ramp, so the seam has no hard edge.

use anyhow::{bail, Result};
use rayon::prelude::*;

use crate::hdr::FusedFrame;
use crate::mock::process::{linear_to_srgb, Plane};
use crate::{PanoramaOptions, Projection, Source};

/// Half-width of the offset search around a 50 % overlap, as a fraction of the
/// narrower frame: 25 % ..= 75 % of the frame width.
const SEARCH_BAND: f32 = 0.25;
/// Rows sampled by the SAD search; full-resolution rows, evenly spread.
const SAD_ROWS: u32 = 64;
/// Coarse SAD steps across the search band; the winner is refined by one step.
const SAD_STEPS: u32 = 256;
/// Vertical offset search range, as a fraction of the frame height.
const VERTICAL_BAND: f32 = 0.10;
/// Coarse vertical SAD steps across the whole band.
const VERTICAL_STEPS: u32 = 32;
/// Per-channel exposure/WB gain is clamped to this range.
const MAX_GAIN: f32 = 4.0;

/// Stitches `frames` left to right into one `FusedFrame` (linear RGB).
///
/// Frames must share one height; widths may differ. A single frame is returned
/// unchanged.
pub fn stitch(frames: &[&Source]) -> Result<FusedFrame> {
    Ok(stitch_with_seam_and_mask(frames)?.frame)
}

struct StitchedCanvas {
    frame: FusedFrame,
    valid: Vec<bool>,
}

fn stitch_with_seam_and_mask(frames: &[&Source]) -> Result<StitchedCanvas> {
    let Some(first) = frames.first() else {
        bail!("Panorama merge needs at least one frame");
    };
    let (width0, height) = first.size();
    if let Some(&bad) = frames.iter().find(|f| f.size().1 != height) {
        let (w, h) = bad.size();
        bail!("Panorama merge frames must share one height: {height} vs {h} ({w}px wide)");
    }
    if frames.len() == 1 {
        let len = width0 as usize * height as usize;
        return Ok(StitchedCanvas {
            frame: FusedFrame { width: width0, height, rgb: first.levels[0].data.clone() },
            valid: vec![true; len],
        });
    }

    let offsets: Vec<(u32, i32)> = frames
        .windows(2)
        .map(|pair| best_offset(&pair[0].levels[0], &pair[1].levels[0]))
        .collect();
    let mut xs = Vec::with_capacity(frames.len());
    let mut ys = Vec::with_capacity(frames.len());
    xs.push(0u32);
    ys.push(0i32);
    for &(dx, dy) in &offsets {
        xs.push(xs.last().unwrap() + dx);
        ys.push(ys.last().unwrap() + dy);
    }
    let canvas_width = xs.last().unwrap() + frames.last().unwrap().size().0;
    let min_y = *ys.iter().min().unwrap();
    let max_y = ys
        .iter()
        .zip(frames)
        .map(|(y, f)| *y as i64 + f.size().1 as i64)
        .max()
        .unwrap();
    let canvas_height = (max_y - min_y as i64) as u32;
    let tops: Vec<usize> = ys.iter().map(|y| (y - min_y) as usize).collect();

    let mut gains = vec![[1.0f32; 3]];
    for i in 1..frames.len() {
        let local = pair_gain(
            &frames[i - 1].levels[0],
            &frames[i].levels[0],
            offsets[i - 1].0,
            offsets[i - 1].1,
        );
        let prev = gains[i - 1];
        gains.push([prev[0] * local[0], prev[1] * local[1], prev[2] * local[2]]);
    }

    let cw = canvas_width as usize;
    let ch = canvas_height as usize;
    let mut rgb = vec![[0.0f32; 3]; cw * ch];
    let mut valid = vec![false; cw * ch];

    // Precompute minimum-error seam columns per overlap pair via dynamic programming.
    let mut seams: Vec<Option<(usize, Vec<usize>)>> = vec![None; frames.len()];
    for i in 1..frames.len() {
        let plane = &frames[i].levels[0];
        let overlap = (frames[i - 1].size().0 - offsets[i - 1].0).min(plane.width) as usize;
        if overlap < 2 {
            continue;
        }
        let prev_top = tops[i - 1];
        let prev_bot = prev_top + frames[i - 1].size().1 as usize;
        let cur_top = tops[i];
        let cur_bot = cur_top + plane.height as usize;
        let ov_top = prev_top.max(cur_top);
        let ov_bot = prev_bot.min(cur_bot);
        if ov_bot <= ov_top {
            continue;
        }
        let prev_plane = &frames[i - 1].levels[0];
        let prev_gain = gains[i - 1];
        let cur_gain = gains[i];
        let dx = offsets[i - 1].0 as usize;
        let rows = ov_bot - ov_top;
        let mut dp = vec![0.0f32; rows * overlap];
        let mut back = vec![0usize; rows * overlap];
        for r in 0..rows {
            let y_prev = (ov_top + r) - prev_top;
            let y_cur = (ov_top + r) - cur_top;
            for c in 0..overlap {
                let p0 = prev_plane.data[y_prev * prev_plane.width as usize + dx + c];
                let p1 = plane.data[y_cur * plane.width as usize + c];
                let cost = (p0[0] * prev_gain[0] - p1[0] * cur_gain[0]).abs()
                    + (p0[1] * prev_gain[1] - p1[1] * cur_gain[1]).abs()
                    + (p0[2] * prev_gain[2] - p1[2] * cur_gain[2]).abs();
                if r == 0 {
                    dp[c] = cost;
                    back[c] = c;
                } else {
                    let mut best_prev = c;
                    let mut best_val = dp[(r - 1) * overlap + c];
                    if c > 0 && dp[(r - 1) * overlap + c - 1] < best_val {
                        best_val = dp[(r - 1) * overlap + c - 1];
                        best_prev = c - 1;
                    }
                    if c + 1 < overlap && dp[(r - 1) * overlap + c + 1] < best_val {
                        best_val = dp[(r - 1) * overlap + c + 1];
                        best_prev = c + 1;
                    }
                    dp[r * overlap + c] = cost + best_val;
                    back[r * overlap + c] = best_prev;
                }
            }
        }
        let mut best_c = 0;
        let mut best_total = f32::INFINITY;
        for c in 0..overlap {
            let v = dp[(rows - 1) * overlap + c];
            if v < best_total {
                best_total = v;
                best_c = c;
            }
        }
        let mut path = vec![overlap / 2; ch];
        let mut cur_c = best_c;
        for r in (0..rows).rev() {
            path[ov_top + r] = cur_c;
            cur_c = back[r * overlap + cur_c];
        }
        seams[i] = Some((overlap, path));
    }

    rgb.par_chunks_mut(cw)
        .zip(valid.par_chunks_mut(cw))
        .enumerate()
        .for_each(|(y, (row, vrow))| {
            for (i, frame) in frames.iter().enumerate() {
                let plane = &frame.levels[0];
                let top = tops[i];
                if y < top || y >= top + plane.height as usize {
                    continue;
                }
                let x0 = xs[i] as usize;
                let gain = gains[i];
                let (prev_top, prev_bottom) = if i == 0 {
                    (0, 0)
                } else {
                    (tops[i - 1], tops[i - 1] + frames[i - 1].size().1 as usize)
                };
                let seam_info = seams[i].as_ref().map(|(ov, path)| (*ov, path[y]));
                for c in 0..plane.width as usize {
                    let raw = plane.data[(y - top) * plane.width as usize + c];
                    let pixel = [raw[0] * gain[0], raw[1] * gain[1], raw[2] * gain[2]];
                    let dst = x0 + c;
                    if let Some((overlap, seam_c)) = seam_info
                        && c < overlap
                        && y >= prev_top
                        && y < prev_bottom
                    {
                        let feather = ((overlap / 5) as f32).clamp(4.0, 28.0);
                        let dist = c as f32 - seam_c as f32;
                        let t = ((dist + feather) / (2.0 * feather)).clamp(0.0, 1.0);
                        let alpha = 0.5 - 0.5 * (std::f32::consts::PI * t).cos();
                        let under = row[dst];
                        row[dst] = [
                            under[0] + (pixel[0] - under[0]) * alpha,
                            under[1] + (pixel[1] - under[1]) * alpha,
                            under[2] + (pixel[2] - under[2]) * alpha,
                        ];
                    } else {
                        row[dst] = pixel;
                    }
                    vrow[dst] = true;
                }
            }
        });

    Ok(StitchedCanvas {
        frame: FusedFrame { width: canvas_width, height: canvas_height, rgb },
        valid,
    })
}

/// Stitches with the interface's projection, boundary warp, edge fill and auto-crop.
pub fn stitch_with_options(frames: &[&Source], options: &PanoramaOptions) -> Result<FusedFrame> {
    let mut canvas = stitch_with_seam_and_mask(frames)?;
    if frames.len() < 2 {
        return Ok(canvas.frame);
    }

    let effective_proj = match options.projection {
        Projection::Auto => {
            let aspect = canvas.frame.width as f32 / canvas.frame.height.max(1) as f32;
            if aspect >= 3.0 {
                Projection::Spherical
            } else if aspect >= 2.0 {
                Projection::Cylindrical
            } else {
                Projection::Perspective
            }
        }
        other => other,
    };

    if effective_proj != Projection::Perspective {
        canvas = project_with_mask(&canvas, effective_proj);
    }

    if options.boundary_warp > 0.0 {
        canvas = apply_boundary_warp(&canvas, options.boundary_warp);
    }

    if options.fill_edges {
        flood_fill_edges(&mut canvas);
    } else if options.auto_crop {
        canvas.frame = auto_crop_valid(&canvas);
    }

    Ok(canvas.frame)
}

/// Horizontal field of view assumed when converting pixels to angles. C1
/// takes the focal length from EXIF; the engine has no camera parameters in
/// `Source`, so the projection starts from one documented constant.
const ASSUMED_HFOV_DEG: f32 = 60.0;

fn project_with_mask(canvas: &StitchedCanvas, projection: Projection) -> StitchedCanvas {
    let base = &canvas.frame;
    let (width, height) = (base.width, base.height);
    if width < 2 || height < 2 || base.rgb.len() < width as usize * height as usize {
        return StitchedCanvas {
            frame: FusedFrame { width, height, rgb: base.rgb.clone() },
            valid: canvas.valid.clone(),
        };
    }
    let f = width as f32 / (2.0 * (ASSUMED_HFOV_DEG * 0.5).to_radians().tan());
    let cx = (width as f32 - 1.0) * 0.5;
    let cy = (height as f32 - 1.0) * 0.5;
    const ANGLE_LIMIT: f32 = 1.396_263_4;

    let mut rgb = vec![[0.0f32; 3]; width as usize * height as usize];
    let mut valid = vec![false; width as usize * height as usize];
    rgb.par_iter_mut()
        .zip(valid.par_iter_mut())
        .enumerate()
        .for_each(|(i, (out_px, out_ok))| {
            let x = (i % width as usize) as f32;
            let y = (i / width as usize) as f32;
            let theta = ((x - cx) / f).clamp(-ANGLE_LIMIT, ANGLE_LIMIT);
            let phi = ((y - cy) / f).clamp(-ANGLE_LIMIT, ANGLE_LIMIT);
            let cos_theta = theta.cos().max(1e-3);
            let (sx, sy) = match projection {
                Projection::Perspective | Projection::Auto => (x, y),
                Projection::Cylindrical => (cx + f * theta.tan(), cy + (y - cy) / cos_theta),
                Projection::Spherical => (cx + f * theta.tan(), cy + f * phi.tan() / cos_theta),
                Projection::Panini => {
                    let t = theta / ANGLE_LIMIT;
                    let squeezed = theta * (1.0 - 0.35 * t * t);
                    (cx + f * squeezed.tan(), cy + (y - cy) / squeezed.cos().max(1e-3))
                }
            };
            if !sx.is_finite()
                || !sy.is_finite()
                || sx < 0.0
                || sy < 0.0
                || sx > (width - 1) as f32
                || sy > (height - 1) as f32
            {
                return;
            }
            let ix = sx.round() as usize;
            let iy = sy.round() as usize;
            if !canvas.valid[iy * width as usize + ix] {
                return;
            }
            *out_px = sample_bilinear(base, sx, sy);
            *out_ok = true;
        });
    StitchedCanvas { frame: FusedFrame { width, height, rgb }, valid }
}

/// LR-style Boundary Warp mesh: stretches curved valid panorama boundaries
/// smoothly toward the rectangular frame edges according to `amount` (0..=100).
fn apply_boundary_warp(canvas: &StitchedCanvas, amount: f32) -> StitchedCanvas {
    let t = (amount / 100.0).clamp(0.0, 1.0);
    if t <= 0.0 {
        return StitchedCanvas {
            frame: FusedFrame {
                width: canvas.frame.width,
                height: canvas.frame.height,
                rgb: canvas.frame.rgb.clone(),
            },
            valid: canvas.valid.clone(),
        };
    }
    let w = canvas.frame.width as usize;
    let h = canvas.frame.height as usize;
    if w < 2 || h < 2 {
        return StitchedCanvas {
            frame: FusedFrame {
                width: canvas.frame.width,
                height: canvas.frame.height,
                rgb: canvas.frame.rgb.clone(),
            },
            valid: canvas.valid.clone(),
        };
    }
    let mut col_bounds = vec![(0usize, h - 1); w];
    for x in 0..w {
        let mut top = None;
        let mut bot = 0;
        for y in 0..h {
            if canvas.valid[y * w + x] {
                if top.is_none() {
                    top = Some(y);
                }
                bot = y;
            }
        }
        if let Some(top_y) = top {
            col_bounds[x] = (top_y, bot);
        }
    }

    let mut rgb = vec![[0.0f32; 3]; w * h];
    let mut valid = vec![false; w * h];
    for y in 0..h {
        let norm_y = y as f32 / (h - 1) as f32;
        for x in 0..w {
            let (top_y, bot_y) = col_bounds[x];
            if bot_y <= top_y {
                continue;
            }
            let warped_y = top_y as f32 + norm_y * (bot_y - top_y) as f32;
            let sy = y as f32 * (1.0 - t) + warped_y * t;
            let iy = sy.round().clamp(0.0, (h - 1) as f32) as usize;
            if canvas.valid[iy * w + x] {
                rgb[y * w + x] = sample_bilinear(&canvas.frame, x as f32, sy);
                valid[y * w + x] = true;
            }
        }
    }
    StitchedCanvas {
        frame: FusedFrame { width: canvas.frame.width, height: canvas.frame.height, rgb },
        valid,
    }
}

/// LR-style `cr_stage_flood_fill_edges`: iteratively propagates valid border
/// pixels outward into transparent corners/edges.
fn flood_fill_edges(canvas: &mut StitchedCanvas) {
    let w = canvas.frame.width as usize;
    let h = canvas.frame.height as usize;
    if w == 0 || h == 0 {
        return;
    }
    let max_iters = w.max(h);
    let mut next_rgb = canvas.frame.rgb.clone();
    let mut next_valid = canvas.valid.clone();
    for _ in 0..max_iters {
        let mut changed = false;
        for y in 0..h {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            for x in 0..w {
                let idx = y * w + x;
                if canvas.valid[idx] {
                    continue;
                }
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                let mut acc = [0.0f32; 3];
                let mut cnt = 0usize;
                for ny in y0..=y1 {
                    for nx in x0..=x1 {
                        let nidx = ny * w + nx;
                        if canvas.valid[nidx] {
                            let p = canvas.frame.rgb[nidx];
                            acc[0] += p[0];
                            acc[1] += p[1];
                            acc[2] += p[2];
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    next_rgb[idx] = [acc[0] / cnt as f32, acc[1] / cnt as f32, acc[2] / cnt as f32];
                    next_valid[idx] = true;
                    changed = true;
                }
            }
        }
        canvas.frame.rgb.copy_from_slice(&next_rgb);
        canvas.valid.copy_from_slice(&next_valid);
        if !changed {
            break;
        }
    }
}

/// Finds the largest axis-aligned rectangle containing only `valid == true` pixels.
fn auto_crop_valid(canvas: &StitchedCanvas) -> FusedFrame {
    let w = canvas.frame.width as usize;
    let h = canvas.frame.height as usize;
    if w == 0 || h == 0 || canvas.valid.iter().all(|&v| v) {
        return FusedFrame {
            width: canvas.frame.width,
            height: canvas.frame.height,
            rgb: canvas.frame.rgb.clone(),
        };
    }
    let mut heights = vec![0usize; w];
    let mut best_area = 0usize;
    let mut best_rect = (0usize, 0usize, w, h);

    for y in 0..h {
        for x in 0..w {
            heights[x] = if canvas.valid[y * w + x] { heights[x] + 1 } else { 0 };
        }
        let mut stack: Vec<usize> = Vec::new();
        for x in 0..=w {
            let cur_h = if x == w { 0 } else { heights[x] };
            while let Some(&top) = stack.last() {
                if heights[top] <= cur_h {
                    break;
                }
                stack.pop();
                let rect_h = heights[top];
                let left = stack.last().map_or(0, |&p| p + 1);
                let rect_w = x - left;
                let area = rect_w * rect_h;
                if area > best_area {
                    best_area = area;
                    best_rect = (left, y + 1 - rect_h, rect_w, rect_h);
                }
            }
            stack.push(x);
        }
    }

    if best_area == 0 {
        return FusedFrame {
            width: canvas.frame.width,
            height: canvas.frame.height,
            rgb: canvas.frame.rgb.clone(),
        };
    }
    let (rx, ry, rw, rh) = best_rect;
    let mut cropped = Vec::with_capacity(rw * rh);
    for y in ry..ry + rh {
        let start = y * w + rx;
        cropped.extend_from_slice(&canvas.frame.rgb[start..start + rw]);
    }
    FusedFrame { width: rw as u32, height: rh as u32, rgb: cropped }
}

fn sample_bilinear(frame: &FusedFrame, x: f32, y: f32) -> [f32; 3] {
    let w = frame.width as f32;
    let h = frame.height as f32;
    let x = x.clamp(0.0, w - 1.001);
    let y = y.clamp(0.0, h - 1.001);
    let (x0, y0) = (x as u32, y as u32);
    let (x1, y1) = ((x0 + 1).min(frame.width - 1), (y0 + 1).min(frame.height - 1));
    let (tx, ty) = (x - x0 as f32, y - y0 as f32);
    let at = |xx: u32, yy: u32| frame.rgb[yy as usize * frame.width as usize + xx as usize];
    let (a, b, c, d) = (at(x0, y0), at(x1, y0), at(x0, y1), at(x1, y1));
    let mut out = [0.0f32; 3];
    for k in 0..3 {
        let top = a[k] + (b[k] - a[k]) * tx;
        let bottom = c[k] + (d[k] - c[k]) * tx;
        out[k] = (top + (bottom - top) * ty).clamp(0.0, 1.0);
    }
    out
}

/// 8-bit sRGB samples for a TIFF, using the engine's own transfer function.
pub fn to_srgb8(frame: &FusedFrame) -> Vec<u8> {
    let mut out = vec![0u8; frame.rgb.len() * 3];
    out.par_chunks_mut(3).zip(frame.rgb.par_iter()).for_each(|(out, pixel)| {
        for k in 0..3 {
            out[k] = (linear_to_srgb(pixel[k].clamp(0.0, 1.0)) * 255.0 + 0.5) as u8;
        }
    });
    out
}

/// Offset of `b`'s top-left corner relative to `a`, in pixels.
fn best_offset(a: &Plane, b: &Plane) -> (u32, i32) {
    let min_width = a.width.min(b.width);
    let lo = (min_width as f32 * (0.5 - SEARCH_BAND)) as u32;
    let hi = (min_width as f32 * (0.5 + SEARCH_BAND)) as u32;
    let step = ((hi - lo) / SAD_STEPS).max(1);
    let mut best_x = lo;
    let mut best_cost = f64::INFINITY;
    let mut x = lo;
    while x <= hi {
        let cost = sad(a, b, x, 0);
        if cost < best_cost {
            best_cost = cost;
            best_x = x;
        }
        x += step;
    }
    best_x = refine_x(a, b, best_x, step, lo, hi, 0).0;

    let span = (b.height as f32 * VERTICAL_BAND) as i32;
    let y_step = ((2 * span) as u32 / VERTICAL_STEPS).max(1) as i32;
    let mut best_y = 0;
    best_cost = sad(a, b, best_x, 0);
    for y in (-span..=span).step_by(y_step as usize) {
        let cost = sad(a, b, best_x, y);
        if cost < best_cost {
            best_cost = cost;
            best_y = y;
        }
    }
    best_y = refine_y(a, b, best_x, best_y, y_step, span).0;
    best_x = refine_x(a, b, best_x, step, lo, hi, best_y).0;
    best_y = refine_y(a, b, best_x, best_y, y_step, span).0;
    (best_x, best_y)
}

/// One-pixel refinement of the column offset around `best`.
fn refine_x(a: &Plane, b: &Plane, best: u32, step: u32, lo: u32, hi: u32, sy: i32) -> (u32, f64) {
    let from = best.saturating_sub(step).max(lo);
    let to = (best + step).min(hi);
    let mut winner = (best, f64::INFINITY);
    for x in from..=to {
        let cost = sad(a, b, x, sy);
        if cost < winner.1 {
            winner = (x, cost);
        }
    }
    winner
}

/// One-pixel refinement of the vertical offset around `best`.
fn refine_y(a: &Plane, b: &Plane, sx: u32, best: i32, step: i32, span: i32) -> (i32, f64) {
    let from = (best - step).max(-span);
    let to = (best + step).min(span);
    let mut winner = (best, f64::INFINITY);
    for y in from..=to {
        let cost = sad(a, b, sx, y);
        if cost < winner.1 {
            winner = (y, cost);
        }
    }
    winner
}

/// Per-channel gain that matches `b`'s overlap mean to `a`'s (exposure + WB).
fn pair_gain(a: &Plane, b: &Plane, sx: u32, sy: i32) -> [f32; 3] {
    let overlap = a.width.saturating_sub(sx).min(b.width);
    let first = (-sy).max(0);
    let last = (a.height as i32 - sy).min(b.height as i32);
    if overlap == 0 || last <= first {
        return [1.0; 3];
    }
    let mut mean_a = [0.0f64; 3];
    let mut mean_b = [0.0f64; 3];
    for y in first..last {
        let a_row = (y + sy) as usize * a.width as usize + sx as usize;
        let b_row = y as usize * b.width as usize;
        for c in 0..overlap as usize {
            let pa = a.data[a_row + c];
            let pb = b.data[b_row + c];
            for k in 0..3 {
                mean_a[k] += pa[k] as f64;
                mean_b[k] += pb[k] as f64;
            }
        }
    }
    let n = (last - first) as f64 * overlap as f64;
    let mut gain = [1.0f32; 3];
    for k in 0..3 {
        let mb = mean_b[k] / n;
        if mb > 1e-6 {
            let ratio = (mean_a[k] / n) / mb;
            gain[k] = ratio.clamp(1.0 / MAX_GAIN as f64, MAX_GAIN as f64) as f32;
        }
    }
    gain
}

/// Mean absolute RGB difference over the overlap for one candidate offset.
///
/// Each side's per-channel overlap mean is removed first, so an exposure or WB
/// difference scales the texture instead of dominating the match.
fn sad(a: &Plane, b: &Plane, sx: u32, sy: i32) -> f64 {
    let overlap = a.width.saturating_sub(sx).min(b.width);
    if overlap == 0 {
        return f64::INFINITY;
    }
    let first = (-sy).max(0);
    let last = (a.height as i32 - sy).min(b.height as i32);
    if last <= first {
        return f64::INFINITY;
    }
    let valid = (last - first) as u32;
    let rows = valid.min(SAD_ROWS);
    let row_at = |r: u32| first as usize + (r as u64 * valid as u64 / rows as u64) as usize;
    let mut sum_a = [0.0f64; 3];
    let mut sum_b = [0.0f64; 3];
    for r in 0..rows {
        let by = row_at(r);
        let ay = (by as i32 + sy) as usize;
        let a0 = ay * a.width as usize + sx as usize;
        let b0 = by * b.width as usize;
        for c in 0..overlap as usize {
            let pa = a.data[a0 + c];
            let pb = b.data[b0 + c];
            for k in 0..3 {
                sum_a[k] += pa[k] as f64;
                sum_b[k] += pb[k] as f64;
            }
        }
    }
    let n = rows as f64 * overlap as f64;
    let mean_a = sum_a.map(|v| v / n);
    let mean_b = sum_b.map(|v| v / n);
    let mut sum = 0.0f64;
    for r in 0..rows {
        let by = row_at(r);
        let ay = (by as i32 + sy) as usize;
        let a0 = ay * a.width as usize + sx as usize;
        let b0 = by * b.width as usize;
        for c in 0..overlap as usize {
            let pa = a.data[a0 + c];
            let pb = b.data[b0 + c];
            sum += (((pa[0] as f64 - mean_a[0]) - (pb[0] as f64 - mean_b[0])).abs()
                + ((pa[1] as f64 - mean_a[1]) - (pb[1] as f64 - mean_b[1])).abs()
                + ((pa[2] as f64 - mean_a[2]) - (pb[2] as f64 - mean_b[2])).abs()) as f64;
        }
    }
    sum / (n * 3.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wider scene split into overlapping crops, so the true shift is known.
    fn scene(width: u32, height: u32) -> Source {
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                let t = x as f32 / width as f32;
                // Gentle, unique column profile: the SAD search needs no two
                // columns alike, but the scene itself must not have hard edges.
                let band = (t * 7.0).sin() * 0.03 + (t * 19.0).sin() * 0.015;
                // Stay off black: the sRGB curve amplifies tiny linear steps
                // near zero into visible 8-bit jumps.
                let p = [0.15 + 0.7 * t + band, 0.35 + 0.2 * (y as f32 / height as f32), 0.8 - 0.5 * t];
                let q = p.map(|v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16);
                rgba.extend_from_slice(&[q[0], q[1], q[2], u16::MAX]);
            }
        }
        Source::from_rgba16(width, height, &rgba)
    }

    /// Crop of `scene` starting at `left`.
    fn crop(scene: &Source, left: u32, width: u32) -> Source {
        let (sw, h) = scene.size();
        let mut rgba = Vec::with_capacity((width * h * 4) as usize);
        for y in 0..h {
            for x in left..left + width {
                let px = scene.levels[0].data[(y * sw + x) as usize];
                let q = px.map(|v| (v * 65535.0).round() as u16);
                rgba.extend_from_slice(&[q[0], q[1], q[2], u16::MAX]);
            }
        }
        Source::from_rgba16(width, h, &rgba)
    }

    /// Crop of `scene` starting at `(left, top)`.
    fn crop_xy(scene: &Source, left: u32, top: u32, width: u32, height: u32) -> Source {
        let sw = scene.size().0;
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for y in top..top + height {
            for x in left..left + width {
                let px = scene.levels[0].data[(y * sw + x) as usize];
                let q = px.map(|v| (v * 65535.0).round() as u16);
                rgba.extend_from_slice(&[q[0], q[1], q[2], u16::MAX]);
            }
        }
        Source::from_rgba16(width, height, &rgba)
    }

    /// Flat, per-pixel-textured scene: equal means everywhere, unique columns.
    fn textured_scene(width: u32, height: u32) -> Source {
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                let h = x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663);
                let n = ((h >> 9) & 0xff) as f32 / 255.0 - 0.5;
                let p = [0.5 + 0.12 * n, 0.45 + 0.12 * n, 0.55 - 0.10 * n];
                let q = p.map(|v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16);
                rgba.extend_from_slice(&[q[0], q[1], q[2], u16::MAX]);
            }
        }
        Source::from_rgba16(width, height, &rgba)
    }

    fn srgb8(p: [f32; 3]) -> [u8; 3] {
        p.map(|v| (linear_to_srgb(v.clamp(0.0, 1.0)) * 255.0 + 0.5) as u8)
    }

    #[test]
    fn two_translated_frames_keep_the_overlap_width_and_leave_no_hard_seam() {
        let wide = scene(240, 40);
        let (a, b) = (crop(&wide, 0, 160), crop(&wide, 80, 160));
        let fused = stitch(&[&a, &b]).unwrap();
        assert_eq!(fused.width, 240, "the 80 px overlap was not found");
        assert_eq!(fused.height, 40);

        // The ramp spans the whole overlap, so no neighbouring columns jump.
        let pixels = to_srgb8(&fused);
        let stride = fused.width as usize * 3;
        for y in 0..fused.height as usize {
            for x in 1..fused.width as usize {
                for k in 0..3 {
                    let d = (pixels[y * stride + x * 3 + k] as i16
                        - pixels[y * stride + (x - 1) * 3 + k] as i16)
                        .abs();
                    assert!(d <= 8, "hard seam at ({x},{y}) channel {k}: delta {d}");
                }
            }
        }
    }

    #[test]
    fn a_single_frame_is_returned_unchanged() {
        let mut rgba = Vec::new();
        for y in 0..16u32 {
            for x in 0..32u32 {
                rgba.extend_from_slice(&[(x * 7) as u8, (y * 15) as u8, 128, 255]);
            }
        }
        let src = Source::from_rgba(32, 16, &rgba);
        let fused = stitch(&[&src]).unwrap();
        assert_eq!((fused.width, fused.height), (32, 16));
        let out = to_srgb8(&fused);
        let rgb: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
        for (a, b) in out.iter().zip(&rgb) {
            assert!(a.abs_diff(*b) <= 1, "pixel changed: {a} vs {b}");
        }
    }

    #[test]
    fn an_80_percent_exposure_frame_is_matched_across_the_seam() {
        let wide = textured_scene(240, 48);
        let a = crop_xy(&wide, 0, 0, 160, 48);
        let mut b = crop_xy(&wide, 80, 0, 160, 48);
        for pixel in &mut b.levels[0].data {
            for v in pixel {
                *v *= 0.8;
            }
        }
        let fused = stitch(&[&a, &b]).unwrap();
        assert_eq!(fused.width, 240, "the 80 px overlap was not found");
        assert_eq!(fused.height, 48);

        // Overlap is canvas x 80..160. Compare the mostly-first and
        // mostly-second halves; without compensation the second is 20 % dark.
        let pixels = to_srgb8(&fused);
        let stride = fused.width as usize * 3;
        let mean = |x0: u32, x1: u32| {
            let mut sum = [0.0f64; 3];
            for y in 0..fused.height as usize {
                for x in x0 as usize..x1 as usize {
                    for k in 0..3 {
                        sum[k] += pixels[y * stride + x * 3 + k] as f64;
                    }
                }
            }
            let n = (x1 - x0) as f64 * fused.height as f64;
            sum.map(|v| v / n)
        };
        let left = mean(81, 91);
        let right = mean(149, 159);
        for k in 0..3 {
            assert!(
                (left[k] - right[k]).abs() < 2.0,
                "seam sides differ on channel {k}: {:.2} vs {:.2}",
                left[k],
                right[k]
            );
        }
    }

    #[test]
    fn a_five_pixel_vertical_offset_is_aligned() {
        let wide = textured_scene(240, 90);
        let a = crop_xy(&wide, 0, 0, 160, 80);
        let b = crop_xy(&wide, 80, 5, 160, 80);
        let fused = stitch(&[&a, &b]).unwrap();
        assert_eq!(fused.width, 240, "the 80 px horizontal overlap was not found");
        assert_eq!(fused.height, 85, "the 5 px vertical offset was not applied");

        // A pixel only the second frame covers must show the scene at its
        // vertically shifted position, not the unshifted one.
        let pixels = to_srgb8(&fused);
        let stride = fused.width as usize * 3;
        for (x, y) in [(200u32, 60u32), (150, 50), (120, 70)] {
            let expected = srgb8(wide.levels[0].data[(y * 240 + x) as usize]);
            let at = y as usize * stride + x as usize * 3;
            for k in 0..3 {
                assert!(
                    pixels[at + k].abs_diff(expected[k]) <= 1,
                    "({x},{y}) channel {k}: {} vs {}",
                    pixels[at + k],
                    expected[k]
                );
            }
        }
    }

    #[test]
    fn perspective_projection_matches_the_legacy_stitch_byte_for_byte() {
        let wide = textured_scene(240, 48);
        let a = crop(&wide, 0, 160);
        let b = crop(&wide, 80, 160);
        let legacy = stitch(&[&a, &b]).unwrap();
        let options = PanoramaOptions {
            projection: Projection::Perspective,
            ..PanoramaOptions::default()
        };
        let projected = stitch_with_options(&[&a, &b], &options).unwrap();
        assert_eq!(legacy.width, projected.width);
        assert_eq!(legacy.height, projected.height);
        assert_eq!(legacy.rgb, projected.rgb);
    }

    #[test]
    fn a_single_frame_is_unchanged_by_every_projection() {
        let wide = textured_scene(64, 32);
        for projection in Projection::ALL {
            let options = PanoramaOptions {
                projection,
                auto_crop: false,
                ..PanoramaOptions::default()
            };
            let fused = stitch_with_options(&[&wide], &options).unwrap();
            assert_eq!(fused.rgb, wide.levels[0].data, "{projection:?}");
        }
    }

    #[test]
    fn cylindrical_spherical_and_panini_keep_the_canvas_and_stay_finite() {
        let wide = textured_scene(96, 32);
        let a = crop(&wide, 0, 64);
        let b = crop(&wide, 32, 64);
        let perspective = stitch(&[&a, &b]).unwrap();
        let mut changed = [false; 3];
        for (slot, projection) in
            [Projection::Cylindrical, Projection::Spherical, Projection::Panini]
                .into_iter()
                .enumerate()
        {
            let options = PanoramaOptions {
                projection,
                auto_crop: false,
                ..PanoramaOptions::default()
            };
            let fused = stitch_with_options(&[&a, &b], &options).unwrap();
            assert_eq!((fused.width, fused.height), (perspective.width, perspective.height));
            assert!(
                fused.rgb.iter().flatten().all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
                "{projection:?} produced a non-finite pixel"
            );
            changed[slot] = fused.rgb != perspective.rgb;
        }
        assert!(changed.iter().any(|&c| c), "no projection changed the canvas");
    }

    #[test]
    fn spherical_poles_never_produce_nan() {
        // A very narrow frame makes the assumed 60-degree FOV put the top and
        // bottom rows beyond +/-80 degrees, which is where tan() would blow up.
        let mut rgba = Vec::new();
        for y in 0..17u32 {
            for x in 0..5u32 {
                rgba.extend_from_slice(&[(x * 50) as u8, (y * 12) as u8, 90, 255]);
            }
        }
        let a = Source::from_rgba(5, 17, &rgba);
        let mut b = Source::from_rgba(5, 17, &rgba);
        for pixel in &mut b.levels[0].data {
            pixel[0] *= 0.9;
        }
        let options = PanoramaOptions {
            projection: Projection::Spherical,
            ..PanoramaOptions::default()
        };
        let fused = stitch_with_options(&[&a, &b], &options).unwrap();
        assert!(fused.rgb.iter().flatten().all(|v| v.is_finite()));
        assert!(fused.rgb.iter().flatten().all(|v| (0.0..=1.0).contains(v)));
    }

    #[test]
    fn out_of_range_warp_types_fall_back_to_perspective() {
        for code in [-2, 0, 1, 2, 6, 99, i32::MAX] {
            assert_eq!(Projection::from_warp_type(code), Projection::Perspective, "{code}");
        }
        assert_eq!(Projection::from_warp_type(3), Projection::Cylindrical);
        assert_eq!(Projection::from_warp_type(4), Projection::Spherical);
        assert_eq!(Projection::from_warp_type(5), Projection::Panini);
        assert_eq!(Projection::Spherical.warp_type(), 4);
    }
}
