//! LR-style scored HDR-to-SDR luminance auto tone mapping.
//!
//! Generates candidate luminance ramps (exposure + shoulder compression +
//! shadow lift), scores them across percentile, clipping, contrast, and bright-
//! chroma criteria, and scales linear RGB by `Y_out / Y_in` so hue ratios stay
//! untouched (color science remains Capture One's).

use rayon::prelude::*;

use crate::hdr::FusedFrame;

/// Luminance percentiles and highlight-clipping summary of a linear frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LuminanceStats {
    pub p25: f32,
    pub p50: f32,
    pub p75: f32,
    pub p90: f32,
    pub p98: f32,
    pub over_fraction: f32,
}

#[derive(Clone, Copy, Debug)]
struct CandidateRamp {
    exposure_ev: f32,
    shoulder: f32,
    shadow_lift: f32,
}

#[inline]
fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0].max(0.0) + 0.7152 * rgb[1].max(0.0) + 0.0722 * rgb[2].max(0.0)
}

#[inline]
fn encode_srgb_scalar(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// Computes sampled luminance percentiles (`p25..p98`) and over-1.0 fraction.
pub fn compute_luminance_stats(rgb: &[[f32; 3]]) -> LuminanceStats {
    if rgb.is_empty() {
        return LuminanceStats {
            p25: 0.0,
            p50: 0.0,
            p75: 0.0,
            p90: 0.0,
            p98: 0.0,
            over_fraction: 0.0,
        };
    }
    let step = (rgb.len() / 65_536).max(1);
    let mut lumas = Vec::with_capacity((rgb.len() / step) + 1);
    let mut over = 0usize;
    let mut total = 0usize;
    for px in rgb.iter().step_by(step) {
        let y = luma(*px);
        if y > 1.0 {
            over += 1;
        }
        total += 1;
        lumas.push(y);
    }
    lumas.sort_by(|a, b| a.total_cmp(b));
    let at = |q: f32| -> f32 {
        let idx = ((lumas.len() - 1) as f32 * q).round() as usize;
        lumas[idx]
    };
    LuminanceStats {
        p25: at(0.25),
        p50: at(0.50),
        p75: at(0.75),
        p90: at(0.90),
        p98: at(0.98),
        over_fraction: over as f32 / total.max(1) as f32,
    }
}

#[inline]
fn eval_candidate_luma(y_in: f32, cand: CandidateRamp) -> f32 {
    if y_in <= 0.0 {
        return 0.0;
    }
    let gain = 2f32.powf(cand.exposure_ev);
    let mut y = y_in * gain;
    if cand.shadow_lift > 0.0 {
        // Gentle toe lift in deep shadows without lifting black to grey.
        let s = y / (y + 0.08);
        y += cand.shadow_lift * 0.05 * s * (1.0 - s);
    }
    // Smooth Filmic/Reinhard shoulder compression controlled by `shoulder`.
    let k = cand.shoulder.max(0.05);
    let compressed = (y * (1.0 + y * k * 0.25)) / (1.0 + y * (1.0 + k * 0.35));
    let blended = y * (1.0 - k) + compressed * k;
    blended.clamp(0.0, 1.0)
}

fn score_candidate(stats: LuminanceStats, cand: CandidateRamp) -> f32 {
    let m25 = encode_srgb_scalar(eval_candidate_luma(stats.p25, cand));
    let m50 = encode_srgb_scalar(eval_candidate_luma(stats.p50, cand));
    let m75 = encode_srgb_scalar(eval_candidate_luma(stats.p75, cand));
    let m90 = encode_srgb_scalar(eval_candidate_luma(stats.p90, cand));
    let m98 = encode_srgb_scalar(eval_candidate_luma(stats.p98, cand));

    // Midtone anchor around 0.44 in sRGB.
    let mid_score = 1.0 - ((m50 - 0.44).abs() * 2.4).min(1.0);
    // Highlight clipping penalty: p98 should stay cleanly below 0.995 when HDR headroom exists.
    let clip_penalty = if m98 >= 0.995 { 0.8 } else { (m98 - 0.94).max(0.0) * 4.0 };
    // Dynamic range utilization & tonal separation across shadow/mid/high.
    let local_s = (m50 - m25).clamp(0.0, 0.4) * 2.2;
    let local_m = (m75 - m50).clamp(0.0, 0.4) * 2.5;
    let local_h = (m98 - m90).clamp(0.0, 0.3) * 2.8;
    // Penalize excessive exposure boost when highlights already clip.
    let bright_chroma_penalty = stats.over_fraction * cand.exposure_ev.max(0.0) * 0.9;
    // Mild preference for balanced shoulder over extreme compression.
    let ramp_smooth = 1.0 - (cand.shoulder - 0.55).abs() * 0.35;

    1.8 * mid_score + 0.9 * (local_s + local_m + local_h) + 0.4 * ramp_smooth
        - clip_penalty
        - bright_chroma_penalty
}

/// Applies scored HDR-to-SDR luminance tone mapping to `fused.rgb` in place.
///
/// Preserves chromaticity ratios (`R:G:B`) while mapping HDR headroom into `[0, 1]`.
pub fn apply_auto_sdr(fused: &mut FusedFrame) {
    if fused.rgb.is_empty() {
        return;
    }
    let stats = compute_luminance_stats(&fused.rgb);
    if stats.p98 <= 1e-5 {
        return;
    }

    let exposures = [-1.5f32, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5];
    let shoulders = [0.25f32, 0.5, 0.75, 0.95];
    let lifts = [0.0f32, 0.35, 0.7];

    let mut best = CandidateRamp {
        exposure_ev: 0.0,
        shoulder: 0.5,
        shadow_lift: 0.0,
    };
    let mut best_score = f32::NEG_INFINITY;

    for &exposure_ev in &exposures {
        for &shoulder in &shoulders {
            for &shadow_lift in &lifts {
                let cand = CandidateRamp {
                    exposure_ev,
                    shoulder,
                    shadow_lift,
                };
                let s = score_candidate(stats, cand);
                if s > best_score {
                    best_score = s;
                    best = cand;
                }
            }
        }
    }

    fused.rgb.par_iter_mut().for_each(|px| {
        let y_in = luma(*px);
        if y_in <= 1e-6 {
            return;
        }
        let y_out = eval_candidate_luma(y_in, best);
        let scale = y_out / y_in;
        px[0] = (px[0].max(0.0) * scale).clamp(0.0, 1.0);
        px[1] = (px[1].max(0.0) * scale).clamp(0.0, 1.0);
        px[2] = (px[2].max(0.0) * scale).clamp(0.0, 1.0);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_sdr_compresses_hdr_headroom_and_preserves_hue_ratios() {
        let mut frame = FusedFrame {
            width: 4,
            height: 2,
            rgb: vec![
                [0.02, 0.01, 0.005],
                [0.18, 0.18, 0.18],
                [0.8, 0.4, 0.2],
                [2.4, 1.2, 0.6],
                [4.0, 2.0, 1.0],
                [0.05, 0.1, 0.2],
                [1.5, 1.5, 1.5],
                [0.0, 0.0, 0.0],
            ],
        };
        apply_auto_sdr(&mut frame);
        for px in &frame.rgb {
            assert!(px.iter().all(|&c| c.is_finite() && (0.0..=1.0).contains(&c)));
        }
        // Highlight ratio 4:2:1 at index 4 should remain close to 4:2:1 (all < 1.0).
        let hi = frame.rgb[4];
        assert!(hi[0] > hi[1] && hi[1] > hi[2]);
    }
}
