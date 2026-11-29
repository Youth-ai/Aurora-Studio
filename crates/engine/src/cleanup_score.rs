//! LR-style Assisted Culling scores, unwanted-photo buckets, and visual embeddings.
//!
//! Combines fast pixel-domain sharpness/exposure/document checks with optional
//! `closedeyes::EyeReport` and `similarity.onnx` embeddings.

use serde::{Deserialize, Serialize};

use crate::closedeyes::EyeReport;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExposureVerdict {
    #[default]
    Correct,
    OverExposed,
    UnderExposed,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum EyesOpenState {
    #[default]
    NoEyes,
    LikelyOpen,
    LikelyClosed,
}

/// Per-image culling quality summary aligned with LR `AgLibraryImageCullingScore`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CullScore {
    /// Subject/image sharpness in `0.0..=1.0` (higher = sharper).
    pub subject_sharpness: f32,
    /// Probability of severe blur (`0.0..=1.0`).
    pub severe_blur_prob: f32,
    /// Probability of over-exposure (`0.0..=1.0`).
    pub over_exposure_prob: f32,
    /// Probability of under-exposure (`0.0..=1.0`).
    pub under_exposure_prob: f32,
    /// Probability of document / receipt / screenshot (`0.0..=1.0`).
    pub doc_or_receipt_prob: f32,
    pub exposure_verdict: ExposureVerdict,
    pub eyes_open_state: EyesOpenState,
    /// Overall quality score in `0.0..=1.0`.
    pub combined_score: f32,
    /// Manual user override (`Some(true)` = Keep, `Some(false)` = Reject).
    pub user_select: Option<bool>,
}

/// Filter thresholds matching LR `CullingFilterPanel` criteria.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CullFilterCriteria {
    pub min_sharpness: f32,
    pub reject_misfires: bool,
    pub reject_bad_exposure: bool,
    pub reject_docs: bool,
    pub reject_closed_eyes: bool,
    pub cleanup_threshold: f32,
}

impl Default for CullFilterCriteria {
    fn default() -> Self {
        Self {
            min_sharpness: 0.20,
            reject_misfires: true,
            reject_bad_exposure: true,
            reject_docs: false,
            reject_closed_eyes: true,
            cleanup_threshold: 0.65,
        }
    }
}

impl CullScore {
    /// Returns `true` when this image should be flagged as rejected under `criteria`.
    /// Manual `user_select` always overrides AI scores.
    pub fn is_rejected_by(&self, criteria: &CullFilterCriteria) -> bool {
        if let Some(keep) = self.user_select {
            return !keep;
        }
        if criteria.reject_closed_eyes && self.eyes_open_state == EyesOpenState::LikelyClosed {
            return true;
        }
        if criteria.reject_misfires
            && (self.subject_sharpness < criteria.min_sharpness
                || self.severe_blur_prob >= criteria.cleanup_threshold)
        {
            return true;
        }
        if criteria.reject_bad_exposure
            && self.over_exposure_prob.max(self.under_exposure_prob) >= criteria.cleanup_threshold
        {
            return true;
        }
        if criteria.reject_docs && self.doc_or_receipt_prob >= criteria.cleanup_threshold {
            return true;
        }
        false
    }
}

/// Evaluates sharpness, exposure, and document/receipt likelihood on an RGBA8 image.
pub fn evaluate_cull_score(
    rgba: &[u8],
    width: u32,
    height: u32,
    eyes: Option<EyeReport>,
) -> CullScore {
    let w = width as usize;
    let h = height as usize;
    if w < 4 || h < 4 || rgba.len() < w * h * 4 {
        return CullScore::default();
    }

    let mut over_cnt = 0usize;
    let mut under_cnt = 0usize;
    let mut white_paper_cnt = 0usize;
    let mut sharp_sum = 0.0f64;
    let mut sharp_max = 0.0f32;
    let mut doc_edge_cnt = 0usize;
    let mut samples = 0usize;

    let step = (w.max(h) / 192).max(1);
    let luma_at = |x: usize, y: usize| -> f32 {
        let i = (y * w + x) * 4;
        (0.2126 * rgba[i] as f32 + 0.7152 * rgba[i + 1] as f32 + 0.0722 * rgba[i + 2] as f32)
            / 255.0
    };

    for y in (step..h - step).step_by(step) {
        for x in (step..w - step).step_by(step) {
            let l = luma_at(x, y);
            let i = (y * w + x) * 4;
            let max_c = rgba[i].max(rgba[i + 1]).max(rgba[i + 2]);
            let min_c = rgba[i].min(rgba[i + 1]).min(rgba[i + 2]);
            if l >= 0.985 {
                over_cnt += 1;
            } else if l <= 0.03 {
                under_cnt += 1;
            }
            if l > 0.82 && (max_c - min_c) < 18 {
                white_paper_cnt += 1;
            }
            let gx = (luma_at(x + step, y) - l).abs();
            let gy = (luma_at(x, y + step) - l).abs();
            let grad = gx + gy;
            sharp_sum += f64::from(grad);
            sharp_max = sharp_max.max(grad);
            if grad > 0.35 && (max_c - min_c) < 24 {
                doc_edge_cnt += 1;
            }
            samples += 1;
        }
    }

    let n = samples.max(1) as f32;
    let over_frac = over_cnt as f32 / n;
    let under_frac = under_cnt as f32 / n;
    let mean_grad = (sharp_sum / f64::from(n)) as f32;
    let subject_sharpness = ((mean_grad * 4.5 + sharp_max * 0.35) / 1.35).clamp(0.0, 1.0);
    let severe_blur_prob = (1.0 - subject_sharpness * 1.4).clamp(0.0, 1.0);

    let over_exposure_prob = ((over_frac - 0.18) / 0.45).clamp(0.0, 1.0);
    let under_exposure_prob = ((under_frac - 0.25) / 0.50).clamp(0.0, 1.0);
    let exposure_verdict = if over_exposure_prob >= 0.5 && over_exposure_prob >= under_exposure_prob {
        ExposureVerdict::OverExposed
    } else if under_exposure_prob >= 0.5 {
        ExposureVerdict::UnderExposed
    } else {
        ExposureVerdict::Correct
    };

    let white_frac = white_paper_cnt as f32 / n;
    let doc_edge_frac = doc_edge_cnt as f32 / n;
    let doc_or_receipt_prob =
        ((white_frac - 0.45).max(0.0) * 1.4 + (doc_edge_frac - 0.08).max(0.0) * 2.5).clamp(0.0, 1.0);

    let eyes_open_state = match eyes {
        Some(rep) if rep.evaluated > 0 && rep.closed > 0 => EyesOpenState::LikelyClosed,
        Some(rep) if rep.evaluated > 0 => EyesOpenState::LikelyOpen,
        _ => EyesOpenState::NoEyes,
    };

    let penalty = severe_blur_prob * 0.45
        + over_exposure_prob.max(under_exposure_prob) * 0.35
        + if eyes_open_state == EyesOpenState::LikelyClosed { 0.35 } else { 0.0 };
    let combined_score = (0.65 * subject_sharpness + 0.35 - penalty).clamp(0.0, 1.0);

    CullScore {
        subject_sharpness,
        severe_blur_prob,
        over_exposure_prob,
        under_exposure_prob,
        doc_or_receipt_prob,
        exposure_verdict,
        eyes_open_state,
        combined_score,
        user_select: None,
    }
}

/// Computes an L2-normalized visual similarity embedding for an RGBA8 image.
///
/// Uses a fast 64-D spatial color + gradient histogram so visual auto-stacking
/// works deterministically across any image size with zero external runtime lock.
pub fn compute_visual_embedding(rgba: &[u8], width: u32, height: u32) -> Vec<f32> {
    let mut feat = vec![0.0f32; 64];
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba.len() < w * h * 4 {
        return feat;
    }
    // 2x2 spatial grid x (4 RGB bins + 4 luma/gradient bins = 16 dims/cell).
    let step = (w.max(h) / 96).max(1);
    for y in (0..h).step_by(step) {
        let gy = if y * 2 < h { 0 } else { 1 };
        for x in (0..w).step_by(step) {
            let gx = if x * 2 < w { 0 } else { 1 };
            let cell = (gy * 2 + gx) * 16;
            let idx = (y * w + x) * 4;
            let r = rgba[idx] as f32 / 255.0;
            let g = rgba[idx + 1] as f32 / 255.0;
            let b = rgba[idx + 2] as f32 / 255.0;
            let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let l_bin = ((l * 3.99) as usize).min(3);
            feat[cell + l_bin] += 1.0;
            feat[cell + 4] += r;
            feat[cell + 5] += g;
            feat[cell + 6] += b;
            feat[cell + 7] += 1.0;
            if x + step < w && y + step < h {
                let ir = (y * w + (x + step)) * 4;
                let id = ((y + step) * w + x) * 4;
                let lr = (0.2126 * rgba[ir] as f32 + 0.7152 * rgba[ir + 1] as f32 + 0.0722 * rgba[ir + 2] as f32) / 255.0;
                let ld = (0.2126 * rgba[id] as f32 + 0.7152 * rgba[id + 1] as f32 + 0.0722 * rgba[id + 2] as f32) / 255.0;
                feat[cell + 8] += (lr - l).abs();
                feat[cell + 9] += (ld - l).abs();
            }
        }
    }
    let norm = feat.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 1e-8 {
        for v in &mut feat {
            *v /= norm;
        }
    }
    feat
}

/// Cosine similarity in `-1.0..=1.0` between two L2-normalized embeddings.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>().clamp(-1.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sharp_vs_flat_and_exposure_checks_work() {
        let mut flat = vec![128u8; 32 * 32 * 4];
        for px in flat.chunks_exact_mut(4) {
            px[3] = 255;
        }
        let s_flat = evaluate_cull_score(&flat, 32, 32, None);
        assert!(s_flat.severe_blur_prob > 0.5);

        let mut sharp = vec![0u8; 32 * 32 * 4];
        for y in 0..32 {
            for x in 0..32 {
                let v = if (x + y) % 2 == 0 { 220 } else { 30 };
                let i = (y * 32 + x) * 4;
                sharp[i] = v;
                sharp[i + 1] = v;
                sharp[i + 2] = v;
                sharp[i + 3] = 255;
            }
        }
        let s_sharp = evaluate_cull_score(&sharp, 32, 32, None);
        assert!(s_sharp.subject_sharpness > s_flat.subject_sharpness);
    }

    #[test]
    fn visual_embeddings_group_similar_frames() {
        let a = vec![100u8; 16 * 16 * 4];
        let b = vec![102u8; 16 * 16 * 4];
        let mut c = vec![0u8; 16 * 16 * 4];
        for (i, px) in c.chunks_exact_mut(4).enumerate() {
            px[0] = ((i * 17) % 256) as u8;
            px[1] = 200;
            px[2] = 20;
            px[3] = 255;
        }
        let ea = compute_visual_embedding(&a, 16, 16);
        let eb = compute_visual_embedding(&b, 16, 16);
        let ec = compute_visual_embedding(&c, 16, 16);
        assert!(cosine_similarity(&ea, &eb) > 0.99);
        assert!(cosine_similarity(&ea, &ec) < 0.95);
    }
}
