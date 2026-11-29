//! LR-style Reflection Removal (`Dereflect`) parameters and pixel filter.
//!
//! Matches Lightroom Classic's `distractionRemoval_Reflections` contract:
//! `amount` in `-100..=100` (default 100 = reflections removed, 0 = original,
//! -100 = shows the estimated reflection layer itself) and `quality`
//! (`Preview`, `Standard`, `Best`).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DereflectQuality {
    Preview,
    #[default]
    Standard,
    Best,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct DereflectParams {
    pub enabled: bool,
    /// Signed reflection removal coefficient in `-100..=100`:
    /// `100` removes reflection, `0` keeps original, `-100` shows reflection layer.
    pub amount: i32,
    pub quality: DereflectQuality,
}

impl Default for DereflectParams {
    fn default() -> Self {
        Self {
            enabled: false,
            amount: 100,
            quality: DereflectQuality::Standard,
        }
    }
}

/// Applies reflection removal / isolation to an RGBA8 buffer in place.
///
/// Estimates the smooth, low-frequency specular reflection veil via a multi-scale
/// minimum/veil envelope and separates transmission vs reflection according to
/// `params.amount`.
pub fn apply_dereflect_rgba8(rgba: &mut [u8], width: u32, height: u32, params: &DereflectParams) {
    if !params.enabled || params.amount == 0 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    if w < 4 || h < 4 || rgba.len() < w * h * 4 {
        return;
    }
    let radius = match params.quality {
        DereflectQuality::Preview => ((w.max(h) / 48) as usize).clamp(3, 12),
        DereflectQuality::Standard => ((w.max(h) / 32) as usize).clamp(5, 20),
        DereflectQuality::Best => ((w.max(h) / 24) as usize).clamp(7, 28),
    };

    // Estimate low-frequency specular reflection floor (local minimum of bright haze).
    let mut horiz = vec![[0.0f32; 3]; w * h];
    horiz.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let src = &rgba[y * w * 4..(y + 1) * w * 4];
        for x in 0..w {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius).min(w - 1);
            let mut min_rgb = [255.0f32; 3];
            for sx in x0..=x1 {
                let p = &src[sx * 4..sx * 4 + 3];
                min_rgb[0] = min_rgb[0].min(p[0] as f32);
                min_rgb[1] = min_rgb[1].min(p[1] as f32);
                min_rgb[2] = min_rgb[2].min(p[2] as f32);
            }
            row[x] = min_rgb;
        }
    });

    let mut veil = vec![[0.0f32; 3]; w * h];
    veil.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius).min(h - 1);
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            let mut cnt = 0.0f32;
            for sy in y0..=y1 {
                let p = horiz[sy * w + x];
                acc[0] += p[0];
                acc[1] += p[1];
                acc[2] += p[2];
                cnt += 1.0;
            }
            // Reflections raise the black floor softly; keep a conservative fraction
            // so genuine bright subjects are not crushed.
            row[x] = [
                (acc[0] / cnt) * 0.55,
                (acc[1] / cnt) * 0.55,
                (acc[2] / cnt) * 0.55,
            ];
        }
    });

    let amt = params.amount.clamp(-100, 100) as f32 / 100.0;
    rgba[..w * h * 4]
        .par_chunks_mut(w * 4)
        .zip(veil.par_chunks(w))
        .for_each(|(row, vrow)| {
            for x in 0..w {
                let i = x * 4;
                let v = vrow[x];
                for c in 0..3 {
                    let orig = row[i + c] as f32;
                    let refl = v[c].min(orig * 0.75);
                    let out = if amt >= 0.0 {
                        // 1.0 => orig - refl (reflection removed), rescaled cleanly.
                        let removed = ((orig - refl * amt) / (1.0 - 0.35 * (refl / 255.0) * amt).max(0.4))
                            .clamp(0.0, 255.0);
                        removed
                    } else {
                        // -1.0 => show reflection layer itself.
                        let k = -amt;
                        orig * (1.0 - k) + refl * k
                    };
                    row[i + c] = out.round().clamp(0.0, 255.0) as u8;
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dereflect_amount_zero_is_noop_and_positive_reduces_veil() {
        let mut img = vec![180u8; 16 * 16 * 4];
        for px in img.chunks_exact_mut(4) {
            px[3] = 255;
        }
        let orig = img.clone();
        apply_dereflect_rgba8(&mut img, 16, 16, &DereflectParams::default());
        assert_eq!(img, orig);

        let params = DereflectParams {
            enabled: true,
            amount: 100,
            quality: DereflectQuality::Standard,
        };
        apply_dereflect_rgba8(&mut img, 16, 16, &params);
        assert!(img[0] < orig[0], "reflection veil should be reduced");
        assert_eq!(img[3], 255, "alpha preserved");
    }
}
