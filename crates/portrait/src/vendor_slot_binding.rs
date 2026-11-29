//! Production readers for the still-hardcoded skin rows.
//!
//! `vendor_slots.rs` already owns every single-valued `(PF, field)` row. This
//! module adds only the values that cannot live there because the PF has more
//! than one active row: PF8068's three gloss passes and PF8069's negative
//! surface-blur branch. PF8070 and the makeup `FilterType` rows read
//! `vendor_slots` directly; no second copy of those values is kept here.
//!
//! Every reader falls back to the pre-existing expression when its corpus row
//! is absent. The rows added here are the exact decoded values:
//!
//! - PF8068 `FaceHighLight Positive Part1`: `[0,.5,1] -> [0,0,1]`
//! - PF8068 `FaceHighLight Positive Part2`: `[0,.5,1] -> [0,0,1]`
//! - PF8068 `FaceHighLight Negative`: `[0,.5,1] -> [1,0,0]`
//! - PF8069 `FaceSurfaceBlur`: `[0,.5,1] -> [0.49,0,0]`
//! - PF8069 `AlgoOpt`: radius `4.929999828338623`, threshold
//!   `10.449999809265137`, Gauss offset `1.4500000476837158`

use crate::vendor_slots::{self, VendorCurve};

const PF_GLOSS: u32 = 8068;
const PF_TEXTURE: u32 = 8069;
const PF_CLARITY: u32 = 8070;

/// PF8068's three decoded rows, in file order.
const GLOSS_PASS_CURVES: [VendorCurve; 3] = [
    VendorCurve::new([0.0, 0.5, 1.0], [0.0, 0.0, 1.0], 3),
    VendorCurve::new([0.0, 0.5, 1.0], [0.0, 0.0, 1.0], 3),
    VendorCurve::new([0.0, 0.5, 1.0], [1.0, 0.0, 0.0], 3),
];

/// PF8069's negative `FaceSurfaceBlur` row.
const TEXTURE_SURFACE_BLUR_CURVE: VendorCurve =
    VendorCurve::new([0.0, 0.5, 1.0], [0.49, 0.0, 0.0], 3);

pub const TEXTURE_SURFACE_RADIUS: f32 = 4.929_999_8;
pub const TEXTURE_SURFACE_THRESHOLD: f32 = 10.449_999_8;
pub const TEXTURE_GAUSS_OFFSET: f32 = 1.450_000_05;

fn default_percent(pf: u32) -> Option<f32> {
    let raw = vendor_slots::vendor_slots(pf)?.default_degree_raw?;
    let scale = vendor_slots::vendor_slots(pf)?.degree_range;
    if let Some([_, high]) = scale {
        if high > 1.5 {
            return Some((raw / high * 100.0) as f32);
        }
    }
    Some(raw as f32)
}

fn neutral_shifted(legacy: f32, legacy_neutral: f32, vendor_neutral: Option<f32>) -> f32 {
    match vendor_neutral {
        Some(neutral) => legacy + (neutral - legacy_neutral),
        None => legacy,
    }
}

/// PF8068 legacy mapping: UI degree `0..1` -> captured percent `0..100`.
fn gloss_native_percent_legacy(ui_degree: f32) -> f32 {
    (ui_degree * 100.0).clamp(0.0, 100.0)
}

/// PF8068 uses the shared percent writer; the corpus neutral is `DefaultDegree
/// 50`. The shift is therefore zero today, but the read is real.
pub fn gloss_native_percent(ui_degree: f32) -> f32 {
    neutral_shifted(
        gloss_native_percent_legacy(ui_degree),
        50.0,
        default_percent(PF_GLOSS),
    )
    .clamp(0.0, 100.0)
}

/// Legacy PF8068 pass degrees: `positive=max(2u-1,0)`,
/// `negative=max(1-2u,0)`.
fn gloss_pass_degrees_legacy(native_percent: f32) -> [f32; 3] {
    let u = (native_percent / 100.0).clamp(0.0, 1.0);
    let positive = (2.0 * u - 1.0).max(0.0);
    let negative = (1.0 - 2.0 * u).max(0.0);
    [positive, positive, negative]
}

/// PF8068 pass degrees from the three decoded `EffectRange` rows.
pub fn gloss_pass_degrees(native_percent: f32) -> [f32; 3] {
    let mut degrees = gloss_pass_degrees_legacy(native_percent);
    let u = f64::from(native_percent) / 100.0;
    for (slot, curve) in degrees.iter_mut().zip(GLOSS_PASS_CURVES.iter()) {
        if let Ok(degree) = curve.remap(u) {
            *slot = degree as f32;
        }
    }
    degrees
}

/// PF8069 legacy UI: descriptor `0..1` -> signed `-100..100`.
fn texture_ui_legacy(ui_degree: f32) -> f32 {
    ((ui_degree - 0.5) * 200.0).clamp(-100.0, 100.0)
}

/// PF8069 uses the shared percent writer; `DefaultDegree 50` is the neutral.
pub fn texture_ui(ui_degree: f32) -> f32 {
    neutral_shifted(
        texture_ui_legacy(ui_degree),
        50.0,
        default_percent(PF_TEXTURE),
    )
    .clamp(-100.0, 100.0)
}

/// Legacy PF8069 negative-branch degree.
fn texture_surface_blur_degree_legacy(normalized: f32) -> f32 {
    let x = normalized.clamp(0.0, 1.0);
    if x <= 0.0 {
        0.49
    } else if x < 0.5 {
        0.49 * (1.0 - x / 0.5)
    } else {
        0.0
    }
}

/// PF8069 negative-branch degree from `FaceSurfaceBlur.EffectRange`.
pub fn texture_surface_blur_degree(normalized: f32) -> f32 {
    let legacy = texture_surface_blur_degree_legacy(normalized);
    match TEXTURE_SURFACE_BLUR_CURVE.remap(f64::from(normalized.clamp(0.0, 1.0))) {
        Ok(degree) => degree as f32,
        Err(_) => legacy,
    }
}

/// PF8070 legacy clarity degree: identity over the normalized `0..1` domain.
fn clarity_degree_legacy(ui_degree: f32) -> f32 {
    ui_degree.clamp(0.0, 1.0)
}

/// PF8070 uses the existing `DegreeRange [0,100]` and `DefaultDegree 0` row.
pub fn clarity_degree(ui_degree: f32) -> f32 {
    let legacy = clarity_degree_legacy(ui_degree);
    let Some(slots) = vendor_slots::vendor_slots(PF_CLARITY) else {
        return legacy;
    };
    let Some(raw) = slots.default_degree_raw else {
        return legacy;
    };
    let Some([_, high]) = slots.degree_range else {
        return legacy;
    };
    let shift = if high > 1.5 { raw / high } else { raw };
    (f64::from(legacy) + shift).clamp(0.0, 1.0) as f32
}

/// Makeup mask selector from the existing single-valued `FilterType` row.
pub fn filter_type(pf: u32) -> Option<u32> {
    u32::try_from(vendor_slots::vendor_slots(pf)?.filter_type?).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gloss_pass_rows_match_the_legacy_formula() {
        for step in 0..=100 {
            let percent = step as f32;
            for (actual, expected) in gloss_pass_degrees(percent)
                .into_iter()
                .zip(gloss_pass_degrees_legacy(percent))
            {
                assert!((actual - expected).abs() < 1e-6, "percent={percent}");
            }
        }
        assert_eq!(gloss_pass_degrees(50.0), [0.0, 0.0, 0.0]);
        assert_eq!(gloss_pass_degrees(0.0), [0.0, 0.0, 1.0]);
        assert_eq!(gloss_pass_degrees(100.0), [1.0, 1.0, 0.0]);
    }

    #[test]
    fn texture_negative_row_matches_the_legacy_curve() {
        for step in 0..=200 {
            let x = step as f32 / 200.0;
            let actual = texture_surface_blur_degree(x);
            let expected = texture_surface_blur_degree_legacy(x);
            assert!((actual - expected).abs() < 1e-6, "x={x}");
        }
        assert_eq!(texture_surface_blur_degree(0.0), 0.49);
        assert_eq!(texture_surface_blur_degree(0.5), 0.0);
    }

    #[test]
    fn texture_algo_values_are_the_unrounded_json_values() {
        assert_eq!(TEXTURE_SURFACE_RADIUS, 4.929_999_828_338_623_f64 as f32);
        assert_eq!(TEXTURE_SURFACE_THRESHOLD, 10.449_999_809_265_137_f64 as f32);
        assert_eq!(TEXTURE_GAUSS_OFFSET, 1.450_000_047_683_715_8_f64 as f32);
    }

    #[test]
    fn clarity_and_texture_keep_their_corpus_neutral() {
        assert_eq!(clarity_degree(0.0), 0.0);
        assert_eq!(clarity_degree(0.5), 0.5);
        assert_eq!(texture_ui(0.5), 0.0);
        assert_eq!(gloss_native_percent(0.5), 50.0);
    }

    #[test]
    fn filter_type_reads_the_existing_slot_row() {
        for pf in [100u32, 103, 105, 117, 118, 30007] {
            assert_eq!(filter_type(pf), Some(11), "PF{pf}");
        }
        assert_eq!(filter_type(8068), None);
    }
}
