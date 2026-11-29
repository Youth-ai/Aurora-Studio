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
//!
//! # Verified store→kernel parameter semantics
//!
//! The second half of this module is a read-only table of the rows whose
//! stored `pc:<pf>` unit, range, neutral and *consumption site* have been
//! checked against source (H05). It exists so a caller can ask "what does this
//! number mean to the kernel?" instead of re-deriving it, and so a row with no
//! verified rule answers `None` rather than borrowing a representative value
//! from a neighbour. Each row records where its numbers were read from; the
//! table never carries a value whose provenance is unknown.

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

// ---------------------------------------------------------------------------
// H05: verified store → kernel parameter semantics
// ---------------------------------------------------------------------------

/// Unit the app stores for a control in `AdjustmentSet::extra`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreUnit {
    /// A normalized amount in `0..=1`. The neutral point is per row: some
    /// controls are neutral at `0.0`, others at `0.5`.
    Normalized01,
    /// Stored directly as `-100..=100`.
    SignedPercent,
}

/// What the dispatcher does to the stored value before the kernel reads it.
///
/// This is the step where a "representative" value would silently change the
/// result, so each row names its exact conversion instead of leaving it
/// implicit in a call site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueTransform {
    /// The stored value reaches the kernel unchanged.
    Identity,
    /// `0..=1` is multiplied by `100` to the vendor's `0..=100` slider.
    UnitToPercent,
    /// `0..=1` is centred on `0.5` and stretched to `-100..=100`
    /// (`(value - 0.5) * 200`).
    CenteredSignedPercent,
    /// The value is only an on/off gate: a non-zero degree runs the kernel at
    /// unit strength and the stored magnitude never scales the result.
    GateOnly,
}

/// One verified parameter row.
///
/// Every field was read from the named consumer; nothing here is a value
/// borrowed from a neighbouring PF to fill a gap. A PF without a row answers
/// [`param_semantics`] with `None`, which is the intended "unknown" answer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParamSemantics {
    pub pf: u32,
    pub label: &'static str,
    pub unit: StoreUnit,
    /// Inclusive stored bounds the dispatcher/registry accepts.
    pub min: f32,
    pub max: f32,
    /// Stored value that means "no effect".
    pub neutral: f32,
    pub transform: ValueTransform,
    /// `crate::` path of the kernel entry point that consumes the value.
    pub consumer: &'static str,
    /// What was read to establish the row, and what is still open. Never empty.
    pub evidence: &'static str,
}

impl ParamSemantics {
    pub fn contains(&self, value: f32) -> bool {
        value.is_finite() && value >= self.min && value <= self.max
    }

    pub fn is_neutral(&self, value: f32) -> bool {
        (value - self.neutral).abs() <= 1.0e-6
    }
}

/// The rows whose unit, range, neutral and consumption site are verified in
/// source. PF205 / PF5 / PF90080 / PF90118 / PF90131 are the phase-5 rows; the
/// three shipped skin rows are included because this module already owns their
/// neutral and conversion.
pub static PARAM_SEMANTICS: &[ParamSemantics] = &[
    ParamSemantics {
        pf: 205,
        label: "Chin length",
        unit: StoreUnit::Normalized01,
        min: 0.0,
        max: 1.0,
        neutral: 0.5,
        transform: ValueTransform::UnitToPercent,
        consumer: "kernels::face_geometry::chin_length_parts",
        evidence: "RenderParamRanges [0,0.5,1]; neutral 0.5 is the vendor slider's 50. \
                   portrait_stage::chin_length_ui multiplies by 100 and chin_length_degrees \
                   maps 0..100 onto part 21 shrink [-1,0,0] / part 22 stretch [0,0,1]. \
                   OPEN: the embedded face-reshape table has no parts 21/22, so the stage \
                   refuses until an authorized parts.f32le is supplied.",
    },
    ParamSemantics {
        pf: 5,
        label: "Reduce dark circles",
        unit: StoreUnit::Normalized01,
        min: 0.0,
        max: 1.0,
        neutral: 0.0,
        transform: ValueTransform::GateOnly,
        consumer: "kernels::eye_bag::compose_image_pf5",
        evidence: "repair_stage::apply returns Ok(None) at degree 0.0 and otherwise calls \
                   compose_image_pf5 at unit strength. The recovered vendor bias 80 lives in \
                   eye_bag::pf5_add_bias as a kernel constant; it is NOT a stored value and \
                   must not be written into pc:5. The residual magnitude arrives in the \
                   same-job plane.",
    },
    ParamSemantics {
        pf: 90080,
        label: "Oil shine (face)",
        unit: StoreUnit::Normalized01,
        min: 0.0,
        max: 1.0,
        neutral: 0.0,
        transform: ValueTransform::Identity,
        consumer: "kernels::skin_color::oil_shine_mask_blend",
        evidence: "MaskBlendToEffect.frag: q = mask/255 * degree, out = src + q*(effect-src). \
                   degree is the kernel's 0..1 blend weight; cuda_oil_shine_blend applies the \
                   same law and gates only degree <= 0.001 as identity.",
    },
    ParamSemantics {
        pf: 90118,
        label: "Lip line",
        unit: StoreUnit::Normalized01,
        min: 0.0,
        max: 1.0,
        neutral: 0.0,
        transform: ValueTransform::GateOnly,
        consumer: "kernels::skin_color::shared_min_mask_composite",
        evidence: "repair_stage::lip_line never receives degree; the shared 0x82AA2E0 \
                   compositor runs at unit strength with w = min(mask_a, mask_b). degree only \
                   gates the 0.0 early return, so a partial degree is not a partial blend.",
    },
    ParamSemantics {
        pf: 90131,
        label: "White hair",
        unit: StoreUnit::Normalized01,
        min: 0.0,
        max: 1.0,
        neutral: 0.0,
        transform: ValueTransform::UnitToPercent,
        consumer: "kernels::hair_body::white_hair",
        evidence: "repair_stage::apply passes degree * 100; white_hair divides by 100 and \
                   returns identity at <= 0.001. Raw mask polarity is 0 = full repair, \
                   255 = identity (complement = 1 - raw/255).",
    },
    ParamSemantics {
        pf: 8068,
        label: "Skin gloss",
        unit: StoreUnit::Normalized01,
        min: 0.0,
        max: 1.0,
        neutral: 0.5,
        transform: ValueTransform::UnitToPercent,
        consumer: "kernels::skin_models::gloss_apply",
        evidence: "gloss_native_percent shifts the legacy degree*100 by the corpus neutral \
                   (DefaultDegree 50) and clamps 0..100; gloss_pass_degrees then splits it \
                   into the three decoded EffectRange rows.",
    },
    ParamSemantics {
        pf: 8069,
        label: "Skin texture",
        unit: StoreUnit::Normalized01,
        min: 0.0,
        max: 0.5,
        neutral: 0.5,
        transform: ValueTransform::CenteredSignedPercent,
        consumer: "kernels::skin_models::texture_surface_blur",
        evidence: "texture_ui maps the stored value to (v-0.5)*200 in -100..0. The upper half \
                   (>0.5) is the FilterType45 material branch and refuses with \
                   MissingInput(PF8069_POSITIVE_MATERIAL_LAYER); the registry range therefore \
                   stops at 0.5.",
    },
    ParamSemantics {
        pf: 8070,
        label: "Skin clarity",
        unit: StoreUnit::Normalized01,
        min: 0.0,
        max: 1.0,
        neutral: 0.0,
        transform: ValueTransform::Identity,
        consumer: "kernels::skin_models::clarity_apply",
        evidence: "DegreeRange [0,100] with DefaultDegree 0; clarity_degree adds the zero \
                   shift and clamps 0..1, so the stored value is the kernel degree.",
    },
];

/// Verified semantics for `pf`, or `None` when no row has been established.
///
/// `None` is a real answer: it means the unit/neutral/consumer is not yet
/// verified, so a caller must not substitute a value from another row.
pub fn param_semantics(pf: u32) -> Option<&'static ParamSemantics> {
    PARAM_SEMANTICS.iter().find(|row| row.pf == pf)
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

    #[test]
    fn param_semantics_rows_are_unique_and_well_formed() {
        let mut seen = std::collections::BTreeSet::new();
        for row in PARAM_SEMANTICS {
            assert!(seen.insert(row.pf), "PF{} has two semantics rows", row.pf);
            assert!(!row.label.is_empty(), "PF{} has no label", row.pf);
            assert!(!row.consumer.is_empty(), "PF{} has no consumer", row.pf);
            assert!(!row.evidence.is_empty(), "PF{} has no evidence", row.pf);
            assert!(
                row.min.is_finite() && row.max.is_finite() && row.min <= row.max,
                "PF{} bounds are not finite/ordered",
                row.pf
            );
            assert!(
                row.contains(row.neutral),
                "PF{} neutral {} is outside [{}..={}]",
                row.pf,
                row.neutral,
                row.min,
                row.max
            );
        }
        // The five phase-5 rows must all be present; a missing row is the
        // failure this table exists to prevent.
        for pf in [205u32, 5, 90080, 90118, 90131] {
            assert!(param_semantics(pf).is_some(), "PF{pf} has no verified row");
        }
    }

    #[test]
    fn an_unverified_pf_answers_none_instead_of_borrowing_a_neighbour() {
        // PF21015 is a real, shipped control but has no verified row here, and
        // PF9999 is not registered at all. Neither may resolve to a value.
        assert_eq!(param_semantics(21015), None);
        assert_eq!(param_semantics(9999), None);
    }

    #[test]
    fn verified_transforms_match_the_consumed_value() {
        // PF205 stores 0..1 and the Type1015 kernel reads the 0..100 slider.
        let chin = param_semantics(205).unwrap();
        assert_eq!(chin.transform, ValueTransform::UnitToPercent);
        assert_eq!(chin.neutral, 0.5);
        assert_eq!(
            crate::kernels::face_geometry::chin_length_degrees(chin.neutral * 100.0),
            Ok([0.0, 0.0])
        );
        assert_eq!(crate::kernels::face_geometry::chin_length_degrees(0.0), Ok([-1.0, 0.0]));
        assert_eq!(crate::kernels::face_geometry::chin_length_degrees(100.0), Ok([0.0, 1.0]));

        // PF8068 shares the same percent writer; its corpus neutral is 50.
        let gloss = param_semantics(8068).unwrap();
        assert_eq!(gloss.transform, ValueTransform::UnitToPercent);
        assert_eq!(gloss.neutral, 0.5);
        assert_eq!(gloss_native_percent(gloss.neutral), 50.0);

        // PF8069 is centred: neutral 0.5 is a zero UI degree.
        let texture = param_semantics(8069).unwrap();
        assert_eq!(texture.transform, ValueTransform::CenteredSignedPercent);
        assert_eq!(texture.neutral, 0.5);
        assert_eq!(texture_ui(texture.neutral), 0.0);
    }

    #[test]
    fn stored_degree_reaches_the_kernel_with_the_documented_meaning() {
        use crate::kernels::hair_body;

        // PF90131: the stored degree is passed as a percent and scales the
        // mask, but at <= 0.001 it is the identity.
        let source = crate::Image::solid(2, 1, [10, 20, 30, 255]);
        let repair = crate::Image::solid(2, 1, [200, 210, 220, 255]);
        let raw = vec![0u8; 2];
        let semantics = param_semantics(90131).unwrap();
        assert_eq!(semantics.transform, ValueTransform::UnitToPercent);
        let inactive =
            hair_body::white_hair(&source, semantics.neutral * 100.0, &raw, &repair).unwrap();
        assert_eq!(
            inactive.pixels, source.pixels,
            "neutral PF90131 must not move a pixel"
        );
        let active = hair_body::white_hair(&source, 100.0, &raw, &repair).unwrap();
        assert_ne!(active.pixels, source.pixels, "full PF90131 must repair");

        // PF90080 keeps the stored value as the blend weight: 0 is identity and
        // 1 is the full effect plane, so it is NOT gate-only.
        let semantics = param_semantics(90080).unwrap();
        assert_eq!(semantics.transform, ValueTransform::Identity);
        let effect = vec![255u8; 6];
        let mask = vec![255u8; 2];
        let zero = crate::kernels::skin_color::oil_shine_mask_blend(&source, &effect, &mask, 0.0)
            .unwrap();
        let full = crate::kernels::skin_color::oil_shine_mask_blend(&source, &effect, &mask, 1.0)
            .unwrap();
        assert_eq!(zero.pixels, source.pixels);
        assert_ne!(full.pixels, source.pixels);

        // PF90118 shares the unit-strength compositor: degree never reaches it,
        // so a "partial" degree is not a partial blend.
        assert_eq!(
            param_semantics(90118).unwrap().transform,
            ValueTransform::GateOnly
        );
    }
}
