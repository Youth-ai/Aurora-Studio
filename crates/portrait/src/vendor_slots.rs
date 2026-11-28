//! Typed landing slots for decoded vendor `effect.json` rows.
//!
//! Schema is R09 §4 verbatim (`r09-param-diff/REPORT.md`): the eleven fields a
//! render path can actually use. `StartRenderTime`, `RenderDuration`,
//! `FaceBlurFactor`, `ControlIndex` and `##` deliberately stay out: they are
//! scheduling notes or layer-local constants and remain readable through
//! `VendorEffect::raw()`.
//!
//! `VENDOR_SLOTS` is generated only from R09's machine output
//! `VENDOR-PF-SUMMARY.tsv`: a value appears only when that PF is registered and
//! the field's `*.distinct` is exactly 1 over the whole decrypted corpus.
//! Multi-valued (per-preset) fields and PFs with no corpus row are absent;
//! absence means "not determined", never "equal to zero".
//!
//! SCALE_UNKNOWN PFs 108, 30013, 90001 and 90004 are omitted on purpose
//! (`TODO(runtime)`): their degree scale needs a runtime read-back or a vendor
//! export to compare against. No scale is guessed here.

use std::sync::LazyLock;

use crate::Refusal;

/// Piecewise-linear vendor control curve: the owned form of the decoded
/// paired `RenderParamRanges` and `RenderDegreeRanges` arrays.
#[derive(Clone, Debug, PartialEq)]
pub struct VendorCurve {
    pub params: [f64; 3],
    pub degrees: [f64; 3],
    pub nodes: u8,
}

impl VendorCurve {
    pub const fn new(params: [f64; 3], degrees: [f64; 3], nodes: u8) -> Self {
        Self {
            params,
            degrees,
            nodes,
        }
    }

    /// Same piecewise-linear contract as the engine's `ControlCurve::remap`.
    pub fn remap(&self, param: f64) -> Result<f64, Refusal> {
        if !param.is_finite() {
            return Err(Refusal::ValueOutOfRange("vendor control param"));
        }
        let (left, right) = match self.nodes {
            2 => (0, 1),
            3 if param <= self.params[1] => (0, 1),
            3 => (1, 2),
            _ => return Err(Refusal::ValueOutOfRange("vendor control nodes")),
        };
        let p0 = self.params[left];
        let p1 = self.params[right];
        if p1 <= p0 {
            return Err(Refusal::ValueOutOfRange("vendor control params"));
        }
        let t = ((param - p0) / (p1 - p0)).clamp(0.0, 1.0);
        Ok(self.degrees[left] + (self.degrees[right] - self.degrees[left]) * t)
    }
}

/// Per-PF slots recovered from single-valued vendor config rows. `Vec` is used
/// instead of `&'static str` because the loader fills these from decoded JSON
/// at runtime; `paths` order is significant.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VendorSlots {
    pub filter_type: Option<i64>,
    pub shelter_type: Option<i64>,
    pub force_use_shelter: Option<bool>,
    pub roi_rect: Option<[i64; 4]>,
    pub mix_color: Option<[i64; 4]>,
    pub opacity: Option<f64>,
    pub paths: Vec<String>,
    pub control: Option<VendorCurve>,
    pub default_degree_raw: Option<f64>,
    pub degree_range: Option<[f64; 2]>,
    pub enable_degree_remap: Option<bool>,
}

impl VendorSlots {
    /// Empty-but-complete base for the registry macro; implies no value.
    pub const EMPTY: Self = Self {
        filter_type: None,
        shelter_type: None,
        force_use_shelter: None,
        roi_rect: None,
        mix_color: None,
        opacity: None,
        paths: Vec::new(),
        control: None,
        default_degree_raw: None,
        degree_range: None,
        enable_degree_remap: None,
    };
}

macro_rules! slots {
    ($pf:expr $(, $field:ident : $value:expr)* $(,)?) => {
        ($pf, VendorSlots { $( $field: $value, )* ..VendorSlots::EMPTY })
    };
}

/// Corpus slot rows. Duplicate PF rows are meaningful: PF417/418
/// appear twice in `PoseRefine/effect.json` (narrow and widen shoulder).
/// `LazyLock` because `Vec`/`String` cannot be const-initialised.
pub static VENDOR_SLOTS: LazyLock<Vec<(u32, VendorSlots)>> = LazyLock::new(|| {
    vec![
        // Verified single values from the decoded corpus (R09 §6). PF417/418 have two rows.
        slots!(101, default_degree_raw: Some(0.7), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], 2))),
        slots!(411, default_degree_raw: Some(0.0), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [0.0, 0.4, 0.0], 2))),
        slots!(412, default_degree_raw: Some(0.0), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [0.0, 0.4, 0.0], 2))),
        slots!(413, default_degree_raw: Some(0.0), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [0.0, 0.55, 0.0], 2))),
        slots!(414, default_degree_raw: Some(0.0), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [0.0, 0.55, 0.0], 2))),
        slots!(417, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 0.5, 1.0], [-0.4000000059604645, 0.0, 0.0], 3))),
        slots!(417, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 0.5, 1.0], [0.0, 0.0, 0.4000000059604645], 3))),
        slots!(418, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 0.5, 1.0], [-0.4000000059604645, 0.0, 0.0], 3))),
        slots!(418, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 0.5, 1.0], [0.0, 0.0, 0.4000000059604645], 3))),
        // Generated: VENDOR-PF-SUMMARY.tsv rows with *.distinct == 1, registered PFs only.
        slots!(8, filter_type: Some(42), shelter_type: Some(-1), roi_rect: Some([95, 40, 901, 1081]), mix_color: Some([0, 0, 0, 255]), opacity: Some(100.0), default_degree_raw: Some(100.0), degree_range: Some([0.0, 100.0])),
        slots!(9, filter_type: Some(42), shelter_type: Some(-1), roi_rect: Some([95, 40, 901, 1081]), mix_color: Some([0, 0, 0, 255]), opacity: Some(100.0), default_degree_raw: Some(100.0), degree_range: Some([0.0, 100.0])),
        slots!(100, filter_type: Some(11), shelter_type: Some(-1), degree_range: Some([0.0, 100.0]), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], 2))),
        slots!(103, filter_type: Some(11), shelter_type: Some(3), roi_rect: Some([200, 400, 300, 300]), opacity: Some(100.0), default_degree_raw: Some(70.0), degree_range: Some([0.0, 100.0])),
        slots!(105, filter_type: Some(11), shelter_type: Some(11), roi_rect: Some([200, 400, 300, 300]), default_degree_raw: Some(70.0), degree_range: Some([0.0, 100.0]), paths: vec![String::from("lt.png")]),
        slots!(106, filter_type: Some(11), shelter_type: Some(-1), roi_rect: Some([95, 40, 901, 1081]), default_degree_raw: Some(50.0), degree_range: Some([0.0, 100.0])),
        slots!(107, filter_type: Some(42), shelter_type: Some(0), roi_rect: Some([350, 800, 300, 120]), mix_color: Some([0, 0, 0, 255]), opacity: Some(100.0), paths: vec![String::from("staintexture.png")]),
        slots!(111, filter_type: Some(40), mix_color: Some([0, 0, 0, 255]), default_degree_raw: Some(50.0), degree_range: Some([0.0, 100.0])),
        slots!(115, filter_type: Some(41), roi_rect: Some([95, 40, 901, 1081]), mix_color: Some([0, 0, 0, 255]), opacity: Some(100.0), default_degree_raw: Some(70.0), degree_range: Some([0.0, 100.0])),
        slots!(116, filter_type: Some(42), shelter_type: Some(-1), roi_rect: Some([95, 40, 901, 1081]), mix_color: Some([0, 0, 0, 255]), default_degree_raw: Some(50.0), degree_range: Some([0.0, 100.0])),
        slots!(117, filter_type: Some(11), shelter_type: Some(-1), degree_range: Some([0.0, 100.0]), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], 2))),
        slots!(118, filter_type: Some(11), roi_rect: Some([200, 400, 300, 300]), default_degree_raw: Some(70.0), degree_range: Some([0.0, 100.0]), paths: vec![String::from("lb.png")]),
        slots!(202, control: Some(VendorCurve::new([0.0, 1.0, 0.0], [1.0, -1.0, 0.0], 2))),
        slots!(242, default_degree_raw: Some(0.5)),
        slots!(243, default_degree_raw: Some(0.5)),
        slots!(247, default_degree_raw: Some(0.5)),
        slots!(248, default_degree_raw: Some(0.5)),
        slots!(400, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 0.5, 1.0], [-0.5, 0.0, 0.5], 3))),
        slots!(401, default_degree_raw: Some(0.0), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [0.0, 0.6, 0.0], 2))),
        slots!(403, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 0.5, 1.0], [-0.5, 0.0, 0.5], 3))),
        slots!(404, default_degree_raw: Some(0.0), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [0.0, 0.5, 0.0], 2))),
        slots!(405, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 0.5, 1.0], [-2.0, 0.0, 2.0], 3))),
        slots!(406, default_degree_raw: Some(50.0), degree_range: Some([0.0, 100.0])),
        slots!(407, default_degree_raw: Some(0.0), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [1.0, 1.255, 0.0], 2))),
        slots!(408, default_degree_raw: Some(0.0), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], 2))),
        slots!(410, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 0.5, 1.0], [-0.5, 0.0, 1.0], 3))),
        slots!(415, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [-1.0, 1.0, 0.0], 2))),
        slots!(416, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [-1.0, 1.0, 0.0], 2))),
        slots!(8001, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [-1.0, 1.0, 0.0], 2))),
        slots!(8002, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [-1.0, 1.0, 0.0], 2))),
        slots!(8005, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [-1.0, 1.0, 0.0], 2))),
        slots!(8006, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [-1.0, 1.0, 0.0], 2))),
        slots!(8009, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [-1.0, 1.0, 0.0], 2))),
        slots!(8010, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [-1.0, 1.0, 0.0], 2))),
        slots!(8011, default_degree_raw: Some(0.5)),
        slots!(8012, default_degree_raw: Some(0.5)),
        slots!(8013, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [-1.0, 1.0, 0.0], 2))),
        slots!(8014, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [-1.0, 1.0, 0.0], 2))),
        slots!(8015, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [-1.0, 1.0, 0.0], 2))),
        slots!(8016, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [-1.0, 1.0, 0.0], 2))),
        slots!(8017, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [-1.0, 1.0, 0.0], 2))),
        slots!(8018, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [-1.0, 1.0, 0.0], 2))),
        slots!(8019, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [-1.0, 1.0, 0.0], 2))),
        slots!(8020, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [-1.0, 1.0, 0.0], 2))),
        slots!(8021, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [1.0, -1.0, 0.0], 2))),
        slots!(8022, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [1.0, -1.0, 0.0], 2))),
        slots!(8023, default_degree_raw: Some(0.5)),
        slots!(8024, default_degree_raw: Some(0.5)),
        slots!(8025, default_degree_raw: Some(0.0)),
        slots!(8026, default_degree_raw: Some(0.0)),
        slots!(8027, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 0.5, 1.0], [1.0, 0.0, -1.0], 3))),
        slots!(8028, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 0.5, 1.0], [1.0, 0.0, -1.0], 3))),
        slots!(8029, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [-1.0, 1.0, 0.0], 2))),
        slots!(8030, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [-1.0, 1.0, 0.0], 2))),
        slots!(8033, opacity: Some(90.0), default_degree_raw: Some(100.0), degree_range: Some([0.0, 100.0])),
        slots!(8050, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 0.5, 1.0], [-1.0, 0.0, 1.3], 3))),
        slots!(8051, default_degree_raw: Some(0.5), control: Some(VendorCurve::new([0.0, 0.5, 1.0], [-1.0, 0.0, 1.3], 3))),
        slots!(8068, default_degree_raw: Some(50.0)),
        slots!(8069, filter_type: Some(45), roi_rect: Some([95, 40, 901, 1081]), opacity: Some(100.0), default_degree_raw: Some(50.0), paths: vec![String::from("texture.png"), String::from("FaceMask.png")]),
        slots!(8070, default_degree_raw: Some(0.0), degree_range: Some([0.0, 100.0])),
        slots!(30007, filter_type: Some(11), shelter_type: Some(4), roi_rect: Some([500, 400, 300, 300]), opacity: Some(100.0), default_degree_raw: Some(70.0), degree_range: Some([0.0, 100.0])),
        slots!(30073, default_degree_raw: Some(0.5)),
        slots!(30079, default_degree_raw: Some(0.5)),
        slots!(30080, default_degree_raw: Some(0.5)),
        slots!(30081, default_degree_raw: Some(0.5)),
        slots!(30082, default_degree_raw: Some(0.5)),
        slots!(30083, default_degree_raw: Some(0.5)),
        slots!(30092, default_degree_raw: Some(0.5)),
        slots!(30093, default_degree_raw: Some(0.5)),
        slots!(38556, default_degree_raw: Some(0.0), control: Some(VendorCurve::new([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], 2))),
        slots!(41922, default_degree_raw: Some(0.5)),
        slots!(44124, default_degree_raw: Some(0.5)),
        slots!(48019, default_degree_raw: Some(0.5)),
        slots!(49221, default_degree_raw: Some(0.5)),
        slots!(90021, filter_type: Some(71), shelter_type: Some(0), roi_rect: Some([350, 800, 300, 120]), mix_color: Some([0, 0, 0, 255]), opacity: Some(80.0), default_degree_raw: Some(50.0), degree_range: Some([0.0, 100.0])),
        slots!(90032, mix_color: Some([0, 0, 0, 255]), default_degree_raw: Some(70.0), degree_range: Some([0.0, 100.0])),
        slots!(90033, default_degree_raw: Some(70.0), degree_range: Some([0.0, 100.0])),
    ]
});

/// Returns a slot row only when the PF identifies one row.
pub fn vendor_slots(pf: u32) -> Option<&'static VendorSlots> {
    let mut rows = vendor_slots_all(pf);
    let row = rows.next()?;
    rows.next().is_none().then_some(row)
}

/// Every slot row for `pf`; PF417/418 legitimately have two.
pub fn vendor_slots_all(pf: u32) -> impl Iterator<Item = &'static VendorSlots> {
    VENDOR_SLOTS
        .iter()
        .filter(move |(candidate, _)| *candidate == pf)
        .map(|(_, slots)| slots)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pf101_default_degree_is_corpus_value() {
        let slots = vendor_slots(101).expect("PF101 registered");
        assert_eq!(slots.default_degree_raw, Some(0.7));
        let curve = slots.control.as_ref().expect("PF101 curve");
        assert_eq!(curve.remap(slots.default_degree_raw.unwrap()), Ok(0.7));
    }

    #[test]
    fn unregistered_and_unknown_scale_pfs_get_no_invented_slots() {
        assert!(vendor_slots(999999).is_none());
        assert_eq!(vendor_slots_all(999999).count(), 0);
        for pf in [108, 30013, 90001, 90004] {
            assert!(vendor_slots(pf).is_none(), "PF{pf} scale is unresolved");
        }
    }

    #[test]
    fn shoulder_pf_417_keeps_both_rows() {
        assert!(vendor_slots(417).is_none());
        assert_eq!(vendor_slots_all(417).count(), 2);
        let narrow = vendor_slots_all(417)
            .next()
            .unwrap()
            .control
            .as_ref()
            .unwrap()
            .degrees;
        assert_eq!(narrow, [-0.4000000059604645, 0.0, 0.0]);
    }
}
