//! Read-only loader for decoded PixCake vendor `effect.json` presets.
//!
//! The shipped vendor preset tree is container-obfuscated and is not stored in
//! this repository. A decrypted copy is addressed through
//! [`VENDOR_EFFECT_ROOT_ENV`]. This module only parses and indexes that decoded
//! tree; it changes no render behaviour on its own and never writes to a vendor
//! install directory.
//!
//! R20 extends the loader to the two nested containers measured by R09 §3:
//! `Effects[].FacialRefinePart[].ControlContent` (111 rows / 68 PF, 67 visible
//! nowhere else) and `Effects[].PartList` (6 rows / 2 PF, alternate key names
//! `ParamRanges` / `EffectiveRanges` / `ControlNodes` / `PartType`). Every row
//! keeps its [`ControlSource`] so a caller cannot mistake a nested sub-control
//! for an entry-level `ControlContent` row.
//!
//! Parsing does not apply per-preset formulas and does not invent values for
//! registered PFs that have no corpus row.

use std::collections::BTreeSet;
use std::fmt;
use std::path::{Path, PathBuf};

use aurora_portrait::VendorSlots;
use serde_json::Value;

/// Environment variable naming the decoded vendor `effect/config` root.
pub const VENDOR_EFFECT_ROOT_ENV: &str = "AURORA_VENDOR_EFFECT_ROOT";

/// Failure while reading or interpreting a decoded vendor preset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VendorConfigError {
    Io(String),
    Json(String),
    Shape(String),
}

impl fmt::Display for VendorConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(message) => write!(formatter, "vendor config io error: {message}"),
            Self::Json(message) => write!(formatter, "vendor config json error: {message}"),
            Self::Shape(message) => write!(formatter, "vendor config shape error: {message}"),
        }
    }
}

impl std::error::Error for VendorConfigError {}

/// Where a control row came from. Needed because the same PF can occur at the
/// entry level and inside a refine part with different semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlSource {
    /// `Effects[].ControlContent[]`.
    TopLevel,
    /// `Effects[].FacialRefinePart[].ControlContent[]`.
    FacialRefinePart,
    /// `Effects[].PartList[]` using the alternate key names.
    PartList,
}

/// One node of a `PartList[].ControlNodes[]` array. Vendor spelling
/// `RadioScale` is kept in the accessor name-equivalent field `radius_scale`.
#[derive(Debug, Clone, PartialEq)]
pub struct ControlNode {
    pub comment: Option<String>,
    pub strength: Option<f64>,
    pub radius_scale: Option<f64>,
    pub eccentricity: Option<f64>,
    pub index: Option<i64>,
    pub node_type: Option<i64>,
    pub offset_percent: Option<f64>,
}

/// One control row: the UI control mapped to a sub-PF and its ranges.
#[derive(Debug, Clone, PartialEq)]
pub struct ControlRange {
    /// Sub-control `ParamFlag` (for example `101` or `120`..`125`).
    pub param_flag: i64,
    /// `RenderParamRanges`, or `ParamRanges` inside `PartList`.
    pub render_param_ranges: Vec<f64>,
    /// `RenderDegreeRanges`, or `EffectiveRanges` inside `PartList`.
    pub render_degree_ranges: Vec<f64>,
    /// `DefaultDegree` for this control.
    pub default_degree: Option<f64>,
    /// Container this row was read from.
    pub source: ControlSource,
    /// Vendor `##` / `##Name` comment, when present.
    pub comment: Option<String>,
    /// `ControlIndex`, verbatim.
    pub control_index: Vec<i64>,
    /// `PartType`, only present in `PartList` rows.
    pub part_type: Option<i64>,
    /// `ControlNodes`, only present in `PartList` rows.
    pub control_nodes: Vec<ControlNode>,
}

/// One `FacialRefinePart[]` container with its own control rows.
#[derive(Debug, Clone, PartialEq)]
pub struct FacialRefinePart {
    pub comment: Option<String>,
    /// Vendor `Type` discriminator.
    pub part_kind: Option<i64>,
    pub controls: Vec<ControlRange>,
}

/// One effect entry from a decoded vendor preset file.
#[derive(Debug, Clone, PartialEq)]
pub struct VendorEffect {
    pub config_rel_path: String,
    pub effect_name: String,
    pub param_flag: Option<i64>,
    pub filter_type: Option<i64>,
    pub paths: Vec<String>,
    pub roi_rect: Option<[i64; 4]>,
    pub shelter_type: Option<i64>,
    pub mix_color: Option<[i64; 4]>,
    pub opacity: Option<f64>,
    pub default_degree: Option<f64>,
    pub degree_range: Option<[f64; 2]>,
    pub param_range: Vec<f64>,
    pub effect_range: Vec<f64>,
    /// `ForceUseShelter`, newly modelled in R20.
    pub force_use_shelter: Option<bool>,
    /// `EnableDegreeRemap`, newly modelled in R20.
    pub enable_degree_remap: Option<bool>,
    /// Entry-level `ControlContent[]`, in file order.
    pub controls: Vec<ControlRange>,
    /// Nested `FacialRefinePart[]`, in file order.
    pub facial_refine_parts: Vec<FacialRefinePart>,
    /// Nested `PartList[]`, in file order, with alternate key names normalised.
    pub part_list: Vec<ControlRange>,
    raw: Value,
}

impl VendorEffect {
    pub fn raw(&self) -> &Value {
        &self.raw
    }

    /// Entry-level, refine-part and part-list controls in file order.
    pub fn all_controls(&self) -> impl Iterator<Item = &ControlRange> {
        self.controls
            .iter()
            .chain(
                self.facial_refine_parts
                    .iter()
                    .flat_map(|part| part.controls.iter()),
            )
            .chain(self.part_list.iter())
    }

    pub fn has_pf(&self, pf: i64) -> bool {
        self.param_flag == Some(pf) || self.all_controls().any(|control| control.param_flag == pf)
    }

    /// Entry-level slots. Nested controls own their own ranges and defaults.
    pub fn vendor_slots(&self) -> VendorSlots {
        VendorSlots {
            filter_type: self.filter_type,
            shelter_type: self.shelter_type,
            force_use_shelter: self.force_use_shelter,
            roi_rect: self.roi_rect,
            mix_color: self.mix_color,
            opacity: self.opacity,
            paths: self.paths.clone(),
            default_degree_raw: self.default_degree,
            degree_range: self.degree_range,
            enable_degree_remap: self.enable_degree_remap,
            ..VendorSlots::EMPTY
        }
    }
}

impl ControlRange {
    /// Slots belonging to this exact control row, including when several rows
    /// in the same preset share its PF.
    pub fn vendor_slots(&self) -> VendorSlots {
        let control = match (
            self.render_param_ranges.as_slice(),
            self.render_degree_ranges.as_slice(),
        ) {
            ([p0, p1], [d0, d1]) if p0 < p1 => Some(aurora_portrait::VendorCurve::new(
                [*p0, *p1, 0.0],
                [*d0, *d1, 0.0],
                2,
            )),
            ([p0, p1, p2], [d0, d1, d2]) if p0 < p1 && p1 < p2 => Some(
                aurora_portrait::VendorCurve::new([*p0, *p1, *p2], [*d0, *d1, *d2], 3),
            ),
            _ => None,
        };
        VendorSlots {
            control,
            default_degree_raw: self.default_degree,
            ..VendorSlots::EMPTY
        }
    }
}

/// All parsed entries, indexed on demand by PF.
#[derive(Debug, Clone, Default)]
pub struct VendorConfigIndex {
    effects: Vec<VendorEffect>,
}

impl VendorConfigIndex {
    pub fn from_effects(effects: Vec<VendorEffect>) -> Self {
        Self { effects }
    }

    pub fn effects(&self) -> &[VendorEffect] {
        &self.effects
    }

    /// Entries driven by `pf`, at the top level or through any nested control.
    pub fn for_pf(&self, pf: i64) -> impl Iterator<Item = &VendorEffect> + '_ {
        self.effects.iter().filter(move |effect| effect.has_pf(pf))
    }

    pub fn pf_set(&self) -> BTreeSet<i64> {
        let mut pfs = BTreeSet::new();
        for effect in &self.effects {
            if let Some(pf) = effect.param_flag {
                pfs.insert(pf);
            }
            for control in effect.all_controls() {
                pfs.insert(control.param_flag);
            }
        }
        pfs
    }

    pub fn load(root: &Path) -> Result<Self, VendorConfigError> {
        if !root.is_dir() {
            return Err(VendorConfigError::Io(format!(
                "{}: not a directory",
                root.display()
            )));
        }
        let mut effects = Vec::new();
        walk(root, root, &mut effects)?;
        Ok(Self { effects })
    }
}

pub fn root_from_env() -> Option<PathBuf> {
    std::env::var_os(VENDOR_EFFECT_ROOT_ENV)
        .map(PathBuf::from)
        .filter(|path| !path.as_os_str().is_empty())
}

/// Parses one preset document. Entries without an `EffectName` are skipped.
pub fn parse_config(
    config_rel_path: &str,
    text: &str,
) -> Result<Vec<VendorEffect>, VendorConfigError> {
    let document: Value = serde_json::from_str(text)
        .map_err(|error| VendorConfigError::Json(format!("{config_rel_path}: {error}")))?;
    let entries = document
        .get("Effects")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            VendorConfigError::Shape(format!("{config_rel_path}: missing Effects array"))
        })?;
    Ok(entries
        .iter()
        .filter_map(|entry| parse_entry(config_rel_path, entry))
        .collect())
}

fn parse_entry(config_rel_path: &str, entry: &Value) -> Option<VendorEffect> {
    let object = entry.as_object()?;
    let effect_name = object.get("EffectName")?.as_str()?.to_owned();
    let controls = object
        .get("ControlContent")
        .and_then(Value::as_array)
        .map(|rows| {
            rows.iter()
                .filter_map(|row| parse_control_row(row, ControlSource::TopLevel))
                .collect()
        })
        .unwrap_or_default();
    let facial_refine_parts = object
        .get("FacialRefinePart")
        .and_then(Value::as_array)
        .map(|parts| {
            parts
                .iter()
                .filter_map(|part| {
                    let part = part.as_object()?;
                    let controls = part
                        .get("ControlContent")
                        .and_then(Value::as_array)
                        .map(|rows| {
                            rows.iter()
                                .filter_map(|row| {
                                    parse_control_row(row, ControlSource::FacialRefinePart)
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    Some(FacialRefinePart {
                        comment: comment(part),
                        part_kind: as_i64(part.get("Type")),
                        controls,
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    let part_list = object
        .get("PartList")
        .and_then(Value::as_array)
        .map(|rows| {
            rows.iter()
                .filter_map(|row| parse_control_row(row, ControlSource::PartList))
                .collect()
        })
        .unwrap_or_default();
    Some(VendorEffect {
        config_rel_path: config_rel_path.to_owned(),
        effect_name,
        param_flag: as_i64(object.get("ParamFlag")),
        filter_type: as_i64(object.get("FilterType")),
        paths: str_vec(object.get("Paths")),
        roi_rect: i64_quad(object.get("ROIRect")),
        shelter_type: as_i64(object.get("ShelterType")),
        mix_color: i64_quad(object.get("MixColor")),
        opacity: as_f64(object.get("Opacity")),
        default_degree: as_f64(object.get("DefaultDegree")),
        degree_range: f64_pair(object.get("DegreeRange")),
        param_range: f64_vec(object.get("ParamRange")),
        effect_range: f64_vec(object.get("EffectRange")),
        force_use_shelter: as_bool(object.get("ForceUseShelter")),
        enable_degree_remap: as_bool(object.get("EnableDegreeRemap")),
        controls,
        facial_refine_parts,
        part_list,
        raw: entry.clone(),
    })
}

fn parse_control_row(value: &Value, source: ControlSource) -> Option<ControlRange> {
    let row = value.as_object()?;
    let param_flag = row.get("ParamFlag")?.as_i64()?;
    let (params, degrees) = match source {
        ControlSource::PartList => ("ParamRanges", "EffectiveRanges"),
        _ => ("RenderParamRanges", "RenderDegreeRanges"),
    };
    let control_nodes = row
        .get("ControlNodes")
        .and_then(Value::as_array)
        .map(|nodes| nodes.iter().filter_map(parse_control_node).collect())
        .unwrap_or_default();
    Some(ControlRange {
        param_flag,
        render_param_ranges: control_range(row.get(params)),
        render_degree_ranges: control_range(row.get(degrees)),
        default_degree: as_f64(row.get("DefaultDegree")),
        source,
        comment: comment(row),
        control_index: int_vec(row.get("ControlIndex")),
        part_type: as_i64(row.get("PartType")),
        control_nodes,
    })
}

fn parse_control_node(value: &Value) -> Option<ControlNode> {
    let node = value.as_object()?;
    Some(ControlNode {
        comment: comment(node),
        strength: as_f64(node.get("Strength")),
        radius_scale: as_f64(node.get("RadioScale")),
        eccentricity: as_f64(node.get("Eccentricity")),
        index: as_i64(node.get("Index")),
        node_type: as_i64(node.get("Type")),
        offset_percent: as_f64(node.get("OffsetPercent")),
    })
}

fn comment(object: &serde_json::Map<String, Value>) -> Option<String> {
    as_str(object.get("##"))
        .or_else(|| as_str(object.get("##Name")))
        .map(str::to_owned)
}

fn as_str(value: Option<&Value>) -> Option<&str> {
    value.and_then(Value::as_str)
}

fn walk(root: &Path, dir: &Path, out: &mut Vec<VendorEffect>) -> Result<(), VendorConfigError> {
    let read_dir = std::fs::read_dir(dir)
        .map_err(|error| VendorConfigError::Io(format!("{}: {error}", dir.display())))?;
    let mut paths: Vec<PathBuf> = read_dir
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            walk(root, &path, out)?;
            continue;
        }
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        if !(name.eq_ignore_ascii_case("effect.json") || name.eq_ignore_ascii_case("config.json")) {
            continue;
        }
        let text = std::fs::read_to_string(&path)
            .map_err(|error| VendorConfigError::Io(format!("{}: {error}", path.display())))?;
        let relative = path
            .strip_prefix(root)
            .map(Path::to_path_buf)
            .unwrap_or_else(|_| path.clone());
        let relative = relative.to_string_lossy().replace('\\', "/");
        // Not every `config.json` in the tree is an `Effects` document (for
        // example `config/SkinTexture/config.json` has a list root). Those are
        // auxiliary configs: skip them, but keep a malformed effect document
        // fatal so a real corpus problem cannot pass silently.
        match parse_config(&relative, &text) {
            Ok(entries) => out.extend(entries),
            Err(VendorConfigError::Shape(_))
                if name.eq_ignore_ascii_case("config.json")
                    && serde_json::from_str::<Value>(&text).is_ok_and(|root| root.is_array()) => {}
            Err(other) => return Err(other),
        }
    }
    Ok(())
}

fn as_i64(value: Option<&Value>) -> Option<i64> {
    value.and_then(Value::as_i64)
}

fn as_f64(value: Option<&Value>) -> Option<f64> {
    value.and_then(Value::as_f64)
}

fn as_bool(value: Option<&Value>) -> Option<bool> {
    value.and_then(Value::as_bool)
}

fn f64_vec(value: Option<&Value>) -> Vec<f64> {
    value
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(Value::as_f64).collect())
        .unwrap_or_default()
}

fn control_range(value: Option<&Value>) -> Vec<f64> {
    value
        .and_then(Value::as_array)
        .and_then(|items| items.iter().map(Value::as_f64).collect::<Option<Vec<_>>>())
        .unwrap_or_default()
}

fn int_vec(value: Option<&Value>) -> Vec<i64> {
    match value {
        Some(Value::Array(items)) => items.iter().filter_map(Value::as_i64).collect(),
        Some(Value::Number(number)) => number.as_i64().into_iter().collect(),
        _ => Vec::new(),
    }
}

fn str_vec(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

fn f64_pair(value: Option<&Value>) -> Option<[f64; 2]> {
    let items = value?.as_array()?;
    if items.len() < 2 {
        return None;
    }
    Some([items[0].as_f64()?, items[1].as_f64()?])
}

fn i64_quad(value: Option<&Value>) -> Option<[i64; 4]> {
    let items = value?.as_array()?;
    if items.len() != 4 {
        return None;
    }
    Some([
        items[0].as_i64()?,
        items[1].as_i64()?,
        items[2].as_i64()?,
        items[3].as_i64()?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"{
      "Effects": [
        {"EffectName":"LipStickLutMakeup","ParamFlag":90021,"FilterType":71,
         "Paths":["0000.png","LipsLUT.png"],"ROIRect":[350,800,300,120],
         "ShelterType":0,"Opacity":80,"DefaultDegree":50,"DegreeRange":[0,100],
         "ParamRange":[0.0,0.5,1.0],"EffectRange":[0.0,0.0,1.0]},
        {"EffectName":"ArmRefine","maxHeadSize":0.36,
         "ControlContent":[{"ParamFlag":400,"RenderParamRanges":[0,0.5,1],
         "RenderDegreeRanges":[-0.5,0.0,0.5],"DefaultDegree":0.5}]}
      ]
    }"#;

    #[test]
    fn parses_top_level_and_control_pf() {
        let effects = parse_config("MakeupEnhance/effect.json", SAMPLE).expect("valid sample");
        assert_eq!(effects.len(), 2);
        let index = VendorConfigIndex::from_effects(effects);
        let lip: Vec<&VendorEffect> = index.for_pf(90021).collect();
        assert_eq!(lip.len(), 1);
        assert_eq!(lip[0].effect_name, "LipStickLutMakeup");
        assert_eq!(lip[0].filter_type, Some(71));
        assert_eq!(
            lip[0].paths,
            vec!["0000.png".to_owned(), "LipsLUT.png".to_owned()]
        );
        assert_eq!(lip[0].roi_rect, Some([350, 800, 300, 120]));
        assert_eq!(lip[0].effect_range, vec![0.0, 0.0, 1.0]);
        let arm: Vec<&VendorEffect> = index.for_pf(400).collect();
        assert_eq!(arm.len(), 1);
        assert_eq!(arm[0].controls.len(), 1);
        assert_eq!(
            arm[0].controls[0].render_degree_ranges,
            vec![-0.5, 0.0, 0.5]
        );
        assert_eq!(arm[0].controls[0].source, ControlSource::TopLevel);
        assert!(index.pf_set().contains(&90021));
        assert!(index.pf_set().contains(&400));
    }

    #[test]
    fn rejects_documents_without_effects() {
        assert!(matches!(
            parse_config("x/effect.json", "{}"),
            Err(VendorConfigError::Shape(_))
        ));
        assert!(matches!(
            parse_config("x/effect.json", "not json"),
            Err(VendorConfigError::Json(_))
        ));
    }

    #[test]
    fn entries_without_effect_name_are_skipped() {
        let effects =
            parse_config("x/effect.json", r#"{"Effects":[{"ParamFlag":1}]}"#).expect("valid json");
        assert!(effects.is_empty());
    }

    #[test]
    fn load_rejects_missing_root() {
        let missing = std::env::temp_dir().join("aurora-vendor-config-missing-root");
        assert!(matches!(
            VendorConfigIndex::load(&missing),
            Err(VendorConfigError::Io(_))
        ));
    }

    // ---- R20 additions -------------------------------------------------

    const NESTED: &str = r###"{
      "Effects": [{
        "EffectName": "FacialRefine",
        "FacialRefinePart": [
          {"##Name": "HairLine", "Type": 3, "ControlContent": [
            {"ParamFlag": 8050, "RenderParamRanges": [0,1.0],
             "RenderDegreeRanges": [1.0,-1.0], "ControlIndex": [0],
             "DefaultDegree": 0.0}
          ]}
        ]
      }]
    }"###;

    /// ① PF8050 is one of the 67 PFs that exist only inside
    /// `FacialRefinePart[].ControlContent` (R09 §3).
    #[test]
    fn reads_facial_refine_part_controls() {
        let effects =
            parse_config("config/FaceSurgery/V1/effect.json", NESTED).expect("nested JSON");
        let index = VendorConfigIndex::from_effects(effects);
        let found: Vec<&VendorEffect> = index.for_pf(8050).collect();
        assert_eq!(found.len(), 1);
        assert!(index.pf_set().contains(&8050));
        let part = &found[0].facial_refine_parts[0];
        assert_eq!(part.part_kind, Some(3));
        assert_eq!(part.comment.as_deref(), Some("HairLine"));
        let row = &part.controls[0];
        assert_eq!(row.source, ControlSource::FacialRefinePart);
        assert_eq!(row.render_degree_ranges, vec![1.0, -1.0]);
        assert_eq!(row.control_index, vec![0]);
        // The nested row is not an entry-level ControlContent row.
        assert!(found[0].controls.is_empty());
    }

    const PART_LIST: &str = r###"{
      "Effects": [{
        "EffectName": "NeckLocalWarp",
        "PartList": [{
          "##": "NeckLeft", "PartType": 12, "ParamFlag": 8031,
          "ParamRanges": [0.0, 1.0], "EffectiveRanges": [0.0, 0.9],
          "DefaultDegree": 0.87,
          "ControlNodes": [{"Strength": 2.0, "RadioScale": 1.0,
            "Eccentricity": 0.5, "Index": -1, "Type": 2,
            "OffsetPercent": 0.16}]
        }]
      }]
    }"###;

    /// ② PartList uses a different key set; values must not be dropped.
    #[test]
    fn reads_partlist_alternate_keys() {
        let effects =
            parse_config("config/FaceSurgery/V1/effect.json", PART_LIST).expect("part list");
        let index = VendorConfigIndex::from_effects(effects);
        let found: Vec<&VendorEffect> = index.for_pf(8031).collect();
        assert_eq!(found.len(), 1);
        let row = &found[0].part_list[0];
        assert_eq!(row.source, ControlSource::PartList);
        assert_eq!(row.render_param_ranges, vec![0.0, 1.0]);
        assert_eq!(row.render_degree_ranges, vec![0.0, 0.9]);
        assert_eq!(row.part_type, Some(12));
        assert_eq!(row.comment.as_deref(), Some("NeckLeft"));
        assert_eq!(row.control_nodes.len(), 1);
        assert_eq!(row.control_nodes[0].strength, Some(2.0));
        assert_eq!(row.control_nodes[0].radius_scale, Some(1.0));
        assert_eq!(row.control_nodes[0].node_type, Some(2));
    }

    /// ③ R09 §4 slots must be reachable from one decoded row.
    #[test]
    fn vendor_slots_land_on_effect_meta_schema() {
        let text = r#"{"Effects":[{"EffectName":"Slots","ParamFlag":101,
          "FilterType":11,"ShelterType":0,"ForceUseShelter":true,
          "EnableDegreeRemap":false,"ROIRect":[1,2,3,4],"MixColor":[0,0,0,255],
          "Opacity":80,"Paths":["a.png"],"DefaultDegree":0.7,
          "DegreeRange":[0,1],
          "ControlContent":[{"ParamFlag":101,"RenderParamRanges":[0,1],
            "RenderDegreeRanges":[0,1],"DefaultDegree":0.7}]}]}"#;
        let effects = parse_config("x/effect.json", text).expect("slots JSON");
        let slots = effects[0].vendor_slots();
        assert_eq!(slots.filter_type, Some(11));
        assert_eq!(slots.force_use_shelter, Some(true));
        assert_eq!(slots.enable_degree_remap, Some(false));
        assert_eq!(slots.roi_rect, Some([1, 2, 3, 4]));
        assert_eq!(slots.mix_color, Some([0, 0, 0, 255]));
        assert_eq!(slots.opacity, Some(80.0));
        assert_eq!(slots.paths, vec!["a.png".to_owned()]);
        assert_eq!(slots.default_degree_raw, Some(0.7));
        assert!(slots.control.is_none());
        let control_slots = effects[0].controls[0].vendor_slots();
        let curve = control_slots.control.unwrap();
        assert_eq!(curve.nodes, 2);
        assert_eq!(curve.remap(0.7), Ok(0.7));
        // EffectMeta accessor exposes the same R09 §4 schema.
        let meta = aurora_portrait::lookup(101).expect("PF101 registry row");
        assert_eq!(meta.vendor_slots().unwrap().default_degree_raw, Some(0.7));
    }

    #[test]
    fn same_pf_keeps_both_curves_and_no_invented_default() {
        let effects = parse_config(
            "x/effect.json",
            r#"{"Effects":[{
          "EffectName":"FacialRefine","DefaultDegree":90,
          "FacialRefinePart":[
            {"ControlContent":[{"ParamFlag":205,"RenderParamRanges":[0,0.5,1],
              "RenderDegreeRanges":[-1,0,0]}]},
            {"ControlContent":[{"ParamFlag":205,"RenderParamRanges":[0,0.5,1],
              "RenderDegreeRanges":[0,0,1]}]},
            {"ControlContent":[{"ParamFlag":206,"RenderParamRanges":[-1,0.5],
              "RenderDegreeRanges":[0,9]}]},
            {"ControlContent":[{"ParamFlag":207,"RenderParamRanges":[0,"invalid",1],
              "RenderDegreeRanges":[0,1]}]}
          ]
        }]}"#,
        )
        .unwrap();
        let effect = &effects[0];
        let rows: Vec<_> = effect
            .all_controls()
            .filter(|row| row.param_flag == 205)
            .collect();
        assert_eq!(rows.len(), 2);
        assert!(effect.vendor_slots().control.is_none());
        let first = rows[0].vendor_slots();
        let second = rows[1].vendor_slots();
        assert_eq!(first.default_degree_raw, None);
        assert_eq!(second.default_degree_raw, None);
        assert_eq!(first.control.unwrap().degrees, [-1.0, 0.0, 0.0]);
        assert_eq!(second.control.unwrap().degrees, [0.0, 0.0, 1.0]);
        let limited = effect.facial_refine_parts[2].controls[0].vendor_slots();
        let curve = limited.control.unwrap();
        assert_eq!(curve.params, [-1.0, 0.5, 0.0]);
        assert_eq!(curve.remap(0.0), Ok(6.0));
        assert!(
            effect.facial_refine_parts[3].controls[0]
                .vendor_slots()
                .control
                .is_none()
        );
    }

    /// Corpus measurement, not a CI test: needs the decoded vendor tree.
    /// `AURORA_VENDOR_EFFECT_ROOT=<decrypt>/effect-decrypted` then
    /// `cargo test -p aurora-engine --lib --offline portrait_vendor_config -- --ignored --nocapture`.
    /// R09 §3: 208 distinct PF overall, 69 of them only in nested containers.
    #[test]
    #[ignore = "needs AURORA_VENDOR_EFFECT_ROOT with the decoded corpus"]
    fn corpus_pf_visibility_matches_r09() {
        let root = root_from_env().expect("AURORA_VENDOR_EFFECT_ROOT unset");
        let index = VendorConfigIndex::load(&root).expect("load decoded corpus");
        let pfs = index.pf_set();
        println!(
            "loader_visible_pfs={} effects={}",
            pfs.len(),
            index.effects().len()
        );
        assert_eq!(
            pfs.len(),
            208,
            "R09 §1: 208 distinct ParamFlag in the corpus"
        );
        for pf in [8050_i64, 8031, 8032, 202, 232, 49221] {
            assert!(
                pfs.contains(&pf),
                "PF{pf} must be reachable after the recursion fix"
            );
        }
        let nested_only = [202_i64, 232, 8050, 8031, 49221];
        for pf in nested_only {
            let effect = index.for_pf(pf).next().expect("row");
            assert!(
                effect
                    .all_controls()
                    .any(|control| control.param_flag == pf
                        && control.source != ControlSource::TopLevel),
                "PF{pf} must come from a nested container"
            );
        }
    }

    /// ⑥ A PF with no corpus row stays unresolved: no fabricated slot.
    #[test]
    fn unregistered_pf_is_not_invented() {
        let effects = parse_config(
            "x/effect.json",
            r#"{"Effects":[{"EffectName":"Unknown","ParamFlag":999999}]}"#,
        )
        .expect("unknown PF JSON");
        let index = VendorConfigIndex::from_effects(effects);
        assert!(index.for_pf(999999).count() > 0); // the row was parsed, not registered
        assert!(aurora_portrait::lookup(999999).is_none());
        assert!(aurora_portrait::vendor_slots::vendor_slots(999999).is_none());
    }
}
