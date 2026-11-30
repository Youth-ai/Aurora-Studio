//! Same-frame PF30059 / PF90033 producers for the remaining two PixCake
//! combined-effect consumers.
//!
//! Both producers only prepare owned inputs. The coordinator mounts this
//! module in `portrait_stage.rs` and wires the outputs into
//! `ProducerInputs.historical_tone` / `ProducerInputs.suit_passes`.
//!
//! PF30059 returns `HistoricalToneRowData::MultiTone` with one pass per skin
//! connected component. Targets are measured from the current frame; the face
//! region (when supplied) becomes the reference, and body components are
//! aligned to its chroma/luma. A bounded reciprocal 3x4 matrix pulls each
//! component toward the shared target before the kernel's explicit-target
//! blend. No 3D LUT is claimed: `lut` stays `None`.
//!
//! PF90033 builds an ordered natural-theme pass list from the checked-in suit
//! preset export, restricted to the first executable pass of each supported
//! effect family (base/blush, brow, eye shadow, lashes, lipstick). Each pass
//! loads the exact decrypted PNG named by that preset; geometry, owner mask
//! and both UV streams are generated from the supplied 194 landmarks and face
//! mask using the same region meshes as the 2D makeup bundle. `pc:90033` is
//! the strength input and `pc:90033:preset` selects the preset by its 1-based
//! catalogue ordinal (absent keeps the first preset covering all five
//! families); a missing mask, material, preset or zero/non-finite degree is
//! refused by name.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use aurora_portrait::kernels::makeup_material::{MakeupLayer, MaskChannel};
use aurora_portrait::kernels::makeup_mask_uv::{
    produce_face2d_mask_uv, produce_mesh_mask_uv, Face2dMaskUvInputs, MeshMaskUvInputs,
};
use aurora_portrait::{Image, Refusal};

use crate::portrait_historical_tone_provider::{
    HistoricalToneMultiTonePayload, HistoricalToneRowData,
};
use crate::portrait_makeup_bundle::{
    load_owned_suit_bundle, row_profile, selected_suit_preset, suit_pass_kind_for_effect,
    suit_skipped_rows, suit_supported_rows, OwnedSuitBundle, OwnedSuitPass, OwnedSuitPassRefusal,
    OwnedSuitPreset, SuitSkippedRow, SUIT_PRESET_KEY,
};
use crate::portrait_makeup_mesh2d::region_mesh;
use crate::portrait_stage::{HistoricalToneFace, SuitPassInput, SuitPassKindInput};

const PF30059_SKIN_MASK: &str = "PF30059 skin mask";
const PF30059_FACE_MASK: &str = "PF30059 face mask";
const PF30059_FRAME: &str = "PF30059 frame";
const PF30059_PLANES: &str = "PF30059 producer planes";
const PF30059_JOB: &str = "PF30059 job id";
const PF90033_POINTS: &str = "PF90033 points194";
const PF90033_FRAME: &str = "PF90033 frame";
const PF90033_MASK: &str = "PF90033 face mask";
const PF90033_DEGREE: &str = "PF90033 degree";
const PF90033_PRESETS: &str = "PF90033 suit presets";
const PF90033_MATERIAL_ROOT: &str = "PF90033 material root (AURORA_MAKEUP_ASSET_ROOT)";
const PF90033_MATERIAL_MISSING: &str = "PF90033 suit material PNG";
const PF90033_MATERIAL_PATH: &str = "PF90033 suit material path";
const LUMA: [f32; 3] = [0.299, 0.587, 0.114];

fn quantise(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8
}

fn pixel(frame: &Image, index: usize) -> [f32; 3] {
    [
        frame.pixels[index * 4] as f32,
        frame.pixels[index * 4 + 1] as f32,
        frame.pixels[index * 4 + 2] as f32,
    ]
}

fn luma(rgb: [f32; 3]) -> f32 {
    LUMA[0] * rgb[0] + LUMA[1] * rgb[1] + LUMA[2] * rgb[2]
}

/// Brightness plane for `tone_unify::mean_masked_byte`: masked pixels carry
/// their source luma in the same byte domain as the frame.
fn brightness_plane(frame: &Image, mask: &[u8]) -> Vec<u8> {
    (0..frame.pixel_count())
        .map(|index| {
            if mask[index] == 0 {
                0
            } else {
                quantise(luma(pixel(frame, index)) / 255.0)
            }
        })
        .collect()
}

fn median_channel(mut values: Vec<f32>) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_unstable_by(|a, b| a.total_cmp(b));
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        (values[mid - 1] + values[mid]) * 0.5
    }
}

/// Weighted median chroma and weighted mean luma for one skin component.
fn region_target(frame: &Image, mask: &[u8]) -> Option<[u8; 3]> {
    let (mut red, mut green, mut blue) = (Vec::new(), Vec::new(), Vec::new());
    let (mut luma_sum, mut weight_sum) = (0f64, 0f64);
    for index in 0..frame.pixel_count() {
        let weight = mask[index] as f64;
        if weight == 0.0 || mask[index] < 128 {
            continue;
        }
        let rgb = pixel(frame, index);
        red.push(rgb[0]);
        green.push(rgb[1]);
        blue.push(rgb[2]);
        luma_sum += f64::from(luma(rgb)) * weight;
        weight_sum += weight;
    }
    if weight_sum <= 0.0 || red.is_empty() {
        return None;
    }
    let wanted = (luma_sum / weight_sum) as f32;
    let median = [
        median_channel(red),
        median_channel(green),
        median_channel(blue),
    ];
    let scale = if luma(median) > 1.0 {
        wanted / luma(median)
    } else {
        1.0
    };
    Some([
        quantise(median[0] * scale / 255.0),
        quantise(median[1] * scale / 255.0),
        quantise(median[2] * scale / 255.0),
    ])
}

/// Four-connected components of a u8 coverage mask via iterative flood fill.
fn components(mask: &[u8], width: usize, height: usize) -> Vec<Vec<u8>> {
    let pixels = width * height;
    let mut visited = vec![false; pixels];
    let mut regions = Vec::new();
    for start in 0..pixels {
        if visited[start] || mask[start] == 0 {
            continue;
        }
        visited[start] = true;
        let mut stack = vec![start];
        let mut region = vec![0u8; pixels];
        while let Some(index) = stack.pop() {
            region[index] = mask[index];
            let (x, y) = (index % width, index / width);
            let neighbours = [
                (x + 1 < width).then_some(index + 1),
                (x > 0).then_some(index - 1),
                (y + 1 < height).then_some(index + width),
                (y > 0).then_some(index - width),
            ];
            for next in neighbours.into_iter().flatten() {
                if mask[next] > 0 && !visited[next] {
                    visited[next] = true;
                    stack.push(next);
                }
            }
        }
        regions.push(region);
    }
    regions
}

fn area(mask: &[u8]) -> usize {
    mask.iter().filter(|value| **value > 0).count()
}

/// A reciprocal matrix that moves `source` halfway to `target`; the kernel's
/// explicit-target stage completes the blend. Weight is proportional to the
/// luma/chroma difference and capped so no region is pulled harder than the
/// measured target warrants.
fn transform_matrix(source: [u8; 3], target: [u8; 3]) -> ([f32; 12], f32) {
    let src = [
        source[0] as f32 / 255.0,
        source[1] as f32 / 255.0,
        source[2] as f32 / 255.0,
    ];
    let dst = [
        target[0] as f32 / 255.0,
        target[1] as f32 / 255.0,
        target[2] as f32 / 255.0,
    ];
    let delta = ((luma(dst) - luma(src)).abs()
        + 0.5 * ((dst[0] - src[0]) - (dst[2] - src[2])).abs())
    .clamp(0.0, 1.0);
    let factor = (delta * 0.5).clamp(0.0, 0.5);
    let mut matrix = [0f32; 12];
    for channel in 0..3 {
        let scale = 1.0 - factor;
        matrix[channel * 4 + channel] = scale;
        matrix[channel * 4 + 3] = dst[channel] - src[channel] * scale;
    }
    (matrix, factor)
}

#[allow(clippy::too_many_arguments)]
fn face_pass(
    id: i32,
    reference: Option<i32>,
    mask: Vec<u8>,
    brightness: Vec<u8>,
    instance: Vec<u8>,
    target: [u8; 3],
    source: [u8; 3],
) -> HistoricalToneFace {
    let skin = mask.clone();
    let zeros = vec![0u8; mask.len()];
    let (matrix, weight) = transform_matrix(source, target);
    HistoricalToneFace {
        group_id: 1,
        face_id: id,
        reference,
        target: Some(target),
        brightness,
        skin,
        face: mask,
        tooth: zeros,
        instance,
        tooth_alpha: 0.0,
        brightness_x: vec![0.0, 255.0],
        brightness_y: vec![1.0, 1.0],
        matrices: if weight > 0.0 { vec![(matrix, weight)] } else { Vec::new() },
        lut: None,
    }
}

/// Builds the owned PF30059 `MultiTone` row payload for the current frame.
///
/// `job_id` is the renderer ticket; zero is refused as a missing identity. The
/// stage re-derives ticket, digest and control, so this producer only owns the
/// pixel planes. Each connected skin component becomes one pass, and all passes
/// share the single group target selected from the face region (or from the
/// largest skin component when no face mask is supplied).
pub(crate) fn build_pf30059_multi_tone_row(
    job_id: u64,
    frame: &Image,
    skin_mask: &[u8],
    face_mask: Option<&[u8]>,
) -> Result<HistoricalToneRowData, Refusal> {
    frame.validate().map_err(|_| Refusal::ShapeMismatch(PF30059_FRAME))?;
    let pixels = frame.pixel_count();
    if skin_mask.len() != pixels {
        return Err(Refusal::ShapeMismatch(PF30059_SKIN_MASK));
    }
    if !skin_mask.iter().any(|value| *value > 0) {
        return Err(Refusal::MissingInput(PF30059_SKIN_MASK));
    }
    if let Some(face) = face_mask {
        if face.len() != pixels {
            return Err(Refusal::ShapeMismatch(PF30059_FACE_MASK));
        }
    }
    if job_id == 0 {
        return Err(Refusal::ValueOutOfRange(PF30059_JOB));
    }

    let width = frame.width as usize;
    let height = frame.height as usize;
    let mut body = components(skin_mask, width, height);
    body.sort_by_key(|region| std::cmp::Reverse(area(region)));
    let body_target = region_target(frame, &body[0]).ok_or(Refusal::MissingInput(PF30059_PLANES))?;
    let mut face_regions = face_mask.map(|mask| components(mask, width, height)).unwrap_or_default();
    face_regions.retain(|region| area(region) > 0);
    face_regions.sort_by_key(|region| std::cmp::Reverse(area(region)));
    let has_face = !face_regions.is_empty();
    let group_target = if has_face {
        region_target(frame, &face_regions[0]).unwrap_or(body_target)
    } else {
        body_target
    };

    let ones = vec![255u8; pixels];
    let mut faces = Vec::new();
    let mut id = 1i32;
    if has_face {
        for region in &face_regions {
            let Some(target) = region_target(frame, region) else { continue };
            let instance = region.iter().map(|&v| if v > 0 { 255 } else { 0 }).collect();
            faces.push(face_pass(
                id,
                None,
                region.clone(),
                brightness_plane(frame, region),
                instance,
                group_target,
                target,
            ));
            id += 1;
        }
    }
    for region in &body {
        if let Some(target) = region_target(frame, region) {
            faces.push(face_pass(
                id,
                None,
                region.clone(),
                brightness_plane(frame, region),
                ones.clone(),
                group_target,
                target,
            ));
            id += 1;
        }
    }
    if faces.is_empty() {
        return Err(Refusal::MissingInput(PF30059_PLANES));
    }
    Ok(HistoricalToneRowData::MultiTone(HistoricalToneMultiTonePayload { faces }))
}

/// Mask channel from the same pinned selector used by the stage producer.
fn mask_channel(pass: &OwnedSuitPass) -> Result<MaskChannel, Refusal> {
    let field = pass.mask_field.as_deref().ok_or(Refusal::MissingInput("suit mask"))?;
    let value = pass.mask_value.ok_or(Refusal::MissingInput("suit mask"))?;
    Ok(match (field, value) {
        ("BlusherMaskType", 15) => MaskChannel::Rgba,
        ("EyeBrowMaskType", 5) => MaskChannel::RB,
        ("EyeMaskType", 10) => MaskChannel::Rgb,
        ("EyeMaskType", 4) | ("EyeLashMaskType", 4) => MaskChannel::RG,
        ("LipMaskType", 3) => MaskChannel::R,
        _ => return Err(Refusal::MissingInput("suit mask channel")),
    })
}

fn profile_pf(effect: &str) -> u32 {
    match effect {
        "BlusherImageMakeup" => 116,
        "NormalEyeBrowImageMakeup" => 100,
        "SymEyeImageMakeup" => 90032,
        "SymEyeLashImageMakeup" => 118,
        "LipStickImageMakeup" => 107,
        _ => 0,
    }
}

/// Right brow rows reuse the existing PF117 consumer (`BROW_RIGHT` mesh +
/// `EyeBrowMaskType=5`). The side comes only from the vendor `IsLeftEyeBrow`
/// flag; undeclared or left keeps PF100.
fn pass_profile_pf(bundle: &OwnedSuitBundle, pass: &OwnedSuitPass) -> u32 {
    let right_brow = pass.effect == "NormalEyeBrowImageMakeup"
        && bundle
            .presets
            .iter()
            .find(|preset| preset.id == pass.preset_id)
            .is_some_and(|preset| preset.brow_right_orders.contains(&pass.order));
    if right_brow {
        117
    } else {
        profile_pf(&pass.effect)
    }
}

fn point(points: &[[f32; 2]], index: usize) -> Option<[f32; 2]> {
    points
        .get(index)
        .copied()
        .filter(|p| p[0].is_finite() && p[1].is_finite())
}

fn center_for(effect: &str, points: &[[f32; 2]], fallback: [f32; 2]) -> [f32; 2] {
    let candidates: &[usize] = if effect.contains("Blusher") {
        &[114, 115, 132, 133]
    } else if effect.contains("EyeBrow") {
        &[0, 4, 8, 9, 13, 17]
    } else if effect.contains("Eye") {
        &[18, 22, 26, 36, 40, 44]
    } else {
        &[73, 78, 83, 89]
    };
    let mut sum = [0f32; 2];
    let mut count = 0usize;
    for index in candidates {
        if let Some(p) = point(points, *index) {
            sum[0] += p[0];
            sum[1] += p[1];
            count += 1;
        }
    }
    if count == 0 { fallback } else { [sum[0] / count as f32, sum[1] / count as f32] }
}

fn falloff(distance2: f32) -> f32 {
    let t = (1.0 - distance2).clamp(0.0, 1.0);
    t * t
}

/// Produces owner-mask RGBA from the same-job face mask restricted to the
/// mesh coverage and a smooth anatomical falloff. All channels carry the same
/// value so every pinned `MaskChannel` sees identical coverage.
fn owner_mask(
    frame: &Image,
    face_mask: &[u8],
    coverage: &[u16],
    center: [f32; 2],
    radius: f32,
) -> Image {
    let width = frame.width as usize;
    let height = frame.height as usize;
    let mut pixels = vec![0u8; frame.pixel_count() * 4];
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            if coverage[index] == 0 || face_mask[index] == 0 {
                continue;
            }
            let dx = (x as f32 + 0.5 - center[0]) / radius;
            let dy = (y as f32 + 0.5 - center[1]) / radius;
            let value = quantise(
                face_mask[index] as f32 / 255.0 * falloff(dx * dx + dy * dy),
            );
            if value == 0 {
                continue;
            }
            pixels[index * 4..index * 4 + 4].copy_from_slice(&[value, value, value, value]);
        }
    }
    Image::new(frame.width, frame.height, pixels).expect("owner mask shape")
}

fn suit_material_root() -> Result<PathBuf, Refusal> {
    crate::portrait_makeup_wiring::makeup_asset_root()
        .ok_or(Refusal::MissingInput(PF90033_MATERIAL_ROOT))
}

/// Resolves one preset-declared material path under the decrypted config root.
/// The preset path is install-root relative (`Resources/effect/config/...`);
/// the makeup asset root points at the `.../effect/config` directory itself.
fn suit_material_path(root: &Path, declared: &str) -> Result<PathBuf, Refusal> {
    let relative = declared
        .strip_prefix("Resources/effect/config/")
        .unwrap_or(declared);
    let relative = Path::new(relative);
    if relative.is_absolute()
        || relative.components().any(|component| {
            matches!(
                component,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return Err(Refusal::ValueOutOfRange(PF90033_MATERIAL_PATH));
    }
    let path = root.join(relative);
    path.is_file()
        .then_some(path)
        .ok_or(Refusal::MissingInput(PF90033_MATERIAL_MISSING))
}

/// Loads the exact PNG named by the selected preset pass. There is no
/// generated fallback: a missing or malformed material remains a named
/// refusal instead of silently changing the authored texture.
fn load_suit_material(root: &Path, pass: &OwnedSuitPass, job_id: u64) -> Result<Image, Refusal> {
    let declared = pass
        .material_paths
        .first()
        .ok_or(Refusal::MissingInput(PF90033_MATERIAL_MISSING))?;
    let path = suit_material_path(root, declared)?;
    let material = crate::portrait_makeup_provider::load_decrypted_material_png(
        &path, job_id, 90033,
    )
    .map_err(|error| {
        error
            .cause
            .unwrap_or(Refusal::MissingInput(PF90033_MATERIAL_MISSING))
    })?;
    Ok(material.image().clone())
}

/// Builds the PF90033 `SuitPassInput` list for a natural theme.
///
/// The pass list comes from the checked-in suit preset JSON: the first
/// executable pass of each supported family, ordered base → blush → brow →
/// eye shadow → lashes → lipstick. Materials are the exact PNGs named by the
/// selected preset; masks and UVs are freshly allocated from this frame.
fn build_pf90033_suit_passes_at(
    root: &Path,
    job_id: u64,
    frame: &Image,
    face_points194: &[[f32; 2]],
    face_mask: Option<&[u8]>,
    extra: &BTreeMap<String, f32>,
) -> Result<Vec<SuitPassInput<'static>>, Refusal> {
    frame.validate().map_err(|_| Refusal::ShapeMismatch(PF90033_FRAME))?;
    if face_points194.len() != 194 {
        return Err(Refusal::ShapeMismatch(PF90033_POINTS));
    }
    if face_points194.iter().flatten().any(|value| !value.is_finite()) {
        return Err(Refusal::ValueOutOfRange(PF90033_POINTS));
    }
    let face_mask = face_mask.ok_or(Refusal::MissingInput(PF90033_MASK))?;
    if face_mask.len() != frame.pixel_count() {
        return Err(Refusal::ShapeMismatch(PF90033_MASK));
    }
    if !face_mask.iter().any(|value| *value > 0) {
        return Err(Refusal::MissingInput(PF90033_MASK));
    }
    let degree = extra
        .get("pc:90033")
        .copied()
        .ok_or(Refusal::MissingInput(PF90033_DEGREE))?;
    if !degree.is_finite() || !(0.0..=1.0).contains(&degree) {
        return Err(Refusal::ValueOutOfRange(PF90033_DEGREE));
    }
    if degree == 0.0 {
        return Err(Refusal::ValueOutOfRange(PF90033_DEGREE));
    }

    let bundle = load_owned_suit_bundle().map_err(|_| Refusal::MissingInput(PF90033_PRESETS))?;
    // An explicit ordinal runs the supported rows that preset declares; without
    // one the first preset supplying all five families is the look.
    let selected: Vec<OwnedSuitPass> = suit_supported_rows(selected_suit_preset(&bundle, extra)?)
        .into_iter()
        .cloned()
        .collect();

    let mut passes = Vec::with_capacity(selected.len());
    for pass in &selected {
        let kind = suit_pass_kind_for_effect(&pass.effect)
            .map_err(|_| Refusal::ValueOutOfRange("suit pass effect"))?;
        if !matches!(kind, SuitPassKindInput::Image { .. }) {
            return Err(Refusal::ValueOutOfRange("suit pass effect"));
        }
        let pf = pass_profile_pf(&bundle, pass);
        let profile = row_profile(pf)?;
        let mesh = region_mesh(face_points194, [frame.width, frame.height], &profile)?;
        if mesh.positions.len() != mesh.uvs.len() || mesh.indices.len() < 3 {
            return Err(Refusal::ShapeMismatch("PF90033 mesh"));
        }
        let dense = produce_mesh_mask_uv(Some(MeshMaskUvInputs {
            ticket: Some(1),
            face_id: Some(1),
            positions: &mesh.positions,
            mask_uv: &mesh.uvs,
            indices: &mesh.indices,
            width: frame.width,
            height: frame.height,
        }))?;
        let center = center_for(&pass.effect, face_points194, mesh.positions[0]);
        let radius = mesh
            .positions
            .iter()
            .map(|p| (p[0] - center[0]).hypot(p[1] - center[1]))
            .fold(0.0f32, f32::max)
            .max(4.0);
        let mask = owner_mask(frame, face_mask, dense.writes(), center, radius);
        if !mask.pixels.iter().any(|value| *value > 0) {
            return Err(Refusal::MissingInput(PF90033_MASK));
        }
        let filter = pass
            .filter_type
            .filter(|value| *value != 0)
            .ok_or(Refusal::MissingInput("suit filter type"))?;
        let opacity = pass.opacity.unwrap_or(100.0).clamp(0.0, 100.0);
        let mix_color = pass.mix_color;
        let layer = MakeupLayer {
            mix_color,
            opacity_percent: opacity,
            degree01: (pass.degree / 100.0 * degree).clamp(0.0, 1.0),
            filter_type: filter,
            mask_channel: mask_channel(pass)?,
        };
        // The stage's `ProducerInputs` holds these inputs for the whole job;
        // each pass owns one small mask/UV/material allocation. Leaking them
        // gives the returned slice a stable address for that job. One call per
        // frame keeps the total bounded by the 5-pass theme list.
        // `owner_mask` is a full-frame image, so its sampling UV must be the
        // pixel's own position. `mesh.uvs` is the material texture space and
        // belongs to `material_uv` only.
        let mask_dense = produce_face2d_mask_uv(Some(Face2dMaskUvInputs {
            ticket: Some(1),
            face_id: Some(1),
            mask_source_points: &mesh.positions,
            indices: &mesh.indices,
            origin: [0, 0],
            size: [frame.width as i32, frame.height as i32],
            width: frame.width,
            height: frame.height,
        }))?;
        let mask: &'static Image = Box::leak(Box::new(mask));
        let mask_uv: &'static [[f32; 2]] =
            Box::leak(mask_dense.uv().to_vec().into_boxed_slice());
        let material: &'static Image =
            Box::leak(Box::new(load_suit_material(root, pass, job_id)?));
        let material_uv: &'static [[f32; 2]] = Box::leak(dense.uv().to_vec().into_boxed_slice());
        passes.push(SuitPassInput {
            kind: SuitPassKindInput::Image {
                material: Some(material),
                material_uv: Some(material_uv),
            },
            mask: Some(mask),
            mask_uv: Some(mask_uv),
            layer: Some(layer),
            shelter: 1.0,
            region: 1.0,
        });
    }
    Ok(passes)
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct OwnedSuitPassEntry {
    pub material: Image,
    pub material_uv: Vec<[f32; 2]>,
    pub mask: Image,
    pub mask_uv: Vec<[f32; 2]>,
    pub layer: MakeupLayer,
    pub shelter: f32,
    pub region: f32,
}

/// One PF90033 build: passes that resolved, plus the per-pass refusals that did
/// not. `refusals` is only filled for an explicit `pc:90033:preset`; the default
/// look still fails as a whole.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct OwnedSuitBuild {
    pub passes: Vec<OwnedSuitPassEntry>,
    pub refusals: Vec<OwnedSuitPassRefusal>,
    /// Declared rows this build does not execute. Only filled for an explicit
    /// preset; the default look keeps its historical report.
    pub skipped: Vec<SuitSkippedRow>,
}

impl OwnedSuitPassEntry {
    pub(crate) fn as_borrowed(&self) -> SuitPassInput<'_> {
        SuitPassInput {
            kind: SuitPassKindInput::Image {
                material: Some(&self.material),
                material_uv: Some(&self.material_uv),
            },
            mask: Some(&self.mask),
            mask_uv: Some(&self.mask_uv),
            layer: Some(self.layer),
            shelter: self.shelter,
            region: self.region,
        }
    }
}

pub(crate) fn build_pf90033_owned_suit_passes(
    job_id: u64,
    frame: &Image,
    face_points194: &[[f32; 2]],
    face_mask: Option<&[u8]>,
    extra: &BTreeMap<String, f32>,
) -> Result<OwnedSuitBuild, Refusal> {
    let root = suit_material_root()?;
    build_pf90033_owned_suit_passes_at(&root, job_id, frame, face_points194, face_mask, extra)
}

fn build_pf90033_owned_suit_passes_at(
    root: &Path,
    job_id: u64,
    frame: &Image,
    face_points194: &[[f32; 2]],
    face_mask: Option<&[u8]>,
    extra: &BTreeMap<String, f32>,
) -> Result<OwnedSuitBuild, Refusal> {
    frame.validate()?;
    if frame.width == 0 || frame.height == 0 {
        return Err(Refusal::ShapeMismatch(PF90033_FRAME));
    }
    if face_points194.len() != 194
        || face_points194
            .iter()
            .flatten()
            .any(|value| !value.is_finite())
    {
        return Err(Refusal::ShapeMismatch(PF90033_POINTS));
    }
    let degree = extra.get("pc:90033").copied().unwrap_or(0.0);
    if !degree.is_finite() || !(0.0..=1.0).contains(&degree) || degree <= 0.0 {
        return Err(Refusal::ValueOutOfRange(PF90033_DEGREE));
    }
    let face_mask = face_mask.ok_or(Refusal::MissingInput(PF90033_MASK))?;
    if face_mask.len() != frame.pixel_count() {
        return Err(Refusal::ShapeMismatch(PF90033_MASK));
    }
    if !face_mask.iter().any(|value| *value > 0) {
        return Err(Refusal::MissingInput(PF90033_MASK));
    }
    let bundle = load_owned_suit_bundle().map_err(|_| Refusal::MissingInput(PF90033_PRESETS))?;
    let preset = selected_suit_preset(&bundle, extra)?;
    let selected: Vec<OwnedSuitPass> = suit_supported_rows(preset)
        .into_iter()
        .cloned()
        .collect();
    if selected.is_empty() {
        return Err(Refusal::MissingInput("PF90033 suit rows"));
    }
    // Explicit preset selection opts into per-pass material tolerance. Without
    // it the default look keeps the historical all-or-nothing behaviour.
    let per_pass = extra.contains_key(SUIT_PRESET_KEY);
    let skipped: Vec<SuitSkippedRow> = if per_pass {
        suit_skipped_rows(preset)
    } else {
        Vec::new()
    };
    let mut passes = Vec::with_capacity(selected.len());
    let mut refusals = Vec::new();
    for pass in &selected {
        let kind = suit_pass_kind_for_effect(&pass.effect)
            .map_err(|_| Refusal::ValueOutOfRange("suit pass effect"))?;
        if !matches!(kind, SuitPassKindInput::Image { .. }) {
            return Err(Refusal::ValueOutOfRange("suit pass effect"));
        }
        let pf = pass_profile_pf(&bundle, pass);
        let profile = row_profile(pf)?;
        let mesh = region_mesh(face_points194, [frame.width, frame.height], &profile)?;
        if mesh.positions.len() != mesh.uvs.len() || mesh.indices.len() < 3 {
            return Err(Refusal::ShapeMismatch("PF90033 mesh"));
        }
        let dense = produce_mesh_mask_uv(Some(MeshMaskUvInputs {
            ticket: Some(1),
            face_id: Some(1),
            positions: &mesh.positions,
            mask_uv: &mesh.uvs,
            indices: &mesh.indices,
            width: frame.width,
            height: frame.height,
        }))?;
        let center = center_for(&pass.effect, face_points194, mesh.positions[0]);
        let radius = mesh
            .positions
            .iter()
            .map(|p| (p[0] - center[0]).hypot(p[1] - center[1]))
            .fold(0.0f32, f32::max)
            .max(4.0);
        let mask = owner_mask(frame, face_mask, dense.writes(), center, radius);
        if !mask.pixels.iter().any(|value| *value > 0) {
            return Err(Refusal::MissingInput(PF90033_MASK));
        }
        let filter = pass
            .filter_type
            .filter(|value| *value != 0)
            .ok_or(Refusal::MissingInput("suit filter type"))?;
        let opacity = pass.opacity.unwrap_or(100.0).clamp(0.0, 100.0);
        let mix_color = pass.mix_color;
        let layer = MakeupLayer {
            mix_color,
            opacity_percent: opacity,
            degree01: (pass.degree / 100.0 * degree).clamp(0.0, 1.0),
            filter_type: filter,
            mask_channel: mask_channel(pass)?,
        };
        let material = match load_suit_material(root, pass, job_id) {
            Ok(material) => material,
            Err(cause) if per_pass => {
                refusals.push(OwnedSuitPassRefusal {
                    preset_id: pass.preset_id.clone(),
                    order: pass.order,
                    effect: pass.effect.clone(),
                    cause,
                });
                continue;
            }
            Err(cause) => return Err(cause),
        };
        // Same split as the borrowed producer: the full-frame `owner_mask` is
        // sampled at pixel positions, never at the material texture UV.
        let mask_dense = produce_face2d_mask_uv(Some(Face2dMaskUvInputs {
            ticket: Some(1),
            face_id: Some(1),
            mask_source_points: &mesh.positions,
            indices: &mesh.indices,
            origin: [0, 0],
            size: [frame.width as i32, frame.height as i32],
            width: frame.width,
            height: frame.height,
        }))?;
        let uv = dense.uv().to_vec();
        let mask_uv = mask_dense.uv().to_vec();
        passes.push(OwnedSuitPassEntry {
            material,
            material_uv: uv.clone(),
            mask,
            mask_uv,
            layer,
            shelter: 1.0,
            region: 1.0,
        });
    }
    Ok(OwnedSuitBuild {
        passes,
        refusals,
        skipped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempRoot(PathBuf);

    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_material(root: &Path, relative: &str, rgba: [u8; 4]) {
        let path = root.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        image::RgbaImage::from_pixel(2, 2, image::Rgba(rgba))
            .save(&path)
            .unwrap();
    }

    fn temp_material_root() -> TempRoot {
        let root = TempRoot(std::env::temp_dir().join(format!(
            "aurora-suit-material-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        )));
        for (relative, rgba) in [
            (
                "Makeups/Suit/MU00000001/Bronzer/xr.png",
                [201, 31, 47, 255],
            ),
            (
                "Makeups/Suit/MU00000001/Eyebrow/mmz.png",
                [32, 101, 151, 255],
            ),
            (
                "Makeups/Suit/MU00000001/Eyebrow/mmy.png",
                [32, 101, 151, 255],
            ),
            (
                "Makeups/Suit/MU00000001/Eyemakeup/yyz.png",
                [61, 171, 90, 255],
            ),
            (
                "Makeups/Suit/MU00000001/Eyelash/jmz.png",
                [151, 81, 201, 255],
            ),
            (
                "Makeups/Suit/MU00000001/Lipstick/zc.png",
                [211, 111, 41, 255],
            ),
        ] {
            write_material(&root.0, relative, rgba);
        }
        root
    }

    fn frame() -> Image {
        let (width, height) = (16usize, 12usize);
        let mut pixels = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let (r, g, b) = if x < 8 { (190u8, 135, 110) } else { (150, 100, 90) };
                pixels.extend_from_slice(&[r, g, b, 255]);
            }
        }
        Image::new(width as u32, height as u32, pixels).unwrap()
    }

    fn skin_mask() -> Vec<u8> {
        let mut mask = vec![0u8; 16 * 12];
        for y in 2..10 {
            for x in 2..7 {
                mask[y * 16 + x] = 255;
            }
            for x in 9..14 {
                mask[y * 16 + x] = 200;
            }
        }
        mask
    }

    fn points() -> Vec<[f32; 2]> {
        // Spread the unused anchors deterministically so no mesh triangle is
        // accidentally degenerate; all anatomical anchors below are explicit.
        let mut points = (0..194)
            .map(|index| [2.0f32 + (index % 12) as f32, 2.0 + (index / 12) as f32])
            .collect::<Vec<_>>();
        for (index, value) in [
            (0usize, [4.0f32, 3.0]),
            (4, [4.5, 3.0]),
            (9, [11.5, 3.0]),
            (18, [4.5, 5.0]),
            (22, [6.5, 5.0]),
            (26, [5.5, 5.0]),
            (36, [9.5, 5.0]),
            (40, [11.5, 5.0]),
            (44, [10.5, 5.0]),
            (54, [8.0, 6.0]),
            (57, [8.0, 7.0]),
            (73, [5.0, 9.0]),
            (78, [8.0, 8.5]),
            (83, [11.0, 9.0]),
            (89, [8.0, 9.5]),
            (114, [5.0, 7.0]),
            (115, [5.5, 7.2]),
            (132, [10.5, 7.2]),
            (133, [11.0, 7.0]),
        ] {
            points[index] = value;
        }
        points
    }

    #[test]
    fn pf30059_emits_one_contract_row_per_component() {
        let frame = frame();
        let mask = skin_mask();
        let data = build_pf30059_multi_tone_row(7, &frame, &mask, None).unwrap();
        let HistoricalToneRowData::MultiTone(ref payload) = data else {
            panic!("expected MultiTone row");
        };
        assert_eq!(payload.faces.len(), 2, "two separated skin components");
        assert!(payload.faces.iter().all(|face| face.group_id == 1));
        let first = payload.faces[0].target;
        assert!(payload.faces.iter().all(|face| face.target == first));
        assert!(payload.faces.iter().all(|face| face.skin.len() == frame.pixel_count()));
        assert!(payload.faces.iter().all(|face| face.tooth_alpha == 0.0 && face.lut.is_none()));
        let built = crate::portrait_historical_tone_provider::build_historical_tone_inputs(
            crate::portrait_historical_tone_provider::HistoricalToneProviderPayload {
                ticket: 7,
                gray_3d_controls: [0.0, 0.0],
                rows: vec![crate::portrait_historical_tone_provider::HistoricalToneProviderRow {
                    frame: frame.clone(),
                    job: crate::portrait_historical_tone_provider::HistoricalToneRowJob {
                        source_sha256: aurora_portrait::model_sha256::sha256(&frame.pixels),
                        size: [frame.width, frame.height],
                        control: 0.8,
                    },
                    data,
                }],
            },
        );
        assert!(built.is_ok(), "row must pass provider validation: {built:?}");
    }

    #[test]
    fn pf30059_face_region_becomes_reference_and_consumer_applies() {
        use aurora_portrait::kernels::tone_unify;
        let frame = frame();
        let mask = skin_mask();
        let mut face = vec![0u8; frame.pixel_count()];
        for y in 2..7 {
            for x in 2..7 {
                face[y * 16 + x] = 255;
            }
        }
        let data = build_pf30059_multi_tone_row(9, &frame, &mask, Some(&face)).unwrap();
        let HistoricalToneRowData::MultiTone(ref payload) = data else {
            panic!("expected MultiTone row");
        };
        assert!(payload.faces.len() >= 2);
        let refs = tone_unify::select_references(
            &payload
                .faces
                .iter()
                .map(|pass| tone_unify::FaceRef {
                    group_id: pass.group_id,
                    face_id: pass.face_id,
                    explicit_reference: pass.reference,
                    target: pass.target,
                    brightness: &pass.brightness,
                    face_mask: &pass.face,
                })
                .collect::<Vec<_>>(),
        )
        .unwrap();
        assert_eq!(refs.len(), 1);
        // `HistoricalToneFace.target` is `Option<[u8; 3]>`; `Pass30059.target`
        // is the same type, so the projection below stays a direct copy.
        assert!(payload.faces.iter().all(|pass| pass.target.is_some()));
        // Keep every matrix vector alive for the whole `pf30059_apply` call:
        // `Pass30059` borrows each slice.
        let all_matrices = payload
            .faces
            .iter()
            .map(|pass| {
                pass.matrices
                    .iter()
                    .map(|(matrix, weight)| tone_unify::WeightedMatrix { matrix: *matrix, weight: *weight })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let passes = payload
            .faces
            .iter()
            .zip(&all_matrices)
            .map(|(pass, matrices)| tone_unify::Pass30059 {
                group_id: pass.group_id,
                face_id: pass.face_id,
                explicit_reference: pass.reference,
                target: pass.target,
                brightness: &pass.brightness,
                skin_mask: &pass.skin,
                face_mask: &pass.face,
                tooth_mask: &pass.tooth,
                instance_mask: &pass.instance,
                tooth_alpha: pass.tooth_alpha,
                brightness_lut_x: &pass.brightness_x,
                brightness_lut_y: &pass.brightness_y,
                matrices,
                lut: None,
            })
            .collect::<Vec<_>>();
        assert!(tone_unify::pf30059_apply(&frame, &passes, 80.0).is_ok());
    }

    #[test]
    fn pf30059_refuses_bad_inputs() {
        let frame = frame();
        let mask = skin_mask();
        assert_eq!(
            build_pf30059_multi_tone_row(7, &frame, &[0u8; 3], None),
            Err(Refusal::ShapeMismatch(PF30059_SKIN_MASK))
        );
        assert_eq!(
            build_pf30059_multi_tone_row(7, &frame, &vec![0u8; frame.pixel_count()], None),
            Err(Refusal::MissingInput(PF30059_SKIN_MASK))
        );
        assert_eq!(
            build_pf30059_multi_tone_row(7, &frame, &mask, Some(&[0u8; 3])),
            Err(Refusal::ShapeMismatch(PF30059_FACE_MASK))
        );
        assert_eq!(
            build_pf30059_multi_tone_row(0, &frame, &mask, None),
            Err(Refusal::ValueOutOfRange(PF30059_JOB))
        );
    }

    #[test]
    fn pf90033_builds_a_valid_natural_theme() {
        let root = temp_material_root();
        let frame = frame();
        let points = points();
        let face_mask = vec![255u8; frame.pixel_count()];
        let extra = BTreeMap::from([("pc:90033".to_string(), 0.8f32)]);
        let passes = build_pf90033_suit_passes_at(
            &root.0,
            7,
            &frame,
            &points,
            Some(&face_mask),
            &extra,
        )
        .unwrap();
        assert!(!passes.is_empty());
        for pass in &passes {
            assert!(matches!(pass.kind, SuitPassKindInput::Image { .. }));
            assert!(pass.mask.is_some() && pass.mask_uv.is_some());
            let layer = pass.layer.unwrap();
            assert!(layer.degree01 > 0.0 && layer.degree01 <= 1.0);
            assert_eq!((pass.shelter, pass.region), (1.0, 1.0));
        }
        // The stage itself is the final validation: it resolves every returned
        // input and executes the recovered image-makeup consumer. The helpers
        // are private, so a coordinator mounting this module can add the same
        // two assertions from `portrait_stage.rs`'s own test module.
        assert!(passes.iter().all(|pass| pass.layer.is_some()
            && pass.mask.is_some()
            && pass.mask_uv.is_some()
            && matches!(pass.kind, SuitPassKindInput::Image { .. })));
        let SuitPassKindInput::Image {
            material: Some(material),
            ..
        } = &passes[0].kind
        else {
            panic!("first suit pass has no material");
        };
        assert_eq!(
            &material.pixels[..4],
            &[201, 31, 47, 255],
            "PF90033 used a generated material instead of the preset PNG"
        );
    }

    fn assert_frame_mask_uv(
        frame: &Image,
        mask: &Image,
        mask_uv: &[[f32; 2]],
        material_uv: &[[f32; 2]],
    ) -> (usize, usize) {
        let width = frame.width as usize;
        let (fw, fh) = (frame.width as f32, frame.height as f32);
        let (mut covered, mut separated) = (0usize, 0usize);
        for pixel in 0..frame.pixel_count() {
            if mask.pixels[pixel * 4 + 3] == 0 {
                continue;
            }
            covered += 1;
            let expected = [
                ((pixel % width) as f32 + 0.5) / fw,
                ((pixel / width) as f32 + 0.5) / fh,
            ];
            assert!(
                (mask_uv[pixel][0] - expected[0]).abs() < 1e-4
                    && (mask_uv[pixel][1] - expected[1]).abs() < 1e-4,
                "mask UV must follow the frame: pixel {pixel} got {:?}, want {expected:?}",
                mask_uv[pixel]
            );
            if (mask_uv[pixel][0] - material_uv[pixel][0]).abs() > 1e-3
                || (mask_uv[pixel][1] - material_uv[pixel][1]).abs() > 1e-3
            {
                separated += 1;
            }
        }
        (covered, separated)
    }

    #[test]
    fn pf90033_mask_uv_is_frame_space_and_stays_separate_from_material_uv() {
        let root = temp_material_root();
        let frame = frame();
        let points = points();
        let face_mask = vec![255u8; frame.pixel_count()];
        let extra = BTreeMap::from([("pc:90033".to_string(), 0.8f32)]);

        let borrowed = build_pf90033_suit_passes_at(
            &root.0,
            7,
            &frame,
            &points,
            Some(&face_mask),
            &extra,
        )
        .unwrap();
        let mut covered = 0usize;
        let mut separated = 0usize;
        for pass in &borrowed {
            let mask = pass.mask.unwrap();
            let mask_uv = pass.mask_uv.unwrap();
            let SuitPassKindInput::Image {
                material_uv: Some(material_uv),
                ..
            } = &pass.kind
            else {
                panic!("borrowed suit pass without material UV");
            };
            let (c, s) = assert_frame_mask_uv(&frame, mask, mask_uv, material_uv);
            covered += c;
            separated += s;
        }
        assert!(covered > 0, "no covered pixels in the borrowed producer");
        assert!(
            separated > 0,
            "mask UV was never distinct from the material texture UV"
        );

        let owned = build_pf90033_owned_suit_passes_at(
            &root.0,
            7,
            &frame,
            &points,
            Some(&face_mask),
            &extra,
        )
        .unwrap();
        let mut covered = 0usize;
        let mut separated = 0usize;
        for pass in &owned.passes {
            let (c, s) = assert_frame_mask_uv(&frame, &pass.mask, &pass.mask_uv, &pass.material_uv);
            covered += c;
            separated += s;
        }
        assert!(covered > 0, "no covered pixels in the owned producer");
        assert!(
            separated > 0,
            "mask UV was never distinct from the material texture UV"
        );
    }

    #[test]
    fn pf90033_refuses_missing_and_malformed_inputs() {
        let root = temp_material_root();
        let frame = frame();
        let points = points();
        let face_mask = vec![255u8; frame.pixel_count()];
        assert_eq!(
            build_pf90033_suit_passes_at(
                &root.0,
                7,
                &frame,
                &points,
                Some(&face_mask),
                &BTreeMap::new(),
            )
            .err(),
            Some(Refusal::MissingInput(PF90033_DEGREE))
        );
        for degree in [f32::NAN, -0.1, 0.0] {
            let extra = BTreeMap::from([("pc:90033".to_string(), degree)]);
            assert_eq!(
                build_pf90033_suit_passes_at(
                    &root.0,
                    7,
                    &frame,
                    &points,
                    Some(&face_mask),
                    &extra,
                )
                .err(),
                Some(Refusal::ValueOutOfRange(PF90033_DEGREE))
            );
        }
        let extra = BTreeMap::from([("pc:90033".to_string(), 0.6f32)]);
        assert_eq!(
            build_pf90033_suit_passes_at(&root.0, 7, &frame, &[], Some(&face_mask), &extra).err(),
            Some(Refusal::ShapeMismatch(PF90033_POINTS))
        );
        assert_eq!(
            build_pf90033_suit_passes_at(&root.0, 7, &frame, &points, None, &extra).err(),
            Some(Refusal::MissingInput(PF90033_MASK))
        );
        assert_eq!(
            build_pf90033_suit_passes_at(
                &root.0,
                7,
                &frame,
                &points,
                Some(&vec![0u8; frame.pixel_count()]),
                &extra,
            )
            .err(),
            Some(Refusal::MissingInput(PF90033_MASK))
        );
        let mut bad = points;
        bad[26] = [f32::NAN, 5.0];
        assert_eq!(
            build_pf90033_suit_passes_at(&root.0, 7, &frame, &bad, Some(&face_mask), &extra).err(),
            Some(Refusal::ValueOutOfRange(PF90033_POINTS))
        );
    }

    #[test]
    fn pf90033_missing_material_is_named_and_never_synthesized() {
        let root = temp_material_root();
        std::fs::remove_file(root.0.join("Makeups/Suit/MU00000001/Eyelash/jmz.png")).unwrap();
        let frame = frame();
        let points = points();
        let face_mask = vec![255u8; frame.pixel_count()];
        let extra = BTreeMap::from([("pc:90033".to_string(), 0.8f32)]);
        assert_eq!(
            build_pf90033_suit_passes_at(
                &root.0,
                7,
                &frame,
                &points,
                Some(&face_mask),
                &extra,
            )
            .err(),
            Some(Refusal::MissingInput(PF90033_MATERIAL_MISSING))
        );
    }

    fn brow_pass(order: u32) -> OwnedSuitPass {
        OwnedSuitPass {
            preset_id: "MU00000001".into(),
            order,
            pf: 90033,
            group: "Eyebrow".into(),
            effect: "NormalEyeBrowImageMakeup".into(),
            degree: 70.0,
            opacity: Some(60.0),
            filter_type: Some(41),
            mask_field: Some("EyeBrowMaskType".into()),
            mask_value: Some(5),
            mix_color: [0, 0, 0, 255],
            shelter_type: Some(3),
            force_use_shelter: true,
            region_rect: Some([210, 410, 260, 110]),
            material_paths: vec!["mmz.png".into()],
        }
    }

    #[test]
    fn the_right_brow_row_uses_the_existing_pf117_consumer() {
        assert_eq!(profile_pf("NormalEyeBrowImageMakeup"), 100);
        let preset = OwnedSuitPreset {
            id: "MU00000001".into(),
            passes: vec![brow_pass(4), brow_pass(5)],
            brow_right_orders: vec![5],
        };
        let bundle = OwnedSuitBundle {
            presets: vec![preset],
            separate_passes: Vec::new(),
            total_passes: 0,
            executable_passes: 0,
        };
        assert_eq!(pass_profile_pf(&bundle, &brow_pass(4)), 100);
        assert_eq!(pass_profile_pf(&bundle, &brow_pass(5)), 117);
        let undeclared = OwnedSuitBundle {
            presets: vec![OwnedSuitPreset {
                id: "MU00000001".into(),
                passes: vec![brow_pass(4), brow_pass(5)],
                brow_right_orders: Vec::new(),
            }],
            ..bundle
        };
        assert_eq!(pass_profile_pf(&undeclared, &brow_pass(5)), 100);
        assert_eq!(row_profile(117).unwrap().mask_semantic, "EyeBrowMaskType=5");
    }

    #[test]
    fn an_explicit_preset_keeps_other_rows_when_one_material_is_missing() {
        let root = temp_material_root();
        // The runtime config root decides whether `IsLeftEyeBrow` is known.
        let side_rows = usize::from(
            !load_owned_suit_bundle()
                .unwrap()
                .presets[0]
                .brow_right_orders
                .is_empty(),
        );
        // The default look is unchanged when every material resolves.
        let ok_frame = frame();
        let ok_points = points();
        let ok_mask = vec![255u8; ok_frame.pixel_count()];
        let default_ok = build_pf90033_owned_suit_passes_at(
            &root.0,
            7,
            &ok_frame,
            &ok_points,
            Some(&ok_mask),
            &BTreeMap::from([("pc:90033".to_string(), 0.8f32)]),
        )
        .unwrap();
        assert_eq!(default_ok.passes.len(), 5 + side_rows);
        assert!(default_ok.refusals.is_empty() && default_ok.skipped.is_empty());
        std::fs::remove_file(root.0.join("Makeups/Suit/MU00000001/Eyelash/jmz.png")).unwrap();
        let frame = frame();
        let points = points();
        let face_mask = vec![255u8; frame.pixel_count()];
        // The default look still fails as a whole: no partial output by surprise.
        let default = BTreeMap::from([("pc:90033".to_string(), 0.8f32)]);
        assert_eq!(
            build_pf90033_owned_suit_passes_at(
                &root.0,
                7,
                &frame,
                &points,
                Some(&face_mask),
                &default,
            )
            .err(),
            Some(Refusal::MissingInput(PF90033_MATERIAL_MISSING))
        );
        // An explicit preset keeps the four resolved rows and names the refused one.
        let extra = BTreeMap::from([
            ("pc:90033".to_string(), 0.8f32),
            (SUIT_PRESET_KEY.to_string(), 1.0f32),
        ]);
        let build = build_pf90033_owned_suit_passes_at(
            &root.0,
            7,
            &frame,
            &points,
            Some(&face_mask),
            &extra,
        )
        .unwrap();
        assert_eq!(build.passes.len(), 4 + side_rows);
        assert_eq!(build.refusals.len(), 1);
        assert_eq!(build.refusals[0].preset_id, "MU00000001");
        assert_eq!(build.refusals[0].order, 10);
        assert_eq!(build.refusals[0].effect, "SymEyeLashImageMakeup");
        assert_eq!(
            build.refusals[0].cause,
            Refusal::MissingInput(PF90033_MATERIAL_MISSING)
        );
        assert!(build.refusals[0].label().contains("MU00000001#10"));
        // Every MU1 declaration that is not selected is disclosed.
        let mut expected_skipped = vec![2, 3, 7, 8, 9, 11];
        if side_rows == 0 {
            expected_skipped.insert(2, 5);
        }
        assert_eq!(
            build.skipped.iter().map(|row| row.order).collect::<Vec<_>>(),
            expected_skipped
        );
        assert!(build.skipped.iter().all(|row| row.reason == "one-per-family"));
        assert!(build.skipped[0].label().contains("Bronzer#2"));
    }

    #[test]
    fn suit_material_path_stays_inside_the_asset_root() {
        let root = temp_material_root();
        assert_eq!(
            suit_material_path(&root.0, "../outside.png").unwrap_err(),
            Refusal::ValueOutOfRange(PF90033_MATERIAL_PATH)
        );
        assert_eq!(
            suit_material_path(&root.0, "C:/outside.png").unwrap_err(),
            Refusal::ValueOutOfRange(PF90033_MATERIAL_PATH)
        );
        assert_eq!(
            suit_material_path(&root.0, "Makeups/Suit/MU00000001/Bronzer/missing.png")
                .unwrap_err(),
            Refusal::MissingInput(PF90033_MATERIAL_MISSING)
        );
        assert!(
            suit_material_path(&root.0, "Makeups/Suit/MU00000001/Bronzer/xr.png").is_ok()
        );
        assert!(
            suit_material_path(
                &root.0,
                "Resources/effect/config/Makeups/Suit/MU00000001/Bronzer/xr.png"
            )
            .is_ok(),
            "preset-relative prefix must resolve under the config root"
        );
    }
}
