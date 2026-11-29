//! CPU reference implementations for the pending detail controls that the
//! document already stores but the render pipeline does not yet run:
//!
//! | control | stored as | reference here |
//! |---|---|---|
//! | AI denoise | `extra["AIDenoiseAmount"]`, `0..=100` | [`apply_classical_edge_denoise_rgba_f32`] |
//! | Retouch blemish | `extra["BlemishRemovalAmount"]` + [`crate::RetouchFace`] | [`apply_retouch_blemish_heal_rgba_f32`] |
//! | Surface noise | `extra["SurfaceSmoothnessAmount"]`, `0..=100` | [`apply_surface_smooth_rgba_f32`] |
//! | Lens blur | `extra["aurora:LensBlurAmount"]` and its `FocusNear` / `FocusFar` / `Boost` / `Bokeh` siblings | [`apply_lens_blur_rgba_f32`] |
//!
//! # Attribution — read this before shipping the denoise path
//!
//! Everything in this module is a **classical, deterministic CPU reference
//! algorithm**. It is deliberately *not* neural-network inference:
//!
//! * no ONNX model is loaded, no tensor is evaluated and there is no ML
//!   provider in the call path;
//! * [`apply_classical_edge_denoise_rgba_f32`] reports
//!   [`DenoiseProvenance::ClassicalReference`], whose
//!   [`DenoiseProvenance::is_neural`] is `false`;
//! * the real AI denoise path is [`crate::ai_denoise`] plus a caller-supplied
//!   ONNX provider. The two paths must not be conflated in UI, reports,
//!   presets, benchmark labels or receipts.
//!
//! These kernels exist so the pending controls have a reproducible "real CPU"
//! result to compare against, to exercise the document/render plumbing, and to
//! serve as a fallback on hosts without the model. A future GPU/model path
//! should produce the same *shape* of adjustment, not be bit-identical to it.
//!
//! # Conventions
//!
//! * Pixels are interleaved `RGBA` `f32` in the engine's working space, row
//!   major, `len == width * height * 4`. Alpha is never modified.
//! * Amounts use the UI/C1 `0..=100` scale. `0` is an exact no-op: the
//!   functions return without reading or writing a single pixel.
//! * The optional [`TileRegion`] is the **write region**. Filters read the
//!   full buffer passed to the call and clamp at the image border. Tile-by-tile
//!   evaluation is bit-identical to one full-image call *provided every tile
//!   sees pristine source pixels in its halo*: pass a fresh source copy per
//!   tile, or an unwritten source plane that is not the destination. Reusing
//!   one mutable buffer for sequential tiles lets an earlier tile's writes leak
//!   into a later tile's halo. If a caller holds only a cropped tile buffer it
//!   must supply the halo documented on the parameter type and translate the
//!   tile. Some stages build full-frame intermediate planes (blur, guided
//!   filter) even for a tile; the tile constrains writes, never reads.
//! * Arithmetic is scalar `f32` (accumulated in `f64` where cancellation
//!   matters), with no atomics or unordered reductions, so repeated runs and
//!   tile splits are deterministic on a given build.
//! * Depth for lens blur is a normalized plane (`0` = near, `1` = far). When
//!   the caller has no depth map the implementation uses a documented radial
//!   geometric preview proxy; that proxy is *not* AI depth estimation.

use rayon::prelude::*;

use crate::AdjustmentSet;

/// Algorithm id for the classical edge-preserving denoise baseline.
pub const CLASSICAL_EDGE_DENOISE_ALGORITHM: &str =
    "classical.edge-preserving.bilateral-nlm.multiscale.cpu.v1";
/// Algorithm id for the frequency-separation blemish heal.
pub const RETOUCH_BLEMISH_HEAL_ALGORITHM: &str =
    "classical.frequency-separation.local-mean-variance.cpu.v1";
/// Algorithm id for the edge-aware surface smoothing.
pub const SURFACE_SMOOTH_ALGORITHM: &str = "classical.guided-filter.edge-aware.cpu.v1";
/// Algorithm id for the depth-of-field lens blur.
pub const LENS_BLUR_ALGORITHM: &str = "classical.dof.variable-box-shaped-bokeh.cpu.v1";

/// Where the pixels of a denoise pass came from.
///
/// This type exists to make the attribution impossible to lose: a caller that
/// renders `AIDenoiseAmount` through this module must report
/// [`DenoiseProvenance::ClassicalReference`], never "AI"/"neural".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenoiseProvenance {
    /// Bilateral + non-local-means multi-scale reference baseline implemented
    /// in this file. Deterministic, classical, not trained.
    ClassicalReference,
    /// A real model/provider ran. This module never produces this value; it is
    /// reserved for the [`crate::ai_denoise`] + ONNX path.
    NeuralInference,
}

impl DenoiseProvenance {
    /// `false` for [`Self::ClassicalReference`], `true` for
    /// [`Self::NeuralInference`]. UI/receipts should branch on this rather than
    /// on a string.
    pub const fn is_neural(self) -> bool {
        matches!(self, Self::NeuralInference)
    }

    /// Stable report label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::ClassicalReference => "classical-cpu-reference",
            Self::NeuralInference => "neural-inference",
        }
    }
}

/// Algorithm attribution carried by the denoise baseline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenoiseAttribution {
    pub algorithm_id: &'static str,
    pub provenance: DenoiseProvenance,
    pub uses_neural_network: bool,
}

/// The attribution every call to [`apply_classical_edge_denoise_rgba_f32`]
/// returns. Kept as a constant so tests and receipts can compare it.
pub const CLASSICAL_EDGE_DENOISE_ATTRIBUTION: DenoiseAttribution = DenoiseAttribution {
    algorithm_id: CLASSICAL_EDGE_DENOISE_ALGORITHM,
    provenance: DenoiseProvenance::ClassicalReference,
    uses_neural_network: false,
};

/// Axis-aligned pixel rectangle. Copies the semantics the rest of the engine
/// uses (`x`, `y`, `width`, `height` in pixels) without introducing a public
/// dependency on the still-unwired `tile_scheduler` module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileRegion {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl TileRegion {
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub const fn full(width: u32, height: u32) -> Self {
        Self::new(0, 0, width, height)
    }

    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }

    pub const fn right(self) -> u32 {
        self.x.saturating_add(self.width)
    }

    pub const fn bottom(self) -> u32 {
        self.y.saturating_add(self.height)
    }

    /// Intersects with the image, returning `None` when nothing is left to
    /// write. Overhanging tiles are clipped rather than rejected.
    pub fn clamp_to(self, width: usize, height: usize) -> Option<Self> {
        let iw = u32::try_from(width).unwrap_or(u32::MAX);
        let ih = u32::try_from(height).unwrap_or(u32::MAX);
        let x0 = self.x.min(iw);
        let y0 = self.y.min(ih);
        let x1 = self.x.saturating_add(self.width).min(iw);
        let y1 = self.y.saturating_add(self.height).min(ih);
        if x1 <= x0 || y1 <= y0 {
            None
        } else {
            Some(Self::new(x0, y0, x1 - x0, y1 - y0))
        }
    }

    pub fn pixel_count(self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }
}

/// Result of a non-denoise pending effect.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EffectOutcome {
    /// `false` means the neutral fast path returned without touching the
    /// buffer (or the request was rejected as malformed).
    pub applied: bool,
    pub pixels_written: u64,
    /// Normalized strength actually used, `0.0..=1.0`.
    pub effective_strength: f32,
}

impl EffectOutcome {
    pub const fn skipped() -> Self {
        Self {
            applied: false,
            pixels_written: 0,
            effective_strength: 0.0,
        }
    }

    fn applied(pixels_written: u64, effective_strength: f32) -> Self {
        Self {
            applied: true,
            pixels_written,
            effective_strength,
        }
    }
}

/// Result of [`apply_classical_edge_denoise_rgba_f32`], with attribution kept
/// attached to the pixels that were produced.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DenoiseOutcome {
    pub applied: bool,
    pub pixels_written: u64,
    pub effective_strength: f32,
    pub attribution: DenoiseAttribution,
}

impl DenoiseOutcome {
    fn skipped() -> Self {
        Self {
            applied: false,
            pixels_written: 0,
            effective_strength: 0.0,
            attribution: CLASSICAL_EDGE_DENOISE_ATTRIBUTION,
        }
    }

    pub const fn provenance(&self) -> DenoiseProvenance {
        self.attribution.provenance
    }

    /// Shorthand for `self.provenance().is_neural()`; `false` for every result
    /// this module can produce.
    pub const fn is_neural(&self) -> bool {
        self.attribution.provenance.is_neural()
    }
}

// ───────────────────────────── Parameter sets ─────────────────────────────

/// Parameters for the classical edge-preserving denoise baseline.
///
/// `amount` is `AIDenoiseAmount` (`0..=100`, default `0`). `detail` and
/// `chroma` reuse the noise-reduction sliders (`NoiseDetailsAmount`,
/// `ColorNoiseReductionAmount`, both `0..=100`, default `50`) as guidance for
/// how much texture and chroma noise to preserve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClassicalDenoiseParams {
    /// UI amount, `0..=100`. `0` is neutral (exact no-op).
    pub amount: f32,
    /// Detail retention, `0..=100`; higher keeps more fine texture.
    pub detail: f32,
    /// Chroma correction, `0..=100`; higher removes more colour noise.
    pub chroma: f32,
    /// Optional fine bilateral radius in pixels. Auto when `None`.
    pub radius_px: Option<f32>,
    /// Optional NLM search radius, clamped to `1..=2`. Auto when `None`.
    pub search_radius_px: Option<usize>,
    /// Enables the non-local-means stage (default on).
    pub enable_nlm: bool,
}

impl Default for ClassicalDenoiseParams {
    fn default() -> Self {
        Self {
            amount: 0.0,
            detail: 50.0,
            chroma: 50.0,
            radius_px: None,
            search_radius_px: None,
            enable_nlm: true,
        }
    }
}

impl ClassicalDenoiseParams {
    /// Reads the persisted C1/aurora keys. `AIDenoiseAmount` absent means the
    /// C1 default of `0`, which is the neutral no-op.
    pub fn from_adjustments(adjust: &AdjustmentSet) -> Self {
        Self {
            amount: adjust.extra.get("AIDenoiseAmount").copied().unwrap_or(0.0),
            detail: adjust.noise_reduction.details,
            chroma: adjust.noise_reduction.color,
            ..Self::default()
        }
    }

    pub fn normalized_amount(&self) -> f32 {
        unit_amount(self.amount)
    }

    pub fn is_neutral(&self) -> bool {
        self.normalized_amount() <= 0.0
    }

    /// Total source halo a cropped-tile caller must keep around the tile.
    pub fn required_halo_px(&self) -> u32 {
        let a = self.normalized_amount();
        let fine = self
            .radius_px
            .map(|v| v.round().clamp(1.0, 6.0) as u32)
            .unwrap_or_else(|| (1.0 + 3.0 * a).round().clamp(1.0, 4.0) as u32);
        let coarse = (fine * 2 + 1).min(10);
        let search = self.search_radius_px.unwrap_or(1).clamp(1, 2) as u32;
        coarse.max(fine) + search + 1
    }
}

/// Parameters for the retouch blemish heal.
///
/// The amount comes from `BlemishRemovalAmount` (`0..=100`, default `0`);
/// `impact` is the retouch layer's `ZOPACITY` (`0..=100`, default `100`);
/// `face` is the normalized `[x, y, w, h]` rectangle from [`crate::RetouchFace`]
/// and only its long side is used to size the heal radius.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RetouchBlemishParams {
    /// `BlemishRemovalAmount`, `0..=100`. `0` is neutral.
    pub amount: f32,
    /// `ZOPACITY`, `0..=100`; the engine default is `100`.
    pub impact: f32,
    /// Normalized face rectangle `[x, y, w, h]` in the oriented, uncropped
    /// image. Zero means "no face"; a frame-relative radius is used instead.
    pub face: [f32; 4],
    /// Optional heal radius in pixels (fine scale). Auto when `None`.
    pub radius_px: Option<f32>,
}

impl Default for RetouchBlemishParams {
    fn default() -> Self {
        Self {
            amount: 0.0,
            impact: 100.0,
            face: [0.0; 4],
            radius_px: None,
        }
    }
}

impl RetouchBlemishParams {
    /// Reads `BlemishRemovalAmount` plus the first retouch face's opacity and
    /// rectangle. C1 stores one `ZRETOUCHINGLAYER` row per face, so the caller
    /// may also build one parameter set per face from [`crate::RetouchFace`].
    pub fn from_adjustments(adjust: &AdjustmentSet) -> Self {
        let first = adjust.retouch.first();
        Self {
            amount: adjust
                .extra
                .get("BlemishRemovalAmount")
                .copied()
                .unwrap_or(0.0),
            impact: first.map(|f| f.impact).unwrap_or(100.0),
            face: first.map(|f| f.face).unwrap_or([0.0; 4]),
            ..Self::default()
        }
    }

    /// Builds the parameters for one parsed retouch row.
    pub fn from_retouch_face(face: &crate::RetouchFace, amount: f32) -> Self {
        Self {
            amount,
            impact: face.impact,
            face: face.face,
            ..Self::default()
        }
    }

    pub fn normalized_strength(&self) -> f32 {
        unit_amount(self.amount) * unit_amount(self.impact)
    }

    pub fn is_neutral(&self) -> bool {
        self.normalized_strength() <= 0.0
    }

    /// Heal radius in pixels after applying the face/frame heuristic.
    pub fn heal_radius_px(&self, width: usize, height: usize) -> f32 {
        if let Some(r) = self.radius_px.filter(|r| r.is_finite()) {
            return r.clamp(1.0, 64.0);
        }
        let face_w = self.face[2].abs() * width as f32;
        let face_h = self.face[3].abs() * height as f32;
        let face_long = face_w.max(face_h);
        if face_long > 0.0 {
            (face_long * 0.018).clamp(2.0, 40.0)
        } else {
            ((width.min(height) as f32) * 0.006).clamp(2.0, 24.0)
        }
    }

    pub fn required_halo_px(&self, width: usize, height: usize) -> u32 {
        let fine = self.heal_radius_px(width, height);
        let coarse = (fine * 1.75).max(fine + 2.0).clamp(2.0, 64.0);
        coarse.ceil() as u32 + 1
    }
}

/// Parameters for edge-aware surface smoothing.
///
/// `amount` is `SurfaceSmoothnessAmount` (`0..=100`, C1 default `0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceSmoothParams {
    /// `SurfaceSmoothnessAmount`, `0..=100`. `0` is neutral.
    pub amount: f32,
    /// Optional guided-filter radius in pixels. Auto when `None`.
    pub radius_px: Option<f32>,
}

impl Default for SurfaceSmoothParams {
    fn default() -> Self {
        Self {
            amount: 0.0,
            radius_px: None,
        }
    }
}

impl SurfaceSmoothParams {
    pub fn from_adjustments(adjust: &AdjustmentSet) -> Self {
        Self {
            amount: adjust
                .extra
                .get("SurfaceSmoothnessAmount")
                .copied()
                .unwrap_or(0.0),
            ..Self::default()
        }
    }

    pub fn normalized_amount(&self) -> f32 {
        unit_amount(self.amount)
    }

    pub fn is_neutral(&self) -> bool {
        self.normalized_amount() <= 0.0
    }

    pub fn radius_px(&self) -> usize {
        self.radius_px
            .filter(|r| r.is_finite())
            .map(|r| r.round().clamp(1.0, 32.0) as usize)
            .unwrap_or_else(|| {
                (1.0 + 6.0 * self.normalized_amount())
                    .round()
                    .clamp(1.0, 16.0) as usize
            })
    }

    pub fn required_halo_px(&self) -> u32 {
        self.radius_px().min(32) as u32 * 2 + 1
    }
}

/// Aperture shape for out-of-focus highlights.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BokehShape {
    #[default]
    Circle,
    Bubble,
    FiveBlade,
    Ring,
    CatEye,
}

impl BokehShape {
    pub const ALL: [Self; 5] = [
        Self::Circle,
        Self::Bubble,
        Self::FiveBlade,
        Self::Ring,
        Self::CatEye,
    ];

    /// Maps the UI index (`aurora:LensBlurBokeh`, `0..=4`) to a shape.
    pub fn from_index(index: usize) -> Self {
        Self::ALL.get(index).copied().unwrap_or(Self::Circle)
    }

    pub fn index(self) -> usize {
        match self {
            Self::Circle => 0,
            Self::Bubble => 1,
            Self::FiveBlade => 2,
            Self::Ring => 3,
            Self::CatEye => 4,
        }
    }
}

/// Parameters for lens blur.
///
/// `amount` is `aurora:LensBlurAmount`; the focus range uses
/// `aurora:LensBlurFocusNear` (default `0`) and `aurora:LensBlurFocusFar`
/// (default `100`) in the same `0..=100` depth scale as the optional depth
/// plane passed to the function. `highlight_boost` is
/// `aurora:LensBlurBoost`, and `bokeh` is `aurora:LensBlurBokeh`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LensBlurParams {
    /// `aurora:LensBlurAmount`, `0..=100`. `0` is neutral.
    pub amount: f32,
    /// Near edge of the in-focus depth band, `0..=100` (`0` = nearest).
    pub focus_near: f32,
    /// Far edge of the in-focus depth band, `0..=100` (`100` = farthest).
    pub focus_far: f32,
    /// `aurora:LensBlurBoost`, `0..=100`.
    pub highlight_boost: f32,
    pub bokeh: BokehShape,
    /// Optional maximum circle-of-confusion radius in pixels. Auto when `None`
    /// (`0.8%` of the long side, clamped to `2..=48`).
    pub max_radius_px: Option<f32>,
}

impl Default for LensBlurParams {
    fn default() -> Self {
        Self {
            amount: 0.0,
            focus_near: 0.0,
            focus_far: 100.0,
            highlight_boost: 0.0,
            bokeh: BokehShape::Circle,
            max_radius_px: None,
        }
    }
}

impl LensBlurParams {
    pub fn from_adjustments(adjust: &AdjustmentSet) -> Self {
        let value = |key: &str, default: f32| {
            adjust
                .extra
                .get(key)
                .copied()
                .filter(|v| v.is_finite())
                .unwrap_or(default)
        };
        Self {
            amount: value("aurora:LensBlurAmount", 0.0),
            focus_near: value("aurora:LensBlurFocusNear", 0.0),
            focus_far: value("aurora:LensBlurFocusFar", 100.0),
            highlight_boost: value("aurora:LensBlurBoost", 0.0),
            bokeh: BokehShape::from_index(value("aurora:LensBlurBokeh", 0.0).max(0.0) as usize),
            max_radius_px: None,
        }
    }

    pub fn normalized_amount(&self) -> f32 {
        unit_amount(self.amount)
    }

    pub fn is_neutral(&self) -> bool {
        self.normalized_amount() <= 0.0
    }

    pub fn max_radius_px(&self, width: usize, height: usize) -> f32 {
        if let Some(r) = self.max_radius_px.filter(|r| r.is_finite()) {
            return r.clamp(0.5, 128.0);
        }
        (width.max(height) as f32 * 0.008).clamp(2.0, 48.0)
    }

    pub fn required_halo_px(&self, width: usize, height: usize) -> u32 {
        self.max_radius_px(width, height).ceil() as u32 + 2
    }
}

// ───────────────────────────── Shared helpers ─────────────────────────────

#[inline]
fn finite_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() { value } else { fallback }
}

#[inline]
fn unit_amount(value: f32) -> f32 {
    (finite_or(value, 0.0) / 100.0).clamp(0.0, 1.0)
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Below this many pixels a Rayon dispatch costs more than the work it saves.
/// That covers thumbnails and small preview tiles; larger planes keep the
/// parallel path. The threshold is only a scheduling choice and never changes
/// the arithmetic (each element is still processed in index order).
const PARALLEL_MIN_PIXELS: usize = 64 * 1024;

fn for_each_index_mut<F>(data: &mut [f32], f: F)
where
    F: Fn(usize, &mut f32) + Send + Sync,
{
    if data.len() >= PARALLEL_MIN_PIXELS {
        data.par_iter_mut().enumerate().for_each(|(i, v)| f(i, v));
    } else {
        data.iter_mut().enumerate().for_each(|(i, v)| f(i, v));
    }
}

fn for_each_index_mut2<F>(a: &mut [f32], b: &mut [f32], f: F)
where
    F: Fn(usize, &mut f32, &mut f32) + Send + Sync,
{
    debug_assert_eq!(a.len(), b.len());
    if a.len() >= PARALLEL_MIN_PIXELS {
        a.par_iter_mut()
            .zip(b.par_iter_mut())
            .enumerate()
            .for_each(|(i, (x, y))| f(i, x, y));
    } else {
        a.iter_mut()
            .zip(b.iter_mut())
            .enumerate()
            .for_each(|(i, (x, y))| f(i, x, y));
    }
}

#[allow(clippy::manual_is_multiple_of)] // keep MSRV below the 1.87 helper
fn for_each_row_mut<F>(data: &mut [f32], width: usize, f: F)
where
    F: Fn(usize, &mut [f32]) + Send + Sync,
{
    debug_assert!(width > 0 && data.len() % width == 0);
    if data.len() >= PARALLEL_MIN_PIXELS {
        data.par_chunks_mut(width)
            .enumerate()
            .for_each(|(i, v)| f(i, v));
    } else {
        data.chunks_mut(width)
            .enumerate()
            .for_each(|(i, v)| f(i, v));
    }
}

#[inline]
fn rgba_len(width: usize, height: usize) -> Option<usize> {
    width.checked_mul(height)?.checked_mul(4)
}

fn valid_rgba(rgba: &[f32], width: usize, height: usize) -> bool {
    width > 0 && height > 0 && rgba_len(width, height) == Some(rgba.len())
}

fn resolve_tile(tile: Option<TileRegion>, width: usize, height: usize) -> Option<TileRegion> {
    let full = TileRegion::full(
        u32::try_from(width).unwrap_or(u32::MAX),
        u32::try_from(height).unwrap_or(u32::MAX),
    );
    tile.unwrap_or(full).clamp_to(width, height)
}

#[inline]
fn luma_of(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

#[inline]
fn rgb_to_ycbcr(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let y = luma_of(r, g, b);
    (y, (b - y) * 0.538_909_1, (r - y) * 0.635_001_1)
}

#[inline]
fn ycbcr_to_rgb(y: f32, cb: f32, cr: f32) -> [f32; 3] {
    let r = y + 1.5748 * cr;
    let b = y + 1.8556 * cb;
    let g = (y - 0.2126 * r - 0.0722 * b) / 0.7152;
    [r, g, b]
}

fn luma_plane(rgba: &[f32], width: usize, height: usize) -> Vec<f32> {
    let n = width * height;
    let mut out = vec![0.0f32; n];
    for_each_index_mut(&mut out, |i, value| {
        let p = i * 4;
        *value = luma_of(rgba[p], rgba[p + 1], rgba[p + 2]);
    });
    out
}

fn ycbcr_planes(rgba: &[f32], width: usize, height: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = width * height;
    let mut y = vec![0.0f32; n];
    let mut cb = vec![0.0f32; n];
    let mut cr = vec![0.0f32; n];
    y.par_iter_mut()
        .zip(cb.par_iter_mut())
        .zip(cr.par_iter_mut())
        .enumerate()
        .for_each(|(i, ((yv, cbv), crv))| {
            let p = i * 4;
            let (yy, ccb, ccr) = rgb_to_ycbcr(rgba[p], rgba[p + 1], rgba[p + 2]);
            *yv = yy;
            *cbv = ccb;
            *crv = ccr;
        });
    (y, cb, cr)
}

/// Separable box blur with replicated edges. Sizes are small (guided filters
/// use at most a 32 px radius), so a straightforward `f64` accumulator keeps
/// the result deterministic without drift.
fn box_blur_plane(src: &[f32], width: usize, height: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || width == 0 || height == 0 || src.len() != width * height {
        return src.to_vec();
    }
    let horizontal = box_blur_rows(src, width, height, radius);
    let transposed = transpose_plane(&horizontal, width, height);
    let transposed = box_blur_rows(&transposed, height, width, radius);
    transpose_plane(&transposed, height, width)
}

fn box_blur_rows(src: &[f32], width: usize, height: usize, radius: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; width * height];
    let r = radius as isize;
    let window = (2 * radius + 1) as f64;
    for_each_row_mut(&mut out, width, |y, row| {
        let line = &src[y * width..(y + 1) * width];
        let mut sum = 0.0f64;
        for k in -r..=r {
            let x = k.clamp(0, width as isize - 1) as usize;
            sum += f64::from(line[x]);
        }
        row[0] = (sum / window) as f32;
        for (x, cell) in row.iter_mut().enumerate().skip(1) {
            let add = (x as isize + r).min(width as isize - 1) as usize;
            let rem = (x as isize - r - 1).max(0) as usize;
            sum += f64::from(line[add]) - f64::from(line[rem]);
            *cell = (sum / window) as f32;
        }
    });
    out
}

fn transpose_plane(src: &[f32], width: usize, height: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; width * height];
    for_each_row_mut(&mut out, height, |x, column| {
        for y in 0..height {
            column[y] = src[y * width + x];
        }
    });
    out
}

/// Three-pass box blur, a standard fast Gaussian approximation used by the
/// frequency-separation heal and the surface smoother. The passed radius is
/// the approximate Gaussian sigma in pixels.
fn gaussian_blur_plane(src: &[f32], width: usize, height: usize, radius: f32) -> Vec<f32> {
    if width == 0 || height == 0 || src.len() != width * height {
        return src.to_vec();
    }
    let r = if radius.is_finite() {
        radius.max(0.0).round() as usize
    } else {
        0
    };
    if r == 0 {
        return src.to_vec();
    }
    let mut out = src.to_vec();
    for _ in 0..3 {
        out = box_blur_plane(&out, width, height, r);
    }
    out
}

// ───────────────────────────── Denoise ─────────────────────────────

/// Deterministic classical edge-preserving denoise baseline (bilateral +
/// non-local means, two spatial scales).
///
/// This is **not** AI denoise. It returns
/// [`DenoiseProvenance::ClassicalReference`]; see the module documentation.
/// `amount == 0` (including NaN/negative, which normalize to `0`) returns
/// [`DenoiseOutcome::skipped`] without touching `rgba`.
pub fn apply_classical_edge_denoise_rgba_f32(
    rgba: &mut [f32],
    width: usize,
    height: usize,
    params: ClassicalDenoiseParams,
    tile: Option<TileRegion>,
) -> DenoiseOutcome {
    if !valid_rgba(rgba, width, height) {
        return DenoiseOutcome::skipped();
    }
    if params.is_neutral() {
        return DenoiseOutcome::skipped();
    }
    let Some(tile) = resolve_tile(tile, width, height) else {
        return DenoiseOutcome::skipped();
    };
    let a = params.normalized_amount();
    let detail = unit_amount(params.detail);
    let chroma = unit_amount(params.chroma);

    let source = rgba.to_vec();
    let (y, cb, cr) = ycbcr_planes(&source, width, height);

    let fine_radius = params
        .radius_px
        .filter(|r| r.is_finite())
        .map(|r| r.round().clamp(1.0, 6.0) as usize)
        .unwrap_or_else(|| (1.0 + 3.0 * a).round().clamp(1.0, 4.0) as usize);
    let coarse_radius = (fine_radius * 2 + 1).min(10);
    let search_radius = params.search_radius_px.unwrap_or(1).clamp(1, 2);

    // Higher detail => tighter range term => more texture retained.
    let sigma_r_y = ((0.010 + 0.120 * a) * (1.0 - 0.65 * detail)).max(0.002);
    let sigma_r_c = (sigma_r_y * 1.8).max(0.004);
    let sigma_s_fine = (0.6 + 0.5 * fine_radius as f32).max(0.6);
    let sigma_s_coarse = (0.9 + 0.65 * coarse_radius as f32).max(1.0);

    let (fine_y, fine_cb, fine_cr) = bilateral_ycbcr(
        &y,
        &cb,
        &cr,
        width,
        height,
        fine_radius,
        sigma_s_fine,
        sigma_r_y,
        sigma_r_c,
        tile,
    );
    let (coarse_y, coarse_cb, coarse_cr) = bilateral_ycbcr(
        &y,
        &cb,
        &cr,
        width,
        height,
        coarse_radius,
        sigma_s_coarse,
        sigma_r_y * 1.15,
        sigma_r_c * 1.15,
        tile,
    );

    let h_nlm = (0.020 + 0.160 * a * (1.0 - 0.45 * detail)).max(0.006);
    let noise_var = (sigma_r_y * 0.75).powi(2);
    let (nlm_y, nlm_cb, nlm_cr) = if params.enable_nlm {
        non_local_means_ycbcr(
            &y,
            &cb,
            &cr,
            width,
            height,
            search_radius,
            1,
            h_nlm,
            noise_var,
            tile,
        )
    } else {
        (fine_y.clone(), fine_cb.clone(), fine_cr.clone())
    };

    let x0 = tile.x as usize;
    let y0 = tile.y as usize;
    let x1 = tile.right() as usize;
    let y1 = tile.bottom() as usize;
    let coarse_mix = 0.35 * a;
    let nlm_mix = if params.enable_nlm {
        0.20 + 0.40 * a
    } else {
        0.0
    };
    let chroma_mix = 0.5 + 0.5 * chroma;

    for py in y0..y1 {
        for px in x0..x1 {
            let i = py * width + px;
            let base_y = fine_y[i] + (coarse_y[i] - fine_y[i]) * coarse_mix;
            let base_cb = fine_cb[i] + (coarse_cb[i] - fine_cb[i]) * coarse_mix;
            let base_cr = fine_cr[i] + (coarse_cr[i] - fine_cr[i]) * coarse_mix;
            let filtered_y = base_y + (nlm_y[i] - base_y) * nlm_mix;
            let filtered_cb = base_cb + (nlm_cb[i] - base_cb) * nlm_mix;
            let filtered_cr = base_cr + (nlm_cr[i] - base_cr) * nlm_mix;

            let out_y = y[i] + (filtered_y - y[i]) * a;
            let out_cb = cb[i] + (filtered_cb - cb[i]) * (a * chroma_mix);
            let out_cr = cr[i] + (filtered_cr - cr[i]) * (a * chroma_mix);
            let [r, g, b] = ycbcr_to_rgb(out_y, out_cb, out_cr);
            let p = i * 4;
            // Write in a fixed channel order with no extra arithmetic so
            // tile splits are bit-identical to a single full-image pass.
            rgba[p] = r.max(0.0);
            rgba[p + 1] = g.max(0.0);
            rgba[p + 2] = b.max(0.0);
        }
    }

    DenoiseOutcome {
        applied: true,
        pixels_written: tile.pixel_count(),
        effective_strength: a,
        attribution: CLASSICAL_EDGE_DENOISE_ATTRIBUTION,
    }
}

#[allow(clippy::too_many_arguments)]
fn bilateral_ycbcr(
    y: &[f32],
    cb: &[f32],
    cr: &[f32],
    width: usize,
    height: usize,
    radius: usize,
    sigma_s: f32,
    sigma_r_y: f32,
    sigma_r_c: f32,
    tile: TileRegion,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = width * height;
    let side = 2 * radius + 1;
    let inv_2s = 1.0 / (2.0 * sigma_s.max(1e-4) * sigma_s.max(1e-4));
    let mut spatial = vec![0.0f32; side * side];
    for dy in 0..side {
        for dx in 0..side {
            let ox = dx as isize - radius as isize;
            let oy = dy as isize - radius as isize;
            let d2 = (ox * ox + oy * oy) as f32;
            spatial[dy * side + dx] = (-d2 * inv_2s).exp();
        }
    }
    let inv_2y = 1.0 / (2.0 * sigma_r_y.max(1e-4) * sigma_r_y.max(1e-4));
    let inv_2c = 1.0 / (2.0 * sigma_r_c.max(1e-4) * sigma_r_c.max(1e-4));

    let x0 = tile.x as usize;
    let y0 = tile.y as usize;
    let x1 = tile.right() as usize;
    let y1 = tile.bottom() as usize;

    let mut out_y = vec![0.0f32; n];
    let mut out_cb = vec![0.0f32; n];
    let mut out_cr = vec![0.0f32; n];
    let rows_y = out_y[y0 * width..y1 * width].par_chunks_mut(width);
    let rows_cb = out_cb[y0 * width..y1 * width].par_chunks_mut(width);
    let rows_cr = out_cr[y0 * width..y1 * width].par_chunks_mut(width);
    rows_y
        .zip(rows_cb)
        .zip(rows_cr)
        .enumerate()
        .for_each(|(ry, ((row_y, row_cb), row_cr))| {
            let py = y0 + ry;
            for px in x0..x1 {
                let center = py * width + px;
                let yc = y[center];
                let mut acc_y = 0.0f64;
                let mut acc_cb = 0.0f64;
                let mut acc_cr = 0.0f64;
                let mut sum_y = 0.0f64;
                let mut sum_c = 0.0f64;
                for dy in 0..side {
                    let sy = (py as isize + dy as isize - radius as isize)
                        .clamp(0, height as isize - 1) as usize;
                    let srow = sy * width;
                    let sp_row = &spatial[dy * side..dy * side + side];
                    for (dx, &ws) in sp_row.iter().enumerate() {
                        let sx = (px as isize + dx as isize - radius as isize)
                            .clamp(0, width as isize - 1) as usize;
                        let j = srow + sx;
                        let diff = y[j] - yc;
                        let wy = (-(diff * diff) * inv_2y).exp();
                        let wc = (-(diff * diff) * inv_2c).exp();
                        let wyw = ws * wy;
                        let wcw = ws * wc;
                        acc_y += f64::from(y[j] * wyw);
                        acc_cb += f64::from(cb[j] * wcw);
                        acc_cr += f64::from(cr[j] * wcw);
                        sum_y += f64::from(wyw);
                        sum_c += f64::from(wcw);
                    }
                }
                row_y[px] = if sum_y > 0.0 {
                    (acc_y / sum_y) as f32
                } else {
                    y[center]
                };
                if sum_c > 0.0 {
                    row_cb[px] = (acc_cb / sum_c) as f32;
                    row_cr[px] = (acc_cr / sum_c) as f32;
                } else {
                    row_cb[px] = cb[center];
                    row_cr[px] = cr[center];
                }
            }
        });
    (out_y, out_cb, out_cr)
}

#[allow(clippy::too_many_arguments)]
fn non_local_means_ycbcr(
    y: &[f32],
    cb: &[f32],
    cr: &[f32],
    width: usize,
    height: usize,
    search_radius: usize,
    patch_radius: usize,
    h: f32,
    noise_var: f32,
    tile: TileRegion,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = width * height;
    let patch_side = 2 * patch_radius + 1;
    let patch_count = patch_side * patch_side;
    let inv_patch = 1.0 / patch_count as f32;
    let mut offsets = Vec::with_capacity(patch_count);
    for oy in -(patch_radius as isize)..=patch_radius as isize {
        for ox in -(patch_radius as isize)..=patch_radius as isize {
            offsets.push((oy, ox));
        }
    }
    let search = search_radius as isize;
    let inv_h2 = 1.0 / (h.max(1e-5) * h.max(1e-5));
    let noise_floor = 2.0 * noise_var.max(0.0);

    let x0 = tile.x as usize;
    let y0 = tile.y as usize;
    let x1 = tile.right() as usize;
    let y1 = tile.bottom() as usize;

    let mut out_y = vec![0.0f32; n];
    let mut out_cb = vec![0.0f32; n];
    let mut out_cr = vec![0.0f32; n];
    let rows_y = out_y[y0 * width..y1 * width].par_chunks_mut(width);
    let rows_cb = out_cb[y0 * width..y1 * width].par_chunks_mut(width);
    let rows_cr = out_cr[y0 * width..y1 * width].par_chunks_mut(width);
    rows_y
        .zip(rows_cb)
        .zip(rows_cr)
        .enumerate()
        .for_each(|(ry, ((row_y, row_cb), row_cr))| {
            let py = y0 + ry;
            let mut center_patch = vec![0.0f32; patch_count];
            for px in x0..x1 {
                let center = py * width + px;
                for (k, &(oy, ox)) in offsets.iter().enumerate() {
                    let sy = (py as isize + oy).clamp(0, height as isize - 1) as usize;
                    let sx = (px as isize + ox).clamp(0, width as isize - 1) as usize;
                    center_patch[k] = y[sy * width + sx];
                }
                let mut acc_y = 0.0f64;
                let mut acc_cb = 0.0f64;
                let mut acc_cr = 0.0f64;
                let mut weight_sum = 0.0f64;
                for sy_off in -search..=search {
                    let sy = (py as isize + sy_off).clamp(0, height as isize - 1) as usize;
                    for sx_off in -search..=search {
                        let sx = (px as isize + sx_off).clamp(0, width as isize - 1) as usize;
                        let j = sy * width + sx;
                        let mut distance = 0.0f32;
                        for (k, &(oy, ox)) in offsets.iter().enumerate() {
                            let ny = (sy as isize + oy).clamp(0, height as isize - 1) as usize;
                            let nx = (sx as isize + ox).clamp(0, width as isize - 1) as usize;
                            let d = y[ny * width + nx] - center_patch[k];
                            distance += d * d;
                        }
                        distance *= inv_patch;
                        let excess = (distance - noise_floor).max(0.0);
                        let weight = (-excess * inv_h2).exp();
                        acc_y += f64::from(y[j] * weight);
                        acc_cb += f64::from(cb[j] * weight);
                        acc_cr += f64::from(cr[j] * weight);
                        weight_sum += f64::from(weight);
                    }
                }
                if weight_sum > 0.0 {
                    row_y[px] = (acc_y / weight_sum) as f32;
                    row_cb[px] = (acc_cb / weight_sum) as f32;
                    row_cr[px] = (acc_cr / weight_sum) as f32;
                } else {
                    row_y[px] = y[center];
                    row_cb[px] = cb[center];
                    row_cr[px] = cr[center];
                }
            }
        });
    (out_y, out_cb, out_cr)
}

// ───────────────────────────── Blemish heal ─────────────────────────────

/// Local frequency-separation blemish heal.
///
/// The low-frequency layer is compared with a much wider surround; a
/// local-mean/variance test decides which low-frequency bumps are blemishes,
/// and those bumps are replaced by the surround while the high-frequency
/// texture layer is retained (mildly attenuated inside the healed region).
/// Strong gradients suppress the correction so real edges are not painted
/// over. `mask` is an optional single-channel plane of `width * height`
/// weights (`0..=1`, row-major); `None` means "everywhere".
///
/// Neutral `amount`/`impact` is an exact no-op.
pub fn apply_retouch_blemish_heal_rgba_f32(
    rgba: &mut [f32],
    width: usize,
    height: usize,
    params: RetouchBlemishParams,
    mask: Option<&[f32]>,
    tile: Option<TileRegion>,
) -> EffectOutcome {
    if !valid_rgba(rgba, width, height) {
        return EffectOutcome::skipped();
    }
    if params.is_neutral() {
        return EffectOutcome::skipped();
    }
    let n = width * height;
    if mask.is_some_and(|mask| mask.len() != n) {
        return EffectOutcome::skipped();
    }
    let Some(tile) = resolve_tile(tile, width, height) else {
        return EffectOutcome::skipped();
    };
    let a = params.normalized_strength();
    let heal_radius = params.heal_radius_px(width, height);
    let fine_radius = (heal_radius * 0.35).clamp(1.0, 24.0);
    let coarse_radius = (heal_radius * 1.6).max(fine_radius + 2.0).clamp(2.0, 64.0);

    let source = rgba.to_vec();
    let luma = luma_plane(&source, width, height);
    let low = gaussian_blur_plane(&luma, width, height, fine_radius);
    let surround = gaussian_blur_plane(&low, width, height, coarse_radius);

    let mut high_freq_sq = vec![0.0f32; n];
    for_each_index_mut(&mut high_freq_sq, |i, value| {
        let hf = luma[i] - low[i];
        *value = hf * hf;
    });
    let hf_var = box_blur_plane(
        &high_freq_sq,
        width,
        height,
        fine_radius.round().max(1.0) as usize,
    );

    let mut gradient = vec![0.0f32; n];
    for_each_index_mut(&mut gradient, |i, value| {
        let x = i % width;
        let y = i / width;
        let left = low[y * width + x.saturating_sub(1)];
        let right = low[y * width + (x + 1).min(width - 1)];
        let up = low[y.saturating_sub(1) * width + x];
        let down = low[(y + 1).min(height - 1) * width + x];
        *value = 0.5 * ((right - left).abs() + (down - up).abs());
    });

    let z_low = (2.6 - 1.6 * a).clamp(0.8, 2.6);
    let mut heal = vec![0.0f32; n];
    for_each_index_mut(&mut heal, |i, value| {
        let sigma = hf_var[i].max(0.0).sqrt();
        let difference = low[i] - surround[i];
        // A blemish is a low-frequency bump, so its own curvature inflates a
        // local high-pass variance. Down-weight that estimate (it is meant to
        // measure skin texture, not the blemish) before testing the anomaly.
        let z = difference.abs() / (sigma * 0.30 + 0.003);
        let detected = smoothstep(z_low, z_low + 1.0, z);
        let edge_guard = 1.0 / (1.0 + (gradient[i] / 0.055).powi(2));
        let mask_value = mask.map_or(1.0, |m| m[i].clamp(0.0, 1.0));
        *value = (detected * edge_guard * mask_value * a).clamp(0.0, 1.0);
    });

    let x0 = tile.x as usize;
    let y0 = tile.y as usize;
    let x1 = tile.right() as usize;
    let y1 = tile.bottom() as usize;

    for channel in 0..3 {
        let mut plane = vec![0.0f32; n];
        for_each_index_mut(&mut plane, |i, value| {
            *value = source[i * 4 + channel];
        });
        let low_plane = gaussian_blur_plane(&plane, width, height, fine_radius);
        let surround_plane = gaussian_blur_plane(&low_plane, width, height, coarse_radius);
        for py in y0..y1 {
            for px in x0..x1 {
                let i = py * width + px;
                let h = heal[i];
                let high = plane[i] - low_plane[i];
                // Move the whole low-frequency bump to the surround, then put
                // back 30% of the high-frequency texture so pores survive a
                // full-strength heal. At h == 0 this is the source exactly.
                let value = plane[i] + (surround_plane[i] - plane[i]) * h + 0.30 * h * high;
                rgba[i * 4 + channel] = value.max(0.0);
            }
        }
    }

    EffectOutcome::applied(tile.pixel_count(), a)
}

// ───────────────────────────── Surface smoothing ─────────────────────────────

/// Edge-aware surface smoothing (guided filter on luma).
///
/// This is the classical CPU reference for `SurfaceSmoothnessAmount`. The
/// self-guided filter smooths flat skin-like areas while preserving edges;
/// the source is blended by the normalized amount. Neutral amount is an exact
/// no-op.
pub fn apply_surface_smooth_rgba_f32(
    rgba: &mut [f32],
    width: usize,
    height: usize,
    params: SurfaceSmoothParams,
    tile: Option<TileRegion>,
) -> EffectOutcome {
    if !valid_rgba(rgba, width, height) {
        return EffectOutcome::skipped();
    }
    if params.is_neutral() {
        return EffectOutcome::skipped();
    }
    let Some(tile) = resolve_tile(tile, width, height) else {
        return EffectOutcome::skipped();
    };
    let a = params.normalized_amount();
    let radius = params.radius_px();
    let eps = (0.012 + 0.088 * a).powi(2);

    let source = rgba.to_vec();
    let luma = luma_plane(&source, width, height);
    let x0 = tile.x as usize;
    let y0 = tile.y as usize;
    let x1 = tile.right() as usize;
    let y1 = tile.bottom() as usize;

    for channel in 0..3 {
        let mut plane = vec![0.0f32; width * height];
        for_each_index_mut(&mut plane, |i, value| {
            *value = source[i * 4 + channel];
        });
        let smooth = guided_filter_plane(&luma, &plane, width, height, radius, eps);
        for py in y0..y1 {
            for px in x0..x1 {
                let i = py * width + px;
                let value = (plane[i] + (smooth[i] - plane[i]) * a).max(0.0);
                rgba[i * 4 + channel] = value;
            }
        }
    }

    EffectOutcome::applied(tile.pixel_count(), a)
}

/// Self-guided filter (He et al.) with `guide` as the edge signal.
fn guided_filter_plane(
    guide: &[f32],
    channel: &[f32],
    width: usize,
    height: usize,
    radius: usize,
    eps: f32,
) -> Vec<f32> {
    let n = width * height;
    let mean_guide = box_blur_plane(guide, width, height, radius);
    let mean_channel = box_blur_plane(channel, width, height, radius);
    let mut guide_sq = vec![0.0f32; n];
    let mut guide_channel = vec![0.0f32; n];
    for_each_index_mut2(&mut guide_sq, &mut guide_channel, |i, sq, cross| {
        *sq = guide[i] * guide[i];
        *cross = guide[i] * channel[i];
    });
    let mean_guide_sq = box_blur_plane(&guide_sq, width, height, radius);
    let mean_cross = box_blur_plane(&guide_channel, width, height, radius);

    let mut a_plane = vec![0.0f32; n];
    let mut b_plane = vec![0.0f32; n];
    for_each_index_mut2(&mut a_plane, &mut b_plane, |i, av, bv| {
        let variance = (mean_guide_sq[i] - mean_guide[i] * mean_guide[i]).max(0.0);
        let covariance = mean_cross[i] - mean_guide[i] * mean_channel[i];
        let ai = covariance / (variance + eps.max(1e-8));
        *av = ai;
        *bv = mean_channel[i] - ai * mean_guide[i];
    });
    let mean_a = box_blur_plane(&a_plane, width, height, radius);
    let mean_b = box_blur_plane(&b_plane, width, height, radius);
    let mut out = vec![0.0f32; n];
    for_each_index_mut(&mut out, |i, value| {
        *value = mean_a[i] * guide[i] + mean_b[i];
    });
    out
}

// ───────────────────────────── Lens blur ─────────────────────────────

/// Depth-of-field lens blur with shaped highlight bokeh.
///
/// `depth` is an optional normalized plane (`0` = near, `1` = far). When it is
/// absent, a radial geometric proxy is used (centre `0`, corners `1`) — this
/// is a preview aid, **not** AI depth estimation. The focus band is
/// `[focus_near, focus_far]` in the same normalized depth scale; pixels
/// outside the band blur with a smooth transition, inside the band stay sharp.
///
/// The base defocus uses a variable-radius separable box stack (three passes,
/// an O(N) Gaussian approximation). `highlight_boost` adds an aperture-shaped
/// scatter pass for pixels brighter than the highlight threshold, which is
/// where the Circle/Bubble/FiveBlade/Ring/CatEye difference is visible.
///
/// Neutral amount is an exact no-op; a request whose focus band keeps the whole
/// tile sharp is also a no-op.
pub fn apply_lens_blur_rgba_f32(
    rgba: &mut [f32],
    width: usize,
    height: usize,
    params: LensBlurParams,
    depth: Option<&[f32]>,
    tile: Option<TileRegion>,
) -> EffectOutcome {
    if !valid_rgba(rgba, width, height) {
        return EffectOutcome::skipped();
    }
    if params.is_neutral() {
        return EffectOutcome::skipped();
    }
    let n = width * height;
    if depth.is_some_and(|depth| depth.len() != n) {
        return EffectOutcome::skipped();
    }
    let Some(tile) = resolve_tile(tile, width, height) else {
        return EffectOutcome::skipped();
    };

    let amount = params.normalized_amount();
    let max_radius = params.max_radius_px(width, height);
    let mut near = unit_amount(params.focus_near);
    let mut far = unit_amount(params.focus_far);
    if near > far {
        std::mem::swap(&mut near, &mut far);
    }
    let focus_center = 0.5 * (near + far);
    let focus_half = 0.5 * (far - near);
    let transition = 0.10f32;

    let fallback_depth = |x: usize, y: usize| -> f32 {
        let cx = (width as f32 - 1.0) * 0.5;
        let cy = (height as f32 - 1.0) * 0.5;
        let dx = (x as f32 - cx) / cx.max(1.0);
        let dy = (y as f32 - cy) / cy.max(1.0);
        (dx * dx + dy * dy).sqrt().clamp(0.0, 1.0)
    };

    let mut coc = vec![0.0f32; n];
    let mut tile_max_coc = 0.0f32;
    let x0 = tile.x as usize;
    let y0 = tile.y as usize;
    let x1 = tile.right() as usize;
    let y1 = tile.bottom() as usize;
    for py in 0..height {
        for px in 0..width {
            let i = py * width + px;
            let d = match depth {
                Some(plane) => finite_or(plane[i], 0.5).clamp(0.0, 1.0),
                None => fallback_depth(px, py),
            };
            let deviation = ((d - focus_center).abs() - focus_half).max(0.0);
            let t = smoothstep(0.0, transition, deviation);
            let radius = max_radius * amount * t;
            coc[i] = radius;
            if px >= x0 && px < x1 && py >= y0 && py < y1 {
                tile_max_coc = tile_max_coc.max(radius);
            }
        }
    }
    if tile_max_coc < 0.5 {
        return EffectOutcome::skipped();
    }

    let source = rgba.to_vec();
    let tw = x1 - x0;
    let th = y1 - y0;
    let mut tile_rgb = vec![[0.0f32; 3]; tw * th];
    for channel in 0..3 {
        let mut plane = vec![0.0f32; n];
        for_each_index_mut(&mut plane, |i, value| {
            *value = source[i * 4 + channel];
        });
        let blurred = variable_box_blur_plane(&plane, width, height, &coc, 3);
        for ty in 0..th {
            for tx in 0..tw {
                let px = x0 + tx;
                let py = y0 + ty;
                let i = py * width + px;
                let weight = smoothstep(0.0, 1.0, coc[i]);
                tile_rgb[ty * tw + tx][channel] = plane[i] + (blurred[i] - plane[i]) * weight;
            }
        }
    }

    let boost = unit_amount(params.highlight_boost) * amount;
    if boost > 0.0 {
        let max_kernel_radius = (max_radius.ceil() as usize).clamp(1, 64);
        let kernels = if params.bokeh == BokehShape::CatEye {
            Vec::new()
        } else {
            let mut kernels = Vec::with_capacity(max_kernel_radius + 1);
            kernels.push(Vec::new());
            for r in 1..=max_kernel_radius {
                kernels.push(build_bokeh_kernel(params.bokeh, r, [0.0, 0.0]));
            }
            kernels
        };
        let halo = max_radius.ceil() as usize + 2;
        let sx0 = x0.saturating_sub(halo);
        let sy0 = y0.saturating_sub(halo);
        let sx1 = (x1 + halo).min(width);
        let sy1 = (y1 + halo).min(height);
        let mut bokeh = vec![[0.0f32; 3]; tw * th];

        // Sequential on purpose: floating-point addition order is part of
        // determinism. Highlight pixels are sparse, and only destinations
        // inside the requested tile are written.
        for py in sy0..sy1 {
            for px in sx0..sx1 {
                let i = py * width + px;
                let l = luma_of(source[i * 4], source[i * 4 + 1], source[i * 4 + 2]);
                if l <= HIGHLIGHT_THRESHOLD {
                    continue;
                }
                let radius = coc[i].round() as usize;
                if radius == 0 {
                    continue;
                }
                let excess =
                    ((l - HIGHLIGHT_THRESHOLD) / (1.0 - HIGHLIGHT_THRESHOLD)).clamp(0.0, 1.0);
                let amplitude = boost * excess * excess * 0.65;
                if amplitude <= 0.0 {
                    continue;
                }
                let cat_kernel = if params.bokeh == BokehShape::CatEye {
                    let nx = (2.0 * px as f32 / width.max(1) as f32 - 1.0).clamp(-1.0, 1.0);
                    let ny = (2.0 * py as f32 / height.max(1) as f32 - 1.0).clamp(-1.0, 1.0);
                    Some(build_bokeh_kernel(
                        BokehShape::CatEye,
                        radius.min(max_kernel_radius),
                        [0.55 * nx, 0.55 * ny],
                    ))
                } else {
                    None
                };
                let kernel: &[(i32, i32, f32)] = match cat_kernel.as_deref() {
                    Some(kernel) => kernel,
                    None => &kernels[radius.min(max_kernel_radius)],
                };
                let r = source[i * 4];
                let g = source[i * 4 + 1];
                let b = source[i * 4 + 2];
                for &(dx, dy, weight) in kernel {
                    let dest_x = px as isize + dx as isize;
                    let dest_y = py as isize + dy as isize;
                    if dest_x < x0 as isize
                        || dest_x >= x1 as isize
                        || dest_y < y0 as isize
                        || dest_y >= y1 as isize
                    {
                        continue;
                    }
                    let ti = (dest_y as usize - y0) * tw + (dest_x as usize - x0);
                    let gain = weight * amplitude;
                    bokeh[ti][0] += r * gain;
                    bokeh[ti][1] += g * gain;
                    bokeh[ti][2] += b * gain;
                }
            }
        }
        for (rgb, extra) in tile_rgb.iter_mut().zip(bokeh.iter()) {
            rgb[0] = (rgb[0] + extra[0]).max(0.0);
            rgb[1] = (rgb[1] + extra[1]).max(0.0);
            rgb[2] = (rgb[2] + extra[2]).max(0.0);
        }
    }

    for ty in 0..th {
        for tx in 0..tw {
            let px = x0 + tx;
            let py = y0 + ty;
            let i = py * width + px;
            let rgb = tile_rgb[ty * tw + tx];
            rgba[i * 4] = rgb[0];
            rgba[i * 4 + 1] = rgb[1];
            rgba[i * 4 + 2] = rgb[2];
        }
    }

    EffectOutcome::applied(
        tile.pixel_count(),
        (tile_max_coc / max_radius.max(1e-6)).clamp(0.0, 1.0),
    )
}

const HIGHLIGHT_THRESHOLD: f32 = 0.72;

/// Variable-radius box blur via an integral image, repeated `passes` times.
/// Three passes approximate a Gaussian with sigma close to the per-pixel
/// radius, while keeping the cost O(N) and the result tile-independent.
fn variable_box_blur_plane(
    src: &[f32],
    width: usize,
    height: usize,
    radii: &[f32],
    passes: usize,
) -> Vec<f32> {
    if width == 0 || height == 0 || src.len() != width * height || radii.len() != width * height {
        return src.to_vec();
    }
    let passes = passes.max(1);
    let mut current = src.to_vec();
    for _ in 0..passes {
        let integral = build_integral(&current, width, height);
        let stride = width + 1;
        let mut next = vec![0.0f32; width * height];
        for_each_row_mut(&mut next, width, |y, row| {
            let source_row = &current[y * width..(y + 1) * width];
            for (x, cell) in row.iter_mut().enumerate() {
                let radius = radii[y * width + x];
                if !radius.is_finite() || radius <= 0.0 {
                    *cell = source_row[x];
                    continue;
                }
                let ri = radius.round().clamp(0.0, 4096.0) as isize;
                let x0 = (x as isize - ri).max(0) as usize;
                let x1 = (x as isize + ri).min(width as isize - 1) as usize;
                let y0 = (y as isize - ri).max(0) as usize;
                let y1 = (y as isize + ri).min(height as isize - 1) as usize;
                let sum = rect_sum(&integral, stride, x0, y0, x1, y1);
                let area = ((x1 - x0 + 1) * (y1 - y0 + 1)) as f64;
                *cell = (sum / area) as f32;
            }
        });
        current = next;
    }
    current
}

fn build_integral(src: &[f32], width: usize, height: usize) -> Vec<f64> {
    let stride = width + 1;
    let mut integral = vec![0.0f64; stride * (height + 1)];
    for y in 0..height {
        let mut row_sum = 0.0f64;
        let src_base = y * width;
        let prev_base = y * stride;
        let next_base = (y + 1) * stride;
        for x in 0..width {
            row_sum += f64::from(src[src_base + x]);
            integral[next_base + x + 1] = integral[prev_base + x + 1] + row_sum;
        }
    }
    integral
}

fn rect_sum(integral: &[f64], stride: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> f64 {
    let top_left = integral[y0 * stride + x0];
    let top_right = integral[y0 * stride + x1 + 1];
    let bottom_left = integral[(y1 + 1) * stride + x0];
    let bottom_right = integral[(y1 + 1) * stride + x1 + 1];
    bottom_right - top_right - bottom_left + top_left
}

/// Builds a normalized aperture kernel. `shift` is in units of `radius` and is
/// only used by [`BokehShape::CatEye`].
fn build_bokeh_kernel(shape: BokehShape, radius: usize, shift: [f32; 2]) -> Vec<(i32, i32, f32)> {
    if radius == 0 {
        return Vec::new();
    }
    let r = radius as f32;
    let shift_x = shift[0].clamp(-1.0, 1.0) * r;
    let shift_y = shift[1].clamp(-1.0, 1.0) * r;
    let mut taps = Vec::new();
    let mut total = 0.0f32;
    for dy in -(radius as i32)..=radius as i32 {
        for dx in -(radius as i32)..=radius as i32 {
            let fx = dx as f32;
            let fy = dy as f32;
            let distance = (fx * fx + fy * fy).sqrt();
            let edge_falloff = 1.0 - smoothstep(r - 1.0, r, distance);
            let weight = match shape {
                BokehShape::Circle => edge_falloff,
                BokehShape::Bubble => (0.12 + smoothstep(0.55, 0.95, distance / r)) * edge_falloff,
                BokehShape::FiveBlade => {
                    if inside_five_blade(fx, fy, r) {
                        1.0
                    } else {
                        0.0
                    }
                }
                BokehShape::Ring => {
                    let inner = smoothstep(0.50, 0.58, distance / r);
                    inner * edge_falloff
                }
                BokehShape::CatEye => {
                    let shifted = ((fx - shift_x).powi(2) + (fy - shift_y).powi(2)).sqrt();
                    if distance <= r && shifted <= r {
                        edge_falloff
                    } else {
                        0.0
                    }
                }
            };
            if weight > 0.0 {
                taps.push((dx, dy, weight));
                total += weight;
            }
        }
    }
    if total <= 0.0 {
        return Vec::new();
    }
    for tap in &mut taps {
        tap.2 /= total;
    }
    taps
}

fn inside_five_blade(dx: f32, dy: f32, radius: f32) -> bool {
    let distance = (dx * dx + dy * dy).sqrt();
    if distance > radius {
        return false;
    }
    if distance < 1e-6 {
        return true;
    }
    let sector = std::f32::consts::TAU / 5.0;
    let theta = dy.atan2(dx);
    let mut angle = theta % sector;
    if angle < 0.0 {
        angle += sector;
    }
    let angle = angle - sector * 0.5;
    let boundary = radius * (std::f32::consts::PI / 5.0).cos() / angle.cos().max(1e-6);
    distance <= boundary
}

// ───────────────────────────── Tests ─────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 64;
    const H: usize = 48;

    fn noise(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let unit = (*seed >> 8) as f32 / 16_777_216.0;
        unit * 2.0 - 1.0
    }

    fn noisy_flat(width: usize, height: usize, value: f32, amplitude: f32) -> Vec<f32> {
        let mut seed = 0x1234_5678u32;
        let mut out = vec![0.0f32; width * height * 4];
        for i in 0..width * height {
            let n = noise(&mut seed) * amplitude;
            out[i * 4] = (value + n).clamp(0.0, 1.0);
            out[i * 4 + 1] = (value + n).clamp(0.0, 1.0);
            out[i * 4 + 2] = (value + n).clamp(0.0, 1.0);
            out[i * 4 + 3] = 1.0;
        }
        out
    }

    fn step_image(width: usize, height: usize) -> Vec<f32> {
        let mut seed = 0x9e37_79b9u32;
        let mut out = vec![0.0f32; width * height * 4];
        for y in 0..height {
            for x in 0..width {
                let base = if x < width / 2 { 0.2 } else { 0.8 };
                for c in 0..3 {
                    let n = noise(&mut seed) * 0.05;
                    out[(y * width + x) * 4 + c] = (base + n).clamp(0.0, 1.0);
                }
                out[(y * width + x) * 4 + 3] = 1.0;
            }
        }
        out
    }

    fn luma_at(rgba: &[f32], width: usize, x: usize, y: usize) -> f32 {
        let p = (y * width + x) * 4;
        luma_of(rgba[p], rgba[p + 1], rgba[p + 2])
    }

    fn mean_and_variance(
        rgba: &[f32],
        width: usize,
        x0: usize,
        y0: usize,
        x1: usize,
        y1: usize,
    ) -> (f32, f32) {
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut count = 0u64;
        for y in y0..y1 {
            for x in x0..x1 {
                let v = f64::from(luma_at(rgba, width, x, y));
                sum += v;
                sum_sq += v * v;
                count += 1;
            }
        }
        let mean = (sum / count as f64) as f32;
        let variance = (sum_sq / count as f64 - (sum / count as f64).powi(2)).max(0.0) as f32;
        (mean, variance)
    }

    fn assert_alpha_untouched(before: &[f32], after: &[f32]) {
        for i in 0..before.len() / 4 {
            assert_eq!(before[i * 4 + 3], after[i * 4 + 3], "alpha changed at {i}");
        }
    }

    /// Runs a pending effect tile by tile with a pristine source per tile,
    /// which is the documented way to keep halo reads honest, and stitches
    /// the requested write regions into one buffer.
    fn run_tiled<F>(
        original: &[f32],
        width: usize,
        height: usize,
        tiles: &[TileRegion],
        mut run: F,
    ) -> Vec<f32>
    where
        F: FnMut(&mut Vec<f32>, Option<TileRegion>),
    {
        let mut out = original.to_vec();
        for &tile in tiles {
            let Some(tile) = tile.clamp_to(width, height) else {
                continue;
            };
            let mut pristine = original.to_vec();
            run(&mut pristine, Some(tile));
            for y in tile.y as usize..tile.bottom() as usize {
                let start = (y * width + tile.x as usize) * 4;
                let end = (y * width + tile.right() as usize) * 4;
                out[start..end].copy_from_slice(&pristine[start..end]);
            }
        }
        out
    }

    #[test]
    fn denoise_is_explicitly_classical_not_neural() {
        let attribution = CLASSICAL_EDGE_DENOISE_ATTRIBUTION;
        assert_eq!(
            attribution.provenance,
            DenoiseProvenance::ClassicalReference
        );
        assert!(!attribution.provenance.is_neural());
        assert!(!attribution.uses_neural_network);
        assert_eq!(attribution.provenance.label(), "classical-cpu-reference");

        let mut image = noisy_flat(W, H, 0.5, 0.08);
        let result = apply_classical_edge_denoise_rgba_f32(
            &mut image,
            W,
            H,
            ClassicalDenoiseParams {
                amount: 80.0,
                ..Default::default()
            },
            None,
        );
        assert_eq!(result.attribution, attribution);
        assert!(!result.attribution.provenance.is_neural());
    }

    #[test]
    fn denoise_neutral_amount_is_exact_noop() {
        let mut image = noisy_flat(W, H, 0.5, 0.08);
        let before = image.clone();
        let result = apply_classical_edge_denoise_rgba_f32(
            &mut image,
            W,
            H,
            ClassicalDenoiseParams::default(),
            None,
        );
        assert!(!result.applied);
        assert_eq!(result.pixels_written, 0);
        assert_eq!(image, before);
        assert_eq!(
            result.attribution.provenance,
            DenoiseProvenance::ClassicalReference
        );
    }

    #[test]
    fn denoise_reduces_noise_and_keeps_edges() {
        let mut flat = noisy_flat(W, H, 0.5, 0.09);
        let (_, variance_before) = mean_and_variance(&flat, W, 16, 12, 48, 36);
        let result = apply_classical_edge_denoise_rgba_f32(
            &mut flat,
            W,
            H,
            ClassicalDenoiseParams {
                amount: 90.0,
                detail: 20.0,
                chroma: 60.0,
                ..Default::default()
            },
            None,
        );
        assert!(result.applied);
        let (_, variance_after) = mean_and_variance(&flat, W, 16, 12, 48, 36);
        assert!(
            variance_after < variance_before * 0.55,
            "denoise variance {variance_after} not below 55% of {variance_before}"
        );

        let mut edge = step_image(W, H);
        let (dark_before, _) = mean_and_variance(&edge, W, 6, 12, 24, 36);
        let (bright_before, _) = mean_and_variance(&edge, W, 40, 12, 58, 36);
        apply_classical_edge_denoise_rgba_f32(
            &mut edge,
            W,
            H,
            ClassicalDenoiseParams {
                amount: 90.0,
                detail: 20.0,
                ..Default::default()
            },
            None,
        );
        let (dark_after, _) = mean_and_variance(&edge, W, 6, 12, 24, 36);
        let (bright_after, _) = mean_and_variance(&edge, W, 40, 12, 58, 36);
        assert!(
            (bright_after - dark_after) > 0.45,
            "edge contrast collapsed: {dark_after} -> {bright_after} (was {dark_before} -> {bright_before})"
        );
    }

    #[test]
    fn denoise_is_deterministic_and_tile_invariant() {
        let image = noisy_flat(W, H, 0.45, 0.07);
        let params = ClassicalDenoiseParams {
            amount: 70.0,
            ..Default::default()
        };
        let mut full_a = image.clone();
        let mut full_b = image.clone();
        apply_classical_edge_denoise_rgba_f32(&mut full_a, W, H, params, None);
        apply_classical_edge_denoise_rgba_f32(&mut full_b, W, H, params, None);
        assert_eq!(full_a, full_b, "repeat run is not deterministic");

        let tiled = run_tiled(
            &image,
            W,
            H,
            &[
                TileRegion::new(0, 0, W as u32 / 2, H as u32),
                TileRegion::new(W as u32 / 2, 0, W as u32 / 2, H as u32),
            ],
            |buf, tile| {
                apply_classical_edge_denoise_rgba_f32(buf, W, H, params, tile);
            },
        );
        assert_eq!(full_a, tiled);
        assert_alpha_untouched(&image, &full_a);
    }

    #[test]
    fn retouch_heals_a_dark_blemish_and_respects_neutral() {
        let mut image = noisy_flat(W, H, 0.62, 0.006);
        let (cx, cy, radius) = (32.0f32, 24.0f32, 6.0f32);
        for y in 0..H {
            for x in 0..W {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let distance = (dx * dx + dy * dy).sqrt();
                if distance < radius {
                    let falloff = 1.0 - smoothstep(radius - 1.5, radius, distance);
                    let p = (y * W + x) * 4;
                    for c in 0..3 {
                        image[p + c] = (image[p + c] - 0.28 * falloff).max(0.0);
                    }
                }
            }
        }
        let before_center = luma_at(&image, W, 32, 24);
        let (before_surround, _) = mean_and_variance(&image, W, 10, 10, 20, 20);
        let before = image.clone();
        let params = RetouchBlemishParams {
            amount: 100.0,
            impact: 100.0,
            radius_px: Some(8.0),
            ..Default::default()
        };
        let result = apply_retouch_blemish_heal_rgba_f32(&mut image, W, H, params, None, None);
        assert!(result.applied);
        let after_center = luma_at(&image, W, 32, 24);
        assert!(
            after_center > before_center + 0.06,
            "blemish heal too weak: {before_center} -> {after_center}"
        );
        assert!(
            (after_center - before_surround).abs() < (before_center - before_surround).abs(),
            "healed centre did not move toward the surround"
        );
        assert_alpha_untouched(&before, &image);

        let mut neutral = before.clone();
        let neutral_result = apply_retouch_blemish_heal_rgba_f32(
            &mut neutral,
            W,
            H,
            RetouchBlemishParams::default(),
            None,
            None,
        );
        assert!(!neutral_result.applied);
        assert_eq!(neutral, before);
    }

    #[test]
    fn retouch_mask_and_bad_mask_length() {
        let mut image = noisy_flat(W, H, 0.5, 0.01);
        let before = image.clone();
        let zero_mask = vec![0.0f32; W * H];
        let params = RetouchBlemishParams {
            amount: 100.0,
            impact: 100.0,
            radius_px: Some(6.0),
            ..Default::default()
        };
        let result =
            apply_retouch_blemish_heal_rgba_f32(&mut image, W, H, params, Some(&zero_mask), None);
        assert!(result.applied);
        for (a, b) in image.iter().zip(before.iter()) {
            assert!((a - b).abs() <= 1.0e-6, "zero mask changed pixels");
        }

        let mut image = before.clone();
        let bad_mask = vec![0.0f32; W * H - 1];
        let rejected =
            apply_retouch_blemish_heal_rgba_f32(&mut image, W, H, params, Some(&bad_mask), None);
        assert!(!rejected.applied);
        assert_eq!(image, before);
    }

    #[test]
    fn retouch_is_deterministic_and_tile_invariant() {
        let image = noisy_flat(W, H, 0.55, 0.02);
        let params = RetouchBlemishParams {
            amount: 80.0,
            impact: 100.0,
            radius_px: Some(7.0),
            ..Default::default()
        };
        let mut full = image.clone();
        apply_retouch_blemish_heal_rgba_f32(&mut full, W, H, params, None, None);
        let tiled = run_tiled(
            &image,
            W,
            H,
            &[
                TileRegion::new(0, 0, 20, H as u32),
                TileRegion::new(20, 0, 44, H as u32),
            ],
            |buf, tile| {
                apply_retouch_blemish_heal_rgba_f32(buf, W, H, params, None, tile);
            },
        );
        assert_eq!(full, tiled);
    }

    #[test]
    fn surface_smooth_reduces_texture_but_keeps_edges() {
        let mut flat = noisy_flat(W, H, 0.5, 0.08);
        let (_, variance_before) = mean_and_variance(&flat, W, 12, 12, 52, 36);
        let params = SurfaceSmoothParams {
            amount: 90.0,
            ..Default::default()
        };
        let result = apply_surface_smooth_rgba_f32(&mut flat, W, H, params, None);
        assert!(result.applied);
        let (_, variance_after) = mean_and_variance(&flat, W, 12, 12, 52, 36);
        assert!(
            variance_after < variance_before * 0.5,
            "surface smoothing variance {variance_after} not below 50% of {variance_before}"
        );

        let mut edge = step_image(W, H);
        apply_surface_smooth_rgba_f32(
            &mut edge,
            W,
            H,
            SurfaceSmoothParams {
                amount: 100.0,
                ..Default::default()
            },
            None,
        );
        let (dark, _) = mean_and_variance(&edge, W, 6, 12, 24, 36);
        let (bright, _) = mean_and_variance(&edge, W, 40, 12, 58, 36);
        assert!(
            bright - dark > 0.5,
            "surface smoothing destroyed the edge: {dark} vs {bright}"
        );
    }

    #[test]
    fn surface_smooth_neutral_and_tile_invariant() {
        let mut image = noisy_flat(W, H, 0.5, 0.06);
        let before = image.clone();
        let neutral =
            apply_surface_smooth_rgba_f32(&mut image, W, H, SurfaceSmoothParams::default(), None);
        assert!(!neutral.applied);
        assert_eq!(image, before);

        let params = SurfaceSmoothParams {
            amount: 75.0,
            ..Default::default()
        };
        let mut full = before.clone();
        apply_surface_smooth_rgba_f32(&mut full, W, H, params, None);
        let tiled = run_tiled(
            &before,
            W,
            H,
            &[
                TileRegion::new(0, 0, W as u32 / 2, H as u32),
                TileRegion::new(W as u32 / 2, 0, W as u32 / 2, H as u32),
            ],
            |buf, tile| {
                apply_surface_smooth_rgba_f32(buf, W, H, params, tile);
            },
        );
        assert_eq!(full, tiled);
    }

    fn lens_fixture() -> (Vec<f32>, Vec<f32>) {
        let mut image = vec![0.0f32; W * H * 4];
        let mut depth = vec![0.0f32; W * H];
        for y in 0..H {
            for x in 0..W {
                let value = if x < W / 2 {
                    0.5
                } else if x % 2 == 0 {
                    0.2
                } else {
                    0.8
                };
                let p = (y * W + x) * 4;
                image[p] = value;
                image[p + 1] = value;
                image[p + 2] = value;
                image[p + 3] = 1.0;
                depth[y * W + x] = if x < W / 2 { 0.0 } else { 1.0 };
            }
        }
        (image, depth)
    }

    fn stripe_contrast(rgba: &[f32], width: usize, x_start: usize, x_end: usize) -> f32 {
        let mut even = 0.0f64;
        let mut even_count = 0u64;
        let mut odd = 0.0f64;
        let mut odd_count = 0u64;
        for y in 12..36 {
            for x in x_start..x_end {
                let v = f64::from(luma_at(rgba, width, x, y));
                if x % 2 == 0 {
                    even += v;
                    even_count += 1;
                } else {
                    odd += v;
                    odd_count += 1;
                }
            }
        }
        ((even / even_count as f64) - (odd / odd_count as f64)).abs() as f32
    }

    #[test]
    fn lens_blur_respects_focus_range_and_depth() {
        let (mut image, depth) = lens_fixture();
        let before_stripes = stripe_contrast(&image, W, W / 2 + 2, W - 2);
        let params = LensBlurParams {
            amount: 100.0,
            focus_near: 0.0,
            focus_far: 5.0,
            highlight_boost: 0.0,
            bokeh: BokehShape::Circle,
            max_radius_px: Some(6.0),
        };
        let result = apply_lens_blur_rgba_f32(&mut image, W, H, params, Some(&depth), None);
        assert!(result.applied);
        let after_stripes = stripe_contrast(&image, W, W / 2 + 2, W - 2);
        assert!(
            after_stripes < before_stripes * 0.35,
            "defocused stripes kept too much contrast: {before_stripes} -> {after_stripes}"
        );
        // In-focus half must be untouched, bit for bit.
        for y in 0..H {
            for x in 0..W / 2 {
                for c in 0..3 {
                    assert_eq!(image[(y * W + x) * 4 + c], 0.5);
                }
            }
        }
    }

    #[test]
    fn lens_blur_neutral_and_invalid_depth_are_noops() {
        let (image, depth) = lens_fixture();
        let mut neutral_image = image.clone();
        let neutral = apply_lens_blur_rgba_f32(
            &mut neutral_image,
            W,
            H,
            LensBlurParams::default(),
            Some(&depth),
            None,
        );
        assert!(!neutral.applied);
        assert_eq!(neutral_image, image);

        let mut invalid = image.clone();
        let bad_depth = vec![0.0f32; 3];
        let rejected = apply_lens_blur_rgba_f32(
            &mut invalid,
            W,
            H,
            LensBlurParams {
                amount: 100.0,
                focus_near: 0.0,
                focus_far: 5.0,
                ..Default::default()
            },
            Some(&bad_depth),
            None,
        );
        assert!(!rejected.applied);
        assert_eq!(invalid, image);
    }

    #[test]
    fn lens_blur_is_deterministic_and_tile_invariant() {
        let (image, depth) = lens_fixture();
        let params = LensBlurParams {
            amount: 100.0,
            focus_near: 0.0,
            focus_far: 5.0,
            highlight_boost: 50.0,
            bokeh: BokehShape::Bubble,
            max_radius_px: Some(6.0),
        };
        let mut full = image.clone();
        apply_lens_blur_rgba_f32(&mut full, W, H, params, Some(&depth), None);
        let tiled = run_tiled(
            &image,
            W,
            H,
            &[
                TileRegion::new(0, 0, 21, H as u32),
                TileRegion::new(21, 0, 43, H as u32),
            ],
            |buf, tile| {
                apply_lens_blur_rgba_f32(buf, W, H, params, Some(&depth), tile);
            },
        );
        assert_eq!(full, tiled);
        let mut again = image.clone();
        apply_lens_blur_rgba_f32(&mut again, W, H, params, Some(&depth), None);
        assert_eq!(full, again);
    }

    #[test]
    fn highlight_boost_spreads_a_bright_point() {
        let (w, h) = (32usize, 24usize);
        let mut image = vec![0.0f32; w * h * 4];
        for i in 0..w * h {
            image[i * 4] = 0.02;
            image[i * 4 + 1] = 0.02;
            image[i * 4 + 2] = 0.02;
            image[i * 4 + 3] = 1.0;
        }
        let bright = (16, 12);
        let p = (bright.1 * w + bright.0) * 4;
        image[p] = 1.0;
        image[p + 1] = 1.0;
        image[p + 2] = 1.0;
        let depth = vec![1.0f32; w * h];
        let base_params = LensBlurParams {
            amount: 100.0,
            focus_near: 0.0,
            focus_far: 0.0,
            highlight_boost: 0.0,
            bokeh: BokehShape::Bubble,
            max_radius_px: Some(6.0),
        };
        let mut without_boost = image.clone();
        apply_lens_blur_rgba_f32(&mut without_boost, w, h, base_params, Some(&depth), None);
        let mut with_boost = image.clone();
        apply_lens_blur_rgba_f32(
            &mut with_boost,
            w,
            h,
            LensBlurParams {
                highlight_boost: 100.0,
                ..base_params
            },
            Some(&depth),
            None,
        );
        let region_sum = |buf: &[f32]| -> f32 {
            let mut sum = 0.0f32;
            for y in 4..20 {
                for x in 8..24 {
                    sum += buf[(y * w + x) * 4];
                }
            }
            sum
        };
        assert!(
            region_sum(&with_boost) > region_sum(&without_boost) + 1.0e-3,
            "highlight boost did not add shaped energy"
        );
    }

    #[test]
    fn tile_region_clamps_and_empty_is_skipped() {
        assert_eq!(
            TileRegion::new(5, 5, 100, 100).clamp_to(20, 30),
            Some(TileRegion::new(5, 5, 15, 25))
        );
        assert_eq!(TileRegion::new(40, 0, 5, 5).clamp_to(20, 30), None);
        assert_eq!(TileRegion::new(0, 0, 0, 5).clamp_to(20, 30), None);

        let mut image = noisy_flat(W, H, 0.5, 0.05);
        let before = image.clone();
        let outcome = apply_surface_smooth_rgba_f32(
            &mut image,
            W,
            H,
            SurfaceSmoothParams {
                amount: 80.0,
                ..Default::default()
            },
            Some(TileRegion::new(0, 0, 0, 0)),
        );
        assert!(!outcome.applied);
        assert_eq!(image, before);
    }

    #[test]
    fn parameter_constructors_read_the_document_keys() {
        let mut adjust = AdjustmentSet::default();
        adjust.extra.insert("AIDenoiseAmount".to_string(), 42.0);
        adjust.noise_reduction.details = 31.0;
        adjust.noise_reduction.color = 67.0;
        let denoise = ClassicalDenoiseParams::from_adjustments(&adjust);
        assert_eq!(denoise.amount, 42.0);
        assert_eq!(denoise.detail, 31.0);
        assert_eq!(denoise.chroma, 67.0);

        adjust
            .extra
            .insert("BlemishRemovalAmount".to_string(), 61.0);
        // `RetouchFace` has many fields, so the struct-update form keeps this
        // test focused on the two the parameter set actually reads.
        adjust.retouch.push(crate::RetouchFace {
            face: [0.1, 0.2, 0.3, 0.4],
            impact: 80.0,
            ..Default::default()
        });
        let blemish = RetouchBlemishParams::from_adjustments(&adjust);
        assert_eq!(blemish.amount, 61.0);
        assert_eq!(blemish.impact, 80.0);
        assert_eq!(blemish.face, [0.1, 0.2, 0.3, 0.4]);

        adjust
            .extra
            .insert("SurfaceSmoothnessAmount".to_string(), 37.0);
        assert_eq!(SurfaceSmoothParams::from_adjustments(&adjust).amount, 37.0);

        adjust
            .extra
            .insert("aurora:LensBlurAmount".to_string(), 55.0);
        adjust
            .extra
            .insert("aurora:LensBlurFocusNear".to_string(), 10.0);
        adjust
            .extra
            .insert("aurora:LensBlurFocusFar".to_string(), 40.0);
        adjust
            .extra
            .insert("aurora:LensBlurBoost".to_string(), 25.0);
        adjust.extra.insert("aurora:LensBlurBokeh".to_string(), 2.0);
        let lens = LensBlurParams::from_adjustments(&adjust);
        assert_eq!(lens.amount, 55.0);
        assert_eq!(lens.focus_near, 10.0);
        assert_eq!(lens.focus_far, 40.0);
        assert_eq!(lens.highlight_boost, 25.0);
        assert_eq!(lens.bokeh, BokehShape::FiveBlade);
        assert_eq!(lens.bokeh.index(), 2);
    }

    #[test]
    fn nan_parameters_are_neutral() {
        let mut image = noisy_flat(16, 16, 0.5, 0.02);
        let before = image.clone();
        let outcome = apply_classical_edge_denoise_rgba_f32(
            &mut image,
            16,
            16,
            ClassicalDenoiseParams {
                amount: f32::NAN,
                ..Default::default()
            },
            None,
        );
        assert!(!outcome.applied);
        assert_eq!(image, before);
    }
}
