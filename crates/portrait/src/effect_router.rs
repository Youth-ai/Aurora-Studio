//! Routing surface for the sixteen audited effect-level CUDA adapters and the
//! PF30096 skin-temperature entry.
//!
//! Product dispatch lives in `aurora_engine::portrait_stage`, which calls part
//! of the adapters in `cuda_*.rs` directly. This module gives all sixteen one
//! explicit selection surface. It is not called from product code yet, so it is
//! a library entry point, not an integration:
//!
//! * [`Backend::Cpu`] always runs the recovered CPU kernel;
//! * [`Backend::Cuda`] never falls back and never reports CPU as GPU;
//! * [`Backend::Auto`] tries CUDA first and records the exact CUDA error when
//!   it hands the frame to the CPU kernel.
//!
//! A CUDA result without a [`Dispatch`] is not accepted as evidence. The one
//! adapter that used to discard its dispatch (`PF30009` texture blend) now
//! exposes [`crate::cuda_texture_blend::Blend::apply_with_dispatch`].
//!
//! PF30096 skin temperature is exposed as [`SkinTemperature`] in
//! [`EXTRA_ADAPTERS`]. It keeps its own f64 oracle and
//! `skin_temperature_kernel`; folding it into [`SkinAdjustLut`] would silently
//! change bytes, and adding it to the sixteen-row audit list would change a
//! locked registry.

use crate::cuda::{CudaError, Dispatch};
use crate::kernels::eye_bag;
use crate::kernels::facial_smooth;
use crate::kernels::makeup;
use crate::kernels::makeup_material::{self, ColorMaterialParams};
use crate::kernels::mesh_attribute::{self, DenseAttribute};
use crate::kernels::moisture::{self, FaceParams, Lut1D, MaskChannel, SkinMap};
use crate::kernels::skin_models;
use crate::kernels::smile_warp::{self, Rect};
use crate::kernels::teeth_blend;
use crate::kernels::texture_mask_blend::{self, NormalBlend};
use crate::kernels::uvmap_color::{self, Channel};
use crate::kernels::{beard, face_detail};
use crate::{Image, Refusal};

/// Caller-selected execution policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    Cuda,
    Auto,
}

/// Which lane actually produced [`Routed::output`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendUsed {
    Cpu,
    Cuda,
}

/// Why [`Backend::Auto`] used the CPU lane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RouteNote {
    /// The CUDA adapter returned this error before producing pixels.
    Cuda(CudaError),
    /// The adapter returned success but no dispatch, so the call is not evidence.
    MissingDispatchEvidence(&'static str),
}

/// A routed frame plus the provenance the caller needs to report.
#[derive(Clone, Debug, PartialEq)]
pub struct Routed<T> {
    pub output: T,
    pub backend: BackendUsed,
    pub dispatches: Vec<Dispatch>,
    /// `Some` only when `backend == Cpu` and `Backend::Auto` had tried CUDA.
    pub fallback: Option<RouteNote>,
}

/// Typed failure for the router itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RouteError {
    Cpu(Refusal),
    Cuda(CudaError),
    MissingDispatchEvidence(&'static str),
}

impl From<Refusal> for RouteError {
    fn from(refusal: Refusal) -> Self {
        Self::Cpu(refusal)
    }
}

/// One effect adapter: its audited identity and both execution lanes.
pub trait CudaEffect {
    const NAME: &'static str;
    const PFS: &'static [u32];
    const KERNELS: &'static [&'static str];
    const CPU_ENTRY: &'static str;
    /// `false` only for an adapter that genuinely cannot report a dispatch.
    const DISPATCH_EVIDENCE: bool = true;

    type Input<'a>;
    type Output;

    fn cpu(input: &Self::Input<'_>) -> Result<Self::Output, Refusal>;
    fn cuda(input: &Self::Input<'_>) -> Result<(Self::Output, Vec<Dispatch>), CudaError>;
}

/// Registry row; the typed trait carries the callable input/output types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdapterMeta {
    pub name: &'static str,
    pub pfs: &'static [u32],
    pub kernels: &'static [&'static str],
    pub cpu_entry: &'static str,
    pub dispatch_evidence: bool,
}

macro_rules! meta {
    ($effect:ty) => {
        AdapterMeta {
            name: <$effect>::NAME,
            pfs: <$effect>::PFS,
            kernels: <$effect>::KERNELS,
            cpu_entry: <$effect>::CPU_ENTRY,
            dispatch_evidence: <$effect>::DISPATCH_EVIDENCE,
        }
    };
}

/// The sixteen audited effect adapters, in review order.
pub const ADAPTERS: &[AdapterMeta] = &[
    meta!(TeethWhiten),
    meta!(UvMap),
    meta!(Gloss),
    meta!(SkinTint),
    meta!(P15FacialSmooth),
    meta!(SkinAdjustLut),
    meta!(Beard),
    meta!(MoistureFace),
    meta!(MoistureBody),
    meta!(MakeupLayer),
    meta!(TeethBlend),
    meta!(TextureBlend),
    meta!(SmilePf100007),
    meta!(SmilePf8033),
    meta!(MeshAttribute),
    meta!(EyeBag),
];

/// Router adapters that are real but outside the sixteen-row audit list.
///
/// PF30096 exposes a distinct CPU oracle (`kernels::face_detail::skin_temperature`,
/// f64 sampling and blend) and a distinct kernel
/// (`skin_temperature_kernel`). It must not be folded into [`SkinAdjustLut`]:
/// that adapter is the fixed-point SkinAdjustV2 law, a different oracle that
/// can differ by one byte. The integration test `tests/effect_router.rs` locks
/// [`ADAPTERS`] at sixteen rows, so this row is kept separate instead of
/// silently changing that audited set.
pub const EXTRA_ADAPTERS: &[AdapterMeta] = &[meta!(SkinTemperature)];

pub fn adapter(name: &str) -> Option<&'static AdapterMeta> {
    ADAPTERS
        .iter()
        .chain(EXTRA_ADAPTERS.iter())
        .find(|meta| meta.name == name)
}

/// PF90005 skin whitening.
pub const PF_SKIN_WHITEN: u32 = 90005;
/// PF90007 skin rosy (ruddy).
pub const PF_SKIN_ROSY: u32 = 90007;
/// PF30096 skin temperature.
pub const PF_SKIN_TEMPERATURE: u32 = crate::cuda_lut::PF_TEMPERATURE;

/// PFs served by the fixed-point SkinAdjustV2 law.
pub const SKIN_ADJUST_PFS: &[u32] = &[PF_SKIN_WHITEN, PF_SKIN_ROSY];

fn check_skin_adjust_pf(pf: u32) -> Result<(), Refusal> {
    if SKIN_ADJUST_PFS.contains(&pf) {
        Ok(())
    } else {
        Err(Refusal::UnknownEffect(pf))
    }
}

/// A masked skin effect must carry a same-job, per-pixel mask.
///
/// An empty plane is a missing input and a wrong length is a shape error.
/// Neither is ever replaced by a synthetic full-frame mask: that would apply a
/// local skin effect to the whole image. A present all-zero plane is valid and
/// keeps the source, because `mask/255*mix` stays at or below the `0.001` gate.
fn check_skin_mask(source: &Image, mask_r: &[u8]) -> Result<(), Refusal> {
    if mask_r.is_empty() {
        return Err(Refusal::MissingInput("skin mask"));
    }
    if mask_r.len() != source.pixel_count() {
        return Err(Refusal::ShapeMismatch("mask_r"));
    }
    Ok(())
}

/// Maps a stored PF30096 `degree` in `0.0..=1.0` to the signed kernel UI.
///
/// `0.5` is neutral, `0.0` is full cold and `1.0` is full warm. Values outside
/// the slider range are clamped exactly as the product stage does; non-finite
/// values are refused instead of silently becoming neutral.
pub fn skin_temperature_ui(degree: f32) -> Result<f32, Refusal> {
    if !degree.is_finite() {
        return Err(Refusal::ValueOutOfRange("degree"));
    }
    Ok(((degree - 0.5) * 200.0).clamp(-100.0, 100.0))
}

fn smile_refusal(refusal: smile_warp::Refusal) -> Refusal {
    match refusal {
        smile_warp::Refusal::MissingInput(name) => Refusal::MissingInput(name),
        smile_warp::Refusal::ShapeMismatch(name) => Refusal::ShapeMismatch(name),
        smile_warp::Refusal::ValueOutOfRange(name) => Refusal::ValueOutOfRange(name),
        smile_warp::Refusal::VendorConsumerOpen(pf) => Refusal::NotImplemented(pf),
    }
}

/// Runs `effect` under `policy` and reports which lane executed.
pub fn route<E: CudaEffect>(
    input: &E::Input<'_>,
    policy: Backend,
) -> Result<Routed<E::Output>, RouteError> {
    match policy {
        Backend::Cpu => cpu_only::<E>(input),
        Backend::Cuda => cuda_only::<E>(input),
        Backend::Auto => match cuda_only::<E>(input) {
            Ok(routed) => Ok(routed),
            Err(error) => {
                let mut routed = cpu_only::<E>(input)?;
                routed.fallback = Some(match error {
                    RouteError::Cuda(error) => RouteNote::Cuda(error),
                    RouteError::MissingDispatchEvidence(name) => {
                        RouteNote::MissingDispatchEvidence(name)
                    }
                    RouteError::Cpu(refusal) => return Err(RouteError::Cpu(refusal)),
                });
                Ok(routed)
            }
        },
    }
}

fn cpu_only<E: CudaEffect>(input: &E::Input<'_>) -> Result<Routed<E::Output>, RouteError> {
    Ok(Routed {
        output: E::cpu(input)?,
        backend: BackendUsed::Cpu,
        dispatches: Vec::new(),
        fallback: None,
    })
}

fn cuda_only<E: CudaEffect>(input: &E::Input<'_>) -> Result<Routed<E::Output>, RouteError> {
    let (output, dispatches) = E::cuda(input).map_err(RouteError::Cuda)?;
    if E::DISPATCH_EVIDENCE && dispatches.is_empty() {
        return Err(RouteError::MissingDispatchEvidence(E::NAME));
    }
    Ok(Routed {
        output,
        backend: BackendUsed::Cuda,
        dispatches,
        fallback: None,
    })
}

// ---------------------------------------------------------------------------
// PF108 / PF407 / PF8068
// ---------------------------------------------------------------------------

pub struct TeethWhiten;

pub struct TeethInput<'a> {
    pub source: &'a Image,
    pub mask_g: &'a [u8],
    pub whiten_lut: &'a [u8],
    pub bright_lut: &'a [u8],
    pub common_ui: f32,
    pub bright_ui: f32,
    pub deyellow_ui: f32,
}

impl CudaEffect for TeethWhiten {
    const NAME: &'static str = "teeth_whiten";
    const PFS: &'static [u32] = &[108];
    const KERNELS: &'static [&'static str] = &[crate::cuda_teeth::KERNEL];
    const CPU_ENTRY: &'static str = "kernels::face_detail::teeth_whitening";

    type Input<'a> = TeethInput<'a>;
    type Output = Image;

    fn cpu(input: &Self::Input<'_>) -> Result<Image, Refusal> {
        face_detail::teeth_whitening(
            input.source,
            input.mask_g,
            input.whiten_lut,
            input.bright_lut,
            input.common_ui,
            input.bright_ui,
            input.deyellow_ui,
        )
        .map(|result| result.output)
    }

    fn cuda(input: &Self::Input<'_>) -> Result<(Image, Vec<Dispatch>), CudaError> {
        #[cfg(windows)]
        {
            let gpu = crate::cuda_teeth::Teeth::open()?;
            gpu.apply(
                input.source,
                input.mask_g,
                input.whiten_lut,
                input.bright_lut,
                input.common_ui,
                input.bright_ui,
                input.deyellow_ui,
            )
        }
        #[cfg(not(windows))]
        {
            let _ = input;
            Err(CudaError::Unavailable("NVIDIA CUDA host"))
        }
    }
}

pub struct UvMap;

pub struct UvMapInput<'a> {
    pub source: &'a Image,
    /// Normalized field taps. The CPU lane can only represent `0.0..=1.0`;
    /// values outside that range are refused instead of silently clamped.
    pub field: &'a [[f32; 4]],
    pub channel: Channel,
    pub catmull: Option<(f32, f32)>,
}

fn uv_field_image(width: u32, height: u32, field: &[[f32; 4]]) -> Result<Image, Refusal> {
    let pixels = width as usize * height as usize;
    if field.len() != pixels {
        return Err(Refusal::ShapeMismatch("uv field"));
    }
    let mut bytes = Vec::with_capacity(pixels * 4);
    for tap in field {
        for value in tap {
            if !value.is_finite() || !(0.0..=1.0).contains(value) {
                return Err(Refusal::ValueOutOfRange("uv field"));
            }
            bytes.push((value * 255.0).round_ties_even().clamp(0.0, 255.0) as u8);
        }
    }
    Image::new(width, height, bytes).ok_or(Refusal::ShapeMismatch("uv field"))
}

impl CudaEffect for UvMap {
    const NAME: &'static str = "uvmap_type143";
    const PFS: &'static [u32] = &[407];
    const KERNELS: &'static [&'static str] = &[crate::cuda_uvmap::KERNEL];
    const CPU_ENTRY: &'static str = "kernels::uvmap_color::apply";

    type Input<'a> = UvMapInput<'a>;
    type Output = Image;

    fn cpu(input: &Self::Input<'_>) -> Result<Image, Refusal> {
        let field = uv_field_image(input.source.width, input.source.height, input.field)?;
        uvmap_color::apply(input.source, &field, input.channel, input.catmull)
    }

    fn cuda(input: &Self::Input<'_>) -> Result<(Image, Vec<Dispatch>), CudaError> {
        #[cfg(windows)]
        {
            let gpu = crate::cuda_uvmap::Uvmap::open()?;
            gpu.apply(input.source, input.field, input.channel, input.catmull)
        }
        #[cfg(not(windows))]
        {
            let _ = input;
            Err(CudaError::Unavailable("NVIDIA CUDA host"))
        }
    }
}

pub struct Gloss;

pub struct GlossInput<'a> {
    pub source: &'a Image,
    pub masks_r: [&'a [u8]; 3],
    pub extra_masks_r: [&'a [u8]; 3],
    pub native_percent: f32,
}

impl CudaEffect for Gloss {
    const NAME: &'static str = "gloss_pass";
    const PFS: &'static [u32] = &[8068];
    const KERNELS: &'static [&'static str] = &[crate::cuda_gloss::KERNEL];
    const CPU_ENTRY: &'static str = "kernels::skin_models::gloss_apply";

    type Input<'a> = GlossInput<'a>;
    type Output = Image;

    fn cpu(input: &Self::Input<'_>) -> Result<Image, Refusal> {
        skin_models::gloss_apply(
            input.source,
            input.masks_r,
            input.extra_masks_r,
            input.native_percent,
        )
    }

    fn cuda(input: &Self::Input<'_>) -> Result<(Image, Vec<Dispatch>), CudaError> {
        #[cfg(windows)]
        {
            let gpu = crate::cuda_gloss::Gloss::open()?;
            gpu.apply(
                input.source,
                input.masks_r,
                input.extra_masks_r,
                input.native_percent,
            )
        }
        #[cfg(not(windows))]
        {
            let _ = input;
            Err(CudaError::Unavailable("NVIDIA CUDA host"))
        }
    }
}

// ---------------------------------------------------------------------------
// PF21015 / P15 / PF90005 / PF90007
// ---------------------------------------------------------------------------

pub struct SkinTint;

pub struct SkinTintInput<'a> {
    pub source: &'a Image,
    pub mask_r: &'a [u8],
    pub tint_green: &'a [u8],
    pub tint_magenta: &'a [u8],
    pub ui: f32,
}

impl CudaEffect for SkinTint {
    const NAME: &'static str = "skin_tint_pf21015";
    const PFS: &'static [u32] = &[21015];
    const KERNELS: &'static [&'static str] = &[crate::cuda_lut::KERNEL];
    const CPU_ENTRY: &'static str = "kernels::face_detail::skin_tint";

    type Input<'a> = SkinTintInput<'a>;
    type Output = Image;

    fn cpu(input: &Self::Input<'_>) -> Result<Image, Refusal> {
        face_detail::skin_tint(
            input.source,
            input.mask_r,
            input.tint_green,
            input.tint_magenta,
            input.ui,
        )
    }

    fn cuda(input: &Self::Input<'_>) -> Result<(Image, Vec<Dispatch>), CudaError> {
        #[cfg(windows)]
        {
            let gpu = crate::cuda_lut::SkinLut::open()?;
            gpu.tint(
                input.source,
                input.mask_r,
                input.tint_green,
                input.tint_magenta,
                input.ui,
            )
            .map(|(image, dispatch)| (image, vec![dispatch]))
        }
        #[cfg(not(windows))]
        {
            let _ = input;
            Err(CudaError::Unavailable("NVIDIA CUDA host"))
        }
    }
}

pub struct P15FacialSmooth;

pub struct P15Input<'a> {
    pub source: &'a Image,
    pub base: &'a Image,
    pub residual: &'a Image,
    pub mask_r: &'a [u8],
    pub mask_b: &'a [u8],
    pub skin_mask: &'a [u8],
    pub pf: u32,
    pub pf_value: f32,
    pub uniforms: facial_smooth::Uniforms,
}

impl CudaEffect for P15FacialSmooth {
    const NAME: &'static str = "p15_facial_smooth";
    const PFS: &'static [u32] = &[90023, 90024, 21024];
    // The convenience entry dispatches the composite kernel. Surface, Gauss
    // and box blur remain separate `run_pass` calls in the same family.
    const KERNELS: &'static [&'static str] = &[crate::cuda::COMPOSITE];
    const CPU_ENTRY: &'static str = "kernels::facial_smooth::apply";

    type Input<'a> = P15Input<'a>;
    type Output = Image;

    fn cpu(input: &Self::Input<'_>) -> Result<Image, Refusal> {
        facial_smooth::apply(
            input.source,
            input.base,
            input.residual,
            input.mask_r,
            input.mask_b,
            input.skin_mask,
            input.uniforms,
        )
    }

    fn cuda(input: &Self::Input<'_>) -> Result<(Image, Vec<Dispatch>), CudaError> {
        #[cfg(windows)]
        {
            let gpu = crate::cuda::Nvidia::open()?;
            let (image, dispatch) = gpu.facial_smooth(
                input.source,
                input.base,
                input.residual,
                input.mask_r,
                input.mask_b,
                input.skin_mask,
                input.pf,
                input.pf_value,
                &input.uniforms,
            )?;
            Ok((image, vec![dispatch]))
        }
        #[cfg(not(windows))]
        {
            let _ = input;
            Err(CudaError::Unavailable("NVIDIA CUDA host"))
        }
    }
}

pub struct SkinAdjustLut;

pub struct SkinLutInput<'a> {
    pub source: &'a Image,
    /// Same-job skin mask, one byte per source pixel. An empty or mismatched
    /// plane is refused; it is never treated as "apply everywhere".
    pub mask_r: &'a [u8],
    /// Packed 512x512x3 atlas: 8x8 tiles of 64x64, selected by blue.
    pub lut_rgb512: &'a [u8],
    /// Stored `degree` for PF90005/PF90007, already in `0.0..=1.0`.
    pub mix: f32,
    /// [`PF_SKIN_WHITEN`] or [`PF_SKIN_ROSY`]. Both share the fixed-point law.
    /// PF30096 is refused here and served by [`SkinTemperature`].
    pub pf: u32,
}

impl CudaEffect for SkinAdjustLut {
    const NAME: &'static str = "skin_adjust_lut";
    const PFS: &'static [u32] = SKIN_ADJUST_PFS;
    const KERNELS: &'static [&'static str] = &[crate::cuda_lut::KERNEL];
    const CPU_ENTRY: &'static str = "kernels::makeup::skin_adjust_lut";

    type Input<'a> = SkinLutInput<'a>;
    type Output = Image;

    fn cpu(input: &Self::Input<'_>) -> Result<Image, Refusal> {
        // The CPU lane used to ignore `pf`, so a PF outside this adapter ran
        // the fixed-point law while the CUDA lane refused it. Validate both
        // lanes identically; `pf` is the effect identity, not a comment.
        check_skin_adjust_pf(input.pf)?;
        check_skin_mask(input.source, input.mask_r)?;
        makeup::skin_adjust_lut(input.source, input.mask_r, input.lut_rgb512, input.mix)
    }

    fn cuda(input: &Self::Input<'_>) -> Result<(Image, Vec<Dispatch>), CudaError> {
        check_skin_adjust_pf(input.pf).map_err(CudaError::Refused)?;
        check_skin_mask(input.source, input.mask_r).map_err(CudaError::Refused)?;
        #[cfg(windows)]
        {
            let gpu = crate::cuda_lut::SkinLut::open()?;
            gpu.skin_adjust(
                input.source,
                input.mask_r,
                input.lut_rgb512,
                input.mix,
                input.pf,
            )
            .map(|(image, dispatch)| (image, vec![dispatch]))
        }
        #[cfg(not(windows))]
        {
            let _ = input;
            Err(CudaError::Unavailable("NVIDIA CUDA host"))
        }
    }
}

/// PF30096 skin temperature.
///
/// This is deliberately not [`SkinAdjustLut`]. The CPU oracle is
/// `kernels::face_detail::skin_temperature`: f64 LUT sampling, f64 blend and
/// ties-to-even bytes. Folding it into the fixed-point SkinAdjustV2 adapter
/// would keep the mask semantics but silently change pixel bytes.
pub struct SkinTemperature;

pub struct SkinTemperatureInput<'a> {
    pub source: &'a Image,
    /// Same-job skin mask, one byte per source pixel. Empty or mismatched
    /// planes are refused, never expanded to a full-frame mask.
    pub mask_r: &'a [u8],
    /// Cold atlas, used when `ui < 0`.
    pub cold_lut: &'a [u8],
    /// Warm atlas, used when `ui >= 0`.
    pub warm_lut: &'a [u8],
    /// Signed vendor UI in `-100.0..=100.0`. The stored `degree` in `0.0..=1.0`
    /// maps as `((degree - 0.5) * 200.0)`, so `0.5` is the identity.
    pub ui: f32,
}

impl CudaEffect for SkinTemperature {
    const NAME: &'static str = "skin_temperature_pf30096";
    const PFS: &'static [u32] = &[PF_SKIN_TEMPERATURE];
    const KERNELS: &'static [&'static str] = &[crate::cuda_lut::TEMPERATURE_KERNEL];
    const CPU_ENTRY: &'static str = "kernels::face_detail::skin_temperature";

    type Input<'a> = SkinTemperatureInput<'a>;
    type Output = Image;

    fn cpu(input: &Self::Input<'_>) -> Result<Image, Refusal> {
        check_skin_mask(input.source, input.mask_r)?;
        face_detail::skin_temperature(
            input.source,
            input.mask_r,
            input.cold_lut,
            input.warm_lut,
            input.ui,
        )
    }

    fn cuda(input: &Self::Input<'_>) -> Result<(Image, Vec<Dispatch>), CudaError> {
        check_skin_mask(input.source, input.mask_r).map_err(CudaError::Refused)?;
        #[cfg(windows)]
        {
            let gpu = crate::cuda_lut::SkinLut::open()?;
            gpu.temperature(
                input.source,
                input.mask_r,
                input.cold_lut,
                input.warm_lut,
                input.ui,
            )
            .map(|(image, dispatch)| (image, vec![dispatch]))
        }
        #[cfg(not(windows))]
        {
            let _ = input;
            Err(CudaError::Unavailable("NVIDIA CUDA host"))
        }
    }
}

// ---------------------------------------------------------------------------
// PF21026 / PF90002 / PF90010 / PF90033 / PF30026 / PF30009
// ---------------------------------------------------------------------------

pub struct Beard;

pub struct BeardInput<'a> {
    pub source: &'a Image,
    pub repair: &'a Image,
    pub mask_a: &'a [u8],
    pub mask_b: &'a [u8],
    pub strength: f32,
}

impl CudaEffect for Beard {
    const NAME: &'static str = "beard_blend";
    const PFS: &'static [u32] = &[21026];
    const KERNELS: &'static [&'static str] = &[crate::cuda_beard::KERNEL];
    const CPU_ENTRY: &'static str = "kernels::beard::apply";

    type Input<'a> = BeardInput<'a>;
    type Output = Image;

    fn cpu(input: &Self::Input<'_>) -> Result<Image, Refusal> {
        beard::apply(
            input.source,
            input.repair,
            input.mask_a,
            input.mask_b,
            input.strength,
        )
    }

    fn cuda(input: &Self::Input<'_>) -> Result<(Image, Vec<Dispatch>), CudaError> {
        #[cfg(windows)]
        {
            let gpu = crate::cuda_beard::Beard::open()?;
            gpu.apply(
                input.source,
                input.repair,
                input.mask_a,
                input.mask_b,
                input.strength,
            )
        }
        #[cfg(not(windows))]
        {
            let _ = input;
            Err(CudaError::Unavailable("NVIDIA CUDA host"))
        }
    }
}

pub struct MoistureFace;

pub struct MoistureFaceInput<'a> {
    pub source: &'a Image,
    pub mask_rgba: &'a [u8],
    pub blur_y: &'a [u8],
    pub ui: f32,
    pub pivot: f32,
    pub gain: f32,
    pub channel: MaskChannel,
    pub skin_map_width: usize,
    pub skin_map_height: usize,
    pub skin_map: &'a [f32],
    pub hardlight: &'a [f32],
    pub beauty: &'a [f32],
}

impl CudaEffect for MoistureFace {
    const NAME: &'static str = "moisture_face";
    const PFS: &'static [u32] = &[90002];
    const KERNELS: &'static [&'static str] = &[crate::cuda_moisture::FACE_KERNEL];
    const CPU_ENTRY: &'static str = "kernels::moisture::face_apply";

    type Input<'a> = MoistureFaceInput<'a>;
    type Output = Image;

    fn cpu(input: &Self::Input<'_>) -> Result<Image, Refusal> {
        let params = FaceParams {
            ui: input.ui,
            pivot: input.pivot,
            gain: input.gain,
        };
        let skin_map = SkinMap {
            width: input.skin_map_width,
            height: input.skin_map_height,
            samples: input.skin_map,
        };
        moisture::face_apply(
            input.source,
            input.mask_rgba,
            input.blur_y,
            &params,
            input.channel,
            &skin_map,
            &Lut1D {
                samples: input.hardlight,
            },
            &Lut1D {
                samples: input.beauty,
            },
        )
    }

    fn cuda(input: &Self::Input<'_>) -> Result<(Image, Vec<Dispatch>), CudaError> {
        #[cfg(windows)]
        {
            let params = FaceParams {
                ui: input.ui,
                pivot: input.pivot,
                gain: input.gain,
            };
            let skin_map = SkinMap {
                width: input.skin_map_width,
                height: input.skin_map_height,
                samples: input.skin_map,
            };
            let gpu = crate::cuda_moisture::Moisture::open()?;
            gpu.face_apply(
                input.source,
                input.mask_rgba,
                input.blur_y,
                &params,
                input.channel,
                &skin_map,
                &Lut1D {
                    samples: input.hardlight,
                },
                &Lut1D {
                    samples: input.beauty,
                },
            )
        }
        #[cfg(not(windows))]
        {
            let _ = input;
            Err(CudaError::Unavailable("NVIDIA CUDA host"))
        }
    }
}

pub struct MoistureBody;

pub struct MoistureBodyInput<'a> {
    pub source: &'a Image,
    pub weight_skin: &'a [f32],
    pub weight_dog: &'a [f32],
    pub beauty: &'a [f32],
    pub degree: f32,
    pub roi: (u32, u32, u32, u32),
}

impl CudaEffect for MoistureBody {
    const NAME: &'static str = "moisture_body";
    const PFS: &'static [u32] = &[90010];
    const KERNELS: &'static [&'static str] = &[crate::cuda_moisture::BODY_KERNEL];
    const CPU_ENTRY: &'static str = "kernels::moisture::body_apply";

    type Input<'a> = MoistureBodyInput<'a>;
    type Output = Image;

    fn cpu(input: &Self::Input<'_>) -> Result<Image, Refusal> {
        moisture::body_apply(
            input.source,
            input.weight_skin,
            input.weight_dog,
            &Lut1D {
                samples: input.beauty,
            },
            input.degree,
            input.roi,
        )
    }

    fn cuda(input: &Self::Input<'_>) -> Result<(Image, Vec<Dispatch>), CudaError> {
        #[cfg(windows)]
        {
            let gpu = crate::cuda_moisture::Moisture::open()?;
            gpu.body_apply(
                input.source,
                input.weight_skin,
                input.weight_dog,
                &Lut1D {
                    samples: input.beauty,
                },
                input.degree,
                input.roi,
            )
        }
        #[cfg(not(windows))]
        {
            let _ = input;
            Err(CudaError::Unavailable("NVIDIA CUDA host"))
        }
    }
}

pub struct MakeupLayer;

pub struct MakeupInput<'a> {
    pub source: &'a Image,
    pub material: &'a Image,
    pub owner_mask: &'a Image,
    pub mask_uv: &'a [[f32; 2]],
    pub material_uv: &'a [[f32; 2]],
    pub params: ColorMaterialParams,
}

impl CudaEffect for MakeupLayer {
    const NAME: &'static str = "makeup_layer";
    const PFS: &'static [u32] = &[90033];
    const KERNELS: &'static [&'static str] = &[crate::cuda_makeup::KERNEL];
    const CPU_ENTRY: &'static str = "kernels::makeup_material::apply_image_layer_dual";

    type Input<'a> = MakeupInput<'a>;
    type Output = Image;

    fn cpu(input: &Self::Input<'_>) -> Result<Image, Refusal> {
        makeup_material::apply_image_layer_dual(
            input.source,
            input.material,
            input.owner_mask,
            input.mask_uv,
            input.material_uv,
            input.params,
        )
    }

    fn cuda(input: &Self::Input<'_>) -> Result<(Image, Vec<Dispatch>), CudaError> {
        #[cfg(windows)]
        {
            let gpu = crate::cuda_makeup::MakeupLayer::open()?;
            gpu.apply_image_layer_dual(
                input.source,
                input.material,
                input.owner_mask,
                input.mask_uv,
                input.material_uv,
                input.params,
            )
        }
        #[cfg(not(windows))]
        {
            let _ = input;
            Err(CudaError::Unavailable("NVIDIA CUDA host"))
        }
    }
}

pub struct TeethBlend;

pub struct TeethBlendInput<'a> {
    pub original: &'a Image,
    pub effect: &'a Image,
    pub mask: &'a [u8],
}

impl CudaEffect for TeethBlend {
    const NAME: &'static str = "teeth_blend";
    const PFS: &'static [u32] = &[30026];
    const KERNELS: &'static [&'static str] = &[crate::cuda_teeth_blend::KERNEL];
    const CPU_ENTRY: &'static str = "kernels::teeth_blend::apply";

    type Input<'a> = TeethBlendInput<'a>;
    type Output = Image;

    fn cpu(input: &Self::Input<'_>) -> Result<Image, Refusal> {
        teeth_blend::apply(input.original, input.effect, input.mask)
    }

    fn cuda(input: &Self::Input<'_>) -> Result<(Image, Vec<Dispatch>), CudaError> {
        #[cfg(windows)]
        {
            let gpu = crate::cuda_teeth_blend::TeethBlend::open()?;
            gpu.apply(input.original, input.effect, input.mask)
        }
        #[cfg(not(windows))]
        {
            let _ = input;
            Err(CudaError::Unavailable("NVIDIA CUDA host"))
        }
    }
}

pub struct TextureBlend;

pub struct TextureBlendInput<'a> {
    pub original: &'a Image,
    pub effect: &'a Image,
    pub mask: &'a [u8],
    pub effect_uv: Option<&'a [[f32; 2]]>,
    pub params: NormalBlend,
}

impl CudaEffect for TextureBlend {
    const NAME: &'static str = "texture_blend";
    const PFS: &'static [u32] = &[30009];
    const KERNELS: &'static [&'static str] = &[crate::cuda_texture_blend::KERNEL];
    const CPU_ENTRY: &'static str = "kernels::texture_mask_blend::apply";

    type Input<'a> = TextureBlendInput<'a>;
    type Output = Image;

    fn cpu(input: &Self::Input<'_>) -> Result<Image, Refusal> {
        texture_mask_blend::apply(
            input.original,
            input.effect,
            input.mask,
            input.effect_uv,
            input.params,
        )
    }

    fn cuda(input: &Self::Input<'_>) -> Result<(Image, Vec<Dispatch>), CudaError> {
        #[cfg(windows)]
        {
            let gpu = crate::cuda_texture_blend::Blend::open()?;
            gpu.apply_with_dispatch(
                input.original,
                input.effect,
                input.mask,
                input.effect_uv,
                input.params,
            )
            .map(|(image, dispatch)| (image, vec![dispatch]))
        }
        #[cfg(not(windows))]
        {
            let _ = input;
            Err(CudaError::Unavailable("NVIDIA CUDA host"))
        }
    }
}

// ---------------------------------------------------------------------------
// PF100007 / PF8033 / PF90116
// ---------------------------------------------------------------------------

pub struct SmilePf100007;

pub struct SmileInput<'a> {
    pub source_bgra: &'a [u8],
    pub width: u32,
    pub height: u32,
    pub degree: f32,
    pub lip_mask: &'a [u8],
    pub mouth_mask: &'a [u8],
    pub model_dx: &'a [f32],
    pub model_dy: &'a [f32],
    pub roi: Rect,
}

impl CudaEffect for SmilePf100007 {
    const NAME: &'static str = "smile_pf100007";
    const PFS: &'static [u32] = &[100007];
    const KERNELS: &'static [&'static str] = &[crate::cuda_smile::KERNEL];
    const CPU_ENTRY: &'static str = "kernels::smile_warp::pf100007_apply";

    type Input<'a> = SmileInput<'a>;
    type Output = Vec<u8>;

    fn cpu(input: &Self::Input<'_>) -> Result<Vec<u8>, Refusal> {
        smile_warp::pf100007_apply(
            input.source_bgra,
            input.width,
            input.height,
            input.degree,
            input.lip_mask,
            input.mouth_mask,
            input.model_dx,
            input.model_dy,
            input.roi,
        )
        .map_err(smile_refusal)
    }

    fn cuda(input: &Self::Input<'_>) -> Result<(Vec<u8>, Vec<Dispatch>), CudaError> {
        #[cfg(windows)]
        {
            let gpu = crate::cuda_smile::Smile::open()?;
            gpu.apply(
                input.source_bgra,
                input.width,
                input.height,
                input.degree,
                input.lip_mask,
                input.mouth_mask,
                input.model_dx,
                input.model_dy,
                input.roi,
            )
        }
        #[cfg(not(windows))]
        {
            let _ = input;
            Err(CudaError::Unavailable("NVIDIA CUDA host"))
        }
    }
}

pub struct SmilePf8033;

pub struct SmileMaskInput<'a> {
    pub source_bgra: &'a [u8],
    pub width: u32,
    pub height: u32,
    pub dx: &'a [f32],
    pub dy: &'a [f32],
    pub mask: &'a [u8],
    pub degree01: f32,
}

impl CudaEffect for SmilePf8033 {
    const NAME: &'static str = "smile_pf8033";
    const PFS: &'static [u32] = &[8033];
    const KERNELS: &'static [&'static str] = &[crate::cuda_smile::MASK_KERNEL];
    const CPU_ENTRY: &'static str = "kernels::smile_warp::pf8033_dense_warp";

    type Input<'a> = SmileMaskInput<'a>;
    type Output = Vec<u8>;

    fn cpu(input: &Self::Input<'_>) -> Result<Vec<u8>, Refusal> {
        smile_warp::pf8033_dense_warp(
            input.source_bgra,
            input.width,
            input.height,
            input.dx,
            input.dy,
            input.mask,
            input.degree01,
        )
        .map_err(smile_refusal)
    }

    fn cuda(input: &Self::Input<'_>) -> Result<(Vec<u8>, Vec<Dispatch>), CudaError> {
        #[cfg(windows)]
        {
            let gpu = crate::cuda_smile::Smile::open()?;
            gpu.apply_pf8033(
                input.source_bgra,
                input.width,
                input.height,
                input.dx,
                input.dy,
                input.mask,
                input.degree01,
            )
        }
        #[cfg(not(windows))]
        {
            let _ = input;
            Err(CudaError::Unavailable("NVIDIA CUDA host"))
        }
    }
}

pub struct EyeBag;

pub struct EyeBagInput<'a> {
    pub source: &'a Image,
    pub color3: &'a [f32],
    pub response: &'a [f32],
    pub degree: f32,
}

impl CudaEffect for EyeBag {
    const NAME: &'static str = "eye_bag_compose";
    const PFS: &'static [u32] = &[90116];
    const KERNELS: &'static [&'static str] = &[crate::cuda_eye_bag::KERNEL];
    const CPU_ENTRY: &'static str = "kernels::eye_bag::compose_field_image_pf90116";

    type Input<'a> = EyeBagInput<'a>;
    type Output = Image;

    fn cpu(input: &Self::Input<'_>) -> Result<Image, Refusal> {
        eye_bag::compose_field_image_pf90116(
            input.source,
            input.color3,
            input.response,
            input.degree,
        )
    }

    fn cuda(input: &Self::Input<'_>) -> Result<(Image, Vec<Dispatch>), CudaError> {
        #[cfg(windows)]
        {
            let gpu = crate::cuda_eye_bag::EyeBag::open()?;
            gpu.compose_field(input.source, input.color3, input.response, input.degree)
        }
        #[cfg(not(windows))]
        {
            let _ = input;
            Err(CudaError::Unavailable("NVIDIA CUDA host"))
        }
    }
}

pub struct MeshAttribute;

pub struct MeshAttributeInput<'a> {
    pub width: u32,
    pub height: u32,
    pub dest: &'a [[f32; 2]],
    pub attr: &'a [[f32; 2]],
    pub faces: &'a [u32],
}

impl CudaEffect for MeshAttribute {
    const NAME: &'static str = "mesh_attribute";
    const PFS: &'static [u32] = &[8033];
    const KERNELS: &'static [&'static str] = &[
        crate::cuda_mesh_attribute::SELECT_KERNEL,
        crate::cuda_mesh_attribute::RESOLVE_KERNEL,
    ];
    const CPU_ENTRY: &'static str = "kernels::mesh_attribute::rasterize";

    type Input<'a> = MeshAttributeInput<'a>;
    type Output = DenseAttribute;

    fn cpu(input: &Self::Input<'_>) -> Result<DenseAttribute, Refusal> {
        mesh_attribute::rasterize(
            input.width,
            input.height,
            input.dest,
            input.attr,
            input.faces,
        )
    }

    fn cuda(input: &Self::Input<'_>) -> Result<(DenseAttribute, Vec<Dispatch>), CudaError> {
        #[cfg(windows)]
        {
            let gpu = crate::cuda_mesh_attribute::MeshAttribute::open()?;
            gpu.rasterize(
                input.width,
                input.height,
                input.dest,
                input.attr,
                input.faces,
            )
        }
        #[cfg(not(windows))]
        {
            let _ = input;
            Err(CudaError::Unavailable("NVIDIA CUDA host"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LUT_BYTES: usize = crate::cuda_lut::LUT_BYTES;

    fn flat_lut(value: u8) -> Vec<u8> {
        vec![value; LUT_BYTES]
    }

    /// Deterministic frame whose channels and alpha are all distinct and well
    /// below the flat atlas value, so a wrongly applied effect is visible.
    fn varied(width: u32, height: u32) -> Image {
        let mut bytes = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                bytes.extend_from_slice(&[
                    (10 + x) as u8,
                    (20 + y) as u8,
                    30,
                    (40 + x + y) as u8,
                ]);
            }
        }
        Image::new(width, height, bytes).expect("varied frame")
    }

    /// Real packed atlas from the private `metal_skin` fixture set.
    fn real_atlas(name: &str) -> Vec<u8> {
        let path = crate::private_assets::path(&format!(
            "fixtures/portrait/metal_skin/atlases/{name}.rgb8"
        ))
        .expect("needs private-assets/");
        let bytes = std::fs::read(&path)
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        assert_eq!(bytes.len(), LUT_BYTES, "{name} atlas size");
        bytes
    }

    #[test]
    fn skin_adjust_refuses_a_missing_or_mismatched_mask() {
        let source = varied(3, 2);
        let lut = flat_lut(200);
        let empty: [u8; 0] = [];
        let input = SkinLutInput {
            source: &source,
            mask_r: &empty,
            lut_rgb512: &lut,
            mix: 1.0,
            pf: PF_SKIN_WHITEN,
        };
        assert_eq!(
            route::<SkinAdjustLut>(&input, Backend::Cpu),
            Err(RouteError::Cpu(Refusal::MissingInput("skin mask"))),
            "an absent mask must never become a full-frame application"
        );

        let short = vec![255u8; source.pixel_count() - 1];
        let input = SkinLutInput {
            mask_r: &short,
            ..input
        };
        assert_eq!(
            route::<SkinAdjustLut>(&input, Backend::Cpu),
            Err(RouteError::Cpu(Refusal::ShapeMismatch("mask_r")))
        );
    }

    #[test]
    fn skin_adjust_zero_mask_keeps_the_source() {
        let source = varied(7, 5);
        let mask = vec![0u8; source.pixel_count()];
        let lut = flat_lut(200);
        for (pf, mix) in [(PF_SKIN_WHITEN, 1.0f32), (PF_SKIN_ROSY, 0.9)] {
            let input = SkinLutInput {
                source: &source,
                mask_r: &mask,
                lut_rgb512: &lut,
                mix,
                pf,
            };
            let routed = route::<SkinAdjustLut>(&input, Backend::Cpu).unwrap();
            assert_eq!(routed.backend, BackendUsed::Cpu);
            assert_eq!(routed.output, source, "PF{pf} zero mask must be identity");
        }
    }

    #[test]
    fn skin_adjust_mask_boundary_is_local_and_preserves_alpha() {
        let (width, height) = (7u32, 5u32);
        let source = varied(width, height);
        let lut = flat_lut(200);
        let mut mask = vec![0u8; source.pixel_count()];
        let (x0, y0, x1, y1) = (2u32, 1u32, 5u32, 4u32);
        for y in y0..y1 {
            for x in x0..x1 {
                mask[(y * width + x) as usize] = 255;
            }
        }
        let input = SkinLutInput {
            source: &source,
            mask_r: &mask,
            lut_rgb512: &lut,
            mix: 1.0,
            pf: PF_SKIN_ROSY,
        };
        let output = route::<SkinAdjustLut>(&input, Backend::Cpu).unwrap().output;
        for y in 0..height {
            for x in 0..width {
                let index = ((y * width + x) * 4) as usize;
                let inside = (x0..x1).contains(&x) && (y0..y1).contains(&y);
                if inside {
                    for channel in 0..3 {
                        assert_eq!(
                            output.pixels[index + channel], 200,
                            "masked pixel ({x},{y}) channel {channel}"
                        );
                    }
                } else {
                    for channel in 0..4 {
                        assert_eq!(
                            output.pixels[index + channel],
                            source.pixels[index + channel],
                            "unmasked pixel ({x},{y}) channel {channel} must not move"
                        );
                    }
                }
                assert_eq!(
                    output.pixels[index + 3],
                    source.pixels[index + 3],
                    "alpha at ({x},{y}) must be copied"
                );
            }
        }
    }

    #[test]
    fn skin_adjust_pf_is_validated_before_the_fixed_point_law() {
        let source = Image::solid(1, 1, [10, 20, 30, 255]);
        let mask = [255u8; 1];
        let lut = flat_lut(200);
        for pf in SKIN_ADJUST_PFS.iter().copied() {
            let input = SkinLutInput {
                source: &source,
                mask_r: &mask,
                lut_rgb512: &lut,
                mix: 0.0,
                pf,
            };
            assert_eq!(
                route::<SkinAdjustLut>(&input, Backend::Cpu).unwrap().output,
                source,
                "PF{pf} at mix 0 must be identity"
            );
        }
        for pf in [PF_SKIN_TEMPERATURE, 90006, 21015] {
            let input = SkinLutInput {
                source: &source,
                mask_r: &mask,
                lut_rgb512: &lut,
                mix: 0.5,
                pf,
            };
            assert_eq!(
                route::<SkinAdjustLut>(&input, Backend::Cpu),
                Err(RouteError::Cpu(Refusal::UnknownEffect(pf))),
                "PF{pf} is not the fixed-point SkinAdjust law"
            );
            assert_eq!(check_skin_adjust_pf(pf), Err(Refusal::UnknownEffect(pf)));
        }
    }

    #[test]
    fn skin_temperature_degree_maps_to_signed_ui() {
        assert_eq!(skin_temperature_ui(0.5).unwrap(), 0.0);
        assert_eq!(skin_temperature_ui(0.0).unwrap(), -100.0);
        assert_eq!(skin_temperature_ui(1.0).unwrap(), 100.0);
        assert_eq!(skin_temperature_ui(0.25).unwrap(), -50.0);
        assert_eq!(skin_temperature_ui(0.75).unwrap(), 50.0);
        assert_eq!(skin_temperature_ui(-0.5).unwrap(), -100.0);
        assert_eq!(skin_temperature_ui(1.5).unwrap(), 100.0);
        for degree in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                skin_temperature_ui(degree),
                Err(Refusal::ValueOutOfRange("degree"))
            );
        }
    }

    fn temperature_input<'a>(
        source: &'a Image,
        mask: &'a [u8],
        cold: &'a [u8],
        warm: &'a [u8],
        ui: f32,
    ) -> SkinTemperatureInput<'a> {
        SkinTemperatureInput {
            source,
            mask_r: mask,
            cold_lut: cold,
            warm_lut: warm,
            ui,
        }
    }

    #[test]
    fn skin_temperature_zero_ui_is_identity_and_sign_selects_the_atlas() {
        let source = varied(2, 2);
        let mask = vec![255u8; source.pixel_count()];
        let cold = flat_lut(0);
        let warm = flat_lut(255);

        assert_eq!(
            route::<SkinTemperature>(
                &temperature_input(&source, &mask, &cold, &warm, 0.0),
                Backend::Cpu
            )
            .unwrap()
            .output,
            source,
            "stored degree 0.5 maps to ui 0 and must not move pixels"
        );

        let cold_out = route::<SkinTemperature>(
            &temperature_input(&source, &mask, &cold, &warm, -100.0),
            Backend::Cpu,
        )
        .unwrap()
        .output;
        let warm_out = route::<SkinTemperature>(
            &temperature_input(&source, &mask, &cold, &warm, 100.0),
            Backend::Cpu,
        )
        .unwrap()
        .output;
        for pixel in 0..source.pixel_count() {
            for channel in 0..3 {
                assert_eq!(cold_out.pixels[pixel * 4 + channel], 0);
                assert_eq!(warm_out.pixels[pixel * 4 + channel], 255);
            }
            assert_eq!(cold_out.pixels[pixel * 4 + 3], source.pixels[pixel * 4 + 3]);
            assert_eq!(warm_out.pixels[pixel * 4 + 3], source.pixels[pixel * 4 + 3]);
        }
        assert_ne!(cold_out, warm_out);
    }

    #[test]
    fn skin_temperature_refuses_missing_mask_and_out_of_range_ui() {
        let source = varied(2, 2);
        let cold = flat_lut(0);
        let warm = flat_lut(255);
        let empty: [u8; 0] = [];
        let input = SkinTemperatureInput {
            source: &source,
            mask_r: &empty,
            cold_lut: &cold,
            warm_lut: &warm,
            ui: 10.0,
        };
        assert_eq!(
            route::<SkinTemperature>(&input, Backend::Cpu),
            Err(RouteError::Cpu(Refusal::MissingInput("skin mask")))
        );

        let mask = vec![255u8; source.pixel_count()];
        for ui in [101.0f32, -101.0, f32::NAN] {
            let input = SkinTemperatureInput {
                source: &source,
                mask_r: &mask,
                cold_lut: &cold,
                warm_lut: &warm,
                ui,
            };
            assert_eq!(
                route::<SkinTemperature>(&input, Backend::Cpu),
                Err(RouteError::Cpu(Refusal::ValueOutOfRange("ui")))
            );
        }

        let zero = vec![0u8; source.pixel_count()];
        let input = SkinTemperatureInput {
            source: &source,
            mask_r: &zero,
            cold_lut: &cold,
            warm_lut: &warm,
            ui: 80.0,
        };
        assert_eq!(
            route::<SkinTemperature>(&input, Backend::Cpu)
                .unwrap()
                .output,
            source,
            "a zero skin mask must keep the source"
        );
    }

    #[test]
    fn skin_temperature_is_discoverable_outside_the_locked_sixteen() {
        assert!(
            ADAPTERS
                .iter()
                .all(|meta| meta.name != "skin_temperature_pf30096"),
            "the sixteen-row audit list is locked by tests/effect_router.rs"
        );
        let meta = adapter("skin_temperature_pf30096").expect("PF30096 adapter");
        assert_eq!(meta.pfs.len(), 1);
        assert_eq!(meta.pfs[0], PF_SKIN_TEMPERATURE);
        assert_eq!(meta.kernels, &[crate::cuda_lut::TEMPERATURE_KERNEL][..]);
        assert_eq!(meta.cpu_entry, "kernels::face_detail::skin_temperature");
    }

    /// No Metal device is needed to lock the source-level contract: the kernel
    /// must copy the source before any mask-gated write, and an absent mask
    /// must fall through to that copy.
    #[test]
    fn metal_whiten_kernel_treats_an_absent_mask_as_identity() {
        const MSL: &str = include_str!("../native/metal/o3b_masked_lut_whiten.metal");
        assert!(MSL.contains("constant uint O3_WHITEN_NO_MASK"));
        assert!(MSL.contains("(p.flags & O3_WHITEN_NO_MASK) != 0u"));
        assert!(MSL.contains("p.mask_width == 0u"));
        assert!(MSL.contains("mask_dx >= p.mask_width"));
        let copy = MSL
            .find("destination_bgra[index + 0u] = b;")
            .expect("unconditional source copy");
        let gate = MSL
            .find("(p.flags & O3_WHITEN_NO_MASK) != 0u")
            .expect("no-mask gate");
        assert!(
            copy < gate,
            "the source copy must precede every mask-gated write"
        );
    }

    #[test]
    #[cfg_attr(not(aurora_private_assets), ignore = "needs private-assets/")]
    fn real_atlases_match_the_router_cpu_oracle_and_preserve_alpha() {
        let whiten = real_atlas("whiten");
        let ruddy = real_atlas("ruddy");
        let source = varied(9, 7);
        let mask: Vec<u8> = (0..source.pixel_count())
            .map(|index| [0u8, 64, 128, 255][index % 4])
            .collect();
        for (pf, lut) in [
            (PF_SKIN_WHITEN, whiten.as_slice()),
            (PF_SKIN_ROSY, ruddy.as_slice()),
        ] {
            let mix = 0.73f32;
            let input = SkinLutInput {
                source: &source,
                mask_r: &mask,
                lut_rgb512: lut,
                mix,
                pf,
            };
            let routed = route::<SkinAdjustLut>(&input, Backend::Cpu).unwrap();
            assert_eq!(routed.backend, BackendUsed::Cpu);
            assert_eq!(
                routed.output,
                crate::kernels::makeup::skin_adjust_lut(&source, &mask, lut, mix).unwrap(),
                "PF{pf} router must call the fixed-point oracle unchanged"
            );
            for (actual, original) in routed
                .output
                .pixels
                .chunks_exact(4)
                .zip(source.pixels.chunks_exact(4))
            {
                assert_eq!(actual[3], original[3], "PF{pf} alpha");
            }
        }
    }

    #[test]
    #[cfg(windows)]
    #[cfg_attr(not(aurora_private_assets), ignore = "needs private-assets/")]
    fn real_atlas_router_cuda_is_byte_identical_to_cpu() {
        let whiten = real_atlas("whiten");
        let ruddy = real_atlas("ruddy");
        let source = varied(9, 7);
        let mask: Vec<u8> = (0..source.pixel_count())
            .map(|index| [0u8, 64, 128, 255][index % 4])
            .collect();

        for (pf, lut) in [
            (PF_SKIN_WHITEN, whiten.as_slice()),
            (PF_SKIN_ROSY, ruddy.as_slice()),
        ] {
            let input = SkinLutInput {
                source: &source,
                mask_r: &mask,
                lut_rgb512: lut,
                mix: 0.73,
                pf,
            };
            let cpu = route::<SkinAdjustLut>(&input, Backend::Cpu).unwrap();
            match route::<SkinAdjustLut>(&input, Backend::Cuda) {
                Ok(gpu) => {
                    assert_eq!(gpu.backend, BackendUsed::Cuda);
                    assert!(!gpu.dispatches.is_empty());
                    assert_eq!(gpu.output, cpu.output, "PF{pf} CPU/GPU mismatch");
                }
                Err(RouteError::Cuda(CudaError::Unavailable(reason))) => {
                    assert!(
                        std::env::var_os("PORTRAIT_CUDA_REQUIRED").is_none(),
                        "CUDA required but unavailable: {reason}"
                    );
                    eprintln!("SKIP_NO_NVIDIA_DRIVER: {reason}");
                    return;
                }
                Err(other) => panic!("NVIDIA path present but broken: {other:?}"),
            }
        }

        // Two distinct real atlases exercise the signed cold/warm selection on
        // the f64 temperature kernel; this is a law check, not a claim that
        // these fixture atlases are the vendor temperature tables.
        for ui in [-42.0f32, 67.5] {
            let input = SkinTemperatureInput {
                source: &source,
                mask_r: &mask,
                cold_lut: whiten.as_slice(),
                warm_lut: ruddy.as_slice(),
                ui,
            };
            let cpu = route::<SkinTemperature>(&input, Backend::Cpu).unwrap();
            match route::<SkinTemperature>(&input, Backend::Cuda) {
                Ok(gpu) => {
                    assert!(!gpu.dispatches.is_empty());
                    assert_eq!(gpu.output, cpu.output, "PF30096 ui {ui} CPU/GPU mismatch");
                }
                Err(RouteError::Cuda(CudaError::Unavailable(reason))) => {
                    assert!(
                        std::env::var_os("PORTRAIT_CUDA_REQUIRED").is_none(),
                        "CUDA required but unavailable: {reason}"
                    );
                    eprintln!("SKIP_NO_NVIDIA_DRIVER: {reason}");
                    return;
                }
                Err(other) => panic!("NVIDIA path present but broken: {other:?}"),
            }
        }
    }
}
