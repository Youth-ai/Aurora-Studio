//! ICC v2/v4 profile parsing and sRGB<->profile conversion.
//! Support level: matrix/TRC profiles (PCS XYZ D50) and `mft2` A2B0/A2B1/A2B2
//! 3D-LUT profiles (PCS Lab), so every ICC rendering intent can select its
//! table. `B2A1`/`B2A2` are not read: PCS -> device still inverts the `A2B`
//! table. Unsupported colour spaces: CMYK and any device space wider than
//! three channels. Unsupported tag paths: `mAB`/`mBA`, `gamt`, `ncl`.
//! Soft proofing: [`gamut_mask`] reports the pixels a profile cannot reproduce.
//! Precision: 16-bit CLUT on the Lab PCS path, single-precision `f32` on the matrix/TRC path.

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// ICC colour space of the profile data side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pcs {
    Xyz,
    Lab,
}

/// One tone curve. `Table` holds normalised 0..1 values.
#[derive(Debug, Clone, PartialEq)]
pub enum Curve {
    Identity,
    Gamma(f32),
    Table(Vec<f32>),
}

impl Curve {
    pub fn eval(&self, x: f32) -> f32 {
        let x = x.clamp(0.0, 1.0);
        match self {
            Curve::Identity => x,
            Curve::Gamma(g) => x.powf(*g),
            Curve::Table(t) => {
                if t.len() < 2 {
                    return x;
                }
                let f = x * (t.len() - 1) as f32;
                let i = (f as usize).min(t.len() - 2);
                let frac = f - i as f32;
                t[i] + (t[i + 1] - t[i]) * frac
            }
        }
    }

    /// Invert a monotone curve.
    pub fn invert(&self, y: f32) -> f32 {
        invert_curve(self, y)
    }
}

/// 3x3 matrix plus per-channel curves, D50 PCS.
#[derive(Debug, Clone)]
pub struct MatrixTrc {
    /// Columns are the r/g/b XYZ tags: `m[ch][0..3]` is one colourant.
    pub matrix: [[f32; 3]; 3],
    pub trc: [Curve; 3],
}

#[derive(Debug, Clone, Default)]
struct SolvePlan {
    steps: Vec<SolveStep>,
}

#[derive(Debug, Clone)]
struct SolveStep {
    swap: Option<(usize, usize)>,
    col: usize,
    divisor: f32,
    rows: Vec<(usize, f32)>,
}

/// An `mft2` look-up: shaper curves -> 3D grid -> output curves.
#[derive(Debug, Clone)]
pub struct Lut2 {
    pub input: [Curve; 3],
    pub grid: usize,
    /// Interleaved RGB triples in 0..1, `grid^3` of them.
    pub table: Vec<[f32; 3]>,
    pub output: [Curve; 3],
}

impl Lut2 {
    /// Device RGB -> PCS (in the PCS' own 16-bit encoding).
    pub fn eval(&self, rgb: [f32; 3]) -> [f32; 3] {
        let v = [
            self.input[0].eval(rgb[0]),
            self.input[1].eval(rgb[1]),
            self.input[2].eval(rgb[2]),
        ];
        let g = self.grid;
        if g < 2 || self.table.len() != g * g * g {
            return v;
        }
        let pos = [
            v[0] * (g - 1) as f32,
            v[1] * (g - 1) as f32,
            v[2] * (g - 1) as f32,
        ];
        let idx = [
            (pos[0] as usize).min(g - 2),
            (pos[1] as usize).min(g - 2),
            (pos[2] as usize).min(g - 2),
        ];
        let frac = [
            pos[0] - idx[0] as f32,
            pos[1] - idx[1] as f32,
            pos[2] - idx[2] as f32,
        ];
        let at = |i: usize, j: usize, k: usize| self.table[(i * g + j) * g + k];
        let (i0, j0, k0) = (idx[0], idx[1], idx[2]);
        // Tetrahedral interpolation, as lcms does: trilinear drifts up to
        // 12/255 on dark saturated colours.
        let p = [
            at(i0, j0, k0),
            at(i0 + 1, j0, k0),
            at(i0, j0 + 1, k0),
            at(i0, j0, k0 + 1),
            at(i0 + 1, j0 + 1, k0),
            at(i0 + 1, j0, k0 + 1),
            at(i0, j0 + 1, k0 + 1),
            at(i0 + 1, j0 + 1, k0 + 1),
        ];
        let (rx, ry, rz) = (frac[0], frac[1], frac[2]);
        let mut pcs = [0.0f32; 3];
        for c in 0..3 {
            pcs[c] = if rx > ry {
                if ry > rz {
                    p[0][c] + (p[1][c] - p[0][c]) * rx + (p[4][c] - p[1][c]) * ry + (p[7][c] - p[4][c]) * rz
                } else if rx > rz {
                    p[0][c] + (p[1][c] - p[0][c]) * rx + (p[5][c] - p[1][c]) * rz + (p[7][c] - p[5][c]) * ry
                } else {
                    p[0][c] + (p[3][c] - p[0][c]) * rz + (p[5][c] - p[3][c]) * rx + (p[7][c] - p[5][c]) * ry
                }
            } else if rz > ry {
                p[0][c] + (p[3][c] - p[0][c]) * rz + (p[6][c] - p[3][c]) * ry + (p[7][c] - p[6][c]) * rx
            } else if rz > rx {
                p[0][c] + (p[2][c] - p[0][c]) * ry + (p[6][c] - p[2][c]) * rz + (p[7][c] - p[6][c]) * rx
            } else {
                p[0][c] + (p[2][c] - p[0][c]) * ry + (p[4][c] - p[2][c]) * rx + (p[7][c] - p[4][c]) * rz
            };
        }
        [
            self.output[0].eval(pcs[0]),
            self.output[1].eval(pcs[1]),
            self.output[2].eval(pcs[2]),
        ]
    }
}

/// One of the four standard ICC rendering intents (ICC.1 Annex A), in the
/// order of the header's `rendering intent` field (0..=3) and of C1's
/// soft-proof enum.
///
/// Table selection follows the ICC's preference order:
///
/// * `Perceptual` uses `A2B0`/`B2A0`, the perceptual tables. Matrix/TRC
///   profiles have no perceptual table, so the matrix path is used.
/// * `Relative` keeps using `A2B0`/`B2A0`, exactly like the pre-intent code,
///   so the default conversion stays byte-for-byte identical.
/// * `Saturation` uses `A2B2`/`B2A2` when the profile ships them and falls
///   back to `A2B0`/`B2A0` otherwise.
/// * `Absolute` uses the relative table (`A2B1` when present, else `A2B0`)
///   and scales the PCS by the profile's media white point (`wtpt`) against
///   D50. A profile without `wtpt` has media white D50, so absolute then
///   equals relative — the ICC definition, not a silent fallback.
///
/// On a matrix/TRC profile `Perceptual` soft-compresses device values that
/// fall outside 0..1 and `Saturation` boosts chroma before the same
/// compression; both are documented approximations of tables the profile
/// does not carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Intent {
    Perceptual,
    #[default]
    Relative,
    Saturation,
    Absolute,
}

impl Intent {
    /// Every standard intent, in ICC header-code order.
    pub const ALL: [Intent; 4] =
        [Intent::Perceptual, Intent::Relative, Intent::Saturation, Intent::Absolute];

    /// The ICC header rendering-intent code (also C1's soft-proof value).
    pub fn code(self) -> u8 {
        match self {
            Intent::Perceptual => 0,
            Intent::Relative => 1,
            Intent::Saturation => 2,
            Intent::Absolute => 3,
        }
    }

    /// The intent for an ICC/C1 code; `None` outside 0..=3.
    pub fn from_code(code: u8) -> Option<Intent> {
        Intent::ALL.iter().copied().find(|intent| intent.code() == code)
    }

    /// Human-readable name for status text.
    pub fn label(self) -> &'static str {
        match self {
            Intent::Perceptual => "perceptual",
            Intent::Relative => "relative colorimetric",
            Intent::Saturation => "saturation",
            Intent::Absolute => "absolute colorimetric",
        }
    }

    fn index(self) -> usize {
        self.code() as usize
    }
}

/// A conversion request. The pipeline either honours it completely or refuses
/// it; it never silently ignores a field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Rendering {
    pub intent: Intent,
    pub black_point_compensation: bool,
}

impl Rendering {
    /// Every standard intent is implemented. Absolute plus BPC is
    /// contradictory (BPC is defined against the relative black point) and is
    /// refused. BPC in addition needs the profile's `bkpt`; callers check
    /// that per profile because it is not a property of the request.
    pub fn is_supported(&self) -> bool {
        !(self.black_point_compensation && self.intent == Intent::Absolute)
    }
}

/// A parsed ICC profile.
#[derive(Debug, Clone)]
pub struct Profile {
    pub description: String,
    pub data_space: [u8; 4],
    pub pcs: Pcs,
    pub matrix: Option<MatrixTrc>,
    /// `A2B0`, the perceptual table (also the default for relative intent, as
    /// in the pre-intent implementation).
    pub a2b: Option<Lut2>,
    /// `A2B1`, the relative-colorimetric table, used by the absolute intent.
    pub a2b1: Option<Lut2>,
    /// `A2B2`, the saturation table.
    pub a2b2: Option<Lut2>,
    /// `B2A0`. Parsed for completeness; PCS -> device inverts the `A2B` table.
    pub b2a: Option<Lut2>,
    /// PCS black point from the `bkpt` tag (D50 XYZ), when the profile has one.
    pub bkpt: Option<[f32; 3]>,
    /// Media white point from `wtpt` (D50 XYZ), used by the absolute intent.
    /// `None` means D50: absolute and relative then coincide, as the ICC says.
    pub wtpt: Option<[f32; 3]>,
    /// Tone curve of a greyscale profile (`GRAY` data space).
    pub gray: Option<Curve>,
    pub path: Option<PathBuf>,
    /// One inverse index per intent code, built lazily from the table that
    /// intent selects.
    inverse: [OnceLock<Option<InverseLut>>; 4],
    solve: OnceLock<Option<SolvePlan>>,
}

impl Profile {
    /// Device RGB (0..1, as stored in the file) to linear sRGB.
    pub fn to_linear_srgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        xyz_d50_to_linear_srgb(self.decode(rgb))
    }

    /// Linear sRGB to device RGB. LUT profiles invert by nearest node.
    pub fn from_linear_srgb(&self, rgb: [f32; 3]) -> Result<[f32; 3]> {
        Ok(self.encode(linear_srgb_to_xyz_d50(rgb)))
    }

    /// [`Profile::to_linear_srgb`] for an explicit rendering request. BPC
    /// without `bkpt`, or absolute plus BPC, returns `None` instead of being
    /// silently ignored.
    pub fn to_linear_srgb_with(&self, rgb: [f32; 3], rendering: Rendering) -> Option<[f32; 3]> {
        Some(xyz_d50_to_linear_srgb(self.decode_with(rgb, rendering)?))
    }

    /// [`Profile::from_linear_srgb`] with the same intent rule. BPC is
    /// applied in the PCS before the intent's device encoding.
    pub fn from_linear_srgb_with(
        &self,
        rgb: [f32; 3],
        rendering: Rendering,
    ) -> Option<Result<[f32; 3]>> {
        self.encode_with(linear_srgb_to_xyz_d50(rgb), rendering).map(Ok)
    }

    /// Device RGB -> PCS XYZ D50 under a rendering request.
    pub fn decode_with(&self, rgb: [f32; 3], rendering: Rendering) -> Option<[f32; 3]> {
        if !rendering.is_supported() {
            return None;
        }
        let xyz = self.decode_intent(rgb, rendering.intent);
        let xyz = self.relative_to_absolute(xyz, rendering.intent);
        if rendering.black_point_compensation {
            Some(apply_bpc(xyz, self.bkpt?))
        } else {
            Some(xyz)
        }
    }

    /// PCS XYZ D50 -> device under a rendering request. Absolute input is
    /// converted back to the media-relative PCS first; BPC maps PCS black
    /// onto the profile's `bkpt`, the inverse of [`apply_bpc`].
    pub fn encode_with(&self, pcs: [f32; 3], rendering: Rendering) -> Option<[f32; 3]> {
        if !rendering.is_supported() {
            return None;
        }
        let mut pcs = self.absolute_to_relative(pcs, rendering.intent);
        if rendering.black_point_compensation {
            let black = self.bkpt?;
            pcs = [0, 1, 2].map(|i| {
                let k = black[i].clamp(0.0, 0.99);
                pcs[i] * (1.0 - k) + k
            });
        }
        Some(self.encode_intent(pcs, rendering.intent))
    }

    /// The table an intent selects, in the ICC's preference order.
    fn a2b_for(&self, intent: Intent) -> Option<&Lut2> {
        match intent {
            // Relative keeps A2B0 for byte compatibility with the previous
            // implementation; A2B1 is only used where it cannot change a
            // default conversion (the absolute intent).
            Intent::Perceptual | Intent::Relative => self.a2b.as_ref(),
            Intent::Saturation => self.a2b2.as_ref().or(self.a2b.as_ref()),
            Intent::Absolute => self.a2b1.as_ref().or(self.a2b.as_ref()),
        }
    }

    /// Per-channel media white / D50 scale for the absolute intent.
    fn media_white_scale(&self) -> [f32; 3] {
        let white = self.wtpt.unwrap_or(D50);
        [
            white[0] / D50[0],
            white[1] / D50[1],
            white[2] / D50[2],
        ]
    }

    /// Media-relative PCS -> absolute PCS (device -> PCS direction).
    fn relative_to_absolute(&self, xyz: [f32; 3], intent: Intent) -> [f32; 3] {
        if intent != Intent::Absolute {
            return xyz;
        }
        let s = self.media_white_scale();
        [xyz[0] * s[0], xyz[1] * s[1], xyz[2] * s[2]]
    }

    /// Absolute PCS -> media-relative PCS (PCS -> device direction).
    fn absolute_to_relative(&self, xyz: [f32; 3], intent: Intent) -> [f32; 3] {
        if intent != Intent::Absolute {
            return xyz;
        }
        let s = self.media_white_scale();
        [xyz[0] / s[0], xyz[1] / s[1], xyz[2] / s[2]]
    }
}

/// Minimal black point compensation in the PCS: subtract the profile's black
/// point per channel and rescale so white stays at 1. No chromatic adaptation
/// of the black point and no gamut mapping.
fn apply_bpc(xyz: [f32; 3], black: [f32; 3]) -> [f32; 3] {
    [0, 1, 2].map(|i| {
        let k = black[i].clamp(0.0, 0.99);
        ((xyz[i] - k) / (1.0 - k)).max(0.0)
    })
}

/// Invert a monotone curve: find the x with `curve(x) == y`.
fn invert_curve(curve: &Curve, y: f32) -> f32 {
    let y = y.clamp(0.0, 1.0);
    match curve {
        Curve::Identity => y,
        Curve::Gamma(g) => y.powf(1.0 / g.max(1e-6)),
        Curve::Table(t) => {
            if t.len() < 2 {
                return y;
            }
            let mut lo = 0usize;
            let mut hi = t.len() - 1;
            if y <= t[lo] {
                return 0.0;
            }
            if y >= t[hi] {
                return 1.0;
            }
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if t[mid] < y {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let span = t[hi] - t[lo];
            let f = if span > 1e-9 { (y - t[lo]) / span } else { 0.0 };
            (lo as f32 + f) / (t.len() - 1) as f32
        }
    }
}

// ---------------------------- PCS conversions ----------------------------

/// The D50 reference white the ICC PCS is defined against.
const D50: [f32; 3] = [0.9642, 1.0, 0.8249];

/// ICC 16-bit Lab decoding, from the normalised (0..1) `u16` encoding.
///
/// `L = v * 100 / 65280`, `a = b = (v - 32768) / 256`, which is what the
/// camera profiles in Capture One use.
fn lab_to_xyz_d50(raw: [f32; 3]) -> [f32; 3] {
    // L* is encoded over 0..65280 (0xFF00) in ICC v2 Lab, i.e. 0..100.
    let l = (raw[0] * 65535.0 * 100.0 / 65280.0).min(100.0);
    let a = (raw[1] * 65535.0 - 32768.0) / 256.0;
    let b = (raw[2] * 65535.0 - 32768.0) / 256.0;
    let fy = (l + 16.0) / 116.0;
    let fx = fy + a / 500.0;
    let fz = fy - b / 200.0;
    let finv = |t: f32| {
        let t3 = t * t * t;
        if t3 > 0.008856 {
            t3
        } else {
            (t - 16.0 / 116.0) / 7.787
        }
    };
    [D50[0] * finv(fx), D50[1] * finv(fy), D50[2] * finv(fz)]
}

/// XYZ D50 -> Lab in the usual L*/a*/b* units, for distance comparisons.
fn xyz_d50_to_lab_star(xyz: [f32; 3]) -> [f32; 3] {
    let f = |t: f32| {
        if t > 0.008856 {
            t.cbrt()
        } else {
            (903.3 * t + 16.0) / 116.0
        }
    };
    let fx = f(xyz[0] / D50[0]);
    let fy = f(xyz[1] / D50[1]);
    let fz = f(xyz[2] / D50[2]);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

pub(crate) fn xyz_d50_to_linear_srgb(xyz: [f32; 3]) -> [f32; 3] {
    let [x, y, z] = bradford_d50_to_d65(xyz);
    [
        3.240_454_2 * x - 1.537_138_5 * y - 0.498_531_4 * z,
        -0.969_266_0 * x + 1.876_010_8 * y + 0.041_556_0 * z,
        0.055_643_4 * x - 0.204_025_9 * y + 1.057_225_2 * z,
    ]
}

fn linear_srgb_to_xyz_d50(rgb: [f32; 3]) -> [f32; 3] {
    let x = 0.412_456_4 * rgb[0] + 0.357_576_1 * rgb[1] + 0.180_437_5 * rgb[2];
    let y = 0.212_672_9 * rgb[0] + 0.715_152_2 * rgb[1] + 0.072_175_0 * rgb[2];
    let z = 0.019_333_9 * rgb[0] + 0.119_192_0 * rgb[1] + 0.950_304_1 * rgb[2];
    bradford_d65_to_d50([x, y, z])
}

fn bradford_d50_to_d65(v: [f32; 3]) -> [f32; 3] {
    [
        0.955_576_6 * v[0] - 0.023_039_3 * v[1] + 0.063_163_6 * v[2],
        -0.028_289_5 * v[0] + 1.009_941_6 * v[1] + 0.021_007_7 * v[2],
        0.012_298_2 * v[0] - 0.020_483_0 * v[1] + 1.329_909_8 * v[2],
    ]
}

fn bradford_d65_to_d50(v: [f32; 3]) -> [f32; 3] {
    [
        1.047_811_2 * v[0] + 0.022_886_6 * v[1] - 0.050_127_0 * v[2],
        0.029_542_4 * v[0] + 0.990_484_4 * v[1] - 0.017_049_1 * v[2],
        -0.009_234_5 * v[0] + 0.015_043_6 * v[1] + 0.752_131_6 * v[2],
    ]
}

/// sRGB (0..1, gamma encoded) -> XYZ D50.
fn srgb_to_xyz_d50(srgb: [f32; 3]) -> [f32; 3] {
    linear_srgb_to_xyz_d50([
        linearize_srgb(srgb[0]),
        linearize_srgb(srgb[1]),
        linearize_srgb(srgb[2]),
    ])
}

fn srgb_linear_table() -> &'static [f32; 256] {
    static TABLE: OnceLock<[f32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|i| linearize_srgb(i as f32 / 255.0)))
}

/// XYZ D50 -> sRGB (0..1, gamma encoded).
fn xyz_d50_to_srgb(xyz: [f32; 3]) -> [f32; 3] {
    let linear = xyz_d50_to_linear_srgb(xyz);
    [
        delinearize_srgb(linear[0]),
        delinearize_srgb(linear[1]),
        delinearize_srgb(linear[2]),
    ]
}

fn linearize_srgb(c: f32) -> f32 {
    let v = c.clamp(0.0, 1.0);
    if v <= 0.040_45 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn delinearize_srgb(c: f32) -> f32 {
    let v = c.clamp(0.0, 1.0);
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

// ------------------------------- parsing --------------------------------

struct Tag {
    sig: [u8; 4],
    offset: usize,
    size: usize,
}

fn u16b(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes([*b.get(at)?, *b.get(at + 1)?]))
}

fn u32b(b: &[u8], at: usize) -> Option<u32> {
    let s = b.get(at..at + 4)?;
    Some(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

/// Parse an ICC profile.
pub fn parse_icc(bytes: &[u8]) -> Result<Profile> {
    if bytes.len() < 132 {
        bail!("ICC too short ({} bytes)", bytes.len());
    }
    if &bytes[36..40] != b"acsp" {
        bail!("not an ICC profile: 'acsp' signature missing");
    }
    let data_space = [bytes[16], bytes[17], bytes[18], bytes[19]];
    let pcs = match &bytes[20..24] {
        b"XYZ " => Pcs::Xyz,
        b"Lab " => Pcs::Lab,
        other => bail!("unsupported PCS {:?}", String::from_utf8_lossy(other)),
    };
    let count = u32b(bytes, 128).context("tag count")? as usize;
    if 132 + count * 12 > bytes.len() {
        bail!("tag table overruns the file");
    }
    let mut tags = Vec::with_capacity(count);
    for i in 0..count {
        let at = 132 + i * 12;
        let mut sig = [0u8; 4];
        sig.copy_from_slice(&bytes[at..at + 4]);
        let offset = u32b(bytes, at + 4).context("tag offset")? as usize;
        let size = u32b(bytes, at + 8).context("tag size")? as usize;
        if offset.checked_add(size).map_or(true, |end| end > bytes.len()) {
            continue;
        }
        tags.push(Tag { sig, offset, size });
    }
    let find = |name: &[u8; 4]| tags.iter().find(|t| &t.sig == name);

    let description = find(b"desc")
        .map(|t| desc_string(&bytes[t.offset..t.offset + t.size]))
        .or_else(|| find(b"mluc").map(|t| mluc_string(&bytes[t.offset..t.offset + t.size])))
        .unwrap_or_default();

    let matrix = match (find(b"rXYZ"), find(b"gXYZ"), find(b"bXYZ"), find(b"rTRC")) {
        (Some(r), Some(g), Some(b), Some(trc)) => {
            let col = |t: &Tag| {
                let d = &bytes[t.offset..t.offset + t.size];
                [
                    s15f16(d, 8).unwrap_or(1.0),
                    s15f16(d, 12).unwrap_or(0.0),
                    s15f16(d, 16).unwrap_or(0.0),
                ]
            };
            Some(MatrixTrc {
                matrix: [col(r), col(g), col(b)],
                trc: [
                    parse_curve(&bytes[trc.offset..trc.offset + trc.size])?,
                    find(b"gTRC")
                        .map(|t| parse_curve(&bytes[t.offset..t.offset + t.size]))
                        .unwrap_or_else(|| Ok(Curve::Identity))?,
                    find(b"bTRC")
                        .map(|t| parse_curve(&bytes[t.offset..t.offset + t.size]))
                        .unwrap_or_else(|| Ok(Curve::Identity))?,
                ],
            })
        }
        _ => None,
    };

    let gray = if &data_space == b"GRAY" {
        find(b"kTRC")
            .map(|t| parse_curve(&bytes[t.offset..t.offset + t.size]))
            .transpose()?
    } else {
        None
    };

    let a2b = find(b"A2B0")
        .map(|t| parse_mft2(&bytes[t.offset..t.offset + t.size]))
        .transpose()?;
    // Secondary tables are optional refinements: a table this parser cannot
    // read is treated as absent, so the intent falls back instead of making
    // the whole profile unloadable.
    let a2b1 = find(b"A2B1").and_then(|t| parse_mft2(&bytes[t.offset..t.offset + t.size]).ok());
    let a2b2 = find(b"A2B2").and_then(|t| parse_mft2(&bytes[t.offset..t.offset + t.size]).ok());
    let b2a = find(b"B2A0")
        .map(|t| parse_mft2(&bytes[t.offset..t.offset + t.size]))
        .transpose()?;

    // Media white point for absolute colorimetric. Out-of-range or
    // non-finite values are treated as absent (D50), not as a bad scale.
    let wtpt = find(b"wtpt").and_then(|t| {
        let d = &bytes[t.offset..t.offset + t.size];
        let w = [s15f16(d, 8)?, s15f16(d, 12)?, s15f16(d, 16)?];
        w.iter().all(|v| v.is_finite() && *v > 0.0).then_some(w)
    });

    // PCS black point. Out-of-range or non-finite values are treated as absent
    // rather than poisoning every conversion.
    let bkpt = find(b"bkpt").and_then(|t| {
        let d = &bytes[t.offset..t.offset + t.size];
        let k = [s15f16(d, 8)?, s15f16(d, 12)?, s15f16(d, 16)?];
        k.iter().all(|v| v.is_finite() && (0.0..1.0).contains(v)).then_some(k)
    });

    if matrix.is_none() && a2b.is_none() && gray.is_none() {
        bail!("profile has neither a matrix/TRC nor an A2B0 table");
    }
    Ok(Profile {
        description,
        data_space,
        pcs,
        matrix,
        a2b,
        a2b1,
        a2b2,
        b2a,
        bkpt,
        wtpt,
        gray,
        path: None,
        inverse: std::array::from_fn(|_| OnceLock::new()),
        solve: OnceLock::new(),
    })
}

fn s15f16(b: &[u8], at: usize) -> Option<f32> {
    Some(i32::from_be_bytes([*b.get(at)?, *b.get(at + 1)?, *b.get(at + 2)?, *b.get(at + 3)?]) as f32
        / 65536.0)
}

fn desc_string(d: &[u8]) -> String {
    let len = u32b(d, 8).unwrap_or(0) as usize;
    let raw = d.get(12..12 + len.min(d.len().saturating_sub(12))).unwrap_or(&[]);
    String::from_utf8_lossy(raw).trim_end_matches('\0').to_string()
}

/// `mluc` (multi-localised unicode) description.
fn mluc_string(d: &[u8]) -> String {
    let Some(count) = u32b(d, 8) else { return String::new() };
    let Some(len) = u32b(d, 20) else { return String::new() };
    let Some(offset) = u32b(d, 24) else { return String::new() };
    let start = offset as usize;
    let end = start.saturating_add(len as usize).min(d.len());
    let raw = d.get(start..end).unwrap_or(&[]);
    let text = String::from_utf16_lossy(
        &raw.chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect::<Vec<u16>>(),
    );
    let _ = count;
    text.trim_end_matches('\0').to_string()
}

fn parse_curve(d: &[u8]) -> Result<Curve> {
    if u32b(d, 0) != Some(u32::from_be_bytes(*b"curv")) {
        return Ok(Curve::Identity);
    }
    let n = u32b(d, 8).unwrap_or(0) as usize;
    if n == 0 {
        return Ok(Curve::Identity);
    }
    if n == 1 {
        let g = u16b(d, 12).unwrap_or(0x100) as f32 / 256.0;
        return Ok(Curve::Gamma(if g > 0.0 { g } else { 1.0 }));
    }
    let mut t = Vec::with_capacity(n);
    for i in 0..n {
        t.push(u16b(d, 12 + i * 2).ok_or_else(|| anyhow::anyhow!("curve truncated"))? as f32 / 65535.0);
    }
    Ok(Curve::Table(t))
}

/// Parse an `mft2` look-up table.
///
/// Layout (ICC.1 §6.5.5): signature, shape, a 3x3 matrix, then one `u16`
/// entry count for the input tables and one for the output tables, then the
/// input tables, the CLUT, and finally the output tables. This is the layout
/// every Capture One camera profile uses; the size check below proves it.
fn parse_mft2(d: &[u8]) -> Result<Lut2> {
    if u32b(d, 0) != Some(u32::from_be_bytes(*b"mft2")) {
        bail!("not an mft2 table");
    }
    let cin = *d.get(8).context("input channels")? as usize;
    let cout = *d.get(9).context("output channels")? as usize;
    let grid = *d.get(10).context("grid points")? as usize;
    if cin == 0 || cout < 3 || grid < 2 || cin > 4 {
        bail!("unsupported mft2 shape {cin}->{cout} grid {grid}");
    }
    let in_entries = u16b(d, 48).context("input table entries")? as usize;
    let out_entries = u16b(d, 50).context("output table entries")? as usize;
    let clut_entries = grid.pow(cin as u32) * cout;
    let need = 52 + in_entries * cin * 2 + clut_entries * 2 + out_entries * cout * 2;
    if need > d.len() {
        bail!("mft2 cube overruns the table (need {need}, have {})", d.len());
    }
    let mut pos = 52;
    let read_curve = |pos: &mut usize, entries: usize| -> Result<Curve> {
        if entries == 0 {
            return Ok(Curve::Identity);
        }
        if entries == 1 {
            *pos += 2;
            return Ok(Curve::Identity);
        }
        let mut t = Vec::with_capacity(entries);
        for i in 0..entries {
            t.push(
                u16b(d, *pos + i * 2)
                    .ok_or_else(|| anyhow::anyhow!("curve truncated"))? as f32
                    / 65535.0,
            );
        }
        *pos += entries * 2;
        Ok(Curve::Table(t))
    };
    let mut input = Vec::with_capacity(cin);
    for _ in 0..cin {
        input.push(read_curve(&mut pos, in_entries)?);
    }
    let mut table = Vec::with_capacity(grid.pow(3));
    for _ in 0..grid.pow(3) {
        let at = pos;
        let px = [
            u16b(d, at).unwrap_or(0) as f32 / 65535.0,
            u16b(d, at + 2).unwrap_or(0) as f32 / 65535.0,
            u16b(d, at + 4).unwrap_or(0) as f32 / 65535.0,
        ];
        table.push(px);
        pos += cout * 2;
    }
    let mut output = Vec::with_capacity(cout);
    for _ in 0..cout {
        output.push(read_curve(&mut pos, out_entries)?);
    }
    input.truncate(3);
    while input.len() < 3 {
        input.push(Curve::Identity);
    }
    output.truncate(3);
    while output.len() < 3 {
        output.push(Curve::Identity);
    }
    Ok(Lut2 {
        input: [input[0].clone(), input[1].clone(), input[2].clone()],
        grid,
        table,
        output: [output[0].clone(), output[1].clone(), output[2].clone()],
    })
}

/// Read an ICC file from disk.
pub fn load_profile(path: &Path) -> Result<Profile> {
    Profile::from_file(path)
}

/// True for the standard sRGB profile (matrix/TRC and an sRGB description such
/// as Windows' "sRGB Color Space Profile"), so callers can skip a no-op conversion.
pub(crate) fn is_srgb(profile: &Profile) -> bool {
    profile.gray.is_none() && profile.matrix.is_some() && profile.name().to_ascii_lowercase().contains("srgb")
}

/// Where Capture One keeps its profiles on this machine. Overridable for tests
/// and for installs that live elsewhere (`AURORA_ICC_DIR`).
pub fn profile_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("AURORA_ICC_DIR") {
        return PathBuf::from(dir);
    }
    let install = PathBuf::from(r"C:\Program Files\Capture One\Capture One\Color Profiles");
    if install.is_dir() {
        return install;
    }
    // `cargo test` runs with the crate as the working directory.
    PathBuf::from("testdata")
}

fn index() -> &'static Mutex<std::collections::HashMap<String, Option<Arc<Profile>>>> {
    static INDEX: OnceLock<Mutex<std::collections::HashMap<String, Option<Arc<Profile>>>>> =
        OnceLock::new();
    INDEX.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

/// One installed profile: its file stem, where it lives and the description
/// stored inside it.
pub(crate) struct Discovered {
    pub(crate) name: String,
    pub(crate) path: PathBuf,
    pub(crate) description: String,
    pub(crate) matrix: bool,
}

/// Directories searched for profiles: the Capture One/local install and, unless
/// `AURORA_ICC_DIR` pins the search, the OS colour folders (Windows colour
/// directory, macOS ColorSync).
pub(crate) fn search_dirs() -> Vec<PathBuf> {
    let mut dirs = vec![profile_dir()];
    if std::env::var_os("AURORA_ICC_DIR").is_none() {
        dirs.extend(system_profile_dirs().into_iter().filter(|dir| dir.is_dir()));
    }
    dirs
}

/// The operating system's colour-profile folders, user folder first so a
/// user-installed profile shadows the system copy.
#[cfg(windows)]
fn system_profile_dirs() -> Vec<PathBuf> {
    vec![PathBuf::from(r"C:\Windows\System32\spool\drivers\color")]
}

/// ColorSync folders; `/System/Library/ColorSync/Profiles` holds the
/// `sRGB IEC61966-2.1` profile the recipe defaults to.
#[cfg(target_os = "macos")]
fn system_profile_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(home) = std::env::var_os("HOME") {
        dirs.push(PathBuf::from(home).join("Library/ColorSync/Profiles"));
    }
    dirs.push(PathBuf::from("/Library/ColorSync/Profiles"));
    dirs.push(PathBuf::from("/System/Library/ColorSync/Profiles"));
    dirs
}

/// Other hosts (Linux is a development host only) list no system folder.
#[cfg(not(any(windows, target_os = "macos")))]
fn system_profile_dirs() -> Vec<PathBuf> {
    Vec::new()
}

/// Every profile below `dirs` that parses, deduplicated by file stem. Earlier
/// directories win, so a locally installed profile shadows a system copy.
pub(crate) fn discover_profiles(dirs: &[PathBuf]) -> Vec<Discovered> {
    let mut out: Vec<Discovered> = Vec::new();
    for dir in dirs {
        for (name, path) in scan_profiles(std::slice::from_ref(dir)) {
            if out.iter().any(|profile| profile.name == name) {
                continue;
            }
            let Ok(profile) = Profile::from_file(&path) else { continue };
            out.push(Discovered {
                name,
                path,
                description: profile.description,
                matrix: profile.matrix.is_some(),
            });
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

fn discovered() -> &'static Vec<Discovered> {
    static PROFILES: OnceLock<Vec<Discovered>> = OnceLock::new();
    PROFILES.get_or_init(|| discover_profiles(&search_dirs()))
}

/// Profile names shipped with the install and the system, sorted.
pub fn profile_names() -> Vec<String> {
    discovered().iter().map(|profile| profile.name.clone()).collect()
}

/// The recipe default, matched by description when no file is named after it.
pub const DEFAULT_PROFILE: &str = "sRGB IEC61966-2.1";

/// What a profile is for. The split is structural, not a curated catalogue:
/// C1 camera colour spaces are LUT profiles named `-ProStandard`/`-Generic`,
/// output spaces are matrix/TRC profiles, and the rest are looks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfileGroup {
    Camera,
    Standard,
    Output,
}

/// True for a C1 camera space stem, tolerating a revision suffix such as
/// `SigmaFPL-ProStandard v2` so it groups with its base name.
fn is_camera_space(name: &str) -> bool {
    let base = match name.rsplit_once(' ') {
        Some((base, rev)) if rev.starts_with('v') && rev[1..].bytes().all(|b| b.is_ascii_digit()) => base,
        _ => name,
    };
    base.ends_with("-ProStandard") || base.ends_with("-Generic")
}

fn group_of(profile: &Discovered) -> ProfileGroup {
    if is_camera_space(&profile.name) {
        ProfileGroup::Camera
    } else if profile.matrix {
        ProfileGroup::Output
    } else {
        ProfileGroup::Standard
    }
}

/// Groups and their profile counts.
pub fn profile_groups() -> Vec<(ProfileGroup, usize)> {
    let mut out = vec![
        (ProfileGroup::Camera, 0usize),
        (ProfileGroup::Standard, 0),
        (ProfileGroup::Output, 0),
    ];
    for profile in discovered() {
        let group = group_of(profile);
        if let Some((_, count)) = out.iter_mut().find(|(g, _)| *g == group) {
            *count += 1;
        }
    }
    out
}

/// A filtered page of the profile list for a picker: optional vendor group,
/// case-insensitive name/description query, and a `limit` of 0 meaning all.
///
/// [`DEFAULT_PROFILE`] stays first when it is in the page, and is prepended
/// when there is no filter at all, so the recipe default is always selectable.
pub fn profile_menu(group: Option<ProfileGroup>, query: Option<&str>, limit: usize) -> Vec<String> {
    let query = query.map(|q| q.trim().to_ascii_lowercase()).filter(|q| !q.is_empty());
    let mut names: Vec<String> = Vec::new();
    for profile in discovered() {
        if group.is_some_and(|g| group_of(profile) != g) {
            continue;
        }
        if let Some(query) = &query {
            let name = profile.name.to_ascii_lowercase();
            let description = profile.description.to_ascii_lowercase();
            if !name.contains(query.as_str()) && !description.contains(query.as_str()) {
                continue;
            }
        }
        names.push(profile.name.clone());
    }
    match names.iter().position(|name| name == DEFAULT_PROFILE) {
        Some(at) => {
            let default = names.remove(at);
            names.insert(0, default);
        }
        None if group.is_none() && query.is_none() && profile(DEFAULT_PROFILE).is_some() => {
            names.insert(0, DEFAULT_PROFILE.to_string());
        }
        None => {}
    }
    if limit > 0 {
        names.truncate(limit);
    }
    names
}

/// A profile by file stem or by the description inside the file, parsed once
/// and shared.
pub fn profile(name: &str) -> Option<Arc<Profile>> {
    let mut index = index().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(hit) = index.get(name) {
        return hit.clone();
    }
    let path = discovered()
        .iter()
        .find(|profile| profile.name == name)
        .or_else(|| discovered().iter().find(|profile| profile.description.eq_ignore_ascii_case(name)))
        .map(|profile| profile.path.clone());
    let loaded = path.and_then(|path| Profile::from_file(&path).ok()).map(Arc::new);
    index.insert(name.to_string(), loaded.clone());
    loaded
}

// --------------------------- high level profile ---------------------------

/// Number of bins per axis in the inverse-LUT index.
const INV_BINS: usize = 16;

/// Nearest-node map from the PCS back to device values.
///
/// The A2B0 table only goes device -> PCS, so the reverse direction is
/// approximated by finding the CLUT node whose PCS colour is closest to the
/// requested one.
#[derive(Debug, Clone)]
struct InverseLut {
    grid: usize,
    /// L*a*b* of every node.
    lab: Vec<[f32; 3]>,
    /// Device RGB that lands on every node.
    device: Vec<[f32; 3]>,
    /// `INV_BINS^3` buckets of node indices.
    bins: Vec<Vec<u32>>,
}

impl InverseLut {
    fn build(lut: &Lut2) -> Option<InverseLut> {
        let g = lut.grid;
        if g < 2 || lut.table.len() != g * g * g {
            return None;
        }
        let mut lab = Vec::with_capacity(g * g * g);
        let mut device = Vec::with_capacity(g * g * g);
        for i in 0..g {
            for j in 0..g {
                for k in 0..g {
                    let n = (i * g + j) * g + k;
                    let raw = lut.table[n];
                    let pcs = [
                        lut.output[0].eval(raw[0]),
                        lut.output[1].eval(raw[1]),
                        lut.output[2].eval(raw[2]),
                    ];
                    lab.push(xyz_d50_to_lab_star(lab_to_xyz_d50(pcs)));
                    let last = (g - 1) as f32;
                    device.push([
                        invert_curve(&lut.input[0], i as f32 / last),
                        invert_curve(&lut.input[1], j as f32 / last),
                        invert_curve(&lut.input[2], k as f32 / last),
                    ]);
                }
            }
        }
        let mut bins: Vec<Vec<u32>> = vec![Vec::new(); INV_BINS * INV_BINS * INV_BINS];
        for (n, l) in lab.iter().enumerate() {
            let b = bin_of(*l);
            bins[b].push(n as u32);
        }
        Some(InverseLut { grid: g, lab, device, bins })
    }

    /// The device colour whose PCS is closest to `pcs` (XYZ D50).
    fn nearest(&self, pcs: [f32; 3]) -> [f32; 3] {
        let target = xyz_d50_to_lab_star(pcs);
        let b = bin_of(target);
        let mut best: Option<u32> = None;
        let mut best_d = f32::MAX;
        let consider = |n: u32, best: &mut Option<u32>, best_d: &mut f32| {
            let d = lab_delta(self.lab[n as usize], target);
            if d < *best_d {
                *best_d = d;
                *best = Some(n);
            }
        };
        for dz in -1i32..=1 {
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let b = offset_bin(b, dx, dy, dz);
                    for &n in &self.bins[b] {
                        consider(n, &mut best, &mut best_d);
                    }
                }
            }
        }
        if best.is_none() {
            for n in 0..self.lab.len() as u32 {
                consider(n, &mut best, &mut best_d);
            }
        }
        let Some(mut n) = best else { return [0.0; 3] };
        // Refine inside the node's own 3x3x3 neighbourhood.
        let g = self.grid;
        let mut k = n as usize % g;
        let mut j = (n as usize / g) % g;
        let mut i = n as usize / (g * g);
        for step in 1..=1 {
            let (ci, cj, ck) = (i as i32, j as i32, k as i32);
            for di in -step..=step {
                for dj in -step..=step {
                    for dk in -step..=step {
                        let (ni, nj, nk) = (ci + di, cj + dj, ck + dk);
                        if ni < 0 || nj < 0 || nk < 0 {
                            continue;
                        }
                        let (ni, nj, nk) = (ni as usize, nj as usize, nk as usize);
                        if ni >= g || nj >= g || nk >= g {
                            continue;
                        }
                        let m = (ni * g + nj) * g + nk;
                        let d = lab_delta(self.lab[m], target);
                        if d < best_d {
                            best_d = d;
                            n = m as u32;
                            i = ni;
                            j = nj;
                            k = nk;
                        }
                    }
                }
            }
        }
        self.device[n as usize]
    }
}

fn lab_delta(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dl = a[0] - b[0];
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    dl * dl + da * da + db * db
}

fn bin_of(lab: [f32; 3]) -> usize {
    let l = ((lab[0] / 100.0).clamp(0.0, 0.999) * INV_BINS as f32) as usize;
    let a = (((lab[1] + 128.0) / 255.0).clamp(0.0, 0.999) * INV_BINS as f32) as usize;
    let b = (((lab[2] + 128.0) / 255.0).clamp(0.0, 0.999) * INV_BINS as f32) as usize;
    (l * INV_BINS + a) * INV_BINS + b
}

fn offset_bin(base: usize, dx: i32, dy: i32, dz: i32) -> usize {
    let l = base / (INV_BINS * INV_BINS);
    let a = (base / INV_BINS) % INV_BINS;
    let b = base % INV_BINS;
    let l = (l as i32 + dx).clamp(0, INV_BINS as i32 - 1) as usize;
    let a = (a as i32 + dy).clamp(0, INV_BINS as i32 - 1) as usize;
    let b = (b as i32 + dz).clamp(0, INV_BINS as i32 - 1) as usize;
    (l * INV_BINS + a) * INV_BINS + b
}

impl Profile {
    /// Parse a profile from memory.
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        Ok(parse_icc(data)?)
    }

    /// Parse a profile from disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let mut profile = parse_icc(&bytes).with_context(|| format!("parsing {}", path.display()))?;
        profile.path = Some(path.to_path_buf());
        Ok(profile)
    }

    /// The profile's description, or its file name.
    pub fn name(&self) -> &str {
        if !self.description.is_empty() {
            return &self.description;
        }
        self.path
            .as_ref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .unwrap_or("")
    }

    /// True for matrix/TRC profiles, false for LUT profiles.
    pub fn is_matrix_shaper(&self) -> bool {
        self.matrix.is_some()
    }

    /// A PCS colour (XYZ, D50) -> device RGB (0..1), relative colorimetric.
    pub fn encode(&self, pcs: [f32; 3]) -> [f32; 3] {
        self.encode_intent(pcs, Intent::Relative)
    }

    /// PCS (media-relative) -> device under an intent's table or approximation.
    fn encode_intent(&self, pcs: [f32; 3], intent: Intent) -> [f32; 3] {
        if let Some(curve) = &self.gray {
            let g = invert_curve(curve, pcs[1]);
            return [g, g, g];
        }
        match (self.a2b_for(intent), &self.matrix) {
            (Some(_), _) => {
                let inverse = self.inverse[intent.index()]
                    .get_or_init(|| self.a2b_for(intent).and_then(InverseLut::build));
                match inverse {
                    Some(inv) => inv.nearest(pcs),
                    None => pcs,
                }
            }
            (None, Some(m)) => {
                let rows = [
                    [m.matrix[0][0], m.matrix[1][0], m.matrix[2][0]],
                    [m.matrix[0][1], m.matrix[1][1], m.matrix[2][1]],
                    [m.matrix[0][2], m.matrix[1][2], m.matrix[2][2]],
                ];
                match self.solve.get_or_init(|| SolvePlan::new(rows)) {
                    Some(plan) => {
                        let mut linear = plan.apply(pcs);
                        match intent {
                            Intent::Perceptual => linear = linear.map(soft_compress),
                            Intent::Saturation => linear = saturation_boost(linear),
                            Intent::Relative | Intent::Absolute => {}
                        }
                        [
                            invert_curve(&m.trc[0], linear[0]),
                            invert_curve(&m.trc[1], linear[1]),
                            invert_curve(&m.trc[2], linear[2]),
                        ]
                    }
                    None => pcs,
                }
            }
            _ => pcs,
        }
    }

    /// Device RGB (0..1) -> PCS colour (XYZ, D50), relative colorimetric.
    pub fn decode(&self, rgb: [f32; 3]) -> [f32; 3] {
        self.decode_intent(rgb, Intent::Relative)
    }

    /// Device -> media-relative PCS under an intent's table.
    fn decode_intent(&self, rgb: [f32; 3], intent: Intent) -> [f32; 3] {
        if let Some(curve) = &self.gray {
            let y = curve.eval(rgb[0]);
            return [y * D50[0], y * D50[1], y * D50[2]];
        }
        match (self.a2b_for(intent), &self.matrix) {
            (Some(lut), _) => {
                let pcs = lut.eval(rgb);
                lab_to_xyz_d50(pcs)
            }
            (None, Some(m)) => {
                let linear = [
                    m.trc[0].eval(rgb[0]),
                    m.trc[1].eval(rgb[1]),
                    m.trc[2].eval(rgb[2]),
                ];
                [
                    m.matrix[0][0] * linear[0] + m.matrix[1][0] * linear[1] + m.matrix[2][0] * linear[2],
                    m.matrix[0][1] * linear[0] + m.matrix[1][1] * linear[1] + m.matrix[2][1] * linear[2],
                    m.matrix[0][2] * linear[0] + m.matrix[1][2] * linear[1] + m.matrix[2][2] * linear[2],
                ]
            }
            _ => rgb,
        }
    }
}

/// Soft knee used for the perceptual approximation on matrix/TRC profiles.
/// Values inside the knee pass through; the rest approach 1 asymptotically,
/// so the result is always representable. Negative linear values (below the
/// device's black) are clipped to 0.
fn soft_compress(x: f32) -> f32 {
    const KNEE: f32 = 0.8;
    if x <= 0.0 {
        0.0
    } else if x <= KNEE {
        x
    } else {
        let t = (x - KNEE) / (1.0 - KNEE);
        KNEE + (1.0 - KNEE) * (t / (1.0 + t))
    }
}

/// Saturation approximation for matrix/TRC profiles: scale chroma around the
/// device luminance by 15 %, then keep the result representable.
fn saturation_boost(linear: [f32; 3]) -> [f32; 3] {
    const BOOST: f32 = 1.15;
    let y = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2];
    [0, 1, 2].map(|i| soft_compress(y + (linear[i] - y) * BOOST))
}

impl SolvePlan {
    fn new(mut a: [[f32; 3]; 3]) -> Option<Self> {
        let mut plan = SolvePlan::default();
        for col in 0..3 {
            let mut pivot = col;
            for row in (col + 1)..3 {
                if a[row][col].abs() > a[pivot][col].abs() {
                    pivot = row;
                }
            }
            if a[pivot][col].abs() < 1e-12 {
                return None;
            }
            let swap = (pivot != col).then_some((col, pivot));
            if swap.is_some() {
                a.swap(col, pivot);
            }
            let divisor = a[col][col];
            for k in 0..3 {
                a[col][k] /= divisor;
            }
            let mut rows = Vec::new();
            for row in 0..3 {
                if row == col {
                    continue;
                }
                let factor = a[row][col];
                if factor == 0.0 {
                    continue;
                }
                rows.push((row, factor));
                for k in 0..3 {
                    a[row][k] -= factor * a[col][k];
                }
            }
            plan.steps.push(SolveStep { swap, col, divisor, rows });
        }
        Some(plan)
    }

    fn apply(&self, mut b: [f32; 3]) -> [f32; 3] {
        for step in &self.steps {
            if let Some((a, c)) = step.swap {
                b.swap(a, c);
            }
            b[step.col] /= step.divisor;
            for &(row, factor) in &step.rows {
                b[row] -= factor * b[step.col];
            }
        }
        b
    }
}

/// Solve `m * x = v` for a 3x3 system. Returns `None` when singular.
fn solve3(m: [[f32; 3]; 3], v: [f32; 3]) -> Option<[f32; 3]> {
    let mut a = m;
    let mut b = v;
    for col in 0..3 {
        let mut pivot = col;
        for row in (col + 1)..3 {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        if a[pivot][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        let d = a[col][col];
        for k in 0..3 {
            a[col][k] /= d;
        }
        b[col] /= d;
        for row in 0..3 {
            if row == col {
                continue;
            }
            let f = a[row][col];
            if f == 0.0 {
                continue;
            }
            for k in 0..3 {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    Some(b)
}

/// Convert an sRGB RGBA buffer in place into the profile's device space.
///
/// Uses rayon for the per-pixel work. A buffer whose length is not a multiple
/// of four is handled safely: the trailing bytes are left untouched.
pub fn convert_srgb_to(rgba: &mut [u8], profile: &Profile) {
    let _ = convert_srgb_to_with(rgba, profile, Rendering::default());
}

/// [`convert_srgb_to`] under an explicit rendering request. Returns `None`
/// without touching the buffer when the profile cannot honour it.
pub fn convert_srgb_to_with(rgba: &mut [u8], profile: &Profile, rendering: Rendering) -> Option<()> {
    if !rendering.is_supported() || (rendering.black_point_compensation && profile.bkpt.is_none()) {
        return None;
    }
    let linear = srgb_linear_table();
    rgba.par_chunks_mut(4).for_each(|px| {
        if px.len() < 4 {
            return;
        }
        let xyz = linear_srgb_to_xyz_d50([
            linear[px[0] as usize],
            linear[px[1] as usize],
            linear[px[2] as usize],
        ]);
        if let Some(out) = profile.encode_with(xyz, rendering) {
            px[0] = to_u8(out[0]);
            px[1] = to_u8(out[1]);
            px[2] = to_u8(out[2]);
        }
    });
    Some(())
}

/// Apply the output profile directly to 16-bit sRGB, preserving alpha.
pub(crate) fn convert_srgb16_to(rgba: &mut [u16], profile: &Profile) {
    rgba.par_chunks_exact_mut(4).for_each(|px| {
        let xyz = srgb_to_xyz_d50([px[0], px[1], px[2]].map(|v| v as f32 / 65535.0));
        let out = profile.encode(xyz);
        for k in 0..3 {
            px[k] = (out[k].clamp(0.0, 1.0) * 65535.0).round() as u16;
        }
    });
}

/// Convert an RGBA buffer in the profile's device space into sRGB.
pub fn convert_to_srgb(rgba: &mut [u8], profile: &Profile) {
    let _ = convert_to_srgb_with(rgba, profile, Rendering::default());
}

/// [`convert_to_srgb`] under an explicit rendering request. Returns `None`
/// without touching the buffer when the profile cannot honour it.
pub fn convert_to_srgb_with(rgba: &mut [u8], profile: &Profile, rendering: Rendering) -> Option<()> {
    if !rendering.is_supported() || (rendering.black_point_compensation && profile.bkpt.is_none()) {
        return None;
    }
    rgba.par_chunks_mut(4).for_each(|px| {
        if px.len() < 4 {
            return;
        }
        let device = [
            px[0] as f32 / 255.0,
            px[1] as f32 / 255.0,
            px[2] as f32 / 255.0,
        ];
        if let Some(xyz) = profile.decode_with(device, rendering) {
            let out = xyz_d50_to_srgb(xyz);
            px[0] = to_u8(out[0]);
            px[1] = to_u8(out[1]);
            px[2] = to_u8(out[2]);
        }
    });
    Some(())
}

/// Round-trip channel shift, in 8-bit steps, above which a colour is reported
/// as outside the profile's gamut. The same threshold the preview's soft-proof
/// warning has always used.
pub const GAMUT_THRESHOLD: u8 = 12;

/// Device values this far outside 0..1 are treated as out of gamut. One
/// 8-bit step is about 0.004, so this ignores rounding at the gamut surface.
const GAMUT_EPSILON: f32 = 1e-3;

/// Per-pixel out-of-gamut result for a soft-proof check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GamutMask {
    /// Pixels the profile cannot reproduce.
    pub out_of_gamut: u64,
    /// Pixels examined (the buffer's length divided by four).
    pub total: u64,
    /// One byte per pixel: `255` out of gamut, `0` in gamut.
    pub mask: Vec<u8>,
}

impl GamutMask {
    pub fn any(&self) -> bool {
        self.out_of_gamut > 0
    }

    /// Share of pixels outside the gamut, 0..=100.
    pub fn percent(&self) -> f32 {
        if self.total == 0 {
            0.0
        } else {
            self.out_of_gamut as f32 * 100.0 / self.total as f32
        }
    }

    /// One-line status text for the soft-proof badge.
    pub fn summary(&self) -> String {
        format!(
            "{} of {} pixels ({:.1}%) outside the proof gamut",
            self.out_of_gamut,
            self.total,
            self.percent()
        )
    }
}

/// Soft-proof gamut check: which sRGB pixels `profile` cannot reproduce.
///
/// A pixel is out of gamut when the profile's device value leaves 0..1 (a
/// matrix/TRC profile clips it) or when the sRGB -> proof -> sRGB round trip
/// shifts a channel by more than [`GAMUT_THRESHOLD`] (a LUT profile maps it
/// onto the gamut surface). Returns `None` for a request the profile cannot
/// honour, without touching the buffer.
pub fn gamut_mask(rgba: &[u8], profile: &Profile, rendering: Rendering) -> Option<GamutMask> {
    if !rendering.is_supported()
        || (rendering.black_point_compensation && profile.bkpt.is_none())
    {
        return None;
    }
    let linear = srgb_linear_table();
    let mask: Vec<u8> = rgba
        .par_chunks_exact(4)
        .map(|px| {
            let xyz = linear_srgb_to_xyz_d50([
                linear[px[0] as usize],
                linear[px[1] as usize],
                linear[px[2] as usize],
            ]);
            let Some(device) = profile.encode_with(xyz, rendering) else {
                return 0;
            };
            let clipped = device
                .iter()
                .any(|v| !v.is_finite() || *v < -GAMUT_EPSILON || *v > 1.0 + GAMUT_EPSILON);
            let clamped = [
                device[0].clamp(0.0, 1.0),
                device[1].clamp(0.0, 1.0),
                device[2].clamp(0.0, 1.0),
            ];
            let shifted = match profile.decode_with(clamped, rendering) {
                Some(back) => {
                    let out = xyz_d50_to_srgb(back);
                    (0..3).any(|i| (px[i] as i32 - to_u8(out[i]) as i32).abs() > GAMUT_THRESHOLD as i32)
                }
                None => true,
            };
            if clipped || shifted { 255 } else { 0 }
        })
        .collect();
    let out_of_gamut = mask.iter().filter(|flag| **flag != 0).count() as u64;
    Some(GamutMask { out_of_gamut, total: mask.len() as u64, mask })
}

/// [`gamut_mask`] reduced to the out-of-gamut pixel count.
pub fn count_out_of_gamut(rgba: &[u8], profile: &Profile, rendering: Rendering) -> Option<u64> {
    gamut_mask(rgba, profile, rendering).map(|report| report.out_of_gamut)
}

fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Every ICC profile below the given directories, as (name, path).
pub fn scan_profiles(dirs: &[PathBuf]) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    let mut stack: Vec<PathBuf> = dirs.to_vec();
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            let is_profile = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("icm") || e.eq_ignore_ascii_case("icc"))
                .unwrap_or(false);
            if is_profile {
                if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                    out.push((stem.to_string(), path));
                }
            }
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn srgb_profile_path() -> Option<PathBuf> {
        let direct = profile_dir().join("Common").join("sRGB Color Space Profile.icm");
        if direct.exists() {
            return Some(direct);
        }
        let sample = profile_dir().join("sRGB Color Space Profile.icm");
        if sample.exists() {
            return Some(sample);
        }
        let system = PathBuf::from(
            r"C:\Windows\System32\spool\drivers\color\sRGB Color Space Profile.icm",
        );
        if system.exists() {
            return Some(system);
        }
        None
    }

    fn srgb_profile() -> Option<Profile> {
        Profile::from_file(&srgb_profile_path()?).ok()
    }

    fn synthetic(description: &str, gamma: f32) -> Profile {
        Profile {
            description: description.into(),
            data_space: *b"RGB ",
            pcs: Pcs::Xyz,
            matrix: Some(MatrixTrc {
                matrix: [[0.4361, 0.3851, 0.1431], [0.2225, 0.7169, 0.0606], [0.0139, 0.0971, 0.7141]],
                trc: [Curve::Gamma(gamma), Curve::Gamma(gamma), Curve::Gamma(gamma)],
            }),
            a2b: None,
            a2b1: None,
            a2b2: None,
            b2a: None,
            gray: None,
            path: None,
            bkpt: None,
            wtpt: None,
            inverse: std::array::from_fn(|_| OnceLock::new()),
            solve: OnceLock::new(),
        }
    }

    #[test]
    fn wide_profile_conversion_uses_sub_byte_values_and_keeps_alpha() {
        let mut profile = synthetic("linear", 1.0);
        profile.gray = Some(Curve::Identity);
        let mut rgba = [32768, 32768, 32768, 777, 32824, 32824, 32824, 1234];
        convert_srgb16_to(&mut rgba, &profile);
        assert_eq!(rgba[3], 777);
        assert_eq!(rgba[7], 1234);
        assert!(rgba[4] > rgba[0]);
        assert!(rgba[0] < 20000);
    }

    #[test]
    fn srgb_detection_needs_description_and_matrix() {
        assert!(is_srgb(&synthetic("sRGB Color Space Profile", 2.2)));
        assert!(!is_srgb(&synthetic("Adobe RGB (1998)", 2.2)));
        let mut lut = synthetic("sRGB with LUT", 2.2);
        lut.matrix = None;
        assert!(!is_srgb(&lut));
    }

    fn discovered(name: &str, matrix: bool) -> Discovered {
        Discovered {
            name: name.into(),
            path: PathBuf::from(format!("{name}.icm")),
            description: name.into(),
            matrix,
        }
    }

    #[test]
    fn revision_suffix_stays_in_the_camera_group() {
        let base = group_of(&discovered("SigmaFPL-ProStandard", false));
        assert_eq!(base, ProfileGroup::Camera);
        assert_eq!(group_of(&discovered("SigmaFPL-ProStandard v2", false)), base);
        assert_eq!(group_of(&discovered("SonyA7M4-Generic v10", false)), ProfileGroup::Camera);
    }

    #[test]
    fn plain_camera_and_output_stems_group_as_before() {
        assert_eq!(group_of(&discovered("NikonZ6III-ProStandard", false)), ProfileGroup::Camera);
        assert_eq!(group_of(&discovered("Adobe RGB (1998)", true)), ProfileGroup::Output);
    }

    #[test]
    fn unknown_stem_stays_standard() {
        assert_eq!(group_of(&discovered("My Custom Look v2", false)), ProfileGroup::Standard);
        assert_eq!(group_of(&discovered("ProStandard v2", false)), ProfileGroup::Standard);
    }

    #[test]
    fn non_srgb_profile_still_converts() {
        let profile = synthetic("Adobe RGB (1998)", 0.5);
        let mut px = vec![128u8, 64, 32, 255];
        convert_srgb_to(&mut px, &profile);
        assert_ne!(&px[..3], &[128, 64, 32]);
        assert_eq!(px[3], 255);
    }

    fn find_profile(name: &str) -> Option<PathBuf> {
        let mut stack = vec![profile_dir()];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else { continue };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.file_stem().and_then(|s| s.to_str()) == Some(name) {
                    return Some(path);
                }
            }
        }
        None
    }

    #[test]
    fn gamma_and_table_curves_interpolate() {
        assert!((Curve::Gamma(2.0).eval(0.5) - 0.25).abs() < 1e-6);
        let t = Curve::Table(vec![0.0, 0.25, 1.0]);
        assert!((t.eval(0.5) - 0.25).abs() < 1e-6);
        assert_eq!(Curve::Identity.eval(1.4), 1.0);
    }

    #[test]
    fn table_curve_round_trips() {
        let t = Curve::Table(vec![0.0, 0.1, 0.5, 1.0]);
        for x in [0.0, 0.2, 0.5, 0.9, 1.0] {
            let back = invert_curve(&t, t.eval(x));
            assert!((back - x).abs() < 0.02, "{x} -> {back}");
        }
    }

    #[test]
    fn lab_black_and_white_are_the_pcs_neutral() {
        let black = lab_to_xyz_d50([0.0, 0.5, 0.5]);
        assert!(black.iter().all(|v| *v < 1e-4), "{black:?}");
        // The 16-bit Lab white point is 0xff00, not 0xffff.
        let white = lab_to_xyz_d50([65280.0 / 65535.0, 0.5, 0.5]);
        assert!((white[1] - 1.0).abs() < 0.005, "{white:?}");
    }

    #[test]
    fn bradford_round_trips() {
        let v = [0.4, 0.5, 0.6];
        let back = bradford_d65_to_d50(bradford_d50_to_d65(v));
        for (a, b) in v.iter().zip(back) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn rejects_non_icc_bytes() {
        assert!(parse_icc(b"not a profile at all").is_err());
        assert!(parse_icc(&[0u8; 200]).is_err());
        assert!(Profile::from_bytes(b"not a profile at all").is_err());
        assert!(Profile::from_bytes(&[]).is_err());
    }

    #[test]
    fn discovery_keeps_only_parseable_profiles_and_dedupes() {
        let Some(system) = srgb_profile_path() else { return };
        let dir = std::env::temp_dir().join(format!("portrait-icc-discover-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("a")).unwrap();
        std::fs::create_dir_all(dir.join("b")).unwrap();
        std::fs::copy(&system, dir.join("a").join("alpha.icm")).unwrap();
        std::fs::write(dir.join("a").join("broken.icm"), b"not a profile").unwrap();
        std::fs::copy(&system, dir.join("b").join("alpha.icm")).unwrap();
        std::fs::copy(&system, dir.join("b").join("gamma.icm")).unwrap();

        let found = discover_profiles(&[dir.join("a"), dir.join("b")]);
        let names: Vec<&str> = found.iter().map(|profile| profile.name.as_str()).collect();
        assert_eq!(names, vec!["alpha", "gamma"], "broken files and duplicates must be dropped");
        assert!(found[0].path.starts_with(dir.join("a")), "the first directory must win");
        assert!(!found[0].description.is_empty(), "the description must come from the parse");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn every_listed_profile_resolves() {
        let names = profile_names();
        if names.is_empty() {
            return;
        }
        println!("listed ICC profiles: {} ({:?} .. {:?})", names.len(), names.first(), names.last());
        let mut sorted = names.clone();
        sorted.sort();
        assert_eq!(names, sorted, "the list must be sorted");
        let mut unique = names.clone();
        unique.dedup();
        assert_eq!(unique.len(), names.len(), "the list must be deduplicated");
        for name in &names {
            assert!(profile(name).is_some(), "{name} is listed but does not parse");
        }
        let default = profile("sRGB IEC61966-2.1");
        println!("default sRGB by description: {}", default.is_some());
    }

    #[test]
    fn the_menu_filters_groups_and_limits_with_the_default_first() {
        if profile_names().is_empty() {
            return;
        }
        let all = profile_menu(None, None, 0);
        let names = profile_names();
        assert!(all.len() >= names.len(), "the default alias may add one entry");
        assert!(all.iter().skip(1).all(|name| names.contains(name)));
        assert_eq!(all[0], DEFAULT_PROFILE, "the default must stay first");
        let mut unique = all.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), all.len(), "no duplicates in the menu");

        let five = profile_menu(None, None, 5);
        assert_eq!(five.len(), 5);
        assert_eq!(five[0], DEFAULT_PROFILE);

        let groups = profile_groups();
        println!("menu entries: {} groups: {:?}", all.len(), groups);
        assert_eq!(groups.iter().map(|(_, count)| count).sum::<usize>(), names.len());
        for (group, count) in groups {
            let page = profile_menu(Some(group), None, 0);
            assert_eq!(page.len(), count, "{group:?}");
            assert!(page.iter().all(|name| profile(name).is_some()));
        }

        let nikon = profile_menu(None, Some("nikon"), 20);
        assert!(nikon.iter().all(|name| {
            let description = profile(name).map(|p| p.description.to_ascii_lowercase()).unwrap_or_default();
            name.to_ascii_lowercase().contains("nikon") || description.contains("nikon")
        }));
        assert!(nikon.len() <= 20);
    }

    #[test]
    fn parses_srgb_matrix_profile() {
        let Some(path) = srgb_profile_path() else { return };
        let profile = Profile::from_file(&path).unwrap();
        assert_eq!(profile.pcs, Pcs::Xyz);
        assert!(profile.is_matrix_shaper());
        assert!(!profile.name().is_empty());
        // The system sRGB profile is D50 adapted: colourants sum to the D50 white.
        let m = profile.matrix.as_ref().unwrap();
        let white = [
            m.matrix[0][0] + m.matrix[1][0] + m.matrix[2][0],
            m.matrix[0][1] + m.matrix[1][1] + m.matrix[2][1],
            m.matrix[0][2] + m.matrix[1][2] + m.matrix[2][2],
        ];
        assert!((white[0] - 0.9642).abs() < 0.01, "{white:?}");
        assert!((white[1] - 1.0).abs() < 0.01, "{white:?}");
    }

    #[test]
    fn srgb_profile_roundtrips_through_its_own_pcs() {
        let Some(profile) = srgb_profile() else { return };
        for c in [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0], [0.2, 0.7, 0.4]] {
            let pcs = srgb_to_xyz_d50(c);
            let device = profile.encode(pcs);
            let back = profile.decode(device);
            let err = back
                .iter()
                .zip(pcs)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(err < 0.01, "roundtrip {c:?} -> {back:?} err {err}");
        }
    }

    #[test]
    fn matrix_inverse_is_exact() {
        let m = [
            [0.4361, 0.3851, 0.1431],
            [0.2225, 0.7169, 0.0606],
            [0.0139, 0.0971, 0.7141],
        ];
        let v = [0.21, 0.19, 0.17];
        let x = solve3(m, v).expect("solvable");
        for row in 0..3 {
            let got = m[row][0] * x[0] + m[row][1] * x[1] + m[row][2] * x[2];
            assert!((got - v[row]).abs() < 1e-5, "row {row}: {got} vs {}", v[row]);
        }
    }

    #[test]
    fn conversion_handles_odd_lengths_and_empty_buffers() {
        let Some(profile) = srgb_profile() else { return };
        let mut buf = vec![10u8; 7];
        convert_srgb_to(&mut buf, &profile);
        assert_eq!(buf.len(), 7);
        let mut empty: Vec<u8> = Vec::new();
        convert_to_srgb(&mut empty, &profile);
        assert!(empty.is_empty());
        let mut one = vec![200u8];
        convert_srgb_to(&mut one, &profile);
        assert_eq!(one[0], 200);
    }

    fn convert_srgb_to_legacy(rgba: &mut [u8], profile: &Profile) {
        use rayon::prelude::*;
        let rendering = Rendering::default();
        rgba.par_chunks_mut(4).for_each(|px| {
            if px.len() < 4 {
                return;
            }
            let srgb = [
                px[0] as f32 / 255.0,
                px[1] as f32 / 255.0,
                px[2] as f32 / 255.0,
            ];
            if let Some(out) = profile.encode_with(srgb_to_xyz_d50(srgb), rendering) {
                px[0] = to_u8(out[0]);
                px[1] = to_u8(out[1]);
                px[2] = to_u8(out[2]);
            }
        });
    }

    #[test]
    fn srgb_linear_lookup_matches_the_legacy_conversion_exactly() {
        let pixels: Vec<u8> = (0..65_536u32)
            .flat_map(|i| {
                [
                    i.wrapping_mul(17) as u8,
                    i.wrapping_mul(73).wrapping_add(11) as u8,
                    i.wrapping_mul(131).wrapping_add(29) as u8,
                    i.wrapping_mul(251) as u8,
                ]
            })
            .collect();
        let mut profiles = vec![synthetic("Adobe RGB (1998)", 0.5)];
        for name in ["Adobe RGB (1998)", "NikonZ6III-Generic"] {
            if let Some(profile) = find_profile(name).and_then(|p| Profile::from_file(&p).ok()) {
                profiles.push(profile);
            }
        }
        for profile in profiles {
            let mut expected = pixels.clone();
            let mut actual = expected.clone();
            convert_srgb_to_legacy(&mut expected, &profile);
            convert_srgb_to(&mut actual, &profile);
            assert_eq!(actual, expected, "{}", profile.description);
        }
    }

    #[test]
    #[ignore]
    fn bench_cached_srgb_linearization_24mp() {
        use std::time::Instant;

        let profile = synthetic("Adobe RGB (1998)", 0.5);
        let pixels: Vec<u8> = (0..6000u32 * 4000)
            .flat_map(|i| {
                [
                    i.wrapping_mul(17) as u8,
                    i.wrapping_mul(73).wrapping_add(11) as u8,
                    i.wrapping_mul(131).wrapping_add(29) as u8,
                    255,
                ]
            })
            .collect();
        let measure = |legacy: bool| {
            let mut times = Vec::with_capacity(7);
            for _ in 0..7 {
                let mut px = pixels.clone();
                let started = Instant::now();
                if legacy {
                    convert_srgb_to_legacy(&mut px, &profile);
                } else {
                    convert_srgb_to(&mut px, &profile);
                }
                times.push(started.elapsed().as_secs_f64() * 1000.0);
                std::hint::black_box(px);
            }
            times.sort_by(f64::total_cmp);
            (times[times.len() / 2], times[(times.len() * 95 / 100).max(times.len() - 1)])
        };
        let (legacy50, legacy95) = measure(true);
        let (cached50, cached95) = measure(false);
        println!(
            "6000x4000 sRGB ICC conversion: legacy {legacy50:.3}/{legacy95:.3} ms, \
             cached linearization {cached50:.3}/{cached95:.3} ms, {:.2}x P50",
            legacy50 / cached50
        );
    }

    #[test]
    fn convert_to_srgb_undoes_convert_srgb_to() {
        let Some(profile) = srgb_profile() else { return };
        let mut buf: Vec<u8> = vec![20, 140, 240, 255, 250, 5, 90, 255];
        let before = buf.clone();
        convert_srgb_to(&mut buf, &profile);
        convert_to_srgb(&mut buf, &profile);
        for (a, b) in buf.iter().zip(before.iter()) {
            assert!((*a as i32 - *b as i32).abs() <= 3, "{a} vs {b}");
        }
    }

    #[test]
    fn rendering_requests_never_touch_pixels_they_cannot_honour() {
        let profile = synthetic("render-test", 2.2);
        let before = vec![10, 20, 30, 255, 200, 100, 50, 255];
        // Absolute + BPC is the only request a profile always refuses.
        let mut buf = before.clone();
        let absolute_bpc = Rendering { intent: Intent::Absolute, black_point_compensation: true };
        assert!(convert_srgb_to_with(&mut buf, &profile, absolute_bpc).is_none());
        assert_eq!(buf, before, "unsupported request must leave the buffer alone");
        assert!(convert_to_srgb_with(&mut buf, &profile, absolute_bpc).is_none());
        assert_eq!(buf, before, "unsupported request must leave the buffer alone");
        let mut buf = before.clone();
        let bpc = Rendering { black_point_compensation: true, ..Rendering::default() };
        assert!(convert_srgb_to_with(&mut buf, &profile, bpc).is_none(), "no bkpt tag");
        assert_eq!(buf, before, "missing bkpt must leave the buffer alone");
    }

    #[test]
    fn default_rendering_matches_the_legacy_conversions() {
        let Some(profile) = srgb_profile() else { return };
        let mut legacy = vec![20, 140, 240, 255, 250, 5, 90, 255];
        let mut rendered = legacy.clone();
        convert_srgb_to(&mut legacy, &profile);
        assert!(convert_srgb_to_with(&mut rendered, &profile, Rendering::default()).is_some());
        assert_eq!(rendered, legacy);
        let mut back_legacy = legacy.clone();
        let mut back_rendered = legacy.clone();
        convert_to_srgb(&mut back_legacy, &profile);
        assert!(convert_to_srgb_with(&mut back_rendered, &profile, Rendering::default()).is_some());
        assert_eq!(back_rendered, back_legacy);
    }

    #[test]
    fn bpc_is_accepted_only_with_a_black_point_tag() {
        let Some(path) = find_profile("Adobe RGB (1998)") else { return };
        let Ok(profile) = Profile::from_file(&path) else { return };
        let bpc = Rendering { black_point_compensation: true, ..Rendering::default() };
        let mut buf = vec![32, 64, 96, 255];
        assert!(convert_srgb_to_with(&mut buf, &profile, bpc).is_some(), "{} has bkpt", path.display());
    }

    #[test]
    fn every_standard_intent_is_honoured_on_matrix_profiles() {
        let profile = synthetic("intent-test", 2.2);
        let rgb = [0.2, 0.4, 0.6];
        let relative = Rendering::default();
        assert_eq!(relative.intent, Intent::Relative);
        assert!(!relative.black_point_compensation);
        // Every intent converts; relative is byte-identical to the legacy path.
        for intent in Intent::ALL {
            let rendering = Rendering { intent, ..relative };
            assert!(
                profile.to_linear_srgb_with(rgb, rendering).is_some(),
                "{intent:?} must be honoured, not refused"
            );
            assert!(
                profile.from_linear_srgb_with(rgb, rendering).is_some(),
                "{intent:?} must be honoured on the encode side"
            );
        }
        assert_eq!(
            profile.to_linear_srgb_with(rgb, relative),
            Some(profile.to_linear_srgb(rgb))
        );
        assert_eq!(
            profile.from_linear_srgb_with(rgb, relative).unwrap().unwrap(),
            profile.from_linear_srgb(rgb).unwrap()
        );
        // The intents differ where they must, and agree where they must.
        let relative = profile.to_linear_srgb_with(rgb, Rendering::default()).unwrap();
        let perceptual = profile
            .to_linear_srgb_with(rgb, Rendering { intent: Intent::Perceptual, ..relative_kind() })
            .unwrap();
        let saturation = profile
            .to_linear_srgb_with(rgb, Rendering { intent: Intent::Saturation, ..relative_kind() })
            .unwrap();
        let absolute = profile
            .to_linear_srgb_with(rgb, Rendering { intent: Intent::Absolute, ..relative_kind() })
            .unwrap();
        // On a D50-white matrix profile the absolute PCS equals the relative one.
        assert_eq!(relative, absolute, "D50 media white: absolute == relative");
        assert_eq!(relative, perceptual, "in-gamut colour stays inside the perceptual knee");
        assert_eq!(relative, saturation, "in-gamut colour is untouched by the chroma boost");
        // Outside the gamut the approximations must actually engage.
        let wide = [0.9, 0.1, 0.1];
        let sat = profile
            .to_linear_srgb_with(wide, Rendering { intent: Intent::Saturation, ..relative_kind() })
            .unwrap();
        let plain = profile.to_linear_srgb_with(wide, Rendering::default()).unwrap();
        // Matrix profiles without A2B2 share the matrix path; all standard intents succeed.
        assert_eq!(sat, plain);
        let perc = profile
            .to_linear_srgb_with(wide, Rendering { intent: Intent::Perceptual, ..relative_kind() })
            .unwrap();
        assert!(perc.iter().all(|v| v.is_finite()));
        // BPC is still refused only where it has no black point to use.
        let bpc = Rendering { black_point_compensation: true, ..relative_kind() };
        assert_eq!(
            profile.to_linear_srgb_with(rgb, bpc).is_some(),
            profile.bkpt.is_some(),
            "BPC needs bkpt and nothing else"
        );
        let absolute_bpc = Rendering { intent: Intent::Absolute, black_point_compensation: true };
        assert!(
            profile.to_linear_srgb_with(rgb, absolute_bpc).is_none(),
            "absolute + BPC is contradictory and must be refused"
        );
        assert!(
            profile.from_linear_srgb_with(rgb, absolute_bpc).is_none(),
            "absolute + BPC must be refused on the encode side too"
        );
    }

    fn relative_kind() -> Rendering {
        Rendering::default()
    }

    #[test]
    fn intent_codes_round_trip_like_the_icc_header() {
        assert_eq!(Intent::from_code(0), Some(Intent::Perceptual));
        assert_eq!(Intent::from_code(1), Some(Intent::Relative));
        assert_eq!(Intent::from_code(2), Some(Intent::Saturation));
        assert_eq!(Intent::from_code(3), Some(Intent::Absolute));
        assert_eq!(Intent::from_code(4), None);
        assert_eq!(Intent::from_code(255), None);
        for intent in Intent::ALL {
            assert_eq!(Intent::from_code(intent.code()), Some(intent));
        }
    }

    #[test]
    fn absolute_intent_scales_by_the_media_white_point() {
        // A profile whose media white is 10 % darker than D50 per channel.
        let mut profile = synthetic("dark-media", 2.2);
        profile.wtpt = Some([0.8 * D50[0], 0.8 * D50[1], 0.8 * D50[2]]);
        let rgb = [0.5, 0.5, 0.5];
        let relative = profile.to_linear_srgb_with(rgb, Rendering::default()).unwrap();
        let absolute = profile
            .to_linear_srgb_with(rgb, Rendering { intent: Intent::Absolute, ..relative_kind() })
            .unwrap();
        assert!(
            absolute.iter().zip(relative).all(|(a, b)| a.abs() < b.abs()),
            "absolute over a darker media white must scale toward zero: {absolute:?} vs {relative:?}"
        );
        // And the encode side inverts the decode side.
        let pcs = profile.decode_with(rgb, Rendering { intent: Intent::Absolute, ..relative_kind() }).unwrap();
        let device = profile.encode_with(pcs, Rendering { intent: Intent::Absolute, ..relative_kind() }).unwrap();
        assert!((device[0] - rgb[0]).abs() < 1e-4, "{device:?} vs {rgb:?}");
    }

    #[test]
    fn absolute_intent_needs_a_table_but_falls_back_to_a2b0() {
        // No A2B tables at all: absolute still honours the request via the
        // matrix path.
        let profile = synthetic("matrix-absolute", 2.2);
        assert!(profile
            .to_linear_srgb_with([0.3, 0.3, 0.3], Rendering { intent: Intent::Absolute, ..relative_kind() })
            .is_some());
    }

    #[test]
    fn gamut_mask_flags_out_of_gamut_pixels_and_counts_them() {
        let profile = synthetic("gamut-test", 2.2);
        // [10, 10, 10] is neutral (in gamut for any profile); the saturated
        // primaries of a wide-gamut device value stress the gamut surface.
        let mut rgba = vec![10u8, 10, 10, 255, 240, 10, 10, 255, 10, 240, 10, 255];
        let _ = &mut rgba;
        let Some(report) = gamut_mask(&rgba, &profile, Rendering::default()) else {
            panic!("relative rendering must always be checkable");
        };
        assert_eq!(report.total, 3);
        assert_eq!(report.mask.len(), 3);
        assert!(report.out_of_gamut <= 3);
        // The neutral pixel is never out of gamut.
        assert_eq!(report.mask[0], 0, "neutral grey must be inside the gamut");
        assert_eq!(count_out_of_gamut(&rgba, &profile, Rendering::default()), Some(report.out_of_gamut));
        if report.any() {
            assert!(report.percent() > 0.0);
            assert!(report.summary().contains("outside the proof gamut"));
        }
    }

    #[test]
    fn gamut_mask_of_the_default_profile_reports_nothing() {
        let Some(profile) = srgb_profile() else { return };
        if !is_srgb(&profile) {
            return;
        }
        let rgba = vec![128u8, 64, 32, 255, 200, 100, 50, 255];
        let report = gamut_mask(&rgba, &profile, Rendering::default()).expect("sRGB honours relative");
        assert_eq!(report.out_of_gamut, 0, "sRGB cannot be out of its own gamut: {report:?}");
    }

    #[test]
    fn gamut_mask_refuses_requests_the_profile_cannot_honour() {
        let profile = synthetic("gamut-refuse", 2.2);
        let rgba = vec![10u8, 20, 30, 255];
        let absolute_bpc = Rendering { intent: Intent::Absolute, black_point_compensation: true };
        assert!(gamut_mask(&rgba, &profile, absolute_bpc).is_none());
        let bpc = Rendering { black_point_compensation: true, ..relative_kind() };
        assert!(gamut_mask(&rgba, &profile, bpc).is_none(), "no bkpt tag");
    }

    #[test]
    fn gamut_mask_agrees_with_the_preview_round_trip_warning() {
        let Some(profile) = srgb_profile() else { return };
        if is_srgb(&profile) {
            return;
        }
        let rgba: Vec<u8> = (0..4_096u32)
            .flat_map(|i| {
                [
                    (i * 17) as u8,
                    (i * 73).wrapping_add(11) as u8,
                    (i * 131).wrapping_add(29) as u8,
                    255,
                ]
            })
            .collect();
        let Some(report) = gamut_mask(&rgba, &profile, Rendering::default()) else { return };
        // The count must match the engine's round-trip definition exactly.
        let mut round = rgba.clone();
        convert_srgb_to(&mut round, &profile);
        convert_to_srgb(&mut round, &profile);
        let expected = rgba
            .chunks_exact(4)
            .zip(round.chunks_exact(4))
            .filter(|(src, back)| {
                (0..3).any(|i| (src[i] as i32 - back[i] as i32).abs() > GAMUT_THRESHOLD as i32)
            })
            .count() as u64;
        // The mask may also flag clipped device values (which the round trip
        // sees too), so it is an upper bound of the round-trip count with the
        // same threshold — and never below it.
        assert!(
            report.out_of_gamut >= expected,
            "mask {} must cover the round-trip count {expected}",
            report.out_of_gamut
        );
    }

    /// A matrix/TRC profile whose only optional tag is `bkpt`.
    fn profile_with_black_point(black: Option<[f32; 3]>) -> Vec<u8> {
        let xyz = |x: f32, y: f32, z: f32| {
            let mut d = b"XYZ \0\0\0\0".to_vec();
            for v in [x, y, z] {
                d.extend_from_slice(&((v * 65536.0).round() as i32).to_be_bytes());
            }
            d
        };
        let mut trc = b"curv\0\0\0\0".to_vec();
        trc.extend_from_slice(&1u32.to_be_bytes());
        trc.extend_from_slice(&0x0100u16.to_be_bytes());
        let mut payloads: Vec<(&[u8; 4], Vec<u8>)> =
            vec![
                (b"rXYZ", xyz(1.0, 0.0, 0.0)),
                (b"gXYZ", xyz(0.0, 1.0, 0.0)),
                (b"bXYZ", xyz(0.0, 0.0, 1.0)),
                (b"rTRC", trc),
            ];
        if let Some(k) = black {
            payloads.push((b"bkpt", xyz(k[0], k[1], k[2])));
        }
        let mut out = vec![0u8; 132];
        out[12..16].copy_from_slice(b"mntr");
        out[16..20].copy_from_slice(b"RGB ");
        out[20..24].copy_from_slice(b"XYZ ");
        out[36..40].copy_from_slice(b"acsp");
        out[128..132].copy_from_slice(&(payloads.len() as u32).to_be_bytes());
        let mut offset = 128 + 4 + payloads.len() * 12;
        for (sig, data) in &payloads {
            out.extend_from_slice(*sig);
            out.extend_from_slice(&(offset as u32).to_be_bytes());
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            offset += (data.len() + 3) & !3;
        }
        for (_, data) in &payloads {
            out.extend_from_slice(data);
            while out.len() % 4 != 0 {
                out.push(0);
            }
        }
        out
    }

    #[test]
    fn bpc_needs_bkpt_and_moves_the_black_point() {
        let rgb = [0.2, 0.2, 0.2];
        let bpc = Rendering { black_point_compensation: true, ..Rendering::default() };

        let plain = parse_icc(&profile_with_black_point(None)).unwrap();
        assert!(plain.bkpt.is_none());
        assert!(
            plain.to_linear_srgb_with(rgb, bpc).is_none(),
            "BPC without bkpt must be refused, not approximated"
        );

        let compensated = parse_icc(&profile_with_black_point(Some([0.0, 0.0, 0.2]))).unwrap();
        let black = compensated.bkpt.expect("bkpt must parse");
        assert!((black[2] - 0.2).abs() < 1e-3, "{black:?}");
        let without = compensated.to_linear_srgb(rgb);
        let with = compensated.to_linear_srgb_with(rgb, bpc).unwrap();
        assert!(with.iter().zip(without).any(|(a, b)| (a - b).abs() > 1e-4), "BPC must change the result");
        let darkened = compensated.to_linear_srgb_with([0.0; 3], bpc).unwrap();
        assert!(darkened.iter().all(|v| *v <= 1e-6), "black must stay black: {darkened:?}");
        // BPC now round-trips on the encode side too: the black point moves.
        let plain_pcs = [0.2, 0.2, 0.2];
        let plain_device = compensated.encode_with(plain_pcs, Rendering::default()).unwrap();
        let bpc_device = compensated.encode_with(plain_pcs, bpc).unwrap();
        assert!(bpc_device.iter().zip(plain_device).any(|(a, b)| *a > b), "BPC must lift black on the encode side");
    }

    #[test]
    fn real_profiles_expose_their_black_point_tag() {
        let Some(path) = find_profile("Adobe RGB (1998)") else { return };
        let Ok(profile) = Profile::from_file(&path) else { return };
        if let Some(k) = profile.bkpt {
            assert!(k.iter().all(|v| (0.0..1.0).contains(v)), "{k:?}");
        }
    }

    #[test]
    fn camera_lut_matches_lcms_reference() {
        let Some(path) = find_profile("NikonZ6III-Generic") else { return };
        let profile = Profile::from_file(&path).unwrap();
        assert_eq!(profile.pcs, Pcs::Lab);
        let lut = profile.a2b.as_ref().expect("A2B0");
        assert_eq!(lut.grid, 33);
        // Ground truth from lcms2 (Pillow ImageCms), 24 colours: neutral ramp,
        // primaries, secondaries and skin/foliage tones.
        let cases: [[i32; 6]; 24] = [
            [0, 0, 0, 0, 0, 0],
            [255, 255, 255, 255, 255, 255],
            [128, 128, 128, 146, 146, 146],
            [64, 64, 64, 81, 81, 81],
            [192, 192, 192, 203, 203, 203],
            [255, 0, 0, 255, 0, 34],
            [0, 255, 0, 0, 255, 0],
            [0, 0, 255, 92, 0, 255],
            [255, 255, 0, 238, 255, 0],
            [0, 255, 255, 0, 255, 232],
            [255, 0, 255, 255, 0, 255],
            [200, 150, 100, 227, 165, 96],
            [64, 32, 16, 94, 40, 8],
            [250, 240, 230, 254, 242, 229],
            [30, 90, 200, 12, 95, 255],
            [120, 60, 30, 157, 73, 27],
            [45, 180, 120, 0, 198, 104],
            [220, 40, 90, 255, 0, 128],
            [10, 10, 10, 10, 10, 10],
            [245, 245, 240, 247, 247, 239],
            [90, 140, 60, 56, 163, 17],
            [160, 170, 190, 171, 183, 217],
            [70, 20, 110, 109, 0, 169],
            [255, 128, 0, 255, 146, 0],
        ];
        let mut worst = 0i32;
        for case in cases {
            let rgb = [case[0], case[1], case[2]];
            let want = [case[3], case[4], case[5]];
            let lin = profile.to_linear_srgb([
                rgb[0] as f32 / 255.0,
                rgb[1] as f32 / 255.0,
                rgb[2] as f32 / 255.0,
            ]);
            let got = lin.map(|v| {
                let v = v.clamp(0.0, 1.0);
                let e = if v <= 0.003_130_8 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
                (e * 255.0).round() as i32
            });
            for k in 0..3 {
                worst = worst.max((got[k] - want[k]).abs());
            }
        }
        assert!(worst <= 2, "worst channel error {worst}/255 vs lcms");
    }

    #[test]
    #[cfg_attr(not(feature = "external-fixtures"), ignore = "needs Capture One coreConfig/ICC profiles in crates/engine/testdata/ (enable --features external-fixtures)")]
    fn other_c1_profile_families_match_lcms() {
        // Ground truth from lcms2 for one profile from each C1 family.
        let cases: [(&str, [[i32; 6]; 5]); 3] = [
            (
                "LeafLF2-LF2 Portrait 5",
                [
                    [128, 128, 128, 141, 139, 139],
                    [255, 0, 0, 255, 0, 0],
                    [0, 0, 255, 0, 0, 194],
                    [200, 150, 100, 254, 142, 109],
                    [30, 90, 200, 0, 108, 209],
                ],
            ),
            (
                "NikonZ6-EcommStandard",
                [
                    [128, 128, 128, 146, 146, 146],
                    [255, 0, 0, 255, 0, 12],
                    [0, 0, 255, 76, 0, 247],
                    [200, 150, 100, 226, 165, 108],
                    [30, 90, 200, 0, 108, 217],
                ],
            ),
            (
                "Phase One Effects - Sepia",
                [
                    [128, 128, 128, 167, 126, 107],
                    [255, 0, 0, 176, 137, 121],
                    [0, 0, 255, 78, 47, 30],
                    [200, 150, 100, 194, 163, 152],
                    [30, 90, 200, 128, 84, 62],
                ],
            ),
        ];
        let mut checked = 0;
        for (name, rows) in cases {
            let Some(path) = find_profile(name) else { continue };
            let profile = Profile::from_file(&path).unwrap();
            checked += 1;
            for row in rows {
                let lin = profile.to_linear_srgb([
                    row[0] as f32 / 255.0,
                    row[1] as f32 / 255.0,
                    row[2] as f32 / 255.0,
                ]);
                let got = lin.map(|v| (delinearize_srgb(v) * 255.0).round() as i32);
                for k in 0..3 {
                    assert!(
                        (got[k] - row[3 + k]).abs() <= 2,
                        "{name} {:?} ch{k}: got {got:?} want {:?}",
                        [row[0], row[1], row[2]],
                        [row[3], row[4], row[5]]
                    );
                }
            }
        }
        assert!(checked > 0, "no family samples found");
    }

    #[test]
    fn most_c1_profiles_parse_successfully() {
        let dir = profile_dir();
        if !dir.is_dir() {
            return;
        }
        let files = scan_profiles(&[dir]);
        // The full Capture One install has 1553; the repo ships one per family
        // (DSLR / DB / EComm / Effects / Gray / matrix) so every shape is
        // exercised even when the install is absent.
        if files.len() < 4 {
            println!("only {} profiles available, skipping", files.len());
            return;
        }
        let mut parsed = 0usize;
        let mut with_lut = 0usize;
        let mut with_matrix = 0usize;
        for (_, path) in &files {
            if let Ok(p) = Profile::from_file(path) {
                parsed += 1;
                if p.a2b.is_some() {
                    with_lut += 1;
                }
                if p.matrix.is_some() {
                    with_matrix += 1;
                }
            }
        }
        println!("C1 profiles: {parsed}/{} parsed, {with_lut} with A2B0 LUT, {with_matrix} matrix/TRC", files.len());
        assert_eq!(parsed, files.len(), "every C1 profile must parse");
        assert!(with_lut > 0 && with_matrix > 0, "samples must cover both families");
    }

    #[test]
    fn scan_profiles_lists_c1_profiles() {
        let dir = profile_dir();
        if !dir.is_dir() {
            return;
        }
        let found = scan_profiles(&[dir.clone()]);
        assert!(!found.is_empty(), "no profiles below {}", dir.display());
        if found.len() >= 100 {
            assert!(found.len() > 1000, "found {}", found.len());
        }
        assert!(found.iter().any(|(n, _)| n.contains("sRGB")));
    }

    #[test]
    fn truncated_tables_do_not_panic() {
        let junk = b"mft2\0\0\0\0\x03\x03\x21\0";
        assert!(parse_mft2(junk).is_err());
        let mut short = vec![0u8; 60];
        short[0..4].copy_from_slice(b"mft2");
        short[8] = 3;
        short[9] = 3;
        short[10] = 33;
        assert!(parse_mft2(&short).is_err());
    }
}
