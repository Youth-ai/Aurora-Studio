//! Native CUDA spatial & tensor operator kernels for Aurora Native Inference Engine.
//!
//! Covers ONNX pooling, reduction, resize (4 coordinate modes), constant pad,
//! 2D–5D transpose, concat, slice, gather, scatter_nd, expand, and tile.
//!
//! All dispatch entry points take raw CUDA device addresses (`u64`), making them
//! directly compatible with static VRAM offsets planned by `arena.rs` and
//! zero-dynamic-allocation execution.

#[cfg(windows)]
use std::ffi::c_void;

use crate::cuda::CudaError;
#[cfg(windows)]
use crate::cuda::Nvidia;
use crate::native_infer::graph::{
    ConvTransposeAttrs, CoordTransformMode, NearestMode, ResizeAttrs, ResizeMode,
};
use crate::Refusal;

pub const PTX: &str = include_str!("../../native/cuda/infer_spatial_tensor.ptx");

pub const KERNEL_MAXPOOL2D: &str = "maxpool2d_nchw_f32";
pub const KERNEL_AVGPOOL2D: &str = "avgpool2d_nchw_f32";
pub const KERNEL_GLOBAL_AVGPOOL: &str = "global_avgpool_nchw_f32";
const KERNEL_REDUCE_AXIS: &str = "reduce_axis_f32";
pub const KERNEL_RESIZE: &str = "resize_nchw_f32";
pub const KERNEL_PAD_CONSTANT: &str = "pad_constant_nchw_f32";
pub const KERNEL_PAD_CONSTANT_4D: &str = "pad_constant_4d_f32";
pub const KERNEL_TRANSPOSE_ND: &str = "transpose_nd_f32";
pub const KERNEL_CONCAT_AXIS: &str = "concat_axis_f32";
pub const KERNEL_SLICE_ND: &str = "slice_nd_f32";
pub const KERNEL_GATHER_AXIS: &str = "gather_axis_f32";
pub const KERNEL_COPY: &str = "copy_f32";
pub const KERNEL_COPY_BYTES: &str = "copy_bytes_u8";
pub const KERNEL_SCATTER_ND: &str = "scatter_nd_f32";
pub const KERNEL_EXPAND_ND: &str = "expand_nd_f32";
pub const KERNEL_TILE_ND: &str = "tile_nd_f32";

#[cfg(windows)]
const BLOCK_1D: u32 = 256;

/// Supported ONNX `Resize` coordinate / interpolation modes audited across all models.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResizeKernelMode {
    /// `mode=linear`, `coordinate_transformation_mode=half_pixel`
    LinearHalfPixel = 0,
    /// `mode=nearest`, `coordinate_transformation_mode=asymmetric`, `nearest_mode=floor`
    NearestAsymmetricFloor = 1,
    /// `mode=nearest`, `coordinate_transformation_mode=tf_half_pixel_for_nn`, `nearest_mode=floor`
    NearestTfHalfPixelForNnFloor = 2,
    /// `mode=linear`, `coordinate_transformation_mode=align_corners`
    LinearAlignCorners = 3,
}

impl ResizeKernelMode {
    pub fn from_attrs(
        mode: ResizeMode,
        coord_mode: CoordTransformMode,
        nearest_mode: NearestMode,
    ) -> Result<Self, CudaError> {
        match (mode, coord_mode, nearest_mode) {
            (ResizeMode::Linear, CoordTransformMode::HalfPixel, _) => Ok(Self::LinearHalfPixel),
            (ResizeMode::Linear, CoordTransformMode::AlignCorners, _) => Ok(Self::LinearAlignCorners),
            (ResizeMode::Nearest, CoordTransformMode::Asymmetric, NearestMode::Floor) => {
                Ok(Self::NearestAsymmetricFloor)
            }
            (ResizeMode::Nearest, CoordTransformMode::TfHalfPixelForNn, NearestMode::Floor) => {
                Ok(Self::NearestTfHalfPixelForNnFloor)
            }
            _ => Err(CudaError::Refused(Refusal::NotImplemented(0))),
        }
    }
}

// ============================================================================
// Portable attribute validation and CPU reference kernels
// ============================================================================
//
// The CUDA entry points above lower a fixed set of kernel ids; everything below
// is plain Rust and compiles on every host. It is the correctness oracle for
// the device path (the `#[cfg(all(test, windows))]` suite compares both) and it
// lets a host without a driver still validate ONNX attributes and produce
// reference pixels for the full operator matrix.

/// ONNX `Resize` output extent for one axis: `floor(in_dim * scale)`.
///
/// A non-finite or non-positive scale is refused, and a rounded-to-zero extent
/// is rejected because ONNX sizes must be positive.
pub fn resize_out_dim(in_dim: usize, scale: f64) -> Result<usize, CudaError> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(CudaError::Refused(Refusal::ValueOutOfRange("resize_scale")));
    }
    if in_dim == 0 {
        return Err(CudaError::Refused(Refusal::ShapeMismatch("resize_in_spatial")));
    }
    let scaled = (in_dim as f64 * scale).floor();
    if !scaled.is_finite() || scaled < 1.0 || scaled > usize::MAX as f64 {
        return Err(CudaError::Refused(Refusal::ValueOutOfRange("resize_out_dim")));
    }
    Ok(scaled as usize)
}

/// ONNX `Resize` output `(h, w)` for the given source extents and scales.
pub fn resize_out_dims(
    in_h: usize,
    in_w: usize,
    scale_h: f64,
    scale_w: f64,
) -> Result<(usize, usize), CudaError> {
    Ok((resize_out_dim(in_h, scale_h)?, resize_out_dim(in_w, scale_w)?))
}

/// Rejects `Resize` attributes that cannot produce a well-defined output.
///
/// Every enum combination is legal ONNX, but a non-finite `cubic_coeff_a`
/// would make the cubic weights NaN, so it is refused here before any pixel is
/// touched.
pub fn validate_resize_attrs(attrs: &ResizeAttrs) -> Result<(), CudaError> {
    if !attrs.cubic_coeff_a.is_finite() {
        return Err(CudaError::Refused(Refusal::ValueOutOfRange(
            "resize_cubic_coeff_a",
        )));
    }
    Ok(())
}

/// True when the checked-in `resize_nchw_f32` PTX image can execute this
/// combination. The CPU reference below covers the full matrix; the device
/// kernel only understands the four modes it was compiled with.
pub fn resize_gpu_supported(
    mode: ResizeMode,
    coord_mode: CoordTransformMode,
    nearest_mode: NearestMode,
) -> bool {
    ResizeKernelMode::from_attrs(mode, coord_mode, nearest_mode).is_ok()
}

/// ONNX source-coordinate mapping for one output index.
fn resize_source_coord(
    coord_mode: CoordTransformMode,
    out_idx: usize,
    out_dim: usize,
    in_dim: usize,
) -> f64 {
    let scale = out_dim as f64 / in_dim as f64;
    let x = out_idx as f64;
    match coord_mode {
        CoordTransformMode::HalfPixel => (x + 0.5) / scale - 0.5,
        CoordTransformMode::PytorchHalfPixel => {
            if out_dim > 1 {
                (x + 0.5) / scale - 0.5
            } else {
                0.0
            }
        }
        CoordTransformMode::AlignCorners => {
            if out_dim > 1 {
                x * (in_dim - 1) as f64 / (out_dim - 1) as f64
            } else {
                0.0
            }
        }
        CoordTransformMode::Asymmetric => x / scale,
        CoordTransformMode::TfHalfPixelForNn => (x + 0.5) / scale,
    }
}

/// ONNX `nearest_mode` rounding of a (possibly fractional) source coordinate.
fn apply_nearest_mode(x: f64, mode: NearestMode) -> isize {
    match mode {
        NearestMode::Floor => x.floor() as isize,
        NearestMode::Ceil => x.ceil() as isize,
        NearestMode::RoundPreferFloor => (x - 0.5).ceil() as isize,
        NearestMode::RoundPreferCeil => (x + 0.5).floor() as isize,
    }
}

#[inline]
fn clamp_index(index: isize, dim: usize) -> usize {
    index.clamp(0, dim.saturating_sub(1) as isize) as usize
}

/// Cubic-convolution weight `W(t)` used by ONNX `Resize` (`mode=cubic`).
fn cubic_weight(t: f64, a: f64) -> f64 {
    let x = t.abs();
    if x <= 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        a * x * x * x - 5.0 * a * x * x + 8.0 * a * x - 4.0 * a
    } else {
        0.0
    }
}

#[inline]
fn sample_linear(plane: &[f32], in_h: usize, in_w: usize, fy: f64, fx: f64) -> f32 {
    let fy = fy.clamp(0.0, (in_h - 1) as f64);
    let fx = fx.clamp(0.0, (in_w - 1) as f64);
    let y0 = fy.floor() as usize;
    let x0 = fx.floor() as usize;
    let y1 = (y0 + 1).min(in_h - 1);
    let x1 = (x0 + 1).min(in_w - 1);
    let wy = (fy - y0 as f64) as f32;
    let wx = (fx - x0 as f64) as f32;
    let v00 = plane[y0 * in_w + x0];
    let v01 = plane[y0 * in_w + x1];
    let v10 = plane[y1 * in_w + x0];
    let v11 = plane[y1 * in_w + x1];
    let top = v00 + wx * (v01 - v00);
    let bot = v10 + wx * (v11 - v10);
    top + wy * (bot - top)
}

#[inline]
fn sample_cubic(plane: &[f32], in_h: usize, in_w: usize, fy: f64, fx: f64, a: f64) -> f32 {
    let fy = fy.clamp(0.0, (in_h - 1) as f64);
    let fx = fx.clamp(0.0, (in_w - 1) as f64);
    let y0 = fy.floor() as isize;
    let x0 = fx.floor() as isize;
    let mut acc = 0.0f64;
    for dy in -1isize..=2 {
        let yy = clamp_index(y0 + dy, in_h);
        let wy = cubic_weight(fy - (y0 + dy) as f64, a);
        if wy == 0.0 {
            continue;
        }
        for dx in -1isize..=2 {
            let xx = clamp_index(x0 + dx, in_w);
            let wx = cubic_weight(fx - (x0 + dx) as f64, a);
            acc += wy * wx * plane[yy * in_w + xx] as f64;
        }
    }
    acc as f32
}

/// Full CPU reference for ONNX 2D `Resize` on NCHW data.
///
/// Supports `mode ∈ {nearest, linear, cubic}` with every coordinate
/// transformation (`half_pixel`, `pytorch_half_pixel`, `align_corners`,
/// `asymmetric`, `tf_half_pixel_for_nn`). The CUDA kernel covers a subset; this
/// is the oracle it is compared against and the fallback for the rest.
#[allow(clippy::too_many_arguments)]
pub fn resize_nchw_cpu(
    input: &[f32],
    n: usize,
    c: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    mode: ResizeMode,
    coord_mode: CoordTransformMode,
    nearest_mode: NearestMode,
    cubic_coeff_a: f32,
) -> Result<Vec<f32>, CudaError> {
    if in_h == 0 || in_w == 0 {
        return Err(CudaError::Refused(Refusal::ShapeMismatch("resize_in_spatial")));
    }
    if out_h == 0 || out_w == 0 {
        return Err(CudaError::Refused(Refusal::ValueOutOfRange("resize_out_spatial")));
    }
    if !cubic_coeff_a.is_finite() {
        return Err(CudaError::Refused(Refusal::ValueOutOfRange(
            "resize_cubic_coeff_a",
        )));
    }
    let plane_in = in_h
        .checked_mul(in_w)
        .ok_or(CudaError::Refused(Refusal::ValueOutOfRange("resize_in_plane")))?;
    let plane_out = out_h
        .checked_mul(out_w)
        .ok_or(CudaError::Refused(Refusal::ValueOutOfRange("resize_out_plane")))?;
    let planes = n
        .checked_mul(c)
        .ok_or(CudaError::Refused(Refusal::ValueOutOfRange("resize_planes")))?;
    let expected_in = planes
        .checked_mul(plane_in)
        .ok_or(CudaError::Refused(Refusal::ValueOutOfRange("resize_input_len")))?;
    if input.len() != expected_in {
        return Err(CudaError::Refused(Refusal::ShapeMismatch("resize_input_len")));
    }
    let total_out = planes
        .checked_mul(plane_out)
        .ok_or(CudaError::Refused(Refusal::ValueOutOfRange("resize_output_len")))?;
    let mut out = vec![0.0f32; total_out];
    let a = cubic_coeff_a as f64;

    for nc in 0..planes {
        let plane = &input[nc * plane_in..(nc + 1) * plane_in];
        let dst = &mut out[nc * plane_out..(nc + 1) * plane_out];
        for oh in 0..out_h {
            let fy = resize_source_coord(coord_mode, oh, out_h, in_h);
            for ow in 0..out_w {
                let fx = resize_source_coord(coord_mode, ow, out_w, in_w);
                dst[oh * out_w + ow] = match mode {
                    ResizeMode::Nearest => {
                        let iy = clamp_index(apply_nearest_mode(fy, nearest_mode), in_h);
                        let ix = clamp_index(apply_nearest_mode(fx, nearest_mode), in_w);
                        plane[iy * in_w + ix]
                    }
                    ResizeMode::Linear => sample_linear(plane, in_h, in_w, fy, fx),
                    ResizeMode::Cubic => sample_cubic(plane, in_h, in_w, fy, fx, a),
                };
            }
        }
    }
    Ok(out)
}

/// Resolves a possibly-negative axis against `rank`, returning an explicit
/// refusal when it falls outside `[-rank, rank)`.
pub fn normalize_axis(axis: i64, rank: usize, label: &'static str) -> Result<usize, CudaError> {
    if rank == 0 {
        return Err(CudaError::Refused(Refusal::ShapeMismatch(label)));
    }
    let norm = if axis < 0 { axis + rank as i64 } else { axis };
    if norm < 0 || norm >= rank as i64 {
        return Err(CudaError::Refused(Refusal::ValueOutOfRange(label)));
    }
    Ok(norm as usize)
}

/// Resolves a possibly-negative gather/scatter index, refusing out-of-range
/// values instead of wrapping them silently.
pub fn normalize_index(index: i64, dim: usize, label: &'static str) -> Result<usize, CudaError> {
    if dim == 0 {
        return Err(CudaError::Refused(Refusal::ShapeMismatch(label)));
    }
    let norm = if index < 0 { index + dim as i64 } else { index };
    if norm < 0 || norm >= dim as i64 {
        return Err(CudaError::Refused(Refusal::ValueOutOfRange(label)));
    }
    Ok(norm as usize)
}

/// Concrete NCHW geometry for ONNX `ConvTranspose` (2D, rank 4).
///
/// `pads` follows ONNX order `[top, left, bottom, right]`; `group` divides both
/// the input and output channel counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvTransposeGeom {
    pub n: usize,
    pub c_in: usize,
    pub h_in: usize,
    pub w_in: usize,
    pub c_out: usize,
    pub kh: usize,
    pub kw: usize,
    pub sh: usize,
    pub sw: usize,
    pub dh: usize,
    pub dw: usize,
    pub pad_t: usize,
    pub pad_b: usize,
    pub pad_l: usize,
    pub pad_r: usize,
    pub out_pad_h: usize,
    pub out_pad_w: usize,
    pub group: usize,
    pub out_h: usize,
    pub out_w: usize,
}

impl ConvTransposeGeom {
    /// ONNX output extent for one axis:
    /// `(in - 1) * stride - pad_begin - pad_end + dilation * (kernel - 1) + 1 + output_padding`.
    pub fn out_dim(
        in_dim: usize,
        kernel: usize,
        stride: usize,
        pad_begin: usize,
        pad_end: usize,
        dilation: usize,
        output_padding: usize,
    ) -> Result<usize, CudaError> {
        if in_dim == 0 || kernel == 0 || stride == 0 || dilation == 0 {
            return Err(CudaError::Refused(Refusal::ValueOutOfRange(
                "conv_transpose_dim",
            )));
        }
        // ONNX requires output_padding < max(stride, dilation); a larger value
        // would let a padded cell wrap back onto a real input tap.
        if output_padding >= stride.max(dilation) {
            return Err(CudaError::Refused(Refusal::ValueOutOfRange(
                "conv_transpose_output_padding",
            )));
        }
        let raw = (in_dim - 1)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(output_padding))
            .and_then(|v| v.checked_add(dilation.checked_mul(kernel - 1)?))
            .and_then(|v| v.checked_add(1))
            .ok_or(CudaError::Refused(Refusal::ValueOutOfRange("conv_transpose_dim")))?;
        let pad_sum = pad_begin
            .checked_add(pad_end)
            .ok_or(CudaError::Refused(Refusal::ValueOutOfRange("conv_transpose_pad")))?;
        let out = raw.checked_sub(pad_sum).ok_or(CudaError::Refused(
            Refusal::ShapeMismatch("conv_transpose_pad_exceeds"),
        ))?;
        if out == 0 {
            return Err(CudaError::Refused(Refusal::ShapeMismatch(
                "conv_transpose_empty_output",
            )));
        }
        Ok(out)
    }

    /// Validates `ConvTranspose` attributes against NCHW input/weight shapes.
    pub fn from_shapes(
        x_shape: &[usize],
        w_shape: &[usize],
        attrs: &ConvTransposeAttrs,
    ) -> Result<Self, CudaError> {
        if x_shape.len() != 4 || w_shape.len() != 4 {
            return Err(CudaError::Refused(Refusal::ShapeMismatch(
                "conv_transpose_rank",
            )));
        }
        let (n, c_in, h_in, w_in) = (x_shape[0], x_shape[1], x_shape[2], x_shape[3]);
        let group = attrs.group;
        if group == 0 || c_in == 0 || h_in == 0 || w_in == 0 {
            return Err(CudaError::Refused(Refusal::ShapeMismatch(
                "conv_transpose_input",
            )));
        }
        if c_in % group != 0 || w_shape[1] == 0 {
            return Err(CudaError::Refused(Refusal::ShapeMismatch(
                "conv_transpose_group",
            )));
        }
        let c_out = w_shape[1]
            .checked_mul(group)
            .ok_or(CudaError::Refused(Refusal::ValueOutOfRange("conv_transpose_cout")))?;
        if w_shape[0] != c_in || c_out % group != 0 {
            return Err(CudaError::Refused(Refusal::ShapeMismatch(
                "conv_transpose_weight",
            )));
        }
        let (kh, kw) = match &attrs.kernel_shape {
            None => (w_shape[2], w_shape[3]),
            Some(k) => {
                if k.len() != 2 {
                    return Err(CudaError::Refused(Refusal::ShapeMismatch(
                        "conv_transpose_kernel_rank",
                    )));
                }
                (k[0], k[1])
            }
        };
        if kh == 0 || kw == 0 || kh != w_shape[2] || kw != w_shape[3] {
            return Err(CudaError::Refused(Refusal::ShapeMismatch(
                "conv_transpose_kernel",
            )));
        }
        let (sh, sw) = pair_attr(&attrs.strides, 1, "conv_transpose_strides")?;
        let (dh, dw) = pair_attr(&attrs.dilations, 1, "conv_transpose_dilations")?;
        if sh == 0 || sw == 0 || dh == 0 || dw == 0 {
            return Err(CudaError::Refused(Refusal::ValueOutOfRange(
                "conv_transpose_stride_dilation",
            )));
        }
        let (pad_t, pad_l, pad_b, pad_r) = pad4_attr(&attrs.pads)?;
        let (out_pad_h, out_pad_w) =
            pair_attr(&attrs.output_padding, 0, "conv_transpose_output_padding")?;

        let out_h = Self::out_dim(h_in, kh, sh, pad_t, pad_b, dh, out_pad_h)?;
        let out_w = Self::out_dim(w_in, kw, sw, pad_l, pad_r, dw, out_pad_w)?;
        Ok(Self {
            n,
            c_in,
            h_in,
            w_in,
            c_out,
            kh,
            kw,
            sh,
            sw,
            dh,
            dw,
            pad_t,
            pad_b,
            pad_l,
            pad_r,
            out_pad_h,
            out_pad_w,
            group,
            out_h,
            out_w,
        })
    }

    /// `[n, c_out, out_h, out_w]`.
    pub fn out_shape(&self) -> [usize; 4] {
        [self.n, self.c_out, self.out_h, self.out_w]
    }
}

/// Reads a 2-axis attribute, accepting zero, one (broadcast) or two entries.
fn pair_attr(
    values: &[usize],
    default: usize,
    label: &'static str,
) -> Result<(usize, usize), CudaError> {
    match values.len() {
        0 => Ok((default, default)),
        1 => Ok((values[0], values[0])),
        2 => Ok((values[0], values[1])),
        _ => Err(CudaError::Refused(Refusal::ShapeMismatch(label))),
    }
}

/// Reads ONNX `pads` in `[top, left, bottom, right]` order.
fn pad4_attr(values: &[usize]) -> Result<(usize, usize, usize, usize), CudaError> {
    match values.len() {
        0 => Ok((0, 0, 0, 0)),
        4 => Ok((values[0], values[1], values[2], values[3])),
        _ => Err(CudaError::Refused(Refusal::ShapeMismatch("conv_transpose_pads"))),
    }
}

/// Full CPU reference for ONNX `ConvTranspose` on NCHW data.
///
/// `weight` has shape `[c_in, c_out/group, kh, kw]`; inputs scatter onto the
/// output grid at `oh = ih*stride + kh*dilation - pad_top`, which is the
/// definition the CUDA gather kernel computes from the other direction.
pub fn conv_transpose2d_nchw_cpu(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    geom: &ConvTransposeGeom,
) -> Result<Vec<f32>, CudaError> {
    let ConvTransposeGeom {
        n,
        c_in,
        h_in,
        w_in,
        c_out,
        kh,
        kw,
        sh,
        sw,
        dh,
        dw,
        pad_t,
        pad_l,
        out_h,
        out_w,
        group,
        ..
    } = *geom;
    let cin_per_group = c_in / group;
    let cout_per_group = c_out / group;
    let in_len = n
        .checked_mul(c_in)
        .and_then(|v| v.checked_mul(h_in))
        .and_then(|v| v.checked_mul(w_in))
        .ok_or(CudaError::Refused(Refusal::ValueOutOfRange("conv_transpose_input_len")))?;
    if input.len() != in_len {
        return Err(CudaError::Refused(Refusal::ShapeMismatch(
            "conv_transpose_input_len",
        )));
    }
    let w_len = c_in
        .checked_mul(cout_per_group)
        .and_then(|v| v.checked_mul(kh))
        .and_then(|v| v.checked_mul(kw))
        .ok_or(CudaError::Refused(Refusal::ValueOutOfRange("conv_transpose_weight_len")))?;
    if weight.len() != w_len {
        return Err(CudaError::Refused(Refusal::ShapeMismatch(
            "conv_transpose_weight_len",
        )));
    }
    if let Some(b) = bias {
        if b.len() != c_out {
            return Err(CudaError::Refused(Refusal::ShapeMismatch(
                "conv_transpose_bias_len",
            )));
        }
    }
    let out_len = n
        .checked_mul(c_out)
        .and_then(|v| v.checked_mul(out_h))
        .and_then(|v| v.checked_mul(out_w))
        .ok_or(CudaError::Refused(Refusal::ValueOutOfRange("conv_transpose_output_len")))?;
    let mut out = vec![0.0f32; out_len];
    if let Some(b) = bias {
        for ni in 0..n {
            for co in 0..c_out {
                let base = (ni * c_out + co) * out_h * out_w;
                for slot in &mut out[base..base + out_h * out_w] {
                    *slot = b[co];
                }
            }
        }
    }

    for ni in 0..n {
        for ci in 0..c_in {
            let co_base = (ci / cin_per_group) * cout_per_group;
            for ih in 0..h_in {
                let oh_base = ih as isize * sh as isize - pad_t as isize;
                for iw in 0..w_in {
                    let xv = input[((ni * c_in + ci) * h_in + ih) * w_in + iw];
                    if xv == 0.0 {
                        continue;
                    }
                    let ow_base = iw as isize * sw as isize - pad_l as isize;
                    for cl in 0..cout_per_group {
                        let co = co_base + cl;
                        for ki in 0..kh {
                            let oh = oh_base + ki as isize * dh as isize;
                            if oh < 0 || oh >= out_h as isize {
                                continue;
                            }
                            for kj in 0..kw {
                                let ow = ow_base + kj as isize * dw as isize;
                                if ow < 0 || ow >= out_w as isize {
                                    continue;
                                }
                                let wv = weight[((ci * cout_per_group + cl) * kh + ki) * kw + kj];
                                out[((ni * c_out + co) * out_h + oh as usize) * out_w + ow as usize] +=
                                    xv * wv;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Computes ONNX 2D pooling output spatial size for `ceil_mode = false / true`.
pub fn pool2d_out_dim(
    in_dim: usize,
    kernel: usize,
    stride: usize,
    pad_begin: usize,
    pad_end: usize,
    dilation: usize,
    ceil_mode: bool,
) -> Result<usize, CudaError> {
    if kernel == 0 || stride == 0 || dilation == 0 {
        return Err(CudaError::Refused(Refusal::ValueOutOfRange("pool2d_params")));
    }
    let eff_k = dilation * (kernel - 1) + 1;
    let padded = in_dim + pad_begin + pad_end;
    if padded < eff_k {
        return Err(CudaError::Refused(Refusal::ShapeMismatch("pool2d_out_dim")));
    }
    let num = padded - eff_k;
    let out = if ceil_mode {
        (num + stride - 1) / stride + 1
    } else {
        num / stride + 1
    };
    Ok(out)
}

#[cfg(windows)]
#[inline]
fn grid_1d(total: usize) -> (u32, u32) {
    let blocks = ((total as u64) + (BLOCK_1D as u64) - 1) / (BLOCK_1D as u64);
    (blocks.max(1) as u32, 1)
}

#[cfg(windows)]
#[inline]
fn to_i32(val: usize, label: &'static str) -> Result<i32, CudaError> {
    i32::try_from(val).map_err(|_| CudaError::Refused(Refusal::ValueOutOfRange(label)))
}

#[cfg(windows)]
#[inline]
fn to_i32_signed(val: i64, label: &'static str) -> Result<i32, CudaError> {
    i32::try_from(val).map_err(|_| CudaError::Refused(Refusal::ValueOutOfRange(label)))
}

#[cfg(windows)]
fn contiguous_strides(shape: &[usize]) -> Result<Vec<usize>, CudaError> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1]
            .checked_mul(shape[i + 1])
            .ok_or(CudaError::Refused(Refusal::ValueOutOfRange("tensor_stride")))?;
    }
    Ok(strides)
}

#[cfg(windows)]
fn shape_numel(shape: &[usize]) -> Result<usize, CudaError> {
    shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or(CudaError::Refused(Refusal::ValueOutOfRange("tensor_numel")))
    })
}

#[cfg(windows)]
fn pad5_dims(shape: &[usize], label: &'static str) -> Result<[i32; 5], CudaError> {
    if shape.len() > 5 {
        return Err(CudaError::Refused(Refusal::ShapeMismatch(label)));
    }
    let mut out = [1i32; 5];
    let offset = 5 - shape.len();
    for (i, &d) in shape.iter().enumerate() {
        out[offset + i] = to_i32(d, label)?;
    }
    Ok(out)
}

// ============================================================================
// Windows CUDA Driver Dispatch Implementation
// ============================================================================

#[cfg(windows)]
pub struct SpatialTensorKernels {
    nvidia: Nvidia,
}

#[cfg(windows)]
impl SpatialTensorKernels {
    /// Loads `infer_spatial_tensor.ptx` into the process-wide CUDA driver domain.
    pub fn open() -> Result<Self, CudaError> {
        let nvidia = Nvidia::open_ptx(PTX)?;
        Ok(Self { nvidia })
    }

    /// Borrow the underlying [`Nvidia`] driver handle (e.g. for buffer allocation or sync).
    pub fn nvidia(&self) -> &Nvidia {
        &self.nvidia
    }

    #[allow(clippy::too_many_arguments)]
    pub fn maxpool2d_nchw_f32(
        &self,
        input: u64,
        output: u64,
        n: usize,
        c: usize,
        h: usize,
        w: usize,
        out_h: usize,
        out_w: usize,
        kh: usize,
        kw: usize,
        sh: usize,
        sw: usize,
        pad_t: usize,
        pad_l: usize,
        dh: usize,
        dw: usize,
    ) -> Result<(), CudaError> {
        let total = shape_numel(&[n, c, out_h, out_w])?;
        if total == 0 {
            return Ok(());
        }
        let mut p_in = input;
        let mut p_out = output;
        let mut p_n = to_i32(n, "n")?;
        let mut p_c = to_i32(c, "c")?;
        let mut p_h = to_i32(h, "h")?;
        let mut p_w = to_i32(w, "w")?;
        let mut p_oh = to_i32(out_h, "out_h")?;
        let mut p_ow = to_i32(out_w, "out_w")?;
        let mut p_kh = to_i32(kh, "kh")?;
        let mut p_kw = to_i32(kw, "kw")?;
        let mut p_sh = to_i32(sh, "sh")?;
        let mut p_sw = to_i32(sw, "sw")?;
        let mut p_pt = to_i32(pad_t, "pad_t")?;
        let mut p_pl = to_i32(pad_l, "pad_l")?;
        let mut p_dh = to_i32(dh, "dh")?;
        let mut p_dw = to_i32(dw, "dw")?;

        let mut params: [*mut c_void; 16] = [
            (&mut p_in as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut p_n as *mut i32).cast(),
            (&mut p_c as *mut i32).cast(),
            (&mut p_h as *mut i32).cast(),
            (&mut p_w as *mut i32).cast(),
            (&mut p_oh as *mut i32).cast(),
            (&mut p_ow as *mut i32).cast(),
            (&mut p_kh as *mut i32).cast(),
            (&mut p_kw as *mut i32).cast(),
            (&mut p_sh as *mut i32).cast(),
            (&mut p_sw as *mut i32).cast(),
            (&mut p_pt as *mut i32).cast(),
            (&mut p_pl as *mut i32).cast(),
            (&mut p_dh as *mut i32).cast(),
            (&mut p_dw as *mut i32).cast(),
        ];
        self.nvidia
            .launch_raw(KERNEL_MAXPOOL2D, grid_1d(total), (BLOCK_1D, 1), &mut params)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn avgpool2d_nchw_f32(
        &self,
        input: u64,
        output: u64,
        n: usize,
        c: usize,
        h: usize,
        w: usize,
        out_h: usize,
        out_w: usize,
        kh: usize,
        kw: usize,
        sh: usize,
        sw: usize,
        pad_t: usize,
        pad_l: usize,
        count_include_pad: bool,
    ) -> Result<(), CudaError> {
        let total = shape_numel(&[n, c, out_h, out_w])?;
        if total == 0 {
            return Ok(());
        }
        let mut p_in = input;
        let mut p_out = output;
        let mut p_n = to_i32(n, "n")?;
        let mut p_c = to_i32(c, "c")?;
        let mut p_h = to_i32(h, "h")?;
        let mut p_w = to_i32(w, "w")?;
        let mut p_oh = to_i32(out_h, "out_h")?;
        let mut p_ow = to_i32(out_w, "out_w")?;
        let mut p_kh = to_i32(kh, "kh")?;
        let mut p_kw = to_i32(kw, "kw")?;
        let mut p_sh = to_i32(sh, "sh")?;
        let mut p_sw = to_i32(sw, "sw")?;
        let mut p_pt = to_i32(pad_t, "pad_t")?;
        let mut p_pl = to_i32(pad_l, "pad_l")?;
        let mut p_cip: i32 = if count_include_pad { 1 } else { 0 };

        let mut params: [*mut c_void; 15] = [
            (&mut p_in as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut p_n as *mut i32).cast(),
            (&mut p_c as *mut i32).cast(),
            (&mut p_h as *mut i32).cast(),
            (&mut p_w as *mut i32).cast(),
            (&mut p_oh as *mut i32).cast(),
            (&mut p_ow as *mut i32).cast(),
            (&mut p_kh as *mut i32).cast(),
            (&mut p_kw as *mut i32).cast(),
            (&mut p_sh as *mut i32).cast(),
            (&mut p_sw as *mut i32).cast(),
            (&mut p_pt as *mut i32).cast(),
            (&mut p_pl as *mut i32).cast(),
            (&mut p_cip as *mut i32).cast(),
        ];
        self.nvidia
            .launch_raw(KERNEL_AVGPOOL2D, grid_1d(total), (BLOCK_1D, 1), &mut params)?;
        Ok(())
    }

    pub fn global_avgpool_nchw_f32(
        &self,
        input: u64,
        output: u64,
        n: usize,
        c: usize,
        h: usize,
        w: usize,
    ) -> Result<(), CudaError> {
        let nc = shape_numel(&[n, c])?;
        let spatial = shape_numel(&[h, w])?;
        if nc == 0 {
            return Ok(());
        }
        let mut p_in = input;
        let mut p_out = output;
        let mut p_nc = to_i32(nc, "nc")?;
        let mut p_spatial = to_i32(spatial, "spatial")?;

        let mut params: [*mut c_void; 4] = [
            (&mut p_in as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut p_nc as *mut i32).cast(),
            (&mut p_spatial as *mut i32).cast(),
        ];
        // Shared memory in kernel is fixed at 256 floats: blockDim.x must be 256.
        self.nvidia
            .launch_raw(KERNEL_GLOBAL_AVGPOOL, (nc as u32, 1), (256, 1), &mut params)?;
        Ok(())
    }

    /// Reduces `input` (rank ≤ 5) along the specified `axes` (supports negative axes).
    /// Empty `axes` reduces all axes (ONNX `noop_with_empty_axes=0` semantics).
    pub fn reduce_mean_f32(
        &self,
        input: u64,
        output: u64,
        in_shape: &[usize],
        axes: &[i64],
    ) -> Result<(), CudaError> {
        self.reduce_axis_f32(input, output, in_shape, axes, 0)
    }

    pub fn reduce_max_f32(
        &self,
        input: u64,
        output: u64,
        in_shape: &[usize],
        axes: &[i64],
    ) -> Result<(), CudaError> {
        self.reduce_axis_f32(input, output, in_shape, axes, 2)
    }

    pub fn reduce_sum_f32(
        &self,
        input: u64,
        output: u64,
        in_shape: &[usize],
        axes: &[i64],
    ) -> Result<(), CudaError> {
        self.reduce_axis_f32(input, output, in_shape, axes, 1)
    }

    fn reduce_axis_f32(
        &self,
        input: u64,
        output: u64,
        in_shape: &[usize],
        axes: &[i64],
        mut reduction: i32,
    ) -> Result<(), CudaError> {
        if in_shape.len() > 5 {
            return Err(CudaError::Refused(Refusal::ShapeMismatch("reduce_rank")));
        }
        let rank = in_shape.len();
        let offset = 5 - rank;
        let mut mask: i32 = 0;
        if axes.is_empty() {
            for i in 0..rank {
                mask |= 1 << (offset + i);
            }
        } else {
            for &ax in axes {
                let norm = if ax < 0 { ax + rank as i64 } else { ax };
                if norm < 0 || norm >= rank as i64 {
                    return Err(CudaError::Refused(Refusal::ValueOutOfRange("reduce_axis")));
                }
                mask |= 1 << (offset + norm as usize);
            }
        }

        let dims = pad5_dims(in_shape, "reduce_shape")?;
        let mut out_total: usize = 1;
        for i in 0..5 {
            if (mask & (1 << i)) == 0 {
                out_total = out_total
                    .checked_mul(dims[i] as usize)
                    .ok_or(CudaError::Refused(Refusal::ValueOutOfRange("reduce_out")))?;
            }
        }
        if out_total == 0 {
            return Ok(());
        }

        let mut p_in = input;
        let mut p_out = output;
        let mut d0 = dims[0];
        let mut d1 = dims[1];
        let mut d2 = dims[2];
        let mut d3 = dims[3];
        let mut d4 = dims[4];
        let mut p_mask = mask;
        let mut p_total = to_i32(out_total, "out_total")?;

        let mut params: [*mut c_void; 10] = [
            (&mut p_in as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut d0 as *mut i32).cast(),
            (&mut d1 as *mut i32).cast(),
            (&mut d2 as *mut i32).cast(),
            (&mut d3 as *mut i32).cast(),
            (&mut d4 as *mut i32).cast(),
            (&mut p_mask as *mut i32).cast(),
            (&mut p_total as *mut i32).cast(),
            (&mut reduction as *mut i32).cast(),
        ];
        self.nvidia
            .launch_raw(KERNEL_REDUCE_AXIS, grid_1d(out_total), (BLOCK_1D, 1), &mut params)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn resize_nchw_f32(
        &self,
        input: u64,
        output: u64,
        n: usize,
        c: usize,
        in_h: usize,
        in_w: usize,
        out_h: usize,
        out_w: usize,
        mode: ResizeKernelMode,
    ) -> Result<(), CudaError> {
        let total = shape_numel(&[n, c, out_h, out_w])?;
        if total == 0 {
            return Ok(());
        }
        if in_h == 0 || in_w == 0 {
            return Err(CudaError::Refused(Refusal::ShapeMismatch("resize_in_spatial")));
        }
        let mut p_in = input;
        let mut p_out = output;
        let mut p_n = to_i32(n, "n")?;
        let mut p_c = to_i32(c, "c")?;
        let mut p_ih = to_i32(in_h, "in_h")?;
        let mut p_iw = to_i32(in_w, "in_w")?;
        let mut p_oh = to_i32(out_h, "out_h")?;
        let mut p_ow = to_i32(out_w, "out_w")?;
        let mut p_mode = mode as i32;

        let mut params: [*mut c_void; 9] = [
            (&mut p_in as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut p_n as *mut i32).cast(),
            (&mut p_c as *mut i32).cast(),
            (&mut p_ih as *mut i32).cast(),
            (&mut p_iw as *mut i32).cast(),
            (&mut p_oh as *mut i32).cast(),
            (&mut p_ow as *mut i32).cast(),
            (&mut p_mode as *mut i32).cast(),
        ];
        self.nvidia
            .launch_raw(KERNEL_RESIZE, grid_1d(total), (BLOCK_1D, 1), &mut params)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pad_constant_nchw_f32(
        &self,
        input: u64,
        output: u64,
        n: usize,
        c: usize,
        in_h: usize,
        in_w: usize,
        pad_t: usize,
        pad_b: usize,
        pad_l: usize,
        pad_r: usize,
        const_val: f32,
    ) -> Result<(), CudaError> {
        let out_h = in_h + pad_t + pad_b;
        let out_w = in_w + pad_l + pad_r;
        let total = shape_numel(&[n, c, out_h, out_w])?;
        if total == 0 {
            return Ok(());
        }
        let mut p_in = input;
        let mut p_out = output;
        let mut p_n = to_i32(n, "n")?;
        let mut p_c = to_i32(c, "c")?;
        let mut p_ih = to_i32(in_h, "in_h")?;
        let mut p_iw = to_i32(in_w, "in_w")?;
        let mut p_pt = to_i32(pad_t, "pad_t")?;
        let mut p_pb = to_i32(pad_b, "pad_b")?;
        let mut p_pl = to_i32(pad_l, "pad_l")?;
        let mut p_pr = to_i32(pad_r, "pad_r")?;
        let mut p_val = const_val;

        let mut params: [*mut c_void; 11] = [
            (&mut p_in as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut p_n as *mut i32).cast(),
            (&mut p_c as *mut i32).cast(),
            (&mut p_ih as *mut i32).cast(),
            (&mut p_iw as *mut i32).cast(),
            (&mut p_pt as *mut i32).cast(),
            (&mut p_pb as *mut i32).cast(),
            (&mut p_pl as *mut i32).cast(),
            (&mut p_pr as *mut i32).cast(),
            (&mut p_val as *mut f32).cast(),
        ];
        self.nvidia
            .launch_raw(KERNEL_PAD_CONSTANT, grid_1d(total), (BLOCK_1D, 1), &mut params)?;
        Ok(())
    }

    /// General 4D NCHW constant padding supporting padding along all 4 dimensions (N, C, H, W).
    #[allow(clippy::too_many_arguments)]
    pub fn pad_constant_4d_f32(
        &self,
        input: u64,
        output: u64,
        in_shape: [usize; 4],
        pad_begin: [usize; 4],
        pad_end: [usize; 4],
        const_val: f32,
    ) -> Result<(), CudaError> {
        let out_n = in_shape[0] + pad_begin[0] + pad_end[0];
        let out_c = in_shape[1] + pad_begin[1] + pad_end[1];
        let out_h = in_shape[2] + pad_begin[2] + pad_end[2];
        let out_w = in_shape[3] + pad_begin[3] + pad_end[3];
        let total = shape_numel(&[out_n, out_c, out_h, out_w])?;
        if total == 0 {
            return Ok(());
        }
        let mut p_in = input;
        let mut p_out = output;
        let mut p_in_n = to_i32(in_shape[0], "in_n")?;
        let mut p_in_c = to_i32(in_shape[1], "in_c")?;
        let mut p_in_h = to_i32(in_shape[2], "in_h")?;
        let mut p_in_w = to_i32(in_shape[3], "in_w")?;
        let mut p_out_n = to_i32(out_n, "out_n")?;
        let mut p_out_c = to_i32(out_c, "out_c")?;
        let mut p_out_h = to_i32(out_h, "out_h")?;
        let mut p_out_w = to_i32(out_w, "out_w")?;
        let mut p_pn0 = to_i32(pad_begin[0], "pad_n0")?;
        let mut p_pc0 = to_i32(pad_begin[1], "pad_c0")?;
        let mut p_ph0 = to_i32(pad_begin[2], "pad_h0")?;
        let mut p_pw0 = to_i32(pad_begin[3], "pad_w0")?;
        let mut p_val = const_val;

        let mut params: [*mut c_void; 15] = [
            (&mut p_in as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut p_in_n as *mut i32).cast(),
            (&mut p_in_c as *mut i32).cast(),
            (&mut p_in_h as *mut i32).cast(),
            (&mut p_in_w as *mut i32).cast(),
            (&mut p_out_n as *mut i32).cast(),
            (&mut p_out_c as *mut i32).cast(),
            (&mut p_out_h as *mut i32).cast(),
            (&mut p_out_w as *mut i32).cast(),
            (&mut p_pn0 as *mut i32).cast(),
            (&mut p_pc0 as *mut i32).cast(),
            (&mut p_ph0 as *mut i32).cast(),
            (&mut p_pw0 as *mut i32).cast(),
            (&mut p_val as *mut f32).cast(),
        ];
        self.nvidia
            .launch_raw(KERNEL_PAD_CONSTANT_4D, grid_1d(total), (BLOCK_1D, 1), &mut params)?;
        Ok(())
    }

    /// General 1D–5D transpose with arbitrary permutation `perm`.
    pub fn transpose_nd_f32(
        &self,
        input: u64,
        output: u64,
        in_shape: &[usize],
        perm: &[usize],
    ) -> Result<(), CudaError> {
        let rank = in_shape.len();
        if rank == 0 || rank > 5 || perm.len() != rank {
            return Err(CudaError::Refused(Refusal::ShapeMismatch("transpose_nd")));
        }
        let mut seen = [false; 5];
        for &p in perm {
            if p >= rank || seen[p] {
                return Err(CudaError::Refused(Refusal::ValueOutOfRange("transpose_perm")));
            }
            seen[p] = true;
        }
        let total = shape_numel(in_shape)?;
        if total == 0 {
            return Ok(());
        }

        let in_strides = contiguous_strides(in_shape)?;
        let mut out_d = [1i32; 5];
        let mut mapped_s = [0i32; 5];
        let offset = 5 - rank;
        for (i, &p) in perm.iter().enumerate() {
            out_d[offset + i] = to_i32(in_shape[p], "transpose_out_d")?;
            mapped_s[offset + i] = to_i32(in_strides[p], "transpose_in_s")?;
        }

        let mut p_in = input;
        let mut p_out = output;
        let mut p_total = to_i32(total, "total")?;

        let mut params: [*mut c_void; 13] = [
            (&mut p_in as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut out_d[0] as *mut i32).cast(),
            (&mut out_d[1] as *mut i32).cast(),
            (&mut out_d[2] as *mut i32).cast(),
            (&mut out_d[3] as *mut i32).cast(),
            (&mut out_d[4] as *mut i32).cast(),
            (&mut mapped_s[0] as *mut i32).cast(),
            (&mut mapped_s[1] as *mut i32).cast(),
            (&mut mapped_s[2] as *mut i32).cast(),
            (&mut mapped_s[3] as *mut i32).cast(),
            (&mut mapped_s[4] as *mut i32).cast(),
            (&mut p_total as *mut i32).cast(),
        ];
        self.nvidia
            .launch_raw(KERNEL_TRANSPOSE_ND, grid_1d(total), (BLOCK_1D, 1), &mut params)?;
        Ok(())
    }

    /// Copies one source tensor segment into `dst` at `dst_axis_offset` along the concat axis.
    #[allow(clippy::too_many_arguments)]
    pub fn concat_segment_f32(
        &self,
        src: u64,
        dst: u64,
        outer: usize,
        src_axis_dim: usize,
        dst_axis_dim: usize,
        dst_axis_offset: usize,
        inner: usize,
    ) -> Result<(), CudaError> {
        let total = shape_numel(&[outer, src_axis_dim, inner])?;
        if total == 0 {
            return Ok(());
        }
        if dst_axis_offset + src_axis_dim > dst_axis_dim {
            return Err(CudaError::Refused(Refusal::ShapeMismatch("concat_segment")));
        }
        let mut p_src = src;
        let mut p_dst = dst;
        let mut p_outer = to_i32(outer, "outer")?;
        let mut p_src_ax = to_i32(src_axis_dim, "src_axis_dim")?;
        let mut p_dst_ax = to_i32(dst_axis_dim, "dst_axis_dim")?;
        let mut p_dst_off = to_i32(dst_axis_offset, "dst_axis_offset")?;
        let mut p_inner = to_i32(inner, "inner")?;

        let mut params: [*mut c_void; 7] = [
            (&mut p_src as *mut u64).cast(),
            (&mut p_dst as *mut u64).cast(),
            (&mut p_outer as *mut i32).cast(),
            (&mut p_src_ax as *mut i32).cast(),
            (&mut p_dst_ax as *mut i32).cast(),
            (&mut p_dst_off as *mut i32).cast(),
            (&mut p_inner as *mut i32).cast(),
        ];
        self.nvidia
            .launch_raw(KERNEL_CONCAT_AXIS, grid_1d(total), (BLOCK_1D, 1), &mut params)?;
        Ok(())
    }

    /// Concatenates multiple `(src_ptr, src_axis_dim)` segments into `dst` (`outer × sum_axis × inner`).
    pub fn concat_axis_f32(
        &self,
        inputs: &[(u64, usize)],
        dst: u64,
        outer: usize,
        inner: usize,
    ) -> Result<(), CudaError> {
        let dst_axis_dim: usize = inputs.iter().map(|&(_, d)| d).sum();
        let mut offset = 0usize;
        for &(src, src_axis_dim) in inputs {
            self.concat_segment_f32(src, dst, outer, src_axis_dim, dst_axis_dim, offset, inner)?;
            offset += src_axis_dim;
        }
        Ok(())
    }

    /// General ≤5D strided slice supporting positive or negative `steps`.
    /// `starts` and `steps` must already be normalized to valid indices in `in_shape`.
    pub fn slice_nd_f32(
        &self,
        input: u64,
        output: u64,
        in_shape: &[usize],
        out_shape: &[usize],
        starts: &[i64],
        steps: &[i64],
    ) -> Result<(), CudaError> {
        let rank = in_shape.len();
        if rank == 0
            || rank > 5
            || out_shape.len() != rank
            || starts.len() != rank
            || steps.len() != rank
        {
            return Err(CudaError::Refused(Refusal::ShapeMismatch("slice_nd")));
        }
        let total = shape_numel(out_shape)?;
        if total == 0 {
            return Ok(());
        }
        let in_strides = contiguous_strides(in_shape)?;
        let offset = 5 - rank;
        let mut out_d = [1i32; 5];
        let mut in_s = [0i32; 5];
        let mut st = [0i32; 5];
        let mut sp = [1i32; 5];
        for i in 0..rank {
            out_d[offset + i] = to_i32(out_shape[i], "slice_out_d")?;
            in_s[offset + i] = to_i32(in_strides[i], "slice_in_s")?;
            st[offset + i] = to_i32_signed(starts[i], "slice_start")?;
            sp[offset + i] = to_i32_signed(steps[i], "slice_step")?;
        }

        let mut p_in = input;
        let mut p_out = output;
        let mut p_total = to_i32(total, "total")?;

        let mut params: [*mut c_void; 23] = [
            (&mut p_in as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut out_d[0] as *mut i32).cast(),
            (&mut out_d[1] as *mut i32).cast(),
            (&mut out_d[2] as *mut i32).cast(),
            (&mut out_d[3] as *mut i32).cast(),
            (&mut out_d[4] as *mut i32).cast(),
            (&mut in_s[0] as *mut i32).cast(),
            (&mut in_s[1] as *mut i32).cast(),
            (&mut in_s[2] as *mut i32).cast(),
            (&mut in_s[3] as *mut i32).cast(),
            (&mut in_s[4] as *mut i32).cast(),
            (&mut st[0] as *mut i32).cast(),
            (&mut st[1] as *mut i32).cast(),
            (&mut st[2] as *mut i32).cast(),
            (&mut st[3] as *mut i32).cast(),
            (&mut st[4] as *mut i32).cast(),
            (&mut sp[0] as *mut i32).cast(),
            (&mut sp[1] as *mut i32).cast(),
            (&mut sp[2] as *mut i32).cast(),
            (&mut sp[3] as *mut i32).cast(),
            (&mut sp[4] as *mut i32).cast(),
            (&mut p_total as *mut i32).cast(),
        ];
        self.nvidia
            .launch_raw(KERNEL_SLICE_ND, grid_1d(total), (BLOCK_1D, 1), &mut params)?;
        Ok(())
    }

    /// Gathers slices along an axis using device-resident `i64` indices (handles negative indices).
    #[allow(clippy::too_many_arguments)]
    pub fn gather_axis_f32(
        &self,
        data: u64,
        indices_i64: u64,
        output: u64,
        outer: usize,
        axis_dim: usize,
        num_indices: usize,
        inner: usize,
    ) -> Result<(), CudaError> {
        let total = shape_numel(&[outer, num_indices, inner])?;
        if total == 0 {
            return Ok(());
        }
        if axis_dim == 0 {
            return Err(CudaError::Refused(Refusal::ShapeMismatch("gather_axis_dim")));
        }
        let mut p_data = data;
        let mut p_idx = indices_i64;
        let mut p_out = output;
        let mut p_outer = to_i32(outer, "outer")?;
        let mut p_ax = to_i32(axis_dim, "axis_dim")?;
        let mut p_num = to_i32(num_indices, "num_indices")?;
        let mut p_inner = to_i32(inner, "inner")?;

        let mut params: [*mut c_void; 7] = [
            (&mut p_data as *mut u64).cast(),
            (&mut p_idx as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut p_outer as *mut i32).cast(),
            (&mut p_ax as *mut i32).cast(),
            (&mut p_num as *mut i32).cast(),
            (&mut p_inner as *mut i32).cast(),
        ];
        self.nvidia
            .launch_raw(KERNEL_GATHER_AXIS, grid_1d(total), (BLOCK_1D, 1), &mut params)?;
        Ok(())
    }

    /// Device-to-device `f32` copy kernel.
    pub fn copy_f32(&self, src: u64, dst: u64, count: usize) -> Result<(), CudaError> {
        if count == 0 || src == dst {
            return Ok(());
        }
        let mut p_src = src;
        let mut p_dst = dst;
        let mut p_total = to_i32(count, "copy_count")?;
        let mut params: [*mut c_void; 3] = [
            (&mut p_src as *mut u64).cast(),
            (&mut p_dst as *mut u64).cast(),
            (&mut p_total as *mut i32).cast(),
        ];
        self.nvidia
            .launch_raw(KERNEL_COPY, grid_1d(count), (BLOCK_1D, 1), &mut params)?;
        Ok(())
    }

    /// Device-to-device exact byte copy kernel (safe for all dtypes including U8/F16/I64).
    pub fn copy_bytes_u8(&self, src: u64, dst: u64, total_bytes: usize) -> Result<(), CudaError> {
        if total_bytes == 0 || src == dst {
            return Ok(());
        }
        let mut p_src = src;
        let mut p_dst = dst;
        let mut p_total = to_i32(total_bytes, "copy_bytes")?;
        let mut params: [*mut c_void; 3] = [
            (&mut p_src as *mut u64).cast(),
            (&mut p_dst as *mut u64).cast(),
            (&mut p_total as *mut i32).cast(),
        ];
        self.nvidia
            .launch_raw(KERNEL_COPY_BYTES, grid_1d(total_bytes), (BLOCK_1D, 1), &mut params)?;
        Ok(())
    }

    /// ONNX `ScatterND` (`reduction=none`).
    ///
    /// If `output != data`, copies `data` to `output` first via `copy_f32`, then
    /// scatters `updates` into `output` using `indices_i64` (`[num_updates, index_depth_k]`).
    #[allow(clippy::too_many_arguments)]
    pub fn scatter_nd_f32(
        &self,
        data: u64,
        indices_i64: u64,
        updates: u64,
        output: u64,
        data_shape: &[usize],
        num_updates: usize,
        index_depth_k: usize,
    ) -> Result<(), CudaError> {
        let rank = data_shape.len();
        if rank == 0 || rank > 5 || index_depth_k == 0 || index_depth_k > rank {
            return Err(CudaError::Refused(Refusal::ShapeMismatch("scatter_nd")));
        }
        let data_numel = shape_numel(data_shape)?;
        if data != output {
            self.copy_f32(data, output, data_numel)?;
        }
        let slice_size = shape_numel(&data_shape[index_depth_k..])?;
        let total = shape_numel(&[num_updates, slice_size])?;
        if total == 0 {
            return Ok(());
        }
        let strides = contiguous_strides(data_shape)?;
        let mut d = [1i32; 5];
        let mut s = [0i32; 5];
        for i in 0..rank {
            d[i] = to_i32(data_shape[i], "scatter_dim")?;
            s[i] = to_i32(strides[i], "scatter_stride")?;
        }

        let mut p_idx = indices_i64;
        let mut p_upd = updates;
        let mut p_out = output;
        let mut p_nu = to_i32(num_updates, "num_updates")?;
        let mut p_k = to_i32(index_depth_k, "index_depth_k")?;
        let mut p_ss = to_i32(slice_size, "slice_size")?;

        let mut params: [*mut c_void; 16] = [
            (&mut p_idx as *mut u64).cast(),
            (&mut p_upd as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut p_nu as *mut i32).cast(),
            (&mut p_k as *mut i32).cast(),
            (&mut p_ss as *mut i32).cast(),
            (&mut d[0] as *mut i32).cast(),
            (&mut d[1] as *mut i32).cast(),
            (&mut d[2] as *mut i32).cast(),
            (&mut d[3] as *mut i32).cast(),
            (&mut d[4] as *mut i32).cast(),
            (&mut s[0] as *mut i32).cast(),
            (&mut s[1] as *mut i32).cast(),
            (&mut s[2] as *mut i32).cast(),
            (&mut s[3] as *mut i32).cast(),
            (&mut s[4] as *mut i32).cast(),
        ];
        self.nvidia
            .launch_raw(KERNEL_SCATTER_ND, grid_1d(total), (BLOCK_1D, 1), &mut params)?;
        Ok(())
    }

    /// NumPy-style broadcast expand for rank ≤ 5.
    pub fn expand_nd_f32(
        &self,
        input: u64,
        output: u64,
        in_shape: &[usize],
        out_shape: &[usize],
    ) -> Result<(), CudaError> {
        if in_shape.len() > 5 || out_shape.len() > 5 || out_shape.len() < in_shape.len() {
            return Err(CudaError::Refused(Refusal::ShapeMismatch("expand_nd_rank")));
        }
        let total = shape_numel(out_shape)?;
        if total == 0 {
            return Ok(());
        }
        let in_strides = contiguous_strides(in_shape)?;
        let out_rank = out_shape.len();
        let in_rank = in_shape.len();
        let out_offset = 5 - out_rank;
        let rank_diff = out_rank - in_rank;

        let mut out_d = [1i32; 5];
        let mut bcast_s = [0i32; 5];
        for i in 0..out_rank {
            out_d[out_offset + i] = to_i32(out_shape[i], "expand_out_d")?;
            if i >= rank_diff {
                let in_i = i - rank_diff;
                let in_dim = in_shape[in_i];
                if in_dim == out_shape[i] {
                    bcast_s[out_offset + i] = to_i32(in_strides[in_i], "expand_in_s")?;
                } else if in_dim == 1 {
                    bcast_s[out_offset + i] = 0;
                } else {
                    return Err(CudaError::Refused(Refusal::ShapeMismatch("expand_broadcast")));
                }
            }
        }

        let mut p_in = input;
        let mut p_out = output;
        let mut p_total = to_i32(total, "total")?;

        let mut params: [*mut c_void; 13] = [
            (&mut p_in as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut out_d[0] as *mut i32).cast(),
            (&mut out_d[1] as *mut i32).cast(),
            (&mut out_d[2] as *mut i32).cast(),
            (&mut out_d[3] as *mut i32).cast(),
            (&mut out_d[4] as *mut i32).cast(),
            (&mut bcast_s[0] as *mut i32).cast(),
            (&mut bcast_s[1] as *mut i32).cast(),
            (&mut bcast_s[2] as *mut i32).cast(),
            (&mut bcast_s[3] as *mut i32).cast(),
            (&mut bcast_s[4] as *mut i32).cast(),
            (&mut p_total as *mut i32).cast(),
        ];
        self.nvidia
            .launch_raw(KERNEL_EXPAND_ND, grid_1d(total), (BLOCK_1D, 1), &mut params)?;
        Ok(())
    }

    /// Periodic tensor tiling for rank ≤ 5.
    pub fn tile_nd_f32(
        &self,
        input: u64,
        output: u64,
        in_shape: &[usize],
        repeats: &[usize],
    ) -> Result<(), CudaError> {
        let rank = in_shape.len();
        if rank == 0 || rank > 5 || repeats.len() != rank {
            return Err(CudaError::Refused(Refusal::ShapeMismatch("tile_nd")));
        }
        let mut out_shape = Vec::with_capacity(rank);
        for i in 0..rank {
            out_shape.push(
                in_shape[i]
                    .checked_mul(repeats[i])
                    .ok_or(CudaError::Refused(Refusal::ValueOutOfRange("tile_out_dim")))?,
            );
        }
        let total = shape_numel(&out_shape)?;
        if total == 0 {
            return Ok(());
        }
        let in_strides = contiguous_strides(in_shape)?;
        let offset = 5 - rank;
        let mut out_d = [1i32; 5];
        let mut in_d = [1i32; 5];
        let mut in_s = [0i32; 5];
        for i in 0..rank {
            out_d[offset + i] = to_i32(out_shape[i], "tile_out_d")?;
            in_d[offset + i] = to_i32(in_shape[i], "tile_in_d")?;
            in_s[offset + i] = to_i32(in_strides[i], "tile_in_s")?;
        }

        let mut p_in = input;
        let mut p_out = output;
        let mut p_total = to_i32(total, "total")?;

        let mut params: [*mut c_void; 18] = [
            (&mut p_in as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut out_d[0] as *mut i32).cast(),
            (&mut out_d[1] as *mut i32).cast(),
            (&mut out_d[2] as *mut i32).cast(),
            (&mut out_d[3] as *mut i32).cast(),
            (&mut out_d[4] as *mut i32).cast(),
            (&mut in_d[0] as *mut i32).cast(),
            (&mut in_d[1] as *mut i32).cast(),
            (&mut in_d[2] as *mut i32).cast(),
            (&mut in_d[3] as *mut i32).cast(),
            (&mut in_d[4] as *mut i32).cast(),
            (&mut in_s[0] as *mut i32).cast(),
            (&mut in_s[1] as *mut i32).cast(),
            (&mut in_s[2] as *mut i32).cast(),
            (&mut in_s[3] as *mut i32).cast(),
            (&mut in_s[4] as *mut i32).cast(),
            (&mut p_total as *mut i32).cast(),
        ];
        self.nvidia
            .launch_raw(KERNEL_TILE_ND, grid_1d(total), (BLOCK_1D, 1), &mut params)?;
        Ok(())
    }
}

// ============================================================================
// Non-Windows Stub
// ============================================================================

#[cfg(not(windows))]
pub struct SpatialTensorKernels {
    _private: (),
}

#[cfg(not(windows))]
impl SpatialTensorKernels {
    fn unavailable() -> CudaError {
        CudaError::Unavailable("CUDA driver (non-Windows build)")
    }

    pub fn open() -> Result<Self, CudaError> {
        Err(Self::unavailable())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn maxpool2d_nchw_f32(
        &self,
        _input: u64,
        _output: u64,
        _n: usize,
        _c: usize,
        _h: usize,
        _w: usize,
        _out_h: usize,
        _out_w: usize,
        _kh: usize,
        _kw: usize,
        _sh: usize,
        _sw: usize,
        _pad_t: usize,
        _pad_l: usize,
        _dh: usize,
        _dw: usize,
    ) -> Result<(), CudaError> {
        Err(Self::unavailable())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn avgpool2d_nchw_f32(
        &self,
        _input: u64,
        _output: u64,
        _n: usize,
        _c: usize,
        _h: usize,
        _w: usize,
        _out_h: usize,
        _out_w: usize,
        _kh: usize,
        _kw: usize,
        _sh: usize,
        _sw: usize,
        _pad_t: usize,
        _pad_l: usize,
        _count_include_pad: bool,
    ) -> Result<(), CudaError> {
        Err(Self::unavailable())
    }

    pub fn global_avgpool_nchw_f32(
        &self,
        _input: u64,
        _output: u64,
        _n: usize,
        _c: usize,
        _h: usize,
        _w: usize,
    ) -> Result<(), CudaError> {
        Err(Self::unavailable())
    }

    pub fn reduce_mean_f32(
        &self,
        _input: u64,
        _output: u64,
        _in_shape: &[usize],
        _axes: &[i64],
    ) -> Result<(), CudaError> {
        Err(Self::unavailable())
    }

    pub fn reduce_max_f32(
        &self,
        _input: u64,
        _output: u64,
        _in_shape: &[usize],
        _axes: &[i64],
    ) -> Result<(), CudaError> {
        Err(Self::unavailable())
    }

    pub fn reduce_sum_f32(
        &self,
        _input: u64,
        _output: u64,
        _in_shape: &[usize],
        _axes: &[i64],
    ) -> Result<(), CudaError> {
        Err(Self::unavailable())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn resize_nchw_f32(
        &self,
        _input: u64,
        _output: u64,
        _n: usize,
        _c: usize,
        _in_h: usize,
        _in_w: usize,
        _out_h: usize,
        _out_w: usize,
        _mode: ResizeKernelMode,
    ) -> Result<(), CudaError> {
        Err(Self::unavailable())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pad_constant_nchw_f32(
        &self,
        _input: u64,
        _output: u64,
        _n: usize,
        _c: usize,
        _in_h: usize,
        _in_w: usize,
        _pad_t: usize,
        _pad_b: usize,
        _pad_l: usize,
        _pad_r: usize,
        _const_val: f32,
    ) -> Result<(), CudaError> {
        Err(Self::unavailable())
    }

    pub fn transpose_nd_f32(
        &self,
        _input: u64,
        _output: u64,
        _in_shape: &[usize],
        _perm: &[usize],
    ) -> Result<(), CudaError> {
        Err(Self::unavailable())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn concat_segment_f32(
        &self,
        _src: u64,
        _dst: u64,
        _outer: usize,
        _src_axis_dim: usize,
        _dst_axis_dim: usize,
        _dst_axis_offset: usize,
        _inner: usize,
    ) -> Result<(), CudaError> {
        Err(Self::unavailable())
    }

    pub fn concat_axis_f32(
        &self,
        _inputs: &[(u64, usize)],
        _dst: u64,
        _outer: usize,
        _inner: usize,
    ) -> Result<(), CudaError> {
        Err(Self::unavailable())
    }

    pub fn slice_nd_f32(
        &self,
        _input: u64,
        _output: u64,
        _in_shape: &[usize],
        _out_shape: &[usize],
        _starts: &[i64],
        _steps: &[i64],
    ) -> Result<(), CudaError> {
        Err(Self::unavailable())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gather_axis_f32(
        &self,
        _data: u64,
        _indices_i64: u64,
        _output: u64,
        _outer: usize,
        _axis_dim: usize,
        _num_indices: usize,
        _inner: usize,
    ) -> Result<(), CudaError> {
        Err(Self::unavailable())
    }

    pub fn copy_f32(&self, _src: u64, _dst: u64, _count: usize) -> Result<(), CudaError> {
        Err(Self::unavailable())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn scatter_nd_f32(
        &self,
        _data: u64,
        _indices_i64: u64,
        _updates: u64,
        _output: u64,
        _data_shape: &[usize],
        _num_updates: usize,
        _index_depth_k: usize,
    ) -> Result<(), CudaError> {
        Err(Self::unavailable())
    }

    pub fn expand_nd_f32(
        &self,
        _input: u64,
        _output: u64,
        _in_shape: &[usize],
        _out_shape: &[usize],
    ) -> Result<(), CudaError> {
        Err(Self::unavailable())
    }

    pub fn tile_nd_f32(
        &self,
        _input: u64,
        _output: u64,
        _in_shape: &[usize],
        _repeats: &[usize],
    ) -> Result<(), CudaError> {
        Err(Self::unavailable())
    }
}

// ============================================================================
// Unit Tests: CPU Reference vs Live CUDA Execution (max_abs_diff < 1e-5)
// ============================================================================

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    fn f32_to_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn i64_to_bytes(vals: &[i64]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn make_data(len: usize, seed: f32) -> Vec<f32> {
        (0..len)
            .map(|i| ((i as f32 * 0.37 + seed).sin() * 3.5) - 0.8)
            .collect()
    }

    fn assert_close(got: &[f32], expected: &[f32], tol: f32, tag: &str) {
        assert_eq!(got.len(), expected.len(), "{tag}: length mismatch");
        let mut max_diff = 0.0f32;
        let mut worst_idx = 0usize;
        for (i, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
            let d = (a - b).abs();
            if d > max_diff {
                max_diff = d;
                worst_idx = i;
            }
        }
        assert!(
            max_diff < tol,
            "{tag}: max_abs_diff={max_diff} >= {tol} at idx={worst_idx} (got={}, expected={})",
            got[worst_idx],
            expected[worst_idx]
        );
    }

    fn open_or_skip() -> Option<SpatialTensorKernels> {
        match SpatialTensorKernels::open() {
            Ok(k) => Some(k),
            Err(CudaError::Unavailable(_)) => None,
            Err(e) => panic!("unexpected CUDA error: {e:?}"),
        }
    }

    #[test]
    fn test_maxpool2d_ceil_mode_and_negative_values() {
        let Some(k) = open_or_skip() else { return };
        let (n, c, h, w) = (2, 3, 5, 7);
        let (kh, kw, sh, sw, pad_t, pad_l, pad_b, pad_r) = (2, 2, 2, 2, 0, 0, 0, 0);
        let out_h = pool2d_out_dim(h, kh, sh, pad_t, pad_b, 1, true).unwrap();
        let out_w = pool2d_out_dim(w, kw, sw, pad_l, pad_r, 1, true).unwrap();
        assert_eq!((out_h, out_w), (3, 4)); // ceil_mode=1 on 5x7 with k=2,s=2

        // All negative values to verify padded region is never compared as 0.0.
        let input: Vec<f32> = make_data(n * c * h * w, 1.0)
            .into_iter()
            .map(|v| -v.abs() - 0.5)
            .collect();

        let mut expected = vec![0.0f32; n * c * out_h * out_w];
        for bi in 0..n {
            for ci in 0..c {
                for oh in 0..out_h {
                    for ow in 0..out_w {
                        let mut best = f32::NEG_INFINITY;
                        for r in 0..kh {
                            let ih = (oh * sh + r) as isize - pad_t as isize;
                            if ih < 0 || ih >= h as isize {
                                continue;
                            }
                            for s in 0..kw {
                                let iw = (ow * sw + s) as isize - pad_l as isize;
                                if iw < 0 || iw >= w as isize {
                                    continue;
                                }
                                let v = input[((bi * c + ci) * h + ih as usize) * w + iw as usize];
                                if v > best {
                                    best = v;
                                }
                            }
                        }
                        expected[((bi * c + ci) * out_h + oh) * out_w + ow] = best;
                    }
                }
            }
        }

        let nv = k.nvidia();
        let d_in = nv.alloc_buffer(input.len() * 4).unwrap();
        let d_out = nv.alloc_buffer(expected.len() * 4).unwrap();
        nv.upload_buffer(&d_in, &f32_to_bytes(&input)).unwrap();
        k.maxpool2d_nchw_f32(
            d_in.handle(),
            d_out.handle(),
            n,
            c,
            h,
            w,
            out_h,
            out_w,
            kh,
            kw,
            sh,
            sw,
            pad_t,
            pad_l,
            1,
            1,
        )
        .unwrap();
        let mut raw = vec![0u8; expected.len() * 4];
        nv.download_buffer(&d_out, &mut raw).unwrap();
        assert_close(&bytes_to_f32(&raw), &expected, 1e-5, "maxpool2d_ceil1");
    }

    #[test]
    fn test_avgpool2d_include_and_exclude_pad() {
        let Some(k) = open_or_skip() else { return };
        let (n, c, h, w) = (1, 4, 6, 7);
        let (kh, kw, sh, sw, pad_t, pad_l, pad_b, pad_r) = (3, 3, 2, 2, 1, 1, 1, 1);
        let out_h = pool2d_out_dim(h, kh, sh, pad_t, pad_b, 1, false).unwrap();
        let out_w = pool2d_out_dim(w, kw, sw, pad_l, pad_r, 1, false).unwrap();
        let input = make_data(n * c * h * w, 2.0);

        let nv = k.nvidia();
        let d_in = nv.alloc_buffer(input.len() * 4).unwrap();
        let d_out = nv.alloc_buffer(n * c * out_h * out_w * 4).unwrap();
        nv.upload_buffer(&d_in, &f32_to_bytes(&input)).unwrap();

        for include_pad in [false, true] {
            let mut expected = vec![0.0f32; n * c * out_h * out_w];
            for bi in 0..n {
                for ci in 0..c {
                    for oh in 0..out_h {
                        for ow in 0..out_w {
                            let mut sum = 0.0f32;
                            let mut cnt = 0usize;
                            for r in 0..kh {
                                let ih = (oh * sh + r) as isize - pad_t as isize;
                                if ih < 0 || ih >= h as isize {
                                    continue;
                                }
                                for s in 0..kw {
                                    let iw = (ow * sw + s) as isize - pad_l as isize;
                                    if iw < 0 || iw >= w as isize {
                                        continue;
                                    }
                                    sum += input[((bi * c + ci) * h + ih as usize) * w + iw as usize];
                                    cnt += 1;
                                }
                            }
                            let denom = if include_pad { kh * kw } else { cnt };
                            expected[((bi * c + ci) * out_h + oh) * out_w + ow] = sum / denom as f32;
                        }
                    }
                }
            }

            k.avgpool2d_nchw_f32(
                d_in.handle(),
                d_out.handle(),
                n,
                c,
                h,
                w,
                out_h,
                out_w,
                kh,
                kw,
                sh,
                sw,
                pad_t,
                pad_l,
                include_pad,
            )
            .unwrap();
            let mut raw = vec![0u8; expected.len() * 4];
            nv.download_buffer(&d_out, &mut raw).unwrap();
            assert_close(
                &bytes_to_f32(&raw),
                &expected,
                1e-5,
                if include_pad { "avgpool_inc_pad" } else { "avgpool_exc_pad" },
            );
        }
    }

    #[test]
    fn test_global_avgpool_and_reduce_mean() {
        let Some(k) = open_or_skip() else { return };
        let (n, c, h, w) = (2, 5, 19, 23);
        let input = make_data(n * c * h * w, 3.0);
        let nv = k.nvidia();
        let d_in = nv.alloc_buffer(input.len() * 4).unwrap();
        nv.upload_buffer(&d_in, &f32_to_bytes(&input)).unwrap();

        // 1. GlobalAveragePool
        let mut expected_gap = vec![0.0f32; n * c];
        let spatial = h * w;
        for nc in 0..(n * c) {
            let sum: f64 = input[nc * spatial..(nc + 1) * spatial]
                .iter()
                .map(|&v| v as f64)
                .sum();
            expected_gap[nc] = (sum / spatial as f64) as f32;
        }
        let d_gap = nv.alloc_buffer(expected_gap.len() * 4).unwrap();
        k.global_avgpool_nchw_f32(d_in.handle(), d_gap.handle(), n, c, h, w)
            .unwrap();
        let mut raw_gap = vec![0u8; expected_gap.len() * 4];
        nv.download_buffer(&d_gap, &mut raw_gap).unwrap();
        assert_close(&bytes_to_f32(&raw_gap), &expected_gap, 1e-5, "global_avgpool");

        // 2. ReduceMean over H, W (axes=[2, 3]) -> matches GlobalAveragePool
        let d_rm_hw = nv.alloc_buffer(expected_gap.len() * 4).unwrap();
        k.reduce_mean_f32(d_in.handle(), d_rm_hw.handle(), &[n, c, h, w], &[2, 3])
            .unwrap();
        let mut raw_rm_hw = vec![0u8; expected_gap.len() * 4];
        nv.download_buffer(&d_rm_hw, &mut raw_rm_hw).unwrap();
        assert_close(&bytes_to_f32(&raw_rm_hw), &expected_gap, 1e-5, "reduce_mean_hw");

        // 3. ReduceMean over C (axes=[1])
        let mut expected_c = vec![0.0f32; n * h * w];
        for bi in 0..n {
            for hi in 0..h {
                for wi in 0..w {
                    let mut sum = 0.0f64;
                    for ci in 0..c {
                        sum += input[((bi * c + ci) * h + hi) * w + wi] as f64;
                    }
                    expected_c[(bi * h + hi) * w + wi] = (sum / c as f64) as f32;
                }
            }
        }
        let d_rm_c = nv.alloc_buffer(expected_c.len() * 4).unwrap();
        k.reduce_mean_f32(d_in.handle(), d_rm_c.handle(), &[n, c, h, w], &[1])
            .unwrap();
        let mut raw_rm_c = vec![0u8; expected_c.len() * 4];
        nv.download_buffer(&d_rm_c, &mut raw_rm_c).unwrap();
        assert_close(&bytes_to_f32(&raw_rm_c), &expected_c, 1e-5, "reduce_mean_c");
    }

    #[test]
    fn test_reduce_sum_and_max_edges() {
        let Some(k) = open_or_skip() else { return };
        let nv = k.nvidia();
        let input = [16_777_216.0, 1.0, -16_777_216.0, -3.0, -5.0, -2.0];
        let in_buf = nv.alloc_buffer(input.len() * 4).unwrap();
        let out_buf = nv.alloc_buffer(2 * 4).unwrap();
        let mut raw = [0; 8];
        nv.upload_buffer(&in_buf, &f32_to_bytes(&input)).unwrap();
        k.reduce_sum_f32(in_buf.handle(), out_buf.handle(), &[2, 3], &[-1]).unwrap();
        nv.download_buffer(&out_buf, &mut raw).unwrap();
        assert_eq!(bytes_to_f32(&raw), [1.0, -10.0]);

        let input = [f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, -3.0, f32::NAN, -2.0];
        nv.upload_buffer(&in_buf, &f32_to_bytes(&input)).unwrap();
        k.reduce_max_f32(in_buf.handle(), out_buf.handle(), &[2, 3], &[-1]).unwrap();
        nv.download_buffer(&out_buf, &mut raw).unwrap();
        let max = bytes_to_f32(&raw);
        assert_eq!(max[0], f32::NEG_INFINITY);
        assert!(max[1].is_nan());
    }

    #[test]
    fn test_resize_onnx_modes() {
        let Some(k) = open_or_skip() else { return };
        let (n, c, in_h, in_w) = (1, 3, 5, 6);
        let (out_h, out_w) = (11, 9);
        let input = make_data(n * c * in_h * in_w, 4.0);
        let nv = k.nvidia();
        let d_in = nv.alloc_buffer(input.len() * 4).unwrap();
        let d_out = nv.alloc_buffer(n * c * out_h * out_w * 4).unwrap();
        nv.upload_buffer(&d_in, &f32_to_bytes(&input)).unwrap();

        let scale_h = out_h as f64 / in_h as f64;
        let scale_w = out_w as f64 / in_w as f64;

        for mode in [
            ResizeKernelMode::LinearHalfPixel,
            ResizeKernelMode::LinearAlignCorners,
            ResizeKernelMode::NearestAsymmetricFloor,
            ResizeKernelMode::NearestTfHalfPixelForNnFloor,
        ] {
            let mut expected = vec![0.0f32; n * c * out_h * out_w];
            for nc in 0..(n * c) {
                let plane = &input[nc * in_h * in_w..(nc + 1) * in_h * in_w];
                for oh in 0..out_h {
                    for ow in 0..out_w {
                        let val = match mode {
                            ResizeKernelMode::LinearHalfPixel | ResizeKernelMode::LinearAlignCorners => {
                                let (fy, fx) = if mode == ResizeKernelMode::LinearAlignCorners {
                                    (
                                        oh as f64 / (out_h - 1) as f64 * (in_h - 1) as f64,
                                        ow as f64 / (out_w - 1) as f64 * (in_w - 1) as f64,
                                    )
                                } else {
                                    (
                                        (((oh as f64 + 0.5) / scale_h) - 0.5).clamp(0.0, (in_h - 1) as f64),
                                        (((ow as f64 + 0.5) / scale_w) - 0.5).clamp(0.0, (in_w - 1) as f64),
                                    )
                                };
                                let y0 = fy.floor() as usize;
                                let x0 = fx.floor() as usize;
                                let y1 = (y0 + 1).min(in_h - 1);
                                let x1 = (x0 + 1).min(in_w - 1);
                                let wy = (fy - y0 as f64) as f32;
                                let wx = (fx - x0 as f64) as f32;
                                let v00 = plane[y0 * in_w + x0];
                                let v01 = plane[y0 * in_w + x1];
                                let v10 = plane[y1 * in_w + x0];
                                let v11 = plane[y1 * in_w + x1];
                                let top = v00 + wx * (v01 - v00);
                                let bot = v10 + wx * (v11 - v10);
                                top + wy * (bot - top)
                            }
                            ResizeKernelMode::NearestAsymmetricFloor => {
                                let iy = ((oh as f64 / scale_h).floor() as isize)
                                    .clamp(0, (in_h - 1) as isize) as usize;
                                let ix = ((ow as f64 / scale_w).floor() as isize)
                                    .clamp(0, (in_w - 1) as isize) as usize;
                                plane[iy * in_w + ix]
                            }
                            ResizeKernelMode::NearestTfHalfPixelForNnFloor => {
                                let iy = (((oh as f64 + 0.5) / scale_h).floor() as isize)
                                    .clamp(0, (in_h - 1) as isize) as usize;
                                let ix = (((ow as f64 + 0.5) / scale_w).floor() as isize)
                                    .clamp(0, (in_w - 1) as isize) as usize;
                                plane[iy * in_w + ix]
                            }
                        };
                        expected[(nc * out_h + oh) * out_w + ow] = val;
                    }
                }
            }

            k.resize_nchw_f32(
                d_in.handle(),
                d_out.handle(),
                n,
                c,
                in_h,
                in_w,
                out_h,
                out_w,
                mode,
            )
            .unwrap();
            let mut raw = vec![0u8; expected.len() * 4];
            nv.download_buffer(&d_out, &mut raw).unwrap();
            assert_close(&bytes_to_f32(&raw), &expected, 1e-5, &format!("resize_{mode:?}"));
        }
    }

    #[test]
    fn test_pad_constant_nchw() {
        let Some(k) = open_or_skip() else { return };
        let (n, c, in_h, in_w) = (2, 2, 4, 5);
        let (pt, pb, pl, pr) = (1, 2, 3, 1);
        let const_val = -7.25f32;
        let out_h = in_h + pt + pb;
        let out_w = in_w + pl + pr;
        let input = make_data(n * c * in_h * in_w, 5.0);

        let mut expected = vec![const_val; n * c * out_h * out_w];
        for nc in 0..(n * c) {
            for ih in 0..in_h {
                for iw in 0..in_w {
                    expected[(nc * out_h + (ih + pt)) * out_w + (iw + pl)] =
                        input[(nc * in_h + ih) * in_w + iw];
                }
            }
        }

        let nv = k.nvidia();
        let d_in = nv.alloc_buffer(input.len() * 4).unwrap();
        let d_out = nv.alloc_buffer(expected.len() * 4).unwrap();
        nv.upload_buffer(&d_in, &f32_to_bytes(&input)).unwrap();
        k.pad_constant_nchw_f32(
            d_in.handle(),
            d_out.handle(),
            n,
            c,
            in_h,
            in_w,
            pt,
            pb,
            pl,
            pr,
            const_val,
        )
        .unwrap();
        let mut raw = vec![0u8; expected.len() * 4];
        nv.download_buffer(&d_out, &mut raw).unwrap();
        assert_close(&bytes_to_f32(&raw), &expected, 1e-5, "pad_constant");
    }

    #[test]
    fn test_transpose_5d_and_4d() {
        let Some(k) = open_or_skip() else { return };
        // 5D perm [2, 0, 3, 1, 4] (used 60x in ViT/SAM QKV split)
        let in_shape = [2, 3, 4, 5, 2];
        let perm = [2, 0, 3, 1, 4];
        let total = shape_numel(&in_shape).unwrap();
        let input = make_data(total, 6.0);
        let in_s = contiguous_strides(&in_shape).unwrap();
        let out_shape: Vec<usize> = perm.iter().map(|&p| in_shape[p]).collect();
        let out_s = contiguous_strides(&out_shape).unwrap();

        let mut expected = vec![0.0f32; total];
        for i0 in 0..in_shape[0] {
            for i1 in 0..in_shape[1] {
                for i2 in 0..in_shape[2] {
                    for i3 in 0..in_shape[3] {
                        for i4 in 0..in_shape[4] {
                            let coords = [i0, i1, i2, i3, i4];
                            let src_i = i0 * in_s[0]
                                + i1 * in_s[1]
                                + i2 * in_s[2]
                                + i3 * in_s[3]
                                + i4 * in_s[4];
                            let dst_i = coords[perm[0]] * out_s[0]
                                + coords[perm[1]] * out_s[1]
                                + coords[perm[2]] * out_s[2]
                                + coords[perm[3]] * out_s[3]
                                + coords[perm[4]] * out_s[4];
                            expected[dst_i] = input[src_i];
                        }
                    }
                }
            }
        }

        let nv = k.nvidia();
        let d_in = nv.alloc_buffer(total * 4).unwrap();
        let d_out = nv.alloc_buffer(total * 4).unwrap();
        nv.upload_buffer(&d_in, &f32_to_bytes(&input)).unwrap();
        k.transpose_nd_f32(d_in.handle(), d_out.handle(), &in_shape, &perm)
            .unwrap();
        let mut raw = vec![0u8; total * 4];
        nv.download_buffer(&d_out, &mut raw).unwrap();
        assert_close(&bytes_to_f32(&raw), &expected, 1e-5, "transpose_5d");
    }

    #[test]
    fn test_concat_slice_gather_scatter_expand_tile() {
        let Some(k) = open_or_skip() else { return };
        let nv = k.nvidia();

        // --- 1. Concat along axis=1: [2, 3, 4] + [2, 5, 4] -> [2, 8, 4] ---
        let a = make_data(2 * 3 * 4, 7.0);
        let b = make_data(2 * 5 * 4, 8.0);
        let mut exp_cat = vec![0.0f32; 2 * 8 * 4];
        for o in 0..2 {
            for ax in 0..3 {
                for i in 0..4 {
                    exp_cat[(o * 8 + ax) * 4 + i] = a[(o * 3 + ax) * 4 + i];
                }
            }
            for ax in 0..5 {
                for i in 0..4 {
                    exp_cat[(o * 8 + (3 + ax)) * 4 + i] = b[(o * 5 + ax) * 4 + i];
                }
            }
        }
        let d_a = nv.alloc_buffer(a.len() * 4).unwrap();
        let d_b = nv.alloc_buffer(b.len() * 4).unwrap();
        let d_cat = nv.alloc_buffer(exp_cat.len() * 4).unwrap();
        nv.upload_buffer(&d_a, &f32_to_bytes(&a)).unwrap();
        nv.upload_buffer(&d_b, &f32_to_bytes(&b)).unwrap();
        k.concat_axis_f32(&[(d_a.handle(), 3), (d_b.handle(), 5)], d_cat.handle(), 2, 4)
            .unwrap();
        let mut raw_cat = vec![0u8; exp_cat.len() * 4];
        nv.download_buffer(&d_cat, &mut raw_cat).unwrap();
        assert_close(&bytes_to_f32(&raw_cat), &exp_cat, 1e-5, "concat_axis");

        // --- 2. Slice ND with positive & negative steps: [2, 8, 4] -> [2, 3, 2] ---
        let sl_in_shape = [2, 8, 4];
        let sl_out_shape = [2, 3, 2];
        let starts = [0i64, 6, 1];
        let steps = [1i64, -2, 2];
        let mut exp_sl = vec![0.0f32; 2 * 3 * 2];
        for o0 in 0..2 {
            for o1 in 0..3 {
                for o2 in 0..2 {
                    let i0 = (starts[0] + o0 as i64 * steps[0]) as usize;
                    let i1 = (starts[1] + o1 as i64 * steps[1]) as usize;
                    let i2 = (starts[2] + o2 as i64 * steps[2]) as usize;
                    exp_sl[(o0 * 3 + o1) * 2 + o2] = exp_cat[(i0 * 8 + i1) * 4 + i2];
                }
            }
        }
        let d_sl = nv.alloc_buffer(exp_sl.len() * 4).unwrap();
        k.slice_nd_f32(
            d_cat.handle(),
            d_sl.handle(),
            &sl_in_shape,
            &sl_out_shape,
            &starts,
            &steps,
        )
        .unwrap();
        let mut raw_sl = vec![0u8; exp_sl.len() * 4];
        nv.download_buffer(&d_sl, &mut raw_sl).unwrap();
        assert_close(&bytes_to_f32(&raw_sl), &exp_sl, 1e-5, "slice_nd_neg_step");

        // --- 3. Gather axis=1 with negative indices ---
        let g_indices = vec![0i64, -1, 3, -8];
        let mut exp_g = vec![0.0f32; 2 * 4 * 4];
        for o in 0..2 {
            for (k_i, &raw_idx) in g_indices.iter().enumerate() {
                let norm = (if raw_idx < 0 { raw_idx + 8 } else { raw_idx }) as usize;
                for i in 0..4 {
                    exp_g[(o * 4 + k_i) * 4 + i] = exp_cat[(o * 8 + norm) * 4 + i];
                }
            }
        }
        let d_g_idx = nv.alloc_buffer(g_indices.len() * 8).unwrap();
        let d_g_out = nv.alloc_buffer(exp_g.len() * 4).unwrap();
        nv.upload_buffer(&d_g_idx, &i64_to_bytes(&g_indices)).unwrap();
        k.gather_axis_f32(d_cat.handle(), d_g_idx.handle(), d_g_out.handle(), 2, 8, 4, 4)
            .unwrap();
        let mut raw_g = vec![0u8; exp_g.len() * 4];
        nv.download_buffer(&d_g_out, &mut raw_g).unwrap();
        assert_close(&bytes_to_f32(&raw_g), &exp_g, 1e-5, "gather_axis_neg");

        // --- 4. ScatterND (k=2 on 3D [2, 8, 4], slice_size=4, with negative index) ---
        let sc_indices = vec![0i64, 2, 1, -1, 0, 5]; // 3 updates of depth 2
        let sc_updates = make_data(3 * 4, 9.0);
        let mut exp_sc = exp_cat.clone();
        for u in 0..3 {
            let mut i0 = sc_indices[u * 2];
            let mut i1 = sc_indices[u * 2 + 1];
            if i0 < 0 { i0 += 2; }
            if i1 < 0 { i1 += 8; }
            let base = (i0 as usize * 8 + i1 as usize) * 4;
            for s in 0..4 {
                exp_sc[base + s] = sc_updates[u * 4 + s];
            }
        }
        let d_sc_idx = nv.alloc_buffer(sc_indices.len() * 8).unwrap();
        let d_sc_upd = nv.alloc_buffer(sc_updates.len() * 4).unwrap();
        let d_sc_out = nv.alloc_buffer(exp_sc.len() * 4).unwrap();
        nv.upload_buffer(&d_sc_idx, &i64_to_bytes(&sc_indices)).unwrap();
        nv.upload_buffer(&d_sc_upd, &f32_to_bytes(&sc_updates)).unwrap();
        k.scatter_nd_f32(
            d_cat.handle(),
            d_sc_idx.handle(),
            d_sc_upd.handle(),
            d_sc_out.handle(),
            &[2, 8, 4],
            3,
            2,
        )
        .unwrap();
        let mut raw_sc = vec![0u8; exp_sc.len() * 4];
        nv.download_buffer(&d_sc_out, &mut raw_sc).unwrap();
        assert_close(&bytes_to_f32(&raw_sc), &exp_sc, 1e-5, "scatter_nd");

        // --- 5. Expand ND: [1, 3, 1] -> [2, 3, 4] ---
        let ex_in = vec![1.5f32, -2.5, 4.25];
        let mut exp_ex = vec![0.0f32; 2 * 3 * 4];
        for o0 in 0..2 {
            for o1 in 0..3 {
                for o2 in 0..4 {
                    exp_ex[(o0 * 3 + o1) * 4 + o2] = ex_in[o1];
                }
            }
        }
        let d_ex_in = nv.alloc_buffer(ex_in.len() * 4).unwrap();
        let d_ex_out = nv.alloc_buffer(exp_ex.len() * 4).unwrap();
        nv.upload_buffer(&d_ex_in, &f32_to_bytes(&ex_in)).unwrap();
        k.expand_nd_f32(d_ex_in.handle(), d_ex_out.handle(), &[1, 3, 1], &[2, 3, 4])
            .unwrap();
        let mut raw_ex = vec![0u8; exp_ex.len() * 4];
        nv.download_buffer(&d_ex_out, &mut raw_ex).unwrap();
        assert_close(&bytes_to_f32(&raw_ex), &exp_ex, 1e-5, "expand_nd");

        // --- 6. Tile ND: [2, 3] with repeats [2, 3] -> [4, 9] ---
        let tl_in = make_data(6, 10.0);
        let mut exp_tl = vec![0.0f32; 4 * 9];
        for r in 0..4 {
            for c in 0..9 {
                exp_tl[r * 9 + c] = tl_in[(r % 2) * 3 + (c % 3)];
            }
        }
        let d_tl_in = nv.alloc_buffer(tl_in.len() * 4).unwrap();
        let d_tl_out = nv.alloc_buffer(exp_tl.len() * 4).unwrap();
        nv.upload_buffer(&d_tl_in, &f32_to_bytes(&tl_in)).unwrap();
        k.tile_nd_f32(d_tl_in.handle(), d_tl_out.handle(), &[2, 3], &[2, 3])
            .unwrap();
        let mut raw_tl = vec![0u8; exp_tl.len() * 4];
        nv.download_buffer(&d_tl_out, &mut raw_tl).unwrap();
        assert_close(&bytes_to_f32(&raw_tl), &exp_tl, 1e-5, "tile_nd");
    }
}

// ============================================================================
// Portable CPU reference tests (no CUDA device required, run on every host)
// ============================================================================

#[cfg(test)]
mod cpu_reference_tests {
    use super::*;

    fn ramp(len: usize, offset: f32) -> Vec<f32> {
        (0..len).map(|i| i as f32 + offset).collect()
    }

    fn assert_close(got: &[f32], want: &[f32], tol: f32, tag: &str) {
        assert_eq!(got.len(), want.len(), "{tag}: length");
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() < tol,
                "{tag}: idx {i} got {g} want {w} (diff {})",
                (g - w).abs()
            );
        }
    }

    /// Independent source-coordinate oracle (does not call the private helper).
    fn coord_indep(coord: CoordTransformMode, i: usize, out_dim: usize, in_dim: usize) -> f64 {
        let scale = out_dim as f64 / in_dim as f64;
        let x = i as f64;
        match coord {
            CoordTransformMode::HalfPixel => (x + 0.5) / scale - 0.5,
            CoordTransformMode::PytorchHalfPixel => {
                if out_dim > 1 {
                    (x + 0.5) / scale - 0.5
                } else {
                    0.0
                }
            }
            CoordTransformMode::AlignCorners => {
                if out_dim > 1 {
                    x * (in_dim - 1) as f64 / (out_dim - 1) as f64
                } else {
                    0.0
                }
            }
            CoordTransformMode::Asymmetric => x / scale,
            CoordTransformMode::TfHalfPixelForNn => (x + 0.5) / scale,
        }
    }

    fn ref_linear(
        input: &[f32],
        n: usize,
        c: usize,
        ih: usize,
        iw: usize,
        oh: usize,
        ow: usize,
        coord: CoordTransformMode,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; n * c * oh * ow];
        for nc in 0..n * c {
            let p = &input[nc * ih * iw..(nc + 1) * ih * iw];
            for y in 0..oh {
                for x in 0..ow {
                    let fy = coord_indep(coord, y, oh, ih).clamp(0.0, (ih - 1) as f64);
                    let fx = coord_indep(coord, x, ow, iw).clamp(0.0, (iw - 1) as f64);
                    let y0 = fy.floor() as usize;
                    let x0 = fx.floor() as usize;
                    let y1 = (y0 + 1).min(ih - 1);
                    let x1 = (x0 + 1).min(iw - 1);
                    let wy = fy - y0 as f64;
                    let wx = fx - x0 as f64;
                    let top = p[y0 * iw + x0] as f64 * (1.0 - wx) + p[y0 * iw + x1] as f64 * wx;
                    let bot = p[y1 * iw + x0] as f64 * (1.0 - wx) + p[y1 * iw + x1] as f64 * wx;
                    out[(nc * oh + y) * ow + x] = (top * (1.0 - wy) + bot * wy) as f32;
                }
            }
        }
        out
    }

    #[test]
    fn resize_out_dim_floors_and_rejects_bad_scales() {
        assert_eq!(resize_out_dim(3, 2.0).unwrap(), 6);
        assert_eq!(resize_out_dim(3, 1.5).unwrap(), 4);
        assert_eq!(resize_out_dim(5, 0.5).unwrap(), 2);
        assert!(resize_out_dim(2, 0.0).is_err());
        assert!(resize_out_dim(2, -1.0).is_err());
        assert!(resize_out_dim(2, f64::NAN).is_err());
        // floor(1 * 0.5) == 0 → refused.
        assert!(resize_out_dim(1, 0.5).is_err());
        assert_eq!(resize_out_dims(4, 5, 2.0, 2.0).unwrap(), (8, 10));
    }

    #[test]
    fn resize_identity_when_extent_is_unchanged() {
        // 1 x 2 planes of 3 x 5 (odd height, odd width).
        let (n, c, h, w) = (1, 2, 3, 5);
        let input = ramp(n * c * h * w, -3.0);
        for mode in [ResizeMode::Linear, ResizeMode::Cubic, ResizeMode::Nearest] {
            for coord in [
                CoordTransformMode::HalfPixel,
                CoordTransformMode::AlignCorners,
                CoordTransformMode::Asymmetric,
            ] {
                let got = resize_nchw_cpu(
                    &input, n, c, h, w, h, w, mode, coord, NearestMode::Floor, -0.75,
                )
                .unwrap();
                assert_close(&got, &input, 1e-5, &format!("identity {mode:?}/{coord:?}"));
            }
        }
    }

    #[test]
    fn resize_linear_matches_independent_oracle_odd_even() {
        // Source 3x4 → 5x7 is odd on both output axes; 4x6 → 7x3 is mixed.
        for (ih, iw, oh, ow) in [(3, 4, 5, 7), (4, 6, 7, 3), (2, 2, 3, 3)] {
            let input = ramp(ih * iw, 0.25);
            for coord in [
                CoordTransformMode::HalfPixel,
                CoordTransformMode::AlignCorners,
                CoordTransformMode::Asymmetric,
                CoordTransformMode::TfHalfPixelForNn,
                CoordTransformMode::PytorchHalfPixel,
            ] {
                let got = resize_nchw_cpu(
                    &input, 1, 1, ih, iw, oh, ow, ResizeMode::Linear, coord, NearestMode::Floor,
                    0.0,
                )
                .unwrap();
                let want = ref_linear(&input, 1, 1, ih, iw, oh, ow, coord);
                // The reference accumulates in f64; f32 weights differ by a few ULP.
                assert_close(&got, &want, 1e-4, &format!("linear {ih}x{iw}->{oh}x{ow} {coord:?}"));
            }
        }
    }

    #[test]
    fn resize_nearest_rounding_modes_are_distinct() {
        // asymmetric scale 6/4 = 1.5: output coords 0, 1.5, 3, 4.5.
        let input = vec![0.0, 10.0, 20.0, 30.0, 40.0, 50.0];
        let run = |mode| {
            resize_nchw_cpu(
                &input, 1, 1, 1, 6, 1, 4, ResizeMode::Nearest, CoordTransformMode::Asymmetric,
                mode, 0.0,
            )
            .unwrap()
        };
        assert_eq!(run(NearestMode::Floor), vec![0.0, 10.0, 30.0, 40.0]);
        assert_eq!(run(NearestMode::Ceil), vec![0.0, 20.0, 30.0, 50.0]);
        assert_eq!(run(NearestMode::RoundPreferFloor), vec![0.0, 10.0, 30.0, 40.0]);
        assert_eq!(run(NearestMode::RoundPreferCeil), vec![0.0, 20.0, 30.0, 50.0]);
    }

    #[test]
    fn resize_tf_half_pixel_nearest_matches_formula() {
        // (x + 0.5) * in/out, floored, clamped.
        let input = ramp(1 * 1 * 2 * 3, 0.0);
        let got = resize_nchw_cpu(
            &input, 1, 1, 2, 3, 4, 5, ResizeMode::Nearest,
            CoordTransformMode::TfHalfPixelForNn, NearestMode::Floor, -0.75,
        )
        .unwrap();
        let mut want = vec![0.0f32; 4 * 5];
        for y in 0..4 {
            for x in 0..5 {
                let iy = (((y as f64 + 0.5) * 2.0 / 4.0).floor() as isize).clamp(0, 1) as usize;
                let ix = (((x as f64 + 0.5) * 3.0 / 5.0).floor() as isize).clamp(0, 2) as usize;
                want[y * 5 + x] = input[iy * 3 + ix];
            }
        }
        assert_close(&got, &want, 1e-6, "tf_half_pixel_nearest");
    }

    #[test]
    fn resize_cubic_preserves_constant_field_and_identity() {
        let input = vec![2.5f32; 3 * 4];
        let got = resize_nchw_cpu(
            &input, 1, 1, 3, 4, 7, 9, ResizeMode::Cubic, CoordTransformMode::HalfPixel,
            NearestMode::Floor, -0.75,
        )
        .unwrap();
        assert!(got.iter().all(|&v| (v - 2.5).abs() < 1e-4), "cubic constant field");
        // Odd/even identity is exact because every integer tap carries zero weight.
        let ramp_in = ramp(5 * 4, -1.0);
        let id = resize_nchw_cpu(
            &ramp_in, 1, 1, 5, 4, 5, 4, ResizeMode::Cubic, CoordTransformMode::HalfPixel,
            NearestMode::Floor, -0.75,
        )
        .unwrap();
        assert_close(&id, &ramp_in, 1e-5, "cubic identity");
    }

    #[test]
    fn resize_refuses_illegal_attributes() {
        let input = vec![1.0f32; 4];
        assert!(resize_nchw_cpu(
            &input, 1, 1, 0, 2, 2, 2, ResizeMode::Linear, CoordTransformMode::HalfPixel,
            NearestMode::Floor, 0.0,
        )
        .is_err());
        assert!(resize_nchw_cpu(
            &input, 1, 1, 2, 2, 0, 2, ResizeMode::Linear, CoordTransformMode::HalfPixel,
            NearestMode::Floor, 0.0,
        )
        .is_err());
        assert!(resize_nchw_cpu(
            &input, 1, 1, 2, 2, 4, 4, ResizeMode::Cubic, CoordTransformMode::HalfPixel,
            NearestMode::Floor, f32::NAN,
        )
        .is_err());
        // Wrong input length is a shape error, not a silent truncation.
        assert!(resize_nchw_cpu(
            &input, 1, 1, 3, 2, 6, 4, ResizeMode::Nearest, CoordTransformMode::Asymmetric,
            NearestMode::Floor, 0.0,
        )
        .is_err());
        let attrs = ResizeAttrs {
            mode: ResizeMode::Cubic,
            coord_mode: CoordTransformMode::HalfPixel,
            nearest_mode: NearestMode::Floor,
            cubic_coeff_a: -0.75,
        };
        assert!(validate_resize_attrs(&attrs).is_ok());
        assert!(!resize_gpu_supported(
            ResizeMode::Cubic,
            CoordTransformMode::HalfPixel,
            NearestMode::Floor
        ));
        assert!(resize_gpu_supported(
            ResizeMode::Linear,
            CoordTransformMode::HalfPixel,
            NearestMode::Floor
        ));
    }

    fn attrs(
        strides: &[usize],
        pads: &[usize],
        dilations: &[usize],
        group: usize,
        output_padding: &[usize],
        kernel: Option<&[usize]>,
    ) -> ConvTransposeAttrs {
        ConvTransposeAttrs {
            kernel_shape: kernel.map(|k| k.to_vec()),
            strides: strides.to_vec(),
            pads: pads.to_vec(),
            dilations: dilations.to_vec(),
            group,
            output_padding: output_padding.to_vec(),
        }
    }

    #[test]
    fn conv_transpose_out_dim_formula_and_bounds() {
        // k=2 s=2 p=0 on 2x2 → 4x4.
        assert_eq!(ConvTransposeGeom::out_dim(2, 2, 2, 0, 0, 1, 0).unwrap(), 4);
        // Odd input/size: k=3 s=2 d=1 on 3 → (3-1)*2 + 2 + 1 = 7.
        assert_eq!(ConvTransposeGeom::out_dim(3, 3, 2, 0, 0, 1, 0).unwrap(), 7);
        // Dilation counts: k=2 d=3 on 2 → 1*1 + 0 + 3 + 1 = 5.
        assert_eq!(ConvTransposeGeom::out_dim(2, 2, 1, 0, 0, 3, 0).unwrap(), 5);
        // Pads subtract, output_padding adds: (3-1)*2 + 1 + (3-1) + 1 - 2 = 6.
        assert_eq!(ConvTransposeGeom::out_dim(3, 3, 2, 1, 1, 1, 1).unwrap(), 6);
        // output_padding must be < max(stride, dilation).
        assert!(ConvTransposeGeom::out_dim(2, 2, 2, 0, 0, 1, 2).is_err());
        assert!(ConvTransposeGeom::out_dim(2, 2, 1, 0, 0, 3, 3).is_err());
        assert!(ConvTransposeGeom::out_dim(2, 2, 1, 5, 5, 1, 0).is_err());
        assert!(ConvTransposeGeom::out_dim(0, 2, 1, 0, 0, 1, 0).is_err());
    }

    #[test]
    fn conv_transpose_geometry_rejects_illegal_attributes() {
        let x = [1usize, 2, 4, 4];
        let w = [2usize, 1, 3, 3];
        assert!(ConvTransposeGeom::from_shapes(&x, &w, &attrs(&[2, 2], &[0; 4], &[1, 1], 1, &[0, 0], None)).is_ok());
        // group must divide Cin.
        assert!(ConvTransposeGeom::from_shapes(&x, &w, &attrs(&[1, 1], &[0; 4], &[1, 1], 3, &[0, 0], None)).is_err());
        // weight[0] must equal Cin.
        let bad_w = [3usize, 1, 3, 3];
        assert!(ConvTransposeGeom::from_shapes(&x, &bad_w, &attrs(&[1, 1], &[0; 4], &[1, 1], 1, &[0, 0], None)).is_err());
        // kernel_shape must agree with the weight tensor.
        assert!(ConvTransposeGeom::from_shapes(&x, &w, &attrs(&[1, 1], &[0; 4], &[1, 1], 1, &[0, 0], Some(&[2, 2]))).is_err());
        // output_padding out of range.
        assert!(ConvTransposeGeom::from_shapes(&x, &w, &attrs(&[2, 2], &[0; 4], &[1, 1], 1, &[2, 0], None)).is_err());
        // pads consume the whole output.
        assert!(ConvTransposeGeom::from_shapes(&x, &w, &attrs(&[1, 1], &[8, 8, 8, 8], &[1, 1], 1, &[0, 0], None)).is_err());
        // rank must be 4.
        assert!(ConvTransposeGeom::from_shapes(&[2usize, 4], &w, &attrs(&[1, 1], &[0; 4], &[1, 1], 1, &[0, 0], None)).is_err());
    }

    #[test]
    fn conv_transpose_1x1_matches_channel_mix() {
        let g = ConvTransposeGeom::from_shapes(
            &[1, 2, 2, 2],
            &[2, 1, 1, 1],
            &attrs(&[1, 1], &[0; 4], &[1, 1], 1, &[0, 0], None),
        )
        .unwrap();
        let x = [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
        let w = [2.0, 0.5]; // [Cin=2, Cout/group=1, 1, 1]
        let got = conv_transpose2d_nchw_cpu(&x, &w, Some(&[0.25]), &g).unwrap();
        let mut want = vec![0.0f32; 4];
        for i in 0..4 {
            want[i] = x[i] * 2.0 + x[4 + i] * 0.5 + 0.25;
        }
        assert_close(&got, &want, 1e-6, "convt 1x1");
    }

    #[test]
    fn conv_transpose_stride_two_doubles_spatial() {
        // k=2 s=2 p=0, weight all ones → exact 2x nearest upsample of each plane.
        let g = ConvTransposeGeom::from_shapes(
            &[1, 1, 2, 3],
            &[1, 1, 2, 2],
            &attrs(&[2, 2], &[0; 4], &[1, 1], 1, &[0, 0], None),
        )
        .unwrap();
        assert_eq!((g.out_h, g.out_w), (4, 6));
        let x = ramp(6, 0.0);
        let got = conv_transpose2d_nchw_cpu(&x, &[1.0; 4], None, &g).unwrap();
        let mut want = vec![0.0f32; 4 * 6];
        for y in 0..4 {
            for xx in 0..6 {
                want[y * 6 + xx] = x[(y / 2) * 3 + xx / 2];
            }
        }
        assert_close(&got, &want, 1e-6, "convt stride2");
    }

    #[test]
    fn conv_transpose_grouped_channels_do_not_mix() {
        // group=2 with Cin=Cout=2, one weight per channel.
        let g = ConvTransposeGeom::from_shapes(
            &[1, 2, 1, 1],
            &[2, 1, 1, 1],
            &attrs(&[1, 1], &[0; 4], &[1, 1], 2, &[0, 0], None),
        )
        .unwrap();
        let x = [3.0, 7.0];
        let w = [2.0, 5.0];
        let got = conv_transpose2d_nchw_cpu(&x, &w, None, &g).unwrap();
        assert_eq!(got, vec![6.0, 35.0]);
    }

    #[test]
    fn conv_transpose_output_padding_only_extends_with_zeros() {
        let g = ConvTransposeGeom::from_shapes(
            &[1, 1, 2, 2],
            &[1, 1, 2, 2],
            &attrs(&[2, 2], &[0; 4], &[1, 1], 1, &[1, 1], None),
        )
        .unwrap();
        assert_eq!((g.out_h, g.out_w), (5, 5));
        let x = ramp(4, 0.0);
        let got = conv_transpose2d_nchw_cpu(&x, &[1.0; 4], None, &g).unwrap();
        // The appended last row/column never receives a tap.
        for ow in 0..5 {
            assert_eq!(got[4 * 5 + ow], 0.0, "bottom padding row");
        }
        for oh in 0..5 {
            assert_eq!(got[oh * 5 + 4], 0.0, "right padding column");
        }
    }

    #[test]
    fn conv_transpose_matches_independent_gather_reference() {
        // Groups + dilation + asymmetric padding + output_padding, odd sizes.
        let x_shape = [2usize, 4, 3, 5];
        let w_shape = [4usize, 2, 2, 3]; // Cin=4, Cout=8, group=2
        let a = attrs(&[2, 3], &[1, 2, 1, 1], &[2, 1], 2, &[1, 0], None);
        let g = ConvTransposeGeom::from_shapes(&x_shape, &w_shape, &a).unwrap();
        let x = ramp(x_shape.iter().product(), -1.5);
        let w: Vec<f32> = (0..w_shape.iter().product())
            .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
            .collect();
        let got = conv_transpose2d_nchw_cpu(&x, &w, None, &g).unwrap();
        let want = ref_conv_transpose_gather(&x, &w, &g);
        // Scatter and gather accumulate in different orders; compare at f32 ULP scale.
        assert_close(&got, &want, 1e-3, "convt gather cross-check");
    }

    /// Gather-side ConvTranspose definition, independent of the scatter kernel.
    fn ref_conv_transpose_gather(x: &[f32], w: &[f32], g: &ConvTransposeGeom) -> Vec<f32> {
        let cpg = g.c_out / g.group;
        let cinpg = g.c_in / g.group;
        let mut out = vec![0.0f32; g.n * g.c_out * g.out_h * g.out_w];
        for n in 0..g.n {
            for co in 0..g.c_out {
                let grp = co / cpg;
                for oh in 0..g.out_h {
                    for ow in 0..g.out_w {
                        let mut acc = 0.0f64;
                        for ci in grp * cinpg..(grp + 1) * cinpg {
                            for ki in 0..g.kh {
                                let ih_num =
                                    oh as isize + g.pad_t as isize - ki as isize * g.dh as isize;
                                if ih_num < 0 || (ih_num as usize) % g.sh != 0 {
                                    continue;
                                }
                                let ih = ih_num as usize / g.sh;
                                if ih >= g.h_in {
                                    continue;
                                }
                                for kj in 0..g.kw {
                                    let iw_num =
                                        ow as isize + g.pad_l as isize - kj as isize * g.dw as isize;
                                    if iw_num < 0 || (iw_num as usize) % g.sw != 0 {
                                        continue;
                                    }
                                    let iw = iw_num as usize / g.sw;
                                    if iw >= g.w_in {
                                        continue;
                                    }
                                    let xv = x[((n * g.c_in + ci) * g.h_in + ih) * g.w_in + iw];
                                    let wv =
                                        w[((ci * cpg + (co - grp * cpg)) * g.kh + ki) * g.kw + kj];
                                    acc += xv as f64 * wv as f64;
                                }
                            }
                        }
                        out[((n * g.c_out + co) * g.out_h + oh) * g.out_w + ow] = acc as f32;
                    }
                }
            }
        }
        out
    }
}
