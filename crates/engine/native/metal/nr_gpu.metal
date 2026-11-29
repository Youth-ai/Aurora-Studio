//
//  nr_gpu.metal
//  Aurora Studio — display-sRGB f32 noise reduction (Apple Metal MSL).
//
//  Status: IMPLEMENTED (uncompiled without macOS Metal toolchain).
//  Nothing on Windows or Linux builds or runs this file; it ships as source for
//  the Metal lane and stays IMPLEMENTED, not COMPILED, until a macOS device test
//  has run.
//
//  Twin of `crates/engine/native/cuda/nr_gpu.cu`, of `stage_luminance_nr_f32`
//  (C1 LumaNoise2018) and `stage_color_nr_f32` (C1 ColorNoise2012 /
//  LABRangeFilter2012) in `crates/engine/src/mock/detail.rs`, and of the host
//  pipeline in `crates/engine/src/mock/nr_gpu.rs`. Five kernels, same order as
//  the CUDA launches:
//
//    nr_luma_pad      RGB f32 -> replicated-border luma plane (w+2) x (h+2)
//    nr_luma_apply    radius-1 8-neighbour bilateral luma NR, LUT range weights
//    nr_color_encode  sRGB -> (L, U, V) planes for the chroma range filter
//    nr_color_h       horizontal range-filter pass on U/V
//    nr_color_v       vertical range-filter pass, then linear-RGB reconstruction
//
//  Buffer bindings (CUDA argument order, renumbered for Metal):
//    nr_luma_pad     [[0]] rgb const, [[1]] pad, [[2]] NrSizeParams
//    nr_luma_apply   [[0]] rgb, [[1]] pad const, [[2]] lut const,
//                    [[3]] NrLumaApplyParams
//    nr_color_encode [[0]] rgb const, [[1]] L, [[2]] U, [[3]] V,
//                    [[4]] NrIndexParams
//    nr_color_h      [[0]] L const, [[1]] U const, [[2]] V const,
//                    [[3]] hU, [[4]] hV, [[5]] NrColorParams
//    nr_color_v      [[0]] L const, [[1]] hU const, [[2]] hV const,
//                    [[3]] rgb, [[4]] NrColorParams
//  2-D kernels take [[thread_position_in_grid]] as uint2; nr_color_encode is 1-D
//  and guards on `count`.
//
//  Scale / bilateral note. The CUDA reference is not an image pyramid: the luma
//  stage is a single radius-1 bilateral filter (`pad` built once, 8 neighbours,
//  gaussian range weights from a 1025-entry LUT), and the chroma stage is a
//  separable horizontal/vertical range filter whose *support* is scale-adaptive.
//  The host derives, from the slider and the preview scale,
//      scale_p  = 0.35 + 1.3 * strength
//      pz       = 0.40183258 * scale_p,  pw = 2.9687004 * scale_p
//      pz_chroma= 2400 + 18000 * strength^2, pw_chroma = 12 + 36 * strength
//      step     = clamp(round(4 * scale), 1, 8)
//      half_taps= clamp(round(7 * (0.4 + 1.2 * strength)), 2, 11)
//      radius   = half_taps * step
//  and this file consumes those values verbatim. It deliberately does not
//  invent extra pyramid levels: `nr_gpu_matches_the_cpu_stages` is a
//  byte-parity contract, and a multiscale variant would break it. "Multi-scale"
//  here means the adaptive radius/step above plus the two separable passes,
//  exactly as in the CUDA twin.
//
//  Frame layout hazard, pinned below: CUDA's `float3` is 12 tightly packed
//  bytes, while MSL's `float3` is 16 bytes with 16-byte alignment. The host
//  frame in `nr_gpu.rs` is `n * 12` bytes, so these kernels use the explicit
//  12-byte `RgbF32` struct (alignment 4), never `device float3 *`. Reading a
//  `float3 *` here would stride 16 and corrupt every pixel after the first.
//
//  LUT contract: 1025 floats, `exp(-d^2 / (2 * sigma^2))` sampled at
//  `d = 0.25 * i`, uploaded once per sigma change. `i0 = min(int(ad), 1023)`
//  and the linear blend to `lut[i0 + 1]` reproduce the CPU interpolation; the
//  1025th entry only exists so the blend never reads past the table.
//
//  Precision contract: all samples, weights and reconstructions are binary32
//  `float`; no `half` anywhere. FP16 cannot hold the 65535-scaled linear luma
//  (`L = ... + 35.759254`) or reproduce the 1e-3 / 1e-6 thresholds, and would
//  break parity with the CPU and CUDA stages. `#pragma clang fp contract(off)`
//  prevents FMA contraction of the range-filter chain, matching `-fmad=false`
//  on the CUDA build; the Rust host disables fastMathEnabled independently.
//
//  MSL language conformance: MSL 2.4-compatible subset, also valid under MSL
//  3.0; no MSL 3.0-only builtins, no SIMD-group or ray-tracing calls, no
//  atomics and no threadgroup memory, so there is no workgroup barrier to
//  balance. `device` holds the image planes; the small parameter blocks are
//  `constant`. Every 2-D kernel returns before any load/store when its thread
//  is outside the frame, covering the last partial tile; nr_color_encode does
//  the same against `count`.
//

#include <metal_stdlib>
using namespace metal;

// Keep binary32 multiply-then-add order; fastMathEnabled=NO alone does not
// forbid FMA contraction.
#pragma clang fp contract(off)

// Tightly packed RGB f32, byte-identical to CUDA `float3` (12 B) / the host's
// `n * 12` frame. MSL `float3` must not be used for these buffers.
struct RgbF32 {
    float r;
    float g;
    float b;
};
static_assert(sizeof(RgbF32) == 12, "rgb frame ABI must stay 12 bytes per pixel");
static_assert(alignof(RgbF32) == 4, "rgb frame ABI must stay 4-byte aligned");

// ABI: uint2 size, 8 bytes, 8-byte aligned.
struct NrSizeParams {
    uint2 size;
};
static_assert(sizeof(NrSizeParams) == 8, "nr size params ABI must stay 8 bytes");
static_assert(alignof(NrSizeParams) == 8, "nr size params ABI must stay uint2-aligned");

// ABI: uint2 size at 0..7, float strength at 8..11, one reserved float.
struct NrLumaApplyParams {
    uint2 size;
    float strength;   // 0..1, already divided by 100 on the host
    float pad0;       // reserved, never read
};
static_assert(sizeof(NrLumaApplyParams) == 16, "nr luma params ABI must stay 16 bytes");
static_assert(alignof(NrLumaApplyParams) == 8, "nr luma params ABI must stay uint2-aligned");

// ABI: one uint count padded to 16 bytes for uniform-aligned loads.
struct NrIndexParams {
    uint count;
    uint pad0;
    uint pad1;
    uint pad2;
};
static_assert(sizeof(NrIndexParams) == 16, "nr index params ABI must stay 16 bytes");
static_assert(alignof(NrIndexParams) == 4, "nr index params ABI must stay 4-byte aligned");

// ABI: uint2 size, int radius, int step, then the four range-filter widths.
struct NrColorParams {
    uint2 size;
    int radius;        // half_taps * step, from the host
    int step;          // 1..8, from the preview scale
    float pz;
    float pw;
    float pz_chroma;
    float pw_chroma;
};
static_assert(sizeof(NrColorParams) == 32, "nr color params ABI must stay 32 bytes");
static_assert(alignof(NrColorParams) == 8, "nr color params ABI must stay uint2-aligned");

// 8-neighbour stencil, same order and spatial weights as nr_gpu.cu.
constant int2 NR_OFFSETS[8] = {
    int2(-1, -1), int2(0, -1), int2(1, -1), int2(-1, 0),
    int2(1, 0), int2(-1, 1), int2(0, 1), int2(1, 1)
};
constant float NR_SPATIAL[8] = {
    1.0f / 3.0f, 0.5f, 1.0f / 3.0f, 0.5f,
    0.5f, 1.0f / 3.0f, 0.5f, 1.0f / 3.0f
};

static inline float nr_luma255(float3 p) {
    return (0.2126f * p.x + 0.7152f * p.y + 0.0722f * p.z) * 255.0f;
}

static inline float nr_clamp01(float v) {
    return fmin(fmax(v, 0.0f), 1.0f);
}

static inline float nr_srgb_to_linear(float v) {
    v = nr_clamp01(v);
    if (v <= 0.04045f) {
        return v / 12.92f;
    }
    return pow((v + 0.055f) / 1.055f, 2.4f);
}

static inline float nr_linear_to_srgb(float v) {
    if (v <= 0.0031308f) {
        return v * 12.92f;
    }
    return 1.055f * pow(v, 1.0f / 2.4f) - 0.055f;
}

// Replicated-border luminance plane, identical to `padded_luma_f32`.
kernel void nr_luma_pad(device const RgbF32 *rgb [[buffer(0)]],
                        device float *pad [[buffer(1)]],
                        constant NrSizeParams &params [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
    int w = int(params.size.x);
    int h = int(params.size.y);
    if (w <= 0 || h <= 0) {
        return;
    }
    int pw = w + 2;
    int x = int(gid.x);
    int y = int(gid.y);
    // Guard covers the (w+2) x (h+2) padded grid, not the frame grid.
    if (x >= pw || y >= h + 2) {
        return;
    }
    int sx = clamp(x - 1, 0, w - 1);
    int sy = clamp(y - 1, 0, h - 1);
    RgbF32 p = rgb[uint(sy) * uint(w) + uint(sx)];
    pad[uint(y) * uint(pw) + uint(x)] = nr_luma255(float3(p.r, p.g, p.b));
}

// Radius-1 bilateral luma NR, identical to `stage_luminance_nr_f32`.
kernel void nr_luma_apply(device RgbF32 *rgb [[buffer(0)]],
                          device const float *pad [[buffer(1)]],
                          device const float *lut [[buffer(2)]],
                          constant NrLumaApplyParams &params [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
    int w = int(params.size.x);
    int h = int(params.size.y);
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= w || y >= h) {
        return;
    }
    int pw = w + 2;
    float c = pad[(y + 1) * pw + (x + 1)];
    float num = c;
    float den = 1.0f;
    for (int k = 0; k < 8; ++k) {
        int2 o = NR_OFFSETS[k];
        float l = pad[(y + 1 + o.y) * pw + (x + 1 + o.x)];
        float ad = fabs(l - c) * 4.0f;
        int i0 = min(int(ad), 1023);
        float t = ad - float(i0);
        float range = lut[i0] + (lut[i0 + 1] - lut[i0]) * t;
        float wt = range * NR_SPATIAL[k];
        num = num + wt * l;
        den = den + wt;
    }
    float target = den > 1e-6f ? num / den : c;
    target = c + (target - c) * params.strength;
    float new_l = clamp(target, 0.0f, 255.0f);
    // Same dead band as the CPU/CUDA twins: below 1e-3 the pixel is untouched.
    if (fabs(new_l - c) >= 1e-3f) {
        float f = c > 1.0f ? new_l / c : 1.0f;
        uint i = uint(y) * uint(w) + uint(x);
        RgbF32 p = rgb[i];
        p.r = nr_clamp01(p.r * f);
        p.g = nr_clamp01(p.g * f);
        p.b = nr_clamp01(p.b * f);
        rgb[i] = p;
    }
}

// sRGB -> (L, U, V) for the chroma range filter, identical to
// `nr_color_encode_kernel`.
kernel void nr_color_encode(device const RgbF32 *rgb [[buffer(0)]],
                            device float *pl [[buffer(1)]],
                            device float *pu [[buffer(2)]],
                            device float *pv [[buffer(3)]],
                            constant NrIndexParams &params [[buffer(4)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= params.count) {
        return;
    }
    RgbF32 p = rgb[gid];
    float r = nr_srgb_to_linear(p.r) * 65535.0f;
    float g = nr_srgb_to_linear(p.g) * 65535.0f;
    float b = nr_srgb_to_linear(p.b) * 65535.0f;
    float l = fmax(0.299f * r + 0.587f * g + 0.114f * b, 0.0f) + 35.759254f;
    float inv_l = 1.0f / l;
    pl[gid] = l;
    pu[gid] = (r - g) * inv_l;
    pv[gid] = (b - g) * inv_l;
}

// Horizontal range-filter pass; L is unchanged, so only U/V are rewritten.
kernel void nr_color_h(device const float *pl [[buffer(0)]],
                       device const float *pu [[buffer(1)]],
                       device const float *pv [[buffer(2)]],
                       device float *hpu [[buffer(3)]],
                       device float *hpv [[buffer(4)]],
                       constant NrColorParams &params [[buffer(5)]],
                       uint2 gid [[thread_position_in_grid]]) {
    int w = int(params.size.x);
    int h = int(params.size.y);
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= w || y >= h) {
        return;
    }
    int row = y * w;
    int i = row + x;
    float lc = pl[i];
    float uc = pu[i];
    float vc = pv[i];
    float t_root = fmax(params.pz + params.pw * lc, 1.0f);
    float t_l2 = t_root * t_root;
    float t_c = fmax(params.pz_chroma + params.pw_chroma * lc, 1.0f);
    float u_lc = uc * lc;
    float v_lc = vc * lc;
    float sum_u = 0.0f;
    float sum_v = 0.0f;
    float sum_w = 0.0f;
    for (int off = -params.radius; off <= params.radius; off += params.step) {
        int nx = max(0, min(x + off, w - 1));
        int j = row + nx;
        float li = pl[j];
        float ui = pu[j];
        float vi = pv[j];
        float dl = lc - li;
        float du = u_lc - ui * li;
        float dv = v_lc - vi * li;
        float dl2 = dl * dl;
        float dc = fmax(0.17887762f * du * du, 0.3776723f * dv * dv);
        float w_l = t_l2 / (dl2 * dl2 + t_l2);
        float w_c = t_c / (dc + t_c);
        float wt = fmax(w_l * w_c - 0.01f, 0.0f);
        sum_u = sum_u + ui * wt;
        sum_v = sum_v + vi * wt;
        sum_w = sum_w + wt;
    }
    if (sum_w > 1e-6f) {
        float inv_w = 1.0f / sum_w;
        hpu[i] = sum_u * inv_w;
        hpv[i] = sum_v * inv_w;
    } else {
        hpu[i] = uc;
        hpv[i] = vc;
    }
}

// Vertical range-filter pass plus linear-RGB reconstruction, identical to
// `nr_color_v_kernel`.
kernel void nr_color_v(device const float *pl [[buffer(0)]],
                       device const float *hpu [[buffer(1)]],
                       device const float *hpv [[buffer(2)]],
                       device RgbF32 *rgb [[buffer(3)]],
                       constant NrColorParams &params [[buffer(4)]],
                       uint2 gid [[thread_position_in_grid]]) {
    int w = int(params.size.x);
    int h = int(params.size.y);
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= w || y >= h) {
        return;
    }
    int i = y * w + x;
    float lc = pl[i];
    float uc = hpu[i];
    float vc = hpv[i];
    float t_root = fmax(params.pz + params.pw * lc, 1.0f);
    float t_l2 = t_root * t_root;
    float t_c = fmax(params.pz_chroma + params.pw_chroma * lc, 1.0f);
    float u_lc = uc * lc;
    float v_lc = vc * lc;
    float sum_u = 0.0f;
    float sum_v = 0.0f;
    float sum_w = 0.0f;
    for (int off = -params.radius; off <= params.radius; off += params.step) {
        int ny = max(0, min(y + off, h - 1));
        int j = ny * w + x;
        float li = pl[j];
        float ui = hpu[j];
        float vi = hpv[j];
        float dl = lc - li;
        float du = u_lc - ui * li;
        float dv = v_lc - vi * li;
        float dl2 = dl * dl;
        float dc = fmax(0.17887762f * du * du, 0.3776723f * dv * dv);
        float w_l = t_l2 / (dl2 * dl2 + t_l2);
        float w_c = t_c / (dc + t_c);
        float wt = fmax(w_l * w_c - 0.01f, 0.0f);
        sum_u = sum_u + ui * wt;
        sum_v = sum_v + vi * wt;
        sum_w = sum_w + wt;
    }
    float u = uc;
    float v = vc;
    if (sum_w > 1e-6f) {
        float inv_w = 1.0f / sum_w;
        u = sum_u * inv_w;
        v = sum_v * inv_w;
    }
    float ul = u * lc;
    float vl = v * lc;
    float g = lc - ul * 0.299f - vl * 0.114f - 35.759254f;
    float r0 = fmax(ul + g, 1.0f);
    float g0 = fmax(g, 1.0f);
    float b0 = fmax(vl + g, 1.0f);
    float sc = fmin(
        (lc - (35.759254f - 1.0f))
            / (fmax(0.299f * r0 + 0.587f * g0 + 0.114f * b0, 0.0f) + 1.0f),
        1.5f
    );
    RgbF32 p;
    p.r = nr_linear_to_srgb(nr_clamp01(r0 * sc / 65535.0f));
    p.g = nr_linear_to_srgb(nr_clamp01(g0 * sc / 65535.0f));
    p.b = nr_linear_to_srgb(nr_clamp01(b0 * sc / 65535.0f));
    rgb[i] = p;
}
