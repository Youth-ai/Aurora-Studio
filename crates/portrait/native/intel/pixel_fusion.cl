// `PixelStageFusion` single-pass fusion kernel for Intel GPUs (OpenCL C).
//
// This is the Intel twin of `native/cuda/pixel_fusion.cu` and the HIP source.
// Every stage is applied to one RGBA8 pixel in registers, on the already
// quantised byte values, exactly like the Rust reference loop
// (`compute_backend::PixelStageFusion::execute_fused_into` +
// `PixelOp::apply_pixel`). Alpha is carried through untouched.
//
// Kernel argument ABI (must stay byte-identical to CUDA/HIP):
//
//   __kernel void pixel_fusion(
//       __global const uchar4* src,          // RGBA8 source
//       __global const uchar*  lut_blob,     // LUT tables, absolute offsets
//       __global uchar4*       dst,          // RGBA8 destination
//       PixelFusionUniforms    uniforms)     // 336 bytes, by value
//
// `PixelFusionOp` is 20 bytes and `PixelFusionUniforms` is 336 bytes; the host
// binds the same `cuda_backend::FusionUniforms` block and the same LUT blob
// produced by `cuda_backend::encode_stages`, so this source cannot drift from
// the CUDA twin without failing the assertions below.
//
// LUT blob layout:
//   * every `PF_LUT1D` op points at 768 bytes: r[256], g[256], b[256];
//   * every `PF_LUT3D` op points at `size^3` RGB float triples in
//     `[r + size * (g + size * b)]` order, addressed as a float index
//     (`arg0`), 4-byte aligned because every table starts at a multiple of 4.
//
// Build (Intel ocloc, or icpx for SPIR-V only):
//   scripts/build_intel_sycl.ps1 -Device <arch> -Format both
//
// Do NOT enable `-cl-fast-relaxed-math` or `-cl-mad-enable`: the per-stage
// re-quantisation must stay byte-comparable with the CPU oracle. `sqrt` must
// stay correctly rounded and `round` (ties away from zero) is the rounding
// `to_byte` relies on.
//
// Intel Arc / Xe2 / iGPU: subgroups, SLM and USM
// ----------------------------------------------
// * Subgroups. The body contains no subgroup intrinsic, so one SPIR-V image
//   loads on Gen12 LP (SIMD8/SIMD16), Xe-HPG Arc (SIMD8/16/32) and Xe2
//   (SIMD16/32). The SIMD width is chosen by IGC or pinned at build time
//   with `-DPF_SUBGROUP=8|16|32`, which emits
//   `intel_reqd_sub_group_size`. It is deliberately *not* pinned by default:
//   a pinned width that the device does not report makes the kernel fail to
//   launch, and the host already refuses an unsupported SIMD width.
// * SLM. This kernel reserves no `__local` memory: the per-pixel chain is pure
//   register work and the LUT blob is read from global memory through the L1 /
//   L2 read path, which is why the same work-group shape is legal on every
//   family. There is therefore no SLM budget to negotiate; the host reports
//   zero static SLM for this entry.
// * USM. `src`, `dst` and `lut_blob` are distinct USM allocations (shared on
//   integrated / Xe2-LPG parts, device-local on Arc / Xe2 discrete). They must
//   not alias — hence `restrict`. The host allocates at 64-byte alignment, so
//   the `uchar4` loads and the 16-byte `uchar4`-quad fast path are naturally
//   aligned; a host that sub-allocates from one block must keep offsets a
//   multiple of 16 (and prefer 4 for the `uchar4` row base).
// * Work-group. No `reqd_work_group_size` is declared here (unlike the engine
//   stages): the host picks the group size with `zeKernelSuggestGroupSize`, so
//   pinning one here would make that suggestion illegal.

#pragma clang fp contract(off)

#define PIXEL_FUSION_MAX_OPS 16

/* Optional build-time subgroup pin (see the header). */
#if defined(PF_SUBGROUP) && PF_SUBGROUP > 0
#define PF_REQD_SUBGROUP __attribute__((intel_reqd_sub_group_size(PF_SUBGROUP)))
#else
#define PF_REQD_SUBGROUP
#endif

#define PF_BRIGHTNESS 0
#define PF_WHITEN 1
#define PF_ROSY 2
#define PF_TEMPERATURE 3
#define PF_SATURATION 4
#define PF_LUT1D 5
#define PF_LUT3D 6

typedef struct PixelFusionOp {
    int kind; /* PF_* */
    int arg0; /* LUT1D: byte offset; LUT3D: float offset */
    int arg1; /* LUT3D: cube size, unused otherwise */
    float p0; /* clamped parameter 0 */
    float p1; /* clamped parameter 1 */
} PixelFusionOp;

typedef struct PixelFusionUniforms {
    int width;
    int height;
    int op_count;
    int vec_load; /* pixels per work-item: 1, 2 or 4 */
    PixelFusionOp ops[PIXEL_FUSION_MAX_OPS];
} PixelFusionUniforms;

_Static_assert(sizeof(PixelFusionOp) == 20, "PixelFusionOp must stay 20 bytes");
_Static_assert(sizeof(PixelFusionUniforms) == 336,
               "PixelFusionUniforms must stay 336 bytes");
/* `MAX_FUSED_STAGES` in `cuda_backend.rs`; a longer chain is refused on the
 * host before encoding, so the array here must never truncate silently. */
_Static_assert(PIXEL_FUSION_MAX_OPS == 16,
               "PIXEL_FUSION_MAX_OPS must match MAX_FUSED_STAGES");

// Rust `v.clamp(0.0, 1.0)`: a NaN falls through fmin/fmax the same way it does
// in the reference, and the byte inputs make a NaN unreachable in practice.
static inline float pf_clamp01(float v) { return fmin(fmax(v, 0.0f), 1.0f); }

// `quantize_u8`: (clamp(v,0,1) * 255).round() as u8. OpenCL `round` is ties
// away from zero, which is what Rust's `f32::round` does (not `rint`).
static inline uchar pf_to_byte(float value) {
    return (uchar)round(pf_clamp01(value) * 255.0f);
}

// `sample_lut3d`: same index arithmetic, same tap order, same interpolation
// order as the CPU reference.
static inline __global const float *pf_lut3d_entry(__global const float *table,
                                                   int size, int ri, int gi,
                                                   int bi) {
    return table + 3 * (ri + size * (gi + size * bi));
}

static inline void pf_lut3d_sample(__global const float *table, int size,
                                   int r_u8, int g_u8, int b_u8, float *out) {
    const float max_idx = (float)(size - 1);
    const float rf = ((float)r_u8 / 255.0f) * max_idx;
    const float gf = ((float)g_u8 / 255.0f) * max_idx;
    const float bf = ((float)b_u8 / 255.0f) * max_idx;

    int r0 = (int)floor(rf);
    int g0 = (int)floor(gf);
    int b0 = (int)floor(bf);
    if (r0 > size - 1) r0 = size - 1;
    if (g0 > size - 1) g0 = size - 1;
    if (b0 > size - 1) b0 = size - 1;
    if (r0 < 0) r0 = 0;
    if (g0 < 0) g0 = 0;
    if (b0 < 0) b0 = 0;

    const int r1 = (r0 + 1) < (size - 1) ? (r0 + 1) : (size - 1);
    const int g1 = (g0 + 1) < (size - 1) ? (g0 + 1) : (size - 1);
    const int b1 = (b0 + 1) < (size - 1) ? (b0 + 1) : (size - 1);

    const float dr = rf - (float)r0;
    const float dg = gf - (float)g0;
    const float db = bf - (float)b0;

    __global const float *c000 = pf_lut3d_entry(table, size, r0, g0, b0);
    __global const float *c100 = pf_lut3d_entry(table, size, r1, g0, b0);
    __global const float *c010 = pf_lut3d_entry(table, size, r0, g1, b0);
    __global const float *c110 = pf_lut3d_entry(table, size, r1, g1, b0);
    __global const float *c001 = pf_lut3d_entry(table, size, r0, g0, b1);
    __global const float *c101 = pf_lut3d_entry(table, size, r1, g0, b1);
    __global const float *c011 = pf_lut3d_entry(table, size, r0, g1, b1);
    __global const float *c111 = pf_lut3d_entry(table, size, r1, g1, b1);

    const float one_minus_dr = 1.0f - dr;
    const float one_minus_dg = 1.0f - dg;
    const float one_minus_db = 1.0f - db;

    for (int ch = 0; ch < 3; ++ch) {
        const float c00 = c000[ch] * one_minus_dr + c100[ch] * dr;
        const float c10 = c010[ch] * one_minus_dr + c110[ch] * dr;
        const float c01 = c001[ch] * one_minus_dr + c101[ch] * dr;
        const float c11 = c011[ch] * one_minus_dr + c111[ch] * dr;
        const float c0 = c00 * one_minus_dg + c10 * dg;
        const float c1 = c01 * one_minus_dg + c11 * dg;
        out[ch] = c0 * one_minus_db + c1 * db;
    }
}

// One fused chain over one RGBA8 pixel. Alpha is carried through untouched.
static inline uchar4 pf_apply_chain(uchar4 px, const PixelFusionUniforms u,
                                    __global const uchar *lut_blob) {
    for (int i = 0; i < u.op_count; ++i) {
        const PixelFusionOp op = u.ops[i];
        switch (op.kind) {
        case PF_BRIGHTNESS: {
            const float d = op.p0;
            px.x = pf_to_byte((float)px.x / 255.0f + d);
            px.y = pf_to_byte((float)px.y / 255.0f + d);
            px.z = pf_to_byte((float)px.z / 255.0f + d);
            break;
        }
        case PF_WHITEN: {
            const float s = op.p0;
            if (s == 0.0f) break; /* CPU: `if s == 0.0 { return px; }` */
            uchar in[3] = {px.x, px.y, px.z};
            for (int ch = 0; ch < 3; ++ch) {
                const float x = (float)in[ch] / 255.0f;
                // x + s * 0.35 * (1 - x) * sqrt(x), left-associative like CPU.
                const float lift = x + s * 0.35f * (1.0f - x) * sqrt(x);
                in[ch] = pf_to_byte(lift);
            }
            px.x = in[0];
            px.y = in[1];
            px.z = in[2];
            break;
        }
        case PF_ROSY: {
            const float s = op.p0;
            if (s == 0.0f) break;
            const float r0 = (float)px.x / 255.0f;
            const float g0 = (float)px.y / 255.0f;
            const float b0 = (float)px.z / 255.0f;
            const float r = r0 + s * 0.14f * (1.0f - r0);
            const float g = g0 - s * 0.03f * g0;
            const float b = b0 + s * 0.02f * (1.0f - b0);
            px.x = pf_to_byte(r);
            px.y = pf_to_byte(g);
            px.z = pf_to_byte(b);
            break;
        }
        case PF_TEMPERATURE: {
            const float w = op.p0;
            const float t = op.p1;
            const float r = (float)px.x / 255.0f + w * 0.15f + t * 0.06f;
            const float g = (float)px.y / 255.0f - t * 0.10f;
            const float b = (float)px.z / 255.0f - w * 0.15f + t * 0.06f;
            px.x = pf_to_byte(r);
            px.y = pf_to_byte(g);
            px.z = pf_to_byte(b);
            break;
        }
        case PF_SATURATION: {
            const float factor = 1.0f + op.p0;
            const float r0 = (float)px.x / 255.0f;
            const float g0 = (float)px.y / 255.0f;
            const float b0 = (float)px.z / 255.0f;
            const float luma = 0.2126f * r0 + 0.7152f * g0 + 0.0722f * b0;
            px.x = pf_to_byte(luma + (r0 - luma) * factor);
            px.y = pf_to_byte(luma + (g0 - luma) * factor);
            px.z = pf_to_byte(luma + (b0 - luma) * factor);
            break;
        }
        case PF_LUT1D: {
            __global const uchar *table = lut_blob + op.arg0;
            px.x = table[px.x];
            px.y = table[256 + px.y];
            px.z = table[512 + px.z];
            break;
        }
        case PF_LUT3D: {
            // `arg0` is a float index from the start of the blob.
            __global const float *table =
                (__global const float *)(lut_blob + ((unsigned int)op.arg0 << 2));
            float rgb[3];
            pf_lut3d_sample(table, op.arg1, px.x, px.y, px.z, rgb);
            px.x = pf_to_byte(rgb[0]);
            px.y = pf_to_byte(rgb[1]);
            px.z = pf_to_byte(rgb[2]);
            break;
        }
        default:
            break; /* unknown op: no-op, never silently guesses a law */
        }
    }
    return px;
}

PF_REQD_SUBGROUP
__kernel void pixel_fusion(__global const uchar4 *restrict src,
                           __global const uchar *restrict lut_blob,
                           __global uchar4 *restrict dst,
                           const PixelFusionUniforms uniforms) {
    int vec = uniforms.vec_load;
    if (vec < 1) vec = 1;
    if (vec > 4) vec = 4;

    const int x0 = (int)get_global_id(0) * vec;
    const int y = (int)get_global_id(1);
    if (y >= uniforms.height || x0 >= uniforms.width) return;

    const int row = y * uniforms.width;

    // Four-pixel path: only when the window stays inside the row and the
    // four `uchar4` loads start at a 16-byte-aligned pixel index.
    if (vec == 4 && (x0 + 4) <= uniforms.width && (((row + x0) & 3) == 0)) {
        uchar4 p0 = src[row + x0 + 0];
        uchar4 p1 = src[row + x0 + 1];
        uchar4 p2 = src[row + x0 + 2];
        uchar4 p3 = src[row + x0 + 3];
        dst[row + x0 + 0] = pf_apply_chain(p0, uniforms, lut_blob);
        dst[row + x0 + 1] = pf_apply_chain(p1, uniforms, lut_blob);
        dst[row + x0 + 2] = pf_apply_chain(p2, uniforms, lut_blob);
        dst[row + x0 + 3] = pf_apply_chain(p3, uniforms, lut_blob);
        return;
    }

    // Two-pixel path: 8-byte-aligned `uchar2` pairs. The arithmetic per pixel
    // is identical to the scalar path, so this cannot drift the CPU oracle.
    if (vec == 2 && (x0 + 2) <= uniforms.width && (((row + x0) & 1) == 0)) {
        uchar4 p0 = src[row + x0 + 0];
        uchar4 p1 = src[row + x0 + 1];
        dst[row + x0 + 0] = pf_apply_chain(p0, uniforms, lut_blob);
        dst[row + x0 + 1] = pf_apply_chain(p1, uniforms, lut_blob);
        return;
    }

    for (int k = 0; k < vec; ++k) {
        const int x = x0 + k;
        if (x >= uniforms.width) return;
        dst[row + x] = pf_apply_chain(src[row + x], uniforms, lut_blob);
    }
}
