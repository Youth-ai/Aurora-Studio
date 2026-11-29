// Radius-parameterised twins of the stage kernels that hardcode a box-blur
// radius in `portrait_stage_effects.cu`.
//
// Why a second module: those kernels bake the radius in (`4` for PF90001, `3`
// for PF30209) while the CPU reference scales it with the face width
// (`clamp(round(face_px * 0.010), 1, 6)` for PF90001,
// `clamp(round(face_px * 0.008), 1, 5)` for PF30209). On the CPU/CUDA parity
// fixture the radii are 4 vs 1 and 3 vs 1, and the outputs differ by 8 and 20
// bytes per channel respectively — exactly what
// `portrait_stage::tests::cuda_stage_mask_effects_match_cpu_reference` reports.
//
// Editing the shared module was rejected: `portrait_stage_effects.ptx` cannot
// be reproduced byte-for-byte from its `.cu` with the local toolkit (a clean
// `nvcc -arch=sm_89 --ptx -O3` regeneration differs on ~580 lines of register
// allocation), so regenerating it would rewrite ~20 unrelated kernels that
// nothing in this change can verify. This module is generated from scratch and
// holds exactly the two kernels below, so its whole content is verifiable by
// the parity test.
//
// Generated with `scripts/gen-ptx.ps1` (CUDA 13.4 / `-arch=sm_89 --ptx -O3`,
// matching the toolkit recorded in every checked-in PTX header).

#include <math.h>

__device__ __forceinline__ unsigned char clamp_u8_stage(float v) {
    if (v <= 0.0f) return 0;
    if (v >= 255.0f) return 255;
    return (unsigned char)rintf(v);
}

__device__ __forceinline__ void copy_rgba_stage(
    const unsigned char* src,
    unsigned char* dst,
    unsigned int idx
) {
    unsigned int off = idx * 4u;
    dst[off]     = src[off];
    dst[off + 1] = src[off + 1];
    dst[off + 2] = src[off + 2];
    dst[off + 3] = src[off + 3];
}

__device__ __forceinline__ void box_blur_rgb_norm_stage(
    const unsigned char* src,
    int width,
    int height,
    int x,
    int y,
    int radius,
    float* out_r,
    float* out_g,
    float* out_b
) {
    float sr = 0.0f;
    float sg = 0.0f;
    float sb = 0.0f;
    int count_1d = 2 * radius + 1;
    float inv_row = 1.0f / (float)count_1d;
    for (int dy = -radius; dy <= radius; ++dy) {
        int sy = y + dy;
        if (sy < 0) sy = 0;
        if (sy >= height) sy = height - 1;
        float hr = 0.0f;
        float hg = 0.0f;
        float hb = 0.0f;
        for (int dx = -radius; dx <= radius; ++dx) {
            int sx = x + dx;
            if (sx < 0) sx = 0;
            if (sx >= width) sx = width - 1;
            unsigned int off = (unsigned int)(sy * width + sx) * 4u;
            hr += (float)src[off];
            hg += (float)src[off + 1];
            hb += (float)src[off + 2];
        }
        sr += hr * inv_row;
        sg += hg * inv_row;
        sb += hb * inv_row;
    }
    float inv_total = inv_row / 255.0f;
    *out_r = sr * inv_total;
    *out_g = sg * inv_total;
    *out_b = sb * inv_total;
}

// PF90001 — edge-preserving texture smooth. Mirrors
// `portrait_stage::apply_texture_smooth_scaled`.
extern "C" __global__ void pf90001_texture_smooth_kernel(
    const unsigned char* src_rgba,
    const unsigned char* skin_mask,
    unsigned char* dst_rgba,
    unsigned int width,
    unsigned int height,
    int radius,
    float strength
) {
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    unsigned int idx = y * width + x;
    unsigned int off = idx * 4u;
    float m = (float)skin_mask[idx] / 255.0f;
    if (m <= 0.0f) {
        copy_rgba_stage(src_rgba, dst_rgba, idx);
        return;
    }

    int r = radius;
    if (r < 1) r = 1;
    if (r > 6) r = 6;

    float br = 0.0f, bg = 0.0f, bb = 0.0f;
    box_blur_rgb_norm_stage(src_rgba, (int)width, (int)height, (int)x, (int)y, r, &br, &bg, &bb);

    float sr = (float)src_rgba[off] / 255.0f;
    float sg = (float)src_rgba[off + 1] / 255.0f;
    float sb = (float)src_rgba[off + 2] / 255.0f;
    float dr = br - sr;
    float dg = bg - sg;
    float db = bb - sb;
    float diff2 = dr * dr + dg * dg + db * db;
    float edge_keep = expf(-diff2 / (2.0f * 0.085f * 0.085f));
    float w = strength * m * edge_keep;

    dst_rgba[off]     = clamp_u8_stage(roundf((sr + dr * w) * 255.0f));
    dst_rgba[off + 1] = clamp_u8_stage(roundf((sg + dg * w) * 255.0f));
    dst_rgba[off + 2] = clamp_u8_stage(roundf((sb + db * w) * 255.0f));
    dst_rgba[off + 3] = src_rgba[off + 3];
}

// PF30209 — jawline enhance. Mirrors
// `portrait_stage::apply_jawline_enhance_scaled`.
extern "C" __global__ void pf30209_jawline_enhance_kernel(
    const unsigned char* src_rgba,
    const unsigned char* mask,
    unsigned char* dst_rgba,
    unsigned int width,
    unsigned int height,
    unsigned int x0,
    unsigned int jaw_y_min,
    unsigned int x1,
    unsigned int y1,
    int radius,
    float strength
) {
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    unsigned int idx = y * width + x;
    if (x < x0 || x > x1 || y < jaw_y_min || y > y1) {
        copy_rgba_stage(src_rgba, dst_rgba, idx);
        return;
    }
    float m = (float)mask[idx] / 255.0f;
    if (m <= 0.0f) {
        copy_rgba_stage(src_rgba, dst_rgba, idx);
        return;
    }

    int r = radius;
    if (r < 1) r = 1;
    if (r > 5) r = 5;

    float br = 0.0f, bg = 0.0f, bb = 0.0f;
    box_blur_rgb_norm_stage(src_rgba, (int)width, (int)height, (int)x, (int)y, r, &br, &bg, &bb);

    unsigned int denom_u = (y1 > jaw_y_min) ? (y1 - jaw_y_min) : 1u;
    float y_w = fminf(fmaxf((float)(y - jaw_y_min) / (float)denom_u, 0.0f), 1.0f);
    float amount = strength * m * y_w * 0.65f;

    unsigned int off = idx * 4u;
    float sr = (float)src_rgba[off] / 255.0f;
    float sg = (float)src_rgba[off + 1] / 255.0f;
    float sb = (float)src_rgba[off + 2] / 255.0f;

    dst_rgba[off]     = clamp_u8_stage(roundf((sr + (sr - br) * amount) * 255.0f));
    dst_rgba[off + 1] = clamp_u8_stage(roundf((sg + (sg - bg) * amount) * 255.0f));
    dst_rgba[off + 2] = clamp_u8_stage(roundf((sb + (sb - bb) * amount) * 255.0f));
    dst_rgba[off + 3] = src_rgba[off + 3];
}
