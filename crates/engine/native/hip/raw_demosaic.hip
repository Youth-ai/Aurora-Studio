// Aurora Studio — AMD HIP RAW demosaic kernels.
//
// STATUS: IMPLEMENTED (uncompiled without local HIP SDK/ROCm)
//
// This translation unit is source only. It has NOT been compiled by hipcc,
// NOT loaded through hipModuleLoadData, and NOT executed on any AMD device.
// No DeviceOk / PerfOk / parity claim is made here. The CPU oracle stays
// `demosaic_bayer_cpu_ref` in `crates/engine/src/gpu_crossplatform.rs`; the
// aurora_raw C1 oracle stays in `crates/engine/src/aurora_raw/`.
//
// Twin of:
//   crates/engine/native/wgsl/raw_demosaic.wgsl      (cross-platform MHC lane)
//   crates/engine/native/metal/raw_demosaic.metal    (cross-platform MHC lane)
//   crates/engine/native/cuda/raw_demosaic.cu        (C1 Bayer + X-Trans lane)
//
// Build sketch (only when a ROCm/HIP SDK is installed):
//   hipcc -O3 -std=c++17 -fno-fast-math -ffp-contract=off \
//         --offload-arch=gfx1100 --offload-arch=gfx1030 --offload-arch=gfx90a \
//         -c raw_demosaic.hip -o raw_demosaic.o
//
// ---------------------------------------------------------------------------
// ABI pins
// ---------------------------------------------------------------------------
//   DemosaicParams        16 B  gpu_crossplatform.rs DEMOSAIC_UNIFORM_BYTES
//   BayerDemosaicParams   64 B  cuda/raw_demosaic.cu / demosaic_cuda.rs
//   XTransDemosaicParams  44 B  cuda/raw_demosaic.cu / demosaic_cuda.rs
//
// ---------------------------------------------------------------------------
// AMD execution notes (RDNA wave32 / GCN-CDNA wave64)
// ---------------------------------------------------------------------------
//   * Every kernel carries __launch_bounds__(64). A workgroup of 64 threads is
//     exactly two wave32 wavefronts on RDNA1/2/3 and exactly one wave64
//     wavefront on GCN/CDNA, so one workgroup maps to one CU (or one half of a
//     CDNA CU) without a partially populated wavefront.
//   * The 5x5/11x11 stencils are staged through LDS with an explicit halo.
//     Row strides are deliberately non-power-of-two (12x13, 18x19 u16) so the
//     per-row bank rotation is coprime with the 32 LDS banks; this removes the
//     classic column-conflict pattern on both RDNA (4-byte banks) and CDNA.
//   * APU (zero-copy): launch directly on `hipHostMallocMapped` /
//     `hipHostRegisterMapped` host pointers. The reflected halo can read one
//     pixel outside the active crop, so the mapped allocation must cover the
//     full RAW stride including the guard row/column; never map only the
//     tightly cropped plane.
//   * dGPU: keep `raw_stride` a multiple of 64 u16 (128 B) and the f32 RGBA
//     rows a multiple of 16 float4 (256 B); the wavefront then touches whole
//     128-byte L2 sectors. All image pointers are __restrict__.
//
// ---------------------------------------------------------------------------
// Precision contract
// ---------------------------------------------------------------------------
// `#pragma clang fp contract(off)` plus `-ffp-contract=off` and
// `-fno-fast-math` keep every multiply and add separate. This file never calls
// `fmaf()` / `__fmaf_rn()`; the CUDA twin is built with `--fmad=false`, and the
// CPU reference is plain f32 with the same expression order.
//
// The cross-platform lane uses reflect-101 borders
// (`mirror_index`: -1 -> 1, n -> n-2, then clamp). The aurora_raw C1 lane
// keeps the CUDA `mirror_once` clamp rule it was defined with; do not swap the
// two rules: they differ at the second reflection on tiny frames.

#include <hip/hip_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__HIPCC__) && defined(__FAST_MATH__)
#error "Aurora HIP kernels require -fno-fast-math"
#endif

// Keep binary32 multiply-then-add order for the whole translation unit.
#pragma clang fp contract(off)

// ===========================================================================
// Common helpers
// ===========================================================================

__device__ __forceinline__ int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ int abs_i(int v) {
    return v < 0 ? -v : v;
}

__device__ __forceinline__ int mini(int a, int b) {
    return a < b ? a : b;
}

__device__ __forceinline__ int maxi(int a, int b) {
    return a > b ? a : b;
}

// reflect-101 used by the cross-platform lane and by the CPU oracle.
// For n >= 2 a +/-2 tap reaches at most 1 or n-2 after one reflection; the
// final clamps only matter for n == 1 (pin to 0) and n == 2 (reflect to 0/1).
__device__ __forceinline__ int mirror_index(int i, int n) {
    if (n <= 1) {
        return 0;
    }
    int v = i;
    if (v < 0) {
        v = -v;
    }
    if (v >= n) {
        v = 2 * n - 2 - v;
    }
    if (v < 0) {
        v = 0;
    }
    if (v >= n) {
        v = n - 1;
    }
    return v;
}

// `mirror_once` is the aurora_raw C1 clamp rule (one reflection, then clamp).
__device__ __forceinline__ int mirror_once(int coord, int size) {
    const int end = size - 1;
    int reflected = coord;
    if (coord < 0) {
        reflected = -coord;
    } else if (coord > end) {
        reflected = 2 * end - coord;
    }
    return clamp_i(reflected, 0, end);
}

__device__ __forceinline__ unsigned short normalize_to_14bit(
    unsigned short v, int shift_left, int shift_right) {
    if (shift_left > 0) {
        unsigned int shifted = ((unsigned int)v) << shift_left;
        return (unsigned short)(shifted > 16383u ? 16383u : shifted);
    }
    if (shift_right > 0) {
        return (unsigned short)(v >> shift_right);
    }
    return v;
}

// ===========================================================================
// Part A — cross-platform Malvar-He-Cutler demosaic
// ===========================================================================
//
// 5x5 gradient-corrected linear interpolation. Input is one f32 sample per
// photosite; black level / normalisation already happened in the caller.
// Output is tightly packed RGBA f32 with alpha 1.0.

struct DemosaicParams {
    uint2 size;        // width, height
    unsigned int pattern;  // 0=RGGB 1=BGGR 2=GRBG 3=GBRG
    unsigned int pad;      // reserved, never read
};

static_assert(sizeof(DemosaicParams) == 16,
              "DemosaicParams must stay 16 bytes");
static_assert(offsetof(DemosaicParams, size) == 0,
              "DemosaicParams.size must stay at offset 0");
static_assert(offsetof(DemosaicParams, pattern) == 8,
              "DemosaicParams.pattern must stay at offset 8");
static_assert(offsetof(DemosaicParams, pad) == 12,
              "DemosaicParams.pad must stay at offset 12");

__device__ __forceinline__ unsigned int cfa_packed(unsigned int pattern) {
    if (pattern == 1u) {
        return 0x0112u;  // BGGR
    }
    if (pattern == 2u) {
        return 0x1201u;  // GRBG
    }
    if (pattern == 3u) {
        return 0x1021u;  // GBRG
    }
    return 0x2110u;      // RGGB
}

__device__ __forceinline__ unsigned int cfa_code(
    unsigned int x, unsigned int y, unsigned int pattern) {
    const unsigned int index = (y & 1u) * 2u + (x & 1u);
    return (cfa_packed(pattern) >> (index * 4u)) & 0x0fu;
}

// --- global-memory reference taps (used by the scalar kernel) ---------------

__device__ __forceinline__ float plane_tap(
    const float* __restrict__ p, int x, int y, int w, int h) {
    const int xx = mirror_index(x, w);
    const int yy = mirror_index(y, h);
    return p[(size_t)yy * (size_t)w + (size_t)xx];
}

__device__ __forceinline__ float plane_g_at_rb(
    const float* __restrict__ p, int x, int y, int w, int h) {
    const float c = plane_tap(p, x, y, w, h);
    const float n = plane_tap(p, x, y - 1, w, h);
    const float s = plane_tap(p, x, y + 1, w, h);
    const float e = plane_tap(p, x + 1, y, w, h);
    const float west = plane_tap(p, x - 1, y, w, h);
    const float n2 = plane_tap(p, x, y - 2, w, h);
    const float s2 = plane_tap(p, x, y + 2, w, h);
    const float e2 = plane_tap(p, x + 2, y, w, h);
    const float w2 = plane_tap(p, x - 2, y, w, h);
    return (4.0f * c + 2.0f * (n + s + e + west) - (n2 + s2 + e2 + w2)) * 0.125f;
}

__device__ __forceinline__ float plane_rb_at_g_row(
    const float* __restrict__ p, int x, int y, int w, int h) {
    const float c = plane_tap(p, x, y, w, h);
    const float e = plane_tap(p, x + 1, y, w, h);
    const float west = plane_tap(p, x - 1, y, w, h);
    const float e2 = plane_tap(p, x + 2, y, w, h);
    const float w2 = plane_tap(p, x - 2, y, w, h);
    const float nw = plane_tap(p, x - 1, y - 1, w, h);
    const float ne = plane_tap(p, x + 1, y - 1, w, h);
    const float sw = plane_tap(p, x - 1, y + 1, w, h);
    const float se = plane_tap(p, x + 1, y + 1, w, h);
    const float n2 = plane_tap(p, x, y - 2, w, h);
    const float s2 = plane_tap(p, x, y + 2, w, h);
    return (5.0f * c + 4.0f * (e + west) - (e2 + w2)
            - (nw + ne + sw + se) + 0.5f * (n2 + s2)) * 0.125f;
}

__device__ __forceinline__ float plane_rb_at_g_col(
    const float* __restrict__ p, int x, int y, int w, int h) {
    const float c = plane_tap(p, x, y, w, h);
    const float n = plane_tap(p, x, y - 1, w, h);
    const float s = plane_tap(p, x, y + 1, w, h);
    const float n2 = plane_tap(p, x, y - 2, w, h);
    const float s2 = plane_tap(p, x, y + 2, w, h);
    const float nw = plane_tap(p, x - 1, y - 1, w, h);
    const float ne = plane_tap(p, x + 1, y - 1, w, h);
    const float sw = plane_tap(p, x - 1, y + 1, w, h);
    const float se = plane_tap(p, x + 1, y + 1, w, h);
    const float e2 = plane_tap(p, x + 2, y, w, h);
    const float w2 = plane_tap(p, x - 2, y, w, h);
    return (5.0f * c + 4.0f * (n + s) - (n2 + s2)
            - (nw + ne + sw + se) + 0.5f * (e2 + w2)) * 0.125f;
}

__device__ __forceinline__ float plane_rb_at_opposite(
    const float* __restrict__ p, int x, int y, int w, int h) {
    const float c = plane_tap(p, x, y, w, h);
    const float nw = plane_tap(p, x - 1, y - 1, w, h);
    const float ne = plane_tap(p, x + 1, y - 1, w, h);
    const float sw = plane_tap(p, x - 1, y + 1, w, h);
    const float se = plane_tap(p, x + 1, y + 1, w, h);
    const float n2 = plane_tap(p, x, y - 2, w, h);
    const float s2 = plane_tap(p, x, y + 2, w, h);
    const float e2 = plane_tap(p, x + 2, y, w, h);
    const float w2 = plane_tap(p, x - 2, y, w, h);
    return (6.0f * c + 2.0f * (nw + ne + sw + se)
            - 1.5f * (n2 + s2 + e2 + w2)) * 0.125f;
}

// --- LDS-tiled taps --------------------------------------------------------
//
// 8x8 output tile + 2-pixel halo = 12x12 patch, padded to [12][13].
// Stride 13 floats (52 B) rotates through the 32 banks by 13 per row, which
// is coprime with 32, so a wavefront reading one column hits 32 distinct banks.

__device__ __forceinline__ float tile_tap(
    const float tile[12][13], int cx, int cy) {
    return tile[cy][cx];
}

__device__ __forceinline__ float tile_g_at_rb(
    const float tile[12][13], int cx, int cy) {
    const float c = tile_tap(tile, cx, cy);
    const float n = tile_tap(tile, cx, cy - 1);
    const float s = tile_tap(tile, cx, cy + 1);
    const float e = tile_tap(tile, cx + 1, cy);
    const float west = tile_tap(tile, cx - 1, cy);
    const float n2 = tile_tap(tile, cx, cy - 2);
    const float s2 = tile_tap(tile, cx, cy + 2);
    const float e2 = tile_tap(tile, cx + 2, cy);
    const float w2 = tile_tap(tile, cx - 2, cy);
    return (4.0f * c + 2.0f * (n + s + e + west) - (n2 + s2 + e2 + w2)) * 0.125f;
}

__device__ __forceinline__ float tile_rb_at_g_row(
    const float tile[12][13], int cx, int cy) {
    const float c = tile_tap(tile, cx, cy);
    const float e = tile_tap(tile, cx + 1, cy);
    const float west = tile_tap(tile, cx - 1, cy);
    const float e2 = tile_tap(tile, cx + 2, cy);
    const float w2 = tile_tap(tile, cx - 2, cy);
    const float nw = tile_tap(tile, cx - 1, cy - 1);
    const float ne = tile_tap(tile, cx + 1, cy - 1);
    const float sw = tile_tap(tile, cx - 1, cy + 1);
    const float se = tile_tap(tile, cx + 1, cy + 1);
    const float n2 = tile_tap(tile, cx, cy - 2);
    const float s2 = tile_tap(tile, cx, cy + 2);
    return (5.0f * c + 4.0f * (e + west) - (e2 + w2)
            - (nw + ne + sw + se) + 0.5f * (n2 + s2)) * 0.125f;
}

__device__ __forceinline__ float tile_rb_at_g_col(
    const float tile[12][13], int cx, int cy) {
    const float c = tile_tap(tile, cx, cy);
    const float n = tile_tap(tile, cx, cy - 1);
    const float s = tile_tap(tile, cx, cy + 1);
    const float n2 = tile_tap(tile, cx, cy - 2);
    const float s2 = tile_tap(tile, cx, cy + 2);
    const float nw = tile_tap(tile, cx - 1, cy - 1);
    const float ne = tile_tap(tile, cx + 1, cy - 1);
    const float sw = tile_tap(tile, cx - 1, cy + 1);
    const float se = tile_tap(tile, cx + 1, cy + 1);
    const float e2 = tile_tap(tile, cx + 2, cy);
    const float w2 = tile_tap(tile, cx - 2, cy);
    return (5.0f * c + 4.0f * (n + s) - (n2 + s2)
            - (nw + ne + sw + se) + 0.5f * (e2 + w2)) * 0.125f;
}

__device__ __forceinline__ float tile_rb_at_opposite(
    const float tile[12][13], int cx, int cy) {
    const float c = tile_tap(tile, cx, cy);
    const float nw = tile_tap(tile, cx - 1, cy - 1);
    const float ne = tile_tap(tile, cx + 1, cy - 1);
    const float sw = tile_tap(tile, cx - 1, cy + 1);
    const float se = tile_tap(tile, cx + 1, cy + 1);
    const float n2 = tile_tap(tile, cx, cy - 2);
    const float s2 = tile_tap(tile, cx, cy + 2);
    const float e2 = tile_tap(tile, cx + 2, cy);
    const float w2 = tile_tap(tile, cx - 2, cy);
    return (6.0f * c + 2.0f * (nw + ne + sw + se)
            - 1.5f * (n2 + s2 + e2 + w2)) * 0.125f;
}

__device__ __forceinline__ void mhc_reconstruct(
    float center, unsigned int code, unsigned int right_code,
    float g_at_rb_v, float rb_row_v, float rb_col_v, float rb_opp_v,
    float* r, float* g, float* b) {
    if (code == 1u) {
        *g = center;
        if (right_code == 0u) {
            *r = rb_row_v;
            *b = rb_col_v;
        } else {
            *b = rb_row_v;
            *r = rb_col_v;
        }
    } else if (code == 0u) {
        *r = center;
        *g = g_at_rb_v;
        *b = rb_opp_v;
    } else {
        *b = center;
        *g = g_at_rb_v;
        *r = rb_opp_v;
    }
}

// Tiled entry point. Grid: ceil(width/8) x ceil(height/8); block: 8x8 = 64.
extern "C" __global__ __launch_bounds__(64)
void demosaic_bayer_kernel(
    const float* __restrict__ bayer,
    float4* __restrict__ rgba,
    DemosaicParams params) {
    __shared__ float tile[12][13];

    const int w = (int)params.size.x;
    const int h = (int)params.size.y;
    const int x0 = (int)(blockIdx.x * blockDim.x);
    const int y0 = (int)(blockIdx.y * blockDim.y);
    const int tid = (int)(threadIdx.y * blockDim.x + threadIdx.x);

    // Cooperative 12x12 halo load. Coordinates outside the frame are resolved
    // with reflect-101 before the global load, exactly like the scalar kernel.
    for (int i = tid; i < 12 * 12; i += (int)(blockDim.x * blockDim.y)) {
        const int ty = i / 12;
        const int tx = i - ty * 12;
        const int gx = x0 + tx - 2;
        const int gy = y0 + ty - 2;
        const int sx = mirror_index(gx, w);
        const int sy = mirror_index(gy, h);
        tile[ty][tx] = bayer[(size_t)sy * (size_t)w + (size_t)sx];
    }
    __syncthreads();

    const int x = x0 + (int)threadIdx.x;
    const int y = y0 + (int)threadIdx.y;
    if (x >= w || y >= h) {
        return;
    }

    const int cx = (int)threadIdx.x + 2;
    const int cy = (int)threadIdx.y + 2;
    const unsigned int code = cfa_code((unsigned int)x, (unsigned int)y, params.pattern);
    const unsigned int right_code =
        cfa_code((unsigned int)(x + 1), (unsigned int)y, params.pattern);

    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    mhc_reconstruct(
        tile_tap(tile, cx, cy), code, right_code,
        tile_g_at_rb(tile, cx, cy),
        tile_rb_at_g_row(tile, cx, cy),
        tile_rb_at_g_col(tile, cx, cy),
        tile_rb_at_opposite(tile, cx, cy),
        &r, &g, &b);

    const size_t index = (size_t)y * (size_t)params.size.x + (size_t)x;
    rgba[index] = make_float4(r, g, b, 1.0f);
}

// Scalar reference entry point, useful for tiny frames and GPU-vs-CPU probes.
// It performs the same reflect-101 taps directly on global memory; a parity
// test should compare it with `demosaic_bayer_kernel` before trusting the tile.
extern "C" __global__ __launch_bounds__(64)
void demosaic_bayer_scalar_kernel(
    const float* __restrict__ bayer,
    float4* __restrict__ rgba,
    DemosaicParams params) {
    const int w = (int)params.size.x;
    const int h = (int)params.size.y;
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) {
        return;
    }

    const unsigned int code = cfa_code((unsigned int)x, (unsigned int)y, params.pattern);
    const unsigned int right_code =
        cfa_code((unsigned int)(x + 1), (unsigned int)y, params.pattern);

    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    mhc_reconstruct(
        plane_tap(bayer, x, y, w, h), code, right_code,
        plane_g_at_rb(bayer, x, y, w, h),
        plane_rb_at_g_row(bayer, x, y, w, h),
        plane_rb_at_g_col(bayer, x, y, w, h),
        plane_rb_at_opposite(bayer, x, y, w, h),
        &r, &g, &b);

    const size_t index = (size_t)y * (size_t)params.size.x + (size_t)x;
    rgba[index] = make_float4(r, g, b, 1.0f);
}

// ===========================================================================
// Part B — aurora_raw C1 2x2 Bayer Stage 1/2/3
// ===========================================================================
//
// This section is a 1:1 port of `cuda/raw_demosaic.cu` Part A. It keeps the
// CUDA ABI (BayerDemosaicParams, 64 B) and the CUDA `mirror_once` border rule.
// Stage 1 is re-blocked from 16x16 to 8x8 so __launch_bounds__(64) holds; the
// LDS patch shrinks from 26x26 to 18x19 (8 + 5 halo each side, odd stride).

struct BayerDemosaicParams {
    int raw_stride;
    int src_left;
    int src_top;
    int width;
    int height;
    int shift_left;
    int shift_right;
    int rgb_black;
    float red_gain;
    float blue_gain;
    float noise_floor;
    float black_pivot;
    float wb_r;
    float wb_g;
    float wb_b;
    float stage3_offset;
};

static_assert(sizeof(BayerDemosaicParams) == 64,
              "BayerDemosaicParams must stay 64 bytes");
static_assert(offsetof(BayerDemosaicParams, raw_stride) == 0,
              "BayerDemosaicParams.raw_stride must stay at offset 0");
static_assert(offsetof(BayerDemosaicParams, rgb_black) == 28,
              "BayerDemosaicParams.rgb_black must stay at offset 28");
static_assert(offsetof(BayerDemosaicParams, red_gain) == 32,
              "BayerDemosaicParams.red_gain must stay at offset 32");
static_assert(offsetof(BayerDemosaicParams, wb_r) == 48,
              "BayerDemosaicParams.wb_r must stay at offset 48");
static_assert(offsetof(BayerDemosaicParams, stage3_offset) == 60,
              "BayerDemosaicParams.stage3_offset must stay at offset 60");

__device__ __forceinline__ int stage1_predict(int word, int gain_q10, int bias) {
    return (int)(((unsigned int)(word * gain_q10)) >> 10) + bias;
}

__device__ __forceinline__ float stage1_interpolate_green(
    const unsigned short tile[18][19],
    int cy,
    int cx,
    int direction,
    float noise_floor,
    float black,
    float gain) {
    const int center = (int)tile[cy][cx];

    float weight = 0.0f;
    float numerator = 0.0f;
    float denominator = 0.0f;

    if (direction == 1 || direction == 2) {
        const bool vertical = (direction == 2);
        const int near0 = vertical ? (int)tile[cy - 1][cx] : (int)tile[cy][cx - 1];
        const int near1 = vertical ? (int)tile[cy + 1][cx] : (int)tile[cy][cx + 1];
        const int far0 = vertical ? (int)tile[cy - 2][cx] : (int)tile[cy][cx - 2];
        const int far1 = vertical ? (int)tile[cy + 2][cx] : (int)tile[cy][cx + 2];

        const int dn = abs_i(near0 - near1);

        int w_neg_int;
        int w_pos_int;
        if (vertical) {
            w_neg_int = 1 + dn
                + abs_i((int)tile[cy - 2][cx - 1] - (int)tile[cy][cx - 1])
                + abs_i((int)tile[cy - 2][cx + 1] - (int)tile[cy][cx + 1])
                + abs_i((int)tile[cy - 3][cx] - (int)tile[cy - 1][cx]);
            w_pos_int = 1 + dn
                + abs_i((int)tile[cy + 2][cx - 1] - (int)tile[cy][cx - 1])
                + abs_i((int)tile[cy + 2][cx + 1] - (int)tile[cy][cx + 1])
                + abs_i((int)tile[cy + 3][cx] - (int)tile[cy + 1][cx]);
        } else {
            w_neg_int = 1 + dn
                + abs_i((int)tile[cy - 1][cx - 2] - (int)tile[cy - 1][cx])
                + abs_i((int)tile[cy + 1][cx - 2] - (int)tile[cy + 1][cx])
                + abs_i((int)tile[cy][cx - 3] - (int)tile[cy][cx - 1]);
            w_pos_int = 1 + dn
                + abs_i((int)tile[cy - 1][cx + 2] - (int)tile[cy - 1][cx])
                + abs_i((int)tile[cy + 1][cx + 2] - (int)tile[cy + 1][cx])
                + abs_i((int)tile[cy][cx + 3] - (int)tile[cy][cx + 1]);
        }

        const float negative = (float)w_neg_int + (float)abs_i(far0 - center) * gain;
        const float positive = (float)w_pos_int + (float)abs_i(far1 - center) * gain;
        const float mid0 = (float)((far0 + center) >> 1);
        const float mid1 = (float)((far1 + center) >> 1);

        weight = positive + negative;
        numerator = (float)near0 * positive + (float)near1 * negative;
        denominator = mid1 * negative + mid0 * positive;
    } else {
        // Horizontal axis.
        const int x_near0 = (int)tile[cy][cx - 1];
        const int x_near1 = (int)tile[cy][cx + 1];
        const int x_far0 = (int)tile[cy][cx - 2];
        const int x_far1 = (int)tile[cy][cx + 2];
        const int x_dn = abs_i(x_near0 - x_near1);
        const int x_neg_int = 1 + x_dn
            + abs_i((int)tile[cy - 1][cx - 2] - (int)tile[cy - 1][cx])
            + abs_i((int)tile[cy + 1][cx - 2] - (int)tile[cy + 1][cx])
            + abs_i((int)tile[cy][cx - 3] - (int)tile[cy][cx - 1]);
        const int x_pos_int = 1 + x_dn
            + abs_i((int)tile[cy - 1][cx + 2] - (int)tile[cy - 1][cx])
            + abs_i((int)tile[cy + 1][cx + 2] - (int)tile[cy + 1][cx])
            + abs_i((int)tile[cy][cx + 3] - (int)tile[cy][cx + 1]);
        const float x_neg = (float)x_neg_int + (float)abs_i(x_far0 - center) * gain;
        const float x_pos = (float)x_pos_int + (float)abs_i(x_far1 - center) * gain;
        const float x_mid0 = (float)((x_far0 + center) >> 1);
        const float x_mid1 = (float)((x_far1 + center) >> 1);

        // Vertical axis.
        const int y_near0 = (int)tile[cy - 1][cx];
        const int y_near1 = (int)tile[cy + 1][cx];
        const int y_far0 = (int)tile[cy - 2][cx];
        const int y_far1 = (int)tile[cy + 2][cx];
        const int y_dn = abs_i(y_near0 - y_near1);
        const int y_neg_int = 1 + y_dn
            + abs_i((int)tile[cy - 2][cx - 1] - (int)tile[cy][cx - 1])
            + abs_i((int)tile[cy - 2][cx + 1] - (int)tile[cy][cx + 1])
            + abs_i((int)tile[cy - 3][cx] - (int)tile[cy - 1][cx]);
        const int y_pos_int = 1 + y_dn
            + abs_i((int)tile[cy + 2][cx - 1] - (int)tile[cy][cx - 1])
            + abs_i((int)tile[cy + 2][cx + 1] - (int)tile[cy][cx + 1])
            + abs_i((int)tile[cy + 3][cx] - (int)tile[cy + 1][cx]);
        const float y_neg = (float)y_neg_int + (float)abs_i(y_far0 - center) * gain;
        const float y_pos = (float)y_pos_int + (float)abs_i(y_far1 - center) * gain;
        const float y_mid0 = (float)((y_far0 + center) >> 1);
        const float y_mid1 = (float)((y_far1 + center) >> 1);

        const float x_pair = x_pos * x_neg;
        const float y_pair = y_pos * y_neg;
        const float left = y_pair * x_pos;
        const float right = y_pair * x_neg;
        const float up = x_pair * y_pos;
        const float down = x_pair * y_neg;

        weight = left + right + up + down;
        numerator = (float)y_near1 * down + (float)y_near0 * up
            + (float)x_near0 * left + (float)x_near1 * right;
        denominator = y_mid1 * down + y_mid0 * up + x_mid0 * left + x_mid1 * right;
    }

    const float floor_v = weight * noise_floor;
    const float black_weight = weight * black;
    const float num_c = fmaxf(floor_v, numerator + floor_v - black_weight);
    const float den_c = fmaxf(floor_v, denominator + floor_v - black_weight);
    return (num_c / den_c) * ((float)center - black + noise_floor) - noise_floor + black;
}

// Stage 1: directional green + black offset. Grid covers (width+16)x(height+16).
extern "C" __global__ __launch_bounds__(64)
void bayer_stage1_kernel(
    const unsigned short* __restrict__ raw,
    float4* __restrict__ dst_stage1,
    BayerDemosaicParams p) {
    __shared__ unsigned short tile[18][19];

    const int stage1_w = p.width + 16;
    const int stage1_h = p.height + 16;
    const int block_gx0 = (int)(blockIdx.x * blockDim.x);
    const int block_gy0 = (int)(blockIdx.y * blockDim.y);
    const int tid = (int)(threadIdx.y * blockDim.x + threadIdx.x);

    // 18x18 halo patch; the fifth halo ring is required by the direction
    // costs (offsets up to +/-4 plus the 1-pixel neighbour).
    for (int i = tid; i < 18 * 18; i += (int)(blockDim.x * blockDim.y)) {
        const int ty = i / 18;
        const int tx = i - ty * 18;
        // Active crop coordinate: gx - 8, gy - 8; tile offset -5.
        const int crop_x = block_gx0 + tx - 13;
        const int crop_y = block_gy0 + ty - 13;
        const int sx = mirror_once(crop_x, p.width);
        const int sy = mirror_once(crop_y, p.height);
        const unsigned short s14 = normalize_to_14bit(
            raw[(size_t)(p.src_top + sy) * (size_t)p.raw_stride
                + (size_t)p.src_left + (size_t)sx],
            p.shift_left,
            p.shift_right);
        tile[ty][tx] = (unsigned short)(s14 << 2);
    }
    __syncthreads();

    const int gx = block_gx0 + (int)threadIdx.x;
    const int gy = block_gy0 + (int)threadIdx.y;
    if (gx >= stage1_w || gy >= stage1_h) {
        return;
    }

    const int cx = (int)threadIdx.x + 5;
    const int cy = (int)threadIdx.y + 5;
    const bool odd_row = (gy & 1) != 0;
    const bool odd_col = (gx & 1) != 0;

    const float center_f = (float)tile[cy][cx];
    const float black_offset = -(float)p.rgb_black;

    if (odd_row != odd_col) {
        dst_stage1[(size_t)gy * (size_t)stage1_w + (size_t)gx] = make_float4(
            0.0f + black_offset,
            center_f + black_offset,
            0.0f + black_offset,
            0.0f);
        return;
    }

    const float gain = odd_row ? p.blue_gain : p.red_gain;
    const float black = p.black_pivot;

    const int center = (int)tile[cy][cx];
    const float gain_scaled = gain * 1024.0f;
    const int gain_q10 = (int)gain_scaled;
    const int bias = (int)(black - black * gain);
    const int curvature_gain = (int)(gain_scaled * 1.6f);

    const int pred_center = stage1_predict(center, gain_q10, bias);
    const int ref0 = (int)tile[cy][cx - 1] - pred_center;
    const int ref1 = (int)tile[cy][cx + 1] - pred_center;
    const int ref2 = (int)tile[cy - 1][cx] - pred_center;
    const int ref3 = (int)tile[cy + 1][cx] - pred_center;

    const unsigned int h_init =
        ((unsigned int)(abs_i((int)tile[cy][cx - 2] + (int)tile[cy][cx + 2] - 2 * center)
                       * curvature_gain) >> 10)
        + (unsigned int)abs_i((int)tile[cy - 1][cx] - (int)tile[cy - 1][cx - 2])
        + (unsigned int)abs_i((int)tile[cy - 1][cx] - (int)tile[cy - 1][cx + 2])
        + (unsigned int)abs_i((int)tile[cy + 1][cx] - (int)tile[cy + 1][cx - 2])
        + (unsigned int)abs_i((int)tile[cy + 1][cx] - (int)tile[cy + 1][cx + 2]);

    const unsigned int v_init =
        ((unsigned int)(abs_i((int)tile[cy - 2][cx] + (int)tile[cy + 2][cx] - 2 * center)
                       * curvature_gain) >> 10)
        + (unsigned int)abs_i((int)tile[cy][cx - 1] - (int)tile[cy - 2][cx - 1])
        + (unsigned int)abs_i((int)tile[cy][cx - 1] - (int)tile[cy + 2][cx - 1])
        + (unsigned int)abs_i((int)tile[cy][cx + 1] - (int)tile[cy - 2][cx + 1])
        + (unsigned int)abs_i((int)tile[cy][cx + 1] - (int)tile[cy + 2][cx + 1]);

    unsigned int c0 = h_init;
    unsigned int c1 = h_init;
    unsigned int c2 = v_init;
    unsigned int c3 = v_init;
    unsigned int c4 = h_init;
    unsigned int c5 = v_init;

    #pragma unroll
    for (int oi = 0; oi < 2; ++oi) {
        const int off = (oi == 0) ? -4 : 4;
        {
            const int target = stage1_predict((int)tile[cy][cx + off], gain_q10, bias);
            const int s0 = (int)tile[cy][cx + off - 1];
            const int s1 = (int)tile[cy][cx + off + 1];
            c0 += (unsigned int)abs_i(s0 - target - ref0);
            c1 += (unsigned int)abs_i(s1 - target - ref1);
            c4 += (unsigned int)abs_i(s0 - s1);
        }
        {
            const int target = stage1_predict((int)tile[cy + off][cx], gain_q10, bias);
            const int s0 = (int)tile[cy + off - 1][cx];
            const int s1 = (int)tile[cy + off + 1][cx];
            c2 += (unsigned int)abs_i(s0 - target - ref2);
            c3 += (unsigned int)abs_i(s1 - target - ref3);
            c5 += (unsigned int)abs_i(s0 - s1);
        }
    }

    #pragma unroll
    for (int dr = -2; dr <= 2; dr += 2) {
        #pragma unroll
        for (int dc = -2; dc <= 2; dc += 2) {
            const int target = stage1_predict((int)tile[cy + dr][cx + dc], gain_q10, bias);
            const int n0 = (int)tile[cy + dr][cx + dc - 1];
            const int n1 = (int)tile[cy + dr][cx + dc + 1];
            const int n2 = (int)tile[cy + dr - 1][cx + dc];
            const int n3 = (int)tile[cy + dr + 1][cx + dc];
            c0 += (unsigned int)abs_i(n0 - target - ref0);
            c1 += (unsigned int)abs_i(n1 - target - ref1);
            c2 += (unsigned int)abs_i(n2 - target - ref2);
            c3 += (unsigned int)abs_i(n3 - target - ref3);
            c4 += (unsigned int)abs_i(n0 - n1);
            c5 += (unsigned int)abs_i(n2 - n3);
        }
    }

    const unsigned int h_min = c0 < c1 ? c0 : c1;
    const unsigned int h_max = c0 > c1 ? c0 : c1;
    const unsigned int v_min = c2 < c3 ? c2 : c3;
    const unsigned int v_max = c2 > c3 ? c2 : c3;

    int direction = 0;
    if (h_max < v_min && c4 < c5) {
        direction = 1;
    } else if (v_max < h_min && c5 < c4) {
        direction = 2;
    }

    if (direction == 0) {
        const int left = (int)tile[cy][cx - 1];
        const int right = (int)tile[cy][cx + 1];
        const int up = (int)tile[cy - 1][cx];
        const int down = (int)tile[cy + 1][cx];
        const int curvature = abs_i(right + left - down - up) / 2;
        const int signal = right + left + down + up - (int)(black * 4.0f);
        if (curvature * curvature < signal) {
            direction = 3;
        }
    }

    if (direction == 0) {
        unsigned int e0 = 0u;
        unsigned int e1 = 0u;
        unsigned int e2 = 0u;
        unsigned int e3 = 0u;
        for (int dr = -4; dr <= 4; dr += 2) {
            for (int dc = -4; dc <= 4; dc += 2) {
                const int target = stage1_predict((int)tile[cy + dr][cx + dc], gain_q10, bias);
                e0 += (unsigned int)abs_i((int)tile[cy + dr][cx + dc - 1] - target - ref0);
                e1 += (unsigned int)abs_i((int)tile[cy + dr][cx + dc + 1] - target - ref1);
                e2 += (unsigned int)abs_i((int)tile[cy + dr - 1][cx + dc] - target - ref2);
                e3 += (unsigned int)abs_i((int)tile[cy + dr + 1][cx + dc] - target - ref3);
            }
        }
        const unsigned int eh_min = e0 < e1 ? e0 : e1;
        const unsigned int eh_max = e0 > e1 ? e0 : e1;
        const unsigned int ev_min = e2 < e3 ? e2 : e3;
        const unsigned int ev_max = e2 > e3 ? e2 : e3;
        if (eh_max < ev_min) {
            direction = 1;
        } else if (ev_max < eh_min) {
            direction = 2;
        } else {
            direction = 3;
        }
    }

    const float green = stage1_interpolate_green(
        tile, cy, cx, direction, p.noise_floor, black, gain);
    const float r = (odd_row ? 0.0f : center_f) + black_offset;
    const float g = green + black_offset;
    const float b = (odd_row ? center_f : 0.0f) + black_offset;

    dst_stage1[(size_t)gy * (size_t)stage1_w + (size_t)gx] =
        make_float4(r, g, b, 0.0f);
}

// Stage 2 helpers (the CUDA lambdas are unrolled into plain device functions).
__device__ __forceinline__ float s1_green(
    const float4* __restrict__ p, int stride, int r, int c) {
    return p[(size_t)r * (size_t)stride + (size_t)c].y;
}

__device__ __forceinline__ float s1_primary(
    const float4* __restrict__ p, int stride, int r, int c, bool odd_row) {
    const float4 px = p[(size_t)r * (size_t)stride + (size_t)c];
    return odd_row ? px.z : px.x;
}

__device__ __forceinline__ float s1_opposite(
    const float4* __restrict__ p, int stride, int r, int c, bool odd_row) {
    const float4 px = p[(size_t)r * (size_t)stride + (size_t)c];
    return odd_row ? px.x : px.z;
}

// Stage 2: 5x5 green refinement on R/B sites + Stage 3 white-balance scale.
extern "C" __global__ __launch_bounds__(64)
void bayer_stage2_scale_kernel(
    const float4* __restrict__ src_stage1,
    float4* __restrict__ dst_stage2,
    BayerDemosaicParams p) {
    const int stage2_w = p.width + 12;
    const int stage2_h = p.height + 12;
    const int gx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int gy = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (gx >= stage2_w || gy >= stage2_h) {
        return;
    }

    const int s1_stride = p.width + 16;
    const int sx = gx + 2;
    const int sy = gy + 2;

    float4 pixel = src_stage1[(size_t)sy * (size_t)s1_stride + (size_t)sx];
    const bool odd_row = (gy & 1) != 0;
    const bool odd_col = (gx & 1) != 0;

    if (odd_row == odd_col) {
        const float center = pixel.y;
        const float up = s1_green(src_stage1, s1_stride, sy - 1, sx);
        const float down = s1_green(src_stage1, s1_stride, sy + 1, sx);
        const float left = s1_green(src_stage1, s1_stride, sy, sx - 1);
        const float right = s1_green(src_stage1, s1_stride, sy, sx + 1);
        const float ul = s1_green(src_stage1, s1_stride, sy - 1, sx - 1);
        const float ur = s1_green(src_stage1, s1_stride, sy - 1, sx + 1);
        const float dl = s1_green(src_stage1, s1_stride, sy + 1, sx - 1);
        const float dr = s1_green(src_stage1, s1_stride, sy + 1, sx + 1);
        const float uul = s1_green(src_stage1, s1_stride, sy - 2, sx - 1);
        const float uur = s1_green(src_stage1, s1_stride, sy - 2, sx + 1);
        const float ddl = s1_green(src_stage1, s1_stride, sy + 2, sx - 1);
        const float ddr = s1_green(src_stage1, s1_stride, sy + 2, sx + 1);
        const float ull = s1_green(src_stage1, s1_stride, sy - 1, sx - 2);
        const float urr = s1_green(src_stage1, s1_stride, sy - 1, sx + 2);
        const float dll = s1_green(src_stage1, s1_stride, sy + 1, sx - 2);
        const float drr = s1_green(src_stage1, s1_stride, sy + 1, sx + 2);

        const float chroma = odd_row ? pixel.z : pixel.x;
        const float vertical = fabsf(down - center) + fabsf(up - center);
        const float horizontal = fabsf(right - center) + fabsf(left - center);

        const float diagonal_back =
            fabsf(s1_primary(src_stage1, s1_stride, sy + 2, sx - 2, odd_row) - chroma)
            + fabsf(s1_primary(src_stage1, s1_stride, sy - 2, sx + 2, odd_row) - chroma)
            + fabsf(s1_opposite(src_stage1, s1_stride, sy + 1, sx - 1, odd_row)
                    - s1_opposite(src_stage1, s1_stride, sy - 1, sx + 1, odd_row))
            + fabsf(up - left) + fabsf(down - right);
        const float diagonal_slash =
            fabsf(s1_primary(src_stage1, s1_stride, sy + 2, sx + 2, odd_row) - chroma)
            + fabsf(s1_primary(src_stage1, s1_stride, sy - 2, sx - 2, odd_row) - chroma)
            + fabsf(s1_opposite(src_stage1, s1_stride, sy - 1, sx - 1, odd_row)
                    - s1_opposite(src_stage1, s1_stride, sy + 1, sx + 1, odd_row))
            + fabsf(up - right) + fabsf(down - left);

        const float g0 = diagonal_back;
        const float g1 = diagonal_slash;
        const float g2 = fabsf(ddl - center) + fabsf(uur - center)
            + fabsf(up - dl) + fabsf(down - ur);
        const float g3 = fabsf(dll - center) + fabsf(urr - center)
            + fabsf(left - ur) + fabsf(right - dl);
        const float g4 = fabsf(ddr - center) + fabsf(uul - center)
            + fabsf(down - ul) + fabsf(up - dr);
        const float g5 = fabsf(drr - center) + fabsf(ull - center)
            + fabsf(right - ul) + fabsf(left - dr);

        const float axial = fminf(vertical, horizontal);
        float minimum = axial;
        minimum = fminf(minimum, g0);
        minimum = fminf(minimum, g1);
        minimum = fminf(minimum, g2);
        minimum = fminf(minimum, g3);
        minimum = fminf(minimum, g4);
        minimum = fminf(minimum, g5);

        if (!(axial <= minimum)) {
            // 1.0f / 3.0f rounds to 0x3eaaaaab, the bit pattern the CUDA
            // kernel spells with __int_as_float.
            const float one_third = 1.0f / 3.0f;
            const float axial_average = (vertical < horizontal)
                ? (((center + up) + down) * one_third)
                : (((center + left) + right) * one_third);

            float cand;
            if (g5 <= minimum) {
                cand = ((center + ull) + drr) * one_third;
            } else if (g4 <= minimum) {
                cand = ((center + uul) + ddr) * one_third;
            } else if (g3 <= minimum) {
                cand = ((dll + center) + urr) * one_third;
            } else if (g2 <= minimum) {
                cand = ((ddl + center) + uur) * one_third;
            } else if (g1 <= minimum) {
                cand = ((2.0f * center + ul) + dr) * 0.25f;
            } else {
                cand = ((2.0f * center + ur) + dl) * 0.25f;
            }
            pixel.y = (cand + axial_average) * 0.5f;
        }
    }

    dst_stage2[(size_t)gy * (size_t)stage2_w + (size_t)gx] = make_float4(
        pixel.x * p.wb_r,
        pixel.y * p.wb_g,
        pixel.z * p.wb_b,
        0.0f);
}

__device__ __forceinline__ float chroma_cost(float color, float green, bool enabled) {
    if (enabled) {
        const float denom = fmaxf((color + green) + 1.0f, 1.0f);
        return fabsf(color - green) * (1.0f / denom) + 0.03f;
    }
    return 1.0f;
}

// Stage 3a: diagonal R/B reconstruction on B/R sites (in-place).
extern "C" __global__ __launch_bounds__(64)
void bayer_stage3_diagonal_kernel(
    float4* __restrict__ buf_stage2,
    BayerDemosaicParams p) {
    const int diag_w = p.width + 8;
    const int diag_h = p.height + 8;
    const int gx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int gy = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (gx >= diag_w || gy >= diag_h) {
        return;
    }

    const int row = gy + 2;
    const int col = gx + 2;
    const int parity = row & 1;
    if ((col & 1) != parity) {
        return;
    }

    const int stride = p.width + 12;
    const float4 ul = buf_stage2[(size_t)(row - 1) * (size_t)stride + (size_t)(col - 1)];
    const float4 ur = buf_stage2[(size_t)(row - 1) * (size_t)stride + (size_t)(col + 1)];
    const float4 dl = buf_stage2[(size_t)(row + 1) * (size_t)stride + (size_t)(col - 1)];
    const float4 dr = buf_stage2[(size_t)(row + 1) * (size_t)stride + (size_t)(col + 1)];
    const float4 ctr = buf_stage2[(size_t)row * (size_t)stride + (size_t)col];

    // parity == 0 (R site): interpolate B (.z), guide is R (.x).
    // parity == 1 (B site): interpolate R (.x), guide is B (.z).
    const float pul = (parity == 0) ? ul.z : ul.x;
    const float pur = (parity == 0) ? ur.z : ur.x;
    const float pdl = (parity == 0) ? dl.z : dl.x;
    const float pdr = (parity == 0) ? dr.z : dr.x;

    const float gul = ul.y;
    const float gur = ur.y;
    const float gdl = dl.y;
    const float gdr = dr.y;

    const bool selected = fabsf(pul - pdr) < fabsf(pdl - pur);
    const bool enabled = ((pdr + pdl) + (pur + pul)) * 0.75f < (gdr + gdl) + (gur + gul);

    const float center_g = ctr.y;
    const float guide_center = (parity == 0) ? ctr.x : ctr.z;

    float c_first;
    float c_second;
    float g_first;
    float g_second;
    float gf_first;
    float gf_second;

    if (selected) {
        c_first = pul;
        c_second = pdr;
        g_first = gul;
        g_second = gdr;
        const float4 far0 = buf_stage2[(size_t)(row - 2) * (size_t)stride + (size_t)(col - 2)];
        const float4 far3 = buf_stage2[(size_t)(row + 2) * (size_t)stride + (size_t)(col + 2)];
        gf_first = (parity == 0) ? far0.x : far0.z;
        gf_second = (parity == 0) ? far3.x : far3.z;
    } else {
        c_first = pdl;
        c_second = pur;
        g_first = gdl;
        g_second = gur;
        const float4 far2 = buf_stage2[(size_t)(row + 2) * (size_t)stride + (size_t)(col - 2)];
        const float4 far1 = buf_stage2[(size_t)(row - 2) * (size_t)stride + (size_t)(col + 2)];
        gf_first = (parity == 0) ? far2.x : far2.z;
        gf_second = (parity == 0) ? far1.x : far1.z;
    }

    const float norm_first = fabsf(gf_first - guide_center)
        + (fabsf(g_first - center_g) + 1.0f);
    const float norm_second = fabsf(gf_second - guide_center)
        + (fabsf(g_second - center_g) + 1.0f);
    const float first_cost = chroma_cost(c_first, g_first, enabled) * norm_first;
    const float second_cost = chroma_cost(c_second, g_second, enabled) * norm_second;

    const float offset = p.stage3_offset;
    const float floor_v = (second_cost + first_cost) * offset;
    const float denominator = (g_second * first_cost + second_cost * g_first) + floor_v;
    const float numerator = (c_second * first_cost + second_cost * c_first) + floor_v;
    const float output = ((1.0f / fmaxf(denominator, floor_v)) * numerator)
        * (offset + center_g) - offset;

    if (parity == 0) {
        buf_stage2[(size_t)row * (size_t)stride + (size_t)col].z = output;
    } else {
        buf_stage2[(size_t)row * (size_t)stride + (size_t)col].x = output;
    }
}

__device__ __forceinline__ float cross_channel_eval(
    const float4* __restrict__ buf,
    int stride,
    int row,
    int col,
    const float4& ctr,
    float gu,
    float gd,
    float gl,
    float gr,
    float green_sum,
    float offset,
    bool red_channel) {
    const float4 u = buf[(size_t)(row - 1) * (size_t)stride + (size_t)col];
    const float4 d = buf[(size_t)(row + 1) * (size_t)stride + (size_t)col];
    const float4 l = buf[(size_t)row * (size_t)stride + (size_t)(col - 1)];
    const float4 r = buf[(size_t)row * (size_t)stride + (size_t)(col + 1)];

    const float pu = red_channel ? u.x : u.z;
    const float pd = red_channel ? d.x : d.z;
    const float pl = red_channel ? l.x : l.z;
    const float pr = red_channel ? r.x : r.z;

    const float gu2 = buf[(size_t)(row - 2) * (size_t)stride + (size_t)col].y;
    const float gd2 = buf[(size_t)(row + 2) * (size_t)stride + (size_t)col].y;
    const float gl2 = buf[(size_t)row * (size_t)stride + (size_t)(col - 2)].y;
    const float gr2 = buf[(size_t)row * (size_t)stride + (size_t)(col + 2)].y;

    const float vertical = fabsf(gu - gd) + 1.0f;
    const float horizontal = fabsf(gr - gl) + 1.0f;

    const float norm_u = fabsf(gu2 - ctr.y) + vertical;
    const float norm_d = fabsf(gd2 - ctr.y) + vertical;
    const float norm_l = fabsf(gl2 - ctr.y) + horizontal;
    const float norm_r = fabsf(gr2 - ctr.y) + horizontal;

    const bool enabled = ((pr + pl) + (pd + pu)) * 0.75f < green_sum;
    const float cu = chroma_cost(pu, gu, enabled) * norm_u;
    const float cd = chroma_cost(pd, gd, enabled) * norm_d;
    const float cl = chroma_cost(pl, gl, enabled) * norm_l;
    const float cr = chroma_cost(pr, gr, enabled) * norm_r;
    const float wu = cd * (cl * cr);
    const float wd = cu * (cl * cr);
    const float wl = cr * (cd * cu);
    const float wr = cl * (cd * cu);
    const float floor_v = ((wl + wr) + (wd + wu)) * offset;
    const float numerator = ((wd * pd + wu * pu) + floor_v) + (wr * pr + wl * pl);
    const float denominator = ((gu * wu + wd * gd) + floor_v) + (wr * gr + wl * gl);
    return ((1.0f / fmaxf(denominator, floor_v)) * numerator) * (ctr.y + offset) - offset;
}

// Stage 3b: cross R/B reconstruction on G sites + pack to [f32; 3].
extern "C" __global__ __launch_bounds__(64)
void bayer_stage3_green_pack_kernel(
    const float4* __restrict__ buf_stage2,
    float* __restrict__ dst_rgb3,
    BayerDemosaicParams p) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= p.width || y >= p.height) {
        return;
    }

    const int stride = p.width + 12;
    const int row = y + 6;
    const int col = x + 6;
    const float4 ctr = buf_stage2[(size_t)row * (size_t)stride + (size_t)col];
    const size_t out_base = ((size_t)y * (size_t)p.width + (size_t)x) * 3u;

    if ((x & 1) == (y & 1)) {
        dst_rgb3[out_base] = ctr.x;
        dst_rgb3[out_base + 1] = ctr.y;
        dst_rgb3[out_base + 2] = ctr.z;
        return;
    }

    const float gu = buf_stage2[(size_t)(row - 1) * (size_t)stride + (size_t)col].y;
    const float gd = buf_stage2[(size_t)(row + 1) * (size_t)stride + (size_t)col].y;
    const float gl = buf_stage2[(size_t)row * (size_t)stride + (size_t)(col - 1)].y;
    const float gr = buf_stage2[(size_t)row * (size_t)stride + (size_t)(col + 1)].y;
    const float green_sum = (gu + gd) + (gr + gl);

    const float out_r = cross_channel_eval(
        buf_stage2, stride, row, col, ctr, gu, gd, gl, gr,
        green_sum, p.stage3_offset, true);
    const float out_b = cross_channel_eval(
        buf_stage2, stride, row, col, ctr, gu, gd, gl, gr,
        green_sum, p.stage3_offset, false);

    dst_rgb3[out_base] = out_r;
    dst_rgb3[out_base + 1] = ctr.y;
    dst_rgb3[out_base + 2] = out_b;
}

// ===========================================================================
// Part C — Fujifilm X-Trans 6x6 CFA
// ===========================================================================
//
// 1:1 port of `cuda/raw_demosaic.cu` Part B. The 6x6 CFA is not expressible as
// a 2x2 phase; never route X-Trans photosites through Part A.

struct XTransDemosaicParams {
    int raw_stride;
    int left;
    int top;
    int width;
    int height;
    int shift_left;
    int shift_right;
    float black;
    float wb_r;
    float wb_g;
    float wb_b;
};

static_assert(sizeof(XTransDemosaicParams) == 44,
              "XTransDemosaicParams must stay 44 bytes");
static_assert(offsetof(XTransDemosaicParams, raw_stride) == 0,
              "XTransDemosaicParams.raw_stride must stay at offset 0");
static_assert(offsetof(XTransDemosaicParams, black) == 28,
              "XTransDemosaicParams.black must stay at offset 28");
static_assert(offsetof(XTransDemosaicParams, wb_r) == 32,
              "XTransDemosaicParams.wb_r must stay at offset 32");
static_assert(offsetof(XTransDemosaicParams, wb_b) == 40,
              "XTransDemosaicParams.wb_b must stay at offset 40");

__device__ __constant__ unsigned char kXTransLut[36] = {
    1, 2, 1, 1, 0, 1,
    0, 1, 0, 2, 1, 2,
    1, 2, 1, 1, 0, 1,
    1, 0, 1, 1, 2, 1,
    2, 1, 2, 0, 1, 0,
    1, 0, 1, 1, 2, 1
};

__device__ __forceinline__ int xtrans_color(int x, int y) {
    // Standard Fujifilm X-Trans 6x6 pattern (0=R, 1=G, 2=B).
    return (int)kXTransLut[(y % 6) * 6 + (x % 6)];
}

__device__ __forceinline__ float xtrans_at(
    const float* __restrict__ plane, int w, int h, int sx, int sy) {
    return plane[(size_t)clamp_i(sy, 0, h - 1) * (size_t)w
                 + (size_t)clamp_i(sx, 0, w - 1)];
}

// X-Trans Stage 0: black subtraction + 14->16 bit scale + WB + clamp 65535.
extern "C" __global__ __launch_bounds__(64)
void xtrans_normalize_kernel(
    const unsigned short* __restrict__ raw,
    float* __restrict__ dst_plane,
    XTransDemosaicParams p) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= p.width || y >= p.height) {
        return;
    }

    const unsigned short s14 = normalize_to_14bit(
        raw[(size_t)(p.top + y) * (size_t)p.raw_stride + (size_t)p.left + (size_t)x],
        p.shift_left,
        p.shift_right);
    const int c = xtrans_color(x, y);
    const float wb = (c == 0) ? p.wb_r : ((c == 1) ? p.wb_g : p.wb_b);
    const float v = fmaxf((float)s14 - p.black, 0.0f) * 4.0f * wb;
    dst_plane[(size_t)y * (size_t)p.width + (size_t)x] = fminf(v, 65535.0f);
}

// X-Trans Stage 1: directional green interpolation on non-G sites.
extern "C" __global__ __launch_bounds__(64)
void xtrans_green_interp_kernel(
    const float* __restrict__ plane,
    float* __restrict__ dst_green,
    int width,
    int height) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= width || y >= height) {
        return;
    }

    const size_t idx = (size_t)y * (size_t)width + (size_t)x;
    if (xtrans_color(x, y) == 1) {
        dst_green[idx] = plane[idx];
        return;
    }

    const int max_x = width - 1;
    const int max_y = height - 1;

    float sum_h = 0.0f;
    float cnt_h = 0.0f;
    float sum_v = 0.0f;
    float cnt_v = 0.0f;
    float sum_d1 = 0.0f;
    float cnt_d1 = 0.0f;
    float sum_d2 = 0.0f;
    float cnt_d2 = 0.0f;

    #pragma unroll
    for (int di = 0; di < 2; ++di) {
        const int d = (di == 0) ? -1 : 1;
        const int nx = clamp_i(x + d, 0, max_x);
        const int ny = clamp_i(y + d, 0, max_y);
        if (xtrans_color(nx, y) == 1) {
            sum_h += plane[(size_t)y * (size_t)width + (size_t)nx];
            cnt_h += 1.0f;
        }
        if (xtrans_color(x, ny) == 1) {
            sum_v += plane[(size_t)ny * (size_t)width + (size_t)x];
            cnt_v += 1.0f;
        }
        if (xtrans_color(nx, ny) == 1) {
            sum_d1 += plane[(size_t)ny * (size_t)width + (size_t)nx];
            cnt_d1 += 1.0f;
        }
        const int ny2 = clamp_i(y - d, 0, max_y);
        if (xtrans_color(nx, ny2) == 1) {
            sum_d2 += plane[(size_t)ny2 * (size_t)width + (size_t)nx];
            cnt_d2 += 1.0f;
        }
    }

    const float gh = fabsf(xtrans_at(plane, width, height, x - 1, y)
                           - xtrans_at(plane, width, height, x + 1, y)) + 1.0f;
    const float gv = fabsf(xtrans_at(plane, width, height, x, y - 1)
                           - xtrans_at(plane, width, height, x, y + 1)) + 1.0f;
    const float gd1 = fabsf(xtrans_at(plane, width, height, x - 1, y - 1)
                            - xtrans_at(plane, width, height, x + 1, y + 1)) + 1.0f;
    const float gd2 = fabsf(xtrans_at(plane, width, height, x - 1, y + 1)
                            - xtrans_at(plane, width, height, x + 1, y - 1)) + 1.0f;

    float num = 0.0f;
    float den = 0.0f;
    if (cnt_h > 0.0f) {
        const float w = 1.0f / gh;
        num += (sum_h / cnt_h) * w;
        den += w;
    }
    if (cnt_v > 0.0f) {
        const float w = 1.0f / gv;
        num += (sum_v / cnt_v) * w;
        den += w;
    }
    if (cnt_d1 > 0.0f) {
        const float w = 0.8f / gd1;
        num += (sum_d1 / cnt_d1) * w;
        den += w;
    }
    if (cnt_d2 > 0.0f) {
        const float w = 0.8f / gd2;
        num += (sum_d2 / cnt_d2) * w;
        den += w;
    }

    dst_green[idx] = (den > 0.0f) ? (num / den) : plane[idx];
}

// X-Trans Stage 2: 3x3 cross min/max clamp on interpolated G sites.
extern "C" __global__ __launch_bounds__(64)
void xtrans_fix_green_kernel(
    const float* __restrict__ green,
    float* __restrict__ dst_green_fixed,
    int width,
    int height) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= width || y >= height) {
        return;
    }

    const size_t idx = (size_t)y * (size_t)width + (size_t)x;
    const float c = green[idx];
    if (xtrans_color(x, y) == 1) {
        dst_green_fixed[idx] = c;
        return;
    }

    const int max_x = width - 1;
    const int max_y = height - 1;
    const float n0 = green[(size_t)y * (size_t)width + (size_t)clamp_i(x - 1, 0, max_x)];
    const float n1 = green[(size_t)y * (size_t)width + (size_t)clamp_i(x + 1, 0, max_x)];
    const float n2 = green[(size_t)clamp_i(y - 1, 0, max_y) * (size_t)width + (size_t)x];
    const float n3 = green[(size_t)clamp_i(y + 1, 0, max_y) * (size_t)width + (size_t)x];
    const float lo = fminf(fminf(n0, n1), fminf(n2, n3));
    const float hi = fmaxf(fmaxf(n0, n1), fmaxf(n2, n3));
    dst_green_fixed[idx] = fminf(fmaxf(c, lo), hi);
}

// X-Trans Stage 3: 5x5 R-G / B-G chroma rebuild + pack [f32; 3].
extern "C" __global__ __launch_bounds__(64)
void xtrans_chroma_rebuild_kernel(
    const float* __restrict__ plane,
    const float* __restrict__ green_fixed,
    float* __restrict__ dst_rgb3,
    int width,
    int height) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= width || y >= height) {
        return;
    }

    const size_t idx = (size_t)y * (size_t)width + (size_t)x;
    const int max_x = width - 1;
    const int max_y = height - 1;
    const float g = green_fixed[idx];

    float sum_rg = 0.0f;
    float wt_r = 0.0f;
    float sum_bg = 0.0f;
    float wt_b = 0.0f;

    #pragma unroll
    for (int dy = -2; dy <= 2; ++dy) {
        const int ny = clamp_i(y + dy, 0, max_y);
        const size_t row_base = (size_t)ny * (size_t)width;
        #pragma unroll
        for (int dx = -2; dx <= 2; ++dx) {
            const int nx = clamp_i(x + dx, 0, max_x);
            const int c = xtrans_color(nx, ny);
            if (c == 1) {
                continue;
            }
            const float dist2 = (float)(dx * dx + dy * dy);
            const float w = 1.0f / (1.0f + dist2);
            const float diff = plane[row_base + (size_t)nx]
                - green_fixed[row_base + (size_t)nx];
            if (c == 0) {
                sum_rg += diff * w;
                wt_r += w;
            } else {
                sum_bg += diff * w;
                wt_b += w;
            }
        }
    }

    const int self_c = xtrans_color(x, y);
    float r;
    if (self_c == 0) {
        r = plane[idx];
    } else if (wt_r > 0.0f) {
        r = fminf(fmaxf(g + sum_rg / wt_r, 0.0f), 65535.0f);
    } else {
        r = g;
    }

    float b;
    if (self_c == 2) {
        b = plane[idx];
    } else if (wt_b > 0.0f) {
        b = fminf(fmaxf(g + sum_bg / wt_b, 0.0f), 65535.0f);
    } else {
        b = g;
    }

    const size_t out_base = idx * 3u;
    dst_rgb3[out_base] = r;
    dst_rgb3[out_base + 1] = fminf(fmaxf(g, 0.0f), 65535.0f);
    dst_rgb3[out_base + 2] = b;
}

// End of raw_demosaic.hip — IMPLEMENTED, uncompiled without a local HIP SDK.
