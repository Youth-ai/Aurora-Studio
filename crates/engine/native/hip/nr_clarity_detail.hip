// Aurora Studio — AMD HIP noise-reduction, clarity and detail kernels.
//
// STATUS: IMPLEMENTED (uncompiled without local HIP SDK/ROCm)
//
// Source only: not compiled by hipcc, not loaded by hipModuleLoadData, not run
// on an AMD device. No DeviceOk / PerfOk / parity claim is made here.
//
// Twins of:
//   crates/engine/native/wgsl/detail_histogram.wgsl  (cross-platform detail)
//   crates/engine/native/cuda/nr_gpu.cu              (display-sRGB NR)
//   crates/engine/native/cuda/clarity_gpu.cu         (clarity / structure)
//   crates/engine/native/cuda/detail_gpu.cu          (8-bit detail / lens)
//
// ABI:
//   DetailParams is exactly 16 bytes (DETAIL_UNIFORM_BYTES = 16 in
//   gpu_crossplatform.rs): uint2 size at 0..7, float amount at 8, float pad at
//   12. The three `detail_*` entry points use it. The production NR / clarity
//   / detail entries below keep the CUDA scalar-argument ABI they were
//   defined with, because those host call sites pass plain w/h/strength
//   arguments rather than a uniform block.
//
// Build sketch:
//   hipcc -O3 -std=c++17 -fno-fast-math -ffp-contract=off \
//         --offload-arch=gfx1100 --offload-arch=gfx1030 --offload-arch=gfx90a \
//         -c nr_clarity_detail.hip -o nr_clarity_detail.o
//
// ---------------------------------------------------------------------------
// AMD execution notes
// ---------------------------------------------------------------------------
//   * __launch_bounds__(64) everywhere: 64 threads = two wave32 wavefronts on
//     RDNA or one wave64 wavefront on GCN/CDNA.
//   * Stencils are LDS-tiled with an explicit halo. The horizontal blur uses an
//     8x12 patch padded to [8][13] (52 B rows), the vertical blur a 12x8 patch
//     padded to [12][9] (36 B rows). Both strides are coprime with the 32 LDS
//     banks, so a column-wise wavefront access rotates through all banks; a
//     power-of-two stride would serialise 32-way on the same bank.
//   * The 5x5 box/gaussian reads that are not tiled stay row-major with
//     clamp-to-edge, so a wavefront's 32 lanes still touch contiguous 128-byte
//     sectors.
//   * APU zero-copy: the u8 frames are read and written once; mapped host
//     memory (`hipHostMallocMapped` / `hipHostRegisterMapped`) avoids the VRAM
//     staging copy, but every kernel writes only its own pixel, so no
//     cross-device read-after-write hazard is introduced.
//   * dGPU: pad the RGBA8 row pitch to a multiple of 64 uchar4 (256 B) and the
//     f32 planes to a multiple of 64 floats (256 B); this keeps every
//     wavefront on whole L2 sectors and makes the 5-tap rows aligned.
//
// ---------------------------------------------------------------------------
// Precision contract
// ---------------------------------------------------------------------------
// `#pragma clang fp contract(off)` + `-ffp-contract=off` + `-fno-fast-math`.
// No fmaf()/__fmaf_rn() call exists here. The CUDA twins are built with
// `-fmad=false`; the CPU references are `mock/detail.rs`, `mock/clarity.rs`,
// the NR stage and `detail_histogram_cpu_ref` in gpu_crossplatform.rs.
//
// Border rules:
//   * `detail_*` and the CUDA detail/clarity kernels use clamp-to-edge, as the
//     CPU references do.
//   * `nr_luma_pad_kernel` builds a replicated 1-pixel border plane.
//   * No reflect-101 border is used in this file; reflect-101 belongs to the
//     demosaic stage.

#include <hip/hip_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__HIPCC__) && defined(__FAST_MATH__)
#error "Aurora HIP kernels require -fno-fast-math"
#endif

#pragma clang fp contract(off)

// ===========================================================================
// Common helpers
// ===========================================================================

__device__ __forceinline__ int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ int mini(int a, int b) {
    return a < b ? a : b;
}

__device__ __forceinline__ int maxi(int a, int b) {
    return a > b ? a : b;
}

__device__ __forceinline__ float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// The CUDA twins spell the same helper `clampi`.
__device__ __forceinline__ int clampi(int v, int lo, int hi) {
    return clamp_i(v, lo, hi);
}

__device__ __forceinline__ float luma601f(float r, float g, float b) {
    return 0.299f * r + 0.587f * g + 0.114f * b;
}

// ===========================================================================
// Part A — cross-platform detail + histogram (16-byte DetailParams)
// ===========================================================================

struct DetailParams {
    uint2 size;      // width, height
    float amount;    // sharpen gain; 0 disables the boost
    float pad;       // reserved, never read
};

static_assert(sizeof(DetailParams) == 16,
              "DetailParams must stay 16 bytes");
static_assert(offsetof(DetailParams, size) == 0,
              "DetailParams.size must stay at offset 0");
static_assert(offsetof(DetailParams, amount) == 8,
              "DetailParams.amount must stay at offset 8");
static_assert(offsetof(DetailParams, pad) == 12,
              "DetailParams.pad must stay at offset 12");

__device__ __forceinline__ unsigned int unpack_r(unsigned int px) {
    return px & 0xffu;
}

__device__ __forceinline__ unsigned int unpack_g(unsigned int px) {
    return (px >> 8u) & 0xffu;
}

__device__ __forceinline__ unsigned int unpack_b(unsigned int px) {
    return (px >> 16u) & 0xffu;
}

__device__ __forceinline__ unsigned int unpack_a(unsigned int px) {
    return (px >> 24u) & 0xffu;
}

__device__ __forceinline__ float luma_of_px(unsigned int px) {
    return 0.2126f * (float)unpack_r(px)
        + 0.7152f * (float)unpack_g(px)
        + 0.0722f * (float)unpack_b(px);
}

__device__ __forceinline__ unsigned int quantize_u8_detail(float v) {
    return (unsigned int)clampf(roundf(v), 0.0f, 255.0f);
}

// Horizontal 5-tap gaussian [1 4 6 4 1]/16 with clamp-to-edge.
// 8x8 block; LDS patch is 8 rows x 12 columns, padded to [8][13].
extern "C" __global__ __launch_bounds__(64)
void detail_blur_h_kernel(
    const unsigned int* __restrict__ src,
    float* __restrict__ luma_h,
    DetailParams params) {
    __shared__ float tile[8][13];

    const int w = (int)params.size.x;
    const int h = (int)params.size.y;
    const int x0 = (int)(blockIdx.x * blockDim.x);
    const int y0 = (int)(blockIdx.y * blockDim.y);
    const int tid = (int)(threadIdx.y * blockDim.x + threadIdx.x);

    for (int i = tid; i < 8 * 12; i += (int)(blockDim.x * blockDim.y)) {
        const int ty = i / 12;
        const int tx = i - ty * 12;
        const int gx = clamp_i(x0 + tx - 2, 0, w - 1);
        const int gy = clamp_i(y0 + ty, 0, h - 1);
        tile[ty][tx] = luma_of_px(src[(size_t)gy * (size_t)w + (size_t)gx]);
    }
    __syncthreads();

    const int x = x0 + (int)threadIdx.x;
    const int y = y0 + (int)threadIdx.y;
    if (x >= w || y >= h) {
        return;
    }

    const int tx = (int)threadIdx.x;
    const int ty = (int)threadIdx.y;
    float acc = 0.0f;
    acc = acc + 1.0f * tile[ty][tx + 0];
    acc = acc + 4.0f * tile[ty][tx + 1];
    acc = acc + 6.0f * tile[ty][tx + 2];
    acc = acc + 4.0f * tile[ty][tx + 3];
    acc = acc + 1.0f * tile[ty][tx + 4];
    luma_h[(size_t)y * (size_t)w + (size_t)x] = acc * 0.0625f;
}

// Vertical 5-tap gaussian with clamp-to-edge.
// 8x8 block; LDS patch is 12 rows x 8 columns, padded to [12][9].
extern "C" __global__ __launch_bounds__(64)
void detail_blur_v_kernel(
    const float* __restrict__ luma_h,
    float* __restrict__ luma_v,
    DetailParams params) {
    __shared__ float tile[12][9];

    const int w = (int)params.size.x;
    const int h = (int)params.size.y;
    const int x0 = (int)(blockIdx.x * blockDim.x);
    const int y0 = (int)(blockIdx.y * blockDim.y);
    const int tid = (int)(threadIdx.y * blockDim.x + threadIdx.x);

    for (int i = tid; i < 12 * 8; i += (int)(blockDim.x * blockDim.y)) {
        const int ty = i / 8;
        const int tx = i - ty * 8;
        const int gx = clamp_i(x0 + tx, 0, w - 1);
        const int gy = clamp_i(y0 + ty - 2, 0, h - 1);
        tile[ty][tx] = luma_h[(size_t)gy * (size_t)w + (size_t)gx];
    }
    __syncthreads();

    const int x = x0 + (int)threadIdx.x;
    const int y = y0 + (int)threadIdx.y;
    if (x >= w || y >= h) {
        return;
    }

    const int tx = (int)threadIdx.x;
    const int ty = (int)threadIdx.y;
    float acc = 0.0f;
    acc = acc + 1.0f * tile[ty + 0][tx];
    acc = acc + 4.0f * tile[ty + 1][tx];
    acc = acc + 6.0f * tile[ty + 2][tx];
    acc = acc + 4.0f * tile[ty + 3][tx];
    acc = acc + 1.0f * tile[ty + 4][tx];
    luma_v[(size_t)y * (size_t)w + (size_t)x] = acc * 0.0625f;
}

// Sharpen + 1024-bin R/G/B/luma histogram. Flat 1-D dispatch; one workgroup
// of 64 threads covers 64 consecutive pixels.
// Histogram layout: [0,256) red, [256,512) green, [512,768) blue,
// [768,1024) truncated BT.709 luma of the *output* bytes.
extern "C" __global__ __launch_bounds__(64)
void detail_sharpen_hist_kernel(
    const unsigned int* __restrict__ src,
    const float* __restrict__ luma_v,
    unsigned int* __restrict__ out,
    unsigned int* __restrict__ hist,
    DetailParams params,
    unsigned int count) {
    __shared__ unsigned int bins[1024];

    const int tid = (int)threadIdx.x;
    const int block_threads = (int)blockDim.x;
    for (int i = tid; i < 1024; i += block_threads) {
        bins[i] = 0u;
    }
    __syncthreads();

    const unsigned int index =
        (unsigned int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count) {
        const unsigned int px = src[index];
        const float current = luma_of_px(px);
        const float goal_luma = clampf(
            current + (current - luma_v[index]) * params.amount, 0.0f, 255.0f);
        unsigned int r = unpack_r(px);
        unsigned int g = unpack_g(px);
        unsigned int b = unpack_b(px);
        // Same dead band as mock/detail.rs: a change under 1/20 of a code is
        // not written back.
        if (fabsf(goal_luma - current) >= 0.05f) {
            float f = 1.0f;
            if (current > 1.0f) {
                f = goal_luma / current;
            }
            r = quantize_u8_detail((float)r * f);
            g = quantize_u8_detail((float)g * f);
            b = quantize_u8_detail((float)b * f);
        }
        out[index] = r | (g << 8u) | (b << 16u) | (unpack_a(px) << 24u);

        atomicAdd(&bins[r], 1u);
        atomicAdd(&bins[256u + g], 1u);
        atomicAdd(&bins[512u + b], 1u);
        const unsigned int luma_bin = (unsigned int)clampf(
            0.2126f * (float)r + 0.7152f * (float)g + 0.0722f * (float)b,
            0.0f, 255.0f);
        atomicAdd(&bins[768u + luma_bin], 1u);
    }

    __syncthreads();
    for (int j = tid; j < 1024; j += block_threads) {
        const unsigned int value = bins[j];
        if (value != 0u) {
            atomicAdd(&hist[j], value);
        }
    }
}

// ===========================================================================
// Part B — display-sRGB noise reduction (port of cuda/nr_gpu.cu)
// ===========================================================================

__device__ __constant__ int kNROff[8][2] = {
    {-1, -1}, {0, -1}, {1, -1}, {-1, 0},
    {1, 0}, {-1, 1}, {0, 1}, {1, 1}
};

__device__ __constant__ float kNRSpatial[8] = {
    1.0f / 3.0f, 0.5f, 1.0f / 3.0f, 0.5f,
    0.5f, 1.0f / 3.0f, 0.5f, 1.0f / 3.0f
};

__device__ __forceinline__ float luma255(float3 p) {
    return (0.2126f * p.x + 0.7152f * p.y + 0.0722f * p.z) * 255.0f;
}

__device__ __forceinline__ float clamp01(float v) {
    return fminf(fmaxf(v, 0.0f), 1.0f);
}

// Replicated-border luminance plane, identical to padded_luma_f32.
extern "C" __global__ __launch_bounds__(64)
void nr_luma_pad_kernel(
    const float3* __restrict__ rgb,
    float* __restrict__ pad,
    int w,
    int h) {
    const int pw = w + 2;
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= pw || y >= h + 2) {
        return;
    }
    const int sx = clamp_i(x - 1, 0, w - 1);
    const int sy = clamp_i(y - 1, 0, h - 1);
    pad[(size_t)y * (size_t)pw + (size_t)x] =
        luma255(rgb[(size_t)sy * (size_t)w + (size_t)sx]);
}

// Radius-1 bilateral luma NR, identical to stage_luminance_nr_f32.
extern "C" __global__ __launch_bounds__(64)
void nr_luma_apply_kernel(
    float3* __restrict__ rgb,
    const float* __restrict__ pad,
    const float* __restrict__ lut,
    int w,
    int h,
    float strength) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) {
        return;
    }
    const int pw = w + 2;
    const float c = pad[(size_t)(y + 1) * (size_t)pw + (size_t)(x + 1)];
    float num = c;
    float den = 1.0f;
    for (int k = 0; k < 8; k++) {
        const float l = pad[(size_t)(y + 1 + kNROff[k][1]) * (size_t)pw
                            + (size_t)(x + 1 + kNROff[k][0])];
        const float ad = fabsf(l - c) * 4.0f;
        const int i0 = mini((int)ad, 1023);
        const float t = ad - (float)i0;
        const float range = lut[i0] + (lut[i0 + 1] - lut[i0]) * t;
        const float wt = range * kNRSpatial[k];
        num += wt * l;
        den += wt;
    }
    float target = den > 1e-6f ? num / den : c;
    target = c + (target - c) * strength;
    const float new_l = fminf(fmaxf(target, 0.0f), 255.0f);
    if (fabsf(new_l - c) >= 1e-3f) {
        const float f = c > 1.0f ? new_l / c : 1.0f;
        const size_t i = (size_t)y * (size_t)w + (size_t)x;
        float3 p = rgb[i];
        p.x = clamp01(p.x * f);
        p.y = clamp01(p.y * f);
        p.z = clamp01(p.z * f);
        rgb[i] = p;
    }
}

__device__ __forceinline__ float srgb_to_linear(float v) {
    v = clamp01(v);
    return v <= 0.04045f ? v / 12.92f : powf((v + 0.055f) / 1.055f, 2.4f);
}

extern "C" __global__ __launch_bounds__(64)
void nr_color_encode_kernel(
    const float3* __restrict__ rgb,
    float* __restrict__ pl,
    float* __restrict__ pu,
    float* __restrict__ pv,
    int n) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) {
        return;
    }
    const float3 p = rgb[i];
    const float r = srgb_to_linear(p.x) * 65535.0f;
    const float g = srgb_to_linear(p.y) * 65535.0f;
    const float b = srgb_to_linear(p.z) * 65535.0f;
    const float l = fmaxf(0.299f * r + 0.587f * g + 0.114f * b, 0.0f) + 35.759254f;
    const float inv_l = 1.0f / l;
    pl[i] = l;
    pu[i] = (r - g) * inv_l;
    pv[i] = (b - g) * inv_l;
}

// Horizontal range-filter pass. L is unchanged, so only U/V are rewritten.
extern "C" __global__ __launch_bounds__(64)
void nr_color_h_kernel(
    const float* __restrict__ pl,
    const float* __restrict__ pu,
    const float* __restrict__ pv,
    float* __restrict__ hpu,
    float* __restrict__ hpv,
    int w,
    int h,
    int radius,
    int step,
    float pz,
    float pw,
    float pz_chroma,
    float pw_chroma) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) {
        return;
    }
    const size_t row = (size_t)y * (size_t)w;
    const size_t i = row + (size_t)x;
    const float lc = pl[i];
    const float uc = pu[i];
    const float vc = pv[i];
    const float t_root = fmaxf(pz + pw * lc, 1.0f);
    const float t_l2 = t_root * t_root;
    const float t_c = fmaxf(pz_chroma + pw_chroma * lc, 1.0f);
    const float u_lc = uc * lc;
    const float v_lc = vc * lc;
    float sum_u = 0.0f;
    float sum_v = 0.0f;
    float sum_w = 0.0f;
    for (int off = -radius; off <= radius; off += step) {
        const int nx = maxi(0, mini(x + off, w - 1));
        const size_t j = row + (size_t)nx;
        const float li = pl[j];
        const float ui = pu[j];
        const float vi = pv[j];
        const float dl = lc - li;
        const float du = u_lc - ui * li;
        const float dv = v_lc - vi * li;
        const float dl2 = dl * dl;
        const float dc = fmaxf(0.17887762f * du * du, 0.3776723f * dv * dv);
        const float w_l = t_l2 / (dl2 * dl2 + t_l2);
        const float w_c = t_c / (dc + t_c);
        const float wt = fmaxf(w_l * w_c - 0.01f, 0.0f);
        sum_u += ui * wt;
        sum_v += vi * wt;
        sum_w += wt;
    }
    if (sum_w > 1e-6f) {
        const float inv_w = 1.0f / sum_w;
        hpu[i] = sum_u * inv_w;
        hpv[i] = sum_v * inv_w;
    } else {
        hpu[i] = uc;
        hpv[i] = vc;
    }
}

__device__ __forceinline__ float linear_to_srgb(float v) {
    return v <= 0.0031308f
        ? v * 12.92f
        : 1.055f * powf(v, 1.0f / 2.4f) - 0.055f;
}

// Vertical range-filter pass plus linear-RGB reconstruction.
extern "C" __global__ __launch_bounds__(64)
void nr_color_v_kernel(
    const float* __restrict__ pl,
    const float* __restrict__ hpu,
    const float* __restrict__ hpv,
    float3* __restrict__ rgb,
    int w,
    int h,
    int radius,
    int step,
    float pz,
    float pw,
    float pz_chroma,
    float pw_chroma) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) {
        return;
    }
    const size_t i = (size_t)y * (size_t)w + (size_t)x;
    const float lc = pl[i];
    const float uc = hpu[i];
    const float vc = hpv[i];
    const float t_root = fmaxf(pz + pw * lc, 1.0f);
    const float t_l2 = t_root * t_root;
    const float t_c = fmaxf(pz_chroma + pw_chroma * lc, 1.0f);
    const float u_lc = uc * lc;
    const float v_lc = vc * lc;
    float sum_u = 0.0f;
    float sum_v = 0.0f;
    float sum_w = 0.0f;
    for (int off = -radius; off <= radius; off += step) {
        const int ny = maxi(0, mini(y + off, h - 1));
        const size_t j = (size_t)ny * (size_t)w + (size_t)x;
        const float li = pl[j];
        const float ui = hpu[j];
        const float vi = hpv[j];
        const float dl = lc - li;
        const float du = u_lc - ui * li;
        const float dv = v_lc - vi * li;
        const float dl2 = dl * dl;
        const float dc = fmaxf(0.17887762f * du * du, 0.3776723f * dv * dv);
        const float w_l = t_l2 / (dl2 * dl2 + t_l2);
        const float w_c = t_c / (dc + t_c);
        const float wt = fmaxf(w_l * w_c - 0.01f, 0.0f);
        sum_u += ui * wt;
        sum_v += vi * wt;
        sum_w += wt;
    }
    float u = uc;
    float v = vc;
    if (sum_w > 1e-6f) {
        const float inv_w = 1.0f / sum_w;
        u = sum_u * inv_w;
        v = sum_v * inv_w;
    }
    const float ul = u * lc;
    const float vl = v * lc;
    const float g = lc - ul * 0.299f - vl * 0.114f - 35.759254f;
    const float r0 = fmaxf(ul + g, 1.0f);
    const float g0 = fmaxf(g, 1.0f);
    const float b0 = fmaxf(vl + g, 1.0f);
    const float sc = fminf(
        (lc - (35.759254f - 1.0f))
            / (fmaxf(0.299f * r0 + 0.587f * g0 + 0.114f * b0, 0.0f) + 1.0f),
        1.5f);
    float3 p;
    p.x = linear_to_srgb(clamp01(r0 * sc / 65535.0f));
    p.y = linear_to_srgb(clamp01(g0 * sc / 65535.0f));
    p.z = linear_to_srgb(clamp01(b0 * sc / 65535.0f));
    rgb[i] = p;
}

// ===========================================================================
// Part C — clarity / structure (port of cuda/clarity_gpu.cu)
// ===========================================================================

// Bilinear sample of a grid plane at output pixel (x, y).
// Mirrors clarity::PreCurve::sample / the full-resolution grid lookup.
__device__ __forceinline__ float sample_plane(
    const float* __restrict__ plane,
    int gw,
    int gh,
    float step,
    int x,
    int y) {
    const float fx = clampf(
        ((float)x + 0.5f) / step - 0.5f, 0.0f, (float)(gw - 1));
    const float fy = clampf(
        ((float)y + 0.5f) / step - 0.5f, 0.0f, (float)(gh - 1));
    const int x0 = (int)floorf(fx);
    const int y0 = (int)floorf(fy);
    const int x1 = x0 + 1 < gw - 1 ? x0 + 1 : gw - 1;
    const int y1 = y0 + 1 < gh - 1 ? y0 + 1 : gh - 1;
    const float tx = fx - (float)x0;
    const float ty = fy - (float)y0;
    const float a = plane[y0 * gw + x0] * (1.0f - tx) + plane[y0 * gw + x1] * tx;
    const float b = plane[y1 * gw + x0] * (1.0f - tx) + plane[y1 * gw + x1] * tx;
    return a * (1.0f - ty) + b * ty;
}

// (p + d) * s, then C1's Punch chroma push around the result's luma.
__device__ __forceinline__ void shade3(
    float in_r,
    float in_g,
    float in_b,
    float d,
    float s,
    float chroma,
    float* out_r,
    float* out_g,
    float* out_b) {
    float r = (in_r + d) * s;
    float g = (in_g + d) * s;
    float b = (in_b + d) * s;
    if (chroma != 1.0f) {
        const float l = luma601f(r, g, b);
        r = l + (r - l) * chroma;
        g = l + (g - l) * chroma;
        b = l + (b - l) * chroma;
    }
    *out_r = r;
    *out_g = g;
    *out_b = b;
}

// Block average into cols x rows cells, matching clarity::plane_low.
extern "C" __global__ __launch_bounds__(64)
void clarity_blockavg_kernel(
    const float* __restrict__ src,
    float* __restrict__ small,
    int gw,
    int gh,
    int cols,
    int rows,
    int compensate) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= cols) {
        return;
    }
    const int j = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (j >= rows) {
        return;
    }
    int y0 = j * gh / rows;
    int y1 = (j + 1) * gh / rows;
    if (y1 <= y0) {
        y1 = y0 + 1;
    }
    if (y1 > gh) {
        y1 = gh;
    }
    int x0 = i * gw / cols;
    int x1 = (i + 1) * gw / cols;
    if (x1 <= x0) {
        x1 = x0 + 1;
    }
    if (x1 > gw) {
        x1 = gw;
    }
    // The CPU sums in f64. A plain f32 sum over a full-resolution cell drifts
    // enough to move 16-bit output by tens of codes, so 16-bit and pre-curve
    // grids use Kahan; the 8-bit path stays on the plain sum, which already
    // quantises to the same byte and is faster.
    float sum = 0.0f;
    float carry = 0.0f;
    int n = 0;
    if (compensate == 2) {
        double exact = 0.0;
        for (int yy = y0; yy < y1; yy++) {
            for (int xx = x0; xx < x1; xx++) {
                exact += (double)src[yy * gw + xx];
                n++;
            }
        }
        small[j * cols + i] = (float)(exact / (double)n);
        return;
    }
    if (compensate != 0) {
        for (int yy = y0; yy < y1; yy++) {
            for (int xx = x0; xx < x1; xx++) {
                const float value = src[yy * gw + xx] - carry;
                const float next = sum + value;
                carry = (next - sum) - value;
                sum = next;
                n++;
            }
        }
    } else {
        for (int yy = y0; yy < y1; yy++) {
            for (int xx = x0; xx < x1; xx++) {
                sum += src[yy * gw + xx];
                n++;
            }
        }
    }
    small[j * cols + i] = sum / (float)n;
}

// Bilinear upsample of the cell plane back to gw x gh.
extern "C" __global__ __launch_bounds__(64)
void clarity_upsample_kernel(
    const float* __restrict__ small,
    float* __restrict__ out,
    int gw,
    int gh,
    int cols,
    int rows) {
    const int xx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (xx >= gw) {
        return;
    }
    const int yy = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (yy >= gh) {
        return;
    }
    const float fy = clampf(
        ((float)yy + 0.5f) * (float)rows / (float)gh - 0.5f,
        0.0f, (float)(rows - 1));
    const int j0 = (int)floorf(fy);
    const int j1 = j0 + 1 < rows - 1 ? j0 + 1 : rows - 1;
    const float ty = fy - (float)j0;
    const float fx = clampf(
        ((float)xx + 0.5f) * (float)cols / (float)gw - 0.5f,
        0.0f, (float)(cols - 1));
    const int i0 = (int)floorf(fx);
    const int i1 = i0 + 1 < cols - 1 ? i0 + 1 : cols - 1;
    const float tx = fx - (float)i0;
    const float a = small[j0 * cols + i0] * (1.0f - tx) + small[j0 * cols + i1] * tx;
    const float b = small[j1 * cols + i0] * (1.0f - tx) + small[j1 * cols + i1] * tx;
    out[yy * gw + xx] = a * (1.0f - ty) + b * ty;
}

// Clarity gain on a pre-curve f32 RGB frame (Vec<[f32; 3]> layout).
extern "C" __global__ __launch_bounds__(64)
void clarity_gain_f32_kernel(
    float* __restrict__ rgb,
    const float* __restrict__ fine,
    const float* __restrict__ coarse,
    int w,
    int h,
    int gw,
    int gh,
    float step,
    float k_big,
    float k_fine,
    float chroma) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (x >= w) {
        return;
    }
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (y >= h) {
        return;
    }
    const int i = y * w + x;
    const float r = rgb[i * 3 + 0];
    const float g = rgb[i * 3 + 1];
    const float b = rgb[i * 3 + 2];
    const float l = luma601f(r, g, b);
    const float big = sample_plane(coarse, gw, gh, step, x, y);
    const float small = sample_plane(fine, gw, gh, step, x, y);
    float d = k_big * (l - big) + k_fine * (l - small);
    if (d < 0.0f) {
        d *= 0.6f;
    }
    shade3(r, g, b, d, 1.0f, chroma,
           &rgb[i * 3 + 0], &rgb[i * 3 + 1], &rgb[i * 3 + 2]);
}

// Clarity gain on an 8-bit RGBA frame.
extern "C" __global__ __launch_bounds__(64)
void clarity_gain_rgba8_kernel(
    uchar4* __restrict__ rgba,
    const float* __restrict__ fine,
    const float* __restrict__ coarse,
    int w,
    int h,
    int gw,
    int gh,
    float step,
    float k_big,
    float k_fine,
    float chroma) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (x >= w) {
        return;
    }
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (y >= h) {
        return;
    }
    const int i = y * w + x;
    uchar4 p = rgba[i];
    const float r = (float)p.x * (1.0f / 255.0f);
    const float g = (float)p.y * (1.0f / 255.0f);
    const float b = (float)p.z * (1.0f / 255.0f);
    const float l = luma601f(r, g, b);
    const float big = sample_plane(coarse, gw, gh, step, x, y);
    const float small = sample_plane(fine, gw, gh, step, x, y);
    float d = k_big * (l - big) + k_fine * (l - small);
    if (d < 0.0f) {
        d *= 0.6f;
    }
    float qr;
    float qg;
    float qb;
    shade3(r, g, b, d, 1.0f, chroma, &qr, &qg, &qb);
    p.x = (unsigned char)(clampf(qr, 0.0f, 1.0f) * 255.0f + 0.5f);
    p.y = (unsigned char)(clampf(qg, 0.0f, 1.0f) * 255.0f + 0.5f);
    p.z = (unsigned char)(clampf(qb, 0.0f, 1.0f) * 255.0f + 0.5f);
    rgba[i] = p;
}

// Clarity gain on a 16-bit linear RGBA frame; keeps the 8-bit preview twin in
// step, exactly like clarity::shade_frame does for Structure.
extern "C" __global__ __launch_bounds__(64)
void clarity_gain_rgba16_kernel(
    ushort4* __restrict__ rgba16,
    uchar4* __restrict__ rgba8,
    const float* __restrict__ fine,
    const float* __restrict__ coarse,
    int w,
    int h,
    int gw,
    int gh,
    float step,
    float k_big,
    float k_fine,
    float chroma) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (x >= w) {
        return;
    }
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (y >= h) {
        return;
    }
    const int i = y * w + x;
    ushort4 p16 = rgba16[i];
    const float r = (float)p16.x * (1.0f / 65535.0f);
    const float g = (float)p16.y * (1.0f / 65535.0f);
    const float b = (float)p16.z * (1.0f / 65535.0f);
    const float l = luma601f(r, g, b);
    const float big = sample_plane(coarse, gw, gh, step, x, y);
    const float small = sample_plane(fine, gw, gh, step, x, y);
    float d = k_big * (l - big) + k_fine * (l - small);
    if (d < 0.0f) {
        d *= 0.6f;
    }
    float qr;
    float qg;
    float qb;
    shade3(r, g, b, d, 1.0f, chroma, &qr, &qg, &qb);
    const float vr = clampf(qr, 0.0f, 1.0f);
    const float vg = clampf(qg, 0.0f, 1.0f);
    const float vb = clampf(qb, 0.0f, 1.0f);
    p16.x = (unsigned short)(vr * 65535.0f + 0.5f);
    p16.y = (unsigned short)(vg * 65535.0f + 0.5f);
    p16.z = (unsigned short)(vb * 65535.0f + 0.5f);
    rgba16[i] = p16;
    uchar4 p8 = rgba8[i];
    p8.x = (unsigned char)(vr * 255.0f + 0.5f);
    p8.y = (unsigned char)(vg * 255.0f + 0.5f);
    p8.z = (unsigned char)(vb * 255.0f + 0.5f);
    rgba8[i] = p8;
}

// Luma of an 8-bit RGBA frame, in 0..1.
extern "C" __global__ __launch_bounds__(64)
void clarity_luma8_kernel(
    const uchar4* __restrict__ rgba,
    float* __restrict__ luma,
    int w,
    int h) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (x >= w) {
        return;
    }
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (y >= h) {
        return;
    }
    const uchar4 p = rgba[y * w + x];
    luma[y * w + x] =
        luma601f((float)p.x, (float)p.y, (float)p.z) * (1.0f / 255.0f);
}

// Luma of a 16-bit linear RGBA frame, in 0..1.
extern "C" __global__ __launch_bounds__(64)
void clarity_luma16_kernel(
    const ushort4* __restrict__ rgba,
    float* __restrict__ luma,
    int w,
    int h) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (x >= w) {
        return;
    }
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (y >= h) {
        return;
    }
    const ushort4 p = rgba[y * w + x];
    luma[y * w + x] =
        luma601f((float)p.x, (float)p.y, (float)p.z) * (1.0f / 65535.0f);
}

// Horizontal separable box blur with clamped edges; mirrors clarity::box_blur.
extern "C" __global__ __launch_bounds__(64)
void clarity_box_h_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int w,
    int h,
    int r) {
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (y >= h) {
        return;
    }
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (x >= w) {
        return;
    }
    if (r == 0) {
        dst[y * w + x] = src[y * w + x];
        return;
    }
    const float inv = 1.0f / (float)(2 * r + 1);
    float acc = 0.0f;
    const float* row = src + y * w;
    for (int k = -r; k <= r; k++) {
        acc += row[clampi(x + k, 0, w - 1)];
    }
    dst[y * w + x] = acc * inv;
}

// Vertical separable box blur with clamped edges; mirrors clarity::box_blur.
extern "C" __global__ __launch_bounds__(64)
void clarity_box_v_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int w,
    int h,
    int r) {
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (y >= h) {
        return;
    }
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (x >= w) {
        return;
    }
    if (r == 0) {
        dst[y * w + x] = src[y * w + x];
        return;
    }
    const float inv = 1.0f / (float)(2 * r + 1);
    float acc = 0.0f;
    for (int k = -r; k <= r; k++) {
        const int yy = clampi(y + k, 0, h - 1);
        acc += src[yy * w + x];
    }
    dst[y * w + x] = acc * inv;
}

// Structure gain on an 8-bit RGBA frame; mirrors clarity::shade_frame.
extern "C" __global__ __launch_bounds__(64)
void clarity_structure8_kernel(
    uchar4* __restrict__ rgba,
    const float* __restrict__ luma,
    const float* __restrict__ low,
    int w,
    int h,
    float k) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (x >= w) {
        return;
    }
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (y >= h) {
        return;
    }
    const int i = y * w + x;
    float t = 1.0f + (luma[i] - low[i]) * (k / fmaxf(low[i], 1e-3f));
    if (t < 0.0f) {
        t = 0.0f;
    }
    const float s = t * t;
    uchar4 p = rgba[i];
    p.x = (unsigned char)(
        clampf((float)p.x * (1.0f / 255.0f) * s, 0.0f, 1.0f) * 255.0f + 0.5f);
    p.y = (unsigned char)(
        clampf((float)p.y * (1.0f / 255.0f) * s, 0.0f, 1.0f) * 255.0f + 0.5f);
    p.z = (unsigned char)(
        clampf((float)p.z * (1.0f / 255.0f) * s, 0.0f, 1.0f) * 255.0f + 0.5f);
    rgba[i] = p;
}

// Structure gain on a 16-bit linear RGBA frame plus its 8-bit twin.
extern "C" __global__ __launch_bounds__(64)
void clarity_structure16_kernel(
    ushort4* __restrict__ rgba16,
    uchar4* __restrict__ rgba8,
    const float* __restrict__ luma,
    const float* __restrict__ low,
    int w,
    int h,
    float k) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (x >= w) {
        return;
    }
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (y >= h) {
        return;
    }
    const int i = y * w + x;
    float t = 1.0f + (luma[i] - low[i]) * (k / fmaxf(low[i], 1e-3f));
    if (t < 0.0f) {
        t = 0.0f;
    }
    const float s = t * t;
    ushort4 p16 = rgba16[i];
    const float vr = clampf((float)p16.x * (1.0f / 65535.0f) * s, 0.0f, 1.0f);
    const float vg = clampf((float)p16.y * (1.0f / 65535.0f) * s, 0.0f, 1.0f);
    const float vb = clampf((float)p16.z * (1.0f / 65535.0f) * s, 0.0f, 1.0f);
    p16.x = (unsigned short)(vr * 65535.0f + 0.5f);
    p16.y = (unsigned short)(vg * 65535.0f + 0.5f);
    p16.z = (unsigned short)(vb * 65535.0f + 0.5f);
    rgba16[i] = p16;
    uchar4 p8 = rgba8[i];
    p8.x = (unsigned char)(vr * 255.0f + 0.5f);
    p8.y = (unsigned char)(vg * 255.0f + 0.5f);
    p8.z = (unsigned char)(vb * 255.0f + 0.5f);
    rgba8[i] = p8;
}

// ===========================================================================
// Part D — 8-bit detail / lens (port of cuda/detail_gpu.cu)
// ===========================================================================

__device__ __forceinline__ float luma8(
    unsigned char r, unsigned char g, unsigned char b) {
    return 0.2126f * (float)r + 0.7152f * (float)g + 0.0722f * (float)b;
}

__device__ __forceinline__ unsigned char to_u8(float v) {
    return (unsigned char)fminf(fmaxf(roundf(v), 0.0f), 255.0f);
}

extern "C" __global__ __launch_bounds__(64)
void luma_plane_kernel(
    const uchar4* __restrict__ rgba,
    float* __restrict__ luma,
    int w,
    int h) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) {
        return;
    }
    const uchar4 p = rgba[y * w + x];
    luma[y * w + x] = luma8(p.x, p.y, p.z);
}

extern "C" __global__ __launch_bounds__(64)
void luminance_nr_kernel(
    uchar4* __restrict__ rgba,
    const float* __restrict__ luma,
    const float* __restrict__ lut,
    int w,
    int h,
    float strength,
    float single) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) {
        return;
    }
    const int i = y * w + x;
    uchar4 p = rgba[i];
    const float c = luma[i];
    float num = 0.0f;
    float den = 0.0f;
    float neighbours[8];
    for (int k = 0; k < 8; k++) {
        const int xx = clampi(x + kNROff[k][0], 0, w - 1);
        const int yy = clampi(y + kNROff[k][1], 0, h - 1);
        const float l = luma[yy * w + xx];
        neighbours[k] = l;
        const float ad = fabsf(l - c) * 4.0f;
        const int i0 = mini((int)ad, 1023);
        const float t = ad - (float)i0;
        const float range = lut[i0] + (lut[i0 + 1] - lut[i0]) * t;
        const float wt = range * kNRSpatial[k];
        num += wt * l;
        den += wt;
    }
    float target = den > 1e-6f ? num / den : c;
    target = c + (target - c) * strength;
    if (single > 0.0f) {
        bool isolated = true;
        for (int k = 0; k < 8; k++) {
            if (fabsf(neighbours[k] - c) <= 6.0f) {
                isolated = false;
                break;
            }
        }
        if (isolated) {
            float sorted[8];
            for (int k = 0; k < 8; k++) {
                sorted[k] = neighbours[k];
            }
            for (int a = 1; a < 8; a++) {
                const float v = sorted[a];
                int b = a - 1;
                while (b >= 0 && sorted[b] > v) {
                    sorted[b + 1] = sorted[b];
                    b--;
                }
                sorted[b + 1] = v;
            }
            const float median = (sorted[3] + sorted[4]) * 0.5f;
            target = target * (1.0f - single) + median * single;
        }
    }
    const float new_l = fminf(fmaxf(target, 0.0f), 255.0f);
    if (fabsf(new_l - c) >= 0.05f) {
        const float f = c > 1.0f ? new_l / c : 1.0f;
        p.x = to_u8((float)p.x * f);
        p.y = to_u8((float)p.y * f);
        p.z = to_u8((float)p.z * f);
        rgba[i] = p;
    }
}

extern "C" __global__ __launch_bounds__(64)
void ycbcr_kernel(
    const uchar4* __restrict__ rgba,
    float* __restrict__ cb,
    float* __restrict__ cr,
    int n) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) {
        return;
    }
    const uchar4 p = rgba[i];
    const float yy = 0.2126f * (float)p.x + 0.7152f * (float)p.y
        + 0.0722f * (float)p.z;
    cb[i] = ((float)p.z - yy) / 1.8556f;
    cr[i] = ((float)p.x - yy) / 1.5748f;
}

extern "C" __global__ __launch_bounds__(64)
void box_h_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int w,
    int h,
    int r) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) {
        return;
    }
    const float inv = 1.0f / (float)(2 * r + 1);
    float sum = 0.0f;
    const int base = y * w;
    for (int k = -r; k <= r; k++) {
        sum += src[base + clampi(x + k, 0, w - 1)];
    }
    dst[base + x] = sum * inv;
}

extern "C" __global__ __launch_bounds__(64)
void box_v_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int w,
    int h,
    int r) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) {
        return;
    }
    const float inv = 1.0f / (float)(2 * r + 1);
    float sum = 0.0f;
    for (int k = -r; k <= r; k++) {
        const int yy = clampi(y + k, 0, h - 1);
        sum += src[yy * w + x];
    }
    dst[y * w + x] = sum * inv;
}

extern "C" __global__ __launch_bounds__(64)
void ycbcr_back_kernel(
    uchar4* __restrict__ rgba,
    const float* __restrict__ cb,
    const float* __restrict__ cr,
    int n) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) {
        return;
    }
    uchar4 p = rgba[i];
    const float yy = 0.2126f * (float)p.x + 0.7152f * (float)p.y
        + 0.0722f * (float)p.z;
    const float cbl = cb[i];
    const float crl = cr[i];
    const float rr = yy + 1.5748f * crl;
    const float bb = yy + 1.8556f * cbl;
    const float gg = (yy - 0.2126f * rr - 0.0722f * bb) / 0.7152f;
    p.x = to_u8(rr);
    p.y = to_u8(gg);
    p.z = to_u8(bb);
    rgba[i] = p;
}

extern "C" __global__ __launch_bounds__(64)
void moire_kernel(
    uchar4* __restrict__ rgba,
    const float* __restrict__ luma,
    int w,
    int h,
    float weight) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) {
        return;
    }
    float low = 0.0f;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            const int xx = clampi(x + dx, 0, w - 1);
            const int yy = clampi(y + dy, 0, h - 1);
            low += luma[yy * w + xx];
        }
    }
    low /= 9.0f;
    const int i = y * w + x;
    const float c = luma[i];
    const float blend = weight * fminf(fmaxf(fabsf(c - low) / 10.0f, 0.0f), 1.0f);
    const float target = c + (low - c) * blend;
    if (fabsf(target - c) < 0.05f) {
        return;
    }
    const float f = c > 1.0f ? target / c : 1.0f;
    uchar4 p = rgba[i];
    p.x = to_u8((float)p.x * f);
    p.y = to_u8((float)p.y * f);
    p.z = to_u8((float)p.z * f);
    rgba[i] = p;
}

__device__ __forceinline__ float3 sample_bilinear(
    const uchar4* __restrict__ src, int w, int h, float x, float y) {
    const float fx = x - 0.5f;
    const float fy = y - 0.5f;
    const float x0f = floorf(fx);
    const float y0f = floorf(fy);
    const float tx = fx - x0f;
    const float ty = fy - y0f;
    const int x0 = (int)x0f;
    const int y0 = (int)y0f;
    float3 acc = make_float3(0.0f, 0.0f, 0.0f);
    for (int dy = 0; dy < 2; dy++) {
        const float wy = dy == 0 ? 1.0f - ty : ty;
        for (int dx = 0; dx < 2; dx++) {
            const float wx = dx == 0 ? 1.0f - tx : tx;
            const int sx = clampi(x0 + dx, 0, w - 1);
            const int sy = clampi(y0 + dy, 0, h - 1);
            const uchar4 p = src[sy * w + sx];
            acc.x += (float)p.x * wx * wy;
            acc.y += (float)p.y * wx * wy;
            acc.z += (float)p.z * wx * wy;
        }
    }
    return acc;
}

__device__ __forceinline__ float3 remap_lens(
    const uchar4* __restrict__ src,
    int w,
    int h,
    int x,
    int y,
    float distortion,
    float falloff,
    int ca,
    int hide) {
    const float cx = (float)w * 0.5f;
    const float cy = (float)h * 0.5f;
    const float dx = ((float)x + 0.5f - cx) / cx;
    const float dy = ((float)y + 0.5f - cy) / cy;
    const float r2 = dx * dx + dy * dy;
    const float radial = 1.0f + 0.30f * distortion * r2;
    const float sx = cx + dx * cx * radial;
    const float sy = cy + dy * cy * radial;
    const bool outside = sx < 0.0f || sy < 0.0f || sx > (float)w || sy > (float)h;
    if (outside && hide) {
        return make_float3(0.0f, 0.0f, 0.0f);
    }
    float3 rgb = sample_bilinear(src, w, h, sx, sy);
    if (ca) {
        const float amount = 0.004f * r2;
        const float3 red = sample_bilinear(
            src, w, h, cx + (sx - cx) * (1.0f + amount),
            cy + (sy - cy) * (1.0f + amount));
        const float3 blue = sample_bilinear(
            src, w, h, cx + (sx - cx) * (1.0f - amount),
            cy + (sy - cy) * (1.0f - amount));
        rgb.x = red.x;
        rgb.z = blue.z;
    }
    if (falloff > 0.0f) {
        const float gain = 1.0f + falloff * 0.35f * r2;
        rgb.x *= gain;
        rgb.y *= gain;
        rgb.z *= gain;
    }
    return rgb;
}

__device__ __forceinline__ uchar4 remap_lens_u8(
    const uchar4* __restrict__ src,
    int w,
    int h,
    int x,
    int y,
    float distortion,
    float falloff,
    int ca,
    int hide) {
    const float3 rgb = remap_lens(
        src, w, h, x, y, distortion, falloff, ca, hide);
    uchar4 p;
    p.x = to_u8(rgb.x);
    p.y = to_u8(rgb.y);
    p.z = to_u8(rgb.z);
    p.w = 255;
    return p;
}

extern "C" __global__ __launch_bounds__(64)
void copy_rgba_kernel(
    const uchar4* __restrict__ src,
    uchar4* __restrict__ dst,
    int n) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        dst[i] = src[i];
    }
}

extern "C" __global__ __launch_bounds__(64)
void lens_kernel(
    const uchar4* __restrict__ src,
    uchar4* __restrict__ dst,
    int w,
    int h,
    float distortion,
    float falloff,
    int ca,
    int hide,
    float purple) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) {
        return;
    }
    uchar4 p = remap_lens_u8(
        src, w, h, x, y, distortion, falloff, ca, hide);
    if (purple > 0.0f) {
        const float pn = fminf(fmaxf(
            (fminf((float)p.x, (float)p.z) - (float)p.y) / 255.0f, 0.0f), 1.0f);
        if (pn > 0.0f) {
            float lo = 255.0f;
            float hi = 0.0f;
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    if (dx == 0 && dy == 0) {
                        continue;
                    }
                    const int xx = clampi(x + dx, 0, w - 1);
                    const int yy = clampi(y + dy, 0, h - 1);
                    const uchar4 n = remap_lens_u8(
                        src, w, h, xx, yy, distortion, falloff, ca, hide);
                    const float l = luma8(n.x, n.y, n.z);
                    lo = fminf(lo, l);
                    hi = fmaxf(hi, l);
                }
            }
            const float edge = fminf(fmaxf((hi - lo) / 40.0f, 0.0f), 1.0f);
            const float amount = purple * pn * edge;
            if (amount > 0.0f) {
                const float gray = luma8(p.x, p.y, p.z);
                p.x = to_u8((float)p.x * (1.0f - amount) + gray * amount);
                p.y = to_u8((float)p.y * (1.0f - amount) + gray * amount);
                p.z = to_u8((float)p.z * (1.0f - amount) + gray * amount);
            }
        }
    }
    dst[y * w + x] = p;
}

extern "C" __global__ __launch_bounds__(64)
void sharpen_kernel(
    uchar4* __restrict__ rgba,
    const float* __restrict__ luma,
    const float* __restrict__ blur,
    int w,
    int h,
    float gain,
    float threshold,
    float halo) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) {
        return;
    }
    const int i = y * w + x;
    float detail = luma[i] - blur[i];
    if (fabsf(detail) < threshold) {
        detail = 0.0f;
    }
    float v = luma[i] + detail * gain;
    if (halo > 0.0f) {
        float lo = 3.402823466e+38f;
        float hi = -3.402823466e+38f;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                const int xx = clampi(x + dx, 0, w - 1);
                const int yy = clampi(y + dy, 0, h - 1);
                const float l = luma[yy * w + xx];
                lo = fminf(lo, l);
                hi = fmaxf(hi, l);
            }
        }
        const float clamped = fminf(fmaxf(v, lo), hi);
        v = v * (1.0f - halo) + clamped * halo;
    }
    const float target = fminf(fmaxf(v, 0.0f), 255.0f);
    const float c = luma[i];
    if (fabsf(target - c) < 0.05f) {
        return;
    }
    const float f = c > 1.0f ? target / c : 1.0f;
    uchar4 p = rgba[i];
    p.x = to_u8((float)p.x * f);
    p.y = to_u8((float)p.y * f);
    p.z = to_u8((float)p.z * f);
    rgba[i] = p;
}

// End of nr_clarity_detail.hip — IMPLEMENTED, uncompiled without a local HIP SDK.

