// Aurora Studio — AMD HIP develop kernels.
//
// STATUS: IMPLEMENTED (uncompiled without local HIP SDK/ROCm)
//
// Source only: not compiled by hipcc, not loaded by hipModuleLoadData, not run
// on an AMD device. No DeviceOk / PerfOk / parity claim is made here.
//
// Two ABI families live in this file:
//
//   1. Cross-platform fused develop stage (primary entry point
//      `develop_stage_kernel`), byte-identical to
//      `crates/engine/native/wgsl/develop_stage.wgsl`,
//      `crates/engine/native/metal/develop_stage.metal` and
//      `develop_cpu_ref` in `crates/engine/src/gpu_crossplatform.rs`.
//      DevelopParams is exactly 48 bytes (DEVELOP_UNIFORM_BYTES = 48).
//
//   2. The production C1 point-operation chain ported 1:1 from
//      `crates/engine/native/cuda/develop_gpu.cu` (`develop_kernel` and the
//      resident-preview kernels). That chain keeps the CUDA `P[]` descriptor
//      ABI (P_SIZE = 122 floats); it is not a uniform struct and is passed as
//      a pointer, exactly like the CUDA twin.
//
// Build sketch:
//   hipcc -O3 -std=c++17 -fno-fast-math -ffp-contract=off \
//         --offload-arch=gfx1100 --offload-arch=gfx1030 --offload-arch=gfx90a \
//         -c develop_stage.hip -o develop_stage.o
//
// ---------------------------------------------------------------------------
// AMD execution notes
// ---------------------------------------------------------------------------
//   * __launch_bounds__(64) on every entry point: 64 threads = 2x wave32 on
//     RDNA or 1x wave64 on GCN/CDNA. The point chain is register-heavy
//     (the C1/CLUT path especially), so capping the block keeps occupancy
//     predictable across both wave sizes.
//   * This stage is strictly per-pixel: no neighbour reads, no LDS tile, and
//     therefore no halo / bank-conflict question. Coalescing comes from the
//     row-major float4 / uchar4 access and __restrict__.
//   * APU zero-copy: the source is read once per pixel in a linear sweep, so a
//     `hipHostMallocMapped` scene-linear buffer is a good fit; launch directly
//     on the mapped pointer instead of staging through VRAM.
//   * dGPU: keep the RGBA f32 row pitch a multiple of 16 float4 (256 B) and the
//     RGBA8 output pitch a multiple of 64 uchar4 (256 B). The uniform block is
//     48 B, so it is copied by value in the kernel argument (no constant-buffer
//     alignment trap); the P[] / LUT blobs must be 256 B aligned.
//
// ---------------------------------------------------------------------------
// Precision contract
// ---------------------------------------------------------------------------
// `#pragma clang fp contract(off)` + `-ffp-contract=off` + `-fno-fast-math`.
// No `fmaf()` / `__fmaf_rn()` call appears in this file. The CUDA twin is
// built with `-fmad=false`, and the Rust CPU reference evaluates the same
// expression order. `madd(a,b,c)` is deliberately `a * b + c` with contraction
// disabled, not a fused multiply-add.
//
// The 48-byte cross-platform ABI field `exposure` is a linear multiplier
// (2^EV) written by `DevelopParams::exposure_scale()`, never a stop value.

#include <hip/hip_runtime.h>
#include <math.h>
#include <float.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__HIPCC__) && defined(__FAST_MATH__)
#error "Aurora HIP kernels require -fno-fast-math"
#endif

#pragma clang fp contract(off)

// ===========================================================================
// Cross-platform fused develop stage — 48-byte ABI
// ===========================================================================

struct DevelopParams {
    float4 wb;          // rgb white-balance gains, .w unused
    float exposure;     // linear multiplier, i.e. 2^EV
    float highlights;   // -1..1
    float shadows;      // -1..1
    float contrast;     // -1..1, already scaled by /50*0.8
    float saturation;   // 1.0 = neutral
    float pad0;         // reserved, never read
    float pad1;         // reserved, never read
    float pad2;         // reserved, never read
};

static_assert(sizeof(DevelopParams) == 48,
              "DevelopParams must stay 48 bytes");
static_assert(offsetof(DevelopParams, wb) == 0,
              "DevelopParams.wb must stay at offset 0");
static_assert(offsetof(DevelopParams, exposure) == 16,
              "DevelopParams.exposure must stay at offset 16");
static_assert(offsetof(DevelopParams, highlights) == 20,
              "DevelopParams.highlights must stay at offset 20");
static_assert(offsetof(DevelopParams, shadows) == 24,
              "DevelopParams.shadows must stay at offset 24");
static_assert(offsetof(DevelopParams, contrast) == 28,
              "DevelopParams.contrast must stay at offset 28");
static_assert(offsetof(DevelopParams, saturation) == 32,
              "DevelopParams.saturation must stay at offset 32");
static_assert(offsetof(DevelopParams, pad0) == 36,
              "DevelopParams.pad0 must stay at offset 36");
static_assert(offsetof(DevelopParams, pad2) == 44,
              "DevelopParams.pad2 must stay at offset 44");

__device__ __forceinline__ float clampf(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}

__device__ __forceinline__ float madd(float a, float b, float c) {
    // Deliberately not fused; contract(off) keeps this a separate mul + add.
    return a * b + c;
}

__device__ __forceinline__ int mini(int a, int b) {
    return a < b ? a : b;
}

__device__ __forceinline__ int maxi(int a, int b) {
    return a > b ? a : b;
}

__device__ __forceinline__ float luma709(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

__device__ __forceinline__ float luma601(float r, float g, float b) {
    return 0.299f * r + 0.587f * g + 0.114f * b;
}

__device__ __forceinline__ float linear_to_srgb(float v) {
    if (v <= 0.0031308f) {
        return v * 12.92f;
    }
    return 1.055f * powf(v, 1.0f / 2.4f) - 0.055f;
}

// `processing::color::contrast`, fed the already-scaled amount.
__device__ __forceinline__ float contrast_curve(float g, float amount) {
    if (fabsf(amount) < 1e-4f) {
        return g;
    }
    const float k = 1.0f + amount;
    if (k >= 1.0f) {
        const float x = (g - 0.5f) * k;
        return 0.5f + x / (1.0f + fabsf(x) * (k - 1.0f) * 0.8f);
    }
    return 0.5f + (g - 0.5f) * k;
}

// `CImgOpLocalToneMappingV8` hard toe, kernel `z2714f67010`, the cross-platform
// form used by develop_stage.wgsl / .metal and develop_cpu_ref.
__device__ __forceinline__ float xplat_hdr_toe(float x, float k) {
    const float u = x * (2.0f * 0.9f);
    const float v = fabsf(u) + 1.0f;
    float r = (u * v) / (v + u * u) * 0.5f + 0.5f;
    r = fmaxf(r, u - r + 1.0f) * (1.0f / (2.0f * k));
    const float s = r * r;
    const float num = (1.0f + r + s) * (r + s * s);
    return num / (1.0f + num) * k;
}

__device__ __forceinline__ float xplat_hdr_gain(float3 c, const DevelopParams& p) {
    if (p.highlights == 0.0f && p.shadows == 0.0f) {
        return 1.0f;
    }
    const float x = luma709(c.x, c.y, c.z);
    float b = 1.0f;
    if (p.highlights != 0.0f) {
        const float t = xplat_hdr_toe(x, 1.0f);
        const float exponent = p.highlights < 0.0f ? -t : t;
        const float m = fabsf(p.highlights);
        b = exp2f(exponent) * m + (1.0f - m);
    }
    float a = 1.0f;
    if (p.shadows != 0.0f) {
        const float t = xplat_hdr_toe(-x, 1.0f);
        const float exponent = p.shadows < 0.0f ? -t : t;
        const float m = fabsf(p.shadows);
        a = exp2f(exponent) * m + (1.0f - m);
    }
    return a / b;
}

// clamp(v,0,1) * 255 + 0.5, truncated — the byte rule shared by the CPU
// reference, the WGSL/MSL twins and the CUDA develop kernel.
__device__ __forceinline__ unsigned int quantize_u8(float v) {
    return (unsigned int)floorf(clampf(v, 0.0f, 1.0f) * 255.0f + 0.5f);
}

// Primary cross-platform entry point. 1-D grid; `count` is the number of RGBA
// f32 pixels. Output is packed RGBA8 in little-endian r|g<<8|b<<16|a<<24,
// matching the WGSL u32 store.
extern "C" __global__ __launch_bounds__(64)
void develop_stage_kernel(
    const float4* __restrict__ src,
    unsigned int* __restrict__ dst,
    DevelopParams params,
    unsigned int count) {
    const unsigned int index =
        (unsigned int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= count) {
        return;
    }

    const float4 sample = src[index];
    const float exposure = params.exposure;
    float3 c = make_float3(
        (sample.x * params.wb.x) * exposure,
        (sample.y * params.wb.y) * exposure,
        (sample.z * params.wb.z) * exposure);

    const float gain = xplat_hdr_gain(c, params);
    c.x *= gain;
    c.y *= gain;
    c.z *= gain;

    c.x = contrast_curve(c.x, params.contrast);
    c.y = contrast_curve(c.y, params.contrast);
    c.z = contrast_curve(c.z, params.contrast);

    const float l = luma709(c.x, c.y, c.z);
    const float s = params.saturation;
    c.x = l + (c.x - l) * s;
    c.y = l + (c.y - l) * s;
    c.z = l + (c.z - l) * s;

    const unsigned int r = quantize_u8(linear_to_srgb(c.x));
    const unsigned int g = quantize_u8(linear_to_srgb(c.y));
    const unsigned int b = quantize_u8(linear_to_srgb(c.z));
    const unsigned int a = quantize_u8(sample.w);

    dst[index] = r | (g << 8u) | (b << 16u) | (a << 24u);
}

// ===========================================================================
// Production C1 point-operation chain (port of cuda/develop_gpu.cu)
// ===========================================================================
//
// Parameter layout is the CUDA `P[]` descriptor; keep byte-for-byte in sync
// with `develop_gpu.rs`. This is NOT the 48-byte DevelopParams above.

#define FILM_MAX 16
#define CLUT_N 49
#define CLUT_NODES (49 * 49 * 49)
#define GAMMA_SIZE 8192
#define GAMMA_RANGE 4.0f

#define P_W 0
#define P_H 1
#define P_RX 2
#define P_RY 3
#define P_RW 4
#define P_RH 5
#define P_FINE 6
#define P_BYPASS 7
#define P_HAS_GAIN 8
#define P_WB 9
#define P_EXPOSURE 12
#define P_C1 13
#define P_PREMAT 14
#define P_FILM_N 23
#define P_BANDING 24
#define P_BG_GAIN 25
#define P_BG_LIMIT 26
#define P_BG_STRENGTH 27
#define P_BG_FW 28
#define P_BG_FH 29
#define P_DEHAZE_OMEGA 30
#define P_DEHAZE_C 31
#define P_DEHAZE_LO 34
#define P_DEHAZE_HI 37
#define P_HDR 40
#define P_BRIGHT_GAMMA 44
#define P_CONTRAST 45
#define P_LEVELS 46
#define P_LV_LO 47
#define P_LV_SPAN 50
#define P_LV_INV 53
#define P_LV_MLO 56
#define P_LV_MSPAN 59
#define P_LV_MINV 62
#define P_LV_OUT_GAIN 65
#define P_LV_OUT_SHADOW 66
#define P_CURVE 67
#define P_SAT 72
#define P_CB 73
#define P_CB_OFF 74
#define P_CBG 86
#define P_CBG_GAIN 87
#define P_BW 99
#define P_BW_WMIN 100
#define P_BW_WMAX 103
#define P_BW_SHIFT 106
#define P_BW_USE_LUMA 107
#define P_BW_TINT_LIGHT 108
#define P_BW_TINT_DARK 111
#define P_BW_DARK_HI 114
#define P_BW_LIGHT_LO 115
#define P_CE 116
#define P_CE_EXTRA 117
#define P_N_SKIN 118
#define P_N_SHIFT 119
#define P_BW_SPLIT 120
#define P_BANDING_OUTER 121
#define P_SIZE 122

// Curve LUT order inside `luts`: rgb, red, green, blue, luma.
#define LUT_RGB 0
#define LUT_R 256
#define LUT_G 512
#define LUT_B 768
#define LUT_LUMA 1024
#define GAMMA_OFF 1280

// Editor descriptor layout.
#define E_GLOBAL_ENABLED 0
#define E_GLOBAL_BAND 1
#define E_GLOBAL_SHIFT 13
#define E_BASIC_EXTRA 16
#define E_BASIC 17
#define E_BASIC_STRIDE 16
#define E_SKIN_BASE 145
#define E_SKIN_STRIDE 24
#define E_SHIFT_STRIDE 22

__device__ __forceinline__ float rem_euclid(float x, float m) {
    const float r = fmodf(x, m);
    return r < 0.0f ? r + m : r;
}

__device__ __forceinline__ float sstep(float a, float b, float x) {
    if (b <= a) {
        return x < a ? 0.0f : 1.0f;
    }
    const float t = clampf((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

__device__ __forceinline__ float gamma_lookup(
    const float* __restrict__ gamma, float v) {
    int i = (int)(fmaxf(v, 0.0f) / GAMMA_RANGE * (float)(GAMMA_SIZE - 1));
    if (i < 0) {
        i = 0;
    }
    if (i > GAMMA_SIZE - 1) {
        i = GAMMA_SIZE - 1;
    }
    return gamma[i];
}

__device__ __forceinline__ float encode_srgb(
    const float* __restrict__ P, const float* __restrict__ luts, float c) {
    if (P[P_FINE] != 0.0f) {
        return linear_to_srgb(fmaxf(c, 0.0f));
    }
    return gamma_lookup(luts + GAMMA_OFF, c);
}

__device__ __forceinline__ float lut_get(
    const float* __restrict__ lut, float v) {
    const float x = clampf(v, 0.0f, 1.0f) * 255.0f;
    int i = (int)x;
    if (i > 254) {
        i = 254;
    }
    const float t = x - (float)i;
    return lut[i] + (lut[i + 1] - lut[i]) * t;
}

// ---------------------------------------------------------------------------
// Scene-linear edits: WB, gain plane, dehaze, HDR, exposure.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float dehaze_soft(float x, float a) {
    if (a <= 0.0f) {
        return fmaxf(x, 0.0f);
    }
    const float t = fmaxf(a - fabsf(x), 0.0f);
    return fmaxf(x, 0.0f) + t * t * t / (6.0f * a * a);
}

__device__ __forceinline__ void dehaze_core_dev(
    float omega,
    const float a[3],
    const float ah[3],
    const float in[3],
    float out[3]) {
    const float eps = 1.1920929e-7f;
    float i1[3] = {in[0], in[1], in[2]};
    float a1[3] = {a[0], a[1], a[2]};
    float recovered[3] = {0.0f, 0.0f, 0.0f};
    if (omega > 0.0f) {
        for (int k = 0; k < 3; ++k) {
            i1[k] = dehaze_soft(i1[k] - ah[k], ah[k]);
            a1[k] = dehaze_soft(a1[k] - ah[k], ah[k]);
        }
        const float li = luma709(i1[0], i1[1], i1[2]);
        const float la = luma709(a1[0], a1[1], a1[2]);
        const float keep = la / fmaxf(li + la, eps);
        for (int k = 0; k < 3; ++k) {
            recovered[k] = (1.0f - keep) * i1[k];
            i1[k] *= keep;
        }
    }
    const float m_raw = fminf(
        fminf(i1[0] / fmaxf(a1[0], eps), i1[1] / fmaxf(a1[1], eps)),
        i1[2] / fmaxf(a1[2], eps));
    float m = clampf(m_raw, 0.0f, 1.0f);
    if (omega > 0.0f) {
        const float mag = sqrtf(i1[0] * i1[0] + i1[1] * i1[1] + i1[2] * i1[2]);
        const float dvec[3] = {m_raw * a1[0], m_raw * a1[1], m_raw * a1[2]};
        const float dx = i1[0] - dvec[0];
        const float dy = i1[1] - dvec[1];
        const float dz = i1[2] - dvec[2];
        const float mag_d = sqrtf(dx * dx + dy * dy + dz * dz);
        const float ratio = fmaxf(mag + eps, eps);
        const float val = (ratio * 3.0f - (mag_d + eps) * 8.0f) / ratio;
        const float t = 1.0f / (1.0f + expf((0.5f - val) * 4.0f));
        m *= t;
        for (int k = 0; k < 3; ++k) {
            recovered[k] += (1.0f - t) * i1[k];
            i1[k] *= t;
        }
    }
    const float omega_eff = (omega < 0.0f) ? (omega * 2.0f) : omega;
    const float t0 = fmaxf(1.0f - omega_eff * m, 0.05f);
    for (int k = 0; k < 3; ++k) {
        out[k] = (i1[k] - a1[k]) / t0 + a1[k] + recovered[k];
    }
    const float max_i = fmaxf(fmaxf(i1[0], i1[1]), i1[2]);
    if (max_i > eps) {
        const float sat_i = (max_i - fminf(fminf(i1[0], i1[1]), i1[2])) / max_i;
        const float limit = sat_i
            * sqrtf(1.0f + (0.5f + 2.0f * m_raw) * (0.5f + 2.0f * m_raw));
        const float max_o = fmaxf(fmaxf(out[0], out[1]), out[2]);
        if (max_o > eps) {
            const float sat_o = (max_o - fminf(fminf(out[0], out[1]), out[2])) / max_o;
            if (sat_o > limit) {
                const float k = limit / sat_o;
                const float l = luma709(out[0], out[1], out[2]);
                out[0] = k * out[0] + (1.0f - k) * l;
                out[1] = k * out[1] + (1.0f - k) * l;
                out[2] = k * out[2] + (1.0f - k) * l;
            }
        }
    }
}

__device__ __forceinline__ float3 apply_dehaze(
    float3 g, const float* __restrict__ P) {
    const float omega = clampf(P[P_DEHAZE_OMEGA], -1.0f, 1.0f);
    if (omega == 0.0f || !isfinite(omega)) {
        return g;
    }
    const float c[3] = {
        fmaxf(P[P_DEHAZE_C + 0], 0.0f),
        fmaxf(P[P_DEHAZE_C + 1], 0.0f),
        fmaxf(P[P_DEHAZE_C + 2], 0.0f)};
    const float a[3] = {c[0] * 65535.0f, c[1] * 65535.0f, c[2] * 65535.0f};
    if (a[0] <= FLT_EPSILON && a[1] <= FLT_EPSILON && a[2] <= FLT_EPSILON) {
        return g;
    }
    bool use_level[3];
    float lo[3];
    float span[3];
    for (int k = 0; k < 3; ++k) {
        lo[k] = P[P_DEHAZE_LO + k];
        span[k] = P[P_DEHAZE_HI + k] - lo[k];
        use_level[k] = span[k] > 1e-3f;
    }
    float in[3];
    for (int k = 0; k < 3; ++k) {
        const float v = k == 0 ? g.x : (k == 1 ? g.y : g.z);
        in[k] = use_level[k] ? (v - lo[k]) / span[k] * 65535.0f : v * 65535.0f;
    }
    const float delta = fminf(2.0f * omega, 1.0f);
    const float a_min = fminf(fminf(a[0], a[1]), a[2]);
    const float ah[3] = {a_min * delta, a_min * delta, a_min * delta};
    float out[3];
    dehaze_core_dev(omega, a, ah, in, out);
    if (omega > 0.0f) {
        const float white_ref[3] = {65535.0f, 65535.0f, 65535.0f};
        float ref_out[3];
        dehaze_core_dev(omega, a, ah, white_ref, ref_out);
        for (int k = 0; k < 3; ++k) {
            if (ref_out[k] > 1e-3f) {
                out[k] *= white_ref[k] / ref_out[k];
            }
        }
    }
    float result[3];
    for (int k = 0; k < 3; ++k) {
        result[k] = use_level[k]
            ? fmaxf(lo[k] + out[k] * span[k] / 65535.0f, 0.0f)
            : fmaxf(out[k] / 65535.0f, 0.0f);
    }
    return make_float3(result[0], result[1], result[2]);
}

__device__ __forceinline__ float hdr_ramp(float x) {
    const float u = x * (2.0f * 0.9f);
    const float v = fabsf(u) + 1.0f;
    const float r0 = (u * v) / (v + u * u) * 0.5f + 0.5f;
    return fmaxf(r0, u - r0 + 1.0f) * 0.5f;
}

__device__ __forceinline__ float hdr_toe(float x, float k) {
    const float r = hdr_ramp(x) / k;
    const float s = r * r;
    const float num = (1.0f + r + s) * (r + s * s);
    return num / (1.0f + num) * k;
}

__device__ __forceinline__ float hdr_inv_toe(float x, float k) {
    return hdr_toe(-x, k);
}

__device__ __forceinline__ float3 apply_hdr(
    float3 g, const float* __restrict__ P) {
    const float highlights = P[P_HDR + 0];
    const float shadows = P[P_HDR + 1];
    const float whites = P[P_HDR + 2];
    const float blacks = P[P_HDR + 3];
    if (highlights == 0.0f && shadows == 0.0f && whites == 0.0f && blacks == 0.0f) {
        return g;
    }
    const float x_ev = log2f(fmaxf(luma709(g.x, g.y, g.z), 1e-6f) / 0.18f);

    float g_sh = 1.0f;
    if (shadows != 0.0f) {
        const float m = clampf(shadows / 100.0f, -1.0f, 1.0f);
        const float t = hdr_inv_toe(x_ev, 2.1f);
        g_sh = exp2f(m < 0.0f ? -t : t) * fabsf(m) + (1.0f - fabsf(m));
    }

    float g_hi = 1.0f;
    if (highlights != 0.0f) {
        const float m = clampf(highlights * 0.6f / 100.0f, -1.0f, 1.0f);
        const float t = hdr_toe(x_ev, 3.0f);
        g_hi = exp2f(m < 0.0f ? -t : t) * fabsf(m) + (1.0f - fabsf(m));
    }

    float g_bl = 1.0f;
    if (blacks != 0.0f) {
        const float m = clampf(blacks / 100.0f, -1.0f, 1.0f);
        const float t1 = hdr_inv_toe(x_ev, 4.2f) - hdr_inv_toe(x_ev, 2.1f);
        const float x_sh = x_ev + log2f(g_sh) + t1;
        const float t2 = t1 + hdr_inv_toe(x_sh + 5.0f / 3.0f, 4.2f - 2.1f);
        g_bl = exp2f(m < 0.0f ? (-4.0f * t2) : t2) * fabsf(m) + (1.0f - fabsf(m));
    }

    float g_wh = 1.0f;
    if (whites != 0.0f) {
        const float m = clampf(-whites / 100.0f, -1.0f, 1.0f);
        const float t = hdr_ramp(x_ev - log2f(g_hi) - 10.0f / 9.0f);
        g_wh = exp2f(m < 0.0f ? (-4.0f * t) : t) * fabsf(m) + (1.0f - fabsf(m));
    }

    const float gain = (g_sh * g_bl) / (g_hi * g_wh);
    g.x *= gain;
    g.y *= gain;
    g.z *= gain;
    return g;
}

__device__ __forceinline__ float3 linear_edits(
    float3 lin,
    const float* __restrict__ P,
    const float* __restrict__ gain,
    int index,
    float fx,
    float fy) {
    float3 c = make_float3(
        lin.x * P[P_WB + 0], lin.y * P[P_WB + 1], lin.z * P[P_WB + 2]);
    if (P[P_HAS_GAIN] != 0.0f && gain != 0) {
        const float g = gain[index];
        c.x *= g;
        c.y *= g;
        c.z *= g;
    }
    c = apply_dehaze(c, P);
    c = apply_hdr(c, P);
    const float e = P[P_EXPOSURE];
    c.x *= e;
    c.y *= e;
    c.z *= e;
    (void)fx;
    (void)fy;
    return c;
}

// ---------------------------------------------------------------------------
// C1 camera colour stage
// ---------------------------------------------------------------------------

__device__ __forceinline__ float film_at(
    const float* __restrict__ film, int count, float code) {
    if (count <= 0) {
        return code;
    }
    int right = 1;
    while (right < count && film[right * 3] <= code) {
        ++right;
    }
    if (right < 1) {
        right = 1;
    }
    if (right > count - 1) {
        right = count - 1;
    }
    const float x0 = film[(right - 1) * 3];
    const float y0 = film[(right - 1) * 3 + 1];
    const float m0 = film[(right - 1) * 3 + 2];
    const float x1 = film[right * 3];
    const float y1 = film[right * 3 + 1];
    const float m1 = film[right * 3 + 2];
    const float dx = x1 - x0;
    if (fabsf(dx) < 0.0001f) {
        return madd(code - x0, m0 + m1, y0 + y1) * 0.5f;
    }
    const float t = (code - x0) / dx;
    const float s = t - 1.0f;
    const float base = madd(t * t * (y1 - y0), madd(-2.0f, t, 3.0f), y0);
    return madd(madd(m0, s, m1 * t) * t * s, dx, base);
}

__device__ __forceinline__ float couple_encode(float code) {
    const float K = 4.0f / 256.0f;
    const float SLOPE = 1.0f / (1.0f - 0.5f * K);
    const float TOE = SLOPE / (2.0f * K);
    const float INTERCEPT = 1.0f - SLOPE;
    return code > K * K ? madd(SLOPE, sqrtf(code), INTERCEPT) : TOE * code;
}

__device__ __forceinline__ float couple_luma(float r, float g, float b) {
    return fabsf(madd(b, 0.114f, madd(r, 0.299f, g * 0.587f))) + 1e-10f;
}

__device__ __forceinline__ float couple_range(float r, float g, float b) {
    return fmaxf(r, fmaxf(g, b)) - fminf(r, fminf(g, b));
}

__device__ __forceinline__ float3 couple_float(float3 before, float3 curved) {
    const float K = 4.0f / 256.0f;
    const float SLOPE = 1.0f / (1.0f - 0.5f * K);
    const float TOE = SLOPE / (2.0f * K);
    const float INTERCEPT = 1.0f - SLOPE;
    float src[3] = {
        couple_encode(before.x), couple_encode(before.y), couple_encode(before.z)};
    float tgt[3] = {
        couple_encode(curved.x), couple_encode(curved.y), couple_encode(curved.z)};
    float y_target = couple_luma(tgt[0], tgt[1], tgt[2]);
    if (tgt[0] > 1.0f || tgt[1] > 1.0f || tgt[2] > 1.0f) {
        const float limit = couple_luma(
            fminf(tgt[0], 1.0f), fminf(tgt[1], 1.0f), fminf(tgt[2], 1.0f));
        tgt[0] *= limit / y_target;
        tgt[1] *= limit / y_target;
        tgt[2] *= limit / y_target;
        y_target = limit;
    }
    const float src_luma = couple_luma(src[0], src[1], src[2]);
    src[0] *= y_target / src_luma;
    src[1] *= y_target / src_luma;
    src[2] *= y_target / src_luma;
    const float gain = madd((couple_range(tgt[0], tgt[1], tgt[2]) + 1e-6f)
                                / (couple_range(src[0], src[1], src[2]) + 1e-6f),
                            0.5f, 0.5f);
    float result[3] = {
        madd(src[0] - y_target, gain, y_target),
        madd(src[1] - y_target, gain, y_target),
        madd(src[2] - y_target, gain, y_target)};
    const float distance =
        fmaxf(fmaxf(result[0], result[1]), result[2]) - y_target;
    if (distance > 0.0f && 1.0f - y_target < 2.0f * distance) {
        const float ratio = (1.0f - y_target) / distance;
        const float edge = fmaxf(1.0f - fabsf(ratio - 1.0f), 0.0f);
        const float smooth = madd(edge * edge * edge, -1.0f / 6.0f,
                                  fminf(ratio, 1.0f));
        result[0] = madd(result[0] - y_target, smooth, y_target);
        result[1] = madd(result[1] - y_target, smooth, y_target);
        result[2] = madd(result[2] - y_target, smooth, y_target);
    }
    const float curved_arr[3] = {curved.x, curved.y, curved.z};
    float out[3];
    for (int c = 0; c < 3; ++c) {
        const float value = result[c];
        float decoded;
        if (value > K * K * TOE) {
            const float z = (value - INTERCEPT) * (1.0f / SLOPE);
            decoded = z * z;
        } else {
            decoded = (1.0f / TOE) * value;
        }
        out[c] = madd(curved_arr[c], 0.35f, decoded * (1.0f - 0.35f));
    }
    return make_float3(out[0], out[1], out[2]);
}

__device__ __forceinline__ float encode_camera(float sample) {
    if (sample > 0.01947f) {
        return madd(1.075f, sqrtf(sample), 1.0f - 1.075f);
    }
    return 3.8521f * fmaxf(sample, 0.0f);
}

__device__ __forceinline__ float3 clut_sample(
    const unsigned short* __restrict__ nodes, float3 rgb) {
    float peak = 1.0f;
    peak = fmaxf(peak, rgb.x);
    peak = fmaxf(peak, rgb.y);
    peak = fmaxf(peak, rgb.z);
    const float scale = 1.0f / peak;
    const float components[3] = {rgb.x, rgb.y, rgb.z};
    int base_index[3];
    float fractions[3];
    for (int c = 0; c < 3; ++c) {
        const float position =
            clampf(components[c] * scale, 0.0f, 1.0f) * (float)(CLUT_N - 1);
        base_index[c] = (int)position;
        fractions[c] = position - (float)base_index[c];
    }
    int order[3] = {1, 0, 2};
    if (fractions[0] > fractions[1]) {
        const int tmp = order[0];
        order[0] = order[1];
        order[1] = tmp;
    }
    if (fractions[2] > fractions[order[0]]) {
        const int tmp = order[2];
        order[2] = order[1];
        order[1] = order[0];
        order[0] = tmp;
    } else if (fractions[2] >= fractions[order[1]]) {
        const int tmp = order[1];
        order[1] = order[2];
        order[2] = tmp;
    }
    const float largest = fractions[order[0]];
    const float middle = fractions[order[1]];
    const float smallest = fractions[order[2]];
    const float weights[4] = {
        1.0f - largest, largest - middle, middle - smallest, smallest};
    int corner[3] = {base_index[0], base_index[1], base_index[2]};
    float vertices[4][3];
    {
        const int index = (corner[0] * CLUT_N + corner[1]) * CLUT_N + corner[2];
        vertices[0][0] = (float)nodes[index * 3 + 0];
        vertices[0][1] = (float)nodes[index * 3 + 1];
        vertices[0][2] = (float)nodes[index * 3 + 2];
    }
    for (int slot = 1; slot < 4; ++slot) {
        const int axis = order[slot - 1];
        corner[axis] = mini(corner[axis] + 1, CLUT_N - 1);
        const int index = (corner[0] * CLUT_N + corner[1]) * CLUT_N + corner[2];
        vertices[slot][0] = (float)nodes[index * 3 + 0];
        vertices[slot][1] = (float)nodes[index * 3 + 1];
        vertices[slot][2] = (float)nodes[index * 3 + 2];
    }
    float out[3];
    for (int c = 0; c < 3; ++c) {
        const float code = ((vertices[0][c] * weights[0]
                             + vertices[1][c] * weights[1])
                            + vertices[2][c] * weights[2])
            + vertices[3][c] * weights[3];
        out[c] = (code * peak) * (1.0f / 65536.0f);
    }
    return make_float3(out[0], out[1], out[2]);
}

__device__ __forceinline__ float3 c1_develop(
    const float* __restrict__ P,
    const float* __restrict__ c1,
    float3 rgb) {
    const float* film = c1;
    const unsigned short* nodes =
        (const unsigned short*)(c1 + FILM_MAX * 3);
    const float linear[3] = {
        fmaxf(rgb.x, 0.0f), fmaxf(rgb.y, 0.0f), fmaxf(rgb.z, 0.0f)};
    float matrix[3];
    for (int row = 0; row < 3; ++row) {
        const float* m = P + P_PREMAT + row * 3;
        const float v = m[0] * linear[0] + m[1] * linear[1] + m[2] * linear[2];
        matrix[row] = fmaxf(v, 0.0f);
    }
    const int film_count = (int)P[P_FILM_N];
    float curved[3];
    for (int c = 0; c < 3; ++c) {
        curved[c] = film_at(film, film_count, matrix[c]);
    }
    const float3 coupled = couple_float(
        make_float3(matrix[0], matrix[1], matrix[2]),
        make_float3(curved[0], curved[1], curved[2]));
    const float encoded[3] = {
        encode_camera(coupled.x), encode_camera(coupled.y), encode_camera(coupled.z)};
    const float3 camera = make_float3(encoded[0], encoded[1], encoded[2]);
    return clut_sample(nodes, camera);
}

// ---------------------------------------------------------------------------
// Display stages
// ---------------------------------------------------------------------------

__device__ __forceinline__ float levels_input(
    float v, float lo, float span, float inv_gamma) {
    const float t = clampf((v - lo) / span, 0.0f, 1.0f);
    return powf(t, inv_gamma);
}

__device__ __forceinline__ float3 color_balance(
    float3 g, const float* __restrict__ P) {
    const float l = clampf(luma709(g.x, g.y, g.z), 0.0f, 1.0f);
    const float ws = (1.0f - l) * (1.0f - l);
    const float wh = l * l;
    const float wm = fmaxf(1.0f - ws - wh, 0.0f);
    const float w[4] = {1.0f, ws, wm, wh};
    float out[3] = {g.x, g.y, g.z};
    for (int wheel = 0; wheel < 4; ++wheel) {
        for (int c = 0; c < 3; ++c) {
            out[c] += P[P_CB_OFF + wheel * 3 + c] * w[wheel];
        }
    }
    return make_float3(out[0], out[1], out[2]);
}

__device__ __forceinline__ float3 color_balance_gains(
    float3 g, const float* __restrict__ P) {
    const float l_in = luma709(g.x, g.y, g.z);
    float out[3] = {
        g.x * P[P_CBG_GAIN + 0],
        g.y * P[P_CBG_GAIN + 1],
        g.z * P[P_CBG_GAIN + 2]};
    const float maxc = fmaxf(fmaxf(out[0], out[1]), out[2]);
    if (maxc > 1e-6f && isfinite(maxc)) {
        const float protect = maxc <= 1.0f ? 1.0f : clampf(2.0f - maxc, 0.0f, 1.0f);
        const float bell = 4.0f * maxc * (1.0f - maxc);
        const float wh = maxc * maxc * protect;
        const float wm = bell * bell * bell * 0.5f;
        const float ws = (1.0f - maxc) * (1.0f - maxc) * 0.5f;
        const float zone_w[3] = {wh, wm, ws};
        const float norm[3] = {out[0] / maxc, out[1] / maxc, out[2] / maxc};
        // Zone order in the CPU: highlight, midtone, shadow.
        const int zone_offset[3] = {9, 6, 3};
        for (int zone = 0; zone < 3; ++zone) {
            const int param = P_CBG_GAIN + zone_offset[zone];
            const float z[3] = {
                P[param + 0], P[param + 1], P[param + 2]};
            const float gmin = fminf(fminf(z[0], z[1]), z[2]);
            const float gmax = fmaxf(fmaxf(z[0], z[1]), z[2]);
            const float w = zone_w[zone];
            if (!isfinite(w) || fabsf(w) <= 1e-6f
                || !(gmin > 1e-6f) || gmax - gmin <= 1e-3f) {
                continue;
            }
            for (int c = 0; c < 3; ++c) {
                const float step = (z[c] - gmin) / gmin;
                if (isfinite(step)) {
                    out[c] += w * step * norm[c];
                }
            }
        }
    }
    const float l_out = luma709(out[0], out[1], out[2]);
    if (fabsf(l_out) > 1e-6f && l_in > 0.0f && isfinite(l_out)) {
        const float k = clampf(l_in / l_out, 0.0f, 8.0f);
        out[0] *= k;
        out[1] *= k;
        out[2] *= k;
    }
    for (int c = 0; c < 3; ++c) {
        out[c] = isfinite(out[c]) ? fmaxf(out[c], 0.0f) : 0.0f;
    }
    return make_float3(out[0], out[1], out[2]);
}

// B&W ----------------------------------------------------------------------
__device__ __forceinline__ float bw_sector_y(
    float3 g, const float* __restrict__ P) {
    int q[3];
    const float clamped[3] = {
        clampf(g.x, 0.0f, 1.0f),
        clampf(g.y, 0.0f, 1.0f),
        clampf(g.z, 0.0f, 1.0f)};
    for (int c = 0; c < 3; ++c) {
        q[c] = (int)roundf(clamped[c] * 65535.0f);
    }
    const int w_min[3] = {
        (int)P[P_BW_WMIN + 0], (int)P[P_BW_WMIN + 1], (int)P[P_BW_WMIN + 2]};
    const int w_max[3] = {
        (int)P[P_BW_WMAX + 0], (int)P[P_BW_WMAX + 1], (int)P[P_BW_WMAX + 2]};
    int i_max = q[0] > q[2] ? 0 : 2;
    int max_v = q[0] > q[2] ? q[0] : q[2];
    if (q[1] > max_v) {
        i_max = 1;
        max_v = q[1];
    }
    int i_min = q[1] < q[0] ? 1 : 0;
    int min_v = q[1] < q[0] ? q[1] : q[0];
    if (q[2] < min_v) {
        i_min = 2;
        min_v = q[2];
    }
    const int mid = q[3 - i_max - i_min];
    int t = min_v
        + ((mid - min_v) * w_min[i_min] + (max_v - mid) * w_max[i_max]) / 1024;
    const int y = (q[0] * 340 + q[1] * 626 + q[2] * 56) / 1024;
    if (t * 8 < y) {
        if (t <= 0) {
            t = 0;
        } else {
            const unsigned int yu = (unsigned int)y;
            const unsigned int a = ((yu * yu) >> 5) * 25u;
            const unsigned int b = 1u + ((yu * 288u - (unsigned int)t * 1024u) >> 5);
            const int floor_value = (int)(a / b) - (int)(yu / 32u);
            t = floor_value > 0 ? floor_value : 0;
        }
    }
    const int shift = (int)P[P_BW_SHIFT];
    int rounded = (t >> shift) << shift;
    if (rounded < 0) {
        rounded = 0;
    }
    if (rounded > 65535) {
        rounded = 65535;
    }
    return (float)rounded / 65535.0f;
}

__device__ __forceinline__ float3 bw_split_tone(
    float y, const float* __restrict__ P) {
    const float light[3] = {
        P[P_BW_TINT_LIGHT + 0], P[P_BW_TINT_LIGHT + 1], P[P_BW_TINT_LIGHT + 2]};
    const float dark[3] = {
        P[P_BW_TINT_DARK + 0], P[P_BW_TINT_DARK + 1], P[P_BW_TINT_DARK + 2]};
    const float dark_hi = P[P_BW_DARK_HI];
    const float light_lo = P[P_BW_LIGHT_LO];
    if (light_lo <= dark_hi) {
        return make_float3(y, y, y);
    }
    float dark_ramp[3];
    float light_ramp[3];
    for (int c = 0; c < 3; ++c) {
        dark_ramp[c] = dark[c] * y / light_lo;
        light_ramp[c] = light[c] * y / (light_lo - dark_hi);
    }
    float out[3];
    for (int c = 0; c < 3; ++c) {
        if (y < dark_hi) {
            out[c] = dark_ramp[c];
        } else if (y > light_lo) {
            out[c] = light_ramp[c];
        } else {
            const float t = (y - dark_hi) / (light_lo - dark_hi);
            out[c] = dark_ramp[c] + (light_ramp[c] - dark_ramp[c]) * t;
        }
        out[c] = clampf(out[c], 0.0f, 1.0f);
    }
    return make_float3(out[0], out[1], out[2]);
}

__device__ __forceinline__ float3 black_white(
    float3 g, const float* __restrict__ P) {
    float y = P[P_BW_USE_LUMA] != 0.0f
        ? luma709(g.x, g.y, g.z)
        : bw_sector_y(g, P);
    y = fmaxf(y, 0.0f);
    if (P[P_BW_SPLIT] == 0.0f) {
        return make_float3(y, y, y);
    }
    return bw_split_tone(y, P);
}

// Colour editor ------------------------------------------------------------
__device__ __forceinline__ void rgb_to_hsv(
    float3 c, float* h, float* s, float* v) {
    const float mx = fmaxf(fmaxf(c.x, c.y), c.z);
    const float mn = fminf(fminf(c.x, c.y), c.z);
    const float d = mx - mn;
    float hue;
    if (d < 1e-6f) {
        hue = 0.0f;
    } else if (mx == c.x) {
        hue = 60.0f * rem_euclid((c.y - c.z) / d, 6.0f);
    } else if (mx == c.y) {
        hue = 60.0f * ((c.z - c.x) / d + 2.0f);
    } else {
        hue = 60.0f * ((c.x - c.y) / d + 4.0f);
    }
    *h = hue;
    *s = mx < 1e-6f ? 0.0f : d / mx;
    *v = mx;
}

__device__ __forceinline__ float3 hue_rgb(float hue) {
    const float h = rem_euclid(hue, 360.0f) / 60.0f;
    const float x = 1.0f - fabsf(fmodf(h, 2.0f) - 1.0f);
    const int sector = (int)h;
    switch (sector) {
        case 0: return make_float3(1.0f, x, 0.0f);
        case 1: return make_float3(x, 1.0f, 0.0f);
        case 2: return make_float3(0.0f, 1.0f, x);
        case 3: return make_float3(0.0f, x, 1.0f);
        case 4: return make_float3(x, 0.0f, 1.0f);
        default: return make_float3(1.0f, 0.0f, x);
    }
}

__device__ __forceinline__ float3 hsv_to_rgb(float h, float s, float v) {
    const float3 base = hue_rgb(h);
    return make_float3(
        v * (1.0f - s + s * base.x),
        v * (1.0f - s + s * base.y),
        v * (1.0f - s + s * base.z));
}

__device__ __forceinline__ float signed_hue_delta(float h, float center) {
    const float d = rem_euclid(h - center, 360.0f);
    return d > 180.0f ? d - 360.0f : d;
}

__device__ __forceinline__ float hue_distance(float a, float b) {
    const float d = rem_euclid(a - b, 360.0f);
    return fminf(d, 360.0f - d);
}

__device__ __forceinline__ float band_weight(
    const float* __restrict__ b,
    float extra_feather,
    float h,
    float s,
    float v) {
    const float d = signed_hue_delta(h, b[0]);
    const float feather = fmaxf(b[9], 0.1f) + extra_feather;
    float hue_w;
    if (d < b[3]) {
        hue_w = sstep(b[3] - feather, b[3], d);
    } else if (d > b[4]) {
        hue_w = 1.0f - sstep(b[4], b[4] + feather, d);
    } else {
        hue_w = 1.0f;
    }
    const float ds = (s - b[1]) * 100.0f;
    const float sat_feather = fmaxf(10.0f, b[9]);
    float sat_w;
    if (ds < b[5]) {
        sat_w = sstep(b[5] - sat_feather, b[5], ds);
    } else if (ds > b[6]) {
        sat_w = 1.0f - sstep(b[6], b[6] + sat_feather, ds);
    } else {
        sat_w = 1.0f;
    }
    // C1 HueBandWeight * ChromaBandWeight: no value selection band (b[7..9]
    // are carried but unused), matching processing::color::band_weight.
    (void)v;
    return clampf(hue_w * sat_w, 0.0f, 1.0f);
}

__device__ __forceinline__ float color_range_weight(
    const float* __restrict__ band,
    float hue,
    float width,
    float smoothness,
    float min_saturation,
    float3 c) {
    float h;
    float s;
    float v;
    rgb_to_hsv(c, &h, &s, &v);
    const float half = width / 2.0f;
    const float d = hue_distance(h, hue);
    const float hue_w = 1.0f - sstep(half, half + fmaxf(smoothness, 0.1f), d);
    return hue_w * sstep(min_saturation * 0.5f, min_saturation + 0.05f, s);
}

// C1 asymmetric quadratic damping for skin lightness uniformity
// (processing::color::skin_luma_uniform_step).
__device__ __forceinline__ float skin_luma_uniform_step(
    float l_cur, float l_target, float uniformity) {
    const float lt = clampf(l_target, 0.001f, 99.999f);
    float q;
    if (l_cur < lt) {
        q = l_cur / lt;
    } else {
        const float k = 4.0f * (0.5f * (sqrtf(4.0625f) + 0.25f) - 1.0f);
        q = 1.0f - k * (l_cur - lt) / (100.0f - lt);
    }
    const float f = 1.0f - 0.25f * q;
    const float factor = f * f;
    const float l_uniform = lt + factor * (l_cur - lt);
    return (0.01f * uniformity) * (l_uniform - l_cur);
}

// C1 colour editor (k = 1): every term reads the source HSV, weights are
// normalised when they sum above one; the host only sends active terms.
__device__ __forceinline__ float3 color_editor(
    float3 g, const float* __restrict__ P, const float* __restrict__ E) {
    float h0;
    float s0;
    float v0;
    rgb_to_hsv(
        make_float3(fmaxf(g.x, 0.0f), fmaxf(g.y, 0.0f), fmaxf(g.z, 0.0f)),
        &h0, &s0, &v0);
    if (s0 < 0.02f) {
        return g;
    }
    const float extra = fmaxf(E[E_BASIC_EXTRA], 0.0f);
    float dh = 0.0f;
    float ds = 0.0f;
    float dl = 0.0f;
    float w_sum = 0.0f;

    if (E[E_GLOBAL_ENABLED] != 0.0f) {
        const float* band = E + E_GLOBAL_BAND;
        float w = band_weight(band, 0.0f, h0, s0, v0);
        if (band[10] != 0.0f) {
            w = 1.0f - w;
        }
        w_sum += w;
        dh += E[E_GLOBAL_SHIFT + 0] * w;
        ds += E[E_GLOBAL_SHIFT + 1] * w;
        dl += E[E_GLOBAL_SHIFT + 2] * w;
    }

    const int n_skin = (int)P[P_N_SKIN];
    for (int i = 0; i < n_skin; ++i) {
        const float* e = E + E_SKIN_BASE + i * E_SKIN_STRIDE;
        const int mode = (int)e[0];
        if (mode == 1) {
            const float* band = e + 1;
            const float* hom = e + 13;
            float w = band_weight(band, 0.0f, h0, s0, v0);
            if (band[10] != 0.0f) {
                w = 1.0f - w;
            }
            w_sum += w;
            if (hom[0] != 0.0f) {
                dh += signed_hue_delta(band[0], h0) * (hom[0] / 100.0f * w);
            }
            if (hom[1] != 0.0f) {
                ds += (band[1] - s0) * hom[1] * w;
            }
            if (hom[2] != 0.0f) {
                dl += skin_luma_uniform_step(v0 * 100.0f, band[2] * 100.0f, hom[2]) * w;
            }
        } else if (mode == 2) {
            const float w = color_range_weight(
                e + 16, e[16], e[17], e[18], e[19], g);
            w_sum += w;
            dh += signed_hue_delta(e[16], h0) * (e[20] / 100.0f * w);
            if (e[21] > 0.0f) {
                const float target_s = clampf(e[19] + 0.35f, 0.15f, 0.55f);
                ds += (target_s - s0) * e[21] * w;
            }
            if (e[22] > 0.0f) {
                dl += skin_luma_uniform_step(v0 * 100.0f, 65.0f, e[22]) * w;
            }
        }
    }

    for (int i = 0; i < 8; ++i) {
        const float* e = E + E_BASIC + i * E_BASIC_STRIDE;
        if (e[15] != 0.0f) {
            continue;
        }
        const float* band = e;
        float w = band_weight(band, extra, h0, s0, v0);
        if (band[10] != 0.0f) {
            w = 1.0f - w;
        }
        w_sum += w;
        dh += e[12] * w;
        ds += e[13] * w;
        dl += e[14] * w;
    }

    const int n_shift = (int)P[P_N_SHIFT];
    for (int i = 0; i < n_shift; ++i) {
        const float* e =
            E + E_SKIN_BASE + n_skin * E_SKIN_STRIDE + i * E_SHIFT_STRIDE;
        const int mode = (int)e[0];
        float w;
        if (mode == 1) {
            w = 0.0f;  // disabled band: shift kept, covers nothing
        } else if (mode == 0) {
            const float* band = e + 2;
            w = band_weight(band, e[1], h0, s0, v0);
            if (band[10] != 0.0f) {
                w = 1.0f - w;
            }
        } else {
            w = color_range_weight(e + 17, e[17], e[18], e[19], e[20], g);
        }
        w_sum += w;
        dh += e[14] * w;
        ds += e[15] * w;
        dl += e[16] * w;
    }

    if (w_sum > 1.0f) {
        const float inv = 1.0f / w_sum;
        dh *= inv;
        ds *= inv;
        dl *= inv;
    }
    dh = clampf(dh, -180.0f, 180.0f);
    ds = clampf(ds, -100.0f, 100.0f);
    dl = clampf(dl, -100.0f, 100.0f);
    const float s2 = clampf(s0 * (1.0f + ds / 100.0f), 0.0f, 1.0f);
    const float v2 = fmaxf(v0 * (1.0f + dl / 100.0f * 0.5f * s0), 0.0f);
    return hsv_to_rgb(h0 + dh, s2, v2);
}

// Output banding -----------------------------------------------------------
__device__ __forceinline__ float3 output_banding(
    float3 rgb,
    const float* __restrict__ P,
    const unsigned int* __restrict__ words,
    const unsigned char* __restrict__ left,
    const unsigned char* __restrict__ right,
    float fx,
    float fy) {
    if (P[P_BANDING] == 0.0f || words == 0 || left == 0 || right == 0) {
        return rgb;
    }
    const int gain = (int)P[P_BG_GAIN];
    const int limit = (int)P[P_BG_LIMIT];
    const int strength = (int)P[P_BG_STRENGTH];
    if (limit <= 0 || strength <= 0) {
        return rgb;
    }
    const int x = (int)(fx * P[P_BG_FW]);
    const int y = (int)(fy * P[P_BG_FH]);
    const int cell = ((((x & ~1) & 0x0f) << 4) | (y & 0x0f));
    const int block = (((x & 0xf0) >> 4) | (y & 0xf0));
    const unsigned int pair =
        words[(block + (int)left[cell]) & 255]
        - words[(block + (int)right[cell]) & 255];
    const unsigned int half = (x & 1) != 0 ? (pair >> 16) : (pair & 0xffffu);
    const int high = (((int)(half >> 8)) * gain) >> 16;
    const int low = (((int)(half & 255u)) * gain) >> 16;
    const float comps[3] = {rgb.x, rgb.y, rgb.z};
    float out[3];
    for (int c = 0; c < 3; ++c) {
        const int value = (int)(clampf(comps[c], 0.0f, 1.0f) * 65535.0f + 0.5f);
        const unsigned short code = (unsigned short)value;
        const int headroom = mini(limit, 65535 - (int)code);
        int adjusted = (int)code + (((high - low) * headroom * strength) >> 16);
        if (adjusted < 0) {
            adjusted = 0;
        }
        if (adjusted > 65535) {
            adjusted = 65535;
        }
        out[c] = (float)adjusted / 65535.0f;
    }
    return make_float3(out[0], out[1], out[2]);
}

__device__ __forceinline__ float3 develop_display_fn(
    float3 display,
    const float* __restrict__ P,
    const float* __restrict__ luts,
    const float* __restrict__ editor,
    const unsigned int* __restrict__ band_words,
    const unsigned char* __restrict__ band_left,
    const unsigned char* __restrict__ band_right,
    float fx,
    float fy) {
    // develop_display() ------------------------------------------------------
    if (P[P_BRIGHT_GAMMA] != 1.0f) {
        const float gamma = P[P_BRIGHT_GAMMA];
        display.x = powf(fmaxf(display.x, 0.0f), gamma);
        display.y = powf(fmaxf(display.y, 0.0f), gamma);
        display.z = powf(fmaxf(display.z, 0.0f), gamma);
    }
    const float contrast_amount = P[P_CONTRAST];  // already contrast/50*0.8
    display.x = contrast_curve(display.x, contrast_amount);
    display.y = contrast_curve(display.y, contrast_amount);
    display.z = contrast_curve(display.z, contrast_amount);

    if (P[P_LEVELS] != 0.0f) {
        display.x = levels_input(display.x, P[P_LV_LO + 0], P[P_LV_SPAN + 0], P[P_LV_INV + 0]);
        display.y = levels_input(display.y, P[P_LV_LO + 1], P[P_LV_SPAN + 1], P[P_LV_INV + 1]);
        display.z = levels_input(display.z, P[P_LV_LO + 2], P[P_LV_SPAN + 2], P[P_LV_INV + 2]);
        display.x = levels_input(display.x, P[P_LV_MLO + 0], P[P_LV_MSPAN + 0], P[P_LV_MINV + 0]);
        display.y = levels_input(display.y, P[P_LV_MLO + 1], P[P_LV_MSPAN + 1], P[P_LV_MINV + 1]);
        display.z = levels_input(display.z, P[P_LV_MLO + 2], P[P_LV_MSPAN + 2], P[P_LV_MINV + 2]);
    }
    if (P[P_CURVE + 0] != 0.0f) {
        const float* lut = luts + LUT_RGB;
        display.x = lut_get(lut, display.x);
        display.y = lut_get(lut, display.y);
        display.z = lut_get(lut, display.z);
    }
    if (P[P_CURVE + 1] != 0.0f) {
        display.x = lut_get(luts + LUT_R, display.x);
    }
    if (P[P_CURVE + 2] != 0.0f) {
        display.y = lut_get(luts + LUT_G, display.y);
    }
    if (P[P_CURVE + 3] != 0.0f) {
        display.z = lut_get(luts + LUT_B, display.z);
    }
    if (P[P_CURVE + 4] != 0.0f) {
        const float l = fmaxf(luma601(display.x, display.y, display.z), 1e-4f);
        const float k = lut_get(luts + LUT_LUMA, l) / l;
        display.x *= k;
        display.y *= k;
        display.z *= k;
    }
    if (P[P_LEVELS] != 0.0f) {
        const float gain_lv = P[P_LV_OUT_GAIN];
        const float shadow = P[P_LV_OUT_SHADOW];
        display.x = display.x * gain_lv + shadow;
        display.y = display.y * gain_lv + shadow;
        display.z = display.z * gain_lv + shadow;
    }

    const float sat = P[P_SAT];
    if (fabsf(sat - 1.0f) > 1e-4f) {
        const float l = luma709(display.x, display.y, display.z);
        display.x = l + (display.x - l) * sat;
        display.y = l + (display.y - l) * sat;
        display.z = l + (display.z - l) * sat;
    }
    if (P[P_CB] != 0.0f) {
        display = color_balance(display, P);
    }
    if (P[P_CBG] != 0.0f) {
        display = color_balance_gains(display, P);
    }
    if (P[P_CE] != 0.0f) {
        display = color_editor(display, P, editor);
    }
    if (P[P_BW] != 0.0f) {
        display = black_white(display, P);
    }

    if (P[P_BANDING_OUTER] != 0.0f) {
        display = output_banding(
            display, P, band_words, band_left, band_right, fx, fy);
    }
    return display;
}

__device__ __forceinline__ float3 c1_encode_camera_rgb(
    const float* __restrict__ P,
    const float* __restrict__ c1,
    float3 rgb) {
    const float* film = c1;
    const float linear[3] = {
        fmaxf(rgb.x, 0.0f), fmaxf(rgb.y, 0.0f), fmaxf(rgb.z, 0.0f)};
    float matrix[3];
    for (int row = 0; row < 3; ++row) {
        const float* m = P + P_PREMAT + row * 3;
        const float v = m[0] * linear[0] + m[1] * linear[1] + m[2] * linear[2];
        matrix[row] = fmaxf(v, 0.0f);
    }
    const int film_count = (int)P[P_FILM_N];
    float curved[3];
    for (int c = 0; c < 3; ++c) {
        curved[c] = film_at(film, film_count, matrix[c]);
    }
    const float3 coupled = couple_float(
        make_float3(matrix[0], matrix[1], matrix[2]),
        make_float3(curved[0], curved[1], curved[2]));
    return make_float3(
        encode_camera(coupled.x),
        encode_camera(coupled.y),
        encode_camera(coupled.z));
}

__device__ __forceinline__ float srgb_to_linear_exact(float c) {
    const float v = clampf(c, 0.0f, 1.0f);
    if (v <= 0.04045f) {
        return v / 12.92f;
    }
    return powf((v + 0.055f) / 1.055f, 2.4f);
}

__device__ __forceinline__ float linear_to_srgb_exact(float c) {
    const float v = clampf(c, 0.0f, 1.0f);
    if (v <= 0.0031308f) {
        return v * 12.92f;
    }
    return 1.055f * powf(v, 1.0f / 2.4f) - 0.055f;
}

// ---------------------------------------------------------------------------
// Production kernels (port of cuda/develop_gpu.cu)
// ---------------------------------------------------------------------------

extern "C" __global__ __launch_bounds__(64)
void develop_kernel(
    float4* __restrict__ io,
    const float* __restrict__ P,
    const float* __restrict__ luts,
    const float* __restrict__ gain,
    const float* __restrict__ c1,
    const float* __restrict__ editor,
    const unsigned int* __restrict__ band_words,
    const unsigned char* __restrict__ band_left,
    const unsigned char* __restrict__ band_right) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    const int w = (int)P[P_W];
    const int h = (int)P[P_H];
    if (x >= w || y >= h) {
        return;
    }
    const int index = y * w + x;
    const float4 sample = io[index];
    if (sample.w <= 0.5f) {
        io[index] = make_float4(0.11f, 0.11f, 0.11f, 1.0f);
        return;
    }
    const float fx = P[P_RX] + ((float)x + 0.5f) / (float)w * P[P_RW];
    const float fy = P[P_RY] + ((float)y + 0.5f) / (float)h * P[P_RH];
    const float3 lin = make_float3(sample.x, sample.y, sample.z);

    float3 display;
    if (P[P_BYPASS] != 0.0f) {
        if (P[P_C1] != 0.0f) {
            display = c1_develop(P, c1, lin);
            display = output_banding(
                display, P, band_words, band_left, band_right, fx, fy);
        } else {
            display = make_float3(
                encode_srgb(P, luts, lin.x),
                encode_srgb(P, luts, lin.y),
                encode_srgb(P, luts, lin.z));
        }
    } else {
        const float3 c = linear_edits(lin, P, gain, index, fx, fy);
        if (P[P_C1] != 0.0f) {
            display = c1_develop(P, c1, c);
        } else {
            display = make_float3(
                encode_srgb(P, luts, c.x),
                encode_srgb(P, luts, c.y),
                encode_srgb(P, luts, c.z));
        }
    }

    display = develop_display_fn(
        display, P, luts, editor, band_words, band_left, band_right, fx, fy);
    io[index] = make_float4(display.x, display.y, display.z, 1.0f);
}

extern "C" __global__ __launch_bounds__(64)
void zero_u32_kernel(unsigned int* __restrict__ dst, int n) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        dst[i] = 0u;
    }
}

extern "C" __global__ __launch_bounds__(64)
void develop_resident_rgb3_kernel(
    const float4* __restrict__ src_linear,
    float* __restrict__ out_rgb3,
    const float* __restrict__ P,
    const float* __restrict__ luts,
    const float* __restrict__ gain,
    const float* __restrict__ c1,
    const float* __restrict__ editor,
    const unsigned int* __restrict__ band_words,
    const unsigned char* __restrict__ band_left,
    const unsigned char* __restrict__ band_right) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    const int w = (int)P[P_W];
    const int h = (int)P[P_H];
    if (x >= w || y >= h) {
        return;
    }
    const int index = y * w + x;
    const int out_idx = index * 3;
    const float4 sample = src_linear[index];
    if (sample.w <= 0.5f) {
        out_rgb3[out_idx + 0] = 0.11f;
        out_rgb3[out_idx + 1] = 0.11f;
        out_rgb3[out_idx + 2] = 0.11f;
        return;
    }
    const float fx = P[P_RX] + ((float)x + 0.5f) / (float)w * P[P_RW];
    const float fy = P[P_RY] + ((float)y + 0.5f) / (float)h * P[P_RH];
    const float3 lin = make_float3(sample.x, sample.y, sample.z);

    float3 display;
    if (P[P_BYPASS] != 0.0f) {
        if (P[P_C1] != 0.0f) {
            display = c1_develop(P, c1, lin);
            display = output_banding(
                display, P, band_words, band_left, band_right, fx, fy);
        } else {
            display = make_float3(
                encode_srgb(P, luts, lin.x),
                encode_srgb(P, luts, lin.y),
                encode_srgb(P, luts, lin.z));
        }
    } else {
        const float3 c = linear_edits(lin, P, gain, index, fx, fy);
        if (P[P_C1] != 0.0f) {
            display = c1_develop(P, c1, c);
        } else {
            display = make_float3(
                encode_srgb(P, luts, c.x),
                encode_srgb(P, luts, c.y),
                encode_srgb(P, luts, c.z));
        }
    }

    display = develop_display_fn(
        display, P, luts, editor, band_words, band_left, band_right, fx, fy);
    out_rgb3[out_idx + 0] = clampf(display.x, 0.0f, 1.0f);
    out_rgb3[out_idx + 1] = clampf(display.y, 0.0f, 1.0f);
    out_rgb3[out_idx + 2] = clampf(display.z, 0.0f, 1.0f);
}

extern "C" __global__ __launch_bounds__(64)
void develop_camera_encode_kernel(
    const float4* __restrict__ src_linear,
    float4* __restrict__ cam_buf,
    float* __restrict__ norm_buf,
    const float* __restrict__ P,
    const float* __restrict__ gain,
    const float* __restrict__ c1) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    const int w = (int)P[P_W];
    const int h = (int)P[P_H];
    if (x >= w || y >= h) {
        return;
    }
    const int index = y * w + x;
    const float4 sample = src_linear[index];
    if (sample.w <= 0.5f) {
        cam_buf[index] = make_float4(-1.0f, -1.0f, -1.0f, -1.0f);
        norm_buf[index] = 0.0f;
        return;
    }
    const float fx = P[P_RX] + ((float)x + 0.5f) / (float)w * P[P_RW];
    const float fy = P[P_RY] + ((float)y + 0.5f) / (float)h * P[P_RH];
    const float3 lin = make_float3(sample.x, sample.y, sample.z);
    const float3 c = linear_edits(lin, P, gain, index, fx, fy);
    const float3 cam = c1_encode_camera_rgb(P, c1, c);
    const float norm = sqrtf(
        0.2126f * cam.x * cam.x + 0.7152f * cam.y * cam.y + 0.0722f * cam.z * cam.z);
    cam_buf[index] = make_float4(cam.x, cam.y, cam.z, norm);
    norm_buf[index] = norm;
}

extern "C" __global__ __launch_bounds__(64)
void gaussian_blur_h_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ weights,
    int w,
    int h,
    int half) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) {
        return;
    }
    const float* row = src + y * w;
    float acc = row[x] * weights[0];
    const int max_x = w - 1;
    for (int k = 1; k <= half; ++k) {
        int l = x - k;
        if (l < 0) {
            l = 0;
        }
        int r = x + k;
        if (r > max_x) {
            r = max_x;
        }
        acc += (row[l] + row[r]) * weights[k];
    }
    dst[y * w + x] = acc;
}

extern "C" __global__ __launch_bounds__(64)
void gaussian_blur_v_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ weights,
    int w,
    int h,
    int half) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) {
        return;
    }
    float acc = src[y * w + x] * weights[0];
    const int max_y = h - 1;
    for (int k = 1; k <= half; ++k) {
        int u = y - k;
        if (u < 0) {
            u = 0;
        }
        int d = y + k;
        if (d > max_y) {
            d = max_y;
        }
        acc += (src[u * w + x] + src[d * w + x]) * weights[k];
    }
    dst[y * w + x] = acc;
}

extern "C" __global__ __launch_bounds__(64)
void camera_usm_and_display_kernel(
    const float4* __restrict__ cam_buf,
    const float* __restrict__ norm_buf,
    const float* __restrict__ blur_buf,
    float* __restrict__ out_rgb3,
    const float* __restrict__ P,
    const float* __restrict__ luts,
    const float* __restrict__ c1,
    const float* __restrict__ editor,
    const unsigned int* __restrict__ band_words,
    const unsigned char* __restrict__ band_left,
    const unsigned char* __restrict__ band_right,
    float gain,
    float threshold,
    float halo) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    const int w = (int)P[P_W];
    const int h = (int)P[P_H];
    if (x >= w || y >= h) {
        return;
    }
    const int index = y * w + x;
    const int out_idx = index * 3;
    const float4 cam = cam_buf[index];
    if (cam.x < 0.0f) {
        out_rgb3[out_idx + 0] = 0.11f;
        out_rgb3[out_idx + 1] = 0.11f;
        out_rgb3[out_idx + 2] = 0.11f;
        return;
    }
    const float v = norm_buf[index];
    const float detail = v - blur_buf[index];
    const float clamped_detail = clampf(detail, -threshold, threshold);
    float sharpened = v + (detail - clamped_detail) * gain;
    if (halo > 0.0f) {
        float lo = v;
        float hi = v;
        const int y0 = y > 0 ? y - 1 : 0;
        const int y1 = y + 1 < h ? y + 1 : h - 1;
        const int x0 = x > 0 ? x - 1 : 0;
        const int x1 = x + 1 < w ? x + 1 : w - 1;
        for (int ny = y0; ny <= y1; ++ny) {
            for (int nx = x0; nx <= x1; ++nx) {
                const float nv = norm_buf[ny * w + nx];
                lo = fminf(lo, nv);
                hi = fmaxf(hi, nv);
            }
        }
        sharpened += (clampf(sharpened, lo, hi) - sharpened) * halo;
    }
    const float factor = clampf(sharpened / fmaxf(v, 1e-20f), 0.0f, 16.0f);
    const float3 sharp_cam = make_float3(cam.x * factor, cam.y * factor, cam.z * factor);

    const unsigned short* nodes = (const unsigned short*)(c1 + FILM_MAX * 3);
    float3 display = clut_sample(nodes, sharp_cam);
    const float fx = P[P_RX] + ((float)x + 0.5f) / (float)w * P[P_RW];
    const float fy = P[P_RY] + ((float)y + 0.5f) / (float)h * P[P_RH];
    display = develop_display_fn(
        display, P, luts, editor, band_words, band_left, band_right, fx, fy);
    out_rgb3[out_idx + 0] = clampf(display.x, 0.0f, 1.0f);
    out_rgb3[out_idx + 1] = clampf(display.y, 0.0f, 1.0f);
    out_rgb3[out_idx + 2] = clampf(display.z, 0.0f, 1.0f);
}

extern "C" __global__ __launch_bounds__(64)
void single_pixel_luma_kernel(
    const float* __restrict__ rgb3,
    float* __restrict__ luma_buf,
    int w,
    int h) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) {
        return;
    }
    const int index = y * w + x;
    const int off = index * 3;
    luma_buf[index] =
        (0.2126f * rgb3[off + 0] + 0.7152f * rgb3[off + 1] + 0.0722f * rgb3[off + 2])
        * 255.0f;
}

__device__ __forceinline__ void cmp_swap_f(float& a, float& b) {
    const float lo = fminf(a, b);
    const float hi = fmaxf(a, b);
    a = lo;
    b = hi;
}

extern "C" __global__ __launch_bounds__(64)
void single_pixel_nr_apply_kernel(
    float* __restrict__ rgb3,
    const float* __restrict__ luma_buf,
    int w,
    int h,
    float threshold) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) {
        return;
    }
    const int index = y * w + x;
    const float c = luma_buf[index];
    const int xm = x > 0 ? x - 1 : 0;
    const int xp = x + 1 < w ? x + 1 : w - 1;
    const int ym = y > 0 ? y - 1 : 0;
    const int yp = y + 1 < h ? y + 1 : h - 1;
    float v0 = luma_buf[ym * w + xm];
    float v1 = luma_buf[ym * w + x];
    float v2 = luma_buf[ym * w + xp];
    float v3 = luma_buf[y * w + xm];
    float v4 = luma_buf[y * w + xp];
    float v5 = luma_buf[yp * w + xm];
    float v6 = luma_buf[yp * w + x];
    float v7 = luma_buf[yp * w + xp];

    cmp_swap_f(v0, v2);
    cmp_swap_f(v1, v3);
    cmp_swap_f(v4, v6);
    cmp_swap_f(v5, v7);
    cmp_swap_f(v0, v4);
    cmp_swap_f(v1, v5);
    cmp_swap_f(v2, v6);
    cmp_swap_f(v3, v7);
    cmp_swap_f(v0, v1);
    cmp_swap_f(v2, v3);
    cmp_swap_f(v4, v5);
    cmp_swap_f(v6, v7);
    cmp_swap_f(v2, v4);
    cmp_swap_f(v3, v5);
    cmp_swap_f(v1, v4);
    cmp_swap_f(v3, v6);
    cmp_swap_f(v1, v2);
    cmp_swap_f(v3, v4);
    cmp_swap_f(v5, v6);

    const float median = (v3 + v4) * 0.5f;
    if (c > median + threshold) {
        const float f = c > 1.0f ? (median / c) : 1.0f;
        const int off = index * 3;
        rgb3[off + 0] = clampf(rgb3[off + 0] * f, 0.0f, 1.0f);
        rgb3[off + 1] = clampf(rgb3[off + 1] * f, 0.0f, 1.0f);
        rgb3[off + 2] = clampf(rgb3[off + 2] * f, 0.0f, 1.0f);
    }
}

extern "C" __global__ __launch_bounds__(64)
void display_usm_luma_kernel(
    const float* __restrict__ rgb3,
    float* __restrict__ luma_buf,
    int w,
    int h) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) {
        return;
    }
    const int index = y * w + x;
    const int off = index * 3;
    const float r = srgb_to_linear_exact(rgb3[off + 0]);
    const float g = srgb_to_linear_exact(rgb3[off + 1]);
    const float b = srgb_to_linear_exact(rgb3[off + 2]);
    luma_buf[index] = 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

extern "C" __global__ __launch_bounds__(64)
void display_usm_apply_kernel(
    float* __restrict__ rgb3,
    const float* __restrict__ luma_buf,
    const float* __restrict__ blur_buf,
    int w,
    int h,
    float gain,
    float threshold_lin,
    float halo) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) {
        return;
    }
    const int index = y * w + x;
    const float yc = luma_buf[index];
    float detail = yc - blur_buf[index];
    if (fabsf(detail) <= threshold_lin) {
        detail = 0.0f;
    } else {
        detail = (detail >= 0.0f ? 1.0f : -1.0f) * (fabsf(detail) - threshold_lin);
    }
    float v = yc + detail * gain;
    if (halo > 0.0f) {
        float lo = 1e30f;
        float hi = -1e30f;
        const int y0 = y > 0 ? y - 1 : 0;
        const int y1 = y + 1 < h ? y + 1 : h - 1;
        const int x0 = x > 0 ? x - 1 : 0;
        const int x1 = x + 1 < w ? x + 1 : w - 1;
        for (int ny = y0; ny <= y1; ++ny) {
            for (int nx = x0; nx <= x1; ++nx) {
                const float l = luma_buf[ny * w + nx];
                lo = fminf(lo, l);
                hi = fmaxf(hi, l);
            }
        }
        const float clamped = clampf(v, lo, hi);
        v = v * (1.0f - halo) + clamped * halo;
    }
    const float yn = clampf(v, 0.0f, 1.0f);
    if (fabsf(yn - yc) < 1e-6f) {
        return;
    }
    const int off = index * 3;
    const float r = srgb_to_linear_exact(rgb3[off + 0]);
    const float g = srgb_to_linear_exact(rgb3[off + 1]);
    const float b = srgb_to_linear_exact(rgb3[off + 2]);
    float sr;
    float sg;
    float sb;
    if (yc > 1e-4f) {
        const float f = clampf(yn / yc, 0.2f, 4.0f);
        sr = r * f;
        sg = g * f;
        sb = b * f;
    } else {
        const float d = yn - yc;
        sr = r + d;
        sg = g + d;
        sb = b + d;
    }
    rgb3[off + 0] = linear_to_srgb_exact(sr);
    rgb3[off + 1] = linear_to_srgb_exact(sg);
    rgb3[off + 2] = linear_to_srgb_exact(sb);
}

extern "C" __global__ __launch_bounds__(64)
void quantize_rgb3_u8_hist_kernel(
    const float* __restrict__ rgb3,
    uchar4* __restrict__ out_u8,
    unsigned int* __restrict__ hist,
    int w,
    int h,
    int bgra) {
    __shared__ unsigned int sh[1026];
    const int tid = (int)(threadIdx.y * blockDim.x + threadIdx.x);
    const int block_threads = (int)(blockDim.x * blockDim.y);
    if (hist != 0) {
        for (int i = tid; i < 1026; i += block_threads) {
            sh[i] = 0u;
        }
        __syncthreads();
    }

    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x < w && y < h) {
        const int index = y * w + x;
        const int off = index * 3;
        const unsigned char r =
            (unsigned char)(clampf(rgb3[off + 0], 0.0f, 1.0f) * 255.0f + 0.5f);
        const unsigned char g =
            (unsigned char)(clampf(rgb3[off + 1], 0.0f, 1.0f) * 255.0f + 0.5f);
        const unsigned char b =
            (unsigned char)(clampf(rgb3[off + 2], 0.0f, 1.0f) * 255.0f + 0.5f);
        out_u8[index] = bgra != 0
            ? make_uchar4(b, g, r, 255u)
            : make_uchar4(r, g, b, 255u);
        if (hist != 0) {
            atomicAdd(&sh[r], 1u);
            atomicAdd(&sh[256 + g], 1u);
            atomicAdd(&sh[512 + b], 1u);
            int luma = (int)(0.2126f * (float)r + 0.7152f * (float)g
                             + 0.0722f * (float)b);
            if (luma < 0) {
                luma = 0;
            }
            if (luma > 255) {
                luma = 255;
            }
            atomicAdd(&sh[768 + luma], 1u);
            if (r <= 1u && g <= 1u && b <= 1u) {
                atomicAdd(&sh[1024], 1u);
            }
            if (r >= 254u || g >= 254u || b >= 254u) {
                atomicAdd(&sh[1025], 1u);
            }
        }
    }

    if (hist != 0) {
        __syncthreads();
        for (int i = tid; i < 1026; i += block_threads) {
            const unsigned int v = sh[i];
            if (v != 0u) {
                atomicAdd(&hist[i], v);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(64)
void develop_resident_u8_hist_kernel(
    const float4* __restrict__ src_linear,
    uchar4* __restrict__ out_u8,
    unsigned int* __restrict__ hist,
    const float* __restrict__ P,
    const float* __restrict__ luts,
    const float* __restrict__ gain,
    const float* __restrict__ c1,
    const float* __restrict__ editor,
    const unsigned int* __restrict__ band_words,
    const unsigned char* __restrict__ band_left,
    const unsigned char* __restrict__ band_right,
    int bgra) {
    __shared__ unsigned int sh[1026];
    const int tid = (int)(threadIdx.y * blockDim.x + threadIdx.x);
    const int block_threads = (int)(blockDim.x * blockDim.y);
    if (hist != 0) {
        for (int i = tid; i < 1026; i += block_threads) {
            sh[i] = 0u;
        }
        __syncthreads();
    }

    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    const int w = (int)P[P_W];
    const int h = (int)P[P_H];
    if (x < w && y < h) {
        const int index = y * w + x;
        const float4 sample = src_linear[index];
        float3 display;
        if (sample.w <= 0.5f) {
            display = make_float3(0.11f, 0.11f, 0.11f);
        } else {
            const float fx = P[P_RX] + ((float)x + 0.5f) / (float)w * P[P_RW];
            const float fy = P[P_RY] + ((float)y + 0.5f) / (float)h * P[P_RH];
            const float3 lin = make_float3(sample.x, sample.y, sample.z);
            if (P[P_BYPASS] != 0.0f) {
                if (P[P_C1] != 0.0f) {
                    display = c1_develop(P, c1, lin);
                    display = output_banding(
                        display, P, band_words, band_left, band_right, fx, fy);
                } else {
                    display = make_float3(
                        encode_srgb(P, luts, lin.x),
                        encode_srgb(P, luts, lin.y),
                        encode_srgb(P, luts, lin.z));
                }
            } else {
                const float3 c = linear_edits(lin, P, gain, index, fx, fy);
                if (P[P_C1] != 0.0f) {
                    display = c1_develop(P, c1, c);
                } else {
                    display = make_float3(
                        encode_srgb(P, luts, c.x),
                        encode_srgb(P, luts, c.y),
                        encode_srgb(P, luts, c.z));
                }
            }
            display = develop_display_fn(
                display, P, luts, editor, band_words, band_left, band_right, fx, fy);
        }
        const unsigned char r =
            (unsigned char)(clampf(display.x, 0.0f, 1.0f) * 255.0f + 0.5f);
        const unsigned char g =
            (unsigned char)(clampf(display.y, 0.0f, 1.0f) * 255.0f + 0.5f);
        const unsigned char b =
            (unsigned char)(clampf(display.z, 0.0f, 1.0f) * 255.0f + 0.5f);
        out_u8[index] = bgra != 0
            ? make_uchar4(b, g, r, 255u)
            : make_uchar4(r, g, b, 255u);
        if (hist != 0) {
            atomicAdd(&sh[r], 1u);
            atomicAdd(&sh[256 + g], 1u);
            atomicAdd(&sh[512 + b], 1u);
            int luma = (int)(0.2126f * (float)r + 0.7152f * (float)g
                             + 0.0722f * (float)b);
            if (luma < 0) {
                luma = 0;
            }
            if (luma > 255) {
                luma = 255;
            }
            atomicAdd(&sh[768 + luma], 1u);
            if (r <= 1u && g <= 1u && b <= 1u) {
                atomicAdd(&sh[1024], 1u);
            }
            if (r >= 254u || g >= 254u || b >= 254u) {
                atomicAdd(&sh[1025], 1u);
            }
        }
    }

    if (hist != 0) {
        __syncthreads();
        for (int i = tid; i < 1026; i += block_threads) {
            const unsigned int v = sh[i];
            if (v != 0u) {
                atomicAdd(&hist[i], v);
            }
        }
    }
}

// End of develop_stage.hip — IMPLEMENTED, uncompiled without a local HIP SDK.


