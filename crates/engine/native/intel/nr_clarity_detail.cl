// Aurora Studio — Intel OpenCL C twin of the noise-reduction, clarity/structure
// and detail/histogram stages.
//
// IMPLEMENTED (SPIR-V/ZEBIN compilation pending local ocloc)
//
// Three production stages share one module because they run back to back on the
// same 8-bit display frame:
//
//   A. Noise reduction — twins of `native/cuda/nr_gpu.cu`
//        nr_luma_pad    : replicated-border luminance plane (f32, *255)
//        nr_luma_apply  : radius-1 bilateral luma NR, range LUT, 8 neighbours
//        nr_color_encode: display sRGB -> linear -> luma/chroma (L, U, V)
//        nr_color_h     : horizontal chroma range filter
//        nr_color_v     : vertical chroma range filter + linear-RGB rebuild
//
//   B. Clarity / structure — twin of `native/cuda/clarity_gpu.cu`
//        clarity_box_h  : horizontal box blur (clamped edges)
//        clarity_box_v  : vertical box blur (clamped edges)
//        clarity_structure8 : `clarity::shade_frame`'s squared structure gain
//      The grid-based fine/coarse clarity path (`clarity_blockavg`,
//      `clarity_upsample`, `clarity_gain_*`, the 16-bit twin) is a separate
//      INT-05 follow-up and is intentionally not in this module.
//
//   C. Detail + histogram — twin of `native/wgsl/detail_histogram.wgsl`
//        detail_sharpen_hist : [1 4 6 4 1]/16 separable gaussian, high-frequency
//                              boost, RGBA8 repack and the 256-bin R/G/B/luma
//                              histogram reduced through atomics
//
// Numerics
// --------
// Build with `-cl-std=CL2.0`, never with `-cl-fast-relaxed-math`,
// `-cl-mad-enable` or `-cl-unsafe-math-optimizations`. `#pragma clang fp
// contract(off)` is the OpenCL twin of the CUDA twins' `-fmad=false`: the CPU
// references are plain f32 without fused multiply-add, so the same expression
// order has to survive codegen. `round` here is OpenCL's/Clang's ties-away-
// from-zero `round`, which is what Rust's `f32::round` does (NOT `rint` and NOT
// `roundeven`); `fmin`/`fmax` reproduce `f32::clamp` including a NaN falling
// through, and the detail stage keeps the WGSL's `floor(x + 0.5)` byte rule
// where the WGSL uses it. The two stages differ on purpose: the detail sharpen
// quantises with `round`, the NR luma pass compares in floats and only
// quantises through a gain. Do not "unify" them.
//
// Kernel argument blocks (asserted below)
// ---------------------------------------
//   NrLumaParams    16 B  uint2 size; float strength; float _pad
//   NrColorParams   32 B  uint2 size; int radius; int step;
//                         float pz, pw, pz_chroma, pw_chroma
//   ClarityBlurParams 16 B uint2 size; int radius; int _pad
//   ClarityParams   16 B  uint2 size; float k; float _pad
//   DetailParams    16 B  uint2 size; float amount; float _pad
//
// `DetailParams` is byte-identical to `DETAIL_UNIFORM_BYTES` (16) in
// `gpu_crossplatform.rs` and to the WGSL `DetailParams`. Every struct is passed
// by value; the Level Zero host must set each argument size from `sizeof(...)`,
// never from a hand-written byte count.
//
// Build (Intel ocloc; `-spirv` for a portable module):
//   ocloc compile -file crates/engine/native/intel/nr_clarity_detail.cl \
//       -device dg2 -options " -cl-std=CL2.0"
//   ocloc compile -file crates/engine/native/intel/nr_clarity_detail.cl \
//       -spirv -device dg2 -options " -cl-std=CL2.0"
// `dg2` = Arc A-series (Xe-HPG), `adl` = Iris Xe (Gen12 LP), `mtl`/`lnl` =
// Core Ultra. `-cl-std=CL2.0` is required for `_Static_assert` (C11), which is
// what pins the argument-block sizes below. Pass
// `-cl-intel-greater-than-4GB-buffer-required` only if the host really allocates
// >4 GiB buffers; the index arithmetic below assumes the default small-buffer
// addressing.
//
// Dispatch (work-items; 2-D unless noted, `w`/`h` are the frame size):
//   nr_luma_pad        ceil((w+2)/16) x ceil((h+2)/16)
//   nr_luma_apply      ceil(w/16) x ceil(h/16)
//   nr_color_encode    ceil(w*h/256) x 1
//   nr_color_h/_v      ceil(w/16) x ceil(h/16)
//   clarity_box_h/_v   ceil(w/16) x ceil(h/16)
//   clarity_structure8 ceil(w/16) x ceil(h/16)
//   detail_sharpen_hist ceil(w/16) x ceil(h/16)
// Out-of-frame work-items are guarded, not assumed away, so the ceilings are
// safe. Order matters: nr_luma_pad -> nr_luma_apply, then (optionally) the
// color triple, then clarity, then detail.
//
// Intel Xe notes: subgroups, SLM and USM
// --------------------------------------
// * Execution width. Arc (Xe-HPG) and Iris Xe (Gen12 LP) issue work-items in
//   SIMD8 or SIMD16 subgroups; a 16x16 work-group is therefore 32 SIMD8 or 16
//   SIMD16 subgroups. At SIMD16 one work-group row of 16 consecutive work-items
//   is exactly one subgroup, so the SLM tile rows below (`DETAIL_PITCH = 20`,
//   `NR_PITCH = 18` floats) are read by consecutive lanes at consecutive
//   addresses: SLM bank = address/4 mod 32 walks one bank per lane, which is
//   the conflict-free "consecutive" pattern on both Arc and Iris Xe. The
//   cooperative tile loads are coalesced along x for the same reason. The
//   `reqd_work_group_size` attributes let ocloc fix the SIMD width per kernel
//   instead of guessing from a runtime work-group size.
// * SLM budget. `detail_sharpen_hist` holds 20x20 f32 luma + 20x16 f32
//   horizontally blurred + 1024 u32 bins = 6976 B per work-group, far below
//   the 64 KiB per-work-group limit of both families, so occupancy is limited
//   by the 256 work-items and not by SLM.
// * SLM reduction instead of subgroup intrinsics. The histogram could use
//   `sub_group_ballot`/`sub_group_reduce_add`, but those need
//   `cl_intel_subgroups` (or CL 2.1 subgroup support) enabled at build time.
//   The module stays on a plain CL 2.0 atomics reduction so one binary loads on
//   every Level Zero driver; the per-bin cost is four local atomics per pixel
//   and 1024 global atomics per work-group, which is noise next to the gaussian.
// * USM. Every pointer is a USM allocation (`zeMemAllocDevice` /
//   `zeMemAllocShared`, 64-byte aligned at minimum) or a cl_mem wrapper
//   resolved by the runtime. `uchar4` needs 4-byte alignment, `float4` 16-byte;
//   a 64-byte USM base satisfies both at index 0. If the host sub-allocates
//   from one block, keep offsets a multiple of 16 (and prefer 64 for the
//   per-row base of a plane the kernels walk with `uchar4` loads). All pitches
//   are exactly `size.x` elements — no row padding — matching the WGSL storage
//   buffers and the CUDA twins. On a little-endian device (every Intel GPU)
//   `uchar4` is byte-identical to the WGSL twin's packed
//   `r | g << 8 | b << 16 | a << 24` u32, so the two can share one buffer.
// * Interleaved RGB. `nr_*` take the display-sRGB RGB plane as three
//   consecutive f32 per pixel, i.e. CUDA's 12-byte `float3` layout. Do NOT bind
//   an OpenCL `float3*`: `float3` is 16-byte sized and would stride wrongly.
//   Index raw floats, as below.
// * In-place and ordering. `nr_luma_apply` writes the RGB plane it reads, so
//   the luminance plane is built by a separate dispatch (`nr_luma_pad`) first —
//   exactly the CUDA two-kernel split. `detail_sharpen_hist` reads `src` halos
//   while it writes `dst`, so it REQUIRES distinct buffers (`restrict`); the
//   WGSL twin already binds separate source/output buffers and keeps the luma
//   planes in between, which this single dispatch replaces.
// * Not ported here: the `single` isolated-pixel median blend of
//   `detail_gpu.cu`'s `luminance_nr_kernel` (a different NR variant on the
//   detail stage's luma plane), and the 16-bit linear twins.

#pragma clang fp contract(off)

#define NR_TILE 16
#define NR_HALO 1
#define NR_PITCH (NR_TILE + 2 * NR_HALO) /* 18 */

#define DETAIL_TILE 16
#define DETAIL_HALO 2
#define DETAIL_PITCH (DETAIL_TILE + 2 * DETAIL_HALO) /* 20 */
#define DETAIL_THREADS (DETAIL_TILE * DETAIL_TILE)   /* 256 */

#define HIST_BINS 1024

typedef struct NrLumaParams {
    uint2 size;
    float strength; /* 0 disables the blend, 1 = the full bilateral result */
    float _pad;
} NrLumaParams;

typedef struct NrColorParams {
    uint2 size;
    int radius;
    int step;
    float pz;
    float pw;
    float pz_chroma;
    float pw_chroma;
} NrColorParams;

typedef struct ClarityBlurParams {
    uint2 size;
    int radius;
    int _pad;
} ClarityBlurParams;

typedef struct ClarityParams {
    uint2 size;
    float k; /* structure strength; 0 disables the gain */
    float _pad;
} ClarityParams;

typedef struct DetailParams {
    uint2 size;
    float amount; /* sharpen gain; 0 disables the boost (identity) */
    float _pad;
} DetailParams;

_Static_assert(sizeof(NrLumaParams) == 16, "NrLumaParams must stay 16 bytes");
_Static_assert(sizeof(NrColorParams) == 32, "NrColorParams must stay 32 bytes");
_Static_assert(sizeof(ClarityBlurParams) == 16,
               "ClarityBlurParams must stay 16 bytes");
_Static_assert(sizeof(ClarityParams) == 16, "ClarityParams must stay 16 bytes");
_Static_assert(sizeof(DetailParams) == 16,
               "DetailParams must stay 16 bytes (DETAIL_UNIFORM_BYTES)");

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

static inline float nr_clamp01(float v) { return fmin(fmax(v, 0.0f), 1.0f); }

/* Replicated-border luminance, in 0..255. `rgb` is 3 interleaved f32/px. */
static inline float nr_luma255(__global const float *rgb, int i) {
    return (0.2126f * rgb[3 * i + 0] + 0.7152f * rgb[3 * i + 1]
            + 0.0722f * rgb[3 * i + 2])
           * 255.0f;
}

static inline float nr_srgb_to_linear(float v) {
    v = nr_clamp01(v);
    return v <= 0.04045f ? v / 12.92f : pow((v + 0.055f) / 1.055f, 2.4f);
}

static inline float nr_linear_to_srgb(float v) {
    return v <= 0.0031308f ? v * 12.92f
                           : 1.055f * pow(v, 1.0f / 2.4f) - 0.055f;
}

/* One range-filter tap weight, shared verbatim by the H and V chroma passes:
 *   w_l = t_l2 / (dl^2 * dl^2 + t_l2)
 *   w_c = t_c / (max(0.17887762*du^2, 0.3776723*dv^2) + t_c)
 *   w   = max(w_l * w_c - 0.01, 0) */
static inline float nr_chroma_weight(float lc, float t_l2, float t_c,
                                     float u_lc, float v_lc, float li,
                                     float ui, float vi) {
    const float dl = lc - li;
    const float du = u_lc - ui * li;
    const float dv = v_lc - vi * li;
    const float dl2 = dl * dl;
    const float dc = fmax(0.17887762f * du * du, 0.3776723f * dv * dv);
    const float w_l = t_l2 / (dl2 * dl2 + t_l2);
    const float w_c = t_c / (dc + t_c);
    return fmax(w_l * w_c - 0.01f, 0.0f);
}

/* One bilateral tap. `lut` is the 1024+1 entry range table the host builds;
 * `spatial` is the fixed 8-neighbour spatial weight. */
static inline float nr_bilateral_weight(float c, float l,
                                        __global const float *lut,
                                        float spatial) {
    const float ad = fabs(l - c) * 4.0f;
    const int i0 = min((int)ad, 1023);
    const float t = ad - (float)i0;
    const float range = lut[i0] + (lut[i0 + 1] - lut[i0]) * t;
    return range * spatial;
}

// ---------------------------------------------------------------------------
// A. Noise reduction — luminance
// ---------------------------------------------------------------------------

/* Replicated-border luminance plane, identical to `padded_luma_f32` and to the
 * CUDA `nr_luma_pad_kernel`. `pad` is (w + 2) x (h + 2) f32.
 * `params.strength` is unused here and kept so one 16-byte block serves both
 * entries of the stage. */
__attribute__((reqd_work_group_size(NR_TILE, NR_TILE, 1)))
__kernel void nr_luma_pad(__global const float *restrict rgb,
                          __global float *restrict pad,
                          const NrLumaParams params) {
    const int w = (int)params.size.x;
    const int h = (int)params.size.y;
    if (w <= 0 || h <= 0) {
        return;
    }
    const int pw = w + 2;
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= pw || y >= h + 2) {
        return;
    }
    const int sx = min(max(x - 1, 0), w - 1);
    const int sy = min(max(y - 1, 0), h - 1);
    pad[y * pw + x] = nr_luma255(rgb, sy * w + sx);
}

/* Radius-1 bilateral luma NR, identical to `stage_luminance_nr_f32` and to the
 * CUDA `nr_luma_apply_kernel`.
 *
 * SLM tile: each work-group stages its 18x18 slice of the *padded* luminance
 * plane once, so the eight neighbours of every pixel come from shared memory
 * instead of the 9x global re-read the naive form performs. The padded plane is
 * read-only in this dispatch (the passes are split, as in CUDA), so the tile is
 * race-free even though `rgb` is rewritten in place. Tile coordinates: pixel
 * (x, y) is pad (y + 1, x + 1), which is tile (ly + 1, lx + 1); the 3x3 window
 * reaches tile (ly + 2, lx + 2), always inside the 18x18 tile.
 *
 * Eight taps are written out in the CUDA kernel's order with the CUDA kernel's
 * spatial weights (1/3 on the diagonals, 1/2 on the edges); the accumulation
 * order is what keeps the f32 result reproducible. */
__attribute__((reqd_work_group_size(NR_TILE, NR_TILE, 1)))
__kernel void nr_luma_apply(__global float *restrict rgb,
                            __global const float *restrict pad,
                            __global const float *restrict lut,
                            const NrLumaParams params) {
    __local float tile[NR_PITCH][NR_PITCH];

    const int w = (int)params.size.x;
    const int h = (int)params.size.y;
    if (w <= 0 || h <= 0) {
        return;
    }
    const int pw = w + 2;
    const int lx = (int)get_local_id(0);
    const int ly = (int)get_local_id(1);
    const int bx = (int)get_group_id(0) * NR_TILE;
    const int by = (int)get_group_id(1) * NR_TILE;
    const int x = bx + lx;
    const int y = by + ly;

    /* Cooperative 18x18 load from the padded plane. The clamp only ever bites
     * on rows/columns owned by work-items past the frame edge, whose values
     * are never consumed by an active pixel. */
    for (int ty = ly; ty < NR_PITCH; ty += NR_TILE) {
        const int py = min(by + ty, h + 1);
        for (int tx = lx; tx < NR_PITCH; tx += NR_TILE) {
            const int px = min(bx + tx, w + 1);
            tile[ty][tx] = pad[py * pw + px];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (x >= w || y >= h) {
        return; /* no later barrier, so a partial tail work-group is safe */
    }

    const float c = tile[ly + 1][lx + 1];
    float num = c;
    float den = 1.0f;

    /* k0 (-1,-1) 1/3 */
    {
        const float l = tile[ly + 0][lx + 0];
        const float wt = nr_bilateral_weight(c, l, lut, 1.0f / 3.0f);
        num += wt * l;
        den += wt;
    }
    /* k1 (0,-1) 1/2 */
    {
        const float l = tile[ly + 0][lx + 1];
        const float wt = nr_bilateral_weight(c, l, lut, 0.5f);
        num += wt * l;
        den += wt;
    }
    /* k2 (1,-1) 1/3 */
    {
        const float l = tile[ly + 0][lx + 2];
        const float wt = nr_bilateral_weight(c, l, lut, 1.0f / 3.0f);
        num += wt * l;
        den += wt;
    }
    /* k3 (-1,0) 1/2 */
    {
        const float l = tile[ly + 1][lx + 0];
        const float wt = nr_bilateral_weight(c, l, lut, 0.5f);
        num += wt * l;
        den += wt;
    }
    /* k4 (1,0) 1/2 */
    {
        const float l = tile[ly + 1][lx + 2];
        const float wt = nr_bilateral_weight(c, l, lut, 0.5f);
        num += wt * l;
        den += wt;
    }
    /* k5 (-1,1) 1/3 */
    {
        const float l = tile[ly + 2][lx + 0];
        const float wt = nr_bilateral_weight(c, l, lut, 1.0f / 3.0f);
        num += wt * l;
        den += wt;
    }
    /* k6 (0,1) 1/2 */
    {
        const float l = tile[ly + 2][lx + 1];
        const float wt = nr_bilateral_weight(c, l, lut, 0.5f);
        num += wt * l;
        den += wt;
    }
    /* k7 (1,1) 1/3 */
    {
        const float l = tile[ly + 2][lx + 2];
        const float wt = nr_bilateral_weight(c, l, lut, 1.0f / 3.0f);
        num += wt * l;
        den += wt;
    }

    float target = den > 1e-6f ? num / den : c;
    target = c + (target - c) * params.strength;
    const float new_l = fmin(fmax(target, 0.0f), 255.0f);
    if (fabs(new_l - c) >= 1e-3f) {
        const float f = c > 1.0f ? new_l / c : 1.0f;
        const int i = y * w + x;
        rgb[3 * i + 0] = nr_clamp01(rgb[3 * i + 0] * f);
        rgb[3 * i + 1] = nr_clamp01(rgb[3 * i + 1] * f);
        rgb[3 * i + 2] = nr_clamp01(rgb[3 * i + 2] * f);
    }
}

// ---------------------------------------------------------------------------
// B. Noise reduction — chroma (C1 ColorNoise2012 / LABRangeFilter2012)
// ---------------------------------------------------------------------------

/* Display sRGB -> linear -> (L, U, V) with
 *   l = max(0.299r + 0.587g + 0.114b, 0) + 35.759254
 *   u = (r - g) / l,  v = (b - g) / l
 * The chroma is therefore luma-normalised, which is what makes the range
 * filter below scale-invariant. */
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void nr_color_encode(__global const float *restrict rgb,
                              __global float *restrict pl,
                              __global float *restrict pu,
                              __global float *restrict pv,
                              const uint count) {
    const uint i = (uint)get_global_id(0);
    if (i >= count) {
        return;
    }
    const float r = nr_srgb_to_linear(rgb[3 * i + 0]) * 65535.0f;
    const float g = nr_srgb_to_linear(rgb[3 * i + 1]) * 65535.0f;
    const float b = nr_srgb_to_linear(rgb[3 * i + 2]) * 65535.0f;
    const float l = fmax(0.299f * r + 0.587f * g + 0.114f * b, 0.0f) + 35.759254f;
    const float inv_l = 1.0f / l;
    pl[i] = l;
    pu[i] = (r - g) * inv_l;
    pv[i] = (b - g) * inv_l;
}

/* Horizontal range-filter pass. `L` is unchanged, so only U/V are rewritten
 * into the `hpu`/`hpv` planes. A zero `step` is clamped to 1; CUDA would spin
 * forever on it, and the host must never pass it anyway.
 *
 * No SLM tile: `radius` is a runtime value (the C1 slider maps it linearly), so
 * the block would have to be sized for the worst case and would usually waste
 * more SLM than the L1 the strided reads hit. The vertical pass has the same
 * shape, so it gets the same treatment. The 5-tap gaussian in part D is the
 * stage with a fixed footprint and therefore the SLM tile. */
__attribute__((reqd_work_group_size(16, 16, 1)))
__kernel void nr_color_h(__global const float *restrict pl,
                         __global const float *restrict pu,
                         __global const float *restrict pv,
                         __global float *restrict hpu,
                         __global float *restrict hpv,
                         const NrColorParams params) {
    const int w = (int)params.size.x;
    const int h = (int)params.size.y;
    if (w <= 0 || h <= 0) {
        return;
    }
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= w || y >= h) {
        return;
    }
    const int row = y * w;
    const int i = row + x;
    const float lc = pl[i];
    const float uc = pu[i];
    const float vc = pv[i];
    const float t_root = fmax(params.pz + params.pw * lc, 1.0f);
    const float t_l2 = t_root * t_root;
    const float t_c = fmax(params.pz_chroma + params.pw_chroma * lc, 1.0f);
    const float u_lc = uc * lc;
    const float v_lc = vc * lc;
    const int step = params.step > 0 ? params.step : 1;

    float sum_u = 0.0f;
    float sum_v = 0.0f;
    float sum_w = 0.0f;
    for (int off = -params.radius; off <= params.radius; off += step) {
        const int nx = min(max(x + off, 0), w - 1);
        const int j = row + nx;
        const float li = pl[j];
        const float ui = pu[j];
        const float vi = pv[j];
        const float wt = nr_chroma_weight(lc, t_l2, t_c, u_lc, v_lc, li, ui, vi);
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

/* Vertical range-filter pass plus the linear-RGB rebuild:
 *   g = l - 0.299*ul - 0.114*vl - 35.759254
 *   (r0, g0, b0) = max(., 1) of (ul + g, g, vl + g)
 *   sc = min((l - (35.759254 - 1)) / (max(luma601(r0,g0,b0), 0) + 1), 1.5)
 *   out = linear_to_srgb(clamp01(x * sc / 65535))
 * The `sc` ceiling of 1.5 is the CUDA twin's highlight head room; keep it. */
__attribute__((reqd_work_group_size(16, 16, 1)))
__kernel void nr_color_v(__global const float *restrict pl,
                         __global const float *restrict hpu,
                         __global const float *restrict hpv,
                         __global float *restrict rgb,
                         const NrColorParams params) {
    const int w = (int)params.size.x;
    const int h = (int)params.size.y;
    if (w <= 0 || h <= 0) {
        return;
    }
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= w || y >= h) {
        return;
    }
    const int i = y * w + x;
    const float lc = pl[i];
    const float uc = hpu[i];
    const float vc = hpv[i];
    const float t_root = fmax(params.pz + params.pw * lc, 1.0f);
    const float t_l2 = t_root * t_root;
    const float t_c = fmax(params.pz_chroma + params.pw_chroma * lc, 1.0f);
    const float u_lc = uc * lc;
    const float v_lc = vc * lc;
    const int step = params.step > 0 ? params.step : 1;

    float sum_u = 0.0f;
    float sum_v = 0.0f;
    float sum_w = 0.0f;
    for (int off = -params.radius; off <= params.radius; off += step) {
        const int ny = min(max(y + off, 0), h - 1);
        const int j = ny * w + x;
        const float li = pl[j];
        const float ui = hpu[j];
        const float vi = hpv[j];
        const float wt = nr_chroma_weight(lc, t_l2, t_c, u_lc, v_lc, li, ui, vi);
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
    const float r0 = fmax(ul + g, 1.0f);
    const float g0 = fmax(g, 1.0f);
    const float b0 = fmax(vl + g, 1.0f);
    const float sc =
        fmin((lc - (35.759254f - 1.0f))
                 / (fmax(0.299f * r0 + 0.587f * g0 + 0.114f * b0, 0.0f) + 1.0f),
             1.5f);
    rgb[3 * i + 0] = nr_linear_to_srgb(nr_clamp01(r0 * sc / 65535.0f));
    rgb[3 * i + 1] = nr_linear_to_srgb(nr_clamp01(g0 * sc / 65535.0f));
    rgb[3 * i + 2] = nr_linear_to_srgb(nr_clamp01(b0 * sc / 65535.0f));
}

// ---------------------------------------------------------------------------
// C. Clarity / structure
// ---------------------------------------------------------------------------

/* Horizontal separable box blur with clamped edges; mirrors
 * `clarity::box_blur`. `radius == 0` falls out of the loop as an exact copy
 * (weight 1/(2*0+1) = 1), so no special case is needed. */
__attribute__((reqd_work_group_size(16, 16, 1)))
__kernel void clarity_box_h(__global const float *restrict src,
                            __global float *restrict dst,
                            const ClarityBlurParams params) {
    const int w = (int)params.size.x;
    const int h = (int)params.size.y;
    if (w <= 0 || h <= 0) {
        return;
    }
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= w || y >= h) {
        return;
    }
    const int base = y * w;
    const float inv = 1.0f / (float)(2 * params.radius + 1);
    float sum = 0.0f;
    for (int k = -params.radius; k <= params.radius; ++k) {
        sum += src[base + min(max(x + k, 0), w - 1)];
    }
    dst[base + x] = sum * inv;
}

/* Vertical box blur with clamped edges; mirrors `clarity::box_blur`. */
__attribute__((reqd_work_group_size(16, 16, 1)))
__kernel void clarity_box_v(__global const float *restrict src,
                            __global float *restrict dst,
                            const ClarityBlurParams params) {
    const int w = (int)params.size.x;
    const int h = (int)params.size.y;
    if (w <= 0 || h <= 0) {
        return;
    }
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= w || y >= h) {
        return;
    }
    const float inv = 1.0f / (float)(2 * params.radius + 1);
    float sum = 0.0f;
    for (int k = -params.radius; k <= params.radius; ++k) {
        sum += src[min(max(y + k, 0), h - 1) * w + x];
    }
    dst[y * w + x] = sum * inv;
}

/* Structure gain on an 8-bit RGBA frame; mirrors `clarity::shade_frame` and the
 * CUDA `clarity_structure8_kernel`.
 *   t = 1 + (luma - low) * (k / max(low, 1e-3));  t = max(t, 0);  s = t * t
 * Every channel is scaled by `s` and re-quantised with the CPU's
 * `clamp(v, 0, 1) * 255 + 0.5` truncation (not `round`). `luma` and `low` are
 * the planes `clarity_box_h` -> `clarity_box_v` produce. */
__attribute__((reqd_work_group_size(16, 16, 1)))
__kernel void clarity_structure8(__global uchar4 *restrict rgba,
                                 __global const float *restrict luma,
                                 __global const float *restrict low,
                                 const ClarityParams params) {
    const int w = (int)params.size.x;
    const int h = (int)params.size.y;
    if (w <= 0 || h <= 0) {
        return;
    }
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= w || y >= h) {
        return;
    }
    const int i = y * w + x;
    const float lo = low[i];
    float t = 1.0f + (luma[i] - lo) * (params.k / fmax(lo, 1e-3f));
    if (t < 0.0f) {
        t = 0.0f;
    }
    const float s = t * t;
    const float inv255 = 1.0f / 255.0f;
    uchar4 p = rgba[i];
    p.x = (uchar)(fmin(fmax((float)p.x * inv255 * s, 0.0f), 1.0f) * 255.0f
                  + 0.5f);
    p.y = (uchar)(fmin(fmax((float)p.y * inv255 * s, 0.0f), 1.0f) * 255.0f
                  + 0.5f);
    p.z = (uchar)(fmin(fmax((float)p.z * inv255 * s, 0.0f), 1.0f) * 255.0f
                  + 0.5f);
    rgba[i] = p;
}

// ---------------------------------------------------------------------------
// D. Detail (5-tap gaussian sharpen) + histogram
// ---------------------------------------------------------------------------

static inline float dt_luma_of(uchar4 px) {
    return 0.2126f * (float)px.x + 0.7152f * (float)px.y
           + 0.0722f * (float)px.z;
}

/* `u32(clamp(round(v), 0, 255))`: OpenCL `round` is ties away from zero, which
 * is what Rust's `f32::round` (and therefore the CPU oracle) does. */
static inline uchar dt_quantize_u8(float v) {
    return (uchar)clamp(round(v), 0.0f, 255.0f);
}

/* One dispatch replaces the WGSL module's `blur_h` + `blur_v` +
 * `sharpen_hist`, and drops both f32 luma planes:
 *
 *   1. stage a 20x20 luma tile (16x16 block + 2-pixel halo, clamp-to-edge) —
 *      [1 4 6 4 1]/16 needs exactly the +/-2 taps;
 *   2. horizontal 5-tap into a 20x16 SLM column store, so the vertical 5-tap
 *      for pixel row r reads hb[r .. r + 4] — the same two-pass separable
 *      result the WGSL twin writes to `luma_h` and `luma_v`;
 *   3. high-frequency boost, the 0.05 dead band, the per-pixel gain and the
 *      256-bin R/G/B/luma histogram, with 1024 local bins reduced to the global
 *      buffer once per work-group.
 *
 * Weights are [1 4 6 4 1]/16 accumulated left to right, exactly the CPU
 * `gaussian_axis` order, then scaled by 0.0625. The histogram layout is
 * [0,256) red, [256,512) green, [512,768) blue, [768,1024) luma of the *output*
 * byte values; `hist` must arrive zeroed (the caller clears it per dispatch,
 * as with the WGSL binding). `dst` must be distinct from `src`: the halo reads
 * of `src` would otherwise race the stores of a neighbouring work-group.
 *
 * Every work-item reaches all three barriers, so a tail work-group that is
 * partly outside the frame simply skips its pixel work instead of returning. */
__attribute__((reqd_work_group_size(DETAIL_TILE, DETAIL_TILE, 1)))
__kernel void detail_sharpen_hist(__global const uchar4 *restrict src,
                                  __global uchar4 *restrict dst,
                                  __global uint *restrict hist,
                                  const DetailParams params) {
    __local float tile[DETAIL_PITCH][DETAIL_PITCH];
    __local float hb[DETAIL_PITCH][DETAIL_TILE];
    __local uint bins[HIST_BINS];

    const int w = (int)params.size.x;
    const int h = (int)params.size.y;
    /* The same parameters are visible to the whole work-group, so this return
     * cannot split a barrier. */
    if (w <= 0 || h <= 0) {
        return;
    }

    const int lx = (int)get_local_id(0);
    const int ly = (int)get_local_id(1);
    const int lid = ly * DETAIL_TILE + lx;
    const int bx = (int)get_group_id(0) * DETAIL_TILE;
    const int by = (int)get_group_id(1) * DETAIL_TILE;
    const int gx = bx + lx;
    const int gy = by + ly;
    const int max_x = w - 1;
    const int max_y = h - 1;

    /* Clear the local bins and stage the luma tile; both are independent, so a
     * single barrier covers them (a barrier fences all SLM traffic). */
    for (int i = lid; i < HIST_BINS; i += DETAIL_THREADS) {
        bins[i] = 0u;
    }
    for (int ty = ly; ty < DETAIL_PITCH; ty += DETAIL_TILE) {
        const int sy = min(max(by + ty - DETAIL_HALO, 0), max_y);
        for (int tx = lx; tx < DETAIL_PITCH; tx += DETAIL_TILE) {
            const int sx = min(max(bx + tx - DETAIL_HALO, 0), max_x);
            tile[ty][tx] = dt_luma_of(src[sy * w + sx]);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    /* Horizontal pass. Column `lx` owns rows ly and ly + 16, the two rows of
     * the 20-row tile the 16 work-group rows do not already cover. */
    for (int r = ly; r < DETAIL_PITCH; r += DETAIL_TILE) {
        hb[r][lx] = (tile[r][lx] + 4.0f * tile[r][lx + 1]
                     + 6.0f * tile[r][lx + 2] + 4.0f * tile[r][lx + 3]
                     + tile[r][lx + 4])
                    * 0.0625f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (gx < w && gy < h) {
        const float current = tile[ly + DETAIL_HALO][lx + DETAIL_HALO];
        const float low = (hb[ly + 0][lx] + 4.0f * hb[ly + 1][lx]
                           + 6.0f * hb[ly + 2][lx] + 4.0f * hb[ly + 3][lx]
                           + hb[ly + 4][lx])
                          * 0.0625f;
        const float goal =
            clamp(current + (current - low) * params.amount, 0.0f, 255.0f);
        const int index = gy * w + gx;
        const uchar4 px = src[index];
        uchar r = px.x;
        uchar g = px.y;
        uchar b = px.z;
        /* Same dead band as `mock/detail.rs`: a change under 1/20 of a code
         * value is not written back. */
        if (fabs(goal - current) >= 0.05f) {
            float f = 1.0f;
            if (current > 1.0f) {
                f = goal / current;
            }
            r = dt_quantize_u8((float)r * f);
            g = dt_quantize_u8((float)g * f);
            b = dt_quantize_u8((float)b * f);
        }
        dst[index] = (uchar4)(r, g, b, px.w);

        atomic_add(&bins[r], 1u);
        atomic_add(&bins[256u + g], 1u);
        atomic_add(&bins[512u + b], 1u);
        const uint luma_bin =
            (uint)clamp(0.2126f * (float)r + 0.7152f * (float)g
                            + 0.0722f * (float)b,
                        0.0f, 255.0f);
        atomic_add(&bins[768u + luma_bin], 1u);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    /* One global atomic per non-empty bin per work-group, the WGSL twin's
     * reduction shape. On Arc/Iris Xe the local bins sit in SLM and the global
     * adds land in the L3 atomic path, so the contention is 1024/max 256 per
     * work-group, not per pixel. */
    for (int i = lid; i < HIST_BINS; i += DETAIL_THREADS) {
        const uint value = bins[i];
        if (value != 0u) {
            atomic_add(&hist[i], value);
        }
    }
}
