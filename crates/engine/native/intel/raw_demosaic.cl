// Aurora Studio — Intel OpenCL C twin of the RAW Bayer demosaic stage.
//
// IMPLEMENTED (SPIR-V/ZEBIN compilation pending local ocloc)
//
// Twin of `crates/engine/native/wgsl/raw_demosaic.wgsl` and of
// `demosaic_bayer_cpu_ref` in `crates/engine/src/gpu_crossplatform.rs`: the
// Malvar-He-Cutler (ICASSP 2004) gradient-corrected 5x5 linear interpolation
// over mirrored borders. Like the WGSL twin this is a high-quality linear
// reference, not a claim about Capture One's own demosaic.
//
// Input is one linear f32 sample per photosite. Black-level subtraction and
// normalisation happen in the caller (`aurora_raw` hands over camera-linear
// samples); this kernel only interpolates. Output is RGBA f32 with alpha 1.0.
//
// CFA codes: 0 = red, 1 = green, 2 = blue.
//
// The 2x2 phase of a pattern is packed into one u32, low nibble first:
//   nibble 0 = (x even, y even)   nibble 1 = (x odd, y even)
//   nibble 2 = (x even, y odd)    nibble 3 = (x odd, y odd)
//   RGGB = 0x2110  BGGR = 0x0112  GRBG = 0x1201  GBRG = 0x1021
// Keep in sync with `CfaPattern::packed` in the Rust twin.
//
// Numerics
// --------
// Build with `-cl-std=CL2.0` and never with `-cl-fast-relaxed-math`,
// `-cl-mad-enable` or `-cl-unsafe-math-optimizations`. `#pragma clang fp
// contract(off)` keeps the compiler from contracting the 5x5 sums into FMA,
// so the left-to-right term order below is the order the CPU oracle
// evaluates. There is no `round` in this stage; `dm_mirror_index` is the only
// edge rule and it is the CPU's, branch for branch (`-1 -> 1`, `n -> n-2`,
// clamp, and a one-pixel axis pins to 0).
//
// Kernel argument block (16 bytes, asserted below)
// ------------------------------------------------
//   offset 0  uint2 size      width, height
//   offset 8  uint  pattern   CfaPattern selector: 0 RGGB, 1 BGGR, 2 GRBG, 3 GBRG
//   offset 12 uint  _pad      explicit padding, keeps the block at 16 B
//
// Byte-identical to the WGSL `DemosaicParams` and to `DEMOSAIC_UNIFORM_BYTES`
// (16) in `gpu_crossplatform.rs`. The struct is passed by value; the Level Zero
// host must set the argument size from `sizeof(DemosaicParams)`, never from a
// hand-written 16.
//
// Build (Intel ocloc; `-spirv` for a portable module):
//   ocloc compile -file crates/engine/native/intel/raw_demosaic.cl \
//       -device dg2 -options " -cl-std=CL2.0"
//   ocloc compile -file crates/engine/native/intel/raw_demosaic.cl \
//       -spirv -device dg2 -options " -cl-std=CL2.0"
// `dg2` = Arc A-series (Xe-HPG), `adl` = Iris Xe (Gen12 LP).
// `-cl-std=CL2.0` is not optional: `_Static_assert` is C11 and the kernel
// argument block has to be size-checked at compile time, which is what the
// Rust host's `DEMOSAIC_UNIFORM_BYTES` relies on.
//
// USM / Level Zero
// ----------------
// `bayer` and `rgba_out` are either USM allocations (`zeMemAllocDevice` /
// `zeMemAllocShared`, 64-byte aligned at minimum) or cl_mem wrappers resolved
// to a device pointer. The f32 plane needs 4-byte alignment only; the
// `float4` store needs 16-byte alignment, which the 64-byte USM base gives
// element 0 for free. If the host sub-allocates from one USM block, keep the
// byte offset a multiple of 16. Row pitch is exactly `size.x` elements on both
// planes (no padding), the same layout the WGSL storage buffers use.
//
// Work-group: 8x8 = 64 work-items, matching the WGSL `@workgroup_size(8, 8)`.
// On Arc / Iris Xe that is eight SIMD8 or four SIMD16 subgroups per work-group;
// the 5x5 taps are read straight from global memory because the mirror rule
// makes a block tile of 12x12 nearly as large as the 8x8 output it feeds.
// Neighbouring work-items read neighbouring samples, so the L1/L2 read path
// still coalesces along x.

#pragma clang fp contract(off)

typedef struct DemosaicParams {
    uint2 size;    /* .x = width, .y = height */
    uint pattern;  /* CfaPattern::as_u32() */
    uint _pad;     /* keeps the block at 16 bytes */
} DemosaicParams;

_Static_assert(sizeof(DemosaicParams) == 16,
               "DemosaicParams must stay 16 bytes (DEMOSAIC_UNIFORM_BYTES)");

/* Mirror at the frame edge, the same rule the CPU reference uses: -1 -> 1,
 * n -> n-2, then clamp. A single reflection covers the +/-2 taps of a 5x5
 * kernel for every frame of width or height >= 2; a 1-pixel axis pins to 0. */
static inline int dm_mirror_index(int i, int n) {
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

static inline uint dm_cfa_packed(uint pattern) {
    if (pattern == 1u) {
        return 0x0112u; /* BGGR */
    }
    if (pattern == 2u) {
        return 0x1201u; /* GRBG */
    }
    if (pattern == 3u) {
        return 0x1021u; /* GBRG */
    }
    return 0x2110u; /* RGGB, the default phase */
}

/* The uniform block is read on every work-item, so the packed phase is derived
 * once per thread from a kernel argument the compiler can keep in a register. */
static inline uint dm_cfa_code(uint x, uint y, uint pattern) {
    const uint index = (y & 1u) * 2u + (x & 1u);
    return (dm_cfa_packed(pattern) >> (index * 4u)) & 0xfu;
}

static inline float dm_tap(__global const float *bayer, int x, int y, int w,
                           int h) {
    const int xx = dm_mirror_index(x, w);
    const int yy = dm_mirror_index(y, h);
    return bayer[yy * w + xx];
}

/* Green at a red or blue site (filter a):
 *   4*C + 2*(N + S + E + W) - (N2 + S2 + E2 + W2), all over 8. */
static inline float dm_g_at_rb(__global const float *bayer, int x, int y,
                               int w, int h) {
    const float c = dm_tap(bayer, x, y, w, h);
    const float n = dm_tap(bayer, x, y - 1, w, h);
    const float s = dm_tap(bayer, x, y + 1, w, h);
    const float e = dm_tap(bayer, x + 1, y, w, h);
    const float west = dm_tap(bayer, x - 1, y, w, h);
    const float n2 = dm_tap(bayer, x, y - 2, w, h);
    const float s2 = dm_tap(bayer, x, y + 2, w, h);
    const float e2 = dm_tap(bayer, x + 2, y, w, h);
    const float w2 = dm_tap(bayer, x - 2, y, w, h);
    return (4.0f * c + 2.0f * (n + s + e + west) - (n2 + s2 + e2 + w2))
           * 0.125f;
}

/* Red/blue at a green site whose target colour lies horizontally (filter b):
 *   5*C + 4*(E + W) - (E2 + W2) - (NW + NE + SW + SE) + 0.5*(N2 + S2). */
static inline float dm_rb_at_g_row(__global const float *bayer, int x, int y,
                                   int w, int h) {
    const float c = dm_tap(bayer, x, y, w, h);
    const float e = dm_tap(bayer, x + 1, y, w, h);
    const float west = dm_tap(bayer, x - 1, y, w, h);
    const float e2 = dm_tap(bayer, x + 2, y, w, h);
    const float w2 = dm_tap(bayer, x - 2, y, w, h);
    const float nw = dm_tap(bayer, x - 1, y - 1, w, h);
    const float ne = dm_tap(bayer, x + 1, y - 1, w, h);
    const float sw = dm_tap(bayer, x - 1, y + 1, w, h);
    const float se = dm_tap(bayer, x + 1, y + 1, w, h);
    const float n2 = dm_tap(bayer, x, y - 2, w, h);
    const float s2 = dm_tap(bayer, x, y + 2, w, h);
    return (5.0f * c + 4.0f * (e + west) - (e2 + w2)
            - (nw + ne + sw + se) + 0.5f * (n2 + s2))
           * 0.125f;
}

/* The transposed twin of `dm_rb_at_g_row` (filter c): the target colour lies
 * vertically instead. */
static inline float dm_rb_at_g_col(__global const float *bayer, int x, int y,
                                   int w, int h) {
    const float c = dm_tap(bayer, x, y, w, h);
    const float n = dm_tap(bayer, x, y - 1, w, h);
    const float s = dm_tap(bayer, x, y + 1, w, h);
    const float n2 = dm_tap(bayer, x, y - 2, w, h);
    const float s2 = dm_tap(bayer, x, y + 2, w, h);
    const float nw = dm_tap(bayer, x - 1, y - 1, w, h);
    const float ne = dm_tap(bayer, x + 1, y - 1, w, h);
    const float sw = dm_tap(bayer, x - 1, y + 1, w, h);
    const float se = dm_tap(bayer, x + 1, y + 1, w, h);
    const float e2 = dm_tap(bayer, x + 2, y, w, h);
    const float w2 = dm_tap(bayer, x - 2, y, w, h);
    return (5.0f * c + 4.0f * (n + s) - (n2 + s2)
            - (nw + ne + sw + se) + 0.5f * (e2 + w2))
           * 0.125f;
}

/* Red at blue and blue at red (filter d), symmetric in the two colours:
 *   6*C + 2*(NW + NE + SW + SE) - 1.5*(N2 + S2 + E2 + W2). */
static inline float dm_rb_at_opposite(__global const float *bayer, int x, int y,
                                      int w, int h) {
    const float c = dm_tap(bayer, x, y, w, h);
    const float nw = dm_tap(bayer, x - 1, y - 1, w, h);
    const float ne = dm_tap(bayer, x + 1, y - 1, w, h);
    const float sw = dm_tap(bayer, x - 1, y + 1, w, h);
    const float se = dm_tap(bayer, x + 1, y + 1, w, h);
    const float n2 = dm_tap(bayer, x, y - 2, w, h);
    const float s2 = dm_tap(bayer, x, y + 2, w, h);
    const float e2 = dm_tap(bayer, x + 2, y, w, h);
    const float w2 = dm_tap(bayer, x - 2, y, w, h);
    return (6.0f * c + 2.0f * (nw + ne + sw + se)
            - 1.5f * (n2 + s2 + e2 + w2))
           * 0.125f;
}

__attribute__((reqd_work_group_size(8, 8, 1)))
__kernel void demosaic_bayer(__global const float *restrict bayer,
                             __global float4 *restrict rgba_out,
                             const DemosaicParams params) {
    const int w = (int)params.size.x;
    const int h = (int)params.size.y;
    if (w <= 0 || h <= 0) {
        return;
    }

    const uint gx = (uint)get_global_id(0);
    const uint gy = (uint)get_global_id(1);
    const int x = (int)gx;
    const int y = (int)gy;
    if (x >= w || y >= h) {
        return;
    }

    const uint code = dm_cfa_code(gx, gy, params.pattern);
    const float center = dm_tap(bayer, x, y, w, h);

    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    if (code == 1u) {
        /* Green site: the row neighbours carry one colour and the column
         * neighbours the other. Only the CFA phase says which is which. */
        g = center;
        const float across = dm_rb_at_g_row(bayer, x, y, w, h);
        const float down = dm_rb_at_g_col(bayer, x, y, w, h);
        if (dm_cfa_code(gx + 1u, gy, params.pattern) == 0u) {
            r = across;
            b = down;
        } else {
            b = across;
            r = down;
        }
    } else if (code == 0u) {
        r = center;
        g = dm_g_at_rb(bayer, x, y, w, h);
        b = dm_rb_at_opposite(bayer, x, y, w, h);
    } else {
        b = center;
        g = dm_g_at_rb(bayer, x, y, w, h);
        r = dm_rb_at_opposite(bayer, x, y, w, h);
    }

    const int index = y * w + x;
    rgba_out[index] = (float4)(r, g, b, 1.0f);
}
