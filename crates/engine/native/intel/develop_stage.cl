// Aurora Studio — Intel OpenCL C twin of the develop stage.
//
// IMPLEMENTED (SPIR-V/ZEBIN compilation pending local ocloc)
//
// Twin of `crates/engine/native/wgsl/develop_stage.wgsl` and of
// `develop_cpu_ref` in `crates/engine/src/gpu_crossplatform.rs`. One pass over
// the scene-linear frame does the whole point chain:
//
//   white balance gains -> exposure -> highlight/shadow tone toe
//   -> contrast -> saturation -> linear-to-sRGB -> RGBA8
//
// The toning terms are the ones the CPU renderer already uses, so a frame
// developed here and a frame developed by `processing::tone` agree on shape:
//   * highlight/shadow use the kernel-exact `CImgOpLocalToneMappingV8` toe
//     (`processing::tone::hdr_toe`, kernel `z2714f67010`), applied as one
//     luma-derived gain so the stage stays channel-neutral.
//   * contrast is `processing::color::contrast`, fed the already-scaled
//     `contrast / 50 * 0.8` amount.
//   * saturation is the BT.709 luma-preserving form.
//
// Alpha is not read by any colour term: `src.w` is quantised and stored
// unchanged. Inputs must be finite; the caller validates its parameters
// (`DevelopParams::is_finite` on the Rust side).
//
// Numerics
// --------
// Build with `-cl-std=CL2.0`, never with `-cl-fast-relaxed-math`,
// `-cl-mad-enable` or `-cl-unsafe-math-optimizations`: `pow` has to stay
// correctly rounded against the CPU oracle's `f32::powf`, and `#pragma clang
// fp contract(off)` keeps `wb * exposure` and the tone toe from being
// contracted into FMA. The byte rule is the CPU's, `floor(clamp(v,0,1)*255 +
// 0.5)` (truncating cast, NOT `round` and NOT `convert_uint_rte`).
//
// Kernel argument block (48 bytes, asserted below)
// ------------------------------------------------
//   offset  0  float4 wb          rgb white-balance gains, .w unused
//   offset 16  float  exposure    linear multiplier, i.e. 2^EV
//   offset 20  float  highlights  -1..1, the slider value divided by 100
//   offset 24  float  shadows     -1..1
//   offset 28  float  contrast    -1..1, already scaled by /50*0.8
//   offset 32  float  saturation  1.0 = neutral
//   offset 36,40,44  _pad0.._pad2 reserved, zero
//
// Byte-identical to the WGSL `DevelopParams` and to `DEVELOP_UNIFORM_BYTES`
// (48) in `gpu_crossplatform.rs`. The struct is passed by value; the Level Zero
// host must set the argument size from `sizeof(DevelopParams)`.
//
// Build:
//   ocloc compile -file crates/engine/native/intel/develop_stage.cl \
//       -device dg2 -options " -cl-std=CL2.0"
//   dg2 = Arc A-series (Xe-HPG), adl = Iris Xe (Gen12 LP). Add `-spirv` for a
//   portable SPIR-V module instead of ZEBIN. `-cl-std=CL2.0` is required for
//   `_Static_assert` (C11), which is what pins the 48-byte block.
//
// USM / Level Zero
// ----------------
// `src` is a USM (or cl_mem) f32 RGBA plane, 16-byte aligned like the WGSL
// `array<vec4<f32>>`; `dst` is the packed RGBA8 plane, 4-byte aligned. Both
// have a pitch of exactly `size.x` pixels. `zeMemAllocDevice` guarantees 64 B,
// so a 16-byte `float4` load is naturally aligned; a sub-allocation must keep
// its offset a multiple of 16.
//
// Dispatch: `count` is the number of pixels = `size.x * size.y`; the host
// dispatches `ceil(count / 256)` work-groups of 256 work-items. The
// `count` guard replaces WGSL's `arrayLength(&develop_out)` because an OpenCL
// kernel cannot recover a buffer's element count from a pointer.

#pragma clang fp contract(off)

typedef struct DevelopParams {
    float4 wb;          /* rgb white-balance gains, .w unused */
    float exposure;     /* linear multiplier, i.e. 2^EV */
    float highlights;   /* -1..1 */
    float shadows;      /* -1..1 */
    float contrast;     /* -1..1, already scaled by /50*0.8 */
    float saturation;   /* 1.0 = neutral */
    float _pad0;
    float _pad1;
    float _pad2;
} DevelopParams;

_Static_assert(sizeof(DevelopParams) == 48,
               "DevelopParams must stay 48 bytes (DEVELOP_UNIFORM_BYTES)");

#define DV_HDR_TOE_K 1.0f

static inline float dv_luma709(float3 c) {
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

static inline float dv_linear_to_srgb(float v) {
    if (v <= 0.0031308f) {
        return v * 12.92f;
    }
    return 1.055f * pow(v, 1.0f / 2.4f) - 0.055f;
}

static inline float dv_contrast_curve(float g, float amount) {
    if (fabs(amount) < 1e-4f) {
        return g;
    }
    const float k = 1.0f + amount;
    if (k >= 1.0f) {
        const float x = (g - 0.5f) * k;
        return 0.5f + x / (1.0f + fabs(x) * (k - 1.0f) * 0.8f);
    }
    return 0.5f + (g - 0.5f) * k;
}

/* `CImgOpLocalToneMappingV8`'s hard toe, kernel `z2714f67010`. */
static inline float dv_hdr_toe(float x, float k) {
    const float u = x * (2.0f * 0.9f);
    const float v = fabs(u) + 1.0f;
    float r = (u * v) / (v + u * u) * 0.5f + 0.5f;
    r = fmax(r, u - r + 1.0f) * (1.0f / (2.0f * k));
    const float s = r * r;
    const float num = (1.0f + r + s) * (r + s * s);
    return num / (1.0f + num) * k;
}

/* One gain per pixel from luma, so the panel is channel-neutral. The exact
 * `== 0.0` comparisons are the WGSL's (and the CPU's) short-circuits. */
static inline float dv_hdr_gain(float3 c, float highlights, float shadows) {
    if (highlights == 0.0f && shadows == 0.0f) {
        return 1.0f;
    }
    const float x = dv_luma709(c);
    float b = 1.0f;
    if (highlights != 0.0f) {
        const float t = dv_hdr_toe(x, DV_HDR_TOE_K);
        float exponent = t;
        if (highlights < 0.0f) {
            exponent = -t;
        }
        const float m = fabs(highlights);
        b = exp2(exponent) * m + (1.0f - m);
    }
    float a = 1.0f;
    if (shadows != 0.0f) {
        const float t = dv_hdr_toe(-x, DV_HDR_TOE_K);
        float exponent = t;
        if (shadows < 0.0f) {
            exponent = -t;
        }
        const float m = fabs(shadows);
        a = exp2(exponent) * m + (1.0f - m);
    }
    return a / b;
}

/* clamp(v, 0, 1) * 255 + 0.5, truncated — the byte rule the CPU reference and
 * the CUDA develop kernel both use. */
static inline uint dv_quantize_u8(float v) {
    return (uint)floor(clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f);
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void develop_stage(__global const float4 *restrict src,
                            __global uint *restrict dst, const uint count,
                            const DevelopParams params) {
    const uint index = (uint)get_global_id(0);
    if (index >= count) {
        return;
    }

    const float4 sample = src[index];
    const float exposure = params.exposure;
    float3 c = (float3)(sample.x * params.wb.x, sample.y * params.wb.y,
                        sample.z * params.wb.z)
               * exposure;

    c = c * dv_hdr_gain(c, params.highlights, params.shadows);
    c = (float3)(dv_contrast_curve(c.x, params.contrast),
                 dv_contrast_curve(c.y, params.contrast),
                 dv_contrast_curve(c.z, params.contrast));

    const float l = dv_luma709(c);
    const float s = params.saturation;
    c = (float3)(l + (c.x - l) * s, l + (c.y - l) * s, l + (c.z - l) * s);

    const uint r = dv_quantize_u8(dv_linear_to_srgb(c.x));
    const uint g = dv_quantize_u8(dv_linear_to_srgb(c.y));
    const uint b = dv_quantize_u8(dv_linear_to_srgb(c.z));
    const uint a = dv_quantize_u8(sample.w);
    dst[index] = r | (g << 8u) | (b << 16u) | (a << 24u);
}
