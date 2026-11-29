// Cross-platform pixel-stage fusion kernel for Apple Metal (MSL).
//
// Single full-image pass: one RGBA8 read + one RGBA8 write, regardless of how
// many point operations the caller fused. The per-pixel law is a literal MSL
// mirror of `compute_backend::PixelOp::apply_pixel` so the CPU lane stays the
// byte-exact oracle. Alpha is copied from the source and is never modified.
//
// The kernel consumes the same ordered descriptor ABI as the CUDA twin
// (`native/cuda/pixel_fusion.cu`):
//
//   * `PixelFusionUniforms` is 336 bytes: width, height, op_count, vec_load and
//     16 `PixelFusionOp` entries of 20 bytes each;
//   * `ops[0 .. op_count]` are executed strictly in order, so a stage may be
//     repeated and each repetition keeps its own parameters;
//   * every stage re-quantises its float result to RGBA8 with the CPU
//     `quantize_u8` law ((clamp(v, 0, 1) * 255).round()), exactly like the Rust
//     loop and the CUDA kernel -- not one float accumulation of all stages;
//   * `lut_blob` (buffer 3) holds every `Lut1D` (768 bytes: r[256], g[256],
//     b[256]) and every `Lut3D` (`size^3` RGB float triples) tightly packed in
//     stage order. `arg0` is a byte offset for LUT1D and a float offset for
//     LUT3D; the kernel never walks the blob on its own.
//
// This source is embedded by `src/metal_backend.rs`. It is a source-level
// candidate: compiling it or obtaining device parity still requires a real
// macOS/iOS Metal runtime and is NOT claimed by the Windows host build.

#include <metal_stdlib>
using namespace metal;

// Fast-math contraction would change the mul-then-add order of the recovered
// portrait law. Keep the same ordering as the CPU/CUDA paths.
#pragma clang fp contract(off)

#define PIXEL_FUSION_MAX_OPS 16

#define PF_BRIGHTNESS 0
#define PF_WHITEN 1
#define PF_ROSY 2
#define PF_TEMPERATURE 3
#define PF_SATURATION 4
#define PF_LUT1D 5
#define PF_LUT3D 6

struct PixelFusionOp
{
    int kind;   // PF_*
    int arg0;   // LUT1D: byte offset; LUT3D: float offset
    int arg1;   // LUT3D: cube size, unused otherwise
    float p0;   // clamped parameter 0
    float p1;   // clamped parameter 1
};

struct PixelFusionUniforms
{
    int width;
    int height;
    int op_count;
    int vec_load; // pixels per thread: 1, 2 or 4
    PixelFusionOp ops[PIXEL_FUSION_MAX_OPS];
};

static_assert(sizeof(PixelFusionOp) == 20, "PixelFusionOp must stay 20 bytes");
static_assert(sizeof(PixelFusionUniforms) == 336,
              "PixelFusionUniforms must stay 336 bytes");

// `quantize_u8`: (clamp(v,0,1) * 255).round() as u8. Metal's `round` rounds
// halfway cases away from zero, matching Rust's `f32::round`.
static inline uchar to_byte(float value)
{
    return uchar(round(clamp(value, 0.0f, 1.0f) * 255.0f));
}

// One trilinear tap, channel by channel. The multiply/add order matches the
// CPU reference and the CUDA kernel; `#pragma clang fp contract(off)` above
// keeps the compiler from folding mul+add into an FMA.
static inline float lut3d_component(
    device const float* c000, device const float* c100,
    device const float* c010, device const float* c110,
    device const float* c001, device const float* c101,
    device const float* c011, device const float* c111,
    int channel, float dr, float dg, float db)
{
    const float omr = 1.0f - dr;
    const float omg = 1.0f - dg;
    const float omb = 1.0f - db;

    const float c00 = c000[channel] * omr + c100[channel] * dr;
    const float c10 = c010[channel] * omr + c110[channel] * dr;
    const float c01 = c001[channel] * omr + c101[channel] * dr;
    const float c11 = c011[channel] * omr + c111[channel] * dr;
    const float c0 = c00 * omg + c10 * dg;
    const float c1 = c01 * omg + c11 * dg;
    return c0 * omb + c1 * db;
}

static inline float3 sample_lut3d(int size, device const float* table,
                                  int r_u8, int g_u8, int b_u8)
{
    const float max_index = float(size - 1);
    const float rf = (float(r_u8) / 255.0f) * max_index;
    const float gf = (float(g_u8) / 255.0f) * max_index;
    const float bf = (float(b_u8) / 255.0f) * max_index;

    const int r0 = min(max(int(floor(rf)), 0), size - 1);
    const int g0 = min(max(int(floor(gf)), 0), size - 1);
    const int b0 = min(max(int(floor(bf)), 0), size - 1);
    const int r1 = min(r0 + 1, size - 1);
    const int g1 = min(g0 + 1, size - 1);
    const int b1 = min(b0 + 1, size - 1);

    const float dr = rf - float(r0);
    const float dg = gf - float(g0);
    const float db = bf - float(b0);

    device const float* c000 = table + 3 * (r0 + size * (g0 + size * b0));
    device const float* c100 = table + 3 * (r1 + size * (g0 + size * b0));
    device const float* c010 = table + 3 * (r0 + size * (g1 + size * b0));
    device const float* c110 = table + 3 * (r1 + size * (g1 + size * b0));
    device const float* c001 = table + 3 * (r0 + size * (g0 + size * b1));
    device const float* c101 = table + 3 * (r1 + size * (g0 + size * b1));
    device const float* c011 = table + 3 * (r0 + size * (g1 + size * b1));
    device const float* c111 = table + 3 * (r1 + size * (g1 + size * b1));

    float3 result;
    result.x = lut3d_component(c000, c100, c010, c110, c001, c101, c011, c111,
                               0, dr, dg, db);
    result.y = lut3d_component(c000, c100, c010, c110, c001, c101, c011, c111,
                               1, dr, dg, db);
    result.z = lut3d_component(c000, c100, c010, c110, c001, c101, c011, c111,
                               2, dr, dg, db);
    return result;
}

// One fused chain over one RGBA8 pixel. The stages are executed in descriptor
// order; alpha is carried through untouched.
static inline uchar4 apply_chain(uchar4 px,
                                 constant PixelFusionUniforms& u,
                                 device const uchar* lut_blob)
{
    int count = u.op_count;
    if (count < 0) count = 0;
    if (count > PIXEL_FUSION_MAX_OPS) count = PIXEL_FUSION_MAX_OPS;

    for (int i = 0; i < count; ++i) {
        const PixelFusionOp op = u.ops[i];
        switch (op.kind) {
            case PF_BRIGHTNESS: {
                const float d = op.p0;
                px.x = to_byte(float(px.x) / 255.0f + d);
                px.y = to_byte(float(px.y) / 255.0f + d);
                px.z = to_byte(float(px.z) / 255.0f + d);
                break;
            }
            case PF_WHITEN: {
                const float s = op.p0;
                if (s == 0.0f) break; // CPU: `if s == 0.0 { return px; }`
                uchar in[3] = {px.x, px.y, px.z};
                for (int ch = 0; ch < 3; ++ch) {
                    const float x = float(in[ch]) / 255.0f;
                    // x + s * 0.35 * (1 - x) * sqrt(x), left-associative.
                    const float lift = x + ((s * 0.35f) * (1.0f - x)) * sqrt(x);
                    in[ch] = to_byte(lift);
                }
                px.x = in[0];
                px.y = in[1];
                px.z = in[2];
                break;
            }
            case PF_ROSY: {
                const float s = op.p0;
                if (s == 0.0f) break;
                const float r0 = float(px.x) / 255.0f;
                const float g0 = float(px.y) / 255.0f;
                const float b0 = float(px.z) / 255.0f;
                const float r = r0 + (s * 0.14f) * (1.0f - r0);
                const float g = g0 - (s * 0.03f) * g0;
                const float b = b0 + (s * 0.02f) * (1.0f - b0);
                px.x = to_byte(r);
                px.y = to_byte(g);
                px.z = to_byte(b);
                break;
            }
            case PF_TEMPERATURE: {
                const float w = op.p0;
                const float t = op.p1;
                const float r = (float(px.x) / 255.0f + w * 0.15f) + t * 0.06f;
                const float g = float(px.y) / 255.0f - t * 0.10f;
                const float b = (float(px.z) / 255.0f - w * 0.15f) + t * 0.06f;
                px.x = to_byte(r);
                px.y = to_byte(g);
                px.z = to_byte(b);
                break;
            }
            case PF_SATURATION: {
                const float factor = 1.0f + op.p0;
                const float r0 = float(px.x) / 255.0f;
                const float g0 = float(px.y) / 255.0f;
                const float b0 = float(px.z) / 255.0f;
                const float luma = (0.2126f * r0 + 0.7152f * g0) + 0.0722f * b0;
                px.x = to_byte(luma + (r0 - luma) * factor);
                px.y = to_byte(luma + (g0 - luma) * factor);
                px.z = to_byte(luma + (b0 - luma) * factor);
                break;
            }
            case PF_LUT1D: {
                // `arg0` is an absolute byte offset into the blob (nonzero when
                // an earlier stage already stored a table); a negative
                // descriptor is a no-op rather than an out-of-bounds read.
                if (op.arg0 < 0) break;
                device const uchar* table = lut_blob + uint(op.arg0);
                px.x = table[px.x];
                px.y = table[256 + px.y];
                px.z = table[512 + px.z];
                break;
            }
            case PF_LUT3D: {
                if (op.arg0 < 0 || op.arg1 < 2) break;
                device const float* table = reinterpret_cast<device const float*>(
                    lut_blob + uint(op.arg0) * 4u);
                const float3 rgb =
                    sample_lut3d(op.arg1, table, int(px.x), int(px.y), int(px.z));
                px.x = to_byte(rgb.x);
                px.y = to_byte(rgb.y);
                px.z = to_byte(rgb.z);
                break;
            }
            default:
                break; // unknown op: no-op, never silently guesses a law
        }
    }
    return px;
}

kernel void pixel_fusion(
    constant PixelFusionUniforms& u [[buffer(0)]],
    device const uchar4* src [[buffer(1)]],
    device uchar4* dst [[buffer(2)]],
    device const uchar* lut_blob [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const int pixel_count = u.width * u.height;
    if (pixel_count <= 0) return;

    int vec = u.vec_load;
    if (vec < 1) vec = 1;
    if (vec > 4) vec = 4;

    const int base = int(gid) * vec;
    if (base >= pixel_count) return;

    for (int k = 0; k < vec; ++k) {
        const int index = base + k;
        if (index >= pixel_count) break;
        dst[index] = apply_chain(src[index], u, lut_blob);
    }
}
