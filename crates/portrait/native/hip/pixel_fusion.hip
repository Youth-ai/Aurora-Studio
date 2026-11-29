// Cross-platform pixel-stage fusion kernel for AMD HIP / ROCm.
//
// This is a source-level candidate for `hipModuleLoadData` + `hipModuleLaunchKernel`
// in `src/hip_backend.rs`. It is NOT pre-compiled into a fatbin by this crate:
// no AMD SDK is required to build the Rust host. A real ROCm/HIP toolchain,
// device and parity test are needed before any DeviceOk/PerfOk claim.
//
// The per-pixel law mirrors `compute_backend::PixelOp::apply_pixel` so the CPU
// lane stays the byte-exact oracle. Alpha is copied unchanged.
//
// Ordered descriptor ABI (identical to `native/cuda/pixel_fusion.cu`):
//
//   * `PixelFusionUniforms` is 336 bytes: width, height, op_count, vec_load and
//     16 `PixelFusionOp` entries of 20 bytes each;
//   * `ops[0 .. op_count]` run strictly in order, so a stage may repeat and each
//     repetition keeps its own parameters;
//   * every stage re-quantises to RGBA8 with the CPU `quantize_u8` law instead
//     of accumulating all stages in float;
//   * `lut_blob` holds every Lut1D (768 bytes: r[256], g[256], b[256]) and every
//     Lut3D (`size^3` RGB float triples) tightly packed in stage order. `arg0`
//     is a byte offset for LUT1D and a float offset for LUT3D.
//
// Build (only when a ROCm/HIP SDK is installed):
//   hipcc --genco -O3 -std=c++17 -ffp-contract=off -fno-fast-math \
//         --offload-arch=gfx1100 --offload-arch=gfx1030 --offload-arch=gfx90a \
//         native/hip/pixel_fusion.hip -o pixel_fusion.hsaco
//
// The build scripts also write a `<module>.manifest` whose `abi=` line is
// `pixel_fusion_uniforms_v2`; the Rust host refuses a module without it.
//
// ---------------------------------------------------------------------------
// AMD execution notes
// ---------------------------------------------------------------------------
//   * This stage is per-pixel and allocates no LDS, so wave32 (RDNA) and
//     wave64 (GCN/CDNA) see the same coalesced `uchar4` traffic. `blockDim.x`
//     is chosen by the host from the reported wavefront size.
//   * Launch geometry is fixed and shared with the host: a 2-D grid
//     `(ceil(width / (blockDim.x * vec_load)), height, 1)` with a 1-D block
//     `(blockDim.x, 1, 1)`. `threadIdx.y` is therefore always 0 and
//     `blockIdx.y` is the row. The kernel still derives `y` from
//     `blockIdx.y * blockDim.y + threadIdx.y`, so a 2-D block would also be
//     covered, but the host never asks for one.
//   * `vec_load` is clamped to 1..=4. The 8/16-byte paths additionally require
//     the *device pointer* to be aligned, not just the pixel index: an
//     unaligned `uint2`/`uint4` dereference is undefined behaviour in HIP.
//   * APU: the zero-copy path (`hipHostMallocMapped`) is **not** implemented by
//     the current host, which always stages through `hipMalloc` + `hipMemcpy`.
//     A mapped buffer would still be correct here (the sweep is linear), but
//     the adapter reports the strategy as downgraded rather than claiming it.
//   * dGPU: keep the RGBA8 row pitch a multiple of 64 `uchar4` (256 B) so a
//     wavefront touches whole 128-byte L2 sectors.

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#pragma clang fp contract(off)

#define PIXEL_FUSION_MAX_OPS 16

#define PF_BRIGHTNESS 0
#define PF_WHITEN 1
#define PF_ROSY 2
#define PF_TEMPERATURE 3
#define PF_SATURATION 4
#define PF_LUT1D 5
#define PF_LUT3D 6

struct PixelFusionOp {
    int kind;   // PF_*
    int arg0;   // LUT1D: byte offset; LUT3D: float offset
    int arg1;   // LUT3D: cube size, unused otherwise
    float p0;   // clamped parameter 0
    float p1;   // clamped parameter 1
};

struct PixelFusionUniforms {
    int width;
    int height;
    int op_count;
    int vec_load; // pixels per thread: 1, 2 or 4
    PixelFusionOp ops[PIXEL_FUSION_MAX_OPS];
};

static_assert(sizeof(PixelFusionOp) == 20, "PixelFusionOp must stay 20 bytes");
static_assert(sizeof(PixelFusionUniforms) == 336,
              "PixelFusionUniforms must stay 336 bytes");

// `quantize_u8`: (clamp(v,0,1) * 255).round() as u8. `roundf` rounds halfway
// cases away from zero, matching Rust's `f32::round`.
__device__ static inline uint8_t to_byte(float value) {
    float clamped = value < 0.0f ? 0.0f : (value > 1.0f ? 1.0f : value);
    return static_cast<uint8_t>(roundf(clamped * 255.0f));
}

__device__ static inline float lut3d_component(
    const float* c000, const float* c100, const float* c010, const float* c110,
    const float* c001, const float* c101, const float* c011, const float* c111,
    int channel, float dr, float dg, float db) {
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

__device__ static inline float3 sample_lut3d(int size, const float* table,
                                             int r_u8, int g_u8, int b_u8) {
    const float max_index = static_cast<float>(size - 1);
    const float rf = (static_cast<float>(r_u8) / 255.0f) * max_index;
    const float gf = (static_cast<float>(g_u8) / 255.0f) * max_index;
    const float bf = (static_cast<float>(b_u8) / 255.0f) * max_index;

    int r0 = static_cast<int>(floorf(rf));
    int g0 = static_cast<int>(floorf(gf));
    int b0 = static_cast<int>(floorf(bf));
    if (r0 < 0) r0 = 0;
    if (g0 < 0) g0 = 0;
    if (b0 < 0) b0 = 0;
    if (r0 > size - 1) r0 = size - 1;
    if (g0 > size - 1) g0 = size - 1;
    if (b0 > size - 1) b0 = size - 1;

    const int r1 = (r0 + 1) < (size - 1) ? (r0 + 1) : (size - 1);
    const int g1 = (g0 + 1) < (size - 1) ? (g0 + 1) : (size - 1);
    const int b1 = (b0 + 1) < (size - 1) ? (b0 + 1) : (size - 1);

    const float dr = rf - static_cast<float>(r0);
    const float dg = gf - static_cast<float>(g0);
    const float db = bf - static_cast<float>(b0);

    const float* c000 = table + 3 * (r0 + size * (g0 + size * b0));
    const float* c100 = table + 3 * (r1 + size * (g0 + size * b0));
    const float* c010 = table + 3 * (r0 + size * (g1 + size * b0));
    const float* c110 = table + 3 * (r1 + size * (g1 + size * b0));
    const float* c001 = table + 3 * (r0 + size * (g0 + size * b1));
    const float* c101 = table + 3 * (r1 + size * (g0 + size * b1));
    const float* c011 = table + 3 * (r0 + size * (g1 + size * b1));
    const float* c111 = table + 3 * (r1 + size * (g1 + size * b1));

    float3 result;
    result.x = lut3d_component(c000, c100, c010, c110, c001, c101, c011, c111,
                               0, dr, dg, db);
    result.y = lut3d_component(c000, c100, c010, c110, c001, c101, c011, c111,
                               1, dr, dg, db);
    result.z = lut3d_component(c000, c100, c010, c110, c001, c101, c011, c111,
                               2, dr, dg, db);
    return result;
}

__device__ static inline uchar4 apply_chain(uchar4 px,
                                            const PixelFusionUniforms& u,
                                            const unsigned char* lut_blob) {
    int count = u.op_count;
    if (count < 0) count = 0;
    if (count > PIXEL_FUSION_MAX_OPS) count = PIXEL_FUSION_MAX_OPS;

    for (int i = 0; i < count; ++i) {
        const PixelFusionOp op = u.ops[i];
        switch (op.kind) {
            case PF_BRIGHTNESS: {
                const float d = op.p0;
                px.x = to_byte(static_cast<float>(px.x) / 255.0f + d);
                px.y = to_byte(static_cast<float>(px.y) / 255.0f + d);
                px.z = to_byte(static_cast<float>(px.z) / 255.0f + d);
                break;
            }
            case PF_WHITEN: {
                const float s = op.p0;
                if (s == 0.0f) break; // CPU: `if s == 0.0 { return px; }`
                unsigned char in[3] = {px.x, px.y, px.z};
                for (int ch = 0; ch < 3; ++ch) {
                    const float x = static_cast<float>(in[ch]) / 255.0f;
                    // x + s * 0.35 * (1 - x) * sqrt(x), left-associative.
                    const float lift = x + ((s * 0.35f) * (1.0f - x)) * sqrtf(x);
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
                const float r0 = static_cast<float>(px.x) / 255.0f;
                const float g0 = static_cast<float>(px.y) / 255.0f;
                const float b0 = static_cast<float>(px.z) / 255.0f;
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
                const float r =
                    (static_cast<float>(px.x) / 255.0f + w * 0.15f) + t * 0.06f;
                const float g = static_cast<float>(px.y) / 255.0f - t * 0.10f;
                const float b =
                    (static_cast<float>(px.z) / 255.0f - w * 0.15f) + t * 0.06f;
                px.x = to_byte(r);
                px.y = to_byte(g);
                px.z = to_byte(b);
                break;
            }
            case PF_SATURATION: {
                const float factor = 1.0f + op.p0;
                const float r0 = static_cast<float>(px.x) / 255.0f;
                const float g0 = static_cast<float>(px.y) / 255.0f;
                const float b0 = static_cast<float>(px.z) / 255.0f;
                const float luma = (0.2126f * r0 + 0.7152f * g0) + 0.0722f * b0;
                px.x = to_byte(luma + (r0 - luma) * factor);
                px.y = to_byte(luma + (g0 - luma) * factor);
                px.z = to_byte(luma + (b0 - luma) * factor);
                break;
            }
            case PF_LUT1D: {
                // `arg0` is a byte offset into the blob; a negative descriptor
                // is a no-op rather than an out-of-bounds read.
                if (op.arg0 < 0) break;
                const unsigned char* table = lut_blob + static_cast<unsigned int>(op.arg0);
                px.x = table[px.x];
                px.y = table[256 + px.y];
                px.z = table[512 + px.z];
                break;
            }
            case PF_LUT3D: {
                if (op.arg0 < 0 || op.arg1 < 2) break;
                const float* table =
                    reinterpret_cast<const float*>(lut_blob) + op.arg0;
                const float3 rgb =
                    sample_lut3d(op.arg1, table, static_cast<int>(px.x),
                                 static_cast<int>(px.y), static_cast<int>(px.z));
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

__device__ static inline void apply_chain_bytes(unsigned char* px,
                                                const PixelFusionUniforms& u,
                                                const unsigned char* lut_blob) {
    uchar4 value;
    value.x = px[0];
    value.y = px[1];
    value.z = px[2];
    value.w = px[3];
    value = apply_chain(value, u, lut_blob);
    px[0] = value.x;
    px[1] = value.y;
    px[2] = value.z;
    px[3] = value.w;
}

// Two pixels per thread: one 8-byte `uint2` load/store, used only when the
// window fits and both device addresses are 8-byte aligned.
union PfPacked2 {
    uint2 vector;
    unsigned char bytes[8];
};

// Four pixels per thread: one 16-byte `uint4` load/store, used only when the
// window fits and both the source and destination device addresses are
// 16-byte aligned.
union PfPacked4 {
    uint4 vector;
    unsigned char bytes[16];
};

// Address-alignment tests for the packed paths. `reinterpret_cast` to the
// vector type is only defined when the pointer satisfies the vector's
// alignment, so these are checked explicitly instead of assuming the pixel
// index implies pointer alignment.
__device__ static inline bool aligned_8(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 7u) == 0;
}

__device__ static inline bool aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0;
}

// Ordered-descriptor entry point. Argument order matches the CUDA twin:
// `(src, lut_blob, dst, uniforms)`.
//
// Geometry contract with `hip_backend::launch_geometry`:
//   grid  = (ceil(width / (blockDim.x * vec_load)), height, 1)
//   block = (blockDim.x, 1, 1)
// so `blockIdx.y` is the row and each thread owns the `vec` consecutive pixels
// starting at `x0 = (blockIdx.x * blockDim.x + threadIdx.x) * vec`. Because the
// grid's X extent is derived from `blockDim.x * vec`, the union of all threads
// covers `[0, width)` exactly once; threads whose window starts past the last
// pixel return early. `threadIdx.y` stays 0 for this block shape but the row
// is still computed from `blockIdx.y * blockDim.y + threadIdx.y`, so a 2-D
// block would only be legal together with `grid.y = ceil(height / blockDim.y)`.
extern "C" __global__ void pixel_fusion(
    const uchar4* __restrict__ src,
    const unsigned char* __restrict__ lut_blob,
    uchar4* __restrict__ dst,
    PixelFusionUniforms uniforms) {
    int vec = uniforms.vec_load;
    if (vec < 1) vec = 1;
    if (vec > 4) vec = 4;

    const int x0 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x) * vec;
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (y >= uniforms.height || x0 >= uniforms.width) {
        return;
    }

    const int row = y * uniforms.width;

    // The packed paths are only legal when the *device address* is aligned:
    // the pixel-index test alone does not prove the base pointer's alignment,
    // and an unaligned `uint2`/`uint4` dereference is undefined behaviour.
    const bool window4 = vec == 4 && (x0 + 4) <= uniforms.width;
    const bool aligned4 = ((row + x0) & 3) == 0 &&
                          aligned_16(src + row + x0) &&
                          aligned_16(dst + row + x0);
    if (window4 && aligned4) {
        PfPacked4 packed;
        packed.vector = *reinterpret_cast<const uint4*>(src + row + x0);
        apply_chain_bytes(packed.bytes + 0, uniforms, lut_blob);
        apply_chain_bytes(packed.bytes + 4, uniforms, lut_blob);
        apply_chain_bytes(packed.bytes + 8, uniforms, lut_blob);
        apply_chain_bytes(packed.bytes + 12, uniforms, lut_blob);
        *reinterpret_cast<uint4*>(dst + row + x0) = packed.vector;
        return;
    }

    // 8-byte path: two pixels per thread, same guards at 8-byte alignment.
    const bool window2 = vec == 2 && (x0 + 2) <= uniforms.width;
    const bool aligned2 = ((row + x0) & 1) == 0 &&
                          aligned_8(src + row + x0) &&
                          aligned_8(dst + row + x0);
    if (window2 && aligned2) {
        PfPacked2 packed;
        packed.vector = *reinterpret_cast<const uint2*>(src + row + x0);
        apply_chain_bytes(packed.bytes + 0, uniforms, lut_blob);
        apply_chain_bytes(packed.bytes + 4, uniforms, lut_blob);
        *reinterpret_cast<uint2*>(dst + row + x0) = packed.vector;
        return;
    }

    // Scalar fallback: covers vec == 1, any misaligned window, and the tail of
    // a row narrower than the vector width. `continue`, not `return`, so a
    // thread that owns several pixels still writes the ones inside the row.
    for (int k = 0; k < vec; ++k) {
        const int x = x0 + k;
        if (x >= uniforms.width) {
            continue;
        }
        const size_t index = static_cast<size_t>(row + x);
        dst[index] = apply_chain(src[index], uniforms, lut_blob);
    }
}
