//
//  detail_histogram.metal
//  Aurora Studio — cross-platform detail (clarity/sharpen) + histogram (Apple Metal MSL).
//
//  Status: IMPLEMENTED (uncompiled without macOS Metal toolchain).
//  Nothing on Windows or Linux builds or runs this file; it ships as source for
//  the Metal lane and stays IMPLEMENTED, not COMPILED, until a macOS device test
//  has run.
//
//  Twin of `crates/engine/native/wgsl/detail_histogram.wgsl`, of
//  `detail_histogram_cpu_ref` in `crates/engine/src/gpu_crossplatform.rs`, and of
//  the CUDA detail/histogram kernels in `crates/engine/native/cuda/detail_gpu.cu`.
//  One shader module, three kernels:
//
//    detail_blur_h        RGBA8 -> luma plane, 5-tap separable gaussian, rows
//    detail_blur_v        luma plane -> low-pass plane, 5-tap separable gaussian, columns
//    detail_sharpen_hist  luma - low-pass high-frequency boost -> RGBA8, plus the
//                         256-bin R/G/B/luma histogram, reduced through
//                         threadgroup atomics before one global atomic per bin
//
//  Buffer bindings, deliberately the same order/number as the WGSL bindings so a
//  host can reuse its slot table:
//    [[buffer(0)]] DetailParams   (constant, 16 B)
//    [[buffer(1)]] src            RGBA8, one uint per pixel (r | g<<8 | b<<16 | a<<24)
//    [[buffer(2)]] luma_h         float per pixel, intermediate
//    [[buffer(3)]] luma_v         float per pixel, low-pass plane
//    [[buffer(4)]] dst            RGBA8, one uint per pixel
//    [[buffer(5)]] hist           1024 atomic_uint, must arrive host-zeroed
//  `detail_sharpen_hist` does not declare slot 2: it never reads luma_h, and
//  Metal only requires the arguments a kernel actually declares to be bound.
//
//  The gaussian is [1 4 6 4 1] / 16 with clamp-to-edge borders, accumulated in
//  the same tap order as the WGSL and CPU twins. Clamp (not mirror) is correct
//  here: the CPU oracle uses `clamp_index`, unlike the demosaic stage.
//
//  Histogram layout in the 1024-entry u32 buffer, identical to the WGSL twin:
//    [0, 256)    red bin of the *output* pixel
//    [256, 512)  green
//    [512, 768)  blue
//    [768, 1024) luma, truncated to a bin (not rounded)
//  The buffer must arrive zeroed; the caller clears it before every dispatch,
//  exactly as with the wgpu path.
//
//  Threadgroup histogram design (Apple Silicon bandwidth):
//  A pixel does four bin insertions. Sending all four straight to `device`
//  atomics would put every one of them through L2; here they hit on-chip
//  threadgroup SRAM instead. Each workgroup keeps two private 1024-bin banks
//  (2 x 1024 x 4 B = 8 KiB, well inside the 32 KiB threadgroup budget) indexed
//  by thread half, which halves contention when neighbouring pixels fall in the
//  same bin. After a barrier the two banks are summed and only non-zero bins
//  are flushed with one `device` atomic each, so per-workgroup global atomic
//  traffic is bounded by 1024 adds instead of one per pixel-bin pair (and is
//  usually far below that). Two banks, not one, are used because rows of a
//  photo concentrate in a handful of bins; eight banks (32 KiB) would cost
//  occupancy for little extra gain.
//
//  MSL language conformance: MSL 2.4-compatible subset, also valid under MSL
//  3.0; no MSL 3.0-only builtins, no SIMD-group or ray-tracing calls. Atomics
//  use the Metal 2.0 `atomic_uint` / `atomic_*_explicit` interface. Threadgroup
//  atomics require an Apple GPU (Apple silicon, or A11 and later); the Metal
//  host must gate this kernel on a device that supports them and keep a
//  non-atomic fallback for legacy Intel Macs. Barriers are `mem_threadgroup`
//  only and are reached by every thread in the workgroup: the pixel body is
//  guarded by `index < count`, never by an early return, exactly like the WGSL
//  twin where every thread must reach both `workgroupBarrier()` calls.
//
//  Precision contract: all maths is binary32 `float`; no `half` anywhere. FP16
//  would lose the 5-tap gaussian accumulation and the 0.05 dead-band parity
//  with the WGSL and CPU paths. `#pragma clang fp contract(off)` keeps the
//  multiply-then-add tap order from being contracted into FMA; the Rust host
//  disables fastMathEnabled independently.
//
//  Grid guards: the two blur kernels are dispatched over the full 16x16 tile
//  grid and return for x >= w or y >= h before any load/store. The histogram
//  kernel is dispatched flat with 256 threads per workgroup and mirrors the
//  WGSL index `workgroup_id.x * 256 + local_invocation_index`, so a partially
//  filled last workgroup cannot overrun `src`/`dst`/`luma_v`.
//

#include <metal_stdlib>
using namespace metal;

// Keep binary32 multiply-then-add order; fastMathEnabled=NO alone does not
// forbid FMA contraction.
#pragma clang fp contract(off)

// ABI pin: DETAIL_UNIFORM_BYTES = 16 in gpu_crossplatform.rs / WGSL twin.
// Layout: uint2 size at 0..7, float amount at 8..11, float pad at 12..15.
struct DetailParams {
    uint2 size;
    float amount;   // sharpen gain; 0 disables the boost (identity)
    float pad0;     // reserved, never read
};
static_assert(sizeof(DetailParams) == 16, "detail params ABI must stay 16 bytes");
static_assert(alignof(DetailParams) == 8, "detail params ABI must stay uint2-aligned");

// Public histogram shape, shared with HISTOGRAM_LEN in gpu_crossplatform.rs.
constant uint DH_BINS = 1024u;
constant uint DH_BINS_PER_COPY = 1024u;
constant uint DH_PRIVATE_COPIES = 2u;
constant uint DH_HIST_ENTRIES = 2048u;   // DH_PRIVATE_COPIES * DH_BINS
constant uint DH_THREADS = 256u;         // 16x16, the WGSL workgroup size
constant uint DH_BANK_SPLIT = 128u;      // threads [0,128) -> bank 0, rest -> bank 1

// 2 banks * 1024 bins * 4 B = 8 KiB; the assert keeps that arithmetic honest.
static_assert(sizeof(atomic_uint) == 4, "a histogram bin must be one 32-bit word");

static inline int dh_clamp_index(int i, int n) {
    return clamp(i, 0, n - 1);
}

static inline uint dh_unpack_r(uint px) { return px & 0xffu; }
static inline uint dh_unpack_g(uint px) { return (px >> 8u) & 0xffu; }
static inline uint dh_unpack_b(uint px) { return (px >> 16u) & 0xffu; }
static inline uint dh_unpack_a(uint px) { return (px >> 24u) & 0xffu; }

static inline float dh_luma_of(uint px) {
    return 0.2126f * float(dh_unpack_r(px))
         + 0.7152f * float(dh_unpack_g(px))
         + 0.0722f * float(dh_unpack_b(px));
}

// CPU twin rounds (Rust f32::round) and then clamps; MSL `round` has the same
// ties-away-from-zero rule as CUDA roundf, so no floor(x+0.5) is used here.
static inline uint dh_quantize_u8(float v) {
    return uint(clamp(round(v), 0.0f, 255.0f));
}

kernel void detail_blur_h(device const uint *src [[buffer(1)]],
                          device float *luma_h [[buffer(2)]],
                          constant DetailParams &params [[buffer(0)]],
                          uint2 gid [[thread_position_in_grid]]) {
    int w = int(params.size.x);
    int h = int(params.size.y);
    int x = int(gid.x);
    int y = int(gid.y);
    // Grid guard: widths are not assumed to be multiples of 16.
    if (x >= w || y >= h) {
        return;
    }
    uint row = uint(y) * uint(w);
    float acc = 0.0f;
    acc = acc + 1.0f * dh_luma_of(src[row + uint(dh_clamp_index(x - 2, w))]);
    acc = acc + 4.0f * dh_luma_of(src[row + uint(dh_clamp_index(x - 1, w))]);
    acc = acc + 6.0f * dh_luma_of(src[row + uint(dh_clamp_index(x, w))]);
    acc = acc + 4.0f * dh_luma_of(src[row + uint(dh_clamp_index(x + 1, w))]);
    acc = acc + 1.0f * dh_luma_of(src[row + uint(dh_clamp_index(x + 2, w))]);
    luma_h[row + uint(x)] = acc * 0.0625f;
}

kernel void detail_blur_v(device const float *luma_h [[buffer(2)]],
                          device float *luma_v [[buffer(3)]],
                          constant DetailParams &params [[buffer(0)]],
                          uint2 gid [[thread_position_in_grid]]) {
    int w = int(params.size.x);
    int h = int(params.size.y);
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= w || y >= h) {
        return;
    }
    uint column = uint(x);
    uint stride = uint(w);
    float acc = 0.0f;
    acc = acc + 1.0f * luma_h[uint(dh_clamp_index(y - 2, h)) * stride + column];
    acc = acc + 4.0f * luma_h[uint(dh_clamp_index(y - 1, h)) * stride + column];
    acc = acc + 6.0f * luma_h[uint(dh_clamp_index(y, h)) * stride + column];
    acc = acc + 4.0f * luma_h[uint(dh_clamp_index(y + 1, h)) * stride + column];
    acc = acc + 1.0f * luma_h[uint(dh_clamp_index(y + 2, h)) * stride + column];
    luma_v[uint(y) * stride + column] = acc * 0.0625f;
}

// Flat 1-D dispatch: index = threadgroup_id.x * 256 + thread_index_in_threadgroup,
// so one workgroup of 16x16 threads covers 256 consecutive pixels.
kernel void detail_sharpen_hist(
    device const uint *src [[buffer(1)]],
    device const float *luma_v [[buffer(3)]],
    device uint *dst [[buffer(4)]],
    device atomic_uint *hist [[buffer(5)]],
    constant DetailParams &params [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    // Two private threadgroup banks; see the header note on why two.
    threadgroup atomic_uint bins[2048];

    uint copy = lid / DH_BANK_SPLIT;
    uint bank = copy * DH_BINS_PER_COPY;

    for (uint i = lid; i < DH_HIST_ENTRIES; i += DH_THREADS) {
        atomic_store_explicit(&bins[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint index = tgid * DH_THREADS + lid;
    uint count = params.size.x * params.size.y;
    if (index < count) {
        uint px = src[index];
        float current = dh_luma_of(px);
        float goal_luma = clamp(current + (current - luma_v[index]) * params.amount,
                                0.0f, 255.0f);
        uint r = dh_unpack_r(px);
        uint g = dh_unpack_g(px);
        uint b = dh_unpack_b(px);
        // Same dead band as `mock/detail.rs`: a change under 1/20 of a code
        // value is not written back, so the output byte is the input byte.
        if (fabs(goal_luma - current) >= 0.05f) {
            float f = 1.0f;
            if (current > 1.0f) {
                f = goal_luma / current;
            }
            r = dh_quantize_u8(float(r) * f);
            g = dh_quantize_u8(float(g) * f);
            b = dh_quantize_u8(float(b) * f);
        }
        dst[index] = r | (g << 8u) | (b << 16u) | (dh_unpack_a(px) << 24u);

        atomic_fetch_add_explicit(&bins[bank + r], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&bins[bank + 256u + g], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&bins[bank + 512u + b], 1u, memory_order_relaxed);
        // Luma bin of the *byte* values, truncated the way the CUDA kernel and
        // `histogram_cpu_ref` do it.
        float luma_out = 0.2126f * float(r) + 0.7152f * float(g) + 0.0722f * float(b);
        uint luma_bin = uint(clamp(luma_out, 0.0f, 255.0f));
        atomic_fetch_add_explicit(&bins[bank + 768u + luma_bin], 1u, memory_order_relaxed);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Reduce the two private banks and publish each non-zero bin once.
    for (uint j = lid; j < DH_BINS; j += DH_THREADS) {
        uint value = atomic_load_explicit(&bins[j], memory_order_relaxed)
                   + atomic_load_explicit(&bins[DH_BINS_PER_COPY + j], memory_order_relaxed);
        if (value != 0u) {
            atomic_fetch_add_explicit(&hist[j], value, memory_order_relaxed);
        }
    }
}
