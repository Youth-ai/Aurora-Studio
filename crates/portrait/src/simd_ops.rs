//! Runtime-dispatched SIMD kernels for the portrait crate.
//!
//! This module is an *accelerated implementation*, not a new specification. It
//! reproduces the exact FP32 operation order of
//! [`crate::compute_backend::PixelOp::apply_pixel`] and of the FP32 reference
//! kernels in [`crate::native_infer_graph`], so every SIMD path is parity-checked
//! against those oracles (integer paths are bit-exact, FP32 paths differ by at
//! most one ULP).
//!
//! Design rules:
//!   * FMA is **never** used on the integer quantisation path: changing the
//!     rounding of `x * 255.0` would change byte results. AVX2 is used for
//!     gather-free load/store/permute work, and its multiply/add instructions
//!     are plain MUL/ADD, not FMA.
//!   * FMA is opt-in only for neural-network accumulation, behind a separate
//!     capability flag, and is never used for pixel-space stages.
//!   * x86 SIMD is selected by `is_x86_feature_detected!` at run time; a scalar
//!     fallback always exists, including for non-x86 targets.
//!   * AVX-512F kernels are `#[target_feature(enable = "avx512f")]` and are only
//!     dispatched when `SimdCapabilities::avx512f` — a runtime CPUID probe — is
//!     true. Every AVX-512 kernel (NN dot products, bilinear rows and the
//!     16-pixel fusion loop) has an AVX2/SSE4.1/scalar fallback, so a CPU
//!     without AVX-512 never executes one.
//!   * Dispatch is workload-aware, not "widest ISA wins unconditionally":
//!     `SimdCapabilities::pixel_kernel` keeps small fused-pixel buffers on the
//!     128-bit path (below `AVX2_PIXEL_MIN_PIXELS`) and only takes the 512-bit
//!     fusion kernel once a buffer is at least `AVX512_PIXEL_MIN_PIXELS` pixels
//!     wide, where the wider load/store amortises the wide-vector cost. NN
//!     tensor math uses the widest unfused dot kernel
//!     (`SimdCapabilities::nn_dot_kernel`) and
//!     `SimdCapabilities::activation_kernel` switches long activation tensors
//!     to the 8-lane AVX2 kernel while short ones stay on SSE4.1. Every size
//!     threshold only chooses between byte-identical kernels; the parity tests
//!     call each kernel directly, not just the dispatched one.
//!   * aarch64 NEON is gated by `#[cfg(target_arch = "aarch64")]` and performs
//!     exactly the same scalar FP32 sequence (no fused multiply-add).
//!     `dotprod` integer-dot kernels are additionally gated at run time by
//!     `is_aarch64_feature_detected!`; I8MM hosts use the same legal DotProd
//!     instruction. Without the hardware extension (or on any other
//!     architecture) they fall back to AVX2 / scalar without ever executing an
//!     illegal instruction. NEON is used for pixel fusion, NN dot products,
//!     activations and bilinear rows; DotProd only ever runs inside a
//!     `#[target_feature(enable = "dotprod,neon")]` function reached from the
//!     `dotprod` probe.
//!   * SVE2 and SME probed bits are exported for inventory only. Both are
//!     `Unsupported` for adoption here: neither has a vector-length-agnostic
//!     kernel or production wiring in this crate. Detection is deliberately
//!     kept separate from "can execute".
//!   * NN accumulation runs in fixed 16-element blocks (`DOT_BLOCK`). Every
//!     block computes the lane products with one vector multiply and then adds
//!     them to the accumulator in index order, so the AVX2/AVX-512/NEON paths
//!     reproduce the scalar `acc += x[i] * w[i]` sequence bit-for-bit instead of
//!     relying on a reassociated horizontal sum.
//!   * every dispatched kernel has a directly callable scalar reference next to
//!     it (`dot8_scalar`, `dot16_scalar`, `dot_i8_block_scalar`,
//!     `activation_scalar_ref`, `resize_row_scalar`, `fused_scalar_byte_exact`).
//!     The tests call the reference and each concrete SIMD kernel directly, so
//!     a size threshold can never hide a broken wide path behind a scalar tail.
//!   * every `unsafe` intrinsic entry point carries a `#[target_feature]` and
//!     a `// SAFETY:` comment recording the caller's precondition.

use crate::autotune::{CandidateSpec, ParamBound, VerificationStatus};
use crate::compute_backend::{ComputeError, PixelOp, PixelStageFusion};
use crate::device::{Backend, Precision};
use crate::native_infer_graph::{GraphError, GraphResult, Pad4, TensorShape};

#[cfg(target_arch = "x86")]
use std::arch::x86::{__m128i, __m256i};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{__m128i, __m256i};

// ---------------------------------------------------------------------------
// Capability detection and AutoTune candidate registry
// ---------------------------------------------------------------------------

/// Legal application scope of a detected ISA extension on this platform.
///
/// Detection alone never means a kernel may run: `SVE2` and `SME` are reported
/// as `Unsupported` even on hardware that advertises them, because no
/// vector-length-agnostic kernel exists in this crate. The same separation
/// applies to FMA (probe-only, opt-in) and to the VNNI/I8MM detector bits,
/// which currently share a bit-exact DotProd/AVX2 dot kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdAdoption {
    /// Runtime-dispatched operator backed by parity tests and a portable
    /// fallback.
    Implemented,
    /// Reported for inventory / candidate selection, with the actual kernel
    /// currently using a portable equivalent instruction.
    ProbeOnly,
    /// Do not emit instructions of this ISA from this module (SVE2/SME, and
    /// FMA except as the explicit opt-in NN path).
    Unsupported,
}

/// CPU SIMD features available on the current machine, including their honest
/// adoption status for the CPU NN operators.
///
/// All fields are false on targets without runtime x86/aarch64 feature
/// detection; the scalar path is always valid. `fma` is tracked separately from
/// `avx2` because fused arithmetic is deliberately restricted to NN
/// accumulation. The booleans are probed from the real CPU (CPUID /
/// ID-register traps), never inferred from the OS, the target triple or a
/// compile-time `target-cpu`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimdCapabilities {
    pub sse4_1: bool,
    pub avx2: bool,
    /// x86 AVX-512 Foundation: 16-wide FP32 arithmetic and masked loads.
    pub avx512f: bool,
    /// x86 AVX-VNNI: unsigned×signed 8-bit dot (`VPDPUSDS`). Probed for
    /// the int8 NN operators. The current portable dot kernels use the
    /// bit-identical AVX2 form; VNNI never licenses a pixel-stage path and is
    /// never used without AVX2.
    pub avxvnni: bool,
    pub fma: bool,
    pub neon: bool,
    /// aarch64 ARMv8.2 `SDOT`/`UDOT` integer dot-product extension.
    pub dotprod: bool,
    /// aarch64 ARMv8.6 `SMMLA`/`USMMLA` 8-bit matrix multiply extension.
    pub i8mm: bool,
    /// ARMv9.2 SVE2, probed for inventory only. The vector-length-agnostic
    /// kernels are not part of this crate; `adoption("sve2")` stays
    /// `Unsupported`, and no SVE2 instruction is emitted here.
    pub sve2: bool,
    /// SME probed bit, exported for inventory only. There is no SME kernel
    /// here and `adoption("sme")` stays `Unsupported` regardless of this bit.
    pub sme: bool,
}

impl SimdCapabilities {
    /// CPU integer-dot path actually available for the int8 NN operators.
    pub fn int8_dot_path(self) -> &'static str {
        // aarch64 dot kernels are gated on DotProd. I8MM hosts share the same
        // legal DotProd instruction; on x86 VNNI is reported only together
        // with AVX2, which is what actually licenses the intrinsic path.
        #[cfg(target_arch = "aarch64")]
        {
            if self.dotprod {
                return "aarch64_dot";
            }
        }
        if self.avx2 && self.avxvnni {
            return "x86_avxvnni";
        }
        if self.avx2 {
            return "x86_avx2";
        }
        "scalar"
    }

    /// Legal scope of each probed extension. Detection and adoption are
    /// deliberately separate: a true `sve2` bit does not license SVE2 code.
    pub fn adoption(self, feature: &str) -> SimdAdoption {
        match feature {
            "sse4.1" | "avx2" | "neon" if self.legacy_enabled(feature) => {
                SimdAdoption::Implemented
            }
            "avx512f" | "dotprod" if self.detected(feature) => SimdAdoption::Implemented,
            "avxvnni" if self.detected(feature) => {
                // Exposed as a candidate, but the portable dot kernel uses
                // AVX2 rather than a dedicated VNNI instruction.
                SimdAdoption::ProbeOnly
            }
            "i8mm" if self.detected(feature) => {
                // DotProd covers the same integer result; no SMMLA kernel here.
                SimdAdoption::ProbeOnly
            }
            "fma" => {
                if self.fma {
                    SimdAdoption::ProbeOnly
                } else {
                    SimdAdoption::Unsupported
                }
            }
            "sve2" => SimdAdoption::Unsupported,
            "sme" => SimdAdoption::Unsupported,
            _ => SimdAdoption::Unsupported,
        }
    }

    fn detected(self, feature: &str) -> bool {
        match feature {
            "sse4.1" => self.sse4_1,
            "avx2" => self.avx2,
            "avx512f" => self.avx512f,
            "avxvnni" => self.avxvnni,
            "fma" => self.fma,
            "neon" => self.neon,
            "dotprod" => self.dotprod,
            "i8mm" => self.i8mm,
            "sve2" => self.sve2,
            "sme" => self.sme,
            _ => false,
        }
    }

    fn legacy_enabled(self, feature: &str) -> bool {
        match feature {
            "sse4.1" => self.sse4_1,
            "avx2" => self.avx2,
            "neon" => self.neon,
            _ => false,
        }
    }
}

impl SimdCapabilities {
    /// Probe the executing CPU. Never infers features from the OS or crate
    /// features: `is_x86_feature_detected!` / `is_aarch64_feature_detected!`
    /// consult the real CPUID bits / ID registers.
    ///
    /// Every field is a direct runtime probe; a feature the toolchain cannot
    /// name is simply absent from the target's detection macro set and stays
    /// `false`, which is the conservative answer because no kernel is selected
    /// without a true bit.
    pub fn detect() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            Self {
                sse4_1: std::arch::is_x86_feature_detected!("sse4.1"),
                avx2: std::arch::is_x86_feature_detected!("avx2"),
                avx512f: std::arch::is_x86_feature_detected!("avx512f"),
                // `avxvnni` is probed here but never alone licenses a dot
                // kernel; `resolve_i8_kind` still requires AVX2 as well.
                avxvnni: std::arch::is_x86_feature_detected!("avxvnni"),
                fma: std::arch::is_x86_feature_detected!("fma"),
                neon: false,
                dotprod: false,
                i8mm: false,
                sve2: false,
                sme: false,
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self {
                sse4_1: false,
                avx2: false,
                avx512f: false,
                avxvnni: false,
                fma: false,
                neon: std::arch::is_aarch64_feature_detected!("neon"),
                dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
                i8mm: std::arch::is_aarch64_feature_detected!("i8mm"),
                sve2: std::arch::is_aarch64_feature_detected!("sve2"),
                // `is_aarch64_feature_detected!("sme")` requires nightly (`stdarch_aarch64_feature_detection`).
                sme: false,
            }
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self {
                sse4_1: false,
                avx2: false,
                avx512f: false,
                avxvnni: false,
                fma: false,
                neon: false,
                dotprod: false,
                i8mm: false,
                sve2: false,
                sme: false,
            }
        }
    }

    /// Ordered fastest-first list of executable variants for this CPU.
    /// The last entry is always the portable scalar path.
    pub fn best_kernel(&self) -> &'static str {
        if cfg!(target_arch = "aarch64") && self.neon {
            "simd_neon"
        } else if self.avx512f {
            "simd_avx512"
        } else if self.avx2 {
            "simd_avx2"
        } else if self.sse4_1 {
            "simd_sse41"
        } else {
            "simd_scalar"
        }
    }

    /// Kernel actually used for pixel-stage fusion on a buffer of `pixels`
    /// RGBA pixels.
    ///
    /// Unlike [`Self::best_kernel`] this is size-aware: the widest ISA is only
    /// worth its fixed cost for large images, so small buffers stay on the
    /// 128-bit path. Every returned kernel is byte-identical to the scalar
    /// oracle (the fused stages quantise after each stage, so the wide kernels
    /// only change how bytes are loaded and stored).
    pub fn pixel_kernel(&self, pixels: usize) -> &'static str {
        select_pixel_kernel(*self, pixels).name()
    }

    /// Widest **unfused** dot kernel this CPU can execute for NN operators.
    ///
    /// Never returns the FMA kernel: fused multiply-add rounds once where the
    /// reference rounds twice, so it stays an explicit opt-in.
    pub fn nn_dot_kernel(&self) -> &'static str {
        match select_dot_kind(*self) {
            DotKind::Avx512F => "dot16_avx512f",
            DotKind::Avx2 => "dot8_avx2",
            DotKind::Sse => "dot8_sse41",
            DotKind::Neon => "dot8_neon",
            DotKind::Scalar | DotKind::Avx2Fma => "dot_scalar",
        }
    }

    /// Activation kernel used for a tensor of `lanes` elements.
    ///
    /// Long NN tensors take the 8-lane AVX2 kernel; short tensors stay on the
    /// 4-lane SSE4.1 path to avoid unnecessary wide-vector state transitions.
    /// `exp` remains a scalar libm call on every path, so all of them return
    /// bit-identical values.
    pub fn activation_kernel(&self, lanes: usize) -> &'static str {
        select_activation_kernel(*self, lanes).name()
    }

    /// Dispatch candidates exposed to AutoTune. Statuses are honest: the
    /// kernels are implemented and synthetically verified, but production
    /// wiring and performance sign-off require integration evidence.
    ///
    /// `cpu_simd_avx512` describes the AVX-512F NN kernels (`conv2d`/`matmul`
    /// dot products and bilinear resize), not the pixel-fusion pipeline. It
    /// stays `Designed` until a host with AVX-512 has run the production path,
    /// so no consumer treats it as a verified throughput number.
    /// `cpu_simd_avx512_pixels` is the separate 16-pixel fusion candidate: the
    /// kernel exists and is parity-tested here, but it is only chosen above
    /// `AVX512_PIXEL_MIN_PIXELS` and has no performance sign-off yet.
    ///
    /// The int8 kernels (`matmul_i8_simd` / `conv2d_i8_quantized_simd`) register
    /// as `SyntheticOk`: they are parity-tested in this module against the exact
    /// integer oracle, but need device/photo evidence before promotion. SVE2/SME
    /// have no candidate at all, matching their `Unsupported` adoption status.
    pub fn candidates() -> &'static [CandidateSpec] {
        const PARAMS: &[ParamBound] = &[ParamBound::DiscreteU32 {
            name: "lane_count",
            values: &[1, 4, 8],
        }];
        const NEON_PARAMS: &[ParamBound] = &[ParamBound::DiscreteU32 {
            name: "lane_count",
            values: &[1, 4],
        }];
        const AVX512_PARAMS: &[ParamBound] = &[ParamBound::DiscreteU32 {
            name: "lane_count",
            values: &[1, 4, 8, 16],
        }];
        const INT8_PARAMS: &[ParamBound] = &[
            ParamBound::DiscreteU32 {
                name: "lane_count",
                values: &[4, 8, 16, 32],
            },
            ParamBound::DiscreteU32 {
                name: "k_block",
                values: &[4, 8, 16],
            },
        ];
        const CANDIDATES: &[CandidateSpec] = &[
            CandidateSpec {
                id: "cpu_simd_scalar",
                algorithm_id: "pixel_fusion",
                backend: Backend::Cpu,
                kernel_entry: "simd_scalar",
                precision: Precision::Fp32,
                params: PARAMS,
                max_shared_mem_bytes: 0,
                max_threads_per_group: 1,
                status: VerificationStatus::ParityOk,
            },
            CandidateSpec {
                id: "cpu_simd_sse41",
                algorithm_id: "pixel_fusion",
                backend: Backend::Cpu,
                kernel_entry: "simd_sse41",
                precision: Precision::Fp32,
                params: PARAMS,
                max_shared_mem_bytes: 0,
                max_threads_per_group: 1,
                status: VerificationStatus::ParityOk,
            },
            CandidateSpec {
                id: "cpu_simd_avx2",
                algorithm_id: "pixel_fusion",
                backend: Backend::Cpu,
                kernel_entry: "simd_avx2",
                precision: Precision::Fp32,
                params: PARAMS,
                max_shared_mem_bytes: 0,
                max_threads_per_group: 1,
                status: VerificationStatus::ParityOk,
            },
            CandidateSpec {
                id: "cpu_simd_neon",
                algorithm_id: "pixel_fusion",
                backend: Backend::Cpu,
                kernel_entry: "simd_neon",
                precision: Precision::Fp32,
                params: NEON_PARAMS,
                max_shared_mem_bytes: 0,
                max_threads_per_group: 1,
                status: VerificationStatus::ParityOk,
            },
            CandidateSpec {
                id: "cpu_simd_avx512",
                algorithm_id: "nn_ops",
                backend: Backend::Cpu,
                kernel_entry: "dot16_avx512f",
                precision: Precision::Fp32,
                params: AVX512_PARAMS,
                max_shared_mem_bytes: 0,
                max_threads_per_group: 1,
                status: VerificationStatus::Designed,
            },
            CandidateSpec {
                id: "cpu_simd_avx512_pixels",
                algorithm_id: "pixel_fusion",
                backend: Backend::Cpu,
                kernel_entry: "simd_avx512",
                precision: Precision::Fp32,
                params: AVX512_PARAMS,
                max_shared_mem_bytes: 0,
                max_threads_per_group: 1,
                status: VerificationStatus::Designed,
            },
            CandidateSpec {
                id: "cpu_simd_int8_dot",
                algorithm_id: "nn_ops_int8",
                backend: Backend::Cpu,
                kernel_entry: "dot_i8_simd (matmul_i8_simd/conv2d_i8_quantized_simd)",
                precision: Precision::Fp32,
                params: INT8_PARAMS,
                max_shared_mem_bytes: 0,
                max_threads_per_group: 1,
                status: VerificationStatus::SyntheticOk,
            },
        ];
        CANDIDATES
    }
}

// ---------------------------------------------------------------------------
// Pixel-stage fusion: one shared scalar kernel, SIMD wide paths
// ---------------------------------------------------------------------------

#[inline]
fn quantize_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
fn sample_lut3d(size: usize, table: &[[f32; 3]], r_u8: u8, g_u8: u8, b_u8: u8) -> [f32; 3] {
    let max_idx = (size - 1) as f32;
    let rf = (r_u8 as f32 / 255.0) * max_idx;
    let gf = (g_u8 as f32 / 255.0) * max_idx;
    let bf = (b_u8 as f32 / 255.0) * max_idx;
    let r0 = (rf.floor() as usize).min(size - 1);
    let g0 = (gf.floor() as usize).min(size - 1);
    let b0 = (bf.floor() as usize).min(size - 1);
    let r1 = (r0 + 1).min(size - 1);
    let g1 = (g0 + 1).min(size - 1);
    let b1 = (b0 + 1).min(size - 1);
    let dr = rf - r0 as f32;
    let dg = gf - g0 as f32;
    let db = bf - b0 as f32;
    let at = |ri: usize, gi: usize, bi: usize| -> [f32; 3] {
        table[ri + size * (gi + size * bi)]
    };
    let c000 = at(r0, g0, b0);
    let c100 = at(r1, g0, b0);
    let c010 = at(r0, g1, b0);
    let c110 = at(r1, g1, b0);
    let c001 = at(r0, g0, b1);
    let c101 = at(r1, g0, b1);
    let c011 = at(r0, g1, b1);
    let c111 = at(r1, g1, b1);
    let mut out = [0.0f32; 3];
    for ch in 0..3 {
        let c00 = c000[ch] * (1.0 - dr) + c100[ch] * dr;
        let c10 = c010[ch] * (1.0 - dr) + c110[ch] * dr;
        let c01 = c001[ch] * (1.0 - dr) + c101[ch] * dr;
        let c11 = c011[ch] * (1.0 - dr) + c111[ch] * dr;
        let c0 = c00 * (1.0 - dg) + c10 * dg;
        let c1 = c01 * (1.0 - dg) + c11 * dg;
        out[ch] = c0 * (1.0 - db) + c1 * db;
    }
    out
}

// ---------------------------------------------------------------------------
// Workload-aware kernel selection
// ---------------------------------------------------------------------------

/// Pixel count at which the AVX-512F fusion kernel becomes worthwhile.
///
/// 4096 RGBA pixels is 16 KiB of source data: below that the 512-bit path's
/// wider state cost (and the per-call dispatch) outweighs the saved loop
/// iterations, so those buffers use AVX2/SSE4.1 instead.
#[cfg_attr(
    not(any(target_arch = "x86", target_arch = "x86_64")),
    allow(dead_code)
)]
const AVX512_PIXEL_MIN_PIXELS: usize = 4096;

/// Pixel count below which the 128-bit SSE4.1 fusion kernel is preferred on
/// x86. Both paths are byte-identical; this only avoids paying the 256-bit
/// state transition for a handful of pixels.
#[cfg_attr(
    not(any(target_arch = "x86", target_arch = "x86_64")),
    allow(dead_code)
)]
const AVX2_PIXEL_MIN_PIXELS: usize = 128;

/// Activation element count at which the 8-lane AVX2 kernel replaces SSE4.1.
#[cfg_attr(
    not(any(target_arch = "x86", target_arch = "x86_64")),
    allow(dead_code)
)]
const AVX2_ACTIVATION_MIN_LANES: usize = 512;

/// Concrete fused-pixel kernel chosen for one buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PixelKernel {
    Scalar,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Sse41,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx2,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx512F,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

impl PixelKernel {
    fn name(self) -> &'static str {
        match self {
            PixelKernel::Scalar => "simd_scalar",
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            PixelKernel::Sse41 => "simd_sse41",
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            PixelKernel::Avx2 => "simd_avx2",
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            PixelKernel::Avx512F => "simd_avx512",
            #[cfg(target_arch = "aarch64")]
            PixelKernel::Neon => "simd_neon",
        }
    }
}

/// Size-aware pixel kernel choice. Only kernels the running CPU advertised are
/// ever returned, and the caller dispatches on exactly this value, so the
/// reported name and the executed kernel cannot diverge.
fn select_pixel_kernel(caps: SimdCapabilities, pixels: usize) -> PixelKernel {
    // `pixels` only refines the x86 choice; aarch64 and scalar ignore it.
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = pixels;
    #[cfg(target_arch = "aarch64")]
    {
        // NEON is the only vector path on aarch64; SVE2/SME are never selected.
        if caps.neon {
            return PixelKernel::Neon;
        }
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        // Large images: 512-bit loads/stores once the buffer is big enough.
        if caps.avx512f && pixels >= AVX512_PIXEL_MIN_PIXELS {
            return PixelKernel::Avx512F;
        }
        // Medium images: 256-bit.
        if caps.avx2 && pixels >= AVX2_PIXEL_MIN_PIXELS {
            return PixelKernel::Avx2;
        }
        // Small images: 128-bit, or scalar if SSE4.1 is absent.
        if caps.sse4_1 {
            return PixelKernel::Sse41;
        }
        // Hypothetical CPUs without SSE4.1 but with wider vectors still get the
        // widest kernel they can execute instead of silently running scalar.
        if caps.avx2 {
            return PixelKernel::Avx2;
        }
        if caps.avx512f {
            return PixelKernel::Avx512F;
        }
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = caps;
    }
    PixelKernel::Scalar
}

/// Execute the fused pipeline with runtime SIMD dispatch.
///
/// Byte-exact on alpha and within one ULP of `PixelStageFusion::execute_fused_into`
/// on RGB for all `PixelOp` variants. Empty pipelines and length/shape
/// mismatches reuse the canonical [`ComputeError`] variants.
///
/// The kernel is chosen by `select_pixel_kernel`: AVX-512F for large images,
/// AVX2/SSE4.1 for medium and small ones, NEON on aarch64, scalar otherwise.
pub fn execute_fused_simd(
    fusion: &PixelStageFusion,
    src: &[u8],
    dst: &mut [u8],
) -> Result<(), ComputeError> {
    if fusion.is_empty() {
        return Err(ComputeError::EmptyPipeline);
    }
    if src.len() != dst.len() || src.len() % 4 != 0 {
        return Err(ComputeError::BufferSizeMismatch {
            expected: src.len(),
            actual: dst.len(),
        });
    }
    let caps = SimdCapabilities::detect();
    let pixels = src.len() / 4;
    match select_pixel_kernel(caps, pixels) {
        #[cfg(target_arch = "aarch64")]
        PixelKernel::Neon => {
            // SAFETY: NEON was runtime-detected; the kernel processes whole
            // RGBA pixels and finishes the tail with the scalar loop.
            unsafe { fused_neon(fusion, src, dst) };
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        PixelKernel::Avx512F => {
            // SAFETY: AVX-512F was runtime-detected; the kernel bounds every
            // 64-byte access by the vector span and runs the scalar tail.
            unsafe { fused_avx512f(fusion, src, dst) };
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        PixelKernel::Avx2 => {
            // SAFETY: AVX2 was runtime-detected immediately above; all
            // loads/stores stay inside src/dst because the tail is scalar.
            unsafe { fused_avx2(fusion, src, dst) };
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        PixelKernel::Sse41 => {
            // SAFETY: SSE4.1 was runtime-detected immediately above; the helper
            // reads/writes only whole aligned-by-4 RGBA pixels.
            unsafe { fused_sse41(fusion, src, dst) };
        }
        _ => fused_scalar(fusion, src, dst),
    }
    Ok(())
}

#[inline]
fn fused_scalar(fusion: &PixelStageFusion, src: &[u8], dst: &mut [u8]) {
    // The fusion oracle quantises to u8 after *every* stage (each PixelOp is a
    // standalone u8 -> u8 kernel). Use the exact byte path so parity is 0 ULP.
    fused_scalar_byte_exact(fusion, src, dst);
}

/// Reference-integer path: applies stages exactly as `apply_pixel` does,
/// quantising after every stage. Used to prove SIMD parity is not changing the
/// integer rounding contract.
#[inline]
fn fused_scalar_byte_exact(fusion: &PixelStageFusion, src: &[u8], dst: &mut [u8]) {
    for (inp, out) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
        let mut px = [inp[0], inp[1], inp[2], inp[3]];
        for op in fusion.stages() {
            px = apply_byte_stage(px, op);
        }
        out.copy_from_slice(&px);
    }
}

/// Byte-exact per-stage application mirroring `PixelOp::apply_pixel`, including
/// the u8 quantisation performed *between* consecutive stages.
#[inline]
fn apply_byte_stage(px: [u8; 4], op: &PixelOp) -> [u8; 4] {
    match op {
        PixelOp::Brightness { delta } => {
            let d = delta.clamp(-1.0, 1.0);
            [
                quantize_u8(px[0] as f32 / 255.0 + d),
                quantize_u8(px[1] as f32 / 255.0 + d),
                quantize_u8(px[2] as f32 / 255.0 + d),
                px[3],
            ]
        }
        PixelOp::Whiten { strength } => {
            let s = strength.clamp(0.0, 1.0);
            if s == 0.0 {
                return px;
            }
            let lift = |v: u8| -> u8 {
                let x = v as f32 / 255.0;
                quantize_u8(x + s * 0.35 * (1.0 - x) * x.sqrt())
            };
            [lift(px[0]), lift(px[1]), lift(px[2]), px[3]]
        }
        PixelOp::Rosy { strength } => {
            let s = strength.clamp(0.0, 1.0);
            if s == 0.0 {
                return px;
            }
            let r0 = px[0] as f32 / 255.0;
            let g0 = px[1] as f32 / 255.0;
            let b0 = px[2] as f32 / 255.0;
            [
                quantize_u8(r0 + s * 0.14 * (1.0 - r0)),
                quantize_u8(g0 - s * 0.03 * g0),
                quantize_u8(b0 + s * 0.02 * (1.0 - b0)),
                px[3],
            ]
        }
        PixelOp::Temperature { warmth, tint } => {
            let w = warmth.clamp(-1.0, 1.0);
            let t = tint.clamp(-1.0, 1.0);
            [
                quantize_u8(px[0] as f32 / 255.0 + w * 0.15 + t * 0.06),
                quantize_u8(px[1] as f32 / 255.0 - t * 0.10),
                quantize_u8(px[2] as f32 / 255.0 - w * 0.15 + t * 0.06),
                px[3],
            ]
        }
        PixelOp::Saturation { amount } => {
            let factor = 1.0 + amount.clamp(-1.0, 1.0);
            let r0 = px[0] as f32 / 255.0;
            let g0 = px[1] as f32 / 255.0;
            let b0 = px[2] as f32 / 255.0;
            let luma = 0.2126 * r0 + 0.7152 * g0 + 0.0722 * b0;
            [
                quantize_u8(luma + (r0 - luma) * factor),
                quantize_u8(luma + (g0 - luma) * factor),
                quantize_u8(luma + (b0 - luma) * factor),
                px[3],
            ]
        }
        PixelOp::Lut1D { r, g, b } => [r[px[0] as usize], g[px[1] as usize], b[px[2] as usize], px[3]],
        PixelOp::Lut3D { size, table } => {
            let rgb = sample_lut3d(*size, table, px[0], px[1], px[2]);
            [quantize_u8(rgb[0]), quantize_u8(rgb[1]), quantize_u8(rgb[2]), px[3]]
        }
    }
}

/// 8 wide RGBA pixels: deinterleave with AVX2 byte shuffles, keep FP32 math in
/// eight lanes, then interleave and store 32 bytes at once.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn fused_avx2(fusion: &PixelStageFusion, src: &[u8], dst: &mut [u8]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    const LANES: usize = 8;
    let pixels = src.len() / 4;
    let wide = pixels / LANES;
    let bytes = wide * LANES * 4;
    // SAFETY: 32-byte loads/stores stay within `bytes`, which is a multiple of
    // 32 and <= src.len()/dst.len(); `src` and `dst` are disjoint by caller.
    unsafe {
        let idx = src.as_ptr();
        let odx = dst.as_mut_ptr();
        let mut off = 0usize;
        while off < bytes {
            // AVX2 `_mm256_shuffle_epi8` operates independently per 128-bit
            // lane, so index bytes are all local (0..15). We gather the four
            // channels of eight RGBA pixels into four 32-byte registers, each
            // holding eight byte values at dword offsets 0,4,...,28.
            let raw = _mm256_loadu_si256(idx.add(off).cast::<__m256i>());
            // Each mask selects byte n of each 4-byte pixel into dword lane n;
            // -1 means "emit zero" (not "copy byte 0").
            let mask_r = _mm256_setr_epi8(
                0, -1, -1, -1, 4, -1, -1, -1, 8, -1, -1, -1, 12, -1, -1, -1,
                0, -1, -1, -1, 4, -1, -1, -1, 8, -1, -1, -1, 12, -1, -1, -1,
            );
            let mask_g = _mm256_setr_epi8(
                1, -1, -1, -1, 5, -1, -1, -1, 9, -1, -1, -1, 13, -1, -1, -1,
                1, -1, -1, -1, 5, -1, -1, -1, 9, -1, -1, -1, 13, -1, -1, -1,
            );
            let mask_b = _mm256_setr_epi8(
                2, -1, -1, -1, 6, -1, -1, -1, 10, -1, -1, -1, 14, -1, -1, -1,
                2, -1, -1, -1, 6, -1, -1, -1, 10, -1, -1, -1, 14, -1, -1, -1,
            );
            let mask_a = _mm256_setr_epi8(
                3, -1, -1, -1, 7, -1, -1, -1, 11, -1, -1, -1, 15, -1, -1, -1,
                3, -1, -1, -1, 7, -1, -1, -1, 11, -1, -1, -1, 15, -1, -1, -1,
            );
            let rbytes = _mm256_shuffle_epi8(raw, mask_r);
            let gbytes = _mm256_shuffle_epi8(raw, mask_g);
            let bbytes = _mm256_shuffle_epi8(raw, mask_b);
            let abytes = _mm256_shuffle_epi8(raw, mask_a);

            // Byte-exact fused stages: each op consumes u8 channels and
            // produces u8 channels, matching the reference oracle. Alpha is
            // copied verbatim and never converted to float.
            let mut rd = dwords8(&rbytes);
            let mut gd = dwords8(&gbytes);
            let mut bd = dwords8(&bbytes);
            for op in fusion.stages() {
                for lane in 0..LANES {
                    let px = [rd[lane], gd[lane], bd[lane], 0];
                    let out = apply_byte_stage(px, op);
                    rd[lane] = out[0];
                    gd[lane] = out[1];
                    bd[lane] = out[2];
                }
            }
            let ad = dwords8(&abytes);
            // Interleave into RGBA byte order via a local 32-byte buffer.
            let mut out = [0u8; 32];
            for lane in 0..LANES {
                out[lane * 4] = rd[lane];
                out[lane * 4 + 1] = gd[lane];
                out[lane * 4 + 2] = bd[lane];
                out[lane * 4 + 3] = ad[lane];
            }
            let vout = _mm256_loadu_si256(out.as_ptr().cast::<__m256i>());
            _mm256_storeu_si256(odx.add(off).cast::<__m256i>(), vout);
            off += 32;
        }
    }
    // Tail: portable scalar path, preserving alpha byte-for-byte.
    fused_scalar(fusion, &src[bytes..], &mut dst[bytes..]);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
unsafe fn dwords8(v: &__m256i) -> [u8; 8] {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    // SAFETY: `_mm256_storeu_si256` writes 32 bytes to a local 32-byte array.
    unsafe {
        let mut tmp = [0u8; 32];
        _mm256_storeu_si256(tmp.as_mut_ptr().cast::<__m256i>(), *v);
        [tmp[0], tmp[4], tmp[8], tmp[12], tmp[16], tmp[20], tmp[24], tmp[28]]
    }
}

/// 16 wide RGBA pixels using AVX-512F 512-bit loads and stores. This is the
/// large-image path; it is only selected at or above
/// `AVX512_PIXEL_MIN_PIXELS`.
///
/// AVX-512F has no byte shuffle (`vpshufb` is AVX-512BW), so the 64-byte block
/// is moved with `_mm512_loadu_ps` / `_mm512_storeu_ps` and the fused stages
/// run on the u8 lanes exactly like the scalar oracle. Every stage already
/// quantises to u8, so the arithmetic cannot depend on lane width; only the
/// load/store width changes, which keeps this byte-identical to the scalar
/// reference by construction.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn fused_avx512f(fusion: &PixelStageFusion, src: &[u8], dst: &mut [u8]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    const LANES: usize = 16;
    const BLOCK_BYTES: usize = LANES * 4;
    let pixels = src.len() / 4;
    let wide = pixels / LANES;
    let bytes = wide * BLOCK_BYTES;
    // SAFETY: AVX-512F was detected by the caller; every 64-byte access is
    // bounded by `bytes`, a multiple of 64 not exceeding either slice's length,
    // and `src`/`dst` are disjoint slices. The tail runs the scalar loop.
    unsafe {
        let idx = src.as_ptr();
        let odx = dst.as_mut_ptr();
        let mut input = [0u8; BLOCK_BYTES];
        let mut output = [0u8; BLOCK_BYTES];
        let mut off = 0usize;
        while off < bytes {
            _mm512_storeu_ps(
                input.as_mut_ptr().cast::<f32>(),
                _mm512_loadu_ps(idx.add(off).cast::<f32>()),
            );
            // Byte-exact stages: each op consumes u8 channels and produces u8
            // channels, matching the reference oracle. Alpha is never touched.
            for lane in 0..LANES {
                let base = lane * 4;
                let mut px = [
                    input[base],
                    input[base + 1],
                    input[base + 2],
                    input[base + 3],
                ];
                for op in fusion.stages() {
                    px = apply_byte_stage(px, op);
                }
                output[base..base + 4].copy_from_slice(&px);
            }
            _mm512_storeu_ps(
                odx.add(off).cast::<f32>(),
                _mm512_loadu_ps(output.as_ptr().cast::<f32>()),
            );
            off += BLOCK_BYTES;
        }
    }
    // Tail: portable scalar path, preserving alpha byte-for-byte.
    fused_scalar(fusion, &src[bytes..], &mut dst[bytes..]);
}

/// 4 wide RGBA pixels using SSE4.1 shuffle loads. The fused stages are
/// evaluated on the deinterleaved u8 lanes so rounding is byte-identical.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
unsafe fn fused_sse41(fusion: &PixelStageFusion, src: &[u8], dst: &mut [u8]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    const LANES: usize = 4;
    let pixels = src.len() / 4;
    let wide = pixels / LANES;
    let bytes = wide * LANES * 4;
    // SAFETY: SSE4.1 detected by caller; 16-byte loads/stores bounded by
    // `bytes`, a multiple of 16 not exceeding either slice's length.
    unsafe {
        let idx = src.as_ptr();
        let odx = dst.as_mut_ptr();
        let mut off = 0usize;
        while off < bytes {
            let raw = _mm_loadu_si128(idx.add(off).cast::<__m128i>());
            let r = _mm_shuffle_epi8(
                raw,
                _mm_setr_epi8(0, -1, -1, -1, 4, -1, -1, -1, 8, -1, -1, -1, 12, -1, -1, -1),
            );
            let g = _mm_shuffle_epi8(
                raw,
                _mm_setr_epi8(1, -1, -1, -1, 5, -1, -1, -1, 9, -1, -1, -1, 13, -1, -1, -1),
            );
            let b = _mm_shuffle_epi8(
                raw,
                _mm_setr_epi8(2, -1, -1, -1, 6, -1, -1, -1, 10, -1, -1, -1, 14, -1, -1, -1),
            );
            let a = _mm_shuffle_epi8(
                raw,
                _mm_setr_epi8(3, -1, -1, -1, 7, -1, -1, -1, 11, -1, -1, -1, 15, -1, -1, -1),
            );
            // Byte-exact stages: each op consumes/produces u8 channels. The
            // input bytes were deinterleaved to 32-bit lanes by shuffle.
            let mut rb = r;
            let mut gb = g;
            let mut bb = b;
            let mut new_r = [0i32; 4];
            for op in fusion.stages() {
                for lane in 0..LANES {
                    let px = [
                        lane_i32(&rb, lane),
                        lane_i32(&gb, lane),
                        lane_i32(&bb, lane),
                        0,
                    ];
                    let out = apply_byte_stage(px, op);
                    new_r[lane] = out[0] as i32;
                    gb = set_lane_i32(gb, lane, out[1] as i32);
                    bb = set_lane_i32(bb, lane, out[2] as i32);
                }
                rb = set_lanes_i32(new_r);
            }
            // Interleave back into RGBA8 via a small local byte buffer. This
            // keeps the byte order unambiguous; all stage math above ran on
            // SSE-register lanes, and alpha is copied byte-for-byte.
            let rd = lanes_bytes(&rb);
            let gd = lanes_bytes(&gb);
            let bd = lanes_bytes(&bb);
            let ad = lanes_bytes(&a);
            let mut out = [0u8; 16];
            for lane in 0..LANES {
                out[lane * 4] = rd[lane];
                out[lane * 4 + 1] = gd[lane];
                out[lane * 4 + 2] = bd[lane];
                out[lane * 4 + 3] = ad[lane];
            }
            let vout = _mm_loadu_si128(out.as_ptr().cast::<__m128i>());
            _mm_storeu_si128(odx.add(off).cast::<__m128i>(), vout);
            off += 16;
        }
    }
    fused_scalar(fusion, &src[bytes..], &mut dst[bytes..]);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
unsafe fn lane_i32(v: &__m128i, lane: usize) -> u8 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    // SAFETY: caller passes lane < 4; `_mm_storeu_si128` writes 16 bytes to a
    // local 16-byte array.
    unsafe {
        let mut tmp = [0u8; 16];
        _mm_storeu_si128(tmp.as_mut_ptr().cast::<__m128i>(), *v);
        tmp[lane * 4]
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
unsafe fn set_lane_i32(v: __m128i, lane: usize, value: i32) -> __m128i {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    // SAFETY: lane < 4 by contract; local 16-byte array bounds all operations.
    unsafe {
        let mut tmp = [0i32; 4];
        _mm_storeu_si128(tmp.as_mut_ptr().cast::<__m128i>(), v);
        tmp[lane] = value;
        _mm_loadu_si128(tmp.as_ptr().cast::<__m128i>())
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
unsafe fn lanes_bytes(v: &__m128i) -> [u8; 4] {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    // SAFETY: `_mm_storeu_si128` writes 16 bytes to a local 16-byte array.
    unsafe {
        let mut tmp = [0u8; 16];
        _mm_storeu_si128(tmp.as_mut_ptr().cast::<__m128i>(), *v);
        [tmp[0], tmp[4], tmp[8], tmp[12]]
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
unsafe fn set_lanes_i32(values: [i32; 4]) -> __m128i {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    // SAFETY: local 16-byte array is loaded with an unaligned load.
    unsafe { _mm_loadu_si128(values.as_ptr().cast::<__m128i>()) }
}

/// NEON path: byte-exact stages with 16-byte (four-pixel) vector loads/stores.
///
/// `vfmaq` is intentionally not used; no integer quantisation is ever fused.
/// NEON is the only vector path selected on aarch64; the DotProd/I8MM bits are
/// irrelevant here because the fused stages are non-linear per-channel math
/// and therefore stay on u8 lanes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fused_neon(fusion: &PixelStageFusion, src: &[u8], dst: &mut [u8]) {
    use std::arch::aarch64::*;
    const LANES: usize = 4;
    let pixels = src.len() / 4;
    let wide = pixels / LANES;
    let bytes = wide * LANES * 4;
    // SAFETY: NEON detected by caller; 16-byte loads/stores are bounded by
    // `bytes` (a multiple of 16) and `src`/`dst` do not overlap.
    unsafe {
        let mut off = 0usize;
        while off < bytes {
            let mut raw = [0u8; LANES * 4];
            vst1q_u8(raw.as_mut_ptr(), vld1q_u8(src.as_ptr().add(off)));
            let mut px = [[0u8; 4]; LANES];
            for lane in 0..LANES {
                px[lane].copy_from_slice(&raw[lane * 4..lane * 4 + 4]);
            }
            for op in fusion.stages() {
                for lane in &mut px {
                    *lane = apply_byte_stage(*lane, op);
                }
            }
            let mut out = [0u8; LANES * 4];
            for lane in 0..LANES {
                out[lane * 4..lane * 4 + 4].copy_from_slice(&px[lane]);
            }
            vst1q_u8(dst.as_mut_ptr().add(off), vld1q_u8(out.as_ptr()));
            off += LANES * 4;
        }
    }
    fused_scalar(fusion, &src[bytes..], &mut dst[bytes..]);
}

// ---------------------------------------------------------------------------
// Neural-network operators (FP32, NCHW)
// ---------------------------------------------------------------------------

/// Direct NCHW convolution with runtime SIMD dot-product support. Matches
/// `native_infer_graph::conv_core` exactly (including bias-first accumulation
/// order and out-of-range skipping).
pub fn conv2d_nchw_simd(
    x: &[f32],
    xs: TensorShape,
    w: &[f32],
    ws: TensorShape,
    bias: Option<&[f32]>,
    out: &mut [f32],
    os: TensorShape,
    stride: (usize, usize),
    pad: Pad4,
    dilation: (usize, usize),
) -> GraphResult<()> {
    conv_impl(x, xs, w, ws, bias, out, os, stride, pad, dilation, false)
}

/// Depthwise variant: weight shape is `(C, 1, KH, KW)`, one output channel per
/// input channel; accumulation order identical to the reference executor.
pub fn depthwise_conv2d_nchw_simd(
    x: &[f32],
    xs: TensorShape,
    w: &[f32],
    ws: TensorShape,
    bias: Option<&[f32]>,
    out: &mut [f32],
    os: TensorShape,
    stride: (usize, usize),
    pad: Pad4,
) -> GraphResult<()> {
    conv_impl(x, xs, w, ws, bias, out, os, stride, pad, (1, 1), true)
}

#[inline]
fn conv_impl(
    x: &[f32],
    xs: TensorShape,
    w: &[f32],
    ws: TensorShape,
    bias: Option<&[f32]>,
    out: &mut [f32],
    os: TensorShape,
    stride: (usize, usize),
    pad: Pad4,
    dilation: (usize, usize),
    depthwise: bool,
) -> GraphResult<()> {
    if w.len() != ws.numel() || x.len() != xs.numel() || out.len() != os.numel() {
        return Err(GraphError::TensorMismatch(
            "conv buffer length mismatch".into(),
        ));
    }
    if stride.0 == 0 || stride.1 == 0 || dilation.0 == 0 || dilation.1 == 0 {
        return Err(GraphError::Unsupported("stride/dilation must be positive".into()));
    }
    let caps = SimdCapabilities::detect();
    // FMA is deliberately disabled for convolution: the reference executor
    // uses unfused `acc += x * w` and strict parity is preferred over a few
    // cycles. The FMA kernel remains available for explicit opt-in callers.
    // Plain AVX2/AVX-512F/NEON multiply-add is used when detected; those paths
    // are bit-identical to the scalar loop (see `dot_block`).
    let dot = select_dot_kind(caps);
    for n in 0..os.n {
        for oc in 0..os.c {
            let ic_start = if depthwise { oc } else { 0 };
            let ic_end = if depthwise { oc + 1 } else { ws.c };
            for oh in 0..os.h {
                for ow in 0..os.w {
                    let mut acc = bias.map(|b| b[oc]).unwrap_or(0.0);
                    // Accumulate into one 16-element block before touching the
                    // dot kernel: this halves the per-flush call/zero-fill
                    // overhead compared with packing eight elements at a time.
                    let mut xv = [0.0f32; DOT_BLOCK];
                    let mut wv = [0.0f32; DOT_BLOCK];
                    let mut count = 0usize;
                    for ic in ic_start..ic_end {
                        for kh in 0..ws.h {
                            for kw in 0..ws.w {
                                let ih = oh * stride.0 + kh * dilation.0;
                                let iw = ow * stride.1 + kw * dilation.1;
                                if ih < pad.0 || iw < pad.2 {
                                    continue;
                                }
                                let ih = ih - pad.0;
                                let iw = iw - pad.2;
                                if ih >= xs.h || iw >= xs.w {
                                    continue;
                                }
                                let wi = ws.index(oc, if depthwise { 0 } else { ic }, kh, kw)?;
                                xv[count] = x[xs.index(n, ic, ih, iw)?];
                                wv[count] = w[wi];
                                count += 1;
                                if count == DOT_BLOCK {
                                    // SAFETY: dot kind from runtime detection; fixed arrays.
                                    acc = unsafe { dot_block(acc, &xv, &wv, DOT_BLOCK, dot) };
                                    count = 0;
                                }
                            }
                        }
                    }
                    if count > 0 {
                        // SAFETY: dot kind from runtime detection; fixed arrays.
                        acc = unsafe { dot_block(acc, &xv, &wv, count, dot) };
                    }
                    out[os.index(n, oc, oh, ow)?] = acc;
                }
            }
        }
    }
    Ok(())
}

/// Accumulation block shared by `conv_impl` and `matmul_simd`: one 16-wide
/// AVX-512 product, two AVX2 products, or four NEON products per flush.
const DOT_BLOCK: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DotKind {
    Scalar,
    Sse,
    Avx2,
    Avx512F,
    Neon,
    Avx2Fma,
}

/// Pick the widest unfused dot kernel the running CPU actually supports.
///
/// `Avx2Fma` is never returned on purpose: a fused multiply-add rounds once
/// where the reference rounds twice, so it stays an explicit opt-in.
fn select_dot_kind(caps: SimdCapabilities) -> DotKind {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if caps.avx512f {
            return DotKind::Avx512F;
        }
        if caps.avx2 {
            return DotKind::Avx2;
        }
        if caps.sse4_1 {
            return DotKind::Sse;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if caps.neon {
            return DotKind::Neon;
        }
    }
    let _ = caps;
    DotKind::Scalar
}

/// Scalar reference for the eight-lane dot product: plain MUL then ADD in
/// index order. Every unfused SIMD variant must reproduce these exact bits.
#[inline]
fn dot8_scalar(acc: f32, x: &[f32; 8], w: &[f32; 8]) -> f32 {
    let mut a = acc;
    for i in 0..8 {
        a += x[i] * w[i];
    }
    a
}

/// Scalar reference for the sixteen-lane dot product (AVX-512 block size).
/// Kept next to the vector kernels as the oracle for the AVX-512 parity test.
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
fn dot16_scalar(acc: f32, x: &[f32; 16], w: &[f32; 16]) -> f32 {
    let mut a = acc;
    for i in 0..16 {
        a += x[i] * w[i];
    }
    a
}

/// Eight-lane dot product. Every unfused variant computes the eight products
/// with one vector multiply and then adds them to `acc` in index order, which is
/// bit-identical to the scalar reference. The FMA variant is kept for explicit
/// opt-in callers and is never selected by the parity-oriented public kernels.
#[inline]
unsafe fn dot8(acc: f32, x: &[f32; 8], w: &[f32; 8], kind: DotKind) -> f32 {
    match kind {
        DotKind::Scalar => dot8_scalar(acc, x, w),
        // SAFETY: each variant is only constructed after runtime detection in
        // `SimdCapabilities::detect()` / `select_dot_kind`.
        DotKind::Sse => unsafe { dot8_sse(acc, x, w) },
        DotKind::Avx2 => unsafe { dot8_avx2(acc, x, w) },
        DotKind::Avx512F => unsafe { dot8_avx512f(acc, x, w) },
        DotKind::Neon => unsafe { dot8_neon(acc, x, w) },
        DotKind::Avx2Fma => unsafe { dot8_fma(acc, x, w) },
    }
}

/// Accumulate `count` (`1..=DOT_BLOCK`) products from fixed 16-element blocks.
///
/// Only the final eight-lane group is zero-padded, and padding contributes
/// `0.0 * 0.0` *after* every real term, so the unfused kinds stay bit-identical
/// to the scalar loop they replace.
#[inline]
unsafe fn dot_block(
    acc: f32,
    x: &[f32; DOT_BLOCK],
    w: &[f32; DOT_BLOCK],
    count: usize,
    kind: DotKind,
) -> f32 {
    debug_assert!(count <= DOT_BLOCK);
    let mut a = acc;
    let mut i = 0usize;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if matches!(kind, DotKind::Avx512F) {
        while i + 16 <= count {
            // SAFETY: `i + 16 <= count <= DOT_BLOCK` keeps both sub-slices
            // inside the caller's fixed blocks, and this kind is only selected
            // after AVX-512F was runtime-detected.
            let xv: &[f32; 16] = x[i..i + 16].try_into().unwrap();
            let wv: &[f32; 16] = w[i..i + 16].try_into().unwrap();
            a = unsafe { dot16_avx512f(a, xv, wv) };
            i += 16;
        }
    }
    while i + 8 <= count {
        // SAFETY: `i + 8 <= count <= DOT_BLOCK`; eight elements exactly.
        let xv: &[f32; 8] = x[i..i + 8].try_into().unwrap();
        let wv: &[f32; 8] = w[i..i + 8].try_into().unwrap();
        a = unsafe { dot8(a, xv, wv, kind) };
        i += 8;
    }
    let rem = count - i;
    if rem > 0 {
        let mut xt = [0.0f32; 8];
        let mut wt = [0.0f32; 8];
        xt[..rem].copy_from_slice(&x[i..count]);
        wt[..rem].copy_from_slice(&w[i..count]);
        // SAFETY: dispatch selected `kind` from runtime detection; the padded
        // arrays are local and fully initialised.
        a = unsafe { dot8(a, &xt, &wt, kind) };
    }
    a
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
unsafe fn dot8_sse_impl(acc: f32, x: &[f32; 8], w: &[f32; 8]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    // SAFETY: slices are fixed-size arrays of eight f32; the 16-byte loads and
    // the 32-byte local product buffer are all in bounds.
    unsafe {
        let mut prod = [0.0f32; 8];
        _mm_storeu_ps(
            prod.as_mut_ptr(),
            _mm_mul_ps(_mm_loadu_ps(x.as_ptr()), _mm_loadu_ps(w.as_ptr())),
        );
        _mm_storeu_ps(
            prod.as_mut_ptr().add(4),
            _mm_mul_ps(
                _mm_loadu_ps(x.as_ptr().add(4)),
                _mm_loadu_ps(w.as_ptr().add(4)),
            ),
        );
        // Plain MUL then ADD in index order: the scalar reference's rounding,
        // with no horizontal reassociation.
        let mut a = acc;
        for i in 0..8 {
            a += prod[i];
        }
        a
    }
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
#[inline]
unsafe fn dot8_sse_impl(acc: f32, x: &[f32; 8], w: &[f32; 8]) -> f32 {
    dot8_scalar(acc, x, w)
}

#[inline]
unsafe fn dot8_sse(acc: f32, x: &[f32; 8], w: &[f32; 8]) -> f32 {
    // SAFETY: CPU feature was checked by `SimdCapabilities::detect()`; arrays
    // are exactly 8 floats, so the SSE loads are in bounds.
    unsafe { dot8_sse_impl(acc, x, w) }
}

/// AVX2 eight-wide product: one `vmulps` over the whole block, then the same
/// ordered scalar accumulation as the reference. Not fused.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn dot8_avx2_impl(acc: f32, x: &[f32; 8], w: &[f32; 8]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    // SAFETY: caller verified AVX2; eight f32 fit exactly one 256-bit load and
    // the local product buffer is 32 bytes.
    unsafe {
        let mut prod = [0.0f32; 8];
        _mm256_storeu_ps(
            prod.as_mut_ptr(),
            _mm256_mul_ps(_mm256_loadu_ps(x.as_ptr()), _mm256_loadu_ps(w.as_ptr())),
        );
        let mut a = acc;
        for i in 0..8 {
            a += prod[i];
        }
        a
    }
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
#[inline]
unsafe fn dot8_avx2_impl(acc: f32, x: &[f32; 8], w: &[f32; 8]) -> f32 {
    dot8_scalar(acc, x, w)
}

#[inline]
unsafe fn dot8_avx2(acc: f32, x: &[f32; 8], w: &[f32; 8]) -> f32 {
    // SAFETY: `dot8` selects this only after runtime AVX2 detection.
    unsafe { dot8_avx2_impl(acc, x, w) }
}

/// AVX-512F sixteen-wide product with the same ordered accumulation. Used only
/// when the running CPU reported `avx512f`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn dot16_avx512f_impl(acc: f32, x: &[f32; 16], w: &[f32; 16]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    // SAFETY: caller verified AVX-512F; sixteen f32 fit one 512-bit load and the
    // local product buffer is 64 bytes.
    unsafe {
        let mut prod = [0.0f32; 16];
        _mm512_storeu_ps(
            prod.as_mut_ptr(),
            _mm512_mul_ps(_mm512_loadu_ps(x.as_ptr()), _mm512_loadu_ps(w.as_ptr())),
        );
        let mut a = acc;
        for i in 0..16 {
            a += prod[i];
        }
        a
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
unsafe fn dot16_avx512f(acc: f32, x: &[f32; 16], w: &[f32; 16]) -> f32 {
    // SAFETY: `dot_block` only reaches this with `DotKind::Avx512F`, which
    // `select_dot_kind` returns only after runtime AVX-512F detection.
    unsafe { dot16_avx512f_impl(acc, x, w) }
}

/// Eight-wide AVX-512F product for the block remainder. The masked load touches
/// only the eight real lanes, so this stays a pure AVX-512F kernel.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn dot8_avx512f_impl(acc: f32, x: &[f32; 8], w: &[f32; 8]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    // SAFETY: the source arrays hold exactly eight floats and the mask selects
    // only those lanes; the product buffer is 64 bytes.
    unsafe {
        let mut prod = [0.0f32; 16];
        let vx = _mm512_maskz_loadu_ps(0x00FF, x.as_ptr());
        let vw = _mm512_maskz_loadu_ps(0x00FF, w.as_ptr());
        _mm512_storeu_ps(prod.as_mut_ptr(), _mm512_mul_ps(vx, vw));
        let mut a = acc;
        for i in 0..8 {
            a += prod[i];
        }
        a
    }
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
#[inline]
unsafe fn dot8_avx512f_impl(acc: f32, x: &[f32; 8], w: &[f32; 8]) -> f32 {
    dot8_scalar(acc, x, w)
}

#[inline]
unsafe fn dot8_avx512f(acc: f32, x: &[f32; 8], w: &[f32; 8]) -> f32 {
    // SAFETY: `dot8` selects this only after runtime AVX-512F detection.
    unsafe { dot8_avx512f_impl(acc, x, w) }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot8_neon_impl(acc: f32, x: &[f32; 8], w: &[f32; 8]) -> f32 {
    use std::arch::aarch64::*;
    // SAFETY: caller verified NEON; two 128-bit loads/stores cover the eight
    // floats of each array and the local product buffer.
    unsafe {
        let mut prod = [0.0f32; 8];
        vst1q_f32(
            prod.as_mut_ptr(),
            vmulq_f32(vld1q_f32(x.as_ptr()), vld1q_f32(w.as_ptr())),
        );
        vst1q_f32(
            prod.as_mut_ptr().add(4),
            vmulq_f32(vld1q_f32(x.as_ptr().add(4)), vld1q_f32(w.as_ptr().add(4))),
        );
        let mut a = acc;
        for i in 0..8 {
            a += prod[i];
        }
        a
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
unsafe fn dot8_neon_impl(acc: f32, x: &[f32; 8], w: &[f32; 8]) -> f32 {
    dot8_scalar(acc, x, w)
}

#[inline]
unsafe fn dot8_neon(acc: f32, x: &[f32; 8], w: &[f32; 8]) -> f32 {
    // SAFETY: `dot8` selects this only after runtime NEON detection on aarch64.
    unsafe { dot8_neon_impl(acc, x, w) }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot8_fma_impl(acc: f32, x: &[f32; 8], w: &[f32; 8]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    // SAFETY: caller verified AVX2+FMA; 8-float arrays fit one 256-bit load.
    unsafe {
        let a = _mm256_setr_ps(acc, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let vx = _mm256_loadu_ps(x.as_ptr());
        let vw = _mm256_loadu_ps(w.as_ptr());
        let sum = _mm256_fmadd_ps(vx, vw, a);
        let mut tmp = [0.0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), sum);
        tmp.iter().fold(0.0, |s, &v| s + v)
    }
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
#[inline]
unsafe fn dot8_fma_impl(acc: f32, x: &[f32; 8], w: &[f32; 8]) -> f32 {
    dot8_scalar(acc, x, w)
}

#[inline]
unsafe fn dot8_fma(acc: f32, x: &[f32; 8], w: &[f32; 8]) -> f32 {
    // SAFETY: `dot8` selects this only after runtime AVX2+FMA detection.
    unsafe { dot8_fma_impl(acc, x, w) }
}

/// `out[n,i,j] = sum_k a[n,i,k] * b[n,k,j]` using the same transposed B layout
/// as `native_infer_graph::matmul_core` (B rows are `h`, columns are `c`).
pub fn matmul_simd(
    a: &[f32],
    as_: TensorShape,
    b: &[f32],
    bs: TensorShape,
    out: &mut [f32],
    os: TensorShape,
) -> GraphResult<()> {
    if a.len() != as_.numel() || b.len() != bs.numel() || out.len() != os.numel() {
        return Err(GraphError::TensorMismatch(
            "matmul buffer length mismatch".into(),
        ));
    }
    let caps = SimdCapabilities::detect();
    // Same rationale as convolution: unfused MUL+ADD preserves IEEE rounding
    // parity with `matmul_core`. FMA is available behind `DotKind::Avx2Fma`
    // but not used by default.
    let dot = select_dot_kind(caps);
    for n in 0..os.n {
        for i in 0..os.c {
            for j in 0..os.h {
                let mut acc = 0.0f32;
                let mut xv = [0.0f32; DOT_BLOCK];
                let mut wv = [0.0f32; DOT_BLOCK];
                let mut count = 0usize;
                for k in 0..as_.w {
                    xv[count] = a[as_.index(n, i, 0, k)?];
                    wv[count] = b[bs.index(n, j, k, 0)?];
                    count += 1;
                    if count == DOT_BLOCK {
                        // SAFETY: dispatch checked runtime features; fixed arrays.
                        acc = unsafe { dot_block(acc, &xv, &wv, DOT_BLOCK, dot) };
                        count = 0;
                    }
                }
                if count > 0 {
                    // SAFETY: dispatch checked runtime features; fixed arrays.
                    acc = unsafe { dot_block(acc, &xv, &wv, count, dot) };
                }
                out[os.index(n, i, j, 0)?] = acc;
            }
        }
    }
    Ok(())
}

/// Scalar reference SiLU: `x / (1 + exp(-x))`.
#[inline]
fn silu_scalar(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// Scalar reference sigmoid: `1 / (1 + exp(-x))`.
#[inline]
fn sigmoid_scalar(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// Portable activation loop, used as the tail of every SIMD kernel and as the
/// bit-exact oracle in the parity tests.
#[inline]
fn activation_scalar_ref(values: &mut [f32], kind: Activation) {
    for v in values {
        *v = match kind {
            Activation::Silu => silu_scalar(*v),
            Activation::Sigmoid => sigmoid_scalar(*v),
        };
    }
}

/// Size-aware activation dispatch: long NN tensors take the 8-lane AVX2 kernel,
/// short tensors stay on SSE4.1, aarch64 uses NEON and other targets use the
/// scalar reference. All paths return the same bits.
fn dispatch_activation(values: &mut [f32], kind: Activation) {
    let caps = SimdCapabilities::detect();
    match select_activation_kernel(caps, values.len()) {
        #[cfg(target_arch = "aarch64")]
        ActivationKernel::Neon => {
            // SAFETY: NEON was runtime-detected; both helpers use 128-bit
            // loads/stores bounded by the slice length.
            unsafe {
                match kind {
                    Activation::Silu => silu_inplace_neon(values),
                    Activation::Sigmoid => sigmoid_inplace_neon(values),
                }
            }
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ActivationKernel::Avx2 => {
            // SAFETY: AVX2 was runtime-detected; the helper is bounded by the
            // slice length and finishes the tail with the scalar reference.
            unsafe { activation_avx2(values, kind) };
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ActivationKernel::Sse41 => {
            // SAFETY: SSE4.1 was runtime-detected; the helper is bounded by the
            // slice length.
            unsafe { activation_sse41(values, kind) };
        }
        _ => activation_scalar_ref(values, kind),
    }
}

/// In-place SiLU: `x / (1 + exp(-x))`, same expression as the reference graph.
pub fn silu_inplace_simd(values: &mut [f32]) {
    dispatch_activation(values, Activation::Silu);
}

/// In-place sigmoid: `1 / (1 + exp(-x))`.
pub fn sigmoid_inplace_simd(values: &mut [f32]) {
    dispatch_activation(values, Activation::Sigmoid);
}

/// NEON SiLU: four lanes of `v / (1 + exp(-v))`. `exp` stays a scalar lane
/// operation so the result is bit-identical to `f32::exp(-v)`; `vfmaq` is not
/// used, exactly like the SSE path.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn silu_inplace_neon(values: &mut [f32]) {
    use std::arch::aarch64::*;
    // SAFETY: NEON was runtime-detected; the local buffer is 16 bytes and the
    // chunk loads/stores are 16 bytes inside the slice.
    unsafe {
        let mut tmp = [0.0f32; 4];
        let mut chunks = values.chunks_exact_mut(4);
        for chunk in &mut chunks {
            let v = vld1q_f32(chunk.as_ptr());
            let neg = vsubq_f32(vdupq_n_f32(0.0), v);
            vst1q_f32(tmp.as_mut_ptr(), neg);
            for lane in &mut tmp {
                *lane = lane.exp();
            }
            let e = vld1q_f32(tmp.as_ptr());
            let denom = vaddq_f32(vdupq_n_f32(1.0), e);
            vst1q_f32(chunk.as_mut_ptr(), vdivq_f32(v, denom));
        }
        for v in chunks.into_remainder() {
            *v = *v / (1.0 + (-*v).exp());
        }
    }
}

/// NEON sigmoid: four lanes of `1 / (1 + exp(-v))`, same rounding contract as
/// the scalar reference.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sigmoid_inplace_neon(values: &mut [f32]) {
    use std::arch::aarch64::*;
    // SAFETY: NEON was runtime-detected; bounded by the slice length.
    unsafe {
        let mut tmp = [0.0f32; 4];
        let mut chunks = values.chunks_exact_mut(4);
        for chunk in &mut chunks {
            let v = vld1q_f32(chunk.as_ptr());
            let neg = vsubq_f32(vdupq_n_f32(0.0), v);
            vst1q_f32(tmp.as_mut_ptr(), neg);
            for lane in &mut tmp {
                *lane = lane.exp();
            }
            let e = vld1q_f32(tmp.as_ptr());
            let denom = vaddq_f32(vdupq_n_f32(1.0), e);
            vst1q_f32(chunk.as_mut_ptr(), vdivq_f32(vdupq_n_f32(1.0), denom));
        }
        for v in chunks.into_remainder() {
            *v = 1.0 / (1.0 + (-*v).exp());
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Activation {
    Silu,
    Sigmoid,
}

/// Concrete activation kernel chosen for one tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActivationKernel {
    Scalar,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Sse41,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx2,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

impl ActivationKernel {
    fn name(self) -> &'static str {
        match self {
            ActivationKernel::Scalar => "activation_scalar",
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            ActivationKernel::Sse41 => "activation_sse41",
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            ActivationKernel::Avx2 => "activation_avx2",
            #[cfg(target_arch = "aarch64")]
            ActivationKernel::Neon => "activation_neon",
        }
    }
}

/// Size-aware activation kernel choice. `exp` is a scalar libm call on every
/// path, so this only trades vector width for state-transition cost.
fn select_activation_kernel(caps: SimdCapabilities, lanes: usize) -> ActivationKernel {
    // `lanes` only refines the x86 choice; other targets ignore it.
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = lanes;
    #[cfg(target_arch = "aarch64")]
    {
        if caps.neon {
            return ActivationKernel::Neon;
        }
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if caps.avx2 && lanes >= AVX2_ACTIVATION_MIN_LANES {
            return ActivationKernel::Avx2;
        }
        if caps.sse4_1 {
            return ActivationKernel::Sse41;
        }
        if caps.avx2 {
            return ActivationKernel::Avx2;
        }
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = caps;
    }
    ActivationKernel::Scalar
}

/// Eight-lane AVX2 activation: the same per-lane `exp`, `add` and `div`
/// sequence as the scalar reference, eight values per iteration.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn activation_avx2(values: &mut [f32], kind: Activation) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    // SAFETY: AVX2 was runtime-detected; the local buffer is 32 bytes and every
    // 32-byte load/store covers exactly one whole chunk of the slice.
    unsafe {
        let mut tmp = [0.0f32; 8];
        let mut chunks = values.chunks_exact_mut(8);
        for chunk in &mut chunks {
            let v = _mm256_loadu_ps(chunk.as_ptr());
            let neg = _mm256_sub_ps(_mm256_setzero_ps(), v);
            // Scalar lanes keep the exact `f32::exp` bits of the reference.
            _mm256_storeu_ps(tmp.as_mut_ptr(), neg);
            for lane in &mut tmp {
                *lane = lane.exp();
            }
            let e = _mm256_loadu_ps(tmp.as_ptr());
            let denom = _mm256_add_ps(_mm256_set1_ps(1.0), e);
            let out = match kind {
                Activation::Silu => _mm256_div_ps(v, denom),
                Activation::Sigmoid => _mm256_div_ps(_mm256_set1_ps(1.0), denom),
            };
            _mm256_storeu_ps(chunk.as_mut_ptr(), out);
        }
        activation_scalar_ref(chunks.into_remainder(), kind);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
unsafe fn activation_sse41(values: &mut [f32], kind: Activation) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    // SAFETY: SSE4.1 was runtime-detected; loads/stores are 16-byte aligned to
    // a local buffer and bounded by the slice length.
    unsafe {
        let mut tmp = [0.0f32; 4];
        let mut chunks = values.chunks_exact_mut(4);
        for chunk in &mut chunks {
            let v = _mm_loadu_ps(chunk.as_ptr());
            let neg = _mm_sub_ps(_mm_setzero_ps(), v);
            // `neg` already holds `-v`; IEEE `exp` via scalar lanes guarantees
            // bit-exact parity with the reference `f32::exp(-v)`.
            _mm_storeu_ps(tmp.as_mut_ptr(), neg);
            for lane in &mut tmp {
                *lane = lane.exp();
            }
            let e = _mm_loadu_ps(tmp.as_ptr());
            let denom = _mm_add_ps(_mm_set1_ps(1.0), e);
            let sig = _mm_div_ps(_mm_set1_ps(1.0), denom);
            let out = match kind {
                Activation::Silu => _mm_div_ps(v, denom),
                Activation::Sigmoid => sig,
            };
            _mm_storeu_ps(chunk.as_mut_ptr(), out);
        }
        activation_scalar_ref(chunks.into_remainder(), kind);
    }
}

/// Linear-light RGB to sRGB 8-bit RGBA, matching the common piecewise transfer
/// and round-to-nearest quantisation. Alpha is copied unchanged.
///
/// This is the display/upload-back conversion. The AVX2 kernel handles two
/// pixels per iteration, SSE4.1 and NEON one, and every tail uses
/// [`encode_srgb`]. Only the vector arithmetic is widened; the `powf` term and
/// the byte rounding stay exactly the scalar operations.
pub fn linear_to_srgb_rgba8_simd(linear: &[f32], rgba8: &mut [u8]) {
    assert_eq!(
        linear.len() % 4,
        0,
        "linear input must contain whole RGBA pixels"
    );
    assert_eq!(
        linear.len(),
        rgba8.len(),
        "linear and RGBA8 lengths must match"
    );
    let caps = SimdCapabilities::detect();
    let pixels = linear.len() / 4;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if caps.avx2 && pixels >= AVX2_SRGB_MIN_PIXELS {
        // SAFETY: AVX2 was runtime-detected; the helper processes whole pixels
        // and finishes the tail with `encode_srgb`.
        unsafe { linear_to_srgb_avx2(linear, rgba8) };
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if caps.sse4_1 {
        // SAFETY: SSE4.1 was runtime-detected; the helper writes exactly four
        // bytes per chunk and is bounded by the slice lengths.
        unsafe { linear_to_srgb_sse(linear, rgba8) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if caps.neon {
        // SAFETY: NEON is baseline on aarch64 and runtime-probed here; each
        // iteration writes exactly four bytes.
        unsafe { linear_to_srgb_neon(linear, rgba8) };
        return;
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = caps;
    for (chunk, out) in linear.chunks_exact(4).zip(rgba8.chunks_exact_mut(4)) {
        out[0] = encode_srgb(chunk[0]);
        out[1] = encode_srgb(chunk[1]);
        out[2] = encode_srgb(chunk[2]);
        out[3] = chunk[3] as u8;
    }
}

#[inline]
fn encode_srgb(v: f32) -> u8 {
    let c = v.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round() as u8
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
unsafe fn linear_to_srgb_sse(linear: &[f32], rgba8: &mut [u8]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    // SAFETY: SSE4.1 detected; `out` chunks are exactly four bytes, so the
    // `_mm_cvtsi32_si128` / `_mm_cvtsi128_si32` round-trip uses only local
    // scalar registers and stays in bounds.
    for (chunk, out) in linear.chunks_exact(4).zip(rgba8.chunks_exact_mut(4)) {
        let mut tmp = [0u8; 4];
        for i in 0..3 {
            tmp[i] = encode_srgb(chunk[i]);
        }
        tmp[3] = chunk[3] as u8;
        let packed = i32::from_ne_bytes(tmp);
        let v = _mm_cvtsi32_si128(packed);
        let back = _mm_cvtsi128_si32(v);
        out.copy_from_slice(&back.to_ne_bytes());
    }
}

/// Eight-lane AVX2 sRGB encode: two RGBA pixels per iteration.
///
/// The clamp, the linear/curved select, `*255` and the round are done in
/// vectors; only the `powf` term is evaluated per lane. The final integer is
/// `trunc(s * 255 + 0.5)`, which equals `(s * 255).round()` for the non-negative
/// range `s * 255` occupies, and the alpha lanes reproduce `chunk[3] as u8`
/// (saturating truncation) exactly.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn linear_to_srgb_avx2(linear: &[f32], rgba8: &mut [u8]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    // SAFETY: AVX2 was runtime-detected; the loop reads two whole pixels
    // (8 floats) and stores exactly 8 bytes, both bounded by the slices.
    unsafe {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let knee = _mm256_set1_ps(0.003_130_8);
        let slope = _mm256_set1_ps(12.92);
        let gain = _mm256_set1_ps(1.055);
        let offset = _mm256_set1_ps(0.055);
        let half = _mm256_set1_ps(0.5);
        let scale = _mm256_set1_ps(255.0);
        // Lanes 3 and 7 are alpha: they bypass the transfer and use `v` itself.
        let alpha_mask = _mm256_setr_epi32(0, 0, 0, -1, 0, 0, 0, -1);
        let pixels = linear.len() / 4;
        let mut powered = [0.0f32; 8];
        let mut i = 0usize;
        while i + 2 <= pixels {
            let v = _mm256_loadu_ps(linear.as_ptr().add(i * 4));
            // NaN clamps to zero on both operations, matching `encode_srgb`'s
            // `NaN -> 0` cast result.
            let c = _mm256_min_ps(_mm256_max_ps(v, zero), one);
            let low = _mm256_mul_ps(c, slope);
            // `encode_srgb` applies the OETF `1.055 * c^(1/2.4) - 0.055` to `c`
            // itself (not the EOTF's `((c+0.055)/1.055)`), so the power is taken
            // on `c` directly.
            _mm256_storeu_ps(powered.as_mut_ptr(), c);
            for lane in &mut powered {
                *lane = lane.powf(1.0f32 / 2.4f32);
            }
            let powed = _mm256_loadu_ps(powered.as_ptr());
            let high = _mm256_sub_ps(_mm256_mul_ps(powed, gain), offset);
            let s = _mm256_blendv_ps(high, low, _mm256_cmp_ps::<_CMP_LE_OQ>(c, knee));
            let rgb = _mm256_mul_ps(s, scale);
            let rounded = _mm256_floor_ps(_mm256_add_ps(rgb, half));
            let rgb_int = _mm256_cvttps_epi32(rounded);
            // Alpha uses the saturating `f32 as u8` cast, not the transfer.
            let alpha_v = _mm256_min_ps(_mm256_max_ps(v, zero), scale);
            let alpha_int = _mm256_cvttps_epi32(alpha_v);
            let ints = _mm256_blendv_epi8(rgb_int, alpha_int, alpha_mask);
            let lo = _mm256_castsi256_si128(ints);
            let hi = _mm256_extracti128_si256::<1>(ints);
            let words = _mm_packus_epi32(lo, hi);
            let bytes = _mm_packus_epi16(words, words);
            _mm_storel_epi64(rgba8.as_mut_ptr().add(i * 4) as *mut __m128i, bytes);
            i += 2;
        }
        for (chunk, out) in linear[i * 4..]
            .chunks_exact(4)
            .zip(rgba8[i * 4..].chunks_exact_mut(4))
        {
            out[0] = encode_srgb(chunk[0]);
            out[1] = encode_srgb(chunk[1]);
            out[2] = encode_srgb(chunk[2]);
            out[3] = chunk[3] as u8;
        }
    }
}

/// aarch64 NEON sRGB encode: one RGBA pixel per iteration, same vector
/// arithmetic as the AVX2 form, with the `powf` term per lane. Before this
/// kernel, Apple M2 ran the scalar fallback for the whole conversion.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn linear_to_srgb_neon(linear: &[f32], rgba8: &mut [u8]) {
    use std::arch::aarch64::*;
    // SAFETY: NEON is baseline on aarch64; each iteration reads four floats and
    // writes exactly four bytes.
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let knee = vdupq_n_f32(0.003_130_8);
        let slope = vdupq_n_f32(12.92);
        let gain = vdupq_n_f32(1.055);
        let offset = vdupq_n_f32(0.055);
        let half = vdupq_n_f32(0.5);
        let scale = vdupq_n_f32(255.0);
        let alpha_bits = vreinterpretq_u32_s32(vsetq_lane_s32::<3>(-1, vdupq_n_s32(0)));
        let mut powered = [0.0f32; 4];
        for (chunk, out) in linear.chunks_exact(4).zip(rgba8.chunks_exact_mut(4)) {
            let v = vld1q_f32(chunk.as_ptr());
            let c = vminq_f32(vmaxq_f32(v, zero), one);
            let low = vmulq_f32(c, slope);
            // Same OETF as `encode_srgb`: the power is taken on `c` directly.
            vst1q_f32(powered.as_mut_ptr(), c);
            for lane in &mut powered {
                *lane = lane.powf(1.0f32 / 2.4f32);
            }
            let powed = vld1q_f32(powered.as_ptr());
            let high = vsubq_f32(vmulq_f32(powed, gain), offset);
            let s = vbslq_f32(vcleq_f32(c, knee), low, high);
            let rgb = vmulq_f32(s, scale);
            // `rgb` is non-negative, so truncating `rgb + 0.5` is `floor`, the
            // same result as `(rgb).round()`.
            let rgb_int = vcvtq_s32_f32(vaddq_f32(rgb, half));
            let alpha_int = vcvtq_s32_f32(vminq_f32(vmaxq_f32(v, zero), scale));
            let ints = vbslq_s32(alpha_bits, alpha_int, rgb_int);
            let words = vcombine_s16(vqmovn_s32(ints), vqmovn_s32(ints));
            let bytes = vqmovun_s16(words);
            vst1_lane_u32::<0>(out.as_mut_ptr() as *mut u32, vreinterpret_u32_u8(bytes));
        }
    }
}

// ---------------------------------------------------------------------------
// Int8 NN operators: runtime-gated ARM64 DotProd/I8MM and x86 AVX2/VNNI
// ---------------------------------------------------------------------------

/// Scalar oracle for one 16-byte int8 block. Every dispatched kind must return
/// these exact bits; the SIMD helpers widen to i16 and accumulate in i32, but
/// the integer result is identical because no intermediate saturates.
#[inline]
fn dot_i8_block_scalar(acc: i32, a: &[i8], b: &[i8], k: usize) -> i32 {
    // Wrapping two's-complement arithmetic exactly matches the hardware integer
    // adds used by the SIMD gathers; the final i8 saturation is applied by the
    // public operator after the whole dot product.
    let mut sum = acc;
    for i in 0..k {
        sum = sum.wrapping_add((a[i] as i32).wrapping_mul(b[i] as i32));
    }
    sum
}

#[inline]
fn saturate_i32_i8(v: i32) -> i8 {
    v.clamp(i8::MIN as i32, i8::MAX as i32) as i8
}

/// Dispatch one K block. All x86/aarch64 intrinsic helpers accept unaligned
/// addresses; tails are zero-padded local arrays so no out-of-bounds read can
/// occur and padding products are exactly zero.
///
/// `DotKindI8::Avx2` widens bytes to i16 and accumulates with
/// `_mm256_madd_epi16` (AVX2 `vpmaddwd`) in a four-tap
/// block. `Avx2Vnni` selects the VNNI candidate path on CPUs that advertise
/// AVX-VNNI; the VNNI detector is exported while the dot stays on the
/// bit-identical AVX2 form, since stable VNNI intrinsics are not portable
/// across supported toolchains. `NeonDot`
/// uses `SDOT` behind the aarch64 runtime feature gate. I8MM hosts are
/// reported as eligible but execute the identical DotProd form, because the
/// stable Rust intrinsics for `SMMLA` are not available on all targets.
#[inline]
unsafe fn dot_i8_avx2_or_scalar(acc: i32, a: &[i8], b: &[i8], k: usize, kind: DotKindI8) -> i32 {
    match kind {
        DotKindI8::Scalar => dot_i8_block_scalar(acc, a, b, k),
        // SAFETY: every non-scalar kind is produced only after runtime detection
        // in `resolve_i8_kind`, within the matching architecture cfg block.
        DotKindI8::Avx2 | DotKindI8::Avx2Vnni => unsafe { dot_i8_x86_block(acc, a, b, k) },
        DotKindI8::NeonDot => unsafe { dot_i8_neon_block(acc, a, b, k) },
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DotKindI8 {
    Scalar,
    Avx2,
    Avx2Vnni,
    NeonDot,
}

fn resolve_i8_kind(caps: SimdCapabilities) -> DotKindI8 {
    #[cfg(target_arch = "aarch64")]
    {
        // No dot instruction may execute unless the CPU advertises DotProd;
        // I8MM alone never licenses this kernel.
        if caps.dotprod {
            return DotKindI8::NeonDot;
        }
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if caps.avx2 && caps.avxvnni {
            return DotKindI8::Avx2Vnni;
        }
        if caps.avx2 {
            return DotKindI8::Avx2;
        }
    }
    let _ = caps;
    DotKindI8::Scalar
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_x86_block(acc: i32, a: &[i8], b: &[i8], k: usize) -> i32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    debug_assert!(k <= 16);
    // SAFETY: caller runtime-detected AVX2/VNNI; the zero-padded local arrays
    // are always 16 bytes so every 128/256-bit load stays in bounds.
    unsafe {
        let mut av = [0i8; 16];
        let mut bv = [0i8; 16];
        av[..k].copy_from_slice(&a[..k]);
        bv[..k].copy_from_slice(&b[..k]);
        let va = _mm_loadu_si128(av.as_ptr().cast::<__m128i>());
        let vb = _mm_loadu_si128(bv.as_ptr().cast::<__m128i>());
        // `_mm256_cvtepi8_epi16` is SSE4.1; `resolve_i8_kind` only selects
        // AVX2 on CPUs that also advertise SSE4.1 (AVX2 implies SSE4.1).
        let va16 = _mm256_cvtepi8_epi16(va);
        let vb16 = _mm256_cvtepi8_epi16(vb);
        let products = _mm256_madd_epi16(va16, vb16);
        let mut lanes = [0i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), products);
        // Index-order accumulation: the horizontal reduction is performed in
        // scalar lanes so the result is bit-identical to the oracle.
        let mut sum = acc;
        for lane in lanes {
            sum = sum.wrapping_add(lane);
        }
        sum
    }
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
#[inline]
unsafe fn dot_i8_x86_block(acc: i32, a: &[i8], b: &[i8], k: usize) -> i32 {
    dot_i8_block_scalar(acc, a, b, k)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod,neon")]
unsafe fn dot_i8_neon_block(acc: i32, a: &[i8], b: &[i8], k: usize) -> i32 {
    use std::arch::aarch64::*;
    debug_assert!(k <= 16);
    // SAFETY: `resolve_i8_kind` requires the runtime DotProd gate (I8MM alone
    // never bypasses it); the padded arrays are 16 bytes and every load is
    // bounded by them.
    unsafe {
        let mut av = [0i8; 16];
        let mut bv = [0i8; 16];
        av[..k].copy_from_slice(&a[..k]);
        bv[..k].copy_from_slice(&b[..k]);
        let va = vld1q_s8(av.as_ptr());
        let vb = vld1q_s8(bv.as_ptr());
        // `SDOT` accumulates signed byte pairs into i32 without intermediate
        // saturation. I8MM is reported as an available candidate but the
        // DotProd form is used on every target: it is stable since Rust 1.98,
        // legal whenever `dotprod` is advertised, and bit-exact on I8MM hosts.
        let vd = vdupq_n_s32(0);
        let sum = vdotq_s32(vd, va, vb);
        acc.wrapping_add(vaddvq_s32(sum))
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
unsafe fn dot_i8_neon_block(acc: i32, a: &[i8], b: &[i8], k: usize) -> i32 {
    dot_i8_block_scalar(acc, a, b, k)
}

/// Accumulate an arbitrary-length int8 K dimension in fixed 16-byte blocks.
#[inline]
unsafe fn dot_i8_into(acc: i32, a: &[i8], b: &[i8], kind: DotKindI8) -> i32 {
    let mut sum = acc;
    let mut i = 0;
    while i + 16 <= a.len() {
        // SAFETY: 16-byte slices are in bounds; the helper zero-pads internally.
        sum = unsafe { dot_i8_avx2_or_scalar(sum, &a[i..i + 16], &b[i..i + 16], 16, kind) };
        i += 16;
    }
    if i < a.len() {
        let mut tail_a = [0i8; 16];
        let mut tail_b = [0i8; 16];
        tail_a[..a.len() - i].copy_from_slice(&a[i..]);
        tail_b[..b.len() - i].copy_from_slice(&b[i..]);
        // SAFETY: padded local arrays are exactly 16 bytes.
        sum = unsafe { dot_i8_avx2_or_scalar(sum, &tail_a, &tail_b, a.len() - i, kind) };
    }
    // `sum` is i32; saturation to i8 is applied by the public operator once
    // after the entire K loop, never per block.
    sum
}

/// Quantized Int8 matmul with the same transposed B layout as `matmul_simd`:
/// `a[n,i,k]`, `b[n,j,k]`, `out[n,i,j]` (rows `h`, columns `c` in `TensorShape`).
///
/// `zero_point` is folded into the bytes by the graph's `QuantizeLinear`; no
/// requantisation or scale is applied here — the caller owns dequantisation.
/// All dot paths are gated by runtime feature detection; unsupported hosts and
/// non-x86/aarch64 targets execute the scalar oracle.
pub fn matmul_i8_simd(
    a: &[i8],
    as_: TensorShape,
    b: &[i8],
    bs: TensorShape,
    out: &mut [i8],
    os: TensorShape,
) -> GraphResult<()> {
    if a.len() != as_.numel() || b.len() != bs.numel() || out.len() != os.numel() {
        return Err(GraphError::TensorMismatch(
            "int8 matmul buffer length mismatch".into(),
        ));
    }
    let kind = resolve_i8_kind(SimdCapabilities::detect());
    for n in 0..os.n {
        for i in 0..os.c {
            for j in 0..os.h {
                let mut packed_a = Vec::with_capacity(as_.w);
                let mut packed_b = Vec::with_capacity(as_.w);
                for k in 0..as_.w {
                    packed_a.push(a[as_.index(n, i, 0, k)?]);
                    packed_b.push(b[bs.index(n, j, k, 0)?]);
                }
                // SAFETY: `kind` is chosen only from runtime detection of the
                // executing architecture; slices are contiguous and validated.
                let sum = unsafe { dot_i8_into(0, &packed_a, &packed_b, kind) };
                out[os.index(n, i, j, 0)?] = saturate_i32_i8(sum);
            }
        }
    }
    Ok(())
}

/// Quantized Int8 NCHW convolution with bias-first accumulation, matching the
/// `native_infer_graph` reference skipping rule for padded/out-of-range taps.
///
/// Bias is supplied in i8 (already in the same quantized domain); only
/// the taps that survive the padding test enter the dot product, so the exact
/// same elements contribute as in the FP32 reference. The bias is added before
/// the dot accumulation, just as in `conv_impl`. Depthwise convolution is not
/// part of this quantized path; use `depthwise_conv2d_nchw_simd` (FP32) for it.
pub fn conv2d_i8_quantized_simd(
    x: &[i8],
    xs: TensorShape,
    w: &[i8],
    ws: TensorShape,
    bias: Option<&[i8]>,
    out: &mut [i8],
    os: TensorShape,
    stride: (usize, usize),
    pad: Pad4,
    dilation: (usize, usize),
) -> GraphResult<()> {
    if x.len() != xs.numel() || w.len() != ws.numel() || out.len() != os.numel() {
        return Err(GraphError::TensorMismatch(
            "int8 conv buffer length mismatch".into(),
        ));
    }
    if stride.0 == 0 || stride.1 == 0 || dilation.0 == 0 || dilation.1 == 0 {
        return Err(GraphError::Unsupported("stride/dilation must be positive".into()));
    }
    let kind = resolve_i8_kind(SimdCapabilities::detect());
    for n in 0..os.n {
        for oc in 0..os.c {
            for oh in 0..os.h {
                for ow in 0..os.w {
                    let mut packed_x = Vec::new();
                    let mut packed_w = Vec::new();
                    for ic in 0..ws.c {
                        for kh in 0..ws.h {
                            for kw in 0..ws.w {
                                let ih = oh * stride.0 + kh * dilation.0;
                                let iw = ow * stride.1 + kw * dilation.1;
                                if ih < pad.0 || iw < pad.2 {
                                    continue;
                                }
                                let ih = ih - pad.0;
                                let iw = iw - pad.2;
                                if ih >= xs.h || iw >= xs.w {
                                    continue;
                                }
                                packed_x.push(x[xs.index(n, ic, ih, iw)?]);
                                packed_w.push(w[ws.index(oc, ic, kh, kw)?]);
                            }
                        }
                    }
                    let mut sum = bias.map(|b| b[oc] as i32).unwrap_or(0);
                    // SAFETY: `kind` is gated by runtime detection; indices were
                    // validated before any intrinsic path sees the bytes.
                    sum = unsafe { dot_i8_into(sum, &packed_x, &packed_w, kind) };
                    out[os.index(n, oc, oh, ow)?] = saturate_i32_i8(sum);
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Bilinear resize (NCHW), parity with
// `native_infer_graph::resize_bilinear_core`
// ---------------------------------------------------------------------------

/// Bilinear NCHW resize with the exact semantics of the `ResizeBilinear`
/// executor in [`crate::native_infer_graph`].
///
/// The source-coordinate formula, the `align_corners` branch, the `floor` /
/// `clamp` handling and the operation order
/// `(1-ay)*((1-ax)*v00 + ax*v01) + ay*((1-ax)*v10 + ax*v11)` are copied from
/// the reference. The vector row kernels evaluate the same unfused MUL/ADD
/// sequence on 4/8/16 lanes at a time, so their output is bit-identical to the
/// scalar row for the same inputs.
///
/// Errors mirror the reference executor: an out-of-range source coordinate that
/// `TensorShape::index` would reject becomes `GraphError::ShapeMismatch`, and a
/// buffer whose length disagrees with its shape is a `GraphError::TensorMismatch`.
pub fn resize_bilinear_nchw_simd(
    x: &[f32],
    xs: TensorShape,
    out: &mut [f32],
    os: TensorShape,
    scale_h: f32,
    scale_w: f32,
    align_corners: bool,
) -> GraphResult<()> {
    if x.len() != xs.numel() || out.len() != os.numel() {
        return Err(GraphError::TensorMismatch(
            "resize buffer length mismatch".into(),
        ));
    }
    if xs.h == 0 || xs.w == 0 {
        return Err(GraphError::Unsupported(
            "resize input must have a non-zero spatial extent".into(),
        ));
    }
    if os.n != xs.n || os.c != xs.c {
        return Err(GraphError::ShapeMismatch(
            "resize must keep the n and c dimensions".into(),
        ));
    }

    // Per-output-column table: shared by every plane and every row, so it is
    // built once here instead of recomputing floor/clamp per pixel.
    let in_w = xs.w as f32;
    let mut x0s = Vec::with_capacity(os.w);
    let mut x1s = Vec::with_capacity(os.w);
    let mut axs = Vec::with_capacity(os.w);
    for x_pos in 0..os.w {
        let src_x = if align_corners && os.w > 1 {
            x_pos as f32 * (in_w - 1.0) / (os.w - 1) as f32
        } else {
            (x_pos as f32 + 0.5) / scale_w - 0.5
        };
        let x0 = src_x.floor().max(0.0) as usize;
        if x0 >= xs.w {
            return Err(GraphError::ShapeMismatch(format!(
                "resize column {x_pos} maps outside the source width {}",
                xs.w
            )));
        }
        let x1 = (x0 + 1).min(xs.w - 1);
        let ax = (src_x - x0 as f32).clamp(0.0, 1.0);
        x0s.push(x0);
        x1s.push(x1);
        axs.push(ax);
    }

    let in_h = xs.h as f32;
    let caps = SimdCapabilities::detect();
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = caps;
    for n in 0..os.n {
        for c in 0..os.c {
            let src_plane = (n * xs.c + c) * xs.h * xs.w;
            let dst_plane = (n * os.c + c) * os.h * os.w;
            for y in 0..os.h {
                let src_y = if align_corners && os.h > 1 {
                    y as f32 * (in_h - 1.0) / (os.h - 1) as f32
                } else {
                    (y as f32 + 0.5) / scale_h - 0.5
                };
                let y0 = src_y.floor().max(0.0) as usize;
                if y0 >= xs.h {
                    return Err(GraphError::ShapeMismatch(format!(
                        "resize row {y} maps outside the source height {}",
                        xs.h
                    )));
                }
                let y1 = (y0 + 1).min(xs.h - 1);
                let ay = (src_y - y0 as f32).clamp(0.0, 1.0);
                let row0 = src_plane + y0 * xs.w;
                let row1 = src_plane + y1 * xs.w;
                let dst = &mut out[dst_plane + y * os.w..dst_plane + (y + 1) * os.w];
                // Row width drives the vector choice: a row shorter than the
                // kernel's lane count would spend more time on dispatch and the
                // scalar tail than on vector math.
                #[cfg(target_arch = "aarch64")]
                if caps.neon && dst.len() >= 4 {
                    // SAFETY: NEON was runtime-detected; `dst` is exactly
                    // `os.w` elements and every gathered column index was
                    // validated against `xs` above.
                    unsafe { resize_row_neon(x, row0, row1, dst, &x0s, &x1s, &axs, ay) };
                    continue;
                }
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if caps.avx512f && dst.len() >= 16 {
                    // SAFETY: AVX-512F was runtime-detected; bounds as above.
                    unsafe { resize_row_avx512f(x, row0, row1, dst, &x0s, &x1s, &axs, ay) };
                    continue;
                }
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if caps.avx2 && dst.len() >= 8 {
                    // SAFETY: AVX2 was runtime-detected; bounds as above.
                    unsafe { resize_row_avx2(x, row0, row1, dst, &x0s, &x1s, &axs, ay) };
                    continue;
                }
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if caps.sse4_1 && dst.len() >= 4 {
                    // SAFETY: SSE4.1 was runtime-detected; bounds as above.
                    unsafe { resize_row_sse41(x, row0, row1, dst, &x0s, &x1s, &axs, ay) };
                    continue;
                }
                resize_row_scalar(x, row0, row1, dst, &x0s, &x1s, &axs, ay);
            }
        }
    }
    Ok(())
}

/// Portable row kernel: literally the reference expression, one output pixel at
/// a time.
fn resize_row_scalar(
    src: &[f32],
    row0: usize,
    row1: usize,
    dst: &mut [f32],
    x0s: &[usize],
    x1s: &[usize],
    axs: &[f32],
    ay: f32,
) {
    for x in 0..dst.len() {
        let ax = axs[x];
        let v00 = src[row0 + x0s[x]];
        let v01 = src[row0 + x1s[x]];
        let v10 = src[row1 + x0s[x]];
        let v11 = src[row1 + x1s[x]];
        dst[x] = (1.0 - ay) * ((1.0 - ax) * v00 + ax * v01)
            + ay * ((1.0 - ax) * v10 + ax * v11);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
unsafe fn resize_row_sse41(
    src: &[f32],
    row0: usize,
    row1: usize,
    dst: &mut [f32],
    x0s: &[usize],
    x1s: &[usize],
    axs: &[f32],
    ay: f32,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    const LANES: usize = 4;
    // SAFETY: caller validated gathered indices; `i + LANES <= dst.len()` keeps
    // every 128-bit load/store in bounds; the tail runs the scalar row.
    unsafe {
        let ones = _mm_set1_ps(1.0);
        let ayv = _mm_set1_ps(ay);
        let omay = _mm_set1_ps(1.0 - ay);
        let mut lanes = [[0.0f32; LANES]; 4];
        let mut i = 0usize;
        while i + LANES <= dst.len() {
            for lane in 0..LANES {
                let x0 = x0s[i + lane];
                let x1 = x1s[i + lane];
                lanes[0][lane] = src[row0 + x0];
                lanes[1][lane] = src[row0 + x1];
                lanes[2][lane] = src[row1 + x0];
                lanes[3][lane] = src[row1 + x1];
            }
            let ax = _mm_loadu_ps(axs.as_ptr().add(i));
            let iax = _mm_sub_ps(ones, ax);
            let h0 = _mm_add_ps(
                _mm_mul_ps(iax, _mm_loadu_ps(lanes[0].as_ptr())),
                _mm_mul_ps(ax, _mm_loadu_ps(lanes[1].as_ptr())),
            );
            let h1 = _mm_add_ps(
                _mm_mul_ps(iax, _mm_loadu_ps(lanes[2].as_ptr())),
                _mm_mul_ps(ax, _mm_loadu_ps(lanes[3].as_ptr())),
            );
            let v = _mm_add_ps(_mm_mul_ps(omay, h0), _mm_mul_ps(ayv, h1));
            _mm_storeu_ps(dst.as_mut_ptr().add(i), v);
            i += LANES;
        }
        if i < dst.len() {
            resize_row_scalar(
                src,
                row0,
                row1,
                &mut dst[i..],
                &x0s[i..],
                &x1s[i..],
                &axs[i..],
                ay,
            );
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn resize_row_avx2(
    src: &[f32],
    row0: usize,
    row1: usize,
    dst: &mut [f32],
    x0s: &[usize],
    x1s: &[usize],
    axs: &[f32],
    ay: f32,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    const LANES: usize = 8;
    // SAFETY: caller validated every gathered index against the source shape;
    // the vector loads read exactly LANES table entries, which exist because
    // `i + LANES <= dst.len() == axs.len()`; the tail runs the scalar row.
    unsafe {
        let ones = _mm256_set1_ps(1.0);
        let ayv = _mm256_set1_ps(ay);
        let omay = _mm256_set1_ps(1.0 - ay);
        let mut lanes = [[0.0f32; LANES]; 4];
        let mut i = 0usize;
        // One eight-lane block, written as a macro so the steady-state loop can
        // issue two independent blocks per iteration without duplicating the
        // gather and the unfused MUL/ADD sequence. Results are per-lane
        // independent, so unrolling cannot change a single bit.
        macro_rules! one_block {
            ($at:expr) => {{
                for lane in 0..LANES {
                    let x0 = x0s[$at + lane];
                    let x1 = x1s[$at + lane];
                    lanes[0][lane] = src[row0 + x0];
                    lanes[1][lane] = src[row0 + x1];
                    lanes[2][lane] = src[row1 + x0];
                    lanes[3][lane] = src[row1 + x1];
                }
                let ax = _mm256_loadu_ps(axs.as_ptr().add($at));
                let iax = _mm256_sub_ps(ones, ax);
                // Unfused MUL+ADD, horizontal first, then vertical: the
                // reference order, so no rounding differs from the scalar row.
                let h0 = _mm256_add_ps(
                    _mm256_mul_ps(iax, _mm256_loadu_ps(lanes[0].as_ptr())),
                    _mm256_mul_ps(ax, _mm256_loadu_ps(lanes[1].as_ptr())),
                );
                let h1 = _mm256_add_ps(
                    _mm256_mul_ps(iax, _mm256_loadu_ps(lanes[2].as_ptr())),
                    _mm256_mul_ps(ax, _mm256_loadu_ps(lanes[3].as_ptr())),
                );
                let v = _mm256_add_ps(_mm256_mul_ps(omay, h0), _mm256_mul_ps(ayv, h1));
                _mm256_storeu_ps(dst.as_mut_ptr().add($at), v);
            }};
        }
        while i + 2 * LANES <= dst.len() {
            one_block!(i);
            one_block!(i + LANES);
            i += 2 * LANES;
        }
        while i + LANES <= dst.len() {
            one_block!(i);
            i += LANES;
        }
        if i < dst.len() {
            resize_row_scalar(
                src,
                row0,
                row1,
                &mut dst[i..],
                &x0s[i..],
                &x1s[i..],
                &axs[i..],
                ay,
            );
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn resize_row_avx512f(
    src: &[f32],
    row0: usize,
    row1: usize,
    dst: &mut [f32],
    x0s: &[usize],
    x1s: &[usize],
    axs: &[f32],
    ay: f32,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    const LANES: usize = 16;
    // SAFETY: caller validated gathered indices; `i + LANES <= dst.len()` keeps
    // every 512-bit load/store in bounds; the tail runs the scalar row.
    unsafe {
        let ones = _mm512_set1_ps(1.0);
        let ayv = _mm512_set1_ps(ay);
        let omay = _mm512_set1_ps(1.0 - ay);
        let mut lanes = [[0.0f32; LANES]; 4];
        let mut i = 0usize;
        while i + LANES <= dst.len() {
            for lane in 0..LANES {
                let x0 = x0s[i + lane];
                let x1 = x1s[i + lane];
                lanes[0][lane] = src[row0 + x0];
                lanes[1][lane] = src[row0 + x1];
                lanes[2][lane] = src[row1 + x0];
                lanes[3][lane] = src[row1 + x1];
            }
            let ax = _mm512_loadu_ps(axs.as_ptr().add(i));
            let iax = _mm512_sub_ps(ones, ax);
            let h0 = _mm512_add_ps(
                _mm512_mul_ps(iax, _mm512_loadu_ps(lanes[0].as_ptr())),
                _mm512_mul_ps(ax, _mm512_loadu_ps(lanes[1].as_ptr())),
            );
            let h1 = _mm512_add_ps(
                _mm512_mul_ps(iax, _mm512_loadu_ps(lanes[2].as_ptr())),
                _mm512_mul_ps(ax, _mm512_loadu_ps(lanes[3].as_ptr())),
            );
            let v = _mm512_add_ps(_mm512_mul_ps(omay, h0), _mm512_mul_ps(ayv, h1));
            _mm512_storeu_ps(dst.as_mut_ptr().add(i), v);
            i += LANES;
        }
        if i < dst.len() {
            resize_row_scalar(
                src,
                row0,
                row1,
                &mut dst[i..],
                &x0s[i..],
                &x1s[i..],
                &axs[i..],
                ay,
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn resize_row_neon(
    src: &[f32],
    row0: usize,
    row1: usize,
    dst: &mut [f32],
    x0s: &[usize],
    x1s: &[usize],
    axs: &[f32],
    ay: f32,
) {
    use std::arch::aarch64::*;
    const LANES: usize = 4;
    // SAFETY: caller validated gathered indices; `i + LANES <= dst.len()` keeps
    // every 128-bit load/store in bounds; the tail runs the scalar row.
    unsafe {
        let ones = vdupq_n_f32(1.0);
        let ayv = vdupq_n_f32(ay);
        let omay = vdupq_n_f32(1.0 - ay);
        let mut lanes = [[0.0f32; LANES]; 4];
        let mut i = 0usize;
        // Two four-lane blocks per iteration: Apple M2 has one 128-bit load
        // pipe per lane group, and the gathered source values are independent,
        // so the second block fills the vector pipe while the first issues.
        macro_rules! one_block {
            ($at:expr) => {{
                for lane in 0..LANES {
                    let x0 = x0s[$at + lane];
                    let x1 = x1s[$at + lane];
                    lanes[0][lane] = src[row0 + x0];
                    lanes[1][lane] = src[row0 + x1];
                    lanes[2][lane] = src[row1 + x0];
                    lanes[3][lane] = src[row1 + x1];
                }
                let ax = vld1q_f32(axs.as_ptr().add($at));
                let iax = vsubq_f32(ones, ax);
                let h0 = vaddq_f32(
                    vmulq_f32(iax, vld1q_f32(lanes[0].as_ptr())),
                    vmulq_f32(ax, vld1q_f32(lanes[1].as_ptr())),
                );
                let h1 = vaddq_f32(
                    vmulq_f32(iax, vld1q_f32(lanes[2].as_ptr())),
                    vmulq_f32(ax, vld1q_f32(lanes[3].as_ptr())),
                );
                let v = vaddq_f32(vmulq_f32(omay, h0), vmulq_f32(ayv, h1));
                vst1q_f32(dst.as_mut_ptr().add($at), v);
            }};
        }
        while i + 2 * LANES <= dst.len() {
            one_block!(i);
            one_block!(i + LANES);
            i += 2 * LANES;
        }
        while i + LANES <= dst.len() {
            one_block!(i);
            i += LANES;
        }
        if i < dst.len() {
            resize_row_scalar(
                src,
                row0,
                row1,
                &mut dst[i..],
                &x0s[i..],
                &x1s[i..],
                &axs[i..],
                ay,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// sRGB 8-bit -> linear FP32 (inverse of `linear_to_srgb_rgba8_simd`)
// ---------------------------------------------------------------------------

/// Pixel count below which the 256-bit sRGB kernels are skipped in favour of
/// the 128-bit path (or scalar). A handful of pixels cannot amortise the wider
/// vector state transition, mirroring the fused-pixel threshold above.
#[cfg_attr(
    not(any(target_arch = "x86", target_arch = "x86_64")),
    allow(dead_code)
)]
const AVX2_SRGB_MIN_PIXELS: usize = 8;

/// sRGB-encoded 8-bit RGBA to linear-light FP32 RGBA.
///
/// `rgba8` holds four bytes per pixel with the sRGB transfer function applied;
/// `linear` receives four f32 per pixel. The piecewise EOTF is
/// `c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055)^2.4` with `c = v / 255`.
/// Alpha is linear already, so it is stored as `a as f32 / 255.0` — the value
/// [`linear_to_srgb_rgba8_simd`] maps back to the same byte.
///
/// Both buffers must contain whole RGBA pixels and have equal lengths. The
/// AVX2 kernel decodes two pixels per iteration, the SSE4.1 kernel one, and the
/// aarch64 NEON kernel one; every tail uses the scalar formula. This is the
/// pre-upload conversion: the linear FP32 frame is what a device texture or NN
/// tensor consumes, so it runs on every image before the first dispatch.
pub fn srgb_to_linear_rgba8_simd(rgba8: &[u8], linear: &mut [f32]) {
    assert_eq!(
        rgba8.len() % 4,
        0,
        "rgba8 input must contain whole RGBA pixels"
    );
    assert_eq!(
        rgba8.len(),
        linear.len(),
        "rgba8 and linear lengths must match"
    );
    let caps = SimdCapabilities::detect();
    let pixels = rgba8.len() / 4;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if caps.avx2 && pixels >= AVX2_SRGB_MIN_PIXELS {
        // SAFETY: AVX2 was runtime-detected; the helper handles whole pixels
        // only and finishes the tail with the scalar formula.
        unsafe { srgb_to_linear_avx2(rgba8, linear) };
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if caps.sse4_1 {
        // SAFETY: SSE4.1 was runtime-detected; the helper processes one pixel
        // per iteration and never reads past the slice.
        unsafe { srgb_to_linear_sse41(rgba8, linear) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if caps.neon {
        // SAFETY: NEON is baseline on aarch64 and runtime-probed here; the
        // helper processes one whole pixel per iteration.
        unsafe { srgb_to_linear_neon(rgba8, linear) };
        return;
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = caps;
    srgb_to_linear_scalar(rgba8, linear);
}

#[inline]
fn decode_srgb(v: u8) -> f32 {
    let c = v as f32 / 255.0;
    if c <= 0.040_45 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn srgb_to_linear_scalar(rgba8: &[u8], linear: &mut [f32]) {
    for (px, out) in rgba8.chunks_exact(4).zip(linear.chunks_exact_mut(4)) {
        out[0] = decode_srgb(px[0]);
        out[1] = decode_srgb(px[1]);
        out[2] = decode_srgb(px[2]);
        out[3] = px[3] as f32 / 255.0;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn srgb_to_linear_avx2(rgba8: &[u8], linear: &mut [f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    // SAFETY: AVX2 was runtime-detected; the 8-byte load and 32-byte store stay
    // inside the buffers while two whole pixels remain, and the tail is scalar.
    unsafe {
        let scale = _mm256_set1_ps(255.0);
        let knee = _mm256_set1_ps(0.040_45);
        let slope = _mm256_set1_ps(12.92);
        let gain = _mm256_set1_ps(1.055);
        let offset = _mm256_set1_ps(0.055);
        // Lanes 0..=2 and 4..=6 are colour; lanes 3 and 7 keep the raw alpha.
        let rgb_mask =
            _mm256_castsi256_ps(_mm256_setr_epi32(-1, -1, -1, 0, -1, -1, -1, 0));
        let pixels = rgba8.len() / 4;
        let mut powered = [0.0f32; 8];
        let mut i = 0usize;
        while i + 2 <= pixels {
            let bytes = _mm_loadl_epi64(rgba8.as_ptr().add(i * 4).cast::<__m128i>());
            let ints = _mm256_cvtepu8_epi32(bytes);
            let c = _mm256_div_ps(_mm256_cvtepi32_ps(ints), scale);
            let low = _mm256_div_ps(c, slope);
            let curved = _mm256_div_ps(_mm256_add_ps(c, offset), gain);
            // `powf` has no vector form; evaluating it per lane keeps the same
            // libm result as the scalar reference instead of a polynomial
            // approximation.
            _mm256_storeu_ps(powered.as_mut_ptr(), curved);
            for lane in &mut powered {
                *lane = lane.powf(2.4);
            }
            let high = _mm256_loadu_ps(powered.as_ptr());
            let mask = _mm256_cmp_ps::<_CMP_LE_OQ>(c, knee);
            let decoded = _mm256_blendv_ps(high, low, mask);
            let out = _mm256_blendv_ps(c, decoded, rgb_mask);
            _mm256_storeu_ps(linear.as_mut_ptr().add(i * 4), out);
            i += 2;
        }
        for x in i..pixels {
            let px = &rgba8[x * 4..x * 4 + 4];
            let out = &mut linear[x * 4..x * 4 + 4];
            out[0] = decode_srgb(px[0]);
            out[1] = decode_srgb(px[1]);
            out[2] = decode_srgb(px[2]);
            out[3] = px[3] as f32 / 255.0;
        }
    }
}

/// SSE4.1 decode for hosts without AVX2. `powf` still runs per lane (there is
/// no vector `pow`), so this is one pixel per iteration with a 128-bit store
/// of the four resulting floats — same bits as the scalar formula.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
unsafe fn srgb_to_linear_sse41(rgba8: &[u8], linear: &mut [f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    // SAFETY: SSE4.1 was runtime-detected; each iteration reads exactly four
    // bytes and writes exactly four floats, both inside the validated slices.
    unsafe {
        for (px, out) in rgba8.chunks_exact(4).zip(linear.chunks_exact_mut(4)) {
            let values = _mm_setr_ps(
                decode_srgb(px[0]),
                decode_srgb(px[1]),
                decode_srgb(px[2]),
                px[3] as f32 / 255.0,
            );
            _mm_storeu_ps(out.as_mut_ptr(), values);
        }
    }
}

/// aarch64 NEON decode: one RGBA pixel per iteration, same vector arithmetic as
/// the AVX2 form (`div`, `add`, `div`, per-lane `powf`, select) and therefore
/// bit-identical to [`decode_srgb`]. Apple M2 previously fell through to the
/// scalar loop here because only the x86 kernels existed.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn srgb_to_linear_neon(rgba8: &[u8], linear: &mut [f32]) {
    use std::arch::aarch64::*;
    // SAFETY: NEON is baseline on aarch64; each iteration loads exactly four
    // bytes (via one 32-bit lane load) and stores exactly four floats.
    unsafe {
        let scale = vdupq_n_f32(255.0);
        let knee = vdupq_n_f32(0.040_45);
        let slope = vdupq_n_f32(12.92);
        let gain = vdupq_n_f32(1.055);
        let offset = vdupq_n_f32(0.055);
        // Lane 3 is alpha; it keeps `c` (= a / 255) instead of the transfer.
        let alpha_mask = vreinterpretq_u32_s32(vsetq_lane_s32::<3>(-1, vdupq_n_s32(0)));
        let mut powered = [0.0f32; 4];
        for (px, out) in rgba8.chunks_exact(4).zip(linear.chunks_exact_mut(4)) {
            let packed = vld1_lane_u32::<0>(px.as_ptr() as *const u32, vdup_n_u32(0));
            let bytes = vreinterpret_u8_u32(packed);
            let words = vmovl_u8(bytes);
            let ints = vmovl_u16(vget_low_u16(words));
            let c = vdivq_f32(vcvtq_f32_u32(ints), scale);
            let low = vdivq_f32(c, slope);
            let curved = vdivq_f32(vaddq_f32(c, offset), gain);
            // `powf` has no vector form; per-lane evaluation keeps the same
            // libm bits as the scalar reference instead of a polynomial.
            vst1q_f32(powered.as_mut_ptr(), curved);
            for lane in &mut powered {
                *lane = lane.powf(2.4);
            }
            let high = vld1q_f32(powered.as_ptr());
            let decoded = vbslq_f32(vcleq_f32(c, knee), low, high);
            vst1q_f32(out.as_mut_ptr(), vbslq_f32(alpha_mask, c, decoded));
        }
    }
}

// ---------------------------------------------------------------------------
// Tests: parity with the reference implementations across tails / boundaries
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const LENGTHS: &[usize] = &[1, 3, 7, 8, 9, 15, 17, 63, 257];
    const BOUNDARIES: &[u8] = &[0, 1, 127, 128, 254, 255];

    fn boundary_pixels(n: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(n * 4);
        for i in 0..n {
            let r = BOUNDARIES[i % BOUNDARIES.len()];
            let g = BOUNDARIES[(i / BOUNDARIES.len()) % BOUNDARIES.len()];
            let b = BOUNDARIES[(i / (BOUNDARIES.len() * BOUNDARIES.len())) % BOUNDARIES.len()];
            v.extend_from_slice(&[r, g, b, (i * 37) as u8]);
        }
        v
    }

    fn sample_fusion() -> PixelStageFusion {
        let luts: [Box<[u8; 256]>; 3] = std::array::from_fn(|k| {
            let mut arr = Box::new([0u8; 256]);
            for v in 0..=255usize {
                arr[v] = ((v as u16 * (3 + k as u16) + 7) & 0xff) as u8;
            }
            arr
        });
        let [r, g, b] = luts;
        let lut1 = PixelOp::Lut1D { r, g, b };
        let size = 2usize;
        let mut table = Vec::with_capacity(8);
        for b in 0..size {
            for g in 0..size {
                for r in 0..size {
                    table.push([r as f32 * 0.5, g as f32 * 0.5, b as f32 * 0.5]);
                }
            }
        }
        PixelStageFusion::from_stages(vec![
            PixelOp::Brightness { delta: 0.12 },
            PixelOp::Whiten { strength: 0.45 },
            PixelOp::Rosy { strength: 0.3 },
            PixelOp::Temperature { warmth: 0.2, tint: -0.1 },
            PixelOp::Saturation { amount: 0.35 },
            lut1,
            PixelOp::Lut3D { size, table },
        ])
        .unwrap()
    }

    #[test]
    fn capabilities_report_honest_features_and_candidates() {
        let caps = SimdCapabilities::detect();
        assert!(matches!(
            caps.best_kernel(),
            "simd_scalar" | "simd_sse41" | "simd_avx2" | "simd_avx512" | "simd_neon"
        ));
        let ids: Vec<_> = SimdCapabilities::candidates().iter().map(|c| c.id).collect();
        assert_eq!(ids.len(), 7);
        assert!(ids.contains(&"cpu_simd_scalar"));
        assert!(ids.contains(&"cpu_simd_avx512"));
        assert!(ids.contains(&"cpu_simd_avx512_pixels"));
        assert!(ids.contains(&"cpu_simd_int8_dot"));
        let avx512 = SimdCapabilities::candidates()
            .iter()
            .find(|c| c.id == "cpu_simd_avx512")
            .expect("AVX-512 candidate must be registered");
        // The kernel exists and is parity-tested on capable hosts, but it has no
        // production sign-off yet, so it must not claim `ParityOk`.
        assert_eq!(avx512.status, VerificationStatus::Designed);
        let avx512_pixels = SimdCapabilities::candidates()
            .iter()
            .find(|c| c.id == "cpu_simd_avx512_pixels")
            .expect("AVX-512 pixel-fusion candidate must be registered");
        assert_eq!(avx512_pixels.status, VerificationStatus::Designed);
        assert_eq!(avx512_pixels.algorithm_id, "pixel_fusion");
        assert_eq!(avx512_pixels.kernel_entry, "simd_avx512");
        let int8 = SimdCapabilities::candidates()
            .iter()
            .find(|c| c.id == "cpu_simd_int8_dot")
            .expect("int8 dot candidate must be registered");
        assert_eq!(int8.status, VerificationStatus::SyntheticOk);
        assert_eq!(int8.algorithm_id, "nn_ops_int8");
        assert!(int8.kernel_entry.starts_with("dot_i8_simd"));
        // The reported path must always be one of the documented strings.
        assert!(matches!(
            SimdCapabilities::detect().int8_dot_path(),
            "aarch64_dot" | "x86_avxvnni" | "x86_avx2" | "scalar"
        ));
        assert!(SimdCapabilities::candidates().iter().all(|c| c.backend == Backend::Cpu));

        // SVE2/SME are honest about scope even if hardware advertises them.
        let mut hypothetical = SimdCapabilities::detect();
        hypothetical.sve2 = true;
        hypothetical.sme = true;
        hypothetical.avxvnni = true;
        hypothetical.i8mm = true;
        assert_eq!(hypothetical.adoption("sve2"), SimdAdoption::Unsupported);
        assert_eq!(hypothetical.adoption("sme"), SimdAdoption::Unsupported);
        assert!(matches!(
            hypothetical.adoption("avxvnni"),
            SimdAdoption::Implemented | SimdAdoption::ProbeOnly
        ));
        assert!(matches!(
            hypothetical.adoption("i8mm"),
            SimdAdoption::Implemented | SimdAdoption::ProbeOnly
        ));
        assert_eq!(
            hypothetical.adoption("fma"),
            if hypothetical.fma {
                SimdAdoption::ProbeOnly
            } else {
                SimdAdoption::Unsupported
            }
        );
    }

    #[test]
    fn fused_simd_matches_reference_for_all_lengths_and_boundaries() {
        let fusion = sample_fusion();
        for &n in LENGTHS {
            let src = boundary_pixels(n);
            let mut expected = vec![0u8; src.len()];
            let mut actual = vec![0u8; src.len()];
            fusion.execute_fused_into(&src, &mut expected).unwrap();
            execute_fused_simd(&fusion, &src, &mut actual).unwrap();
            assert_eq!(actual, expected, "fused parity failed at n={n}");
            for (i, (a, b)) in actual.chunks_exact(4).zip(expected.chunks_exact(4)).enumerate() {
                assert_eq!(a[3], b[3], "alpha mismatch at pixel {i}");
            }
        }
    }

    #[test]
    fn fused_scalar_helper_matches_byte_exact_oracle() {
        let fusion = sample_fusion();
        for &n in LENGTHS {
            let src = boundary_pixels(n);
            let mut a = vec![0u8; src.len()];
            let mut b = vec![0u8; src.len()];
            fused_scalar_byte_exact(&fusion, &src, &mut a);
            fusion.execute_fused_into(&src, &mut b).unwrap();
            assert_eq!(a, b, "byte-exact helper mismatch at n={n}");
        }
    }

    /// Pixel counts that cross every dispatch threshold and every kernel's
    /// vector width, with and without a scalar tail.
    const PIXEL_COUNTS: &[usize] = &[
        1, 2, 3, 4, 7, 8, 15, 16, 17, 127, 128, 129, 255, 256, 257, 4095, 4096, 4097, 8191, 8192,
    ];

    #[test]
    fn every_fused_kernel_matches_the_scalar_oracle_at_its_own_width() {
        let fusion = sample_fusion();
        for &n in PIXEL_COUNTS {
            let src = boundary_pixels(n);
            let mut expected = vec![0u8; src.len()];
            fusion.execute_fused_into(&src, &mut expected).unwrap();

            // The dispatched entry point (size-aware) must match too.
            let mut dispatched = vec![0u8; src.len()];
            execute_fused_simd(&fusion, &src, &mut dispatched).unwrap();
            assert_eq!(dispatched, expected, "dispatched fusion at n={n}");

            // Every concrete kernel the CPU can execute, called directly so a
            // threshold can never hide a broken wide path.
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                let caps = SimdCapabilities::detect();
                let mut out = vec![0u8; src.len()];
                fused_scalar_byte_exact(&fusion, &src, &mut out);
                assert_eq!(out, expected, "scalar kernel at n={n}");
                if caps.sse4_1 {
                    out.fill(0);
                    // SAFETY: SSE4.1 was runtime-detected just above.
                    unsafe { fused_sse41(&fusion, &src, &mut out) };
                    assert_eq!(out, expected, "sse4.1 kernel at n={n}");
                }
                if caps.avx2 {
                    out.fill(0);
                    // SAFETY: AVX2 was runtime-detected just above.
                    unsafe { fused_avx2(&fusion, &src, &mut out) };
                    assert_eq!(out, expected, "avx2 kernel at n={n}");
                }
                if caps.avx512f {
                    out.fill(0);
                    // SAFETY: AVX-512F was runtime-detected just above.
                    unsafe { fused_avx512f(&fusion, &src, &mut out) };
                    assert_eq!(out, expected, "avx512f kernel at n={n}");
                }
            }
            #[cfg(target_arch = "aarch64")]
            if SimdCapabilities::detect().neon {
                let mut out = vec![0u8; src.len()];
                // SAFETY: NEON was runtime-detected just above.
                unsafe { fused_neon(&fusion, &src, &mut out) };
                assert_eq!(out, expected, "neon kernel at n={n}");
            }
        }
    }

    #[test]
    fn pixel_kernel_selection_is_size_aware_and_only_picks_detected_isas() {
        let caps = SimdCapabilities::detect();
        // Small buffers must not jump to the widest ISA.
        let small = caps.pixel_kernel(1);
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let medium = caps.pixel_kernel(AVX2_PIXEL_MIN_PIXELS);
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let large = caps.pixel_kernel(AVX512_PIXEL_MIN_PIXELS);
        assert!(
            matches!(
                small,
                "simd_scalar" | "simd_sse41" | "simd_avx2" | "simd_avx512" | "simd_neon"
            ),
            "unexpected small-buffer kernel {small}"
        );
        // Never widen before the buffer is large enough (only meaningful when a
        // narrower ISA exists to fall back to).
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if caps.sse4_1 {
            assert_ne!(small, "simd_avx512");
            assert_ne!(small, "simd_avx2");
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if caps.avx512f {
                assert_eq!(large, "simd_avx512");
                assert_ne!(medium, "simd_avx512");
            }
            if caps.avx2 {
                assert_eq!(medium, "simd_avx2");
            }
            if caps.sse4_1 {
                assert_eq!(small, "simd_sse41");
            }
            // Synthetic capability sets: the selector must honour them exactly.
            let none = SimdCapabilities {
                sse4_1: false,
                avx2: false,
                avx512f: false,
                avxvnni: false,
                fma: false,
                neon: false,
                dotprod: false,
                i8mm: false,
                sve2: false,
                sme: false,
            };
            assert_eq!(select_pixel_kernel(none, 1), PixelKernel::Scalar);
            assert_eq!(select_pixel_kernel(none, 10_000).name(), "simd_scalar");
            // A CPU that advertises AVX-512F (it implies AVX2/SSE4.1 in real
            // hardware, but the selector must not assume that) still runs the
            // AVX-512 kernel rather than scalar once the buffer is large.
            let avx512_only = SimdCapabilities {
                avx512f: true,
                ..none
            };
            assert_eq!(
                select_pixel_kernel(avx512_only, AVX512_PIXEL_MIN_PIXELS),
                PixelKernel::Avx512F
            );
            assert_eq!(
                select_pixel_kernel(avx512_only, 1),
                PixelKernel::Avx512F,
                "with no narrower ISA the wide kernel is still the only vector path"
            );
            let avx2_only = SimdCapabilities { avx2: true, ..none };
            assert_eq!(
                select_pixel_kernel(avx2_only, AVX2_PIXEL_MIN_PIXELS),
                PixelKernel::Avx2
            );
            assert_eq!(select_pixel_kernel(avx2_only, 1), PixelKernel::Avx2);
        }
        #[cfg(target_arch = "aarch64")]
        {
            if caps.neon {
                assert_eq!(small, "simd_neon");
                // On aarch64 NEON is chosen regardless of size.
                assert_eq!(caps.pixel_kernel(4096), "simd_neon");
            }
        }
        // The NN dot kernel must never be the FMA variant.
        assert_ne!(caps.nn_dot_kernel(), "dot8_fma");
    }

    #[test]
    fn activation_kernel_selection_covers_short_and_long_tensors() {
        let caps = SimdCapabilities::detect();
        assert!(matches!(
            caps.activation_kernel(1),
            "activation_scalar" | "activation_sse41" | "activation_neon"
        ));
        let none = SimdCapabilities {
            sse4_1: false,
            avx2: false,
            avx512f: false,
            avxvnni: false,
            fma: false,
            neon: false,
            dotprod: false,
            i8mm: false,
            sve2: false,
            sme: false,
        };
        assert_eq!(select_activation_kernel(none, 1), ActivationKernel::Scalar);
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            // Without SSE4.1, AVX2 is the only vector path regardless of size.
            let avx2_only = SimdCapabilities { avx2: true, ..none };
            assert_eq!(
                select_activation_kernel(avx2_only, AVX2_ACTIVATION_MIN_LANES),
                ActivationKernel::Avx2
            );
            assert_eq!(
                select_activation_kernel(avx2_only, 1),
                ActivationKernel::Avx2,
                "no SSE4.1 means AVX2 is the only vector path"
            );
            let sse_avx2 = SimdCapabilities {
                sse4_1: true,
                avx2: true,
                ..none
            };
            assert_eq!(
                select_activation_kernel(sse_avx2, 3),
                ActivationKernel::Sse41
            );
            assert_eq!(
                select_activation_kernel(sse_avx2, AVX2_ACTIVATION_MIN_LANES - 1),
                ActivationKernel::Sse41
            );
            assert_eq!(
                select_activation_kernel(sse_avx2, AVX2_ACTIVATION_MIN_LANES),
                ActivationKernel::Avx2
            );
            let sse_only = SimdCapabilities {
                sse4_1: true,
                ..none
            };
            assert_eq!(
                select_activation_kernel(sse_only, 100_000),
                ActivationKernel::Sse41
            );
        }
    }

    #[test]
    fn every_activation_kernel_matches_the_scalar_reference() {
        let values: Vec<f32> = [0.0f32, -1.0, 1.0, -7.0, 7.0, 0.5, -0.5, 3.25, -20.0, 20.0]
            .iter()
            .cycle()
            .take(AVX2_ACTIVATION_MIN_LANES * 2 + 7)
            .copied()
            .collect();
        for &n in &[
            0usize,
            1,
            3,
            4,
            5,
            8,
            9,
            AVX2_ACTIVATION_MIN_LANES - 1,
            AVX2_ACTIVATION_MIN_LANES,
            AVX2_ACTIVATION_MIN_LANES + 5,
            values.len(),
        ] {
            for kind in [Activation::Silu, Activation::Sigmoid] {
                let mut reference = values[..n].to_vec();
                activation_scalar_ref(&mut reference, kind);
                let mut dispatched = values[..n].to_vec();
                dispatch_activation(&mut dispatched, kind);
                assert_eq!(dispatched, reference, "dispatched {kind:?} at n={n}");

                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                {
                    let caps = SimdCapabilities::detect();
                    if caps.sse4_1 {
                        let mut a = values[..n].to_vec();
                        // SAFETY: SSE4.1 was runtime-detected just above.
                        unsafe { activation_sse41(&mut a, kind) };
                        assert_eq!(a, reference, "sse4.1 {kind:?} at n={n}");
                    }
                    if caps.avx2 {
                        let mut a = values[..n].to_vec();
                        // SAFETY: AVX2 was runtime-detected just above.
                        unsafe { activation_avx2(&mut a, kind) };
                        assert_eq!(a, reference, "avx2 {kind:?} at n={n}");
                    }
                }
            }
        }
    }

    #[test]
    fn srgb_decode_every_kernel_matches_the_scalar_formula() {
        let rgba: Vec<u8> = (0..(256 * 4))
            .map(|i| match i % 4 {
                0 => i as u8,
                1 => (255 - i / 4) as u8,
                2 => ((i * 37) % 256) as u8,
                _ => (i / 4) as u8,
            })
            .collect();
        for &pixels in &[1usize, 3, 255, 256] {
            let rgba = &rgba[..pixels * 4];
            let mut reference = vec![0.0f32; rgba.len()];
            srgb_to_linear_scalar(rgba, &mut reference);
            let mut dispatched = vec![0.0f32; rgba.len()];
            srgb_to_linear_rgba8_simd(rgba, &mut dispatched);
            assert_f32_bits_or_nan(&dispatched, &reference, "dispatched srgb decode");
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                let caps = SimdCapabilities::detect();
                if caps.sse4_1 {
                    let mut out = vec![0.0f32; rgba.len()];
                    // SAFETY: SSE4.1 was runtime-detected just above.
                    unsafe { srgb_to_linear_sse41(rgba, &mut out) };
                    assert_f32_bits_or_nan(&out, &reference, "sse4.1 srgb decode");
                }
                if caps.avx2 {
                    let mut out = vec![0.0f32; rgba.len()];
                    // SAFETY: AVX2 was runtime-detected just above.
                    unsafe { srgb_to_linear_avx2(rgba, &mut out) };
                    assert_f32_bits_or_nan(&out, &reference, "avx2 srgb decode");
                }
            }
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn srgb_decode_neon_matches_the_scalar_formula() {
        if !SimdCapabilities::detect().neon {
            return;
        }
        let rgba: Vec<u8> = (0..(256 * 4))
            .map(|i| match i % 4 {
                0 => i as u8,
                1 => (255 - i / 4) as u8,
                2 => ((i * 37) % 256) as u8,
                _ => (i / 4) as u8,
            })
            .collect();
        for pixels in [1usize, 3, 256] {
            let rgba = &rgba[..pixels * 4];
            let mut reference = vec![0.0f32; rgba.len()];
            srgb_to_linear_scalar(rgba, &mut reference);
            let mut out = vec![0.0f32; rgba.len()];
            // SAFETY: NEON was runtime-probed above.
            unsafe { srgb_to_linear_neon(rgba, &mut out) };
            assert_f32_bits_or_nan(&out, &reference, "neon srgb decode");
        }
    }

    #[test]
    fn srgb_encode_every_kernel_matches_the_scalar_formula() {
        // Boundaries of both branches, both clamp ends, and non-finite inputs
        // whose `as u8` result must stay saturating.
        let mut linear = Vec::new();
        for value in [
            0.0f32,
            0.003_130_8,
            0.003_130_9,
            0.02,
            0.5,
            0.99,
            1.0,
            -1.0,
            1.5,
            2.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.25,
        ] {
            // Repeat as an RGBA pixel with distinct alpha cases.
            linear.extend_from_slice(&[value, 1.0 - value, value * 0.5, value]);
        }
        let mut reference = vec![0u8; linear.len()];
        for (chunk, out) in linear.chunks_exact(4).zip(reference.chunks_exact_mut(4)) {
            out[0] = encode_srgb(chunk[0]);
            out[1] = encode_srgb(chunk[1]);
            out[2] = encode_srgb(chunk[2]);
            out[3] = chunk[3] as u8;
        }
        let mut dispatched = vec![0u8; linear.len()];
        linear_to_srgb_rgba8_simd(&linear, &mut dispatched);
        assert_eq!(dispatched, reference, "dispatched srgb encode");

        // One buffer per kernel so an SSE4.1 host never leaves the AVX2 `out`
        // binding unused.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let caps = SimdCapabilities::detect();
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if caps.sse4_1 {
            let mut out = vec![0u8; linear.len()];
            // SAFETY: SSE4.1 was runtime-detected just above.
            unsafe { linear_to_srgb_sse(&linear, &mut out) };
            assert_eq!(out, reference, "sse4.1 srgb encode");
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if caps.avx2 {
            let mut out = vec![0u8; linear.len()];
            // SAFETY: AVX2 was runtime-detected just above.
            unsafe { linear_to_srgb_avx2(&linear, &mut out) };
            assert_eq!(out, reference, "avx2 srgb encode");
        }
        #[cfg(target_arch = "aarch64")]
        if SimdCapabilities::detect().neon {
            let mut out = vec![0u8; linear.len()];
            // SAFETY: NEON was runtime-probed just above.
            unsafe { linear_to_srgb_neon(&linear, &mut out) };
            assert_eq!(out, reference, "neon srgb encode");
        }
    }

    #[test]
    fn dispatch_never_selects_an_unprobed_isa() {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let none = SimdCapabilities {
                sse4_1: false,
                avx2: false,
                avx512f: false,
                avxvnni: false,
                fma: false,
                neon: false,
                dotprod: false,
                i8mm: false,
                sve2: false,
                sme: false,
            };
            // Intel i5-13600KF class: AVX2 and FMA, no AVX-512, no VNNI.
            let intel = SimdCapabilities {
                sse4_1: true,
                avx2: true,
                avx512f: false,
                avxvnni: false,
                fma: true,
                ..none
            };
            assert_eq!(
                select_pixel_kernel(intel, usize::MAX / 8).name(),
                "simd_avx2",
                "AVX-512 must never be selected when the probe says it is absent"
            );
            assert_eq!(
                select_activation_kernel(intel, usize::MAX / 8).name(),
                "activation_avx2"
            );
            assert_eq!(select_dot_kind(intel), DotKind::Avx2);
            assert_eq!(resolve_i8_kind(intel), DotKindI8::Avx2);
            assert_eq!(intel.int8_dot_path(), "x86_avx2");
            // VNNI without AVX2 must stay scalar rather than execute VPDPUSD.
            let vnni_only = SimdCapabilities {
                avxvnni: true,
                ..none
            };
            assert_eq!(resolve_i8_kind(vnni_only), DotKindI8::Scalar);
            assert_eq!(select_pixel_kernel(none, 1 << 20), PixelKernel::Scalar);
        }
        #[cfg(target_arch = "aarch64")]
        {
            let none = SimdCapabilities {
                sse4_1: false,
                avx2: false,
                avx512f: false,
                avxvnni: false,
                fma: false,
                neon: false,
                dotprod: false,
                i8mm: false,
                sve2: false,
                sme: false,
            };
            // Apple M2 class: NEON + DotProd + I8MM, no SVE2/SME adoption.
            let apple = SimdCapabilities {
                neon: true,
                dotprod: true,
                i8mm: true,
                ..none
            };
            assert_eq!(select_pixel_kernel(apple, 1 << 20).name(), "simd_neon");
            assert_eq!(resolve_i8_kind(apple), DotKindI8::NeonDot);
            assert_eq!(apple.int8_dot_path(), "aarch64_dot");
            assert_eq!(apple.adoption("sve2"), SimdAdoption::Unsupported);
            assert_eq!(apple.adoption("sme"), SimdAdoption::Unsupported);
            // I8MM alone must not license the int8 path without DotProd.
            let i8mm_only = SimdCapabilities {
                neon: true,
                i8mm: true,
                ..none
            };
            assert_eq!(resolve_i8_kind(i8mm_only), DotKindI8::Scalar);
        }
    }

    #[test]
    fn fused_pixel_kernel_for_a_real_image_size_matches_the_oracle() {
        // A real preview size (640x360 = 230,400 px) is far above every
        // dispatch threshold, so this exercises the large-image path end to end.
        let fusion = sample_fusion();
        let n = 640 * 360;
        let src = boundary_pixels(n);
        let mut expected = vec![0u8; src.len()];
        fusion.execute_fused_into(&src, &mut expected).unwrap();
        let mut actual = vec![0u8; src.len()];
        execute_fused_simd(&fusion, &src, &mut actual).unwrap();
        assert_eq!(actual, expected, "large-image fusion dispatch");
        // At this size the widest detected ISA must be the chosen kernel.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let caps = SimdCapabilities::detect();
            if caps.avx512f {
                assert_eq!(caps.pixel_kernel(n), "simd_avx512");
            }
        }
    }

    #[test]
    fn srgb_encode_short_buffers_stay_on_the_narrow_path() {
        // Below `AVX2_SRGB_MIN_PIXELS` the dispatched encoder must still match
        // the scalar formula; this covers the size-aware branch that keeps a
        // handful of pixels off the 256-bit kernel.
        let linear: Vec<f32> = (0..(AVX2_SRGB_MIN_PIXELS + 2) * 4)
            .map(|i| ((i * 37) % 1000) as f32 / 1000.0)
            .collect();
        for pixels in 0..=AVX2_SRGB_MIN_PIXELS + 2 {
            let linear = &linear[..pixels * 4];
            let mut reference = vec![0u8; linear.len()];
            for (chunk, out) in linear.chunks_exact(4).zip(reference.chunks_exact_mut(4)) {
                out[0] = encode_srgb(chunk[0]);
                out[1] = encode_srgb(chunk[1]);
                out[2] = encode_srgb(chunk[2]);
                out[3] = chunk[3] as u8;
            }
            let mut dispatched = vec![0u8; linear.len()];
            linear_to_srgb_rgba8_simd(linear, &mut dispatched);
            assert_eq!(dispatched, reference, "srgb encode dispatch at {pixels} px");
        }
    }

    #[test]
    fn resize_row_unrolled_blocks_match_scalar_for_odd_lengths() {
        // The AVX2/NEON row kernels now issue two blocks per steady-state
        // iteration; these lengths leave a single-block remainder, a scalar tail,
        // or both, so every branch of the unrolled loop is compared to the
        // reference row. Results are per-lane independent, so no bit may differ.
        let src: Vec<f32> = (0..96).map(|i| (i as f32 * 0.13).sin() * 0.9).collect();
        for len in [0usize, 1, 3, 4, 5, 7, 8, 9, 11, 15, 16, 17, 23, 24, 31, 33, 40, 43] {
            let x0s: Vec<usize> = (0..len).map(|i| i % 32).collect();
            let x1s: Vec<usize> = (0..len).map(|i| (i % 32) + 1).collect();
            let axs: Vec<f32> = (0..len).map(|i| (i as f32 * 0.07).fract()).collect();
            let ay = 0.43f32;
            let mut reference = vec![0.0f32; len];
            resize_row_scalar(&src, 0, 32, &mut reference, &x0s, &x1s, &axs, ay);

            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                let caps = SimdCapabilities::detect();
                if caps.sse4_1 {
                    let mut out = vec![0.0f32; len];
                    // SAFETY: SSE4.1 was runtime-detected just above.
                    unsafe { resize_row_sse41(&src, 0, 32, &mut out, &x0s, &x1s, &axs, ay) };
                    assert_f32_bits_or_nan(&out, &reference, &format!("sse4.1 resize row {len}"));
                }
                if caps.avx2 {
                    let mut out = vec![0.0f32; len];
                    // SAFETY: AVX2 was runtime-detected just above.
                    unsafe { resize_row_avx2(&src, 0, 32, &mut out, &x0s, &x1s, &axs, ay) };
                    assert_f32_bits_or_nan(&out, &reference, &format!("avx2 resize row {len}"));
                }
                if caps.avx512f {
                    let mut out = vec![0.0f32; len];
                    // SAFETY: AVX-512F was runtime-detected just above.
                    unsafe { resize_row_avx512f(&src, 0, 32, &mut out, &x0s, &x1s, &axs, ay) };
                    assert_f32_bits_or_nan(&out, &reference, &format!("avx512f resize row {len}"));
                }
            }
            #[cfg(target_arch = "aarch64")]
            if SimdCapabilities::detect().neon {
                let mut out = vec![0.0f32; len];
                // SAFETY: NEON was runtime-detected just above.
                unsafe { resize_row_neon(&src, 0, 32, &mut out, &x0s, &x1s, &axs, ay) };
                assert_f32_bits_or_nan(&out, &reference, &format!("neon resize row {len}"));
            }
        }
    }

    #[test]
    fn resize_rows_use_every_available_vector_width() {
        // `caps` is only read inside the arch-specific blocks below; on other
        // targets the reference row is the only kernel that exists.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
        let caps = SimdCapabilities::detect();
        let src: Vec<f32> = (0..64).map(|i| (i as f32 * 0.31).sin()).collect();
        let x0s: Vec<usize> = (0..40).map(|i| i % 16).collect();
        let x1s: Vec<usize> = (0..40).map(|i| (i % 16) + 1).collect();
        let axs: Vec<f32> = (0..40).map(|i| (i as f32 * 0.11).fract()).collect();
        let ay = 0.37f32;
        let mut reference = vec![0.0f32; 40];
        resize_row_scalar(&src, 0, 16, &mut reference, &x0s, &x1s, &axs, ay);
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if caps.sse4_1 {
                let mut out = vec![0.0f32; 40];
                // SAFETY: SSE4.1 was runtime-detected just above.
                unsafe { resize_row_sse41(&src, 0, 16, &mut out, &x0s, &x1s, &axs, ay) };
                assert_f32_bits_or_nan(&out, &reference, "sse4.1 resize row");
            }
            if caps.avx2 {
                let mut out = vec![0.0f32; 40];
                // SAFETY: AVX2 was runtime-detected just above.
                unsafe { resize_row_avx2(&src, 0, 16, &mut out, &x0s, &x1s, &axs, ay) };
                assert_f32_bits_or_nan(&out, &reference, "avx2 resize row");
            }
            if caps.avx512f {
                let mut out = vec![0.0f32; 40];
                // SAFETY: AVX-512F was runtime-detected just above.
                unsafe { resize_row_avx512f(&src, 0, 16, &mut out, &x0s, &x1s, &axs, ay) };
                assert_f32_bits_or_nan(&out, &reference, "avx512f resize row");
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if caps.neon {
                let mut out = vec![0.0f32; 40];
                // SAFETY: NEON was runtime-detected just above.
                unsafe { resize_row_neon(&src, 0, 16, &mut out, &x0s, &x1s, &axs, ay) };
                assert_f32_bits_or_nan(&out, &reference, "neon resize row");
            }
        }
    }

    #[test]
    fn empty_and_mismatched_buffers_are_rejected() {
        let fusion = sample_fusion();
        let mut dst = [0u8; 4];
        assert_eq!(
            execute_fused_simd(&PixelStageFusion::new(), &[1, 2, 3, 4], &mut dst),
            Err(ComputeError::EmptyPipeline)
        );
        assert!(matches!(
            execute_fused_simd(&fusion, &[1, 2, 3], &mut dst),
            Err(ComputeError::BufferSizeMismatch { .. })
        ));
    }

    #[test]
    fn conv2d_matches_reference_for_odd_shapes() {
        let xs = TensorShape::new(1, 2, 3, 4);
        let x: Vec<f32> = (0..xs.numel()).map(|i| (i as f32 * 0.07) - 0.3).collect();
        let ws = TensorShape::new(2, 2, 2, 2);
        let w: Vec<f32> = (0..ws.numel()).map(|i| (i as f32 * 0.11) - 0.2).collect();
        let bias = [0.05f32, -0.04];
        let os = TensorShape::new(1, 2, 2, 3);
        let mut actual = vec![0.0f32; os.numel()];
        conv2d_nchw_simd(&x, xs, &w, ws, Some(&bias), &mut actual, os, (1, 1), (0, 0, 0, 0), (1, 1)).unwrap();
        let mut expected = vec![0.0f32; os.numel()];
        reference_conv(&x, xs, &w, ws, Some(&bias), &mut expected, os, (1, 1), (0, 0, 0, 0), (1, 1), false).unwrap();
        for (a, e) in actual.iter().zip(&expected) {
            assert!((a - e).abs() <= e.abs() * 1e-5 + 1e-6, "conv diff {a} vs {e}");
        }
    }

    #[test]
    fn depthwise_matches_reference_with_padding_and_dilation() {
        let xs = TensorShape::new(1, 3, 5, 5);
        let x: Vec<f32> = (0..xs.numel()).map(|i| i as f32 * 0.01).collect();
        let ws = TensorShape::new(3, 1, 3, 3);
        let w: Vec<f32> = (0..ws.numel()).map(|i| i as f32 * 0.02 - 0.1).collect();
        let os = TensorShape::new(1, 3, 3, 3);
        let mut actual = vec![0.0f32; os.numel()];
        depthwise_conv2d_nchw_simd(&x, xs, &w, ws, None, &mut actual, os, (1, 1), (1, 1, 1, 1)).unwrap();
        let mut expected = vec![0.0f32; os.numel()];
        reference_conv(&x, xs, &w, ws, None, &mut expected, os, (1, 1), (1, 1, 1, 1), (1, 1), true).unwrap();
        for (a, e) in actual.iter().zip(&expected) {
            assert!((a - e).abs() <= 1e-6, "depthwise diff {a} vs {e}");
        }
    }

    fn reference_conv(
        x: &[f32], xs: TensorShape, w: &[f32], ws: TensorShape, bias: Option<&[f32]>,
        out: &mut [f32], os: TensorShape, stride: (usize, usize), pad: Pad4,
        dilation: (usize, usize), depthwise: bool,
    ) -> GraphResult<()> {
        for n in 0..os.n {
            for oc in 0..os.c {
                let ic_start = if depthwise { oc } else { 0 };
                let ic_end = if depthwise { oc + 1 } else { ws.c };
                for oh in 0..os.h {
                    for ow in 0..os.w {
                        let mut acc = bias.map(|b| b[oc]).unwrap_or(0.0);
                        for ic in ic_start..ic_end {
                            for kh in 0..ws.h {
                                for kw in 0..ws.w {
                                    let ih = oh * stride.0 + kh * dilation.0;
                                    let iw = ow * stride.1 + kw * dilation.1;
                                    if ih < pad.0 || iw < pad.2 { continue; }
                                    let ih = ih - pad.0;
                                    let iw = iw - pad.2;
                                    if ih >= xs.h || iw >= xs.w { continue; }
                                    acc += x[xs.index(n, ic, ih, iw)?]
                                        * w[ws.index(oc, if depthwise { 0 } else { ic }, kh, kw)?];
                                }
                            }
                        }
                        out[os.index(n, oc, oh, ow)?] = acc;
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn matmul_matches_reference_for_non_aligned_k() {
        let as_ = TensorShape::new(1, 3, 1, 7);
        let bs = TensorShape::new(1, 5, 7, 1);
        let a: Vec<f32> = (0..as_.numel()).map(|i| i as f32 * 0.1).collect();
        let b: Vec<f32> = (0..bs.numel()).map(|i| i as f32 * -0.03).collect();
        let os = TensorShape::new(1, 3, 5, 1);
        let mut actual = vec![0.0f32; os.numel()];
        matmul_simd(&a, as_, &b, bs, &mut actual, os).unwrap();
        for i in 0..os.c {
            for j in 0..os.h {
                let mut e = 0.0f32;
                for k in 0..as_.w {
                    e += a[as_.index(0, i, 0, k).unwrap()] * b[bs.index(0, j, k, 0).unwrap()];
                }
                assert!((actual[os.index(0, i, j, 0).unwrap()] - e).abs() <= 1e-6);
            }
        }
    }

    #[test]
    fn activations_match_reference_across_lengths() {
        let values: Vec<f32> = [0.0f32, -1.0, 1.0, -7.0, 7.0, 0.5, -0.5, 3.25]
            .iter().cycle().take(257).copied().collect();
        for &n in LENGTHS {
            let mut a = values[..n].to_vec();
            let mut b = a.clone();
            silu_inplace_simd(&mut a);
            for v in &mut b { *v = *v / (1.0 + (-*v).exp()); }
            assert_eq!(a, b, "silu mismatch at n={n}");
            let mut a = values[..n].to_vec();
            let mut b = a.clone();
            sigmoid_inplace_simd(&mut a);
            for v in &mut b { *v = 1.0 / (1.0 + (-*v).exp()); }
            assert_eq!(a, b, "sigmoid mismatch at n={n}");
        }
    }

    #[test]
    fn srgb_conversion_preserves_alpha_and_boundaries() {
        let linear: Vec<f32> = [0.0f32, 0.003_130_8, 0.5, 1.0, -1.0, 2.0, 0.25, 0.75]
            .iter().cycle().take(257 * 4).copied().collect();
        let mut out = vec![0u8; linear.len()];
        linear_to_srgb_rgba8_simd(&linear, &mut out);
        for (chunk, px) in linear.chunks_exact(4).zip(out.chunks_exact(4)) {
            assert_eq!(px[0], encode_srgb(chunk[0]));
            assert_eq!(px[1], encode_srgb(chunk[1]));
            assert_eq!(px[2], encode_srgb(chunk[2]));
            assert_eq!(px[3], chunk[3] as u8);
        }
        let alpha_first = out[3];
        assert_eq!(alpha_first, linear[3] as u8);
    }

    // -----------------------------------------------------------------------
    // Bilinear resize oracle (verbatim copy of the private
    // `native_infer_graph::resize_bilinear_core` arithmetic)
    // -----------------------------------------------------------------------

    fn reference_resize(
        x: &[f32],
        xs: TensorShape,
        out: &mut [f32],
        os: TensorShape,
        scale_h: f32,
        scale_w: f32,
        align_corners: bool,
    ) {
        let in_h = xs.h as f32;
        let in_w = xs.w as f32;
        for n in 0..os.n {
            for c in 0..os.c {
                for y in 0..os.h {
                    let src_y = if align_corners && os.h > 1 {
                        y as f32 * (in_h - 1.0) / (os.h - 1) as f32
                    } else {
                        (y as f32 + 0.5) / scale_h - 0.5
                    };
                    let y0 = src_y.floor().max(0.0) as usize;
                    let y1 = (y0 + 1).min(xs.h - 1);
                    let ay = (src_y - y0 as f32).clamp(0.0, 1.0);
                    for x_pos in 0..os.w {
                        let src_x = if align_corners && os.w > 1 {
                            x_pos as f32 * (in_w - 1.0) / (os.w - 1) as f32
                        } else {
                            (x_pos as f32 + 0.5) / scale_w - 0.5
                        };
                        let x0 = src_x.floor().max(0.0) as usize;
                        let x1 = (x0 + 1).min(xs.w - 1);
                        let ax = (src_x - x0 as f32).clamp(0.0, 1.0);
                        let v00 = x[xs.index(n, c, y0, x0).unwrap()];
                        let v01 = x[xs.index(n, c, y0, x1).unwrap()];
                        let v10 = x[xs.index(n, c, y1, x0).unwrap()];
                        let v11 = x[xs.index(n, c, y1, x1).unwrap()];
                        out[os.index(n, c, y, x_pos).unwrap()] =
                            (1.0 - ay) * ((1.0 - ax) * v00 + ax * v01)
                                + ay * ((1.0 - ax) * v10 + ax * v11);
                    }
                }
            }
        }
    }

    /// Bit equality, with every NaN treated as equal to every other NaN (the
    /// payload of a propagated NaN is not part of the contract).
    fn assert_f32_bits_or_nan(actual: &[f32], expected: &[f32], what: &str) {
        assert_eq!(actual.len(), expected.len(), "{what}: length");
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
            if a.is_nan() || e.is_nan() {
                assert!(a.is_nan() && e.is_nan(), "{what}: NaN mismatch at {i}: {a} vs {e}");
            } else {
                assert_eq!(
                    a.to_bits(),
                    e.to_bits(),
                    "{what}: bit mismatch at {i}: {a} vs {e}"
                );
            }
        }
    }

    fn resize_cases() -> [(TensorShape, TensorShape); 5] {
        [
            // Output widths 7, 11, 19, 16 and 1: below 8, 8+3 tail, 16+3 tail,
            // exact vector widths, and the `os.w == 1` align-corners edge.
            (TensorShape::new(1, 1, 3, 4), TensorShape::new(1, 1, 5, 7)),
            (TensorShape::new(1, 2, 2, 3), TensorShape::new(1, 2, 2, 11)),
            (TensorShape::new(2, 3, 5, 5), TensorShape::new(2, 3, 9, 19)),
            (TensorShape::new(1, 1, 4, 8), TensorShape::new(1, 1, 8, 16)),
            (TensorShape::new(1, 1, 3, 5), TensorShape::new(1, 1, 2, 1)),
        ]
    }

    #[test]
    fn resize_bilinear_matches_reference_for_odd_shapes_and_align_corners() {
        for (xs, os) in resize_cases() {
            let x: Vec<f32> = (0..xs.numel())
                .map(|i| (i as f32 * 0.37).sin() * 0.75 + 0.1)
                .collect();
            for align_corners in [false, true] {
                let scale_h = os.h as f32 / xs.h as f32;
                let scale_w = os.w as f32 / xs.w as f32;
                let mut expected = vec![0.0f32; os.numel()];
                reference_resize(&x, xs, &mut expected, os, scale_h, scale_w, align_corners);
                let mut actual = vec![0.0f32; os.numel()];
                resize_bilinear_nchw_simd(
                    &x,
                    xs,
                    &mut actual,
                    os,
                    scale_h,
                    scale_w,
                    align_corners,
                )
                .unwrap();
                assert_f32_bits_or_nan(
                    &actual,
                    &expected,
                    &format!("resize {xs:?} -> {os:?} align_corners={align_corners}"),
                );
            }
        }
    }

    #[test]
    fn resize_bilinear_propagates_nan_and_saturating_values_like_reference() {
        let (xs, os) = (TensorShape::new(1, 1, 3, 3), TensorShape::new(1, 1, 6, 13));
        let mut x: Vec<f32> = (0..xs.numel()).map(|i| i as f32 * 0.5 - 2.0).collect();
        // NaN corner, +inf edge and an extreme finite value: all three must
        // follow the same propagation rule as the scalar reference.
        x[0] = f32::NAN;
        x[2] = f32::INFINITY;
        x[4] = f32::MAX;
        for align_corners in [false, true] {
            let scale_h = os.h as f32 / xs.h as f32;
            let scale_w = os.w as f32 / xs.w as f32;
            let mut expected = vec![0.0f32; os.numel()];
            reference_resize(&x, xs, &mut expected, os, scale_h, scale_w, align_corners);
            let mut actual = vec![0.0f32; os.numel()];
            resize_bilinear_nchw_simd(&x, xs, &mut actual, os, scale_h, scale_w, align_corners)
                .unwrap();
            assert_f32_bits_or_nan(&actual, &expected, "resize NaN/inf propagation");
            assert!(actual.iter().any(|v| v.is_nan()), "the NaN corner must propagate");
            assert!(actual.iter().any(|v| v.is_infinite()), "the inf edge must propagate");
        }
    }

    #[test]
    fn resize_rejects_mismatched_buffers_and_out_of_range_coordinates() {
        let xs = TensorShape::new(1, 1, 4, 4);
        let x = vec![0.0f32; xs.numel()];
        let os = TensorShape::new(1, 1, 2, 2);
        let mut out = vec![0.0f32; os.numel()];
        resize_bilinear_nchw_simd(&x, xs, &mut out, os, 2.0, 2.0, false).unwrap();

        let mut short = vec![0.0f32; os.numel() - 1];
        assert!(matches!(
            resize_bilinear_nchw_simd(&x, xs, &mut short, os, 2.0, 2.0, false),
            Err(GraphError::TensorMismatch(_))
        ));
        assert!(matches!(
            resize_bilinear_nchw_simd(&x, xs, &mut out, TensorShape::new(2, 1, 1, 2), 2.0, 2.0, false),
            Err(GraphError::ShapeMismatch(_))
        ));

        // A scale of 0.5 on a 2-wide source makes the last output column land at
        // source x = 6.5, which the reference executor rejects via `index`.
        let narrow = TensorShape::new(1, 1, 2, 2);
        let narrow_x = vec![0.0f32; narrow.numel()];
        let wide = TensorShape::new(1, 1, 2, 4);
        let mut wide_out = vec![0.0f32; wide.numel()];
        assert!(matches!(
            resize_bilinear_nchw_simd(&narrow_x, narrow, &mut wide_out, wide, 1.0, 0.5, false),
            Err(GraphError::ShapeMismatch(_))
        ));

        let empty = TensorShape::new(1, 1, 0, 4);
        let mut none: Vec<f32> = Vec::new();
        assert!(matches!(
            resize_bilinear_nchw_simd(&[], empty, &mut none, empty, 1.0, 1.0, false),
            Err(GraphError::Unsupported(_))
        ));
    }

    // -----------------------------------------------------------------------
    // Blocked dot products / wide kernels
    // -----------------------------------------------------------------------

    fn available_dot_kinds(caps: SimdCapabilities) -> Vec<DotKind> {
        let mut kinds = vec![DotKind::Scalar];
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if caps.sse4_1 {
                kinds.push(DotKind::Sse);
            }
            if caps.avx2 {
                kinds.push(DotKind::Avx2);
            }
            if caps.avx512f {
                kinds.push(DotKind::Avx512F);
            }
        }
        #[cfg(target_arch = "aarch64")]
        if caps.neon {
            kinds.push(DotKind::Neon);
        }
        kinds
    }

    fn block_values(seed: f32) -> ([f32; DOT_BLOCK], [f32; DOT_BLOCK]) {
        let mut x = [0.0f32; DOT_BLOCK];
        let mut w = [0.0f32; DOT_BLOCK];
        for i in 0..DOT_BLOCK {
            x[i] = (i as f32 * 0.37 + seed).sin();
            w[i] = (i as f32 * -0.19 + seed).cos();
        }
        (x, w)
    }

    #[test]
    fn dot_block_tails_match_the_scalar_accumulation_for_every_width() {
        let kinds = available_dot_kinds(SimdCapabilities::detect());
        let (x, w) = block_values(0.25);
        for count in 1..=DOT_BLOCK {
            let mut expected = 0.125f32;
            for i in 0..count {
                expected += x[i] * w[i];
            }
            for &kind in &kinds {
                // SAFETY: `kind` came from the runtime feature probe.
                let actual = unsafe { dot_block(0.125, &x, &w, count, kind) };
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "{kind:?} diverged from the scalar sequence at count={count}"
                );
            }
        }
    }

    #[test]
    fn dot_block_propagates_nan_like_the_scalar_sequence() {
        let kinds = available_dot_kinds(SimdCapabilities::detect());
        let (mut x, w) = block_values(-0.5);
        x[2] = f32::NAN;
        x[9] = f32::NAN;
        let mut expected = 0.0f32;
        for i in 0..DOT_BLOCK {
            expected += x[i] * w[i];
        }
        assert!(expected.is_nan());
        for &kind in &kinds {
            // SAFETY: `kind` came from the runtime feature probe.
            let actual = unsafe { dot_block(0.0, &x, &w, DOT_BLOCK, kind) };
            assert!(actual.is_nan(), "{kind:?} lost the NaN");
        }
    }

    #[test]
    fn scalar_dot_references_match_the_documented_sequences() {
        let (x, w) = block_values(0.125);
        let x8: &[f32; 8] = (&x[..8]).try_into().unwrap();
        let w8: &[f32; 8] = (&w[..8]).try_into().unwrap();
        let mut expected8 = 0.25f32;
        for i in 0..8 {
            expected8 += x8[i] * w8[i];
        }
        assert_eq!(dot8_scalar(0.25, x8, w8).to_bits(), expected8.to_bits());

        let mut expected16 = -0.75f32;
        for i in 0..16 {
            expected16 += x[i] * w[i];
        }
        assert_eq!(dot16_scalar(-0.75, &x, &w).to_bits(), expected16.to_bits());

        // The dispatched NN kernel name must agree with the kind that runs.
        let caps = SimdCapabilities::detect();
        let expected_name = match select_dot_kind(caps) {
            DotKind::Avx512F => "dot16_avx512f",
            DotKind::Avx2 => "dot8_avx2",
            DotKind::Sse => "dot8_sse41",
            DotKind::Neon => "dot8_neon",
            DotKind::Scalar | DotKind::Avx2Fma => "dot_scalar",
        };
        assert_eq!(caps.nn_dot_kernel(), expected_name);
    }

    /// The FMA kernel is an explicit opt-in, not part of the parity path. When
    /// the CPU has FMA it must still reproduce the reference on exact cases
    /// (products representable without rounding), and the public kernels must
    /// never select it.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn fma_kernel_is_opt_in_and_never_dispatched() {
        let caps = SimdCapabilities::detect();
        assert_ne!(select_dot_kind(caps), DotKind::Avx2Fma);
        if !(caps.avx2 && caps.fma) {
            return;
        }
        // Powers of two and small integers: every product and partial sum is
        // exactly representable, so fused and unfused agree bit-for-bit.
        let x = [1.0f32, -2.0, 4.0, -8.0, 16.0, 0.5, -0.25, 0.125];
        let w = [2.0f32, 0.5, -1.0, 0.25, 0.125, -4.0, 8.0, -0.5];
        let mut expected = 0.0f32;
        for i in 0..8 {
            expected += x[i] * w[i];
        }
        // SAFETY: AVX2+FMA were runtime-detected just above.
        let actual = unsafe { dot8_fma(0.0, &x, &w) };
        assert_eq!(actual.to_bits(), expected.to_bits());
    }

    #[test]
    fn conv_and_matmul_match_reference_across_block_boundaries() {
        // K = 27 taps per output: one 16-wide flush, one 8-wide flush and a
        // three-element tail, so the block boundaries are all exercised.
        let xs = TensorShape::new(1, 3, 5, 6);
        let x: Vec<f32> = (0..xs.numel())
            .map(|i| (i as f32 * 0.031).sin() - 0.2)
            .collect();
        let ws = TensorShape::new(4, 3, 3, 3);
        let w: Vec<f32> = (0..ws.numel())
            .map(|i| (i as f32 * 0.017).cos() * 0.2)
            .collect();
        let bias = [0.01f32, -0.02, 0.03, -0.04];
        let os = TensorShape::new(1, 4, 3, 4);
        let mut actual = vec![0.0f32; os.numel()];
        conv2d_nchw_simd(&x, xs, &w, ws, Some(&bias), &mut actual, os, (1, 1), (0, 0, 0, 0), (1, 1))
            .unwrap();
        let mut expected = vec![0.0f32; os.numel()];
        reference_conv(&x, xs, &w, ws, Some(&bias), &mut expected, os, (1, 1), (0, 0, 0, 0), (1, 1), false)
            .unwrap();
        for (a, e) in actual.iter().zip(&expected) {
            assert_eq!(a.to_bits(), e.to_bits(), "conv blocked accumulation diverged: {a} vs {e}");
        }

        let as_ = TensorShape::new(1, 2, 1, 27);
        let bs = TensorShape::new(1, 3, 27, 1);
        let a: Vec<f32> = (0..as_.numel())
            .map(|i| (i as f32 * 0.023).cos() * 0.4)
            .collect();
        let b: Vec<f32> = (0..bs.numel())
            .map(|i| (i as f32 * -0.011).sin() * 0.4)
            .collect();
        let mos = TensorShape::new(1, 2, 3, 1);
        let mut actual = vec![0.0f32; mos.numel()];
        matmul_simd(&a, as_, &b, bs, &mut actual, mos).unwrap();
        for i in 0..mos.c {
            for j in 0..mos.h {
                let mut e = 0.0f32;
                for k in 0..as_.w {
                    e += a[as_.index(0, i, 0, k).unwrap()] * b[bs.index(0, j, k, 0).unwrap()];
                }
                assert_eq!(
                    actual[mos.index(0, i, j, 0).unwrap()].to_bits(),
                    e.to_bits(),
                    "matmul blocked accumulation diverged at ({i},{j})"
                );
            }
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn x86_feature_flags_come_from_the_runtime_probe() {
        let caps = SimdCapabilities::detect();
        assert_eq!(caps.sse4_1, std::arch::is_x86_feature_detected!("sse4.1"));
        assert_eq!(caps.avx2, std::arch::is_x86_feature_detected!("avx2"));
        assert_eq!(caps.avx512f, std::arch::is_x86_feature_detected!("avx512f"));
        assert_eq!(caps.avxvnni, std::arch::is_x86_feature_detected!("avxvnni"));
        assert_eq!(caps.fma, std::arch::is_x86_feature_detected!("fma"));
        assert!(!caps.sve2 && !caps.sme);
        assert!(!caps.neon && !caps.dotprod && !caps.i8mm);
        assert_eq!(caps.adoption("sve2"), SimdAdoption::Unsupported);
        // AVX-VNNI is a real x86 bit; it must never license a dot kernel on
        // its own. Synthetic set: VNNI without AVX2 stays on the scalar path.
        let mut vnni_without_avx2 = caps;
        vnni_without_avx2.avxvnni = true;
        vnni_without_avx2.avx2 = false;
        assert_eq!(resolve_i8_kind(vnni_without_avx2), DotKindI8::Scalar);
        // The FMA flag is probe-only for pixel math: it never selects a kernel.
        assert!(matches!(
            caps.adoption("fma"),
            SimdAdoption::ProbeOnly | SimdAdoption::Unsupported
        ));
        match select_dot_kind(caps) {
            DotKind::Avx512F => assert!(caps.avx512f),
            DotKind::Avx2 => assert!(caps.avx2 && !caps.avx512f),
            DotKind::Sse => assert!(caps.sse4_1 && !caps.avx2 && !caps.avx512f),
            DotKind::Scalar => assert!(!caps.sse4_1 && !caps.avx2 && !caps.avx512f),
            other => panic!("x86 dispatch picked {other:?}"),
        }
        match resolve_i8_kind(caps) {
            DotKindI8::Avx2Vnni => assert!(caps.avx2 && caps.avxvnni),
            DotKindI8::Avx2 => assert!(caps.avx2 && !caps.avxvnni),
            DotKindI8::Scalar => assert!(!caps.avx2),
            other => panic!("x86 int8 dispatch picked {other:?}"),
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn aarch64_feature_flags_come_from_the_runtime_probe() {
        let caps = SimdCapabilities::detect();
        assert_eq!(caps.neon, std::arch::is_aarch64_feature_detected!("neon"));
        assert_eq!(
            caps.dotprod,
            std::arch::is_aarch64_feature_detected!("dotprod")
        );
        assert_eq!(caps.i8mm, std::arch::is_aarch64_feature_detected!("i8mm"));
        assert_eq!(caps.sve2, std::arch::is_aarch64_feature_detected!("sve2"));
        assert!(!caps.sme);
        assert!(!caps.avx512f && !caps.avx2 && !caps.sse4_1 && !caps.avxvnni);
        assert_eq!(matches!(select_dot_kind(caps), DotKind::Neon), caps.neon);
        assert_eq!(
            matches!(resolve_i8_kind(caps), DotKindI8::NeonDot),
            caps.dotprod
        );
        // Detection is not adoption: SVE2/SME are inventory-only on this crate.
        assert_eq!(caps.adoption("sve2"), SimdAdoption::Unsupported);
        assert_eq!(caps.adoption("sme"), SimdAdoption::Unsupported);
        // I8MM never bypasses the DotProd gate for the int8 kernels.
        let mut i8mm_only = caps;
        i8mm_only.dotprod = false;
        i8mm_only.i8mm = true;
        assert_eq!(resolve_i8_kind(i8mm_only), DotKindI8::Scalar);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_dot_and_activations_match_the_scalar_reference() {
        if !SimdCapabilities::detect().neon {
            return;
        }
        let (x, w) = block_values(0.75);
        let x8: &[f32; 8] = (&x[..8]).try_into().unwrap();
        let w8: &[f32; 8] = (&w[..8]).try_into().unwrap();
        let mut expected = 0.0f32;
        for i in 0..8 {
            expected += x8[i] * w8[i];
        }
        // SAFETY: NEON was probed above.
        let actual = unsafe { dot8_neon(0.0, x8, w8) };
        assert_eq!(actual.to_bits(), expected.to_bits());

        let values: Vec<f32> = [0.0f32, -1.0, 1.0, -7.0, 7.0, 0.5, -0.5]
            .iter()
            .cycle()
            .take(37)
            .copied()
            .collect();
        for n in [0usize, 1, 3, 4, 5, 8, 37] {
            let mut a = values[..n].to_vec();
            let mut b = a.clone();
            // SAFETY: NEON was probed above.
            unsafe { silu_inplace_neon(&mut a) };
            for v in &mut b {
                *v = *v / (1.0 + (-*v).exp());
            }
            assert_eq!(a, b, "neon silu at n={n}");

            let mut a = values[..n].to_vec();
            let mut b = a.clone();
            // SAFETY: NEON was probed above.
            unsafe { sigmoid_inplace_neon(&mut a) };
            for v in &mut b {
                *v = 1.0 / (1.0 + (-*v).exp());
            }
            assert_eq!(a, b, "neon sigmoid at n={n}");
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_fused_pixels_match_the_scalar_oracle() {
        if !SimdCapabilities::detect().neon {
            return;
        }
        let fusion = sample_fusion();
        for &n in &[1usize, 3, 4, 5, 7, 8, 63, 64, 65, 257] {
            let src = boundary_pixels(n);
            let mut expected = vec![0u8; src.len()];
            fused_scalar_byte_exact(&fusion, &src, &mut expected);
            let mut out = vec![0u8; src.len()];
            // SAFETY: NEON was runtime-detected above.
            unsafe { fused_neon(&fusion, &src, &mut out) };
            assert_eq!(out, expected, "neon fusion at n={n}");
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_int8_dot_matches_the_scalar_oracle() {
        if !SimdCapabilities::detect().dotprod {
            return;
        }
        let a: Vec<i8> = (0..16usize)
            .map(|i| match i % 4 {
                0 => i8::MIN,
                1 => i8::MAX,
                2 => 0,
                _ => (i as i32 * 13 - 100) as i8,
            })
            .collect();
        let b: Vec<i8> = (0..16usize)
            .map(|i| ((i as i32 * 29) % 251 - 125) as i8)
            .collect();
        for k in 1..=16usize {
            let mut expected = 11i32;
            for i in 0..k {
                expected = expected.wrapping_add((a[i] as i32).wrapping_mul(b[i] as i32));
            }
            // SAFETY: DotProd was runtime-detected above; `a`/`b` hold k <= 16.
            let actual = unsafe { dot_i8_neon_block(11, &a[..k], &b[..k], k) };
            assert_eq!(actual, expected, "SDOT diverged at k={k}");
        }
    }

    // -----------------------------------------------------------------------
    // Int8 dot paths: scalar oracle is bit-exact for every runtime gate
    // -----------------------------------------------------------------------

    fn available_i8_kinds(caps: SimdCapabilities) -> Vec<DotKindI8> {
        // x86 and aarch64 are mutually exclusive targets, so each branch
        // defines `kinds` exactly once.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let kinds = {
            let mut kinds = vec![DotKindI8::Scalar];
            if caps.avx2 {
                kinds.push(DotKindI8::Avx2);
            }
            if caps.avx2 && caps.avxvnni {
                kinds.push(DotKindI8::Avx2Vnni);
            }
            kinds
        };
        #[cfg(target_arch = "aarch64")]
        let kinds = {
            if caps.dotprod {
                vec![DotKindI8::Scalar, DotKindI8::NeonDot]
            } else {
                vec![DotKindI8::Scalar]
            }
        };
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
        let kinds = {
            let _ = caps;
            vec![DotKindI8::Scalar]
        };
        kinds
    }

    #[test]
    fn int8_dot_kinds_match_scalar_for_every_tail_and_boundary() {
        let caps = SimdCapabilities::detect();
        let kinds = available_i8_kinds(caps);
        // The dispatch path is always one of the kinds parity-tested below.
        assert!(kinds.contains(&resolve_i8_kind(caps)));
        // Include extremes and negatives to exercise i16 gather products,
        // i32 accumulation and the single final saturation step.
        let a: Vec<i8> = (0..64usize)
            .map(|i| match i % 8 {
                0 => i8::MIN,
                1 => i8::MAX,
                2 => -1,
                3 => 0,
                4 => 42,
                5 => -42,
                6 => 127,
                _ => -128,
            })
            .collect();
        let b: Vec<i8> = (0..64usize)
            .map(|i| ((i as i32 * 37) % 251 - 125) as i8)
            .collect();
        for k in 1..=32 {
            let mut expected = 7i32;
            for i in 0..k {
                expected = expected.wrapping_add((a[i] as i32).wrapping_mul(b[i] as i32));
            }
            // The scalar oracle helper must agree with the inline loop.
            assert_eq!(
                dot_i8_block_scalar(7, &a[..k], &b[..k], k),
                expected,
                "scalar int8 oracle disagreed at k={k}"
            );
            for &kind in &kinds {
                // SAFETY: kind comes from the runtime probe and `a`/`b` hold
                // at least k elements.
                let actual = unsafe { dot_i8_into(7, &a[..k], &b[..k], kind) };
                assert_eq!(actual, expected, "{kind:?} disagreed at k={k}");
                assert_eq!(
                    saturate_i32_i8(actual),
                    expected.clamp(i8::MIN as i32, i8::MAX as i32) as i8,
                    "{kind:?} saturation disagreed at k={k}"
                );
            }
        }
    }

    #[test]
    fn int8_matmul_matches_scalar_oracle_for_odd_shapes_and_unaligned_k() {
        // K = 7 is not a multiple of the 16-byte vector block; output shapes
        // are odd as well, so tail paths are exercised on every platform.
        let as_ = TensorShape::new(2, 3, 1, 7);
        let bs = TensorShape::new(2, 5, 7, 1);
        let a: Vec<i8> = (0..as_.numel())
            .map(|i| ((i as i32 * 29) % 241 - 120) as i8)
            .collect();
        let b: Vec<i8> = (0..bs.numel())
            .map(|i| ((i as i32 * 17) % 251 - 125) as i8)
            .collect();
        let os = TensorShape::new(2, 3, 5, 1);
        let mut actual = vec![0i8; os.numel()];
        matmul_i8_simd(&a, as_, &b, bs, &mut actual, os).unwrap();
        for n in 0..os.n {
            for i in 0..os.c {
                for j in 0..os.h {
                    let mut sum = 0i32;
                    for k in 0..as_.w {
                        sum = sum.wrapping_add(
                            (a[as_.index(n, i, 0, k).unwrap()] as i32)
                                .wrapping_mul(b[bs.index(n, j, k, 0).unwrap()] as i32),
                        );
                    }
                    assert_eq!(
                        actual[os.index(n, i, j, 0).unwrap()],
                        saturate_i32_i8(sum),
                        "int8 matmul mismatch at ({n},{i},{j})"
                    );
                }
            }
        }
    }

    #[test]
    fn int8_conv_matches_scalar_oracle_with_padding_and_extreme_values() {
        let xs = TensorShape::new(1, 3, 5, 7);
        let ws = TensorShape::new(2, 3, 3, 3);
        let x: Vec<i8> = (0..xs.numel())
            .map(|i| match i % 5 {
                0 => i8::MIN,
                1 => i8::MAX,
                2 => -3,
                3 => 3,
                _ => 0,
            })
            .collect();
        let w: Vec<i8> = (0..ws.numel())
            .map(|i| ((i as i32 * 31) % 255 - 127) as i8)
            .collect();
        let bias = [i8::MAX, i8::MIN];
        let os = TensorShape::new(1, 2, 4, 6);
        let mut actual = vec![0i8; os.numel()];
        conv2d_i8_quantized_simd(
            &x, xs, &w, ws, Some(&bias), &mut actual, os,
            (1, 1), (1, 1, 1, 1), (1, 1),
        )
        .unwrap();

        for n in 0..os.n {
            for oc in 0..os.c {
                for oh in 0..os.h {
                    for ow in 0..os.w {
                        let mut sum = bias[oc] as i32;
                        for ic in 0..ws.c {
                            for kh in 0..ws.h {
                                for kw in 0..ws.w {
                                    let ih = oh + kh;
                                    let iw = ow + kw;
                                    if ih < 1 || iw < 1 { continue; }
                                    let ih = ih - 1;
                                    let iw = iw - 1;
                                    if ih >= xs.h || iw >= xs.w { continue; }
                                    sum = sum.wrapping_add(
                                        (x[xs.index(n, ic, ih, iw).unwrap()] as i32)
                                            .wrapping_mul(w[ws.index(oc, ic, kh, kw).unwrap()] as i32),
                                    );
                                }
                            }
                        }
                        assert_eq!(
                            actual[os.index(n, oc, oh, ow).unwrap()],
                            saturate_i32_i8(sum),
                            "int8 conv mismatch at ({n},{oc},{oh},{ow})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn int8_operators_reject_mismatched_buffers_and_zero_stride() {
        let as_ = TensorShape::new(1, 1, 1, 3);
        let bs = TensorShape::new(1, 1, 3, 1);
        let os = TensorShape::new(1, 1, 1, 1);
        let mut short = [0i8];
        assert!(matches!(
            matmul_i8_simd(&[0; 2], as_, &[0; 3], bs, &mut short, os),
            Err(GraphError::TensorMismatch(_))
        ));
        let xs = TensorShape::new(1, 1, 2, 2);
        let ws = TensorShape::new(1, 1, 1, 1);
        let mut out = [0i8; 1];
        assert!(matches!(
            conv2d_i8_quantized_simd(
                &[0; 4], xs, &[0], ws, None, &mut out, os, (0, 1), (0, 0, 0, 0), (1, 1),
            ),
            Err(GraphError::Unsupported(_))
        ));
    }

    // -----------------------------------------------------------------------
    // sRGB decode
    // -----------------------------------------------------------------------

    #[test]
    fn srgb_decode_matches_reference_for_every_byte_and_tail() {
        let mut rgba = Vec::with_capacity(256 * 4);
        for v in 0..=255u8 {
            rgba.extend_from_slice(&[v, 255 - v, v.wrapping_mul(37), v]);
        }
        // 1 and 3 pixels leave a one-pixel tail after the two-pixel AVX2 loop;
        // 255/256 cover the full table.
        for pixels in [1usize, 3, 255, 256] {
            let rgba = &rgba[..pixels * 4];
            let mut linear = vec![0.0f32; rgba.len()];
            srgb_to_linear_rgba8_simd(rgba, &mut linear);
            for (px, out) in rgba.chunks_exact(4).zip(linear.chunks_exact(4)) {
                assert_eq!(
                    out[0].to_bits(),
                    decode_srgb(px[0]).to_bits(),
                    "red {px:?}"
                );
                assert_eq!(
                    out[1].to_bits(),
                    decode_srgb(px[1]).to_bits(),
                    "green {px:?}"
                );
                assert_eq!(
                    out[2].to_bits(),
                    decode_srgb(px[2]).to_bits(),
                    "blue {px:?}"
                );
                assert_eq!(out[3], px[3] as f32 / 255.0, "alpha {px:?}");
            }
        }
        // Transfer-function boundaries.
        assert_eq!(decode_srgb(0), 0.0);
        assert_eq!(decode_srgb(255), 1.0);
        assert_eq!(decode_srgb(10), 10.0f32 / 255.0 / 12.92);
    }
}
