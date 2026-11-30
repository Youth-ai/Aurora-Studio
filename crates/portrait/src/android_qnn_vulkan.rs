//! Android compute scheduling: Vulkan workgroup/tile selection by real device
//! features, the fused-pixel Vulkan shader sources, Qualcomm QAIRT/QNN HTP
//! dynamic loading with a context-binary cache, and ADPF thermal/memory
//! budgets plus the `PerformanceHint` session.
//!
//! # Scope and evidence
//!
//! Candidate selection, shader-variant selection, budget arithmetic, the QNN
//! context cache state machine and the ADPF hint-session bookkeeping are pure
//! Rust and run under `cargo test` on the Windows host. The dynamic QNN and
//! ADPF loaders are compiled only for Android; without a device they report
//! `QnnLoadState::Unavailable` / `PerformanceHintState::Unavailable` and never
//! claim NPU execution. Nothing in this module performs a photo/parity/
//! performance claim, and none of the embedded shader sources has been compiled
//! or run here.
//!
//! # Evidence ladder
//!
//! * `QnnDynamicLoader::load()` success means `dlopen` opened two shared
//!   objects. It is not NPU evidence.
//! * A cached or created context ([`QnnLoadState::ContextCached`]) is still not
//!   NPU evidence.
//! * Only [`QnnContextCache::npu_ready`] — a verified HTP partition *and* a
//!   [`QnnInferenceReceipt`] from real `QnnGraph_execute` calls — says a graph
//!   ran on the NPU. Byte parity remains a separate claim.
//! * For Vulkan, [`VulkanExecutionSession::state`] only reaches
//!   [`VulkanExecutionState::DispatchVerified`] after a
//!   [`VulkanDispatchReceipt`] recorded from a real `vkCmdDispatch` /
//!   `vkQueueSubmit` / fence cycle. A resolved symbol table plus a device and
//!   queue handle ([`VulkanExecutionState::DeviceReady`]) is still not a
//!   dispatch, and [`require_vulkan_execution_evidence`] refuses the claim in
//!   both modes until the receipt verifies.
//! * The Vulkan object flow is checked stage by stage before the native side
//!   calls the driver: [`VulkanPipelinePlan`] (pipeline layout, descriptor set
//!   layout, specialisation constants), [`VulkanCommandRecorder`]
//!   (`vkBeginCommandBuffer` .. `vkCmdDispatch` .. `vkEndCommandBuffer`) and
//!   [`VulkanFenceCycle`] (`vkQueueSubmit` / `vkWaitForFences`). The native
//!   executor returns the array described by [`VULKAN_NATIVE_RECEIPT_SLOTS`],
//!   which [`VulkanExecutionSession::record_native_dispatch`] converts into the
//!   same verified receipt.
//! * [`validate_vulkan_candidate`] refuses a candidate whose `workgroup_x` is
//!   not a multiple of the reported wavefront or whose `tile_rows` violates the
//!   architecture's quantum, so an Adreno 64-wide wave, a Mali 32-wide warp and
//!   an Immortalis/Valhall part each only receive shapes they can run.
//! * For QNN, [`QnnHtpSession`] requires the ordered
//!   [`QnnContextStep`] construction log to reach `GraphFinalized`, a
//!   [`QnnModelGraph`] whose quantisation and calibration check out, and
//!   [`QnnExecutionLog`] entries from real `QnnGraph_execute` calls before
//!   [`QnnHtpSession::npu_ready`] can be true. An execute is only counted when
//!   the output byte count was read back from the native output tensor, not
//!   when the caller merely asserted the planned size.
//!
//! # Strict independence
//!
//! This file is Android-only. HarmonyOS code lives in
//! [`crate::harmony_ohos`] and must not use any symbol from here.

use std::fmt;
use std::path::PathBuf;

use crate::autotune::{
    CandidateSpec, ExecutionMode, ParamBound, ResourceBudget, VerificationStatus,
};
use crate::device::{Backend, DeviceProbe, Precision};

// ---------------------------------------------------------------------------
// GPU architecture table
// ---------------------------------------------------------------------------

/// Mobile GPU architecture families. The name is a hint for telemetry only;
/// the actual dispatch decision always uses reported Vulkan features.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AndroidGpuArchitecture {
    /// Qualcomm Adreno 6xx/7xx (Vulkan compute, subgroup + FP16 storage).
    Adreno,
    /// ARM Mali-Gxx (Midgard/Bifrost/Valhall), no guaranteed subgroup FP16.
    Mali,
    /// ARM Immortalis-Gxx (Valhall, hardware ray tracing tier).
    Immortalis,
    /// Samsung Xclipse (RDNA-based, wavefront 32/64 semantics).
    Xclipse,
    /// Unknown or caller-declared generic Vulkan device.
    Generic,
}

impl AndroidGpuArchitecture {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Adreno => "adreno",
            Self::Mali => "mali",
            Self::Immortalis => "immortalis",
            Self::Xclipse => "xclipse",
            Self::Generic => "generic",
        }
    }

    /// Best-effort classification from `VkPhysicalDeviceProperties`. A device
    /// name alone never enables a candidate; [`VulkanDeviceFeatures`] gates it.
    pub fn from_device_name(name: &str) -> Self {
        let lower = name.to_ascii_lowercase();
        if lower.contains("adreno") {
            Self::Adreno
        } else if lower.contains("immortalis") {
            Self::Immortalis
        } else if lower.contains("mali") {
            Self::Mali
        } else if lower.contains("xclipse") {
            Self::Xclipse
        } else {
            Self::Generic
        }
    }

    /// Preferred subgroup width hint. Real width comes from the device.
    pub const fn preferred_subgroup_hint(self) -> u32 {
        match self {
            Self::Adreno | Self::Xclipse => 64,
            Self::Mali | Self::Immortalis => 32,
            Self::Generic => 32,
        }
    }
}

impl fmt::Display for AndroidGpuArchitecture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Best-effort SoC family label, for telemetry and for the device-list that a
/// host UI shows. It is **never** an input to a dispatch decision: the same
/// family ships several GPU generations (Snapdragon 8 Gen 1 vs 8 Gen 3, Tensor
/// G1 PowerVR vs G3 Mali) and two units of one model can still report different
/// Vulkan features after a driver update.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AndroidSocFamily {
    Snapdragon,
    MediaTek,
    Exynos,
    Tensor,
    Unknown,
}

impl AndroidSocFamily {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Snapdragon => "snapdragon",
            Self::MediaTek => "mediatek",
            Self::Exynos => "exynos",
            Self::Tensor => "tensor",
            Self::Unknown => "unknown",
        }
    }

    /// Classify `ro.soc.manufacturer` / `ro.board.platform` / `Build.SOC_MODEL`.
    /// Only a label: [`select_vulkan_shader`] ignores it.
    pub fn from_soc_name(name: &str) -> Self {
        let lower = name.to_ascii_lowercase();
        if lower.contains("qcom")
            || lower.contains("qualcomm")
            || lower.contains("snapdragon")
            || lower.contains("kalama")
            || lower.contains("crow")
            || lower.contains("pineapple")
            || lower.starts_with("sm8")
            || lower.starts_with("sm7")
            || lower.starts_with("sm6")
            || lower.starts_with("msm")
            || lower.starts_with("qcs")
            || lower.starts_with("qcm")
        {
            Self::Snapdragon
        } else if lower.contains("mediatek")
            || lower.contains("dimensity")
            || lower.contains("helio")
            || lower.starts_with("mt6")
            || lower.starts_with("mt8")
            || lower.starts_with("mt9")
        {
            Self::MediaTek
        } else if lower.contains("samsung")
            || lower.contains("exynos")
            || lower.starts_with("s5e")
            || lower.starts_with("erd")
        {
            Self::Exynos
        } else if lower.contains("google")
            || lower.contains("tensor")
            || lower.contains("zumapro")
            || lower.starts_with("gs1")
            || lower.starts_with("gs2")
            || lower.starts_with("gs3")
            || lower.starts_with("zuma")
            || lower.starts_with("ripcurrent")
            || lower.starts_with("laguna")
        {
            Self::Tensor
        } else {
            Self::Unknown
        }
    }

    /// GPU families this SoC family *may* ship. Used only to sanity-check a
    /// probe report; a mismatch is a reason to re-probe, not to dispatch.
    pub const fn hint_architectures(self) -> &'static [AndroidGpuArchitecture] {
        match self {
            Self::Snapdragon => &[AndroidGpuArchitecture::Adreno],
            Self::MediaTek => &[
                AndroidGpuArchitecture::Mali,
                AndroidGpuArchitecture::Immortalis,
            ],
            Self::Exynos => &[
                AndroidGpuArchitecture::Xclipse,
                AndroidGpuArchitecture::Mali,
            ],
            // Tensor G1/G2 used PowerVR (reported as Generic), G3+ uses Mali.
            Self::Tensor => &[
                AndroidGpuArchitecture::Mali,
                AndroidGpuArchitecture::Immortalis,
                AndroidGpuArchitecture::Generic,
            ],
            Self::Unknown => &[
                AndroidGpuArchitecture::Adreno,
                AndroidGpuArchitecture::Mali,
                AndroidGpuArchitecture::Immortalis,
                AndroidGpuArchitecture::Xclipse,
                AndroidGpuArchitecture::Generic,
            ],
        }
    }
}

impl fmt::Display for AndroidSocFamily {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Caller-reported `VkPhysicalDevice` facts. Constructed by the Android Vulkan
/// adapter; no inference from OS/SoC name is performed here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanDeviceFeatures {
    pub architecture: AndroidGpuArchitecture,
    pub device_name: String,
    pub driver_version: u32,
    pub api_version: u32,
    pub driver_ready: bool,
    pub kernel_compiled: bool,
    /// `VK_KHR_subgroup` / Vulkan 1.1 core subgroup support.
    pub supports_subgroup: bool,
    /// `subgroup_size` from `vkGetPhysicalDeviceProperties2KHR`.
    pub subgroup_size: u32,
    /// `VK_KHR_16bit_storage` with storage image/buffer FP16 support.
    pub supports_fp16_storage: bool,
    /// `shaderInt16` / `VK_KHR_shader_float16_int8` for arithmetic.
    pub supports_fp16_arithmetic: bool,
    pub max_shared_mem_bytes: u32,
    pub max_workgroup_invocations: u32,
    pub max_image_dimension: u32,
}

impl VulkanDeviceFeatures {
    /// Synthetic feature set for host-side tests. Never use as a device claim.
    pub fn synthetic(architecture: AndroidGpuArchitecture) -> Self {
        Self {
            architecture,
            device_name: format!("synthetic-{architecture}"),
            driver_version: 0,
            api_version: 0,
            driver_ready: true,
            kernel_compiled: true,
            supports_subgroup: true,
            subgroup_size: architecture.preferred_subgroup_hint(),
            supports_fp16_storage: true,
            supports_fp16_arithmetic: true,
            max_shared_mem_bytes: 32 * 1024,
            max_workgroup_invocations: 256,
            max_image_dimension: 8192,
        }
    }

    pub fn to_device_probe(&self) -> DeviceProbe {
        DeviceProbe {
            backend: Backend::Vulkan,
            driver_ready: self.driver_ready,
            kernel_compiled: self.kernel_compiled,
            fp32: true,
            fp16: self.supports_fp16_storage && self.supports_fp16_arithmetic,
            max_width: self.max_image_dimension,
            max_height: self.max_image_dimension,
        }
    }
}

// ---------------------------------------------------------------------------
// Fused-pixel shader sources and feature-driven variant selection
// ---------------------------------------------------------------------------

/// 64-wide Adreno source (`VK_KHR_subgroup`, optional `VK_KHR_16bit_storage`).
pub const PIXEL_FUSION_ADRENO_COMP: &str =
    include_str!("../native/vulkan/pixel_fusion_adreno.comp");

/// 32-wide source for Mali / Immortalis / Xclipse / Tensor / generic Vulkan.
pub const PIXEL_FUSION_MALI_COMP: &str =
    include_str!("../native/vulkan/pixel_fusion_mali.comp");

/// Deepest descriptor chain either shader can hold.
pub const PIXEL_FUSION_MAX_OPS: usize = 16;
/// Bytes per `PixelFusionOp` (`int kind, int arg0, int arg1, float p0, float p1`).
pub const PIXEL_FUSION_OP_BYTES: usize = 20;
/// Offset of `ops[0]` inside `PixelFusionUniforms`.
pub const PIXEL_FUSION_OPS_OFFSET: usize = 16;
/// std430 size of `PixelFusionUniforms`; the CUDA/Metal/HIP ABI is the same.
pub const PIXEL_FUSION_UNIFORMS_BYTES: usize =
    PIXEL_FUSION_OPS_OFFSET + PIXEL_FUSION_MAX_OPS * PIXEL_FUSION_OP_BYTES;

/// The four `PixelFusionUniforms` scalars that precede the descriptor array.
///
/// The Vulkan shaders bind the whole block as a std430 storage buffer because a
/// std140 uniform buffer would round every 20-byte `PixelFusionOp` up to a
/// 32-byte stride (576 bytes), which is not the shared ABI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelFusionHeader {
    pub width: i32,
    pub height: i32,
    pub op_count: i32,
    /// Pixels per invocation: 1, 2, 3 or 4.
    pub vec_load: i32,
}

impl PixelFusionHeader {
    pub const BYTES: usize = 16;

    pub fn to_bytes(self) -> [u8; Self::BYTES] {
        let mut out = [0u8; Self::BYTES];
        out[0..4].copy_from_slice(&self.width.to_le_bytes());
        out[4..8].copy_from_slice(&self.height.to_le_bytes());
        out[8..12].copy_from_slice(&self.op_count.to_le_bytes());
        out[12..16].copy_from_slice(&self.vec_load.to_le_bytes());
        out
    }

    /// Full 336-byte block for a header-only upload. The descriptor tail stays
    /// zero, which decodes as `PF_BRIGHTNESS` with `p0 == 0`; with
    /// `op_count == 0` it is never read.
    pub fn encode(self) -> [u8; PIXEL_FUSION_UNIFORMS_BYTES] {
        let mut out = [0u8; PIXEL_FUSION_UNIFORMS_BYTES];
        out[..Self::BYTES].copy_from_slice(&self.to_bytes());
        out
    }
}

/// Which embedded shader source a device gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AndroidShaderVariant {
    /// Adreno with a 64-wide wavefront and `VK_KHR_subgroup`.
    AdrenoSubgroup64,
    /// 32-wide fp32 source without any subgroup assumption.
    Wave32Fp32,
}

impl AndroidShaderVariant {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AdrenoSubgroup64 => "adreno-subgroup64",
            Self::Wave32Fp32 => "wave32-fp32",
        }
    }

    /// Must equal the shader's `layout(local_size_x = ...)`.
    pub const fn local_size_x(self) -> u32 {
        match self {
            Self::AdrenoSubgroup64 => 64,
            Self::Wave32Fp32 => 32,
        }
    }
}

impl fmt::Display for AndroidShaderVariant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

static SHADER_DEFINES_NONE: &[&str] = &[];
static SHADER_DEFINES_FP16_TABLES: &[&str] = &["AURORA_PF_FP16"];

/// One buildable shader variant: source text plus the preprocessor defines the
/// host must pass. `defines` is exactly the set of `AURORA_PF_*` guards that
/// appear in `source`, so a source edit that adds a guard without a selector
/// change fails the module tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AndroidShaderProgram {
    pub variant: AndroidShaderVariant,
    pub source: &'static str,
    pub defines: &'static [&'static str],
    pub local_size_x: u32,
    /// The pipeline binds the half-precision LUT3D shadow at binding 4 and
    /// encodes `arg0` as an f16 element index.
    pub uses_fp16_lut_tables: bool,
}

impl AndroidShaderProgram {
    pub fn has_define(&self, name: &str) -> bool {
        self.defines.contains(&name)
    }
}

/// Pick the shader source from *reported features*.
///
/// `fp16_lut_tables` asks for the half-precision LUT3D shadow. It is refused
/// rather than silently downgraded when the device or the chosen source cannot
/// provide it, because a host that uploads an f32 table into an f16 pipeline (or
/// the other way round) would produce wrong pixels instead of a clean failure.
pub fn select_vulkan_shader(
    features: &VulkanDeviceFeatures,
    fp16_lut_tables: bool,
) -> Result<AndroidShaderProgram, &'static str> {
    if !features.driver_ready {
        return Err("vulkan driver not ready");
    }
    if !features.kernel_compiled {
        return Err("fused pixel shader not compiled");
    }

    // The Adreno source is only legal on a real 64-wide subgroup with room for
    // a 64-invocation workgroup. The device name is not consulted.
    let adreno_wave64 = features.architecture == AndroidGpuArchitecture::Adreno
        && features.supports_subgroup
        && features.subgroup_size == 64
        && features.max_workgroup_invocations >= 64;
    let variant = if adreno_wave64 {
        AndroidShaderVariant::AdrenoSubgroup64
    } else {
        AndroidShaderVariant::Wave32Fp32
    };
    let local_size_x = variant.local_size_x();
    if features.max_workgroup_invocations < local_size_x {
        return Err("vulkan workgroup limit is smaller than the shader local_size_x");
    }

    if fp16_lut_tables {
        if variant != AndroidShaderVariant::AdrenoSubgroup64 {
            return Err("FP16 LUT tables are only available on the Adreno subgroup-64 shader");
        }
        if !features.supports_fp16_storage {
            return Err("FP16 LUT tables need VK_KHR_16bit_storage");
        }
        if !features.supports_fp16_arithmetic {
            return Err("FP16 LUT tables need VK_KHR_shader_float16_int8");
        }
    }

    let (source, defines, uses_fp16) = match (variant, fp16_lut_tables) {
        (AndroidShaderVariant::AdrenoSubgroup64, true) => (
            PIXEL_FUSION_ADRENO_COMP,
            SHADER_DEFINES_FP16_TABLES,
            true,
        ),
        (AndroidShaderVariant::AdrenoSubgroup64, false) => {
            (PIXEL_FUSION_ADRENO_COMP, SHADER_DEFINES_NONE, false)
        }
        (AndroidShaderVariant::Wave32Fp32, _) => {
            (PIXEL_FUSION_MALI_COMP, SHADER_DEFINES_NONE, false)
        }
    };

    Ok(AndroidShaderProgram {
        variant,
        source,
        defines,
        local_size_x,
        uses_fp16_lut_tables: uses_fp16,
    })
}

/// Concrete candidate produced by the feature-driven scheduling table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanCandidate {
    pub spec: CandidateSpec,
    /// Chosen `workgroup_x`; a divisor of the subgroup/wavefront hint.
    pub workgroup_x: u32,
    /// Rows per tiled dispatch, derived from available shared memory.
    pub tile_rows: u32,
    /// Fused pixel pipeline precision.
    pub precision: Precision,
    /// Human-readable reason for audit logs.
    pub reason: String,
}

/// Declared `workgroup_x` values. A candidate may only carry a width from this
/// list, because it is also the set AutoTune is allowed to search.
pub const FUSION_WORKGROUPS: [u32; 4] = [32, 64, 128, 256];

const FUSION_PARAMS: &[ParamBound] = &[
    ParamBound::DiscreteU32 {
        name: "workgroup_x",
        values: &[32, 64, 128, 256],
    },
    ParamBound::U32Range {
        name: "tile_rows",
        min: 4,
        max: 64,
        step: 4,
    },
];

fn candidate_spec(
    id: &'static str,
    precision: Precision,
    max_shared_mem_bytes: u32,
    max_threads_per_group: u32,
) -> CandidateSpec {
    CandidateSpec {
        id,
        algorithm_id: "pixel_stage_fusion",
        backend: Backend::Vulkan,
        kernel_entry: "aurora_fused_rgba8",
        precision,
        params: FUSION_PARAMS,
        max_shared_mem_bytes,
        max_threads_per_group,
        // Feature selection is implemented; device execution is not verified.
        status: VerificationStatus::Implemented,
    }
}

fn choose_workgroup(features: &VulkanDeviceFeatures) -> (u32, &'static str) {
    let hint = if features.supports_subgroup && features.subgroup_size >= 16 {
        features.subgroup_size.clamp(16, 256)
    } else {
        features.architecture.preferred_subgroup_hint().clamp(16, 256)
    };
    let workgroup = if features.max_workgroup_invocations < hint {
        features.max_workgroup_invocations.max(16)
    } else {
        hint
    };
    let workgroup = workgroup.min(256);
    let rounded = match workgroup {
        0..=32 => 32,
        33..=64 => 64,
        65..=128 => 128,
        _ => 256,
    };
    let reason = if features.supports_subgroup {
        "subgroup_size"
    } else {
        "architecture_hint_without_subgroup"
    };
    (rounded, reason)
}

fn choose_tile_rows(features: &VulkanDeviceFeatures) -> (u32, &'static str) {
    // RGBA8 tile: width * rows * 4 bytes in + out. Assume a conservative
    // 64-pixel row at 8 bytes/pixel for the staging estimate.
    let per_row = 64u32 * 8;
    let rows = (features.max_shared_mem_bytes / 2 / per_row).clamp(4, 64);
    let rows = (rows / 4) * 4;
    let reason = if features.max_shared_mem_bytes >= 16 * 1024 {
        "fp16_storage_tile"
    } else {
        "bounded_shared_memory_tile"
    };
    (rows.max(4), reason)
}

/// Select a Vulkan fused-pixel candidate from *reported device features*.
///
/// A name like "Adreno 740" is never sufficient: if `driver_ready`,
/// `kernel_compiled`, subgroup or shared-memory values are absent, the caller
/// receives a CPU-only status and must not dispatch.
pub fn select_vulkan_candidate(features: &VulkanDeviceFeatures) -> Result<VulkanCandidate, &'static str> {
    if !features.driver_ready {
        return Err("vulkan driver not ready");
    }
    if !features.kernel_compiled {
        return Err("fused pixel kernel not compiled");
    }
    if features.max_shared_mem_bytes < 1024 || features.max_workgroup_invocations < 16 {
        return Err("vulkan device shared memory/workgroup limits too small");
    }
    if features.supports_fp16_storage && !features.supports_fp16_arithmetic {
        return Err("FP16 storage without FP16 arithmetic cannot run fused kernels");
    }

    let (workgroup_x, wg_reason) = choose_workgroup(features);
    let (tile_rows, tile_reason) = choose_tile_rows(features);
    let use_fp16 = features.supports_fp16_storage && features.supports_fp16_arithmetic;
    let precision = if use_fp16 {
        Precision::Fp16
    } else {
        Precision::Fp32
    };
    let shared_needed = tile_rows * 64 * 8;
    let id = match (features.architecture, use_fp16) {
        (AndroidGpuArchitecture::Adreno, true) => "adreno-fp16-subgroup-fusion",
        (AndroidGpuArchitecture::Mali, false) => "mali-fp32-tile-fusion",
        (AndroidGpuArchitecture::Mali, true) => "mali-fp16-tile-fusion",
        (AndroidGpuArchitecture::Immortalis, true) => "immortalis-fp16-subgroup-fusion",
        (AndroidGpuArchitecture::Xclipse, true) => "xclipse-fp16-wave64-fusion",
        (AndroidGpuArchitecture::Xclipse, false) => "xclipse-fp32-wave64-fusion",
        (AndroidGpuArchitecture::Adreno, false) => "adreno-fp32-fusion",
        (AndroidGpuArchitecture::Immortalis, false) => "immortalis-fp32-fusion",
        (AndroidGpuArchitecture::Generic, true) => "vulkan-fp16-generic-fusion",
        (AndroidGpuArchitecture::Generic, false) => "vulkan-fp32-generic-fusion",
    };
    let spec = candidate_spec(id, precision, shared_needed, workgroup_x);
    Ok(VulkanCandidate {
        spec,
        workgroup_x,
        tile_rows,
        precision,
        reason: format!(
            "{}:{}:{}:{}x{}",
            features.architecture,
            wg_reason,
            tile_reason,
            workgroup_x,
            tile_rows
        ),
    })
}

/// Reject a candidate that exceeds the ADPF-adjusted mobile resource budget.
pub fn candidate_fits(candidate: &VulkanCandidate, budget: &ResourceBudget) -> bool {
    candidate.spec.fits_budget(budget)
}

// ---------------------------------------------------------------------------
// ADPF thermal / performance hint budget
// ---------------------------------------------------------------------------

/// `AThermalStatus` values from `android/thermal.h` (API 29+).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(i32)]
pub enum AdpfThermalStatus {
    Green = 0,
    Yellow = 1,
    Red = 2,
    Grey = 3,
    Emergency = 4,
    Shutdown = 5,
    Critical = 6,
    Error = 7,
}

impl AdpfThermalStatus {
    pub const fn from_i32(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Green),
            1 => Some(Self::Yellow),
            2 => Some(Self::Red),
            3 => Some(Self::Grey),
            4 => Some(Self::Emergency),
            5 => Some(Self::Shutdown),
            6 => Some(Self::Critical),
            7 => Some(Self::Error),
            _ => None,
        }
    }
}

/// Which ADPF hint the native bridge should report for the current frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdpfHint {
    None,
    Start,
    Bind,
    Stop,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdpfBudget {
    pub thermal_status: AdpfThermalStatus,
    /// Estimated available headroom in 0..100 from `ATrace_getThermalHeadroom`.
    pub thermal_headroom_pct: u32,
    /// Fraction of the mobile budget retained for the fused pipeline.
    pub budget_pct: u32,
    pub max_concurrent_dispatches: u32,
    pub hint: AdpfHint,
}

impl AdpfBudget {
    /// Combine `AThermalStatus` with headroom and an optional `onBattery`
    /// signal. All arithmetic saturates; no device state is inferred here.
    pub fn compute(
        thermal_status: AdpfThermalStatus,
        thermal_headroom: f32,
        low_memory: bool,
    ) -> Self {
        let headroom_pct = if thermal_headroom.is_finite() {
            (thermal_headroom.clamp(0.0, 1.0) * 100.0).round() as u32
        } else {
            0
        };
        let status_pct = match thermal_status {
            AdpfThermalStatus::Green | AdpfThermalStatus::Grey => 100u32,
            AdpfThermalStatus::Yellow => 75,
            AdpfThermalStatus::Red => 45,
            AdpfThermalStatus::Emergency | AdpfThermalStatus::Critical => 15,
            AdpfThermalStatus::Shutdown | AdpfThermalStatus::Error => 0,
        };
        let mut budget_pct = status_pct.min(100 - (100u32.saturating_sub(headroom_pct)) / 2);
        if low_memory {
            budget_pct = budget_pct.min(25);
        }
        Self::finish(thermal_status, headroom_pct, budget_pct)
    }

    /// Like [`AdpfBudget::compute`], but folds in the foreground
    /// `ComponentCallbacks2.onTrimMemory` pressure. Pressure can only shrink the
    /// budget, never widen it.
    pub fn compute_with_pressure(
        thermal_status: AdpfThermalStatus,
        thermal_headroom: f32,
        pressure: AndroidMemoryPressure,
    ) -> Self {
        let base = Self::compute(
            thermal_status,
            thermal_headroom,
            pressure >= AndroidMemoryPressure::Low,
        );
        let budget_pct = base.budget_pct.min(pressure.scale_pct());
        Self::finish(thermal_status, base.thermal_headroom_pct, budget_pct)
    }

    /// Derive dispatch limit and hint from a final percentage. Saturating, and
    /// the single place where `budget_pct` maps to `max_concurrent_dispatches`.
    fn finish(thermal_status: AdpfThermalStatus, headroom_pct: u32, budget_pct: u32) -> Self {
        let budget_pct = budget_pct.min(100);
        let dispatches = if budget_pct >= 75 {
            2
        } else if budget_pct >= 45 {
            1
        } else {
            0
        };
        let hint = if budget_pct == 0 {
            AdpfHint::Stop
        } else if budget_pct < 45 {
            AdpfHint::Bind
        } else if budget_pct >= 75 {
            AdpfHint::Start
        } else {
            AdpfHint::None
        };
        Self {
            thermal_status,
            thermal_headroom_pct: headroom_pct,
            budget_pct,
            max_concurrent_dispatches: dispatches,
            hint,
        }
    }

    /// Apply this ADPF budget to a conservative mobile `ResourceBudget`.
    pub fn apply(&self, base: ResourceBudget, mode: ExecutionMode) -> Result<ResourceBudget, &'static str> {
        if self.max_concurrent_dispatches == 0 {
            if mode == ExecutionMode::Strict {
                return Err("ADPF thermal/memory budget exhausted under Strict mode");
            }
            return Ok(ResourceBudget {
                max_concurrent_dispatches: 1,
                ..base
            });
        }
        let pct = self.budget_pct as u64;
        Ok(ResourceBudget {
            max_vram_bytes: base.max_vram_bytes * pct / 100,
            max_staging_bytes: base.max_staging_bytes * pct / 100,
            max_shared_mem_bytes: base.max_shared_mem_bytes,
            max_threads_per_group: base.max_threads_per_group,
            max_concurrent_dispatches: base
                .max_concurrent_dispatches
                .min(self.max_concurrent_dispatches),
        })
    }
}

// ---------------------------------------------------------------------------
// Runtime ADPF loop: thermal + memory + measured frame time -> preview shape
// ---------------------------------------------------------------------------

/// Foreground memory pressure from `ComponentCallbacks2.onTrimMemory`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AndroidMemoryPressure {
    /// Below `TRIM_MEMORY_RUNNING_MODERATE`.
    Normal,
    /// `TRIM_MEMORY_RUNNING_MODERATE` (5).
    Moderate,
    /// `TRIM_MEMORY_RUNNING_LOW` (10).
    Low,
    /// `TRIM_MEMORY_RUNNING_CRITICAL` (15) and `TRIM_MEMORY_COMPLETE` (80).
    Critical,
}

impl AndroidMemoryPressure {
    pub const fn from_trim_level(level: i32) -> Self {
        if level >= 15 {
            Self::Critical
        } else if level >= 10 {
            Self::Low
        } else if level >= 5 {
            Self::Moderate
        } else {
            Self::Normal
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Moderate => "moderate",
            Self::Low => "low",
            Self::Critical => "critical",
        }
    }

    /// Fraction of the nominal preview budget this pressure level allows.
    pub const fn scale_pct(self) -> u32 {
        match self {
            Self::Normal => 100,
            Self::Moderate => 70,
            Self::Low => 40,
            Self::Critical => 15,
        }
    }
}

impl fmt::Display for AndroidMemoryPressure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The preview shape a caller may actually dispatch this frame.
///
/// `workgroup_x` always equals the compiled shader's `local_size_x`; the static
/// candidate table derives its width from the subgroup hint and can disagree,
/// which [`AdpfThermalBudget::plan`] reports through `workgroup_adjusted`
/// instead of dispatching a width the pipeline was not built for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreviewDispatchPlan {
    pub workgroup_x: u32,
    pub tile_rows: u32,
    pub concurrent_dispatches: u32,
    pub budget_pct: u32,
    pub hint: AdpfHint,
    pub thermal_status: AdpfThermalStatus,
    pub memory_pressure: AndroidMemoryPressure,
    pub workgroup_adjusted: bool,
}

impl PreviewDispatchPlan {
    /// `false` means the caller must not submit this frame (thermal or memory
    /// budget exhausted); it is never a silent no-op.
    pub const fn can_dispatch(&self) -> bool {
        self.concurrent_dispatches > 0 && self.tile_rows > 0
    }
}

/// Dynamic ADPF budget for the fused preview.
///
/// Three live signals contract the tile and the concurrency:
///
/// * `AThermalStatus` plus `ATrace_getThermalHeadroom`,
/// * foreground memory pressure,
/// * measured frame work time against the ADPF session target.
///
/// It can only shrink the static candidate. Recovery is deliberately slower
/// than contraction (four good frames per step back) so a preview does not
/// oscillate between two shapes on a device sitting at its thermal limit.
#[derive(Clone, Debug)]
pub struct AdpfThermalBudget {
    base: ResourceBudget,
    thermal_status: AdpfThermalStatus,
    thermal_headroom: f32,
    memory_pressure: AndroidMemoryPressure,
    target_frame_ns: u64,
    frame_work_ns: u64,
    frame_samples: u64,
    overrun_streak: u32,
    recovery_streak: u32,
    contraction_step: u32,
}

impl AdpfThermalBudget {
    /// Consecutive over-target frames before one contraction step.
    pub const OVERRUN_STREAK_TO_CONTRACT: u32 = 2;
    /// Consecutive good frames before one recovery step.
    pub const GOOD_STREAK_TO_RECOVER: u32 = 4;
    /// A frame counts as an overrun above `target * OVERRUN_PCT / 100`.
    pub const OVERRUN_PCT: u64 = 125;
    /// Largest contraction step; the percentage bottoms out at 25.
    pub const MAX_CONTRACTION_STEP: u32 = 3;

    pub fn new(base: ResourceBudget, target_frame_ns: u64) -> Self {
        Self {
            base,
            thermal_status: AdpfThermalStatus::Green,
            thermal_headroom: 1.0,
            memory_pressure: AndroidMemoryPressure::Normal,
            target_frame_ns: target_frame_ns.max(1),
            frame_work_ns: 0,
            frame_samples: 0,
            overrun_streak: 0,
            recovery_streak: 0,
            contraction_step: 0,
        }
    }

    pub fn set_thermal_status(&mut self, status: AdpfThermalStatus) {
        self.thermal_status = status;
    }

    pub fn set_headroom(&mut self, headroom: f32) {
        self.thermal_headroom = headroom;
    }

    pub fn set_memory_pressure(&mut self, pressure: AndroidMemoryPressure) {
        self.memory_pressure = pressure;
    }

    pub fn target_frame_ns(&self) -> u64 {
        self.target_frame_ns
    }

    /// EWMA of the measured frame work time; `0` until the first frame.
    pub fn measured_frame_ns(&self) -> u64 {
        self.frame_work_ns
    }

    pub fn frame_samples(&self) -> u64 {
        self.frame_samples
    }

    pub fn contraction_step(&self) -> u32 {
        self.contraction_step
    }

    pub fn base_budget(&self) -> ResourceBudget {
        self.base
    }

    /// Instantaneous thermal + memory budget, ignoring frame-time history.
    pub fn budget(&self) -> AdpfBudget {
        AdpfBudget::compute_with_pressure(
            self.thermal_status,
            self.thermal_headroom,
            self.memory_pressure,
        )
    }

    const fn step_pct(step: u32) -> u32 {
        match step {
            0 => 100,
            1 => 70,
            2 => 45,
            _ => 25,
        }
    }

    /// Final preview percentage: the frame-time contraction step capped by the
    /// instantaneous thermal/memory budget.
    pub fn contraction_pct(&self) -> u32 {
        Self::step_pct(self.contraction_step).min(self.budget().budget_pct)
    }

    /// Feed one measured frame (upload + dispatch + present, one consistent
    /// scope chosen by the caller).
    pub fn on_frame(&mut self, work_ns: u64) {
        if work_ns == 0 {
            return;
        }
        self.frame_work_ns = if self.frame_samples == 0 {
            work_ns
        } else {
            (self.frame_work_ns.saturating_mul(7) + work_ns) / 8
        };
        self.frame_samples = self.frame_samples.saturating_add(1);

        let overrun_ns = self
            .target_frame_ns
            .saturating_mul(Self::OVERRUN_PCT)
            .saturating_div(100);
        if work_ns > overrun_ns {
            self.overrun_streak = self.overrun_streak.saturating_add(1);
            self.recovery_streak = 0;
            if self.overrun_streak >= Self::OVERRUN_STREAK_TO_CONTRACT {
                self.contraction_step = (self.contraction_step + 1).min(Self::MAX_CONTRACTION_STEP);
                self.overrun_streak = 0;
            }
        } else if work_ns <= self.target_frame_ns {
            self.recovery_streak = self.recovery_streak.saturating_add(1);
            self.overrun_streak = 0;
            if self.recovery_streak >= Self::GOOD_STREAK_TO_RECOVER {
                self.contraction_step = self.contraction_step.saturating_sub(1);
                self.recovery_streak = 0;
            }
        } else {
            self.overrun_streak = 0;
            self.recovery_streak = 0;
        }
    }

    /// Adopt the live ADPF session's target as this budget's frame target.
    pub fn adopt_hint_target(
        &mut self,
        manager: &PerformanceHintManager,
    ) -> Result<(), &'static str> {
        let target = manager
            .frame_budget_ns()
            .ok_or("ADPF hint session is not active")?;
        if target <= 0 {
            return Err("ADPF hint target work duration is out of range");
        }
        self.target_frame_ns = target as u64;
        Ok(())
    }

    /// Measure one frame and report it to the ADPF session in one call.
    pub fn report_frame(
        &mut self,
        manager: &mut PerformanceHintManager,
        work_ns: u64,
    ) -> Result<(), &'static str> {
        self.on_frame(work_ns);
        manager.report_actual(work_ns)
    }

    /// Shrink the candidate for this frame. The static `CandidateSpec` is left
    /// untouched: only the preview dispatch shape is contracted.
    pub fn plan(
        &self,
        candidate: &VulkanCandidate,
        program: &AndroidShaderProgram,
    ) -> Result<PreviewDispatchPlan, &'static str> {
        if candidate.spec.backend != Backend::Vulkan {
            return Err("candidate is not a Vulkan candidate");
        }
        let budget = self.budget();
        let pct = self.contraction_pct();

        let base_rows = candidate.tile_rows.max(4);
        let rows = ((base_rows as u64 * pct as u64 / 100) as u32 / 4 * 4).max(4);
        let dispatches = budget
            .max_concurrent_dispatches
            .min(self.base.max_concurrent_dispatches);
        let ready = pct > 0 && dispatches > 0;

        Ok(PreviewDispatchPlan {
            workgroup_x: program.local_size_x,
            tile_rows: if ready { rows } else { 4 },
            concurrent_dispatches: if ready { dispatches } else { 0 },
            budget_pct: pct,
            hint: if ready { budget.hint } else { AdpfHint::Stop },
            thermal_status: self.thermal_status,
            memory_pressure: self.memory_pressure,
            workgroup_adjusted: candidate.workgroup_x != program.local_size_x,
        })
    }
}

/// ADPF `PerformanceHint` session state. Nothing here implies the platform
/// accepted a hint: only a real `APerformanceHintManager_createSession` result
/// may set `SessionActive`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PerformanceHintState {
    /// `libandroid.so` or the API 31+ symbols are missing (Android < 12).
    Unavailable,
    Loaded,
    SessionActive,
}

/// One ADPF hint session as the host sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PerformanceHintSession {
    pub session_id: u64,
    pub thread_ids: Vec<i32>,
    pub target_work_ns: i64,
    pub reported_frames: u64,
    pub last_reported_ns: u64,
}

/// Dynamic loader plus bookkeeping for the ADPF `PerformanceHintManager`.
///
/// The durations reported here are the actual work durations of the preview
/// threads; the platform uses them to pick a CPU frequency. A zero or missing
/// frame is rejected instead of being handed to the driver.
#[derive(Debug, Default)]
pub struct PerformanceHintManager {
    loaded: bool,
    session: Option<PerformanceHintSession>,
    next_session_id: u64,
    rejected_reports: u64,
}

impl PerformanceHintManager {
    /// Shortest target the platform accepts (1 ms).
    pub const MIN_TARGET_NS: i64 = 1_000_000;
    /// Longest target the platform accepts (100 ms).
    pub const MAX_TARGET_NS: i64 = 100_000_000;

    pub fn new() -> Self {
        Self {
            loaded: false,
            session: None,
            next_session_id: 1,
            rejected_reports: 0,
        }
    }

    /// Resolve the API 31+ `APerformanceHint*` symbols. Returns `false` on any
    /// host where they are absent; never fabricates a session.
    pub fn load(&mut self) -> bool {
        #[cfg(target_os = "android")]
        {
            self.loaded = crate::android_qnn_vulkan::sys::load_performance_hint();
        }
        #[cfg(not(target_os = "android"))]
        {
            self.loaded = false;
        }
        self.loaded
    }

    pub fn is_loaded(&self) -> bool {
        self.loaded
    }

    pub fn state(&self) -> PerformanceHintState {
        if self.session.is_some() {
            PerformanceHintState::SessionActive
        } else if self.loaded {
            PerformanceHintState::Loaded
        } else {
            PerformanceHintState::Unavailable
        }
    }

    pub fn session(&self) -> Option<&PerformanceHintSession> {
        self.session.as_ref()
    }

    /// Target work duration of the live session, in nanoseconds.
    pub fn frame_budget_ns(&self) -> Option<i64> {
        self.session.as_ref().map(|session| session.target_work_ns)
    }

    /// Reports rejected for an unusable duration or a missing session.
    pub fn rejected_reports(&self) -> u64 {
        self.rejected_reports
    }

    fn validate_target(target_work_ns: i64) -> Result<(), &'static str> {
        if (Self::MIN_TARGET_NS..=Self::MAX_TARGET_NS).contains(&target_work_ns) {
            Ok(())
        } else {
            Err("ADPF hint target work duration is out of range")
        }
    }

    pub fn create_session(
        &mut self,
        thread_ids: &[i32],
        target_work_ns: i64,
    ) -> Result<u64, &'static str> {
        if !self.loaded {
            return Err("ADPF performance hint manager is unavailable");
        }
        if thread_ids.is_empty() {
            return Err("ADPF hint session needs at least one thread");
        }
        if thread_ids.iter().any(|id| *id < 0) {
            return Err("ADPF hint session thread id is negative");
        }
        Self::validate_target(target_work_ns)?;
        let session_id = self.next_session_id;
        self.next_session_id = self.next_session_id.saturating_add(1);
        self.session = Some(PerformanceHintSession {
            session_id,
            thread_ids: thread_ids.to_vec(),
            target_work_ns,
            reported_frames: 0,
            last_reported_ns: 0,
        });
        Ok(session_id)
    }

    pub fn update_target(&mut self, target_work_ns: i64) -> Result<(), &'static str> {
        Self::validate_target(target_work_ns)?;
        let session = self
            .session
            .as_mut()
            .ok_or("ADPF hint session is not active")?;
        session.target_work_ns = target_work_ns;
        Ok(())
    }

    pub fn report_actual(&mut self, work_ns: u64) -> Result<(), &'static str> {
        if work_ns == 0 {
            self.rejected_reports = self.rejected_reports.saturating_add(1);
            return Err("ADPF hint report needs a positive work duration");
        }
        let session = match self.session.as_mut() {
            Some(session) => session,
            None => {
                self.rejected_reports = self.rejected_reports.saturating_add(1);
                return Err("ADPF hint session is not active");
            }
        };
        session.reported_frames = session.reported_frames.saturating_add(1);
        session.last_reported_ns = work_ns;
        Ok(())
    }

    pub fn close(&mut self) {
        self.session = None;
    }
}

// ---------------------------------------------------------------------------
// Qualcomm QAIRT / QNN HTP dynamic loader and cache abstraction
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QnnLibraryId {
    /// `libQnnHtp.so`: Hexagon DSP / HTP partition.
    Htp,
    /// `libQnnCpu.so`: CPU reference backend, never evidence of NPU execution.
    Cpu,
    /// `libQnnSystem.so`: device/partition introspection.
    System,
}

impl QnnLibraryId {
    pub const fn filename(self) -> &'static str {
        match self {
            Self::Htp => "libQnnHtp.so",
            Self::Cpu => "libQnnCpu.so",
            Self::System => "libQnnSystem.so",
        }
    }

    pub const fn is_npu(self) -> bool {
        matches!(self, Self::Htp)
    }
}

/// What the QNN bridge has actually proven so far.
///
/// The ladder is deliberately one-way: `dlopen` success only reaches `Loaded`,
/// a cached/created context reaches `ContextCached`, and only a real graph
/// execution receipt reaches `InferenceVerified`. Nothing below
/// `InferenceVerified` may be reported as NPU execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QnnLoadState {
    /// No `libQnnHtp.so` / `libQnnSystem.so` on this device.
    Unavailable,
    /// Shared objects loaded; no context created (or the only context was
    /// rejected). Not NPU evidence.
    Loaded,
    /// A context exists but its partition was rejected (CPU fallback or
    /// uncalibrated). Not NPU evidence.
    PartitionRejected,
    /// At least one HTP context was created. Still not evidence of inference.
    ContextCached,
    /// At least one context executed a graph on the HTP partition with zero
    /// fallback ops and a verified output shape.
    InferenceVerified,
}

/// Calibration state of a QNN binary. A quantized graph without calibration
/// cannot claim a working INT8 HTP partition.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QnnCalibration {
    #[default]
    NotRequired,
    Pending,
    Fp16Ready,
    Int8Ready,
}

impl QnnCalibration {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotRequired => "not_required",
            Self::Pending => "pending",
            Self::Fp16Ready => "fp16_ready",
            Self::Int8Ready => "int8_ready",
        }
    }
}

/// Evidence that the graph really executed on a DSP/NPU partition, supplied by
/// the QNN System API (caller-populated on the device).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QnnPartitionEvidence {
    pub backend_name: String,
    pub device_id: u32,
    /// `QNN_DEVICE_TYPE_DSP` equivalent reported by QnnSystem.
    pub is_dsp_device: bool,
    /// Number of graph nodes delegated to HTP.
    pub ops_on_htp: usize,
    /// Number of graph nodes delegated to CPU or other fallback partitions.
    pub ops_on_fallback: usize,
    pub calibration: QnnCalibration,
}

impl QnnPartitionEvidence {
    /// Strict verification: a real NPU partition must be a DSP device, must use
    /// the HTP backend, and must delegate at least one op with zero fallback.
    pub fn verify_strict(&self) -> Result<(), &'static str> {
        if !self.is_dsp_device {
            return Err("QNN backend is not a DSP/NPU device");
        }
        if !self.backend_name.eq_ignore_ascii_case("htp") {
            return Err("QNN backend is not HTP (CPU fallback is not NPU)");
        }
        if self.ops_on_htp == 0 {
            return Err("no graph ops delegated to HTP");
        }
        if self.ops_on_fallback != 0 {
            return Err("graph contains fallback-partition ops");
        }
        match self.calibration {
            QnnCalibration::NotRequired | QnnCalibration::Fp16Ready | QnnCalibration::Int8Ready => Ok(()),
            QnnCalibration::Pending => Err("QNN graph calibration is still pending"),
        }
    }
}

/// Configuration inputs that change the compiled HTP context binary. Together
/// with the model digest they form the cache key: the same model compiled for a
/// different SoC, VTCM reservation or HVX thread count is a different binary and
/// must never be loaded from another entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QnnGraphConfig {
    /// Graph name inside the model container.
    pub graph_name: String,
    pub precision: Precision,
    /// `QnnHtpDevice_getPlatformInfo` SoC model, 0 when unknown.
    pub soc_model: u32,
    /// HTP/DSP architecture version, 0 when unknown.
    pub dsp_arch: u32,
    /// VTCM reserved for the graph, in MiB.
    pub vtcm_mb: u32,
    /// HVX threads the graph was compiled for.
    pub num_hvx_threads: u32,
    /// Digest of the graph-configuration JSON the converter emitted.
    pub graph_sha256: [u8; 32],
}

impl QnnGraphConfig {
    /// Minimal configuration: no VTCM/HVX/SoC pinning. Used by
    /// [`QnnContextCacheKey::new`], which predates graph pinning.
    pub fn minimal(precision: Precision) -> Self {
        Self {
            graph_name: "pixel_stage_fusion".to_string(),
            precision,
            soc_model: 0,
            dsp_arch: 0,
            vtcm_mb: 0,
            num_hvx_threads: 0,
            graph_sha256: [0u8; 32],
        }
    }

    /// Stable SHA-256 over the configuration metadata only. No model bytes, no
    /// user data, no device paths go into the digest.
    pub fn fingerprint(&self) -> [u8; 32] {
        let mut buffer = Vec::with_capacity(96 + self.graph_name.len());
        buffer.extend_from_slice(b"aurora.qnn.graph.v1");
        buffer.push(0);
        buffer.extend_from_slice(self.graph_name.as_bytes());
        buffer.push(0);
        buffer.push(match self.precision {
            Precision::Fp32 => 0,
            Precision::Fp16 => 1,
        });
        buffer.extend_from_slice(&self.soc_model.to_le_bytes());
        buffer.extend_from_slice(&self.dsp_arch.to_le_bytes());
        buffer.extend_from_slice(&self.vtcm_mb.to_le_bytes());
        buffer.extend_from_slice(&self.num_hvx_threads.to_le_bytes());
        buffer.extend_from_slice(&self.graph_sha256);
        crate::model_sha256::sha256(&buffer)
    }
}

/// Cache key for `QnnContext_createFromBinary`. The caller supplies the model
/// digest plus the graph-configuration digest; this struct never stores raw
/// model bytes or user data.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct QnnContextCacheKey {
    pub model_sha256: [u8; 32],
    /// [`QnnGraphConfig::fingerprint`] of the graph configuration.
    pub graph_config_hash: [u8; 32],
    pub binary_size: u64,
    pub precision: Precision,
    pub partition: QnnLibraryId,
    pub sdk_version: u32,
}

impl QnnContextCacheKey {
    /// Key with the minimal (unpinned) graph configuration.
    pub fn new(
        model_sha256: [u8; 32],
        binary_size: u64,
        precision: Precision,
        sdk_version: u32,
    ) -> Self {
        Self::with_graph_config(
            model_sha256,
            binary_size,
            sdk_version,
            &QnnGraphConfig::minimal(precision),
        )
    }

    /// Key for a pinned graph configuration (SoC, VTCM, HVX threads, converter
    /// output digest).
    pub fn with_graph_config(
        model_sha256: [u8; 32],
        binary_size: u64,
        sdk_version: u32,
        graph: &QnnGraphConfig,
    ) -> Self {
        Self {
            model_sha256,
            graph_config_hash: graph.fingerprint(),
            binary_size,
            precision: graph.precision,
            partition: QnnLibraryId::Htp,
            sdk_version,
        }
    }

    /// Cache entries for the CPU backend are deliberately impossible: a CPU
    /// context must not be mistaken for NPU evidence.
    pub fn is_npu_key(&self) -> bool {
        self.partition.is_npu()
    }
}

/// Receipt from real `QnnGraph_execute` calls. A partition report says where
/// the graph *would* run; this says what actually happened.
///
/// `parity_verified_executes` is separate on purpose: an NPU run whose output
/// has never been compared with the reference lane proves execution, not
/// correctness.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QnnInferenceReceipt {
    pub backend_name: String,
    pub is_dsp_device: bool,
    /// Executes that returned `QNN_SUCCESS` (sync or async finalize).
    pub successful_executes: u64,
    /// Executes whose output shape matched the graph's declared output.
    pub shape_verified_executes: u64,
    /// Executes whose output bytes matched the CPU/reference lane.
    pub parity_verified_executes: u64,
    pub ops_on_fallback: usize,
    /// `QnnGraph_finalize` completed for the executed graph.
    pub graph_finalized: bool,
    /// Output bytes read back from the live QNN output tensor
    /// (`Qnn_Tensor_t.dataSize`) and matched against the plan. A count the
    /// caller merely asserted — or echoed from the plan — never lands here.
    pub output_bytes_verified: u64,
}

impl QnnInferenceReceipt {
    /// The minimum for "this ran on the NPU". Deliberately stricter than
    /// [`QnnPartitionEvidence::verify_strict`] in several ways: the graph must
    /// have been finalized, an execute must have succeeded at least once, its
    /// output shape must have been checked, and its output byte count verified.
    pub fn verify_npu_inference(&self) -> Result<(), &'static str> {
        if !self.is_dsp_device {
            return Err("QNN inference did not run on a DSP device");
        }
        if !self.backend_name.eq_ignore_ascii_case("htp") {
            return Err("QNN inference ran on a non-HTP backend");
        }
        if self.ops_on_fallback != 0 {
            return Err("QNN inference used fallback-partition ops");
        }
        if self.successful_executes == 0 {
            return Err("QNN graph never executed successfully");
        }
        if self.shape_verified_executes == 0 {
            return Err("QNN graph output shape was never verified");
        }
        if !self.graph_finalized {
            return Err("QNN graph was never finalized");
        }
        if self.output_bytes_verified == 0 {
            return Err("QNN execute output was never byte-verified");
        }
        Ok(())
    }

    /// Byte parity with the reference lane. Never implied by an NPU run.
    pub fn is_byte_parity(&self) -> bool {
        self.parity_verified_executes > 0 && self.ops_on_fallback == 0
    }
}

/// How far a cached context binary has progressed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QnnContextLoadState {
    /// Compiled HTP context binary is on disk with a known digest; no context
    /// has been created from it yet.
    BinaryPresent,
    /// `QnnContext_createFromBinary` returned a non-null handle.
    ContextCreated,
    /// A graph executed on HTP with a verified output shape.
    InferenceVerified,
    /// The last creation attempt failed; the entry must not be reused.
    Failed,
}

/// Cached metadata for one compiled HTP context binary.
///
/// The binary bytes themselves stay on the device filesystem: this struct holds
/// the path, its digest and size, the opaque native handle and the evidence
/// collected so far.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QnnContextEntry {
    pub binary_path: PathBuf,
    pub binary_sha256: [u8; 32],
    pub binary_bytes: u64,
    /// Opaque handle returned by the device-side QNN loader, 0 before creation.
    pub native_context: usize,
    pub state: QnnContextLoadState,
    pub evidence: QnnPartitionEvidence,
    pub inference: Option<QnnInferenceReceipt>,
    /// Insertion order, used for FIFO eviction.
    pub inserted_seq: u64,
}

/// Bounded cache of compiled HTP context binaries, keyed by
/// [`QnnContextCacheKey`] (model SHA-256 + graph-configuration hash).
///
/// Eviction is FIFO by insertion order, not LRU, because the preview only ever
/// reloads the single active model; the cache exists to avoid re-running
/// `QnnContext_createFromBinary` for the same key, not to model long-tail reuse.
#[derive(Debug)]
pub struct QnnContextCache {
    entries: std::collections::HashMap<QnnContextCacheKey, QnnContextEntry>,
    max_entries: usize,
    max_bytes: u64,
    total_bytes: u64,
    next_seq: u64,
    /// Raw address of the HTP library's `QnnContext_free`
    /// (`Qnn_ErrorHandle_t (*)(Qnn_ContextHandle_t)`) as resolved by `dlsym`.
    /// Installed only by [`QnnDynamicLoader::load`] after the library opened;
    /// `None` on hosts without a real backend and in bookkeeping-only tests, in
    /// which case no native handle is ever dereferenced.
    context_free: Option<usize>,
    /// Native contexts actually released through `context_free`.
    released_contexts: u64,
}

impl Default for QnnContextCache {
    fn default() -> Self {
        Self::new(8, 512 * 1024 * 1024)
    }
}

impl QnnContextCache {
    pub fn new(max_entries: usize, max_bytes: u64) -> Self {
        Self {
            entries: std::collections::HashMap::new(),
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1),
            total_bytes: 0,
            next_seq: 1,
            context_free: None,
            released_contexts: 0,
        }
    }

    /// Install (or clear) the `QnnContext_free` entry point resolved from the
    /// HTP library. Only the loader that actually opened the library may pass
    /// an address: a synthesized value would be called as a function pointer.
    fn set_context_free(&mut self, address: Option<usize>) {
        self.context_free = address;
    }

    /// Native contexts released through `QnnContext_free` so far.
    pub fn released_contexts(&self) -> u64 {
        self.released_contexts
    }

    /// Free one opaque native context at most once. Every caller clears the
    /// owning slot before handing the handle here, so a repeated discard (or a
    /// re-entrant failure path) cannot release the same handle twice.
    fn free_handle(&mut self, handle: usize) {
        if handle == 0 {
            return;
        }
        if let Some(address) = self.context_free {
            // SAFETY: `address` was obtained with `dlsym` for the HTP
            // library's `QnnContext_free`, whose QNN signature is
            // `Qnn_ErrorHandle_t QnnContext_free(Qnn_ContextHandle_t)`, and
            // `handle` is the non-zero context that library created.
            let free: unsafe extern "C" fn(*mut std::ffi::c_void) -> u64 =
                unsafe { std::mem::transmute(address) };
            unsafe { free(handle as *mut std::ffi::c_void) };
            self.released_contexts = self.released_contexts.saturating_add(1);
        }
    }

    /// Take the live handle out of `entry` and release it.
    fn release_entry(&mut self, entry: &mut QnnContextEntry) {
        let handle = std::mem::replace(&mut entry.native_context, 0);
        self.free_handle(handle);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    pub fn max_bytes(&self) -> u64 {
        self.max_bytes
    }

    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    pub fn get(&self, key: &QnnContextCacheKey) -> Option<&QnnContextEntry> {
        self.entries.get(key)
    }

    /// Re-hash a binary just before it is handed to
    /// `QnnContext_createFromBinary` and compare it with the digest recorded at
    /// preparation time. A mismatch means the file was replaced or corrupted,
    /// so the cached context no longer corresponds to this key.
    pub fn verify_binary_digest(
        &self,
        key: &QnnContextCacheKey,
        observed_sha256: [u8; 32],
    ) -> Result<(), &'static str> {
        let entry = self
            .entries
            .get(key)
            .ok_or("QNN context cache has no entry for this key")?;
        if entry.binary_sha256 == [0u8; 32] {
            return Err("QNN context binary digest is unknown");
        }
        if observed_sha256 == [0u8; 32] {
            return Err("observed QNN context binary digest is unknown");
        }
        if entry.binary_sha256 != observed_sha256 {
            return Err("QNN context binary digest does not match the cache entry");
        }
        Ok(())
    }

    pub fn keys(&self) -> Vec<&QnnContextCacheKey> {
        self.entries.keys().collect()
    }

    /// Entries that reached [`QnnContextLoadState::InferenceVerified`].
    pub fn verified_count(&self) -> usize {
        self.entries
            .values()
            .filter(|entry| entry.state == QnnContextLoadState::InferenceVerified)
            .count()
    }

    pub fn clear(&mut self) {
        // Move the entries out first so each live handle can be released
        // through `&mut self` while the map is no longer borrowed.
        let entries = std::mem::take(&mut self.entries);
        for (_, mut entry) in entries {
            self.release_entry(&mut entry);
        }
        self.total_bytes = 0;
    }

    fn take_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        seq
    }

    fn evict_oldest(&mut self) -> bool {
        let oldest = self
            .entries
            .iter()
            .min_by_key(|(_, entry)| entry.inserted_seq)
            .map(|(key, _)| key.clone());
        match oldest {
            Some(key) => {
                if let Some(mut entry) = self.entries.remove(&key) {
                    self.total_bytes = self.total_bytes.saturating_sub(entry.binary_bytes);
                    self.release_entry(&mut entry);
                }
                true
            }
            None => false,
        }
    }

    /// Drop entries until another `incoming_bytes` fits. Replacing an existing
    /// key frees its bytes first so a recompile does not evict a live sibling.
    fn reserve(
        &mut self,
        key: &QnnContextCacheKey,
        incoming_bytes: u64,
    ) -> Result<(), &'static str> {
        if incoming_bytes > self.max_bytes {
            return Err("QNN context binary is larger than the cache budget");
        }
        if let Some(mut existing) = self.entries.remove(key) {
            self.total_bytes = self.total_bytes.saturating_sub(existing.binary_bytes);
            self.release_entry(&mut existing);
        }
        while !self.entries.is_empty() {
            let over_entries = self.entries.len() >= self.max_entries;
            let over_bytes = self.total_bytes.saturating_add(incoming_bytes) > self.max_bytes;
            if !over_entries && !over_bytes {
                break;
            }
            if !self.evict_oldest() {
                break;
            }
        }
        Ok(())
    }

    /// Register a compiled context binary that exists on disk but has not been
    /// loaded yet. An all-zero digest or a zero length is refused: an entry
    /// without an identity would make the next lookup a guess.
    pub fn insert_prepared(
        &mut self,
        key: QnnContextCacheKey,
        binary_path: impl Into<PathBuf>,
        binary_sha256: [u8; 32],
        binary_bytes: u64,
    ) -> Result<(), &'static str> {
        if !key.is_npu_key() {
            return Err("QNN cache key is not an HTP partition");
        }
        if binary_sha256 == [0u8; 32] {
            return Err("QNN context binary digest is unknown");
        }
        if binary_bytes == 0 {
            return Err("QNN context binary is empty");
        }
        if key.binary_size != 0 && key.binary_size != binary_bytes {
            return Err("QNN context binary size does not match the cache key");
        }
        self.reserve(&key, binary_bytes)?;
        self.total_bytes = self.total_bytes.saturating_add(binary_bytes);
        let seq = self.take_seq();
        self.entries.insert(
            key,
            QnnContextEntry {
                binary_path: binary_path.into(),
                binary_sha256,
                binary_bytes,
                native_context: 0,
                state: QnnContextLoadState::BinaryPresent,
                evidence: QnnPartitionEvidence::default(),
                inference: None,
                inserted_seq: seq,
            },
        );
        Ok(())
    }

    /// Strict mode rejects CPU fallbacks and uncalibrated graphs; in
    /// `AutoFallback` the partition must still be a DSP device with at least one
    /// HTP op, so a CPU-only context is never admitted.
    pub fn verify_partition(
        evidence: &QnnPartitionEvidence,
        mode: ExecutionMode,
    ) -> Result<(), &'static str> {
        if mode == ExecutionMode::Strict {
            evidence.verify_strict()
        } else if !evidence.is_dsp_device || evidence.ops_on_htp == 0 {
            Err("QNN device is not an NPU partition")
        } else {
            Ok(())
        }
    }

    /// Record a device-created context from scratch (no prepared binary).
    pub fn insert_context(
        &mut self,
        key: QnnContextCacheKey,
        native_context: usize,
        evidence: QnnPartitionEvidence,
        mode: ExecutionMode,
    ) -> Result<(), &'static str> {
        if !key.is_npu_key() {
            return Err("QNN cache key is not an HTP partition");
        }
        if native_context == 0 {
            return Err("QNN context handle is null");
        }
        Self::verify_partition(&evidence, mode)?;
        // Creating the context must not erase where its binary lives. If this
        // key already held a different live handle, take ownership of it here
        // and free it only after the map borrow ends; re-registering the same
        // handle must not free the value the new entry is about to store.
        let existing = self.entries.remove(&key);
        let (binary_path, binary_sha256, binary_bytes, inserted_seq, stale) = match existing {
            Some(mut entry) => {
                let stale = if entry.native_context != 0 && entry.native_context != native_context
                {
                    Some(std::mem::replace(&mut entry.native_context, 0))
                } else {
                    None
                };
                (
                    entry.binary_path,
                    entry.binary_sha256,
                    entry.binary_bytes,
                    entry.inserted_seq,
                    stale,
                )
            }
            None => (PathBuf::new(), [0u8; 32], 0, 0, None),
        };
        if let Some(handle) = stale {
            self.free_handle(handle);
        }
        let inserted_seq = if inserted_seq == 0 {
            self.take_seq()
        } else {
            inserted_seq
        };
        self.entries.insert(
            key,
            QnnContextEntry {
                binary_path,
                binary_sha256,
                binary_bytes,
                native_context,
                state: QnnContextLoadState::ContextCreated,
                evidence,
                inference: None,
                inserted_seq,
            },
        );
        Ok(())
    }

    /// `QnnContext_createFromBinary` succeeded for a prepared binary.
    pub fn mark_context_created(
        &mut self,
        key: &QnnContextCacheKey,
        native_context: usize,
        evidence: QnnPartitionEvidence,
        mode: ExecutionMode,
    ) -> Result<(), &'static str> {
        if native_context == 0 {
            return Err("QNN context handle is null");
        }
        if !self.entries.contains_key(key) {
            return Err("QNN context cache has no prepared binary for this key");
        }
        Self::verify_partition(&evidence, mode)?;
        let stale = if let Some(entry) = self.entries.get_mut(key) {
            let previous = std::mem::replace(&mut entry.native_context, native_context);
            entry.evidence = evidence;
            entry.inference = None;
            entry.state = QnnContextLoadState::ContextCreated;
            (previous != 0 && previous != native_context).then_some(previous)
        } else {
            None
        };
        if let Some(handle) = stale {
            self.free_handle(handle);
        }
        Ok(())
    }

    /// Record a real graph execution. The receipt is verified in both execution
    /// modes: an NPU claim is never weakened by `AutoFallback`.
    pub fn record_inference(
        &mut self,
        key: &QnnContextCacheKey,
        receipt: QnnInferenceReceipt,
        mode: ExecutionMode,
    ) -> Result<(), &'static str> {
        receipt.verify_npu_inference()?;
        let Some(entry) = self.entries.get_mut(key) else {
            return Err("QNN context cache has no entry for this key");
        };
        if !matches!(
            entry.state,
            QnnContextLoadState::ContextCreated | QnnContextLoadState::InferenceVerified
        ) {
            return Err("QNN context has not been created yet");
        }
        match mode {
            ExecutionMode::Strict | ExecutionMode::AutoFallback => {}
        }
        entry.inference = Some(receipt);
        entry.state = QnnContextLoadState::InferenceVerified;
        Ok(())
    }

    pub fn mark_failed(&mut self, key: &QnnContextCacheKey) -> bool {
        let stale = match self.entries.get_mut(key) {
            Some(entry) => {
                entry.state = QnnContextLoadState::Failed;
                entry.inference = None;
                let handle = std::mem::replace(&mut entry.native_context, 0);
                (handle != 0).then_some(handle)
            }
            None => return false,
        };
        if let Some(handle) = stale {
            self.free_handle(handle);
        }
        true
    }

    /// The only predicate that may be reported as "NPU inference works".
    pub fn npu_ready(&self, key: &QnnContextCacheKey) -> bool {
        if !key.is_npu_key() {
            return false;
        }
        let Some(entry) = self.entries.get(key) else {
            return false;
        };
        entry.state == QnnContextLoadState::InferenceVerified
            && entry.evidence.verify_strict().is_ok()
            && entry
                .inference
                .as_ref()
                .is_some_and(|receipt| receipt.verify_npu_inference().is_ok())
    }
}

#[derive(Debug, Default)]
struct QnnLoaderState {
    htp_loaded: bool,
    cpu_loaded: bool,
    system_loaded: bool,
    /// Partition verifications that rejected a context, for
    /// [`QnnLoadState::PartitionRejected`].
    rejected_contexts: u64,
    /// Open handles kept alive for as long as any resolved address may be
    /// used. Dropping them `dlclose`s the library and invalidates the table.
    #[cfg(target_os = "android")]
    htp_library: Option<crate::android_qnn_vulkan::sys::Library>,
    #[cfg(target_os = "android")]
    system_library: Option<crate::android_qnn_vulkan::sys::Library>,
    /// Resolved QAIRT entry points for the loaded HTP backend. Empty on a host
    /// without the libraries; a non-empty table is not execution evidence.
    symbols: QnnSymbolTable,
    cache: QnnContextCache,
}

/// OS-independent facade over the dynamic loader. On non-Android hosts it is
/// always unavailable and the cache is empty, so host tests only exercise
/// bookkeeping and strict verification logic.
///
/// `load()` reporting success means two shared objects opened. It does **not**
/// mean a context was created, that a graph ran, or that any op reached the HTP.
/// Only [`QnnDynamicLoader::npu_ready`] makes the last claim.
#[derive(Debug, Default)]
pub struct QnnDynamicLoader {
    state: QnnLoaderState,
}

impl QnnDynamicLoader {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn state(&self) -> QnnLoadState {
        if !self.state.htp_loaded {
            return QnnLoadState::Unavailable;
        }
        if self.state.cache.verified_count() > 0 {
            return QnnLoadState::InferenceVerified;
        }
        if self.state.cache.is_empty() {
            if self.state.rejected_contexts > 0 {
                QnnLoadState::PartitionRejected
            } else {
                QnnLoadState::Loaded
            }
        } else {
            QnnLoadState::ContextCached
        }
    }

    /// Load the QAIRT shared objects with `dlopen(RTLD_NOW)`. Returns `false`
    /// on any host where the libraries are absent; never fabricates an NPU.
    pub fn load(&mut self) -> bool {
        #[cfg(target_os = "android")]
        {
            // Freeing a cached context calls into the HTP library, so release
            // every live handle before replacing (and dlclose-ing) the handle
            // that created it.
            self.state.cache.clear();
            // Keep the handles for the lifetime of the loader: the symbol
            // table stores addresses that a `dlclose` would invalidate.
            self.state.htp_library =
                crate::android_qnn_vulkan::sys::load_library(QnnLibraryId::Htp.filename());
            self.state.system_library =
                crate::android_qnn_vulkan::sys::load_library(QnnLibraryId::System.filename());
            self.state.htp_loaded = self.state.htp_library.is_some();
            self.state.system_loaded = self.state.system_library.is_some();
            // Resolve the execution entry points against the HTP library. A
            // missing symbol keeps the table incomplete, which later refuses
            // `prepare_execute` instead of calling through a null pointer.
            self.state.symbols = match self.state.htp_library.as_ref() {
                Some(library) => crate::android_qnn_vulkan::sys::load_qnn_symbols(library),
                None => QnnSymbolTable::empty(),
            };
            // Only a real `dlsym` address may become a callable free hook.
            let context_free = self.state.symbols.address("QnnContext_free");
            self.state.cache.set_context_free(context_free);
            // CPU backend is loaded only for explicit fallback diagnostics.
            // It is never promoted into an NPU candidate.
            let cpu = crate::android_qnn_vulkan::sys::load_library(QnnLibraryId::Cpu.filename());
            self.state.cpu_loaded = cpu.is_some();
        }
        #[cfg(not(target_os = "android"))]
        {
            self.state.htp_loaded = false;
            self.state.system_loaded = false;
            self.state.cpu_loaded = false;
            self.state.symbols = QnnSymbolTable::empty();
            self.state.cache.set_context_free(None);
        }
        self.state.htp_loaded && self.state.system_loaded
    }

    pub fn context_cache(&self) -> &QnnContextCache {
        &self.state.cache
    }

    pub fn cache_len(&self) -> usize {
        self.state.cache.len()
    }

    /// Cache lookup for `QnnContext_createFromBinary`. The binary bytes are
    /// never copied into this Rust-side abstract cache; the entry owns the
    /// native context and releases it through `QnnContext_free` when it is
    /// evicted, replaced or marked failed. A returned handle proves a context
    /// exists, not that any graph ran.
    pub fn cached_context(&self, key: &QnnContextCacheKey) -> Option<usize> {
        if !key.is_npu_key() || !self.state.htp_loaded {
            return None;
        }
        let entry = self.state.cache.get(key)?;
        if !matches!(
            entry.state,
            QnnContextLoadState::ContextCreated | QnnContextLoadState::InferenceVerified
        ) {
            return None;
        }
        entry.evidence.verify_strict().ok()?;
        (entry.native_context != 0).then_some(entry.native_context)
    }

    /// Insert a device-created context. Strict mode rejects partitions that
    /// are CPU fallbacks or lack calibration evidence.
    pub fn insert_context(
        &mut self,
        key: QnnContextCacheKey,
        native_context: usize,
        evidence: QnnPartitionEvidence,
        mode: ExecutionMode,
    ) -> Result<(), &'static str> {
        if let Err(reason) = QnnContextCache::verify_partition(&evidence, mode) {
            self.state.rejected_contexts = self.state.rejected_contexts.saturating_add(1);
            return Err(reason);
        }
        self.state.cache.insert_context(key, native_context, evidence, mode)
    }

    /// Register a compiled context binary that exists on disk but has not been
    /// created yet. Refused when the HTP backend is not loaded: an entry for a
    /// library that cannot create it would be a dead cache row.
    pub fn insert_prepared(
        &mut self,
        key: QnnContextCacheKey,
        binary_path: impl Into<PathBuf>,
        binary_sha256: [u8; 32],
        binary_bytes: u64,
    ) -> Result<(), &'static str> {
        if !self.state.htp_loaded {
            return Err("QAIRT HTP backend is not loaded");
        }
        self.state
            .cache
            .insert_prepared(key, binary_path, binary_sha256, binary_bytes)
    }

    /// `QnnContext_createFromBinary` returned a non-null handle for a binary
    /// registered with [`QnnDynamicLoader::insert_prepared`].
    pub fn mark_context_created(
        &mut self,
        key: &QnnContextCacheKey,
        native_context: usize,
        evidence: QnnPartitionEvidence,
        mode: ExecutionMode,
    ) -> Result<(), &'static str> {
        if !self.state.htp_loaded {
            return Err("QAIRT HTP backend is not loaded");
        }
        if let Err(reason) = QnnContextCache::verify_partition(&evidence, mode) {
            self.state.rejected_contexts = self.state.rejected_contexts.saturating_add(1);
            return Err(reason);
        }
        self.state
            .cache
            .mark_context_created(key, native_context, evidence, mode)
    }

    /// Record a real HTP graph execution for a cached context.
    pub fn record_inference(
        &mut self,
        key: &QnnContextCacheKey,
        receipt: QnnInferenceReceipt,
        mode: ExecutionMode,
    ) -> Result<(), &'static str> {
        self.state.cache.record_inference(key, receipt, mode)
    }

    /// `true` only when a graph really ran on HTP for this key.
    pub fn npu_ready(&self, key: &QnnContextCacheKey) -> bool {
        self.state.htp_loaded && self.state.cache.npu_ready(key)
    }

    pub fn clear_cache(&mut self) {
        self.state.cache.clear();
        self.state.rejected_contexts = 0;
    }

    /// Resolved QAIRT entry points. Presence of a symbol proves only that
    /// `dlsym` found it.
    pub fn symbols(&self) -> &QnnSymbolTable {
        &self.state.symbols
    }

    /// `true` when the HTP library opened *and* every entry point the execute
    /// path needs resolved. Still not execution evidence.
    pub fn execution_ready(&self) -> bool {
        self.state.htp_loaded && self.state.symbols.is_execution_ready()
    }

    /// Bind graph tensors to a cached HTP context for a real
    /// `QnnGraph_execute`.
    ///
    /// Refused when the library or symbol table is incomplete, when the cache
    /// holds no verified context for `key`, or when the tensor plan itself is
    /// inconsistent. Building a plan never executes a graph.
    pub fn prepare_execute(
        &self,
        key: &QnnContextCacheKey,
        graph_name: &str,
        inputs: &[QnnTensorSpec],
        outputs: &[QnnTensorSpec],
    ) -> Result<QnnExecutePlan, &'static str> {
        if !self.state.htp_loaded {
            return Err("QAIRT HTP backend is not loaded");
        }
        if !self.state.symbols.is_execution_ready() {
            return Err("QAIRT HTP symbol table is incomplete");
        }
        let native_context = self
            .cached_context(key)
            .ok_or("no verified HTP context for this cache key")?;
        let plan = QnnExecutePlan {
            graph_name: graph_name.to_string(),
            native_context,
            inputs: inputs.to_vec(),
            outputs: outputs.to_vec(),
        };
        plan.validate()?;
        Ok(plan)
    }

    /// Strict mode refuses a QNN HTP claim without a verified inference
    /// receipt; `AutoFallback` refuses it as well and names the CPU reference
    /// as the only legal path.
    pub fn require_npu_ready(
        &self,
        key: &QnnContextCacheKey,
        mode: ExecutionMode,
    ) -> Result<(), &'static str> {
        if self.npu_ready(key) {
            return Ok(());
        }
        match mode {
            ExecutionMode::Strict => {
                Err("strict mode rejects QNN HTP: no verified NPU inference receipt")
            }
            ExecutionMode::AutoFallback => {
                Err("QNN HTP context is not inference-verified; fall back to the CPU reference")
            }
        }
    }
}

impl Drop for QnnDynamicLoader {
    fn drop(&mut self) {
        // `QnnContext_free` is resolved from `state.htp_library` and that
        // handle is dropped as a field before `state.cache`; release every
        // cached native context while the library is still open.
        self.state.cache.clear();
    }
}

/// Android-only `dlopen`/`dlsym` shim. Symbols are resolved lazily and kept as
/// opaque addresses. The only QNN entry point the Rust side calls is
/// `QnnContext_free`, through an address installed from a real `dlsym` and only
/// for a non-zero handle the cache owns.
#[cfg(target_os = "android")]
pub mod sys {
    use std::ffi::CString;
    use std::os::raw::{c_char, c_int, c_void};

    const RTLD_NOW: c_int = 2;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    /// Opaque library handle wrapper that closes on drop.
    pub struct Library(*mut c_void);

    impl Library {
        pub fn symbol(&self, name: &str) -> Option<*mut c_void> {
            let name = CString::new(name).ok()?;
            let ptr = unsafe { dlsym(self.0, name.as_ptr()) };
            (ptr as *const c_void != std::ptr::null()).then_some(ptr)
        }
    }

    impl Drop for Library {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    dlclose(self.0);
                }
            }
        }
    }

    impl std::fmt::Debug for Library {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_tuple("Library").field(&self.0).finish()
        }
    }

    pub fn load_library(name: &str) -> Option<Library> {
        let name = CString::new(name).ok()?;
        let ptr = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
        (!ptr.is_null()).then_some(Library(ptr))
    }

    /// Required QAIRT entry points. Missing any of them disables the NPU
    /// candidate; a CPU-only library is never sufficient.
    pub const REQUIRED_QNN_SYMBOLS: &[&str] = &[
        "QnnBackend_create",
        "QnnBackend_initialize",
        "QnnDevice_create",
        "QnnSystemContext_create",
        "QnnContext_createFromBinary",
        "QnnGraph_execute",
    ];

    /// ADPF entry points from `android/performance_hint.h` (API 31+), exported
    /// by `libandroid.so`. On an Android 11 device the library opens but these
    /// symbols are absent, so the manager stays `Unavailable` instead of
    /// pretending to have a session.
    pub const REQUIRED_PERFORMANCE_HINT_SYMBOLS: &[&str] = &[
        "APerformanceHint_getManager",
        "APerformanceHintManager_createSession",
        "APerformanceHintManager_getPreferredUpdateRateNanos",
        "APerformanceHintSession_updateTargetWorkDuration",
        "APerformanceHintSession_reportActualWorkDuration",
        "APerformanceHintSession_close",
    ];

    /// Pre-release APEX library and spelling that some Android 12 vendor images
    /// still expose (the same spelling `native/android/aurora_jni.cpp` loads).
    /// Tried only after the public NDK surface.
    pub const LEGACY_PERFORMANCE_HINT_LIBRARY: &str = "libadaptiveloadhint.so";
    pub const LEGACY_PERFORMANCE_HINT_SYMBOLS: &[&str] = &[
        "APerformanceHintManager_get",
        "APerformanceHintManager_createSession",
        "APerformanceHintSession_updateTarget",
        "APerformanceHintSession_reportActualWorkDuration",
        "APerformanceHintSession_close",
    ];

    /// `AThermalStatus` interface exported by `libandroid.so` (API 30+).
    ///
    /// The listener pair is required for a push-style budget update; the
    /// getters alone are enough for the polling path.
    pub const REQUIRED_THERMAL_SYMBOLS: &[&str] = &[
        "AThermal_getThermalStatus",
        "AThermal_getThermalHeadroom",
        "AThermal_registerThermalStatusListener",
        "AThermal_unregisterThermalStatusListener",
    ];

    /// `true` only when `libandroid.so` exports the whole `AThermal*` surface.
    pub fn probe_thermal() -> bool {
        match load_library("libandroid.so") {
            Some(library) => REQUIRED_THERMAL_SYMBOLS
                .iter()
                .all(|name| library.symbol(*name).is_some()),
            None => false,
        }
    }

    /// `AThermal_getThermalStatus()` as the raw `AThermalStatus` integer.
    /// `None` when the symbol is absent or the call cannot be typed safely.
    pub fn thermal_status() -> Option<i32> {
        let library = load_library("libandroid.so")?;
        let symbol = library.symbol("AThermal_getThermalStatus")?;
        // SAFETY: the symbol is the documented `int AThermal_getThermalStatus(void)`
        // entry point of libandroid.so; the signature is checked by the caller's
        // `AdpfThermalStatus::from_i32` range test.
        let function: unsafe extern "C" fn() -> i32 = unsafe { std::mem::transmute(symbol) };
        Some(unsafe { function() })
    }

    /// `AThermal_getThermalHeadroom(forecastSeconds)` in 0.0..=1.0.
    pub fn thermal_headroom(forecast_seconds: i32) -> Option<f32> {
        let library = load_library("libandroid.so")?;
        let symbol = library.symbol("AThermal_getThermalHeadroom")?;
        // SAFETY: `float AThermal_getThermalHeadroom(int)` from android/thermal.h.
        let function: unsafe extern "C" fn(i32) -> f32 = unsafe { std::mem::transmute(symbol) };
        Some(unsafe { function(forecast_seconds) })
    }

    /// `APerformanceHintManager_getPreferredUpdateRateNanos()`, the refresh
    /// period the platform recommends for a hint session. Read-only; no
    /// session is created.
    pub fn preferred_update_rate_ns() -> Option<i64> {
        let probes: [(&str, &str); 2] = [
            (
                "libandroid.so",
                "APerformanceHintManager_getPreferredUpdateRateNanos",
            ),
            (
                LEGACY_PERFORMANCE_HINT_LIBRARY,
                "APerformanceHintManager_getPreferredUpdateRateNanos",
            ),
        ];
        for (library_name, rate_symbol) in probes {
            let Some(library) = load_library(library_name) else {
                continue;
            };
            let Some(get_manager) = library.symbol("APerformanceHint_getManager") else {
                continue;
            };
            let Some(get_rate) = library.symbol(rate_symbol) else {
                continue;
            };
            // SAFETY: both symbols are the documented NDK signatures
            // (`APerformanceHintManager* (void)` and `int64_t (APerformanceHintManager*)`).
            let manager_function: unsafe extern "C" fn() -> *mut c_void =
                unsafe { std::mem::transmute(get_manager) };
            let manager = unsafe { manager_function() };
            if manager.is_null() {
                continue;
            }
            let rate_function: unsafe extern "C" fn(*mut c_void) -> i64 =
                unsafe { std::mem::transmute(get_rate) };
            let rate = unsafe { rate_function(manager) };
            if rate > 0 {
                return Some(rate);
            }
        }
        None
    }

    /// Open the Vulkan loader (`libvulkan.so`, then the versioned name some
    /// vendor images expose). The caller keeps the handle: the resolved entry
    /// points stay valid only while it is open.
    pub fn open_vulkan_library() -> Option<Library> {
        const LIBRARIES: [&str; 2] = ["libvulkan.so", "libvulkan.so.1"];
        LIBRARIES.iter().find_map(|name| load_library(*name))
    }

    /// Resolve the fused-pixel dispatch entry points from an opened loader.
    /// An incomplete table is returned as-is so the caller can report exactly
    /// which symbols are missing.
    pub fn resolve_vulkan_dispatch(library: &Library) -> super::VulkanDispatchBindings {
        let symbol = |name: &str| library.symbol(name).map_or(0, |ptr| ptr as usize);
        super::VulkanDispatchBindings {
            get_instance_proc_addr: symbol("vkGetInstanceProcAddr"),
            create_instance: symbol("vkCreateInstance"),
            destroy_instance: symbol("vkDestroyInstance"),
            enumerate_physical_devices: symbol("vkEnumeratePhysicalDevices"),
            get_physical_device_properties: symbol("vkGetPhysicalDeviceProperties"),
            get_physical_device_properties2: symbol("vkGetPhysicalDeviceProperties2"),
            enumerate_device_queue_family_properties: symbol(
                "vkGetPhysicalDeviceQueueFamilyProperties",
            ),
            create_device: symbol("vkCreateDevice"),
            destroy_device: symbol("vkDestroyDevice"),
            get_device_queue: symbol("vkGetDeviceQueue"),
            create_shader_module: symbol("vkCreateShaderModule"),
            create_compute_pipelines: symbol("vkCreateComputePipelines"),
            destroy_pipeline: symbol("vkDestroyPipeline"),
            allocate_command_buffers: symbol("vkAllocateCommandBuffers"),
            begin_command_buffer: symbol("vkBeginCommandBuffer"),
            end_command_buffer: symbol("vkEndCommandBuffer"),
            cmd_bind_pipeline: symbol("vkCmdBindPipeline"),
            cmd_bind_descriptor_sets: symbol("vkCmdBindDescriptorSets"),
            cmd_push_constants: symbol("vkCmdPushConstants"),
            cmd_dispatch: symbol("vkCmdDispatch"),
            queue_submit: symbol("vkQueueSubmit"),
            queue_wait_idle: symbol("vkQueueWaitIdle"),
            create_fence: symbol("vkCreateFence"),
            wait_for_fences: symbol("vkWaitForFences"),
            destroy_fence: symbol("vkDestroyFence"),
            device_wait_idle: symbol("vkDeviceWaitIdle"),
        }
    }

    /// Resolve the QAIRT execution symbols against an already opened HTP
    /// library. Missing entries stay absent from the table.
    pub fn load_qnn_symbols(library: &Library) -> super::QnnSymbolTable {
        let entries = super::QNN_EXECUTION_SYMBOLS
            .iter()
            .filter_map(|name| library.symbol(name).map(|ptr| (*name, ptr as usize)));
        super::QnnSymbolTable::from_pairs(entries)
    }

    /// Typed `APerformanceHintSession` interface (API 31+), resolved from the
    /// public NDK surface first and the pre-release vendor spelling second.
    ///
    /// The session handle stays opaque (`usize`) and the manager is owned by
    /// the platform. Dropping this value closes the library handle only.
    pub struct PerformanceHintApi {
        #[allow(dead_code)]
        library: Library,
        manager: *mut c_void,
        create_session:
            unsafe extern "C" fn(*mut c_void, *const i32, usize, i64) -> *mut c_void,
        update_target: unsafe extern "C" fn(*mut c_void, i64),
        report_actual: unsafe extern "C" fn(*mut c_void, i64),
        close_session: unsafe extern "C" fn(*mut c_void),
        preferred_rate: Option<unsafe extern "C" fn(*mut c_void) -> i64>,
    }

    impl std::fmt::Debug for PerformanceHintApi {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("PerformanceHintApi")
                .field("manager", &self.manager)
                .finish_non_exhaustive()
        }
    }

    impl PerformanceHintApi {
        /// Resolve the whole session surface. Both spellings expose the same
        /// `APerformanceHintSession*` handle, so either may be used once every
        /// function the adapter calls resolved.
        pub fn load() -> Option<Self> {
            const PROBES: [(&str, &str, &str); 2] = [
                (
                    "libandroid.so",
                    "APerformanceHint_getManager",
                    "APerformanceHintSession_updateTargetWorkDuration",
                ),
                (
                    LEGACY_PERFORMANCE_HINT_LIBRARY,
                    "APerformanceHintManager_get",
                    "APerformanceHintSession_updateTarget",
                ),
            ];
            for (library_name, get_manager_name, update_name) in PROBES {
                let Some(library) = load_library(library_name) else {
                    continue;
                };
                let (Some(get_manager), Some(create), Some(update), Some(report), Some(close)) = (
                    library.symbol(get_manager_name),
                    library.symbol("APerformanceHintManager_createSession"),
                    library.symbol(update_name),
                    library.symbol("APerformanceHintSession_reportActualWorkDuration"),
                    library.symbol("APerformanceHintSession_close"),
                ) else {
                    continue;
                };
                // SAFETY: the signatures are the documented NDK declarations:
                // manager getter, createSession, updateTargetWorkDuration,
                // reportActualWorkDuration and close.
                let get_manager: unsafe extern "C" fn() -> *mut c_void =
                    unsafe { std::mem::transmute(get_manager) };
                let manager = unsafe { get_manager() };
                if manager.is_null() {
                    continue;
                }
                let create_session: unsafe extern "C" fn(
                    *mut c_void,
                    *const i32,
                    usize,
                    i64,
                ) -> *mut c_void = unsafe { std::mem::transmute(create) };
                let update_target: unsafe extern "C" fn(*mut c_void, i64) =
                    unsafe { std::mem::transmute(update) };
                let report_actual: unsafe extern "C" fn(*mut c_void, i64) =
                    unsafe { std::mem::transmute(report) };
                let close_session: unsafe extern "C" fn(*mut c_void) =
                    unsafe { std::mem::transmute(close) };
                let preferred_rate = library
                    .symbol("APerformanceHintManager_getPreferredUpdateRateNanos")
                    .map(|ptr| unsafe {
                        std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void) -> i64>(
                            ptr,
                        )
                    });
                return Some(Self {
                    library,
                    manager,
                    create_session,
                    update_target,
                    report_actual,
                    close_session,
                    preferred_rate,
                });
            }
            None
        }

        pub fn preferred_update_rate_ns(&self) -> Option<i64> {
            let function = self.preferred_rate?;
            // SAFETY: signature checked at load time; `manager` is the handle
            // the platform returned.
            let rate = unsafe { function(self.manager) };
            (rate > 0).then_some(rate)
        }

        /// `APerformanceHintManager_createSession`. Returns `0` on failure.
        pub fn create_session(&self, thread_ids: &[i32], target_work_ns: i64) -> usize {
            if thread_ids.is_empty() {
                return 0;
            }
            // SAFETY: the thread-id pointer is valid for the duration of the
            // call and the manager handle came from the platform.
            unsafe {
                (self.create_session)(
                    self.manager,
                    thread_ids.as_ptr(),
                    thread_ids.len(),
                    target_work_ns,
                ) as usize
            }
        }

        pub fn update_target(&self, session: usize, target_work_ns: i64) -> bool {
            if session == 0 || target_work_ns <= 0 {
                return false;
            }
            // SAFETY: `session` is a live handle returned by this adapter.
            unsafe { (self.update_target)(session as *mut c_void, target_work_ns) };
            true
        }

        pub fn report_actual(&self, session: usize, work_ns: i64) -> bool {
            if session == 0 || work_ns <= 0 {
                return false;
            }
            // SAFETY: `session` is a live handle returned by this adapter.
            unsafe { (self.report_actual)(session as *mut c_void, work_ns) };
            true
        }

        pub fn close(&self, session: usize) {
            if session != 0 {
                // SAFETY: closing a handle this adapter created, exactly once.
                unsafe { (self.close_session)(session as *mut c_void) };
            }
        }
    }

    /// `true` only when a library opens *and* every symbol of one spelling
    /// resolves. The handle is dropped immediately: the session state is owned
    /// by the Rust-side [`super::PerformanceHintManager`], not by this shim.
    pub fn load_performance_hint() -> bool {
        const PROBES: [(&str, &[&str]); 2] = [
            ("libandroid.so", REQUIRED_PERFORMANCE_HINT_SYMBOLS),
            (
                LEGACY_PERFORMANCE_HINT_LIBRARY,
                LEGACY_PERFORMANCE_HINT_SYMBOLS,
            ),
        ];
        PROBES.iter().any(|probe| {
            let (library_name, symbols) = *probe;
            let Some(library) = load_library(library_name) else {
                return false;
            };
            symbols.iter().all(|name| library.symbol(name).is_some())
        })
    }
}

// ---------------------------------------------------------------------------
// Vulkan device execution contract: instance/device/queue + dispatch symbols
// ---------------------------------------------------------------------------

/// Opaque native Vulkan handles, kept as `usize` so the host can describe a
/// device it obtained on the platform without linking `libvulkan.so`.
///
/// A complete set still only means "a device and a queue exist". It is not
/// evidence that any command was recorded or submitted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct VulkanHandles {
    pub instance: usize,
    pub physical_device: usize,
    pub device: usize,
    pub queue: usize,
    pub queue_family_index: u32,
}

impl VulkanHandles {
    pub const fn is_complete(&self) -> bool {
        self.instance != 0 && self.physical_device != 0 && self.device != 0 && self.queue != 0
    }
}

/// Entry points the fused-pixel dispatch path needs.
///
/// Instance-level creation, device-level pipeline setup, the three command
/// bindings the shader declares, `vkCmdDispatch`, the queue submit and the
/// fence the host waits on before reading the imported buffer back.
pub const REQUIRED_VULKAN_DISPATCH_SYMBOLS: &[&str] = &[
    "vkGetInstanceProcAddr",
    "vkCreateInstance",
    "vkEnumeratePhysicalDevices",
    "vkGetPhysicalDeviceProperties",
    "vkGetPhysicalDeviceQueueFamilyProperties",
    "vkCreateDevice",
    "vkGetDeviceQueue",
    "vkCreateShaderModule",
    "vkCreateComputePipelines",
    "vkAllocateCommandBuffers",
    "vkBeginCommandBuffer",
    "vkEndCommandBuffer",
    "vkCmdBindPipeline",
    "vkCmdBindDescriptorSets",
    "vkCmdPushConstants",
    "vkCmdDispatch",
    "vkQueueSubmit",
    "vkQueueWaitIdle",
    "vkCreateFence",
    "vkWaitForFences",
];

/// Resolved Vulkan entry points, by name. All-zero entries are unresolved.
///
/// The table is a *contract*: the dispatch executor may only be constructed
/// when [`VulkanDispatchBindings::is_dispatch_ready`] is `true`, so a partially
/// resolved loader can never be called through a null pointer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VulkanDispatchBindings {
    pub get_instance_proc_addr: usize,
    pub create_instance: usize,
    pub destroy_instance: usize,
    pub enumerate_physical_devices: usize,
    pub get_physical_device_properties: usize,
    pub get_physical_device_properties2: usize,
    pub enumerate_device_queue_family_properties: usize,
    pub create_device: usize,
    pub destroy_device: usize,
    pub get_device_queue: usize,
    pub create_shader_module: usize,
    pub create_compute_pipelines: usize,
    pub destroy_pipeline: usize,
    pub allocate_command_buffers: usize,
    pub begin_command_buffer: usize,
    pub end_command_buffer: usize,
    pub cmd_bind_pipeline: usize,
    pub cmd_bind_descriptor_sets: usize,
    pub cmd_push_constants: usize,
    pub cmd_dispatch: usize,
    pub queue_submit: usize,
    pub queue_wait_idle: usize,
    pub create_fence: usize,
    pub wait_for_fences: usize,
    pub destroy_fence: usize,
    pub device_wait_idle: usize,
}

impl VulkanDispatchBindings {
    /// Address of one entry point, `0` when the name is unknown or unresolved.
    pub fn slot(&self, name: &str) -> usize {
        match name {
            "vkGetInstanceProcAddr" => self.get_instance_proc_addr,
            "vkCreateInstance" => self.create_instance,
            "vkDestroyInstance" => self.destroy_instance,
            "vkEnumeratePhysicalDevices" => self.enumerate_physical_devices,
            "vkGetPhysicalDeviceProperties" => self.get_physical_device_properties,
            "vkGetPhysicalDeviceProperties2" => self.get_physical_device_properties2,
            "vkGetPhysicalDeviceQueueFamilyProperties" => {
                self.enumerate_device_queue_family_properties
            }
            "vkCreateDevice" => self.create_device,
            "vkDestroyDevice" => self.destroy_device,
            "vkGetDeviceQueue" => self.get_device_queue,
            "vkCreateShaderModule" => self.create_shader_module,
            "vkCreateComputePipelines" => self.create_compute_pipelines,
            "vkDestroyPipeline" => self.destroy_pipeline,
            "vkAllocateCommandBuffers" => self.allocate_command_buffers,
            "vkBeginCommandBuffer" => self.begin_command_buffer,
            "vkEndCommandBuffer" => self.end_command_buffer,
            "vkCmdBindPipeline" => self.cmd_bind_pipeline,
            "vkCmdBindDescriptorSets" => self.cmd_bind_descriptor_sets,
            "vkCmdPushConstants" => self.cmd_push_constants,
            "vkCmdDispatch" => self.cmd_dispatch,
            "vkQueueSubmit" => self.queue_submit,
            "vkQueueWaitIdle" => self.queue_wait_idle,
            "vkCreateFence" => self.create_fence,
            "vkWaitForFences" => self.wait_for_fences,
            "vkDestroyFence" => self.destroy_fence,
            "vkDeviceWaitIdle" => self.device_wait_idle,
            _ => 0,
        }
    }

    /// Names from [`REQUIRED_VULKAN_DISPATCH_SYMBOLS`] that did not resolve.
    pub fn missing_symbols(&self) -> Vec<&'static str> {
        REQUIRED_VULKAN_DISPATCH_SYMBOLS
            .iter()
            .copied()
            .filter(|name| self.slot(*name) == 0)
            .collect()
    }

    /// `true` only when every dispatch-path symbol resolved.
    pub fn is_dispatch_ready(&self) -> bool {
        self.missing_symbols().is_empty()
    }
}

/// How far the Vulkan executor has been proven to work on this device.
///
/// Ordering is meaningful: `Unavailable < Loaded < DeviceReady <
/// DispatchVerified`. Only the last level may be reported as GPU execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VulkanExecutionState {
    /// `libvulkan.so` or the dispatch symbols are missing.
    Unavailable,
    /// The symbol table resolved; no device/queue handle was attached.
    Loaded,
    /// Instance, physical device, device and queue are attached.
    DeviceReady,
    /// A real `vkCmdDispatch` / `vkQueueSubmit` / fence cycle was recorded.
    DispatchVerified,
}

/// Evidence from one real dispatch cycle on the fused-pixel pipeline.
///
/// Every field is filled by the native executor after the corresponding Vulkan
/// call returned. The receipt is refused unless the module was compiled, the
/// pipeline was created, dispatch/submit/fence all happened, and the
/// `AHardwareBuffer` acquire/release counts balance.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VulkanDispatchReceipt {
    /// `VkPhysicalDeviceProperties.deviceName` the dispatch ran on.
    pub device_name: String,
    pub shader_module_created: bool,
    pub pipeline_created: bool,
    pub dispatch_count: u64,
    pub queue_submit_ok: u64,
    pub fence_signaled: u64,
    pub hw_buffer_acquires: u64,
    pub hw_buffer_releases: u64,
    /// `vkCreatePipelineLayout` returned a non-null layout.
    pub pipeline_layout_created: bool,
    /// `vkAllocateDescriptorSets` returned the set the command buffer bound.
    pub descriptor_set_created: bool,
    /// `vkBeginCommandBuffer .. vkEndCommandBuffer` completed with a dispatch.
    pub command_buffer_recorded: bool,
}

impl VulkanDispatchReceipt {
    pub fn verify(&self) -> Result<(), &'static str> {
        if self.device_name.is_empty() {
            return Err("Vulkan dispatch receipt has no device name");
        }
        if !self.shader_module_created {
            return Err("Vulkan shader module was never created");
        }
        if !self.pipeline_created {
            return Err("Vulkan compute pipeline was never created");
        }
        if self.dispatch_count == 0 {
            return Err("vkCmdDispatch was never recorded");
        }
        if self.queue_submit_ok == 0 {
            return Err("vkQueueSubmit never completed successfully");
        }
        if self.fence_signaled == 0 {
            return Err("dispatch fence was never signaled");
        }
        if self.hw_buffer_acquires != self.hw_buffer_releases {
            return Err("AHardwareBuffer acquire/release counts differ");
        }
        if !self.pipeline_layout_created {
            return Err("Vulkan pipeline layout was never created");
        }
        if !self.descriptor_set_created {
            return Err("Vulkan descriptor set was never allocated");
        }
        if !self.command_buffer_recorded {
            return Err("Vulkan command buffer was never recorded");
        }
        Ok(())
    }

    /// Balanced `AHardwareBuffer` lifetime on top of a verified dispatch.
    pub fn is_buffer_lifetime_balanced(&self) -> bool {
        self.hw_buffer_acquires == self.hw_buffer_releases
    }
}

/// Loader + device + receipt bookkeeping for the Vulkan fused-pixel executor.
///
/// `load()` only resolves symbols; `attach_device` only stores handles;
/// `record_dispatch` only accepts a receipt that verifies. None of these
/// individually claims pixels ran.
#[derive(Debug, Default)]
pub struct VulkanExecutionSession {
    /// Kept open while `bindings` holds resolved addresses; never read again.
    #[cfg(target_os = "android")]
    #[allow(dead_code)]
    library: Option<crate::android_qnn_vulkan::sys::Library>,
    bindings: VulkanDispatchBindings,
    handles: VulkanHandles,
    loaded: bool,
    receipt: Option<VulkanDispatchReceipt>,
    rejected_receipts: u64,
}

impl VulkanExecutionSession {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn bindings(&self) -> &VulkanDispatchBindings {
        &self.bindings
    }

    pub fn handles(&self) -> VulkanHandles {
        self.handles
    }

    pub fn is_loaded(&self) -> bool {
        self.loaded
    }

    pub fn receipt(&self) -> Option<&VulkanDispatchReceipt> {
        self.receipt.as_ref()
    }

    /// Receipts refused for an incomplete or unverifiable dispatch cycle.
    pub fn rejected_receipts(&self) -> u64 {
        self.rejected_receipts
    }

    /// Resolve the Vulkan loader table. `false` on any host without
    /// `libvulkan.so` and on every non-Android host.
    pub fn load(&mut self) -> bool {
        #[cfg(target_os = "android")]
        {
            // Keep the loader open: the dispatch table holds its addresses.
            self.library = crate::android_qnn_vulkan::sys::open_vulkan_library();
            self.bindings = match self.library.as_ref() {
                Some(library) => crate::android_qnn_vulkan::sys::resolve_vulkan_dispatch(library),
                None => VulkanDispatchBindings::default(),
            };
            self.loaded = self.bindings.is_dispatch_ready();
        }
        #[cfg(not(target_os = "android"))]
        {
            self.bindings = VulkanDispatchBindings::default();
            self.loaded = false;
        }
        self.loaded
    }

    /// Attach the handles the platform created. Refused unless the symbol
    /// table already resolved and every handle is non-null.
    pub fn attach_device(&mut self, handles: VulkanHandles) -> Result<(), &'static str> {
        if !self.loaded {
            return Err("Vulkan loader is not available");
        }
        if !handles.is_complete() {
            return Err("Vulkan instance/device/queue handles are incomplete");
        }
        self.handles = handles;
        Ok(())
    }

    pub fn state(&self) -> VulkanExecutionState {
        if !self.loaded {
            return VulkanExecutionState::Unavailable;
        }
        match self.receipt.as_ref() {
            Some(receipt) if receipt.verify().is_ok() => VulkanExecutionState::DispatchVerified,
            _ if self.handles.is_complete() => VulkanExecutionState::DeviceReady,
            _ => VulkanExecutionState::Loaded,
        }
    }

    /// Accept a receipt from a real dispatch cycle. A malformed receipt is
    /// counted and rejected, never stored.
    pub fn record_dispatch(
        &mut self,
        receipt: VulkanDispatchReceipt,
    ) -> Result<(), &'static str> {
        if !self.loaded {
            self.rejected_receipts = self.rejected_receipts.saturating_add(1);
            return Err("Vulkan loader is not available");
        }
        if !self.handles.is_complete() {
            self.rejected_receipts = self.rejected_receipts.saturating_add(1);
            return Err("Vulkan device/queue handles are incomplete");
        }
        if let Err(reason) = receipt.verify() {
            self.rejected_receipts = self.rejected_receipts.saturating_add(1);
            return Err(reason);
        }
        self.receipt = Some(receipt);
        Ok(())
    }

    pub fn dispatch_verified(&self) -> bool {
        self.state() == VulkanExecutionState::DispatchVerified
    }

    /// Accept the native executor's receipt array
    /// (`nativeVulkanSelfTest`, [`VULKAN_NATIVE_RECEIPT_SLOTS`]).
    ///
    /// The array is parsed into a [`VulkanDispatchReceipt`] and then goes
    /// through the same strict verification as [`Self::record_dispatch`], so a
    /// partially created pipeline or a failed `VkResult` is refused here too.
    pub fn record_native_dispatch(
        &mut self,
        slots: &[i64],
        device_name: &str,
    ) -> Result<(), &'static str> {
        let report = VulkanNativeDispatchReport::from_slots(slots)?;
        let receipt = report.to_receipt(device_name)?;
        self.record_dispatch(receipt)
    }
}

/// Dispatch geometry actually handed to `vkCmdDispatch`.
///
/// `groups_x` covers a row in `local_size_x * pixels_per_invocation` pixels;
/// `groups_y` walks the frame in `tile_rows`-high bands, which is the only
/// place the candidate's `tile_rows` parameter reaches the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VulkanLaunchGeometry {
    /// Compiled shader `local_size_x`; must match the pipeline.
    pub local_size_x: u32,
    /// Candidate `workgroup_x` before the ADPF plan contracts it.
    pub workgroup_x: u32,
    /// Rows per dispatch band.
    pub tile_rows: u32,
    /// Pixels each invocation loads (1..=4, the shader's `vec_load`).
    pub pixels_per_invocation: u32,
    pub groups_x: u32,
    pub groups_y: u32,
    pub groups_z: u32,
}

fn ceil_div_u32(value: u32, divisor: u32) -> u32 {
    if divisor == 0 {
        return 0;
    }
    value / divisor + u32::from(value % divisor != 0)
}

impl VulkanLaunchGeometry {
    /// Derive the three `vkCmdDispatch` group counts. Refuses an empty frame or
    /// a non-Vulkan candidate instead of submitting a zero-sized grid.
    pub fn new(
        width: u32,
        height: u32,
        candidate: &VulkanCandidate,
        program: &AndroidShaderProgram,
        tile_rows: u32,
        pixels_per_invocation: u32,
    ) -> Result<Self, &'static str> {
        if width == 0 || height == 0 {
            return Err("Vulkan dispatch extent is empty");
        }
        if candidate.spec.backend != Backend::Vulkan {
            return Err("candidate is not a Vulkan candidate");
        }
        let pixels_per_invocation = pixels_per_invocation.clamp(1, 4);
        let local_size_x = program.local_size_x;
        if local_size_x == 0 {
            return Err("Vulkan shader local_size_x is zero");
        }
        let row_pixels = local_size_x.saturating_mul(pixels_per_invocation);
        let rows = tile_rows.max(1).min(height);
        Ok(Self {
            local_size_x,
            workgroup_x: candidate.workgroup_x,
            tile_rows: rows,
            pixels_per_invocation,
            groups_x: ceil_div_u32(width, row_pixels),
            groups_y: ceil_div_u32(height, rows),
            groups_z: 1,
        })
    }

    pub fn total_groups(&self) -> u64 {
        u64::from(self.groups_x) * u64::from(self.groups_y) * u64::from(self.groups_z)
    }

    /// The candidate width is only dispatchable when it equals the compiled
    /// shader width; otherwise the ADPF plan must contract it first.
    pub fn workgroup_matches_shader(&self) -> bool {
        self.workgroup_x == self.local_size_x
    }
}

/// Conservative, family-specific scheduling refinement.
///
/// The base selector ([`select_vulkan_candidate`]) still ignores SoC labels
/// completely. This policy is opt-in and may only *shrink* a candidate: it
/// clamps the width to the reported workgroup limit and to a family cap, and
/// lowers the tile height. It never enables an architecture, never raises a
/// precision, and never exceeds [`VulkanDeviceFeatures`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VulkanSchedulingPolicy {
    pub soc_family: AndroidSocFamily,
    /// Family cap on `workgroup_x` for the 32-wide wave.
    pub max_workgroup_x: u32,
    /// Granularity `tile_rows` is rounded down to.
    pub tile_rows_quantum: u32,
    /// Preferred tile height for this family; only used to shrink.
    pub preferred_tile_rows: u32,
}

impl VulkanSchedulingPolicy {
    /// Conservative caps per SoC family. Mali/Immortalis parts prefer shallow
    /// tiles because their shared-memory tile buffer is smaller; Xclipse
    /// (RDNA) and Adreno can hold a deeper band.
    pub const fn for_family(family: AndroidSocFamily) -> Self {
        match family {
            AndroidSocFamily::Snapdragon => Self {
                soc_family: family,
                max_workgroup_x: 256,
                tile_rows_quantum: 4,
                preferred_tile_rows: 64,
            },
            AndroidSocFamily::MediaTek => Self {
                soc_family: family,
                max_workgroup_x: 128,
                tile_rows_quantum: 4,
                preferred_tile_rows: 32,
            },
            AndroidSocFamily::Exynos => Self {
                soc_family: family,
                max_workgroup_x: 128,
                tile_rows_quantum: 4,
                preferred_tile_rows: 32,
            },
            AndroidSocFamily::Tensor => Self {
                soc_family: family,
                max_workgroup_x: 128,
                tile_rows_quantum: 4,
                preferred_tile_rows: 32,
            },
            AndroidSocFamily::Unknown => Self {
                soc_family: family,
                max_workgroup_x: 128,
                tile_rows_quantum: 4,
                preferred_tile_rows: 32,
            },
        }
    }

    /// Apply the family caps to a candidate that already passed every feature
    /// check. Monotone: the returned width and tile are never larger.
    pub fn apply(&self, mut candidate: VulkanCandidate, features: &VulkanDeviceFeatures) -> VulkanCandidate {
        let reported = features.max_workgroup_invocations;
        let limit = self
            .max_workgroup_x
            .min(reported.max(FUSION_WORKGROUPS[0]))
            .min(candidate.workgroup_x);
        let workgroup_x = snap_workgroup(limit);

        let capacity = max_tile_rows(features);
        let preferred = self.preferred_tile_rows.min(capacity).max(4);
        let quantum = self.tile_rows_quantum.max(1);
        let rows = candidate.tile_rows.min(preferred);
        let rows = ((rows / quantum) * quantum).clamp(4, 64);

        let shared_needed = rows.saturating_mul(64 * 8);
        let spec = CandidateSpec {
            max_shared_mem_bytes: shared_needed,
            max_threads_per_group: workgroup_x,
            ..candidate.spec.clone()
        };
        let reason = format!(
            "{}+soc:{}:{}x{}",
            candidate.reason,
            self.soc_family.as_str(),
            workgroup_x,
            rows
        );
        candidate.spec = spec;
        candidate.workgroup_x = workgroup_x;
        candidate.tile_rows = rows;
        candidate.reason = reason;
        candidate
    }
}

/// Round a width down to a declared [`FUSION_WORKGROUPS`] value (never up, so
/// a family cap cannot be exceeded).
fn snap_workgroup(value: u32) -> u32 {
    FUSION_WORKGROUPS
        .iter()
        .rev()
        .copied()
        .find(|width| *width <= value)
        .unwrap_or(FUSION_WORKGROUPS[0])
}

/// Shared-memory bound on the tile rows, using the same 8-bytes/pixel staging
/// estimate as [`choose_tile_rows`].
fn max_tile_rows(features: &VulkanDeviceFeatures) -> u32 {
    let per_row = 64u32 * 8;
    let rows = (features.max_shared_mem_bytes / 2 / per_row).clamp(4, 64);
    rows / 4 * 4
}

impl VulkanCandidate {
    /// Whether a declared parameter accepts `value`.
    pub fn param_accepted(&self, name: &str, value: u32) -> bool {
        self.spec
            .params
            .iter()
            .find(|bound| bound.name() == name)
            .is_some_and(|bound| bound.accepts_u32(value))
    }

    /// Every tunable the candidate carries must lie inside the bounds AutoTune
    /// searches; otherwise the registry row and the dispatch would disagree.
    pub fn params_valid(&self) -> bool {
        self.param_accepted("workgroup_x", self.workgroup_x)
            && self.param_accepted("tile_rows", self.tile_rows)
    }
}

/// Select a candidate and then apply the SoC family's conservative caps.
///
/// The family never bypasses a feature gate: [`select_vulkan_candidate`] runs
/// first and the policy can only shrink its result.
pub fn select_vulkan_candidate_for_soc(
    features: &VulkanDeviceFeatures,
    family: AndroidSocFamily,
) -> Result<VulkanCandidate, &'static str> {
    let candidate = select_vulkan_candidate(features)?;
    Ok(VulkanSchedulingPolicy::for_family(family).apply(candidate, features))
}

/// Refuse a Vulkan execution claim without a verified dispatch receipt.
///
/// `Strict` needs a real device execution receipt; `AutoFallback` still refuses
/// the Vulkan claim (and names the CPU reference) instead of silently letting
/// the caller report a GPU backend that never dispatched.
pub fn require_vulkan_execution_evidence(
    receipt: Option<&VulkanDispatchReceipt>,
    mode: ExecutionMode,
) -> Result<(), &'static str> {
    let verified = receipt.is_some_and(|receipt| receipt.verify().is_ok());
    if verified {
        return Ok(());
    }
    match mode {
        ExecutionMode::Strict => {
            Err("strict mode rejects Vulkan dispatch: no real device execution evidence")
        }
        ExecutionMode::AutoFallback => {
            Err("Vulkan dispatch is not verified; fall back to the CPU reference")
        }
    }
}

/// Session-level form of [`require_vulkan_execution_evidence`]. `DeviceReady`
/// (symbols + handles) is deliberately insufficient in both modes.
pub fn require_dispatch_evidence(
    session: &VulkanExecutionSession,
    mode: ExecutionMode,
) -> Result<(), &'static str> {
    if session.dispatch_verified() {
        return Ok(());
    }
    match mode {
        ExecutionMode::Strict => {
            Err("strict mode rejects Vulkan dispatch: no real device execution evidence")
        }
        ExecutionMode::AutoFallback => {
            Err("Vulkan dispatch is not verified; fall back to the CPU reference")
        }
    }
}

// ---------------------------------------------------------------------------
// G02: compute pipeline, descriptor set, command buffer, submit and fence
// ---------------------------------------------------------------------------
//
// The native executor owns the real `VkDevice`. Everything below is the
// host-checkable *shape* of the calls it must make, in the order it must make
// them. Nothing here calls Vulkan: the types validate a plan and a recorded
// command sequence, and the receipt only reaches `DispatchVerified` once the
// native side reports that each object was created and each step returned
// `VK_SUCCESS`.

/// Descriptor binding indices declared by both fused-pixel shader variants.
pub const VULKAN_BINDING_UNIFORMS: u32 = 0;
pub const VULKAN_BINDING_LUT_BLOB: u32 = 1;
pub const VULKAN_BINDING_SRC: u32 = 2;
pub const VULKAN_BINDING_DST: u32 = 3;
pub const VULKAN_BINDING_LUT3D_F16: u32 = 4;

/// Descriptor set both sources declare (`set = 0`).
pub const VULKAN_DESCRIPTOR_SET_INDEX: u32 = 0;

/// `constant_id` of the reported subgroup width in the Adreno source.
pub const VULKAN_SPEC_CONST_SUBGROUP_SIZE: u32 = 0;

/// Largest push-constant block the Vulkan core guarantees (`maxPushConstantsSize`
/// is at least this).
pub const VULKAN_MAX_PUSH_CONSTANT_BYTES: u32 = 128;

/// `VkDescriptorType::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER`.
pub const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;

/// Kernel entry point both sources export.
pub const VULKAN_FUSION_ENTRY_POINT: &str = "main";

/// Descriptor roles in the fused-pixel shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VulkanDescriptorClass {
    /// `readonly buffer` in the shader.
    StorageBufferReadOnly,
    /// `writeonly buffer` in the shader.
    StorageBufferWriteOnly,
}

impl VulkanDescriptorClass {
    /// `VkDescriptorType` value for this binding.
    pub const fn vk_descriptor_type(self) -> u32 {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StorageBufferReadOnly => "storage_buffer_readonly",
            Self::StorageBufferWriteOnly => "storage_buffer_writeonly",
        }
    }
}

/// One `VkDescriptorSetLayoutBinding` the pipeline layout declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VulkanDescriptorBinding {
    pub binding: u32,
    pub class: VulkanDescriptorClass,
    /// Smallest `VkBuffer` size this binding may point at.
    pub min_bytes: u64,
}

/// What the host must create before `vkCmdDispatch` is legal.
///
/// Derived from the *selected shader program* and the *reported device
/// features*, so a pipeline can never be built for a source the device cannot
/// run. `bindings` order matches the binding indices, and binding 4 exists only
/// for the `AURORA_PF_FP16` variant, exactly like the source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanPipelinePlan {
    pub variant: AndroidShaderVariant,
    pub entry_point: &'static str,
    /// `layout(local_size_x = ...)`; must equal the compiled module's value.
    pub local_size_x: u32,
    pub set_index: u32,
    pub bindings: Vec<VulkanDescriptorBinding>,
    /// Bytes of `vkCmdPushConstants`. Zero: every parameter travels in binding 0.
    pub push_constant_bytes: u32,
    /// `(constant_id, value)` pairs for `VkSpecializationInfo`.
    pub specialization: Vec<(u32, u32)>,
    pub uses_fp16_lut_tables: bool,
}

impl VulkanPipelinePlan {
    /// Build the plan for one selected program.
    ///
    /// Refuses a plan the device cannot legally run: a local size above the
    /// reported workgroup limit, an Adreno 64-wide pipeline on a device that
    /// does not report a 64-wide subgroup, an FP16 LUT table without FP16
    /// storage, or an empty dispatch extent.
    pub fn for_program(
        program: &AndroidShaderProgram,
        features: &VulkanDeviceFeatures,
        extent_pixels: u64,
    ) -> Result<Self, &'static str> {
        if program.local_size_x == 0 {
            return Err("Vulkan shader local_size_x is zero");
        }
        if features.max_workgroup_invocations == 0 {
            return Err("vulkan workgroup limit was not reported");
        }
        if program.local_size_x > features.max_workgroup_invocations {
            return Err("Vulkan shader local_size_x exceeds the reported workgroup limit");
        }
        if extent_pixels == 0 {
            return Err("Vulkan dispatch extent is empty");
        }
        let pixel_bytes = extent_pixels.saturating_mul(4);
        let mut bindings = Vec::with_capacity(5);
        bindings.push(VulkanDescriptorBinding {
            binding: VULKAN_BINDING_UNIFORMS,
            class: VulkanDescriptorClass::StorageBufferReadOnly,
            min_bytes: PIXEL_FUSION_UNIFORMS_BYTES as u64,
        });
        bindings.push(VulkanDescriptorBinding {
            binding: VULKAN_BINDING_LUT_BLOB,
            class: VulkanDescriptorClass::StorageBufferReadOnly,
            // One 32-bit word keeps the binding legal for a LUT-less chain.
            min_bytes: 4,
        });
        bindings.push(VulkanDescriptorBinding {
            binding: VULKAN_BINDING_SRC,
            class: VulkanDescriptorClass::StorageBufferReadOnly,
            min_bytes: pixel_bytes,
        });
        bindings.push(VulkanDescriptorBinding {
            binding: VULKAN_BINDING_DST,
            class: VulkanDescriptorClass::StorageBufferWriteOnly,
            min_bytes: pixel_bytes,
        });

        let mut specialization: Vec<(u32, u32)> = Vec::new();
        if program.variant == AndroidShaderVariant::AdrenoSubgroup64 {
            // The Adreno module is only legal on a real 64-wide subgroup, and
            // the specialisation constant must carry the width the device
            // reports, not a constant the host wishes for.
            if !features.supports_subgroup || features.subgroup_size != 64 {
                return Err("Adreno subgroup-64 pipeline needs a reported 64-wide subgroup");
            }
            specialization.push((VULKAN_SPEC_CONST_SUBGROUP_SIZE, features.subgroup_size));
        }

        if program.uses_fp16_lut_tables {
            if !(features.supports_fp16_storage && features.supports_fp16_arithmetic) {
                return Err("FP16 LUT tables need reported FP16 storage and arithmetic");
            }
            bindings.push(VulkanDescriptorBinding {
                binding: VULKAN_BINDING_LUT3D_F16,
                class: VulkanDescriptorClass::StorageBufferReadOnly,
                // One RGB float16 triple.
                min_bytes: 6,
            });
        }

        Ok(Self {
            variant: program.variant,
            entry_point: VULKAN_FUSION_ENTRY_POINT,
            local_size_x: program.local_size_x,
            set_index: VULKAN_DESCRIPTOR_SET_INDEX,
            bindings,
            push_constant_bytes: 0,
            specialization,
            uses_fp16_lut_tables: program.uses_fp16_lut_tables,
        })
    }

    pub fn binding(&self, binding: u32) -> Option<&VulkanDescriptorBinding> {
        self.bindings.iter().find(|entry| entry.binding == binding)
    }

    /// Every declared binding is unique, uses a storage buffer, and carries a
    /// legal minimum size.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.entry_point.is_empty() {
            return Err("Vulkan pipeline has no entry point");
        }
        if self.local_size_x == 0 {
            return Err("Vulkan pipeline local_size_x is zero");
        }
        if self.push_constant_bytes > VULKAN_MAX_PUSH_CONSTANT_BYTES
            || self.push_constant_bytes % 4 != 0
        {
            return Err("Vulkan push-constant range is invalid");
        }
        let mut seen: Vec<u32> = Vec::with_capacity(self.bindings.len());
        for binding in &self.bindings {
            if seen.contains(&binding.binding) {
                return Err("Vulkan descriptor layout declares a duplicate binding");
            }
            if binding.class.vk_descriptor_type() != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER {
                return Err("Vulkan fused pipeline only declares storage buffers");
            }
            if binding.min_bytes == 0 {
                return Err("Vulkan descriptor binding has an empty minimum size");
            }
            seen.push(binding.binding);
        }
        for required in [
            VULKAN_BINDING_UNIFORMS,
            VULKAN_BINDING_LUT_BLOB,
            VULKAN_BINDING_SRC,
            VULKAN_BINDING_DST,
        ] {
            if !seen.contains(&required) {
                return Err("Vulkan descriptor layout is missing a fused-pixel binding");
            }
        }
        let has_f16 = seen.contains(&VULKAN_BINDING_LUT3D_F16);
        if has_f16 != self.uses_fp16_lut_tables {
            return Err("Vulkan descriptor layout disagrees with the FP16 LUT variant");
        }
        if self.variant == AndroidShaderVariant::AdrenoSubgroup64 && self.specialization.is_empty()
        {
            return Err("Adreno subgroup-64 pipeline is missing its specialisation constant");
        }
        Ok(())
    }

    /// Total descriptor bytes a pool of one set must reserve.
    pub fn descriptor_bytes(&self) -> u64 {
        self.bindings
            .iter()
            .fold(0u64, |total, binding| total.saturating_add(binding.min_bytes))
    }
}

/// One recorded `vkCmd*` call, in recording order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VulkanCommand {
    BindPipeline,
    BindDescriptorSet { set: u32 },
    PushConstants { bytes: u32 },
    Dispatch { groups_x: u32, groups_y: u32, groups_z: u32 },
}

/// Strict `vkBeginCommandBuffer .. vkEndCommandBuffer` recorder.
///
/// The ordering rules are the ones the validation layers enforce: a pipeline is
/// bound once, its descriptor set only after it, and `vkCmdDispatch` only after
/// both. Recording never executes anything.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VulkanCommandRecorder {
    begun: bool,
    ended: bool,
    pipeline_bound: bool,
    descriptor_bound: bool,
    dispatch_count: u64,
    commands: Vec<VulkanCommand>,
}

impl VulkanCommandRecorder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn begin(&mut self) -> Result<(), &'static str> {
        if self.begun && !self.ended {
            return Err("Vulkan command buffer is already recording");
        }
        self.begun = true;
        self.ended = false;
        self.pipeline_bound = false;
        self.descriptor_bound = false;
        self.dispatch_count = 0;
        self.commands.clear();
        Ok(())
    }

    pub fn bind_pipeline(&mut self) -> Result<(), &'static str> {
        if !self.begun || self.ended {
            return Err("Vulkan command buffer is not recording");
        }
        if self.pipeline_bound {
            return Err("Vulkan compute pipeline is already bound");
        }
        self.pipeline_bound = true;
        self.commands.push(VulkanCommand::BindPipeline);
        Ok(())
    }

    pub fn bind_descriptor_set(&mut self, set: u32) -> Result<(), &'static str> {
        if !self.begun || self.ended {
            return Err("Vulkan command buffer is not recording");
        }
        if !self.pipeline_bound {
            return Err("Vulkan pipeline must be bound before its descriptor set");
        }
        if self.descriptor_bound {
            return Err("Vulkan descriptor set is already bound");
        }
        self.descriptor_bound = true;
        self.commands.push(VulkanCommand::BindDescriptorSet { set });
        Ok(())
    }

    pub fn push_constants(&mut self, bytes: u32) -> Result<(), &'static str> {
        if !self.begun || self.ended {
            return Err("Vulkan command buffer is not recording");
        }
        if !self.pipeline_bound {
            return Err("Vulkan pipeline must be bound before push constants");
        }
        if bytes == 0 || bytes % 4 != 0 || bytes > VULKAN_MAX_PUSH_CONSTANT_BYTES {
            return Err("Vulkan push-constant range is invalid");
        }
        self.commands.push(VulkanCommand::PushConstants { bytes });
        Ok(())
    }

    pub fn dispatch(&mut self, geometry: &VulkanLaunchGeometry) -> Result<(), &'static str> {
        if !self.begun || self.ended {
            return Err("Vulkan command buffer is not recording");
        }
        if !self.pipeline_bound {
            return Err("Vulkan pipeline must be bound before vkCmdDispatch");
        }
        if !self.descriptor_bound {
            return Err("Vulkan descriptor set must be bound before vkCmdDispatch");
        }
        if geometry.groups_x == 0 || geometry.groups_y == 0 || geometry.groups_z == 0 {
            return Err("Vulkan dispatch grid is empty");
        }
        self.dispatch_count = self.dispatch_count.saturating_add(1);
        self.commands.push(VulkanCommand::Dispatch {
            groups_x: geometry.groups_x,
            groups_y: geometry.groups_y,
            groups_z: geometry.groups_z,
        });
        Ok(())
    }

    pub fn end(&mut self) -> Result<(), &'static str> {
        if !self.begun || self.ended {
            return Err("Vulkan command buffer is not recording");
        }
        if self.dispatch_count == 0 {
            return Err("Vulkan command buffer recorded no dispatch");
        }
        self.ended = true;
        Ok(())
    }

    pub fn is_recording(&self) -> bool {
        self.begun && !self.ended
    }

    /// `true` only after a successful `end()`.
    pub fn is_recorded(&self) -> bool {
        self.begun && self.ended
    }

    pub fn dispatch_count(&self) -> u64 {
        self.dispatch_count
    }

    pub fn commands(&self) -> &[VulkanCommand] {
        &self.commands
    }
}

/// Result of `vkWaitForFences(VK_TRUE, timeout)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VulkanFenceWait {
    Signaled,
    TimedOut,
    DeviceLost,
}

/// `vkQueueSubmit` + `vkWaitForFences` bookkeeping.
///
/// A fence only counts once the platform reports it signaled; a timeout or a
/// device-loss result is an error, never a silent success.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VulkanFenceCycle {
    submitted: u64,
    submit_failures: u64,
    waits: u64,
    timeouts: u64,
    signals: u64,
}

impl VulkanFenceCycle {
    pub fn new() -> Self {
        Self::default()
    }

    /// `vkQueueSubmit` returned `VK_SUCCESS`.
    pub fn on_submit(&mut self, vk_success: bool) -> Result<(), &'static str> {
        if !vk_success {
            self.submit_failures = self.submit_failures.saturating_add(1);
            return Err("vkQueueSubmit returned a failure");
        }
        self.submitted = self.submitted.saturating_add(1);
        Ok(())
    }

    /// `vkWaitForFences` result.
    pub fn on_wait(&mut self, wait: VulkanFenceWait) -> Result<(), &'static str> {
        self.waits = self.waits.saturating_add(1);
        match wait {
            VulkanFenceWait::Signaled => {
                self.signals = self.signals.saturating_add(1);
                Ok(())
            }
            VulkanFenceWait::TimedOut => {
                self.timeouts = self.timeouts.saturating_add(1);
                Err("vkWaitForFences timed out")
            }
            VulkanFenceWait::DeviceLost => Err("vkWaitForFences reported device loss"),
        }
    }

    pub fn submitted(&self) -> u64 {
        self.submitted
    }

    pub fn submit_failures(&self) -> u64 {
        self.submit_failures
    }

    pub fn waits(&self) -> u64 {
        self.waits
    }

    pub fn timeouts(&self) -> u64 {
        self.timeouts
    }

    pub fn signals(&self) -> u64 {
        self.signals
    }

    /// Every submit was observed signaling exactly once and nothing timed out.
    pub fn is_balanced(&self) -> bool {
        self.submitted > 0 && self.submitted == self.signals && self.timeouts == 0
    }
}

/// Pipeline identity the driver caches on (shader bytes + specialisation +
/// driver). A cache hit never proves execution; it only avoids a recompile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VulkanPipelineCacheKey {
    pub shader_digest: [u8; 32],
    pub driver_version: u32,
    pub api_version: u32,
    pub local_size_x: u32,
    /// `0` when the program does not read a subgroup width.
    pub subgroup_size: u32,
    pub fp16_lut_tables: bool,
}

impl VulkanPipelineCacheKey {
    pub fn new(program: &AndroidShaderProgram, features: &VulkanDeviceFeatures) -> Self {
        let mut buffer = Vec::with_capacity(program.source.len() + 32);
        buffer.extend_from_slice(b"aurora.vk.pipeline.v1");
        buffer.push(0);
        buffer.push(match program.variant {
            AndroidShaderVariant::AdrenoSubgroup64 => 0,
            AndroidShaderVariant::Wave32Fp32 => 1,
        });
        buffer.push(u8::from(program.uses_fp16_lut_tables));
        buffer.extend_from_slice(&program.local_size_x.to_le_bytes());
        buffer.extend_from_slice(program.source.as_bytes());
        Self {
            shader_digest: crate::model_sha256::sha256(&buffer),
            driver_version: features.driver_version,
            api_version: features.api_version,
            local_size_x: program.local_size_x,
            subgroup_size: if features.supports_subgroup {
                features.subgroup_size
            } else {
                0
            },
            fp16_lut_tables: program.uses_fp16_lut_tables,
        }
    }
}

// ---------------------------------------------------------------------------
// Per-architecture legality of the dispatch parameters
// ---------------------------------------------------------------------------

/// Conservative per-family dispatch facts.
///
/// `FUSION_WORKGROUPS` is the set a candidate may carry; the reported device
/// limits are still checked separately and always win. The profile never
/// *enables* a candidate: [`validate_vulkan_candidate`] only refuses ones the
/// family/wavefront combination cannot run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VulkanArchitectureProfile {
    pub architecture: AndroidGpuArchitecture,
    /// Subgroup/wavefront width the family reports in practice.
    pub wave_width: u32,
    /// Family cap on `workgroup_x`. A candidate wider than this is not built
    /// even if the API limit allows it, because the family's occupancy drops
    /// and the shader's per-invocation cost stops amortising.
    pub max_workgroup_ceiling: u32,
    /// Whether the family ships FP16 storage on its high-end parts. A hint for
    /// telemetry only: dispatch always uses the reported feature bits.
    pub fp16_by_default: bool,
    /// `tile_rows` must be a multiple of this.
    pub tile_rows_quantum: u32,
    /// Whether a 64-wide subgroup pipeline may exist at all.
    pub supports_wave64: bool,
}

pub fn vulkan_architecture_profile(
    architecture: AndroidGpuArchitecture,
) -> VulkanArchitectureProfile {
    match architecture {
        AndroidGpuArchitecture::Adreno => VulkanArchitectureProfile {
            architecture,
            wave_width: 64,
            max_workgroup_ceiling: 1024,
            fp16_by_default: true,
            tile_rows_quantum: 4,
            supports_wave64: true,
        },
        AndroidGpuArchitecture::Mali => VulkanArchitectureProfile {
            architecture,
            wave_width: 32,
            max_workgroup_ceiling: 256,
            fp16_by_default: false,
            tile_rows_quantum: 4,
            supports_wave64: false,
        },
        AndroidGpuArchitecture::Immortalis => VulkanArchitectureProfile {
            architecture,
            wave_width: 32,
            max_workgroup_ceiling: 256,
            fp16_by_default: true,
            tile_rows_quantum: 4,
            supports_wave64: false,
        },
        AndroidGpuArchitecture::Xclipse => VulkanArchitectureProfile {
            architecture,
            wave_width: 64,
            max_workgroup_ceiling: 1024,
            fp16_by_default: true,
            tile_rows_quantum: 4,
            supports_wave64: true,
        },
        AndroidGpuArchitecture::Generic => VulkanArchitectureProfile {
            architecture,
            wave_width: 32,
            max_workgroup_ceiling: 256,
            fp16_by_default: false,
            tile_rows_quantum: 4,
            supports_wave64: false,
        },
    }
}

/// Subgroup width the device reports, or the family hint when it reports none.
pub fn reported_wave_width(features: &VulkanDeviceFeatures) -> u32 {
    if features.supports_subgroup && features.subgroup_size > 0 {
        features.subgroup_size
    } else {
        features.architecture.preferred_subgroup_hint()
    }
}

/// Refuse a candidate the reported device cannot legally dispatch.
///
/// This is the gate the native executor must call before it creates a pipeline
/// or records a command buffer. It is stricter than
/// [`select_vulkan_candidate`]: it also checks that the width is a declared
/// fusion width, a multiple of the reported wavefront, and inside the family
/// ceiling, and that the tile respects the family quantum and the reported
/// shared-memory size.
pub fn validate_vulkan_candidate(
    candidate: &VulkanCandidate,
    features: &VulkanDeviceFeatures,
) -> Result<(), &'static str> {
    if candidate.spec.backend != Backend::Vulkan {
        return Err("candidate is not a Vulkan candidate");
    }
    if !features.driver_ready {
        return Err("vulkan driver not ready");
    }
    if features.max_workgroup_invocations == 0 {
        return Err("vulkan workgroup limit was not reported");
    }
    let profile = vulkan_architecture_profile(features.architecture);
    if !FUSION_WORKGROUPS.contains(&candidate.workgroup_x) {
        return Err("workgroup_x is not a declared fusion width");
    }
    if candidate.workgroup_x > features.max_workgroup_invocations {
        return Err("workgroup_x exceeds the reported workgroup limit");
    }
    if candidate.workgroup_x > profile.max_workgroup_ceiling {
        return Err("workgroup_x exceeds the architecture ceiling");
    }
    let wave = reported_wave_width(features);
    if wave == 0 || candidate.workgroup_x % wave != 0 {
        return Err("workgroup_x is not a multiple of the reported wavefront");
    }
    if candidate.tile_rows < 4 || candidate.tile_rows > 64 {
        return Err("tile_rows is outside the declared range");
    }
    let quantum = profile.tile_rows_quantum.max(1);
    if candidate.tile_rows % quantum != 0 {
        return Err("tile_rows is not a multiple of the architecture quantum");
    }
    let shared_needed = u64::from(candidate.tile_rows) * 64 * 8;
    if shared_needed > u64::from(features.max_shared_mem_bytes) {
        return Err("tile_rows exceeds the reported shared memory");
    }
    if candidate.precision == Precision::Fp16
        && !(features.supports_fp16_storage && features.supports_fp16_arithmetic)
    {
        return Err("FP16 candidate without reported FP16 storage and arithmetic");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Receipt the native Vulkan executor fills in
// ---------------------------------------------------------------------------
//
// Layout shared with `native/android/aurora_jni.cpp`
// (`nativeVulkanSelfTest`). The array is `i64` because that is what a JNI
// `jlongArray` carries; the Rust side parses it back into the typed receipt.

/// Wire ABI of [`VULKAN_NATIVE_RECEIPT_SLOTS`].
pub const VULKAN_NATIVE_RECEIPT_ABI: i64 = 1;
/// Slots in the native Vulkan receipt array.
pub const VULKAN_NATIVE_RECEIPT_SLOTS: usize = 14;

/// Receipt slot indices.
pub const VULKAN_SLOT_ABI: usize = 0;
pub const VULKAN_SLOT_STATUS: usize = 1;
pub const VULKAN_SLOT_STAGE: usize = 2;
pub const VULKAN_SLOT_VK_RESULT: usize = 3;
pub const VULKAN_SLOT_ARCHITECTURE: usize = 4;
pub const VULKAN_SLOT_SUBGROUP_SIZE: usize = 5;
pub const VULKAN_SLOT_MAX_WORKGROUP: usize = 6;
pub const VULKAN_SLOT_MAX_SHARED_MEM: usize = 7;
pub const VULKAN_SLOT_DISPATCH_COUNT: usize = 8;
pub const VULKAN_SLOT_SUBMIT_OK: usize = 9;
pub const VULKAN_SLOT_FENCE_SIGNALED: usize = 10;
pub const VULKAN_SLOT_HW_ACQUIRES: usize = 11;
pub const VULKAN_SLOT_HW_RELEASES: usize = 12;
pub const VULKAN_SLOT_FLAGS: usize = 13;

/// Flag bits in [`VULKAN_SLOT_FLAGS`].
pub const VULKAN_FLAG_SHADER_MODULE: i64 = 1 << 0;
pub const VULKAN_FLAG_PIPELINE_LAYOUT: i64 = 1 << 1;
pub const VULKAN_FLAG_PIPELINE: i64 = 1 << 2;
pub const VULKAN_FLAG_DESCRIPTOR_POOL: i64 = 1 << 3;
pub const VULKAN_FLAG_DESCRIPTOR_SET: i64 = 1 << 4;
pub const VULKAN_FLAG_COMMAND_RECORDED: i64 = 1 << 5;
pub const VULKAN_FLAG_SUBMITTED: i64 = 1 << 6;
pub const VULKAN_FLAG_FENCE_WAITED: i64 = 1 << 7;
pub const VULKAN_FLAG_READBACK: i64 = 1 << 8;

/// Architecture codes in [`VULKAN_SLOT_ARCHITECTURE`].
pub const VULKAN_ARCH_ADRENO: i64 = 0;
pub const VULKAN_ARCH_MALI: i64 = 1;
pub const VULKAN_ARCH_IMMORTALIS: i64 = 2;
pub const VULKAN_ARCH_XCLIPSE: i64 = 3;
pub const VULKAN_ARCH_GENERIC: i64 = 4;

/// `true` when `slots` can be parsed as the current native Vulkan ABI.
pub fn vulkan_receipt_abi_supported(slots: &[i64]) -> bool {
    slots.len() >= VULKAN_NATIVE_RECEIPT_SLOTS
        && slots[VULKAN_SLOT_ABI] == VULKAN_NATIVE_RECEIPT_ABI
}

/// Parsed native Vulkan receipt. Parsing proves only that the executor wrote
/// the fields; [`VulkanNativeDispatchReport::to_receipt`] still verifies the
/// flag set and the counters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanNativeDispatchReport {
    pub status: i64,
    pub stage: i64,
    pub vk_result: i64,
    pub architecture_code: i64,
    pub subgroup_size: u32,
    pub max_workgroup_invocations: u32,
    pub max_shared_mem_bytes: u32,
    pub dispatch_count: u64,
    pub queue_submit_ok: u64,
    pub fence_signaled: u64,
    pub hw_buffer_acquires: u64,
    pub hw_buffer_releases: u64,
    pub flags: i64,
}

fn non_negative(value: i64) -> u64 {
    if value > 0 {
        value as u64
    } else {
        0
    }
}

impl VulkanNativeDispatchReport {
    pub fn from_slots(slots: &[i64]) -> Result<Self, &'static str> {
        if slots.len() < VULKAN_NATIVE_RECEIPT_SLOTS {
            return Err("Vulkan native receipt is shorter than the ABI");
        }
        if slots[VULKAN_SLOT_ABI] != VULKAN_NATIVE_RECEIPT_ABI {
            return Err("Vulkan native receipt ABI version is unsupported");
        }
        Ok(Self {
            status: slots[VULKAN_SLOT_STATUS],
            stage: slots[VULKAN_SLOT_STAGE],
            vk_result: slots[VULKAN_SLOT_VK_RESULT],
            architecture_code: slots[VULKAN_SLOT_ARCHITECTURE],
            subgroup_size: non_negative(slots[VULKAN_SLOT_SUBGROUP_SIZE]) as u32,
            max_workgroup_invocations: non_negative(slots[VULKAN_SLOT_MAX_WORKGROUP]) as u32,
            max_shared_mem_bytes: non_negative(slots[VULKAN_SLOT_MAX_SHARED_MEM]) as u32,
            dispatch_count: non_negative(slots[VULKAN_SLOT_DISPATCH_COUNT]),
            queue_submit_ok: non_negative(slots[VULKAN_SLOT_SUBMIT_OK]),
            fence_signaled: non_negative(slots[VULKAN_SLOT_FENCE_SIGNALED]),
            hw_buffer_acquires: non_negative(slots[VULKAN_SLOT_HW_ACQUIRES]),
            hw_buffer_releases: non_negative(slots[VULKAN_SLOT_HW_RELEASES]),
            flags: slots[VULKAN_SLOT_FLAGS],
        })
    }

    pub fn has_flag(&self, flag: i64) -> bool {
        self.flags & flag == flag
    }

    pub fn architecture(&self) -> Option<AndroidGpuArchitecture> {
        match self.architecture_code {
            VULKAN_ARCH_ADRENO => Some(AndroidGpuArchitecture::Adreno),
            VULKAN_ARCH_MALI => Some(AndroidGpuArchitecture::Mali),
            VULKAN_ARCH_IMMORTALIS => Some(AndroidGpuArchitecture::Immortalis),
            VULKAN_ARCH_XCLIPSE => Some(AndroidGpuArchitecture::Xclipse),
            VULKAN_ARCH_GENERIC => Some(AndroidGpuArchitecture::Generic),
            _ => None,
        }
    }

    /// Convert into the typed receipt. `device_name` comes from
    /// `nativeVulkanDeviceName`; the array carries no strings.
    ///
    /// Refuses a report that did not reach a real dispatch: a non-zero status, a
    /// non-zero `VkResult`, or any of the pipeline/descriptor/command/submit/
    /// fence flags missing.
    pub fn to_receipt(&self, device_name: &str) -> Result<VulkanDispatchReceipt, &'static str> {
        if self.status != 0 {
            return Err("Vulkan native executor reported a non-zero status");
        }
        if self.vk_result != 0 {
            return Err("Vulkan native executor reported a failed VkResult");
        }
        if device_name.is_empty() {
            return Err("Vulkan dispatch receipt has no device name");
        }
        for (flag, message) in [
            (VULKAN_FLAG_SHADER_MODULE, "Vulkan shader module was never created"),
            (
                VULKAN_FLAG_PIPELINE_LAYOUT,
                "Vulkan pipeline layout was never created",
            ),
            (
                VULKAN_FLAG_PIPELINE,
                "Vulkan compute pipeline was never created",
            ),
            (
                VULKAN_FLAG_DESCRIPTOR_SET,
                "Vulkan descriptor set was never allocated",
            ),
            (
                VULKAN_FLAG_COMMAND_RECORDED,
                "Vulkan command buffer was never recorded",
            ),
        ] {
            if !self.has_flag(flag) {
                return Err(message);
            }
        }
        let receipt = VulkanDispatchReceipt {
            device_name: device_name.to_string(),
            shader_module_created: self.has_flag(VULKAN_FLAG_SHADER_MODULE),
            pipeline_created: self.has_flag(VULKAN_FLAG_PIPELINE),
            dispatch_count: self.dispatch_count,
            queue_submit_ok: self.queue_submit_ok,
            fence_signaled: self.fence_signaled,
            hw_buffer_acquires: self.hw_buffer_acquires,
            hw_buffer_releases: self.hw_buffer_releases,
            pipeline_layout_created: self.has_flag(VULKAN_FLAG_PIPELINE_LAYOUT),
            descriptor_set_created: self.has_flag(VULKAN_FLAG_DESCRIPTOR_SET),
            command_buffer_recorded: self.has_flag(VULKAN_FLAG_COMMAND_RECORDED),
        };
        receipt.verify()?;
        Ok(receipt)
    }
}

// ---------------------------------------------------------------------------
// AHardwareBuffer lifetime synchronization
// ---------------------------------------------------------------------------

/// Pixel formats the fused pipeline imports through
/// `VK_ANDROID_external_memory_android_hardware_buffer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HardwareBufferFormat {
    Rgba8Unorm,
    Rgba8Srgb,
    Rgba16Float,
}

impl HardwareBufferFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rgba8Unorm => "rgba8_unorm",
            Self::Rgba8Srgb => "rgba8_srgb",
            Self::Rgba16Float => "rgba16_float",
        }
    }

    pub const fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::Rgba8Unorm | Self::Rgba8Srgb => 4,
            Self::Rgba16Float => 8,
        }
    }
}

/// Importable buffer description. `stride_bytes` must come from
/// `AHardwareBuffer_describe`, not from `width * bpp`, because vendor
/// allocators pad rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HardwareBufferDescriptor {
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub format: HardwareBufferFormat,
    pub stride_bytes: u32,
    pub sampled_image_usage: bool,
    pub color_attachment_usage: bool,
}

impl Default for HardwareBufferDescriptor {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            layers: 1,
            format: HardwareBufferFormat::Rgba8Unorm,
            stride_bytes: 0,
            sampled_image_usage: false,
            color_attachment_usage: false,
        }
    }
}

impl HardwareBufferDescriptor {
    /// Whether the descriptor can be imported as a Vulkan image on this device.
    pub fn validate(&self, features: &VulkanDeviceFeatures) -> Result<(), &'static str> {
        if self.width == 0 || self.height == 0 {
            return Err("AHardwareBuffer extent is empty");
        }
        if self.layers == 0 {
            return Err("AHardwareBuffer layer count is zero");
        }
        if self.width > features.max_image_dimension || self.height > features.max_image_dimension {
            return Err("AHardwareBuffer exceeds the device max image dimension");
        }
        if !self.sampled_image_usage && !self.color_attachment_usage {
            return Err("AHardwareBuffer declares no GPU usage");
        }
        let minimum_stride = self.width.saturating_mul(self.format.bytes_per_pixel());
        if self.stride_bytes < minimum_stride {
            return Err("AHardwareBuffer stride is smaller than the row extent");
        }
        Ok(())
    }

    /// Bytes one layer occupies, `stride * height` in 64-bit arithmetic.
    pub fn layer_bytes(&self) -> u64 {
        u64::from(self.stride_bytes) * u64::from(self.height)
    }

    pub fn total_bytes(&self) -> u64 {
        self.layer_bytes() * u64::from(self.layers)
    }
}

/// Current position of one buffer in the acquire/use/release cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HardwareBufferPhase {
    /// Attached, owns no GPU reference.
    Idle,
    /// `AHardwareBuffer_acquire` succeeded; the producer fence is pending.
    Acquired,
    /// `vkWaitForFences` returned; the image may be imported and used.
    FenceReady,
    /// A command buffer is reading/writing the imported image.
    InUse,
    /// `AHardwareBuffer_release` returned; the buffer returns to the pool.
    Released,
}

/// Strict state machine for one `AHardwareBuffer` shared between the camera /
/// decoder producer and the Vulkan consumer.
///
/// Every transition is checked: a buffer cannot be released while the GPU is
/// still using it, the image cannot be imported twice in one generation, and
/// a fence wait cannot be skipped. The counters are exactly what
/// [`VulkanDispatchReceipt`] compares for a balanced lifetime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AndroidHardwareBufferSync {
    descriptor: HardwareBufferDescriptor,
    buffer: usize,
    imported_image: usize,
    phase: HardwareBufferPhase,
    generation: u32,
    acquires: u64,
    releases: u64,
    fence_waits: u64,
    frame_uses: u64,
}

impl Default for AndroidHardwareBufferSync {
    fn default() -> Self {
        Self {
            descriptor: HardwareBufferDescriptor::default(),
            buffer: 0,
            imported_image: 0,
            phase: HardwareBufferPhase::Idle,
            generation: 0,
            acquires: 0,
            releases: 0,
            fence_waits: 0,
            frame_uses: 0,
        }
    }
}

impl AndroidHardwareBufferSync {
    pub fn new(descriptor: HardwareBufferDescriptor) -> Self {
        Self {
            descriptor,
            ..Self::default()
        }
    }

    pub fn descriptor(&self) -> HardwareBufferDescriptor {
        self.descriptor
    }

    pub fn phase(&self) -> HardwareBufferPhase {
        self.phase
    }

    pub fn generation(&self) -> u32 {
        self.generation
    }

    pub fn buffer(&self) -> usize {
        self.buffer
    }

    pub fn imported_image(&self) -> usize {
        self.imported_image
    }

    pub fn acquires(&self) -> u64 {
        self.acquires
    }

    pub fn releases(&self) -> u64 {
        self.releases
    }

    pub fn fence_waits(&self) -> u64 {
        self.fence_waits
    }

    pub fn frame_uses(&self) -> u64 {
        self.frame_uses
    }

    /// Attach (or re-attach) the native `AHardwareBuffer*` for a new
    /// generation. The previous pointer must be released.
    pub fn attach(
        &mut self,
        buffer: usize,
        features: &VulkanDeviceFeatures,
    ) -> Result<(), &'static str> {
        if buffer == 0 {
            return Err("AHardwareBuffer handle is null");
        }
        if !matches!(
            self.phase,
            HardwareBufferPhase::Idle | HardwareBufferPhase::Released
        ) {
            return Err("AHardwareBuffer is still bound to an in-use frame");
        }
        self.descriptor.validate(features)?;
        self.buffer = buffer;
        self.imported_image = 0;
        self.phase = HardwareBufferPhase::Idle;
        self.generation = self.generation.saturating_add(1);
        Ok(())
    }

    /// `AHardwareBuffer_acquire`: take one reference from the pool.
    pub fn acquire(&mut self) -> Result<(), &'static str> {
        if self.buffer == 0 {
            return Err("AHardwareBuffer must be attached before acquire");
        }
        if !matches!(
            self.phase,
            HardwareBufferPhase::Idle | HardwareBufferPhase::Released
        ) {
            return Err("AHardwareBuffer is already acquired");
        }
        self.phase = HardwareBufferPhase::Acquired;
        self.acquires = self.acquires.saturating_add(1);
        Ok(())
    }

    /// `vkWaitForFences`: block until the producer's submission completed.
    pub fn wait_fence(&mut self) -> Result<(), &'static str> {
        if self.phase != HardwareBufferPhase::Acquired {
            return Err("AHardwareBuffer fence wait requires an acquired buffer");
        }
        self.phase = HardwareBufferPhase::FenceReady;
        self.fence_waits = self.fence_waits.saturating_add(1);
        Ok(())
    }

    /// Record `vkAllocateMemory` + `vkCreateImage`-style import for this
    /// generation. Import is per generation, not per frame.
    pub fn bind_imported_image(&mut self, image: usize) -> Result<(), &'static str> {
        if image == 0 {
            return Err("imported VkImage handle is null");
        }
        if self.phase != HardwareBufferPhase::FenceReady {
            return Err("AHardwareBuffer fence has not been waited");
        }
        if self.imported_image != 0 {
            return Err("AHardwareBuffer image is already imported for this generation");
        }
        self.imported_image = image;
        Ok(())
    }

    /// Begin a command buffer that reads or writes the imported image.
    pub fn begin_use(&mut self) -> Result<(), &'static str> {
        if self.phase != HardwareBufferPhase::FenceReady {
            return Err("AHardwareBuffer is not ready for GPU use");
        }
        if self.imported_image == 0 {
            return Err("AHardwareBuffer image is not imported");
        }
        self.phase = HardwareBufferPhase::InUse;
        self.frame_uses = self.frame_uses.saturating_add(1);
        Ok(())
    }

    /// The submission that used the image was recorded and its fence signaled.
    pub fn end_use(&mut self) -> Result<(), &'static str> {
        if self.phase != HardwareBufferPhase::InUse {
            return Err("AHardwareBuffer is not in use");
        }
        self.phase = HardwareBufferPhase::FenceReady;
        Ok(())
    }

    /// `AHardwareBuffer_release`: return the reference to the pool.
    pub fn release(&mut self) -> Result<(), &'static str> {
        if self.phase == HardwareBufferPhase::InUse {
            return Err("AHardwareBuffer is still in use");
        }
        if self.phase != HardwareBufferPhase::FenceReady {
            return Err("AHardwareBuffer release requires a completed GPU use");
        }
        self.phase = HardwareBufferPhase::Released;
        self.releases = self.releases.saturating_add(1);
        Ok(())
    }

    /// Acquire and release counts agree; only then is the lifetime balanced.
    pub fn is_balanced(&self) -> bool {
        self.acquires == self.releases
    }

    /// The buffer may back the next frame: released, attached and balanced.
    pub fn ready_for_next_frame(&self) -> bool {
        self.phase == HardwareBufferPhase::Released && self.buffer != 0 && self.is_balanced()
    }
}

// ---------------------------------------------------------------------------
// QAIRT / QNN HTP dynamic symbol table and tensor binding contract
// ---------------------------------------------------------------------------

/// Entry points the HTP execute path resolves. Context creation, graph
/// execution, tensor declaration and memory registration must all be present;
/// a library that opens but lacks these cannot execute a graph.
pub const QNN_EXECUTION_SYMBOLS: &[&str] = &[
    "QnnBackend_create",
    "QnnBackend_initialize",
    "QnnBackend_finalize",
    "QnnDevice_create",
    "QnnDevice_free",
    "QnnContext_create",
    "QnnContext_createFromBinary",
    "QnnContext_free",
    "QnnGraph_create",
    "QnnGraph_execute",
    "QnnGraph_executeAsync",
    "QnnGraph_finalize",
    "QnnTensor_createContextTensor",
    "QnnTensor_createGraphTensor",
    "QnnMem_register",
    "QnnMem_deregister",
    "QnnSystemContext_create",
];

/// Resolved QAIRT symbols with their `dlsym` addresses.
///
/// Addresses are opaque: the Rust side never calls them directly. The table
/// decides whether [`QnnDynamicLoader::prepare_execute`] may build a plan.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QnnSymbolTable {
    entries: Vec<(&'static str, usize)>,
}

impl QnnSymbolTable {
    pub fn empty() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Build from `(name, address)` pairs; zero addresses are dropped.
    pub fn from_pairs(pairs: impl IntoIterator<Item = (&'static str, usize)>) -> Self {
        let mut entries: Vec<(&'static str, usize)> = pairs
            .into_iter()
            .filter(|(_, address)| *address != 0)
            .collect();
        entries.sort_unstable_by_key(|(name, _)| *name);
        entries.dedup_by_key(|(name, _)| *name);
        Self { entries }
    }

    pub fn address(&self, name: &str) -> Option<usize> {
        self.entries
            .iter()
            .find(|(entry, _)| *entry == name)
            .map(|(_, address)| *address)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.address(name).is_some()
    }

    pub fn resolved_count(&self) -> usize {
        self.entries.len()
    }

    /// Required execute-path symbols that are absent.
    pub fn missing(&self) -> Vec<&'static str> {
        QNN_EXECUTION_SYMBOLS
            .iter()
            .copied()
            .filter(|name| !self.contains(*name))
            .collect()
    }

    pub fn is_execution_ready(&self) -> bool {
        self.missing().is_empty()
    }
}

/// Tensor element types QNN accepts for the fused graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QnnDataType {
    Fp32,
    Fp16,
    UInt8,
    Int8,
}

impl QnnDataType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "float32",
            Self::Fp16 => "float16",
            Self::UInt8 => "uint8",
            Self::Int8 => "int8",
        }
    }

    pub const fn element_bytes(self) -> u32 {
        match self {
            Self::Fp32 => 4,
            Self::Fp16 => 2,
            Self::UInt8 | Self::Int8 => 1,
        }
    }
}

/// One input or output tensor bound to a QNN graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QnnTensorSpec {
    pub name: String,
    pub dimensions: Vec<u32>,
    pub data_type: QnnDataType,
    pub is_output: bool,
}

impl QnnTensorSpec {
    pub fn element_count(&self) -> u64 {
        self.dimensions
            .iter()
            .fold(1u64, |total, dim| total.saturating_mul(u64::from(*dim)))
    }

    pub fn byte_len(&self) -> u64 {
        self.element_count()
            .saturating_mul(u64::from(self.data_type.element_bytes()))
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if self.name.is_empty() {
            return Err("QNN tensor name is empty");
        }
        if self.dimensions.is_empty() {
            return Err("QNN tensor has no dimensions");
        }
        if self.dimensions.iter().any(|dim| *dim == 0) {
            return Err("QNN tensor dimension is zero");
        }
        // The HTP buffer descriptor is 32-bit; refuse a tensor that cannot be
        // addressed instead of truncating it at the native boundary.
        if self.element_count() > (1u64 << 31) {
            return Err("QNN tensor is larger than the addressable HTP buffer");
        }
        Ok(())
    }
}

/// Everything `QnnGraph_execute` needs for one call, validated up front.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QnnExecutePlan {
    pub graph_name: String,
    pub native_context: usize,
    pub inputs: Vec<QnnTensorSpec>,
    pub outputs: Vec<QnnTensorSpec>,
}

impl QnnExecutePlan {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.graph_name.is_empty() {
            return Err("QNN execute plan has no graph name");
        }
        if self.native_context == 0 {
            return Err("QNN execute plan has no native context");
        }
        if self.inputs.is_empty() {
            return Err("QNN execute plan has no input tensors");
        }
        if self.outputs.is_empty() {
            return Err("QNN execute plan has no output tensors");
        }
        for tensor in &self.inputs {
            tensor.validate()?;
            if tensor.is_output {
                return Err("QNN execute plan marks an input tensor as output");
            }
        }
        for tensor in &self.outputs {
            tensor.validate()?;
            if !tensor.is_output {
                return Err("QNN execute plan marks an output tensor as input");
            }
        }
        let mut names: Vec<&str> = Vec::with_capacity(self.inputs.len() + self.outputs.len());
        for tensor in self.inputs.iter().chain(self.outputs.iter()) {
            if names.contains(&tensor.name.as_str()) {
                return Err("QNN execute plan binds a duplicate tensor name");
            }
            names.push(&tensor.name);
        }
        Ok(())
    }

    pub fn total_input_bytes(&self) -> u64 {
        self.inputs.iter().map(QnnTensorSpec::byte_len).sum()
    }

    pub fn total_output_bytes(&self) -> u64 {
        self.outputs.iter().map(QnnTensorSpec::byte_len).sum()
    }
}

// ---------------------------------------------------------------------------
// G03: HTP context construction, quantisation, execution and receipts
// ---------------------------------------------------------------------------

/// How a tensor's integer values map to real numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QnnQuantEncoding {
    /// One `(scale, offset)` pair for the whole tensor.
    PerTensor,
    /// One pair per slice along `axis`.
    PerChannel { axis: u32 },
}

impl QnnQuantEncoding {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PerTensor => "per_tensor",
            Self::PerChannel { .. } => "per_channel",
        }
    }
}

/// One `Qnn_ScaleOffset_t` mapping. Integer tensors must carry one; float
/// tensors must not.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QnnQuantParams {
    pub encoding: QnnQuantEncoding,
    /// Real value represented by one integer step. Strictly positive, finite.
    pub scale: f32,
    /// Integer value that represents real zero.
    pub offset: i32,
    /// Storage width of the quantised element (4, 8 or 16 bits).
    pub bits: u8,
}

impl QnnQuantParams {
    pub fn per_tensor(scale: f32, offset: i32, bits: u8) -> Self {
        Self {
            encoding: QnnQuantEncoding::PerTensor,
            scale,
            offset,
            bits,
        }
    }

    pub fn per_channel(scale: f32, offset: i32, bits: u8, axis: u32) -> Self {
        Self {
            encoding: QnnQuantEncoding::PerChannel { axis },
            scale,
            offset,
            bits,
        }
    }

    /// A tensor with a zero/negative/NaN scale, an out-of-range zero point or an
    /// unsupported width cannot be delegated to HTP: the graph would either be
    /// re-quantised by the backend or silently produce wrong values.
    pub fn validate(&self) -> Result<(), &'static str> {
        self.validate_for(QnnDataType::Int8)
    }

    /// Type-aware form used by [`QnnQuantizedTensor::validate`]: an unsigned
    /// tensor's zero point must lie in the unsigned range.
    pub fn validate_for(&self, data_type: QnnDataType) -> Result<(), &'static str> {
        if !self.scale.is_finite() || self.scale <= 0.0 {
            return Err("QNN quantisation scale must be finite and positive");
        }
        if !matches!(self.bits, 4 | 8 | 16) {
            return Err("QNN quantisation bit width is not 4, 8 or 16");
        }
        let (low, high) = match data_type {
            QnnDataType::UInt8 => (0i32, (1i32 << self.bits.min(15)) - 1),
            _ => {
                let half = 1i32 << (self.bits - 1);
                (-half, half - 1)
            }
        };
        if self.offset < low || self.offset > high {
            return Err("QNN quantisation offset is outside the tensor range");
        }
        match self.encoding {
            QnnQuantEncoding::PerTensor => Ok(()),
            QnnQuantEncoding::PerChannel { axis } => {
                if axis >= 8 {
                    return Err("QNN per-channel axis is out of range");
                }
                Ok(())
            }
        }
    }

    /// Integer step value for `real`, clamped into the signed range implied by
    /// `bits`. Use [`QnnQuantParams::quantize_for`] for an unsigned tensor.
    pub fn quantize(&self, real: f32) -> i32 {
        self.quantize_for(real, QnnDataType::Int8)
    }

    /// Integer step value for `real`, clamped into `data_type`'s range.
    pub fn quantize_for(&self, real: f32, data_type: QnnDataType) -> i32 {
        // `validate` restricts `bits` to 4/8/16; clamp anyway so a caller that
        // skipped validation cannot shift out of range.
        let bits = self.bits.clamp(1, 16);
        let (low, high) = match data_type {
            QnnDataType::UInt8 => (0i64, (1i64 << bits.min(15)) - 1),
            _ => {
                let half = 1i64 << (bits - 1);
                (-half, half - 1)
            }
        };
        let scaled = (real / self.scale).round();
        if !scaled.is_finite() {
            return self.offset;
        }
        let value = scaled as i64 + i64::from(self.offset);
        value.clamp(low, high) as i32
    }
}

/// A graph tensor plus its quantisation mapping.
#[derive(Clone, Debug, PartialEq)]
pub struct QnnQuantizedTensor {
    pub spec: QnnTensorSpec,
    /// `None` for float tensors.
    pub quant: Option<QnnQuantParams>,
}

impl QnnQuantizedTensor {
    pub fn float(spec: QnnTensorSpec) -> Self {
        Self { spec, quant: None }
    }

    pub fn integer(spec: QnnTensorSpec, quant: QnnQuantParams) -> Self {
        Self {
            spec,
            quant: Some(quant),
        }
    }

    pub fn is_integer(&self) -> bool {
        matches!(self.spec.data_type, QnnDataType::Int8 | QnnDataType::UInt8)
    }

    /// The tensor and its quantisation must agree: an integer tensor without
    /// parameters and a float tensor carrying them are both refused.
    pub fn validate(&self) -> Result<(), &'static str> {
        self.spec.validate()?;
        match (self.is_integer(), &self.quant) {
            (true, None) => Err("QNN integer tensor has no quantisation parameters"),
            (false, Some(_)) => Err("QNN float tensor carries integer quantisation parameters"),
            (_, Some(params)) => {
                params.validate_for(self.spec.data_type)?;
                let element_bits = u32::from(params.bits);
                let type_bits = self.spec.data_type.element_bytes() * 8;
                if self.is_integer() && element_bits != type_bits {
                    return Err("QNN quantisation width disagrees with the tensor data type");
                }
                Ok(())
            }
            (_, None) => Ok(()),
        }
    }
}

/// One converted model graph with its quantisation and calibration state.
#[derive(Clone, Debug, PartialEq)]
pub struct QnnModelGraph {
    pub name: String,
    pub inputs: Vec<QnnQuantizedTensor>,
    pub outputs: Vec<QnnQuantizedTensor>,
    pub calibration: QnnCalibration,
}

impl QnnModelGraph {
    /// Full structural + quantisation check run before a context is created.
    ///
    /// An INT8 graph without `Int8Ready` calibration is refused: an
    /// uncalibrated quantised graph runs with converter-guessed ranges, which is
    /// not a verified HTP partition. An FP16 graph needs `Fp16Ready` (or an
    /// `Int8Ready` graph whose ranges were also checked).
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.name.is_empty() {
            return Err("QNN model graph has no name");
        }
        if self.inputs.is_empty() {
            return Err("QNN model graph has no inputs");
        }
        if self.outputs.is_empty() {
            return Err("QNN model graph has no outputs");
        }
        for tensor in &self.inputs {
            tensor.validate()?;
            if tensor.spec.is_output {
                return Err("QNN model graph marks an input tensor as output");
            }
        }
        for tensor in &self.outputs {
            tensor.validate()?;
            if !tensor.spec.is_output {
                return Err("QNN model graph marks an output tensor as input");
            }
        }
        let mut names: Vec<&str> = Vec::with_capacity(self.inputs.len() + self.outputs.len());
        for tensor in self.inputs.iter().chain(self.outputs.iter()) {
            if names.contains(&tensor.spec.name.as_str()) {
                return Err("QNN model graph binds a duplicate tensor name");
            }
            names.push(tensor.spec.name.as_str());
        }
        let has_integer = self
            .inputs
            .iter()
            .chain(self.outputs.iter())
            .any(QnnQuantizedTensor::is_integer);
        let has_fp16 = self
            .inputs
            .iter()
            .chain(self.outputs.iter())
            .any(|tensor| tensor.spec.data_type == QnnDataType::Fp16);
        if has_integer {
            if self.calibration != QnnCalibration::Int8Ready {
                return Err("QNN int8 graph is not calibrated");
            }
        } else if has_fp16
            && !matches!(
                self.calibration,
                QnnCalibration::Fp16Ready | QnnCalibration::Int8Ready
            )
        {
            return Err("QNN fp16 graph is not calibrated");
        }
        Ok(())
    }

    pub fn input_specs(&self) -> Vec<QnnTensorSpec> {
        self.inputs.iter().map(|tensor| tensor.spec.clone()).collect()
    }

    pub fn output_specs(&self) -> Vec<QnnTensorSpec> {
        self.outputs
            .iter()
            .map(|tensor| tensor.spec.clone())
            .collect()
    }

    /// Build the tensor binding for `QnnGraph_execute` from this graph.
    pub fn execute_plan(&self, native_context: usize) -> Result<QnnExecutePlan, &'static str> {
        self.validate()?;
        let plan = QnnExecutePlan {
            graph_name: self.name.clone(),
            native_context,
            inputs: self.input_specs(),
            outputs: self.output_specs(),
        };
        plan.validate()?;
        Ok(plan)
    }

    pub fn total_input_bytes(&self) -> u64 {
        self.inputs
            .iter()
            .map(|tensor| tensor.spec.byte_len())
            .sum()
    }

    pub fn total_output_bytes(&self) -> u64 {
        self.outputs
            .iter()
            .map(|tensor| tensor.spec.byte_len())
            .sum()
    }
}

/// `QnnHtpPerfInfrastructure` performance mode the context is compiled for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QnnHtpPerfMode {
    Burst,
    SustainedHighPerformance,
    HighPerformance,
    Balanced,
    LowPower,
    PowerSaver,
    SystemDefault,
}

impl QnnHtpPerfMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Burst => "burst",
            Self::SustainedHighPerformance => "sustained_high_performance",
            Self::HighPerformance => "high_performance",
            Self::Balanced => "balanced",
            Self::LowPower => "low_power",
            Self::PowerSaver => "power_saver",
            Self::SystemDefault => "system_default",
        }
    }

    /// Whether the mode pins a high clock and therefore needs a thermal check
    /// before every dispatch.
    pub const fn is_aggressive(self) -> bool {
        matches!(
            self,
            Self::Burst | Self::SustainedHighPerformance | Self::HighPerformance
        )
    }
}

/// Everything `QnnContext_createFromBinary` / `QnnContext_create` is configured
/// with on the HTP backend.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QnnHtpContextPlan {
    /// Graph configuration the binary was compiled for (cache identity).
    pub graph: QnnGraphConfig,
    /// HTP device id from `QnnDevice_getInfrastructure`.
    pub device_id: u32,
    pub perf_mode: QnnHtpPerfMode,
    /// Reuse one weight-sharing context across graphs.
    pub weight_sharing: bool,
    /// Allow the HTP backend to relax fp32 to fp16 internally.
    pub relaxed_precision: bool,
}

impl QnnHtpContextPlan {
    /// A context is only built for a fully pinned configuration: an unknown SoC
    /// or DSP architecture, an unsupported VTCM reservation or HVX thread count
    /// would produce a binary that cannot be matched to a device again.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.graph.graph_name.is_empty() {
            return Err("QNN graph name is empty");
        }
        if self.graph.dsp_arch == 0 {
            return Err("QNN HTP DSP architecture version is unknown");
        }
        if self.graph.soc_model == 0 {
            return Err("QNN HTP SoC model is unknown");
        }
        if !matches!(self.graph.vtcm_mb, 0 | 4 | 8 | 16) {
            return Err("QNN VTCM reservation is not a supported size");
        }
        if !matches!(self.graph.num_hvx_threads, 0 | 1 | 2 | 4 | 8) {
            return Err("QNN HVX thread count is not 0, 1, 2, 4 or 8");
        }
        Ok(())
    }

    /// Cache key for a compiled binary produced by this plan.
    pub fn cache_key(
        &self,
        model_sha256: [u8; 32],
        binary_size: u64,
        sdk_version: u32,
    ) -> QnnContextCacheKey {
        QnnContextCacheKey::with_graph_config(
            model_sha256,
            binary_size,
            sdk_version,
            &self.graph,
        )
    }
}

/// Ordered HTP context construction. Each variant wraps exactly one QAIRT call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum QnnContextStep {
    /// `QnnBackend_create` (HTP backend).
    BackendCreated,
    /// `QnnBackend_initialize` with the backend extension config.
    BackendInitialized,
    /// `QnnDevice_create` with the VTCM/HVX/SoC configuration.
    DeviceCreated,
    /// `QnnContext_createFromBinary` (or `QnnContext_create`).
    ContextCreated,
    /// `QnnSystemContext` graph retrieval for the context.
    GraphRetrieved,
    /// `QnnTensor_createContextTensor` for every input and output.
    TensorsDeclared,
    /// `QnnGraph_finalize`.
    GraphFinalized,
}

impl QnnContextStep {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BackendCreated => "backend_created",
            Self::BackendInitialized => "backend_initialized",
            Self::DeviceCreated => "device_created",
            Self::ContextCreated => "context_created",
            Self::GraphRetrieved => "graph_retrieved",
            Self::TensorsDeclared => "tensors_declared",
            Self::GraphFinalized => "graph_finalized",
        }
    }

    const fn next(self) -> Option<Self> {
        match self {
            Self::BackendCreated => Some(Self::BackendInitialized),
            Self::BackendInitialized => Some(Self::DeviceCreated),
            Self::DeviceCreated => Some(Self::ContextCreated),
            Self::ContextCreated => Some(Self::GraphRetrieved),
            Self::GraphRetrieved => Some(Self::TensorsDeclared),
            Self::TensorsDeclared => Some(Self::GraphFinalized),
            Self::GraphFinalized => None,
        }
    }
}

/// Strict recorder for the context construction order.
///
/// It refuses a skipped, repeated or reordered step, so a context can never be
/// reported as built from a partial native sequence.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QnnContextBuildLog {
    steps: Vec<QnnContextStep>,
}

impl QnnContextBuildLog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&mut self, step: QnnContextStep) -> Result<(), &'static str> {
        let expected = match self.steps.last() {
            None => QnnContextStep::BackendCreated,
            Some(last) => match last.next() {
                Some(next) => next,
                None => return Err("QNN context is already finalized"),
            },
        };
        if step != expected {
            return Err("QNN context step was recorded out of order");
        }
        self.steps.push(step);
        Ok(())
    }

    pub fn steps(&self) -> &[QnnContextStep] {
        &self.steps
    }

    pub fn is_finalized(&self) -> bool {
        self.steps.last() == Some(&QnnContextStep::GraphFinalized)
    }

    /// Evidence for a context whose build reached `QnnGraph_finalize`.
    pub fn finish(
        &self,
        mut evidence: QnnPartitionEvidence,
        calibration: QnnCalibration,
    ) -> Result<QnnPartitionEvidence, &'static str> {
        if !self.is_finalized() {
            return Err("QNN context build did not reach graph finalize");
        }
        evidence.calibration = calibration;
        Ok(evidence)
    }
}

/// One `QnnGraph_execute` outcome as the native executor observed it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QnnExecuteOutcome {
    /// Returned `QNN_SUCCESS` and the native output tensor reported the
    /// planned byte count.
    Success,
    /// Returned a non-zero `Qnn_ErrorHandle_t`.
    Failed,
    /// Returned success but the native output tensor reported a byte count
    /// that differed from the plan.
    ShapeMismatch,
}

/// The two byte counts one execute produces, kept apart on purpose.
///
/// `declared_bytes` is what the caller's execute wrapper claims. `native_bytes`
/// is read back from the live QNN output tensor (`Qnn_Tensor_t.dataSize`)
/// after `QnnGraph_execute`. The plan's count is never taken from either: it
/// comes from the graph on the Rust side. A wrapper that echoes the planned
/// size into both fields still has to have a native tensor report that size,
/// and the receipt only counts the native-observed value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QnnExecuteBytes {
    /// Count the caller's execute wrapper reported.
    pub declared_bytes: u64,
    /// Count read back from the native output tensor after the execute.
    pub native_bytes: u64,
}

impl QnnExecuteBytes {
    pub const fn new(declared_bytes: u64, native_bytes: u64) -> Self {
        Self {
            declared_bytes,
            native_bytes,
        }
    }
}

/// Accumulates real execute results. Only [`QnnExecuteOutcome::Success`]
/// increments the counters, and an output byte mismatch is an error rather than
/// a silently accepted run. `output_bytes_verified` counts only bytes the
/// native output tensor reported, never the planned or caller-declared count.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QnnExecutionLog {
    attempts: u64,
    successes: u64,
    shape_verified: u64,
    parity_verified: u64,
    output_bytes_verified: u64,
    fallback_ops: usize,
}

impl QnnExecutionLog {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one execute.
    ///
    /// `bytes.native_bytes` must be the count read back from the QNN output
    /// tensor after the call. `bytes.declared_bytes` is what the caller
    /// claimed; it must agree with the native value, so a wrapper cannot report
    /// one number and have the native tensor report another. A missing native
    /// measurement (0) is refused even when the outcome says `Success`: an
    /// execute nobody measured is not byte-verified.
    pub fn record(
        &mut self,
        outcome: QnnExecuteOutcome,
        bytes: QnnExecuteBytes,
        planned_bytes: u64,
    ) -> Result<(), &'static str> {
        self.attempts = self.attempts.saturating_add(1);
        match outcome {
            QnnExecuteOutcome::Success => {
                if planned_bytes == 0 {
                    return Err("QNN graph has no planned output bytes to verify");
                }
                if bytes.native_bytes == 0 {
                    return Err("QNN execute output byte count was not measured on the native tensor");
                }
                if bytes.native_bytes != planned_bytes {
                    return Err("QNN execute output byte count does not match the plan");
                }
                if bytes.declared_bytes != bytes.native_bytes {
                    return Err("QNN execute reported bytes disagree with the native tensor");
                }
                self.successes = self.successes.saturating_add(1);
                self.shape_verified = self.shape_verified.saturating_add(1);
                self.output_bytes_verified = self
                    .output_bytes_verified
                    .saturating_add(bytes.native_bytes);
                Ok(())
            }
            QnnExecuteOutcome::Failed => Err("QnnGraph_execute returned a failure status"),
            QnnExecuteOutcome::ShapeMismatch => {
                Err("QnnGraph_execute output shape does not match the graph")
            }
        }
    }

    /// Record a byte-exact comparison against the CPU reference lane. Requires a
    /// successful execute first; parity is never implied by execution.
    pub fn record_parity(&mut self) -> Result<(), &'static str> {
        if self.successes == 0 {
            return Err("QNN byte parity needs a successful execute first");
        }
        self.parity_verified = self.parity_verified.saturating_add(1);
        Ok(())
    }

    pub fn note_fallback_ops(&mut self, count: usize) {
        self.fallback_ops = self.fallback_ops.saturating_add(count);
    }

    pub fn attempts(&self) -> u64 {
        self.attempts
    }

    pub fn successes(&self) -> u64 {
        self.successes
    }

    /// Receipt for the cache. `graph_finalized` must come from the build log,
    /// not from the caller's optimism.
    pub fn to_receipt(
        &self,
        backend_name: &str,
        is_dsp_device: bool,
        graph_finalized: bool,
    ) -> QnnInferenceReceipt {
        QnnInferenceReceipt {
            backend_name: backend_name.to_string(),
            is_dsp_device,
            successful_executes: self.successes,
            shape_verified_executes: self.shape_verified,
            parity_verified_executes: self.parity_verified,
            ops_on_fallback: self.fallback_ops,
            graph_finalized,
            output_bytes_verified: self.output_bytes_verified,
        }
    }
}

/// One HTP execution session: loader + context plan + graph + build/execute
/// logs.
///
/// Constructing it never claims NPU execution. [`QnnHtpSession::npu_ready`] is
/// the only predicate that does, and it delegates to the cache's strict check.
#[derive(Debug)]
pub struct QnnHtpSession {
    loader: QnnDynamicLoader,
    plan: QnnHtpContextPlan,
    key: QnnContextCacheKey,
    graph: QnnModelGraph,
    build: QnnContextBuildLog,
    executes: QnnExecutionLog,
}

impl QnnHtpSession {
    /// Open a session on a real device. Fails when the QAIRT HTP backend is
    /// absent, so a host without the libraries can never own a session.
    pub fn open(
        plan: QnnHtpContextPlan,
        key: QnnContextCacheKey,
        graph: QnnModelGraph,
    ) -> Result<Self, &'static str> {
        let mut loader = QnnDynamicLoader::new();
        if !loader.load() {
            return Err("QAIRT HTP backend is not available on this device");
        }
        Self::with_loader(loader, plan, key, graph)
    }

    /// Dependency-injected form used by tests and by a host that already loaded
    /// the backend.
    pub fn with_loader(
        loader: QnnDynamicLoader,
        plan: QnnHtpContextPlan,
        key: QnnContextCacheKey,
        graph: QnnModelGraph,
    ) -> Result<Self, &'static str> {
        plan.validate()?;
        graph.validate()?;
        if !key.is_npu_key() {
            return Err("QNN cache key is not an HTP partition");
        }
        Ok(Self {
            loader,
            plan,
            key,
            graph,
            build: QnnContextBuildLog::new(),
            executes: QnnExecutionLog::new(),
        })
    }

    pub fn plan(&self) -> &QnnHtpContextPlan {
        &self.plan
    }

    pub fn key(&self) -> &QnnContextCacheKey {
        &self.key
    }

    pub fn graph(&self) -> &QnnModelGraph {
        &self.graph
    }

    pub fn loader(&self) -> &QnnDynamicLoader {
        &self.loader
    }

    pub fn build_log(&self) -> &QnnContextBuildLog {
        &self.build
    }

    pub fn execution_log(&self) -> &QnnExecutionLog {
        &self.executes
    }

    /// Record one construction step. Refuses an out-of-order sequence.
    pub fn record_step(&mut self, step: QnnContextStep) -> Result<(), &'static str> {
        self.build.record(step)
    }

    /// Register the compiled binary and the context created from it.
    ///
    /// Refused before the build log reaches `GraphFinalized`: a context handle
    /// without a finalized graph would still fail at the first execute.
    pub fn create_context_from_binary(
        &mut self,
        binary_path: impl Into<PathBuf>,
        binary_sha256: [u8; 32],
        binary_bytes: u64,
        native_context: usize,
        evidence: QnnPartitionEvidence,
        mode: ExecutionMode,
    ) -> Result<(), &'static str> {
        if !self.build.is_finalized() {
            return Err("QNN HTP context build is not finalized");
        }
        let evidence = self.build.finish(evidence, self.graph.calibration)?;
        self.loader.insert_prepared(
            self.key.clone(),
            binary_path,
            binary_sha256,
            binary_bytes,
        )?;
        self.loader
            .mark_context_created(&self.key, native_context, evidence, mode)
    }

    /// Bind this graph's tensors to the cached context for an execute.
    pub fn execute_plan(&self) -> Result<QnnExecutePlan, &'static str> {
        if !self.build.is_finalized() {
            return Err("QNN HTP context build is not finalized");
        }
        let native_context = self
            .loader
            .cached_context(&self.key)
            .ok_or("no verified HTP context for this cache key")?;
        let plan = self.graph.execute_plan(native_context)?;
        self.loader.prepare_execute(
            &self.key,
            &plan.graph_name,
            &plan.inputs,
            &plan.outputs,
        )
    }

    /// Record one real execute result.
    ///
    /// The planned output size comes from the graph, never from the caller.
    /// `bytes.native_bytes` must be read back from the live QNN output tensor
    /// (`Qnn_Tensor_t.dataSize`) after `QnnGraph_execute`; an execute without
    /// that native measurement is refused, so `output_bytes_verified` can only
    /// grow when the device actually reported the planned byte count.
    pub fn record_execute(
        &mut self,
        outcome: QnnExecuteOutcome,
        bytes: QnnExecuteBytes,
    ) -> Result<(), &'static str> {
        let planned = self.graph.total_output_bytes();
        self.executes.record(outcome, bytes, planned)
    }

    /// Record a byte-exact comparison with the CPU reference.
    pub fn record_parity(&mut self) -> Result<(), &'static str> {
        self.executes.record_parity()
    }

    /// Publish the accumulated executions into the context cache.
    pub fn record_inference(&mut self, mode: ExecutionMode) -> Result<(), &'static str> {
        if !self.build.is_finalized() {
            return Err("QNN HTP context build is not finalized");
        }
        let receipt = self
            .executes
            .to_receipt("HTP", true, self.build.is_finalized());
        self.loader.record_inference(&self.key, receipt, mode)
    }

    /// The only predicate that may be reported as "NPU inference works".
    pub fn npu_ready(&self) -> bool {
        self.loader.npu_ready(&self.key)
    }

    pub fn state(&self) -> QnnLoadState {
        self.loader.state()
    }
}

// ---------------------------------------------------------------------------
// ADPF native availability: AThermalStatus + APerformanceHintSession
// ---------------------------------------------------------------------------

/// Which ADPF facilities the platform actually exports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdpfNativeAvailability {
    /// `AThermal_getThermalStatus` and friends resolved.
    pub thermal_status: bool,
    /// The full `APerformanceHint*` session surface resolved.
    pub performance_hint: bool,
    /// Caller-reported `Build.VERSION.SDK_INT`, 0 when unknown.
    pub sdk_int: u32,
}

impl AdpfNativeAvailability {
    pub const fn thermal_available(&self) -> bool {
        self.thermal_status
    }

    pub const fn hint_available(&self) -> bool {
        self.performance_hint
    }

    pub const fn is_complete(&self) -> bool {
        self.thermal_status && self.performance_hint
    }

    /// ADPF hint sessions exist from API 31 even if a vendor image hides a
    /// symbol; this only checks the SDK level the caller reported.
    pub const fn sdk_supports_hints(&self) -> bool {
        self.sdk_int >= 31
    }
}

/// Probe the ADPF surfaces. Always unavailable off-device.
pub fn probe_adpf_native(sdk_int: u32) -> AdpfNativeAvailability {
    #[cfg(target_os = "android")]
    let (thermal_status, performance_hint) = (
        crate::android_qnn_vulkan::sys::probe_thermal(),
        crate::android_qnn_vulkan::sys::load_performance_hint(),
    );
    #[cfg(not(target_os = "android"))]
    let (thermal_status, performance_hint) = (false, false);
    AdpfNativeAvailability {
        thermal_status,
        performance_hint,
        sdk_int,
    }
}

/// `AThermal_getThermalStatus()` mapped onto the ADPF enum.
pub fn thermal_status_from_native() -> Option<AdpfThermalStatus> {
    #[cfg(target_os = "android")]
    let status = crate::android_qnn_vulkan::sys::thermal_status()
        .and_then(AdpfThermalStatus::from_i32);
    #[cfg(not(target_os = "android"))]
    let status: Option<AdpfThermalStatus> = None;
    status
}

/// `AThermal_getThermalHeadroom(forecastSeconds)` in 0.0..=1.0.
pub fn thermal_headroom_from_native(forecast_seconds: i32) -> Option<f32> {
    #[cfg(target_os = "android")]
    let headroom = crate::android_qnn_vulkan::sys::thermal_headroom(forecast_seconds);
    #[cfg(not(target_os = "android"))]
    let headroom: Option<f32> = {
        let _ = forecast_seconds;
        None
    };
    headroom
}

impl AdpfThermalStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Green => "green",
            Self::Yellow => "yellow",
            Self::Red => "red",
            Self::Grey => "grey",
            Self::Emergency => "emergency",
            Self::Shutdown => "shutdown",
            Self::Critical => "critical",
            Self::Error => "error",
        }
    }

    /// States that must stop new fused dispatches.
    pub const fn is_emergency(self) -> bool {
        matches!(self, Self::Emergency | Self::Shutdown | Self::Critical)
    }

    /// Ordering by severity, matching the `AThermalStatus` integer values.
    pub const fn at_least(self, other: Self) -> bool {
        (self as i32) >= (other as i32)
    }
}

impl AdpfThermalBudget {
    /// Pull the live `AThermalStatus` and headroom into the budget. Only the
    /// signals the platform actually reported are applied; returns whether
    /// both were available.
    pub fn refresh_from_native(&mut self) -> bool {
        let status = thermal_status_from_native();
        let headroom = thermal_headroom_from_native(0);
        if let Some(status) = status {
            self.set_thermal_status(status);
        }
        if let Some(headroom) = headroom {
            self.set_headroom(headroom);
        }
        status.is_some() && headroom.is_some()
    }
}

impl PerformanceHintManager {
    /// `APerformanceHintManager_getPreferredUpdateRateNanos()`. Read-only; no
    /// session is created and nothing is claimed.
    pub fn preferred_update_rate_ns(&self) -> Option<i64> {
        #[cfg(target_os = "android")]
        let rate = crate::android_qnn_vulkan::sys::preferred_update_rate_ns();
        #[cfg(not(target_os = "android"))]
        let rate: Option<i64> = None;
        rate
    }
}

/// A real `APerformanceHintSession` handle, only constructible on Android.
///
/// The declarative [`PerformanceHintManager`] above is the host-testable state
/// machine; this adapter is the native session that carries the same target
/// and actual work durations to the platform.
#[cfg(target_os = "android")]
#[derive(Debug)]
pub struct NativePerformanceHintSession {
    api: sys::PerformanceHintApi,
    session: usize,
    target_work_ns: i64,
}

#[cfg(target_os = "android")]
impl NativePerformanceHintSession {
    /// Create a session for the given preview threads. `None` when the symbols
    /// are absent, the target is out of range, or the platform returns null.
    pub fn open(thread_ids: &[i32], target_work_ns: i64) -> Option<Self> {
        if !(PerformanceHintManager::MIN_TARGET_NS..=PerformanceHintManager::MAX_TARGET_NS)
            .contains(&target_work_ns)
        {
            return None;
        }
        let api = sys::PerformanceHintApi::load()?;
        let session = api.create_session(thread_ids, target_work_ns);
        (session != 0).then_some(Self {
            api,
            session,
            target_work_ns,
        })
    }

    pub fn is_active(&self) -> bool {
        self.session != 0
    }

    pub fn target_work_ns(&self) -> i64 {
        self.target_work_ns
    }

    pub fn update_target(&mut self, target_work_ns: i64) -> bool {
        if !(PerformanceHintManager::MIN_TARGET_NS..=PerformanceHintManager::MAX_TARGET_NS)
            .contains(&target_work_ns)
        {
            return false;
        }
        if !self.api.update_target(self.session, target_work_ns) {
            return false;
        }
        self.target_work_ns = target_work_ns;
        true
    }

    pub fn report_actual(&mut self, work_ns: u64) -> bool {
        if work_ns == 0 || work_ns > i64::MAX as u64 {
            return false;
        }
        self.api.report_actual(self.session, work_ns as i64)
    }

    pub fn preferred_update_rate_ns(&self) -> Option<i64> {
        self.api.preferred_update_rate_ns()
    }

    pub fn close(&mut self) {
        if self.session != 0 {
            self.api.close(self.session);
            self.session = 0;
        }
    }
}

#[cfg(target_os = "android")]
impl AdpfThermalBudget {
    /// Fold one measured frame into the budget and report the same duration to
    /// the live session. A rejected report is an error, not a silent no-op.
    pub fn report_frame_native(
        &mut self,
        session: &mut NativePerformanceHintSession,
        work_ns: u64,
    ) -> Result<(), &'static str> {
        self.on_frame(work_ns);
        if work_ns == 0 {
            return Err("ADPF hint report needs a positive work duration");
        }
        if !session.report_actual(work_ns) {
            return Err("APerformanceHintSession_reportActualWorkDuration failed");
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Candidate registry enumerated by AutoTune
// ---------------------------------------------------------------------------

/// Parameters exposed for the QNN HTP fused-pixel graph.
const QNN_PARAMS: &[ParamBound] = &[
    ParamBound::EnumChoice {
        name: "precision",
        choices: &["fp16", "int8"],
    },
    ParamBound::DiscreteU32 {
        name: "num_hvx_threads",
        values: &[1, 2, 4, 8],
    },
    ParamBound::DiscreteU32 {
        name: "vtcm_mb",
        values: &[4, 8, 16],
    },
];

/// Every Android candidate the AutoTune subsystem may enumerate.
///
/// Rows are limited to `Implemented`: selection and plan construction exist in
/// this module, but no row claims device execution. The dynamic selector
/// ([`select_vulkan_candidate`]) narrows these families to one candidate from
/// reported features; the IDs here are the registry identity.
pub fn candidates() -> &'static [CandidateSpec] {
    const CANDIDATES: &[CandidateSpec] = &[
        CandidateSpec {
            id: "android-vulkan-adreno-subgroup64-fusion",
            algorithm_id: "pixel_stage_fusion",
            backend: Backend::Vulkan,
            kernel_entry: "aurora_fused_rgba8",
            precision: Precision::Fp16,
            params: FUSION_PARAMS,
            max_shared_mem_bytes: 32 * 1024,
            max_threads_per_group: 64,
            status: VerificationStatus::Implemented,
        },
        CandidateSpec {
            id: "android-vulkan-mali-tile-fusion",
            algorithm_id: "pixel_stage_fusion",
            backend: Backend::Vulkan,
            kernel_entry: "aurora_fused_rgba8",
            precision: Precision::Fp32,
            params: FUSION_PARAMS,
            max_shared_mem_bytes: 16 * 1024,
            max_threads_per_group: 128,
            status: VerificationStatus::Implemented,
        },
        CandidateSpec {
            id: "android-vulkan-immortalis-subgroup-fusion",
            algorithm_id: "pixel_stage_fusion",
            backend: Backend::Vulkan,
            kernel_entry: "aurora_fused_rgba8",
            precision: Precision::Fp16,
            params: FUSION_PARAMS,
            max_shared_mem_bytes: 32 * 1024,
            max_threads_per_group: 128,
            status: VerificationStatus::Implemented,
        },
        CandidateSpec {
            id: "android-vulkan-xclipse-wave64-fusion",
            algorithm_id: "pixel_stage_fusion",
            backend: Backend::Vulkan,
            kernel_entry: "aurora_fused_rgba8",
            precision: Precision::Fp32,
            params: FUSION_PARAMS,
            max_shared_mem_bytes: 32 * 1024,
            max_threads_per_group: 64,
            status: VerificationStatus::Implemented,
        },
        CandidateSpec {
            id: "android-vulkan-generic-fusion",
            algorithm_id: "pixel_stage_fusion",
            backend: Backend::Vulkan,
            kernel_entry: "aurora_fused_rgba8",
            precision: Precision::Fp32,
            params: FUSION_PARAMS,
            max_shared_mem_bytes: 16 * 1024,
            max_threads_per_group: 32,
            status: VerificationStatus::Implemented,
        },
        CandidateSpec {
            id: "android-qnn-htp-fused-pixel",
            algorithm_id: "pixel_stage_fusion",
            backend: Backend::Npu,
            kernel_entry: "pixel_stage_fusion_qnn",
            precision: Precision::Fp16,
            params: QNN_PARAMS,
            max_shared_mem_bytes: 0,
            max_threads_per_group: 1,
            status: VerificationStatus::Implemented,
        },
    ];
    CANDIDATES
}

/// Look a registry row up by ID.
pub fn candidate_by_id(id: &str) -> Option<&'static CandidateSpec> {
    candidates().iter().find(|spec| spec.id == id)
}

/// Registry rows for one backend.
pub fn candidates_for_backend(
    backend: Backend,
) -> impl Iterator<Item = &'static CandidateSpec> {
    candidates().iter().filter(move |spec| spec.backend == backend)
}

/// Clone the registry for consumers that store candidates by value.
pub fn enumerate_autotune_candidates() -> Vec<CandidateSpec> {
    candidates().to_vec()
}

// ---------------------------------------------------------------------------
// Host tests (synthetic feature sets only)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_name_alone_does_not_enable_a_candidate() {
        let mut features = VulkanDeviceFeatures::synthetic(AndroidGpuArchitecture::Adreno);
        features.driver_ready = false;
        assert_eq!(
            select_vulkan_candidate(&features),
            Err("vulkan driver not ready")
        );
        features.driver_ready = true;
        features.kernel_compiled = false;
        assert_eq!(
            select_vulkan_candidate(&features),
            Err("fused pixel kernel not compiled")
        );
        features.kernel_compiled = true;
        features.supports_fp16_storage = true;
        features.supports_fp16_arithmetic = false;
        assert_eq!(
            select_vulkan_candidate(&features),
            Err("FP16 storage without FP16 arithmetic cannot run fused kernels")
        );
    }

    #[test]
    fn architecture_features_drive_workgroup_tile_and_precision() {
        for arch in [
            AndroidGpuArchitecture::Adreno,
            AndroidGpuArchitecture::Mali,
            AndroidGpuArchitecture::Immortalis,
            AndroidGpuArchitecture::Xclipse,
            AndroidGpuArchitecture::Generic,
        ] {
            let features = VulkanDeviceFeatures::synthetic(arch);
            let candidate = select_vulkan_candidate(&features).unwrap();
            assert_eq!(candidate.spec.backend, Backend::Vulkan);
            assert_eq!(candidate.precision, Precision::Fp16);
            assert!(candidate.workgroup_x >= 32 && candidate.workgroup_x <= 256);
            assert!(candidate.tile_rows >= 4 && candidate.tile_rows <= 64);
            assert!(candidate.reason.contains(arch.as_str()));
            assert!(candidate_fits(&candidate, &ResourceBudget::conservative_mobile()));

            // Same name, weaker features: FP32 and a smaller tile.
            let mut weak = features.clone();
            weak.supports_fp16_storage = false;
            weak.supports_subgroup = false;
            weak.subgroup_size = 0;
            weak.max_shared_mem_bytes = 4 * 1024;
            let weak_candidate = select_vulkan_candidate(&weak).unwrap();
            assert_eq!(weak_candidate.precision, Precision::Fp32);
            assert!(weak_candidate.tile_rows <= candidate.tile_rows);
            assert!(weak_candidate.reason.contains("architecture_hint_without_subgroup"));
        }
    }

    #[test]
    fn device_name_classification_is_best_effort_only() {
        assert_eq!(
            AndroidGpuArchitecture::from_device_name("Adreno (TM) 740"),
            AndroidGpuArchitecture::Adreno
        );
        assert_eq!(
            AndroidGpuArchitecture::from_device_name("Mali-G78 MP14"),
            AndroidGpuArchitecture::Mali
        );
        assert_eq!(
            AndroidGpuArchitecture::from_device_name("Immortalis-G715"),
            AndroidGpuArchitecture::Immortalis
        );
        assert_eq!(
            AndroidGpuArchitecture::from_device_name("Samsung Xclipse 940"),
            AndroidGpuArchitecture::Xclipse
        );
        assert_eq!(
            AndroidGpuArchitecture::from_device_name("unknown"),
            AndroidGpuArchitecture::Generic
        );
    }

    #[test]
    fn adpf_budget_is_monotonic_and_restricts_dispatch() {
        let green = AdpfBudget::compute(AdpfThermalStatus::Green, 1.0, false);
        let yellow = AdpfBudget::compute(AdpfThermalStatus::Yellow, 0.5, false);
        let emergency = AdpfBudget::compute(AdpfThermalStatus::Emergency, 0.0, false);
        let shutdown = AdpfBudget::compute(AdpfThermalStatus::Shutdown, 1.0, false);
        assert!(green.budget_pct > yellow.budget_pct);
        assert!(yellow.budget_pct > emergency.budget_pct);
        assert_eq!(shutdown.budget_pct, 0);
        assert_eq!(shutdown.hint, AdpfHint::Stop);
        assert_eq!(shutdown.max_concurrent_dispatches, 0);

        let base = ResourceBudget::conservative_mobile();
        let relaxed = green.apply(base, ExecutionMode::Strict).unwrap();
        assert_eq!(relaxed.max_concurrent_dispatches, 2);
        let reduced = emergency.apply(base, ExecutionMode::AutoFallback).unwrap();
        assert_eq!(reduced.max_concurrent_dispatches, 1);
        assert_eq!(
            emergency.apply(base, ExecutionMode::Strict),
            Err("ADPF thermal/memory budget exhausted under Strict mode")
        );

        let low_mem = AdpfBudget::compute(AdpfThermalStatus::Green, 1.0, true);
        assert!(low_mem.budget_pct <= 25);
        assert_eq!(AdpfThermalStatus::from_i32(99), None);
        assert_eq!(AdpfThermalStatus::from_i32(2), Some(AdpfThermalStatus::Red));
    }

    fn strict_evidence() -> QnnPartitionEvidence {
        QnnPartitionEvidence {
            backend_name: "HTP".to_string(),
            device_id: 3,
            is_dsp_device: true,
            ops_on_htp: 12,
            ops_on_fallback: 0,
            calibration: QnnCalibration::Int8Ready,
        }
    }

    #[test]
    fn qnn_strict_verification_rejects_cpu_fallback() {
        let good = strict_evidence();
        assert_eq!(good.verify_strict(), Ok(()));

        let mut cpu = good.clone();
        cpu.backend_name = "CPU".to_string();
        assert_eq!(
            cpu.verify_strict(),
            Err("QNN backend is not HTP (CPU fallback is not NPU)")
        );

        let mut host = good.clone();
        host.is_dsp_device = false;
        assert_eq!(
            host.verify_strict(),
            Err("QNN backend is not a DSP/NPU device")
        );

        let mut empty = good.clone();
        empty.ops_on_htp = 0;
        assert_eq!(empty.verify_strict(), Err("no graph ops delegated to HTP"));

        let mut mixed = good.clone();
        mixed.ops_on_fallback = 1;
        assert_eq!(
            mixed.verify_strict(),
            Err("graph contains fallback-partition ops")
        );

        let mut pending = good;
        pending.calibration = QnnCalibration::Pending;
        assert_eq!(
            pending.verify_strict(),
            Err("QNN graph calibration is still pending")
        );
    }

    #[test]
    fn qnn_cache_never_promotes_cpu_contexts() {
        let mut loader = QnnDynamicLoader::new();
        // No QAIRT library on the Windows host: loader must remain unavailable.
        assert!(!loader.load());
        assert_eq!(loader.state(), QnnLoadState::Unavailable);
        let key = QnnContextCacheKey::new([7u8; 32], 4096, Precision::Fp16, 1);
        assert!(key.is_npu_key());
        assert_eq!(loader.cached_context(&key), None);

        // Even with a synthetic loaded state, strict verification still checks
        // the partition evidence on insertion.
        loader.state.htp_loaded = true;
        let bad = QnnPartitionEvidence {
            backend_name: "cpu".to_string(),
            ..Default::default()
        };
        assert!(loader.insert_context(key.clone(), 1, bad, ExecutionMode::Strict).is_err());
        assert_eq!(loader.cache_len(), 0);
        loader
            .insert_context(key.clone(), 42, strict_evidence(), ExecutionMode::Strict)
            .unwrap();
        assert_eq!(loader.cached_context(&key), Some(42));
        assert_eq!(loader.state(), QnnLoadState::ContextCached);
        loader.clear_cache();
        assert_eq!(loader.cache_len(), 0);
        assert_eq!(QnnLibraryId::Cpu.filename(), "libQnnCpu.so");
        assert!(!QnnLibraryId::Cpu.is_npu());
    }

    // -----------------------------------------------------------------------
    // Vulkan fused-pixel shader sources
    // -----------------------------------------------------------------------

    /// Every `#ifdef AURORA_PF_*` guard in a shader source, deduplicated.
    fn shader_guards(source: &str) -> Vec<&str> {
        let mut guards: Vec<&str> = source
            .lines()
            .filter_map(|line| line.trim().strip_prefix("#ifdef "))
            .map(str::trim)
            .filter(|name| name.starts_with("AURORA_PF_"))
            .collect();
        guards.sort_unstable();
        guards.dedup();
        guards
    }

    /// Shader source with `//` comments removed, so the assertions below are
    /// about directives and code rather than about the prose that explains the
    /// choices (the prose names things the code deliberately does not use).
    fn shader_code(source: &str) -> String {
        source
            .lines()
            .map(|line| match line.find("//") {
                Some(index) => &line[..index],
                None => line,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn adreno_shader_keeps_the_shared_336_byte_abi() {
        let code = shader_code(PIXEL_FUSION_ADRENO_COMP);
        assert!(code.contains("#version 450"));
        assert!(code.contains("local_size_x = 64"));
        assert!(code.contains("GL_KHR_shader_subgroup_basic"));
        assert!(code.contains("GL_KHR_shader_subgroup_vote"));
        assert!(code.contains("GL_EXT_shader_16bit_storage"));
        assert!(code.contains("std430"));
        assert!(code.contains("PIXEL_FUSION_MAX_OPS 16"));
        assert!(code.contains("round("));
        assert!(code.contains("PF_LUT3D"));
        assert!(code.contains("float16_t"));
        // No 16-bit arithmetic: parity with the fp32 CPU oracle comes first.
        assert!(!code.contains("mediump"));
        assert!(!code.contains("AURORA_PF_FP16_MATH"));

        assert_eq!(PIXEL_FUSION_OP_BYTES, 20);
        assert_eq!(PIXEL_FUSION_OPS_OFFSET, 16);
        assert_eq!(PIXEL_FUSION_UNIFORMS_BYTES, 336);
    }

    #[test]
    fn mali_shader_is_wave32_fp32_without_subgroup_assumptions() {
        let code = shader_code(PIXEL_FUSION_MALI_COMP);
        assert!(code.contains("#version 450"));
        assert!(code.contains("local_size_x = 32"));
        assert!(code.contains("std430"));
        assert!(code.contains("precise"));
        assert!(shader_guards(PIXEL_FUSION_MALI_COMP).is_empty());
        // No subgroup, no fp16 storage/arithmetic, no mediump: a Bifrost or
        // Valhall `mediump` would silently become f16 math.
        assert!(!code.contains("subgroup"));
        assert!(!code.contains("GL_EXT_shader_16bit_storage"));
        assert!(!code.contains("mediump"));
        // No workgroup shared memory and no barrier: the chain is per-pixel.
        assert!(!code.contains("shared uint"));
        assert!(!code.contains("barrier("));
    }

    #[test]
    fn every_shader_guard_is_produced_by_the_selector() {
        assert_eq!(shader_guards(PIXEL_FUSION_ADRENO_COMP), vec!["AURORA_PF_FP16"]);

        let mut features = VulkanDeviceFeatures::synthetic(AndroidGpuArchitecture::Adreno);
        features.subgroup_size = 64;
        features.max_workgroup_invocations = 64;

        let plain = select_vulkan_shader(&features, false).unwrap();
        assert!(plain.defines.is_empty());
        assert!(!plain.uses_fp16_lut_tables);

        let fp16 = select_vulkan_shader(&features, true).unwrap();
        assert_eq!(fp16.defines, SHADER_DEFINES_FP16_TABLES);
        assert!(fp16.has_define("AURORA_PF_FP16"));
        assert!(fp16.uses_fp16_lut_tables);
        for define in fp16.defines {
            assert!(
                shader_guards(fp16.source).contains(define),
                "selector produces {define} but the source never guards on it"
            );
        }
    }

    #[test]
    fn shader_selection_is_feature_driven_not_name_driven() {
        // Adreno name, 32-wide subgroup: the 64-wide source is illegal here.
        let mut adreno32 = VulkanDeviceFeatures::synthetic(AndroidGpuArchitecture::Adreno);
        adreno32.subgroup_size = 32;
        let program = select_vulkan_shader(&adreno32, false).unwrap();
        assert_eq!(program.variant, AndroidShaderVariant::Wave32Fp32);
        assert_eq!(program.local_size_x, 32);
        assert_eq!(program.source, PIXEL_FUSION_MALI_COMP);

        // Adreno name without VK_KHR_subgroup: still wave32.
        let mut no_subgroup = adreno32.clone();
        no_subgroup.supports_subgroup = false;
        assert_eq!(
            select_vulkan_shader(&no_subgroup, false).unwrap().variant,
            AndroidShaderVariant::Wave32Fp32
        );

        // A Mali device reporting Adreno-class features still cannot take the
        // Adreno source: the architecture comes from the reported device.
        let mut mali = VulkanDeviceFeatures::synthetic(AndroidGpuArchitecture::Mali);
        mali.subgroup_size = 64;
        mali.max_workgroup_invocations = 256;
        mali.supports_fp16_storage = true;
        let mali_program = select_vulkan_shader(&mali, false).unwrap();
        assert_eq!(mali_program.variant, AndroidShaderVariant::Wave32Fp32);
        assert_eq!(select_vulkan_shader(&mali, true).unwrap_err(),
            "FP16 LUT tables are only available on the Adreno subgroup-64 shader");

        // Xclipse (RDNA) and Immortalis use the wave32 source as well.
        for arch in [
            AndroidGpuArchitecture::Immortalis,
            AndroidGpuArchitecture::Xclipse,
        ] {
            let mut features = VulkanDeviceFeatures::synthetic(arch);
            features.subgroup_size = 64;
            assert_eq!(
                select_vulkan_shader(&features, false).unwrap().variant,
                AndroidShaderVariant::Wave32Fp32
            );
        }

        // Adreno with real 64-wide subgroup support takes the Adreno source.
        let adreno64 = {
            let mut features = VulkanDeviceFeatures::synthetic(AndroidGpuArchitecture::Adreno);
            features.subgroup_size = 64;
            features.max_workgroup_invocations = 64;
            features
        };
        let adreno_program = select_vulkan_shader(&adreno64, false).unwrap();
        assert_eq!(adreno_program.variant, AndroidShaderVariant::AdrenoSubgroup64);
        assert_eq!(adreno_program.local_size_x, 64);
        assert_eq!(adreno_program.source, PIXEL_FUSION_ADRENO_COMP);

        // Feature gates, not names, decide the FP16 table path.
        let mut no_16 = adreno64.clone();
        no_16.supports_fp16_storage = false;
        assert_eq!(
            select_vulkan_shader(&no_16, true).unwrap_err(),
            "FP16 LUT tables need VK_KHR_16bit_storage"
        );
        let mut storage_only = adreno64.clone();
        storage_only.supports_fp16_arithmetic = false;
        assert_eq!(
            select_vulkan_shader(&storage_only, true).unwrap_err(),
            "FP16 LUT tables need VK_KHR_shader_float16_int8"
        );

        // Driver/kernel state gates first, exactly like the candidate table.
        let mut not_ready = adreno64.clone();
        not_ready.driver_ready = false;
        assert_eq!(
            select_vulkan_shader(&not_ready, false).unwrap_err(),
            "vulkan driver not ready"
        );
        let mut no_kernel = adreno64.clone();
        no_kernel.kernel_compiled = false;
        assert_eq!(
            select_vulkan_shader(&no_kernel, false).unwrap_err(),
            "fused pixel shader not compiled"
        );
        let mut tiny_group = adreno64;
        tiny_group.max_workgroup_invocations = 16;
        assert_eq!(
            select_vulkan_shader(&tiny_group, false).unwrap_err(),
            "vulkan workgroup limit is smaller than the shader local_size_x"
        );
    }

    #[test]
    fn soc_family_labels_never_bypass_feature_gates() {
        assert_eq!(
            AndroidSocFamily::from_soc_name("Qualcomm Snapdragon 8 Gen 3"),
            AndroidSocFamily::Snapdragon
        );
        assert_eq!(
            AndroidSocFamily::from_soc_name("MediaTek Dimensity 9300"),
            AndroidSocFamily::MediaTek
        );
        assert_eq!(
            AndroidSocFamily::from_soc_name("samsung exynos 2400"),
            AndroidSocFamily::Exynos
        );
        assert_eq!(
            AndroidSocFamily::from_soc_name("Google Tensor G3"),
            AndroidSocFamily::Tensor
        );
        assert_eq!(
            AndroidSocFamily::from_soc_name("rockchip rk3588"),
            AndroidSocFamily::Unknown
        );
        assert!(AndroidSocFamily::Tensor
            .hint_architectures()
            .contains(&AndroidGpuArchitecture::Mali));
        assert_eq!(AndroidSocFamily::Snapdragon.as_str(), "snapdragon");

        // Google Tensor G3 reports a Mali GPU: the label follows the report,
        // and weak features still land on the wave32 source.
        let mut tensor = VulkanDeviceFeatures::synthetic(AndroidGpuArchitecture::Mali);
        tensor.device_name = "Mali-G715".to_string();
        tensor.supports_subgroup = false;
        assert_eq!(
            select_vulkan_shader(&tensor, false).unwrap().variant,
            AndroidShaderVariant::Wave32Fp32
        );
        // Older Tensor (PowerVR) reports a name nobody classifies; that is
        // Generic, not a fabricated Adreno/Mali row.
        assert_eq!(
            AndroidGpuArchitecture::from_device_name("PowerVR Rogue GE8320"),
            AndroidGpuArchitecture::Generic
        );
        // A Snapdragon label cannot upgrade a weak feature report.
        let mut weak = VulkanDeviceFeatures::synthetic(AndroidGpuArchitecture::Adreno);
        weak.device_name = "Adreno (TM) 740".to_string();
        weak.supports_subgroup = false;
        assert_eq!(
            select_vulkan_shader(&weak, false).unwrap().variant,
            AndroidShaderVariant::Wave32Fp32
        );
    }

    #[test]
    fn uniforms_header_matches_the_shared_layout() {
        let header = PixelFusionHeader {
            width: 4096,
            height: 2160,
            op_count: 3,
            vec_load: 4,
        };
        let bytes = header.to_bytes();
        assert_eq!(bytes.len(), 16);
        assert_eq!(&bytes[0..4], &4096i32.to_le_bytes());
        assert_eq!(&bytes[4..8], &2160i32.to_le_bytes());
        assert_eq!(&bytes[8..12], &3i32.to_le_bytes());
        assert_eq!(&bytes[12..16], &4i32.to_le_bytes());

        let block = header.encode();
        assert_eq!(block.len(), 336);
        assert_eq!(&block[..16], &bytes[..]);
        assert!(block[16..].iter().all(|byte| *byte == 0));

        // The last descriptor ends exactly at the end of the block.
        let last_op = PIXEL_FUSION_OPS_OFFSET + (PIXEL_FUSION_MAX_OPS - 1) * PIXEL_FUSION_OP_BYTES;
        assert_eq!(last_op + PIXEL_FUSION_OP_BYTES, PIXEL_FUSION_UNIFORMS_BYTES);
        // `p0` of every descriptor sits at +12 and `p1` at +16.
        assert_eq!(PIXEL_FUSION_OP_BYTES - 12, 8);
    }

    // -----------------------------------------------------------------------
    // QNN HTP context cache
    // -----------------------------------------------------------------------

    fn graph_config(precision: Precision) -> QnnGraphConfig {
        QnnGraphConfig {
            graph_name: "pixel_stage_fusion".to_string(),
            precision,
            soc_model: 0x213,
            dsp_arch: 75,
            vtcm_mb: 8,
            num_hvx_threads: 4,
            graph_sha256: [9u8; 32],
        }
    }

    fn inference_receipt() -> QnnInferenceReceipt {
        QnnInferenceReceipt {
            backend_name: "HTP".to_string(),
            is_dsp_device: true,
            successful_executes: 3,
            shape_verified_executes: 3,
            parity_verified_executes: 0,
            ops_on_fallback: 0,
            graph_finalized: true,
            output_bytes_verified: 3 * 1024,
        }
    }

    #[test]
    fn qnn_graph_config_hash_tracks_every_binary_input() {
        let base = graph_config(Precision::Fp16);
        assert_eq!(base.fingerprint(), graph_config(Precision::Fp16).fingerprint());
        assert_ne!(base.fingerprint(), graph_config(Precision::Fp32).fingerprint());

        let mut vtcm = base.clone();
        vtcm.vtcm_mb = 16;
        assert_ne!(base.fingerprint(), vtcm.fingerprint());
        let mut threads = base.clone();
        threads.num_hvx_threads = 8;
        assert_ne!(base.fingerprint(), threads.fingerprint());
        let mut soc = base.clone();
        soc.soc_model = 0x243;
        assert_ne!(base.fingerprint(), soc.fingerprint());

        let key_a = QnnContextCacheKey::with_graph_config([1u8; 32], 4096, 7, &base);
        let key_b = QnnContextCacheKey::with_graph_config([1u8; 32], 4096, 7, &vtcm);
        assert_ne!(key_a, key_b, "graph config must be part of the key");
        let key_c = QnnContextCacheKey::with_graph_config([2u8; 32], 4096, 7, &base);
        assert_ne!(key_a, key_c, "model digest must be part of the key");
        // `new` is the minimal configuration and stays consistent with it.
        let minimal = QnnContextCacheKey::new([1u8; 32], 4096, Precision::Fp16, 7);
        assert_eq!(
            minimal.graph_config_hash,
            QnnGraphConfig::minimal(Precision::Fp16).fingerprint()
        );
        assert_eq!(minimal.precision, Precision::Fp16);
    }

    #[test]
    fn qnn_context_is_not_npu_ready_until_a_real_inference_is_recorded() {
        let key = QnnContextCacheKey::with_graph_config(
            [3u8; 32],
            8192,
            5,
            &graph_config(Precision::Fp16),
        );
        let mut cache = QnnContextCache::new(4, 1 << 20);
        cache
            .insert_prepared(key.clone(), "ctx/pixel_stage.bin", [4u8; 32], 8192)
            .unwrap();
        assert_eq!(
            cache.get(&key).unwrap().state,
            QnnContextLoadState::BinaryPresent
        );
        assert!(!cache.npu_ready(&key));

        assert_eq!(
            cache.mark_context_created(&key, 0, strict_evidence(), ExecutionMode::Strict),
            Err("QNN context handle is null")
        );
        cache
            .mark_context_created(&key, 77, strict_evidence(), ExecutionMode::Strict)
            .unwrap();
        assert_eq!(
            cache.get(&key).unwrap().state,
            QnnContextLoadState::ContextCreated
        );
        // A created context is still not an inference.
        assert!(!cache.npu_ready(&key));

        // CPU fallback receipts are rejected outright.
        let mut cpu = inference_receipt();
        cpu.backend_name = "CPU".to_string();
        cpu.is_dsp_device = false;
        assert_eq!(
            cache.record_inference(&key, cpu, ExecutionMode::Strict),
            Err("QNN inference did not run on a DSP device")
        );
        // Fallback-partition ops reject the NPU claim in both modes.
        let mut mixed = inference_receipt();
        mixed.ops_on_fallback = 2;
        assert_eq!(
            cache.record_inference(&key, mixed, ExecutionMode::AutoFallback),
            Err("QNN inference used fallback-partition ops")
        );
        // An execute that never happened is not a run.
        let mut never_ran = inference_receipt();
        never_ran.successful_executes = 0;
        assert_eq!(
            cache.record_inference(&key, never_ran, ExecutionMode::Strict),
            Err("QNN graph never executed successfully")
        );
        // Nor is an unverified output shape.
        let mut unchecked = inference_receipt();
        unchecked.shape_verified_executes = 0;
        assert_eq!(
            cache.record_inference(&key, unchecked, ExecutionMode::Strict),
            Err("QNN graph output shape was never verified")
        );
        // An execute on a graph that was never finalized is not a run either.
        let mut unfinalised = inference_receipt();
        unfinalised.graph_finalized = false;
        assert_eq!(
            cache.record_inference(&key, unfinalised, ExecutionMode::Strict),
            Err("QNN graph was never finalized")
        );
        // Nor is one whose output bytes were never counted.
        let mut uncounted = inference_receipt();
        uncounted.output_bytes_verified = 0;
        assert_eq!(
            cache.record_inference(&key, uncounted, ExecutionMode::Strict),
            Err("QNN execute output was never byte-verified")
        );

        cache
            .record_inference(&key, inference_receipt(), ExecutionMode::Strict)
            .unwrap();
        assert!(cache.npu_ready(&key));
        assert_eq!(cache.verified_count(), 1);
        assert_eq!(
            cache.get(&key).unwrap().state,
            QnnContextLoadState::InferenceVerified
        );
        // Byte parity is a separate claim from NPU execution.
        assert!(!cache
            .get(&key)
            .unwrap()
            .inference
            .as_ref()
            .unwrap()
            .is_byte_parity());
    }

    #[test]
    fn qnn_context_cache_rejects_unknown_binaries_and_evicts_fifo() {
        let mut cache = QnnContextCache::new(2, 4096);
        let key = |n: u8| {
            QnnContextCacheKey::with_graph_config(
                [n; 32],
                1024,
                1,
                &graph_config(Precision::Fp16),
            )
        };
        assert_eq!(
            cache.insert_prepared(key(1), "a.bin", [0u8; 32], 1024),
            Err("QNN context binary digest is unknown")
        );
        assert_eq!(
            cache.insert_prepared(key(1), "a.bin", [1u8; 32], 0),
            Err("QNN context binary is empty")
        );
        cache.insert_prepared(key(1), "a.bin", [1u8; 32], 1024).unwrap();
        cache.insert_prepared(key(2), "b.bin", [2u8; 32], 1024).unwrap();
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.total_bytes(), 2048);

        // max_entries == 2, so the third insert evicts the oldest.
        cache.insert_prepared(key(3), "c.bin", [3u8; 32], 1024).unwrap();
        assert_eq!(cache.len(), 2);
        assert!(cache.get(&key(1)).is_none());
        assert!(cache.get(&key(3)).is_some());
        assert_eq!(cache.total_bytes(), 2048);

        // A binary that cannot fit at all is refused instead of thrashing.
        let big_key = QnnContextCacheKey::with_graph_config(
            [4u8; 32],
            8192,
            1,
            &graph_config(Precision::Fp16),
        );
        assert_eq!(
            cache.insert_prepared(big_key, "d.bin", [4u8; 32], 8192),
            Err("QNN context binary is larger than the cache budget")
        );
        assert!(cache.get(&key(4)).is_none());

        // The path and digest of the surviving entry are the metadata callers
        // reload the context from.
        let entry = cache.get(&key(3)).unwrap();
        assert_eq!(entry.binary_path, PathBuf::from("c.bin"));
        assert_eq!(entry.binary_sha256, [3u8; 32]);
        assert!(cache.mark_failed(&key(3)));
        assert_eq!(cache.get(&key(3)).unwrap().state, QnnContextLoadState::Failed);
        assert!(!cache.mark_failed(&key(1)));
    }

    #[test]
    fn qnn_cache_frees_each_native_context_exactly_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static FREED: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "C" fn record_free(_context: *mut std::ffi::c_void) -> u64 {
            FREED.fetch_add(1, Ordering::SeqCst);
            0
        }

        let key = |n: u8| {
            QnnContextCacheKey::with_graph_config(
                [n; 32],
                1024,
                1,
                &graph_config(Precision::Fp16),
            )
        };
        FREED.store(0, Ordering::SeqCst);

        let mut cache = QnnContextCache::new(2, 4096);
        cache.set_context_free(Some(record_free as usize));

        cache
            .insert_context(key(1), 0x1000, strict_evidence(), ExecutionMode::Strict)
            .unwrap();
        assert_eq!(FREED.load(Ordering::SeqCst), 0);

        // Discarding a failed context frees it once; a repeated failure on the
        // now-empty entry cannot free the same handle twice.
        assert!(cache.mark_failed(&key(1)));
        assert_eq!(FREED.load(Ordering::SeqCst), 1);
        assert!(cache.mark_failed(&key(1)));
        assert_eq!(FREED.load(Ordering::SeqCst), 1);

        cache
            .insert_context(key(2), 0x2000, strict_evidence(), ExecutionMode::Strict)
            .unwrap();
        assert_eq!(FREED.load(Ordering::SeqCst), 1);

        // Re-registering the same key with a new handle frees the old one.
        cache
            .insert_context(key(2), 0x3000, strict_evidence(), ExecutionMode::Strict)
            .unwrap();
        assert_eq!(FREED.load(Ordering::SeqCst), 2);

        // FIFO eviction releases the handle of the evicted entry (key(1) has no
        // live handle left, key(2) still owns 0x3000).
        cache
            .insert_prepared(key(3), "c.bin", [3u8; 32], 1024)
            .unwrap();
        assert_eq!(FREED.load(Ordering::SeqCst), 2);
        cache
            .insert_prepared(key(4), "d.bin", [4u8; 32], 1024)
            .unwrap();
        assert_eq!(FREED.load(Ordering::SeqCst), 3);

        // Clearing releases the last live handles exactly once.
        cache.clear();
        assert_eq!(FREED.load(Ordering::SeqCst), 3);
        assert_eq!(cache.released_contexts(), 3);
        cache.clear();
        assert_eq!(FREED.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn dlopen_success_is_never_inference_success() {
        let mut loader = QnnDynamicLoader::new();
        assert!(!loader.load());
        assert_eq!(loader.state(), QnnLoadState::Unavailable);

        // Simulate the case a device-side run would produce: both QNN libraries
        // opened, nothing created yet.
        loader.state.htp_loaded = true;
        loader.state.system_loaded = true;
        assert_eq!(loader.state(), QnnLoadState::Loaded);

        // A prepared binary is only accepted once the HTP backend is loaded.
        let mut unloaded = QnnDynamicLoader::new();
        assert_eq!(
            unloaded.insert_prepared(
                QnnContextCacheKey::with_graph_config([9u8; 32], 4096, 2, &graph_config(Precision::Fp16)),
                "x.bin",
                [9u8; 32],
                4096,
            ),
            Err("QAIRT HTP backend is not loaded")
        );

        let key = QnnContextCacheKey::with_graph_config(
            [5u8; 32],
            4096,
            2,
            &graph_config(Precision::Fp16),
        );
        loader
            .insert_context(key.clone(), 9, strict_evidence(), ExecutionMode::Strict)
            .unwrap();
        assert_eq!(loader.state(), QnnLoadState::ContextCached);
        assert!(!loader.npu_ready(&key));
        assert_eq!(loader.cached_context(&key), Some(9));

        // The binary path through the cache: prepared binary -> created context
        // -> verified inference, each step gated on the previous one.
        let prepared = QnnContextCacheKey::with_graph_config(
            [7u8; 32],
            2048,
            2,
            &graph_config(Precision::Fp16),
        );
        loader
            .insert_prepared(prepared.clone(), "ctx.bin", [8u8; 32], 2048)
            .unwrap();
        assert!(loader.cached_context(&prepared).is_none());
        loader
            .mark_context_created(&prepared, 21, strict_evidence(), ExecutionMode::Strict)
            .unwrap();
        assert_eq!(loader.cached_context(&prepared), Some(21));
        assert!(!loader.npu_ready(&prepared));

        loader
            .record_inference(&key, inference_receipt(), ExecutionMode::Strict)
            .unwrap();
        assert_eq!(loader.state(), QnnLoadState::InferenceVerified);
        assert!(loader.npu_ready(&key));

        // A rejected partition is reported as such, not as "loaded and fine".
        let other = QnnContextCacheKey::with_graph_config(
            [6u8; 32],
            4096,
            2,
            &graph_config(Precision::Fp16),
        );
        let cpu_only = QnnPartitionEvidence {
            backend_name: "CPU".to_string(),
            is_dsp_device: false,
            ops_on_htp: 0,
            ..Default::default()
        };
        assert_eq!(
            loader.insert_context(other, 10, cpu_only, ExecutionMode::Strict),
            Err("QNN backend is not a DSP/NPU device")
        );
        assert_eq!(loader.context_cache().len(), 2);
    }

    // -----------------------------------------------------------------------
    // ADPF preview budget and PerformanceHint session
    // -----------------------------------------------------------------------

    fn adreno_wave64_features() -> VulkanDeviceFeatures {
        let mut features = VulkanDeviceFeatures::synthetic(AndroidGpuArchitecture::Adreno);
        features.supports_subgroup = true;
        features.subgroup_size = 64;
        features.max_workgroup_invocations = 64;
        features
    }

    #[test]
    fn adpf_budget_contracts_preview_tile_and_concurrency() {
        let features = adreno_wave64_features();
        let program = select_vulkan_shader(&features, false).unwrap();
        let candidate = select_vulkan_candidate(&features).unwrap();
        let mut budget = AdpfThermalBudget::new(ResourceBudget::conservative_mobile(), 16_666_667);

        let cool = budget.plan(&candidate, &program).unwrap();
        assert_eq!(cool.budget_pct, 100);
        assert_eq!(cool.concurrent_dispatches, 2);
        assert_eq!(cool.hint, AdpfHint::Start);
        assert_eq!(cool.tile_rows, candidate.tile_rows);
        assert_eq!(cool.workgroup_x, 64);
        assert!(!cool.workgroup_adjusted);
        assert!(cool.can_dispatch());

        budget.set_thermal_status(AdpfThermalStatus::Red);
        let hot = budget.plan(&candidate, &program).unwrap();
        assert!(hot.budget_pct < cool.budget_pct);
        assert_eq!(hot.concurrent_dispatches, 1);
        assert!(hot.tile_rows < cool.tile_rows);
        assert!(hot.tile_rows >= 4);

        budget.set_thermal_status(AdpfThermalStatus::Shutdown);
        let dead = budget.plan(&candidate, &program).unwrap();
        assert_eq!(dead.budget_pct, 0);
        assert_eq!(dead.hint, AdpfHint::Stop);
        assert_eq!(dead.concurrent_dispatches, 0);
        assert!(!dead.can_dispatch());
    }

    #[test]
    fn memory_pressure_shrinks_the_preview_when_thermal_is_green() {
        assert_eq!(
            AndroidMemoryPressure::from_trim_level(0),
            AndroidMemoryPressure::Normal
        );
        assert_eq!(
            AndroidMemoryPressure::from_trim_level(5),
            AndroidMemoryPressure::Moderate
        );
        assert_eq!(
            AndroidMemoryPressure::from_trim_level(10),
            AndroidMemoryPressure::Low
        );
        assert_eq!(
            AndroidMemoryPressure::from_trim_level(15),
            AndroidMemoryPressure::Critical
        );
        assert_eq!(
            AndroidMemoryPressure::from_trim_level(80),
            AndroidMemoryPressure::Critical
        );
        // Pressure is monotonic.
        assert!(
            AndroidMemoryPressure::Normal.scale_pct()
                > AndroidMemoryPressure::Moderate.scale_pct()
        );
        assert!(
            AndroidMemoryPressure::Low.scale_pct()
                > AndroidMemoryPressure::Critical.scale_pct()
        );

        let features = adreno_wave64_features();
        let program = select_vulkan_shader(&features, false).unwrap();
        let candidate = select_vulkan_candidate(&features).unwrap();
        let mut budget = AdpfThermalBudget::new(ResourceBudget::conservative_mobile(), 16_666_667);
        budget.set_memory_pressure(AndroidMemoryPressure::Low);
        let low = budget.plan(&candidate, &program).unwrap();
        // `Low` and `Critical` both set the legacy `low_memory` cap (25 %), and
        // the pressure scale only shrinks further.
        assert_eq!(low.budget_pct, 25);
        assert!(low.tile_rows <= candidate.tile_rows);

        budget.set_memory_pressure(AndroidMemoryPressure::Critical);
        let critical = budget.plan(&candidate, &program).unwrap();
        assert_eq!(critical.budget_pct, 15);
        assert_eq!(critical.tile_rows, 4);
        assert!(!critical.can_dispatch());

        // Green thermal plus one relaxation cannot widen anything back beyond
        // the static candidate.
        budget.set_memory_pressure(AndroidMemoryPressure::Normal);
        let recovered = budget.plan(&candidate, &program).unwrap();
        assert_eq!(recovered.tile_rows, candidate.tile_rows);
    }

    #[test]
    fn frame_time_overruns_contract_and_good_frames_recover() {
        let mut budget = AdpfThermalBudget::new(ResourceBudget::conservative_mobile(), 16_000_000);
        assert_eq!(budget.contraction_pct(), 100);

        // Inside the 125 % band: no change.
        budget.on_frame(19_000_000);
        assert_eq!(budget.contraction_step(), 0);
        // Two consecutive overruns: one step.
        budget.on_frame(30_000_000);
        assert_eq!(budget.contraction_step(), 0);
        budget.on_frame(30_000_000);
        assert_eq!(budget.contraction_step(), 1);
        assert_eq!(budget.contraction_pct(), 70);

        budget.on_frame(30_000_000);
        budget.on_frame(30_000_000);
        assert_eq!(budget.contraction_step(), 2);
        assert_eq!(budget.contraction_pct(), 45);

        // Recovery needs four good frames per step, not one.
        for _ in 0..3 {
            budget.on_frame(8_000_000);
        }
        assert_eq!(budget.contraction_step(), 2);
        budget.on_frame(8_000_000);
        assert_eq!(budget.contraction_step(), 1);

        assert!(budget.measured_frame_ns() > 0);
        assert!(budget.frame_samples() >= 9);
        // A zero-duration report is ignored instead of poisoning the EWMA.
        let before = budget.measured_frame_ns();
        budget.on_frame(0);
        assert_eq!(budget.measured_frame_ns(), before);
    }

    #[test]
    fn preview_plan_follows_the_compiled_shader_local_size() {
        // A Mali device can report a 64-wide subgroup, which makes the static
        // candidate table pick workgroup_x = 64; the compiled shader is the
        // 32-wide source, so the plan must follow the shader and say so.
        let mut features = VulkanDeviceFeatures::synthetic(AndroidGpuArchitecture::Mali);
        features.subgroup_size = 64;
        features.max_workgroup_invocations = 128;
        let candidate = select_vulkan_candidate(&features).unwrap();
        assert_eq!(candidate.workgroup_x, 64);
        let program = select_vulkan_shader(&features, false).unwrap();
        assert_eq!(program.local_size_x, 32);

        let budget = AdpfThermalBudget::new(ResourceBudget::conservative_mobile(), 16_000_000);
        let plan = budget.plan(&candidate, &program).unwrap();
        assert_eq!(plan.workgroup_x, 32);
        assert!(plan.workgroup_adjusted);

        // Matching widths report no adjustment.
        let adreno = adreno_wave64_features();
        let candidate = select_vulkan_candidate(&adreno).unwrap();
        let program = select_vulkan_shader(&adreno, false).unwrap();
        let plan = budget.plan(&candidate, &program).unwrap();
        assert_eq!(plan.workgroup_x, program.local_size_x);
        assert!(!plan.workgroup_adjusted);
    }

    #[test]
    fn performance_hint_session_reports_and_adjusts_the_frame_budget() {
        let mut manager = PerformanceHintManager::new();
        assert_eq!(manager.state(), PerformanceHintState::Unavailable);
        assert_eq!(
            manager.create_session(&[1, 2], 16_000_000),
            Err("ADPF performance hint manager is unavailable")
        );
        // No libandroid.so on the Windows host.
        assert!(!manager.load());
        assert_eq!(manager.state(), PerformanceHintState::Unavailable);

        // Synthetic loaded state exercises the session state machine locally.
        manager.loaded = true;
        assert_eq!(manager.state(), PerformanceHintState::Loaded);
        assert_eq!(
            manager.create_session(&[], 16_000_000),
            Err("ADPF hint session needs at least one thread")
        );
        assert_eq!(
            manager.create_session(&[-1], 16_000_000),
            Err("ADPF hint session thread id is negative")
        );
        assert_eq!(
            manager.create_session(&[1], 0),
            Err("ADPF hint target work duration is out of range")
        );
        assert_eq!(
            manager.create_session(&[1], PerformanceHintManager::MAX_TARGET_NS + 1),
            Err("ADPF hint target work duration is out of range")
        );

        let session_id = manager.create_session(&[7, 8], 16_000_000).unwrap();
        assert_eq!(manager.state(), PerformanceHintState::SessionActive);
        assert_eq!(manager.frame_budget_ns(), Some(16_000_000));
        assert_eq!(manager.session().unwrap().session_id, session_id);
        assert_eq!(manager.session().unwrap().thread_ids, vec![7, 8]);

        assert_eq!(
            manager.update_target(0),
            Err("ADPF hint target work duration is out of range")
        );
        manager.update_target(8_000_000).unwrap();
        assert_eq!(manager.frame_budget_ns(), Some(8_000_000));

        assert_eq!(
            manager.report_actual(0),
            Err("ADPF hint report needs a positive work duration")
        );
        manager.report_actual(9_000_000).unwrap();
        assert_eq!(manager.session().unwrap().reported_frames, 1);
        assert_eq!(manager.session().unwrap().last_reported_ns, 9_000_000);

        let mut budget = AdpfThermalBudget::new(ResourceBudget::conservative_mobile(), 16_000_000);
        budget.adopt_hint_target(&manager).unwrap();
        assert_eq!(budget.target_frame_ns(), 8_000_000);
        budget.report_frame(&mut manager, 9_000_000).unwrap();
        assert_eq!(manager.session().unwrap().reported_frames, 2);

        manager.close();
        assert_eq!(manager.state(), PerformanceHintState::Loaded);
        assert_eq!(
            budget.adopt_hint_target(&manager),
            Err("ADPF hint session is not active")
        );
        assert_eq!(
            manager.report_actual(1),
            Err("ADPF hint session is not active")
        );
        // One zero-duration report while active, one report after close.
        assert_eq!(manager.rejected_reports(), 2);
    }
}

// ---------------------------------------------------------------------------
// Host tests for the execution contracts added on top of the selector
// ---------------------------------------------------------------------------

#[cfg(test)]
mod platform_contract_tests {
    use super::*;

    fn stronger_features(arch: AndroidGpuArchitecture) -> VulkanDeviceFeatures {
        let mut features = VulkanDeviceFeatures::synthetic(arch);
        features.supports_subgroup = true;
        features.subgroup_size = arch.preferred_subgroup_hint();
        features.max_workgroup_invocations = 256;
        features
    }

    fn verified_receipt() -> VulkanDispatchReceipt {
        VulkanDispatchReceipt {
            device_name: "Adreno (TM) 740".to_string(),
            shader_module_created: true,
            pipeline_created: true,
            dispatch_count: 1,
            queue_submit_ok: 1,
            fence_signaled: 1,
            hw_buffer_acquires: 1,
            hw_buffer_releases: 1,
            pipeline_layout_created: true,
            descriptor_set_created: true,
            command_buffer_recorded: true,
        }
    }

    fn buffer_descriptor() -> HardwareBufferDescriptor {
        HardwareBufferDescriptor {
            width: 1920,
            height: 1080,
            layers: 1,
            format: HardwareBufferFormat::Rgba8Unorm,
            stride_bytes: 1920 * 4,
            sampled_image_usage: true,
            color_attachment_usage: false,
        }
    }

    fn strict_qnn_evidence() -> QnnPartitionEvidence {
        QnnPartitionEvidence {
            backend_name: "HTP".to_string(),
            device_id: 1,
            is_dsp_device: true,
            ops_on_htp: 12,
            ops_on_fallback: 0,
            calibration: QnnCalibration::Int8Ready,
        }
    }

    fn qnn_receipt() -> QnnInferenceReceipt {
        QnnInferenceReceipt {
            backend_name: "HTP".to_string(),
            is_dsp_device: true,
            successful_executes: 2,
            shape_verified_executes: 2,
            parity_verified_executes: 0,
            ops_on_fallback: 0,
            graph_finalized: true,
            output_bytes_verified: 2 * 1024,
        }
    }

    fn full_symbol_table() -> QnnSymbolTable {
        let pairs: Vec<(&'static str, usize)> = QNN_EXECUTION_SYMBOLS
            .iter()
            .enumerate()
            .map(|(index, name)| (*name, index + 1))
            .collect();
        QnnSymbolTable::from_pairs(pairs)
    }

    #[test]
    fn vulkan_symbols_and_receipts_gate_the_execution_state() {
        let mut session = VulkanExecutionSession::new();
        assert_eq!(session.state(), VulkanExecutionState::Unavailable);
        assert!(!session.load());
        assert_eq!(session.state(), VulkanExecutionState::Unavailable);
        assert_eq!(
            require_dispatch_evidence(&session, ExecutionMode::Strict),
            Err("strict mode rejects Vulkan dispatch: no real device execution evidence")
        );

        // Synthetic loader state: symbols resolved, no device yet.
        session.loaded = true;
        session.bindings = VulkanDispatchBindings {
            get_instance_proc_addr: 1,
            ..VulkanDispatchBindings::default()
        };
        assert!(!session.bindings().is_dispatch_ready());
        assert!(session
            .bindings()
            .missing_symbols()
            .contains(&"vkCmdDispatch"));
        assert_eq!(session.state(), VulkanExecutionState::Loaded);

        // An incomplete handle set is refused, and a complete one is still not
        // a dispatch.
        assert_eq!(
            session.attach_device(VulkanHandles::default()),
            Err("Vulkan instance/device/queue handles are incomplete")
        );
        let handles = VulkanHandles {
            instance: 1,
            physical_device: 2,
            device: 3,
            queue: 4,
            queue_family_index: 0,
        };
        session.attach_device(handles).unwrap();
        assert!(handles.is_complete());
        assert_eq!(session.state(), VulkanExecutionState::DeviceReady);
        assert_eq!(
            require_dispatch_evidence(&session, ExecutionMode::AutoFallback),
            Err("Vulkan dispatch is not verified; fall back to the CPU reference")
        );

        // A receipt with no device identity is rejected and counted.
        assert_eq!(
            session.record_dispatch(VulkanDispatchReceipt::default()),
            Err("Vulkan dispatch receipt has no device name")
        );
        assert_eq!(session.rejected_receipts(), 1);
        assert_eq!(session.state(), VulkanExecutionState::DeviceReady);

        session.record_dispatch(verified_receipt()).unwrap();
        assert_eq!(session.state(), VulkanExecutionState::DispatchVerified);
        assert!(session.dispatch_verified());
        assert_eq!(
            require_dispatch_evidence(&session, ExecutionMode::Strict),
            Ok(())
        );
        assert_eq!(
            require_vulkan_execution_evidence(session.receipt(), ExecutionMode::Strict),
            Ok(())
        );
    }

    #[test]
    fn dispatch_receipt_requires_a_complete_cycle() {
        assert_eq!(verified_receipt().verify(), Ok(()));

        let cases: [(fn(&mut VulkanDispatchReceipt), &'static str); 9] = [
            (
                |receipt: &mut VulkanDispatchReceipt| receipt.shader_module_created = false,
                "Vulkan shader module was never created",
            ),
            (
                |receipt: &mut VulkanDispatchReceipt| receipt.pipeline_created = false,
                "Vulkan compute pipeline was never created",
            ),
            (
                |receipt: &mut VulkanDispatchReceipt| receipt.dispatch_count = 0,
                "vkCmdDispatch was never recorded",
            ),
            (
                |receipt: &mut VulkanDispatchReceipt| receipt.queue_submit_ok = 0,
                "vkQueueSubmit never completed successfully",
            ),
            (
                |receipt: &mut VulkanDispatchReceipt| receipt.fence_signaled = 0,
                "dispatch fence was never signaled",
            ),
            (
                |receipt: &mut VulkanDispatchReceipt| receipt.hw_buffer_releases = 0,
                "AHardwareBuffer acquire/release counts differ",
            ),
            (
                |receipt: &mut VulkanDispatchReceipt| receipt.pipeline_layout_created = false,
                "Vulkan pipeline layout was never created",
            ),
            (
                |receipt: &mut VulkanDispatchReceipt| receipt.descriptor_set_created = false,
                "Vulkan descriptor set was never allocated",
            ),
            (
                |receipt: &mut VulkanDispatchReceipt| receipt.command_buffer_recorded = false,
                "Vulkan command buffer was never recorded",
            ),
        ];
        for (mutate, expected) in cases {
            let mut receipt = verified_receipt();
            mutate(&mut receipt);
            assert_eq!(receipt.verify(), Err(expected));
            assert_eq!(
                require_vulkan_execution_evidence(Some(&receipt), ExecutionMode::Strict),
                Err("strict mode rejects Vulkan dispatch: no real device execution evidence")
            );
        }
        assert_eq!(
            require_vulkan_execution_evidence(None, ExecutionMode::AutoFallback),
            Err("Vulkan dispatch is not verified; fall back to the CPU reference")
        );
        assert!(verified_receipt().is_buffer_lifetime_balanced());
    }

    #[test]
    fn launch_geometry_applies_candidate_and_tile_parameters() {
        let features = stronger_features(AndroidGpuArchitecture::Adreno);
        let candidate = select_vulkan_candidate(&features).unwrap();
        let program = select_vulkan_shader(&features, false).unwrap();
        assert_eq!(program.local_size_x, 64);

        let geometry =
            VulkanLaunchGeometry::new(1920, 1080, &candidate, &program, 16, 1).unwrap();
        assert_eq!(geometry.groups_x, 30); // ceil(1920 / 64)
        assert_eq!(geometry.groups_y, 68); // ceil(1080 / 16)
        assert_eq!(geometry.groups_z, 1);
        assert_eq!(geometry.total_groups(), 30 * 68);
        assert_eq!(geometry.tile_rows, 16);
        assert!(geometry.workgroup_matches_shader());

        // Four pixels per invocation halves the x grid.
        let vectorized =
            VulkanLaunchGeometry::new(1920, 1080, &candidate, &program, 16, 4).unwrap();
        assert_eq!(vectorized.groups_x, 8); // ceil(1920 / 256)
        assert_eq!(vectorized.pixels_per_invocation, 4);

        // A 32-wide shader on a candidate that says 64 is reported, not hidden.
        let mali = stronger_features(AndroidGpuArchitecture::Mali);
        let mali_candidate = select_vulkan_candidate(&mali).unwrap();
        let mali_program = select_vulkan_shader(&mali, false).unwrap();
        let mali_geometry =
            VulkanLaunchGeometry::new(1920, 1080, &mali_candidate, &mali_program, 32, 1).unwrap();
        assert_eq!(mali_geometry.groups_x, 60); // ceil(1920 / 32)
        assert!(mali_geometry.workgroup_matches_shader());

        // A Mali part reporting a 64-wide subgroup makes the static table pick
        // 64 while the compiled shader stays 32-wide: the geometry says so.
        let mut wide = VulkanDeviceFeatures::synthetic(AndroidGpuArchitecture::Mali);
        wide.subgroup_size = 64;
        wide.max_workgroup_invocations = 128;
        let wide_candidate = select_vulkan_candidate(&wide).unwrap();
        let wide_program = select_vulkan_shader(&wide, false).unwrap();
        assert_eq!(wide_candidate.workgroup_x, 64);
        assert_eq!(wide_program.local_size_x, 32);
        let mismatch =
            VulkanLaunchGeometry::new(1920, 1080, &wide_candidate, &wide_program, 16, 1).unwrap();
        assert_eq!(mismatch.groups_x, 60);
        assert!(!mismatch.workgroup_matches_shader());

        // Empty extents and zero tile rows never reach vkCmdDispatch.
        assert_eq!(
            VulkanLaunchGeometry::new(0, 1080, &candidate, &program, 16, 1),
            Err("Vulkan dispatch extent is empty")
        );
        let tiny = VulkanLaunchGeometry::new(1, 1, &candidate, &program, 0, 0).unwrap();
        assert_eq!(tiny.tile_rows, 1);
        assert_eq!(tiny.pixels_per_invocation, 1);
        assert_eq!(tiny.groups_x, 1);
        assert_eq!(tiny.total_groups(), 1);
    }

    #[test]
    fn soc_policies_only_shrink_the_feature_driven_candidate() {
        let families = [
            AndroidSocFamily::Snapdragon,
            AndroidSocFamily::MediaTek,
            AndroidSocFamily::Exynos,
            AndroidSocFamily::Tensor,
            AndroidSocFamily::Unknown,
        ];
        for family in families {
            for arch in [
                AndroidGpuArchitecture::Adreno,
                AndroidGpuArchitecture::Mali,
                AndroidGpuArchitecture::Immortalis,
                AndroidGpuArchitecture::Xclipse,
            ] {
                let features = stronger_features(arch);
                let base = select_vulkan_candidate(&features).unwrap();
                let refined = select_vulkan_candidate_for_soc(&features, family).unwrap();
                assert!(refined.workgroup_x <= base.workgroup_x);
                assert!(refined.tile_rows <= base.tile_rows);
                assert!(refined.tile_rows >= 4);
                assert!(refined.params_valid());
                assert_eq!(refined.spec.backend, Backend::Vulkan);
                assert_eq!(refined.spec.max_threads_per_group, refined.workgroup_x);
                assert_eq!(
                    refined.spec.max_shared_mem_bytes,
                    refined.tile_rows * 64 * 8
                );
                assert!(refined.reason.contains("soc:"));
                assert!(refined.reason.contains(family.as_str()));

                // The policy can never lift a weak report.
                let mut weak = features.clone();
                weak.max_workgroup_invocations = 32;
                weak.max_shared_mem_bytes = 4 * 1024;
                let weak_base = select_vulkan_candidate(&weak).unwrap();
                let weak_refined = select_vulkan_candidate_for_soc(&weak, family).unwrap();
                assert!(weak_refined.workgroup_x <= weak_base.workgroup_x);
                assert!(weak_refined.tile_rows <= weak_base.tile_rows);
                assert!(weak_refined.params_valid());
            }
        }

        // Family labels still cannot bypass a feature gate.
        let mut not_ready = stronger_features(AndroidGpuArchitecture::Mali);
        not_ready.driver_ready = false;
        assert_eq!(
            select_vulkan_candidate_for_soc(&not_ready, AndroidSocFamily::MediaTek),
            Err("vulkan driver not ready")
        );
    }

    #[test]
    fn hardware_buffer_lifetime_is_strictly_ordered() {
        let features = stronger_features(AndroidGpuArchitecture::Mali);
        let descriptor = buffer_descriptor();
        assert_eq!(descriptor.validate(&features), Ok(()));
        assert_eq!(descriptor.layer_bytes(), 1920 * 4 * 1080);
        assert_eq!(descriptor.total_bytes(), descriptor.layer_bytes());

        let mut sync = AndroidHardwareBufferSync::new(descriptor);
        assert_eq!(sync.phase(), HardwareBufferPhase::Idle);
        assert!(sync.acquire().is_err(), "acquire before attach");
        sync.attach(0x1000, &features).unwrap();
        assert_eq!(sync.generation(), 1);

        sync.acquire().unwrap();
        assert_eq!(sync.acquire(), Err("AHardwareBuffer is already acquired"));
        assert_eq!(
            sync.release(),
            Err("AHardwareBuffer release requires a completed GPU use")
        );
        assert_eq!(
            sync.begin_use(),
            Err("AHardwareBuffer is not ready for GPU use")
        );
        sync.wait_fence().unwrap();
        assert_eq!(sync.fence_waits(), 1);
        sync.bind_imported_image(0x2000).unwrap();
        assert_eq!(
            sync.bind_imported_image(0x3000),
            Err("AHardwareBuffer image is already imported for this generation")
        );
        sync.begin_use().unwrap();
        assert_eq!(sync.end_use(), Ok(()));
        assert_eq!(sync.end_use(), Err("AHardwareBuffer is not in use"));
        sync.release().unwrap();
        assert_eq!(sync.phase(), HardwareBufferPhase::Released);
        assert!(sync.is_balanced());
        assert!(sync.ready_for_next_frame());
        assert_eq!(sync.acquires(), 1);
        assert_eq!(sync.releases(), 1);
        assert_eq!(sync.frame_uses(), 1);

        // A descriptor the device cannot import is refused before attach.
        let mut bad = descriptor;
        bad.stride_bytes = 16;
        let mut rejected = AndroidHardwareBufferSync::new(bad);
        assert_eq!(
            rejected.attach(0x4000, &features),
            Err("AHardwareBuffer stride is smaller than the row extent")
        );
        let mut no_usage = descriptor;
        no_usage.sampled_image_usage = false;
        let mut rejected = AndroidHardwareBufferSync::new(no_usage);
        assert_eq!(
            rejected.attach(0x5000, &features),
            Err("AHardwareBuffer declares no GPU usage")
        );
        // Re-attach while the GPU still holds the image is refused too.
        let mut busy = AndroidHardwareBufferSync::new(descriptor);
        busy.attach(0x6000, &features).unwrap();
        busy.acquire().unwrap();
        busy.wait_fence().unwrap();
        busy.bind_imported_image(0x7000).unwrap();
        busy.begin_use().unwrap();
        assert_eq!(
            busy.attach(0x8000, &features),
            Err("AHardwareBuffer is still bound to an in-use frame")
        );
    }

    #[test]
    fn qnn_symbol_table_and_tensor_plan_are_validated_before_execute() {
        let empty = QnnSymbolTable::empty();
        assert_eq!(empty.missing().len(), QNN_EXECUTION_SYMBOLS.len());
        assert!(!empty.is_execution_ready());
        assert_eq!(empty.address("QnnGraph_execute"), None);

        let table = full_symbol_table();
        assert!(table.is_execution_ready());
        assert_eq!(table.resolved_count(), QNN_EXECUTION_SYMBOLS.len());
        assert_eq!(table.address("QnnBackend_create"), Some(1));
        assert!(table.contains("QnnContext_createFromBinary"));
        assert!(table.missing().is_empty());

        // Zero addresses are dropped instead of shadowing a real symbol.
        let partial = QnnSymbolTable::from_pairs([("QnnGraph_execute", 0usize)]);
        assert_eq!(partial.resolved_count(), 0);

        let input = QnnTensorSpec {
            name: "input_rgba8".to_string(),
            dimensions: vec![1, 1080, 1920, 4],
            data_type: QnnDataType::UInt8,
            is_output: false,
        };
        let output = QnnTensorSpec {
            name: "output_rgba8".to_string(),
            dimensions: vec![1, 1080, 1920, 4],
            data_type: QnnDataType::UInt8,
            is_output: true,
        };
        assert_eq!(input.validate(), Ok(()));
        assert_eq!(input.element_count(), 1080 * 1920 * 4);
        assert_eq!(input.byte_len(), 1080 * 1920 * 4);
        assert_eq!(QnnDataType::Fp16.element_bytes(), 2);
        assert_eq!(QnnDataType::Int8.as_str(), "int8");

        let mut nameless = input.clone();
        nameless.name.clear();
        assert_eq!(nameless.validate(), Err("QNN tensor name is empty"));
        let mut dimensionless = input.clone();
        dimensionless.dimensions.clear();
        assert_eq!(dimensionless.validate(), Err("QNN tensor has no dimensions"));
        let mut zero_dim = input.clone();
        zero_dim.dimensions = vec![1, 0, 4];
        assert_eq!(zero_dim.validate(), Err("QNN tensor dimension is zero"));
        let mut huge = input.clone();
        huge.dimensions = vec![1 << 20, 1 << 20];
        assert_eq!(
            huge.validate(),
            Err("QNN tensor is larger than the addressable HTP buffer")
        );

        let plan = QnnExecutePlan {
            graph_name: "pixel_stage_fusion".to_string(),
            native_context: 7,
            inputs: vec![input.clone()],
            outputs: vec![output.clone()],
        };
        assert_eq!(plan.validate(), Ok(()));
        assert_eq!(plan.total_input_bytes(), input.byte_len());
        assert_eq!(
            QnnExecutePlan {
                graph_name: String::new(),
                ..plan.clone()
            }
            .validate(),
            Err("QNN execute plan has no graph name")
        );
        assert_eq!(
            QnnExecutePlan {
                native_context: 0,
                ..plan.clone()
            }
            .validate(),
            Err("QNN execute plan has no native context")
        );
        assert_eq!(
            QnnExecutePlan {
                inputs: Vec::new(),
                ..plan.clone()
            }
            .validate(),
            Err("QNN execute plan has no input tensors")
        );
        assert_eq!(
            QnnExecutePlan {
                outputs: Vec::new(),
                ..plan.clone()
            }
            .validate(),
            Err("QNN execute plan has no output tensors")
        );
        let mut mislabelled = input.clone();
        mislabelled.is_output = true;
        assert_eq!(
            QnnExecutePlan {
                inputs: vec![mislabelled],
                ..plan.clone()
            }
            .validate(),
            Err("QNN execute plan marks an input tensor as output")
        );
        assert_eq!(
            QnnExecutePlan {
                outputs: vec![input.clone()],
                ..plan.clone()
            }
            .validate(),
            Err("QNN execute plan marks an output tensor as input")
        );
        assert_eq!(
            QnnExecutePlan {
                outputs: vec![QnnTensorSpec {
                    name: input.name.clone(),
                    ..output.clone()
                }],
                ..plan.clone()
            }
            .validate(),
            Err("QNN execute plan binds a duplicate tensor name")
        );

        // Loader integration: symbols + cached context + plan, still no claim.
        let key = QnnContextCacheKey::new([3u8; 32], 1024, Precision::Fp16, 1);
        let mut loader = QnnDynamicLoader::new();
        assert_eq!(
            loader.prepare_execute(&key, "pixel_stage_fusion", &[input.clone()], &[output.clone()]),
            Err("QAIRT HTP backend is not loaded")
        );
        loader.state.htp_loaded = true;
        loader.state.symbols = table.clone();
        assert!(loader.execution_ready());
        assert_eq!(
            loader.prepare_execute(&key, "pixel_stage_fusion", &[input.clone()], &[output.clone()]),
            Err("no verified HTP context for this cache key")
        );
        loader
            .insert_context(key.clone(), 55, strict_qnn_evidence(), ExecutionMode::Strict)
            .unwrap();
        let built = loader
            .prepare_execute(&key, "pixel_stage_fusion", &[input], &[output])
            .unwrap();
        assert_eq!(built.native_context, 55);
        assert!(loader.symbols().is_execution_ready());
        assert!(!loader.npu_ready(&key));
        assert_eq!(
            loader.require_npu_ready(&key, ExecutionMode::Strict),
            Err("strict mode rejects QNN HTP: no verified NPU inference receipt")
        );
        assert_eq!(
            loader.require_npu_ready(&key, ExecutionMode::AutoFallback),
            Err("QNN HTP context is not inference-verified; fall back to the CPU reference")
        );
        loader
            .record_inference(&key, qnn_receipt(), ExecutionMode::Strict)
            .unwrap();
        assert!(loader.npu_ready(&key));
        assert_eq!(loader.require_npu_ready(&key, ExecutionMode::Strict), Ok(()));

        // An incomplete symbol table refuses execution even with a context.
        loader.state.symbols = QnnSymbolTable::from_pairs([("QnnGraph_execute", 1usize)]);
        assert!(!loader.execution_ready());
        assert_eq!(
            loader.prepare_execute(&key, "pixel_stage_fusion", &[], &[]),
            Err("QAIRT HTP symbol table is incomplete")
        );
    }

    #[test]
    fn adpf_native_surface_reports_unavailable_off_device() {
        let availability = probe_adpf_native(34);
        assert!(!availability.thermal_available());
        assert!(!availability.hint_available());
        assert!(!availability.is_complete());
        assert!(availability.sdk_supports_hints());
        assert!(!probe_adpf_native(29).sdk_supports_hints());

        assert_eq!(thermal_status_from_native(), None);
        assert_eq!(thermal_headroom_from_native(0), None);

        let manager = PerformanceHintManager::new();
        assert_eq!(manager.preferred_update_rate_ns(), None);

        let mut budget = AdpfThermalBudget::new(ResourceBudget::conservative_mobile(), 16_000_000);
        let before = budget.budget().thermal_status;
        assert!(!budget.refresh_from_native());
        assert_eq!(budget.budget().thermal_status, before);

        assert_eq!(AdpfThermalStatus::from_i32(0), Some(AdpfThermalStatus::Green));
        assert_eq!(AdpfThermalStatus::Red.as_str(), "red");
        assert!(AdpfThermalStatus::Emergency.is_emergency());
        assert!(!AdpfThermalStatus::Yellow.is_emergency());
        assert!(AdpfThermalStatus::Red.at_least(AdpfThermalStatus::Yellow));
        assert!(!AdpfThermalStatus::Green.at_least(AdpfThermalStatus::Red));
    }

    #[test]
    fn candidate_registry_is_uniformly_enumerable() {
        let registry = candidates();
        assert!(!registry.is_empty());
        assert_eq!(enumerate_autotune_candidates().len(), registry.len());

        // IDs are unique across the registry.
        for (index, spec) in registry.iter().enumerate() {
            for other in registry.iter().skip(index + 1) {
                assert_ne!(spec.id, other.id);
            }
            assert!(matches!(spec.backend, Backend::Vulkan | Backend::Npu));
            assert!(spec.status <= VerificationStatus::Implemented);
            assert!(!spec.algorithm_id.is_empty());
            assert!(!spec.kernel_entry.is_empty());
            assert!(candidate_by_id(spec.id).is_some());
        }

        assert_eq!(
            candidates_for_backend(Backend::Vulkan).count(),
            5,
            "one Vulkan row per (Adreno, Mali, Immortalis, Xclipse, generic)"
        );
        assert_eq!(candidates_for_backend(Backend::Npu).count(), 1);
        assert!(candidate_by_id("android-vulkan-generic-fusion").is_some());
        assert!(candidate_by_id("does-not-exist").is_none());

        // Every Vulkan row exposes the two parameters the dispatch consumes,
        // and the bounds accept the values the selector emits.
        for spec in candidates_for_backend(Backend::Vulkan) {
            let workgroup = spec
                .params
                .iter()
                .find(|bound| bound.name() == "workgroup_x")
                .expect("workgroup_x must be declared");
            let tile = spec
                .params
                .iter()
                .find(|bound| bound.name() == "tile_rows")
                .expect("tile_rows must be declared");
            assert!(FUSION_WORKGROUPS.iter().any(|value| workgroup.accepts_u32(*value)));
            assert!(tile.accepts_u32(4) && tile.accepts_u32(64) && !tile.accepts_u32(6));
        }
        let qnn = candidate_by_id("android-qnn-htp-fused-pixel").unwrap();
        assert_eq!(qnn.backend, Backend::Npu);
        assert!(qnn
            .params
            .iter()
            .any(|bound| bound.name() == "num_hvx_threads"));
    }
}

// ---------------------------------------------------------------------------
// Phase 5-6 G02/G03 tests: Vulkan object flow and QNN HTP execution evidence
// ---------------------------------------------------------------------------

#[cfg(test)]
mod phase56_tests {
    use super::*;

    // -- Vulkan ------------------------------------------------------------

    fn adreno64() -> VulkanDeviceFeatures {
        let mut features = VulkanDeviceFeatures::synthetic(AndroidGpuArchitecture::Adreno);
        features.supports_subgroup = true;
        features.subgroup_size = 64;
        features.max_workgroup_invocations = 64;
        features
    }

    fn arch_features(arch: AndroidGpuArchitecture) -> VulkanDeviceFeatures {
        let mut features = VulkanDeviceFeatures::synthetic(arch);
        features.supports_subgroup = true;
        features.subgroup_size = arch.preferred_subgroup_hint();
        features.max_workgroup_invocations = 256;
        features
    }

    #[test]
    fn pipeline_plan_declares_exactly_the_shader_bindings() {
        let features = adreno64();
        let fp16 = select_vulkan_shader(&features, true).unwrap();
        let plan = VulkanPipelinePlan::for_program(&fp16, &features, 1920 * 1080).unwrap();
        assert_eq!(plan.variant, AndroidShaderVariant::AdrenoSubgroup64);
        assert_eq!(plan.entry_point, "main");
        assert_eq!(plan.local_size_x, 64);
        assert_eq!(plan.set_index, VULKAN_DESCRIPTOR_SET_INDEX);
        assert_eq!(plan.bindings.len(), 5);
        assert_eq!(plan.specialization, vec![(VULKAN_SPEC_CONST_SUBGROUP_SIZE, 64)]);
        assert_eq!(plan.push_constant_bytes, 0);
        assert!(plan.uses_fp16_lut_tables);
        assert_eq!(plan.validate(), Ok(()));

        let uniforms = plan.binding(VULKAN_BINDING_UNIFORMS).unwrap();
        assert_eq!(uniforms.min_bytes, PIXEL_FUSION_UNIFORMS_BYTES as u64);
        assert_eq!(
            uniforms.class,
            VulkanDescriptorClass::StorageBufferReadOnly
        );
        let dst = plan.binding(VULKAN_BINDING_DST).unwrap();
        assert_eq!(dst.class, VulkanDescriptorClass::StorageBufferWriteOnly);
        assert_eq!(dst.min_bytes, 1920 * 1080 * 4);
        assert_eq!(
            plan.binding(VULKAN_BINDING_LUT3D_F16).unwrap().class,
            VulkanDescriptorClass::StorageBufferReadOnly
        );

        // The wave32 source has no binding 4 and no specialisation constant.
        let mali = arch_features(AndroidGpuArchitecture::Mali);
        let wave32 = select_vulkan_shader(&mali, false).unwrap();
        let plan = VulkanPipelinePlan::for_program(&wave32, &mali, 64).unwrap();
        assert_eq!(plan.bindings.len(), 4);
        assert!(plan.specialization.is_empty());
        assert!(plan.binding(VULKAN_BINDING_LUT3D_F16).is_none());
        assert_eq!(plan.validate(), Ok(()));
    }

    #[test]
    fn pipeline_plan_refuses_what_the_device_cannot_run() {
        let features = adreno64();
        let program = select_vulkan_shader(&features, false).unwrap();
        assert_eq!(
            VulkanPipelinePlan::for_program(&program, &features, 0),
            Err("Vulkan dispatch extent is empty")
        );

        let mut tiny = features.clone();
        tiny.max_workgroup_invocations = 16;
        assert_eq!(
            VulkanPipelinePlan::for_program(&program, &tiny, 64),
            Err("Vulkan shader local_size_x exceeds the reported workgroup limit")
        );

        // The Adreno module cannot be built without a reported 64-wide
        // subgroup, even if someone hands the host that program.
        let mut half_wave = features.clone();
        half_wave.subgroup_size = 32;
        assert_eq!(
            VulkanPipelinePlan::for_program(&program, &half_wave, 64),
            Err("Adreno subgroup-64 pipeline needs a reported 64-wide subgroup")
        );

        // A descriptor layout that disagrees with the FP16 variant is refused.
        let plan = VulkanPipelinePlan::for_program(&program, &features, 64).unwrap();
        let mut inconsistent = plan.clone();
        inconsistent.uses_fp16_lut_tables = true;
        assert_eq!(
            inconsistent.validate(),
            Err("Vulkan descriptor layout disagrees with the FP16 LUT variant")
        );
        let mut duplicate = plan.clone();
        duplicate.bindings.push(VulkanDescriptorBinding {
            binding: VULKAN_BINDING_SRC,
            class: VulkanDescriptorClass::StorageBufferReadOnly,
            min_bytes: 4,
        });
        assert_eq!(
            duplicate.validate(),
            Err("Vulkan descriptor layout declares a duplicate binding")
        );
        let mut bad_push = plan.clone();
        bad_push.push_constant_bytes = 130;
        assert_eq!(
            bad_push.validate(),
            Err("Vulkan push-constant range is invalid")
        );
    }

    #[test]
    fn command_recording_refuses_every_out_of_order_call() {
        let features = adreno64();
        let program = select_vulkan_shader(&features, false).unwrap();
        let candidate = select_vulkan_candidate(&features).unwrap();
        let geometry = VulkanLaunchGeometry::new(1920, 1080, &candidate, &program, 16, 1).unwrap();

        let mut recorder = VulkanCommandRecorder::new();
        assert_eq!(
            recorder.dispatch(&geometry),
            Err("Vulkan command buffer is not recording")
        );
        recorder.begin().unwrap();
        assert!(recorder.is_recording());
        assert_eq!(
            recorder.bind_descriptor_set(0),
            Err("Vulkan pipeline must be bound before its descriptor set")
        );
        assert_eq!(
            recorder.dispatch(&geometry),
            Err("Vulkan pipeline must be bound before vkCmdDispatch")
        );
        recorder.bind_pipeline().unwrap();
        assert_eq!(
            recorder.bind_pipeline(),
            Err("Vulkan compute pipeline is already bound")
        );
        assert_eq!(
            recorder.dispatch(&geometry),
            Err("Vulkan descriptor set must be bound before vkCmdDispatch")
        );
        recorder.bind_descriptor_set(0).unwrap();
        recorder.push_constants(4).unwrap();
        assert_eq!(
            recorder.push_constants(0),
            Err("Vulkan push-constant range is invalid")
        );
        recorder.dispatch(&geometry).unwrap();
        assert_eq!(recorder.dispatch_count(), 1);
        // bind pipeline, bind descriptor set, push constants, dispatch.
        assert_eq!(recorder.commands().len(), 4);
        recorder.end().unwrap();
        assert!(recorder.is_recorded());
        assert!(!recorder.is_recording());
        assert_eq!(
            recorder.end(),
            Err("Vulkan command buffer is not recording")
        );

        // A recording without a dispatch cannot be ended.
        let mut empty = VulkanCommandRecorder::new();
        empty.begin().unwrap();
        empty.bind_pipeline().unwrap();
        empty.bind_descriptor_set(0).unwrap();
        assert_eq!(
            empty.end(),
            Err("Vulkan command buffer recorded no dispatch")
        );

        // An empty grid never reaches vkCmdDispatch.
        let mut zero = VulkanCommandRecorder::new();
        zero.begin().unwrap();
        zero.bind_pipeline().unwrap();
        zero.bind_descriptor_set(0).unwrap();
        let mut degenerate = geometry;
        degenerate.groups_x = 0;
        assert_eq!(
            zero.dispatch(&degenerate),
            Err("Vulkan dispatch grid is empty")
        );
    }

    #[test]
    fn fence_cycle_counts_only_real_signals() {
        let mut cycle = VulkanFenceCycle::new();
        assert!(!cycle.is_balanced());
        assert_eq!(
            cycle.on_submit(false),
            Err("vkQueueSubmit returned a failure")
        );
        assert_eq!(cycle.submit_failures(), 1);
        assert_eq!(cycle.submitted(), 0);
        cycle.on_submit(true).unwrap();
        assert_eq!(cycle.submitted(), 1);
        assert_eq!(
            cycle.on_wait(VulkanFenceWait::TimedOut),
            Err("vkWaitForFences timed out")
        );
        assert_eq!(cycle.timeouts(), 1);
        assert!(!cycle.is_balanced());
        cycle.on_wait(VulkanFenceWait::Signaled).unwrap();
        assert_eq!(cycle.signals(), 1);
        // A timeout anywhere keeps the cycle unbalanced.
        assert!(!cycle.is_balanced());

        let mut clean = VulkanFenceCycle::new();
        clean.on_submit(true).unwrap();
        clean.on_wait(VulkanFenceWait::Signaled).unwrap();
        assert!(clean.is_balanced());

        let mut lost = VulkanFenceCycle::new();
        lost.on_submit(true).unwrap();
        assert_eq!(
            lost.on_wait(VulkanFenceWait::DeviceLost),
            Err("vkWaitForFences reported device loss")
        );
        assert!(!lost.is_balanced());
    }

    #[test]
    fn architecture_profile_refuses_illegal_dispatch_shapes() {
        for arch in [
            AndroidGpuArchitecture::Adreno,
            AndroidGpuArchitecture::Mali,
            AndroidGpuArchitecture::Immortalis,
        ] {
            let features = arch_features(arch);
            let profile = vulkan_architecture_profile(arch);
            assert_eq!(profile.architecture, arch);
            assert!(!FUSION_WORKGROUPS.is_empty());
            assert_eq!(
                reported_wave_width(&features),
                arch.preferred_subgroup_hint()
            );

            // `preferred_subgroup_hint` is the family default, not what the
            // device reported: without a report the hint is used.
            let mut no_report = features.clone();
            no_report.supports_subgroup = false;
            no_report.subgroup_size = 0;
            assert_eq!(
                reported_wave_width(&no_report),
                arch.preferred_subgroup_hint()
            );

            let candidate = select_vulkan_candidate(&features).unwrap();
            assert_eq!(validate_vulkan_candidate(&candidate, &features), Ok(()));

            // A width that is not a declared fusion width is refused before
            // anything else.
            let mut undeclared = candidate.clone();
            undeclared.workgroup_x = 48;
            assert_eq!(
                validate_vulkan_candidate(&undeclared, &features),
                Err("workgroup_x is not a declared fusion width")
            );

            // Tile rows must respect the family quantum and range.
            let mut odd_tile = candidate.clone();
            odd_tile.tile_rows = 6;
            assert_eq!(
                validate_vulkan_candidate(&odd_tile, &features),
                Err("tile_rows is not a multiple of the architecture quantum")
            );

            // FP16 is a reported-feature claim, not a family default.
            let mut no_fp16 = features.clone();
            no_fp16.supports_fp16_storage = false;
            let fp16_candidate = select_vulkan_candidate(&features).unwrap();
            assert_eq!(fp16_candidate.precision, Precision::Fp16);
            assert_eq!(
                validate_vulkan_candidate(&fp16_candidate, &no_fp16),
                Err("FP16 candidate without reported FP16 storage and arithmetic")
            );

            // A width above the reported limit is refused. (The selector may
            // itself pick 256 on a strong device, so shrink the limit below the
            // chosen width rather than assuming a fixed value.)
            let mut small = features.clone();
            small.max_workgroup_invocations = candidate.workgroup_x / 2;
            assert_eq!(
                validate_vulkan_candidate(&candidate, &small),
                Err("workgroup_x exceeds the reported workgroup limit")
            );
        }

        // On a 64-wide Adreno wave, a declared 32-wide workgroup is not
        // dispatchable: the wavefront check is what catches it.
        let adreno = arch_features(AndroidGpuArchitecture::Adreno);
        let mut half = select_vulkan_candidate(&adreno).unwrap();
        half.workgroup_x = 32;
        assert_eq!(
            validate_vulkan_candidate(&half, &adreno),
            Err("workgroup_x is not a multiple of the reported wavefront")
        );

        // Mali and Immortalis never advertise a 64-wide subgroup pipeline.
        assert!(!vulkan_architecture_profile(AndroidGpuArchitecture::Mali).supports_wave64);
        assert!(
            !vulkan_architecture_profile(AndroidGpuArchitecture::Immortalis).supports_wave64
        );
        assert!(vulkan_architecture_profile(AndroidGpuArchitecture::Adreno).supports_wave64);
        assert!(vulkan_architecture_profile(AndroidGpuArchitecture::Immortalis).fp16_by_default);
        assert!(!vulkan_architecture_profile(AndroidGpuArchitecture::Mali).fp16_by_default);
    }

    #[test]
    fn pipeline_cache_key_tracks_module_and_specialisation() {
        let features = adreno64();
        let plain = select_vulkan_shader(&features, false).unwrap();
        let fp16 = select_vulkan_shader(&features, true).unwrap();
        let plain_key = VulkanPipelineCacheKey::new(&plain, &features);
        let fp16_key = VulkanPipelineCacheKey::new(&fp16, &features);
        assert_ne!(plain_key.shader_digest, fp16_key.shader_digest);
        assert_ne!(plain_key, fp16_key);
        assert_eq!(plain_key.local_size_x, 64);
        assert_eq!(plain_key.subgroup_size, 64);
        assert!(!plain_key.fp16_lut_tables);
        assert!(fp16_key.fp16_lut_tables);

        // Same module on a newer driver is a different pipeline cache entry.
        let mut newer = features.clone();
        newer.driver_version = newer.driver_version.wrapping_add(1);
        assert_ne!(plain_key, VulkanPipelineCacheKey::new(&plain, &newer));

        // The wave32 module has a distinct digest and no subgroup constant.
        let mali = arch_features(AndroidGpuArchitecture::Mali);
        let wave32 = select_vulkan_shader(&mali, false).unwrap();
        let wave32_key = VulkanPipelineCacheKey::new(&wave32, &mali);
        assert_ne!(wave32_key.shader_digest, plain_key.shader_digest);
        assert_eq!(wave32_key.local_size_x, 32);
        assert!(!wave32_key.fp16_lut_tables);
    }

    fn native_slots() -> [i64; VULKAN_NATIVE_RECEIPT_SLOTS] {
        let mut slots = [0i64; VULKAN_NATIVE_RECEIPT_SLOTS];
        slots[VULKAN_SLOT_ABI] = VULKAN_NATIVE_RECEIPT_ABI;
        slots[VULKAN_SLOT_STATUS] = 0;
        slots[VULKAN_SLOT_ARCHITECTURE] = VULKAN_ARCH_ADRENO;
        slots[VULKAN_SLOT_SUBGROUP_SIZE] = 64;
        slots[VULKAN_SLOT_MAX_WORKGROUP] = 64;
        slots[VULKAN_SLOT_MAX_SHARED_MEM] = 32 * 1024;
        slots[VULKAN_SLOT_DISPATCH_COUNT] = 1;
        slots[VULKAN_SLOT_SUBMIT_OK] = 1;
        slots[VULKAN_SLOT_FENCE_SIGNALED] = 1;
        slots[VULKAN_SLOT_HW_ACQUIRES] = 1;
        slots[VULKAN_SLOT_HW_RELEASES] = 1;
        slots[VULKAN_SLOT_FLAGS] = VULKAN_FLAG_SHADER_MODULE
            | VULKAN_FLAG_PIPELINE_LAYOUT
            | VULKAN_FLAG_PIPELINE
            | VULKAN_FLAG_DESCRIPTOR_POOL
            | VULKAN_FLAG_DESCRIPTOR_SET
            | VULKAN_FLAG_COMMAND_RECORDED
            | VULKAN_FLAG_SUBMITTED
            | VULKAN_FLAG_FENCE_WAITED;
        slots
    }

    #[test]
    fn native_vulkan_receipt_only_converts_a_complete_dispatch() {
        let slots = native_slots();
        assert!(vulkan_receipt_abi_supported(&slots));
        let report = VulkanNativeDispatchReport::from_slots(&slots).unwrap();
        assert_eq!(report.architecture(), Some(AndroidGpuArchitecture::Adreno));
        assert_eq!(report.subgroup_size, 64);
        assert_eq!(report.max_workgroup_invocations, 64);
        assert!(report.has_flag(VULKAN_FLAG_DESCRIPTOR_SET));

        let receipt = report.to_receipt("Adreno (TM) 740").unwrap();
        assert_eq!(receipt.verify(), Ok(()));
        assert!(receipt.descriptor_set_created);
        assert!(receipt.command_buffer_recorded);

        // A shortened array or a future ABI is refused, not guessed.
        assert_eq!(
            VulkanNativeDispatchReport::from_slots(&slots[..4]),
            Err("Vulkan native receipt is shorter than the ABI")
        );
        let mut future = slots;
        future[VULKAN_SLOT_ABI] = VULKAN_NATIVE_RECEIPT_ABI + 1;
        assert_eq!(
            VulkanNativeDispatchReport::from_slots(&future),
            Err("Vulkan native receipt ABI version is unsupported")
        );

        // Any missing object flag keeps the receipt at "not a dispatch".
        for (flag, message) in [
            (
                VULKAN_FLAG_SHADER_MODULE,
                "Vulkan shader module was never created",
            ),
            (
                VULKAN_FLAG_PIPELINE_LAYOUT,
                "Vulkan pipeline layout was never created",
            ),
            (
                VULKAN_FLAG_PIPELINE,
                "Vulkan compute pipeline was never created",
            ),
            (
                VULKAN_FLAG_DESCRIPTOR_SET,
                "Vulkan descriptor set was never allocated",
            ),
            (
                VULKAN_FLAG_COMMAND_RECORDED,
                "Vulkan command buffer was never recorded",
            ),
        ] {
            let mut slots = native_slots();
            slots[VULKAN_SLOT_FLAGS] &= !flag;
            let report = VulkanNativeDispatchReport::from_slots(&slots).unwrap();
            assert_eq!(report.to_receipt("Adreno (TM) 740"), Err(message));
        }

        let mut failed = native_slots();
        failed[VULKAN_SLOT_VK_RESULT] = -3;
        let report = VulkanNativeDispatchReport::from_slots(&failed).unwrap();
        assert_eq!(
            report.to_receipt("Adreno (TM) 740"),
            Err("Vulkan native executor reported a failed VkResult")
        );
        let mut unbalanced = native_slots();
        unbalanced[VULKAN_SLOT_HW_RELEASES] = 0;
        let report = VulkanNativeDispatchReport::from_slots(&unbalanced).unwrap();
        assert_eq!(
            report.to_receipt("Adreno (TM) 740"),
            Err("AHardwareBuffer acquire/release counts differ")
        );
    }

    // -- QNN ---------------------------------------------------------------

    fn uint8_tensor(name: &str, output: bool) -> QnnTensorSpec {
        QnnTensorSpec {
            name: name.to_string(),
            dimensions: vec![1, 2, 2, 4],
            data_type: QnnDataType::UInt8,
            is_output: output,
        }
    }

    fn int8_model() -> QnnModelGraph {
        // RGBA8 payloads are unsigned, so the zero point is 0, not -128.
        let quant = QnnQuantParams::per_tensor(1.0 / 255.0, 0, 8);
        QnnModelGraph {
            name: "pixel_stage_fusion".to_string(),
            inputs: vec![QnnQuantizedTensor::integer(
                uint8_tensor("input_rgba8", false),
                quant,
            )],
            outputs: vec![QnnQuantizedTensor::integer(
                uint8_tensor("output_rgba8", true),
                quant,
            )],
            calibration: QnnCalibration::Int8Ready,
        }
    }

    fn htp_plan() -> QnnHtpContextPlan {
        QnnHtpContextPlan {
            graph: QnnGraphConfig {
                graph_name: "pixel_stage_fusion".to_string(),
                precision: Precision::Fp16,
                soc_model: 0x213,
                dsp_arch: 75,
                vtcm_mb: 8,
                num_hvx_threads: 4,
                graph_sha256: [9u8; 32],
            },
            device_id: 0,
            perf_mode: QnnHtpPerfMode::Balanced,
            weight_sharing: true,
            relaxed_precision: false,
        }
    }

    fn htp_evidence() -> QnnPartitionEvidence {
        QnnPartitionEvidence {
            backend_name: "HTP".to_string(),
            device_id: 1,
            is_dsp_device: true,
            ops_on_htp: 24,
            ops_on_fallback: 0,
            calibration: QnnCalibration::Int8Ready,
        }
    }

    fn primed_loader() -> QnnDynamicLoader {
        let mut loader = QnnDynamicLoader::new();
        loader.state.htp_loaded = true;
        loader.state.system_loaded = true;
        loader.state.symbols = QnnSymbolTable::from_pairs(
            QNN_EXECUTION_SYMBOLS
                .iter()
                .enumerate()
                .map(|(index, name)| (*name, index + 1)),
        );
        loader
    }

    #[test]
    fn quantisation_is_validated_per_tensor_and_per_graph() {
        let good = QnnQuantParams::per_tensor(1.0 / 255.0, 0, 8);
        assert_eq!(good.validate(), Ok(()));
        assert_eq!(good.quantize_for(0.0, QnnDataType::UInt8), 0);
        assert_eq!(good.quantize_for(1.0, QnnDataType::UInt8), 255);
        let signed = QnnQuantParams::per_tensor(1.0 / 255.0, -128, 8);
        assert_eq!(signed.validate(), Ok(()));
        assert_eq!(signed.quantize(0.0), -128);
        assert_eq!(signed.quantize(1.0), 127);

        assert_eq!(
            QnnQuantParams::per_tensor(0.0, 0, 8).validate(),
            Err("QNN quantisation scale must be finite and positive")
        );
        assert_eq!(
            QnnQuantParams::per_tensor(f32::NAN, 0, 8).validate(),
            Err("QNN quantisation scale must be finite and positive")
        );
        assert_eq!(
            QnnQuantParams::per_tensor(1.0, 0, 12).validate(),
            Err("QNN quantisation bit width is not 4, 8 or 16")
        );
        assert_eq!(
            QnnQuantParams::per_tensor(1.0, 128, 8).validate(),
            Err("QNN quantisation offset is outside the tensor range")
        );
        assert_eq!(
            QnnQuantParams::per_tensor(1.0, 255, 8).validate_for(QnnDataType::UInt8),
            Ok(())
        );
        assert_eq!(
            QnnQuantParams::per_tensor(1.0, -1, 8).validate_for(QnnDataType::UInt8),
            Err("QNN quantisation offset is outside the tensor range")
        );
        assert_eq!(
            QnnQuantParams::per_channel(1.0, 0, 8, 9).validate(),
            Err("QNN per-channel axis is out of range")
        );
        assert_eq!(
            QnnQuantParams::per_channel(1.0, 0, 8, 3).validate(),
            Ok(())
        );

        // An integer tensor without parameters, and a float tensor with them,
        // are both refused.
        let bare = QnnQuantizedTensor::float(uint8_tensor("input_rgba8", false));
        assert_eq!(
            bare.validate(),
            Err("QNN integer tensor has no quantisation parameters")
        );
        let mut fp16 = uint8_tensor("input_fp16", false);
        fp16.data_type = QnnDataType::Fp16;
        let dressed = QnnQuantizedTensor::integer(fp16, good);
        assert_eq!(
            dressed.validate(),
            Err("QNN float tensor carries integer quantisation parameters")
        );        // The quantisation width must match the element width.
        let mut narrow = QnnQuantizedTensor::integer(
            uint8_tensor("input_rgba8", false),
            QnnQuantParams::per_tensor(1.0, 0, 16),
        );
        assert_eq!(
            narrow.validate(),
            Err("QNN quantisation width disagrees with the tensor data type")
        );
        narrow.quant = Some(QnnQuantParams::per_tensor(1.0, 0, 8));
        assert_eq!(narrow.validate(), Ok(()));
        // An unsigned tensor rejects a signed zero point.
        let mut unsigned = QnnQuantizedTensor::integer(
            uint8_tensor("input_rgba8", false),
            QnnQuantParams::per_tensor(1.0 / 255.0, -128, 8),
        );
        assert_eq!(
            unsigned.validate(),
            Err("QNN quantisation offset is outside the tensor range")
        );
        unsigned.quant = Some(QnnQuantParams::per_tensor(1.0 / 255.0, 0, 8));
        assert_eq!(unsigned.validate(), Ok(()));

        let model = int8_model();
        assert_eq!(model.validate(), Ok(()));
        assert_eq!(model.total_input_bytes(), 16);
        assert_eq!(model.total_output_bytes(), 16);

        let mut uncalibrated = int8_model();
        uncalibrated.calibration = QnnCalibration::Pending;
        assert_eq!(
            uncalibrated.validate(),
            Err("QNN int8 graph is not calibrated")
        );

        let mut duplicate = int8_model();
        duplicate.outputs[0].spec.name = "input_rgba8".to_string();
        assert_eq!(
            duplicate.validate(),
            Err("QNN model graph binds a duplicate tensor name")
        );
    }

    #[test]
    fn htp_context_build_must_follow_the_real_call_order() {
        let mut log = QnnContextBuildLog::new();
        assert_eq!(
            log.record(QnnContextStep::DeviceCreated),
            Err("QNN context step was recorded out of order")
        );
        assert_eq!(
            log.finish(htp_evidence(), QnnCalibration::Int8Ready),
            Err("QNN context build did not reach graph finalize")
        );
        for step in [
            QnnContextStep::BackendCreated,
            QnnContextStep::BackendInitialized,
            QnnContextStep::DeviceCreated,
            QnnContextStep::ContextCreated,
            QnnContextStep::GraphRetrieved,
            QnnContextStep::TensorsDeclared,
            QnnContextStep::GraphFinalized,
        ] {
            log.record(step).unwrap();
        }
        assert!(log.is_finalized());
        assert_eq!(log.steps().len(), 7);
        assert_eq!(
            log.record(QnnContextStep::GraphFinalized),
            Err("QNN context is already finalized")
        );
        let evidence = log
            .finish(htp_evidence(), QnnCalibration::Int8Ready)
            .unwrap();
        assert_eq!(evidence.calibration, QnnCalibration::Int8Ready);
        assert_eq!(evidence.verify_strict(), Ok(()));

        // A pending calibration still fails strict verification downstream.
        let pending = log
            .finish(htp_evidence(), QnnCalibration::Pending)
            .unwrap();
        assert_eq!(
            pending.verify_strict(),
            Err("QNN graph calibration is still pending")
        );

        assert_eq!(QnnContextStep::GraphFinalized.as_str(), "graph_finalized");
        assert!(QnnContextStep::BackendCreated < QnnContextStep::GraphFinalized);
    }

    #[test]
    fn execution_log_never_turns_a_failure_into_a_receipt() {
        let mut log = QnnExecutionLog::new();
        assert_eq!(
            log.record(QnnExecuteOutcome::Failed, QnnExecuteBytes::new(0, 0), 16),
            Err("QnnGraph_execute returned a failure status")
        );
        assert_eq!(
            log.record(
                QnnExecuteOutcome::ShapeMismatch,
                QnnExecuteBytes::new(8, 8),
                16
            ),
            Err("QnnGraph_execute output shape does not match the graph")
        );
        assert_eq!(
            log.record(QnnExecuteOutcome::Success, QnnExecuteBytes::new(8, 8), 16),
            Err("QNN execute output byte count does not match the plan")
        );
        // A success with no native measurement, or with a declared count that
        // disagrees with the native tensor, is never byte-verified.
        assert_eq!(
            log.record(QnnExecuteOutcome::Success, QnnExecuteBytes::new(16, 0), 16),
            Err("QNN execute output byte count was not measured on the native tensor")
        );
        assert_eq!(
            log.record(QnnExecuteOutcome::Success, QnnExecuteBytes::new(8, 16), 16),
            Err("QNN execute reported bytes disagree with the native tensor")
        );
        assert_eq!(log.successes(), 0);
        assert_eq!(
            log.record_parity(),
            Err("QNN byte parity needs a successful execute first")
        );
        assert_eq!(log.attempts(), 5);

        log.record(QnnExecuteOutcome::Success, QnnExecuteBytes::new(16, 16), 16)
            .unwrap();
        log.record_parity().unwrap();
        assert_eq!(log.successes(), 1);
        assert_eq!(log.to_receipt("HTP", true, true).output_bytes_verified, 16);
        assert_eq!(log.to_receipt("HTP", true, true).parity_verified_executes, 1);

        // A receipt built without the build log's finalize verdict fails.
        let unfinalised = log.to_receipt("HTP", true, false);
        assert_eq!(
            unfinalised.verify_npu_inference(),
            Err("QNN graph was never finalized")
        );
        // A CPU backend can never produce a passing receipt either.
        let cpu = log.to_receipt("CPU", false, true);
        assert_eq!(
            cpu.verify_npu_inference(),
            Err("QNN inference did not run on a DSP device")
        );
        assert_eq!(log.to_receipt("HTP", true, true).verify_npu_inference(), Ok(()));
    }

    #[test]
    fn htp_session_requires_a_finalized_build_and_a_real_execute() {
        let plan = htp_plan();
        assert_eq!(plan.validate(), Ok(()));
        let key = plan.cache_key([5u8; 32], 4096, 7);
        assert!(key.is_npu_key());
        let graph = int8_model();

        // Off-device, `open` cannot own a session.
        assert!(QnnHtpSession::open(plan.clone(), key.clone(), graph.clone()).is_err());

        let mut session =
            QnnHtpSession::with_loader(primed_loader(), plan, key.clone(), graph).unwrap();
        assert_eq!(session.state(), QnnLoadState::Loaded);
        assert!(!session.npu_ready());
        assert_eq!(
            session.execute_plan(),
            Err("QNN HTP context build is not finalized")
        );
        assert_eq!(
            session.create_context_from_binary("ctx.bin", [6u8; 32], 4096, 0x9000, htp_evidence(), ExecutionMode::Strict),
            Err("QNN HTP context build is not finalized")
        );

        for step in [
            QnnContextStep::BackendCreated,
            QnnContextStep::BackendInitialized,
            QnnContextStep::DeviceCreated,
            QnnContextStep::ContextCreated,
            QnnContextStep::GraphRetrieved,
            QnnContextStep::TensorsDeclared,
            QnnContextStep::GraphFinalized,
        ] {
            session.record_step(step).unwrap();
        }
        // The graph is not bound to a context yet.
        assert_eq!(
            session.execute_plan(),
            Err("no verified HTP context for this cache key")
        );
        session
            .create_context_from_binary(
                "ctx.bin",
                [6u8; 32],
                4096,
                0x9000,
                htp_evidence(),
                ExecutionMode::Strict,
            )
            .unwrap();
        assert_eq!(session.state(), QnnLoadState::ContextCached);
        let built = session.execute_plan().unwrap();
        assert_eq!(built.native_context, 0x9000);
        assert_eq!(built.total_output_bytes(), 16);

        // A created context is still not an inference.
        assert!(!session.npu_ready());
        assert_eq!(
            session.record_inference(ExecutionMode::Strict),
            Err("QNN graph never executed successfully")
        );
        assert_eq!(
            session.record_execute(QnnExecuteOutcome::Failed, QnnExecuteBytes::new(0, 0)),
            Err("QnnGraph_execute returned a failure status")
        );
        // A success with the wrong byte count is refused, and the receipt keeps
        // the previous (still zero) success count.
        assert_eq!(
            session.record_execute(QnnExecuteOutcome::Success, QnnExecuteBytes::new(8, 8)),
            Err("QNN execute output byte count does not match the plan")
        );
        // No native measurement is not a verified execute either.
        assert_eq!(
            session.record_execute(QnnExecuteOutcome::Success, QnnExecuteBytes::new(16, 0)),
            Err("QNN execute output byte count was not measured on the native tensor")
        );
        assert_eq!(
            session.record_inference(ExecutionMode::Strict),
            Err("QNN graph never executed successfully")
        );
        session
            .record_execute(QnnExecuteOutcome::Success, QnnExecuteBytes::new(16, 16))
            .unwrap();
        session.record_parity().unwrap();
        session.record_inference(ExecutionMode::Strict).unwrap();
        assert!(session.npu_ready());
        assert_eq!(session.state(), QnnLoadState::InferenceVerified);
        assert_eq!(session.execution_log().successes(), 1);
        assert_eq!(session.execution_log().attempts(), 4);
    }

    #[test]
    fn htp_plan_refuses_unpinned_configurations() {
        let mut plan = htp_plan();
        plan.graph.dsp_arch = 0;
        assert_eq!(
            plan.validate(),
            Err("QNN HTP DSP architecture version is unknown")
        );
        let mut plan = htp_plan();
        plan.graph.soc_model = 0;
        assert_eq!(plan.validate(), Err("QNN HTP SoC model is unknown"));
        let mut plan = htp_plan();
        plan.graph.vtcm_mb = 12;
        assert_eq!(
            plan.validate(),
            Err("QNN VTCM reservation is not a supported size")
        );
        let mut plan = htp_plan();
        plan.graph.num_hvx_threads = 3;
        assert_eq!(
            plan.validate(),
            Err("QNN HVX thread count is not 0, 1, 2, 4 or 8")
        );
        assert_eq!(
            QnnHtpPerfMode::Burst.as_str(),
            "burst"
        );
        assert!(QnnHtpPerfMode::SustainedHighPerformance.is_aggressive());
        assert!(!QnnHtpPerfMode::PowerSaver.is_aggressive());
    }

    #[test]
    fn cached_context_binary_digest_is_rechecked_on_load() {
        let mut cache = QnnContextCache::new(2, 1 << 20);
        let key = QnnContextCacheKey::with_graph_config([1u8; 32], 1024, 3, &htp_plan().graph);
        assert_eq!(
            cache.verify_binary_digest(&key, [7u8; 32]),
            Err("QNN context cache has no entry for this key")
        );
        cache
            .insert_prepared(key.clone(), "ctx.bin", [7u8; 32], 1024)
            .unwrap();
        assert_eq!(cache.verify_binary_digest(&key, [7u8; 32]), Ok(()));
        assert_eq!(
            cache.verify_binary_digest(&key, [0u8; 32]),
            Err("observed QNN context binary digest is unknown")
        );
        assert_eq!(
            cache.verify_binary_digest(&key, [8u8; 32]),
            Err("QNN context binary digest does not match the cache entry")
        );
    }
}
