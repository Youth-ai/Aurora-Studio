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
        {
            Self::Snapdragon
        } else if lower.contains("mediatek")
            || lower.contains("dimensity")
            || lower.starts_with("mt6")
            || lower.starts_with("mt8")
        {
            Self::MediaTek
        } else if lower.contains("samsung") || lower.contains("exynos") || lower.starts_with("s5e")
        {
            Self::Exynos
        } else if lower.contains("google")
            || lower.contains("tensor")
            || lower.starts_with("gs1")
            || lower.starts_with("gs2")
            || lower.starts_with("zuma")
            || lower.starts_with("ripcurrent")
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

static FUSION_PARAMS: &[ParamBound] = &[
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
}

impl QnnInferenceReceipt {
    /// The minimum for "this ran on the NPU". Deliberately stricter than
    /// [`QnnPartitionEvidence::verify_strict`] in two ways: an execute must have
    /// succeeded at least once, and its output shape must have been checked.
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
        }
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
        self.entries.clear();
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
                if let Some(entry) = self.entries.remove(&key) {
                    self.total_bytes = self.total_bytes.saturating_sub(entry.binary_bytes);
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
        if let Some(existing) = self.entries.remove(key) {
            self.total_bytes = self.total_bytes.saturating_sub(existing.binary_bytes);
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
        // Creating the context must not erase where its binary lives.
        let (binary_path, binary_sha256, binary_bytes, inserted_seq) = match self.entries.get(&key)
        {
            Some(existing) => (
                existing.binary_path.clone(),
                existing.binary_sha256,
                existing.binary_bytes,
                existing.inserted_seq,
            ),
            None => (PathBuf::new(), [0u8; 32], 0, 0),
        };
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
        if let Some(entry) = self.entries.get_mut(key) {
            entry.native_context = native_context;
            entry.evidence = evidence;
            entry.inference = None;
            entry.state = QnnContextLoadState::ContextCreated;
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
        match self.entries.get_mut(key) {
            Some(entry) => {
                entry.state = QnnContextLoadState::Failed;
                entry.native_context = 0;
                entry.inference = None;
                true
            }
            None => false,
        }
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
            let htp = crate::android_qnn_vulkan::sys::load_library(QnnLibraryId::Htp.filename());
            let system =
                crate::android_qnn_vulkan::sys::load_library(QnnLibraryId::System.filename());
            self.state.htp_loaded = htp.is_some();
            self.state.system_loaded = system.is_some();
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
    /// never copied into this Rust-side abstract cache; the native loader owns
    /// the actual context. A returned handle proves a context exists, not that
    /// any graph ran.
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
}

/// Android-only `dlopen`/`dlsym` shim. Symbols are resolved lazily and kept
/// opaque: the Rust side never calls a QNN function with an unverified handle.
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
    /// still expose (the same spelling `native/android/aurora_jni.c` loads).
    /// Tried only after the public NDK surface.
    pub const LEGACY_PERFORMANCE_HINT_LIBRARY: &str = "libadaptiveloadhint.so";
    pub const LEGACY_PERFORMANCE_HINT_SYMBOLS: &[&str] = &[
        "APerformanceHintManager_get",
        "APerformanceHintManager_createSession",
        "APerformanceHintSession_updateTarget",
        "APerformanceHintSession_reportActualWorkDuration",
        "APerformanceHintSession_close",
    ];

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
    fn dlopen_success_is_never_inference_success() {
        let mut loader = QnnDynamicLoader::new();
        assert!(!loader.load());
        assert_eq!(loader.state(), QnnLoadState::Unavailable);

        // Simulate the case a device-side run would produce: both QNN libraries
        // opened, nothing created yet.
        loader.state.htp_loaded = true;
        loader.state.system_loaded = true;
        assert_eq!(loader.state(), QnnLoadState::Loaded);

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
        assert_eq!(loader.context_cache().len(), 1);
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
