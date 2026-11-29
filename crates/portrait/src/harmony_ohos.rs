//! HarmonyOS NEXT compute/AI tier planning. Strictly independent of Android.
//!
//! Nothing in this module references Android JNI, `AHardwareBuffer`, QAIRT,
//! ADPF, `libQnn*`, dynamic-library loading, or any Android NDK header. The OHOS
//! bridge uses the Native SDK C++ Node-API and ArkTS/XComponent; see
//! `native/harmony/aurora_napi.cpp` and `native/harmony/AuroraBridge.ets`.
//!
//! # Scope and evidence
//!
//! Tier ordering, Vulkan feature gating, the `vkEnumeratePhysicalDevices` /
//! `vkCmdDispatch` probe contract, worker-queue modelling, the XComponent
//! surface lifecycle and capability reporting are pure Rust and host-testable.
//! No MindSpore/NNRt/CANN execution is claimed: these tiers are
//! `DESIGNED`/`IMPLEMENTED` planning states until a real Kirin/OHOS device
//! produces evidence.
//!
//! # Four execution states
//!
//! [`OhosExecutionState`] separates what actually produced the pixels/tensors
//! for the last frame. A plan, a compiled kernel or an available runtime is not
//! execution evidence: [`classify_ohos_execution`] only reports
//! [`OhosExecutionState::OhosVulkanGpu`] from a completed `vkCmdDispatch`
//! receipt and [`OhosExecutionState::KirinCannNpuVerified`] from a verified
//! Kirin NPU partition + execution receipt. Everything else is the byte-exact
//! CPU reference or an unproven accelerator attempt.

use std::collections::VecDeque;
use std::fmt;

use crate::autotune::{CandidateSpec, ResourceBudget, VerificationStatus};
use crate::device::{Backend, DeviceProbe, Precision};

// ---------------------------------------------------------------------------
// Shared ordered-descriptor ABI and embedded core-Vulkan shader
// ---------------------------------------------------------------------------

/// Core-Vulkan GLSL compute source for the OHOS fused pixel kernel.
pub const PIXEL_FUSION_OHOS_GLSL: &str =
    include_str!("../native/vulkan/pixel_fusion_ohos.comp");

/// Logical kernel entry reported by the candidate record and receipts.
///
/// GLSL compute always enters through `main()`; `aurora_fused_rgba8_ohos` is the
/// per-pixel entry function in the source.
pub const OHOS_PIXEL_FUSION_ENTRY: &str = "aurora_fused_rgba8_ohos";

/// Deepest ordered chain the uniform block can hold (`PixelFusionOp[16]`).
pub const OHOS_PIXEL_FUSION_MAX_OPS: usize = 16;

/// Size of one `PixelFusionOp`: `kind`, `arg0`, `arg1`, `p0`, `p1`.
pub const OHOS_PIXEL_FUSION_OP_BYTES: usize = 20;

/// Byte offset of `ops[0]`: `width`, `height`, `op_count`, `vec_load`.
pub const OHOS_PIXEL_FUSION_OPS_OFFSET: usize = 16;

/// Size of the ordered `PixelFusionUniforms` block shared with the CUDA, HIP,
/// Metal and Adreno twins.
pub const OHOS_PIXEL_FUSION_UNIFORMS_BYTES: usize =
    OHOS_PIXEL_FUSION_OPS_OFFSET + OHOS_PIXEL_FUSION_MAX_OPS * OHOS_PIXEL_FUSION_OP_BYTES;

const _: () = assert!(OHOS_PIXEL_FUSION_UNIFORMS_BYTES == 336);
const _: () = assert!(OHOS_PIXEL_FUSION_OP_BYTES == 20);
const _: () = assert!(OHOS_PIXEL_FUSION_OPS_OFFSET == 16);

/// `layout(local_size_x = 64)` in `pixel_fusion_ohos.comp`.
///
/// A pipeline built for another local size is a different pipeline, so the plan
/// refuses a device whose workgroup limits cannot hold 64 and never guesses a
/// subgroup width from the SoC name.
pub const OHOS_VK_LOCAL_SIZE_X: u32 = 64;

/// Descriptor-set bindings in `pixel_fusion_ohos.comp`.
pub const OHOS_VK_UNIFORMS_BINDING: u32 = 0;
pub const OHOS_VK_LUT_BLOB_BINDING: u32 = 1;
pub const OHOS_VK_SRC_BINDING: u32 = 2;
pub const OHOS_VK_DST_BINDING: u32 = 3;

// ---------------------------------------------------------------------------
// OHOS Vulkan probe (core Vulkan / KHR names only)
// ---------------------------------------------------------------------------

/// Caller-reported `VkPhysicalDevice` facts from the OHOS Native SDK.
///
/// Every field comes from a Vulkan query (`vkGetPhysicalDeviceProperties`,
/// `vkGetPhysicalDeviceFeatures`, extension enumeration). Nothing is inferred
/// from `device_name`; a Kirin/Maleoon string alone enables nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OhosVulkanDeviceCapabilities {
    pub device_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub api_version: u32,
    pub driver_version: u32,
    pub driver_ready: bool,
    pub kernel_compiled: bool,
    /// `VK_KHR_16bit_storage` / Vulkan 1.1 core 16-bit storage support.
    pub supports_fp16_storage: bool,
    /// `shaderFloat16` arithmetic support.
    pub supports_fp16_arithmetic: bool,
    /// Vulkan 1.1 core subgroup support (reported, never required).
    pub supports_subgroup: bool,
    pub subgroup_size: u32,
    pub max_shared_mem_bytes: u32,
    pub max_workgroup_invocations: u32,
    /// `maxComputeWorkGroupSize` (`[x, y, z]`).
    pub max_workgroup_size: [u32; 3],
    pub max_image_dimension: u32,
    /// `maxStorageBufferRange`; the fused buffers are storage buffers.
    pub max_storage_buffer_range: u32,
    /// `true` only when the OHOS native-buffer (`OH_NativeBuffer`) import path
    /// was actually enumerated. Missing means bounded host staging, never an
    /// Android external-memory assumption.
    pub has_ohos_native_buffer_extension: bool,
}

/// Backwards-compatible alias: the probe result *is* the capability record.
pub type OhosVulkanProbe = OhosVulkanDeviceCapabilities;

impl OhosVulkanDeviceCapabilities {
    /// Synthetic capability set for host-side tests. Never a device claim.
    pub fn synthetic() -> Self {
        Self {
            device_name: "synthetic-ohos-vulkan".to_string(),
            vendor_id: 0,
            device_id: 0,
            api_version: (1 << 22) | (3 << 12),
            driver_version: 0,
            driver_ready: true,
            kernel_compiled: true,
            supports_fp16_storage: true,
            supports_fp16_arithmetic: true,
            supports_subgroup: true,
            subgroup_size: 32,
            max_shared_mem_bytes: 16 * 1024,
            max_workgroup_invocations: 256,
            max_workgroup_size: [256, 256, 64],
            max_image_dimension: 8192,
            max_storage_buffer_range: 256 * 1024 * 1024,
            has_ohos_native_buffer_extension: true,
        }
    }

    /// Whether a 16-bit pipeline could be built at all. The checked-in OHOS
    /// shader is fp32-only, so this is reporting, not a plan input.
    pub const fn supports_fp16_pipeline(&self) -> bool {
        self.supports_fp16_storage && self.supports_fp16_arithmetic
    }

    pub fn to_device_probe(&self) -> DeviceProbe {
        DeviceProbe {
            backend: Backend::Vulkan,
            driver_ready: self.driver_ready,
            kernel_compiled: self.kernel_compiled,
            fp32: true,
            fp16: self.supports_fp16_pipeline(),
            max_width: self.max_image_dimension,
            max_height: self.max_image_dimension,
        }
    }
}

/// Concrete Vulkan tile choice without Android-specific external memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OhosVulkanPlan {
    pub workgroup_x: u32,
    pub tile_rows: u32,
    /// Bounded host staging when no `OH_NativeBuffer` import is present.
    pub use_bounded_staging: bool,
    /// Always [`Precision::Fp32`]: the core OHOS shader has no fp16 variant and
    /// the recovered law is byte-checked against the fp32 CPU oracle.
    pub precision: Precision,
    pub reason: String,
}

static OHOS_PARAMS: &[crate::autotune::ParamBound] = &[
    crate::autotune::ParamBound::DiscreteU32 {
        name: "workgroup_x",
        values: &[32, 64, 128, 256],
    },
    crate::autotune::ParamBound::U32Range {
        name: "tile_rows",
        min: 4,
        max: 64,
        step: 4,
    },
];

pub fn ohos_vulkan_candidate(plan: &OhosVulkanPlan) -> CandidateSpec {
    CandidateSpec {
        id: "ohos-vulkan-fused-rgba8",
        algorithm_id: "pixel_stage_fusion",
        backend: Backend::Vulkan,
        kernel_entry: OHOS_PIXEL_FUSION_ENTRY,
        precision: plan.precision,
        params: OHOS_PARAMS,
        max_shared_mem_bytes: plan.tile_rows * 512,
        max_threads_per_group: plan.workgroup_x,
        status: VerificationStatus::Implemented,
    }
}

/// Plan an OHOS Vulkan dispatch from reported device limits.
///
/// When the `OH_NativeBuffer` import path is missing the plan switches to
/// bounded staging rather than assuming Android `AHardwareBuffer` semantics.
pub fn plan_ohos_vulkan(
    probe: &OhosVulkanDeviceCapabilities,
) -> Result<OhosVulkanPlan, &'static str> {
    if !probe.driver_ready {
        return Err("OHOS Vulkan driver not ready");
    }
    if !probe.kernel_compiled {
        return Err("OHOS fused pixel kernel not compiled");
    }
    if probe.max_shared_mem_bytes < 1024
        || probe.max_workgroup_invocations < OHOS_VK_LOCAL_SIZE_X
        || probe.max_workgroup_size[0] < OHOS_VK_LOCAL_SIZE_X
    {
        return Err("OHOS Vulkan limits too small");
    }
    let tile_rows = (probe.max_shared_mem_bytes / 2 / 512).clamp(4, 64);
    let bounded = !probe.has_ohos_native_buffer_extension;
    Ok(OhosVulkanPlan {
        workgroup_x: OHOS_VK_LOCAL_SIZE_X,
        tile_rows,
        use_bounded_staging: bounded,
        precision: Precision::Fp32,
        reason: format!(
            "ohos-vulkan:{}:fp32:wg{}:tile{}",
            if bounded { "bounded_staging" } else { "native_buffer" },
            OHOS_VK_LOCAL_SIZE_X,
            tile_rows
        ),
    })
}

/// Caller-supplied result of the two Vulkan probe calls:
/// `vkEnumeratePhysicalDevices` plus the per-device property/feature query.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OhosVkEnumerateReport {
    pub instance_created: bool,
    pub physical_device_count: u32,
    pub selected_index: u32,
    pub selected: OhosVulkanDeviceCapabilities,
}

/// Validate the physical-device enumeration result and produce a plan.
///
/// A missing instance, an empty device list and an out-of-range selection are
/// typed refusals; they never fall through to a fabricated device.
pub fn evaluate_vk_physical_devices(
    report: &OhosVkEnumerateReport,
) -> Result<OhosVulkanPlan, &'static str> {
    if !report.instance_created {
        return Err("OHOS Vulkan instance not created");
    }
    if report.physical_device_count == 0 {
        return Err("vkEnumeratePhysicalDevices reported no physical device");
    }
    if report.selected_index >= report.physical_device_count {
        return Err("selected OHOS Vulkan physical device index out of range");
    }
    plan_ohos_vulkan(&report.selected)
}

/// Where one fused frame's storage buffers live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OhosStagingPlan {
    /// Zero-copy: the OHOS native buffer is imported as a `VkBuffer`.
    OhosNativeBuffer { frame_bytes: u64 },
    /// Bounded host staging: the frame is processed in row tiles no larger than
    /// the caller's staging budget.
    Bounded {
        rows_per_tile: u32,
        tile_bytes: u64,
        tile_count: u32,
    },
}

/// One `vkCmdDispatch` contract: grid geometry, storage path and tile count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OhosVkDispatchPlan {
    pub vulkan: OhosVulkanPlan,
    pub vec_load: u32,
    pub group_count_x: u32,
    pub group_count_y: u32,
    /// 1 for a single dispatch; the tile count under bounded staging.
    pub dispatch_calls: u32,
    pub staging: OhosStagingPlan,
    pub reason: String,
}

/// Build the `vkCmdDispatch` plan for one frame.
///
/// The plan is derived only from `VkPhysicalDevice` limits, the frame shape and
/// the caller's [`ResourceBudget`]. A frame that does not fit the device storage
/// range or even one row pair of staging is a typed refusal, never a silent CPU
/// substitution.
pub fn plan_vk_cmd_dispatch(
    caps: &OhosVulkanDeviceCapabilities,
    width: u32,
    height: u32,
    budget: &ResourceBudget,
) -> Result<OhosVkDispatchPlan, &'static str> {
    if width == 0 || height == 0 {
        return Err("OHOS Vulkan frame shape is empty");
    }
    if width > caps.max_image_dimension || height > caps.max_image_dimension {
        return Err("OHOS Vulkan frame exceeds max image dimension");
    }
    let vulkan = plan_ohos_vulkan(caps)?;
    if budget.max_threads_per_group < OHOS_VK_LOCAL_SIZE_X {
        return Err("OHOS Vulkan budget cannot hold the 64-invocation workgroup");
    }

    let pixel_count = (width as u64) * (height as u64);
    let frame_bytes = pixel_count * 4;
    if frame_bytes > caps.max_storage_buffer_range as u64 {
        return Err("OHOS Vulkan frame exceeds the device storage buffer range");
    }

    // The kernel is word-addressed and bounds-checked per pixel, so a vector
    // group may cross a row. Four pixels per invocation is used only when the
    // row width keeps whole groups; otherwise one.
    let vec_load = if width % 4 == 0 { 4 } else { 1 };
    let groups = pixel_count.div_ceil((OHOS_VK_LOCAL_SIZE_X * vec_load) as u64);
    let group_count_x =
        u32::try_from(groups).map_err(|_| "OHOS Vulkan dispatch group count overflow")?;

    let (staging, dispatch_calls) = if vulkan.use_bounded_staging {
        let row_pair = (width as u64) * 4 * 2;
        if row_pair > budget.max_staging_bytes {
            return Err("OHOS bounded staging budget cannot hold one row pair");
        }
        let rows_for_budget = (budget.max_staging_bytes / row_pair).min(height as u64) as u32;
        let rows_per_tile = rows_for_budget.min(vulkan.tile_rows.max(1)).max(1);
        let tile_bytes = row_pair * rows_per_tile as u64;
        let tile_count = (height as u64).div_ceil(rows_per_tile as u64) as u32;
        (
            OhosStagingPlan::Bounded {
                rows_per_tile,
                tile_bytes,
                tile_count,
            },
            tile_count,
        )
    } else {
        (OhosStagingPlan::OhosNativeBuffer { frame_bytes }, 1)
    };

    Ok(OhosVkDispatchPlan {
        reason: format!(
            "ohos-vk-dispatch:{}x{}:vec{}:groups{}:{}",
            width,
            height,
            vec_load,
            group_count_x,
            match staging {
                OhosStagingPlan::OhosNativeBuffer { .. } => "native_buffer",
                OhosStagingPlan::Bounded { .. } => "bounded_staging",
            }
        ),
        vulkan,
        vec_load,
        group_count_x,
        group_count_y: 1,
        dispatch_calls,
        staging,
    })
}

// ---------------------------------------------------------------------------
// Four execution states and their evidence
// ---------------------------------------------------------------------------

/// What actually produced the pixels/tensors for the last frame.
///
/// The four states are mutually exclusive and never inferred from a plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OhosExecutionState {
    /// The byte-exact CPU reference ran, or no accelerator receipt exists at
    /// all. [`OhosExecutionRecord::reason`] distinguishes the two.
    CpuFallback,
    /// A fused pixel dispatch was submitted and completed on Vulkan.
    OhosVulkanGpu,
    /// MindSpore Lite Kit or NNRt inference completed on a native worker.
    MindSporeLiteOrNnrt,
    /// CANN Kit ran on a verified Kirin NPU partition. Requires explicit
    /// partition and execution evidence; never derived from `cann_kit_available`.
    KirinCannNpuVerified,
}

impl OhosExecutionState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CpuFallback => "cpu_fallback",
            Self::OhosVulkanGpu => "ohos_vulkan_gpu",
            Self::MindSporeLiteOrNnrt => "mindspore_lite_or_nnrt",
            Self::KirinCannNpuVerified => "kirin_cann_npu_verified",
        }
    }

    pub const fn is_cpu_fallback(self) -> bool {
        matches!(self, Self::CpuFallback)
    }

    /// Only the Kirin state requires NPU partition evidence.
    pub const fn requires_npu_partition_evidence(self) -> bool {
        matches!(self, Self::KirinCannNpuVerified)
    }
}

impl fmt::Display for OhosExecutionState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Real submission/completion evidence for one fused Vulkan dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OhosVulkanDispatchReceipt {
    pub backend: Backend,
    /// A `vkQueueSubmit` happened.
    pub submitted: bool,
    /// The fence signalled (or the queue was waited on) without error.
    pub completed: bool,
    pub pixel_count: u64,
    /// Number of `vkCmdDispatch` calls recorded for the frame.
    pub dispatch_calls: u32,
}

impl OhosVulkanDispatchReceipt {
    pub fn verify(&self, expected_pixels: u64) -> Result<(), &'static str> {
        if self.backend != Backend::Vulkan {
            return Err("OHOS Vulkan receipt names a non-Vulkan backend");
        }
        if !self.submitted {
            return Err("OHOS Vulkan dispatch was never submitted");
        }
        if !self.completed {
            return Err("OHOS Vulkan dispatch did not complete");
        }
        if self.dispatch_calls == 0 {
            return Err("OHOS Vulkan receipt has no vkCmdDispatch");
        }
        if self.pixel_count != expected_pixels {
            return Err("OHOS Vulkan receipt pixel count mismatch");
        }
        Ok(())
    }
}

/// Kirin NPU partition + execution evidence supplied by the OHOS host.
///
/// A CPU/CANN-host partition, an unverified model digest, a partial graph or an
/// unfinished execution all fail strict verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OhosKirinNpuEvidence {
    pub tier: OhosAiTier,
    /// Backend name reported by the runtime; must be CANN Kit.
    pub backend_name: String,
    pub device_id: u32,
    /// Non-empty partition name reported by the runtime.
    pub partition_name: String,
    /// `true` only for a Kirin NPU partition explicitly reported by the device.
    pub is_kirin_npu_partition: bool,
    pub ops_on_npu: usize,
    pub ops_on_fallback: usize,
    pub model_sha256_verified: bool,
    pub execution_completed: bool,
}

impl OhosKirinNpuEvidence {
    pub fn verify_kirin_cann(&self) -> Result<(), &'static str> {
        if self.tier != OhosAiTier::CannKit {
            return Err("OHOS Kirin NPU evidence requires the CANN Kit tier");
        }
        if !self.backend_name.eq_ignore_ascii_case("cann_kit") {
            return Err("OHOS NPU evidence backend is not CANN Kit");
        }
        if !self.is_kirin_npu_partition {
            return Err("OHOS NPU evidence is not a Kirin NPU partition");
        }
        if self.partition_name.trim().is_empty() {
            return Err("OHOS NPU evidence has no partition name");
        }
        if self.ops_on_npu == 0 {
            return Err("no graph ops delegated to the Kirin NPU");
        }
        if self.ops_on_fallback != 0 {
            return Err("graph contains fallback-partition ops");
        }
        if !self.model_sha256_verified {
            return Err("OHOS CANN model binary digest is not verified");
        }
        if !self.execution_completed {
            return Err("OHOS NPU execution did not complete");
        }
        Ok(())
    }
}

/// All caller-supplied execution evidence for one frame.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OhosExecutionEvidence {
    /// The byte-exact CPU reference produced pixels.
    pub cpu_pixels_completed: bool,
    pub vulkan: Option<OhosVulkanDispatchReceipt>,
    /// Tier that was actually driven, not merely available.
    pub ai_tier: Option<OhosAiTier>,
    pub ai_inference_completed: bool,
    pub kirin_npu: Option<OhosKirinNpuEvidence>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OhosExecutionRecord {
    pub state: OhosExecutionState,
    pub reason: String,
}

/// Classify one frame strictly by the evidence that exists.
///
/// Precedence is Kirin CANN > MindSpore/NNRt > Vulkan > CPU. A tier that was
/// planned but produced no completed execution never promotes the state, and an
/// invalid Kirin claim leaves the reason on the record while the state falls to
/// the next real receipt.
pub fn classify_ohos_execution(
    evidence: &OhosExecutionEvidence,
    expected_pixels: u64,
) -> OhosExecutionRecord {
    let mut notes: Vec<String> = Vec::new();

    if let Some(kirin) = &evidence.kirin_npu {
        let verified = kirin.verify_kirin_cann();
        let credited = verified.is_ok()
            && evidence.ai_inference_completed
            && evidence.ai_tier == Some(OhosAiTier::CannKit);
        if credited {
            return OhosExecutionRecord {
                state: OhosExecutionState::KirinCannNpuVerified,
                reason: format!(
                    "kirin-cann:{}:device{}:ops{}",
                    kirin.partition_name, kirin.device_id, kirin.ops_on_npu
                ),
            };
        }
        match verified {
            Ok(()) => notes
                .push("kirin-cann evidence present but inference did not complete".to_string()),
            Err(reason) => notes.push(reason.to_string()),
        }
    }

    if evidence.ai_inference_completed {
        match evidence.ai_tier {
            Some(tier) if matches!(tier, OhosAiTier::MindSporeLiteKit | OhosAiTier::NnRt) => {
                return OhosExecutionRecord {
                    state: OhosExecutionState::MindSporeLiteOrNnrt,
                    reason: format!("ai:{}", tier.as_str()),
                };
            }
            Some(OhosAiTier::CannKit) => notes.push(
                "CANN Kit inference without a verified Kirin NPU partition".to_string(),
            ),
            None => notes.push("AI inference completed without a selected tier".to_string()),
            Some(_) => {}
        }
    } else if evidence.ai_tier.is_some() {
        notes.push("AI tier was planned but no inference completed".to_string());
    }

    if let Some(vulkan) = &evidence.vulkan {
        match vulkan.verify(expected_pixels) {
            Ok(()) => {
                return OhosExecutionRecord {
                    state: OhosExecutionState::OhosVulkanGpu,
                    reason: format!(
                        "ohos-vulkan:{}px:{}dispatch",
                        vulkan.pixel_count, vulkan.dispatch_calls
                    ),
                };
            }
            Err(reason) => notes.push(reason.to_string()),
        }
    }

    if evidence.cpu_pixels_completed {
        notes.push("CPU reference produced the pixels".to_string());
    } else {
        notes.push("no CPU reference execution recorded".to_string());
    }

    OhosExecutionRecord {
        state: OhosExecutionState::CpuFallback,
        reason: format!("cpu-fallback: {}", notes.join("; ")),
    }
}

// ---------------------------------------------------------------------------
// Three-level OHOS AI tier
// ---------------------------------------------------------------------------

/// HarmonyOS AI tiers, strictly ordered by preference.
///
/// 1. MindSpore Lite Kit (preferred native inference).
/// 2. NNRt (system neural network runtime) — synchronous/blocking and subject
///    to composition concurrency limits, therefore uses a dedicated worker.
/// 3. CANN Kit — only for supported Kirin NPU devices; NOT equivalent to
///    desktop Ascend CANN.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OhosAiTier {
    MindSporeLiteKit,
    NnRt,
    CannKit,
}

impl OhosAiTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MindSporeLiteKit => "mindspore_lite_kit",
            Self::NnRt => "nnrt",
            Self::CannKit => "cann_kit",
        }
    }

    pub const fn priority(self) -> u8 {
        match self {
            Self::MindSporeLiteKit => 1,
            Self::NnRt => 2,
            Self::CannKit => 3,
        }
    }

    /// NNRt must not be invoked on the ArkTS UI thread.
    pub const fn requires_dedicated_worker(self) -> bool {
        matches!(self, Self::NnRt)
    }

    /// CANN Kit is restricted by Kirin NPU support; never assume desktop Ascend
    /// CANN device drivers, toolchains or operator coverage.
    pub const fn requires_kirin_npu(self) -> bool {
        matches!(self, Self::CannKit)
    }

    /// Graph composition and inference block the calling thread.
    pub const fn is_synchronous_blocking(self) -> bool {
        matches!(self, Self::NnRt | Self::CannKit)
    }
}

impl fmt::Display for OhosAiTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

pub const OHOS_AI_TIER_ORDER: [OhosAiTier; 3] = [
    OhosAiTier::MindSporeLiteKit,
    OhosAiTier::NnRt,
    OhosAiTier::CannKit,
];

/// Device facts relevant to AI tier selection, supplied by the OHOS host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OhosAiDeviceInfo {
    pub mindspore_lite_available: bool,
    pub nnrt_available: bool,
    pub cann_kit_available: bool,
    /// `true` only for a Kirin NPU explicitly reported by the device.
    pub kirin_npu_supported: bool,
    /// Kernel/model compiled for the selected tier.
    pub kernel_compiled: bool,
    /// Candidate meets precision and shape requirements.
    pub fp16_ready: bool,
    /// Model binary SHA-256 is present and verified.
    pub model_verified: bool,
}

impl OhosAiDeviceInfo {
    pub fn synthetic() -> Self {
        Self {
            mindspore_lite_available: true,
            nnrt_available: true,
            cann_kit_available: false,
            kirin_npu_supported: false,
            kernel_compiled: true,
            fp16_ready: true,
            model_verified: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OhosAiSelection {
    pub tier: OhosAiTier,
    pub reason: String,
    pub status: VerificationStatus,
}

/// Select the highest-priority AI tier that is actually available and verified.
/// CANN is never selected from desktop Ascend assumptions.
pub fn select_ohos_ai_tier(info: &OhosAiDeviceInfo) -> Result<OhosAiSelection, &'static str> {
    if !info.kernel_compiled {
        return Err("OHOS AI kernel not compiled");
    }
    if !info.model_verified {
        return Err("OHOS model binary not verified");
    }
    if !info.fp16_ready {
        return Err("OHOS AI candidate precision unsupported");
    }
    for tier in OHOS_AI_TIER_ORDER {
        let available = match tier {
            OhosAiTier::MindSporeLiteKit => info.mindspore_lite_available,
            OhosAiTier::NnRt => info.nnrt_available,
            OhosAiTier::CannKit => info.cann_kit_available && info.kirin_npu_supported,
        };
        if available {
            return Ok(OhosAiSelection {
                tier,
                reason: match tier {
                    OhosAiTier::MindSporeLiteKit => "MindSpore Lite Kit available".to_string(),
                    OhosAiTier::NnRt => "NNRt available; dedicated worker required".to_string(),
                    OhosAiTier::CannKit => "CANN Kit on supported Kirin NPU".to_string(),
                },
                status: VerificationStatus::Implemented,
            });
        }
    }
    Err("no OHOS AI tier available")
}

// ---------------------------------------------------------------------------
// AI worker isolation (ArkTS main thread never blocks)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OhosThreadRole {
    /// The ArkTS/ArkUI event loop.
    ArkTsUiMain,
    /// A dedicated native worker (libuv/taskpool worker in the bridge).
    NativeWorker,
}

impl OhosThreadRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ArkTsUiMain => "arkts_ui_main",
            Self::NativeWorker => "native_worker",
        }
    }

    pub const fn is_ui_main(self) -> bool {
        matches!(self, Self::ArkTsUiMain)
    }
}

/// How graph composition and inference are scheduled for one tier.
///
/// Every tier builds and runs on a native worker: the synchronous NNRt API and
/// MindSpore graph construction both block the caller. NNRt is additionally
/// serialized because of its composition concurrency limits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OhosAiWorkerPlan {
    pub tier: OhosAiTier,
    pub graph_build_thread: OhosThreadRole,
    pub inference_thread: OhosThreadRole,
    pub serialized: bool,
    pub max_inflight: u32,
    pub reason: &'static str,
}

pub fn plan_ai_worker(tier: OhosAiTier) -> OhosAiWorkerPlan {
    let serialized = tier.requires_dedicated_worker();
    OhosAiWorkerPlan {
        tier,
        graph_build_thread: OhosThreadRole::NativeWorker,
        inference_thread: OhosThreadRole::NativeWorker,
        serialized,
        max_inflight: if serialized { 1 } else { 2 },
        reason: match tier {
            OhosAiTier::MindSporeLiteKit => {
                "mindspore-lite:graph-build-and-inference-on-native-worker"
            }
            OhosAiTier::NnRt => "nnrt:synchronous-api-serialized-on-dedicated-worker",
            OhosAiTier::CannKit => "cann-kit:graph-build-and-inference-on-native-worker",
        },
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OhosAiWorkerPhase {
    Idle,
    BuildingGraph,
    Inferring,
}

/// Serialized AI worker state machine; every transition is testable off-device.
#[derive(Clone, Debug)]
pub struct OhosAiWorker {
    tier: OhosAiTier,
    phase: OhosAiWorkerPhase,
}

impl OhosAiWorker {
    pub fn new(tier: OhosAiTier) -> Self {
        Self {
            tier,
            phase: OhosAiWorkerPhase::Idle,
        }
    }

    pub fn tier(&self) -> OhosAiTier {
        self.tier
    }

    pub fn phase(&self) -> OhosAiWorkerPhase {
        self.phase
    }

    fn require_native_worker(caller: OhosThreadRole) -> Result<(), &'static str> {
        if caller.is_ui_main() {
            Err("OHOS AI work must run on a native worker, never the ArkTS/ArkUI main thread")
        } else {
            Ok(())
        }
    }

    pub fn submit_graph_build(&mut self, caller: OhosThreadRole) -> Result<(), &'static str> {
        Self::require_native_worker(caller)?;
        match self.phase {
            OhosAiWorkerPhase::Idle => {
                self.phase = OhosAiWorkerPhase::BuildingGraph;
                Ok(())
            }
            _ => Err("OHOS AI worker is busy"),
        }
    }

    pub fn complete_graph_build(&mut self) -> Result<(), &'static str> {
        if self.phase == OhosAiWorkerPhase::BuildingGraph {
            self.phase = OhosAiWorkerPhase::Idle;
            Ok(())
        } else {
            Err("OHOS AI worker is not building a graph")
        }
    }

    pub fn submit_inference(&mut self, caller: OhosThreadRole) -> Result<(), &'static str> {
        Self::require_native_worker(caller)?;
        match self.phase {
            OhosAiWorkerPhase::Idle => {
                self.phase = OhosAiWorkerPhase::Inferring;
                Ok(())
            }
            OhosAiWorkerPhase::BuildingGraph => Err("OHOS AI graph build is still running"),
            OhosAiWorkerPhase::Inferring => {
                Err("OHOS AI inference is already in flight (serialized)")
            }
        }
    }

    pub fn complete_inference(&mut self) -> Result<(), &'static str> {
        if self.phase == OhosAiWorkerPhase::Inferring {
            self.phase = OhosAiWorkerPhase::Idle;
            Ok(())
        } else {
            Err("OHOS AI worker is not inferring")
        }
    }
}

// ---------------------------------------------------------------------------
// Node-API async work queue model
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkKind {
    FusedPixels,
    AiInference,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkItem {
    pub id: u64,
    pub kind: WorkKind,
    /// Tier/backend id for telemetry; no native pointer is stored here.
    pub backend: String,
}

#[derive(Debug, Default)]
pub struct OhosWorkQueue {
    pending: VecDeque<WorkItem>,
    running: Vec<WorkItem>,
    next_id: u64,
    completed: u64,
}

impl OhosWorkQueue {
    pub fn new() -> Self {
        Self {
            pending: VecDeque::new(),
            next_id: 1,
            ..Self::default()
        }
    }

    /// Enqueue one `napi_create_async_work` item. UI threads only enqueue;
    /// heavy work never runs on the ArkTS event loop.
    pub fn enqueue(&mut self, kind: WorkKind, backend: &str) -> WorkItem {
        let item = WorkItem {
            id: self.next_id,
            kind,
            backend: backend.to_string(),
        };
        self.next_id = self.next_id.wrapping_add(1);
        self.pending.push_back(item.clone());
        item
    }

    pub fn start_next(&mut self) -> Option<WorkItem> {
        let item = self.pending.pop_front()?;
        self.running.push(item.clone());
        Some(item)
    }

    pub fn finish(&mut self, id: u64) -> bool {
        if let Some(index) = self.running.iter().position(|item| item.id == id) {
            self.running.remove(index);
            self.completed += 1;
            true
        } else {
            false
        }
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub fn running_len(&self) -> usize {
        self.running.len()
    }

    pub fn completed(&self) -> u64 {
        self.completed
    }

    pub fn clear(&mut self) {
        self.pending.clear();
        self.running.clear();
    }

    /// Drop every pending and running item when the surface is lost and return
    /// how many were abandoned. A later [`Self::finish`] for an abandoned id is
    /// rejected, so a stale completion callback can never publish a frame.
    pub fn abandon_all(&mut self) -> u32 {
        let dropped = (self.pending.len() + self.running.len()) as u32;
        self.pending.clear();
        self.running.clear();
        dropped
    }
}

/// NNRt blocking isolation: one dedicated worker per in-flight NNRt item,
/// never the ArkTS UI thread. The queue model is testable without OHOS.
pub fn nnrt_worker_required(kind: WorkKind, tier: Option<OhosAiTier>) -> bool {
    kind == WorkKind::AiInference && tier == Some(OhosAiTier::NnRt)
}

/// Apply an OHOS-safe resource budget. OHOS has no ADPF; the host supplies
/// thermal/memory states through its own APIs and this function only clamps.
pub fn ohos_budget(
    base: ResourceBudget,
    thermal_critical: bool,
    memory_critical: bool,
) -> ResourceBudget {
    let vram_pct = if memory_critical { 10u64 } else { 100 };
    let staging_pct = if memory_critical { 5u64 } else { 100 };
    let threads = if thermal_critical { 32u32 } else { 256 };
    ResourceBudget {
        max_vram_bytes: base.max_vram_bytes * vram_pct / 100,
        max_staging_bytes: base.max_staging_bytes * staging_pct / 100,
        max_threads_per_group: base.max_threads_per_group.min(threads),
        max_concurrent_dispatches: if thermal_critical {
            1
        } else {
            base.max_concurrent_dispatches
        },
        ..base
    }
}

// ---------------------------------------------------------------------------
// XComponent surface lifecycle (destroy / rebuild resource safety)
// ---------------------------------------------------------------------------

/// GPU/Vulkan objects owned by one XComponent surface generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OhosSurfaceResource {
    SwapchainImages,
    OhosNativeBufferImports,
    StagingRing,
    DescriptorPools,
    FencesAndSemaphores,
}

impl OhosSurfaceResource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SwapchainImages => "swapchain_images",
            Self::OhosNativeBufferImports => "oh_native_buffer_imports",
            Self::StagingRing => "staging_ring",
            Self::DescriptorPools => "descriptor_pools",
            Self::FencesAndSemaphores => "fences_and_semaphores",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OhosSurfaceState {
    /// No XComponent surface has been created yet.
    Detached,
    /// A surface exists and frames may be submitted.
    Ready,
    /// `OnSurfaceDestroyed` ran and every GPU object was released.
    Lost,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OhosSurfaceTransition {
    pub state: OhosSurfaceState,
    pub generation: u32,
    /// Resources released by this transition, in release order.
    pub released: Vec<OhosSurfaceResource>,
    pub cancelled_frames: u32,
    pub reason: String,
}

/// One in-flight frame; it is only presentable on its own surface generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OhosFrameTicket {
    pub generation: u32,
    pub sequence: u64,
}

/// XComponent `OnSurfaceCreated` / `OnSurfaceChanged` / `OnSurfaceDestroyed`
/// state machine.
///
/// Safety rules encoded here:
///
/// * destroying a surface releases every GPU object exactly once, in reverse
///   creation order (fences/semaphores first, surface images last), so no
///   completion can signal a released object;
/// * in-flight frames are cancelled on destroy and their tickets are rejected;
/// * a rebuild starts a new generation, so a frame submitted for the old extent
///   can never be presented on the new one;
/// * a repeated destroy is an idempotent no-op that releases nothing.
#[derive(Debug)]
pub struct OhosXComponentSurface {
    state: OhosSurfaceState,
    generation: u32,
    width: u32,
    height: u32,
    in_flight: u32,
    next_sequence: u64,
    last_presented: u64,
    resources: Vec<OhosSurfaceResource>,
}

impl Default for OhosXComponentSurface {
    fn default() -> Self {
        Self {
            state: OhosSurfaceState::Detached,
            generation: 0,
            width: 0,
            height: 0,
            in_flight: 0,
            next_sequence: 0,
            last_presented: 0,
            resources: Vec::new(),
        }
    }
}

impl OhosXComponentSurface {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn state(&self) -> OhosSurfaceState {
        self.state
    }

    pub fn generation(&self) -> u32 {
        self.generation
    }

    pub fn extent(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn frames_in_flight(&self) -> u32 {
        self.in_flight
    }

    pub fn last_presented(&self) -> u64 {
        self.last_presented
    }

    pub fn held_resources(&self) -> &[OhosSurfaceResource] {
        &self.resources
    }

    /// `OH_NativeXComponent` `OnSurfaceCreated`.
    ///
    /// `imports_native_buffers` mirrors the Vulkan plan: when the
    /// `OH_NativeBuffer` import path is absent the host creates a bounded
    /// staging ring and no native-buffer import object.
    pub fn on_surface_created(
        &mut self,
        width: u32,
        height: u32,
        imports_native_buffers: bool,
    ) -> Result<OhosSurfaceTransition, &'static str> {
        if width == 0 || height == 0 {
            return Err("OHOS XComponent surface has an empty extent");
        }
        if self.state == OhosSurfaceState::Ready {
            return Err("OHOS XComponent surface is already created");
        }
        self.generation = self.generation.wrapping_add(1);
        self.width = width;
        self.height = height;
        self.in_flight = 0;
        self.next_sequence = 0;
        self.last_presented = 0;
        let mut resources = vec![OhosSurfaceResource::SwapchainImages];
        if imports_native_buffers {
            resources.push(OhosSurfaceResource::OhosNativeBufferImports);
        }
        resources.push(OhosSurfaceResource::StagingRing);
        resources.push(OhosSurfaceResource::DescriptorPools);
        resources.push(OhosSurfaceResource::FencesAndSemaphores);
        self.resources = resources;
        self.state = OhosSurfaceState::Ready;
        Ok(OhosSurfaceTransition {
            state: self.state,
            generation: self.generation,
            released: Vec::new(),
            cancelled_frames: 0,
            reason: format!(
                "surface ready {}x{} gen{} ({})",
                width,
                height,
                self.generation,
                if imports_native_buffers {
                    "oh_native_buffer"
                } else {
                    "bounded_staging"
                }
            ),
        })
    }

    /// `OH_NativeXComponent` `OnSurfaceChanged`.
    ///
    /// The extent change starts a new generation and cancels in-flight frames,
    /// so a frame rendered for the old extent cannot be presented on the new
    /// swapchain. The host recreates the image views inside this transition.
    pub fn on_surface_changed(
        &mut self,
        width: u32,
        height: u32,
    ) -> Result<OhosSurfaceTransition, &'static str> {
        if width == 0 || height == 0 {
            return Err("OHOS XComponent surface has an empty extent");
        }
        if self.state != OhosSurfaceState::Ready {
            return Err("OHOS XComponent surface is not ready");
        }
        let cancelled = self.in_flight;
        self.in_flight = 0;
        self.generation = self.generation.wrapping_add(1);
        self.width = width;
        self.height = height;
        self.next_sequence = 0;
        self.last_presented = 0;
        Ok(OhosSurfaceTransition {
            state: self.state,
            generation: self.generation,
            released: Vec::new(),
            cancelled_frames: cancelled,
            reason: format!("surface resized {}x{} gen{}", width, height, self.generation),
        })
    }

    /// `OH_NativeXComponent` `OnSurfaceDestroyed`.
    ///
    /// Idempotent: a second call releases nothing. This is the only place GPU
    /// objects are dropped, and the order is reverse creation order.
    pub fn on_surface_destroyed(&mut self) -> OhosSurfaceTransition {
        if self.state != OhosSurfaceState::Ready {
            return OhosSurfaceTransition {
                state: self.state,
                generation: self.generation,
                released: Vec::new(),
                cancelled_frames: 0,
                reason: "surface already released".to_string(),
            };
        }
        let cancelled = self.in_flight;
        self.in_flight = 0;
        let released: Vec<OhosSurfaceResource> = self.resources.drain(..).rev().collect();
        self.state = OhosSurfaceState::Lost;
        OhosSurfaceTransition {
            state: self.state,
            generation: self.generation,
            released,
            cancelled_frames: cancelled,
            reason: "surface destroyed; GPU resources released".to_string(),
        }
    }

    /// Begin one frame on the current surface generation.
    pub fn begin_frame(&mut self) -> Result<OhosFrameTicket, &'static str> {
        if self.state != OhosSurfaceState::Ready {
            return Err("OHOS XComponent surface is not ready");
        }
        self.in_flight += 1;
        self.next_sequence = self.next_sequence.wrapping_add(1);
        Ok(OhosFrameTicket {
            generation: self.generation,
            sequence: self.next_sequence,
        })
    }

    /// Present a completed frame. A ticket from a destroyed or resized surface
    /// is rejected, so a late GPU completion cannot reach a new swapchain.
    pub fn complete_frame(&mut self, ticket: OhosFrameTicket) -> Result<(), &'static str> {
        if self.state != OhosSurfaceState::Ready {
            return Err("OHOS XComponent frame belongs to a destroyed surface");
        }
        if ticket.generation != self.generation {
            return Err("OHOS XComponent frame generation is stale");
        }
        if ticket.sequence <= self.last_presented {
            self.in_flight = self.in_flight.saturating_sub(1);
            return Err("OHOS XComponent frame is older than the last presented frame");
        }
        self.last_presented = ticket.sequence;
        self.in_flight = self.in_flight.saturating_sub(1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // -- Vulkan probe / dispatch contract ----------------------------------

    #[test]
    fn vk_physical_device_probe_contract_rejects_missing_instance_and_device() {
        let mut report = OhosVkEnumerateReport {
            instance_created: true,
            physical_device_count: 1,
            selected_index: 0,
            selected: OhosVulkanDeviceCapabilities::synthetic(),
        };
        let plan = evaluate_vk_physical_devices(&report).unwrap();
        assert_eq!(plan.workgroup_x, OHOS_VK_LOCAL_SIZE_X);
        assert!(!plan.use_bounded_staging);

        report.instance_created = false;
        assert_eq!(
            evaluate_vk_physical_devices(&report),
            Err("OHOS Vulkan instance not created")
        );
        report.instance_created = true;
        report.physical_device_count = 0;
        assert_eq!(
            evaluate_vk_physical_devices(&report),
            Err("vkEnumeratePhysicalDevices reported no physical device")
        );
        report.physical_device_count = 2;
        report.selected_index = 2;
        assert_eq!(
            evaluate_vk_physical_devices(&report),
            Err("selected OHOS Vulkan physical device index out of range")
        );
        let probe = report.selected.to_device_probe();
        assert_eq!(probe.backend, Backend::Vulkan);
        assert!(probe.fp16);
    }

    #[test]
    fn ohos_vulkan_plan_uses_bounded_staging_without_native_buffer() {
        let mut probe = OhosVulkanDeviceCapabilities::synthetic();
        let native = plan_ohos_vulkan(&probe).unwrap();
        assert!(!native.use_bounded_staging);
        // The checked-in OHOS shader is fp32-only: never label fp16.
        assert_eq!(native.precision, Precision::Fp32);
        assert_eq!(native.workgroup_x, OHOS_VK_LOCAL_SIZE_X);
        assert!(native.reason.contains("native_buffer"));
        let candidate = ohos_vulkan_candidate(&native);
        assert_eq!(candidate.backend, Backend::Vulkan);
        assert_eq!(candidate.kernel_entry, OHOS_PIXEL_FUSION_ENTRY);
        assert_eq!(candidate.kernel_entry, "aurora_fused_rgba8_ohos");

        probe.has_ohos_native_buffer_extension = false;
        let bounded = plan_ohos_vulkan(&probe).unwrap();
        assert!(bounded.use_bounded_staging);
        assert!(bounded.reason.contains("bounded_staging"));

        probe.driver_ready = false;
        assert_eq!(plan_ohos_vulkan(&probe), Err("OHOS Vulkan driver not ready"));
    }

    #[test]
    fn vulkan_features_not_device_name_gate_the_plan() {
        // A Huawei/Maleoon/Kirin name with no OH_NativeBuffer import and no
        // 16-bit support must still take bounded staging; the name alone can
        // neither enable an extension nor change the workgroup.
        let mut caps = OhosVulkanDeviceCapabilities::synthetic();
        caps.device_name = "Maleoon 910 (Kirin)".to_string();
        caps.has_ohos_native_buffer_extension = false;
        caps.supports_fp16_storage = false;
        caps.supports_fp16_arithmetic = false;
        caps.max_workgroup_invocations = 1024;
        let named = plan_ohos_vulkan(&caps).unwrap();
        assert!(named.use_bounded_staging);
        assert_eq!(named.precision, Precision::Fp32);
        assert_eq!(named.workgroup_x, OHOS_VK_LOCAL_SIZE_X);

        let mut generic = caps.clone();
        generic.device_name = "generic-vulkan".to_string();
        assert_eq!(plan_ohos_vulkan(&generic).unwrap(), named);

        caps.has_ohos_native_buffer_extension = true;
        caps.max_workgroup_size = [32, 32, 1];
        assert_eq!(
            plan_ohos_vulkan(&caps),
            Err("OHOS Vulkan limits too small")
        );
    }

    #[test]
    fn vk_cmd_dispatch_plan_geometry_and_bounded_staging() {
        let caps = OhosVulkanDeviceCapabilities::synthetic();
        let budget = ResourceBudget::conservative_mobile();

        let native = plan_vk_cmd_dispatch(&caps, 64, 64, &budget).unwrap();
        assert_eq!(native.vec_load, 4);
        assert_eq!(native.group_count_x, 16); // 4096 / (64 * 4)
        assert_eq!(native.group_count_y, 1);
        assert_eq!(native.dispatch_calls, 1);
        assert_eq!(
            native.staging,
            OhosStagingPlan::OhosNativeBuffer {
                frame_bytes: 64 * 64 * 4
            }
        );

        // No OH_NativeBuffer import: a 4096x4096 frame (128 MiB row-pair work)
        // is tiled inside the 64 MiB mobile staging budget.
        let mut bounded_caps = caps.clone();
        bounded_caps.has_ohos_native_buffer_extension = false;
        let bounded = plan_vk_cmd_dispatch(&bounded_caps, 4096, 4096, &budget).unwrap();
        match bounded.staging {
            OhosStagingPlan::Bounded {
                rows_per_tile,
                tile_bytes,
                tile_count,
            } => {
                assert!(rows_per_tile > 0);
                assert_eq!(tile_bytes, 4096u64 * 4 * 2 * rows_per_tile as u64);
                assert_eq!(tile_count, 4096u32.div_ceil(rows_per_tile));
                assert_eq!(bounded.dispatch_calls, tile_count);
                assert!(tile_bytes <= budget.max_staging_bytes);
            }
            other => panic!("expected bounded staging, got {other:?}"),
        }

        // Width not divisible by four falls back to one pixel per invocation.
        let odd = plan_vk_cmd_dispatch(&caps, 65, 4, &budget).unwrap();
        assert_eq!(odd.vec_load, 1);
        assert_eq!(odd.group_count_x, (65u64 * 4).div_ceil(64) as u32);
    }

    #[test]
    fn vk_cmd_dispatch_refuses_frames_the_device_or_budget_cannot_hold() {
        let caps = OhosVulkanDeviceCapabilities::synthetic();
        let budget = ResourceBudget::conservative_mobile();

        assert_eq!(
            plan_vk_cmd_dispatch(&caps, 0, 4, &budget),
            Err("OHOS Vulkan frame shape is empty")
        );
        assert_eq!(
            plan_vk_cmd_dispatch(&caps, 4, 0, &budget),
            Err("OHOS Vulkan frame shape is empty")
        );

        let mut tiny_dim = caps.clone();
        tiny_dim.max_image_dimension = 32;
        assert_eq!(
            plan_vk_cmd_dispatch(&tiny_dim, 33, 4, &budget),
            Err("OHOS Vulkan frame exceeds max image dimension")
        );

        let mut short_range = caps.clone();
        short_range.max_storage_buffer_range = 1024;
        assert_eq!(
            plan_vk_cmd_dispatch(&short_range, 64, 64, &budget),
            Err("OHOS Vulkan frame exceeds the device storage buffer range")
        );

        let mut thin_budget = budget;
        thin_budget.max_threads_per_group = 32;
        assert_eq!(
            plan_vk_cmd_dispatch(&caps, 64, 64, &thin_budget),
            Err("OHOS Vulkan budget cannot hold the 64-invocation workgroup")
        );

        let mut no_staging = caps.clone();
        no_staging.has_ohos_native_buffer_extension = false;
        let mut tight = budget;
        tight.max_staging_bytes = 1024;
        assert_eq!(
            plan_vk_cmd_dispatch(&no_staging, 4096, 4, &tight),
            Err("OHOS bounded staging budget cannot hold one row pair")
        );
    }

    // -- Shader / ABI ------------------------------------------------------

    #[test]
    fn ohos_glsl_is_core_vulkan_and_matches_the_shared_abi() {
        let src = PIXEL_FUSION_OHOS_GLSL;
        assert!(src.contains("#version 450"));
        assert!(src.contains("layout(local_size_x = 64"));
        assert!(src.contains("#define PIXEL_FUSION_MAX_OPS 16"));
        assert!(src.contains("PixelFusionUniforms"));
        assert!(src.contains("PixelFusionOp ops[PIXEL_FUSION_MAX_OPS]"));
        assert!(src.contains("layout(std430, set = 0, binding = 0)"));
        assert!(src.contains("layout(std430, set = 0, binding = 1)"));
        assert!(src.contains("layout(std430, set = 0, binding = 2)"));
        assert!(src.contains("layout(std430, set = 0, binding = 3)"));
        assert!(src.contains("lut_blob"));
        assert!(src.contains("uniforms.op_count"));
        assert!(src.contains("uniforms.ops[i]"));
        assert!(src.contains("PF_LUT1D"));
        assert!(src.contains("PF_LUT3D"));
        assert!(src.contains("op.arg0 >= 0"));
        assert!(src.contains("op.arg1 >= 2"));
        assert!(src.contains("precise"));
        assert!(src.contains(OHOS_PIXEL_FUSION_ENTRY));
        assert!(!src.contains("stage_mask"));

        // Core Vulkan only: no GLSL extension directive, no subgroup builtin,
        // no vendor/Android external-memory symbol.
        assert!(!src.contains("#extension"));
        assert!(!src.contains("gl_Subgroup"));
        assert!(!src.contains("GL_KHR_shader_subgroup"));
        assert!(!src.contains("float16_t"));
        assert!(!src.contains("AHardwareBuffer"));
        assert!(!src.contains("VK_ANDROID"));

        assert_eq!(OHOS_PIXEL_FUSION_UNIFORMS_BYTES, 336);
        assert_eq!(OHOS_PIXEL_FUSION_OP_BYTES, 20);
        assert_eq!(OHOS_PIXEL_FUSION_MAX_OPS, 16);
        assert_eq!(OHOS_PIXEL_FUSION_OPS_OFFSET, 16);
        assert_eq!(OHOS_VK_UNIFORMS_BINDING, 0);
        assert_eq!(OHOS_VK_LUT_BLOB_BINDING, 1);
        assert_eq!(OHOS_VK_SRC_BINDING, 2);
        assert_eq!(OHOS_VK_DST_BINDING, 3);
    }

    #[test]
    fn ohos_uniform_block_layout_matches_the_cuda_twin() {
        use std::mem::{offset_of, size_of};

        // The single source of truth for the 336-byte block is the `repr(C)`
        // CUDA/HIP argument struct; the Vulkan std430 layout must agree on the
        // field offsets the shader reads.
        assert_eq!(
            size_of::<crate::cuda_backend::FusionUniforms>(),
            OHOS_PIXEL_FUSION_UNIFORMS_BYTES
        );
        assert_eq!(
            size_of::<crate::cuda_backend::FusionOp>(),
            OHOS_PIXEL_FUSION_OP_BYTES
        );
        assert_eq!(
            offset_of!(crate::cuda_backend::FusionUniforms, width),
            0
        );
        assert_eq!(
            offset_of!(crate::cuda_backend::FusionUniforms, height),
            4
        );
        assert_eq!(
            offset_of!(crate::cuda_backend::FusionUniforms, op_count),
            8
        );
        assert_eq!(
            offset_of!(crate::cuda_backend::FusionUniforms, vec_load),
            12
        );
        assert_eq!(
            offset_of!(crate::cuda_backend::FusionUniforms, ops),
            OHOS_PIXEL_FUSION_OPS_OFFSET
        );
        assert_eq!(offset_of!(crate::cuda_backend::FusionOp, kind), 0);
        assert_eq!(offset_of!(crate::cuda_backend::FusionOp, arg0), 4);
        assert_eq!(offset_of!(crate::cuda_backend::FusionOp, arg1), 8);
        assert_eq!(offset_of!(crate::cuda_backend::FusionOp, p0), 12);
        assert_eq!(offset_of!(crate::cuda_backend::FusionOp, p1), 16);
        assert_eq!(
            OHOS_PIXEL_FUSION_OPS_OFFSET + 15 * OHOS_PIXEL_FUSION_OP_BYTES + 20,
            OHOS_PIXEL_FUSION_UNIFORMS_BYTES
        );
    }

    // -- Four execution states --------------------------------------------

    fn vulkan_receipt(pixels: u64) -> OhosVulkanDispatchReceipt {
        OhosVulkanDispatchReceipt {
            backend: Backend::Vulkan,
            submitted: true,
            completed: true,
            pixel_count: pixels,
            dispatch_calls: 1,
        }
    }

    fn kirin_evidence() -> OhosKirinNpuEvidence {
        OhosKirinNpuEvidence {
            tier: OhosAiTier::CannKit,
            backend_name: "cann_kit".to_string(),
            device_id: 1,
            partition_name: "kirin-npu-0".to_string(),
            is_kirin_npu_partition: true,
            ops_on_npu: 24,
            ops_on_fallback: 0,
            model_sha256_verified: true,
            execution_completed: true,
        }
    }

    #[test]
    fn four_execution_states_stay_distinct_and_never_promote_without_evidence() {
        assert_eq!(OhosExecutionState::CpuFallback.as_str(), "cpu_fallback");
        assert_eq!(OhosExecutionState::OhosVulkanGpu.as_str(), "ohos_vulkan_gpu");
        assert_eq!(
            OhosExecutionState::MindSporeLiteOrNnrt.as_str(),
            "mindspore_lite_or_nnrt"
        );
        assert_eq!(
            OhosExecutionState::KirinCannNpuVerified.as_str(),
            "kirin_cann_npu_verified"
        );
        assert!(OhosExecutionState::CpuFallback.is_cpu_fallback());
        assert!(!OhosExecutionState::OhosVulkanGpu.is_cpu_fallback());
        assert!(OhosExecutionState::KirinCannNpuVerified.requires_npu_partition_evidence());
        assert!(!OhosExecutionState::MindSporeLiteOrNnrt.requires_npu_partition_evidence());

        let expected = 16u64;

        // A plan, an available tier or a compiled kernel is not execution.
        let planned = OhosExecutionEvidence {
            ai_tier: Some(OhosAiTier::CannKit),
            ..Default::default()
        };
        let record = classify_ohos_execution(&planned, expected);
        assert_eq!(record.state, OhosExecutionState::CpuFallback);
        assert!(record.reason.starts_with("cpu-fallback:"));

        // Vulkan only promotes on a completed submission with matching pixels.
        let mut not_submitted = vulkan_receipt(expected);
        not_submitted.submitted = false;
        let record = classify_ohos_execution(
            &OhosExecutionEvidence {
                vulkan: Some(not_submitted),
                ..Default::default()
            },
            expected,
        );
        assert_eq!(record.state, OhosExecutionState::CpuFallback);

        let record = classify_ohos_execution(
            &OhosExecutionEvidence {
                vulkan: Some(vulkan_receipt(expected)),
                ..Default::default()
            },
            expected,
        );
        assert_eq!(record.state, OhosExecutionState::OhosVulkanGpu);
        assert!(record.reason.contains("ohos-vulkan:"));

        let record = classify_ohos_execution(
            &OhosExecutionEvidence {
                vulkan: Some(vulkan_receipt(expected - 1)),
                ..Default::default()
            },
            expected,
        );
        assert_eq!(record.state, OhosExecutionState::CpuFallback);

        // MindSpore Lite / NNRt inference promotes to the AI state.
        for tier in [OhosAiTier::MindSporeLiteKit, OhosAiTier::NnRt] {
            let record = classify_ohos_execution(
                &OhosExecutionEvidence {
                    ai_tier: Some(tier),
                    ai_inference_completed: true,
                    ..Default::default()
                },
                expected,
            );
            assert_eq!(record.state, OhosExecutionState::MindSporeLiteOrNnrt);
            assert!(record.reason.contains(tier.as_str()));
        }

        // CANN inference without partition evidence stays out of the NPU state.
        let record = classify_ohos_execution(
            &OhosExecutionEvidence {
                ai_tier: Some(OhosAiTier::CannKit),
                ai_inference_completed: true,
                ..Default::default()
            },
            expected,
        );
        assert_eq!(record.state, OhosExecutionState::CpuFallback);

        // A complete, strict Kirin receipt is the only path to the NPU state.
        let record = classify_ohos_execution(
            &OhosExecutionEvidence {
                ai_tier: Some(OhosAiTier::CannKit),
                ai_inference_completed: true,
                kirin_npu: Some(kirin_evidence()),
                ..Default::default()
            },
            expected,
        );
        assert_eq!(record.state, OhosExecutionState::KirinCannNpuVerified);
        assert!(record.reason.contains("kirin-cann:kirin-npu-0"));

        // Every strict-verification failure blocks the promotion.
        let mutations: [fn(&mut OhosKirinNpuEvidence); 6] = [
            |e| e.is_kirin_npu_partition = false,
            |e| e.ops_on_npu = 0,
            |e| e.ops_on_fallback = 1,
            |e| e.model_sha256_verified = false,
            |e| e.execution_completed = false,
            |e| e.tier = OhosAiTier::NnRt,
        ];
        for mutate in mutations {
            let mut evidence = kirin_evidence();
            mutate(&mut evidence);
            let record = classify_ohos_execution(
                &OhosExecutionEvidence {
                    ai_tier: Some(OhosAiTier::CannKit),
                    ai_inference_completed: true,
                    kirin_npu: Some(evidence),
                    ..Default::default()
                },
                expected,
            );
            assert_eq!(
                record.state,
                OhosExecutionState::CpuFallback,
                "unverified Kirin evidence must not promote: {record:?}"
            );
        }

        // An invalid NPU claim must not hide a real GPU execution.
        let mut bad = kirin_evidence();
        bad.ops_on_fallback = 3;
        let record = classify_ohos_execution(
            &OhosExecutionEvidence {
                ai_tier: Some(OhosAiTier::CannKit),
                ai_inference_completed: true,
                kirin_npu: Some(bad),
                vulkan: Some(vulkan_receipt(expected)),
                ..Default::default()
            },
            expected,
        );
        assert_eq!(record.state, OhosExecutionState::OhosVulkanGpu);

        // A complete receipt with no recorded inference is still not execution.
        let record = classify_ohos_execution(
            &OhosExecutionEvidence {
                ai_tier: Some(OhosAiTier::CannKit),
                kirin_npu: Some(kirin_evidence()),
                ..Default::default()
            },
            expected,
        );
        assert_eq!(record.state, OhosExecutionState::CpuFallback);
    }

    // -- AI tier / worker isolation ---------------------------------------

    #[test]
    fn ai_tier_order_prioritizes_mindspore_then_nnrt_then_kirin_cann() {
        let mut info = OhosAiDeviceInfo::synthetic();
        assert_eq!(
            select_ohos_ai_tier(&info).unwrap().tier,
            OhosAiTier::MindSporeLiteKit
        );

        info.mindspore_lite_available = false;
        let nnrt = select_ohos_ai_tier(&info).unwrap();
        assert_eq!(nnrt.tier, OhosAiTier::NnRt);
        assert_eq!(nnrt.status, VerificationStatus::Implemented);
        assert!(OhosAiTier::NnRt.requires_dedicated_worker());

        info.nnrt_available = false;
        info.cann_kit_available = true;
        // CANN must never be selected without a supported Kirin NPU.
        assert_eq!(select_ohos_ai_tier(&info), Err("no OHOS AI tier available"));
        info.kirin_npu_supported = true;
        assert_eq!(
            select_ohos_ai_tier(&info).unwrap().tier,
            OhosAiTier::CannKit
        );
        assert!(OhosAiTier::CannKit.requires_kirin_npu());
        assert!(OhosAiTier::CannKit.is_synchronous_blocking());
        assert!(!OhosAiTier::MindSporeLiteKit.is_synchronous_blocking());
        assert_eq!(OhosAiTier::MindSporeLiteKit.priority(), 1);

        info.model_verified = false;
        assert_eq!(select_ohos_ai_tier(&info), Err("OHOS model binary not verified"));
    }

    #[test]
    fn nnrt_graph_build_and_inference_never_run_on_the_arkts_ui_thread() {
        for tier in [OhosAiTier::MindSporeLiteKit, OhosAiTier::NnRt, OhosAiTier::CannKit] {
            let plan = plan_ai_worker(tier);
            assert_eq!(plan.graph_build_thread, OhosThreadRole::NativeWorker);
            assert_eq!(plan.inference_thread, OhosThreadRole::NativeWorker);
            assert_eq!(plan.serialized, tier.requires_dedicated_worker());
            assert!(!plan.graph_build_thread.is_ui_main());
            assert!(!plan.inference_thread.is_ui_main());
        }
        assert_eq!(OhosThreadRole::ArkTsUiMain.as_str(), "arkts_ui_main");
        assert_eq!(OhosThreadRole::NativeWorker.as_str(), "native_worker");
        assert_eq!(plan_ai_worker(OhosAiTier::NnRt).max_inflight, 1);
        assert_eq!(plan_ai_worker(OhosAiTier::MindSporeLiteKit).max_inflight, 2);

        let mut worker = OhosAiWorker::new(OhosAiTier::NnRt);
        assert_eq!(worker.phase(), OhosAiWorkerPhase::Idle);
        assert_eq!(
            worker.submit_graph_build(OhosThreadRole::ArkTsUiMain),
            Err("OHOS AI work must run on a native worker, never the ArkTS/ArkUI main thread")
        );
        assert_eq!(worker.phase(), OhosAiWorkerPhase::Idle);
        assert_eq!(
            worker.complete_graph_build(),
            Err("OHOS AI worker is not building a graph")
        );

        assert!(worker.submit_graph_build(OhosThreadRole::NativeWorker).is_ok());
        assert_eq!(worker.phase(), OhosAiWorkerPhase::BuildingGraph);
        assert_eq!(
            worker.submit_graph_build(OhosThreadRole::NativeWorker),
            Err("OHOS AI worker is busy")
        );
        assert_eq!(
            worker.submit_inference(OhosThreadRole::NativeWorker),
            Err("OHOS AI graph build is still running")
        );
        assert!(worker.complete_graph_build().is_ok());

        assert_eq!(
            worker.submit_inference(OhosThreadRole::ArkTsUiMain),
            Err("OHOS AI work must run on a native worker, never the ArkTS/ArkUI main thread")
        );
        assert!(worker.submit_inference(OhosThreadRole::NativeWorker).is_ok());
        assert_eq!(
            worker.submit_inference(OhosThreadRole::NativeWorker),
            Err("OHOS AI inference is already in flight (serialized)")
        );
        assert!(worker.complete_inference().is_ok());
        assert_eq!(worker.phase(), OhosAiWorkerPhase::Idle);
        assert_eq!(
            worker.complete_inference(),
            Err("OHOS AI worker is not inferring")
        );
    }

    // -- Async queue -------------------------------------------------------

    #[test]
    fn async_queue_keeps_heavy_work_off_ui_thread() {
        let mut queue = OhosWorkQueue::new();
        let pixels = queue.enqueue(WorkKind::FusedPixels, "vulkan");
        let nnrt = queue.enqueue(WorkKind::AiInference, OhosAiTier::NnRt.as_str());
        assert_eq!(queue.pending_len(), 2);
        assert!(nnrt_worker_required(nnrt.kind, Some(OhosAiTier::NnRt)));
        assert!(!nnrt_worker_required(pixels.kind, Some(OhosAiTier::NnRt)));
        assert!(!nnrt_worker_required(
            WorkKind::AiInference,
            Some(OhosAiTier::MindSporeLiteKit)
        ));

        let started = queue.start_next().unwrap();
        assert_eq!(started.id, pixels.id);
        assert_eq!(queue.running_len(), 1);
        assert!(queue.finish(started.id));
        assert!(!queue.finish(started.id));
        assert_eq!(queue.completed(), 1);

        let nnrt_item = queue.start_next().unwrap();
        assert_eq!(nnrt_item.id, nnrt.id);
        assert_eq!(queue.pending_len(), 0);
        queue.clear();
        assert_eq!(queue.running_len(), 0);
    }

    #[test]
    fn surface_loss_abandons_queued_work_and_rejects_stale_completion() {
        let mut queue = OhosWorkQueue::new();
        let first = queue.enqueue(WorkKind::FusedPixels, "vulkan");
        queue.enqueue(WorkKind::FusedPixels, "vulkan");
        let started = queue.start_next().unwrap();
        assert_eq!(started.id, first.id);
        assert_eq!(queue.pending_len(), 1);
        assert_eq!(queue.running_len(), 1);

        assert_eq!(queue.abandon_all(), 2);
        assert_eq!(queue.pending_len(), 0);
        assert_eq!(queue.running_len(), 0);
        assert_eq!(queue.completed(), 0);
        // A completion callback that arrives after the surface is gone must not
        // be accepted as a presented frame.
        assert!(!queue.finish(started.id));
        assert_eq!(queue.abandon_all(), 0);
    }

    // -- XComponent surface lifecycle --------------------------------------

    #[test]
    fn xcomponent_destroy_releases_every_resource_once_and_rejects_stale_frames() {
        let mut surface = OhosXComponentSurface::new();
        assert_eq!(surface.state(), OhosSurfaceState::Detached);
        assert_eq!(surface.generation(), 0);
        assert_eq!(
            surface.begin_frame(),
            Err("OHOS XComponent surface is not ready")
        );
        let idle_destroy = surface.on_surface_destroyed();
        assert_eq!(idle_destroy.state, OhosSurfaceState::Detached);
        assert!(idle_destroy.released.is_empty());

        let created = surface.on_surface_created(1920, 1080, true).unwrap();
        assert_eq!(created.state, OhosSurfaceState::Ready);
        assert_eq!(created.generation, 1);
        assert!(created.released.is_empty());
        assert_eq!(surface.extent(), (1920, 1080));
        assert_eq!(
            surface.held_resources(),
            &[
                OhosSurfaceResource::SwapchainImages,
                OhosSurfaceResource::OhosNativeBufferImports,
                OhosSurfaceResource::StagingRing,
                OhosSurfaceResource::DescriptorPools,
                OhosSurfaceResource::FencesAndSemaphores,
            ]
        );
        assert_eq!(
            surface.on_surface_created(1920, 1080, true),
            Err("OHOS XComponent surface is already created")
        );

        let first = surface.begin_frame().unwrap();
        let second = surface.begin_frame().unwrap();
        assert_eq!(surface.frames_in_flight(), 2);

        let destroyed = surface.on_surface_destroyed();
        assert_eq!(destroyed.state, OhosSurfaceState::Lost);
        assert_eq!(destroyed.cancelled_frames, 2);
        assert_eq!(
            destroyed.released,
            vec![
                OhosSurfaceResource::FencesAndSemaphores,
                OhosSurfaceResource::DescriptorPools,
                OhosSurfaceResource::StagingRing,
                OhosSurfaceResource::OhosNativeBufferImports,
                OhosSurfaceResource::SwapchainImages,
            ]
        );
        assert!(surface.held_resources().is_empty());
        assert_eq!(surface.frames_in_flight(), 0);
        assert_eq!(
            surface.complete_frame(first),
            Err("OHOS XComponent frame belongs to a destroyed surface")
        );
        assert_eq!(
            surface.begin_frame(),
            Err("OHOS XComponent surface is not ready")
        );

        // Idempotent destroy: nothing is released twice.
        let again = surface.on_surface_destroyed();
        assert_eq!(again.state, OhosSurfaceState::Lost);
        assert!(again.released.is_empty());
        assert_eq!(again.cancelled_frames, 0);

        // Rebuild without OH_NativeBuffer: bounded staging ring, no import.
        let rebuilt = surface.on_surface_created(1280, 720, false).unwrap();
        assert_eq!(rebuilt.generation, 2);
        assert_eq!(surface.generation(), 2);
        assert_eq!(
            surface.held_resources(),
            &[
                OhosSurfaceResource::SwapchainImages,
                OhosSurfaceResource::StagingRing,
                OhosSurfaceResource::DescriptorPools,
                OhosSurfaceResource::FencesAndSemaphores,
            ]
        );
        assert!(!surface
            .held_resources()
            .contains(&OhosSurfaceResource::OhosNativeBufferImports));

        // Old-generation tickets can never be presented on the new surface.
        assert_eq!(
            surface.complete_frame(second),
            Err("OHOS XComponent frame generation is stale")
        );
        let fresh = surface.begin_frame().unwrap();
        assert!(surface.complete_frame(fresh).is_ok());
        assert_eq!(
            surface.complete_frame(fresh),
            Err("OHOS XComponent frame is older than the last presented frame")
        );
        assert_eq!(surface.frames_in_flight(), 0);
        assert_eq!(surface.last_presented(), fresh.sequence);
        assert_eq!(OhosSurfaceResource::StagingRing.as_str(), "staging_ring");
    }

    #[test]
    fn xcomponent_resize_invalidates_inflight_frames() {
        let mut surface = OhosXComponentSurface::new();
        surface.on_surface_created(800, 600, false).unwrap();
        let old = surface.begin_frame().unwrap();
        let changed = surface.on_surface_changed(1024, 768).unwrap();
        assert_eq!(changed.state, OhosSurfaceState::Ready);
        assert_eq!(changed.cancelled_frames, 1);
        assert_eq!(changed.generation, 2);
        assert_eq!(surface.extent(), (1024, 768));
        assert_eq!(
            surface.complete_frame(old),
            Err("OHOS XComponent frame generation is stale")
        );
        let fresh = surface.begin_frame().unwrap();
        assert!(surface.complete_frame(fresh).is_ok());

        assert_eq!(
            surface.on_surface_changed(0, 768),
            Err("OHOS XComponent surface has an empty extent")
        );
        assert_eq!(
            surface.on_surface_created(0, 0, false),
            Err("OHOS XComponent surface has an empty extent")
        );

        surface.on_surface_destroyed();
        assert_eq!(
            surface.on_surface_changed(640, 480),
            Err("OHOS XComponent surface is not ready")
        );
    }

    // -- Budget ------------------------------------------------------------

    #[test]
    fn ohos_budget_clamps_without_android_hooks() {
        let base = ResourceBudget::conservative_mobile();
        let relaxed = ohos_budget(base, false, false);
        assert_eq!(relaxed.max_vram_bytes, base.max_vram_bytes);
        let critical = ohos_budget(base, true, true);
        assert!(critical.max_vram_bytes < relaxed.max_vram_bytes);
        assert!(critical.max_staging_bytes < relaxed.max_staging_bytes);
        assert_eq!(critical.max_concurrent_dispatches, 1);
        assert_eq!(OhosAiTier::NnRt.as_str(), "nnrt");
        assert_eq!(OHOS_AI_TIER_ORDER.len(), 3);
    }
}
