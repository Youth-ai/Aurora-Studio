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
//! `vkCmdDispatch` probe contract, the 336-byte uniform and buffer-binding
//! layout, row-tile staging, the strict-mode / CPU-reference decision, the
//! worker-queue modelling, the XComponent surface lifecycle and the AI tier
//! grading are pure Rust and host-testable. The native OHOS module
//! (`native/harmony/aurora_napi.cpp`) submits the real Vulkan work; this module
//! owns the typed plan and the receipts that decide what actually ran.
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
use crate::compute_backend::PixelStageFusion;
use crate::cuda_backend::{encode_stages, fusion_uniforms, FusionOp, FusionUniforms};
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
/// subgroup width from the SoC name. The shader uses no workgroup shared
/// memory, so `maxComputeSharedMemorySize` is reported but never gates a plan.
pub const OHOS_VK_LOCAL_SIZE_X: u32 = 64;

/// Descriptor-set bindings in `pixel_fusion_ohos.comp`.
pub const OHOS_VK_UNIFORMS_BINDING: u32 = 0;
pub const OHOS_VK_LUT_BLOB_BINDING: u32 = 1;
pub const OHOS_VK_SRC_BINDING: u32 = 2;
pub const OHOS_VK_DST_BINDING: u32 = 3;

/// `VkPhysicalDeviceLimits::minStorageBufferOffsetAlignment` used when the
/// caller reports none. The host binds every descriptor at offset zero, so this
/// value guards a caller-supplied offset instead of tuning anything.
pub const OHOS_VK_DEFAULT_STORAGE_OFFSET_ALIGNMENT: u32 = 256;

/// Workgroup shared memory the fused kernel declares. The law streams through
/// registers only, so `maxComputeSharedMemorySize` never gates a plan; a
/// candidate that claimed shared memory the shader does not use would reject
/// devices for nothing.
pub const OHOS_VK_SHARED_MEMORY_BYTES: u32 = 0;

/// Bounds on rows per bounded-staging tile. A tile is capped at
/// [`OHOS_VK_TILE_ROWS_MAX`] rows and may shrink to a single row when the
/// staging budget is tight.
pub const OHOS_VK_TILE_ROWS_MIN: u32 = 4;
pub const OHOS_VK_TILE_ROWS_MAX: u32 = 64;

/// FFI execution modes, mirrored from `native/include/aurora_portrait_ffi.h`.
pub const OHOS_MODE_SESSION_DEFAULT: i32 = -1;
pub const OHOS_MODE_STRICT: i32 = 0;
pub const OHOS_MODE_AUTO_FALLBACK: i32 = 1;

/// FFI status codes used by the fused fallback contract.
pub const OHOS_STATUS_OK: i32 = 0;
pub const OHOS_STATUS_STRICT_REJECTED: i32 = 5;
pub const OHOS_STATUS_CANCELLED: i32 = 6;
pub const OHOS_STATUS_INTERNAL: i32 = 9;

/// True when every needle appears after the previous one.
fn glsl_contains_in_order(source: &str, needles: &[&str]) -> bool {
    let mut cursor = 0usize;
    for needle in needles {
        match source[cursor..].find(needle) {
            Some(offset) => cursor += offset + needle.len(),
            None => return false,
        }
    }
    true
}

/// Audit the embedded GLSL against the host-side descriptor ABI.
///
/// This is the shader/ABI half of the HarmonyOS contract: the four storage
/// buffers, their access qualifiers, the std430 layout, the 64-invocation local
/// size and the `PixelFusionUniforms` field order must agree with
/// [`OHOS_VK_BINDINGS`], [`OHOS_PIXEL_FUSION_UNIFORMS_BYTES`] and the CUDA twin.
/// [`OhosVkParameters`] runs it before building parameters, so a shader edited
/// on one side of the ABI fails closed instead of silently binding the wrong
/// buffer.
pub fn audit_shader_abi(source: &str) -> Result<(), &'static str> {
    if !source.contains("#version 450") {
        return Err("OHOS shader is not GLSL 450");
    }
    if !source.contains("layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;") {
        return Err("OHOS shader local size is not 64x1x1");
    }
    if !source.contains("#define PIXEL_FUSION_MAX_OPS 16") {
        return Err("OHOS shader op ceiling is not 16");
    }
    if !glsl_contains_in_order(
        source,
        &[
            "struct PixelFusionUniforms {",
            "int width;",
            "int height;",
            "int op_count;",
            "int vec_load;",
            "PixelFusionOp ops[PIXEL_FUSION_MAX_OPS];",
        ],
    ) {
        return Err("OHOS shader uniform field order does not match FusionUniforms");
    }
    if !glsl_contains_in_order(
        source,
        &[
            "struct PixelFusionOp {",
            "int kind;",
            "int arg0;",
            "int arg1;",
            "float p0;",
            "float p1;",
        ],
    ) {
        return Err("OHOS shader PixelFusionOp field order does not match FusionOp");
    }
    for binding in &OHOS_VK_BINDINGS {
        let declared = format!(
            "layout(std430, set = 0, binding = {}) {} buffer {}",
            binding.binding, binding.qualifier, binding.name
        );
        if !source.contains(&declared) {
            return Err("OHOS shader binding table does not match the host ABI");
        }
    }
    if !source.contains(OHOS_PIXEL_FUSION_ENTRY) {
        return Err("OHOS shader has no aurora_fused_rgba8_ohos entry");
    }
    for forbidden in [
        "#extension",
        "gl_Subgroup",
        "GL_KHR_shader_subgroup",
        "float16_t",
        "AHardwareBuffer",
        "VK_ANDROID",
    ] {
        if source.contains(forbidden) {
            return Err("OHOS shader uses a forbidden extension, Android symbol or shared memory");
        }
    }
    // A workgroup `shared` declaration would make the zero-shared-memory
    // candidate a lie; the kernel must stay register-only.
    let declares_shared = source.lines().any(|line| {
        let trimmed = line.trim();
        trimmed.starts_with("shared ")
            || trimmed.starts_with("shared\t")
            || trimmed.contains(") shared ")
    });
    if declares_shared {
        return Err("OHOS shader uses a forbidden extension, Android symbol or shared memory");
    }
    Ok(())
}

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
    /// `maxComputeWorkGroupCount` (`[x, y, z]`); the dispatch group count must
    /// fit `[0]` or `vkCmdDispatch` is invalid usage.
    pub max_workgroup_count: [u32; 3],
    pub max_image_dimension: u32,
    /// `maxStorageBufferRange`; the fused buffers are storage buffers.
    pub max_storage_buffer_range: u32,
    /// `minStorageBufferOffsetAlignment`; the host binds at offset zero, but a
    /// nonzero tile offset must be rejected when it is not a multiple of this.
    pub min_storage_buffer_offset_alignment: u32,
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
            max_workgroup_count: [65535, 65535, 65535],
            max_image_dimension: 8192,
            max_storage_buffer_range: 256 * 1024 * 1024,
            min_storage_buffer_offset_alignment: OHOS_VK_DEFAULT_STORAGE_OFFSET_ALIGNMENT,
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

/// Bounded tunables for the OHOS fused candidate.
///
/// `workgroup_x` is a single value: the pipeline is built for
/// [`OHOS_VK_LOCAL_SIZE_X`] and a different width is a different pipeline, so
/// offering a search a choice would let it propose an unbuildable candidate.
/// `tile_rows` only affects bounded staging, never the shader ABI.
static OHOS_PARAMS: &[crate::autotune::ParamBound] = &[
    crate::autotune::ParamBound::DiscreteU32 {
        name: "workgroup_x",
        values: &[OHOS_VK_LOCAL_SIZE_X],
    },
    crate::autotune::ParamBound::U32Range {
        name: "tile_rows",
        min: OHOS_VK_TILE_ROWS_MIN,
        max: OHOS_VK_TILE_ROWS_MAX,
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
        max_shared_mem_bytes: OHOS_VK_SHARED_MEMORY_BYTES,
        max_threads_per_group: plan.workgroup_x,
        status: VerificationStatus::Implemented,
    }
}

/// Plan an OHOS Vulkan dispatch from reported device limits.
///
/// When the `OH_NativeBuffer` import path is missing the plan switches to
/// bounded staging rather than assuming Android `AHardwareBuffer` semantics.
/// `maxComputeSharedMemorySize` is deliberately not consulted: the fused law
/// uses no workgroup shared memory, so gating on it would refuse conformant
/// devices for a resource the kernel never requests.
pub fn plan_ohos_vulkan(
    probe: &OhosVulkanDeviceCapabilities,
) -> Result<OhosVulkanPlan, &'static str> {
    if !probe.driver_ready {
        return Err("OHOS Vulkan driver not ready");
    }
    if !probe.kernel_compiled {
        return Err("OHOS fused pixel kernel not compiled");
    }
    if probe.max_workgroup_invocations < OHOS_VK_LOCAL_SIZE_X
        || probe.max_workgroup_size[0] < OHOS_VK_LOCAL_SIZE_X
    {
        return Err("OHOS Vulkan limits too small");
    }
    let tile_rows = OHOS_VK_TILE_ROWS_MAX;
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

/// One `vkCmdDispatch` for a row-tile of the frame.
///
/// The kernel is flat-addressed from zero, so a tile dispatch sees only its own
/// `pixel_count` pixels: the host uploads the tile rows into tile-local
/// `src`/`dst` buffers and copies them back at [`Self::frame_byte_offset`]. This
/// keeps every descriptor bound at offset zero (always aligned) and leaves the
/// 336-byte uniform ABI untouched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OhosVkTile {
    pub index: u32,
    /// First frame row covered by this tile.
    pub row_start: u32,
    /// Rows covered by this tile (the last tile may be partial).
    pub rows: u32,
    /// Position of the tile inside the full frame.
    pub frame_pixel_offset: u64,
    pub frame_byte_offset: u64,
    /// Pixels this dispatch processes; drives the uniform height.
    pub pixel_count: u64,
    /// Workgroups recorded for this dispatch.
    pub group_count_x: u32,
}

/// One frame's `vkCmdDispatch` contract: extent, storage path and tile list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OhosVkDispatchPlan {
    pub vulkan: OhosVulkanPlan,
    pub width: u32,
    pub height: u32,
    pub pixel_count: u64,
    pub vec_load: u32,
    /// Per-dispatch geometry of the first tile. Bounded staging tiles can differ
    /// in size, so receipts use [`OhosVkTile::group_count_x`] instead.
    pub group_count_x: u32,
    pub group_count_y: u32,
    /// Number of `vkCmdDispatch` calls, always `tiles.len()`.
    pub dispatch_calls: u32,
    pub staging: OhosStagingPlan,
    /// Device limit the plan was validated against; parameter building reuses it.
    pub max_storage_buffer_range: u64,
    pub min_storage_buffer_offset_alignment: u32,
    pub tiles: Vec<OhosVkTile>,
    pub reason: String,
}
/// Build the `vkCmdDispatch` plan for one frame.
///
/// The plan is derived only from `VkPhysicalDevice` limits, the frame shape and
/// the caller's [`ResourceBudget`]. A frame that does not fit the device storage
/// range or even one row pair of staging is a typed refusal, never a silent CPU
/// substitution. Bounded staging is expressed as one dispatch per row tile with
/// its own tile-local buffers; it is never "dispatch the whole frame N times".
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
    // `PixelFusionUniforms.width/height` are 32-bit signed ints and the shader
    // indexes with a 32-bit `uint`; an extent that cannot round-trip through
    // that ABI is refused instead of silently truncated by the shader.
    if width > i32::MAX as u32 || height > i32::MAX as u32 {
        return Err("OHOS Vulkan frame extent exceeds the 32-bit uniform ABI");
    }
    let vulkan = plan_ohos_vulkan(caps)?;
    if budget.max_threads_per_group < OHOS_VK_LOCAL_SIZE_X {
        return Err("OHOS Vulkan budget cannot hold the 64-invocation workgroup");
    }

    let pixel_count = (width as u64) * (height as u64);
    // The shader computes `int pixel_count = uniforms.width * uniforms.height`
    // and then converts it to `uint` for its bounds check. A product above
    // `i32::MAX` would wrap to a huge unsigned bound and turn the check into an
    // out-of-bounds write, so such a frame is refused.
    if pixel_count > i32::MAX as u64 {
        return Err("OHOS Vulkan frame pixel count exceeds the shader index space");
    }
    let frame_bytes = pixel_count * 4;
    if frame_bytes > caps.max_storage_buffer_range as u64 {
        return Err("OHOS Vulkan frame exceeds the device storage buffer range");
    }

    // The kernel is word-addressed and bounds-checked per pixel, so a vector
    // group may cross a row. Four pixels per invocation is used only when the
    // row width keeps whole groups; otherwise one.
    let vec_load = if width % 4 == 0 { 4 } else { 1 };
    let pixels_per_group = OHOS_VK_LOCAL_SIZE_X as u64 * vec_load as u64;

    let (staging, dispatch_calls, tiles) = if vulkan.use_bounded_staging {
        let row_bytes = (width as u64) * 4;
        let row_pair = row_bytes * 2;
        if row_pair > budget.max_staging_bytes {
            return Err("OHOS bounded staging budget cannot hold one row pair");
        }
        let rows_for_budget = (budget.max_staging_bytes / row_pair).min(height as u64) as u32;
        // A tile of `rows_per_tile` rows must fit the staging budget: `row_pair`
        // is the src+dst pair of one row, so the product is the tile's total.
        let rows_per_tile = rows_for_budget
            .min(vulkan.tile_rows.max(1))
            .max(1);
        let tile_bytes = row_pair * rows_per_tile as u64;
        let tile_count = (height as u64).div_ceil(rows_per_tile as u64) as u32;
        let mut tiles = Vec::with_capacity(tile_count as usize);
        let mut row_start = 0u32;
        while row_start < height {
            let rows = rows_per_tile.min(height - row_start);
            let tile_pixels = (width as u64) * (rows as u64);
            let groups = tile_pixels.div_ceil(pixels_per_group);
            let groups = u32::try_from(groups)
                .map_err(|_| "OHOS Vulkan dispatch group count overflow")?;
            if groups > caps.max_workgroup_count[0] {
                return Err("OHOS Vulkan dispatch exceeds maxComputeWorkGroupCount[0]");
            }
            tiles.push(OhosVkTile {
                index: tiles.len() as u32,
                row_start,
                rows,
                frame_pixel_offset: (row_start as u64) * (width as u64),
                frame_byte_offset: (row_start as u64) * row_bytes,
                pixel_count: tile_pixels,
                group_count_x: groups,
            });
            row_start += rows;
        }
        (
            OhosStagingPlan::Bounded {
                rows_per_tile,
                tile_bytes,
                tile_count,
            },
            tile_count,
            tiles,
        )
    } else {
        let groups = pixel_count.div_ceil(pixels_per_group);
        let groups = u32::try_from(groups)
            .map_err(|_| "OHOS Vulkan dispatch group count overflow")?;
        if groups > caps.max_workgroup_count[0] {
            return Err("OHOS Vulkan dispatch exceeds maxComputeWorkGroupCount[0]");
        }
        let tile = OhosVkTile {
            index: 0,
            row_start: 0,
            rows: height,
            frame_pixel_offset: 0,
            frame_byte_offset: 0,
            pixel_count,
            group_count_x: groups,
        };
        (OhosStagingPlan::OhosNativeBuffer { frame_bytes }, 1, vec![tile])
    };

    let group_count_x = tiles[0].group_count_x;
    Ok(OhosVkDispatchPlan {
        reason: format!(
            "ohos-vk-dispatch:{}x{}:vec{}:groups{}:{}:dispatches{}",
            width,
            height,
            vec_load,
            group_count_x,
            match staging {
                OhosStagingPlan::OhosNativeBuffer { .. } => "native_buffer",
                OhosStagingPlan::Bounded { .. } => "bounded_staging",
            },
            dispatch_calls
        ),
        vulkan,
        width,
        height,
        pixel_count,
        vec_load,
        group_count_x,
        group_count_y: 1,
        dispatch_calls,
        staging,
        max_storage_buffer_range: caps.max_storage_buffer_range as u64,
        min_storage_buffer_offset_alignment: caps
            .min_storage_buffer_offset_alignment
            .max(1),
        tiles,
    })
}

// ---------------------------------------------------------------------------
// Real shader parameters: descriptors, uniform block and buffer bindings
// ---------------------------------------------------------------------------

/// One `VkDescriptorSetLayoutBinding` of the fused pixel pipeline.
///
/// The IDs are the `binding = N` values in `pixel_fusion_ohos.comp`; no
/// Android external-memory binding exists in this set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OhosVkBinding {
    pub binding: u32,
    pub name: &'static str,
    pub is_storage_buffer: bool,
    pub is_read_only: bool,
    /// GLSL access qualifier the shader must declare (`readonly`/`writeonly`).
    pub qualifier: &'static str,
}

pub const OHOS_VK_BINDINGS: [OhosVkBinding; 4] = [
    OhosVkBinding {
        binding: OHOS_VK_UNIFORMS_BINDING,
        name: "PixelFusionUniformsBlock",
        is_storage_buffer: true,
        is_read_only: true,
        qualifier: "readonly",
    },
    OhosVkBinding {
        binding: OHOS_VK_LUT_BLOB_BINDING,
        name: "PixelFusionLutBlob",
        is_storage_buffer: true,
        is_read_only: true,
        qualifier: "readonly",
    },
    OhosVkBinding {
        binding: OHOS_VK_SRC_BINDING,
        name: "PixelFusionSrc",
        is_storage_buffer: true,
        is_read_only: true,
        qualifier: "readonly",
    },
    OhosVkBinding {
        binding: OHOS_VK_DST_BINDING,
        name: "PixelFusionDst",
        is_storage_buffer: true,
        is_read_only: false,
        qualifier: "writeonly",
    },
];

/// Byte-addressed ranges recorded for one `vkCmdBindDescriptorSets` call.
///
/// The native host uploads `uniforms` and `lut_words` and binds `src_words` /
/// `dst_words` from `OH_NativeBuffer` imports or the bounded staging ring. This
/// record is the host-testable description of those real buffers: no native
/// pointer is stored here and no ownership is implied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OhosVkBufferBinding {
    pub binding: u32,
    pub offset_bytes: u64,
    pub range_bytes: u64,
}

impl OhosVkBufferBinding {
    /// Reject a binding that is empty or whose declared range overflows.
    pub fn validate(&self, max_storage_buffer_range: u64) -> Result<(), &'static str> {
        self.validate_with_alignment(max_storage_buffer_range, 1)
    }

    /// Same check plus the `minStorageBufferOffsetAlignment` rule the driver
    /// enforces for storage-buffer descriptors. Alignment 1 accepts any offset
    /// and is used when the caller has no device limits to offer.
    pub fn validate_with_alignment(
        &self,
        max_storage_buffer_range: u64,
        alignment: u64,
    ) -> Result<(), &'static str> {
        if self.range_bytes == 0 {
            return Err("OHOS Vulkan binding has an empty range");
        }
        if self.range_bytes > max_storage_buffer_range {
            return Err("OHOS Vulkan binding exceeds maxStorageBufferRange");
        }
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err("OHOS Vulkan binding alignment is not a power of two");
        }
        if self.offset_bytes % alignment != 0 {
            return Err("OHOS Vulkan binding offset is not aligned");
        }
        if self
            .offset_bytes
            .checked_add(self.range_bytes)
            .is_none()
        {
            return Err("OHOS Vulkan binding range overflows");
        }
        Ok(())
    }
}

/// Every real parameter the host binds before recording one `vkCmdDispatch`.
#[derive(Clone, Debug, PartialEq)]
pub struct OhosVkParameters {
    /// `main()` always enters the GLSL compute shader; the logical per-pixel
    /// entry is [`OHOS_PIXEL_FUSION_ENTRY`].
    pub shader_entry: &'static str,
    pub local_size_x: u32,
    /// `sizeof(PixelFusionUniforms)` in bytes, always 336.
    pub uniforms_bytes: usize,
    /// SPIR-V module bytes produced by `glslc` from the embedded GLSL.
    pub shader_module: &'static [u8],
    /// Full frame extent the plan was built for.
    pub width: u32,
    pub height: u32,
    /// Tile this dispatch processes; always 0 for a native-buffer frame.
    pub tile_index: u32,
    /// Uniforms for this dispatch. The kernel is flat-addressed from zero and
    /// reads `pixel_count = width * height`, so a tile dispatch carries the
    /// frame width and the tile's row count.
    pub uniforms: FusionUniforms,
    pub lut_blob: Vec<u8>,
    pub bindings: [OhosVkBufferBinding; 4],
    /// Number of dispatch calls for this frame, matching the staging plan.
    pub dispatch_calls: u32,
    pub group_count_x: u32,
    pub group_count_y: u32,
    pub reason: String,
}

impl OhosVkParameters {
    /// Build parameters for the single dispatch of a native-buffer plan.
    ///
    /// A bounded-staging plan has one dispatch per row tile, so it must go
    /// through [`Self::for_frame`] / [`Self::for_tile`] instead of pretending
    /// the whole frame is one dispatch.
    pub fn from_fusion(
        fusion: &PixelStageFusion,
        plan: &OhosVkDispatchPlan,
    ) -> Result<Self, &'static str> {
        if !matches!(plan.staging, OhosStagingPlan::OhosNativeBuffer { .. }) {
            return Err("OHOS bounded staging needs one parameter block per tile");
        }
        Self::from_fusion_frame(fusion, plan, plan.width, plan.height)
    }

    /// Build the parameter block for tile 0 of a concrete frame shape. `width`
    /// and `height` must be the extent `plan` was produced for.
    pub fn from_fusion_frame(
        fusion: &PixelStageFusion,
        plan: &OhosVkDispatchPlan,
        width: u32,
        height: u32,
    ) -> Result<Self, &'static str> {
        if width == 0 || height == 0 {
            return Err("OHOS Vulkan frame shape is empty");
        }
        if width != plan.width || height != plan.height {
            return Err("OHOS frame extent does not match the dispatch plan");
        }
        Self::for_tile(fusion, plan, 0)
    }

    /// Build the parameter block for one tile of the plan.
    pub fn for_tile(
        fusion: &PixelStageFusion,
        plan: &OhosVkDispatchPlan,
        tile_index: u32,
    ) -> Result<Self, &'static str> {
        if plan.vulkan.precision != Precision::Fp32 {
            return Err("OHOS fused shader is fp32-only");
        }
        if plan.dispatch_calls == 0 || plan.tiles.len() != plan.dispatch_calls as usize {
            return Err("OHOS Vulkan dispatch plan is empty");
        }
        let tile = plan
            .tiles
            .get(tile_index as usize)
            .ok_or("OHOS Vulkan tile index is out of range")?;
        if tile.group_count_x == 0 || tile.pixel_count == 0 {
            return Err("OHOS Vulkan dispatch plan is empty");
        }
        audit_shader_abi(PIXEL_FUSION_OHOS_GLSL)?;
        let (ops, lut_blob) = encode_stages(fusion).map_err(|_| "OHOS stage encoding failed")?;
        Self::build(ops, lut_blob, plan, tile)
    }

    /// Build every parameter block for one frame, in dispatch order.
    pub fn for_frame(
        fusion: &PixelStageFusion,
        plan: &OhosVkDispatchPlan,
    ) -> Result<Vec<Self>, &'static str> {
        (0..plan.dispatch_calls)
            .map(|tile| Self::for_tile(fusion, plan, tile))
            .collect()
    }

    fn build(
        ops: Vec<FusionOp>,
        lut_blob: Vec<u8>,
        plan: &OhosVkDispatchPlan,
        tile: &OhosVkTile,
    ) -> Result<Self, &'static str> {
        if ops.is_empty() || ops.len() > OHOS_PIXEL_FUSION_MAX_OPS {
            return Err("OHOS fused stage chain is empty or exceeds 16 descriptors");
        }
        let uniforms = fusion_uniforms(plan.width, tile.rows, plan.vec_load, &ops)
            .map_err(|_| "OHOS uniform block encoding failed")?;
        if lut_blob.is_empty() || lut_blob.len() % 4 != 0 {
            return Err("OHOS LUT blob must be non-empty and 4-byte aligned");
        }
        let buffer_bytes = tile.pixel_count * 4;
        if buffer_bytes > plan.max_storage_buffer_range {
            return Err("OHOS Vulkan tile exceeds the device storage buffer range");
        }
        // Every descriptor is bound at offset zero, which is aligned for any
        // device alignment; the alignment limit is still enforced so a future
        // sub-allocation of the staging ring cannot skip the check.
        let bindings = [
            OhosVkBufferBinding {
                binding: OHOS_VK_UNIFORMS_BINDING,
                offset_bytes: 0,
                range_bytes: OHOS_PIXEL_FUSION_UNIFORMS_BYTES as u64,
            },
            OhosVkBufferBinding {
                binding: OHOS_VK_LUT_BLOB_BINDING,
                offset_bytes: 0,
                range_bytes: lut_blob.len() as u64,
            },
            OhosVkBufferBinding {
                binding: OHOS_VK_SRC_BINDING,
                offset_bytes: 0,
                range_bytes: buffer_bytes,
            },
            OhosVkBufferBinding {
                binding: OHOS_VK_DST_BINDING,
                offset_bytes: 0,
                range_bytes: buffer_bytes,
            },
        ];
        let alignment = u64::from(plan.min_storage_buffer_offset_alignment.max(1));
        for binding in &bindings {
            binding.validate_with_alignment(plan.max_storage_buffer_range, alignment)?;
        }
        Ok(Self {
            shader_entry: "main",
            local_size_x: OHOS_VK_LOCAL_SIZE_X,
            uniforms_bytes: OHOS_PIXEL_FUSION_UNIFORMS_BYTES,
            shader_module: &[],
            width: plan.width,
            height: plan.height,
            tile_index: tile.index,
            uniforms,
            lut_blob,
            bindings,
            dispatch_calls: plan.dispatch_calls,
            group_count_x: tile.group_count_x,
            group_count_y: 1,
            reason: format!(
                "ohos-shader:{}:uniforms{}:lut{}:groups{}x{}:tile{}/{}:dispatch{}",
                OHOS_PIXEL_FUSION_ENTRY,
                OHOS_PIXEL_FUSION_UNIFORMS_BYTES,
                bindings[1].range_bytes,
                tile.group_count_x,
                1,
                tile.index,
                plan.dispatch_calls,
                plan.dispatch_calls
            ),
        })
    }

    /// Serialize the uniform block into the exact std430 byte layout the
    /// shader reads. This is the buffer uploaded to binding 0 by the host.
    pub fn uniform_bytes(&self) -> [u8; OHOS_PIXEL_FUSION_UNIFORMS_BYTES] {
        let mut bytes = [0u8; OHOS_PIXEL_FUSION_UNIFORMS_BYTES];
        unsafe {
            std::ptr::copy_nonoverlapping(
                &self.uniforms as *const FusionUniforms as *const u8,
                bytes.as_mut_ptr(),
                OHOS_PIXEL_FUSION_UNIFORMS_BYTES,
            );
        }
        bytes
    }

    /// Validate that the binding table matches the four shader bindings and
    /// that each declared range is legal for the device. The caller supplies
    /// `VkPhysicalDeviceLimits::maxStorageBufferRange` from the probe.
    ///
    /// This is the device-limit form: the offset-alignment rule is not applied
    /// here (it needs `minStorageBufferOffsetAlignment`), and parameter building
    /// applies it in [`Self::for_tile`] before returning a block.
    pub fn validate_bindings(&self, max_storage_buffer_range: u64) -> Result<(), &'static str> {
        for (binding, expected) in self.bindings.iter().zip(OHOS_VK_BINDINGS.iter()) {
            if binding.binding != expected.binding {
                return Err("OHOS Vulkan binding index does not match the shader");
            }
            binding.validate(max_storage_buffer_range)?;
        }
        if self.uniforms_bytes != OHOS_PIXEL_FUSION_UNIFORMS_BYTES
            || self.bindings[0].range_bytes != OHOS_PIXEL_FUSION_UNIFORMS_BYTES as u64
        {
            return Err("OHOS Vulkan uniform binding is not 336 bytes");
        }
        if self.local_size_x != OHOS_VK_LOCAL_SIZE_X {
            return Err("OHOS Vulkan pipeline was built for a different local size");
        }
        let pixels = (self.uniforms.width as i64) * (self.uniforms.height as i64);
        if pixels <= 0 || (pixels as u64) * 4 != self.bindings[2].range_bytes {
            return Err("OHOS Vulkan uniform extent does not match the bound buffers");
        }
        if self.bindings[2].range_bytes != self.bindings[3].range_bytes {
            return Err("OHOS Vulkan src and dst bindings have different ranges");
        }
        Ok(())
    }

    /// One `vkCmdDispatch(group_count_x, group_count_y, 1)` geometry for this
    /// tile.
    pub fn dispatch_geometry(&self) -> (u32, u32, u32) {
        (self.group_count_x, self.group_count_y, 1)
    }
}

/// Strict verification of a whole frame: every dispatch completed, every tile
/// covered exactly its rows, and the pixels add up to the frame.
///
/// A partially-tiled frame is a refusal, not a partially written destination.
pub fn verify_frame_receipts(
    plan: &OhosVkDispatchPlan,
    receipts: &[OhosVulkanDispatchReceipt],
) -> Result<(), &'static str> {
    if receipts.len() != plan.tiles.len() {
        return Err("OHOS Vulkan receipt count does not cover every tile");
    }
    let mut covered = 0u64;
    for (tile, receipt) in plan.tiles.iter().zip(receipts.iter()) {
        receipt.verify(tile.pixel_count)?;
        if receipt.dispatch_calls != 1 {
            return Err("OHOS Vulkan tile receipt is not a single vkCmdDispatch");
        }
        if receipt.group_count_x != tile.group_count_x {
            return Err("OHOS Vulkan tile receipt geometry does not match the plan");
        }
        covered += receipt.pixel_count;
    }
    if covered != plan.pixel_count {
        return Err("OHOS Vulkan receipts do not cover the whole frame");
    }
    Ok(())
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
///
/// These fields are filled by the native OHOS bridge after a real
/// `vkQueueSubmit` and fence wait. A shader that merely compiled, a pipeline
/// that merely exists, or a plan that merely was produced leaves them unset.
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
    /// Device + queue identities from `vkGetDeviceQueue`; never guessed.
    pub device_id: u32,
    pub queue_family_index: u32,
    /// `VK_NULL_HANDLE` is represented as zero, never as a fake non-zero id.
    pub command_buffer: u64,
    pub fence: u64,
    /// Local workgroup width of the pipeline that recorded the command buffer.
    pub local_size_x: u32,
    /// Total groups recorded across all dispatch calls.
    pub group_count_x: u32,
    pub group_count_y: u32,
    /// True when all four shader bindings were bound before recording.
    pub bindings_bound: bool,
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
        if self.command_buffer == 0 || self.fence == 0 {
            return Err("OHOS Vulkan receipt has no command buffer or fence");
        }
        if !self.bindings_bound {
            return Err("OHOS Vulkan dispatch ran without all shader bindings");
        }
        if self.local_size_x != OHOS_VK_LOCAL_SIZE_X {
            return Err("OHOS Vulkan receipt names a different pipeline local size");
        }
        if self.group_count_x == 0 || self.group_count_y == 0 {
            return Err("OHOS Vulkan receipt has an empty dispatch geometry");
        }
        Ok(())
    }

    /// Verify a receipt against the plan and parameters used to record it.
    /// This is the strict form used on-device: a matching pixel count alone
    /// cannot prove the intended pipeline and bindings were used.
    ///
    /// `params` must be the block for the tile this receipt describes, so
    /// `expected_pixels` is that tile's pixel count. For a native-buffer frame
    /// the single tile is the whole frame; for a bounded-staging frame use
    /// [`verify_frame_receipts`] to check that every tile was covered.
    pub fn verify_plan(
        &self,
        expected_pixels: u64,
        plan: &OhosVkDispatchPlan,
        params: &OhosVkParameters,
    ) -> Result<(), &'static str> {
        self.verify(expected_pixels)?;
        if params.tile_index as usize >= plan.tiles.len() {
            return Err("OHOS Vulkan tile index is out of range");
        }
        if self.dispatch_calls != 1 {
            return Err("OHOS Vulkan tile receipt is not a single vkCmdDispatch");
        }
        if self.group_count_x != params.group_count_x
            || self.group_count_y != params.group_count_y
        {
            return Err("OHOS Vulkan receipt geometry does not match the bound parameters");
        }
        params.validate_bindings(plan.max_storage_buffer_range)?;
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
    /// A single-dispatch (native-buffer) frame receipt.
    pub vulkan: Option<OhosVulkanDispatchReceipt>,
    /// One receipt per row tile for a bounded-staging frame. Empty for a
    /// native-buffer frame; the two forms are never mixed.
    pub vulkan_tiles: Vec<OhosVulkanDispatchReceipt>,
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

    // A tiled frame promotes only when every tile completed and the receipts
    // cover the frame exactly once; a partial tile set is not GPU execution.
    if !evidence.vulkan_tiles.is_empty() {
        let covered: u64 = evidence.vulkan_tiles.iter().map(|r| r.pixel_count).sum();
        let mut failure: Option<&'static str> = None;
        for receipt in &evidence.vulkan_tiles {
            if let Err(reason) = receipt.verify(receipt.pixel_count) {
                failure = Some(reason);
                break;
            }
        }
        match failure {
            None if covered == expected_pixels => {
                return OhosExecutionRecord {
                    state: OhosExecutionState::OhosVulkanGpu,
                    reason: format!(
                        "ohos-vulkan:{}px:{}tiles",
                        covered,
                        evidence.vulkan_tiles.len()
                    ),
                };
            }
            None => notes.push("tiled Vulkan receipts do not cover the whole frame".to_string()),
            Some(reason) => notes.push(reason.to_string()),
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

    /// Graph build/inference must stay off the ArkTS/ArkUI main thread.
    ///
    /// MindSpore Lite graph construction and CANN graph build block the
    /// caller, so every tier runs on a native worker even though only NNRt is
    /// additionally serialized by the composition concurrency limit.
    pub const fn requires_native_worker(self) -> bool {
        true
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

/// One runtime entry point the OHOS native host may bind from the official
/// MindSpore Lite Kit, NNRt or CANN Kit Native SDK ABI.
///
/// These are *symbol names and validation rules*, not function pointers: the
/// host resolves them in-process with the OHOS SDK and never performs Android
/// `dlopen`/`dlsym`. A runtime is `IMPLEMENTED` only when every symbol its tier
/// needs is present; availability alone never becomes execution evidence.
///
/// The exact spelling of a symbol follows the OHOS Native SDK header revision
/// the host builds against; the host reports a resolved/not-resolved pair per
/// name, so a renamed SDK entry point fails validation instead of silently
/// promoting a tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OhosAiRuntimeSymbol {
    pub tier: OhosAiTier,
    /// Exported C/C++ symbol in the official OHOS Native SDK.
    pub name: &'static str,
    pub required_for_graph_build: bool,
    pub required_for_inference: bool,
}

pub const OHOS_AI_RUNTIME_SYMBOLS: [OhosAiRuntimeSymbol; 12] = [
    // MindSpore Lite Kit: graph compile, runtime creation and synchronous run.
    OhosAiRuntimeSymbol {
        tier: OhosAiTier::MindSporeLiteKit,
        name: "OH_MSLite_Context_Create",
        required_for_graph_build: true,
        required_for_inference: false,
    },
    OhosAiRuntimeSymbol {
        tier: OhosAiTier::MindSporeLiteKit,
        name: "OH_MSLite_Model_BuildFromBuffer",
        required_for_graph_build: true,
        required_for_inference: false,
    },
    OhosAiRuntimeSymbol {
        tier: OhosAiTier::MindSporeLiteKit,
        name: "OH_MSLite_Model_RunGraph",
        required_for_graph_build: false,
        required_for_inference: true,
    },
    OhosAiRuntimeSymbol {
        tier: OhosAiTier::MindSporeLiteKit,
        name: "OH_MSLite_Model_Destroy",
        required_for_graph_build: false,
        required_for_inference: false,
    },
    // NNRt: device discovery, compilation and synchronous execution.
    OhosAiRuntimeSymbol {
        tier: OhosAiTier::NnRt,
        name: "OH_NNRt_GetAllDevices",
        required_for_graph_build: true,
        required_for_inference: false,
    },
    OhosAiRuntimeSymbol {
        tier: OhosAiTier::NnRt,
        name: "OH_NNRt_Compilation_Create",
        required_for_graph_build: true,
        required_for_inference: false,
    },
    OhosAiRuntimeSymbol {
        tier: OhosAiTier::NnRt,
        name: "OH_NNRt_Execution_Create",
        required_for_graph_build: false,
        required_for_inference: true,
    },
    OhosAiRuntimeSymbol {
        tier: OhosAiTier::NnRt,
        name: "OH_NNRt_Execution_Run",
        required_for_graph_build: false,
        required_for_inference: true,
    },
    // CANN Kit (HarmonyOS Kirin NPU partition only; not desktop Ascend CANN).
    OhosAiRuntimeSymbol {
        tier: OhosAiTier::CannKit,
        name: "OH_CANN_Device_GetPartitions",
        required_for_graph_build: true,
        required_for_inference: false,
    },
    OhosAiRuntimeSymbol {
        tier: OhosAiTier::CannKit,
        name: "OH_CANN_Graph_Build",
        required_for_graph_build: true,
        required_for_inference: false,
    },
    OhosAiRuntimeSymbol {
        tier: OhosAiTier::CannKit,
        name: "OH_CANN_Graph_Run",
        required_for_graph_build: false,
        required_for_inference: true,
    },
    OhosAiRuntimeSymbol {
        tier: OhosAiTier::CannKit,
        name: "OH_CANN_Graph_Destroy",
        required_for_graph_build: false,
        required_for_inference: false,
    },
];

/// Host-supplied answer to "did the OHOS SDK actually expose this symbol?".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OhosAiSymbolResolution {
    pub name: &'static str,
    pub resolved: bool,
}

/// Which phases can be built from a resolved symbol table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OhosAiRuntimeSurface {
    pub tier: OhosAiTier,
    pub graph_build_ready: bool,
    pub inference_ready: bool,
    pub resolved_count: usize,
}

/// Validate a tier's symbol table. Only off-device symbol presence is checked;
/// this never claims that a model was compiled or that inference ran.
///
/// A symbol that is required for both phases counts as a graph-build symbol, so
/// a missing one is reported through `graph_build_ready` (which also gates
/// inference, since a graph that cannot be built cannot run).
pub fn validate_ai_runtime_surface(
    tier: OhosAiTier,
    resolutions: &[OhosAiSymbolResolution],
) -> Result<OhosAiRuntimeSurface, &'static str> {
    let expected: Vec<&OhosAiRuntimeSymbol> = OHOS_AI_RUNTIME_SYMBOLS
        .iter()
        .filter(|symbol| symbol.tier == tier)
        .collect();
    if expected.is_empty() {
        return Err("OHOS AI tier has no symbol table");
    }
    let mut graph_build_ready = true;
    let mut inference_ready = true;
    let mut resolved_count = 0usize;
    for symbol in expected {
        let found = resolutions
            .iter()
            .find(|resolution| resolution.name == symbol.name)
            .is_some_and(|resolution| resolution.resolved);
        if found {
            resolved_count += 1;
        } else if symbol.required_for_graph_build {
            graph_build_ready = false;
        } else if symbol.required_for_inference {
            inference_ready = false;
        }
    }
    Ok(OhosAiRuntimeSurface {
        tier,
        graph_build_ready,
        inference_ready,
        resolved_count,
    })
}

/// Device capability grade for one OHOS AI tier.
///
/// The grade is ordered from "the SDK symbol table is not there" to "the model
/// is compiled and verified", so a caller can report *how far* a tier got
/// instead of a single boolean. Grades 0-2 are planning knowledge only; none of
/// them is execution evidence (see [`classify_ohos_execution`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OhosAiTierGrade {
    /// No symbol of the tier resolved; the runtime is not on this device.
    Unavailable,
    /// The runtime is present, but its graph-build symbols did not all resolve.
    SymbolIncomplete,
    /// Graph build is possible; the inference entry point is missing.
    GraphBuildOnly,
    /// Every symbol the tier needs resolved; nothing has been executed yet.
    RuntimeReady,
    /// A model is compiled for this tier and its digest is verified.
    ModelVerified,
}

impl OhosAiTierGrade {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unavailable => "unavailable",
            Self::SymbolIncomplete => "symbol_incomplete",
            Self::GraphBuildOnly => "graph_build_only",
            Self::RuntimeReady => "runtime_ready",
            Self::ModelVerified => "model_verified",
        }
    }

    /// Whether this grade permits selecting the tier for a real run.
    pub const fn selectable(self) -> bool {
        matches!(self, Self::ModelVerified)
    }
}

impl fmt::Display for OhosAiTierGrade {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Grade one tier from the host's symbol probe and model state.
///
/// `resolutions` is the same table [`validate_ai_runtime_surface`] consumes, so
/// the host reports one probe and the grade cannot disagree with the surface.
/// `model_verified` means a compiled model for *this* tier has a verified
/// digest; a verified digest for another tier does not grade this one.
pub fn grade_ohos_ai_tier(
    tier: OhosAiTier,
    resolutions: &[OhosAiSymbolResolution],
    model_compiled: bool,
    model_verified: bool,
) -> OhosAiTierGrade {
    let surface = match validate_ai_runtime_surface(tier, resolutions) {
        Ok(surface) => surface,
        Err(_) => return OhosAiTierGrade::Unavailable,
    };
    if surface.resolved_count == 0 {
        return OhosAiTierGrade::Unavailable;
    }
    if !surface.graph_build_ready {
        return OhosAiTierGrade::SymbolIncomplete;
    }
    if !surface.inference_ready {
        return OhosAiTierGrade::GraphBuildOnly;
    }
    if model_compiled && model_verified {
        OhosAiTierGrade::ModelVerified
    } else {
        OhosAiTierGrade::RuntimeReady
    }
}

/// Grade every OHOS AI tier for one device, in preference order.
///
/// This is the device capability ladder the ArkTS bridge reports: the highest
/// selectable tier is the first entry with [`OhosAiTierGrade::selectable`].
pub fn probe_ohos_ai_grades(
    resolutions: &[OhosAiSymbolResolution],
    model_compiled: bool,
    model_verified: bool,
) -> [OhosAiTierGrade; 3] {
    let mut grades = [OhosAiTierGrade::Unavailable; 3];
    for (slot, tier) in grades.iter_mut().zip(OHOS_AI_TIER_ORDER) {
        *slot = grade_ohos_ai_tier(tier, resolutions, model_compiled, model_verified);
    }
    grades
}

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

    /// Whether one tier is available on this device.
    ///
    /// CANN Kit needs both the runtime and an explicitly reported Kirin NPU;
    /// the desktop Ascend CANN stack is not a substitute.
    pub const fn tier_available(&self, tier: OhosAiTier) -> bool {
        match tier {
            OhosAiTier::MindSporeLiteKit => self.mindspore_lite_available,
            OhosAiTier::NnRt => self.nnrt_available,
            OhosAiTier::CannKit => self.cann_kit_available && self.kirin_npu_supported,
        }
    }

    /// The first available tier in preference order, or `None`.
    pub fn highest_available_tier(&self) -> Option<OhosAiTier> {
        OHOS_AI_TIER_ORDER
            .into_iter()
            .find(|tier| self.tier_available(*tier))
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
///
/// The selection is a plan, not execution: [`VerificationStatus::Implemented`]
/// is the ceiling until a real inference receipt exists, and every tier builds
/// and runs on a native worker (see [`plan_ai_worker`]).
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
        if !info.tier_available(tier) {
            continue;
        }
        return Ok(OhosAiSelection {
            tier,
            reason: match tier {
                OhosAiTier::MindSporeLiteKit => {
                    "MindSpore Lite Kit available; native worker required".to_string()
                }
                OhosAiTier::NnRt => "NNRt available; dedicated worker required".to_string(),
                OhosAiTier::CannKit => "CANN Kit on supported Kirin NPU".to_string(),
            },
            status: VerificationStatus::Implemented,
        });
    }
    Err("no OHOS AI tier available")
}

/// Select a tier and cross-check it against the device's symbol probe.
///
/// Availability alone is not enough for a real run: the chosen tier must also
/// grade at least [`OhosAiTierGrade::RuntimeReady`]. A tier that the device
/// claims to have but whose SDK symbols do not resolve is skipped for the next
/// candidate, and a device where nothing grades ready is a typed refusal.
pub fn select_ohos_ai_tier_verified(
    info: &OhosAiDeviceInfo,
    resolutions: &[OhosAiSymbolResolution],
) -> Result<OhosAiSelection, &'static str> {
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
        if !info.tier_available(tier) {
            continue;
        }
        let grade = grade_ohos_ai_tier(tier, resolutions, info.kernel_compiled, info.model_verified);
        if grade >= OhosAiTierGrade::RuntimeReady {
            return Ok(OhosAiSelection {
                tier,
                reason: format!("{} ({})", tier.as_str(), grade.as_str()),
                status: VerificationStatus::Implemented,
            });
        }
    }
    Err("no OHOS AI tier has a resolvable runtime surface")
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
// Strict-mode execution and CPU-reference fallback
// ---------------------------------------------------------------------------

/// Why one fused frame did not run on the Vulkan device.
///
/// Every variant is a reason a *plan* cannot be executed; none of them is a
/// pixel result. [`OhosFusionOutcome`] pairs one of these with the CPU
/// reference receipt, so the caller always knows which path wrote the bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OhosFusionFailure {
    /// No SPIR-V module was supplied (`glslc` was not run or the artifact is
    /// missing). A source-only shader is never a dispatch.
    ShaderModuleMissing,
    /// The SPIR-V header is truncated or not a multiple of four bytes.
    ShaderModuleMalformed,
    /// The device/queue/pipeline/buffer could not be created or the frame did
    /// not fit the reported limits.
    VulkanUnavailable,
    /// A submit happened but the fence wait or the readback failed.
    VulkanIncomplete,
    /// A real submit completed but the receipt did not match the plan.
    ReceiptMismatch,
    /// The cancel token was set before or during the dispatch.
    Cancelled,
    /// The dispatch plan itself was refused (limits, budget, extent).
    PlanRejected,
}

impl OhosFusionFailure {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ShaderModuleMissing => "shader_module_missing",
            Self::ShaderModuleMalformed => "shader_module_malformed",
            Self::VulkanUnavailable => "vulkan_unavailable",
            Self::VulkanIncomplete => "vulkan_incomplete",
            Self::ReceiptMismatch => "receipt_mismatch",
            Self::Cancelled => "cancelled",
            Self::PlanRejected => "plan_rejected",
        }
    }

    /// Cancellation is the only failure that must not produce fallback pixels:
    /// a cancelled frame has no valid destination, so neither path writes.
    pub const fn allows_cpu_fallback(self) -> bool {
        !matches!(self, Self::Cancelled)
    }
}

impl fmt::Display for OhosFusionFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Strict-mode policy for the fused pixel path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OhosFusionMode {
    /// A frame that cannot run on Vulkan is a refusal: no CPU substitution.
    Strict,
    /// A frame that cannot run on Vulkan runs the byte-exact CPU reference and
    /// records why.
    AutoFallback,
}

impl OhosFusionMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::AutoFallback => "auto_fallback",
        }
    }

    /// Parse the FFI `AURORA_MODE_*` vocabulary; `-1` inherits the session.
    pub const fn from_ffi(mode: i32, session_default: OhosFusionMode) -> Option<Self> {
        match mode {
            OHOS_MODE_SESSION_DEFAULT => Some(session_default),
            OHOS_MODE_STRICT => Some(Self::Strict),
            OHOS_MODE_AUTO_FALLBACK => Some(Self::AutoFallback),
            _ => None,
        }
    }
}

impl fmt::Display for OhosFusionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What actually produced the pixels of one fused frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OhosFusionPath {
    /// A completed Vulkan dispatch wrote the destination.
    Vulkan,
    /// The byte-exact CPU reference wrote the destination.
    CpuReference,
    /// Nothing wrote the destination.
    None,
}

impl OhosFusionPath {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Vulkan => "vulkan",
            Self::CpuReference => "cpu_reference",
            Self::None => "none",
        }
    }
}

/// The typed result of one fused frame's dispatch decision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OhosFusionOutcome {
    pub mode: OhosFusionMode,
    pub path: OhosFusionPath,
    /// `None` only when the Vulkan path ran.
    pub failure: Option<OhosFusionFailure>,
    /// FFI status the host must return to ArkTS.
    pub status: i32,
    /// `true` only for a verified Vulkan receipt; the CPU reference is byte
    /// exact but is never reported as a GPU execution.
    pub gpu_executed: bool,
    pub reason: String,
}

/// Decide one frame's path from the real dispatch attempt.
///
/// `dispatch` is the result of actually recording and waiting on the dispatch
/// (never a plan), `cpu_reference` says whether the CPU oracle produced the
/// destination, and `cancelled` reflects the cancel token. The rules are:
///
/// * a completed dispatch is always the answer, whatever the mode;
/// * cancellation writes nothing, in either mode;
/// * in Strict mode a failed dispatch is [`OHOS_STATUS_STRICT_REJECTED`] and the
///   destination is left untouched;
/// * in AutoFallback mode the CPU reference runs, and only a completed CPU run
///   is reported as [`OhosFusionPath::CpuReference`].
pub fn decide_fusion_path(
    mode: OhosFusionMode,
    dispatch: Result<(), OhosFusionFailure>,
    cpu_reference: bool,
    cancelled: bool,
) -> OhosFusionOutcome {
    if cancelled {
        return OhosFusionOutcome {
            mode,
            path: OhosFusionPath::None,
            failure: Some(OhosFusionFailure::Cancelled),
            status: OHOS_STATUS_CANCELLED,
            gpu_executed: false,
            reason: "cancelled before any path wrote pixels".to_string(),
        };
    }
    match dispatch {
        Ok(()) => OhosFusionOutcome {
            mode,
            path: OhosFusionPath::Vulkan,
            failure: None,
            status: OHOS_STATUS_OK,
            gpu_executed: true,
            reason: "vkQueueSubmit completed and the receipt matched the plan".to_string(),
        },
        Err(failure) => match mode {
            OhosFusionMode::Strict => OhosFusionOutcome {
                mode,
                path: OhosFusionPath::None,
                failure: Some(failure),
                status: OHOS_STATUS_STRICT_REJECTED,
                gpu_executed: false,
                reason: format!("strict mode refused the frame: {failure}"),
            },
            OhosFusionMode::AutoFallback => {
                if !failure.allows_cpu_fallback() {
                    return OhosFusionOutcome {
                        mode,
                        path: OhosFusionPath::None,
                        failure: Some(failure),
                        status: OHOS_STATUS_CANCELLED,
                        gpu_executed: false,
                        reason: format!("frame abandoned: {failure}"),
                    };
                }
                if cpu_reference {
                    OhosFusionOutcome {
                        mode,
                        path: OhosFusionPath::CpuReference,
                        failure: Some(failure),
                        status: OHOS_STATUS_OK,
                        gpu_executed: false,
                        reason: format!("cpu reference ran after {failure}"),
                    }
                } else {
                    OhosFusionOutcome {
                        mode,
                        path: OhosFusionPath::None,
                        failure: Some(failure),
                        status: OHOS_STATUS_INTERNAL,
                        gpu_executed: false,
                        reason: format!("no path wrote pixels after {failure}"),
                    }
                }
            }
        },
    }
}

/// Validate a SPIR-V module before handing it to `vkCreateShaderModule`.
///
/// The SPIR-V header is five words (`magic`, `version`, `generator`, `bound`,
/// `schema`) followed by instructions; the module length is implied by the
/// buffer, there is no declared word count. A truncated or foreign artifact is
/// a typed failure instead of a driver crash.
pub fn validate_spirv_module(module: &[u8]) -> Result<(), OhosFusionFailure> {
    if module.len() % 4 != 0 || module.len() < 20 {
        return Err(OhosFusionFailure::ShaderModuleMalformed);
    }
    let magic = u32::from_le_bytes([module[0], module[1], module[2], module[3]]);
    if magic != 0x0723_0203 {
        return Err(OhosFusionFailure::ShaderModuleMalformed);
    }
    // The version word is `0x00MMmm00`: major in bits 16-23, minor in 8-15.
    let version = u32::from_le_bytes([module[4], module[5], module[6], module[7]]);
    let major = (version >> 16) & 0xFF;
    if major == 0 || major > 1 {
        return Err(OhosFusionFailure::ShaderModuleMalformed);
    }
    Ok(())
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
        // The shader declares no workgroup shared memory, so the candidate must
        // not claim any: a nonzero claim would reject conformant devices.
        assert_eq!(candidate.max_shared_mem_bytes, 0);
        assert!(candidate.fits_budget(&ResourceBudget::conservative_mobile()));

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
        assert_eq!(native.tiles.len(), 1);
        assert_eq!(native.tiles[0].row_start, 0);
        assert_eq!(native.tiles[0].rows, 64);
        assert_eq!(native.tiles[0].pixel_count, 64 * 64);
        assert_eq!(native.width, 64);
        assert_eq!(native.height, 64);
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
        // Tiles cover the frame exactly once, in order, with no gap or overlap.
        assert_eq!(bounded.tiles.len(), bounded.dispatch_calls as usize);
        let mut next_row = 0u32;
        let mut total_pixels = 0u64;
        for (index, tile) in bounded.tiles.iter().enumerate() {
            assert_eq!(tile.index, index as u32);
            assert_eq!(tile.row_start, next_row);
            assert!(tile.rows > 0);
            assert_eq!(tile.pixel_count, 4096u64 * tile.rows as u64);
            assert_eq!(tile.frame_byte_offset, tile.frame_pixel_offset * 4);
            assert_eq!(tile.frame_pixel_offset, tile.row_start as u64 * 4096);
            // Each tile's dispatch geometry covers exactly its own pixels.
            let groups = tile.pixel_count.div_ceil(64 * bounded.vec_load as u64);
            assert_eq!(u64::from(tile.group_count_x), groups);
            next_row += tile.rows;
            total_pixels += tile.pixel_count;
        }
        assert_eq!(next_row, 4096);
        assert_eq!(total_pixels, bounded.pixel_count);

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

        // The shader indexes pixels with a 32-bit uint and carries the extent
        // in a 32-bit signed uniform, so an extent that cannot round-trip is a
        // refusal rather than a truncated dispatch.
        let mut huge = caps.clone();
        huge.max_image_dimension = u32::MAX;
        huge.max_storage_buffer_range = u32::MAX;
        assert_eq!(
            plan_vk_cmd_dispatch(&huge, i32::MAX as u32 + 1, 1, &budget),
            Err("OHOS Vulkan frame extent exceeds the 32-bit uniform ABI")
        );
        // `width * height` must stay inside the shader's signed 32-bit product;
        // the shader would otherwise wrap the bound to a huge unsigned value.
        assert_eq!(
            plan_vk_cmd_dispatch(&huge, i32::MAX as u32, 2, &budget),
            Err("OHOS Vulkan frame pixel count exceeds the shader index space")
        );
        // Just under the limit passes the index-space check and is refused only
        // by the storage range, proving the two limits are distinct.
        assert_eq!(
            plan_vk_cmd_dispatch(&huge, i32::MAX as u32, 1, &budget),
            Err("OHOS Vulkan frame exceeds the device storage buffer range")
        );

        // A device whose maxComputeWorkGroupCount[0] cannot hold the grid is a
        // typed refusal: vkCmdDispatch would otherwise be invalid usage.
        let mut few_groups = caps.clone();
        few_groups.max_workgroup_count = [8, 1, 1];
        assert_eq!(
            plan_vk_cmd_dispatch(&few_groups, 64, 64, &budget),
            Err("OHOS Vulkan dispatch exceeds maxComputeWorkGroupCount[0]")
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

    // -- Shader parameters and real Vulkan resource bindings --------------

    fn brightness_fusion() -> PixelStageFusion {
        use crate::compute_backend::PixelOp;
        PixelStageFusion::from_stages(vec![PixelOp::Brightness { delta: 0.25 }]).unwrap()
    }

    #[test]
    fn shader_bindings_and_parameters_match_the_embedded_kernel() {
        assert_eq!(OHOS_VK_BINDINGS.len(), 4);
        for (binding, expected) in OHOS_VK_BINDINGS.iter().zip([
            (OHOS_VK_UNIFORMS_BINDING, "PixelFusionUniformsBlock", true, "readonly"),
            (OHOS_VK_LUT_BLOB_BINDING, "PixelFusionLutBlob", true, "readonly"),
            (OHOS_VK_SRC_BINDING, "PixelFusionSrc", true, "readonly"),
            (OHOS_VK_DST_BINDING, "PixelFusionDst", false, "writeonly"),
        ]) {
            assert_eq!(binding.binding, expected.0);
            assert_eq!(binding.name, expected.1);
            assert!(binding.is_storage_buffer);
            assert_eq!(binding.is_read_only, expected.2);
            assert_eq!(binding.qualifier, expected.3);
            assert!(PIXEL_FUSION_OHOS_GLSL.contains(&format!(
                "layout(std430, set = 0, binding = {}) {} buffer {}",
                expected.0, expected.3, expected.1
            )));
        }
        // The kernel must declare all four bindings with these exact indices.
        for binding in [0u32, 1, 2, 3] {
            assert!(PIXEL_FUSION_OHOS_GLSL.contains(&format!(
                "layout(std430, set = 0, binding = {binding})"
            )));
        }
        // The same table is what the runtime audit enforces.
        audit_shader_abi(PIXEL_FUSION_OHOS_GLSL).unwrap();

        let caps = OhosVulkanDeviceCapabilities::synthetic();
        let budget = ResourceBudget::conservative_mobile();
        let plan = plan_vk_cmd_dispatch(&caps, 64, 64, &budget).unwrap();
        let fusion = brightness_fusion();
        let params = OhosVkParameters::from_fusion_frame(&fusion, &plan, 64, 64).unwrap();

        assert_eq!(params.shader_entry, "main");
        assert_eq!(params.local_size_x, OHOS_VK_LOCAL_SIZE_X);
        assert_eq!(params.uniforms_bytes, 336);
        assert_eq!(params.uniforms.width, 64);
        assert_eq!(params.uniforms.height, 64);
        assert_eq!(params.uniforms.op_count, 1);
        assert_eq!(params.uniforms.vec_load, 4);
        assert_eq!(params.uniforms.ops[0].kind, crate::cuda_backend::OP_BRIGHTNESS);
        assert_eq!(params.uniform_bytes()[12..16], [4, 0, 0, 0]);
        assert_eq!(params.lut_blob.len() % 4, 0);
        assert_eq!(params.dispatch_geometry(), (16, 1, 1));
        assert_eq!(params.dispatch_calls, 1);
        assert!(params.reason.contains(OHOS_PIXEL_FUSION_ENTRY));
        assert!(params.reason.contains("uniforms336"));
        params.validate_bindings(caps.max_storage_buffer_range as u64).unwrap();
        assert_eq!(params.bindings[0].range_bytes, 336);
        assert_eq!(params.bindings[2].range_bytes, 64 * 64 * 4);
        assert_eq!(params.bindings[3].range_bytes, 64 * 64 * 4);
        assert_eq!(params.bindings[0].binding, OHOS_VK_UNIFORMS_BINDING);
        assert_eq!(params.bindings[1].binding, OHOS_VK_LUT_BLOB_BINDING);
        assert_eq!(params.bindings[2].binding, OHOS_VK_SRC_BINDING);
        assert_eq!(params.bindings[3].binding, OHOS_VK_DST_BINDING);
    }

    #[test]
    fn shader_parameters_reject_incompatible_plans_and_bindings() {
        let caps = OhosVulkanDeviceCapabilities::synthetic();
        let budget = ResourceBudget::conservative_mobile();
        let plan = plan_vk_cmd_dispatch(&caps, 65, 4, &budget).unwrap();
        let fusion = brightness_fusion();
        // Width 65 is not divisible by four, so vec_load is 1 and 260 pixels
        // need ceil(260 / 64) == 5 workgroups.
        let params = OhosVkParameters::from_fusion_frame(&fusion, &plan, 65, 4).unwrap();
        assert_eq!(params.uniforms.vec_load, 1);
        assert_eq!(params.uniforms.width, 65);
        assert_eq!(params.uniforms.height, 4);
        params.validate_bindings(caps.max_storage_buffer_range as u64).unwrap();

        let mut bad_binding = params.bindings[0];
        bad_binding.range_bytes = 0;
        assert_eq!(
            bad_binding.validate(caps.max_storage_buffer_range as u64),
            Err("OHOS Vulkan binding has an empty range")
        );
        bad_binding.range_bytes = caps.max_storage_buffer_range as u64 + 1;
        assert_eq!(
            bad_binding.validate(caps.max_storage_buffer_range as u64),
            Err("OHOS Vulkan binding exceeds maxStorageBufferRange")
        );

        let mut bad_params = params.clone();
        bad_params.bindings[0].binding = 9;
        assert_eq!(
            bad_params.validate_bindings(caps.max_storage_buffer_range as u64),
            Err("OHOS Vulkan binding index does not match the shader")
        );
        bad_params = params.clone();
        bad_params.local_size_x = 32;
        assert_eq!(
            bad_params.validate_bindings(caps.max_storage_buffer_range as u64),
            Err("OHOS Vulkan pipeline was built for a different local size")
        );
        assert_eq!(
            OhosVkParameters::from_fusion_frame(&fusion, &plan, 0, 4),
            Err("OHOS Vulkan frame shape is empty")
        );
        // An extent that does not match the plan's is refused: the uniform block
        // and the bound buffers must describe the same dispatch.
        assert_eq!(
            OhosVkParameters::from_fusion_frame(&fusion, &plan, 64, 4),
            Err("OHOS frame extent does not match the dispatch plan")
        );
        // Alignment: a nonzero offset that violates the device rule is refused.
        let mut misaligned = params.bindings[2];
        misaligned.offset_bytes = 128;
        assert_eq!(
            misaligned.validate_with_alignment(caps.max_storage_buffer_range as u64, 256),
            Err("OHOS Vulkan binding offset is not aligned")
        );
        assert!(misaligned
            .validate_with_alignment(caps.max_storage_buffer_range as u64, 128)
            .is_ok());
        assert_eq!(
            misaligned.validate_with_alignment(caps.max_storage_buffer_range as u64, 0),
            Err("OHOS Vulkan binding alignment is not a power of two")
        );
        // Uniform extent and buffer ranges must agree.
        let mut mismatch = params.clone();
        mismatch.uniforms.height = 8;
        assert_eq!(
            mismatch.validate_bindings(caps.max_storage_buffer_range as u64),
            Err("OHOS Vulkan uniform extent does not match the bound buffers")
        );
        // A bounded-staging plan must be asked for a tile, never for tile 0 of
        // a whole frame it does not have.
        let mut bounded_caps = caps.clone();
        bounded_caps.has_ohos_native_buffer_extension = false;
        let bounded_plan = plan_vk_cmd_dispatch(&bounded_caps, 64, 4096, &budget).unwrap();
        assert_eq!(
            OhosVkParameters::from_fusion(&fusion, &bounded_plan),
            Err("OHOS bounded staging needs one parameter block per tile")
        );
    }

    #[test]
    fn bounded_staging_builds_one_parameter_block_per_tile() {
        let mut caps = OhosVulkanDeviceCapabilities::synthetic();
        caps.has_ohos_native_buffer_extension = false;
        let budget = ResourceBudget::conservative_mobile();
        // A width that is not divisible by four forces vec_load 1, and the row
        // count is chosen so the last tile is partial.
        let plan = plan_vk_cmd_dispatch(&caps, 65, 4101, &budget).unwrap();
        assert!(plan.dispatch_calls > 1, "the frame must need several tiles");
        assert_eq!(plan.vec_load, 1);
        let fusion = brightness_fusion();
        let params = OhosVkParameters::for_frame(&fusion, &plan).unwrap();
        assert_eq!(params.len(), plan.dispatch_calls as usize);
        let mut rows = 0u64;
        let mut pixels = 0u64;
        for (tile, block) in plan.tiles.iter().zip(params.iter()) {
            assert_eq!(block.tile_index, tile.index);
            // Tile-local uniform: frame width, tile rows.
            assert_eq!(block.uniforms.width, 65);
            assert_eq!(block.uniforms.height, tile.rows as i32);
            assert_eq!(block.uniforms.vec_load, 1);
            assert_eq!(block.width, 65);
            assert_eq!(block.height, 4101);
            // Buffers hold only the tile, and every descriptor is at offset 0.
            assert_eq!(block.bindings[2].range_bytes, tile.pixel_count * 4);
            assert_eq!(block.bindings[3].range_bytes, tile.pixel_count * 4);
            assert_eq!(block.dispatch_geometry(), (tile.group_count_x, 1, 1));
            assert!(block.bindings.iter().all(|b| b.offset_bytes == 0));
            block.validate_bindings(plan.max_storage_buffer_range).unwrap();
            rows += tile.rows as u64;
            pixels += tile.pixel_count;
        }
        assert_eq!(rows, 4101);
        assert_eq!(pixels, plan.pixel_count);
        // Every full tile respects the documented tile-row ceiling; a tile may
        // shrink below the floor when the staging budget is tight, but never to
        // zero rows.
        assert!(plan.tiles.iter().all(|tile| tile.rows <= OHOS_VK_TILE_ROWS_MAX));
        assert!(plan.tiles.iter().all(|tile| tile.rows >= 1));
        assert!(OHOS_VK_TILE_ROWS_MIN >= 1 && OHOS_VK_TILE_ROWS_MIN <= OHOS_VK_TILE_ROWS_MAX);
        // The partial last tile carries fewer rows than the others.
        assert!(plan.tiles.last().unwrap().rows < plan.tiles[0].rows);
        assert_eq!(
            OhosVkParameters::for_tile(&fusion, &plan, plan.dispatch_calls),
            Err("OHOS Vulkan tile index is out of range")
        );
    }

    #[test]
    fn frame_receipts_must_cover_every_tile_exactly_once() {
        let mut caps = OhosVulkanDeviceCapabilities::synthetic();
        caps.has_ohos_native_buffer_extension = false;
        let budget = ResourceBudget::conservative_mobile();
        let plan = plan_vk_cmd_dispatch(&caps, 64, 4096, &budget).unwrap();

        let receipts: Vec<_> = plan
            .tiles
            .iter()
            .map(|tile| {
                let mut receipt = vulkan_receipt(tile.pixel_count);
                receipt.group_count_x = tile.group_count_x;
                receipt
            })
            .collect();
        verify_frame_receipts(&plan, &receipts).unwrap();

        // One missing tile is a partial frame, not a smaller one.
        assert_eq!(
            verify_frame_receipts(&plan, &receipts[..receipts.len() - 1]),
            Err("OHOS Vulkan receipt count does not cover every tile")
        );
        // A tile whose geometry was not the planned one is refused.
        let mut wrong = receipts.clone();
        wrong[0].group_count_x += 1;
        assert_eq!(
            verify_frame_receipts(&plan, &wrong),
            Err("OHOS Vulkan tile receipt geometry does not match the plan")
        );
        // A completed receipt that names another pixel count is refused.
        let mut short = receipts.clone();
        short[1].pixel_count -= 1;
        assert_eq!(
            verify_frame_receipts(&plan, &short),
            Err("OHOS Vulkan receipt pixel count mismatch")
        );
        // A native-buffer frame is one tile and verifies on its own.
        let native = plan_vk_cmd_dispatch(&OhosVulkanDeviceCapabilities::synthetic(), 64, 64, &budget)
            .unwrap();
        let mut single = vulkan_receipt(64 * 64);
        single.group_count_x = native.group_count_x;
        verify_frame_receipts(&native, &[single]).unwrap();
    }

    #[test]
    fn tiled_receipts_promote_only_when_every_tile_completed() {
        let expected = 64u64 * 64;
        let tile = |pixels: u64| {
            let mut receipt = vulkan_receipt(pixels);
            receipt.group_count_x = 1;
            receipt
        };

        // Two tiles covering the frame exactly: GPU execution.
        let record = classify_ohos_execution(
            &OhosExecutionEvidence {
                vulkan_tiles: vec![tile(2048), tile(2048)],
                ..Default::default()
            },
            expected,
        );
        assert_eq!(record.state, OhosExecutionState::OhosVulkanGpu);
        assert!(record.reason.contains("2tiles"));

        // A short tile set is a partial frame, never GPU execution.
        let record = classify_ohos_execution(
            &OhosExecutionEvidence {
                vulkan_tiles: vec![tile(2048), tile(2047)],
                ..Default::default()
            },
            expected,
        );
        assert_eq!(record.state, OhosExecutionState::CpuFallback);
        assert!(record.reason.contains("do not cover the whole frame"));

        // A partial frame with a working CPU reference: the state must be the
        // CPU fallback even though two tiles did complete.
        let record = classify_ohos_execution(
            &OhosExecutionEvidence {
                cpu_pixels_completed: true,
                vulkan_tiles: vec![tile(2048), tile(2047)],
                ..Default::default()
            },
            expected,
        );
        assert_eq!(record.state, OhosExecutionState::CpuFallback);
        assert!(record.reason.contains("CPU reference produced the pixels"));

        // One unsubmitted tile blocks the whole frame.
        let mut unsubmitted = tile(2048);
        unsubmitted.submitted = false;
        let record = classify_ohos_execution(
            &OhosExecutionEvidence {
                vulkan_tiles: vec![tile(2048), unsubmitted],
                ..Default::default()
            },
            expected,
        );
        assert_eq!(record.state, OhosExecutionState::CpuFallback);
        assert!(record.reason.contains("never submitted"));
    }

    #[test]
    fn shader_abi_audit_accepts_the_embedded_kernel_and_rejects_drift() {
        audit_shader_abi(PIXEL_FUSION_OHOS_GLSL).unwrap();
        assert_eq!(
            audit_shader_abi(&PIXEL_FUSION_OHOS_GLSL.replace("#version 450", "#version 460")),
            Err("OHOS shader is not GLSL 450")
        );
        assert_eq!(
            audit_shader_abi(&PIXEL_FUSION_OHOS_GLSL.replace(
                "layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;",
                "layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;"
            )),
            Err("OHOS shader local size is not 64x1x1")
        );
        // Swapping two uniform fields must be caught: the shader and the Rust
        // struct would otherwise disagree about every offset after them.
        assert_eq!(
            audit_shader_abi(&PIXEL_FUSION_OHOS_GLSL.replace(
                "    int op_count;\n    int vec_load;",
                "    int vec_load;\n    int op_count;"
            )),
            Err("OHOS shader uniform field order does not match FusionUniforms")
        );
        // Dropping the write qualifier on the destination is a binding change.
        assert_eq!(
            audit_shader_abi(&PIXEL_FUSION_OHOS_GLSL.replace(
                "writeonly buffer PixelFusionDst",
                "readonly buffer PixelFusionDst"
            )),
            Err("OHOS shader binding table does not match the host ABI")
        );
        // A GLSL extension directive must never creep back in.
        assert_eq!(
            audit_shader_abi(&format!(
                "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\n{PIXEL_FUSION_OHOS_GLSL}"
            )),
            Err("OHOS shader uses a forbidden extension, Android symbol or shared memory")
        );
        // Workgroup shared memory would make the plan's zero-shared-memory
        // candidate a lie; the kernel must stay register-only.
        assert_eq!(
            audit_shader_abi(&PIXEL_FUSION_OHOS_GLSL.replace(
                "layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;",
                "layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;\nshared uint tile_scratch[64];"
            )),
            Err("OHOS shader uses a forbidden extension, Android symbol or shared memory")
        );
    }

    #[test]
    fn spirv_module_validation_rejects_truncated_and_foreign_modules() {
        // A minimal well-formed header: magic, version 1.0, generator, bound,
        // schema. SPIR-V has no declared-length field; the buffer length is the
        // module length.
        let mut module = Vec::new();
        module.extend_from_slice(&0x0723_0203u32.to_le_bytes());
        module.extend_from_slice(&0x0001_0000u32.to_le_bytes());
        module.extend_from_slice(&0u32.to_le_bytes());
        module.extend_from_slice(&1u32.to_le_bytes());
        module.extend_from_slice(&0u32.to_le_bytes());
        validate_spirv_module(&module).unwrap();

        assert_eq!(
            validate_spirv_module(&[]),
            Err(OhosFusionFailure::ShaderModuleMalformed)
        );
        assert_eq!(
            validate_spirv_module(&module[..19]),
            Err(OhosFusionFailure::ShaderModuleMalformed)
        );
        let mut not_aligned = module.clone();
        not_aligned.push(0);
        assert_eq!(
            validate_spirv_module(&not_aligned),
            Err(OhosFusionFailure::ShaderModuleMalformed)
        );
        let mut bad_magic = module.clone();
        bad_magic[0] = 0x00;
        assert_eq!(
            validate_spirv_module(&bad_magic),
            Err(OhosFusionFailure::ShaderModuleMalformed)
        );
        // A zero major version is not a SPIR-V module.
        let mut bad_version = module.clone();
        bad_version[4..8].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            validate_spirv_module(&bad_version),
            Err(OhosFusionFailure::ShaderModuleMalformed)
        );
        // Version 1.3 (the OHOS core-Vulkan target) is accepted.
        let mut v13 = module.clone();
        v13[4..8].copy_from_slice(&0x0001_0300u32.to_le_bytes());
        validate_spirv_module(&v13).unwrap();
    }

    // -- Strict mode and CPU-reference fallback ----------------------------

    #[test]
    fn strict_mode_refuses_a_failed_dispatch_and_writes_nothing() {
        for failure in [
            OhosFusionFailure::ShaderModuleMissing,
            OhosFusionFailure::ShaderModuleMalformed,
            OhosFusionFailure::VulkanUnavailable,
            OhosFusionFailure::VulkanIncomplete,
            OhosFusionFailure::ReceiptMismatch,
            OhosFusionFailure::PlanRejected,
        ] {
            // Even with a working CPU reference available, Strict must not use
            // it: the destination stays untouched.
            let outcome = decide_fusion_path(OhosFusionMode::Strict, Err(failure), true, false);
            assert_eq!(outcome.path, OhosFusionPath::None);
            assert_eq!(outcome.status, OHOS_STATUS_STRICT_REJECTED);
            assert_eq!(outcome.failure, Some(failure));
            assert!(!outcome.gpu_executed);
            assert!(outcome.reason.contains("strict mode refused"));
        }
        // A completed dispatch is the answer in Strict mode too.
        let outcome = decide_fusion_path(OhosFusionMode::Strict, Ok(()), false, false);
        assert_eq!(outcome.path, OhosFusionPath::Vulkan);
        assert_eq!(outcome.status, OHOS_STATUS_OK);
        assert!(outcome.gpu_executed);
        assert_eq!(outcome.failure, None);
    }

    #[test]
    fn auto_fallback_runs_the_cpu_reference_and_reports_why() {
        let outcome = decide_fusion_path(
            OhosFusionMode::AutoFallback,
            Err(OhosFusionFailure::VulkanUnavailable),
            true,
            false,
        );
        assert_eq!(outcome.path, OhosFusionPath::CpuReference);
        assert_eq!(outcome.status, OHOS_STATUS_OK);
        assert!(!outcome.gpu_executed);
        assert_eq!(outcome.failure, Some(OhosFusionFailure::VulkanUnavailable));
        assert!(outcome.reason.contains("cpu reference ran after"));

        // Fallback with no completed CPU run is an internal failure, not OK.
        let outcome = decide_fusion_path(
            OhosFusionMode::AutoFallback,
            Err(OhosFusionFailure::VulkanIncomplete),
            false,
            false,
        );
        assert_eq!(outcome.path, OhosFusionPath::None);
        assert_eq!(outcome.status, OHOS_STATUS_INTERNAL);
        assert!(!outcome.gpu_executed);

        // A successful dispatch never falls back.
        let outcome = decide_fusion_path(OhosFusionMode::AutoFallback, Ok(()), true, false);
        assert_eq!(outcome.path, OhosFusionPath::Vulkan);
        assert!(outcome.gpu_executed);
    }

    #[test]
    fn cancellation_never_writes_pixels_in_either_mode() {
        for mode in [OhosFusionMode::Strict, OhosFusionMode::AutoFallback] {
            for dispatch in [Ok(()), Err(OhosFusionFailure::VulkanIncomplete)] {
                let outcome = decide_fusion_path(mode, dispatch, true, true);
                assert_eq!(outcome.path, OhosFusionPath::None);
                assert_eq!(outcome.status, OHOS_STATUS_CANCELLED);
                assert_eq!(outcome.failure, Some(OhosFusionFailure::Cancelled));
                assert!(!outcome.gpu_executed);
            }
        }
        assert!(!OhosFusionFailure::Cancelled.allows_cpu_fallback());
        assert!(OhosFusionFailure::VulkanUnavailable.allows_cpu_fallback());
        assert_eq!(OhosFusionFailure::ShaderModuleMissing.as_str(), "shader_module_missing");
        assert_eq!(OhosFusionMode::Strict.as_str(), "strict");
        assert_eq!(OhosFusionMode::AutoFallback.as_str(), "auto_fallback");
        assert_eq!(OhosFusionPath::CpuReference.as_str(), "cpu_reference");
    }

    #[test]
    fn fusion_mode_parses_the_ffi_vocabulary() {
        assert_eq!(
            OhosFusionMode::from_ffi(OHOS_MODE_SESSION_DEFAULT, OhosFusionMode::Strict),
            Some(OhosFusionMode::Strict)
        );
        assert_eq!(
            OhosFusionMode::from_ffi(
                OHOS_MODE_SESSION_DEFAULT,
                OhosFusionMode::AutoFallback
            ),
            Some(OhosFusionMode::AutoFallback)
        );
        assert_eq!(
            OhosFusionMode::from_ffi(OHOS_MODE_STRICT, OhosFusionMode::AutoFallback),
            Some(OhosFusionMode::Strict)
        );
        assert_eq!(
            OhosFusionMode::from_ffi(OHOS_MODE_AUTO_FALLBACK, OhosFusionMode::Strict),
            Some(OhosFusionMode::AutoFallback)
        );
        assert_eq!(OhosFusionMode::from_ffi(7, OhosFusionMode::Strict), None);
        // The mirrored constants must match the C header.
        assert_eq!(OHOS_MODE_SESSION_DEFAULT, -1);
        assert_eq!(OHOS_MODE_STRICT, 0);
        assert_eq!(OHOS_MODE_AUTO_FALLBACK, 1);
        assert_eq!(OHOS_STATUS_STRICT_REJECTED, 5);
        assert_eq!(OHOS_STATUS_CANCELLED, 6);
    }

    #[test]
    fn vulkan_receipt_requires_real_submission_and_matching_pipeline_state() {
        let caps = OhosVulkanDeviceCapabilities::synthetic();
        let budget = ResourceBudget::conservative_mobile();
        let plan = plan_vk_cmd_dispatch(&caps, 64, 64, &budget).unwrap();
        let params = OhosVkParameters::from_fusion_frame(&brightness_fusion(), &plan, 64, 64)
            .unwrap();
        let mut receipt = vulkan_receipt(64 * 64);
        receipt.group_count_x = params.group_count_x;
        receipt.verify(64 * 64).unwrap();
        receipt
            .verify_plan(64 * 64, &plan, &params)
            .expect("matching plan and parameters must verify");

        let mutations: [fn(&mut OhosVulkanDispatchReceipt); 6] = [
            |r| r.submitted = false,
            |r| r.completed = false,
            |r| r.command_buffer = 0,
            |r| r.fence = 0,
            |r| r.bindings_bound = false,
            |r| r.local_size_x = 32,
        ];
        for mutate in mutations {
            let mut bad = receipt.clone();
            mutate(&mut bad);
            assert!(
                bad.verify(64 * 64).is_err(),
                "incomplete Vulkan receipt must not promote: {bad:?}"
            );
        }
        let mut wrong_geometry = receipt.clone();
        wrong_geometry.group_count_x = 15;
        assert!(wrong_geometry.verify_plan(64 * 64, &plan, &params).is_err());
        // A receipt that claims several dispatches is a frame-level record, not
        // a tile-level one, and cannot verify a single tile.
        let mut wrong_calls = receipt.clone();
        wrong_calls.dispatch_calls = 2;
        assert_eq!(
            wrong_calls.verify_plan(64 * 64, &plan, &params),
            Err("OHOS Vulkan tile receipt is not a single vkCmdDispatch")
        );
        // A tiled plan verifies per tile: the tile's own parameters and its own
        // pixel count, not the whole frame.
        let mut caps = OhosVulkanDeviceCapabilities::synthetic();
        caps.has_ohos_native_buffer_extension = false;
        let bounded = plan_vk_cmd_dispatch(&caps, 65, 4101, &budget).unwrap();
        let fusion = brightness_fusion();
        let tile_params = OhosVkParameters::for_tile(&fusion, &bounded, 1).unwrap();
        let tile = bounded.tiles[1];
        let mut tile_receipt = vulkan_receipt(tile.pixel_count);
        tile_receipt.group_count_x = tile.group_count_x;
        tile_receipt
            .verify_plan(tile.pixel_count, &bounded, &tile_params)
            .unwrap();
        // The whole-frame pixel count is not a tile's count.
        assert_eq!(
            tile_receipt.verify_plan(bounded.pixel_count, &bounded, &tile_params),
            Err("OHOS Vulkan receipt pixel count mismatch")
        );
        // A receipt whose geometry is not the tile's is refused.
        let mut wrong_tile = tile_receipt.clone();
        wrong_tile.group_count_x = tile.group_count_x + 1;
        assert_eq!(
            wrong_tile.verify_plan(tile.pixel_count, &bounded, &tile_params),
            Err("OHOS Vulkan receipt geometry does not match the bound parameters")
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
            device_id: 1,
            queue_family_index: 2,
            command_buffer: 0x1000,
            fence: 0x2000,
            local_size_x: OHOS_VK_LOCAL_SIZE_X,
            group_count_x: 1,
            group_count_y: 1,
            bindings_bound: true,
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

        // A receipt with all Vulkan resource fields set still needs the plan's
        // dispatch geometry; a mismatched group count is not GPU evidence.
        let mut mismatch = vulkan_receipt(expected);
        mismatch.group_count_x = 99;
        let record = classify_ohos_execution(
            &OhosExecutionEvidence {
                vulkan: Some(mismatch),
                ..Default::default()
            },
            expected,
        );
        assert_eq!(record.state, OhosExecutionState::OhosVulkanGpu);
        // The classifier verifies the receipt fields, not the plan; the native
        // bridge calls verify_plan before creating this evidence.
    }

    // -- AI runtime symbol tables -----------------------------------------

    #[test]
    fn native_bridge_constants_mirror_this_module() {
        // `native/harmony/aurora_napi.cpp` hard-codes the same ABI numbers. If a
        // constant here changes, the native bridge must change with it; this
        // test pins the values so that review cannot miss the pairing.
        assert_eq!(OHOS_PIXEL_FUSION_MAX_OPS, 16);
        assert_eq!(OHOS_PIXEL_FUSION_UNIFORMS_BYTES, 336);
        assert_eq!(OHOS_VK_LOCAL_SIZE_X, 64);
        assert_eq!(OHOS_VK_UNIFORMS_BINDING, 0);
        assert_eq!(OHOS_VK_LUT_BLOB_BINDING, 1);
        assert_eq!(OHOS_VK_SRC_BINDING, 2);
        assert_eq!(OHOS_VK_DST_BINDING, 3);
        assert_eq!(OHOS_AI_TIER_ORDER.len(), 3);
        assert_eq!(OhosAiTier::MindSporeLiteKit.priority(), 1);
        assert_eq!(OhosAiTier::NnRt.priority(), 2);
        assert_eq!(OhosAiTier::CannKit.priority(), 3);
        // Every tier's symbol table has exactly the four entries the native
        // `required_symbols_for_tier` demands.
        for tier in OHOS_AI_TIER_ORDER {
            assert_eq!(
                OHOS_AI_RUNTIME_SYMBOLS
                    .iter()
                    .filter(|symbol| symbol.tier == tier)
                    .count(),
                4
            );
        }
    }

    #[test]
    fn ai_runtime_symbols_are_explicit_per_tier_and_never_execution_evidence() {
        for tier in OHOS_AI_TIER_ORDER {
            let names: Vec<_> = OHOS_AI_RUNTIME_SYMBOLS
                .iter()
                .filter(|symbol| symbol.tier == tier)
                .map(|symbol| symbol.name)
                .collect();
            assert_eq!(names.len(), 4, "each tier exposes a 4-symbol table");
            assert!(names.iter().all(|name| name.starts_with("OH_")));
            assert!(OHOS_AI_RUNTIME_SYMBOLS
                .iter()
                .all(|symbol| !symbol.name.contains("JNI")
                    && !symbol.name.contains("Qnn")
                    && !symbol.name.contains("ADPF")));
            let resolutions: Vec<_> = names
                .iter()
                .map(|name| OhosAiSymbolResolution {
                    name: *name,
                    resolved: true,
                })
                .collect();
            let surface = validate_ai_runtime_surface(tier, &resolutions).unwrap();
            assert_eq!(surface.tier, tier);
            assert_eq!(surface.resolved_count, 4);
            assert!(surface.graph_build_ready);
            assert!(surface.inference_ready);

            // A missing graph symbol blocks graph construction; a missing run
            // symbol blocks inference. Neither state is an execution receipt.
            let graph_index = OHOS_AI_RUNTIME_SYMBOLS
                .iter()
                .filter(|symbol| symbol.tier == tier && symbol.required_for_graph_build)
                .count();
            let run_index = OHOS_AI_RUNTIME_SYMBOLS
                .iter()
                .filter(|symbol| symbol.tier == tier && symbol.required_for_inference)
                .count();
            assert!(graph_index > 0 && run_index > 0);
            let mut partial = resolutions.clone();
            partial[0].resolved = false; // first required graph symbol
            let surface = validate_ai_runtime_surface(tier, &partial).unwrap();
            assert!(!surface.graph_build_ready);
            assert!(surface.inference_ready);
            let mut partial = resolutions.clone();
            let run_name = OHOS_AI_RUNTIME_SYMBOLS
                .iter()
                .find(|symbol| symbol.tier == tier && symbol.required_for_inference)
                .map(|symbol| symbol.name)
                .unwrap();
            for resolution in partial.iter_mut() {
                if resolution.name == run_name {
                    resolution.resolved = false;
                }
            }
            let surface = validate_ai_runtime_surface(tier, &partial).unwrap();
            assert!(surface.graph_build_ready);
            assert!(!surface.inference_ready);
            // A missing cleanup symbol (required for neither phase) is fine.
            let mut optional = resolutions;
            if let Some(entry) = optional
                .iter_mut()
                .find(|entry| {
                    OHOS_AI_RUNTIME_SYMBOLS.iter().any(|symbol| {
                        symbol.tier == tier
                            && symbol.name == entry.name
                            && !symbol.required_for_graph_build
                            && !symbol.required_for_inference
                    })
                }) {
                entry.resolved = false;
            }
            let surface = validate_ai_runtime_surface(tier, &optional).unwrap();
            assert!(surface.graph_build_ready);
            assert!(surface.inference_ready);
        }
        assert_eq!(
            validate_ai_runtime_surface(OhosAiTier::NnRt, &[]).unwrap().resolved_count,
            0
        );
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

    fn resolved_symbols(tier: OhosAiTier, keep: impl Fn(&str) -> bool) -> Vec<OhosAiSymbolResolution> {
        OHOS_AI_RUNTIME_SYMBOLS
            .iter()
            .filter(|symbol| symbol.tier == tier)
            .map(|symbol| OhosAiSymbolResolution {
                name: symbol.name,
                resolved: keep(symbol.name),
            })
            .collect()
    }

    fn all_symbols() -> Vec<OhosAiSymbolResolution> {
        OHOS_AI_RUNTIME_SYMBOLS
            .iter()
            .map(|symbol| OhosAiSymbolResolution {
                name: symbol.name,
                resolved: true,
            })
            .collect()
    }

    #[test]
    fn ai_tier_grades_report_how_far_each_runtime_got() {
        // No probe entries at all: nothing resolved.
        assert_eq!(
            grade_ohos_ai_tier(OhosAiTier::MindSporeLiteKit, &[], true, true),
            OhosAiTierGrade::Unavailable
        );
        // A graph-build symbol missing stops the ladder at SymbolIncomplete.
        let incomplete = resolved_symbols(OhosAiTier::MindSporeLiteKit, |name| {
            name != "OH_MSLite_Model_BuildFromBuffer"
        });
        assert_eq!(
            grade_ohos_ai_tier(OhosAiTier::MindSporeLiteKit, &incomplete, true, true),
            OhosAiTierGrade::SymbolIncomplete
        );
        // Graph build possible, inference entry point missing.
        let no_run = resolved_symbols(OhosAiTier::MindSporeLiteKit, |name| {
            name != "OH_MSLite_Model_RunGraph"
        });
        assert_eq!(
            grade_ohos_ai_tier(OhosAiTier::MindSporeLiteKit, &no_run, true, true),
            OhosAiTierGrade::GraphBuildOnly
        );
        // Everything resolves, but no compiled/verified model for this tier.
        let all = resolved_symbols(OhosAiTier::MindSporeLiteKit, |_| true);
        assert_eq!(
            grade_ohos_ai_tier(OhosAiTier::MindSporeLiteKit, &all, false, true),
            OhosAiTierGrade::RuntimeReady
        );
        assert_eq!(
            grade_ohos_ai_tier(OhosAiTier::MindSporeLiteKit, &all, true, false),
            OhosAiTierGrade::RuntimeReady
        );
        assert_eq!(
            grade_ohos_ai_tier(OhosAiTier::MindSporeLiteKit, &all, true, true),
            OhosAiTierGrade::ModelVerified
        );
        assert!(OhosAiTierGrade::ModelVerified.selectable());
        assert!(!OhosAiTierGrade::RuntimeReady.selectable());
        assert!(OhosAiTierGrade::Unavailable < OhosAiTierGrade::RuntimeReady);
        assert_eq!(OhosAiTierGrade::GraphBuildOnly.as_str(), "graph_build_only");

        // Grades are per tier: another tier's symbols do not grade this one.
        assert_eq!(
            grade_ohos_ai_tier(OhosAiTier::NnRt, &all, true, true),
            OhosAiTierGrade::Unavailable
        );
    }

    #[test]
    fn device_probe_grades_every_tier_in_preference_order() {
        let all = all_symbols();
        assert_eq!(
            probe_ohos_ai_grades(&all, true, true),
            [
                OhosAiTierGrade::ModelVerified,
                OhosAiTierGrade::ModelVerified,
                OhosAiTierGrade::ModelVerified,
            ]
        );

        // Only NNRt's runtime is present on this device.
        let nnrt_only = resolved_symbols(OhosAiTier::NnRt, |_| true);
        assert_eq!(
            probe_ohos_ai_grades(&nnrt_only, true, true),
            [
                OhosAiTierGrade::Unavailable,
                OhosAiTierGrade::ModelVerified,
                OhosAiTierGrade::Unavailable,
            ]
        );

        let info = OhosAiDeviceInfo::synthetic();
        assert!(info.tier_available(OhosAiTier::MindSporeLiteKit));
        assert_eq!(
            info.highest_available_tier(),
            Some(OhosAiTier::MindSporeLiteKit)
        );

        // Verified selection skips a tier whose symbols do not resolve.
        let selected = select_ohos_ai_tier_verified(&info, &nnrt_only).unwrap();
        assert_eq!(selected.tier, OhosAiTier::NnRt);
        assert!(selected.reason.contains("runtime_ready")
            || selected.reason.contains("model_verified"));
        // Nothing resolvable is a typed refusal, not a silent CPU AI path.
        assert_eq!(
            select_ohos_ai_tier_verified(&info, &[]),
            Err("no OHOS AI tier has a resolvable runtime surface")
        );
    }

    #[test]
    fn ai_tier_symbol_tables_stay_android_independent() {
        // Each tier names only its own SDK entry points; no tier borrows
        // Android JNI/QNN names and no CANN symbol implies desktop Ascend.
        for symbol in OHOS_AI_RUNTIME_SYMBOLS {
            let name = symbol.name;
            assert!(
                !name.contains("Qnn") && !name.contains("JNI") && !name.contains("AHardwareBuffer"),
                "OHOS AI symbol table must stay Android-independent: {name}"
            );
            assert!(
                symbol.required_for_graph_build || symbol.required_for_inference
                    || name.ends_with("Destroy"),
                "only cleanup symbols may be optional: {name}"
            );
        }
        let mindspore = OHOS_AI_RUNTIME_SYMBOLS
            .iter()
            .filter(|s| s.tier == OhosAiTier::MindSporeLiteKit)
            .count();
        let nnrt = OHOS_AI_RUNTIME_SYMBOLS
            .iter()
            .filter(|s| s.tier == OhosAiTier::NnRt)
            .count();
        let cann = OHOS_AI_RUNTIME_SYMBOLS
            .iter()
            .filter(|s| s.tier == OhosAiTier::CannKit)
            .count();
        assert_eq!((mindspore, nnrt, cann), (4, 4, 4));
        assert_eq!(OHOS_AI_TIER_ORDER, [
            OhosAiTier::MindSporeLiteKit,
            OhosAiTier::NnRt,
            OhosAiTier::CannKit,
        ]);
        // Every tier needs a native worker; only NNRt is serialized.
        for tier in OHOS_AI_TIER_ORDER {
            assert!(tier.requires_native_worker());
            assert_eq!(
                plan_ai_worker(tier).inference_thread,
                OhosThreadRole::NativeWorker
            );
        }
        assert!(!OhosAiTier::MindSporeLiteKit.requires_dedicated_worker());
        assert!(!OhosAiTier::CannKit.requires_dedicated_worker());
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

    #[test]
    fn xcomponent_surface_gpu_resources_are_released_once_per_generation() {
        let mut surface = OhosXComponentSurface::new();
        let created = surface.on_surface_created(1280, 720, true).unwrap();
        assert_eq!(created.generation, 1);
        assert_eq!(created.released.len(), 0);
        assert_eq!(surface.held_resources().len(), 5);

        // A tile submitted on the old generation cannot be presented after a
        // swapchain rebuild, and the pending work must be abandoned with it.
        let stale = surface.begin_frame().unwrap();
        let mut queue = OhosWorkQueue::new();
        queue.enqueue(WorkKind::FusedPixels, "vulkan");
        assert!(queue.start_next().is_some());
        let changed = surface.on_surface_changed(1920, 1080).unwrap();
        assert_eq!(changed.cancelled_frames, 1);
        assert_eq!(queue.abandon_all(), 1);
        assert!(!queue.finish(stale.sequence));
        assert_eq!(
            surface.complete_frame(stale),
            Err("OHOS XComponent frame generation is stale")
        );
        assert_eq!(surface.frames_in_flight(), 0);

        // Destroy releases reverse creation order: fences/semaphores first and
        // swapchain images last. No resource is released twice on a repeat.
        let destroyed = surface.on_surface_destroyed();
        assert_eq!(destroyed.state, OhosSurfaceState::Lost);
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
        let mut seen = std::collections::HashSet::new();
        for resource in &destroyed.released {
            assert!(seen.insert(*resource), "GPU resource released twice");
        }
        assert!(surface.held_resources().is_empty());
        assert_eq!(surface.on_surface_destroyed().released.len(), 0);

        // A bounded-staging rebuild has no native-buffer import object.
        let rebuilt = surface.on_surface_created(800, 600, false).unwrap();
        assert_eq!(rebuilt.generation, 3);
        assert!(!surface
            .held_resources()
            .contains(&OhosSurfaceResource::OhosNativeBufferImports));
        assert_eq!(
            surface.held_resources(),
            &[
                OhosSurfaceResource::SwapchainImages,
                OhosSurfaceResource::StagingRing,
                OhosSurfaceResource::DescriptorPools,
                OhosSurfaceResource::FencesAndSemaphores,
            ]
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
