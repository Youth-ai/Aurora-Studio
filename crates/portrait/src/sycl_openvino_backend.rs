//! Intel Level Zero / SYCL and OpenVINO C API platform adapter.
//!
//! Neither vendor library is linked at build time. On Windows this module
//! resolves `ze_loader.dll` / `openvino_c.dll` with `LoadLibraryA`; on Linux it
//! resolves `libze_loader.so` / `libopenvino_c.so` with `dlopen`. Missing
//! libraries, devices, driver/kernel images or an unavailable target are all
//! explicit [`ComputeError::BackendUnavailable`] refusals; no CPU fallback is
//! silently substituted and `NPU` is never reported after a CPU fallback.
//!
//! # Level Zero executor
//!
//! [`REQUIRED_ZE_SYMBOLS`] is the public C ABI table this adapter resolves by
//! name. [`LevelZeroContext`] is opened once per process (driver 0, device 0,
//! one `ze_context_handle_t`) and cached in a `OnceLock`; compiled SPIR-V /
//! ZEBIN modules are cached by content in a process-wide map. A real
//! [`SyclComputeBackend::dispatch_pixel_fusion`] allocates device USM with
//! `zeMemAllocDevice`, binds the source / LUT / destination pointers plus the
//! **336-byte ordered** [`FusionUniforms`] block (the same ABI as the CUDA and
//! HIP twins), records copy + `zeCommandListAppendLaunchKernel` commands,
//! submits them with `zeCommandQueueExecuteCommandLists`, waits on the signal
//! event with `zeEventHostSynchronize`, and reads the destination back.
//!
//! Device memory and every Level Zero object are RAII owners (`ZeDeviceMem`,
//! `ZeCommandList`, `ZeCommandQueue`, `ZeEventPool`, `ZeEvent`): every error
//! path frees them with `Drop`, so a refused dispatch cannot leak VRAM or a
//! command list. Without a driver or without a compiled kernel image the
//! dispatch returns [`ComputeError::BackendUnavailable`] — the adapter never
//! fabricates a GPU success.
//!
//! Status note: the kernel source is `native/intel/pixel_fusion.cl` and is
//! compiled by `scripts/build_intel_sycl.ps1` (`ocloc`, or `icpx` for SPIR-V).
//! No compiled image is bundled in this repository. Real-device parity and
//! performance are not claimed by this source-level adapter; they require a
//! real Intel GPU and a module produced by that script.

use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use crate::autotune::{CandidateSpec, ExecutionMode, ParamBound, VerificationStatus};
use crate::compute_backend::{
    BufferId, BufferPoolStats, BufferUsage, ComputeBackend, ComputeError, ExecutionReceipt,
    PipelineCacheStats, PipelineHandle, PipelineKey, PixelStageFusion,
};
use crate::cuda_backend::{encode_stages, fusion_uniforms, FusionUniforms, MAX_FUSED_STAGES};
use crate::device::{Backend, DeviceProbe, Precision};
use crate::Image;

#[cfg(windows)]
const LEVEL_ZERO_LIBRARY: &str = "ze_loader.dll";
#[cfg(target_os = "linux")]
const LEVEL_ZERO_LIBRARY: &str = "libze_loader.so";
#[cfg(not(any(windows, target_os = "linux")))]
const LEVEL_ZERO_LIBRARY: &str = "ze_loader";

#[cfg(windows)]
const OPENVINO_LIBRARY: &str = "openvino_c.dll";
#[cfg(target_os = "linux")]
const OPENVINO_LIBRARY: &str = "libopenvino_c.so";
#[cfg(not(any(windows, target_os = "linux")))]
const OPENVINO_LIBRARY: &str = "openvino_c";

pub const LZ_UNAVAILABLE: &str = "Intel Level Zero runtime unavailable";
pub const OV_UNAVAILABLE: &str = "OpenVINO C runtime unavailable";
pub const SYCL_KERNEL_UNAVAILABLE: &str = "Intel SYCL kernel image unavailable";

/// Kernel entry point declared by `native/intel/pixel_fusion.cl`.
pub const PIXEL_FUSION_ENTRY: &str = "pixel_fusion";

/// Verbatim OpenCL C source embedded for ABI documentation and build checks.
pub const PIXEL_FUSION_CL: &str = include_str!("../native/intel/pixel_fusion.cl");

/// Pixels per work-item. The adapter binds the scalar path so every width is
/// covered by one launch geometry rule; the kernel also accepts 2 and 4.
pub const SYCL_VECTOR_LOAD: u32 = 1;

/// Environment variable naming an explicit SPIR-V / ZEBIN module image.
pub const SYCL_MODULE_ENV: &str = "AURORA_INTEL_MODULE";

/// ABI tag a module manifest must carry before a discovered file is launched.
pub const SYCL_MODULE_ABI: &str = "pixel_fusion_uniforms_v2";

/// Suffix of the build-time ABI attestation written next to a module image.
pub const SYCL_MODULE_MANIFEST_SUFFIX: &str = ".manifest";

/// Refusal reported when no module image was supplied or discovered.
pub const SYCL_MODULE_MISSING: &str = "Intel SPIR-V/ZEBIN module is not supplied (set AURORA_INTEL_MODULE or build with scripts/build_intel_sycl.ps1)";

/// Module images looked for next to the executable when no environment
/// variable is set.
const SYCL_MODULE_FILE_NAMES: &[&str] = &["pixel_fusion.spv", "pixel_fusion.zebin"];

/// `ze_module_format_t` values from the public Level Zero ABI.
pub const ZE_MODULE_FORMAT_NATIVE: u32 = 1;
pub const ZE_MODULE_FORMAT_IL_SPIRV: u32 = 2;

// ---------------------------------------------------------------------------
// Level Zero public C ABI surface
// ---------------------------------------------------------------------------

/// Every `ze_*` entry point the executor resolves. The list is kept as data so
/// a unit test can assert the table is unique and complete, while [`ze_api`]
/// uses the same names through a macro.
pub const REQUIRED_ZE_SYMBOLS: &[&str] = &[
    "zeInit",
    "zeDriverGet",
    "zeDeviceGet",
    "zeDeviceGetProperties",
    "zeContextCreate",
    "zeContextDestroy",
    "zeModuleCreate",
    "zeModuleDestroy",
    "zeKernelCreate",
    "zeKernelDestroy",
    "zeKernelSetArgumentValue",
    "zeMemAllocDevice",
    "zeMemFree",
    "zeCommandQueueCreate",
    "zeCommandQueueDestroy",
    "zeCommandQueueExecuteCommandLists",
    "zeCommandQueueSynchronize",
    "zeCommandListCreate",
    "zeCommandListDestroy",
    "zeCommandListClose",
    "zeCommandListReset",
    "zeCommandListAppendMemoryCopy",
    "zeCommandListAppendLaunchKernel",
    "zeEventPoolCreate",
    "zeEventPoolDestroy",
    "zeEventCreate",
    "zeEventDestroy",
    "zeEventHostSynchronize",
];

// `ze_structure_type_t`. These are ABI constants from the public
// `level_zero/ze_api.h`; a loader built from a different header revision
// surfaces as a typed refusal from the failing `ze*` call, never as a fake
// success.
const ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES: u32 = 0x2;
const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC: u32 = 0x5;
const ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC: u32 = 0x7;
const ZE_STRUCTURE_TYPE_EVENT_POOL_DESC: u32 = 0x8;
const ZE_STRUCTURE_TYPE_CONTEXT_DESC: u32 = 0xb;
const ZE_STRUCTURE_TYPE_MODULE_DESC: u32 = 0xc;
const ZE_STRUCTURE_TYPE_KERNEL_DESC: u32 = 0xf;
const ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC: u32 = 0x11;

/// `ZE_EVENT_POOL_FLAG_HOST_VISIBLE`: the host may wait on the event.
const ZE_EVENT_POOL_FLAG_HOST_VISIBLE: u32 = 0x1;
/// `ZE_EVENT_SCOPE_FLAG_HOST`: the signal is visible after host completion.
const ZE_EVENT_SCOPE_FLAG_HOST: u32 = 0x1;

/// Command-queue group ordinal used for compute. Ordinal 0 is the compute
/// group on Intel GPUs; a device that exposes no compute group at ordinal 0
/// makes `zeCommandQueueCreate` fail, which the adapter reports explicitly.
const ZE_COMPUTE_QUEUE_GROUP_ORDINAL: u32 = 0;

/// `ze_context_desc_t`.
#[repr(C)]
struct ZeContextDesc {
    stype: u32,
    p_next: *const c_void,
    flags: u32,
}

/// `ze_device_properties_t` prefix. Only `stype`/`pNext` are written by the
/// caller; the driver fills the remainder of the backing buffer.
#[repr(C)]
struct ZeDevicePropertiesHead {
    stype: u32,
    p_next: *mut c_void,
}

/// 64-byte aligned backing store for `ze_device_properties_t`. The structure
/// grew across Level Zero revisions (device name, UUID, ...), so a generous
/// zeroed buffer is used and only the call result is trusted. The previous
/// 256-byte stack buffer could be overrun by a real driver.
#[repr(C, align(64))]
struct ZeDevicePropertiesBuffer([u8; 1024]);

impl ZeDevicePropertiesBuffer {
    fn zeroed() -> Self {
        Self([0u8; 1024])
    }
}

/// `ze_module_desc_t`.
#[repr(C)]
struct ZeModuleDesc {
    stype: u32,
    p_next: *const c_void,
    format: u32,
    input_size: usize,
    p_input_module: *const u8,
    p_build_flags: *const c_char,
    p_constants: *const c_void,
}

/// `ze_kernel_desc_t`.
#[repr(C)]
struct ZeKernelDesc {
    stype: u32,
    p_next: *const c_void,
    flags: u32,
    p_kernel_name: *const c_char,
}

/// `ze_device_mem_alloc_desc_t`.
#[repr(C)]
struct ZeDeviceMemAllocDesc {
    stype: u32,
    p_next: *const c_void,
    flags: u32,
    ordinal: u32,
}

/// `ze_command_queue_desc_t`.
#[repr(C)]
struct ZeCommandQueueDesc {
    stype: u32,
    p_next: *const c_void,
    ordinal: u32,
    index: u32,
    flags: u32,
    mode: u32,
    priority: u32,
}

/// `ze_command_list_desc_t`.
#[repr(C)]
struct ZeCommandListDesc {
    stype: u32,
    p_next: *const c_void,
    command_queue_group_ordinal: u32,
    flags: u32,
}

/// `ze_event_pool_desc_t`.
#[repr(C)]
struct ZeEventPoolDesc {
    stype: u32,
    p_next: *const c_void,
    flags: u32,
    count: u32,
}

/// `ze_event_desc_t` has no `stype`/`pNext` in the core ABI.
#[repr(C)]
struct ZeEventDesc {
    index: u32,
    signal: u32,
    wait: u32,
}

/// `ze_group_count_t`.
#[repr(C)]
struct ZeGroupCount {
    x: u32,
    y: u32,
    z: u32,
}

// The descriptors above must match the public `ze_api.h` layout byte for byte
// on the 64-bit targets this project ships (Windows x86_64/ARM64, macOS, Linux).
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<ZeContextDesc>() == 24);
    assert!(std::mem::size_of::<ZeDeviceMemAllocDesc>() == 24);
    assert!(std::mem::size_of::<ZeCommandQueueDesc>() == 40);
    assert!(std::mem::size_of::<ZeCommandListDesc>() == 24);
    assert!(std::mem::size_of::<ZeEventPoolDesc>() == 24);
    assert!(std::mem::size_of::<ZeEventDesc>() == 12);
    assert!(std::mem::size_of::<ZeGroupCount>() == 12);
    assert!(std::mem::size_of::<ZeKernelDesc>() == 32);
    assert!(std::mem::size_of::<ZeModuleDesc>() == 56);
};

/// Resolved Level Zero C ABI. Every field is an `unsafe extern "C"` function
/// pointer into `ze_loader`; the `ze*` names are resolved by [`ze_api`].
///
/// A few entry points (`zeContextDestroy`, `zeCommandListReset`) are resolved
/// for ABI completeness even though this adapter's lifetime model does not
/// call them: the process context is never destroyed and command lists are
/// destroyed right after one dispatch. `zeCommandQueueSynchronize` is used only
/// to drain work if the signal-event wait fails.
#[allow(dead_code)]
#[derive(Clone, Copy)]
struct ZeApi {
    init: unsafe extern "C" fn(u32) -> i32,
    driver_get: unsafe extern "C" fn(*mut u32, *mut *mut c_void) -> i32,
    device_get: unsafe extern "C" fn(*mut c_void, *mut u32, *mut *mut c_void) -> i32,
    device_get_properties: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32,
    context_create:
        unsafe extern "C" fn(*mut c_void, *const ZeContextDesc, *mut *mut c_void) -> i32,
    context_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
    module_create: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *const ZeModuleDesc,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> i32,
    module_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
    kernel_create:
        unsafe extern "C" fn(*mut c_void, *const ZeKernelDesc, *mut *mut c_void) -> i32,
    kernel_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
    kernel_set_argument_value: unsafe extern "C" fn(*mut c_void, u32, usize, *const c_void) -> i32,
    mem_alloc_device: unsafe extern "C" fn(
        *mut c_void,
        *const ZeDeviceMemAllocDesc,
        usize,
        usize,
        *mut c_void,
        *mut *mut c_void,
    ) -> i32,
    mem_free: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32,
    command_queue_create: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *const ZeCommandQueueDesc,
        *mut *mut c_void,
    ) -> i32,
    command_queue_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
    command_queue_execute:
        unsafe extern "C" fn(*mut c_void, u32, *mut *mut c_void, *mut c_void) -> i32,
    command_queue_synchronize: unsafe extern "C" fn(*mut c_void, u64) -> i32,
    command_list_create: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *const ZeCommandListDesc,
        *mut *mut c_void,
    ) -> i32,
    command_list_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
    command_list_close: unsafe extern "C" fn(*mut c_void) -> i32,
    command_list_reset: unsafe extern "C" fn(*mut c_void) -> i32,
    command_list_append_memory_copy: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *const c_void,
        usize,
        *mut c_void,
        u32,
        *mut *mut c_void,
    ) -> i32,
    command_list_append_launch_kernel: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *const ZeGroupCount,
        *mut c_void,
        u32,
        *mut *mut c_void,
    ) -> i32,
    event_pool_create: unsafe extern "C" fn(
        *mut c_void,
        *const ZeEventPoolDesc,
        u32,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> i32,
    event_pool_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
    event_create:
        unsafe extern "C" fn(*mut c_void, *const ZeEventDesc, *mut *mut c_void) -> i32,
    event_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
    event_host_synchronize: unsafe extern "C" fn(*mut c_void, u64) -> i32,
    /// Optional accelerator: lets the driver propose a group size. Falling
    /// back to the driver default is still a correct launch.
    suggest_group_size: Option<
        unsafe extern "C" fn(*mut c_void, u32, u32, u32, *mut u32, *mut u32, *mut u32) -> i32,
    >,
    set_group_size: Option<unsafe extern "C" fn(*mut c_void, u32, u32, u32) -> i32>,
}

/// OpenVINO C API surface used by target validation.
#[allow(dead_code)]
#[derive(Clone, Copy)]
struct OvApi {
    create: unsafe extern "C" fn(*mut *mut c_void),
    free: unsafe extern "C" fn(*mut c_void),
    get_available_devices: unsafe extern "C" fn(*mut c_void, *mut c_char) -> i32,
    get_property: unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_char) -> i32,
}

#[cfg(windows)]
mod loader {
    use std::ffi::{c_char, c_void};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    pub struct Library(*mut c_void);

    impl Library {
        pub fn open(name: &str) -> Option<Self> {
            let name = std::ffi::CString::new(name).ok()?;
            let handle = unsafe { LoadLibraryA(name.as_ptr()) };
            (!handle.is_null()).then_some(Self(handle))
        }

        pub fn symbol(&self, name: &str) -> Option<*mut c_void> {
            let name = std::ffi::CString::new(name).ok()?;
            let address = unsafe { GetProcAddress(self.0, name.as_ptr()) };
            (!address.is_null()).then_some(address)
        }
    }

    impl Drop for Library {
        fn drop(&mut self) {
            // Keep the handle for the process lifetime: the resolved function
            // pointers may outlive individual adapter instances.
        }
    }
}

#[cfg(target_os = "linux")]
mod loader {
    use std::ffi::{c_char, c_void};

    const RTLD_NOW: i32 = 2;

    unsafe extern "C" {
        fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    pub struct Library(*mut c_void);

    impl Library {
        pub fn open(name: &str) -> Option<Self> {
            let name = std::ffi::CString::new(name).ok()?;
            let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
            (!handle.is_null()).then_some(Self(handle))
        }

        pub fn symbol(&self, name: &str) -> Option<*mut c_void> {
            let name = std::ffi::CString::new(name).ok()?;
            let address = unsafe { dlsym(self.0, name.as_ptr()) };
            (!address.is_null()).then_some(address)
        }
    }

    impl Drop for Library {
        fn drop(&mut self) {
            // The loader keeps the mapping for the process lifetime.
        }
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod loader {
    use std::ffi::c_void;

    pub struct Library;

    impl Library {
        pub fn open(_name: &str) -> Option<Self> {
            None
        }

        pub fn symbol(&self, _name: &str) -> Option<*mut c_void> {
            None
        }
    }
}

#[allow(dead_code)]
fn as_str(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
}

/// Resolves every Level Zero entry point in [`REQUIRED_ZE_SYMBOLS`].
fn ze_api() -> Result<ZeApi, ComputeError> {
    let library = loader::Library::open(LEVEL_ZERO_LIBRARY)
        .ok_or(ComputeError::BackendUnavailable(LZ_UNAVAILABLE))?;
    macro_rules! sym {
        ($name:literal) => {{
            let address = library.symbol($name).ok_or(ComputeError::BackendUnavailable(
                concat!("Level Zero symbol missing: ", $name),
            ))?;
            unsafe { std::mem::transmute::<*mut c_void, _>(address) }
        }};
    }
    macro_rules! optional {
        ($name:literal) => {{
            match library.symbol($name) {
                Some(address) => Some(unsafe { std::mem::transmute::<*mut c_void, _>(address) }),
                None => None,
            }
        }};
    }
    Ok(ZeApi {
        init: sym!("zeInit"),
        driver_get: sym!("zeDriverGet"),
        device_get: sym!("zeDeviceGet"),
        device_get_properties: sym!("zeDeviceGetProperties"),
        context_create: sym!("zeContextCreate"),
        context_destroy: sym!("zeContextDestroy"),
        module_create: sym!("zeModuleCreate"),
        module_destroy: sym!("zeModuleDestroy"),
        kernel_create: sym!("zeKernelCreate"),
        kernel_destroy: sym!("zeKernelDestroy"),
        kernel_set_argument_value: sym!("zeKernelSetArgumentValue"),
        mem_alloc_device: sym!("zeMemAllocDevice"),
        mem_free: sym!("zeMemFree"),
        command_queue_create: sym!("zeCommandQueueCreate"),
        command_queue_destroy: sym!("zeCommandQueueDestroy"),
        command_queue_execute: sym!("zeCommandQueueExecuteCommandLists"),
        command_queue_synchronize: sym!("zeCommandQueueSynchronize"),
        command_list_create: sym!("zeCommandListCreate"),
        command_list_destroy: sym!("zeCommandListDestroy"),
        command_list_close: sym!("zeCommandListClose"),
        command_list_reset: sym!("zeCommandListReset"),
        command_list_append_memory_copy: sym!("zeCommandListAppendMemoryCopy"),
        command_list_append_launch_kernel: sym!("zeCommandListAppendLaunchKernel"),
        event_pool_create: sym!("zeEventPoolCreate"),
        event_pool_destroy: sym!("zeEventPoolDestroy"),
        event_create: sym!("zeEventCreate"),
        event_destroy: sym!("zeEventDestroy"),
        event_host_synchronize: sym!("zeEventHostSynchronize"),
        suggest_group_size: optional!("zeKernelSuggestGroupSize"),
        set_group_size: optional!("zeKernelSetGroupSize"),
    })
}

/// Resolves the OpenVINO C API entry points used by target validation.
fn ov_api() -> Result<OvApi, ComputeError> {
    let library = loader::Library::open(OPENVINO_LIBRARY)
        .ok_or(ComputeError::BackendUnavailable(OV_UNAVAILABLE))?;
    macro_rules! sym {
        ($name:literal) => {{
            let address = library.symbol($name).ok_or(ComputeError::BackendUnavailable(
                concat!("OpenVINO symbol missing: ", $name),
            ))?;
            unsafe { std::mem::transmute::<*mut c_void, _>(address) }
        }};
    }
    Ok(OvApi {
        create: sym!("ie_create"),
        free: sym!("ie_free"),
        get_available_devices: sym!("ie_get_available_devices"),
        get_property: sym!("ie_get_property"),
    })
}

/// Intel device family inferred only from a Level Zero property field; the
/// adapter never infers GPU availability from the OS or device name alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntelDeviceClass {
    Uhd,
    IrisXe,
    Arc,
    CoreUltra,
    Unknown,
}

/// Level Zero subgroup / SLM / XMX capabilities.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntelCapabilities {
    pub device_class: IntelDeviceClass,
    pub subgroup_sizes: u32,
    pub max_subgroup_size: u32,
    pub local_mem_size: u64,
    pub max_work_group_size: [u32; 3],
    pub xmx_slices: u32,
    pub p_cores: u32,
    pub e_cores: u32,
}

impl IntelCapabilities {
    pub fn supports_subgroup(&self, lanes: u32) -> bool {
        lanes > 0 && self.subgroup_sizes & (1u32 << lanes) != 0
    }

    pub fn has_xmx(&self) -> bool {
        self.xmx_slices > 0
    }

    /// P/E-core budget: performance cores keep interactive preview latency;
    /// efficient cores are bounded for background inference work.
    pub fn thread_budget(&self, interactive: bool) -> u32 {
        if interactive {
            self.p_cores.max(1)
        } else {
            self.p_cores.saturating_add(self.e_cores).max(1)
        }
    }
}

/// Strict target for OpenVINO inference. `Npu` is never substituted with CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenVinoDeviceTarget {
    Cpu,
    Gpu,
    Npu,
}

impl OpenVinoDeviceTarget {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::Gpu => "GPU",
            Self::Npu => "NPU",
        }
    }

    /// `GPU.0` for an Intel iGPU/Arc device; the exact device ID must come from
    /// `ie:get_property` rather than being guessed.
    pub const fn openvino_device_name(self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::Gpu => "GPU.0",
            Self::Npu => "NPU",
        }
    }
}

/// Receipt returned by a successful (or strictly refused) OpenVINO target
/// validation. The actual device string is always recorded so a CPU fallback
/// cannot be relabelled as an NPU success.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenVinoExecutionReceipt {
    pub requested: OpenVinoDeviceTarget,
    pub actual_device: Option<String>,
    pub mode: ExecutionMode,
    pub status: VerificationStatus,
}

impl OpenVinoExecutionReceipt {
    pub fn refused(requested: OpenVinoDeviceTarget) -> Self {
        Self {
            requested,
            actual_device: None,
            mode: ExecutionMode::Strict,
            status: VerificationStatus::Unsupported,
        }
    }

    /// Validate a reported actual device string against the request. NPU is
    /// special: any mismatch or CPU fallback is a hard refusal in every mode.
    /// `actual_device: None` (no device ever opened) is also refused.
    pub fn from_actual(
        requested: OpenVinoDeviceTarget,
        actual_device: &str,
        mode: ExecutionMode,
    ) -> Result<Self, ComputeError> {
        let actual = actual_device.trim().to_ascii_uppercase();
        let matches = match requested {
            OpenVinoDeviceTarget::Cpu => actual == "CPU",
            OpenVinoDeviceTarget::Gpu => actual.starts_with("GPU"),
            OpenVinoDeviceTarget::Npu => actual == "NPU",
        };
        if !matches {
            return Err(ComputeError::BackendUnavailable(
                "OpenVINO device target mismatch: no silent fallback",
            ));
        }
        Ok(Self {
            requested,
            actual_device: Some(actual_device.to_string()),
            mode,
            status: VerificationStatus::DeviceOk,
        })
    }

    /// A real NPU run must stay NPU. If a caller reports a CPU or GPU path after
    /// an NPU request, this returns the explicit refusal and never a receipt
    /// claiming NPU success.
    pub fn validate_npu_no_fallback(
        &self,
        fallback_device: &str,
    ) -> Result<(), ComputeError> {
        if self.requested != OpenVinoDeviceTarget::Npu {
            return Ok(());
        }
        if self.actual_device.is_none() {
            return Err(ComputeError::BackendUnavailable(
                "NPU request has no device receipt; refusing to report NPU success",
            ));
        }
        let fallback = fallback_device.trim().to_ascii_uppercase();
        if fallback == "CPU" || fallback.starts_with("GPU") {
            return Err(ComputeError::BackendUnavailable(
                "NPU request fell back to CPU/GPU; refusing to report NPU success",
            ));
        }
        Ok(())
    }
}

static SUBGROUP_PARAMS: &[ParamBound] = &[
    ParamBound::DiscreteU32 {
        name: "subgroup_size",
        values: &[8, 16],
    },
    ParamBound::U32Range {
        name: "local_size",
        min: 64,
        max: 1024,
        step: 64,
    },
    ParamBound::BoolFlag {
        name: "xmx_dot_product",
    },
];

static SUBGROUP_32_PARAMS: &[ParamBound] = &[
    ParamBound::DiscreteU32 {
        name: "subgroup_size",
        values: &[16, 32],
    },
    ParamBound::U32Range {
        name: "local_size",
        min: 64,
        max: 1024,
        step: 64,
    },
    ParamBound::BoolFlag {
        name: "xmx_dot_product",
    },
];

static XMX_PARAMS: &[ParamBound] = &[
    ParamBound::DiscreteU32 {
        name: "subgroup_size",
        values: &[16, 32],
    },
    ParamBound::DiscreteU32 {
        name: "xmx_slices",
        values: &[1, 2, 4, 8],
    },
    ParamBound::U32Range {
        name: "p_core_budget",
        min: 1,
        max: 16,
        step: 1,
    },
];

const fn candidate(
    id: &'static str,
    params: &'static [ParamBound],
    smem: u32,
    threads: u32,
) -> CandidateSpec {
    CandidateSpec {
        id,
        algorithm_id: "pixel_fusion",
        backend: Backend::Sycl,
        kernel_entry: PIXEL_FUSION_ENTRY,
        precision: Precision::Fp32,
        params,
        max_shared_mem_bytes: smem,
        max_threads_per_group: threads,
        status: VerificationStatus::Designed,
    }
}

/// Bounded SYCL candidate space for UHD / Iris Xe / Arc / Core Ultra.
pub static INTEL_CANDIDATES: &[CandidateSpec] = &[
    candidate("sycl.uhd.sg8", SUBGROUP_PARAMS, 16 * 1024, 256),
    candidate("sycl.uhd.sg16", SUBGROUP_PARAMS, 16 * 1024, 256),
    candidate("sycl.iris_xe.sg16", SUBGROUP_PARAMS, 32 * 1024, 512),
    candidate("sycl.iris_xe.sg32", SUBGROUP_32_PARAMS, 32 * 1024, 512),
    candidate("sycl.arc.sg16", XMX_PARAMS, 48 * 1024, 1024),
    candidate("sycl.arc.sg32.xmx", XMX_PARAMS, 48 * 1024, 1024),
    candidate("sycl.core_ultra.sg16.xmx", XMX_PARAMS, 64 * 1024, 1024),
    candidate("sycl.core_ultra.sg32.xmx", XMX_PARAMS, 64 * 1024, 1024),
];

// ---------------------------------------------------------------------------
// Process-level context and module cache
// ---------------------------------------------------------------------------

/// One Level Zero driver/device/context triple, opened once per process.
struct LevelZeroContext {
    api: ZeApi,
    #[allow(dead_code)]
    driver: *mut c_void,
    device: *mut c_void,
    context: *mut c_void,
    capabilities: IntelCapabilities,
}

// The handles are opaque loader-owned pointers; the context is used from the
// backend thread and guarded by process-level caches.
unsafe impl Send for LevelZeroContext {}
unsafe impl Sync for LevelZeroContext {}

impl LevelZeroContext {
    fn open() -> Result<Self, ComputeError> {
        let api = ze_api()?;
        if unsafe { (api.init)(0) } != 0 {
            return Err(ComputeError::BackendUnavailable("zeInit failed"));
        }
        let driver = unsafe { first_driver(&api)? };
        let device = unsafe { first_device(&api, driver)? };
        unsafe {
            let mut properties = ZeDevicePropertiesBuffer::zeroed();
            let head = properties.0.as_mut_ptr() as *mut ZeDevicePropertiesHead;
            (*head).stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            (*head).p_next = std::ptr::null_mut();
            if (api.device_get_properties)(device, properties.0.as_mut_ptr() as *mut c_void) != 0 {
                return Err(ComputeError::BackendUnavailable(
                    "zeDeviceGetProperties failed",
                ));
            }
        }

        let desc = ZeContextDesc {
            stype: ZE_STRUCTURE_TYPE_CONTEXT_DESC,
            p_next: std::ptr::null(),
            flags: 0,
        };
        let mut context: *mut c_void = std::ptr::null_mut();
        unsafe {
            if (api.context_create)(driver, &desc, &mut context) != 0 || context.is_null() {
                return Err(ComputeError::BackendUnavailable("zeContextCreate failed"));
            }
        }

        Ok(Self {
            api,
            driver,
            device,
            context,
            capabilities: conservative_capabilities(),
        })
    }

    fn shared() -> Result<Arc<Self>, ComputeError> {
        static LEVEL_ZERO_CONTEXT: OnceLock<Result<Arc<LevelZeroContext>, ComputeError>> =
            OnceLock::new();
        LEVEL_ZERO_CONTEXT
            .get_or_init(|| LevelZeroContext::open().map(Arc::new))
            .as_ref()
            .map(Arc::clone)
            .map_err(Clone::clone)
    }

    /// Returns the process-wide loaded module for `key`, creating it once.
    fn load_module(
        &self,
        key: ModuleKey,
        bytes: &[u8],
    ) -> Result<Arc<LoadedZeModule>, ComputeError> {
        static ZE_MODULES: OnceLock<Mutex<HashMap<ModuleKey, Arc<LoadedZeModule>>>> =
            OnceLock::new();
        let cache = ZE_MODULES.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = cache.lock().map_err(|_| {
            ComputeError::BackendUnavailable("Level Zero module cache is poisoned")
        })?;
        if let Some(module) = guard.get(&key) {
            return Ok(Arc::clone(module));
        }
        // `zeModuleCreate` runs under the cache lock so one image is never
        // compiled into two modules concurrently.
        let module = Arc::new(unsafe {
            LoadedZeModule::load(self.api, self.context, self.device, bytes)?
        });
        guard.insert(key, Arc::clone(&module));
        Ok(module)
    }
}

/// Reads the first driver, with a defensive cap on a bogus device count.
unsafe fn first_driver(api: &ZeApi) -> Result<*mut c_void, ComputeError> {
    let mut count = 0u32;
    if unsafe { (api.driver_get)(&mut count, std::ptr::null_mut()) } != 0 || count == 0 {
        return Err(ComputeError::BackendUnavailable(
            "no Level Zero drivers reported",
        ));
    }
    let capacity = count.min(64).max(1) as usize;
    let mut drivers = vec![std::ptr::null_mut::<c_void>(); capacity];
    let mut written = capacity as u32;
    if unsafe { (api.driver_get)(&mut written, drivers.as_mut_ptr()) } != 0 {
        return Err(ComputeError::BackendUnavailable("zeDriverGet failed"));
    }
    let driver = drivers.first().copied().unwrap_or(std::ptr::null_mut());
    if driver.is_null() {
        return Err(ComputeError::BackendUnavailable(
            "zeDriverGet returned a null driver",
        ));
    }
    Ok(driver)
}

/// Reads the first device of `driver`, with the same defensive cap.
unsafe fn first_device(api: &ZeApi, driver: *mut c_void) -> Result<*mut c_void, ComputeError> {
    let mut count = 0u32;
    if unsafe { (api.device_get)(driver, &mut count, std::ptr::null_mut()) } != 0 || count == 0 {
        return Err(ComputeError::BackendUnavailable(
            "no Level Zero devices reported",
        ));
    }
    let capacity = count.min(64).max(1) as usize;
    let mut devices = vec![std::ptr::null_mut::<c_void>(); capacity];
    let mut written = capacity as u32;
    if unsafe { (api.device_get)(driver, &mut written, devices.as_mut_ptr()) } != 0 {
        return Err(ComputeError::BackendUnavailable("zeDeviceGet failed"));
    }
    let device = devices.first().copied().unwrap_or(std::ptr::null_mut());
    if device.is_null() {
        return Err(ComputeError::BackendUnavailable(
            "zeDeviceGet returned a null device",
        ));
    }
    Ok(device)
}

/// Conservative capabilities: do not claim XMX/subgroup features that were not
/// read from a real extension query. Reaching this point means a real
/// `zeDeviceGetProperties` call succeeded.
fn conservative_capabilities() -> IntelCapabilities {
    IntelCapabilities {
        device_class: IntelDeviceClass::Unknown,
        subgroup_sizes: 0,
        max_subgroup_size: 0,
        local_mem_size: 0,
        max_work_group_size: [0, 0, 0],
        xmx_slices: 0,
        p_cores: 1,
        e_cores: 0,
    }
}

/// Identity of a compiled module in the process-wide cache.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum ModuleKey {
    Path(PathBuf),
    Memory { len: usize, hash: u64 },
}

impl ModuleKey {
    fn memory(bytes: &[u8]) -> Self {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        bytes.hash(&mut hasher);
        Self::Memory {
            len: bytes.len(),
            hash: hasher.finish(),
        }
    }
}

/// A `ze_module_handle_t` plus its resolved `pixel_fusion` kernel. Owned by the
/// process-wide cache and destroyed exactly once, on cache teardown.
struct LoadedZeModule {
    module: *mut c_void,
    kernel: *mut c_void,
    api: ZeApi,
    /// Serializes argument binding + submission for this kernel. The module is
    /// process-wide, so two backend instances on different threads must not
    /// mutate the same `ze_kernel_handle_t` concurrently.
    dispatch_lock: Mutex<()>,
}

impl LoadedZeModule {
    unsafe fn load(
        api: ZeApi,
        context: *mut c_void,
        device: *mut c_void,
        bytes: &[u8],
    ) -> Result<Self, ComputeError> {
        if bytes.is_empty() {
            return Err(ComputeError::BackendUnavailable(SYCL_KERNEL_UNAVAILABLE));
        }
        let format = module_format(bytes);
        // No build flags: a ZEBIN is already compiled, and a SPIR-V image
        // carries its own requirements. Passing frontend flags such as
        // `-cl-std` here is rejected by some downstream JITs.
        let desc = ZeModuleDesc {
            stype: ZE_STRUCTURE_TYPE_MODULE_DESC,
            p_next: std::ptr::null(),
            format,
            input_size: bytes.len(),
            p_input_module: bytes.as_ptr(),
            p_build_flags: std::ptr::null(),
            p_constants: std::ptr::null(),
        };
        let mut module: *mut c_void = std::ptr::null_mut();
        // `phBuildLog` is optional; passing null avoids an unread build-log
        // handle that this table has no `zeModuleBuildLogDestroy` for.
        if unsafe {
            (api.module_create)(
                context,
                device,
                &desc,
                &mut module,
                std::ptr::null_mut(),
            )
        } != 0
            || module.is_null()
        {
            return Err(ComputeError::BackendUnavailable(
                "zeModuleCreate rejected the SPIR-V/ZEBIN image",
            ));
        }

        let entry = CString::new(PIXEL_FUSION_ENTRY).expect("kernel entry has no NUL");
        let kernel_desc = ZeKernelDesc {
            stype: ZE_STRUCTURE_TYPE_KERNEL_DESC,
            p_next: std::ptr::null(),
            flags: 0,
            p_kernel_name: entry.as_ptr(),
        };
        let mut kernel: *mut c_void = std::ptr::null_mut();
        if unsafe { (api.kernel_create)(module, &kernel_desc, &mut kernel) } != 0
            || kernel.is_null()
        {
            unsafe {
                let _ = (api.module_destroy)(module);
            }
            return Err(ComputeError::BackendUnavailable(
                "pixel_fusion kernel entry missing from the Intel module",
            ));
        }
        Ok(Self {
            module,
            kernel,
            api,
            dispatch_lock: Mutex::new(()),
        })
    }
}

impl Drop for LoadedZeModule {
    fn drop(&mut self) {
        unsafe {
            if !self.kernel.is_null() {
                let _ = (self.api.kernel_destroy)(self.kernel);
            }
            if !self.module.is_null() {
                let _ = (self.api.module_destroy)(self.module);
            }
        }
        self.kernel = std::ptr::null_mut();
        self.module = std::ptr::null_mut();
    }
}

unsafe impl Send for LoadedZeModule {}
unsafe impl Sync for LoadedZeModule {}

/// SPIR-V modules start with the little-endian magic `0x07230203`; anything
/// else is handed to the driver as a native (ZEBIN) image.
pub fn module_format(bytes: &[u8]) -> u32 {
    const SPIRV_MAGIC: [u8; 4] = [0x03, 0x02, 0x23, 0x07];
    if bytes.starts_with(&SPIRV_MAGIC) {
        ZE_MODULE_FORMAT_IL_SPIRV
    } else {
        ZE_MODULE_FORMAT_NATIVE
    }
}

// ---------------------------------------------------------------------------
// RAII Level Zero objects and device-memory pool
// ---------------------------------------------------------------------------

/// RAII owner of one `zeMemAllocDevice` allocation. Dropping it always calls
/// `zeMemFree`, so every error path in the dispatcher releases VRAM.
struct ZeDeviceMem {
    ptr: *mut c_void,
    bytes: usize,
    api: ZeApi,
    context: *mut c_void,
}

impl ZeDeviceMem {
    fn allocate(
        api: ZeApi,
        context: *mut c_void,
        device: *mut c_void,
        bytes: usize,
    ) -> Result<Self, ComputeError> {
        let bytes = bytes.max(1);
        let desc = ZeDeviceMemAllocDesc {
            stype: ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
            p_next: std::ptr::null(),
            flags: 0,
            ordinal: 0,
        };
        let mut ptr: *mut c_void = std::ptr::null_mut();
        if unsafe { (api.mem_alloc_device)(context, &desc, bytes, 0, device, &mut ptr) } != 0
            || ptr.is_null()
        {
            return Err(ComputeError::BackendUnavailable("zeMemAllocDevice failed"));
        }
        Ok(Self {
            ptr,
            bytes,
            api,
            context,
        })
    }
}

impl Drop for ZeDeviceMem {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.api.mem_free)(self.context, self.ptr);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

unsafe impl Send for ZeDeviceMem {}
unsafe impl Sync for ZeDeviceMem {}

/// Telemetry for the real device-memory pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZeDevicePoolStats {
    /// `zeMemAllocDevice` calls not satisfied from the idle list.
    pub device_allocations: u64,
    /// Requirements satisfied by an idle allocation.
    pub device_reuses: u64,
    /// Idle allocations retained for the next dispatch.
    pub pooled_buffers: usize,
    /// Total bytes retained in the idle list.
    pub pooled_bytes: usize,
}

/// Best-fit pool over real `zeMemAllocDevice` allocations. A buffer is handed
/// to the dispatcher as a [`ZeDeviceMem`]; on success it is recycled here, and
/// on any error path its `Drop` frees it.
struct ZeDevicePool {
    idle: Vec<ZeDeviceMem>,
    allocations: u64,
    reuses: u64,
    max_idle: usize,
}

impl ZeDevicePool {
    fn new() -> Self {
        Self {
            idle: Vec::new(),
            allocations: 0,
            reuses: 0,
            max_idle: 8,
        }
    }

    fn acquire(
        &mut self,
        api: ZeApi,
        context: *mut c_void,
        device: *mut c_void,
        bytes: usize,
    ) -> Result<ZeDeviceMem, ComputeError> {
        let bytes = bytes.max(1);
        let best = self
            .idle
            .iter()
            .enumerate()
            .filter(|(_, idle)| idle.bytes >= bytes)
            .min_by_key(|(_, idle)| idle.bytes)
            .map(|(index, _)| index);
        if let Some(index) = best {
            self.reuses += 1;
            return Ok(self.idle.swap_remove(index));
        }
        self.allocations += 1;
        ZeDeviceMem::allocate(api, context, device, bytes)
    }

    fn recycle(&mut self, buffer: ZeDeviceMem) {
        if self.idle.len() < self.max_idle {
            self.idle.push(buffer);
        }
        // Otherwise `buffer` is dropped here, which calls `zeMemFree`.
    }

    fn trim(&mut self) {
        self.idle.clear();
    }

    fn stats(&self) -> ZeDevicePoolStats {
        ZeDevicePoolStats {
            device_allocations: self.allocations,
            device_reuses: self.reuses,
            pooled_buffers: self.idle.len(),
            pooled_bytes: self.idle.iter().map(|buffer| buffer.bytes).sum(),
        }
    }
}

/// RAII owner of one `ze_command_queue_handle_t`.
struct ZeCommandQueue {
    handle: *mut c_void,
    api: ZeApi,
}

impl ZeCommandQueue {
    fn create(
        api: ZeApi,
        context: *mut c_void,
        device: *mut c_void,
    ) -> Result<Self, ComputeError> {
        let desc = ZeCommandQueueDesc {
            stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
            p_next: std::ptr::null(),
            ordinal: ZE_COMPUTE_QUEUE_GROUP_ORDINAL,
            index: 0,
            flags: 0,
            mode: 0,
            priority: 0,
        };
        let mut handle: *mut c_void = std::ptr::null_mut();
        if unsafe { (api.command_queue_create)(context, device, &desc, &mut handle) } != 0
            || handle.is_null()
        {
            return Err(ComputeError::BackendUnavailable(
                "zeCommandQueueCreate failed",
            ));
        }
        Ok(Self { handle, api })
    }
}

impl Drop for ZeCommandQueue {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = (self.api.command_queue_destroy)(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

unsafe impl Send for ZeCommandQueue {}
unsafe impl Sync for ZeCommandQueue {}

/// RAII owner of one `ze_command_list_handle_t`.
struct ZeCommandList {
    handle: *mut c_void,
    api: ZeApi,
}

impl ZeCommandList {
    fn create(
        api: ZeApi,
        context: *mut c_void,
        device: *mut c_void,
    ) -> Result<Self, ComputeError> {
        let desc = ZeCommandListDesc {
            stype: ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
            p_next: std::ptr::null(),
            command_queue_group_ordinal: ZE_COMPUTE_QUEUE_GROUP_ORDINAL,
            flags: 0,
        };
        let mut handle: *mut c_void = std::ptr::null_mut();
        if unsafe { (api.command_list_create)(context, device, &desc, &mut handle) } != 0
            || handle.is_null()
        {
            return Err(ComputeError::BackendUnavailable(
                "zeCommandListCreate failed",
            ));
        }
        Ok(Self { handle, api })
    }
}

impl Drop for ZeCommandList {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = (self.api.command_list_destroy)(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

unsafe impl Send for ZeCommandList {}
unsafe impl Sync for ZeCommandList {}

/// RAII owner of one `ze_event_pool_handle_t`.
struct ZeEventPool {
    handle: *mut c_void,
    api: ZeApi,
}

impl ZeEventPool {
    fn create(
        api: ZeApi,
        context: *mut c_void,
        device: *mut c_void,
    ) -> Result<Self, ComputeError> {
        let desc = ZeEventPoolDesc {
            stype: ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,
            p_next: std::ptr::null(),
            flags: ZE_EVENT_POOL_FLAG_HOST_VISIBLE,
            count: 1,
        };
        let mut devices = [device];
        let mut handle: *mut c_void = std::ptr::null_mut();
        if unsafe {
            (api.event_pool_create)(context, &desc, 1, devices.as_mut_ptr(), &mut handle)
        } != 0
            || handle.is_null()
        {
            return Err(ComputeError::BackendUnavailable("zeEventPoolCreate failed"));
        }
        Ok(Self { handle, api })
    }
}

impl Drop for ZeEventPool {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = (self.api.event_pool_destroy)(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

unsafe impl Send for ZeEventPool {}
unsafe impl Sync for ZeEventPool {}

/// RAII owner of one `ze_event_handle_t`.
struct ZeEvent {
    handle: *mut c_void,
    api: ZeApi,
}

impl ZeEvent {
    fn create(api: ZeApi, pool: *mut c_void) -> Result<Self, ComputeError> {
        let desc = ZeEventDesc {
            index: 0,
            signal: ZE_EVENT_SCOPE_FLAG_HOST,
            wait: 0,
        };
        let mut handle: *mut c_void = std::ptr::null_mut();
        if unsafe { (api.event_create)(pool, &desc, &mut handle) } != 0 || handle.is_null() {
            return Err(ComputeError::BackendUnavailable("zeEventCreate failed"));
        }
        Ok(Self { handle, api })
    }
}

impl Drop for ZeEvent {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = (self.api.event_destroy)(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

unsafe impl Send for ZeEvent {}
unsafe impl Sync for ZeEvent {}

// ---------------------------------------------------------------------------
// Host-side encoding
// ---------------------------------------------------------------------------

/// One encoded dispatch: the 336-byte ordered uniform block plus the LUT blob
/// the kernel reads through that block's offsets.
#[derive(Clone, Debug, PartialEq)]
pub struct SyclFusionEncoding {
    pub uniforms: FusionUniforms,
    pub lut_blob: Vec<u8>,
}

/// Encodes a fusion exactly like the CUDA and HIP twins do: ordered
/// `PixelFusionOp` descriptors with repeated stages preserved, absolute LUT
/// offsets into one blob, and the real frame dimensions.
pub fn encode_fusion(
    width: u32,
    height: u32,
    fusion: &PixelStageFusion,
) -> Result<SyclFusionEncoding, ComputeError> {
    let (ops, lut_blob) = encode_stages(fusion)?;
    let uniforms = fusion_uniforms(width, height, SYCL_VECTOR_LOAD, &ops)?;
    Ok(SyclFusionEncoding { uniforms, lut_blob })
}

/// Two-dimensional work-item extent covering every pixel once. The kernel
/// multiplies `get_global_id(0)` by `vector_load`, so the X extent is in
/// work-items, not pixels.
fn launch_work_size(width: u32, height: u32, vector_load: u32) -> (u32, u32, u32) {
    let span = vector_load.max(1);
    (width.div_ceil(span).max(1), height.max(1), 1)
}

/// `zeKernelSetArgumentValue` for one pointer-sized kernel argument.
unsafe fn set_kernel_pointer(
    api: ZeApi,
    kernel: *mut c_void,
    index: u32,
    ptr: *mut c_void,
) -> Result<(), ComputeError> {
    let mut value = ptr;
    let status = unsafe {
        (api.kernel_set_argument_value)(
            kernel,
            index,
            std::mem::size_of::<*mut c_void>(),
            &mut value as *mut *mut c_void as *const c_void,
        )
    };
    if status != 0 {
        return Err(ComputeError::BackendUnavailable(
            "zeKernelSetArgumentValue failed",
        ));
    }
    Ok(())
}

/// `zeKernelSetArgumentValue` for the by-value 336-byte uniform block.
unsafe fn set_kernel_uniforms(
    api: ZeApi,
    kernel: *mut c_void,
    index: u32,
    uniforms: &FusionUniforms,
) -> Result<(), ComputeError> {
    let status = unsafe {
        (api.kernel_set_argument_value)(
            kernel,
            index,
            std::mem::size_of::<FusionUniforms>(),
            uniforms as *const FusionUniforms as *const c_void,
        )
    };
    if status != 0 {
        return Err(ComputeError::BackendUnavailable(
            "zeKernelSetArgumentValue failed for PixelFusionUniforms",
        ));
    }
    Ok(())
}

/// `zeCommandListAppendMemoryCopy`, optionally signaling `signal`.
unsafe fn append_copy(
    api: ZeApi,
    list: *mut c_void,
    dst: *mut c_void,
    src: *const c_void,
    len: usize,
    signal: *mut c_void,
) -> Result<(), ComputeError> {
    let status = unsafe {
        (api.command_list_append_memory_copy)(
            list,
            dst,
            src,
            len,
            signal,
            0,
            std::ptr::null_mut(),
        )
    };
    if status != 0 {
        return Err(ComputeError::BackendUnavailable(
            "zeCommandListAppendMemoryCopy failed",
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Module discovery and ABI attestation
// ---------------------------------------------------------------------------

fn module_manifest_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(SYCL_MODULE_MANIFEST_SUFFIX);
    PathBuf::from(name)
}

fn module_abi_from_manifest(text: &str) -> Option<&str> {
    text.lines()
        .filter_map(|line| line.split_once('='))
        .find(|(key, _)| key.trim() == "abi")
        .map(|(_, value)| value.trim())
}

/// Refuses a discovered module whose manifest is missing or attests a
/// different argument layout. Launching the 336-byte block against an unknown
/// kernel would be undefined behaviour.
fn verify_module_manifest(path: &Path) -> Result<(), ComputeError> {
    let manifest = module_manifest_path(path);
    let text = std::fs::read_to_string(&manifest).map_err(|_| {
        ComputeError::BackendUnavailable(
            "Intel module manifest is missing: rebuild with scripts/build_intel_sycl.ps1",
        )
    })?;
    match module_abi_from_manifest(&text) {
        Some(abi) if abi == SYCL_MODULE_ABI => Ok(()),
        Some(_) => Err(ComputeError::BackendUnavailable(
            "Intel module manifest reports a different kernel ABI; rebuild from the 336-byte PixelFusionUniforms kernel",
        )),
        None => Err(ComputeError::BackendUnavailable(
            "Intel module manifest has no abi= line",
        )),
    }
}

fn module_path_from_environment_or_executable() -> Result<PathBuf, ComputeError> {
    if let Some(value) = std::env::var_os(SYCL_MODULE_ENV) {
        let path = PathBuf::from(value);
        if path.is_file() {
            return Ok(path);
        }
        return Err(ComputeError::BackendUnavailable(
            "AURORA_INTEL_MODULE does not name a readable file",
        ));
    }
    if let Ok(executable) = std::env::current_exe() {
        if let Some(directory) = executable.parent() {
            for name in SYCL_MODULE_FILE_NAMES {
                let candidate = directory.join(name);
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
    }
    Err(ComputeError::BackendUnavailable(SYCL_MODULE_MISSING))
}

// ---------------------------------------------------------------------------
// Public probe and OpenVINO validation
// ---------------------------------------------------------------------------

/// Probe a real Level Zero device through the process-level context. No
/// driver / no device is a typed refusal.
pub fn probe_level_zero() -> Result<IntelCapabilities, ComputeError> {
    let context = LevelZeroContext::shared()?;
    Ok(context.capabilities.clone())
}

/// Validate an OpenVINO target against the runtime's real device list.
/// A requested NPU that is absent is refused; CPU is never reported as NPU.
pub fn validate_openvino_target(
    target: OpenVinoDeviceTarget,
) -> Result<OpenVinoExecutionReceipt, ComputeError> {
    let api = ov_api()?;
    #[cfg(not(any(windows, target_os = "linux")))]
    let _ = api;
    let mut core: *mut std::ffi::c_void = std::ptr::null_mut();
    #[cfg(any(windows, target_os = "linux"))]
    unsafe {
        (api.create)(&mut core);
        if core.is_null() {
            return Err(ComputeError::BackendUnavailable("ie_create failed"));
        }
        // `ie:get_available_devices` returns a comma-separated NUL-terminated
        // device string. A small fixed buffer is enough for CPU/GPU/NPU.
        let mut buffer = [0 as c_char; 256];
        let status = (api.get_available_devices)(core, buffer.as_mut_ptr());
        let devices = as_str(buffer.as_ptr());
        (api.free)(core);
        if status != 0 || devices.is_empty() {
            return Err(ComputeError::BackendUnavailable(
                "OpenVINO reported no available devices",
            ));
        }
        let available: Vec<String> = devices
            .split(',')
            .map(|part| part.trim().to_ascii_uppercase())
            .filter(|part| !part.is_empty())
            .collect();
        let requested = target.as_str();
        let actual = available
            .iter()
            .find(|device| {
                *device == requested
                    || (target == OpenVinoDeviceTarget::Gpu && device.starts_with("GPU"))
            })
            .cloned()
            .ok_or(ComputeError::BackendUnavailable(
                "OpenVINO target device is not available",
            ))?;
        OpenVinoExecutionReceipt::from_actual(target, &actual, ExecutionMode::Strict)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = core;
        Err(ComputeError::BackendUnavailable(OV_UNAVAILABLE))
    }
}

// ---------------------------------------------------------------------------
// ComputeBackend implementation
// ---------------------------------------------------------------------------

enum SyclState {
    Unavailable(&'static str),
    Ready {
        context: Arc<LevelZeroContext>,
        capabilities: IntelCapabilities,
        module: Option<Arc<LoadedZeModule>>,
    },
}

#[derive(Debug)]
struct BufferEntry {
    data: Vec<u8>,
    usage: BufferUsage,
}

/// SYCL / Level Zero implementation of [`ComputeBackend`].
///
/// Construction is inert. A real kernel binary must be supplied by the caller
/// or discovered next to the executable; there is no bundled SPIR-V/ZEBIN and
/// no claim that the `.cl` source can run without a compiled module. Without
/// an actual device and binary, every operation returns `BackendUnavailable`.
pub struct SyclComputeBackend {
    state: SyclState,
    module_bytes: Vec<u8>,
    next_buffer_id: u64,
    next_pipeline_id: u64,
    active: HashMap<BufferId, BufferEntry>,
    free_pool: Vec<Vec<u8>>,
    allocations: u64,
    reuses: u64,
    pipeline_cache: HashMap<PipelineKey, PipelineHandle>,
    hits: u64,
    misses: u64,
    device_pool: ZeDevicePool,
}

impl Default for SyclComputeBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl SyclComputeBackend {
    pub fn new() -> Self {
        Self {
            state: SyclState::Unavailable(SYCL_KERNEL_UNAVAILABLE),
            module_bytes: Vec::new(),
            next_buffer_id: 1,
            next_pipeline_id: 1,
            active: HashMap::new(),
            free_pool: Vec::new(),
            allocations: 0,
            reuses: 0,
            pipeline_cache: HashMap::new(),
            hits: 0,
            misses: 0,
            device_pool: ZeDevicePool::new(),
        }
    }

    /// Install a compiled SPIR-V / ZEBIN image from the caller. Passing the
    /// `.cl` source text is refused: `zeModuleCreate` needs a compiled
    /// artifact. The caller asserts the image speaks the 336-byte
    /// [`FusionUniforms`] ABI; module bytes were produced for it.
    pub fn with_module(mut self, bytes: Vec<u8>) -> Result<Self, ComputeError> {
        if bytes.is_empty() {
            return Err(ComputeError::BackendUnavailable(SYCL_KERNEL_UNAVAILABLE));
        }
        if bytes.starts_with(b"//")
            || bytes.starts_with(b"/*")
            || bytes.starts_with(b"#include")
            || bytes.starts_with(b"__kernel")
        {
            return Err(ComputeError::BackendUnavailable(
                "Intel SYCL module requires compiled SPIR-V/ZEBIN bytes, not OpenCL C source",
            ));
        }
        // Supplying module bytes does not open a Level Zero driver/device;
        // `state` stays `Unavailable` until `open`/`open_with_module` probes
        // real hardware.
        self.module_bytes = bytes;
        Ok(self)
    }

    /// Real Level Zero probe; fails explicitly without a driver or device.
    /// A compiled module is discovered lazily from `AURORA_INTEL_MODULE` or
    /// the executable directory on first dispatch.
    pub fn open() -> Result<Self, ComputeError> {
        let mut backend = Self::new();
        backend.open_in_place()?;
        Ok(backend)
    }

    /// Real Level Zero probe plus an explicit compiled module image. The
    /// module is created eagerly, so a bad image is refused here instead of on
    /// the first frame.
    pub fn open_with_module(bytes: Vec<u8>) -> Result<Self, ComputeError> {
        let mut backend = Self::new().with_module(bytes)?;
        backend.open_in_place()?;
        Ok(backend)
    }

    fn open_in_place(&mut self) -> Result<(), ComputeError> {
        let context = LevelZeroContext::shared()?;
        let capabilities = context.capabilities.clone();
        self.state = SyclState::Ready {
            context,
            capabilities,
            module: None,
        };
        if !self.module_bytes.is_empty() {
            self.ensure_module()?;
        }
        Ok(())
    }

    pub fn capabilities(&self) -> Result<IntelCapabilities, ComputeError> {
        match &self.state {
            SyclState::Ready { capabilities, .. } => Ok(capabilities.clone()),
            SyclState::Unavailable(reason) => Err(ComputeError::BackendUnavailable(reason)),
        }
    }

    pub fn has_kernel_image(&self) -> bool {
        !self.module_bytes.is_empty()
    }

    /// Telemetry for the real device-memory pool (distinct from the host
    /// staging pool reported by [`ComputeBackend::pool_stats`]).
    pub fn device_pool_stats(&self) -> ZeDevicePoolStats {
        self.device_pool.stats()
    }

    /// Drops every idle host staging buffer and device allocation.
    pub fn trim_pool(&mut self) {
        self.free_pool.clear();
        self.device_pool.trim();
    }

    fn unavailable(&self) -> ComputeError {
        match &self.state {
            SyclState::Unavailable(reason) => ComputeError::BackendUnavailable(reason),
            SyclState::Ready { .. } => ComputeError::BackendUnavailable("SYCL device is ready"),
        }
    }

    fn require_kernel(&self) -> Result<(), ComputeError> {
        let loaded = matches!(
            &self.state,
            SyclState::Ready {
                module: Some(_),
                ..
            }
        );
        if self.has_kernel_image() || loaded {
            Ok(())
        } else {
            Err(ComputeError::BackendUnavailable(SYCL_KERNEL_UNAVAILABLE))
        }
    }

    /// Resolves module bytes from the caller's image or from disk, and loads
    /// (or reuses) the process-wide module.
    fn ensure_module(&mut self) -> Result<Arc<LoadedZeModule>, ComputeError> {
        if let SyclState::Ready {
            module: Some(module),
            ..
        } = &self.state
        {
            return Ok(Arc::clone(module));
        }
        let context = match &self.state {
            SyclState::Ready { context, .. } => Arc::clone(context),
            SyclState::Unavailable(reason) => {
                return Err(ComputeError::BackendUnavailable(reason))
            }
        };
        let (key, bytes) = self.resolve_module()?;
        let module = context.load_module(key, &bytes)?;
        if let SyclState::Ready { module: slot, .. } = &mut self.state {
            *slot = Some(Arc::clone(&module));
        }
        Ok(module)
    }

    fn resolve_module(&self) -> Result<(ModuleKey, Vec<u8>), ComputeError> {
        if !self.module_bytes.is_empty() {
            return Ok((ModuleKey::memory(&self.module_bytes), self.module_bytes.clone()));
        }
        let path = module_path_from_environment_or_executable()?;
        verify_module_manifest(&path)?;
        let bytes = std::fs::read(&path).map_err(|_| {
            ComputeError::BackendUnavailable("Intel module file could not be read")
        })?;
        if bytes.is_empty() {
            return Err(ComputeError::BackendUnavailable(SYCL_KERNEL_UNAVAILABLE));
        }
        Ok((ModuleKey::Path(path), bytes))
    }
}

impl ComputeBackend for SyclComputeBackend {
    fn backend(&self) -> Backend {
        Backend::Sycl
    }

    fn probe(&self) -> DeviceProbe {
        let driver_ready = matches!(self.state, SyclState::Ready { .. });
        let kernel_compiled = match &self.state {
            SyclState::Ready { module, .. } => module.is_some() || self.has_kernel_image(),
            SyclState::Unavailable(_) => false,
        };
        DeviceProbe {
            backend: Backend::Sycl,
            driver_ready,
            kernel_compiled,
            fp32: true,
            fp16: false,
            max_width: 16384,
            max_height: 16384,
        }
    }

    fn allocate_buffer(
        &mut self,
        byte_len: usize,
        usage: BufferUsage,
    ) -> Result<BufferId, ComputeError> {
        self.require_kernel()?;
        let best = self
            .free_pool
            .iter()
            .enumerate()
            .filter(|(_, buf)| buf.capacity() >= byte_len)
            .min_by_key(|(_, buf)| buf.capacity())
            .map(|(idx, _)| idx);
        let data = match best {
            Some(idx) => {
                let mut buf = self.free_pool.swap_remove(idx);
                buf.clear();
                buf.resize(byte_len, 0);
                self.reuses += 1;
                buf
            }
            None => {
                self.allocations += 1;
                vec![0u8; byte_len]
            }
        };
        let id = BufferId(self.next_buffer_id);
        self.next_buffer_id += 1;
        self.active.insert(id, BufferEntry { data, usage });
        Ok(id)
    }

    fn release_buffer(&mut self, id: BufferId) -> Result<(), ComputeError> {
        self.require_kernel()?;
        let entry = self
            .active
            .remove(&id)
            .ok_or(ComputeError::BufferNotFound(id))?;
        self.free_pool.push(entry.data);
        Ok(())
    }

    fn upload_buffer(&mut self, id: BufferId, data: &[u8]) -> Result<(), ComputeError> {
        self.require_kernel()?;
        let entry = self
            .active
            .get_mut(&id)
            .ok_or(ComputeError::BufferNotFound(id))?;
        if entry.data.len() != data.len() {
            return Err(ComputeError::BufferSizeMismatch {
                expected: entry.data.len(),
                actual: data.len(),
            });
        }
        entry.data.copy_from_slice(data);
        Ok(())
    }

    fn download_buffer(&self, id: BufferId) -> Result<Vec<u8>, ComputeError> {
        self.require_kernel()?;
        self.active
            .get(&id)
            .map(|entry| entry.data.clone())
            .ok_or(ComputeError::BufferNotFound(id))
    }

    fn get_or_compile_pipeline(
        &mut self,
        fusion: &PixelStageFusion,
    ) -> Result<PipelineHandle, ComputeError> {
        self.require_kernel()?;
        if fusion.is_empty() {
            return Err(ComputeError::EmptyPipeline);
        }
        if fusion.len() > MAX_FUSED_STAGES {
            return Err(ComputeError::InvalidParameter(
                "pixel stage fusion supports at most 16 stages",
            ));
        }
        let key = fusion.pipeline_key();
        if let Some(&handle) = self.pipeline_cache.get(&key) {
            self.hits += 1;
            return Ok(handle);
        }
        self.misses += 1;
        let handle = PipelineHandle(self.next_pipeline_id);
        self.next_pipeline_id += 1;
        self.pipeline_cache.insert(key, handle);
        Ok(handle)
    }

    fn synchronize(&mut self) -> Result<(), ComputeError> {
        // Every dispatch already waits on its signal event
        // (`zeEventHostSynchronize`), so there is no outstanding work here.
        self.require_kernel()
    }

    fn dispatch_pixel_fusion(
        &mut self,
        input: &Image,
        fusion: &PixelStageFusion,
    ) -> Result<(Image, ExecutionReceipt), ComputeError> {
        if !matches!(self.state, SyclState::Ready { .. }) {
            // A supplied image without an opened driver keeps the explicit
            // "cannot dispatch without a real Level Zero module" refusal.
            if self.has_kernel_image() {
                return Err(ComputeError::BackendUnavailable(
                    "SYCL kernel image cannot be dispatched without a real Level Zero module",
                ));
            }
            return Err(self.unavailable());
        }
        input.validate().map_err(ComputeError::InvalidImage)?;
        if fusion.is_empty() {
            return Err(ComputeError::EmptyPipeline);
        }
        // Load (or reuse) the module before the pipeline cache check, because
        // `require_kernel` accepts a discovered module as well as caller bytes.
        let module = self.ensure_module()?;
        let _dispatch_guard = module.dispatch_lock.lock().map_err(|_| {
            ComputeError::BackendUnavailable("Level Zero kernel dispatch lock is poisoned")
        })?;
        let pipeline = self.get_or_compile_pipeline(fusion)?;
        // Rebuilt per dispatch: `pipeline_key` hashes stage kinds, not values.
        let encoding = encode_fusion(input.width, input.height, fusion)?;
        let (api, context, device) = match &self.state {
            SyclState::Ready { context, .. } => (context.api, context.context, context.device),
            SyclState::Unavailable(reason) => {
                return Err(ComputeError::BackendUnavailable(reason))
            }
        };

        let byte_len = input.pixels.len();
        if byte_len == 0 || byte_len % 4 != 0 {
            return Err(ComputeError::InvalidParameter(
                "SYCL fusion source must be non-empty RGBA8",
            ));
        }
        let (work_x, work_y, _) =
            launch_work_size(input.width, input.height, SYCL_VECTOR_LOAD);

        // Device buffers are RAII: every `?` below frees them.
        let src = self.device_pool.acquire(api, context, device, byte_len)?;
        let dst = self.device_pool.acquire(api, context, device, byte_len)?;
        let lut = self
            .device_pool
            .acquire(api, context, device, encoding.lut_blob.len())?;

        unsafe {
            // Argument order mirrors `pixel_fusion_kernel` in
            // `native/cuda/pixel_fusion.cu` and the OpenCL kernel source:
            // src, lut blob, dst, uniforms (by value, 336 bytes).
            set_kernel_pointer(api, module.kernel, 0, src.ptr)?;
            set_kernel_pointer(api, module.kernel, 1, lut.ptr)?;
            set_kernel_pointer(api, module.kernel, 2, dst.ptr)?;
            set_kernel_uniforms(api, module.kernel, 3, &encoding.uniforms)?;
        }

        // A driver-proposed group size is only an optimisation; the kernel is
        // bounds-checked. When `zeKernelSetGroupSize` is available it is always
        // called, falling back to a guaranteed-valid 1x1x1 group. `ze_group_count_t`
        // is a *group* count, so it is derived from the chosen group size.
        let (mut group_x, mut group_y, mut group_z) = (work_x, work_y, 1u32);
        if let Some(set) = api.set_group_size {
            let mut sx = 1u32;
            let mut sy = 1u32;
            let mut sz = 1u32;
            if let Some(suggest) = api.suggest_group_size {
                let status = unsafe {
                    (suggest)(module.kernel, work_x, work_y, 1, &mut sx, &mut sy, &mut sz)
                };
                if status != 0 || sx == 0 || sy == 0 || sz == 0 {
                    sx = 1;
                    sy = 1;
                    sz = 1;
                }
            }
            unsafe {
                // Force a 2D launch: a z group size above one would make
                // several work-items write the same pixel.
                let _ = (set)(module.kernel, sx, sy, 1);
            }
            group_x = work_x.div_ceil(sx).max(1);
            group_y = work_y.div_ceil(sy).max(1);
            group_z = 1;
        }

        let queue = ZeCommandQueue::create(api, context, device)?;
        let list = ZeCommandList::create(api, context, device)?;
        let (_pool, event) = {
            let pool = ZeEventPool::create(api, context, device)?;
            let event = ZeEvent::create(api, pool.handle)?;
            (pool, event)
        };
        let mut output = vec![0u8; byte_len];

        unsafe {
            append_copy(
                api,
                list.handle,
                src.ptr,
                input.pixels.as_ptr() as *const c_void,
                byte_len,
                std::ptr::null_mut(),
            )?;
            append_copy(
                api,
                list.handle,
                lut.ptr,
                encoding.lut_blob.as_ptr() as *const c_void,
                encoding.lut_blob.len(),
                std::ptr::null_mut(),
            )?;
            let group = ZeGroupCount {
                x: group_x,
                y: group_y,
                z: group_z,
            };
            if (api.command_list_append_launch_kernel)(
                list.handle,
                module.kernel,
                &group,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
            ) != 0
            {
                return Err(ComputeError::BackendUnavailable(
                    "zeCommandListAppendLaunchKernel failed",
                ));
            }
            // The readback copy signals the host-visible event, so a single
            // wait covers the copy, the kernel and the destination read.
            append_copy(
                api,
                list.handle,
                output.as_mut_ptr() as *mut c_void,
                dst.ptr as *const c_void,
                byte_len,
                event.handle,
            )?;
            if (api.command_list_close)(list.handle) != 0 {
                return Err(ComputeError::BackendUnavailable(
                    "zeCommandListClose failed",
                ));
            }
            let mut lists = [list.handle];
            if (api.command_queue_execute)(
                queue.handle,
                1,
                lists.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != 0
            {
                return Err(ComputeError::BackendUnavailable(
                    "zeCommandQueueExecuteCommandLists failed",
                ));
            }
            if (api.event_host_synchronize)(event.handle, u64::MAX) != 0 {
                // Drain before the RAII guards destroy the queue/list, so no
                // command is still in flight when its handles disappear.
                let _ = (api.command_queue_synchronize)(queue.handle, u64::MAX);
                return Err(ComputeError::BackendUnavailable(
                    "zeEventHostSynchronize failed",
                ));
            }
        }

        // Success: keep the three allocations for the next frame.
        self.device_pool.recycle(src);
        self.device_pool.recycle(dst);
        self.device_pool.recycle(lut);

        let receipt = ExecutionReceipt {
            backend: Backend::Sycl,
            pipeline,
            fused_stages: fusion.len(),
            pixel_count: input.pixel_count(),
            memory_passes: 1,
            bytes_read: byte_len as u64,
            bytes_written: byte_len as u64,
        };
        Ok((
            Image {
                width: input.width,
                height: input.height,
                pixels: output,
            },
            receipt,
        ))
    }

    fn pool_stats(&self) -> BufferPoolStats {
        BufferPoolStats {
            allocations: self.allocations,
            reuses: self.reuses,
            active_buffers: self.active.len(),
            pooled_buffers: self.free_pool.len(),
            pooled_bytes: self.free_pool.iter().map(Vec::capacity).sum(),
        }
    }

    fn pipeline_cache_stats(&self) -> PipelineCacheStats {
        PipelineCacheStats {
            hits: self.hits,
            misses: self.misses,
            cached_pipelines: self.pipeline_cache.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute_backend::PixelOp;
    use crate::cuda_backend::{OP_BRIGHTNESS, OP_LUT1D, OP_LUT3D};

    fn synthetic_rgba8(width: u32, height: u32) -> Image {
        let mut pixels = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                let index = y * width + x;
                pixels.extend_from_slice(&[
                    ((x * 29 + y * 13) % 256) as u8,
                    ((x * 7 + y * 41 + 85) % 256) as u8,
                    ((x * 53 + y * 19 + 170) % 256) as u8,
                    ((index * 17) % 256) as u8,
                ]);
            }
        }
        Image::new(width, height, pixels).expect("valid synthetic image")
    }

    fn s_curve_lut1d() -> PixelOp {
        let mut r = Box::new([0u8; 256]);
        let mut g = Box::new([0u8; 256]);
        let mut b = Box::new([0u8; 256]);
        for i in 0..256 {
            let x = i as f32 / 255.0;
            let s = x * x * (3.0 - 2.0 * x);
            r[i] = ((s * 1.04).min(1.0) * 255.0).round() as u8;
            g[i] = (s * 255.0).round() as u8;
            b[i] = ((s * 0.96) * 255.0).round() as u8;
        }
        PixelOp::Lut1D { r, g, b }
    }

    fn warm_lut3d(size: usize) -> PixelOp {
        let denom = (size - 1) as f32;
        let mut table = Vec::with_capacity(size * size * size);
        for bi in 0..size {
            for gi in 0..size {
                for ri in 0..size {
                    let r = ri as f32 / denom;
                    let g = gi as f32 / denom;
                    let b = bi as f32 / denom;
                    table.push([
                        (r * 1.05 + 0.02 * (1.0 - r)).clamp(0.0, 1.0),
                        g,
                        (b * 0.92).clamp(0.0, 1.0),
                    ]);
                }
            }
        }
        PixelOp::Lut3D { size, table }
    }

    /// Ordered chain with a repeated stage, a 1D LUT and a 3D LUT, so the
    /// encoded descriptor array has to preserve order and absolute offsets.
    fn ordered_chain() -> PixelStageFusion {
        PixelStageFusion::from_stages(vec![
            PixelOp::Brightness { delta: 0.08 },
            s_curve_lut1d(),
            warm_lut3d(3),
            PixelOp::Brightness { delta: -0.04 },
        ])
        .expect("valid chain")
    }

    fn spirv_stub() -> Vec<u8> {
        vec![0x03, 0x02, 0x23, 0x07, 0x00, 0x00, 0x00, 0x00]
    }

    #[test]
    fn library_names_are_platform_conditional() {
        #[cfg(windows)]
        {
            assert_eq!(LEVEL_ZERO_LIBRARY, "ze_loader.dll");
            assert_eq!(OPENVINO_LIBRARY, "openvino_c.dll");
        }
        #[cfg(target_os = "linux")]
        {
            assert_eq!(LEVEL_ZERO_LIBRARY, "libze_loader.so");
            assert_eq!(OPENVINO_LIBRARY, "libopenvino_c.so");
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            assert_eq!(LEVEL_ZERO_LIBRARY, "ze_loader");
            assert_eq!(OPENVINO_LIBRARY, "openvino_c");
        }
        let _ = (LEVEL_ZERO_LIBRARY, OPENVINO_LIBRARY);
    }

    #[test]
    fn level_zero_symbol_table_is_unique_and_covers_the_executor() {
        assert_eq!(REQUIRED_ZE_SYMBOLS.len(), 28);
        let unique: std::collections::HashSet<_> = REQUIRED_ZE_SYMBOLS.iter().collect();
        assert_eq!(
            unique.len(),
            REQUIRED_ZE_SYMBOLS.len(),
            "duplicate Level Zero symbol in the resolution table"
        );
        for name in REQUIRED_ZE_SYMBOLS {
            assert!(name.starts_with("ze"), "not a ze_* symbol: {name}");
            assert!(!name.is_empty());
        }
        // The full executor path: enumerate, create, launch, synchronize.
        for required in [
            "zeInit",
            "zeDriverGet",
            "zeDeviceGet",
            "zeDeviceGetProperties",
            "zeContextCreate",
            "zeModuleCreate",
            "zeKernelCreate",
            "zeKernelSetArgumentValue",
            "zeMemAllocDevice",
            "zeMemFree",
            "zeCommandQueueCreate",
            "zeCommandQueueExecuteCommandLists",
            "zeCommandQueueSynchronize",
            "zeCommandListCreate",
            "zeCommandListAppendMemoryCopy",
            "zeCommandListAppendLaunchKernel",
            "zeEventPoolCreate",
            "zeEventCreate",
            "zeEventHostSynchronize",
        ] {
            assert!(
                REQUIRED_ZE_SYMBOLS.contains(&required),
                "missing Level Zero executor symbol: {required}"
            );
        }
    }

    #[test]
    fn level_zero_and_openvino_symbols_are_resolved_by_name() {
        // These names are the exact exported C ABI symbols; keeping them as
        // literals avoids an SDK/import library at build time.
        let ov_symbols = [
            "ie_create",
            "ie_free",
            "ie_get_available_devices",
            "ie_get_property",
        ];
        assert!(ov_symbols.iter().all(|name| name.starts_with("ie_")));
        assert!(REQUIRED_ZE_SYMBOLS.contains(&"zeInit"));
    }

    #[test]
    fn module_format_detects_spirv_and_native_images() {
        assert_eq!(
            module_format(&spirv_stub()),
            ZE_MODULE_FORMAT_IL_SPIRV,
            "SPIR-V magic must select the IL format"
        );
        assert_eq!(
            module_format(&[0x7f, b'E', b'L', b'F']),
            ZE_MODULE_FORMAT_NATIVE,
            "a non-SPIR-V image is offered to the driver as native ZEBIN"
        );
        assert_ne!(ZE_MODULE_FORMAT_IL_SPIRV, ZE_MODULE_FORMAT_NATIVE);
        assert_eq!(module_format(&[]), ZE_MODULE_FORMAT_NATIVE);
    }

    #[test]
    fn fusion_encoding_is_the_ordered_336_byte_block_with_lut_offsets() {
        assert_eq!(std::mem::size_of::<FusionUniforms>(), 336);
        let fusion = ordered_chain();
        let encoding = encode_fusion(37, 23, &fusion).expect("encoding");

        assert_eq!(
            (
                encoding.uniforms.width,
                encoding.uniforms.height,
                encoding.uniforms.op_count,
                encoding.uniforms.vec_load,
            ),
            (37, 23, 4, SYCL_VECTOR_LOAD as i32)
        );
        let kinds: Vec<i32> = encoding.uniforms.ops[..4]
            .iter()
            .map(|op| op.kind)
            .collect();
        assert_eq!(kinds, vec![OP_BRIGHTNESS, OP_LUT1D, OP_LUT3D, OP_BRIGHTNESS]);
        // LUT tables are appended in stage order and addressed absolutely.
        assert_eq!(encoding.uniforms.ops[1].arg0, 0, "1D LUT at blob byte 0");
        assert_eq!(
            encoding.uniforms.ops[2].arg0,
            768 / 4,
            "3D LUT starts after the 768-byte 1D table, in float units"
        );
        assert_eq!(encoding.uniforms.ops[2].arg1, 3);
        assert_eq!(encoding.lut_blob.len(), 768 + 3 * 27 * 4);
        assert_eq!(encoding.lut_blob.len() % 4, 0);
        assert_eq!(launch_work_size(37, 23, SYCL_VECTOR_LOAD), (37, 23, 1));
        assert_eq!(launch_work_size(0, 0, SYCL_VECTOR_LOAD), (1, 1, 1));
    }

    #[test]
    fn module_manifest_attests_the_ordered_abi() {
        assert_eq!(
            module_abi_from_manifest("entry=pixel_fusion\nabi=pixel_fusion_uniforms_v2\n"),
            Some(SYCL_MODULE_ABI)
        );
        assert_eq!(module_abi_from_manifest("entry=pixel_fusion"), None);
        assert_eq!(module_abi_from_manifest("abi=pixel_fusion_params_v1_52"), Some("pixel_fusion_params_v1_52"));
    }

    #[test]
    fn kernel_source_declares_the_ordered_336_byte_abi() {
        assert!(PIXEL_FUSION_CL.contains("PixelFusionUniforms"));
        assert!(PIXEL_FUSION_CL.contains("sizeof(PixelFusionUniforms) == 336"));
        assert!(PIXEL_FUSION_CL.contains("sizeof(PixelFusionOp) == 20"));
        assert!(PIXEL_FUSION_CL.contains("__kernel void pixel_fusion"));
        assert!(PIXEL_FUSION_CL.contains("lut_blob"));
        assert!(PIXEL_FUSION_CL.contains("PF_LUT1D"));
        assert!(PIXEL_FUSION_CL.contains("PF_LUT3D"));
    }

    #[test]
    fn missing_runtime_is_explicit_and_never_falls_back() {
        let mut backend = SyclComputeBackend::new();
        assert_eq!(backend.backend(), Backend::Sycl);
        assert_eq!(backend.probe().driver_ready, false);
        assert_eq!(backend.probe().kernel_compiled, false);
        assert_eq!(
            backend.capabilities(),
            Err(ComputeError::BackendUnavailable(SYCL_KERNEL_UNAVAILABLE))
        );
        assert_eq!(
            backend.synchronize(),
            Err(ComputeError::BackendUnavailable(SYCL_KERNEL_UNAVAILABLE))
        );
        assert_eq!(
            backend.allocate_buffer(16, BufferUsage::StorageRead),
            Err(ComputeError::BackendUnavailable(SYCL_KERNEL_UNAVAILABLE))
        );
        let image = Image::solid(2, 2, [1, 2, 3, 4]);
        assert_eq!(
            backend
                .dispatch_pixel_fusion(&image, &PixelStageFusion::new())
                .err(),
            Some(ComputeError::BackendUnavailable(SYCL_KERNEL_UNAVAILABLE))
        );
        assert_eq!(backend.device_pool_stats(), ZeDevicePoolStats::default());
    }

    #[test]
    fn strict_dispatch_refuses_without_a_device_and_never_invents_pixels() {
        // `new()` is inert on every host, with or without a real driver.
        let mut backend = SyclComputeBackend::new();
        let image = synthetic_rgba8(5, 3);
        let fusion = ordered_chain();
        match backend.dispatch_pixel_fusion(&image, &fusion) {
            Err(ComputeError::BackendUnavailable(_)) => {}
            other => panic!("strict dispatch must refuse without a device, got {other:?}"),
        }

        // A module image without an opened driver is still refused explicitly.
        let mut with_module = SyclComputeBackend::new()
            .with_module(spirv_stub())
            .expect("binary module accepted");
        assert_eq!(
            with_module.dispatch_pixel_fusion(&image, &fusion).err(),
            Some(ComputeError::BackendUnavailable(
                "SYCL kernel image cannot be dispatched without a real Level Zero module"
            ))
        );
        assert!(!with_module.probe().driver_ready);
        assert_eq!(
            with_module.capabilities(),
            Err(ComputeError::BackendUnavailable(SYCL_KERNEL_UNAVAILABLE))
        );
    }

    #[test]
    fn open_with_module_refuses_without_a_runnable_level_zero_module() {
        // Either the loader is absent or the stub image is rejected by
        // `zeModuleCreate`; both are typed refusals, never a fake success.
        match SyclComputeBackend::open_with_module(spirv_stub()) {
            Err(ComputeError::BackendUnavailable(_)) => {}
            Ok(_) => panic!("open_with_module must refuse without a real Level Zero module"),
            Err(err) => panic!("open_with_module must return BackendUnavailable, got {err:?}"),
        }
    }

    #[test]
    fn npu_request_never_accepts_cpu_or_gpu_fallback() {
        let receipt = OpenVinoExecutionReceipt::from_actual(
            OpenVinoDeviceTarget::Cpu,
            "CPU",
            ExecutionMode::Strict,
        )
        .unwrap();
        assert_eq!(receipt.requested, OpenVinoDeviceTarget::Cpu);
        assert_eq!(receipt.actual_device.as_deref(), Some("CPU"));
        assert_eq!(receipt.status, VerificationStatus::DeviceOk);

        assert!(matches!(
            OpenVinoExecutionReceipt::from_actual(
                OpenVinoDeviceTarget::Npu,
                "CPU",
                ExecutionMode::AutoFallback,
            ),
            Err(ComputeError::BackendUnavailable(_))
        ));
        assert!(matches!(
            OpenVinoExecutionReceipt::from_actual(
                OpenVinoDeviceTarget::Npu,
                "GPU.0",
                ExecutionMode::Strict,
            ),
            Err(ComputeError::BackendUnavailable(_))
        ));
        let npu = OpenVinoExecutionReceipt::from_actual(
            OpenVinoDeviceTarget::Npu,
            "NPU",
            ExecutionMode::Strict,
        )
        .unwrap();
        assert!(npu.validate_npu_no_fallback("NPU").is_ok());
        assert!(npu.validate_npu_no_fallback("CPU").is_err());
        assert!(npu.validate_npu_no_fallback("GPU.0").is_err());
        assert_eq!(OpenVinoDeviceTarget::Npu.openvino_device_name(), "NPU");
        assert_eq!(OpenVinoDeviceTarget::Gpu.openvino_device_name(), "GPU.0");
        let refused = OpenVinoExecutionReceipt::refused(OpenVinoDeviceTarget::Npu);
        assert_eq!(refused.status, VerificationStatus::Unsupported);
        assert!(refused.validate_npu_no_fallback("NPU").is_err());
    }

    #[test]
    fn software_intel_candidates_do_not_claim_device_capabilities() {
        let caps = IntelCapabilities {
            device_class: IntelDeviceClass::Unknown,
            subgroup_sizes: 0,
            max_subgroup_size: 0,
            local_mem_size: 0,
            max_work_group_size: [0, 0, 0],
            xmx_slices: 0,
            p_cores: 1,
            e_cores: 0,
        };
        assert_eq!(caps.device_class, IntelDeviceClass::Unknown);
        assert!(!caps.has_xmx());
        assert!(!caps.supports_subgroup(16));
        assert_eq!(caps.thread_budget(false), 1);
    }

    #[test]
    fn subgroup_xmx_and_pe_core_budget_are_explicit() {
        let caps = IntelCapabilities {
            device_class: IntelDeviceClass::CoreUltra,
            subgroup_sizes: 0b1010,
            max_subgroup_size: 32,
            local_mem_size: 64 * 1024,
            max_work_group_size: [1024, 1024, 64],
            xmx_slices: 8,
            p_cores: 6,
            e_cores: 8,
        };
        assert!(caps.supports_subgroup(1));
        assert!(caps.supports_subgroup(3));
        assert!(!caps.supports_subgroup(2));
        assert!(!caps.supports_subgroup(0));
        assert!(caps.has_xmx());
        assert_eq!(caps.thread_budget(true), 6);
        assert_eq!(caps.thread_budget(false), 14);
        let no_xmx = IntelCapabilities {
            xmx_slices: 0,
            ..caps.clone()
        };
        assert!(!no_xmx.has_xmx());
        assert_eq!(IntelDeviceClass::Uhd, IntelDeviceClass::Uhd);
    }

    #[test]
    fn intel_candidates_cover_uhd_iris_arc_and_core_ultra() {
        for family in ["uhd", "iris_xe", "arc", "core_ultra"] {
            assert!(
                INTEL_CANDIDATES.iter().any(|c| c.id.contains(family)),
                "{family}"
            );
        }
        assert!(INTEL_CANDIDATES
            .iter()
            .all(|c| c.status == VerificationStatus::Designed));
        assert!(INTEL_CANDIDATES.iter().all(|c| c.backend == Backend::Sycl));
        assert!(INTEL_CANDIDATES
            .iter()
            .all(|c| c.max_threads_per_group <= 1024));
        let sg16 = INTEL_CANDIDATES
            .iter()
            .find(|c| c.id.contains("sg16"))
            .unwrap();
        let sg32 = INTEL_CANDIDATES
            .iter()
            .find(|c| c.id.contains("sg32"))
            .unwrap();
        assert_ne!(sg16.params, sg32.params);
    }

    #[test]
    fn kernel_binary_is_required_before_any_dispatch() {
        let mut backend = SyclComputeBackend::new()
            .with_module(vec![0x07, 0x00, 0x00, 0x00])
            .unwrap();
        assert!(backend.has_kernel_image());
        assert_eq!(
            backend.probe().driver_ready,
            false,
            "module bytes alone must not claim a ready driver"
        );
        assert_eq!(
            backend
                .dispatch_pixel_fusion(
                    &Image::solid(1, 1, [1, 2, 3, 4]),
                    &PixelStageFusion::new()
                )
                .err(),
            Some(ComputeError::BackendUnavailable(
                "SYCL kernel image cannot be dispatched without a real Level Zero module"
            ))
        );
        assert!(SyclComputeBackend::new().with_module(Vec::new()).is_err());
        assert!(SyclComputeBackend::new()
            .with_module(b"// OpenCL C source is not a module".to_vec())
            .is_err());
    }
}
