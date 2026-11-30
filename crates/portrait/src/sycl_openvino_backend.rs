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
    BufferId, BufferPoolStats, BufferUsage, ChainDispatchReceipt, ChainDispatchStep,
    ComputeBackend, ComputeError, DeviceBufferHandle, DeviceGeneration, DeviceResourceOwner,
    ExecutionReceipt, PipelineCacheStats, PipelineHandle, PipelineKey, PixelStageFusion,
    ResidentResourceRegistry,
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

// `ze_structure_type_t` values from the public `ze_api.h`. These are stable
// across Level Zero 1.17 … master; a loader built from a different header
// revision surfaces as a typed refusal from the failing `ze*` call, never as a
// fake success. `zeDeviceGetProperties` advertises the versioned
// `ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2` (0x00020006) so the driver fills
// the current layout rather than the deprecated pre-1.17 one (0x3).
const ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES: u32 = 0x0002_0006;
/// Base `ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES` (1.0 layout). `type`, `vendorId`,
/// `deviceId` and `flags` sit at the same offsets as in the 1.2 structure, so a
/// driver that rejects the versioned type is retried with this one and the
/// fields read by [`read_capabilities`] stay valid.
const ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_BASE: u32 = 0x3;
const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC: u32 = 0xe;
const ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC: u32 = 0xf;
const ZE_STRUCTURE_TYPE_EVENT_POOL_DESC: u32 = 0x10;
const ZE_STRUCTURE_TYPE_EVENT_DESC: u32 = 0x11;
const ZE_STRUCTURE_TYPE_CONTEXT_DESC: u32 = 0xd;
const ZE_STRUCTURE_TYPE_MODULE_DESC: u32 = 0x1b;
const ZE_STRUCTURE_TYPE_KERNEL_DESC: u32 = 0x1d;
/// `ze_device_mem_alloc_desc_t.stype`. The sequence is anchored by
/// `ZE_STRUCTURE_TYPE_MODULE_DESC == 0x1b`; device memory precedes host memory.
const ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC: u32 = 0x14;
/// `ze_host_mem_alloc_desc_t.stype`, required by `zeMemAllocShared`.
const ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC: u32 = 0x15;
/// `ze_device_compute_properties_t.stype`: the only core query that reports
/// subgroup sizes, SLM size and the work-group limits.
const ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES: u32 = 0x5;

/// `ZE_EVENT_POOL_FLAG_HOST_VISIBLE = ZE_BIT(0)`: the host may wait on the
/// event.
const ZE_EVENT_POOL_FLAG_HOST_VISIBLE: u32 = 0x1;
/// `ZE_EVENT_SCOPE_FLAG_HOST = ZE_BIT(2)`: the signal is visible after host
/// completion.
const ZE_EVENT_SCOPE_FLAG_HOST: u32 = 0x4;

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

/// `ze_host_mem_alloc_desc_t`, the second descriptor of `zeMemAllocShared`.
#[repr(C)]
struct ZeHostMemAllocDesc {
    stype: u32,
    p_next: *const c_void,
    flags: u32,
}

/// Prefix of `ze_device_properties_t`. `type`/`vendorId`/`deviceId`/`flags`
/// sit at the same offsets in every Level Zero revision, so only this prefix is
/// read; the rest of the driver-filled buffer is never interpreted.
#[repr(C)]
struct ZeDevicePropertiesPrefix {
    stype: u32,
    p_next: *mut c_void,
    device_type: u32,
    vendor_id: u32,
    device_id: u32,
    flags: u32,
}

/// `ZE_DEVICE_PROPERTY_FLAG_INTEGRATED`: an APU / iGPU that shares host memory.
const ZE_DEVICE_FLAG_INTEGRATED: u32 = 0x1;

/// `ze_device_compute_properties_t` (Level Zero 1.0 layout, unchanged since).
/// This is the real source of subgroup widths, SLM size and work-group limits;
/// no value here is inferred from a device name.
#[repr(C)]
struct ZeDeviceComputeProperties {
    stype: u32,
    p_next: *mut c_void,
    max_total_group_size: u32,
    max_group_size_x: u32,
    max_group_size_y: u32,
    max_group_size_z: u32,
    max_group_count_x: u32,
    max_group_count_y: u32,
    max_group_count_z: u32,
    max_shared_local_memory: u32,
    num_sub_group_sizes: u8,
    sub_group_sizes: [u32; 8],
}

impl ZeDeviceComputeProperties {
    fn zeroed() -> Self {
        Self {
            stype: ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES,
            p_next: std::ptr::null_mut(),
            max_total_group_size: 0,
            max_group_size_x: 0,
            max_group_size_y: 0,
            max_group_size_z: 0,
            max_group_count_x: 0,
            max_group_count_y: 0,
            max_group_count_z: 0,
            max_shared_local_memory: 0,
            num_sub_group_sizes: 0,
            sub_group_sizes: [0; 8],
        }
    }
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<ZeHostMemAllocDesc>() == 24);
    assert!(std::mem::size_of::<ZeDevicePropertiesPrefix>() == 32);
    assert!(std::mem::size_of::<ZeDeviceComputeProperties>() == 88);
};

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

/// `ze_event_desc_t`. Like every descriptor it begins with `stype`/`pNext`
/// before the event index and scope flags.
#[repr(C)]
struct ZeEventDesc {
    stype: u32,
    p_next: *const c_void,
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
    assert!(std::mem::size_of::<ZeEventDesc>() == 32);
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
    /// `zeMemAllocShared`, used for integrated parts where the frame should not
    /// be duplicated into a separate device allocation. Missing on a loader
    /// that predates USM shared memory: the caller then gets device memory and
    /// a receipt that says so.
    mem_alloc_shared: Option<
        unsafe extern "C" fn(
            *mut c_void,
            *const ZeDeviceMemAllocDesc,
            *const ZeHostMemAllocDesc,
            usize,
            usize,
            *mut c_void,
            *mut *mut c_void,
        ) -> i32,
    >,
    /// `zeDeviceGetComputeProperties`: subgroup widths, SLM size, group limits.
    device_get_compute_properties: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32>,
}

/// Every `ov_*` entry point the OpenVINO target validator resolves. OpenVINO
/// C API 2.x renamed the whole surface from the legacy 1.x `ie_*` names; a
/// runtime that only exports `ie_*` is refused rather than silently driving a
/// different ABI.
pub const REQUIRED_OV_SYMBOLS: &[&str] = &[
    "ov_core_create",
    "ov_core_free",
    "ov_core_get_available_devices",
    "ov_available_devices_free",
];

/// `ov_available_devices_t`: `{ char** devices; size_t size; }`.
#[repr(C)]
struct OvAvailableDevices {
    devices: *mut *mut c_char,
    size: usize,
}

// The layout must match the public `ov_core.h` on the 64-bit targets this
// project ships.
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<OvAvailableDevices>() == 16);
};

/// OpenVINO C API 2.x surface used by target validation. Every entry point
/// returns `ov_status_e` (0 = success); `ov_core_free` and
/// `ov_available_devices_free` are the only `void` returns.
#[derive(Clone, Copy)]
struct OvApi {
    core_create: unsafe extern "C" fn(*mut *mut c_void) -> i32,
    core_free: unsafe extern "C" fn(*mut c_void),
    core_get_available_devices:
        unsafe extern "C" fn(*const c_void, *mut OvAvailableDevices) -> i32,
    available_devices_free: unsafe extern "C" fn(*mut OvAvailableDevices),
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
        mem_alloc_shared: optional!("zeMemAllocShared"),
        device_get_compute_properties: optional!("zeDeviceGetComputeProperties"),
    })
}

/// Resolves the OpenVINO C API 2.x entry points used by target validation.
fn ov_api() -> Result<OvApi, ComputeError> {
    let library = loader::Library::open(OPENVINO_LIBRARY)
        .ok_or(ComputeError::BackendUnavailable(OV_UNAVAILABLE))?;
    macro_rules! sym {
        ($name:literal) => {{
            let address = library.symbol($name).ok_or(ComputeError::BackendUnavailable(
                concat!("OpenVINO C API 2.x symbol missing: ", $name),
            ))?;
            unsafe { std::mem::transmute::<*mut c_void, _>(address) }
        }};
    }
    Ok(OvApi {
        core_create: sym!("ov_core_create"),
        core_free: sym!("ov_core_free"),
        core_get_available_devices: sym!("ov_core_get_available_devices"),
        available_devices_free: sym!("ov_available_devices_free"),
    })
}

/// Intel device family. A family label is **advisory only** — it never gates
/// execution. The label is derived from the PCI device id the driver reported,
/// never from a device name string; an id outside the known table stays
/// [`IntelDeviceClass::Unknown`] instead of being guessed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntelDeviceClass {
    Uhd,
    IrisXe,
    /// Xe-HPG discrete (DG2 / Arc A-series).
    Arc,
    /// Xe2 (Battlemage discrete, Lunar Lake integrated).
    Xe2,
    /// Meteor Lake / Arrow Lake "Core Ultra" Xe-LPG parts.
    CoreUltra,
    Unknown,
}

/// Classify a PCI device id. Ranges follow Intel's published GPU ids; an
/// unknown id is not promoted to a family. The result is display/advisory data
/// and is not consulted by any dispatch decision.
pub const fn classify_intel_device(device_id: u32, _integrated: bool) -> IntelDeviceClass {
    match device_id {
        // DG2 / Arc A-series (A310, A380, A580, A750, A770 and mobile twins).
        0x5690..=0x56bf => IntelDeviceClass::Arc,
        // Battlemage BMG-G21 (Arc B-series).
        0xe20b..=0xe22f => IntelDeviceClass::Xe2,
        // Lunar Lake Xe2-LPG integrated graphics.
        0x64a0..=0x64bf => IntelDeviceClass::Xe2,
        // Meteor Lake / Arrow Lake Xe-LPG integrated graphics.
        0x7d40..=0x7d6f | 0x7dd0..=0x7dff | 0x7e50..=0x7e6f => {
            IntelDeviceClass::CoreUltra
        }
        // Tiger Lake / Alder Lake / Raptor Lake integrated graphics.
        0x9a40..=0x9a7f | 0x4680..=0x46af | 0xa780..=0xa7af => {
            IntelDeviceClass::IrisXe
        }
        _ => {
            // No table entry: do not turn an id into a family claim.
            IntelDeviceClass::Unknown
        }
    }
}

/// Level Zero subgroup / SLM / XMX capabilities read from real driver queries.
///
/// [`subgroup_sizes`](Self::subgroup_sizes) is a bit mask indexed by width (bit
/// 8 = SIMD8, bit 16 = SIMD16, bit 32 = SIMD32). [`local_mem_size`](Self::local_mem_size)
/// is the driver-reported shared-local-memory size, not a per-class constant.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntelCapabilities {
    pub device_class: IntelDeviceClass,
    pub subgroup_sizes: u64,
    pub max_subgroup_size: u32,
    pub local_mem_size: u64,
    pub max_work_group_size: [u32; 3],
    pub max_work_group_count: [u32; 3],
    pub xmx_slices: u32,
    pub p_cores: u32,
    pub e_cores: u32,
    /// `ZE_DEVICE_PROPERTY_FLAG_INTEGRATED`: selects USM shared memory.
    pub integrated: bool,
    pub vendor_id: u32,
    pub device_id: u32,
}

impl IntelCapabilities {
    /// `lanes` must be a legal subgroup width; bit 32 is representable because
    /// the mask is 64-bit (Xe2 reports SIMD32).
    pub fn supports_subgroup(&self, lanes: u32) -> bool {
        lanes > 0 && lanes < 64 && self.subgroup_sizes & (1u64 << lanes) != 0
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
        let capabilities = unsafe {
            let mut properties = ZeDevicePropertiesBuffer::zeroed();
            let head = properties.0.as_mut_ptr() as *mut ZeDevicePropertiesHead;
            (*head).stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            (*head).p_next = std::ptr::null_mut();
            let mut status = (api.device_get_properties)(device, properties.0.as_mut_ptr() as *mut c_void);
            if status != 0 {
                // A loader that does not know the versioned structure type
                // still accepts the base one; the fields read below sit at the
                // same offsets in both layouts.
                let head = properties.0.as_mut_ptr() as *mut ZeDevicePropertiesHead;
                (*head).stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_BASE;
                (*head).p_next = std::ptr::null_mut();
                status = (api.device_get_properties)(device, properties.0.as_mut_ptr() as *mut c_void);
            }
            if status != 0 {
                return Err(ComputeError::BackendUnavailable(
                    "zeDeviceGetProperties failed",
                ));
            }
            read_capabilities(&api, device, &properties)
        };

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
            capabilities,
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
        entry: &'static str,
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
            LoadedZeModule::load(self.api, self.context, self.device, bytes, entry)?
        });
        guard.insert(key, Arc::clone(&module));
        Ok(module)
    }

    /// Loads `entry` from a caller-supplied SPIR-V/ZEBIN image. The cache key
    /// includes the entry so two kernels of one module never collide.
    fn load_entry(
        &self,
        entry: &'static str,
        bytes: &[u8],
    ) -> Result<Arc<LoadedZeModule>, ComputeError> {
        self.load_module(ModuleKey::memory(bytes, entry), bytes, entry)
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

/// Reads the real device capabilities from the driver-filled property buffer
/// and, when the loader exports it, `zeDeviceGetComputeProperties`.
///
/// Nothing here is inferred from a device name or a family label. XMX slices
/// stay zero because Level Zero's core property surface does not expose them;
/// a zero is "not reported", never "known absent".
fn read_capabilities(
    api: &ZeApi,
    device: *mut c_void,
    properties: &ZeDevicePropertiesBuffer,
) -> IntelCapabilities {
    let prefix = properties.0.as_ptr() as *const ZeDevicePropertiesPrefix;
    let (vendor_id, device_id, flags) = unsafe {
        (
            (*prefix).vendor_id,
            (*prefix).device_id,
            (*prefix).flags,
        )
    };
    let integrated = flags & ZE_DEVICE_FLAG_INTEGRATED != 0;

    let mut capabilities = IntelCapabilities {
        device_class: classify_intel_device(device_id, integrated),
        subgroup_sizes: 0,
        max_subgroup_size: 0,
        local_mem_size: 0,
        max_work_group_size: [0, 0, 0],
        max_work_group_count: [0, 0, 0],
        xmx_slices: 0,
        p_cores: 1,
        e_cores: 0,
        integrated,
        vendor_id,
        device_id,
    };

    let Some(query) = api.device_get_compute_properties else {
        return capabilities;
    };
    let mut compute = ZeDeviceComputeProperties::zeroed();
    let status = unsafe { query(device, &mut compute as *mut _ as *mut c_void) };
    if status != 0 {
        return capabilities;
    }
    capabilities.max_work_group_size = [
        compute.max_group_size_x,
        compute.max_group_size_y,
        compute.max_group_size_z,
    ];
    capabilities.max_work_group_count = [
        compute.max_group_count_x,
        compute.max_group_count_y,
        compute.max_group_count_z,
    ];
    capabilities.local_mem_size = u64::from(compute.max_shared_local_memory);
    let reported = (compute.num_sub_group_sizes as usize).min(compute.sub_group_sizes.len());
    let mut mask = 0u64;
    let mut widest = 0u32;
    for &size in &compute.sub_group_sizes[..reported] {
        if (1..64).contains(&size) {
            mask |= 1u64 << size;
            widest = widest.max(size);
        }
    }
    capabilities.subgroup_sizes = mask;
    capabilities.max_subgroup_size = widest;
    capabilities
}

/// Identity of a compiled module + kernel entry in the process-wide cache.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum ModuleKey {
    Path { path: PathBuf, entry: &'static str },
    Memory { len: usize, hash: u64, entry: &'static str },
}

impl ModuleKey {
    fn memory(bytes: &[u8], entry: &'static str) -> Self {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        bytes.hash(&mut hasher);
        Self::Memory {
            len: bytes.len(),
            hash: hasher.finish(),
            entry,
        }
    }

    fn path(path: PathBuf, entry: &'static str) -> Self {
        Self::Path { path, entry }
    }
}

/// A `ze_module_handle_t` plus one resolved kernel entry. Owned by the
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
        entry: &'static str,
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

        let entry_name = CString::new(entry)
            .map_err(|_| ComputeError::InvalidParameter("kernel entry contains a NUL byte"))?;
        let kernel_desc = ZeKernelDesc {
            stype: ZE_STRUCTURE_TYPE_KERNEL_DESC,
            p_next: std::ptr::null(),
            flags: 0,
            p_kernel_name: entry_name.as_ptr(),
        };
        let mut kernel: *mut c_void = std::ptr::null_mut();
        if unsafe { (api.kernel_create)(module, &kernel_desc, &mut kernel) } != 0
            || kernel.is_null()
        {
            unsafe {
                let _ = (api.module_destroy)(module);
            }
            return Err(ComputeError::BackendUnavailable(
                "the requested kernel entry is missing from the Intel module",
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
            stype: ZE_STRUCTURE_TYPE_EVENT_DESC,
            p_next: std::ptr::null(),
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
// Generic engine-stage executor
// ---------------------------------------------------------------------------
//
// `pixel_fusion` is this crate's own kernel. The engine crate schedules the
// RAW / develop / NR / clarity / detail / histogram kernels under
// `crates/engine/native/intel/` and needs the same Level Zero machinery with a
// different entry point and argument list. [`execute_stage_launch`] is that
// hand-off: the engine describes one launch by value (buffer bytes, group
// shape, by-value parameter blocks) and this module owns allocation,
// submission and readback. A missing driver, an unloadable image or a rejected
// entry is a typed `BackendUnavailable`; no CPU result is ever relabelled as a
// GPU run.

/// Largest work-group the adapter will submit. Every engine kernel pins
/// `reqd_work_group_size` at or below this.
pub const ZE_MAX_WORK_GROUP_SIZE: u32 = 1024;
/// Largest shared-local-memory request accepted per work-group.
pub const ZE_MAX_SLM_BYTES: u32 = 64 * 1024;
/// Largest by-value kernel argument accepted (the biggest engine block is 48 B).
pub const ZE_MAX_SCALAR_ARG_BYTES: usize = 4096;

/// One argument of an engine-stage kernel, in declaration order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ZeStageArg {
    /// Host bytes uploaded to a USM allocation before the launch.
    Input(Vec<u8>),
    /// USM allocation of this many bytes, copied back after the launch.
    Output(usize),
    /// Like [`Output`](Self::Output), but zero-filled on the device before the
    /// kernel runs. Required for read-modify-write accumulators: the histogram
    /// in `detail_sharpen_hist` atomically adds into a buffer that must start
    /// zeroed, and `zeMemAllocDevice` returns uninitialised memory.
    OutputZeroed(usize),
    /// By-value scalar or parameter block, bound with
    /// `zeKernelSetArgumentValue`.
    Scalar(Vec<u8>),
}

/// A single-kernel engine-stage launch, described entirely by value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZeStageLaunch {
    /// Kernel entry point, e.g. `demosaic_bayer` or `detail_sharpen_hist`.
    pub entry: &'static str,
    /// `ZE_MODULE_FORMAT_*` the caller attests for `module`.
    pub format: u32,
    /// SPIR-V or ZEBIN image produced by `ocloc`.
    pub module: Vec<u8>,
    /// `reqd_work_group_size` of the compiled kernel; must match exactly.
    pub group_size: [u32; 3],
    /// Number of work-groups, not work-items.
    pub group_count: [u32; 3],
    /// Static `__local` bytes the kernel reserves per work-group.
    pub slm_bytes: u32,
    pub args: Vec<ZeStageArg>,
    /// `true` asks for `zeMemAllocShared` (integrated / UMA parts).
    pub shared_memory: bool,
}

/// USM strategy and geometry the executor actually used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeStageDevice {
    /// `true` only when every buffer really came from `zeMemAllocShared`.
    pub shared_memory: bool,
    pub group_size: [u32; 3],
    pub group_count: [u32; 3],
}

/// Result of one completed stage launch. `outputs` follows argument order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZeStageResult {
    pub outputs: Vec<Vec<u8>>,
    pub device: ZeStageDevice,
}

impl ZeStageLaunch {
    /// Pure validation, run before any driver work, so a malformed descriptor
    /// can never reach the GPU.
    pub fn validate(&self) -> Result<(), ComputeError> {
        if self.module.is_empty() {
            return Err(ComputeError::BackendUnavailable(
                "Intel stage module image is empty",
            ));
        }
        if self.entry.is_empty() {
            return Err(ComputeError::BackendUnavailable(
                "Intel stage kernel entry is empty",
            ));
        }
        if self.format != module_format(&self.module) {
            return Err(ComputeError::BackendUnavailable(
                "Intel stage module format does not match the image header",
            ));
        }
        if self.group_size.iter().any(|&extent| extent == 0) {
            return Err(ComputeError::InvalidParameter(
                "Intel stage work-group size must be non-zero",
            ));
        }
        let threads = self.group_size.iter().fold(1u32, |accumulator, &extent| {
            accumulator.saturating_mul(extent)
        });
        if threads > ZE_MAX_WORK_GROUP_SIZE {
            return Err(ComputeError::InvalidParameter(
                "Intel stage work-group exceeds 1024 work-items",
            ));
        }
        if self.group_count.iter().any(|&count| count == 0) {
            return Err(ComputeError::InvalidParameter(
                "Intel stage group count must be non-zero",
            ));
        }
        if self.slm_bytes > ZE_MAX_SLM_BYTES {
            return Err(ComputeError::InvalidParameter(
                "Intel stage SLM request exceeds 64 KiB",
            ));
        }
        if self.args.len() > 64 {
            return Err(ComputeError::InvalidParameter(
                "Intel stage kernel has too many arguments",
            ));
        }
        let mut has_output = false;
        for arg in &self.args {
            match arg {
                ZeStageArg::Input(bytes) => {
                    if bytes.is_empty() {
                        return Err(ComputeError::InvalidParameter(
                            "Intel stage input buffer is empty",
                        ));
                    }
                }
                ZeStageArg::Scalar(bytes) => {
                    if bytes.is_empty() || bytes.len() > ZE_MAX_SCALAR_ARG_BYTES {
                        return Err(ComputeError::InvalidParameter(
                            "Intel stage scalar argument has an invalid size",
                        ));
                    }
                }
                ZeStageArg::Output(bytes) => {
                    if *bytes == 0 {
                        return Err(ComputeError::InvalidParameter(
                            "Intel stage output buffer is empty",
                        ));
                    }
                    has_output = true;
                }
                ZeStageArg::OutputZeroed(bytes) => {
                    if *bytes == 0 {
                        return Err(ComputeError::InvalidParameter(
                            "Intel stage output buffer is empty",
                        ));
                    }
                    has_output = true;
                }
            }
        }
        if !has_output {
            return Err(ComputeError::InvalidParameter(
                "Intel stage launch has no output buffer",
            ));
        }
        Ok(())
    }
}

/// USM allocation with RAII release. Uses shared memory when the caller asked
/// for it *and* the loader exports `zeMemAllocShared`; otherwise device memory.
struct ZeUsmAlloc {
    ptr: *mut c_void,
    api: ZeApi,
    context: *mut c_void,
    shared: bool,
}

impl ZeUsmAlloc {
    fn allocate(
        api: ZeApi,
        context: *mut c_void,
        device: *mut c_void,
        bytes: usize,
        prefer_shared: bool,
    ) -> Result<Self, ComputeError> {
        let bytes = bytes.max(1);
        let device_desc = ZeDeviceMemAllocDesc {
            stype: ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
            p_next: std::ptr::null(),
            flags: 0,
            ordinal: 0,
        };
        if prefer_shared {
            if let Some(allocate_shared) = api.mem_alloc_shared {
                let host_desc = ZeHostMemAllocDesc {
                    stype: ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC,
                    p_next: std::ptr::null(),
                    flags: 0,
                };
                let mut ptr: *mut c_void = std::ptr::null_mut();
                let status = unsafe {
                    allocate_shared(context, &device_desc, &host_desc, bytes, 64, device, &mut ptr)
                };
                if status == 0 && !ptr.is_null() {
                    return Ok(Self { ptr, api, context, shared: true });
                }
            }
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let status = unsafe {
            (api.mem_alloc_device)(context, &device_desc, bytes, 64, device, &mut ptr)
        };
        if status != 0 || ptr.is_null() {
            return Err(ComputeError::BackendUnavailable(
                "zeMemAllocDevice failed for an Intel stage buffer",
            ));
        }
        Ok(Self { ptr, api, context, shared: false })
    }
}

impl Drop for ZeUsmAlloc {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.api.mem_free)(self.context, self.ptr);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

unsafe impl Send for ZeUsmAlloc {}
unsafe impl Sync for ZeUsmAlloc {}

/// Validates and executes one engine-stage kernel.
///
/// The whole launch is a single command list: H2D copies, the kernel, then the
/// D2H readback that signals a host-visible event. Every Level Zero object is
/// RAII, so a failing step frees its buffers before the error propagates.
pub fn execute_stage_launch(launch: &ZeStageLaunch) -> Result<ZeStageResult, ComputeError> {
    launch.validate()?;
    stage_launch_inner(launch)
}

fn stage_launch_inner(launch: &ZeStageLaunch) -> Result<ZeStageResult, ComputeError> {
    let context = LevelZeroContext::shared()?;
    let module = context.load_entry(launch.entry, &launch.module)?;
    let _dispatch_guard = module.dispatch_lock.lock().map_err(|_| {
        ComputeError::BackendUnavailable("Level Zero kernel dispatch lock is poisoned")
    })?;
    let api = context.api;
    let hcontext = context.context;
    let device = context.device;

    // One allocation per buffer argument, in argument order.
    let mut allocations: Vec<ZeUsmAlloc> = Vec::new();
    let mut arg_alloc: Vec<Option<usize>> = Vec::with_capacity(launch.args.len());
    // Readback slot per argument, for outputs only.
    let mut arg_output: Vec<Option<usize>> = Vec::with_capacity(launch.args.len());
    let mut outputs: Vec<(usize, usize)> = Vec::new(); // (readback index, alloc index)
    let mut readbacks: Vec<Vec<u8>> = Vec::new();
    for arg in &launch.args {
        match arg {
            ZeStageArg::Input(bytes) => {
                let allocation =
                    ZeUsmAlloc::allocate(api, hcontext, device, bytes.len(), launch.shared_memory)?;
                arg_alloc.push(Some(allocations.len()));
                allocations.push(allocation);
                arg_output.push(None);
            }
            ZeStageArg::Output(bytes) | ZeStageArg::OutputZeroed(bytes) => {
                let allocation =
                    ZeUsmAlloc::allocate(api, hcontext, device, *bytes, launch.shared_memory)?;
                arg_alloc.push(Some(allocations.len()));
                allocations.push(allocation);
                readbacks.push(vec![0u8; *bytes]);
                let readback = readbacks.len() - 1;
                let alloc_index = allocations.len() - 1;
                outputs.push((readback, alloc_index));
                arg_output.push(Some(readback));
            }
            ZeStageArg::Scalar(_) => {
                arg_alloc.push(None);
                arg_output.push(None);
            }
        }
    }
    if outputs.is_empty() {
        return Err(ComputeError::InvalidParameter(
            "Intel stage launch has no output buffer",
        ));
    }

    let queue = ZeCommandQueue::create(api, hcontext, device)?;
    let list = ZeCommandList::create(api, hcontext, device)?;
    let (_pool, event) = {
        let pool = ZeEventPool::create(api, hcontext, device)?;
        let event = ZeEvent::create(api, pool.handle)?;
        (pool, event)
    };

    unsafe {
        // Upload every input, and zero every read-modify-write accumulator.
        // The readback buffer is already zeroed, so it doubles as the zero
        // source; the later D2H copy overwrites it after the kernel.
        for (index, arg) in launch.args.iter().enumerate() {
            let upload: Option<(&[u8], usize)> = match arg {
                ZeStageArg::Input(bytes) => Some((bytes.as_slice(), bytes.len())),
                ZeStageArg::OutputZeroed(_) => match arg_output[index] {
                    Some(readback) => {
                        Some((readbacks[readback].as_slice(), readbacks[readback].len()))
                    }
                    None => {
                        return Err(ComputeError::BackendUnavailable(
                            "Intel stage zeroed output has no readback slot",
                        ))
                    }
                },
                _ => None,
            };
            let Some((source, len)) = upload else {
                continue;
            };
            let Some(slot) = arg_alloc[index] else {
                return Err(ComputeError::BackendUnavailable(
                    "Intel stage upload has no device allocation",
                ));
            };
            append_copy(
                api,
                list.handle,
                allocations[slot].ptr,
                source.as_ptr() as *const c_void,
                len,
                std::ptr::null_mut(),
            )?;
        }

        // Bind arguments in declaration order: buffers by USM pointer, scalars
        // by value block.
        for (index, arg) in launch.args.iter().enumerate() {
            match arg {
                ZeStageArg::Scalar(bytes) => {
                    let status = (api.kernel_set_argument_value)(
                        module.kernel,
                        index as u32,
                        bytes.len(),
                        bytes.as_ptr() as *const c_void,
                    );
                    if status != 0 {
                        return Err(ComputeError::BackendUnavailable(
                            "zeKernelSetArgumentValue failed for an Intel stage scalar",
                        ));
                    }
                }
                _ => {
                    let Some(slot) = arg_alloc[index] else {
                        return Err(ComputeError::BackendUnavailable(
                            "Intel stage buffer has no device allocation",
                        ));
                    };
                    set_kernel_pointer(api, module.kernel, index as u32, allocations[slot].ptr)?;
                }
            }
        }

        // `reqd_work_group_size` must be honoured exactly; a driver suggestion
        // would be rejected by a kernel that pinned its shape.
        if let Some(set) = api.set_group_size {
            let status = (set)(
                module.kernel,
                launch.group_size[0],
                launch.group_size[1],
                launch.group_size[2],
            );
            if status != 0 {
                return Err(ComputeError::BackendUnavailable(
                    "zeKernelSetGroupSize rejected the required work-group size",
                ));
            }
        }

        let group = ZeGroupCount {
            x: launch.group_count[0],
            y: launch.group_count[1],
            z: launch.group_count[2],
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
                "zeCommandListAppendLaunchKernel failed for an Intel stage",
            ));
        }

        // The last readback copy signals the host-visible event, so one wait
        // covers every upload, the kernel and every download.
        for (position, &(readback, slot)) in outputs.iter().enumerate() {
            let signal = if position + 1 == outputs.len() {
                event.handle
            } else {
                std::ptr::null_mut()
            };
            let bytes = readbacks[readback].len();
            append_copy(
                api,
                list.handle,
                readbacks[readback].as_mut_ptr() as *mut c_void,
                allocations[slot].ptr as *const c_void,
                bytes,
                signal,
            )?;
        }

        if (api.command_list_close)(list.handle) != 0 {
            return Err(ComputeError::BackendUnavailable(
                "zeCommandListClose failed",
            ));
        }
        let mut lists = [list.handle];
        if (api.command_queue_execute)(queue.handle, 1, lists.as_mut_ptr(), std::ptr::null_mut())
            != 0
        {
            return Err(ComputeError::BackendUnavailable(
                "zeCommandQueueExecuteCommandLists failed",
            ));
        }
        if (api.event_host_synchronize)(event.handle, u64::MAX) != 0 {
            let _ = (api.command_queue_synchronize)(queue.handle, u64::MAX);
            return Err(ComputeError::BackendUnavailable(
                "zeEventHostSynchronize failed for an Intel stage",
            ));
        }
    }

    Ok(ZeStageResult {
        outputs: readbacks,
        device: ZeStageDevice {
            shared_memory: if allocations.is_empty() {
                launch.shared_memory
            } else {
                allocations.iter().all(|allocation| allocation.shared)
            },
            group_size: launch.group_size,
            group_count: launch.group_count,
        },
    })
}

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

/// Chooses a `ze_group_count_t` for one image. A driver-proposed group size is
/// only an optimisation; the kernel is bounds-checked. `ze_group_count_t` is a
/// *group* count, so it is derived from the chosen group size.
unsafe fn chain_group_count(
    api: ZeApi,
    kernel: *mut c_void,
    width: u32,
    height: u32,
) -> ZeGroupCount {
    let (work_x, work_y, _) = launch_work_size(width, height, SYCL_VECTOR_LOAD);
    let (mut group_x, mut group_y) = (work_x, work_y);
    if let Some(set) = api.set_group_size {
        let (mut sx, mut sy, mut sz) = (1u32, 1u32, 1u32);
        if let Some(suggest) = api.suggest_group_size {
            let status = unsafe {
                (suggest)(kernel, work_x, work_y, 1, &mut sx, &mut sy, &mut sz)
            };
            // Only the x/y group size feeds the group count; z is forced to
            // one below, so a driver proposal for it is ignored.
            if status != 0 || sx == 0 || sy == 0 || sz == 0 {
                sx = 1;
                sy = 1;
            }
        }
        unsafe {
            // Force a 2D launch: a z group size above one would make several
            // work-items write the same pixel.
            let _ = (set)(kernel, sx, sy, 1);
        }
        group_x = work_x.div_ceil(sx).max(1);
        group_y = work_y.div_ceil(sy).max(1);
    }
    ZeGroupCount {
        x: group_x,
        y: group_y,
        z: 1,
    }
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

/// Executes a whole resident chain in one Level Zero submission.
///
/// The chain is seeded from the first stage's host staging buffer (a single
/// H2D copy), then every stage reads the device buffer the previous stage wrote
/// — only the two ping-pong image slots and one LUT slot are allocated, so no
/// intermediate ever crosses the bus. The final destination is copied back into
/// this backend's host staging buffer for the *next* stage's source or for a
/// later [`ComputeBackend::download_buffer`]; the caller records that readback
/// honestly in the receipt.
///
/// Every Level Zero object is RAII, so any `?` frees the device memory, the
/// queue, the list and the event without a manual unwind.
unsafe fn run_chain(
    api: ZeApi,
    context: *mut c_void,
    device: *mut c_void,
    kernel: *mut c_void,
    pool: &mut ZeDevicePool,
    steps: &[ChainDispatchStep],
    plan: &ChainPlan,
    source_seed: &[u8],
) -> Result<Vec<u8>, ComputeError> {
    let max_image = plan.max_image_bytes.max(1);
    // Encode every stage once, up front: the uniform blocks and LUT blobs are
    // referenced by host pointers in the command list, so they must outlive the
    // submission and are therefore kept in this scope until the event wait has
    // drained. Encoding in the loop would drop the blob before it is copied.
    let mut encodings = Vec::with_capacity(steps.len());
    let mut max_lut = 4usize;
    for step in steps {
        let encoding = encode_fusion(step.width, step.height, &step.fusion)?;
        max_lut = max_lut.max(encoding.lut_blob.len());
        encodings.push(encoding);
    }
    // Every stage copies into the one shared LUT slot; pad each blob up to the
    // slot size so a shorter LUT never leaves another stage's tail visible. The
    // kernel only reads offsets inside its own blob.
    let lut_staging: Vec<Vec<u8>> = encodings
        .iter()
        .map(|encoding| {
            let mut padded = encoding.lut_blob.clone();
            padded.resize(max_lut, 0);
            padded
        })
        .collect();

    let mut seed = source_seed.to_vec();
    seed.resize(max_image, 0);

    // Slot 0 is the source; slots 1 and 2 alternate as stage outputs so stage
    // `n + 1` reads exactly the slot stage `n` wrote.
    let source = pool.acquire(api, context, device, max_image)?;
    let out_a = pool.acquire(api, context, device, max_image)?;
    let out_b = pool.acquire(api, context, device, max_image)?;
    let lut = pool.acquire(api, context, device, max_lut)?;

    let queue = ZeCommandQueue::create(api, context, device)?;
    let list = ZeCommandList::create(api, context, device)?;
    let (_event_pool, event) = {
        let event_pool = ZeEventPool::create(api, context, device)?;
        let event = ZeEvent::create(api, event_pool.handle)?;
        (event_pool, event)
    };

    unsafe {
        append_copy(
            api,
            list.handle,
            source.ptr,
            seed.as_ptr() as *const c_void,
            seed.len(),
            std::ptr::null_mut(),
        )?;

        let mut last_output = source.ptr;
        for (index, step) in steps.iter().enumerate() {
            let encoding = &encodings[index];
            let lut_blob = &lut_staging[index];
            append_copy(
                api,
                list.handle,
                lut.ptr,
                lut_blob.as_ptr() as *const c_void,
                lut_blob.len(),
                std::ptr::null_mut(),
            )?;
            let source_ptr = if index == 0 {
                source.ptr
            } else if index % 2 == 1 {
                out_a.ptr
            } else {
                out_b.ptr
            };
            let output_ptr = if index % 2 == 0 { out_a.ptr } else { out_b.ptr };
            set_kernel_pointer(api, kernel, 0, source_ptr)?;
            set_kernel_pointer(api, kernel, 1, lut.ptr)?;
            set_kernel_pointer(api, kernel, 2, output_ptr)?;
            set_kernel_uniforms(api, kernel, 3, &encoding.uniforms)?;
            let group = chain_group_count(api, kernel, step.width, step.height);
            if (api.command_list_append_launch_kernel)(
                list.handle,
                kernel,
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
            last_output = output_ptr;
        }

        // The final readback copy signals the host-visible event, so one wait
        // covers the seed, every stage and the destination read.
        let final_bytes = steps
            .last()
            .map(|step| (step.width as usize) * (step.height as usize) * 4)
            .unwrap_or(0);
        let mut output = vec![0u8; final_bytes];
        if final_bytes > 0 {
            append_copy(
                api,
                list.handle,
                output.as_mut_ptr() as *mut c_void,
                last_output as *const c_void,
                final_bytes,
                event.handle,
            )?;
        }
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
            // Drain before the RAII guards destroy the queue/list.
            let _ = (api.command_queue_synchronize)(queue.handle, u64::MAX);
            return Err(ComputeError::BackendUnavailable(
                "zeEventHostSynchronize failed",
            ));
        }

        // Success: keep the four allocations for the next chain.
        pool.recycle(source);
        pool.recycle(out_a);
        pool.recycle(out_b);
        pool.recycle(lut);
        Ok(output)
    }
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
///
/// Uses the OpenVINO C API 2.x surface: `ov_core_create`,
/// `ov_core_get_available_devices` (which fills an `ov_available_devices_t`
/// array of NUL-terminated names) and the matching free entry points. A runtime
/// that only exports the legacy 1.x `ie_*` surface is refused at symbol
/// resolution.
pub fn validate_openvino_target(
    target: OpenVinoDeviceTarget,
) -> Result<OpenVinoExecutionReceipt, ComputeError> {
    let api = ov_api()?;
    let mut core: *mut c_void = std::ptr::null_mut();
    if unsafe { (api.core_create)(&mut core) } != 0 || core.is_null() {
        return Err(ComputeError::BackendUnavailable("ov_core_create failed"));
    }

    let mut devices = OvAvailableDevices {
        devices: std::ptr::null_mut(),
        size: 0,
    };
    let status = unsafe { (api.core_get_available_devices)(core, &mut devices) };
    let mut available: Vec<String> = Vec::new();
    if status == 0 && !devices.devices.is_null() {
        for index in 0..devices.size {
            let name = as_str(unsafe { *devices.devices.add(index) })
                .trim()
                .to_ascii_uppercase();
            if !name.is_empty() {
                available.push(name);
            }
        }
    }
    unsafe {
        (api.available_devices_free)(&mut devices);
        (api.core_free)(core);
    }
    if status != 0 || available.is_empty() {
        return Err(ComputeError::BackendUnavailable(
            "OpenVINO reported no available devices",
        ));
    }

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

/// Result of validating a resident chain before any device command is issued.
struct ChainPlan {
    /// Resident lease ids retained for the whole chain; the caller must release
    /// them once the final device fence completes (or on failure).
    pinned: Vec<u64>,
    fused_stages: usize,
    pixel_count: usize,
    bytes_read: u64,
    bytes_written: u64,
    /// Largest RGBA8 image slot any stage reads or writes.
    max_image_bytes: usize,
}

/// Validates an entire chain against this backend's buffers and the resident
/// registry before anything is dispatched, so a partially invalid chain can
/// never leave a half-written intermediate behind.
///
/// On success every lease in `step.pinned` is retained and returned in
/// [`ChainPlan::pinned`]. On failure the pins this call acquired are released
/// again before the error is returned.
fn plan_chain(
    steps: &[ChainDispatchStep],
    active: &HashMap<BufferId, BufferEntry>,
    owner: DeviceResourceOwner,
    generation: DeviceGeneration,
    resident: &mut ResidentResourceRegistry,
) -> Result<ChainPlan, ComputeError> {
    if steps.is_empty() {
        return Err(ComputeError::EmptyPipeline);
    }
    let mut plan = ChainPlan {
        pinned: Vec::new(),
        fused_stages: 0,
        pixel_count: 0,
        bytes_read: 0,
        bytes_written: 0,
        max_image_bytes: 0,
    };
    let mut pinned: Vec<u64> = Vec::new();
    let attempt: Result<(), ComputeError> = (|| {
        for (index, step) in steps.iter().enumerate() {
            if step.width == 0 || step.height == 0 {
                return Err(ComputeError::InvalidParameter(
                    "chain dispatch dimensions must be non-zero",
                ));
            }
            if step.fusion.is_empty() {
                return Err(ComputeError::EmptyPipeline);
            }
            if index > 0 && steps[index - 1].dst.id != step.src.id {
                return Err(ComputeError::InvalidParameter(
                    "chain stage source is not the previous stage destination",
                ));
            }
            // Retain only the leases this chain has not already pinned, so two
            // stages sharing one lease add exactly one holder and the single
            // release at the end balances it.
            let new_pins: Vec<u64> = step
                .pinned
                .iter()
                .copied()
                .filter(|id| !pinned.contains(id))
                .collect();
            resident.retain(&new_pins)?;
            pinned.extend(new_pins);
            for (handle, writable) in [(step.src, false), (step.dst, true)] {
                if handle.owner != owner {
                    return Err(ComputeError::InvalidParameter(
                        "chain buffer handle belongs to another device",
                    ));
                }
                if handle.generation != generation {
                    return Err(ComputeError::StaleSubmission(format!(
                        "chain buffer {} belongs to an older device generation",
                        handle.id.0
                    )));
                }
                let entry = active
                    .get(&handle.id)
                    .ok_or(ComputeError::BufferNotFound(handle.id))?;
                let expected = (step.width as usize)
                    .checked_mul(step.height as usize)
                    .and_then(|pixels| pixels.checked_mul(4))
                    .ok_or(ComputeError::InvalidParameter(
                        "chain dispatch byte length overflow",
                    ))?;
                if entry.data.len() != expected || handle.byte_len != expected {
                    return Err(ComputeError::BufferSizeMismatch {
                        expected,
                        actual: entry.data.len(),
                    });
                }
                if writable && !entry.usage.is_writable() {
                    return Err(ComputeError::InvalidParameter(
                        "chain destination buffer is not writable",
                    ));
                }
                if !writable && !entry.usage.is_readable() {
                    return Err(ComputeError::InvalidParameter(
                        "chain source buffer is not readable",
                    ));
                }
            }
            let pixels = (step.width as usize) * (step.height as usize);
            plan.pixel_count = plan.pixel_count.saturating_add(pixels);
            plan.fused_stages = plan.fused_stages.saturating_add(step.fusion.len());
            plan.bytes_read = plan.bytes_read.saturating_add((pixels * 4) as u64);
            plan.bytes_written = plan.bytes_written.saturating_add((pixels * 4) as u64);
            plan.max_image_bytes = plan
                .max_image_bytes
                .max(step.src.byte_len)
                .max(step.dst.byte_len);
        }
        Ok(())
    })();
    match attempt {
        Ok(()) => {
            plan.pinned = pinned;
            Ok(plan)
        }
        Err(err) => {
            resident.release_holders_stale_ok(&pinned);
            Err(err)
        }
    }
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
    /// Device context generation stamped into every handle this backend issues.
    generation: DeviceGeneration,
    /// Lease registry keeping pinned LUT/mask/intermediate resources alive for
    /// the duration of a resident chain.
    resident: ResidentResourceRegistry,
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
            generation: DeviceGeneration::INITIAL,
            resident: ResidentResourceRegistry::new(),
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

    /// Resource owner stamped into every handle this backend accepts.
    pub fn owner(&self) -> DeviceResourceOwner {
        DeviceResourceOwner::new(Backend::Sycl, 0)
    }

    /// Current device context generation. Bumped by
    /// [`ComputeBackend::rebuild_after_device_loss`] so stale handles are
    /// rejected instead of being replayed against a dead context.
    pub fn generation(&self) -> DeviceGeneration {
        self.generation
    }

    /// Self-describing handle for a buffer in this backend's staging pool.
    pub fn buffer_handle(&self, id: BufferId) -> Option<DeviceBufferHandle> {
        self.active.get(&id).map(|entry| DeviceBufferHandle {
            id,
            owner: self.owner(),
            byte_len: entry.data.len(),
            usage: entry.usage,
            generation: self.generation,
        })
    }

    /// Read-only view of the resident chain-resource lease registry.
    pub fn resident_registry(&self) -> &ResidentResourceRegistry {
        &self.resident
    }

    /// Mutable view used to register LUT/mask/intermediate leases before a
    /// chain references them.
    pub fn resident_registry_mut(&mut self) -> &mut ResidentResourceRegistry {
        &mut self.resident
    }

    /// Drops idle host staging buffers and idle device allocations, then
    /// removes zero-holder resident leases. Work still in flight is never
    /// disturbed. Returns the number of leases + buffers released.
    pub fn reclaim_memory(&mut self) -> usize {
        let leases = self.resident.reclaim_idle().len();
        let host_buffers = self.free_pool.len();
        let device_buffers = self.device_pool.stats().pooled_buffers;
        self.trim_pool();
        leases + host_buffers + device_buffers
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
        let module = context.load_module(key, &bytes, PIXEL_FUSION_ENTRY)?;
        if let SyclState::Ready { module: slot, .. } = &mut self.state {
            *slot = Some(Arc::clone(&module));
        }
        Ok(module)
    }

    fn resolve_module(&self) -> Result<(ModuleKey, Vec<u8>), ComputeError> {
        if !self.module_bytes.is_empty() {
            return Ok((
                ModuleKey::memory(&self.module_bytes, PIXEL_FUSION_ENTRY),
                self.module_bytes.clone(),
            ));
        }
        let path = module_path_from_environment_or_executable()?;
        verify_module_manifest(&path)?;
        let bytes = std::fs::read(&path).map_err(|_| {
            ComputeError::BackendUnavailable("Intel module file could not be read")
        })?;
        if bytes.is_empty() {
            return Err(ComputeError::BackendUnavailable(SYCL_KERNEL_UNAVAILABLE));
        }
        Ok((ModuleKey::path(path, PIXEL_FUSION_ENTRY), bytes))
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

    /// Submit a chain of fused stages over already-resident device buffers.
    ///
    /// Without a real Level Zero context or a compiled module this is a typed
    /// [`ComputeError::BackendUnavailable`] refusal in *every* execution mode;
    /// the adapter never runs the CPU reference and labels it SYCL. With a real
    /// device the whole chain is one submission: only the two ping-pong image
    /// slots and one LUT slot stay on the device, so no intermediate crosses the
    /// bus. The final destination is read back into the staging buffer, and the
    /// receipt reports that readback honestly rather than claiming a residency
    /// it did not achieve.
    fn dispatch_chain_buffer(
        &mut self,
        steps: &[ChainDispatchStep],
    ) -> Result<ChainDispatchReceipt, ComputeError> {
        // An empty chain is a caller error independent of device state, so it
        // is reported before the runtime is consulted (as CUDA and CPU do).
        if steps.is_empty() {
            return Err(ComputeError::EmptyPipeline);
        }
        if !matches!(self.state, SyclState::Ready { .. }) {
            return Err(self.unavailable());
        }
        let module = self.ensure_module()?;
        let _dispatch_guard = module.dispatch_lock.lock().map_err(|_| {
            ComputeError::BackendUnavailable("Level Zero kernel dispatch lock is poisoned")
        })?;
        let (api, context, device) = match &self.state {
            SyclState::Ready { context, .. } => (context.api, context.context, context.device),
            SyclState::Unavailable(reason) => {
                return Err(ComputeError::BackendUnavailable(reason))
            }
        };
        let owner = self.owner();
        let plan = plan_chain(
            steps,
            &self.active,
            owner,
            self.generation,
            &mut self.resident,
        )?;

        // Seed the device source slot from the first stage's staging buffer.
        let seed = match self.active.get(&steps[0].src.id) {
            Some(entry) => entry.data.clone(),
            None => {
                self.resident.release_holders_stale_ok(&plan.pinned);
                return Err(ComputeError::BufferNotFound(steps[0].src.id));
            }
        };

        let output = unsafe {
            run_chain(
                api,
                context,
                device,
                module.kernel,
                &mut self.device_pool,
                steps,
                &plan,
                &seed,
            )
        };
        // The single submission has fully completed (the event wait drained
        // it), so every pin acquired for this chain can be released now.
        self.resident.release_holders_stale_ok(&plan.pinned);
        let output = output?;

        let last = steps.last().expect("chain is non-empty");
        let last_entry = self
            .active
            .get_mut(&last.dst.id)
            .ok_or(ComputeError::BufferNotFound(last.dst.id))?;
        if last_entry.data.len() == output.len() {
            last_entry.data.copy_from_slice(&output);
        }

        Ok(ChainDispatchReceipt {
            backend: Backend::Sycl,
            owner,
            chain_len: steps.len(),
            stages: steps.len(),
            fused_stages: plan.fused_stages,
            pixel_count: plan.pixel_count,
            memory_passes: steps.len(),
            bytes_read: plan.bytes_read,
            bytes_written: plan.bytes_written,
            // The chain kept every intermediate on the device; only the final
            // destination was read back, and that is reported truthfully.
            d2h_bytes: output.len() as u64,
            readbacks: output.len() as u64,
            token: None,
            fallback_reason: None,
        })
    }

    /// Rebuild after device loss: bump the generation so every outstanding
    /// handle is rejected as stale, drop the staging pool, the device pool and
    /// the compiled-pipeline cache, and invalidate all resident leases.
    fn rebuild_after_device_loss(&mut self) -> Result<(), ComputeError> {
        self.generation.0 += 1;
        self.active.clear();
        self.pipeline_cache.clear();
        self.trim_pool();
        let _ = self.resident.on_device_lost();
        // The loaded module belongs to the process-wide cache, not this
        // instance; the next dispatch re-resolves it against the new context.
        if let SyclState::Ready { module, .. } = &mut self.state {
            *module = None;
        }
        Ok(())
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
        assert_eq!(REQUIRED_OV_SYMBOLS.len(), 4);
        let unique: std::collections::HashSet<_> = REQUIRED_OV_SYMBOLS.iter().collect();
        assert_eq!(unique.len(), REQUIRED_OV_SYMBOLS.len());
        for name in REQUIRED_OV_SYMBOLS {
            assert!(
                name.starts_with("ov_"),
                "OpenVINO C API 2.x symbols are ov_*: {name}"
            );
            assert!(!name.starts_with("ie_"), "legacy 1.x symbol leaked: {name}");
        }
        for required in [
            "ov_core_create",
            "ov_core_free",
            "ov_core_get_available_devices",
            "ov_available_devices_free",
        ] {
            assert!(
                REQUIRED_OV_SYMBOLS.contains(&required),
                "missing OpenVINO C API 2.x symbol: {required}"
            );
        }
        assert!(REQUIRED_ZE_SYMBOLS.contains(&"zeInit"));
    }

    #[test]
    fn level_zero_structure_types_and_event_desc_match_the_public_abi() {
        // Values from `ze_structure_type_t` in the public `ze_api.h`.
        assert_eq!(ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES, 0x0002_0006);
        // Fallback base type for a loader that rejects the versioned one.
        assert_eq!(ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_BASE, 0x3);
        assert_eq!(ZE_STRUCTURE_TYPE_CONTEXT_DESC, 0xd);
        assert_eq!(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, 0xe);
        assert_eq!(ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, 0xf);
        assert_eq!(ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, 0x10);
        assert_eq!(ZE_STRUCTURE_TYPE_EVENT_DESC, 0x11);
        assert_eq!(ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, 0x14);
        assert_eq!(ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, 0x15);
        assert_eq!(ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES, 0x5);
        assert_eq!(ZE_STRUCTURE_TYPE_MODULE_DESC, 0x1b);
        assert_eq!(ZE_STRUCTURE_TYPE_KERNEL_DESC, 0x1d);
        // Device memory allocation precedes host memory allocation, and both
        // precede `ZE_STRUCTURE_TYPE_MODULE_DESC == 0x1b`.
        assert!(ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC < ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC);
        assert!(ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC < ZE_STRUCTURE_TYPE_MODULE_DESC);
        // `ZE_EVENT_POOL_FLAG_HOST_VISIBLE = ZE_BIT(0)`;
        // `ZE_EVENT_SCOPE_FLAG_HOST = ZE_BIT(2)`.
        assert_eq!(ZE_EVENT_POOL_FLAG_HOST_VISIBLE, 0x1);
        assert_eq!(ZE_EVENT_SCOPE_FLAG_HOST, 0x4);
        // `ze_event_desc_t` begins with `stype`/`pNext` like every descriptor;
        // the three trailing `uint32_t` fields pad the struct out to 32 bytes.
        assert_eq!(std::mem::size_of::<ZeEventDesc>(), 32);
        let desc = ZeEventDesc {
            stype: ZE_STRUCTURE_TYPE_EVENT_DESC,
            p_next: std::ptr::null(),
            index: 0,
            signal: ZE_EVENT_SCOPE_FLAG_HOST,
            wait: 0,
        };
        assert_eq!(desc.stype, 0x11);
        assert_eq!(desc.signal, 0x4);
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
        // Intel family notes and the optional subgroup pin.
        assert!(PIXEL_FUSION_CL.contains("intel_reqd_sub_group_size"));
        assert!(PIXEL_FUSION_CL.contains("PIXEL_FUSION_MAX_OPS == 16"));
        // Distinct USM allocations: the kernel relies on `restrict`.
        assert!(PIXEL_FUSION_CL.contains("*restrict src"));
        assert!(PIXEL_FUSION_CL.contains("*restrict dst"));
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

    fn test_capabilities(
        device_class: IntelDeviceClass,
        subgroup_sizes: u64,
        integrated: bool,
    ) -> IntelCapabilities {
        IntelCapabilities {
            device_class,
            subgroup_sizes,
            max_subgroup_size: 32,
            local_mem_size: 64 * 1024,
            max_work_group_size: [1024, 1024, 64],
            max_work_group_count: [u32::MAX, u32::MAX, u32::MAX],
            xmx_slices: 0,
            p_cores: 6,
            e_cores: 8,
            integrated,
            vendor_id: 0x8086,
            device_id: 0x56a0,
        }
    }

    #[test]
    fn software_intel_candidates_do_not_claim_device_capabilities() {
        let caps = IntelCapabilities {
            device_class: IntelDeviceClass::Unknown,
            subgroup_sizes: 0,
            max_subgroup_size: 0,
            local_mem_size: 0,
            max_work_group_size: [0, 0, 0],
            max_work_group_count: [0, 0, 0],
            xmx_slices: 0,
            p_cores: 1,
            e_cores: 0,
            integrated: false,
            vendor_id: 0,
            device_id: 0,
        };
        assert_eq!(caps.device_class, IntelDeviceClass::Unknown);
        assert!(!caps.has_xmx());
        assert!(!caps.supports_subgroup(8));
        assert!(!caps.supports_subgroup(16));
        assert_eq!(caps.thread_budget(false), 1);
    }

    #[test]
    fn subgroup_xmx_and_pe_core_budget_are_explicit() {
        // Bits 8/16/32 are the legal widths; a mask without bit 32 means the
        // device cannot be asked for SIMD32.
        let caps = test_capabilities(
            IntelDeviceClass::CoreUltra,
            (1u64 << 8) | (1u64 << 16) | (1u64 << 32),
            true,
        );
        assert!(caps.supports_subgroup(8));
        assert!(caps.supports_subgroup(16));
        assert!(caps.supports_subgroup(32));
        assert!(!caps.supports_subgroup(0));
        assert!(!caps.supports_subgroup(64));
        assert!(caps.integrated);
        assert_eq!(caps.vendor_id, 0x8086);
        assert_eq!(caps.thread_budget(true), 6);
        assert_eq!(caps.thread_budget(false), 14);
        let legacy = test_capabilities(IntelDeviceClass::IrisXe, (1u64 << 8) | (1u64 << 16), true);
        assert!(!legacy.supports_subgroup(32), "Gen12 LP reports no SIMD32 here");
        assert_eq!(legacy.local_mem_size, 64 * 1024);
        let no_xmx = IntelCapabilities {
            xmx_slices: 0,
            ..caps.clone()
        };
        assert!(!no_xmx.has_xmx());
    }

    #[test]
    fn device_family_labels_are_advisory_and_never_guessed() {
        assert_eq!(classify_intel_device(0x56a0, false), IntelDeviceClass::Arc);
        assert_eq!(classify_intel_device(0xe20b, false), IntelDeviceClass::Xe2);
        assert_eq!(classify_intel_device(0x64a0, true), IntelDeviceClass::Xe2);
        assert_eq!(classify_intel_device(0x7d55, true), IntelDeviceClass::CoreUltra);
        assert_eq!(classify_intel_device(0x9a49, true), IntelDeviceClass::IrisXe);
        // Unknown ids stay Unknown regardless of the integrated flag.
        assert_eq!(classify_intel_device(0x1234, false), IntelDeviceClass::Unknown);
        assert_eq!(classify_intel_device(0xffff, true), IntelDeviceClass::Unknown);
    }

    #[test]
    fn stage_launch_validation_rejects_malformed_descriptors() {
        let good = |args: Vec<ZeStageArg>| ZeStageLaunch {
            entry: "demosaic_bayer",
            format: ZE_MODULE_FORMAT_IL_SPIRV,
            module: spirv_stub(),
            group_size: [8, 8, 1],
            group_count: [4, 4, 1],
            slm_bytes: 0,
            args,
            shared_memory: false,
        };
        let ok = good(vec![
            ZeStageArg::Input(vec![0u8; 16]),
            ZeStageArg::Output(64),
            ZeStageArg::Scalar(vec![0u8; 16]),
        ]);
        assert_eq!(ok.validate(), Ok(()));

        // A zero-initialised accumulator is a valid output.
        let zeroed = good(vec![
            ZeStageArg::Input(vec![0u8; 16]),
            ZeStageArg::OutputZeroed(4096),
            ZeStageArg::Scalar(vec![0u8; 16]),
        ]);
        assert_eq!(zeroed.validate(), Ok(()));
        let mut zero_length = zeroed.clone();
        zero_length.args[1] = ZeStageArg::OutputZeroed(0);
        assert!(zero_length.validate().is_err());

        // Format must agree with the image header: a SPIR-V blob cannot be
        // declared as ZEBIN.
        let mut wrong_format = ok.clone();
        wrong_format.format = ZE_MODULE_FORMAT_NATIVE;
        assert!(matches!(
            wrong_format.validate(),
            Err(ComputeError::BackendUnavailable(_))
        ));

        let mut empty_module = ok.clone();
        empty_module.module.clear();
        assert!(empty_module.validate().is_err());

        // 32x32=1024 is the ceiling; 32x64 is over it.
        let mut oversized_group = ok.clone();
        oversized_group.group_size = [32, 64, 1];
        assert!(oversized_group.validate().is_err());

        let mut zero_group = ok.clone();
        zero_group.group_size = [0, 8, 1];
        assert!(zero_group.validate().is_err());

        let mut no_output = ok.clone();
        no_output.args = vec![ZeStageArg::Input(vec![1, 2, 3, 4])];
        assert!(no_output.validate().is_err());

        let mut slm_over_budget = ok.clone();
        slm_over_budget.slm_bytes = ZE_MAX_SLM_BYTES + 1;
        assert!(slm_over_budget.validate().is_err());

        let mut empty_scalar = ok;
        empty_scalar.args[2] = ZeStageArg::Scalar(Vec::new());
        assert!(empty_scalar.validate().is_err());
    }

    #[test]
    fn stage_launch_without_a_driver_is_a_typed_refusal() {
        // `execute_stage_launch` must never fabricate a completed GPU run.
        // Either the loader is absent or `zeModuleCreate` rejects the stub.
        let launch = ZeStageLaunch {
            entry: "demosaic_bayer",
            format: ZE_MODULE_FORMAT_IL_SPIRV,
            module: spirv_stub(),
            group_size: [8, 8, 1],
            group_count: [1, 1, 1],
            slm_bytes: 0,
            args: vec![
                ZeStageArg::Input(vec![0u8; 16]),
                ZeStageArg::Output(64),
                ZeStageArg::Scalar(vec![0u8; 16]),
            ],
            shared_memory: true,
        };
        match execute_stage_launch(&launch) {
            Err(ComputeError::BackendUnavailable(_)) => {}
            other => panic!("stage launch must refuse without a real module, got {other:?}"),
        }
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

    // ---- Resident chain: typed refusals and generation checks ---------------

    fn chain_buffers() -> (DeviceResourceOwner, DeviceGeneration) {
        (DeviceResourceOwner::new(Backend::Sycl, 0), DeviceGeneration::INITIAL)
    }

    fn handle(
        id: u64,
        owner: DeviceResourceOwner,
        generation: DeviceGeneration,
        byte_len: usize,
        usage: BufferUsage,
    ) -> DeviceBufferHandle {
        DeviceBufferHandle {
            id: BufferId(id),
            owner,
            byte_len,
            usage,
            generation,
        }
    }

    fn active_with(entries: &[(u64, usize, BufferUsage)]) -> HashMap<BufferId, BufferEntry> {
        entries
            .iter()
            .map(|(id, len, usage)| {
                (
                    BufferId(*id),
                    BufferEntry {
                        data: vec![0u8; *len],
                        usage: *usage,
                    },
                )
            })
            .collect()
    }

    #[test]
    fn chain_dispatch_refuses_without_a_device_in_every_mode() {
        let (owner, generation) = chain_buffers();
        let step = ChainDispatchStep::new(
            handle(1, owner, generation, 4 * 4 * 4, BufferUsage::StorageRead),
            handle(2, owner, generation, 4 * 4 * 4, BufferUsage::StorageWrite),
            4,
            4,
            ordered_chain(),
        );
        // `new()` is inert, so dispatch must return the typed refusal rather
        // than running a CPU reference and labelling it SYCL. The backend has
        // no fallback mode: every dispatch is held to the strict contract.
        let mut backend = SyclComputeBackend::new();
        assert_eq!(
            backend.dispatch_chain_buffer(&[step.clone()]).err(),
            Some(ComputeError::BackendUnavailable(SYCL_KERNEL_UNAVAILABLE))
        );
        // An empty chain is the typed empty-pipeline error, checked before the
        // runtime and never a fabricated success.
        assert_eq!(
            backend.dispatch_chain_buffer(&[]).err(),
            Some(ComputeError::EmptyPipeline)
        );
        // A module image without a real Level Zero module is still refused:
        // the driver state is checked before the module is consulted.
        let mut with_module = SyclComputeBackend::new()
            .with_module(spirv_stub())
            .expect("binary module accepted");
        assert_eq!(
            with_module.dispatch_chain_buffer(&[step]).err(),
            Some(ComputeError::BackendUnavailable(SYCL_KERNEL_UNAVAILABLE))
        );
    }

    #[test]
    fn plan_chain_validates_owner_generation_and_sizes_before_dispatch() {
        let (owner, generation) = chain_buffers();
        let active = active_with(&[
            (1, 4 * 4 * 4, BufferUsage::StorageRead),
            (2, 4 * 4 * 4, BufferUsage::StorageWrite),
        ]);
        let mut resident = ResidentResourceRegistry::new();

        // Happy path: one resident stage over two valid buffers.
        let good = ChainDispatchStep::new(
            handle(1, owner, generation, 4 * 4 * 4, BufferUsage::StorageRead),
            handle(2, owner, generation, 4 * 4 * 4, BufferUsage::StorageWrite),
            4,
            4,
            ordered_chain(),
        );
        let plan = plan_chain(&[good], &active, owner, generation, &mut resident).unwrap();
        assert_eq!(plan.pixel_count, 16);
        assert_eq!(plan.bytes_read, 64);
        assert_eq!(plan.max_image_bytes, 64);
        assert!(plan.pinned.is_empty());

        // Another device's handle is refused.
        let foreign = ChainDispatchStep::new(
            handle(
                1,
                DeviceResourceOwner::new(Backend::Sycl, 1),
                generation,
                4 * 4 * 4,
                BufferUsage::StorageRead,
            ),
            handle(2, owner, generation, 4 * 4 * 4, BufferUsage::StorageWrite),
            4,
            4,
            ordered_chain(),
        );
        assert_eq!(
            plan_chain(&[foreign], &active, owner, generation, &mut resident).err(),
            Some(ComputeError::InvalidParameter(
                "chain buffer handle belongs to another device"
            ))
        );

        // A handle from an older generation is a stale submission.
        let stale = ChainDispatchStep::new(
            handle(1, owner, DeviceGeneration(0), 4 * 4 * 4, BufferUsage::StorageRead),
            handle(2, owner, generation, 4 * 4 * 4, BufferUsage::StorageWrite),
            4,
            4,
            ordered_chain(),
        );
        assert!(matches!(
            plan_chain(&[stale], &active, owner, generation, &mut resident),
            Err(ComputeError::StaleSubmission(_))
        ));

        // A byte-length mismatch is reported, not silently truncated.
        let wrong_size = ChainDispatchStep::new(
            handle(1, owner, generation, 4 * 4 * 4, BufferUsage::StorageRead),
            handle(2, owner, generation, 4 * 4 * 4, BufferUsage::StorageWrite),
            5,
            4,
            ordered_chain(),
        );
        assert!(matches!(
            plan_chain(&[wrong_size], &active, owner, generation, &mut resident),
            Err(ComputeError::BufferSizeMismatch { .. })
        ));

        // A read-only destination is refused.
        let read_only_active = active_with(&[
            (1, 4 * 4 * 4, BufferUsage::StorageRead),
            (2, 4 * 4 * 4, BufferUsage::StorageRead),
        ]);
        let read_only_dst = ChainDispatchStep::new(
            handle(1, owner, generation, 4 * 4 * 4, BufferUsage::StorageRead),
            handle(2, owner, generation, 4 * 4 * 4, BufferUsage::StorageRead),
            4,
            4,
            ordered_chain(),
        );
        assert_eq!(
            plan_chain(
                &[read_only_dst],
                &read_only_active,
                owner,
                generation,
                &mut resident
            )
            .err(),
            Some(ComputeError::InvalidParameter(
                "chain destination buffer is not writable"
            ))
        );

        // An unknown buffer id is a typed BufferNotFound.
        let missing = ChainDispatchStep::new(
            handle(9, owner, generation, 4 * 4 * 4, BufferUsage::StorageRead),
            handle(2, owner, generation, 4 * 4 * 4, BufferUsage::StorageWrite),
            4,
            4,
            ordered_chain(),
        );
        assert_eq!(
            plan_chain(&[missing], &active, owner, generation, &mut resident).err(),
            Some(ComputeError::BufferNotFound(BufferId(9)))
        );
    }

    #[test]
    fn plan_chain_retains_pins_and_releases_them_on_failure() {
        use crate::compute_backend::ResidentKind;
        let (owner, generation) = chain_buffers();
        let active = active_with(&[
            (1, 4 * 4 * 4, BufferUsage::StorageRead),
            (2, 4 * 4 * 4, BufferUsage::StorageWrite),
        ]);
        let mut resident = ResidentResourceRegistry::new();
        let lease = resident.register(ResidentKind::Lut, owner, 1024);

        // Success retains the lease for the chain's lifetime.
        let good = ChainDispatchStep::new(
            handle(1, owner, generation, 4 * 4 * 4, BufferUsage::StorageRead),
            handle(2, owner, generation, 4 * 4 * 4, BufferUsage::StorageWrite),
            4,
            4,
            ordered_chain(),
        )
        .with_pinned(vec![lease]);
        let plan = plan_chain(&[good], &active, owner, generation, &mut resident).unwrap();
        assert_eq!(plan.pinned, vec![lease]);
        assert!(!resident.can_reclaim(lease), "pin holds the lease");
        resident.release_holders_stale_ok(&plan.pinned);
        assert!(resident.can_reclaim(lease), "pin released");

        // A failing chain releases the pins it acquired.
        let failing = ChainDispatchStep::new(
            handle(1, owner, DeviceGeneration(0), 4 * 4 * 4, BufferUsage::StorageRead),
            handle(2, owner, generation, 4 * 4 * 4, BufferUsage::StorageWrite),
            4,
            4,
            ordered_chain(),
        )
        .with_pinned(vec![lease]);
        assert!(plan_chain(&[failing], &active, owner, generation, &mut resident).is_err());
        assert!(
            resident.can_reclaim(lease),
            "failed chain must not leave a dangling pin"
        );

        // An unknown lease id is a typed ResourceNotResident error.
        let unknown_pin = ChainDispatchStep::new(
            handle(1, owner, generation, 4 * 4 * 4, BufferUsage::StorageRead),
            handle(2, owner, generation, 4 * 4 * 4, BufferUsage::StorageWrite),
            4,
            4,
            ordered_chain(),
        )
        .with_pinned(vec![9999]);
        assert!(matches!(
            plan_chain(&[unknown_pin], &active, owner, generation, &mut resident),
            Err(ComputeError::ResourceNotResident(_))
        ));
    }

    #[test]
    fn plan_chain_pins_a_shared_lease_once_across_stages() {
        use crate::compute_backend::ResidentKind;
        let (owner, generation) = chain_buffers();
        // Two chained stages: stage 1 writes buffer 2, stage 2 reads buffer 2
        // and writes buffer 3, so the chain is contiguous.
        let active = active_with(&[
            (1, 4 * 4 * 4, BufferUsage::StorageRead),
            (2, 4 * 4 * 4, BufferUsage::StorageReadWrite),
            (3, 4 * 4 * 4, BufferUsage::StorageWrite),
        ]);
        let mut resident = ResidentResourceRegistry::new();
        let lease = resident.register(ResidentKind::Lut, owner, 1024);

        // Both stages pin the same LUT lease; the chain must retain it once so
        // a single release fully balances the holder count.
        let first = ChainDispatchStep::new(
            handle(1, owner, generation, 4 * 4 * 4, BufferUsage::StorageRead),
            handle(2, owner, generation, 4 * 4 * 4, BufferUsage::StorageReadWrite),
            4,
            4,
            ordered_chain(),
        )
        .with_pinned(vec![lease]);
        let second = ChainDispatchStep::new(
            handle(2, owner, generation, 4 * 4 * 4, BufferUsage::StorageReadWrite),
            handle(3, owner, generation, 4 * 4 * 4, BufferUsage::StorageWrite),
            4,
            4,
            ordered_chain(),
        )
        .with_pinned(vec![lease]);
        let plan =
            plan_chain(&[first, second], &active, owner, generation, &mut resident).unwrap();
        assert_eq!(plan.pinned, vec![lease], "one pin per distinct lease");
        resident.release_holders_stale_ok(&plan.pinned);
        assert!(
            resident.can_reclaim(lease),
            "a shared pin must not leak a holder"
        );
    }

    #[test]
    fn generation_reclaim_and_device_loss_are_explicit_without_a_device() {
        let mut backend = SyclComputeBackend::new();
        assert_eq!(backend.generation(), DeviceGeneration::INITIAL);
        assert_eq!(backend.owner(), DeviceResourceOwner::new(Backend::Sycl, 0));
        // No device: nothing to reclaim and nothing resident.
        assert_eq!(backend.reclaim_memory(), 0);
        assert_eq!(backend.resident_registry().lease_count(), 0);
        // Device loss bumps the generation even while unavailable, so a handle
        // issued before the event can never be replayed.
        backend.rebuild_after_device_loss().unwrap();
        assert_eq!(backend.generation(), DeviceGeneration(2));
        assert_eq!(backend.resident_registry().generation(), DeviceGeneration(2));
    }
}
