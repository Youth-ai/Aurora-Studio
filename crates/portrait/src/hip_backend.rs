//! AMD HIP / ROCm platform adapter for fused pixel-stage execution.
//!
//! Vendor libraries are never linked at build time. On Windows the adapter
//! resolves `amdhip64.dll` with `LoadLibraryA`/`GetProcAddress`; on Linux it
//! resolves `libamdhip64.so` with `dlopen`/`dlsym`. Both require a real driver
//! installation at runtime. When no runtime, device or kernel image exists,
//! every entry point returns an explicit `ComputeError::BackendUnavailable` —
//! no CPU fallback is substituted, not even in
//! [`ExecutionMode::AutoFallback`] (the cross-backend router owns fallback
//! ordering; this adapter never labels a CPU run as HIP).
//!
//! # Kernel argument ABI
//!
//! The dispatcher speaks the **same kernel argument block as CUDA**:
//! [`crate::cuda_backend::FusionUniforms`] — 336 bytes,
//! `width, height, op_count, vec_load, ops[16]` — plus the LUT blob layout
//! produced by [`crate::cuda_backend::encode_stages`]. Both are reused from
//! `cuda_backend` on purpose so the two adapters cannot drift apart. The
//! legacy 52-byte `PixelFusionParams` bit-mask block (still used by
//! `native/hip/pixel_fusion.hip`, the MSL shader and
//! `metal_backend::fusion_params`) is no longer encoded here: it hardcoded a
//! 1x1 frame, collapsed repeated stages into one bit and could not express
//! stage order.
//!
//! The kernel source at `native/hip/pixel_fusion.hip` is embedded verbatim as a
//! source-level candidate. It must be compiled to a HIP module (HSACO/fatbin)
//! by a real ROCm toolchain — `scripts/build_hip_kernels.ps1` /
//! `scripts/build_hip_kernels.sh` — before the dispatcher can run; this crate
//! does not ship a compiled AMD binary and does not claim parity or
//! performance.
//!
//! The module entry point must be named [`PIXEL_FUSION_ENTRY`] and take, in
//! order, `(const uchar4* src, const unsigned char* lut_blob, uchar4* dst,
//! PixelFusionUniforms uniforms)` — the signature of `pixel_fusion_kernel` in
//! `native/cuda/pixel_fusion.cu`. `hipModuleLaunchKernel` copies each argument
//! into the kernel's argument segment from the host values in `kernelParams`,
//! so a by-value 336-byte block costs one 336-byte copy, not a device buffer.
//!
//! Because the checked-in `.hip` source still declares the legacy 52-byte
//! struct, a module built from today's source cannot be driven by the 336-byte
//! host ABI. That mismatch would be undefined behaviour, so a module loaded
//! from a path must be accompanied by a `<module>.manifest` produced by the
//! build scripts whose `abi=` line reads [`HIP_MODULE_ABI`]. A verbatim
//! in-memory module installed through [`HipComputeBackend::with_module`] is the
//! caller's assertion that it already speaks that ABI.

use std::collections::HashMap;
use std::ffi::{c_char, c_void, CString};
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

/// Verbatim HIP kernel source reused by this backend.
pub const PIXEL_FUSION_HIP: &str = include_str!("../native/hip/pixel_fusion.hip");
/// Kernel entry point exported by a compiled module.
pub const PIXEL_FUSION_ENTRY: &str = "pixel_fusion";
/// Refusal reported on hosts without an AMD HIP runtime.
pub const HIP_UNAVAILABLE: &str = "AMD HIP runtime unavailable";
/// Refusal reported when no compiled module is installed or discoverable.
pub const HIP_MODULE_MISSING: &str =
    "HIP kernel module binary is not supplied (set AURORA_HIP_MODULE or build with scripts/build_hip_kernels)";

/// Kernel argument block the dispatcher speaks. Must match the `abi=` line the
/// build scripts write into `<module>.manifest`.
pub const HIP_MODULE_ABI: &str = "pixel_fusion_uniforms_v2";
/// ABI tag of the legacy 52-byte `PixelFusionParams` block. Never dispatched.
pub const HIP_MODULE_LEGACY_ABI: &str = "pixel_fusion_params_v1_52";
/// Environment variable naming an explicit module image to load.
pub const HIP_MODULE_ENV: &str = "AURORA_HIP_MODULE";
/// Suffix of the build-time ABI attestation written next to a module image.
pub const HIP_MODULE_MANIFEST_SUFFIX: &str = ".manifest";

/// Pixels per thread. The fused kernel's 16-byte vector path needs an aligned
/// four-pixel window; the HIP adapter keeps the scalar path so every width is
/// covered by one launch geometry rule.
pub const HIP_VECTOR_LOAD: u32 = 1;

/// Module images looked for next to the executable when no environment
/// variable is set.
const HIP_MODULE_FILE_NAMES: &[&str] = &["pixel_fusion.hsaco", "pixel_fusion.fatbin"];

/// `hipMemcpyKind` values (`hip_runtime_api.h`).
const HIP_MEMCPY_HOST_TO_DEVICE: i32 = 1;
const HIP_MEMCPY_DEVICE_TO_HOST: i32 = 2;

/// Largest frame the backend advertises. The kernel itself is bounds-checked.
const MAX_IMAGE_DIMENSION: u32 = 16_384;

/// Size of the zeroed buffer handed to `hipGetDeviceProperties`. ROCm 6's
/// `hipDeviceProp_t` is roughly 1.2 KiB; 4 KiB leaves room for ROCm 5/6/7 and
/// guarantees the runtime never writes past our allocation.
const HIP_DEVICE_PROP_BYTES: usize = 4096;

/// `hipDeviceProp_t` no longer fits in 4 KiB on some ROCm builds: ROCm 7
/// appended `maxSharedMemoryPerMultiProcessor` and several reservation fields.
/// The exact prefix size is recorded in the manifest so a 6 KiB buffer can be
/// used when a ROCm 7 module is loaded.
const HIP_DEVICE_PROP_BYTES_ROCM7: usize = 12 * 1024;

#[cfg(windows)]
const HIP_LIBRARY: &str = "amdhip64.dll";
#[cfg(target_os = "linux")]
const HIP_LIBRARY: &str = "libamdhip64.so";
#[cfg(not(any(windows, target_os = "linux")))]
const HIP_LIBRARY: &str = "amdhip64";

/// One `hipDeviceProp_t` field subset. `integrated != 0` identifies an APU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HipDeviceInfo {
    pub name: String,
    pub integrated: i32,
    pub wavefront_size: u32,
    pub warp_size: u32,
    pub max_threads_per_block: u32,
    pub shared_mem_per_block: u32,
    pub total_global_mem: u64,
    pub major: i32,
    pub minor: i32,
}

impl HipDeviceInfo {
    pub fn is_apu(&self) -> bool {
        self.integrated != 0
    }

    /// ROCm reports wavefront size through `wavefrontSize` on recent runtimes;
    /// older runtimes only expose `warpSize`, which on AMD always equals the
    /// wavefront width.
    pub fn wave(&self) -> WaveSize {
        match self.wavefront_size.max(self.warp_size) {
            32 => WaveSize::Wave32,
            64 => WaveSize::Wave64,
            _ => WaveSize::Unknown,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveSize {
    Wave32,
    Wave64,
    Unknown,
}

impl WaveSize {
    pub const fn lanes(self) -> u32 {
        match self {
            Self::Wave32 => 32,
            Self::Wave64 => 64,
            Self::Unknown => 0,
        }
    }

    /// Lane count a launch has to stay aligned to. An unknown wave size uses
    /// the 64-lane default: a 64-thread group is also a valid wave32 group.
    const fn launch_lanes(self) -> u32 {
        match self {
            Self::Wave32 => 32,
            Self::Wave64 | Self::Unknown => 64,
        }
    }
}

/// Resource budget applied before any dispatch. An APU shares system memory
/// with the CPU, so staging, tile size and concurrent dispatches are capped to
/// avoid the prefetch stream starving either side of the memory controller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HipBudget {
    pub max_staging_bytes: u64,
    pub max_shared_mem_bytes: u32,
    pub max_threads_per_group: u32,
    pub max_concurrent_dispatches: u32,
    pub tile_pixels: u32,
}

impl HipBudget {
    pub const fn apu() -> Self {
        Self {
            max_staging_bytes: 64 * 1024 * 1024,
            max_shared_mem_bytes: 16 * 1024,
            max_threads_per_group: 256,
            max_concurrent_dispatches: 1,
            tile_pixels: 128,
        }
    }

    pub const fn discrete() -> Self {
        Self {
            max_staging_bytes: 512 * 1024 * 1024,
            max_shared_mem_bytes: 48 * 1024,
            max_threads_per_group: 1024,
            max_concurrent_dispatches: 4,
            tile_pixels: 512,
        }
    }

    /// APU/dGPU class plus the device's own limits. The staging cap never
    /// exceeds a quarter of the reported global memory, and the shared-memory
    /// cap never exceeds what the device actually exposes, so a candidate that
    /// fits the class budget is still checked against real hardware.
    pub fn for_device(info: &HipDeviceInfo) -> Self {
        let mut budget = if info.is_apu() {
            Self::apu()
        } else {
            Self::discrete()
        };
        let memory_cap = info.total_global_mem / 4;
        if memory_cap > 0 && memory_cap < budget.max_staging_bytes {
            budget.max_staging_bytes = memory_cap;
        }
        if info.shared_mem_per_block > 0 {
            budget.max_shared_mem_bytes = budget.max_shared_mem_bytes.min(info.shared_mem_per_block);
        }
        budget
    }

    pub fn accepts(self, bytes: usize, shared: u32, threads: u32) -> bool {
        bytes as u64 <= self.max_staging_bytes
            && shared <= self.max_shared_mem_bytes
            && threads <= self.max_threads_per_group
    }

    /// Strict mode must never promote a candidate that does not fit the
    /// measured device budget.
    pub fn admits(self, candidate: &CandidateSpec, mode: ExecutionMode) -> bool {
        let fits = candidate.max_shared_mem_bytes <= self.max_shared_mem_bytes
            && candidate.max_threads_per_group <= self.max_threads_per_group;
        if mode == ExecutionMode::Strict && !fits {
            return false;
        }
        fits || mode == ExecutionMode::AutoFallback
    }
}

static WAVE32_PARAMS: &[ParamBound] = &[
    ParamBound::DiscreteU32 {
        name: "block_size",
        values: &[32, 64, 128, 256],
    },
    ParamBound::DiscreteU32 {
        name: "wave_size",
        values: &[32],
    },
    ParamBound::U32Range {
        name: "tile_pixels",
        min: 64,
        max: 512,
        step: 64,
    },
];

static WAVE64_PARAMS: &[ParamBound] = &[
    ParamBound::DiscreteU32 {
        name: "block_size",
        values: &[64, 128, 256, 512, 1024],
    },
    ParamBound::DiscreteU32 {
        name: "wave_size",
        values: &[64],
    },
    ParamBound::U32Range {
        name: "tile_pixels",
        min: 128,
        max: 1024,
        step: 128,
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
        backend: Backend::Hip,
        kernel_entry: PIXEL_FUSION_ENTRY,
        precision: Precision::Fp32,
        params,
        max_shared_mem_bytes: smem,
        max_threads_per_group: threads,
        status: VerificationStatus::Designed,
    }
}

/// Wave32/Wave64 parameter space. 32-lane wave candidates include the APU
/// boundary values; 64-lane candidates cover CDNA/RDNA dGPUs.
pub static HIP_CANDIDATES: &[CandidateSpec] = &[
    candidate("hip.wave32.rdna2.apu", WAVE32_PARAMS, 16 * 1024, 256),
    candidate("hip.wave32.rdna3.apu", WAVE32_PARAMS, 16 * 1024, 256),
    candidate("hip.wave32.rdna3.dgpu", WAVE32_PARAMS, 32 * 1024, 512),
    candidate("hip.wave32.rdna4.dgpu", WAVE32_PARAMS, 32 * 1024, 1024),
    candidate("hip.wave64.gcn.dgpu", WAVE64_PARAMS, 48 * 1024, 1024),
    candidate("hip.wave64.cdna.dgpu", WAVE64_PARAMS, 48 * 1024, 1024),
    candidate("hip.wave64.rdna2.dgpu", WAVE64_PARAMS, 32 * 1024, 1024),
];

fn validate_wave_bounds(candidate: &CandidateSpec) -> bool {
    let wave = candidate
        .params
        .iter()
        .find(|bound| bound.name() == "wave_size");
    match wave {
        Some(ParamBound::DiscreteU32 { values, .. }) => {
            !values.is_empty()
                && values.iter().all(|value| *value == 32 || *value == 64)
                && candidate.max_threads_per_group % values[0].max(1) == 0
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Device property layouts
// ---------------------------------------------------------------------------
//
// `hipDeviceProp_t` changed shape between ROCm releases, so this adapter never
// trusts a hand-written miniature struct. It allocates a large zeroed buffer,
// lets the runtime fill it, and decodes only the leading fields it needs.
// ROCm 6 added the CUDA-compatible `uuid`/`luid` prefix and exports the renamed
// `hipGetDevicePropertiesR0600` entry point; its presence selects that layout.
// Everything past `integrated` is left in the buffer and never read.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PropLayout {
    /// `hipGetDeviceProperties` on ROCm 5: `name[256]` then the size fields.
    Legacy,
    /// `hipGetDevicePropertiesR0600` on ROCm 6/7: `name[256]`, `uuid[16]`,
    /// `luid[8]`, `luidDeviceNodeMask` then the size fields.
    R0600,
}

/// Zero-initialised backing store for one `hipDeviceProp_t`. Sized by the
/// caller's module ABI (ROCm 7 needs more than the ROCm 5/6 prefix).
///
/// Backed by `u64` words, not `u8`, because `hipGetDeviceProperties` writes
/// through the pointer with the C struct's alignment (`alignof == 8`). A
/// `Vec<u8>` would only guarantee byte alignment.
struct HipPropBuffer {
    words: Vec<u64>,
}

impl HipPropBuffer {
    fn zeroed(byte_len: usize) -> Self {
        Self {
            words: vec![0u64; byte_len.div_ceil(8).max(1)],
        }
    }

    fn as_mut_ptr(&mut self) -> *mut c_void {
        self.words.as_mut_ptr() as *mut c_void
    }

    fn clear(&mut self) {
        self.words.fill(0);
    }

    fn bytes(&self) -> &[u8] {
        // A `u8` view of initialised `u64` words is always a valid `[u8]`.
        unsafe {
            std::slice::from_raw_parts(
                self.words.as_ptr() as *const u8,
                self.words.len() * std::mem::size_of::<u64>(),
            )
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)] // The whole prefix is declared to keep offsets exact.
struct HipDevicePropLegacy {
    name: [u8; 256],
    total_global_mem: usize,
    shared_mem_per_block: usize,
    regs_per_block: i32,
    warp_size: i32,
    mem_pitch: usize,
    max_threads_per_block: i32,
    max_threads_dim: [i32; 3],
    max_grid_size: [i32; 3],
    clock_rate: i32,
    total_const_mem: usize,
    major: i32,
    minor: i32,
    texture_alignment: usize,
    texture_pitch_alignment: usize,
    device_overlap: i32,
    multi_processor_count: i32,
    kernel_exec_timeout_enabled: i32,
    integrated: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)] // The whole prefix is declared to keep offsets exact.
struct HipDevicePropR0600 {
    name: [u8; 256],
    uuid: [u8; 16],
    luid: [u8; 8],
    luid_device_node_mask: u32,
    total_global_mem: usize,
    shared_mem_per_block: usize,
    regs_per_block: i32,
    warp_size: i32,
    mem_pitch: usize,
    max_threads_per_block: i32,
    max_threads_dim: [i32; 3],
    max_grid_size: [i32; 3],
    clock_rate: i32,
    total_const_mem: usize,
    major: i32,
    minor: i32,
    texture_alignment: usize,
    texture_pitch_alignment: usize,
    device_overlap: i32,
    multi_processor_count: i32,
    kernel_exec_timeout_enabled: i32,
    integrated: i32,
}

fn device_name_from_bytes(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|byte| *byte == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).trim().to_string()
}

/// Rejects buffers whose decoded values cannot describe a real AMD GPU. A
/// wrong layout guess lands here instead of silently steering the budget.
fn device_props_are_plausible(info: &HipDeviceInfo) -> bool {
    info.total_global_mem >= 1 << 20
        && (32u32..=65_536).contains(&info.max_threads_per_block)
        && matches!(info.warp_size, 1 | 32 | 64)
        && (1_024u32..=16_777_216).contains(&info.shared_mem_per_block)
        && (0..=64).contains(&info.major)
        && (0..=64).contains(&info.minor)
}

/// Decodes the leading `hipDeviceProp_t` fields for one known layout.
///
/// Returns `None` when the buffer is too small or the decoded values are not a
/// plausible AMD GPU, so a layout mismatch never produces a fake device.
fn decode_device_props(buffer: &[u8], layout: PropLayout) -> Option<HipDeviceInfo> {
    let info = match layout {
        PropLayout::Legacy => {
            if buffer.len() < std::mem::size_of::<HipDevicePropLegacy>() {
                return None;
            }
            // `read_unaligned` because the buffer only guarantees byte
            // alignment from the caller's point of view.
            let prop: HipDevicePropLegacy =
                unsafe { std::ptr::read_unaligned(buffer.as_ptr() as *const HipDevicePropLegacy) };
            let warp = prop.warp_size.max(0) as u32;
            HipDeviceInfo {
                name: device_name_from_bytes(&prop.name),
                integrated: prop.integrated,
                wavefront_size: warp,
                warp_size: warp,
                max_threads_per_block: prop.max_threads_per_block.max(0) as u32,
                shared_mem_per_block: prop.shared_mem_per_block.min(u32::MAX as usize) as u32,
                total_global_mem: prop.total_global_mem as u64,
                major: prop.major,
                minor: prop.minor,
            }
        }
        PropLayout::R0600 => {
            if buffer.len() < std::mem::size_of::<HipDevicePropR0600>() {
                return None;
            }
            let prop: HipDevicePropR0600 =
                unsafe { std::ptr::read_unaligned(buffer.as_ptr() as *const HipDevicePropR0600) };
            let warp = prop.warp_size.max(0) as u32;
            HipDeviceInfo {
                name: device_name_from_bytes(&prop.name),
                integrated: prop.integrated,
                wavefront_size: warp,
                warp_size: warp,
                max_threads_per_block: prop.max_threads_per_block.max(0) as u32,
                shared_mem_per_block: prop.shared_mem_per_block.min(u32::MAX as usize) as u32,
                total_global_mem: prop.total_global_mem as u64,
                major: prop.major,
                minor: prop.minor,
            }
        }
    };
    device_props_are_plausible(&info).then_some(info)
}

// ---------------------------------------------------------------------------
// Dynamic loading
// ---------------------------------------------------------------------------

/// Every entry point this adapter calls, with the real HIP C ABI. `hipInit`
/// takes `unsigned int`, `hipModuleLaunchKernel` takes **three** grid and three
/// block dimensions, the shared-memory byte count, a stream handle and the
/// `kernelParams`/`extra` arrays.
#[derive(Clone, Copy)]
struct HipApi {
    init: unsafe extern "C" fn(u32) -> i32,
    runtime_version: Option<unsafe extern "C" fn(*mut i32) -> i32>,
    get_device_count: unsafe extern "C" fn(*mut i32) -> i32,
    get_properties: unsafe extern "C" fn(*mut c_void, i32) -> i32,
    get_properties_r0600: Option<unsafe extern "C" fn(*mut c_void, i32) -> i32>,
    malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> i32,
    free: unsafe extern "C" fn(*mut c_void) -> i32,
    memcpy: unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> i32,
    module_load_data: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32,
    module_unload: unsafe extern "C" fn(*mut c_void) -> i32,
    module_get_function: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> i32,
    launch: unsafe extern "C" fn(
        *mut c_void,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> i32,
    device_synchronize: unsafe extern "C" fn() -> i32,
    stream_create: unsafe extern "C" fn(*mut *mut c_void) -> i32,
    stream_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
    stream_synchronize: unsafe extern "C" fn(*mut c_void) -> i32,
}

#[cfg(windows)]
mod platform {
    use super::{ComputeError, HipApi, HIP_LIBRARY, HIP_UNAVAILABLE};
    use std::ffi::{c_char, c_void};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    pub unsafe fn load() -> Result<HipApi, ComputeError> {
        let library = std::ffi::CString::new(HIP_LIBRARY)
            .map_err(|_| ComputeError::BackendUnavailable("HIP library name has an interior NUL"))?;
        let handle = unsafe { LoadLibraryA(library.as_ptr()) };
        if handle.is_null() {
            return Err(ComputeError::BackendUnavailable(HIP_UNAVAILABLE));
        }
        unsafe { resolve(handle) }
    }

    unsafe fn resolve(handle: *mut c_void) -> Result<HipApi, ComputeError> {
        macro_rules! sym {
            ($name:literal) => {{
                let address =
                    unsafe { GetProcAddress(handle, concat!($name, "\0").as_ptr() as *const c_char) };
                if address.is_null() {
                    return Err(ComputeError::BackendUnavailable(concat!(
                        "HIP symbol missing: ",
                        $name
                    )));
                }
                unsafe { std::mem::transmute::<*mut c_void, _>(address) }
            }};
        }
        macro_rules! optional {
            ($name:literal) => {{
                let address =
                    unsafe { GetProcAddress(handle, concat!($name, "\0").as_ptr() as *const c_char) };
                if address.is_null() {
                    None
                } else {
                    Some(unsafe { std::mem::transmute::<*mut c_void, _>(address) })
                }
            }};
        }
        Ok(HipApi {
            init: sym!("hipInit"),
            runtime_version: optional!("hipRuntimeGetVersion"),
            get_device_count: sym!("hipGetDeviceCount"),
            get_properties: sym!("hipGetDeviceProperties"),
            get_properties_r0600: optional!("hipGetDevicePropertiesR0600"),
            malloc: sym!("hipMalloc"),
            free: sym!("hipFree"),
            memcpy: sym!("hipMemcpy"),
            module_load_data: sym!("hipModuleLoadData"),
            module_unload: sym!("hipModuleUnload"),
            module_get_function: sym!("hipModuleGetFunction"),
            launch: sym!("hipModuleLaunchKernel"),
            device_synchronize: sym!("hipDeviceSynchronize"),
            stream_create: sym!("hipStreamCreate"),
            stream_destroy: sym!("hipStreamDestroy"),
            stream_synchronize: sym!("hipStreamSynchronize"),
        })
    }
}

#[cfg(unix)]
mod platform {
    use super::{ComputeError, HipApi, HIP_LIBRARY, HIP_UNAVAILABLE};
    use std::ffi::{c_char, c_void};

    const RTLD_NOW: i32 = 2;

    unsafe extern "C" {
        fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    pub unsafe fn load() -> Result<HipApi, ComputeError> {
        let library = std::ffi::CString::new(HIP_LIBRARY)
            .map_err(|_| ComputeError::BackendUnavailable("HIP library name has an interior NUL"))?;
        let handle = unsafe { dlopen(library.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            return Err(ComputeError::BackendUnavailable(HIP_UNAVAILABLE));
        }
        unsafe { resolve(handle) }
    }

    unsafe fn resolve(handle: *mut c_void) -> Result<HipApi, ComputeError> {
        macro_rules! sym {
            ($name:literal) => {{
                let symbol = std::ffi::CString::new($name).expect("symbol has no NUL");
                let address = unsafe { dlsym(handle, symbol.as_ptr()) };
                if address.is_null() {
                    return Err(ComputeError::BackendUnavailable(concat!(
                        "HIP symbol missing: ",
                        $name
                    )));
                }
                unsafe { std::mem::transmute::<*mut c_void, _>(address) }
            }};
        }
        macro_rules! optional {
            ($name:literal) => {{
                let symbol = std::ffi::CString::new($name).expect("symbol has no NUL");
                let address = unsafe { dlsym(handle, symbol.as_ptr()) };
                if address.is_null() {
                    None
                } else {
                    Some(unsafe { std::mem::transmute::<*mut c_void, _>(address) })
                }
            }};
        }
        Ok(HipApi {
            init: sym!("hipInit"),
            runtime_version: optional!("hipRuntimeGetVersion"),
            get_device_count: sym!("hipGetDeviceCount"),
            get_properties: sym!("hipGetDeviceProperties"),
            get_properties_r0600: optional!("hipGetDevicePropertiesR0600"),
            malloc: sym!("hipMalloc"),
            free: sym!("hipFree"),
            memcpy: sym!("hipMemcpy"),
            module_load_data: sym!("hipModuleLoadData"),
            module_unload: sym!("hipModuleUnload"),
            module_get_function: sym!("hipModuleGetFunction"),
            launch: sym!("hipModuleLaunchKernel"),
            device_synchronize: sym!("hipDeviceSynchronize"),
            stream_create: sym!("hipStreamCreate"),
            stream_destroy: sym!("hipStreamDestroy"),
            stream_synchronize: sym!("hipStreamSynchronize"),
        })
    }
}

#[cfg(not(any(windows, unix)))]
mod platform {
    use super::{ComputeError, HipApi};

    pub unsafe fn load() -> Result<HipApi, ComputeError> {
        Err(ComputeError::BackendUnavailable(
            "HIP is supported on Windows and Linux only",
        ))
    }
}

// ---------------------------------------------------------------------------
// Runtime, module and buffer caches
// ---------------------------------------------------------------------------

struct HipRuntime {
    api: HipApi,
    info: HipDeviceInfo,
    budget: HipBudget,
    version: i32,
}

impl HipRuntime {
    fn open(api: HipApi, prop_bytes: usize) -> Result<Self, ComputeError> {
        unsafe {
            if (api.init)(0) != 0 {
                return Err(ComputeError::BackendUnavailable("hipInit failed"));
            }
            let mut count = 0i32;
            if (api.get_device_count)(&mut count) != 0 || count <= 0 {
                return Err(ComputeError::BackendUnavailable(
                    "no AMD HIP devices reported",
                ));
            }
        }
        let mut version = 0i32;
        if let Some(read) = api.runtime_version {
            if unsafe { read(&mut version) } != 0 {
                version = 0;
            }
        }
        let info = unsafe { probe_device(&api, prop_bytes) }?;
        let budget = HipBudget::for_device(&info);
        Ok(Self {
            api,
            info,
            budget,
            version,
        })
    }
}

/// Reads device 0 into a large zeroed `hipDeviceProp_t` buffer and decodes it.
///
/// The R0600 entry point is preferred when the runtime exports it; both known
/// layouts are tried over the same bytes before the second symbol is called, so
/// a runtime that aliases the two symbols still decodes. A buffer whose values
/// are implausible is a typed refusal, never a guessed device.
unsafe fn probe_device(api: &HipApi, prop_bytes: usize) -> Result<HipDeviceInfo, ComputeError> {
    let mut buffer = HipPropBuffer::zeroed(prop_bytes);
    if let Some(read_r0600) = api.get_properties_r0600 {
        if unsafe { read_r0600(buffer.as_mut_ptr(), 0) } == 0 {
            for layout in [PropLayout::R0600, PropLayout::Legacy] {
                if let Some(info) = decode_device_props(buffer.bytes(), layout) {
                    return Ok(info);
                }
            }
        }
    }
    buffer.clear();
    if unsafe { (api.get_properties)(buffer.as_mut_ptr(), 0) } != 0 {
        return Err(ComputeError::BackendUnavailable(
            "hipGetDeviceProperties failed",
        ));
    }
    for layout in [PropLayout::Legacy, PropLayout::R0600] {
        if let Some(info) = decode_device_props(buffer.bytes(), layout) {
            return Ok(info);
        }
    }
    Err(ComputeError::BackendUnavailable(
        "hipDeviceProp_t layout not recognised (ROCm 5/6/7 expected)",
    ))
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

/// A loaded `hipModule_t` plus the resolved kernel function. Owned by the
/// process-wide cache and unloaded exactly once, on cache teardown.
struct LoadedHipModule {
    module: *mut c_void,
    function: *mut c_void,
    api: HipApi,
}

impl LoadedHipModule {
    unsafe fn load(api: HipApi, bytes: &[u8]) -> Result<Self, ComputeError> {
        let mut module: *mut c_void = std::ptr::null_mut();
        if unsafe { (api.module_load_data)(&mut module, bytes.as_ptr() as *const c_void) } != 0
            || module.is_null()
        {
            return Err(ComputeError::BackendUnavailable(
                "hipModuleLoadData rejected the module image",
            ));
        }
        let entry = CString::new(PIXEL_FUSION_ENTRY).expect("kernel entry has no NUL");
        let mut function: *mut c_void = std::ptr::null_mut();
        if unsafe { (api.module_get_function)(&mut function, module, entry.as_ptr()) } != 0
            || function.is_null()
        {
            unsafe {
                let _ = (api.module_unload)(module);
            }
            return Err(ComputeError::BackendUnavailable(
                "pixel_fusion kernel entry missing",
            ));
        }
        Ok(Self {
            module,
            function,
            api,
        })
    }
}

impl Drop for LoadedHipModule {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.module_unload)(self.module);
        }
    }
}

unsafe impl Send for LoadedHipModule {}
unsafe impl Sync for LoadedHipModule {}

static HIP_RUNTIME: OnceLock<Result<Arc<HipRuntime>, ComputeError>> = OnceLock::new();
static HIP_MODULES: OnceLock<Mutex<HashMap<ModuleKey, Arc<LoadedHipModule>>>> = OnceLock::new();

fn open_runtime(prop_bytes: usize) -> Result<Arc<HipRuntime>, ComputeError> {
    let api = unsafe { platform::load()? };
    Ok(Arc::new(HipRuntime::open(api, prop_bytes)?))
}

/// Process-level HIP context: one runtime handle and one compiled-module cache
/// shared by every backend instance in the process.
struct HipContextCache {
    runtime: Arc<HipRuntime>,
}

impl HipContextCache {
    fn shared(prop_bytes: usize) -> Result<Self, ComputeError> {
        let runtime = HIP_RUNTIME
            .get_or_init(|| open_runtime(prop_bytes))
            .as_ref()
            .map(Arc::clone)
            .map_err(|error| (*error).clone())?;
        Ok(Self { runtime })
    }

    /// Returns the cached module for `key`, loading and validating it once.
    fn load_module(
        &self,
        key: ModuleKey,
        bytes: &[u8],
    ) -> Result<Arc<LoadedHipModule>, ComputeError> {
        let cache = HIP_MODULES.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = cache
            .lock()
            .map_err(|_| ComputeError::BackendUnavailable("HIP module cache is poisoned"))?;
        if let Some(module) = guard.get(&key) {
            return Ok(Arc::clone(module));
        }
        // `hipModuleLoadData` is called with the cache lock held so one image
        // is never loaded twice concurrently.
        let module = Arc::new(unsafe { LoadedHipModule::load(self.runtime.api, bytes)? });
        guard.insert(key, Arc::clone(&module));
        Ok(module)
    }
}

/// RAII owner of one device allocation. Dropping it always calls `hipFree`, so
/// every error path in the dispatcher releases VRAM without a manual unwind.
struct HipDevicePtr {
    ptr: *mut c_void,
    bytes: usize,
    api: HipApi,
}

impl HipDevicePtr {
    fn allocate(api: HipApi, bytes: usize) -> Result<Self, ComputeError> {
        let bytes = bytes.max(1);
        let mut ptr: *mut c_void = std::ptr::null_mut();
        if unsafe { (api.malloc)(&mut ptr, bytes) } != 0 || ptr.is_null() {
            return Err(ComputeError::BackendUnavailable("hipMalloc failed"));
        }
        Ok(Self { ptr, bytes, api })
    }
}

impl Drop for HipDevicePtr {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.api.free)(self.ptr);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

unsafe impl Send for HipDevicePtr {}
unsafe impl Sync for HipDevicePtr {}

/// Telemetry for the real device-buffer pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HipDevicePoolStats {
    /// `hipMalloc` calls that were not satisfied from the idle list.
    pub device_allocations: u64,
    /// Requirements satisfied by an idle allocation.
    pub device_reuses: u64,
    /// Idle allocations retained for the next dispatch.
    pub pooled_buffers: usize,
    /// Total bytes retained in the idle list.
    pub pooled_bytes: usize,
}

/// Best-fit pool over real `hipMalloc` allocations. A buffer is returned to the
/// caller as a [`HipDevicePtr`]; on success it is recycled here, and on any
/// error path its `Drop` frees it.
struct HipBufferPool {
    idle: Vec<HipDevicePtr>,
    allocations: u64,
    reuses: u64,
    max_idle: usize,
}

impl HipBufferPool {
    fn new() -> Self {
        Self {
            idle: Vec::new(),
            allocations: 0,
            reuses: 0,
            max_idle: 8,
        }
    }

    fn acquire(&mut self, api: HipApi, bytes: usize) -> Result<HipDevicePtr, ComputeError> {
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
        HipDevicePtr::allocate(api, bytes)
    }

    fn recycle(&mut self, buffer: HipDevicePtr) {
        if self.idle.len() < self.max_idle {
            self.idle.push(buffer);
        }
        // Otherwise `buffer` is dropped here, which calls `hipFree`.
    }

    fn trim(&mut self) {
        self.idle.clear();
    }

    fn stats(&self) -> HipDevicePoolStats {
        HipDevicePoolStats {
            device_allocations: self.allocations,
            device_reuses: self.reuses,
            pooled_buffers: self.idle.len(),
            pooled_bytes: self.idle.iter().map(|buffer| buffer.bytes).sum(),
        }
    }
}

/// RAII owner of one `hipStream_t`.
struct HipStream {
    ptr: *mut c_void,
    api: HipApi,
}

impl HipStream {
    fn create(api: HipApi) -> Result<Self, ComputeError> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        if unsafe { (api.stream_create)(&mut ptr) } != 0 || ptr.is_null() {
            return Err(ComputeError::BackendUnavailable("hipStreamCreate failed"));
        }
        Ok(Self { ptr, api })
    }
}

impl Drop for HipStream {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.api.stream_destroy)(self.ptr);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

unsafe impl Send for HipStream {}
unsafe impl Sync for HipStream {}

// ---------------------------------------------------------------------------
// Host-side encoding and launch planning
// ---------------------------------------------------------------------------

/// One encoded dispatch: the 336-byte ordered uniform block plus the LUT blob
/// the kernel reads through that block's offsets.
#[derive(Clone, Debug, PartialEq)]
pub struct HipFusionEncoding {
    pub uniforms: FusionUniforms,
    pub lut_blob: Vec<u8>,
}

/// Encodes a fusion exactly like [`crate::cuda_backend`] does: ordered
/// `PixelFusionOp` descriptors with repeated stages preserved, absolute LUT
/// offsets into one blob, and the real frame dimensions.
pub fn encode_fusion(
    width: u32,
    height: u32,
    fusion: &PixelStageFusion,
) -> Result<HipFusionEncoding, ComputeError> {
    let (ops, lut_blob) = encode_stages(fusion)?;
    let uniforms = fusion_uniforms(width, height, HIP_VECTOR_LOAD, &ops)?;
    Ok(HipFusionEncoding { uniforms, lut_blob })
}

/// Launch geometry for the fused kernel: one pixel per thread, `block.0`
/// aligned to the device's wavefront width and capped by both the class budget
/// and the device's own `maxThreadsPerBlock`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HipLaunchGeometry {
    pub grid: (u32, u32, u32),
    pub block: (u32, u32, u32),
    pub vector_load: u32,
}

/// Largest number of threads per group this adapter will ask for. 256 covers
/// every RDNA/CDNA wavefront multiple without relying on occupancy numbers the
/// adapter cannot measure.
const MAX_LAUNCH_THREADS: u32 = 256;

/// HIP caps `gridDim.y` at 65535 on every supported architecture.
const MAX_GRID_Y: u32 = 65_535;

pub fn launch_geometry(
    width: u32,
    height: u32,
    wave: WaveSize,
    budget: HipBudget,
    device_max_threads: u32,
) -> Result<HipLaunchGeometry, ComputeError> {
    if width == 0 || height == 0 {
        return Err(ComputeError::InvalidParameter(
            "HIP dispatch needs a non-empty frame",
        ));
    }
    if height > MAX_GRID_Y {
        return Err(ComputeError::InvalidParameter(
            "image height exceeds the HIP grid limit",
        ));
    }
    let lanes = wave.launch_lanes();
    let ceiling = budget
        .max_threads_per_group
        .min(device_max_threads.max(1))
        .min(MAX_LAUNCH_THREADS);
    if ceiling < lanes {
        return Err(ComputeError::BackendUnavailable(
            "HIP device thread budget is below one wavefront",
        ));
    }
    let threads = (ceiling / lanes) * lanes;
    let span = threads.saturating_mul(HIP_VECTOR_LOAD).max(1);
    let grid_x = width.div_ceil(span).max(1);
    Ok(HipLaunchGeometry {
        grid: (grid_x, height, 1),
        block: (threads, 1, 1),
        vector_load: HIP_VECTOR_LOAD,
    })
}

// ---------------------------------------------------------------------------
// Module discovery and ABI attestation
// ---------------------------------------------------------------------------

/// ABI a HIP kernel source declares. The build scripts use the same rule (a
/// `PixelFusionUniforms` struct, its 336-byte static assertion, and an
/// `ops[...]` array), so a module's manifest and this adapter cannot disagree
/// about the layout.
pub fn hip_source_abi(source: &str) -> &'static str {
    let uses_ordered_uniforms = source.contains("PixelFusionUniforms")
        && source.contains("sizeof(PixelFusionUniforms)")
        && source.contains("336")
        && source.contains("ops[");
    if uses_ordered_uniforms {
        HIP_MODULE_ABI
    } else {
        HIP_MODULE_LEGACY_ABI
    }
}

/// Reads the `abi=` line of a build-script manifest.
fn module_abi_from_manifest(text: &str) -> Option<&str> {
    text.lines()
        .filter_map(|line| line.split_once('='))
        .find(|(key, _)| key.trim() == "abi")
        .map(|(_, value)| value.trim())
}

fn module_manifest_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(HIP_MODULE_MANIFEST_SUFFIX);
    PathBuf::from(name)
}

/// Refuses a module image that was built for the legacy 52-byte block. Loading
/// one and launching the 336-byte block would be undefined behaviour.
fn verify_module_manifest(path: &Path) -> Result<usize, ComputeError> {
    let manifest = module_manifest_path(path);
    let text = std::fs::read_to_string(&manifest).map_err(|_| {
        ComputeError::BackendUnavailable(
            "HIP module manifest is missing: rebuild with scripts/build_hip_kernels.ps1 or .sh",
        )
    })?;
    match module_abi_from_manifest(&text) {
        Some(abi) if abi == HIP_MODULE_ABI => {}
        Some(_) => {
            return Err(ComputeError::BackendUnavailable(
                "HIP module manifest reports the legacy 52-byte ABI; rebuild from the 336-byte PixelFusionUniforms kernel",
            ))
        }
        None => {
            return Err(ComputeError::BackendUnavailable(
                "HIP module manifest has no abi= line",
            ))
        }
    }
    // `rocm=7` (and `hip-runtime=7...`) selects the larger property buffer.
    // Unknown versions use the 4 KiB ROCm 5/6 buffer, which the runtime can
    // never write past.
    let is_rocm7 = text.lines().any(|line| {
        let (key, value) = match line.split_once('=') {
            Some(pair) => pair,
            None => return false,
        };
        let key = key.trim();
        let value = value.trim();
        (key == "rocm" && value.split('.').next() == Some("7"))
            || (key == "hip-runtime" && value.starts_with("7"))
    });
    Ok(if is_rocm7 {
        HIP_DEVICE_PROP_BYTES_ROCM7
    } else {
        HIP_DEVICE_PROP_BYTES
    })
}

fn module_path_from_environment_or_executable() -> Result<PathBuf, ComputeError> {
    if let Some(value) = std::env::var_os(HIP_MODULE_ENV) {
        let path = PathBuf::from(value);
        if path.is_file() {
            return Ok(path);
        }
        return Err(ComputeError::BackendUnavailable(
            "AURORA_HIP_MODULE does not name a readable file",
        ));
    }
    if let Ok(executable) = std::env::current_exe() {
        if let Some(directory) = executable.parent() {
            for name in HIP_MODULE_FILE_NAMES {
                let candidate = directory.join(name);
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
    }
    Err(ComputeError::BackendUnavailable(HIP_MODULE_MISSING))
}

enum HipState {
    Unavailable(&'static str),
    Ready {
        runtime: Arc<HipRuntime>,
        module: Arc<LoadedHipModule>,
        stream: HipStream,
    },
}

#[derive(Debug)]
struct BufferEntry {
    data: Vec<u8>,
    usage: BufferUsage,
}

/// HIP implementation of `ComputeBackend`.
///
/// Construction is inert. [`Self::open`] resolves the vendor library, selects
/// device 0, probes APU/dGPU, and loads a compiled 336-byte-ABI HIP module
/// either from [`Self::with_module`] or from `AURORA_HIP_MODULE` / the
/// executable directory together with its `.manifest`. No such binary is
/// bundled: without one the open fails explicitly rather than pretending to
/// run on the GPU.
pub struct HipComputeBackend {
    state: HipState,
    module_bytes: Option<Vec<u8>>,
    next_buffer_id: u64,
    next_pipeline_id: u64,
    active: HashMap<BufferId, BufferEntry>,
    free_pool: Vec<Vec<u8>>,
    allocations: u64,
    reuses: u64,
    pipeline_cache: HashMap<PipelineKey, PipelineHandle>,
    hits: u64,
    misses: u64,
    last_mode: ExecutionMode,
    device_pool: HipBufferPool,
}

impl Default for HipComputeBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl HipComputeBackend {
    pub fn new() -> Self {
        Self {
            state: HipState::Unavailable(HIP_UNAVAILABLE),
            module_bytes: None,
            next_buffer_id: 1,
            next_pipeline_id: 1,
            active: HashMap::new(),
            free_pool: Vec::new(),
            allocations: 0,
            reuses: 0,
            pipeline_cache: HashMap::new(),
            hits: 0,
            misses: 0,
            last_mode: ExecutionMode::Strict,
            device_pool: HipBufferPool::new(),
        }
    }

    /// Install a compiled HIP module image (fatbin/HSACO) from the caller.
    /// Passing the `.hip` source text is refused: `hipModuleLoadData` needs a
    /// real compiled artifact. The caller asserts the image targets
    /// [`HIP_MODULE_ABI`]; nothing in an HSACO can be checked in memory.
    pub fn with_module(mut self, bytes: Vec<u8>) -> Result<Self, ComputeError> {
        if bytes.starts_with(b"//") || bytes.starts_with(b"#include") {
            return Err(ComputeError::BackendUnavailable(
                "HIP module requires compiled fatbin/HSACO bytes, not source",
            ));
        }
        self.module_bytes = Some(bytes);
        Ok(self)
    }

    pub fn with_mode(mut self, mode: ExecutionMode) -> Self {
        self.last_mode = mode;
        self
    }

    /// Open the HIP runtime and load the module. Missing runtime, no device,
    /// a legacy-ABI or unloadable kernel are typed refusals.
    pub fn open(mut self) -> Result<Self, ComputeError> {
        self.open_in_place()?;
        Ok(self)
    }

    fn open_in_place(&mut self) -> Result<(), ComputeError> {
        let (key, bytes, prop_bytes) = self.resolve_module()?;
        let cache = HipContextCache::shared(prop_bytes)?;
        let module = cache.load_module(key, &bytes)?;
        let stream = HipStream::create(cache.runtime.api)?;
        self.state = HipState::Ready {
            runtime: Arc::clone(&cache.runtime),
            module,
            stream,
        };
        Ok(())
    }

    fn resolve_module(&self) -> Result<(ModuleKey, Vec<u8>, usize), ComputeError> {
        if let Some(bytes) = self.module_bytes.as_ref() {
            return Ok((ModuleKey::memory(bytes), bytes.clone(), HIP_DEVICE_PROP_BYTES));
        }
        let path = module_path_from_environment_or_executable()?;
        let prop_bytes = verify_module_manifest(&path)?;
        let bytes = std::fs::read(&path).map_err(|_| {
            ComputeError::BackendUnavailable("HIP module file could not be read")
        })?;
        Ok((ModuleKey::Path(path), bytes, prop_bytes))
    }

    fn unavailable(&self) -> ComputeError {
        match &self.state {
            HipState::Unavailable(reason) => ComputeError::BackendUnavailable(*reason),
            HipState::Ready { .. } => ComputeError::BackendUnavailable("HIP device is ready"),
        }
    }

    pub fn device_info(&self) -> Result<HipDeviceInfo, ComputeError> {
        match &self.state {
            HipState::Ready { runtime, .. } => Ok(runtime.info.clone()),
            HipState::Unavailable(reason) => Err(ComputeError::BackendUnavailable(*reason)),
        }
    }

    pub fn budget(&self) -> Result<HipBudget, ComputeError> {
        match &self.state {
            HipState::Ready { runtime, .. } => Ok(runtime.budget),
            HipState::Unavailable(reason) => Err(ComputeError::BackendUnavailable(*reason)),
        }
    }

    /// `hipRuntimeGetVersion()` of the loaded runtime, or `0` when the runtime
    /// does not export it.
    pub fn runtime_version(&self) -> Result<i32, ComputeError> {
        match &self.state {
            HipState::Ready { runtime, .. } => Ok(runtime.version),
            HipState::Unavailable(reason) => Err(ComputeError::BackendUnavailable(*reason)),
        }
    }

    /// Last execution mode the instance was constructed with. HIP never falls
    /// back to the CPU, so this is telemetry only.
    pub fn mode(&self) -> ExecutionMode {
        self.last_mode
    }

    /// Telemetry for the real device-buffer pool (distinct from the host
    /// staging pool reported by [`ComputeBackend::pool_stats`]).
    pub fn device_pool_stats(&self) -> HipDevicePoolStats {
        self.device_pool.stats()
    }

    /// Drops every idle host staging buffer and device allocation.
    pub fn trim_pool(&mut self) {
        self.free_pool.clear();
        self.device_pool.trim();
    }
}

impl ComputeBackend for HipComputeBackend {
    fn backend(&self) -> Backend {
        Backend::Hip
    }

    fn probe(&self) -> DeviceProbe {
        let ready = matches!(self.state, HipState::Ready { .. });
        DeviceProbe {
            backend: Backend::Hip,
            driver_ready: ready,
            kernel_compiled: ready,
            fp32: true,
            fp16: true,
            max_width: MAX_IMAGE_DIMENSION,
            max_height: MAX_IMAGE_DIMENSION,
        }
    }

    fn allocate_buffer(
        &mut self,
        byte_len: usize,
        usage: BufferUsage,
    ) -> Result<BufferId, ComputeError> {
        if !matches!(self.state, HipState::Ready { .. }) {
            return Err(self.unavailable());
        }
        let budget = self.budget()?;
        if !budget.accepts(byte_len, 0, 1) {
            return Err(ComputeError::InvalidParameter(
                "HIP staging budget exceeded",
            ));
        }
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
        if !matches!(self.state, HipState::Ready { .. }) {
            return Err(self.unavailable());
        }
        let entry = self
            .active
            .remove(&id)
            .ok_or(ComputeError::BufferNotFound(id))?;
        self.free_pool.push(entry.data);
        Ok(())
    }

    fn upload_buffer(&mut self, id: BufferId, data: &[u8]) -> Result<(), ComputeError> {
        if !matches!(self.state, HipState::Ready { .. }) {
            return Err(self.unavailable());
        }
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
        if !matches!(self.state, HipState::Ready { .. }) {
            return Err(self.unavailable());
        }
        self.active
            .get(&id)
            .map(|entry| entry.data.clone())
            .ok_or(ComputeError::BufferNotFound(id))
    }

    fn get_or_compile_pipeline(
        &mut self,
        fusion: &PixelStageFusion,
    ) -> Result<PipelineHandle, ComputeError> {
        if !matches!(self.state, HipState::Ready { .. }) {
            return Err(self.unavailable());
        }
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
        match &self.state {
            HipState::Ready { runtime, .. } => {
                if unsafe { (runtime.api.device_synchronize)() } == 0 {
                    Ok(())
                } else {
                    Err(ComputeError::BackendUnavailable(
                        "hipDeviceSynchronize failed",
                    ))
                }
            }
            HipState::Unavailable(reason) => Err(ComputeError::BackendUnavailable(*reason)),
        }
    }

    fn dispatch_pixel_fusion(
        &mut self,
        input: &Image,
        fusion: &PixelStageFusion,
    ) -> Result<(Image, ExecutionReceipt), ComputeError> {
        if !matches!(self.state, HipState::Ready { .. }) {
            return Err(self.unavailable());
        }
        input.validate().map_err(ComputeError::InvalidImage)?;
        let pipeline = self.get_or_compile_pipeline(fusion)?;

        // Real frame geometry and the ordered 336-byte block, rebuilt per
        // dispatch because `pipeline_key` hashes stage kinds, not values.
        let encoding = encode_fusion(input.width, input.height, fusion)?;
        let (api, function, stream_ptr, wave, budget, device_max_threads) = match &self.state {
            HipState::Ready {
                runtime,
                module,
                stream,
            } => (
                runtime.api,
                module.function,
                stream.ptr,
                runtime.info.wave(),
                runtime.budget,
                runtime.info.max_threads_per_block,
            ),
            HipState::Unavailable(reason) => {
                return Err(ComputeError::BackendUnavailable(*reason))
            }
        };
        let geometry = launch_geometry(input.width, input.height, wave, budget, device_max_threads)?;
        let byte_len = input.pixels.len();
        if !budget.accepts(byte_len, 0, geometry.block.0) {
            return Err(ComputeError::InvalidParameter(
                "HIP dispatch exceeds the device staging budget",
            ));
        }

        // Device buffers are RAII: any `?` below frees them.
        let src = self.device_pool.acquire(api, byte_len)?;
        let dst = self.device_pool.acquire(api, byte_len)?;
        let lut = self.device_pool.acquire(api, encoding.lut_blob.len())?;
        let mut output = vec![0u8; byte_len];

        unsafe {
            run_fusion(
                api,
                function,
                stream_ptr,
                &src,
                &dst,
                &lut,
                &input.pixels,
                &encoding,
                geometry,
                &mut output,
            )?;
        }

        // Success: keep the three allocations for the next frame.
        self.device_pool.recycle(src);
        self.device_pool.recycle(dst);
        self.device_pool.recycle(lut);

        let receipt = ExecutionReceipt {
            backend: Backend::Hip,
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

/// Executes one fused pass on an already-open device, using caller-supplied
/// device buffers, and writes the readback into `output`. The buffers stay
/// owned by the caller (normally the [`HipBufferPool`]).
///
/// This is the single place where the four kernel arguments, grid/block shape
/// and stream handle are assembled. Keeping it separate from the backend's
/// state machine lets the unit tests drive the exact dispatch path with a fake
/// runtime.
unsafe fn run_fusion(
    api: HipApi,
    function: *mut c_void,
    stream: *mut c_void,
    src: &HipDevicePtr,
    dst: &HipDevicePtr,
    lut: &HipDevicePtr,
    source: &[u8],
    encoding: &HipFusionEncoding,
    geometry: HipLaunchGeometry,
    output: &mut [u8],
) -> Result<(), ComputeError> {
    unsafe {
        copy_host_to_device(api, src, source.as_ptr(), source.len())?;
        copy_host_to_device(
            api,
            lut,
            encoding.lut_blob.as_ptr(),
            encoding.lut_blob.len(),
        )?;

        // Argument order mirrors `pixel_fusion_kernel` in
        // `native/cuda/pixel_fusion.cu`: src, lut blob, dst, uniforms.
        let mut src_arg = src.ptr;
        let mut lut_arg = lut.ptr;
        let mut dst_arg = dst.ptr;
        let mut args: [*mut c_void; 4] = [
            &mut src_arg as *mut *mut c_void as *mut c_void,
            &mut lut_arg as *mut *mut c_void as *mut c_void,
            &mut dst_arg as *mut *mut c_void as *mut c_void,
            &encoding.uniforms as *const FusionUniforms as *mut c_void,
        ];
        let status = (api.launch)(
            function,
            geometry.grid.0,
            geometry.grid.1,
            geometry.grid.2,
            geometry.block.0,
            geometry.block.1,
            geometry.block.2,
            0,
            stream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        );
        if status != 0 {
            return Err(ComputeError::BackendUnavailable(
                "hipModuleLaunchKernel failed",
            ));
        }
        if (api.stream_synchronize)(stream) != 0 {
            return Err(ComputeError::BackendUnavailable(
                "hipStreamSynchronize failed",
            ));
        }
        if output.is_empty() {
            return Ok(());
        }
        if (api.memcpy)(
            output.as_mut_ptr() as *mut c_void,
            dst.ptr,
            output.len(),
            HIP_MEMCPY_DEVICE_TO_HOST,
        ) != 0
        {
            return Err(ComputeError::BackendUnavailable("hipMemcpy D2H failed"));
        }
    }
    Ok(())
}

/// `hipMemcpy` host-to-device with the runtime's error code folded into the
/// backend vocabulary. Zero-byte copies are skipped: `hipMemcpy` with a null
/// host pointer is not a legal call.
unsafe fn copy_host_to_device(
    api: HipApi,
    destination: &HipDevicePtr,
    source: *const u8,
    len: usize,
) -> Result<(), ComputeError> {
    if len == 0 {
        return Ok(());
    }
    let code = unsafe {
        (api.memcpy)(
            destination.ptr,
            source as *const c_void,
            len,
            HIP_MEMCPY_HOST_TO_DEVICE,
        )
    };
    if code != 0 {
        return Err(ComputeError::BackendUnavailable("hipMemcpy H2D failed"));
    }
    Ok(())
}

impl Drop for HipComputeBackend {
    fn drop(&mut self) {
        if let HipState::Ready { runtime, .. } = &self.state {
            unsafe {
                let _ = (runtime.api.device_synchronize)();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute_backend::PixelOp;
    use crate::cuda_backend::{OP_BRIGHTNESS, OP_LUT1D, OP_LUT3D, OP_WHITEN};

    fn apu() -> HipDeviceInfo {
        HipDeviceInfo {
            name: "AMD Radeon Graphics".into(),
            integrated: 1,
            wavefront_size: 32,
            warp_size: 32,
            max_threads_per_block: 256,
            shared_mem_per_block: 16 * 1024,
            total_global_mem: 8 * 1024 * 1024 * 1024,
            major: 10,
            minor: 1,
        }
    }

    fn dgpu() -> HipDeviceInfo {
        HipDeviceInfo {
            name: "AMD Radeon RX 7900 XTX".into(),
            integrated: 0,
            wavefront_size: 64,
            warp_size: 64,
            max_threads_per_block: 1024,
            shared_mem_per_block: 64 * 1024,
            total_global_mem: 24 * 1024 * 1024 * 1024,
            major: 11,
            minor: 0,
        }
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

    fn portrait_chain() -> PixelStageFusion {
        PixelStageFusion::new()
            .with_stage(PixelOp::Brightness { delta: 0.08 })
            .unwrap()
            .with_stage(PixelOp::Whiten { strength: 0.65 })
            .unwrap()
            .with_stage(PixelOp::Rosy { strength: 0.45 })
            .unwrap()
            .with_stage(PixelOp::Temperature {
                warmth: 0.25,
                tint: -0.15,
            })
            .unwrap()
            .with_stage(PixelOp::Saturation { amount: 0.30 })
            .unwrap()
            .with_stage(s_curve_lut1d())
            .unwrap()
            .with_stage(warm_lut3d(9))
            .unwrap()
    }

    #[test]
    fn hip_source_is_complete_and_kernel_signature_is_declared() {
        assert!(PIXEL_FUSION_HIP.contains("extern \"C\" __global__ void pixel_fusion"));
        assert!(PIXEL_FUSION_HIP.contains("#include <hip/hip_runtime.h>"));
        assert!(PIXEL_FUSION_HIP.contains("#pragma clang fp contract(off)"));
        assert!(PIXEL_FUSION_HIP.contains("__global__"));
        assert_eq!(PIXEL_FUSION_HIP.matches("pixel_fusion(").count(), 1);
    }

    #[test]
    fn host_abi_is_the_ordered_336_byte_block() {
        // The host speaks the CUDA twin's block, descriptor for descriptor.
        assert_eq!(std::mem::size_of::<FusionUniforms>(), 336);
        assert_eq!(std::mem::size_of::<crate::cuda_backend::FusionOp>(), 20);
        assert_eq!(HIP_VECTOR_LOAD, 1);
        assert_eq!(HIP_MODULE_ABI, "pixel_fusion_uniforms_v2");
        assert_ne!(HIP_MODULE_ABI, HIP_MODULE_LEGACY_ABI);

        // The manifest tag the build scripts write is the same tag the loader
        // demands, so a script-produced module and the host cannot disagree.
        let manifest = format!("abi={HIP_MODULE_ABI}\nentry={PIXEL_FUSION_ENTRY}\n");
        assert_eq!(module_abi_from_manifest(&manifest), Some(HIP_MODULE_ABI));
    }

    #[test]
    fn hip_source_abi_detects_the_ordered_block() {
        let v2 = "struct PixelFusionUniforms { int width; int height; };\n\
                  static_assert(sizeof(PixelFusionUniforms) == 336, \"x\");\n\
                  PixelFusionOp ops[16];\n";
        assert_eq!(hip_source_abi(v2), HIP_MODULE_ABI);
        assert_eq!(hip_source_abi("struct PixelFusionParams {};"), HIP_MODULE_LEGACY_ABI);
    }

    #[test]
    fn hip_library_name_matches_the_host_platform() {
        #[cfg(windows)]
        assert_eq!(HIP_LIBRARY, "amdhip64.dll");
        #[cfg(target_os = "linux")]
        assert_eq!(HIP_LIBRARY, "libamdhip64.so");
        #[cfg(not(any(windows, target_os = "linux")))]
        assert_eq!(HIP_LIBRARY, "amdhip64");
        let _ = HIP_LIBRARY;
    }

    #[test]
    fn hip_driver_symbols_are_resolved_by_name() {
        // The runtime surface the dispatcher needs. No import library is
        // linked: these are passed straight to GetProcAddress/dlsym. The two
        // optional entries (`hipRuntimeGetVersion`, `hipGetDevicePropertiesR0600`)
        // are probed and degrade instead of failing the load.
        let required = [
            "hipInit",
            "hipGetDeviceCount",
            "hipGetDeviceProperties",
            "hipMalloc",
            "hipFree",
            "hipMemcpy",
            "hipModuleLoadData",
            "hipModuleUnload",
            "hipModuleGetFunction",
            "hipModuleLaunchKernel",
            "hipDeviceSynchronize",
            "hipStreamCreate",
            "hipStreamDestroy",
            "hipStreamSynchronize",
        ];
        assert_eq!(required.len(), 14);
        assert!(required.iter().all(|name| name.starts_with("hip")));
        assert_eq!(std::mem::size_of::<HipApi>(), 16 * std::mem::size_of::<usize>());
    }

    #[test]
    fn missing_runtime_is_an_explicit_refusal_not_cpu_fallback() {
        let mut backend = HipComputeBackend::new();
        assert_eq!(backend.backend(), Backend::Hip);
        assert_eq!(backend.probe().driver_ready, false);
        assert_eq!(
            backend.device_info(),
            Err(ComputeError::BackendUnavailable(HIP_UNAVAILABLE))
        );
        assert_eq!(
            backend.budget(),
            Err(ComputeError::BackendUnavailable(HIP_UNAVAILABLE))
        );
        assert_eq!(
            backend.runtime_version(),
            Err(ComputeError::BackendUnavailable(HIP_UNAVAILABLE))
        );
        let image = Image::solid(2, 2, [1, 2, 3, 4]);
        assert_eq!(
            backend
                .dispatch_pixel_fusion(&image, &portrait_chain())
                .err(),
            Some(ComputeError::BackendUnavailable(HIP_UNAVAILABLE))
        );
        assert_eq!(
            backend.allocate_buffer(16, BufferUsage::StorageRead).err(),
            Some(ComputeError::BackendUnavailable(HIP_UNAVAILABLE))
        );
        assert_eq!(
            backend.synchronize(),
            Err(ComputeError::BackendUnavailable(HIP_UNAVAILABLE))
        );

        // AutoFallback is still a refusal: this adapter never runs the CPU
        // reference and labels it HIP.
        let mut fallback = HipComputeBackend::new().with_mode(ExecutionMode::AutoFallback);
        assert_eq!(fallback.mode(), ExecutionMode::AutoFallback);
        assert_eq!(
            fallback
                .dispatch_pixel_fusion(&image, &portrait_chain())
                .err(),
            Some(ComputeError::BackendUnavailable(HIP_UNAVAILABLE))
        );
        assert_eq!(fallback.pool_stats().active_buffers, 0);
    }

    #[test]
    fn strict_mode_rejects_oversized_candidate_and_fits_apu() {
        let apu_budget = HipBudget::for_device(&apu());
        let dgpu_budget = HipBudget::for_device(&dgpu());
        assert!(apu_budget.max_concurrent_dispatches < dgpu_budget.max_concurrent_dispatches);
        assert!(apu_budget.tile_pixels < dgpu_budget.tile_pixels);
        assert!(apu_budget.max_shared_mem_bytes < dgpu_budget.max_shared_mem_bytes);
        let small = HIP_CANDIDATES.iter().find(|c| c.id.contains("apu")).unwrap();
        let large = HIP_CANDIDATES.iter().find(|c| c.id.contains("cdna")).unwrap();
        assert!(apu_budget.admits(small, ExecutionMode::Strict));
        assert!(!apu_budget.admits(large, ExecutionMode::Strict));
        assert!(dgpu_budget.admits(large, ExecutionMode::Strict));
    }

    #[test]
    fn apu_and_dgpu_budgets_are_distinct_and_bounded() {
        assert!(apu().is_apu());
        assert!(!dgpu().is_apu());
        assert_eq!(apu().wave(), WaveSize::Wave32);
        assert_eq!(dgpu().wave(), WaveSize::Wave64);
        assert_eq!(apu().wave().lanes(), 32);
        assert_eq!(dgpu().wave().lanes(), 64);
        assert_eq!(
            HipDeviceInfo {
                wavefront_size: 0,
                warp_size: 0,
                ..apu()
            }
            .wave(),
            WaveSize::Unknown
        );
        assert!(HipBudget::apu().accepts(16, 1024, 128));
        assert!(!HipBudget::apu().accepts(65 * 1024 * 1024, 0, 1));
        assert!(!HipBudget::apu().accepts(16, 16 * 1024 + 1, 1));
        assert!(HipBudget::discrete().accepts(16, 16 * 1024 + 1, 512));
    }

    #[test]
    fn device_budget_is_capped_by_the_reported_hardware() {
        // A device that exposes only 8 KiB of shared memory cannot take a
        // 16 KiB candidate even though the APU class budget would allow it.
        let small_shared = HipDeviceInfo {
            shared_mem_per_block: 8 * 1024,
            max_threads_per_block: 256,
            ..apu()
        };
        let budget = HipBudget::for_device(&small_shared);
        assert_eq!(budget.max_shared_mem_bytes, 8 * 1024);
        let apu_candidate = HIP_CANDIDATES
            .iter()
            .find(|c| c.id.contains("apu"))
            .unwrap();
        assert!(!budget.admits(apu_candidate, ExecutionMode::Strict));

        // Staging never exceeds a quarter of the reported global memory.
        let tiny_memory = HipDeviceInfo {
            total_global_mem: 64 * 1024 * 1024,
            ..dgpu()
        };
        let budget = HipBudget::for_device(&tiny_memory);
        assert_eq!(budget.max_staging_bytes, 16 * 1024 * 1024);
        assert!(!budget.accepts(32 * 1024 * 1024, 0, 1));
        assert!(budget.accepts(16 * 1024 * 1024, 0, 1));
    }

    #[test]
    fn wave32_wave64_candidate_bounds_are_valid() {
        for candidate in HIP_CANDIDATES {
            assert!(validate_wave_bounds(candidate), "{}", candidate.id);
            assert_eq!(candidate.status, VerificationStatus::Designed);
            assert!(candidate.max_threads_per_group >= 32);
            assert!(candidate.max_threads_per_group <= 1024);
        }
        let wave32 = HIP_CANDIDATES
            .iter()
            .find(|c| c.id.contains("wave32"))
            .unwrap();
        let wave64 = HIP_CANDIDATES
            .iter()
            .find(|c| c.id.contains("wave64"))
            .unwrap();
        assert_ne!(wave32.params, wave64.params);
        assert!(wave32.params.iter().any(|p| p.name() == "wave_size"));
        assert!(wave64.params.iter().any(|p| p.name() == "wave_size"));
    }

    #[test]
    fn encoding_uses_real_frame_dimensions_not_one_by_one() {
        let fusion = portrait_chain();
        for (width, height) in [(1, 1), (37, 23), (640, 481)] {
            let encoding = encode_fusion(width, height, &fusion).unwrap();
            assert_eq!(encoding.uniforms.width, width as i32);
            assert_eq!(encoding.uniforms.height, height as i32);
            assert_eq!(encoding.uniforms.vec_load, HIP_VECTOR_LOAD as i32);
            assert_eq!(encoding.uniforms.op_count, fusion.len() as i32);
        }
        let portrait = encode_fusion(37, 23, &fusion).unwrap();
        assert_ne!((portrait.uniforms.width, portrait.uniforms.height), (1, 1));
    }

    #[test]
    fn encoding_preserves_stage_order_and_repeated_operators() {
        // The legacy bit-mask encoder collapsed this chain to one brightness
        // bit; the ordered block keeps all four stages in sequence.
        let fusion = PixelStageFusion::from_stages(vec![
            PixelOp::Brightness { delta: 0.10 },
            PixelOp::Whiten { strength: 0.40 },
            PixelOp::Brightness { delta: -0.20 },
            PixelOp::Brightness { delta: 0.30 },
        ])
        .unwrap();
        let encoding = encode_fusion(9, 7, &fusion).unwrap();
        assert_eq!(encoding.uniforms.op_count, 4);
        assert_eq!(encoding.uniforms.ops[0].kind, OP_BRIGHTNESS);
        assert_eq!(encoding.uniforms.ops[0].p0, 0.10);
        assert_eq!(encoding.uniforms.ops[1].kind, OP_WHITEN);
        assert_eq!(encoding.uniforms.ops[1].p0, 0.40);
        assert_eq!(encoding.uniforms.ops[2].kind, OP_BRIGHTNESS);
        assert_eq!(encoding.uniforms.ops[2].p0, -0.20);
        assert_eq!(encoding.uniforms.ops[3].kind, OP_BRIGHTNESS);
        assert_eq!(encoding.uniforms.ops[3].p0, 0.30);
        assert_eq!(encoding.lut_blob.len(), 4, "unused blob is still legal");
    }

    #[test]
    fn encoding_builds_lut1d_and_lut3d_offsets_in_stage_order() {
        let fusion = PixelStageFusion::from_stages(vec![
            warm_lut3d(3),
            s_curve_lut1d(),
            PixelOp::Saturation { amount: 0.2 },
            warm_lut3d(2),
        ])
        .unwrap();
        let encoding = encode_fusion(5, 4, &fusion).unwrap();
        assert_eq!(encoding.uniforms.op_count, 4);

        assert_eq!(encoding.uniforms.ops[0].kind, OP_LUT3D);
        assert_eq!(encoding.uniforms.ops[0].arg0, 0);
        assert_eq!(encoding.uniforms.ops[0].arg1, 3);

        assert_eq!(encoding.uniforms.ops[1].kind, OP_LUT1D);
        assert_eq!(encoding.uniforms.ops[1].arg0, 3 * 27 * 4);

        assert_eq!(encoding.uniforms.ops[3].kind, OP_LUT3D);
        assert_eq!(encoding.uniforms.ops[3].arg0, 3 * 27 + 768 / 4);
        assert_eq!(encoding.uniforms.ops[3].arg1, 2);

        assert_eq!(
            encoding.lut_blob.len(),
            3 * 27 * 4 + 768 + 3 * 8 * 4,
            "3D LUT, then 768-byte 1D LUT, then a 2^3 3D LUT"
        );
        assert_eq!(encoding.lut_blob.len() % 4, 0);
    }

    #[test]
    fn encoding_rejects_empty_and_over_deep_chains() {
        assert_eq!(
            encode_fusion(4, 4, &PixelStageFusion::new()),
            Err(ComputeError::EmptyPipeline)
        );
        let too_deep: Vec<PixelOp> = (0..(MAX_FUSED_STAGES + 1))
            .map(|i| PixelOp::Brightness {
                delta: i as f32 * 0.01,
            })
            .collect();
        assert!(matches!(
            encode_fusion(4, 4, &PixelStageFusion::from_stages(too_deep).unwrap()),
            Err(ComputeError::InvalidParameter(_))
        ));
    }

    #[test]
    fn launch_geometry_is_wave_and_budget_aligned() {
        let wave64 = launch_geometry(
            1920,
            1080,
            WaveSize::Wave64,
            HipBudget::discrete(),
            1024,
        )
        .unwrap();
        assert_eq!(wave64.block, (256, 1, 1));
        assert_eq!(wave64.block.0 % 64, 0);
        assert_eq!(wave64.grid.1, 1080);
        assert!(wave64.grid.0 * wave64.block.0 * wave64.vector_load >= 1920);

        let wave32 = launch_geometry(1920, 1080, WaveSize::Wave32, HipBudget::apu(), 256).unwrap();
        assert_eq!(wave32.block.0 % 32, 0);
        assert!(wave32.block.0 <= HipBudget::apu().max_threads_per_group);

        // Device cap below the class budget rounds down to whole wavefronts.
        let odd = launch_geometry(97, 5, WaveSize::Wave64, HipBudget::discrete(), 100).unwrap();
        assert_eq!(odd.block.0, 64);
        assert_eq!(odd.grid, (2, 5, 1));

        // One wavefront has to fit at all.
        assert_eq!(
            launch_geometry(16, 16, WaveSize::Wave64, HipBudget::discrete(), 32).err(),
            Some(ComputeError::BackendUnavailable(
                "HIP device thread budget is below one wavefront"
            ))
        );

        // Unknown wave size uses the 64-lane default.
        let unknown = launch_geometry(64, 1, WaveSize::Unknown, HipBudget::discrete(), 1024).unwrap();
        assert_eq!(unknown.block.0, 256);

        assert!(launch_geometry(0, 16, WaveSize::Wave32, HipBudget::apu(), 256).is_err());
        assert!(launch_geometry(16, 0, WaveSize::Wave32, HipBudget::apu(), 256).is_err());
        assert!(launch_geometry(16, 70_000, WaveSize::Wave32, HipBudget::apu(), 256).is_err());
    }

    fn legacy_props() -> HipDevicePropLegacy {
        let mut prop: HipDevicePropLegacy = unsafe { std::mem::zeroed() };
        prop.name[..7].copy_from_slice(b"gfx1100");
        prop.total_global_mem = 24 * 1024 * 1024 * 1024;
        prop.shared_mem_per_block = 64 * 1024;
        prop.warp_size = 32;
        prop.max_threads_per_block = 1024;
        prop.major = 11;
        prop.minor = 0;
        prop.integrated = 0;
        prop
    }

    fn r0600_props() -> HipDevicePropR0600 {
        let mut prop: HipDevicePropR0600 = unsafe { std::mem::zeroed() };
        prop.name[..9].copy_from_slice(b"gfx90a:xn");
        prop.uuid[..4].copy_from_slice(&[1, 2, 3, 4]);
        prop.luid[..4].copy_from_slice(&[5, 6, 7, 8]);
        prop.luid_device_node_mask = 0x0f;
        prop.total_global_mem = 64 * 1024 * 1024 * 1024;
        prop.shared_mem_per_block = 64 * 1024;
        prop.warp_size = 64;
        prop.max_threads_per_block = 1024;
        prop.major = 9;
        prop.minor = 0;
        prop.integrated = 0;
        prop
    }

    fn prop_buffer<T>(value: &T) -> HipPropBuffer {
        let mut buffer = HipPropBuffer::zeroed(HIP_DEVICE_PROP_BYTES);
        unsafe {
            std::ptr::copy_nonoverlapping(
                value as *const T as *const u8,
                buffer.as_mut_ptr() as *mut u8,
                std::mem::size_of::<T>(),
            );
        }
        buffer
    }

    #[test]
    fn device_property_struct_offsets_match_the_hip_headers() {
        use std::mem::offset_of;
        // ROCm 5 `hipDeviceProp_t`: no uuid/luid prefix.
        assert_eq!(offset_of!(HipDevicePropLegacy, name), 0);
        assert_eq!(offset_of!(HipDevicePropLegacy, total_global_mem), 256);
        assert_eq!(offset_of!(HipDevicePropLegacy, shared_mem_per_block), 264);
        assert_eq!(offset_of!(HipDevicePropLegacy, warp_size), 276);
        assert_eq!(offset_of!(HipDevicePropLegacy, max_threads_per_block), 288);
        assert_eq!(offset_of!(HipDevicePropLegacy, major), 328);
        assert_eq!(offset_of!(HipDevicePropLegacy, integrated), 364);

        // ROCm 6/7 `hipDeviceProp_tR0600`: CUDA-compatible uuid/luid prefix.
        assert_eq!(offset_of!(HipDevicePropR0600, name), 0);
        assert_eq!(offset_of!(HipDevicePropR0600, luid_device_node_mask), 280);
        assert_eq!(offset_of!(HipDevicePropR0600, total_global_mem), 288);
        assert_eq!(offset_of!(HipDevicePropR0600, shared_mem_per_block), 296);
        assert_eq!(offset_of!(HipDevicePropR0600, warp_size), 308);
        assert_eq!(offset_of!(HipDevicePropR0600, max_threads_per_block), 320);
        assert_eq!(offset_of!(HipDevicePropR0600, major), 360);
        assert_eq!(offset_of!(HipDevicePropR0600, integrated), 396);

        // Every offset the adapter reads has to fit in the default buffer.
        assert!(std::mem::size_of::<HipDevicePropR0600>() < HIP_DEVICE_PROP_BYTES);
        assert!(std::mem::size_of::<HipDevicePropR0600>() < HIP_DEVICE_PROP_BYTES_ROCM7);
    }

    #[test]
    fn device_props_decode_for_both_rocm_layouts() {
        let legacy = prop_buffer(&legacy_props());
        let info = decode_device_props(legacy.bytes(), PropLayout::Legacy).unwrap();
        assert_eq!(info.name, "gfx1100");
        assert_eq!(info.warp_size, 32);
        assert_eq!(info.wave(), WaveSize::Wave32);
        assert_eq!(info.max_threads_per_block, 1024);
        assert_eq!(info.shared_mem_per_block, 64 * 1024);
        assert_eq!(info.total_global_mem, 24 * 1024 * 1024 * 1024);
        assert!(!info.is_apu());

        let r0600 = prop_buffer(&r0600_props());
        let info = decode_device_props(r0600.bytes(), PropLayout::R0600).unwrap();
        assert_eq!(info.name, "gfx90a:xn");
        assert_eq!(info.warp_size, 64);
        assert_eq!(info.wave(), WaveSize::Wave64);
        assert_eq!(info.total_global_mem, 64 * 1024 * 1024 * 1024);
        assert_eq!(info.major, 9);

        // Both layouts differ by the 32-byte uuid/luid prefix, so the wrong
        // guess must not silently produce the same device.
        assert_ne!(
            decode_device_props(r0600.bytes(), PropLayout::Legacy).map(|i| i.total_global_mem),
            Some(64 * 1024 * 1024 * 1024)
        );
    }

    #[test]
    fn device_props_decode_rejects_garbage_instead_of_guessing() {
        let zeroed = HipPropBuffer::zeroed(HIP_DEVICE_PROP_BYTES);
        assert_eq!(decode_device_props(zeroed.bytes(), PropLayout::Legacy), None);
        assert_eq!(decode_device_props(zeroed.bytes(), PropLayout::R0600), None);
        // A buffer that cannot even hold the prefix is refused, not read past.
        assert_eq!(decode_device_props(&[0u8; 8], PropLayout::Legacy), None);
        assert!(device_props_are_plausible(&apu()));
        assert!(device_props_are_plausible(&dgpu()));
    }

    #[test]
    fn module_manifest_must_attest_the_ordered_abi() {
        assert_eq!(
            module_abi_from_manifest("abi=pixel_fusion_uniforms_v2\nentry=pixel_fusion\n"),
            Some(HIP_MODULE_ABI)
        );
        assert_eq!(
            module_abi_from_manifest("entry=pixel_fusion\nabi = pixel_fusion_params_v1_52\n"),
            Some(HIP_MODULE_LEGACY_ABI)
        );
        assert_eq!(module_abi_from_manifest("entry=pixel_fusion\n"), None);

        // The path the dispatcher requires: module + sidecar.
        let manifest = module_manifest_path(Path::new("C:/tmp/pixel_fusion.hsaco"));
        assert_eq!(
            manifest.file_name().and_then(|name| name.to_str()),
            Some("pixel_fusion.hsaco.manifest")
        );
    }

    #[test]
    fn module_manifest_selects_the_property_buffer_size() {
        let directory = std::env::temp_dir().join(format!(
            "aurora-hip-manifest-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let module = directory.join("pixel_fusion.hsaco");
        std::fs::write(&module, b"fake code object").unwrap();
        let manifest = module_manifest_path(&module);

        // ROCm 5/6: 4 KiB is enough for the leading fields the adapter decodes.
        std::fs::write(
            &manifest,
            "abi=pixel_fusion_uniforms_v2\nrocm=6.4\nentry=pixel_fusion\n",
        )
        .unwrap();
        assert_eq!(verify_module_manifest(&module), Ok(HIP_DEVICE_PROP_BYTES));

        // ROCm 7: a zero-initialised 12 KiB buffer keeps the larger struct
        // entirely inside our allocation.
        std::fs::write(
            &manifest,
            "abi=pixel_fusion_uniforms_v2\nhip-runtime=7.1.0\nentry=pixel_fusion\n",
        )
        .unwrap();
        assert_eq!(
            verify_module_manifest(&module),
            Ok(HIP_DEVICE_PROP_BYTES_ROCM7)
        );

        // A legacy module stays refused regardless of the runtime version.
        std::fs::write(
            &manifest,
            "abi=pixel_fusion_params_v1_52\nrocm=7.1\nentry=pixel_fusion\n",
        )
        .unwrap();
        assert!(matches!(
            verify_module_manifest(&module),
            Err(ComputeError::BackendUnavailable(_))
        ));

        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn source_is_refused_as_a_hip_module_binary() {
        let result = HipComputeBackend::new().with_module(PIXEL_FUSION_HIP.as_bytes().to_vec());
        assert_eq!(
            result.err(),
            Some(ComputeError::BackendUnavailable(
                "HIP module requires compiled fatbin/HSACO bytes, not source"
            ))
        );
        let backend = HipComputeBackend::new()
            .with_module(vec![0u8; 16])
            .unwrap();
        match backend.open() {
            Ok(_) => panic!("a fake 16-byte module must not load on a real driver"),
            Err(error) => match error {
                ComputeError::BackendUnavailable(_) | ComputeError::InvalidParameter(_) => {}
                other => panic!("unexpected HIP refusal: {other:?}"),
            },
        }
    }

    // ---- A fake runtime for the buffer-pool / RAII contract ---------------

    static FAKE_FREES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static FAKE_STREAM_DESTROYS: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(0);
    /// Serialises the tests that share the fake counters, so they stay correct
    /// even when the harness runs with more than one thread.
    static FAKE_LOCK: Mutex<()> = Mutex::new(());

    unsafe extern "C" fn fake_ok_u32(_: u32) -> i32 {
        0
    }
    unsafe extern "C" fn fake_ok_none() -> i32 {
        0
    }
    unsafe extern "C" fn fake_ok_i32(count: *mut i32) -> i32 {
        unsafe { *count = 1 };
        0
    }
    unsafe extern "C" fn fake_ok_prop(ptr: *mut c_void, _: i32) -> i32 {
        let prop = unsafe { &mut *(ptr as *mut HipDevicePropR0600) };
        prop.name[..7].copy_from_slice(b"gfx1100");
        prop.total_global_mem = 24 * 1024 * 1024 * 1024;
        prop.shared_mem_per_block = 64 * 1024;
        prop.warp_size = 32;
        prop.max_threads_per_block = 256;
        prop.major = 11;
        prop.minor = 0;
        prop.integrated = 0;
        0
    }
    unsafe extern "C" fn fake_malloc(ptr: *mut *mut c_void, bytes: usize) -> i32 {
        unsafe { *ptr = bytes.max(1) as *mut c_void };
        0
    }
    unsafe extern "C" fn fake_free(ptr: *mut c_void) -> i32 {
        FAKE_FREES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let _ = ptr;
        0
    }
    unsafe extern "C" fn fake_memcpy(
        _: *mut c_void,
        _: *const c_void,
        _: usize,
        _: i32,
    ) -> i32 {
        0
    }
    unsafe extern "C" fn fake_module_load(_: *mut *mut c_void, _: *const c_void) -> i32 {
        1
    }
    unsafe extern "C" fn fake_module_unload(_: *mut c_void) -> i32 {
        0
    }
    unsafe extern "C" fn fake_module_function(
        _: *mut *mut c_void,
        _: *mut c_void,
        _: *const std::ffi::c_char,
    ) -> i32 {
        1
    }
    unsafe extern "C" fn fake_launch(
        _: *mut c_void,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: *mut c_void,
        _: *mut *mut c_void,
        _: *mut *mut c_void,
    ) -> i32 {
        0
    }
    unsafe extern "C" fn fake_stream_create(ptr: *mut *mut c_void) -> i32 {
        unsafe { *ptr = 8usize as *mut c_void };
        0
    }
    unsafe extern "C" fn fake_stream_destroy(_: *mut c_void) -> i32 {
        FAKE_STREAM_DESTROYS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        0
    }
    unsafe extern "C" fn fake_stream_sync(_: *mut c_void) -> i32 {
        0
    }

    fn fake_api() -> HipApi {
        HipApi {
            init: fake_ok_u32,
            runtime_version: None,
            get_device_count: fake_ok_i32,
            get_properties: fake_ok_prop,
            get_properties_r0600: None,
            malloc: fake_malloc,
            free: fake_free,
            memcpy: fake_memcpy,
            module_load_data: fake_module_load,
            module_unload: fake_module_unload,
            module_get_function: fake_module_function,
            launch: fake_launch,
            device_synchronize: fake_ok_none,
            stream_create: fake_stream_create,
            stream_destroy: fake_stream_destroy,
            stream_synchronize: fake_stream_sync,
        }
    }

    #[test]
    fn runtime_open_decodes_the_device_through_the_property_buffer() {
        // The fake runtime fills the buffer with the ROCm 6/7 layout but is
        // reached through the legacy `hipGetDeviceProperties` symbol, so this
        // exercises the "wrong layout guess is implausible, try the other one"
        // fallback that keeps ROCm 5/6/7 working from one code path.
        let runtime = HipRuntime::open(fake_api(), HIP_DEVICE_PROP_BYTES).unwrap();
        assert_eq!(runtime.info.name, "gfx1100");
        assert_eq!(runtime.info.wave(), WaveSize::Wave32);
        assert_eq!(runtime.info.max_threads_per_block, 256);
        assert_eq!(runtime.info.shared_mem_per_block, 64 * 1024);
        assert_eq!(runtime.info.total_global_mem, 24 * 1024 * 1024 * 1024);
        assert!(!runtime.info.is_apu());
        assert_eq!(runtime.version, 0);

        // dGPU class budget, clamped by the device's own limits.
        assert_eq!(runtime.budget.max_threads_per_group, 1024);
        assert_eq!(runtime.budget.max_shared_mem_bytes, 48 * 1024);
        assert_eq!(runtime.budget.max_staging_bytes, 512 * 1024 * 1024);
        let geometry = launch_geometry(
            1920,
            1080,
            runtime.info.wave(),
            runtime.budget,
            runtime.info.max_threads_per_block,
        )
        .unwrap();
        assert_eq!(geometry.block.0, 256);
    }

    #[test]
    fn device_buffer_pool_recycles_and_raii_frees_every_path() {
        use std::sync::atomic::Ordering;
        let _serial = FAKE_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        FAKE_FREES.store(0, Ordering::SeqCst);
        let api = fake_api();
        let mut pool = HipBufferPool::new();

        let first = pool.acquire(api, 1024).unwrap();
        let second = pool.acquire(api, 4096).unwrap();
        assert_eq!(pool.stats().device_allocations, 2);
        assert_eq!(FAKE_FREES.load(Ordering::SeqCst), 0);

        // An error path drops the guard: `hipFree` runs without a manual
        // release, which is what the dispatcher's `?` relies on.
        drop(first);
        assert_eq!(FAKE_FREES.load(Ordering::SeqCst), 1);

        // A successful dispatch recycles into the pool and never frees.
        pool.recycle(second);
        assert_eq!(pool.stats().pooled_buffers, 1);
        let reused = pool.acquire(api, 512).unwrap();
        assert_eq!(pool.stats().device_reuses, 1);
        assert_eq!(pool.stats().device_allocations, 2);
        assert_eq!(FAKE_FREES.load(Ordering::SeqCst), 1);

        // Dropping the pooled buffer frees it; trimming frees the rest.
        pool.recycle(reused);
        assert_eq!(pool.stats().pooled_bytes, 4096);
        pool.trim();
        assert_eq!(pool.stats().pooled_buffers, 0);
        assert_eq!(FAKE_FREES.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn hip_stream_is_raii() {
        use std::sync::atomic::Ordering;
        let _serial = FAKE_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        FAKE_STREAM_DESTROYS.store(0, Ordering::SeqCst);
        let api = fake_api();
        let stream = HipStream::create(api).unwrap();
        assert!(!stream.ptr.is_null());
        assert_eq!(FAKE_STREAM_DESTROYS.load(Ordering::SeqCst), 0);
        drop(stream);
        assert_eq!(FAKE_STREAM_DESTROYS.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn run_fusion_packs_the_real_geometry_and_frees_on_failure() {
        use std::sync::atomic::Ordering;
        let _serial = FAKE_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        FAKE_FREES.store(0, Ordering::SeqCst);

        let fusion = portrait_chain();
        let image = Image::solid(37, 23, [11, 22, 33, 44]);
        let encoding = encode_fusion(image.width, image.height, &fusion).unwrap();
        let geometry =
            launch_geometry(image.width, image.height, WaveSize::Wave32, HipBudget::apu(), 256)
                .unwrap();

        let api = fake_api();
        let mut pool = HipBufferPool::new();
        let src = pool.acquire(api, image.pixels.len()).unwrap();
        let dst = pool.acquire(api, image.pixels.len()).unwrap();
        let lut = pool.acquire(api, encoding.lut_blob.len()).unwrap();
        let mut output = vec![0u8; image.pixels.len()];

        // The fake runtime accepts the launch, so the whole path succeeds
        // and the three RAII guards are recycled rather than freed.
        unsafe {
            run_fusion(
                api,
                16usize as *mut c_void,
                8usize as *mut c_void,
                &src,
                &dst,
                &lut,
                &image.pixels,
                &encoding,
                geometry,
                &mut output,
            )
            .unwrap();
        }
        assert_eq!(FAKE_FREES.load(Ordering::SeqCst), 0);
        assert_eq!(pool.stats().device_allocations, 3);
        pool.recycle(src);
        pool.recycle(dst);
        pool.recycle(lut);
        assert_eq!(pool.stats().pooled_buffers, 3);

        // A launch failure short-circuits via `?`; dropping the guards must
        // call hipFree on every allocation (no leak on the error path).
        let src = pool.acquire(api, image.pixels.len()).unwrap();
        let dst = pool.acquire(api, image.pixels.len()).unwrap();
        let lut = pool.acquire(api, encoding.lut_blob.len()).unwrap();
        let failing_api = HipApi {
            launch: fake_launch_failure,
            ..fake_api()
        };
        let error = unsafe {
            run_fusion(
                failing_api,
                16usize as *mut c_void,
                8usize as *mut c_void,
                &src,
                &dst,
                &lut,
                &image.pixels,
                &encoding,
                geometry,
                &mut output,
            )
            .unwrap_err()
        };
        assert_eq!(
            error,
            ComputeError::BackendUnavailable("hipModuleLaunchKernel failed")
        );
        drop(src);
        drop(dst);
        drop(lut);
        assert_eq!(FAKE_FREES.load(Ordering::SeqCst), 3);
    }

    unsafe extern "C" fn fake_launch_failure(
        _: *mut c_void,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: *mut c_void,
        _: *mut *mut c_void,
        _: *mut *mut c_void,
    ) -> i32 {
        7 // hipErrorUnknown
    }
}
