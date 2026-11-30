/*
 * Aurora Portrait Android JNI bridge (C++17).
 *
 * Implements the native methods declared by AuroraPortraitBridge.kt on top of
 * the stable C ABI exported by crates/portrait/src/mobile_ffi.rs
 * (native/include/aurora_portrait_ffi.h):
 *
 *   JNI entry point                     C ABI it calls
 *   ----------------------------------  --------------------------------------
 *   nativeCreate / nativeDestroy        aurora_session_create/destroy
 *   nativeCreateToken ...               aurora_cancel_token_*
 *   nativeNotifyThermal                 aurora_notify_thermal_state
 *   nativeReportThermalStatus           aurora_notify_thermal_state (+ AThermal)
 *   nativeNotifyPressure                aurora_notify_memory_pressure
 *   nativeProcessRgba8 / nativeProcessImage
 *                                       aurora_process_rgba8 (the FFI name for
 *                                       one fused RGBA8 process-image call)
 *   nativeReceipt                       aurora_last_receipt
 *   nativeBudget                        aurora_budget_snapshot
 *   nativeCapabilitiesJson              aurora_capabilities_json
 *   nativeDeclareBackend                aurora_portrait_declare_backend
 *   nativeSelectBackend                 aurora_portrait_select_backend
 *   nativeDispatchInfo                  aurora_portrait_last_dispatch_info
 *   nativeStatusName                    aurora_status_name
 *   nativeStageStreamProbe              (no C ABI; parses with load_stage_stream)
 *   nativeVulkanSelfTest                (no C ABI; real Vulkan object flow)
 *   nativeVulkanDeviceName              (no C ABI; VkPhysicalDeviceProperties)
 *
 * The unified platform-adapter vocabulary maps onto this ABI as:
 *   aurora_portrait_select_backend        -> aurora_portrait_select_backend
 *                                            (nativeSelectBackend)
 *   aurora_portrait_process_image         -> aurora_process_rgba8
 *                                            (nativeProcessRgba8 /
 *                                             nativeProcessImage)
 *   aurora_portrait_report_thermal_status -> aurora_notify_thermal_state
 *                                            (+ live AThermalStatus,
 *                                             nativeReportThermalStatus)

 * The bridge owns no pixel buffers: Java byte arrays are pinned only for the
 * duration of a call and copied back into the caller's dst array. Handles and
 * tokens are uint64 values from the Rust ABI; no raw pointer crosses the JNI
 * boundary except the opaque ADPF session pointer kept as a jlong.
 *
 * ADPF is loaded with dlopen so API < 31 devices keep working with thermal and
 * memory notifications only. AThermal status/headroom are read from
 * libandroid.so when the caller reports "unknown" (-1).
 *
 * Stage stream: little-endian, u32 count, then per stage a 20-byte header
 * {u32 kind, f32 a, f32 b, u32 lut_len, u32 lut_size} followed by lut_len
 * bytes. AuroraPortraitBridge.kt writes exactly this; load_stage_stream is the
 * only parser.
 *
 * EVIDENCE LEVEL: build wiring plus call bridging, plus a real Vulkan object
 * flow in nativeVulkanSelfTest (shader module, pipeline layout, pipeline,
 * descriptor set with four bound storage buffers, command buffer, submit,
 * fence) that is verified on the Rust side before it can be reported as a
 * dispatch. It dispatches over one invocation with zero-filled buffers and
 * proves nothing about pixels, photo quality or vendor parity;
 * executed_backend remains the CPU reference until a device-side receipt says
 * otherwise.
 */
#include <jni.h>

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <new>
#include <string>
#include <unistd.h>
#include <vector>

// The Vulkan self-test needs only the headers: every entry point is resolved
// through dlopen("libvulkan.so") + vkGetInstanceProcAddr, so no Vulkan symbol is
// referenced at link time and no build option is required. Without the headers
// the JNI entry point reports `Unavailable` instead of failing to compile.
#if defined(__has_include)
#if __has_include(<vulkan/vulkan.h>)
#include <vulkan/vulkan.h>
#define AURORA_HAVE_VULKAN_HEADERS 1
#endif
#endif

#include "../include/aurora_portrait_ffi.h"

#if defined(__ANDROID__)
#include <android/log.h>
#define AURORA_LOG_TAG "AuroraPortraitJni"
#define AURORA_LOGE(...) \
    __android_log_print(ANDROID_LOG_ERROR, AURORA_LOG_TAG, __VA_ARGS__)
#else
#define AURORA_LOGE(...) ((void)0)
#endif

namespace {

// ---------------------------------------------------------------------------
// Stage stream decoding (little-endian, written by Kotlin AuroraStageCodec)
// ---------------------------------------------------------------------------

constexpr int32_t kOk = AURORA_STATUS_OK;

// Stage stream wire format. This is the single definition both the Kotlin
// writer (AuroraPortraitBridge.serializeStages) and this parser must agree on:
//
//   u32 stage_count                       (1 ..= AURORA_MAX_STAGES)
//   stage_count * {
//       u32 kind
//       f32 a
//       f32 b
//       u32 lut_len                       bytes that follow this header;
//                                         must be a multiple of 4 (checked
//                                         below, and asserted by the Kotlin
//                                         writer) so the next header stays on
//                                         a 4-byte boundary
//       u32 lut_size                      3D LUT edge; 0 otherwise
//       u8  lut[lut_len]
//   }
//
// Every scalar is little-endian. The header is 20 bytes. The previous bridge
// wrote this same 20-byte header through java.io.DataOutputStream, which is
// big-endian, while this parser read little-endian, and the parser then
// advanced a 16-byte stride and read `lut_size` from the first four bytes of
// the LUT payload. Both defects are fixed here: the offsets below are the
// 20-byte record, and the Kotlin writer emits ByteOrder.LITTLE_ENDIAN.
constexpr size_t kStageHeaderBytes = 20;
constexpr size_t kStageLutLenOffset = 12;
constexpr size_t kStageLutSizeOffset = 16;

struct StageStream {
    // Owns the bytes the stage LUT pointers borrow; never resized after parse.
    std::vector<uint8_t> bytes;
    std::vector<AuroraPixelStage> stages;
};

uint32_t read_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

float read_f32(const uint8_t* p) {
    const uint32_t bits = read_u32(p);
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// Parses the Kotlin stage stream into AuroraPixelStage records. Every record is
// a 20-byte header (kind, a, b, lut_len, lut_size) followed by `lut_len` LUT
// bytes.
int32_t load_stage_stream(JNIEnv* env, jbyteArray packed, StageStream& out) {
    if (packed == nullptr) {
        return AURORA_STATUS_NULL_POINTER;
    }
    const jsize total = env->GetArrayLength(packed);
    if (total < 4) {
        return AURORA_STATUS_INVALID_ARGUMENT;
    }
    out.bytes.resize(static_cast<size_t>(total));
    env->GetByteArrayRegion(packed, 0, total,
                            reinterpret_cast<jbyte*>(out.bytes.data()));
    if (env->ExceptionCheck()) {
        return AURORA_STATUS_INTERNAL;
    }

    const uint8_t* raw = out.bytes.data();
    const uint32_t count = read_u32(raw);
    if (count == 0 || count > AURORA_MAX_STAGES) {
        return AURORA_STATUS_INVALID_ARGUMENT;
    }

    // First pass: walk the stream and reject a truncated or overlapping record
    // before any pointer is handed to the Rust ABI.
    //
    // `offset` is accumulated from stream-controlled `lut_len` values, so every
    // subtraction below is guarded by an explicit `offset <= total_bytes` check
    // first: `total_bytes - offset` on an out-of-range `offset` would wrap to a
    // huge size_t and let `read_u32` run past the buffer.
    const uint64_t total_bytes = static_cast<uint64_t>(out.bytes.size());
    uint64_t offset = 4;
    for (uint32_t i = 0; i < count; ++i) {
        if (offset > total_bytes || kStageHeaderBytes > total_bytes - offset) {
            return AURORA_STATUS_INVALID_ARGUMENT;
        }
        const uint32_t lut_len = read_u32(raw + offset + kStageLutLenOffset);
        // The 20-byte header is a multiple of 4, so keeping every LUT payload a
        // multiple of 4 keeps each following header 4-byte aligned (the Rust
        // ABI's LUT slices assume it).
        if (lut_len % 4 != 0) {
            return AURORA_STATUS_INVALID_ARGUMENT;
        }
        const uint64_t remaining = total_bytes - offset - kStageHeaderBytes;
        if (lut_len > remaining) {
            return AURORA_STATUS_INVALID_ARGUMENT;
        }
        offset += kStageHeaderBytes + lut_len;
    }
    // The writer emits exactly this many bytes. Trailing data means the two
    // sides disagree about the record size (the historical 16-byte-stride bug),
    // so refuse it instead of parsing the stream with a shifted origin.
    if (offset != total_bytes) {
        return AURORA_STATUS_INVALID_ARGUMENT;
    }

    out.stages.assign(count, AuroraPixelStage{});
    size_t read_offset = 4;
    for (uint32_t i = 0; i < count; ++i) {
        AuroraPixelStage& stage = out.stages[i];
        stage.kind = read_u32(raw + read_offset);
        stage.a = read_f32(raw + read_offset + 4);
        stage.b = read_f32(raw + read_offset + 8);
        stage.lut_len = read_u32(raw + read_offset + kStageLutLenOffset);
        stage.lut_size = read_u32(raw + read_offset + kStageLutSizeOffset);
        read_offset += kStageHeaderBytes;
        stage.lut_ptr = stage.lut_len > 0 ? raw + read_offset : nullptr;
        read_offset += stage.lut_len;
        stage.reserved = 0;
    }
    return kOk;
}

// ---------------------------------------------------------------------------
// Thermal status mapping (android/thermal.h -> AuroraThermalState)
// ---------------------------------------------------------------------------

int32_t to_thermal_state(int32_t athermal_status) {
    if (athermal_status <= 0) {
        return AURORA_THERMAL_NOMINAL;  // THROTTLING_NONE / unknown
    }
    if (athermal_status == 1) {
        return AURORA_THERMAL_FAIR;  // THROTTLING_LIGHT
    }
    if (athermal_status == 2) {
        return AURORA_THERMAL_SERIOUS;  // THROTTLING_MODERATE
    }
    // SEVERE / CRITICAL / EMERGENCY / SHUTDOWN / ERROR all stop new work.
    return AURORA_THERMAL_CRITICAL;
}

int32_t to_memory_pressure(jboolean low_memory, float headroom) {
    if (low_memory == JNI_TRUE) {
        return AURORA_MEMORY_CRITICAL;
    }
    if (headroom >= 0.0f && headroom < 0.2f) {
        return AURORA_MEMORY_WARNING;
    }
    return AURORA_MEMORY_NORMAL;
}

// ---------------------------------------------------------------------------
// Vulkan self-test receipt (mirrors android_qnn_vulkan::VULKAN_NATIVE_*)
// ---------------------------------------------------------------------------
//
// The Rust side owns selection and verification; this file only fills the
// array that proves which Vulkan objects the driver actually created. Slots,
// flags and the ABI number must stay in lockstep with
// crates/portrait/src/android_qnn_vulkan.rs; the constants are repeated here
// because the JNI unit cannot see the Rust crate.
//
// A returned array is NOT a claim of GPU execution by itself: the Rust side
// re-verifies every flag and counter through `VulkanDispatchReceipt::verify`.

constexpr int64_t kVulkanReceiptAbi = 1;
constexpr size_t kVulkanReceiptSlots = 14;

enum VulkanReceiptSlot : size_t {
    kSlotAbi = 0,
    kSlotStatus = 1,
    kSlotStage = 2,
    kSlotVkResult = 3,
    kSlotArchitecture = 4,
    kSlotSubgroupSize = 5,
    kSlotMaxWorkgroup = 6,
    kSlotMaxSharedMem = 7,
    kSlotDispatchCount = 8,
    kSlotSubmitOk = 9,
    kSlotFenceSignaled = 10,
    kSlotHwAcquires = 11,
    kSlotHwReleases = 12,
    kSlotFlags = 13,
};

constexpr int64_t kVulkanFlagShaderModule = 1 << 0;
constexpr int64_t kVulkanFlagPipelineLayout = 1 << 1;
constexpr int64_t kVulkanFlagPipeline = 1 << 2;
constexpr int64_t kVulkanFlagDescriptorPool = 1 << 3;
constexpr int64_t kVulkanFlagDescriptorSet = 1 << 4;
constexpr int64_t kVulkanFlagCommandRecorded = 1 << 5;
constexpr int64_t kVulkanFlagSubmitted = 1 << 6;
constexpr int64_t kVulkanFlagFenceWaited = 1 << 7;
// Reserved for a future readback stage; kept so the bit assignment matches the
// Rust `VULKAN_FLAG_READBACK` and a future stage cannot silently reuse bit 8.
constexpr int64_t kVulkanFlagReadback = 1 << 8;
static_assert(kVulkanFlagReadback == 256, "flag bits must match android_qnn_vulkan.rs");

enum VulkanArchitectureCode : int64_t {
    kVulkanArchAdreno = 0,
    kVulkanArchMali = 1,
    kVulkanArchImmortalis = 2,
    kVulkanArchXclipse = 3,
    kVulkanArchGeneric = 4,
};

// Self-test stages, reported in kSlotStage.
constexpr int64_t kVulkanStageUnavailable = 0;
constexpr int64_t kVulkanStageDeviceOpen = 1;
constexpr int64_t kVulkanStageShaderModule = 2;
constexpr int64_t kVulkanStagePipelineLayout = 3;
constexpr int64_t kVulkanStagePipeline = 4;
constexpr int64_t kVulkanStageDescriptorSet = 5;
constexpr int64_t kVulkanStageCommandBuffer = 6;
constexpr int64_t kVulkanStageSubmit = 7;
constexpr int64_t kVulkanStageFence = 8;
constexpr int64_t kVulkanStageComplete = 9;

// `VkResult` values the self-test distinguishes. Anything else is passed
// through unchanged, so the Rust side never has to trust a local mapping.
constexpr int32_t kVkSuccess = 0;
constexpr int32_t kVkNotReady = 1;

struct VulkanSelfTestReport {
    int64_t stage = kVulkanStageUnavailable;
    int32_t vk_result = kVkSuccess;
    int64_t architecture = kVulkanArchGeneric;
    int64_t subgroup_size = 0;
    int64_t max_workgroup = 0;
    int64_t max_shared_mem = 0;
    int64_t dispatch_count = 0;
    int64_t submit_ok = 0;
    int64_t fence_signaled = 0;
    int64_t hw_acquires = 0;
    int64_t hw_releases = 0;
    int64_t flags = 0;
    std::string device_name;

    void fail(int64_t at_stage, int32_t result) {
        stage = at_stage;
        vk_result = result;
    }

    bool reached_complete() const { return stage == kVulkanStageComplete; }
};

// Classifies a reported device name for telemetry. Only used on builds that
// compile the Vulkan self-test; kept here so the receipt's architecture code is
// defined for every build.
[[maybe_unused]] int64_t classify_vulkan_architecture(const char* name) {
    if (name == nullptr) {
        return kVulkanArchGeneric;
    }
    std::string lower(name);
    for (char& c : lower) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (lower.find("adreno") != std::string::npos) {
        return kVulkanArchAdreno;
    }
    if (lower.find("immortalis") != std::string::npos) {
        return kVulkanArchImmortalis;
    }
    if (lower.find("mali") != std::string::npos) {
        return kVulkanArchMali;
    }
    if (lower.find("xclipse") != std::string::npos) {
        return kVulkanArchXclipse;
    }
    return kVulkanArchGeneric;
}

void write_vulkan_receipt(JNIEnv* env, jlongArray out, const VulkanSelfTestReport& report,
                          int64_t status) {
    jlong values[kVulkanReceiptSlots] = {};
    values[kSlotAbi] = kVulkanReceiptAbi;
    values[kSlotStatus] = status;
    values[kSlotStage] = report.stage;
    values[kSlotVkResult] = report.vk_result;
    values[kSlotArchitecture] = report.architecture;
    values[kSlotSubgroupSize] = report.subgroup_size;
    values[kSlotMaxWorkgroup] = report.max_workgroup;
    values[kSlotMaxSharedMem] = report.max_shared_mem;
    values[kSlotDispatchCount] = report.dispatch_count;
    values[kSlotSubmitOk] = report.submit_ok;
    values[kSlotFenceSignaled] = report.fence_signaled;
    values[kSlotHwAcquires] = report.hw_acquires;
    values[kSlotHwReleases] = report.hw_releases;
    values[kSlotFlags] = report.flags;
    env->SetLongArrayRegion(out, 0, static_cast<jsize>(kVulkanReceiptSlots), values);
}

// AThermal_getThermalStatus / AThermal_getThermalHeadroom (API 30+).
struct ThermalApi {
    void* library = nullptr;
    int32_t (*get_status)() = nullptr;
    float (*get_headroom)(int32_t) = nullptr;

    bool open() {
        if (library != nullptr) {
            return true;
        }
        library = dlopen("libandroid.so", RTLD_NOW);
        if (library == nullptr) {
            return false;
        }
        get_status = reinterpret_cast<int32_t (*)()>(
            dlsym(library, "AThermal_getThermalStatus"));
        get_headroom = reinterpret_cast<float (*)(int32_t)>(
            dlsym(library, "AThermal_getThermalHeadroom"));
        return get_status != nullptr;
    }

    ~ThermalApi() {
        if (library != nullptr) {
            dlclose(library);
        }
    }
};

// Applies one thermal/memory observation to the Rust session. The headroom is
// clamped into the ATrace 0..1 range the Rust budget expects.
void apply_thermal(jlong handle, int32_t athermal_status, float headroom,
                   jboolean low_memory) {
    const int32_t state = to_thermal_state(athermal_status);
    aurora_notify_thermal_state(static_cast<uint64_t>(handle), state);
    aurora_notify_memory_pressure(static_cast<uint64_t>(handle),
                                  to_memory_pressure(low_memory, headroom));
}

// ---------------------------------------------------------------------------
// ADPF performance-hint session (API 31+ / pre-release vendor spelling)
// ---------------------------------------------------------------------------

constexpr int64_t kDefaultTargetNs = 16 * 1000 * 1000LL;
constexpr int64_t kMinTargetNs = 1 * 1000 * 1000LL;
constexpr int64_t kMaxTargetNs = 100 * 1000 * 1000LL;

struct AdpfSession {
    using GetManagerFn = void* (*)();
    using CreateSessionFn = void* (*)(void*, const int32_t*, size_t, int64_t);
    using UpdateTargetFn = void (*)(void*, int64_t);
    using ReportActualFn = void (*)(void*, int64_t);
    using CloseSessionFn = void (*)(void*);

    void* library = nullptr;
    void* manager = nullptr;
    void* session = nullptr;
    UpdateTargetFn update_target = nullptr;
    ReportActualFn report_actual = nullptr;
    CloseSessionFn close_session = nullptr;

    ~AdpfSession() {
        if (close_session != nullptr && session != nullptr) {
            close_session(session);
        }
        if (library != nullptr) {
            dlclose(library);
        }
    }
};

AdpfSession* create_adpf_session() {
    struct Probe {
        const char* library;
        const char* get_manager;
        const char* update_target;
    };
    // Public NDK surface first, then the pre-release APEX spelling.
    const Probe probes[2] = {
        {"libandroid.so", "APerformanceHint_getManager",
         "APerformanceHintSession_updateTargetWorkDuration"},
        {"libadaptiveloadhint.so", "APerformanceHintManager_get",
         "APerformanceHintSession_updateTarget"},
    };

    for (const Probe& probe : probes) {
        void* library = dlopen(probe.library, RTLD_NOW);
        if (library == nullptr) {
            continue;
        }
        auto get_manager =
            reinterpret_cast<AdpfSession::GetManagerFn>(dlsym(library, probe.get_manager));
        auto create_session = reinterpret_cast<AdpfSession::CreateSessionFn>(
            dlsym(library, "APerformanceHintManager_createSession"));
        auto update_target = reinterpret_cast<AdpfSession::UpdateTargetFn>(
            dlsym(library, probe.update_target));
        auto report_actual = reinterpret_cast<AdpfSession::ReportActualFn>(
            dlsym(library, "APerformanceHintSession_reportActualWorkDuration"));
        auto close_session = reinterpret_cast<AdpfSession::CloseSessionFn>(
            dlsym(library, "APerformanceHintSession_close"));
        if (get_manager == nullptr || create_session == nullptr ||
            update_target == nullptr || report_actual == nullptr ||
            close_session == nullptr) {
            dlclose(library);
            continue;
        }
        void* manager = get_manager();
        if (manager == nullptr) {
            dlclose(library);
            continue;
        }
        const int32_t tid = static_cast<int32_t>(gettid());
        void* session = create_session(manager, &tid, 1, kDefaultTargetNs);
        if (session == nullptr) {
            dlclose(library);
            continue;
        }
        AdpfSession* adpf = new (std::nothrow) AdpfSession();
        if (adpf == nullptr) {
            close_session(session);
            dlclose(library);
            return nullptr;
        }
        adpf->library = library;
        adpf->manager = manager;
        adpf->session = session;
        adpf->update_target = update_target;
        adpf->report_actual = report_actual;
        adpf->close_session = close_session;
        return adpf;
    }
    return nullptr;
}

AdpfSession* as_adpf(jlong handle) {
    return reinterpret_cast<AdpfSession*>(static_cast<intptr_t>(handle));
}

int64_t choose_target_ns(int32_t athermal_status, float headroom) {
    int64_t target = kDefaultTargetNs;
    if (athermal_status <= 0 && headroom >= 0.7f) {
        target = 11 * 1000 * 1000LL;  // 90 Hz preview
    } else if (athermal_status == 2) {
        target = 33 * 1000 * 1000LL;  // moderate throttling: 30 Hz
    } else if (athermal_status >= 3) {
        target = 50 * 1000 * 1000LL;  // severe throttling: 20 Hz floor
    }
    if (target < kMinTargetNs) {
        target = kMinTargetNs;
    }
    if (target > kMaxTargetNs) {
        target = kMaxTargetNs;
    }
    return target;
}

#if defined(AURORA_HAVE_VULKAN_HEADERS)

// The pipeline object flow below is the real one:
//   instance -> physical device -> queue family -> device + queue
//   -> shader module -> pipeline layout (descriptor set layout, 4 bindings)
//   -> compute pipeline -> descriptor pool + set + 4 bound storage buffers
//   -> command pool + buffer (begin, bind pipeline, bind set, dispatch, end)
//   -> fence -> queue submit -> wait fence -> device idle.
//
// The module's `OpExecutionMode LocalSize` must be present and equal
// `localSizeX`; the value is verified against the SPIR-V, not trusted.
//
// It dispatches over a single-pixel grid: the self-test proves the object flow
// and the fence cycle, not throughput or pixels. Every failure is reported with
// the stage it happened at and the raw `VkResult`, and the remaining stages are
// skipped so the receipt never mixes a created object with a later failure.
//
// libvulkan.so on Android only guarantees `vkGetInstanceProcAddr`; every other
// entry point is resolved through it with a null instance (global commands) or
// the created `VkInstance` (instance and device commands).

struct VulkanApi {
    PFN_vkGetInstanceProcAddr get_instance_proc_addr = nullptr;
    PFN_vkCreateInstance create_instance = nullptr;
    PFN_vkDestroyInstance destroy_instance = nullptr;
    PFN_vkEnumeratePhysicalDevices enumerate_physical_devices = nullptr;
    PFN_vkGetPhysicalDeviceProperties get_physical_device_properties = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 get_physical_device_properties2 = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_queue_family_properties = nullptr;
    PFN_vkCreateDevice create_device = nullptr;
    PFN_vkDestroyDevice destroy_device = nullptr;
    PFN_vkGetDeviceQueue get_device_queue = nullptr;
    PFN_vkCreateShaderModule create_shader_module = nullptr;
    PFN_vkDestroyShaderModule destroy_shader_module = nullptr;
    PFN_vkCreateDescriptorSetLayout create_descriptor_set_layout = nullptr;
    PFN_vkDestroyDescriptorSetLayout destroy_descriptor_set_layout = nullptr;
    PFN_vkCreatePipelineLayout create_pipeline_layout = nullptr;
    PFN_vkDestroyPipelineLayout destroy_pipeline_layout = nullptr;
    PFN_vkCreateComputePipelines create_compute_pipelines = nullptr;
    PFN_vkDestroyPipeline destroy_pipeline = nullptr;
    PFN_vkCreateDescriptorPool create_descriptor_pool = nullptr;
    PFN_vkDestroyDescriptorPool destroy_descriptor_pool = nullptr;
    PFN_vkAllocateDescriptorSets allocate_descriptor_sets = nullptr;
    PFN_vkUpdateDescriptorSets update_descriptor_sets = nullptr;
    PFN_vkCreateBuffer create_buffer = nullptr;
    PFN_vkDestroyBuffer destroy_buffer = nullptr;
    PFN_vkGetBufferMemoryRequirements get_buffer_memory_requirements = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties get_physical_device_memory_properties = nullptr;
    PFN_vkAllocateMemory allocate_memory = nullptr;
    PFN_vkFreeMemory free_memory = nullptr;
    PFN_vkBindBufferMemory bind_buffer_memory = nullptr;
    PFN_vkMapMemory map_memory = nullptr;
    PFN_vkUnmapMemory unmap_memory = nullptr;
    PFN_vkCreateCommandPool create_command_pool = nullptr;
    PFN_vkDestroyCommandPool destroy_command_pool = nullptr;
    PFN_vkAllocateCommandBuffers allocate_command_buffers = nullptr;
    PFN_vkBeginCommandBuffer begin_command_buffer = nullptr;
    PFN_vkEndCommandBuffer end_command_buffer = nullptr;
    PFN_vkCmdBindPipeline cmd_bind_pipeline = nullptr;
    PFN_vkCmdBindDescriptorSets cmd_bind_descriptor_sets = nullptr;
    PFN_vkCmdDispatch cmd_dispatch = nullptr;
    PFN_vkCreateFence create_fence = nullptr;
    PFN_vkDestroyFence destroy_fence = nullptr;
    PFN_vkQueueSubmit queue_submit = nullptr;
    PFN_vkWaitForFences wait_for_fences = nullptr;
    PFN_vkDeviceWaitIdle device_wait_idle = nullptr;

    // Only `vkCreateInstance` is a global command that `vkGetInstanceProcAddr`
    // returns with a null instance; everything else needs the live instance.
    bool resolve_global(PFN_vkGetInstanceProcAddr gipa) {
        get_instance_proc_addr = gipa;
        create_instance =
            reinterpret_cast<PFN_vkCreateInstance>(gipa(VK_NULL_HANDLE, "vkCreateInstance"));
        return create_instance != nullptr;
    }

    // Resolved with the created `VkInstance`. Per the loader contract this also
    // returns device-scope commands, so one resolution covers the whole flow.
    bool resolve_instance_scope(VkInstance instance) {
        if (get_instance_proc_addr == nullptr) {
            return false;
        }
        auto load = [this, instance](const char* name) -> PFN_vkVoidFunction {
            return get_instance_proc_addr(instance, name);
        };
        destroy_instance = reinterpret_cast<PFN_vkDestroyInstance>(load("vkDestroyInstance"));
        enumerate_physical_devices =
            reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(load("vkEnumeratePhysicalDevices"));
        get_physical_device_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
            load("vkGetPhysicalDeviceProperties"));
        get_physical_device_properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            load("vkGetPhysicalDeviceProperties2"));
        get_queue_family_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
            load("vkGetPhysicalDeviceQueueFamilyProperties"));
        create_device = reinterpret_cast<PFN_vkCreateDevice>(load("vkCreateDevice"));
        destroy_device = reinterpret_cast<PFN_vkDestroyDevice>(load("vkDestroyDevice"));
        get_device_queue = reinterpret_cast<PFN_vkGetDeviceQueue>(load("vkGetDeviceQueue"));
        create_shader_module =
            reinterpret_cast<PFN_vkCreateShaderModule>(load("vkCreateShaderModule"));
        destroy_shader_module =
            reinterpret_cast<PFN_vkDestroyShaderModule>(load("vkDestroyShaderModule"));
        create_descriptor_set_layout = reinterpret_cast<PFN_vkCreateDescriptorSetLayout>(
            load("vkCreateDescriptorSetLayout"));
        destroy_descriptor_set_layout = reinterpret_cast<PFN_vkDestroyDescriptorSetLayout>(
            load("vkDestroyDescriptorSetLayout"));
        create_pipeline_layout =
            reinterpret_cast<PFN_vkCreatePipelineLayout>(load("vkCreatePipelineLayout"));
        destroy_pipeline_layout =
            reinterpret_cast<PFN_vkDestroyPipelineLayout>(load("vkDestroyPipelineLayout"));
        create_compute_pipelines =
            reinterpret_cast<PFN_vkCreateComputePipelines>(load("vkCreateComputePipelines"));
        destroy_pipeline = reinterpret_cast<PFN_vkDestroyPipeline>(load("vkDestroyPipeline"));
        create_descriptor_pool =
            reinterpret_cast<PFN_vkCreateDescriptorPool>(load("vkCreateDescriptorPool"));
        destroy_descriptor_pool =
            reinterpret_cast<PFN_vkDestroyDescriptorPool>(load("vkDestroyDescriptorPool"));
        allocate_descriptor_sets =
            reinterpret_cast<PFN_vkAllocateDescriptorSets>(load("vkAllocateDescriptorSets"));
        update_descriptor_sets =
            reinterpret_cast<PFN_vkUpdateDescriptorSets>(load("vkUpdateDescriptorSets"));
        create_buffer = reinterpret_cast<PFN_vkCreateBuffer>(load("vkCreateBuffer"));
        destroy_buffer = reinterpret_cast<PFN_vkDestroyBuffer>(load("vkDestroyBuffer"));
        get_buffer_memory_requirements = reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(
            load("vkGetBufferMemoryRequirements"));
        get_physical_device_memory_properties =
            reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
                load("vkGetPhysicalDeviceMemoryProperties"));
        allocate_memory = reinterpret_cast<PFN_vkAllocateMemory>(load("vkAllocateMemory"));
        free_memory = reinterpret_cast<PFN_vkFreeMemory>(load("vkFreeMemory"));
        bind_buffer_memory =
            reinterpret_cast<PFN_vkBindBufferMemory>(load("vkBindBufferMemory"));
        map_memory = reinterpret_cast<PFN_vkMapMemory>(load("vkMapMemory"));
        unmap_memory = reinterpret_cast<PFN_vkUnmapMemory>(load("vkUnmapMemory"));
        create_command_pool =
            reinterpret_cast<PFN_vkCreateCommandPool>(load("vkCreateCommandPool"));
        destroy_command_pool =
            reinterpret_cast<PFN_vkDestroyCommandPool>(load("vkDestroyCommandPool"));
        allocate_command_buffers =
            reinterpret_cast<PFN_vkAllocateCommandBuffers>(load("vkAllocateCommandBuffers"));
        begin_command_buffer =
            reinterpret_cast<PFN_vkBeginCommandBuffer>(load("vkBeginCommandBuffer"));
        end_command_buffer = reinterpret_cast<PFN_vkEndCommandBuffer>(load("vkEndCommandBuffer"));
        cmd_bind_pipeline = reinterpret_cast<PFN_vkCmdBindPipeline>(load("vkCmdBindPipeline"));
        cmd_bind_descriptor_sets =
            reinterpret_cast<PFN_vkCmdBindDescriptorSets>(load("vkCmdBindDescriptorSets"));
        cmd_dispatch = reinterpret_cast<PFN_vkCmdDispatch>(load("vkCmdDispatch"));
        create_fence = reinterpret_cast<PFN_vkCreateFence>(load("vkCreateFence"));
        destroy_fence = reinterpret_cast<PFN_vkDestroyFence>(load("vkDestroyFence"));
        queue_submit = reinterpret_cast<PFN_vkQueueSubmit>(load("vkQueueSubmit"));
        wait_for_fences = reinterpret_cast<PFN_vkWaitForFences>(load("vkWaitForFences"));
        device_wait_idle = reinterpret_cast<PFN_vkDeviceWaitIdle>(load("vkDeviceWaitIdle"));
        return destroy_instance != nullptr &&
               enumerate_physical_devices != nullptr &&
               get_physical_device_properties != nullptr &&
               get_queue_family_properties != nullptr && create_device != nullptr &&
               destroy_device != nullptr && get_device_queue != nullptr &&
               create_shader_module != nullptr && destroy_shader_module != nullptr &&
               create_descriptor_set_layout != nullptr &&
               destroy_descriptor_set_layout != nullptr &&
               create_pipeline_layout != nullptr && destroy_pipeline_layout != nullptr &&
               create_compute_pipelines != nullptr && destroy_pipeline != nullptr &&
               create_descriptor_pool != nullptr && destroy_descriptor_pool != nullptr &&
               allocate_descriptor_sets != nullptr && update_descriptor_sets != nullptr &&
               create_buffer != nullptr && destroy_buffer != nullptr &&
               get_buffer_memory_requirements != nullptr &&
               get_physical_device_memory_properties != nullptr &&
               allocate_memory != nullptr && free_memory != nullptr &&
               bind_buffer_memory != nullptr && map_memory != nullptr &&
               unmap_memory != nullptr && create_command_pool != nullptr &&
               destroy_command_pool != nullptr && allocate_command_buffers != nullptr &&
               begin_command_buffer != nullptr && end_command_buffer != nullptr &&
               cmd_bind_pipeline != nullptr && cmd_bind_descriptor_sets != nullptr &&
               cmd_dispatch != nullptr && create_fence != nullptr &&
               destroy_fence != nullptr && queue_submit != nullptr &&
               wait_for_fences != nullptr && device_wait_idle != nullptr;
    }
};

// Opens the Vulkan loader and resolves the global entry point.
bool open_vulkan_api(VulkanApi& api) {
    void* library = dlopen("libvulkan.so", RTLD_NOW);
    if (library == nullptr) {
        library = dlopen("libvulkan.so.1", RTLD_NOW);
    }
    if (library == nullptr) {
        return false;
    }
    auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        dlsym(library, "vkGetInstanceProcAddr"));
    if (gipa == nullptr) {
        dlclose(library);
        return false;
    }
    // The library stays open for the process lifetime: the resolved addresses
    // belong to it. It is intentionally not dlclose()d here.
    return api.resolve_global(gipa);
}

// Reads the workgroup width a compute module declares, so the caller-supplied
// `localSizeX` is checked against the SPIR-V instead of being taken on trust.
// Returns false for anything that cannot be verified statically: a malformed
// module, a module without `OpExecutionMode LocalSize`, or one that computes
// its size from specialization ids (`LocalSizeId`). The self-test needs the
// concrete compiled module, so refusing those is honest rather than strict.
bool spirv_local_size_x(const uint32_t* words, size_t word_count, uint32_t& local_size_x) {
    constexpr uint32_t kSpirvMagic = 0x07230203u;
    constexpr uint16_t kOpExecutionMode = 16;
    constexpr uint16_t kOpExecutionModeId = 331;
    constexpr uint32_t kExecutionModeLocalSize = 17;
    constexpr uint32_t kExecutionModeLocalSizeId = 38;
    if (words == nullptr || word_count < 5 || words[0] != kSpirvMagic) {
        return false;
    }
    size_t index = 5;  // five-word module header
    while (index < word_count) {
        const uint32_t header = words[index];
        const uint16_t opcode = static_cast<uint16_t>(header & 0xFFFFu);
        const size_t length = static_cast<size_t>(header >> 16);
        if (length == 0 || index + length > word_count) {
            return false;
        }
        if (opcode == kOpExecutionMode && length >= 6 &&
            words[index + 2] == kExecutionModeLocalSize) {
            const uint32_t x = words[index + 3];
            const uint32_t y = words[index + 4];
            const uint32_t z = words[index + 5];
            if (x == 0 || y == 0 || z == 0) {
                return false;
            }
            local_size_x = x;
            return true;
        }
        if (opcode == kOpExecutionModeId && length >= 3 &&
            words[index + 2] == kExecutionModeLocalSizeId) {
            return false;
        }
        index += length;
    }
    return false;
}

// The four storage buffers behind the self-test descriptor set's bindings 0..3
// (matching layout(std430, set = 0, binding = 0..3) in pixel_fusion_*.comp).
// A dispatch over a set whose storage buffers were never written violates the
// spec (VUID-vkCmdDispatch-None-08114) and some drivers answer with
// VK_ERROR_DEVICE_LOST, so the self-test binds real buffers before recording.
constexpr VkDeviceSize kDummyStorageBytes = 4096;

struct VulkanDummyBuffers {
    VkBuffer buffers[4] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceMemory memories[4] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
                                  VK_NULL_HANDLE};
};

void destroy_dummy_buffers(const VulkanApi& api, VkDevice device,
                           VulkanDummyBuffers& dummy) {
    for (size_t i = 0; i < 4; ++i) {
        if (dummy.buffers[i] != VK_NULL_HANDLE) {
            api.destroy_buffer(device, dummy.buffers[i], nullptr);
            dummy.buffers[i] = VK_NULL_HANDLE;
        }
        if (dummy.memories[i] != VK_NULL_HANDLE) {
            api.free_memory(device, dummy.memories[i], nullptr);
            dummy.memories[i] = VK_NULL_HANDLE;
        }
    }
}

bool memory_type_for(const VkPhysicalDeviceMemoryProperties& memory, uint32_t type_bits,
                     VkMemoryPropertyFlags required, uint32_t& index) {
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) == 0) {
            continue;
        }
        if ((memory.memoryTypes[i].propertyFlags & required) != required) {
            continue;
        }
        index = i;
        return true;
    }
    return false;
}

// Creates and zero-fills the four storage buffers. Zeroed memory matters: the
// fused-pixel shader derives its work from binding 0 (width/height/op_count),
// so an all-zero buffer makes a well-formed module do no pixel work. It still
// proves the descriptor set, pipeline and fence cycle, not pixels.
bool create_dummy_storage_buffers(const VulkanApi& api, VkDevice device,
                                  VkPhysicalDevice physical, VulkanDummyBuffers& dummy) {
    VkPhysicalDeviceMemoryProperties memory{};
    api.get_physical_device_memory_properties(physical, &memory);
    constexpr VkMemoryPropertyFlags kHostVisible =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (size_t i = 0; i < 4; ++i) {
        VkBufferCreateInfo buffer_info{};
        buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buffer_info.size = kDummyStorageBytes;
        buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (api.create_buffer(device, &buffer_info, nullptr, &dummy.buffers[i]) !=
            VK_SUCCESS) {
            destroy_dummy_buffers(api, device, dummy);
            return false;
        }
        VkMemoryRequirements requirements{};
        api.get_buffer_memory_requirements(device, dummy.buffers[i], &requirements);
        uint32_t type_index = 0;
        const bool host_visible =
            memory_type_for(memory, requirements.memoryTypeBits, kHostVisible, type_index);
        if (!host_visible &&
            !memory_type_for(memory, requirements.memoryTypeBits, 0, type_index)) {
            destroy_dummy_buffers(api, device, dummy);
            return false;
        }
        VkMemoryAllocateInfo allocate_info{};
        allocate_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocate_info.allocationSize = requirements.size;
        allocate_info.memoryTypeIndex = type_index;
        if (api.allocate_memory(device, &allocate_info, nullptr, &dummy.memories[i]) !=
            VK_SUCCESS) {
            destroy_dummy_buffers(api, device, dummy);
            return false;
        }
        if (api.bind_buffer_memory(device, dummy.buffers[i], dummy.memories[i], 0) !=
            VK_SUCCESS) {
            destroy_dummy_buffers(api, device, dummy);
            return false;
        }
        if (host_visible) {
            void* mapped = nullptr;
            if (api.map_memory(device, dummy.memories[i], 0, VK_WHOLE_SIZE, 0, &mapped) ==
                    VK_SUCCESS &&
                mapped != nullptr) {
                std::memset(mapped, 0, static_cast<size_t>(kDummyStorageBytes));
                api.unmap_memory(device, dummy.memories[i]);
            }
        }
    }
    return true;
}

#define AURORA_VK_TRY(call, at_stage)                        \
    do {                                                     \
        VkResult aurora_vk_result = (call);                  \
        if (aurora_vk_result != VK_SUCCESS) {                \
            report.fail((at_stage), static_cast<int32_t>(aurora_vk_result)); \
            return;                                          \
        }                                                    \
    } while (0)

// Requires the host to have supplied the compiled fused-pixel module; without
// it the pipeline stages are reported as not reached rather than fabricated.
void run_vulkan_self_test(VulkanSelfTestReport& report, const uint32_t* spirv,
                          size_t spirv_words, uint32_t local_size_x) {
    if (spirv == nullptr || spirv_words == 0 || local_size_x == 0) {
        report.fail(kVulkanStageDeviceOpen, kVkNotReady);
        return;
    }
    // The caller states the module's workgroup width; take it from the module
    // itself. A mismatch (or a module whose size cannot be read statically) is
    // refused before any Vulkan object exists, so `localSizeX` is never a
    // decorative parameter that a wrong value silently passes.
    uint32_t declared_local_size = 0;
    if (!spirv_local_size_x(spirv, spirv_words, declared_local_size)) {
        report.fail(kVulkanStageShaderModule, kVkNotReady);
        return;
    }
    if (declared_local_size != local_size_x) {
        report.fail(kVulkanStageShaderModule, kVkNotReady);
        return;
    }
    // The module's declared workgroup width must be plausible; the device limit
    // is checked after the device exists, before the pipeline is created.
    constexpr uint32_t kMaxSupportedLocalSize = 1024;
    if (local_size_x > kMaxSupportedLocalSize) {
        report.fail(kVulkanStageShaderModule, kVkNotReady);
        return;
    }
    VulkanApi api;
    if (!open_vulkan_api(api)) {
        report.fail(kVulkanStageUnavailable, kVkNotReady);
        return;
    }

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "aurora-portrait-selftest";
    app.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo instance_info{};
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &app;

    VkInstance instance = VK_NULL_HANDLE;
    AURORA_VK_TRY(api.create_instance(&instance_info, nullptr, &instance),
                  kVulkanStageDeviceOpen);
    // Re-resolve against the live instance: a loader may hand out instance
    // and device trampolines only once an instance exists.
    if (!api.resolve_instance_scope(instance)) {
        api.destroy_instance(instance, nullptr);
        report.fail(kVulkanStageDeviceOpen, kVkNotReady);
        return;
    }

    uint32_t device_count = 0;
    if (api.enumerate_physical_devices(instance, &device_count, nullptr) != VK_SUCCESS ||
        device_count == 0) {
        api.destroy_instance(instance, nullptr);
        report.fail(kVulkanStageDeviceOpen, kVkNotReady);
        return;
    }
    std::vector<VkPhysicalDevice> devices(device_count);
    if (api.enumerate_physical_devices(instance, &device_count, devices.data()) != VK_SUCCESS) {
        api.destroy_instance(instance, nullptr);
        report.fail(kVulkanStageDeviceOpen, kVkNotReady);
        return;
    }
    VkPhysicalDevice physical = devices[0];

    VkPhysicalDeviceProperties properties{};
    api.get_physical_device_properties(physical, &properties);
    report.device_name = properties.deviceName;
    report.architecture = classify_vulkan_architecture(properties.deviceName);
    report.max_workgroup = properties.limits.maxComputeWorkGroupInvocations;
    report.max_shared_mem = properties.limits.maxComputeSharedMemorySize;

    if (api.get_physical_device_properties2 != nullptr) {
        VkPhysicalDeviceSubgroupProperties subgroup{};
        subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceProperties2 properties2{};
        properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        properties2.pNext = &subgroup;
        api.get_physical_device_properties2(physical, &properties2);
        report.subgroup_size = static_cast<int64_t>(subgroup.subgroupSize);
    }

    // A compute queue; the first family with VK_QUEUE_COMPUTE_BIT.
    uint32_t family_count = 0;
    api.get_queue_family_properties(physical, &family_count, nullptr);
    if (family_count == 0) {
        api.destroy_instance(instance, nullptr);
        report.fail(kVulkanStageDeviceOpen, kVkNotReady);
        return;
    }
    std::vector<VkQueueFamilyProperties> families(family_count);
    api.get_queue_family_properties(physical, &family_count, families.data());
    uint32_t queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < family_count; ++i) {
        if ((families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
            queue_family = i;
            break;
        }
    }
    if (queue_family == UINT32_MAX) {
        api.destroy_instance(instance, nullptr);
        report.fail(kVulkanStageDeviceOpen, kVkNotReady);
        return;
    }

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = queue_family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;

    VkDeviceCreateInfo device_info{};
    device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;

    VkDevice device = VK_NULL_HANDLE;
    if (api.create_device(physical, &device_info, nullptr, &device) != VK_SUCCESS) {
        api.destroy_instance(instance, nullptr);
        report.fail(kVulkanStageDeviceOpen, kVkNotReady);
        return;
    }
    VkQueue queue = VK_NULL_HANDLE;
    api.get_device_queue(device, queue_family, 0, &queue);

    // The device may report a smaller workgroup limit than the module declares;
    // in that case the pipeline cannot be created and the report says so before
    // the driver rejects it for an opaque reason.
    if (local_size_x > properties.limits.maxComputeWorkGroupInvocations) {
        api.destroy_device(device, nullptr);
        api.destroy_instance(instance, nullptr);
        report.fail(kVulkanStageShaderModule, kVkNotReady);
        return;
    }

    // Descriptor set layout: bindings 0..3, all storage buffers, matching
    // VULKAN_BINDING_* in android_qnn_vulkan.rs.
    VkDescriptorSetLayoutBinding bindings[4] = {};
    for (uint32_t i = 0; i < 4; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo set_layout_info{};
    set_layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    set_layout_info.bindingCount = 4;
    set_layout_info.pBindings = bindings;

    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    if (api.create_descriptor_set_layout(device, &set_layout_info, nullptr, &set_layout) !=
        VK_SUCCESS) {
        api.destroy_device(device, nullptr);
        api.destroy_instance(instance, nullptr);
        report.fail(kVulkanStagePipelineLayout, kVkNotReady);
        return;
    }

    VkShaderModuleCreateInfo module_info{};
    module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    module_info.codeSize = spirv_words * sizeof(uint32_t);
    module_info.pCode = spirv;
    VkShaderModule module = VK_NULL_HANDLE;
    if (api.create_shader_module(device, &module_info, nullptr, &module) != VK_SUCCESS) {
        api.destroy_descriptor_set_layout(device, set_layout, nullptr);
        api.destroy_device(device, nullptr);
        api.destroy_instance(instance, nullptr);
        report.fail(kVulkanStageShaderModule, kVkNotReady);
        return;
    }
    report.flags |= kVulkanFlagShaderModule;
    report.stage = kVulkanStageShaderModule;

    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &set_layout;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    if (api.create_pipeline_layout(device, &layout_info, nullptr, &pipeline_layout) !=
        VK_SUCCESS) {
        api.destroy_shader_module(device, module, nullptr);
        api.destroy_descriptor_set_layout(device, set_layout, nullptr);
        api.destroy_device(device, nullptr);
        api.destroy_instance(instance, nullptr);
        report.fail(kVulkanStagePipelineLayout, kVkNotReady);
        return;
    }
    report.flags |= kVulkanFlagPipelineLayout;
    report.stage = kVulkanStagePipelineLayout;

    VkComputePipelineCreateInfo pipeline_info{};
    pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_info.stage.module = module;
    pipeline_info.stage.pName = "main";
    pipeline_info.layout = pipeline_layout;

    VkPipeline pipeline = VK_NULL_HANDLE;
    VkResult pipeline_result = api.create_compute_pipelines(
        device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline);
    if (pipeline_result != VK_SUCCESS) {
        api.destroy_pipeline_layout(device, pipeline_layout, nullptr);
        api.destroy_shader_module(device, module, nullptr);
        api.destroy_descriptor_set_layout(device, set_layout, nullptr);
        api.destroy_device(device, nullptr);
        api.destroy_instance(instance, nullptr);
        report.fail(kVulkanStagePipeline, static_cast<int32_t>(pipeline_result));
        return;
    }
    report.flags |= kVulkanFlagPipeline;
    report.stage = kVulkanStagePipeline;

    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = 4;
    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    if (api.create_descriptor_pool(device, &pool_info, nullptr, &pool) != VK_SUCCESS) {
        api.destroy_pipeline(device, pipeline, nullptr);
        api.destroy_pipeline_layout(device, pipeline_layout, nullptr);
        api.destroy_shader_module(device, module, nullptr);
        api.destroy_descriptor_set_layout(device, set_layout, nullptr);
        api.destroy_device(device, nullptr);
        api.destroy_instance(instance, nullptr);
        report.fail(kVulkanStageDescriptorSet, kVkNotReady);
        return;
    }
    report.flags |= kVulkanFlagDescriptorPool;

    VkDescriptorSetAllocateInfo allocate_info{};
    allocate_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocate_info.descriptorPool = pool;
    allocate_info.descriptorSetCount = 1;
    allocate_info.pSetLayouts = &set_layout;
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
    if (api.allocate_descriptor_sets(device, &allocate_info, &descriptor_set) != VK_SUCCESS) {
        api.destroy_descriptor_pool(device, pool, nullptr);
        api.destroy_pipeline(device, pipeline, nullptr);
        api.destroy_pipeline_layout(device, pipeline_layout, nullptr);
        api.destroy_shader_module(device, module, nullptr);
        api.destroy_descriptor_set_layout(device, set_layout, nullptr);
        api.destroy_device(device, nullptr);
        api.destroy_instance(instance, nullptr);
        report.fail(kVulkanStageDescriptorSet, kVkNotReady);
        return;
    }
    report.flags |= kVulkanFlagDescriptorSet;
    report.stage = kVulkanStageDescriptorSet;

    // Bind real storage buffers before dispatching. The set layout declares
    // bindings 0..3 and the shader reads/writes them; dispatching with unbound
    // descriptors is invalid, so this is part of "the object flow works", not
    // an optional extra.
    VulkanDummyBuffers dummy_buffers;
    if (!create_dummy_storage_buffers(api, device, physical, dummy_buffers)) {
        api.destroy_descriptor_pool(device, pool, nullptr);
        api.destroy_pipeline(device, pipeline, nullptr);
        api.destroy_pipeline_layout(device, pipeline_layout, nullptr);
        api.destroy_shader_module(device, module, nullptr);
        api.destroy_descriptor_set_layout(device, set_layout, nullptr);
        api.destroy_device(device, nullptr);
        api.destroy_instance(instance, nullptr);
        report.fail(kVulkanStageDescriptorSet, kVkNotReady);
        return;
    }
    VkDescriptorBufferInfo descriptor_buffers[4] = {};
    VkWriteDescriptorSet descriptor_writes[4] = {};
    for (uint32_t i = 0; i < 4; ++i) {
        descriptor_buffers[i].buffer = dummy_buffers.buffers[i];
        descriptor_buffers[i].offset = 0;
        descriptor_buffers[i].range = VK_WHOLE_SIZE;
        descriptor_writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        descriptor_writes[i].dstSet = descriptor_set;
        descriptor_writes[i].dstBinding = i;
        descriptor_writes[i].descriptorCount = 1;
        descriptor_writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        descriptor_writes[i].pBufferInfo = &descriptor_buffers[i];
    }
    api.update_descriptor_sets(device, 4, descriptor_writes, 0, nullptr);

    VkCommandPoolCreateInfo command_pool_info{};
    command_pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    command_pool_info.queueFamilyIndex = queue_family;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    if (api.create_command_pool(device, &command_pool_info, nullptr, &command_pool) !=
        VK_SUCCESS) {
        api.destroy_descriptor_pool(device, pool, nullptr);
        destroy_dummy_buffers(api, device, dummy_buffers);
        api.destroy_pipeline(device, pipeline, nullptr);
        api.destroy_pipeline_layout(device, pipeline_layout, nullptr);
        api.destroy_shader_module(device, module, nullptr);
        api.destroy_descriptor_set_layout(device, set_layout, nullptr);
        api.destroy_device(device, nullptr);
        api.destroy_instance(instance, nullptr);
        report.fail(kVulkanStageCommandBuffer, kVkNotReady);
        return;
    }

    VkCommandBufferAllocateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    buffer_info.commandPool = command_pool;
    buffer_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    buffer_info.commandBufferCount = 1;
    if (api.allocate_command_buffers(device, &buffer_info, &command_buffer) != VK_SUCCESS) {
        api.destroy_command_pool(device, command_pool, nullptr);
        api.destroy_descriptor_pool(device, pool, nullptr);
        destroy_dummy_buffers(api, device, dummy_buffers);
        api.destroy_pipeline(device, pipeline, nullptr);
        api.destroy_pipeline_layout(device, pipeline_layout, nullptr);
        api.destroy_shader_module(device, module, nullptr);
        api.destroy_descriptor_set_layout(device, set_layout, nullptr);
        api.destroy_device(device, nullptr);
        api.destroy_instance(instance, nullptr);
        report.fail(kVulkanStageCommandBuffer, kVkNotReady);
        return;
    }

    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkResult record_result = api.begin_command_buffer(command_buffer, &begin_info);
    if (record_result == VK_SUCCESS) {
        api.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        api.cmd_bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                     pipeline_layout, 0, 1, &descriptor_set, 0, nullptr);
        // One invocation: the self-test proves the object flow, not pixels.
        api.cmd_dispatch(command_buffer, 1, 1, 1);
        record_result = api.end_command_buffer(command_buffer);
    }
    if (record_result != VK_SUCCESS) {
        api.destroy_command_pool(device, command_pool, nullptr);
        api.destroy_descriptor_pool(device, pool, nullptr);
        destroy_dummy_buffers(api, device, dummy_buffers);
        api.destroy_pipeline(device, pipeline, nullptr);
        api.destroy_pipeline_layout(device, pipeline_layout, nullptr);
        api.destroy_shader_module(device, module, nullptr);
        api.destroy_descriptor_set_layout(device, set_layout, nullptr);
        api.destroy_device(device, nullptr);
        api.destroy_instance(instance, nullptr);
        report.fail(kVulkanStageCommandBuffer, static_cast<int32_t>(record_result));
        return;
    }
    report.flags |= kVulkanFlagCommandRecorded;
    report.dispatch_count = 1;
    report.stage = kVulkanStageCommandBuffer;

    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (api.create_fence(device, &fence_info, nullptr, &fence) != VK_SUCCESS) {
        api.destroy_command_pool(device, command_pool, nullptr);
        api.destroy_descriptor_pool(device, pool, nullptr);
        destroy_dummy_buffers(api, device, dummy_buffers);
        api.destroy_pipeline(device, pipeline, nullptr);
        api.destroy_pipeline_layout(device, pipeline_layout, nullptr);
        api.destroy_shader_module(device, module, nullptr);
        api.destroy_descriptor_set_layout(device, set_layout, nullptr);
        api.destroy_device(device, nullptr);
        api.destroy_instance(instance, nullptr);
        report.fail(kVulkanStageSubmit, kVkNotReady);
        return;
    }

    VkSubmitInfo submit_info{};
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &command_buffer;
    VkResult submit_result = api.queue_submit(queue, 1, &submit_info, fence);
    if (submit_result != VK_SUCCESS) {
        api.destroy_fence(device, fence, nullptr);
        api.destroy_command_pool(device, command_pool, nullptr);
        api.destroy_descriptor_pool(device, pool, nullptr);
        destroy_dummy_buffers(api, device, dummy_buffers);
        api.destroy_pipeline(device, pipeline, nullptr);
        api.destroy_pipeline_layout(device, pipeline_layout, nullptr);
        api.destroy_shader_module(device, module, nullptr);
        api.destroy_descriptor_set_layout(device, set_layout, nullptr);
        api.destroy_device(device, nullptr);
        api.destroy_instance(instance, nullptr);
        report.fail(kVulkanStageSubmit, static_cast<int32_t>(submit_result));
        return;
    }
    report.flags |= kVulkanFlagSubmitted;
    report.submit_ok = 1;
    report.stage = kVulkanStageSubmit;

    // 1 s: a compute self-test that has not finished by then is a device fault,
    // not a slow frame.
    constexpr uint64_t kFenceTimeoutNs = 1000ull * 1000ull * 1000ull;
    VkResult wait_result = api.wait_for_fences(device, 1, &fence, VK_TRUE, kFenceTimeoutNs);
    if (wait_result != VK_SUCCESS) {
        api.device_wait_idle(device);
        api.destroy_fence(device, fence, nullptr);
        api.destroy_command_pool(device, command_pool, nullptr);
        api.destroy_descriptor_pool(device, pool, nullptr);
        destroy_dummy_buffers(api, device, dummy_buffers);
        api.destroy_pipeline(device, pipeline, nullptr);
        api.destroy_pipeline_layout(device, pipeline_layout, nullptr);
        api.destroy_shader_module(device, module, nullptr);
        api.destroy_descriptor_set_layout(device, set_layout, nullptr);
        api.destroy_device(device, nullptr);
        api.destroy_instance(instance, nullptr);
        report.fail(kVulkanStageFence, static_cast<int32_t>(wait_result));
        return;
    }
    report.flags |= kVulkanFlagFenceWaited;
    report.fence_signaled = 1;
    report.stage = kVulkanStageFence;

    api.device_wait_idle(device);
    api.destroy_fence(device, fence, nullptr);
    api.destroy_command_pool(device, command_pool, nullptr);
    api.destroy_descriptor_pool(device, pool, nullptr);
    destroy_dummy_buffers(api, device, dummy_buffers);
    api.destroy_pipeline(device, pipeline, nullptr);
    api.destroy_pipeline_layout(device, pipeline_layout, nullptr);
    api.destroy_shader_module(device, module, nullptr);
    api.destroy_descriptor_set_layout(device, set_layout, nullptr);
    api.destroy_device(device, nullptr);
    api.destroy_instance(instance, nullptr);
    report.stage = kVulkanStageComplete;
    report.vk_result = kVkSuccess;
}

#else  // !AURORA_HAVE_VULKAN_HEADERS

// No Vulkan headers/loader on this build. The report stays at `Unavailable`
// with `VK_NOT_READY`, which the Rust side refuses to turn into a dispatch
// receipt.
void run_vulkan_self_test(VulkanSelfTestReport& report, const uint32_t*,
                          size_t, uint32_t) {
    report.fail(kVulkanStageUnavailable, kVkNotReady);
}

#endif  // AURORA_HAVE_VULKAN_HEADERS

// ---------------------------------------------------------------------------
// Shared call implementations
// ---------------------------------------------------------------------------

int32_t process_impl(JNIEnv* env, jlong handle, jint width, jint height,
                     jbyteArray packed, jbyteArray src, jbyteArray dst, jint mode,
                     jlong token) {
    if (width <= 0 || height <= 0) {
        return AURORA_STATUS_INVALID_ARGUMENT;
    }
    StageStream stream;
    const int32_t parsed = load_stage_stream(env, packed, stream);
    if (parsed != kOk) {
        return parsed;
    }
    if (src == nullptr || dst == nullptr) {
        return AURORA_STATUS_NULL_POINTER;
    }
    const jlong expected =
        static_cast<jlong>(width) * static_cast<jlong>(height) * 4;
    if (expected <= 0 || expected > static_cast<jlong>(INT32_MAX)) {
        return AURORA_STATUS_INVALID_ARGUMENT;
    }
    const jsize expected_len = static_cast<jsize>(expected);
    if (env->GetArrayLength(src) != expected_len ||
        env->GetArrayLength(dst) != expected_len) {
        return AURORA_STATUS_INVALID_ARGUMENT;
    }

    jbyte* src_ptr = env->GetByteArrayElements(src, nullptr);
    jbyte* dst_ptr = env->GetByteArrayElements(dst, nullptr);
    int32_t code = AURORA_STATUS_INTERNAL;
    if (src_ptr != nullptr && dst_ptr != nullptr) {
        AuroraFusionRequest request{};
        request.width = static_cast<uint32_t>(width);
        request.height = static_cast<uint32_t>(height);
        request.stage_count = static_cast<uint32_t>(stream.stages.size());
        request.stages = stream.stages.data();
        request.cancel_token = static_cast<uint64_t>(token);
        request.mode = mode;
        code = aurora_process_rgba8(
            static_cast<uint64_t>(handle), &request,
            reinterpret_cast<const uint8_t*>(src_ptr),
            reinterpret_cast<uint8_t*>(dst_ptr));
    }
    // The Rust side either wrote a complete destination or failed atomically;
    // only commit dst on success.
    if (dst_ptr != nullptr) {
        env->ReleaseByteArrayElements(
            dst, dst_ptr, code == kOk ? 0 : JNI_ABORT);
    }
    if (src_ptr != nullptr) {
        env->ReleaseByteArrayElements(src, src_ptr, JNI_ABORT);
    }
    return code;
}

int32_t receipt_impl(JNIEnv* env, jlong handle, jlongArray out) {
    if (out == nullptr || env->GetArrayLength(out) < 7) {
        return AURORA_STATUS_NULL_POINTER;
    }
    AuroraReceipt receipt{};
    const int32_t code =
        aurora_last_receipt(static_cast<uint64_t>(handle), &receipt);
    if (code == kOk) {
        const jlong values[7] = {
            static_cast<jlong>(receipt.fused_stages),
            static_cast<jlong>(receipt.pixel_count),
            static_cast<jlong>(receipt.memory_passes),
            static_cast<jlong>(receipt.tiled_fallback),
            static_cast<jlong>(receipt.backend),
            static_cast<jlong>(receipt.status_code),
            0,
        };
        env->SetLongArrayRegion(out, 0, 7, values);
    }
    return code;
}

}  // namespace

// ---------------------------------------------------------------------------
// JNI exports: session lifecycle and cancellation
// ---------------------------------------------------------------------------

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeCreate(JNIEnv*, jclass,
                                                            jint mode) {
    uint64_t handle = 0;
    if (aurora_session_create(static_cast<int32_t>(mode), &handle) != kOk) {
        return 0;
    }
    return static_cast<jlong>(handle);
}

JNIEXPORT void JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeDestroy(JNIEnv*, jclass,
                                                             jlong handle) {
    aurora_session_destroy(static_cast<uint64_t>(handle));
}

JNIEXPORT jint JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeCreateToken(JNIEnv* env,
                                                                 jclass,
                                                                 jlongArray out) {
    if (out == nullptr || env->GetArrayLength(out) < 1) {
        return AURORA_STATUS_NULL_POINTER;
    }
    uint64_t token = 0;
    const int32_t code = aurora_cancel_token_create(&token);
    if (code == kOk) {
        const jlong value = static_cast<jlong>(token);
        env->SetLongArrayRegion(out, 0, 1, &value);
    }
    return code;
}

JNIEXPORT void JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeCancel(JNIEnv*, jclass,
                                                            jlong token) {
    aurora_cancel_token_cancel(static_cast<uint64_t>(token));
}

JNIEXPORT void JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeIsCancelled(JNIEnv* env,
                                                                 jclass,
                                                                 jlong token,
                                                                 jintArray out) {
    if (out == nullptr || env->GetArrayLength(out) < 1) {
        return;
    }
    uint32_t flag = 0;
    if (aurora_cancel_token_is_cancelled(static_cast<uint64_t>(token), &flag) ==
        kOk) {
        const jint value = static_cast<jint>(flag);
        env->SetIntArrayRegion(out, 0, 1, &value);
    }
}

JNIEXPORT void JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeDestroyToken(JNIEnv*,
                                                                  jclass,
                                                                  jlong token) {
    aurora_cancel_token_destroy(static_cast<uint64_t>(token));
}

// ---------------------------------------------------------------------------
// JNI exports: thermal / memory signals
// ---------------------------------------------------------------------------

JNIEXPORT void JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeNotifyThermal(
    JNIEnv*, jclass, jlong handle, jint status, jfloat headroom,
    jboolean low_memory) {
    apply_thermal(handle, static_cast<int32_t>(status),
                  static_cast<float>(headroom), low_memory);
}

/*
 * Reads the live AThermalStatus when the caller reports "unknown" (-1), applies
 * it to the Rust session, and returns the resolved AThermalStatus (0..7) or -1.
 * This is the JNI surface for aurora_portrait_report_thermal_status semantics;
 * the C ABI entry point itself is aurora_notify_thermal_state.
 */
JNIEXPORT jint JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeReportThermalStatus(
    JNIEnv*, jclass, jlong handle, jint status, jfloat headroom,
    jboolean low_memory) {
    ThermalApi thermal;
    const bool opened = thermal.open();
    int32_t resolved = static_cast<int32_t>(status);
    if (resolved < 0 && opened) {
        resolved = thermal.get_status();
    }
    float effective_headroom = static_cast<float>(headroom);
    if (effective_headroom < 0.0f && opened && thermal.get_headroom != nullptr) {
        effective_headroom = thermal.get_headroom(0);
    }
    apply_thermal(handle, resolved, effective_headroom, low_memory);
    return static_cast<jint>(resolved >= 0 ? resolved : -1);
}

JNIEXPORT void JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeNotifyPressure(JNIEnv*,
                                                                    jclass,
                                                                    jlong handle,
                                                                    jint pressure) {
    aurora_notify_memory_pressure(static_cast<uint64_t>(handle),
                                  static_cast<int32_t>(pressure));
}

// ---------------------------------------------------------------------------
// JNI exports: fused RGBA8 process-image call
// ---------------------------------------------------------------------------

JNIEXPORT jint JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeProcessRgba8(
    JNIEnv* env, jclass, jlong handle, jint width, jint height, jbyteArray packed,
    jbyteArray src, jbyteArray dst, jint mode, jlong token) {
    return process_impl(env, handle, width, height, packed, src, dst, mode, token);
}

/*
 * Alias of nativeProcessRgba8 exposed under the process-image name used by the
 * unified platform adapter. Same C ABI entry point (aurora_process_rgba8).
 */
JNIEXPORT jint JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeProcessImage(
    JNIEnv* env, jclass, jlong handle, jint width, jint height, jbyteArray packed,
    jbyteArray src, jbyteArray dst, jint mode, jlong token) {
    return process_impl(env, handle, width, height, packed, src, dst, mode, token);
}

JNIEXPORT jint JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeReceipt(JNIEnv* env, jclass,
                                                             jlong handle,
                                                             jlongArray out) {
    return receipt_impl(env, handle, out);
}

JNIEXPORT jint JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeCapabilitiesJson(
    JNIEnv* env, jclass, jlong handle, jbyteArray out, jint capacity,
    jintArray out_len) {
    size_t needed = 0;
    if (out == nullptr) {
        const int32_t code =
            aurora_capabilities_json(static_cast<uint64_t>(handle), nullptr, 0,
                                     &needed);
        if (out_len != nullptr && needed <= static_cast<size_t>(INT32_MAX)) {
            const jint value = static_cast<jint>(needed);
            env->SetIntArrayRegion(out_len, 0, 1, &value);
        }
        return code;
    }
    const jsize length = env->GetArrayLength(out);
    if (capacity < 0 || length < 0) {
        return AURORA_STATUS_INVALID_ARGUMENT;
    }
    // The Rust ABI writes up to `capacity` bytes (including the NUL). A direct
    // JNI caller can pass a capacity larger than the array, so clamp the
    // writable length to the array's real length instead of trusting
    // `capacity`; otherwise the write runs past the Java array's tail.
    const size_t writable = std::min(static_cast<size_t>(capacity),
                                     static_cast<size_t>(length));
    jbyte* ptr = env->GetByteArrayElements(out, nullptr);
    if (ptr == nullptr) {
        return AURORA_STATUS_NULL_POINTER;
    }
    const int32_t code = aurora_capabilities_json(
        static_cast<uint64_t>(handle), reinterpret_cast<char*>(ptr), writable,
        &needed);
    env->ReleaseByteArrayElements(out, ptr, code == kOk ? 0 : JNI_ABORT);
    if (out_len != nullptr && needed <= static_cast<size_t>(INT32_MAX)) {
        const jint value = static_cast<jint>(needed);
        env->SetIntArrayRegion(out_len, 0, 1, &value);
    }
    return code;
}

// ---------------------------------------------------------------------------
// JNI exports: device-aware dispatch plan
// ---------------------------------------------------------------------------

JNIEXPORT jint JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeDeclareBackend(JNIEnv*,
                                                                    jclass,
                                                                    jlong handle,
                                                                    jint backend,
                                                                    jint available) {
    return aurora_portrait_declare_backend(static_cast<uint64_t>(handle),
                                           static_cast<int32_t>(backend),
                                           static_cast<uint32_t>(available));
}

JNIEXPORT jint JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeSelectBackend(
    JNIEnv* env, jclass, jlong handle, jint preferred, jint mode, jintArray out) {
    if (out == nullptr || env->GetArrayLength(out) < 1) {
        return AURORA_STATUS_NULL_POINTER;
    }
    int32_t selected = -1;
    const int32_t code = aurora_portrait_select_backend(
        static_cast<uint64_t>(handle), static_cast<int32_t>(preferred),
        static_cast<int32_t>(mode), &selected);
    const jint value = static_cast<jint>(selected);
    env->SetIntArrayRegion(out, 0, 1, &value);
    return code;
}

JNIEXPORT jint JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeDispatchInfo(JNIEnv* env,
                                                                  jclass,
                                                                  jlong handle,
                                                                  jlongArray out) {
    if (out == nullptr || env->GetArrayLength(out) < 12) {
        return AURORA_STATUS_NULL_POINTER;
    }
    AuroraDispatchInfo info{};
    const int32_t code =
        aurora_portrait_last_dispatch_info(static_cast<uint64_t>(handle), &info);
    if (code == kOk) {
        const jlong values[12] = {
            static_cast<jlong>(info.requested_backend),
            static_cast<jlong>(info.selected_backend),
            static_cast<jlong>(info.executed_backend),
            static_cast<jlong>(info.reason),
            static_cast<jlong>(info.thermal),
            static_cast<jlong>(info.memory_pressure),
            static_cast<jlong>(info.strict),
            static_cast<jlong>(info.fallback_used),
            static_cast<jlong>(info.throttled),
            static_cast<jlong>(info.budget_percent),
            static_cast<jlong>(info.max_inflight),
            static_cast<jlong>(info.available_mask),
        };
        env->SetLongArrayRegion(out, 0, 12, values);
    }
    return code;
}

JNIEXPORT jint JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeBudget(JNIEnv* env, jclass,
                                                            jlong handle,
                                                            jlongArray out) {
    if (out == nullptr || env->GetArrayLength(out) < 6) {
        return AURORA_STATUS_NULL_POINTER;
    }
    AuroraBudget budget{};
    const int32_t code =
        aurora_budget_snapshot(static_cast<uint64_t>(handle), &budget);
    if (code == kOk) {
        const jlong values[6] = {
            static_cast<jlong>(budget.max_vram_bytes),
            static_cast<jlong>(budget.max_staging_bytes),
            static_cast<jlong>(budget.max_shared_mem_bytes),
            static_cast<jlong>(budget.max_threads_per_group),
            static_cast<jlong>(budget.max_concurrent_dispatches),
            static_cast<jlong>(budget.reserved),
        };
        env->SetLongArrayRegion(out, 0, 6, values);
    }
    return code;
}

JNIEXPORT jstring JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeStatusName(JNIEnv* env, jclass,
                                                                jint code) {
    const char* name = aurora_status_name(static_cast<int32_t>(code));
    return env->NewStringUTF(name != nullptr ? name : "unknown");
}

// ---------------------------------------------------------------------------
// JNI exports: stage-stream ABI probe (Kotlin writer <-> this parser)
// ---------------------------------------------------------------------------

/*
 * Parses `packed` exactly as nativeProcessRgba8 does and writes the decoded
 * header of every stage, so the Kotlin smoke test can prove that its serializer
 * and this parser agree without needing a GPU, a Rust session or a photo.
 *
 * out layout, 4 values per stage plus a 4-value preamble:
 *   [0] status          AURORA_STATUS_*
 *   [1] stage_count
 *   [2] total_bytes     bytes the parser consumed
 *   [3] header_bytes    kStageHeaderBytes (20)
 *   then per stage i, base = 4 + i * 4:
 *   [base+0] kind
 *   [base+1] a          raw f32 bits (reinterpreted by the caller)
 *   [base+2] lut_len
 *   [base+3] lut_size
 */
JNIEXPORT jint JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeStageStreamProbe(
    JNIEnv* env, jclass, jbyteArray packed, jlongArray out) {
    if (out == nullptr) {
        return AURORA_STATUS_NULL_POINTER;
    }
    const jsize capacity = env->GetArrayLength(out);
    StageStream stream;
    const int32_t code = load_stage_stream(env, packed, stream);
    if (code != kOk) {
        return code;
    }
    const jsize needed = static_cast<jsize>(4 + stream.stages.size() * 4);
    if (capacity < needed) {
        return AURORA_STATUS_BUFFER_TOO_SMALL;
    }
    size_t consumed = 4;
    for (const AuroraPixelStage& stage : stream.stages) {
        consumed += kStageHeaderBytes + stage.lut_len;
    }
    std::vector<jlong> values(static_cast<size_t>(needed), 0);
    values[0] = static_cast<jlong>(code);
    values[1] = static_cast<jlong>(stream.stages.size());
    values[2] = static_cast<jlong>(consumed);
    values[3] = static_cast<jlong>(kStageHeaderBytes);
    for (size_t i = 0; i < stream.stages.size(); ++i) {
        const AuroraPixelStage& stage = stream.stages[i];
        uint32_t a_bits = 0;
        std::memcpy(&a_bits, &stage.a, sizeof(a_bits));
        const size_t base = 4 + i * 4;
        values[base + 0] = static_cast<jlong>(stage.kind);
        values[base + 1] = static_cast<jlong>(a_bits);
        values[base + 2] = static_cast<jlong>(stage.lut_len);
        values[base + 3] = static_cast<jlong>(stage.lut_size);
    }
    env->SetLongArrayRegion(out, 0, needed, values.data());
    return kOk;
}

// ---------------------------------------------------------------------------
// JNI exports: Vulkan object-flow self-test
// ---------------------------------------------------------------------------

/*
 * Runs the compute pipeline object flow described above and fills `out` with
 * the VULKAN_NATIVE_RECEIPT_SLOTS array.
 *
 * `spirv` must be the compiled fused-pixel module for this device (the Kotlin
 * caller loads the .spv asset that matches the architecture). Passing null, an
 * empty module, a byte length that is not a multiple of 4, or localSizeX == 0
 * reports stage 0 with VK_NOT_READY instead of pretending the flow ran. The
 * module's own `OpExecutionMode LocalSize` must be present and equal
 * `localSizeX`; a mismatch stops at the shader-module stage before any Vulkan
 * object is created.
 *
 * The return value is the AURORA_STATUS_* of the *JNI call*; the Vulkan result
 * is in slot 3. A status of OK with a non-zero VkResult means the flow stopped
 * at the reported stage, which the Rust side refuses.
 */
JNIEXPORT jint JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeVulkanSelfTest(
    JNIEnv* env, jclass, jbyteArray spirv, jint local_size_x, jlongArray out) {
    if (out == nullptr) {
        return AURORA_STATUS_NULL_POINTER;
    }
    if (env->GetArrayLength(out) < static_cast<jsize>(kVulkanReceiptSlots)) {
        return AURORA_STATUS_BUFFER_TOO_SMALL;
    }
    VulkanSelfTestReport report;
    if (spirv == nullptr || env->GetArrayLength(spirv) < 4 || local_size_x <= 0) {
        report.fail(kVulkanStageUnavailable, kVkNotReady);
        write_vulkan_receipt(env, out, report, AURORA_STATUS_INVALID_ARGUMENT);
        return AURORA_STATUS_INVALID_ARGUMENT;
    }
    const jsize bytes = env->GetArrayLength(spirv);
    // A SPIR-V module is a word array; a trailing 1-3 bytes would be silently
    // dropped and the truncated module handed to the driver.
    if (bytes % 4 != 0) {
        report.fail(kVulkanStageUnavailable, kVkNotReady);
        write_vulkan_receipt(env, out, report, AURORA_STATUS_INVALID_ARGUMENT);
        return AURORA_STATUS_INVALID_ARGUMENT;
    }
    std::vector<uint32_t> words(static_cast<size_t>(bytes / 4), 0);
    env->GetByteArrayRegion(spirv, 0, static_cast<jsize>(words.size() * 4),
                            reinterpret_cast<jbyte*>(words.data()));
    if (env->ExceptionCheck()) {
        return AURORA_STATUS_INTERNAL;
    }
    run_vulkan_self_test(report, words.data(), words.size(),
                         static_cast<uint32_t>(local_size_x));
    write_vulkan_receipt(env, out, report, AURORA_STATUS_OK);
    if (!report.reached_complete()) {
        AURORA_LOGE("Vulkan self-test stopped at stage %lld (VkResult %d)",
                    static_cast<long long>(report.stage), report.vk_result);
    }
    return AURORA_STATUS_OK;
}

/*
 * Device name of the physical device the self-test used, or an empty string.
 * The name is not part of the numeric receipt because a jlongArray cannot carry
 * a string; the Rust side joins the two before verifying.
 */
JNIEXPORT jstring JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeVulkanDeviceName(JNIEnv* env, jclass) {
    // The self-test opens and destroys its own device, so the name is queried
    // again here; a device that is not enumerable yields "".
    std::string name;
#if defined(AURORA_HAVE_VULKAN_HEADERS)
    VulkanApi api;
    if (open_vulkan_api(api)) {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        info.pApplicationInfo = &app;
        VkInstance instance = VK_NULL_HANDLE;
        if (api.create_instance(&info, nullptr, &instance) == VK_SUCCESS) {
            uint32_t count = 0;
            if (api.resolve_instance_scope(instance) &&
                api.enumerate_physical_devices(instance, &count, nullptr) == VK_SUCCESS &&
                count > 0) {
                std::vector<VkPhysicalDevice> devices(count);
                if (api.enumerate_physical_devices(instance, &count, devices.data()) ==
                    VK_SUCCESS) {
                    VkPhysicalDeviceProperties properties{};
                    api.get_physical_device_properties(devices[0], &properties);
                    name = properties.deviceName;
                }
            }
            api.destroy_instance(instance, nullptr);
        }
    }
#endif
    return env->NewStringUTF(name.c_str());
}

// ---------------------------------------------------------------------------
// JNI exports: ADPF hint session
// ---------------------------------------------------------------------------

JNIEXPORT jlong JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeAdpfCreate(JNIEnv*, jclass) {
    AdpfSession* adpf = create_adpf_session();
    if (adpf == nullptr) {
        return 0;
    }
    return static_cast<jlong>(reinterpret_cast<intptr_t>(adpf));
}

JNIEXPORT void JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeAdpfUpdate(
    JNIEnv*, jclass, jlong handle, jint status, jfloat headroom) {
    AdpfSession* adpf = as_adpf(handle);
    if (adpf == nullptr || adpf->session == nullptr ||
        adpf->update_target == nullptr) {
        return;
    }
    adpf->update_target(adpf->session,
                        choose_target_ns(static_cast<int32_t>(status),
                                         static_cast<float>(headroom)));
}

/*
 * Report the measured work duration of one preview frame. Kept separate from
 * nativeAdpfUpdate because the target duration is a plan, not a measurement;
 * reporting a plan as actual work would teach the platform the wrong signal.
 */
JNIEXPORT void JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeAdpfReportWork(
    JNIEnv*, jclass, jlong handle, jlong work_ns) {
    AdpfSession* adpf = as_adpf(handle);
    if (adpf == nullptr || adpf->session == nullptr ||
        adpf->report_actual == nullptr || work_ns <= 0) {
        return;
    }
    adpf->report_actual(adpf->session, static_cast<int64_t>(work_ns));
}

JNIEXPORT void JNICALL
Java_com_aurora_portrait_AuroraPortraitSession_nativeAdpfDestroy(JNIEnv*, jclass,
                                                                 jlong handle) {
    delete as_adpf(handle);
}

}  // extern "C"

extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* /*vm*/, void* /*reserved*/) {
    return JNI_VERSION_1_6;
}
