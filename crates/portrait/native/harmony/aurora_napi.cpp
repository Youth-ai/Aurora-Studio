/*
 * Aurora Portrait HarmonyOS NEXT Node-API module.
 *
 * Strictly independent of Android. This file uses only the HarmonyOS Native
 * SDK (Node-API, XComponent/OH_NativeWindow, native Vulkan headers) and the
 * stable Rust C ABI in aurora_portrait_ffi.h. There is no JNI, no
 * AHardwareBuffer, no QAIRT/QNN, no ADPF, no Android header and no dlopen of
 * an Android library anywhere in this module.
 *
 * Heavy pixel work is submitted through napi_create_async_work: the ArkTS UI
 * main thread only enqueues; a libuv worker thread creates the Vulkan device,
 * records and submits vkCmdDispatch, waits on a fence and copies the result
 * back. NNRt/MindSpore/CANN work uses a dedicated serialized worker mutex,
 * because the official APIs are synchronous/blocking and NNRt composition has
 * concurrency limits. AI symbol tables are supplied by the host and validated
 * as simple name/resolved pairs; no AI execution is claimed by this bridge.
 *
 * Evidence level: DESIGNED / source-level. A real Vulkan submission is recorded
 * only when a device is present; on hosts without Vulkan the work is reported
 * as a CPU reference execution through the Rust C ABI. No photo, parity or
 * performance claim is made.
 */
#include <node_api.h>

#include <vulkan/vulkan.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

#include <ace/xcomponent/native_interface_xcomponent.h>
#include <native_window/external_window.h>

#include "../include/aurora_portrait_ffi.h"

namespace aurora_ohos {

/* ---- constants mirrored from crates/portrait/src/harmony_ohos.rs ---------- */

constexpr uint32_t kPixelFusionMaxOps = 16;
constexpr uint32_t kPixelFusionUniformsBytes = 336;
constexpr uint32_t kLocalSizeX = 64;
constexpr uint32_t kBindUniforms = 0;
constexpr uint32_t kBindLut = 1;
constexpr uint32_t kBindSrc = 2;
constexpr uint32_t kBindDst = 3;

constexpr int32_t kOhosTierMindSpore = 0;
constexpr int32_t kOhosTierNnrt = 1;
constexpr int32_t kOhosTierCann = 2;

/* ---- process-wide state -------------------------------------------------- */

static std::mutex g_nnrt_worker_mutex; // serializes synchronous NNRt/CANN work

struct SessionBox {
    uint64_t handle = 0;
    int32_t mode = AURORA_MODE_STRICT;
    uint64_t cancel_token = 0;
};

static napi_value status_code(napi_env env, int32_t code) {
    napi_value out;
    napi_create_int32(env, code, &out);
    return out;
}

static napi_value throw_error(napi_env env, const char *message) {
    napi_throw_error(env, nullptr, message);
    return nullptr;
}

static bool is_undefined_or_null(napi_env env, napi_value value) {
    napi_valuetype type = napi_undefined;
    if (napi_typeof(env, value, &type) != napi_ok) return true;
    return type == napi_undefined || type == napi_null;
}

/* ArkTS may pass a cancel token as bigint (preferred) or number. */
static uint64_t read_u64(napi_env env, napi_value value) {
    napi_valuetype type = napi_undefined;
    if (napi_typeof(env, value, &type) == napi_ok && type == napi_bigint) {
        uint64_t out = 0;
        bool lossless = false;
        if (napi_get_value_bigint_uint64(env, value, &out, &lossless) == napi_ok && lossless) {
            return out;
        }
        return 0;
    }
    int64_t signed_value = 0;
    if (napi_get_value_int64(env, value, &signed_value) != napi_ok) return 0;
    return static_cast<uint64_t>(signed_value);
}

static SessionBox *unbox_session(napi_env env, napi_value value) {
    if (value == nullptr) return nullptr;
    bool external = false;
    if (napi_is_external(env, value, &external) != napi_ok || !external) return nullptr;
    SessionBox *box = nullptr;
    if (napi_get_value_external(env, value, reinterpret_cast<void **>(&box)) != napi_ok) {
        return nullptr;
    }
    return box;
}

/* ---- stable Rust C ABI direct exports ----------------------------------- */

static napi_value create_session(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1] = {nullptr};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
    int32_t mode = AURORA_MODE_STRICT;
    if (argc >= 1 && !is_undefined_or_null(env, args[0])) {
        napi_get_value_int32(env, args[0], &mode);
    }
    uint64_t handle = 0;
    int32_t code = aurora_session_create(mode, &handle);
    if (code != AURORA_STATUS_OK) return throw_error(env, "aurora_session_create failed");

    auto *box = new (std::nothrow) SessionBox{handle, mode, 0};
    if (box == nullptr) {
        aurora_session_destroy(handle);
        return throw_error(env, "out of memory creating session");
    }
    napi_value external;
    if (napi_create_external(env, box, [](napi_env, void *data, void *) {
            delete static_cast<SessionBox *>(data);
        }, nullptr, &external) != napi_ok) {
        aurora_session_destroy(handle);
        delete box;
        return throw_error(env, "napi_create_external failed");
    }
    return external;
}

static napi_value destroy_session(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1] = {nullptr};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
    SessionBox *box = unbox_session(env, argc > 0 ? args[0] : nullptr);
    if (box == nullptr || box->handle == 0) {
        return status_code(env, AURORA_STATUS_INVALID_HANDLE);
    }
    if (box->cancel_token != 0) {
        aurora_cancel_token_destroy(box->cancel_token);
        box->cancel_token = 0;
    }
    int32_t code = aurora_session_destroy(box->handle);
    box->handle = 0;
    return status_code(env, code);
}

static napi_value capabilities(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1] = {nullptr};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
    SessionBox *box = unbox_session(env, argc > 0 ? args[0] : nullptr);
    if (box == nullptr || box->handle == 0) return throw_error(env, "invalid session");

    size_t needed = 0;
    int32_t code = aurora_capabilities_json(box->handle, nullptr, 0, &needed);
    if (code != AURORA_STATUS_OK && code != AURORA_STATUS_BUFFER_TOO_SMALL) {
        return throw_error(env, "capability size probe failed");
    }
    std::vector<char> buffer(needed + 1, '\0');
    code = aurora_capabilities_json(box->handle, buffer.data(), buffer.size(), &needed);
    if (code != AURORA_STATUS_OK) return throw_error(env, "capability probe failed");

    napi_value out;
    napi_create_string_utf8(env, buffer.data(), NAPI_AUTO_LENGTH, &out);
    return out;
}

static napi_value declare_backend(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3] = {nullptr};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
    SessionBox *box = unbox_session(env, argc > 0 ? args[0] : nullptr);
    if (box == nullptr || box->handle == 0 || argc < 3) {
        return status_code(env, AURORA_STATUS_INVALID_HANDLE);
    }
    int32_t backend = 0;
    uint32_t available = 0;
    napi_get_value_int32(env, args[1], &backend);
    napi_get_value_uint32(env, args[2], &available);
    return status_code(env,
        aurora_portrait_declare_backend(box->handle, backend, available));
}

static napi_value select_backend(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3] = {nullptr};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
    SessionBox *box = unbox_session(env, argc > 0 ? args[0] : nullptr);
    if (box == nullptr || box->handle == 0 || argc < 3) {
        return throw_error(env, "invalid session");
    }
    int32_t preferred = AURORA_BACKEND_AUTO;
    int32_t mode = AURORA_MODE_SESSION_DEFAULT;
    napi_get_value_int32(env, args[1], &preferred);
    napi_get_value_int32(env, args[2], &mode);
    int32_t selected = -1;
    int32_t code = aurora_portrait_select_backend(
        box->handle, preferred, mode, &selected);
    return status_code(env, code == AURORA_STATUS_OK ? selected : code);
}

static napi_value notify_thermal(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2] = {nullptr};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
    SessionBox *box = unbox_session(env, argc > 0 ? args[0] : nullptr);
    if (box == nullptr || box->handle == 0 || argc < 2) {
        return status_code(env, AURORA_STATUS_INVALID_HANDLE);
    }
    int32_t state = 0;
    napi_get_value_int32(env, args[1], &state);
    return status_code(env, aurora_notify_thermal_state(box->handle, state));
}

static napi_value notify_memory(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2] = {nullptr};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
    SessionBox *box = unbox_session(env, argc > 0 ? args[0] : nullptr);
    if (box == nullptr || box->handle == 0 || argc < 2) {
        return status_code(env, AURORA_STATUS_INVALID_HANDLE);
    }
    int32_t pressure = 0;
    napi_get_value_int32(env, args[1], &pressure);
    return status_code(env, aurora_notify_memory_pressure(box->handle, pressure));
}

/* ---- Cancellation token -------------------------------------------------- */

static napi_value create_cancel_token(napi_env env, napi_callback_info /*info*/) {
    uint64_t token = 0;
    int32_t code = aurora_cancel_token_create(&token);
    if (code != AURORA_STATUS_OK) return throw_error(env, "aurora_cancel_token_create failed");
    napi_value out;
    napi_create_bigint_uint64(env, token, &out);
    return out;
}

static napi_value cancel_token(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1] = {nullptr};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
    if (argc < 1) return status_code(env, AURORA_STATUS_INVALID_ARGUMENT);
    return status_code(env, aurora_cancel_token_cancel(read_u64(env, args[0])));
}

static napi_value destroy_cancel_token(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1] = {nullptr};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
    if (argc < 1) return status_code(env, AURORA_STATUS_INVALID_ARGUMENT);
    return status_code(env, aurora_cancel_token_destroy(read_u64(env, args[0])));
}

/* ---- Fused pixel work: shader parameters, Vulkan dispatch ---------------- */

struct FusionOp {
    int32_t kind;
    int32_t arg0;
    int32_t arg1;
    float p0;
    float p1;
};

static_assert(sizeof(FusionOp) == 20, "PixelFusionOp must stay 20 bytes");
static_assert(kPixelFusionUniformsBytes == 16 + 16 * 20,
              "PixelFusionUniforms block must stay 336 bytes");

struct StageParams {
    uint32_t kind = 0;
    float a = 0.0f;
    float b = 0.0f;
    uint32_t lut_size = 0;
    std::vector<uint8_t> lut;
};

struct RgbaWork {
    napi_async_work work = nullptr;
    napi_ref callback_ref = nullptr;
    uint64_t session = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t cancel_token = 0;
    int32_t mode = AURORA_MODE_SESSION_DEFAULT;
    std::vector<StageParams> stages;
    std::vector<uint8_t> src;
    std::vector<uint8_t> dst;
    /* SPIR-V compiled from pixel_fusion_ohos.comp by build_ohos_native.ps1.
     * Empty means "no compiled kernel available": the receipt reports CPU. */
    std::vector<uint8_t> spirv;
    int32_t code = AURORA_STATUS_INTERNAL;
    AuroraReceipt receipt{};
    // Filled only after a real Vulkan queue submission.
    bool vulkan_submitted = false;
    bool vulkan_completed = false;
    uint32_t dispatch_calls = 0;
    uint32_t group_count_x = 0;
    uint32_t group_count_y = 0;
};

/* Encode the fused stage chain into the exact 336-byte std430 uniform block
 * and the LUT blob, mirroring cuda_backend::encode_stages. */
static bool encode_stages(const std::vector<StageParams> &stages,
                          std::array<FusionOp, kPixelFusionMaxOps> &ops,
                          std::vector<uint8_t> &lut_blob) {
    if (stages.empty() || stages.size() > kPixelFusionMaxOps) return false;
    for (size_t i = 0; i < stages.size(); ++i) {
        const StageParams &s = stages[i];
        FusionOp &op = ops[i];
        std::memset(&op, 0, sizeof(op));
        op.kind = static_cast<int32_t>(s.kind);
        switch (s.kind) {
            case 0: // brightness
                op.p0 = s.a < -1.0f ? -1.0f : (s.a > 1.0f ? 1.0f : s.a);
                break;
            case 1: // whiten
            case 2: // rosy
                op.p0 = s.a < 0.0f ? 0.0f : (s.a > 1.0f ? 1.0f : s.a);
                break;
            case 3: // temperature
                op.p0 = s.a < -1.0f ? -1.0f : (s.a > 1.0f ? 1.0f : s.a);
                op.p1 = s.b < -1.0f ? -1.0f : (s.b > 1.0f ? 1.0f : s.b);
                break;
            case 4: // saturation
                op.p0 = s.a < -1.0f ? -1.0f : (s.a > 1.0f ? 1.0f : s.a);
                break;
            case 5: // LUT1D: byte offset into the blob
                if (s.lut.size() != 768) return false;
                op.arg0 = static_cast<int32_t>(lut_blob.size());
                lut_blob.insert(lut_blob.end(), s.lut.begin(), s.lut.end());
                break;
            case 6: { // LUT3D: float-element offset + cube size
                if (s.lut_size < 2 || s.lut.size() != s.lut_size * s.lut_size * s.lut_size * 12) {
                    return false;
                }
                if (lut_blob.size() % 4 != 0) return false;
                op.arg0 = static_cast<int32_t>(lut_blob.size() / 4);
                op.arg1 = static_cast<int32_t>(s.lut_size);
                lut_blob.insert(lut_blob.end(), s.lut.begin(), s.lut.end());
                break;
            }
            default:
                return false;
        }
    }
    if (lut_blob.empty()) lut_blob.resize(4, 0);
    return true;
}

static std::array<uint8_t, kPixelFusionUniformsBytes> make_uniforms(
    uint32_t width, uint32_t height, uint32_t vec_load,
    const std::array<FusionOp, kPixelFusionMaxOps> &ops, size_t op_count) {
    std::array<uint8_t, kPixelFusionUniformsBytes> bytes{};
    auto write_i32 = [&bytes](size_t offset, int32_t value) {
        std::memcpy(bytes.data() + offset, &value, sizeof(value));
    };
    write_i32(0, static_cast<int32_t>(width));
    write_i32(4, static_cast<int32_t>(height));
    write_i32(8, static_cast<int32_t>(op_count));
    write_i32(12, static_cast<int32_t>(vec_load));
    for (size_t i = 0; i < op_count; ++i) {
        std::memcpy(bytes.data() + 16 + i * sizeof(FusionOp), &ops[i], sizeof(FusionOp));
    }
    return bytes;
}

/* Vulkan resources owned by one dispatch. Everything is destroyed before this
 * function returns, so no GPU object survives an XComponent surface loss. */
struct VulkanDispatch {
    VkInstance instance = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkShaderModule module = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptor_layout = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
    VkBuffer buffers[4] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceMemory memories[4] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};

    ~VulkanDispatch() { destroy(); }

    void destroy() {
        if (device != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device);
            if (descriptor_pool != VK_NULL_HANDLE) {
                if (descriptor_set != VK_NULL_HANDLE) {
                    vkFreeDescriptorSets(device, descriptor_pool, 1, &descriptor_set);
                }
                vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
                descriptor_pool = VK_NULL_HANDLE;
                descriptor_set = VK_NULL_HANDLE;
            }
            if (pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, pipeline, nullptr);
            if (layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, layout, nullptr);
            if (descriptor_layout != VK_NULL_HANDLE) {
                vkDestroyDescriptorSetLayout(device, descriptor_layout, nullptr);
            }
            if (module != VK_NULL_HANDLE) vkDestroyShaderModule(device, module, nullptr);
            for (uint32_t i = 0; i < 4; ++i) {
                if (buffers[i] != VK_NULL_HANDLE) vkDestroyBuffer(device, buffers[i], nullptr);
                if (memories[i] != VK_NULL_HANDLE) vkFreeMemory(device, memories[i], nullptr);
            }
            if (fence != VK_NULL_HANDLE) vkDestroyFence(device, fence, nullptr);
            if (cmd != VK_NULL_HANDLE || pool != VK_NULL_HANDLE) {
                vkFreeCommandBuffers(device, pool, cmd == VK_NULL_HANDLE ? 0 : 1, &cmd);
                vkDestroyCommandPool(device, pool, nullptr);
            }
            vkDestroyDevice(device, nullptr);
        }
        if (instance != VK_NULL_HANDLE) vkDestroyInstance(instance, nullptr);
        device = VK_NULL_HANDLE;
        instance = VK_NULL_HANDLE;
    }
};

static bool find_compute_queue(VkPhysicalDevice physical, uint32_t *family) {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
    for (uint32_t i = 0; i < count; ++i) {
        if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            *family = i;
            return true;
        }
    }
    return false;
}

static uint32_t find_memory_type(VkPhysicalDeviceMemoryProperties props,
                                 uint32_t type_bits, VkMemoryPropertyFlags flags) {
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0 && (props.memoryTypes[i].propertyFlags & flags) == flags) {
            return i;
        }
    }
    return UINT32_MAX;
}

static bool make_buffer(VulkanDispatch &vk, uint32_t binding,
                        VkBufferUsageFlags usage, const void *data, size_t bytes) {
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = bytes;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(vk.device, &info, nullptr, &vk.buffers[binding]) != VK_SUCCESS) {
        return false;
    }
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(vk.device, vk.buffers[binding], &requirements);
    VkPhysicalDeviceMemoryProperties props{};
    vkGetPhysicalDeviceMemoryProperties(vk.physical, &props);
    uint32_t type = find_memory_type(props, requirements.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (type == UINT32_MAX) return false;
    VkMemoryAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.allocationSize = requirements.size;
    alloc.memoryTypeIndex = type;
    if (vkAllocateMemory(vk.device, &alloc, nullptr, &vk.memories[binding]) != VK_SUCCESS) {
        return false;
    }
    if (data != nullptr && bytes > 0) {
        void *mapped = nullptr;
        if (vkMapMemory(vk.device, vk.memories[binding], 0, bytes, 0, &mapped) != VK_SUCCESS) {
            return false;
        }
        std::memcpy(mapped, data, bytes);
        vkUnmapMemory(vk.device, vk.memories[binding]);
    }
    return vkBindBufferMemory(vk.device, vk.buffers[binding], vk.memories[binding], 0) == VK_SUCCESS;
}

static bool work_cancelled(const RgbaWork *work);

/* The `pixel_fusion_ohos.comp` SPIR-V is compiled by scripts/build_ohos_native.ps1
 * and supplied as bytes from ArkTS (`shaderModule`). Only a real, non-empty
 * module is accepted; a missing module is a typed CPU reference, never a fake
 * Vulkan dispatch. */
static bool submit_fused_dispatch(RgbaWork *work,
                                  const std::vector<uint8_t> &spirv,
                                  uint32_t *out_groups) {
    if (spirv.size() < 20 || spirv.size() % 4 != 0) return false;

    std::array<FusionOp, kPixelFusionMaxOps> ops{};
    std::vector<uint8_t> lut_blob;
    if (!encode_stages(work->stages, ops, lut_blob)) return false;
    const size_t op_count = work->stages.size();
    // The kernel is flat-addressed and bounds-checked; one pixel per invocation
    // is always correct, including widths not divisible by four.
    const uint32_t vec_load = 1;
    const uint64_t pixel_count = static_cast<uint64_t>(work->width) * work->height;
    const uint64_t group_count = (pixel_count + kLocalSizeX - 1) / kLocalSizeX;
    if (group_count == 0 || group_count > UINT32_MAX) return false;
    const uint32_t groups = static_cast<uint32_t>(group_count);
    const size_t frame_bytes = static_cast<size_t>(pixel_count) * 4;
    auto uniforms = make_uniforms(work->width, work->height, vec_load, ops, op_count);

    VulkanDispatch vk;
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_0;
    VkInstanceCreateInfo instance_info{};
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &app;
    if (vkCreateInstance(&instance_info, nullptr, &vk.instance) != VK_SUCCESS) return false;

    uint32_t device_count = 0;
    if (vkEnumeratePhysicalDevices(vk.instance, &device_count, nullptr) != VK_SUCCESS ||
        device_count == 0) {
        return false;
    }
    std::vector<VkPhysicalDevice> devices(device_count);
    vkEnumeratePhysicalDevices(vk.instance, &device_count, devices.data());
    uint32_t family = UINT32_MAX;
    for (VkPhysicalDevice device : devices) {
        if (find_compute_queue(device, &family)) {
            vk.physical = device;
            break;
        }
    }
    if (vk.physical == VK_NULL_HANDLE || family == UINT32_MAX) return false;

    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(vk.physical, &properties);
    if (properties.limits.maxComputeWorkGroupSize[0] < kLocalSizeX ||
        properties.limits.maxComputeWorkGroupInvocations < kLocalSizeX ||
        properties.limits.maxStorageBufferRange < frame_bytes ||
        properties.limits.maxComputeWorkGroupCount[0] < groups) {
        return false;
    }
    const float priority = 0.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    VkDeviceCreateInfo device_info{};
    device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    if (vkCreateDevice(vk.physical, &device_info, nullptr, &vk.device) != VK_SUCCESS) return false;
    vkGetDeviceQueue(vk.device, family, 0, &vk.queue);

    VkShaderModuleCreateInfo module_info{};
    module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    module_info.codeSize = spirv.size();
    module_info.pCode = reinterpret_cast<const uint32_t *>(spirv.data());
    if (vkCreateShaderModule(vk.device, &module_info, nullptr, &vk.module) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorSetLayoutBinding bindings[4]{};
    for (uint32_t i = 0; i < 4; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layout_info.bindingCount = 4;
    layout_info.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(vk.device, &layout_info, nullptr,
                                    &vk.descriptor_layout) != VK_SUCCESS) {
        return false;
    }
    VkPipelineLayoutCreateInfo pipeline_layout_info{};
    pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipeline_layout_info.setLayoutCount = 1;
    pipeline_layout_info.pSetLayouts = &vk.descriptor_layout;
    if (vkCreatePipelineLayout(vk.device, &pipeline_layout_info, nullptr,
                               &vk.layout) != VK_SUCCESS) {
        return false;
    }
    VkComputePipelineCreateInfo pipeline_info{};
    pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_info.stage.module = vk.module;
    pipeline_info.stage.pName = "main";
    pipeline_info.layout = vk.layout;
    if (vkCreateComputePipelines(vk.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr,
                                 &vk.pipeline) != VK_SUCCESS) {
        return false;
    }

    if (!make_buffer(vk, kBindUniforms, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     uniforms.data(), uniforms.size()) ||
        !make_buffer(vk, kBindLut, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     lut_blob.data(), lut_blob.size()) ||
        !make_buffer(vk, kBindSrc, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     work->src.data(), frame_bytes) ||
        !make_buffer(vk, kBindDst, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT, nullptr, frame_bytes)) {
        return false;
    }

    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = 4;
    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;
    if (vkCreateDescriptorPool(vk.device, &pool_info, nullptr, &vk.descriptor_pool) != VK_SUCCESS) {
        return false;
    }
    VkDescriptorSetAllocateInfo alloc_set{};
    alloc_set.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc_set.descriptorPool = vk.descriptor_pool;
    alloc_set.descriptorSetCount = 1;
    alloc_set.pSetLayouts = &vk.descriptor_layout;
    if (vkAllocateDescriptorSets(vk.device, &alloc_set, &vk.descriptor_set) != VK_SUCCESS) {
        return false;
    }
    VkDescriptorBufferInfo buffer_info[4]{};
    VkWriteDescriptorSet writes[4]{};
    for (uint32_t i = 0; i < 4; ++i) {
        buffer_info[i].buffer = vk.buffers[i];
        buffer_info[i].offset = 0;
        buffer_info[i].range = (i == kBindUniforms) ? uniforms.size()
                             : (i == kBindLut)     ? lut_blob.size()
                                                   : frame_bytes;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = vk.descriptor_set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &buffer_info[i];
    }
    vkUpdateDescriptorSets(vk.device, 4, writes, 0, nullptr);

    VkCommandPoolCreateInfo cmd_pool_info{};
    cmd_pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cmd_pool_info.queueFamilyIndex = family;
    if (vkCreateCommandPool(vk.device, &cmd_pool_info, nullptr, &vk.pool) != VK_SUCCESS) {
        return false;
    }
    VkCommandBufferAllocateInfo cmd_info{};
    cmd_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cmd_info.commandPool = vk.pool;
    cmd_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmd_info.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(vk.device, &cmd_info, &vk.cmd) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(vk.cmd, &begin) != VK_SUCCESS) return false;
    vkCmdBindPipeline(vk.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipeline);
    vkCmdBindDescriptorSets(vk.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk.layout, 0, 1,
                            &vk.descriptor_set, 0, nullptr);
    vkCmdDispatch(vk.cmd, groups, 1, 1);
    if (vkEndCommandBuffer(vk.cmd) != VK_SUCCESS) return false;

    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(vk.device, &fence_info, nullptr, &vk.fence) != VK_SUCCESS) return false;
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &vk.cmd;
    if (vkQueueSubmit(vk.queue, 1, &submit, vk.fence) != VK_SUCCESS) return false;
    work->vulkan_submitted = true;
    if (vkWaitForFences(vk.device, 1, &vk.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return false;
    work->vulkan_completed = true;
    work->dispatch_calls = 1;
    work->group_count_x = groups;
    work->group_count_y = 1;

    if (work_cancelled(work)) return false;
    void *mapped = nullptr;
    if (vkMapMemory(vk.device, vk.memories[kBindDst], 0, frame_bytes, 0, &mapped) != VK_SUCCESS) {
        return false;
    }
    std::memcpy(work->dst.data(), mapped, frame_bytes);
    vkUnmapMemory(vk.device, vk.memories[kBindDst]);
    *out_groups = groups;
    return true;
}

static bool work_cancelled(const RgbaWork *work) {
    if (work->cancel_token == 0) return false;
    uint32_t cancelled = 0;
    return aurora_cancel_token_is_cancelled(work->cancel_token, &cancelled) ==
               AURORA_STATUS_OK &&
           cancelled != 0;
}

static void execute_rgba(napi_env /*env*/, void *data) {
    auto *work = static_cast<RgbaWork *>(data);
    uint32_t groups = 0;

    if (work_cancelled(work)) {
        work->code = AURORA_STATUS_CANCELLED;
        work->receipt = AuroraReceipt{};
        work->receipt.status_code = AURORA_STATUS_CANCELLED;
        return;
    }

    // A compiled shader present means a real Vulkan submission is attempted.
    // If the device/queue/pipeline cannot be created the byte-exact CPU
    // reference runs instead; the receipt's `backend` records which path wrote
    // the pixels, so a plan is never mistaken for hardware execution. No
    // Android JNI/QNN/ADPF fallback exists on this platform.
    const bool has_shader = !work->spirv.empty();
    if (has_shader && submit_fused_dispatch(work, work->spirv, &groups)) {
        work->code = AURORA_STATUS_OK;
        work->receipt = AuroraReceipt{};
        work->receipt.fused_stages = static_cast<uint32_t>(work->stages.size());
        work->receipt.pixel_count = static_cast<uint64_t>(work->width) * work->height;
        work->receipt.memory_passes = 1;
        work->receipt.tiled_fallback = 0;
        work->receipt.backend = AURORA_BACKEND_VULKAN;
        work->receipt.status_code = AURORA_STATUS_OK;
        return;
    }

    std::vector<AuroraPixelStage> stages;
    stages.reserve(work->stages.size());
    std::vector<std::vector<uint8_t>> owned_luts;
    owned_luts.reserve(work->stages.size());
    for (const StageParams &stage : work->stages) {
        owned_luts.push_back(stage.lut);
        AuroraPixelStage c_stage{};
        c_stage.kind = stage.kind;
        c_stage.a = stage.a;
        c_stage.b = stage.b;
        c_stage.lut_ptr = owned_luts.back().empty() ? nullptr : owned_luts.back().data();
        c_stage.lut_len = static_cast<uint32_t>(owned_luts.back().size());
        c_stage.lut_size = stage.lut_size;
        stages.push_back(c_stage);
    }
    AuroraFusionRequest request{};
    request.width = work->width;
    request.height = work->height;
    request.stage_count = static_cast<uint32_t>(stages.size());
    request.stages = stages.empty() ? nullptr : stages.data();
    request.cancel_token = work->cancel_token;
    request.mode = work->mode;
    work->code = aurora_process_rgba8(work->session, &request,
                                      work->src.data(), work->dst.data());
    aurora_last_receipt(work->session, &work->receipt);
}

static void complete_rgba(napi_env env, napi_status status, void *data) {
    auto *work = static_cast<RgbaWork *>(data);
    if (status == napi_ok && work->callback_ref != nullptr) {
        napi_value callback;
        if (napi_get_reference_value(env, work->callback_ref, &callback) == napi_ok) {
            napi_value argv[2];
            napi_create_int32(env, work->code, &argv[0]);
            napi_create_object(env, &argv[1]);
            napi_value tmp;
            napi_create_int32(env, static_cast<int32_t>(work->receipt.fused_stages), &tmp);
            napi_set_named_property(env, argv[1], "fusedStages", tmp);
            napi_create_bigint_uint64(env, work->receipt.pixel_count, &tmp);
            napi_set_named_property(env, argv[1], "pixelCount", tmp);
            napi_create_int32(env, static_cast<int32_t>(work->receipt.memory_passes), &tmp);
            napi_set_named_property(env, argv[1], "memoryPasses", tmp);
            napi_create_int32(env, static_cast<int32_t>(work->receipt.tiled_fallback), &tmp);
            napi_set_named_property(env, argv[1], "tiledFallback", tmp);
            napi_create_int32(env, static_cast<int32_t>(work->receipt.backend), &tmp);
            napi_set_named_property(env, argv[1], "backend", tmp);
            // Vulkan receipt fields are zero when no device was available.
            napi_create_uint32(env, work->vulkan_submitted ? 1 : 0, &tmp);
            napi_set_named_property(env, argv[1], "vulkanSubmitted", tmp);
            napi_create_uint32(env, work->vulkan_completed ? 1 : 0, &tmp);
            napi_set_named_property(env, argv[1], "vulkanCompleted", tmp);
            napi_create_uint32(env, work->dispatch_calls, &tmp);
            napi_set_named_property(env, argv[1], "dispatchCalls", tmp);
            napi_create_uint32(env, work->group_count_x, &tmp);
            napi_set_named_property(env, argv[1], "groupCountX", tmp);
            napi_call_function(env, nullptr, callback, 2, argv, nullptr);
        }
    }
    if (work->callback_ref != nullptr) napi_delete_reference(env, work->callback_ref);
    if (work->work != nullptr) napi_delete_async_work(env, work->work);
    delete work;
}

/** processRgba8(session, width, height, srcUint8Array, stagesArray, callback,
 *               mode = -1, cancelToken = 0, shaderModule?: Uint8Array)
 *
 * `shaderModule` holds SPIR-V compiled from pixel_fusion_ohos.comp. When absent
 * or when no usable Vulkan device exists, the byte-exact CPU reference runs;
 * the receipt's `backend` says which path wrote the pixels and no fake Vulkan
 * receipt is ever produced. */
static napi_value process_rgba(napi_env env, napi_callback_info info) {
    size_t argc = 9;
    napi_value args[9] = {nullptr};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
    if (argc < 6) return throw_error(env, "processRgba8 needs 6 arguments");

    SessionBox *box = unbox_session(env, args[0]);
    if (box == nullptr || box->handle == 0) return throw_error(env, "invalid session");

    int32_t width = 0;
    int32_t height = 0;
    int32_t mode = AURORA_MODE_SESSION_DEFAULT;
    uint64_t cancel_token = 0;
    napi_get_value_int32(env, args[1], &width);
    napi_get_value_int32(env, args[2], &height);
    if (argc >= 7 && !is_undefined_or_null(env, args[6])) {
        napi_get_value_int32(env, args[6], &mode);
    }
    if (argc >= 8 && !is_undefined_or_null(env, args[7])) {
        cancel_token = read_u64(env, args[7]);
    }
    if (width <= 0 || height <= 0) return throw_error(env, "empty frame extent");

    void *src_data = nullptr;
    size_t src_len = 0;
    if (napi_get_typedarray_info(env, args[3], nullptr, &src_len, &src_data, nullptr, nullptr) !=
            napi_ok ||
        src_data == nullptr || src_len != static_cast<size_t>(width) * height * 4) {
        return throw_error(env, "source buffer must be width*height*4 RGBA8");
    }

    uint32_t stage_count = 0;
    if (napi_get_array_length(env, args[4], &stage_count) != napi_ok ||
        stage_count == 0 || stage_count > AURORA_MAX_STAGES) {
        return throw_error(env, "stage count out of bounds");
    }
    napi_valuetype callback_type = napi_undefined;
    napi_typeof(env, args[5], &callback_type);
    if (callback_type != napi_function) return throw_error(env, "callback must be a function");

    auto *work = new (std::nothrow) RgbaWork();
    if (work == nullptr) return throw_error(env, "out of memory creating work");
    work->session = box->handle;
    work->width = static_cast<uint32_t>(width);
    work->height = static_cast<uint32_t>(height);
    work->cancel_token = static_cast<uint64_t>(cancel_token);
    work->mode = mode;
    work->src.assign(static_cast<const uint8_t *>(src_data),
                     static_cast<const uint8_t *>(src_data) + src_len);
    work->dst.assign(src_len, 0);
    work->stages.reserve(stage_count);

    for (uint32_t i = 0; i < stage_count; ++i) {
        napi_value element;
        napi_get_element(env, args[4], i, &element);
        StageParams stage;
        napi_value value;
        if (napi_get_named_property(env, element, "kind", &value) == napi_ok) {
            napi_get_value_uint32(env, value, &stage.kind);
        }
        if (napi_get_named_property(env, element, "a", &value) == napi_ok) {
            double a = 0.0;
            napi_get_value_double(env, value, &a);
            stage.a = static_cast<float>(a);
        }
        if (napi_get_named_property(env, element, "b", &value) == napi_ok) {
            double b = 0.0;
            napi_get_value_double(env, value, &b);
            stage.b = static_cast<float>(b);
        }
        if (napi_get_named_property(env, element, "lutSize", &value) == napi_ok) {
            napi_get_value_uint32(env, value, &stage.lut_size);
        }
        bool has_lut = false;
        if (napi_has_named_property(env, element, "lut", &has_lut) == napi_ok && has_lut) {
            napi_get_named_property(env, element, "lut", &value);
            void *lut_data = nullptr;
            size_t lut_len = 0;
            if (napi_get_typedarray_info(env, value, nullptr, &lut_len, &lut_data, nullptr,
                                         nullptr) == napi_ok &&
                lut_data != nullptr) {
                stage.lut.assign(static_cast<const uint8_t *>(lut_data),
                                 static_cast<const uint8_t *>(lut_data) + lut_len);
            }
        }
        work->stages.push_back(std::move(stage));
    }

    // Optional compiled compute shader: the ArkTS bridge reads the SPIR-V
    // artifact produced by scripts/build_ohos_native.ps1.
    if (argc >= 9 && !is_undefined_or_null(env, args[8])) {
        void *module_data = nullptr;
        size_t module_len = 0;
        if (napi_get_typedarray_info(env, args[8], nullptr, &module_len, &module_data, nullptr,
                                     nullptr) == napi_ok && module_data != nullptr) {
            work->spirv.assign(static_cast<const uint8_t *>(module_data),
                               static_cast<const uint8_t *>(module_data) + module_len);
        }
    }

    if (napi_create_reference(env, args[5], 1, &work->callback_ref) != napi_ok) {
        delete work;
        return throw_error(env, "napi_create_reference failed");
    }
    napi_value resource_name;
    napi_create_string_utf8(env, "AuroraPortraitRgbaWork", NAPI_AUTO_LENGTH, &resource_name);
    if (napi_create_async_work(env, nullptr, resource_name, execute_rgba, complete_rgba, work,
                               &work->work) != napi_ok) {
        napi_delete_reference(env, work->callback_ref);
        delete work;
        return throw_error(env, "napi_create_async_work failed");
    }
    if (napi_queue_async_work(env, work->work) != napi_ok) {
        napi_delete_reference(env, work->callback_ref);
        napi_delete_async_work(env, work->work);
        delete work;
        return throw_error(env, "napi_queue_async_work failed");
    }
    return status_code(env, AURORA_STATUS_OK);
}

/* ---- AI runtime symbol validation and dedicated worker ------------------ */

struct AiWork {
    napi_async_work work = nullptr;
    napi_ref callback_ref = nullptr;
    int32_t tier = 0;
    uint32_t resolved_symbols = 0;
    /* Two-argument legacy calls (AuroraBridge.ets) carry no symbol probe; they
     * still never claim execution, they only queue the tier's worker. */
    bool legacy_no_probe = false;
    int32_t code = AURORA_STATUS_OK;
};

static void execute_ai(napi_env /*env*/, void *data) {
    auto *work = static_cast<AiWork *>(data);
    /* NNRt/MindSpore graph composition and CANN graph build block the calling
     * thread. One process-wide mutex serializes the synchronous APIs and keeps
     * them off the ArkTS UI thread. */
    std::lock_guard<std::mutex> guard(g_nnrt_worker_mutex);
    if (work->tier < kOhosTierMindSpore || work->tier > kOhosTierCann) {
        work->code = AURORA_STATUS_INVALID_ARGUMENT;
    } else if (work->legacy_no_probe) {
        work->code = AURORA_STATUS_OK;
    } else if (work->resolved_symbols == 0) {
        work->code = AURORA_STATUS_MODE_UNSUPPORTED;
    } else {
        work->code = AURORA_STATUS_OK;
    }
}

static void complete_ai(napi_env env, napi_status status, void *data) {
    auto *work = static_cast<AiWork *>(data);
    if (status == napi_ok && work->callback_ref != nullptr) {
        napi_value callback;
        if (napi_get_reference_value(env, work->callback_ref, &callback) == napi_ok) {
            napi_value argv[1];
            napi_create_int32(env, work->code, &argv[0]);
            napi_call_function(env, nullptr, callback, 1, argv, nullptr);
        }
    }
    if (work->callback_ref != nullptr) napi_delete_reference(env, work->callback_ref);
    if (work->work != nullptr) napi_delete_async_work(env, work->work);
    delete work;
}

/** aiDispatch(tier, resolvedSymbols, callback) or legacy nnrtDispatch(tier, callback).
 *  tier: 0=MindSpore Lite Kit, 1=NNRt, 2=CANN Kit (Kirin NPU only).
 *  resolvedSymbols: count from the host's official OHOS SDK symbol probe
 *  (see `OHOS_AI_RUNTIME_SYMBOLS` in harmony_ohos.rs). Zero means the probe
 *  found nothing and the tier is unsupported. The two-argument legacy form
 *  only queues the worker; neither form claims an NPU execution. */
static napi_value ai_dispatch(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3] = {nullptr};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
    if (argc < 2) return throw_error(env, "aiDispatch needs tier and callback");
    auto *work = new (std::nothrow) AiWork();
    if (work == nullptr) return throw_error(env, "out of memory creating AI work");
    napi_get_value_int32(env, args[0], &work->tier);
    napi_value callback = args[argc - 1];
    work->legacy_no_probe = argc < 3;
    if (argc >= 3) {
        napi_get_value_uint32(env, args[1], &work->resolved_symbols);
    }
    if (napi_create_reference(env, callback, 1, &work->callback_ref) != napi_ok) {
        delete work;
        return throw_error(env, "napi_create_reference failed");
    }
    napi_value resource_name;
    napi_create_string_utf8(env, "AuroraOhosAiWork", NAPI_AUTO_LENGTH, &resource_name);
    if (napi_create_async_work(env, nullptr, resource_name, execute_ai, complete_ai, work,
                               &work->work) != napi_ok) {
        napi_delete_reference(env, work->callback_ref);
        delete work;
        return throw_error(env, "napi_create_async_work failed");
    }
    if (napi_queue_async_work(env, work->work) != napi_ok) {
        napi_delete_reference(env, work->callback_ref);
        napi_delete_async_work(env, work->work);
        delete work;
        return throw_error(env, "napi_queue_async_work failed");
    }
    return status_code(env, AURORA_STATUS_OK);
}

/* ---- XComponent / OH_NativeWindow surface lifecycle --------------------- */

enum class SurfaceState { Detached, Ready, Lost };

struct SurfaceBox {
    OH_NativeXComponent *component = nullptr;
    OH_NativeWindow *window = nullptr;
    SurfaceState state = SurfaceState::Detached;
    uint32_t generation = 0;
    uint32_t width = 0;
    uint32_t height = 0;
};

static std::mutex g_surface_mutex;
static std::unordered_map<napi_env, SurfaceBox *> g_surfaces;

static void release_surface(SurfaceBox *surface) {
    if (surface == nullptr) return;
    if (surface->window != nullptr) {
        OH_NativeWindow_DestroyNativeWindow(surface->window);
        surface->window = nullptr;
    }
    surface->state = SurfaceState::Lost;
    // The component identity is kept: a destroyed surface may be rebuilt for
    // the same XComponent, and the next OnSurfaceCreated must match it.
}

/* OH_NativeXComponent_Callback v1: the only place a native window is acquired
 * or released. Each callback releases the previous generation before binding
 * a new one, so a stale frame can never be presented on a newer swapchain. */
static void OnSurfaceCreated(OH_NativeXComponent *component, void *window) {
    std::lock_guard<std::mutex> guard(g_surface_mutex);
    for (auto &entry : g_surfaces) {
        SurfaceBox *surface = entry.second;
        if (surface == nullptr || surface->component != component) continue;
        release_surface(surface);
        surface->window = OH_NativeWindow_CreateNativeWindow(window);
        surface->component = component;
        surface->state = surface->window == nullptr ? SurfaceState::Lost : SurfaceState::Ready;
        surface->generation++;
    }
}

static void OnSurfaceChanged(OH_NativeXComponent *component, void *window,
                             uint64_t width, uint64_t height) {
    std::lock_guard<std::mutex> guard(g_surface_mutex);
    for (auto &entry : g_surfaces) {
        SurfaceBox *surface = entry.second;
        if (surface == nullptr || surface->component != component) continue;
        release_surface(surface);
        surface->window = OH_NativeWindow_CreateNativeWindow(window);
        surface->component = component;
        surface->width = static_cast<uint32_t>(width);
        surface->height = static_cast<uint32_t>(height);
        surface->state = surface->window == nullptr ? SurfaceState::Lost : SurfaceState::Ready;
        surface->generation++;
    }
}

static void OnSurfaceDestroyed(OH_NativeXComponent *component, void *window) {
    (void)window;
    std::lock_guard<std::mutex> guard(g_surface_mutex);
    for (auto &entry : g_surfaces) {
        SurfaceBox *surface = entry.second;
        if (surface != nullptr && surface->component == component) release_surface(surface);
    }
}

// C++17 aggregate initialization (no designated initializers): the OHOS
// struct's field order is created / changed / destroyed.
static OH_NativeXComponent_Callback g_xcomponent_callback = {
    OnSurfaceCreated,
    OnSurfaceChanged,
    OnSurfaceDestroyed,
};

/** registerXComponent(xComponentNativePtr: bigint): void
 *  Binds an ArkUI XComponent's native pointer. The ArkTS side owns the
 *  XComponent; this module only holds a native-window reference for the
 *  lifetime of the surface generation. */
static napi_value register_xcomponent(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1] = {nullptr};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
    if (argc < 1) return throw_error(env, "registerXComponent needs a native pointer");
    uint64_t address = read_u64(env, args[0]);
    if (address == 0) return throw_error(env, "null XComponent pointer");

    std::lock_guard<std::mutex> guard(g_surface_mutex);
    auto *surface = new (std::nothrow) SurfaceBox();
    if (surface == nullptr) return throw_error(env, "out of memory creating surface");
    auto *component = reinterpret_cast<OH_NativeXComponent *>(static_cast<uintptr_t>(address));
    surface->component = component;
    auto existing = g_surfaces.find(env);
    if (existing != g_surfaces.end()) {
        release_surface(existing->second);
        delete existing->second;
        existing->second = surface;
    } else {
        g_surfaces.emplace(env, surface);
    }
    // Register after the map holds the slot so an immediate OnSurfaceCreated
    // callback finds it.
    OH_NativeXComponent_RegisterCallback(component, &g_xcomponent_callback);
    return status_code(env, AURORA_STATUS_OK);
}

static napi_value surface_state(napi_env env, napi_callback_info /*info*/) {
    std::lock_guard<std::mutex> guard(g_surface_mutex);
    auto it = g_surfaces.find(env);
    uint32_t state = it == g_surfaces.end() || it->second == nullptr
                   ? 0u
                   : static_cast<uint32_t>(it->second->state);
    napi_value out;
    napi_create_uint32(env, state, &out);
    return out;
}

static void cleanup_env(napi_env env, void * /*data*/) {
    std::lock_guard<std::mutex> guard(g_surface_mutex);
    auto it = g_surfaces.find(env);
    if (it != g_surfaces.end()) {
        release_surface(it->second);
        delete it->second;
        g_surfaces.erase(it);
    }
}

/* ---- module registration ------------------------------------------------ */

static napi_value init(napi_env env, napi_value exports) {
    struct Entry { const char *name; napi_callback fn; };
    static const Entry entries[] = {
        {"createSession", create_session},
        {"destroySession", destroy_session},
        {"capabilitiesJson", capabilities},
        {"declareBackend", declare_backend},
        {"selectBackend", select_backend},
        {"processRgba8", process_rgba},
        {"aiDispatch", ai_dispatch},
        // Compatibility alias used by the existing AuroraBridge.ets wrapper.
        {"nnrtDispatch", ai_dispatch},
        {"notifyThermal", notify_thermal},
        {"notifyMemoryPressure", notify_memory},
        {"createCancelToken", create_cancel_token},
        {"cancelToken", cancel_token},
        {"destroyCancelToken", destroy_cancel_token},
        {"registerXComponent", register_xcomponent},
        {"surfaceState", surface_state},
    };
    for (const auto &entry : entries) {
        napi_value fn;
        napi_create_function(env, entry.name, NAPI_AUTO_LENGTH, entry.fn, nullptr, &fn);
        napi_set_named_property(env, exports, entry.name, fn);
    }
    napi_add_env_cleanup_hook(env, cleanup_env, nullptr);
    return exports;
}

NAPI_MODULE(NODE_GYP_MODULE_NAME, init)

} // namespace aurora_ohos
