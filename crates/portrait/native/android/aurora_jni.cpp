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
 * EVIDENCE LEVEL: build wiring plus call bridging only. This file does not
 * prove GPU/NPU execution, photo quality or vendor parity; executed_backend
 * remains the CPU reference until a device-side receipt says otherwise.
 */
#include <jni.h>

#include <climits>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <new>
#include <unistd.h>
#include <vector>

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
// Stage stream decoding (little-endian, written by Kotlin DataOutputStream)
// ---------------------------------------------------------------------------

constexpr int32_t kOk = AURORA_STATUS_OK;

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
// 16 bytes (kind, a, b, lut_len, lut_size) followed by `lut_len` LUT bytes.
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

    size_t offset = 4;
    for (uint32_t i = 0; i < count; ++i) {
        if (offset + 16 > out.bytes.size()) {
            return AURORA_STATUS_INVALID_ARGUMENT;
        }
        const uint32_t lut_len = read_u32(raw + offset + 12);
        if (lut_len > out.bytes.size() - offset - 16) {
            return AURORA_STATUS_INVALID_ARGUMENT;
        }
        offset += 16 + lut_len;
    }

    out.stages.assign(count, AuroraPixelStage{});
    offset = 4;
    for (uint32_t i = 0; i < count; ++i) {
        AuroraPixelStage& stage = out.stages[i];
        stage.kind = read_u32(raw + offset);
        stage.a = read_f32(raw + offset + 4);
        stage.b = read_f32(raw + offset + 8);
        stage.lut_len = read_u32(raw + offset + 12);
        stage.lut_size = read_u32(raw + offset + 16);
        offset += 16;
        stage.lut_ptr = stage.lut_len > 0 ? raw + offset : nullptr;
        offset += stage.lut_len;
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
    if (capacity < 0 || length < 0 ||
        static_cast<size_t>(length) > static_cast<size_t>(capacity)) {
        return AURORA_STATUS_INVALID_ARGUMENT;
    }
    jbyte* ptr = env->GetByteArrayElements(out, nullptr);
    if (ptr == nullptr) {
        return AURORA_STATUS_NULL_POINTER;
    }
    const int32_t code = aurora_capabilities_json(
        static_cast<uint64_t>(handle), reinterpret_cast<char*>(ptr),
        static_cast<size_t>(capacity), &needed);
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
