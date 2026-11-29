/*
 * Aurora Portrait stable C ABI.
 *
 * Mirrors crates/portrait/src/mobile_ffi.rs. All handles and tokens are opaque
 * uint64 values; all pixel memory is owned by the caller. Every entry point
 * catches Rust panics and returns a status code. No unwind crosses this ABI.
 *
 * Evidence level: DESIGNED / SYNTHETIC_OK on the Windows host. No GPU, NPU,
 * photo, or vendor-parity claim is implied by this header. The dispatch plan
 * (aurora_portrait_select_backend) is a decision only; the only executable
 * pixel path is the CPU reference, and AuroraDispatchInfo.executed_backend
 * reports that explicitly.
 */
#ifndef AURORA_PORTRAIT_FFI_H
#define AURORA_PORTRAIT_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AURORA_ABI_VERSION 1u
#define AURORA_MAX_STAGES 64u

/* Execution modes */
#define AURORA_MODE_SESSION_DEFAULT (-1)
#define AURORA_MODE_STRICT 0
#define AURORA_MODE_AUTO_FALLBACK 1

/* Pixel stage tags */
#define AURORA_STAGE_BRIGHTNESS 0u
#define AURORA_STAGE_WHITEN 1u
#define AURORA_STAGE_ROSY 2u
#define AURORA_STAGE_TEMPERATURE 3u
#define AURORA_STAGE_SATURATION 4u
#define AURORA_STAGE_LUT1D 5u
#define AURORA_STAGE_LUT3D 6u

/* Status codes (must match AuroraStatus in mobile_ffi.rs) */
#define AURORA_STATUS_OK 0
#define AURORA_STATUS_NULL_POINTER 1
#define AURORA_STATUS_INVALID_HANDLE 2
#define AURORA_STATUS_INVALID_ARGUMENT 3
#define AURORA_STATUS_BUFFER_TOO_SMALL 4
#define AURORA_STATUS_STRICT_REJECTED 5
#define AURORA_STATUS_CANCELLED 6
#define AURORA_STATUS_MODE_UNSUPPORTED 7
#define AURORA_STATUS_PANIC 8
#define AURORA_STATUS_INTERNAL 9
#define AURORA_STATUS_BUDGET_EXHAUSTED 10

typedef enum AuroraThermalState {
    AURORA_THERMAL_NOMINAL = 0,
    AURORA_THERMAL_FAIR = 1,
    AURORA_THERMAL_SERIOUS = 2,
    AURORA_THERMAL_CRITICAL = 3
} AuroraThermalState;

typedef enum AuroraMemoryPressure {
    AURORA_MEMORY_NORMAL = 0,
    AURORA_MEMORY_WARNING = 1,
    AURORA_MEMORY_CRITICAL = 2
} AuroraMemoryPressure;

/* Dispatch target backends. Codes are a plan vocabulary shared with the
 * native hosts; a code alone does not prove that hardware executed pixels. */
#define AURORA_BACKEND_AUTO (-1) /* "no explicit request" for preferred_backend */
#define AURORA_BACKEND_CPU 0
#define AURORA_BACKEND_METAL 1
#define AURORA_BACKEND_VULKAN 2
#define AURORA_BACKEND_QNN 3
#define AURORA_BACKEND_NNRT 4
#define AURORA_BACKEND_CPU_BIT 1u /* always set in AuroraDispatchInfo.available_mask */

/* Dispatch plan reasons (must match AuroraDispatchReason in mobile_ffi.rs) */
#define AURORA_REASON_SELECTED_REQUESTED 0
#define AURORA_REASON_SELECTED_AUTO_PRIORITY 1
#define AURORA_REASON_CPU_REFERENCE_BASELINE 2
#define AURORA_REASON_FALLBACK_UNAVAILABLE 3
#define AURORA_REASON_FALLBACK_THERMAL 4
#define AURORA_REASON_FALLBACK_MEMORY 5
#define AURORA_REASON_REJECTED_UNAVAILABLE 6
#define AURORA_REASON_REJECTED_THERMAL 7
#define AURORA_REASON_REJECTED_MEMORY 8

typedef struct AuroraDispatchInfo {
    int32_t requested_backend;  /* AURORA_BACKEND_* or AURORA_BACKEND_AUTO */
    int32_t selected_backend;   /* planned backend, -1 if the plan was rejected */
    int32_t executed_backend;   /* backend that ran pixels, -1 if nothing ran */
    int32_t reason;             /* AURORA_REASON_* */
    int32_t thermal;            /* AuroraThermalState */
    int32_t memory_pressure;    /* AuroraMemoryPressure */
    uint32_t strict;            /* 1 when the recorded decision ran in Strict mode */
    uint32_t fallback_used;     /* 1 when the requested backend was not selected */
    uint32_t throttled;         /* 1 when thermal/memory reduced budget_percent */
    uint32_t budget_percent;    /* 0..100 usable share of the declared budget */
    uint32_t max_inflight;      /* concurrent dispatches allowed (>= 1) */
    uint32_t available_mask;    /* bit per AURORA_BACKEND_* declared by the host */
} AuroraDispatchInfo;

typedef struct AuroraPixelStage {
    uint32_t kind;
    float a;
    float b;
    const uint8_t *lut_ptr; /* borrowed for the duration of the call only */
    uint32_t lut_len;
    uint32_t lut_size;      /* 3D LUT size; 0 for other stages */
    uint32_t reserved;
} AuroraPixelStage;

typedef struct AuroraFusionRequest {
    uint32_t width;
    uint32_t height;
    uint32_t stage_count;
    const AuroraPixelStage *stages;
    uint64_t cancel_token;  /* 0 means no cancellation token */
    int32_t mode;           /* AURORA_MODE_* */
    uint32_t reserved;
} AuroraFusionRequest;

typedef struct AuroraBudget {
    uint64_t max_vram_bytes;
    uint64_t max_staging_bytes;
    uint32_t max_shared_mem_bytes;
    uint32_t max_threads_per_group;
    uint32_t max_concurrent_dispatches;
    uint32_t reserved;
} AuroraBudget;

typedef struct AuroraReceipt {
    uint32_t fused_stages;
    uint64_t pixel_count;
    uint32_t memory_passes;
    uint32_t tiled_fallback;
    uint32_t backend;       /* 0 = CPU reference */
    int32_t status_code;
    uint32_t reserved;
} AuroraReceipt;

/* Session lifecycle */
int32_t aurora_session_create(int32_t mode, uint64_t *out_handle);
int32_t aurora_session_destroy(uint64_t handle);
int32_t aurora_session_set_mode(uint64_t handle, int32_t mode);

/* Cancellation tokens */
int32_t aurora_cancel_token_create(uint64_t *out_token);
int32_t aurora_cancel_token_cancel(uint64_t token);
int32_t aurora_cancel_token_is_cancelled(uint64_t token, uint32_t *out_flag);
int32_t aurora_cancel_token_destroy(uint64_t token);

/* Thermal / memory pressure notifications */
int32_t aurora_notify_thermal_state(uint64_t handle, int32_t state);
int32_t aurora_notify_memory_pressure(uint64_t handle, int32_t pressure);
int32_t aurora_budget_snapshot(uint64_t handle, AuroraBudget *out_budget);
int32_t aurora_last_receipt(uint64_t handle, AuroraReceipt *out_receipt);

/* Device-aware dispatch plan.
 *
 * aurora_portrait_declare_backend reports whether the host can actually use a
 * backend. This is caller-reported capability, not an OS-name inference; the
 * CPU reference baseline (AURORA_BACKEND_CPU) is always available and cannot
 * be undeclared. `available` must be 0 or 1.
 *
 * aurora_portrait_select_backend picks the target backend for the next frame.
 * `mode` is AURORA_MODE_STRICT, AURORA_MODE_AUTO_FALLBACK or
 * AURORA_MODE_SESSION_DEFAULT. In AURORA_MODE_STRICT a requested hardware
 * backend that is undeclared or heat/pressure-limited yields
 * AURORA_STATUS_STRICT_REJECTED and *out_backend_code == -1; it never silently
 * falls back to CPU. In AURORA_MODE_AUTO_FALLBACK it degrades along the
 * declared priority order and records why. This never executes pixels.
 *
 * aurora_portrait_last_dispatch_info reports the last plan merged with the
 * session's live thermal/memory state. executed_backend == AURORA_BACKEND_CPU
 * while the bridge still runs the byte-exact CPU reference only.
 */
int32_t aurora_portrait_declare_backend(uint64_t handle, int32_t backend,
                                        uint32_t available);
int32_t aurora_portrait_select_backend(uint64_t handle, int32_t preferred_backend,
                                       int32_t mode, int32_t *out_backend_code);
int32_t aurora_portrait_last_dispatch_info(uint64_t handle,
                                           AuroraDispatchInfo *out_info);

/* Capability probe: call with NULL/0 to learn required size in out_len. */
int32_t aurora_capabilities_json(uint64_t handle, char *out_json,
                                 size_t capacity, size_t *out_len);

/* Single-pass fused RGBA8 processing. src and dst must each be
 * width * height * 4 bytes and must not alias. */
int32_t aurora_process_rgba8(uint64_t handle,
                             const AuroraFusionRequest *request,
                             const uint8_t *src_rgba8,
                             uint8_t *dst_rgba8);

/* Static NUL-terminated status name; never freed. */
const char *aurora_status_name(int32_t code);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AURORA_PORTRAIT_FFI_H */
