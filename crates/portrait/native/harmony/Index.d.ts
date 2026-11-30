/**
 * Aurora Portrait — HarmonyOS NEXT Node-API bridge (libaurora_portrait_ohos.so).
 *
 * Mirrors the C ABI in `native/include/aurora_portrait_ffi.h`. All heavy work
 * is queued with `napi_create_async_work`; the ArkTS UI thread only enqueues.
 * No Android JNI/QNN/ADPF concept is exposed here.
 */

export const AURORA_STATUS_OK: number;
export const AURORA_STATUS_STRICT_REJECTED: number;
export const AURORA_STATUS_CANCELLED: number;
export const AURORA_STATUS_MODE_UNSUPPORTED: number;
export const AURORA_MODE_SESSION_DEFAULT: number;
export const AURORA_MODE_STRICT: number;
export const AURORA_MODE_AUTO_FALLBACK: number;

export const AURORA_BACKEND_AUTO: number;
export const AURORA_BACKEND_CPU: number;
export const AURORA_BACKEND_METAL: number;
export const AURORA_BACKEND_VULKAN: number;
export const AURORA_BACKEND_NNRT: number;

/** Stable stage tags (must match aurora_portrait_ffi.h). */
export const AURORA_STAGE_BRIGHTNESS: number;
export const AURORA_STAGE_WHITEN: number;
export const AURORA_STAGE_ROSY: number;
export const AURORA_STAGE_TEMPERATURE: number;
export const AURORA_STAGE_SATURATION: number;
export const AURORA_STAGE_LUT1D: number;
export const AURORA_STAGE_LUT3D: number;

export interface AuroraPixelStage {
  kind: number;
  a: number;
  b: number;
  lutSize: number;
  lut?: Uint8Array;
}

export interface AuroraReceipt {
  fusedStages: number;
  pixelCount: bigint;
  memoryPasses: number;
  tiledFallback: number;
  /** Backend that actually wrote pixels; 0 = CPU reference, 2 = Vulkan, and
   * 0xFFFFFFFF (read as -1) when nothing wrote them (Strict refusal/cancel). */
  backend: number;
  /** 1 only when the whole frame's vkQueueSubmit + fence wait completed and its
   * rows were read back. 0 whenever the frame failed, was refused in Strict
   * mode or was cancelled — never a partial-frame claim. */
  vulkanSubmitted: number;
  vulkanCompleted: number;
  dispatchCalls: number;
  /** Row tiles the frame was split into (1 when the whole frame was bound). */
  tileCount: number;
  groupCountX: number;
  groupCountY: number;
  /** 1 when the frame ran under Strict mode. */
  strict: number;
}

/** Opaque handle to a Rust session. Never inspect or serialize it. */
export interface AuroraNativeSession {}

export type StatusCallback = (code: number) => void;
export type ProcessCallback = (code: number, receipt: AuroraReceipt) => void;

export interface AuroraNapiBridge {
  /** Create a session. `mode` is AURORA_MODE_STRICT or AUTO_FALLBACK. */
  createSession(mode?: number): AuroraNativeSession;
  destroySession(session: AuroraNativeSession): number;
  capabilitiesJson(session: AuroraNativeSession): string;

  /** Declare a caller-verified accelerator. Never inferred from the OS name. */
  declareBackend(session: AuroraNativeSession, backend: number, available: number): number;
  /** Plan a backend; returns the selected code, or a negative status on refusal. */
  selectBackend(
    session: AuroraNativeSession,
    preferredBackend: number,
    mode: number,
  ): number;

  /**
   * Queue a fused RGBA8 pass on a libuv worker. `shaderModule` holds SPIR-V
   * compiled from pixel_fusion_ohos.comp; without it Strict mode refuses the
   * frame and AutoFallback runs the byte-exact CPU reference.
   * `stagingBudgetBytes` bounds the tile-local src+dst pair (0 = whole frame);
   * a nonzero budget smaller than one row pair is refused.
   * At most 16 stages (the fused descriptor array size).
   */
  processRgba8(
    session: AuroraNativeSession,
    width: number,
    height: number,
    src: Uint8Array,
    stages: AuroraPixelStage[],
    callback: ProcessCallback,
    mode?: number,
    cancelToken?: bigint,
    shaderModule?: Uint8Array,
    stagingBudgetBytes?: bigint,
  ): number;

  /**
   * AI tier: 0=MindSpore Lite Kit, 1=NNRt, 2=CANN Kit (Kirin NPU only).
   * `resolvedSymbols` is the count from the host's official OHOS SDK symbol
   * probe; fewer than 4 means the tier is unsupported. Queues a dedicated
   * serialized worker; never claims NPU execution.
   */
  aiDispatch(tier: number, resolvedSymbols: number, callback: StatusCallback): number;

  /** Legacy two-argument form. Queues the worker but reports
   * AURORA_STATUS_MODE_UNSUPPORTED because no symbol probe backs the tier. */
  nnrtDispatch(tier: number, callback: StatusCallback): number;

  notifyThermal(session: AuroraNativeSession, state: number): number;
  notifyMemoryPressure(session: AuroraNativeSession, pressure: number): number;

  createCancelToken(): bigint;
  cancelToken(token: bigint): number;
  destroyCancelToken(token: bigint): number;

  /** Bind an XComponent native pointer; lifetime ends at env cleanup. */
  registerXComponent(nativePtr: bigint): number;
  /** 0=detached, 1=ready, 2=lost. */
  surfaceState(): number;
}

declare const auroraNapi: AuroraNapiBridge;
export default auroraNapi;
