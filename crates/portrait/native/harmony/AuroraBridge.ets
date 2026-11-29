/*
 * Aurora Portrait HarmonyOS NEXT ArkTS bridge.
 *
 * Strictly independent of Android: no JNI, no AHardwareBuffer, no QAIRT/QNN,
 * no ADPF. UI code only enqueues work through Node-API; heavy computation runs
 * on libuv workers inside aurora_napi.cpp. XComponent provides the OHOS native
 * surface; this file never writes to user photos, sidecars or export targets.
 *
 * Evidence level: DESIGNED. Tier availability is supplied by the native host;
 * no NNRt/CANN/MindSpore execution is claimed by this wrapper.
 */

import { BusinessError } from '@kit.BasicServicesKit';
import { image } from '@kit.ImageKit';
import { emitter } from '@kit.BasicServicesKit';
import { taskpool } from '@kit.ArkTS';
import auroraNapi from 'libaurora_portrait_ohos.so';

export const AURORA_STATUS_OK: number = 0;
export const AURORA_STATUS_STRICT_REJECTED: number = 5;
export const AURORA_STATUS_CANCELLED: number = 6;
export const AURORA_STATUS_MODE_UNSUPPORTED: number = 7;
export const AURORA_MODE_STRICT: number = 0;
export const AURORA_MODE_AUTO_FALLBACK: number = 1;

/** Backend that actually wrote the pixels (mirrors aurora_portrait_ffi.h). */
export const AURORA_BACKEND_CPU: number = 0;
export const AURORA_BACKEND_VULKAN: number = 2;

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
  /** 0 = CPU reference, 2 = Vulkan; -1 when nothing wrote the pixels (Strict
   * refusal or cancellation). Never a plan. */
  backend: number;
  /** 1 only when the whole frame's submission completed and was read back;
   * 0 on failure, Strict refusal or cancellation. */
  vulkanSubmitted: number;
  vulkanCompleted: number;
  dispatchCalls: number;
  tileCount: number;
  groupCountX: number;
  groupCountY: number;
  /** 1 when the frame ran under Strict mode. */
  strict: number;
}

export enum OhosAiTier {
  MINDSPORE_LITE_KIT = 0,
  NNRT = 1,
  CANN_KIT = 2,
}

/** Capability grade per tier, ordered like `OhosAiTierGrade` in Rust. */
export enum OhosAiTierGrade {
  UNAVAILABLE = 0,
  SYMBOL_INCOMPLETE = 1,
  GRAPH_BUILD_ONLY = 2,
  RUNTIME_READY = 3,
  MODEL_VERIFIED = 4,
}

/** Symbols each tier's SDK table must resolve before the worker may run. */
export const OHOS_AI_REQUIRED_SYMBOLS: number = 4;

/** Native session owner. `nativeSession` is an opaque Node-API external. */
export class AuroraPortraitBridge {
  private nativeSession: object | undefined;
  private readonly strict: boolean;

  constructor(strict: boolean = true) {
    this.strict = strict;
    this.nativeSession = auroraNapi.createSession(
      strict ? AURORA_MODE_STRICT : AURORA_MODE_AUTO_FALLBACK
    );
  }

  /** Whether this bridge runs frames in Strict mode (no CPU substitution). */
  isStrict(): boolean {
    return this.strict;
  }

  close(): void {
    if (this.nativeSession !== undefined) {
      auroraNapi.destroySession(this.nativeSession);
      this.nativeSession = undefined;
    }
  }

  capabilitiesJson(): string {
    this.assertOpen();
    return auroraNapi.capabilitiesJson(this.nativeSession!) as string;
  }

  /**
   * Queue a fused RGBA8 pass on a native worker. The ArkTS UI thread returns
   * immediately; `onDone` runs on the event loop after native completion.
   *
   * In Strict mode a frame the Vulkan path cannot complete is refused with
   * AURORA_STATUS_STRICT_REJECTED and `dst` is left untouched; in
   * AutoFallback mode the byte-exact CPU reference writes it and the receipt's
   * `backend` says CPU. `shaderModule` is the SPIR-V produced by
   * scripts/build_ohos_native.ps1; without it no dispatch is attempted.
   * `stagingBudgetBytes` bounds the tile-local buffers (0 = whole frame).
   */
  processRgba8(
    width: number,
    height: number,
    src: Uint8Array,
    stages: AuroraPixelStage[],
    onDone: (code: number, receipt: AuroraReceipt) => void,
    mode: number = -1,
    cancelToken: bigint = 0n,
    shaderModule?: Uint8Array,
    stagingBudgetBytes: bigint = 0n,
  ): void {
    this.assertOpen();
    if (width <= 0 || height <= 0 || stages.length === 0 || stages.length > 16) {
      throw new Error('invalid Aurora fusion request (1..16 stages)');
    }
    if (src.byteLength !== width * height * 4) {
      throw new Error('source buffer must be width*height*4 RGBA8');
    }
    auroraNapi.processRgba8(
      this.nativeSession!, width, height, src, stages, onDone, mode, cancelToken,
      shaderModule, stagingBudgetBytes
    );
  }

  /**
   * Run a tier's worker on the serialized native worker. NNRt's official API is
   * synchronous/blocking and has composition concurrency limits, so inference
   * never runs on the UI thread. `resolvedSymbols` is the count from the host's
   * official SDK probe; fewer than OHOS_AI_REQUIRED_SYMBOLS means the tier is
   * unsupported and the callback receives AURORA_STATUS_MODE_UNSUPPORTED.
   */
  dispatchAi(
    tier: OhosAiTier,
    resolvedSymbols: number,
    onDone: (code: number) => void,
  ): void {
    auroraNapi.aiDispatch(tier as number, resolvedSymbols, onDone);
  }

  /** Grade one tier from a resolved-symbol count and the model state. */
  static gradeAiTier(
    resolvedSymbols: number,
    modelCompiled: boolean,
    modelVerified: boolean,
  ): OhosAiTierGrade {
    if (resolvedSymbols <= 0) {
      return OhosAiTierGrade.UNAVAILABLE;
    }
    if (resolvedSymbols < OHOS_AI_REQUIRED_SYMBOLS) {
      return OhosAiTierGrade.SYMBOL_INCOMPLETE;
    }
    if (!modelCompiled || !modelVerified) {
      return OhosAiTierGrade.RUNTIME_READY;
    }
    return OhosAiTierGrade.MODEL_VERIFIED;
  }

  /**
   * First tier whose SDK surface is fully resolved, in preference order
   * (MindSpore Lite Kit, NNRt, CANN Kit). `resolved` is one count per tier as
   * returned by the host's symbol probe; a tier that needs a Kirin NPU is only
   * offered when `kirinNpuSupported` is true.
   */
  static selectAiTier(
    resolved: number[],
    kirinNpuSupported: boolean,
    modelCompiled: boolean,
    modelVerified: boolean,
  ): OhosAiTier | undefined {
    for (let tier = 0; tier <= 2; tier++) {
      if (tier === (OhosAiTier.CANN_KIT as number) && !kirinNpuSupported) {
        continue;
      }
      const count = tier < resolved.length ? resolved[tier] : 0;
      if (AuroraPortraitBridge.gradeAiTier(count, modelCompiled, modelVerified)
          >= OhosAiTierGrade.RUNTIME_READY) {
        return tier as OhosAiTier;
      }
    }
    return undefined;
  }

  notifyThermal(state: number): void {
    this.assertOpen();
    auroraNapi.notifyThermal(this.nativeSession!, state);
  }

  notifyMemoryPressure(pressure: number): void {
    this.assertOpen();
    auroraNapi.notifyMemoryPressure(this.nativeSession!, pressure);
  }

  /** Decode a caller-provided image bytes to RGBA8 in memory. No source file
   * is modified, and no EXIF/GPS is copied into the processing buffer. */
  static decodeRgba8(bytes: Uint8Array, maxDimension: number): Promise<Uint8Array> {
    return taskpool.execute(async (): Promise<Uint8Array> => {
      const source: image.ImageSource = image.createImageSource(bytes.buffer.slice(
        bytes.byteOffset, bytes.byteOffset + bytes.byteLength
      ) as ArrayBuffer);
      const opts: image.DecodingOptions = {
        desiredSize: { width: maxDimension, height: maxDimension },
        desiredPixelFormat: image.PixelMapFormat.RGBA_8888,
      };
      const pixelMap: image.PixelMap = await source.createPixelMap(opts);
      const info = await pixelMap.getImageInfo();
      const out = new Uint8Array(info.size.width * info.size.height * 4);
      await pixelMap.readPixelsToBuffer(out.buffer);
      pixelMap.release();
      source.release();
      return out;
    }) as Promise<Uint8Array>;
  }

  private assertOpen(): void {
    if (this.nativeSession === undefined) {
      throw new Error('Aurora session is closed');
    }
  }
}

/**
 * ArkUI component that embeds an OHOS XComponent surface. The native bridge
 * receives only buffer bytes; presentation/event handling stays on ArkUI.
 *
 * `aboutToDisappear` closes the native session; the native env cleanup hook
 * releases the surface's native window when the XComponent is torn down with
 * it, so no GPU object outlives its surface generation.
 */
@Entry
@Component
export struct AuroraXComponentPreview {
  @State private status: string = 'DESIGNED';
  private bridge: AuroraPortraitBridge = new AuroraPortraitBridge(true);

  aboutToAppear(): void {
    const handler = emitter.createRunner('aurora.preview', 1);
    emitter.emit({ eventId: 1 }, {
      data: { message: 'aurora native surface ready' }
    });
    handler.cancel();
  }

  aboutToDisappear(): void {
    this.bridge.close();
  }

  build() {
    Column() {
      XComponent({
        id: 'aurora_surface',
        type: XComponentType.SURFACE,
        libraryname: 'aurora_portrait_ohos'
      })
        .width('100%')
        .height('70%')
        .onLoad(() => {
          this.status = this.bridge.isStrict() ? 'STRICT' : 'AUTO_FALLBACK';
        })
      Text(`Aurora Portrait: ${this.status}`)
        .fontSize(14)
        .margin(8)
    }
    .width('100%')
    .height('100%')
  }
}
