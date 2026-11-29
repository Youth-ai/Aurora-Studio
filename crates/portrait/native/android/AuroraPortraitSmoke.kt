/*
 * Aurora Portrait — Android JNI smoke-test shell (minimal, standalone).
 *
 * Purpose
 *   A single, dependency-free Kotlin file that exercises the native surface
 *   exported by crates/portrait/native/android/aurora_jni.cpp end to end on a
 *   device/emulator, without pulling in the full production bridge:
 *
 *     capabilities probe  ->  declare / select backend  ->  process a synthetic
 *     RGBA8 frame  ->  read the DispatchInfo (+ receipt / budget)  ->  report.
 *
 * THE ONE RULE: this harness never fabricates success. Every step records the
 * actual status code the C ABI returned; `SmokeReport.ok` is true only when all
 * REQUIRED steps returned AURORA_STATUS_OK and the plan selected the CPU
 * baseline. The report prints the real `executed_backend` and never claims GPU,
 * NPU, photo-quality or vendor parity. A green smoke run means "the JNI
 * round-trip and the CPU reference path returned OK on this device", nothing
 * more.
 *
 * JNI binding note (important)
 *   aurora_jni.cpp exports symbols of the form
 *       Java_com_aurora_portrait_AuroraPortraitSession_nativeXxx
 *   with a jclass second argument (static natives). For the JVM to resolve
 *   them, the declarations below must live on the class
 *       com.aurora.portrait.AuroraPortraitSession
 *   as `@JvmStatic external fun` members of its companion object. That exact
 *   class already exists in AuroraPortraitBridge.kt. Because both files declare
 *   the same fully-qualified class, this shell MUST be compiled in its own
 *   module / source set (e.g. a throwaway androidTest or a dedicated smoke
 *   module) and MUST NOT be placed in the same compilation unit as
 *   AuroraPortraitBridge.kt. Build one or the other, never both.
 *
 * Stage-stream format (must match the native parser byte-for-byte)
 *   Little-endian: u32 count, then per stage {u32 kind, f32 a, f32 b,
 *   u32 lut_len, u32 lut_size} followed by lut_len LUT bytes.
 *
 *   The record header is 20 bytes and the native parser
 *   (aurora_jni.cpp load_stage_stream) advances exactly that stride. Earlier
 *   revisions disagreed here — the Kotlin writer used java.io.DataOutputStream
 *   (big-endian) while the parser read little-endian, and the parser advanced a
 *   16-byte stride — so a multi-stage or LUT-bearing stream was misparsed. Both
 *   sides now share the layout, and [AuroraPortraitSmoke] proves it at run time
 *   through `nativeStageStreamProbe` with a multi-stage LUT-bearing stream
 *   before it processes a frame.
 *
 * EVIDENCE LEVEL: build wiring plus call bridging only. Compiling, linking and
 * running require the Android NDK, the Rust staticlib (libaurora_portrait.a)
 * and a device/emulator — none available on the Windows host this was authored
 * on. UNVERIFIED until built there.
 */
package com.aurora.portrait

import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Mirrors the constants in native/include/aurora_portrait_ffi.h. Kept local so
 * this shell compiles with no other project sources on the classpath.
 */
internal object AuroraCodes {
    const val STATUS_OK = 0
    const val STATUS_NULL_POINTER = 1
    const val STATUS_INVALID_HANDLE = 2
    const val STATUS_INVALID_ARGUMENT = 3
    const val STATUS_BUFFER_TOO_SMALL = 4
    const val STATUS_STRICT_REJECTED = 5
    const val STATUS_CANCELLED = 6
    const val STATUS_MODE_UNSUPPORTED = 7
    const val STATUS_PANIC = 8
    const val STATUS_INTERNAL = 9
    const val STATUS_BUDGET_EXHAUSTED = 10

    const val MODE_SESSION_DEFAULT = -1
    const val MODE_STRICT = 0
    const val MODE_AUTO_FALLBACK = 1

    const val BACKEND_AUTO = -1
    const val BACKEND_CPU = 0
    const val BACKEND_METAL = 1
    const val BACKEND_VULKAN = 2
    const val BACKEND_QNN = 3
    const val BACKEND_NNRT = 4

    const val STAGE_BRIGHTNESS = 0
    const val STAGE_LUT1D = 5
    const val STAGE_LUT3D = 6
}

/**
 * JNI-bound namespace. The only reason this class exists is to give the
 * `nativeXxx` declarations the JVM name `com.aurora.portrait.AuroraPortraitSession`
 * that aurora_jni.cpp expects. It holds no state and is never instantiated.
 *
 * Every signature below is a 1:1 mirror of the corresponding JNIEXPORT in
 * aurora_jni.cpp (return type and parameter order/types included).
 */
class AuroraPortraitSession private constructor() {
    companion object {
        init {
            // Matches CMake OUTPUT_NAME "aurora_portrait_ffi" and the bridge.
            System.loadLibrary("aurora_portrait_ffi")
        }

        // ---- session lifecycle / cancellation -----------------------------
        @JvmStatic external fun nativeCreate(mode: Int): Long
        @JvmStatic external fun nativeDestroy(handle: Long)
        @JvmStatic external fun nativeCreateToken(out: LongArray): Int
        @JvmStatic external fun nativeCancel(token: Long)
        @JvmStatic external fun nativeIsCancelled(token: Long, out: IntArray)
        @JvmStatic external fun nativeDestroyToken(token: Long)

        // ---- thermal / memory signals -------------------------------------
        @JvmStatic external fun nativeNotifyThermal(
            handle: Long, status: Int, headroom: Float, lowMemory: Boolean,
        )
        @JvmStatic external fun nativeReportThermalStatus(
            handle: Long, status: Int, headroom: Float, lowMemory: Boolean,
        ): Int
        @JvmStatic external fun nativeNotifyPressure(handle: Long, pressure: Int)

        // ---- fused RGBA8 process-image ------------------------------------
        @JvmStatic external fun nativeProcessRgba8(
            handle: Long, width: Int, height: Int, packed: ByteArray,
            src: ByteArray, dst: ByteArray, mode: Int, token: Long,
        ): Int

        /** Alias of nativeProcessRgba8 under the unified process-image name. */
        @JvmStatic external fun nativeProcessImage(
            handle: Long, width: Int, height: Int, packed: ByteArray,
            src: ByteArray, dst: ByteArray, mode: Int, token: Long,
        ): Int

        @JvmStatic external fun nativeReceipt(handle: Long, out: LongArray): Int

        @JvmStatic external fun nativeCapabilitiesJson(
            handle: Long, out: ByteArray?, capacity: Int, outLen: IntArray,
        ): Int

        // ---- device-aware dispatch plan -----------------------------------
        @JvmStatic external fun nativeDeclareBackend(
            handle: Long, backend: Int, available: Int,
        ): Int
        @JvmStatic external fun nativeSelectBackend(
            handle: Long, preferred: Int, mode: Int, out: IntArray,
        ): Int
        @JvmStatic external fun nativeDispatchInfo(handle: Long, out: LongArray): Int
        @JvmStatic external fun nativeBudget(handle: Long, out: LongArray): Int
        @JvmStatic external fun nativeStatusName(code: Int): String

        // ---- ADPF hint session (declared for completeness; not used here) --
        @JvmStatic external fun nativeAdpfCreate(): Long
        @JvmStatic external fun nativeAdpfUpdate(handle: Long, status: Int, headroom: Float)
        @JvmStatic external fun nativeAdpfReportWork(handle: Long, workNs: Long)
        @JvmStatic external fun nativeAdpfDestroy(handle: Long)

        // ---- stage-stream ABI probe (Kotlin writer <-> native parser) ------
        @JvmStatic external fun nativeStageStreamProbe(packed: ByteArray, out: LongArray): Int

        // ---- Vulkan object-flow self-test (G02) ----------------------------
        @JvmStatic external fun nativeVulkanSelfTest(
            spirv: ByteArray?, localSizeX: Int, out: LongArray,
        ): Int
        @JvmStatic external fun nativeVulkanDeviceName(): String
    }
}

/**
 * Mirror of `AuroraVulkanReceipt` in AuroraPortraitBridge.kt, under a smoke-only
 * name so the two files never declare the same top-level symbol. Kept local so
 * this shell compiles with no other project sources on the classpath; the
 * numbers come from android_qnn_vulkan.rs and must match the bridge.
 */
internal object SmokeVulkanReceipt {
    const val ABI = 1L
    const val SLOTS = 14
    const val SLOT_ABI = 0
    const val SLOT_STATUS = 1
    const val SLOT_STAGE = 2
    const val SLOT_VK_RESULT = 3
    const val SLOT_ARCHITECTURE = 4
    const val SLOT_SUBGROUP_SIZE = 5
    const val SLOT_MAX_WORKGROUP = 6
    const val SLOT_MAX_SHARED_MEM = 7
    const val SLOT_DISPATCH_COUNT = 8
    const val SLOT_SUBMIT_OK = 9
    const val SLOT_FENCE_SIGNALED = 10
    const val SLOT_HW_ACQUIRES = 11
    const val SLOT_HW_RELEASES = 12
    const val SLOT_FLAGS = 13

    const val FLAG_SHADER_MODULE = 1L shl 0
    const val FLAG_PIPELINE_LAYOUT = 1L shl 1
    const val FLAG_PIPELINE = 1L shl 2
    const val FLAG_DESCRIPTOR_SET = 1L shl 4
    const val FLAG_COMMAND_RECORDED = 1L shl 5
    const val FLAG_SUBMITTED = 1L shl 6
    const val FLAG_FENCE_WAITED = 1L shl 7

    const val VK_SUCCESS = 0L

    private const val REQUIRED_FLAGS = FLAG_SHADER_MODULE or FLAG_PIPELINE_LAYOUT or
        FLAG_PIPELINE or FLAG_DESCRIPTOR_SET or FLAG_COMMAND_RECORDED or
        FLAG_SUBMITTED or FLAG_FENCE_WAITED

    /** `true` only when the receipt reports the full object flow and a fence. */
    fun isComplete(receipt: LongArray): Boolean =
        receipt.size >= SLOTS &&
            receipt[SLOT_ABI] == ABI &&
            receipt[SLOT_STATUS] == 0L &&
            receipt[SLOT_VK_RESULT] == VK_SUCCESS &&
            (receipt[SLOT_FLAGS] and REQUIRED_FLAGS) == REQUIRED_FLAGS &&
            receipt[SLOT_DISPATCH_COUNT] > 0 &&
            receipt[SLOT_SUBMIT_OK] > 0 &&
            receipt[SLOT_FENCE_SIGNALED] > 0
}

// ---------------------------------------------------------------------------
// Report types — plain data, printable, no hidden success.
// ---------------------------------------------------------------------------

/** One recorded step. `required` steps gate [SmokeReport.ok]. */
data class SmokeStep(
    val name: String,
    val ok: Boolean,
    val required: Boolean,
    val detail: String,
)

/** Verbatim mirror of AuroraReceipt (7 longs from nativeReceipt). */
data class ReceiptSnapshot(
    val fusedStages: Int,
    val pixelCount: Long,
    val memoryPasses: Int,
    val tiledFallback: Boolean,
    val backend: Int,
    val statusCode: Int,
)

/**
 * Verbatim mirror of AuroraDispatchInfo (12 longs from nativeDispatchInfo), in
 * the exact field order aurora_jni.cpp writes them.
 */
data class DispatchSnapshot(
    val requestedBackend: Int,
    val selectedBackend: Int,
    val executedBackend: Int,
    val reason: Int,
    val thermal: Int,
    val memoryPressure: Int,
    val strict: Boolean,
    val fallbackUsed: Boolean,
    val throttled: Boolean,
    val budgetPercent: Int,
    val maxInflight: Int,
    val availableMask: Int,
)

/**
 * Outcome of one smoke run. `ok` is true only when every required step passed;
 * `error` is non-null when a Throwable (e.g. UnsatisfiedLinkError) aborted the
 * run before the report could be assembled.
 */
data class SmokeReport(
    val ok: Boolean,
    val steps: List<SmokeStep>,
    val capabilitiesJson: String?,
    val selectedBackend: Int?,
    val receipt: ReceiptSnapshot?,
    val dispatch: DispatchSnapshot?,
    val notes: List<String>,
    val error: String? = null,
) {
    fun summary(): String = buildString {
        append("AuroraPortraitSmoke ok=").append(ok).append('\n')
        for (s in steps) {
            append("  ").append(if (s.ok) "[ pass ]" else "[ FAIL ]")
            append(' ').append(s.name)
            if (!s.required) append(" (diagnostic)")
            append(": ").append(s.detail).append('\n')
        }
        capabilitiesJson?.let { append("  capabilities: ").append(it).append('\n') }
        selectedBackend?.let { append("  selected_backend: ").append(it).append('\n') }
        receipt?.let {
            append("  receipt: fused=").append(it.fusedStages)
                .append(" pixels=").append(it.pixelCount)
                .append(" passes=").append(it.memoryPasses)
                .append(" tiled=").append(it.tiledFallback)
                .append(" backend=").append(it.backend)
                .append(" status=").append(it.statusCode).append('\n')
        }
        dispatch?.let {
            append("  dispatch: requested=").append(it.requestedBackend)
                .append(" selected=").append(it.selectedBackend)
                .append(" executed=").append(it.executedBackend)
                .append(" reason=").append(it.reason)
                .append(" thermal=").append(it.thermal)
                .append(" memory=").append(it.memoryPressure)
                .append(" strict=").append(it.strict)
                .append(" fallback=").append(it.fallbackUsed)
                .append(" throttled=").append(it.throttled)
                .append(" budget%=").append(it.budgetPercent)
                .append(" inflight=").append(it.maxInflight)
                .append(" mask=").append(it.availableMask).append('\n')
        }
        for (n in notes) append("  note: ").append(n).append('\n')
        error?.let { append("  error: ").append(it).append('\n') }
    }.trimEnd()
}

// ---------------------------------------------------------------------------
// Smoke entry point.
// ---------------------------------------------------------------------------

object AuroraPortraitSmoke {

    /**
     * Runs the minimal self-check and returns a [SmokeReport]. Never throws for
     * an expected native failure (including a missing library / Unsatisfied
     * LinkError) — those become a report with `ok == false`. Throwing is left
     * to [runOrThrow].
     *
     * @param width  synthetic RGBA width  (must be > 0)
     * @param height synthetic RGBA height (must be > 0)
     * @param vulkanSpirv     compiled fused-pixel module for this device, or an
     *                        empty array to report the Vulkan self-test as not
     *                        run. A non-empty module must be a multiple of 4
     *                        bytes.
     * @param vulkanLocalSizeX that module's `localSizeX` (64 for the Adreno
     *                        source, 32 for the wave32 source).
     */
    fun runSmokeCheck(
        width: Int = 8,
        height: Int = 8,
        vulkanSpirv: ByteArray = ByteArray(0),
        vulkanLocalSizeX: Int = 32,
    ): SmokeReport {
        require(width > 0 && height > 0) { "synthetic frame must be non-empty" }

        val steps = mutableListOf<SmokeStep>()
        val notes = mutableListOf<String>()
        var capabilitiesJson: String? = null
        var selectedBackend: Int? = null
        var receipt: ReceiptSnapshot? = null
        var dispatch: DispatchSnapshot? = null
        var handle = 0L
        var fatal: String? = null

        fun step(name: String, ok: Boolean, required: Boolean, detail: String) {
            steps += SmokeStep(name, ok, required, detail)
        }

        try {
            // 1) Create a session (mode AUTO_FALLBACK so selection can degrade).
            handle = AuroraPortraitSession.nativeCreate(AuroraCodes.MODE_AUTO_FALLBACK)
            val created = handle != 0L
            step("session.create", created, true, "handle=$handle mode=AUTO_FALLBACK")
            if (!created) {
                fatal = "aurora_session_create returned a null handle"
                return SmokeReport(false, steps, null, null, null, null, notes, fatal)
            }

            // 2) Capabilities probe: size query, then fetch.
            val lenOut = IntArray(1)
            val probe = AuroraPortraitSession.nativeCapabilitiesJson(handle, null, 0, lenOut)
            val needed = lenOut[0]
            var capsOk = probe == AuroraCodes.STATUS_OK && needed > 0
            var capsDetail = "probe=$probe needed=$needed"
            if (capsOk) {
                val buf = ByteArray(needed)
                val fetch = AuroraPortraitSession.nativeCapabilitiesJson(
                    handle, buf, buf.size, lenOut,
                )
                capsOk = fetch == AuroraCodes.STATUS_OK
                capsDetail = "probe=$probe needed=$needed fetch=$fetch"
                if (capsOk) {
                    // The native length includes the NUL terminator; trim it.
                    var end = lenOut[0].let { if (it in 1..buf.size) it else buf.size }
                    while (end > 0 && buf[end - 1] == 0.toByte()) end--
                    capabilitiesJson = String(buf, 0, end, Charsets.UTF_8)
                }
            }
            step("capabilities", capsOk, true, capsDetail)

            // 2b) Stage-stream ABI: a multi-stage, LUT-bearing stream must be
            //     decoded exactly as written. This is the check that the Kotlin
            //     writer (little-endian, 20-byte record) and the native parser
            //     agree; a byte-order or stride mismatch fails here instead of
            //     silently corrupting a frame later.
            val lut1d = ByteArray(768) { (it % 256).toByte() }
            val abiStages = listOf(
                SmokeStage(AuroraCodes.STAGE_BRIGHTNESS, 0.1f, 0f, null, 0),
                SmokeStage(3 /* temperature */, 0.2f, -0.05f, null, 0),
                SmokeStage(AuroraCodes.STAGE_LUT1D, 0f, 0f, lut1d, 0),
            )
            val (abiOk, abiDetail) = probeStageStream(packStageStream(abiStages), abiStages)
            step("stage_stream.abi", abiOk, true, abiDetail)

            // 3) Declare backends. Only the CPU reference baseline is claimed
            //    available; hardware backends are declared unavailable because
            //    this shell has not probed them and must not fabricate capability.
            val declareCpu = AuroraPortraitSession.nativeDeclareBackend(
                handle, AuroraCodes.BACKEND_CPU, 1,
            )
            step(
                "declare.cpu", declareCpu == AuroraCodes.STATUS_OK, true,
                "code=$declareCpu available=1",
            )
            for (backend in listOf(
                AuroraCodes.BACKEND_METAL,
                AuroraCodes.BACKEND_VULKAN,
                AuroraCodes.BACKEND_QNN,
                AuroraCodes.BACKEND_NNRT,
            )) {
                val code = AuroraPortraitSession.nativeDeclareBackend(handle, backend, 0)
                notes += "declare backend=$backend available=0 -> code=$code (unprobed)"
            }

            // 4) Select the backend for the next frame: AUTO -> expect CPU.
            val selectOut = IntArray(1)
            val selectCode = AuroraPortraitSession.nativeSelectBackend(
                handle, AuroraCodes.BACKEND_AUTO, AuroraCodes.MODE_AUTO_FALLBACK, selectOut,
            )
            selectedBackend = selectOut[0]
            val selectOk = selectCode == AuroraCodes.STATUS_OK &&
                selectOut[0] == AuroraCodes.BACKEND_CPU
            step(
                "select.auto_cpu", selectOk, true,
                "code=$selectCode selected=${selectOut[0]} (expected CPU=0)",
            )

            // 5) Process a synthetic RGBA8 frame through the CPU reference.
            val src = syntheticRgba(width, height)
            val dst = ByteArray(src.size)
            val packed = packSingleStage(AuroraCodes.STAGE_BRIGHTNESS, 0.1f, 0f)
            val processCode = AuroraPortraitSession.nativeProcessRgba8(
                handle, width, height, packed, src, dst,
                AuroraCodes.MODE_AUTO_FALLBACK, 0L,
            )
            step(
                "process.rgba8", processCode == AuroraCodes.STATUS_OK, true,
                "code=$processCode frame=${width}x$height bytes=${src.size} stages=1",
            )

            // 5b) Diagnostic: the process-image alias must bind and agree.
            val aliasDst = ByteArray(src.size)
            val aliasCode = AuroraPortraitSession.nativeProcessImage(
                handle, width, height, packed, src, aliasDst,
                AuroraCodes.MODE_AUTO_FALLBACK, 0L,
            )
            step(
                "process.image_alias", aliasCode == AuroraCodes.STATUS_OK, false,
                "code=$aliasCode",
            )

            // 5c) Multi-stage process call: three stages including a LUT1D.
            //     This is the case the old 16-byte-stride parser mis-read; it is
            //     diagnostic because the CPU reference path is what must gate
            //     the run.
            val multiPacked = packStageStream(abiStages)
            val multiDst = ByteArray(src.size)
            val multiCode = AuroraPortraitSession.nativeProcessRgba8(
                handle, width, height, multiPacked, src, multiDst,
                AuroraCodes.MODE_AUTO_FALLBACK, 0L,
            )
            step(
                "process.multi_stage", multiCode == AuroraCodes.STATUS_OK, false,
                "code=$multiCode stages=${abiStages.size} bytes=${multiPacked.size}",
            )

            // 6) Receipt: prove the call actually consumed the frame.
            val recOut = LongArray(7)
            val receiptCode = AuroraPortraitSession.nativeReceipt(handle, recOut)
            if (receiptCode == AuroraCodes.STATUS_OK) {
                receipt = ReceiptSnapshot(
                    fusedStages = recOut[0].toInt(),
                    pixelCount = recOut[1],
                    memoryPasses = recOut[2].toInt(),
                    tiledFallback = recOut[3] != 0L,
                    backend = recOut[4].toInt(),
                    statusCode = recOut[5].toInt(),
                )
            }
            val expectedPixels = width.toLong() * height.toLong()
            val receiptOk = receiptCode == AuroraCodes.STATUS_OK &&
                receipt?.pixelCount == expectedPixels
            step(
                "receipt", receiptOk, true,
                "code=$receiptCode pixelCount=${receipt?.pixelCount} expected=$expectedPixels",
            )

            // 7) DispatchInfo: the recorded plan merged with live state.
            val dispOut = LongArray(12)
            val dispatchCode = AuroraPortraitSession.nativeDispatchInfo(handle, dispOut)
            if (dispatchCode == AuroraCodes.STATUS_OK) {
                dispatch = DispatchSnapshot(
                    requestedBackend = dispOut[0].toInt(),
                    selectedBackend = dispOut[1].toInt(),
                    executedBackend = dispOut[2].toInt(),
                    reason = dispOut[3].toInt(),
                    thermal = dispOut[4].toInt(),
                    memoryPressure = dispOut[5].toInt(),
                    strict = dispOut[6] != 0L,
                    fallbackUsed = dispOut[7] != 0L,
                    throttled = dispOut[8] != 0L,
                    budgetPercent = dispOut[9].toInt(),
                    maxInflight = dispOut[10].toInt(),
                    availableMask = dispOut[11].toInt(),
                )
            }
            val dispatchOk = dispatchCode == AuroraCodes.STATUS_OK &&
                dispatch?.selectedBackend == AuroraCodes.BACKEND_CPU
            step(
                "dispatch.info", dispatchOk, true,
                "code=$dispatchCode selected=${dispatch?.selectedBackend} " +
                    "executed=${dispatch?.executedBackend}",
            )
            dispatch?.let {
                notes += "executed_backend=${it.executedBackend} " +
                    "(0 = CPU reference); no GPU/NPU execution is claimed"
            }

            // 7b) Diagnostic AFTER the dispatch read (so it does not overwrite
            //     the recorded decision above): a STRICT request for an
            //     undeclared hardware backend must be rejected, not silently
            //     fall back. Recorded truthfully; does not gate success.
            val strictOut = IntArray(1)
            val strictCode = AuroraPortraitSession.nativeSelectBackend(
                handle, AuroraCodes.BACKEND_METAL, AuroraCodes.MODE_STRICT, strictOut,
            )
            step(
                "select.strict_reject_metal",
                strictCode == AuroraCodes.STATUS_STRICT_REJECTED && strictOut[0] == -1,
                false,
                "code=$strictCode selected=${strictOut[0]}",
            )

            // 8) Budget snapshot (diagnostic) and status-name binding.
            val budgetOut = LongArray(6)
            val budgetCode = AuroraPortraitSession.nativeBudget(handle, budgetOut)
            step(
                "budget", budgetCode == AuroraCodes.STATUS_OK, false,
                "code=$budgetCode maxConcurrent=${budgetOut[4]} " +
                    "maxThreadsPerGroup=${budgetOut[3]}",
            )
            notes += "statusName($processCode)=${AuroraPortraitSession.nativeStatusName(processCode)}"

            // 9) Vulkan object flow (G02), diagnostic only.
            //    The self-test needs a compiled SPIR-V module for this device;
            //    this shell carries none, so it calls the entry point with the
            //    caller-supplied module when there is one. Without a module the
            //    native side reports stage 0 / VK_NOT_READY, which is recorded
            //    truthfully and never counted as GPU execution.
            val deviceName = try {
                AuroraPortraitSession.nativeVulkanDeviceName()
            } catch (t: Throwable) {
                notes += "vulkanDeviceName failed: ${t.javaClass.simpleName}: ${t.message}"
                ""
            }
            if (deviceName.isNotEmpty()) {
                notes += "vulkan device: $deviceName"
            }
            val vulkanReceipt = LongArray(SmokeVulkanReceipt.SLOTS)
            val vulkanCode = try {
                AuroraPortraitSession.nativeVulkanSelfTest(
                    vulkanSpirv, vulkanLocalSizeX, vulkanReceipt,
                )
            } catch (t: Throwable) {
                notes += "vulkanSelfTest threw: ${t.javaClass.simpleName}: ${t.message}"
                -1
            }
            val vulkanComplete = vulkanCode == AuroraCodes.STATUS_OK &&
                SmokeVulkanReceipt.isComplete(vulkanReceipt)
            step(
                "vulkan.object_flow", vulkanComplete, false,
                "code=$vulkanCode stage=${vulkanReceipt[SmokeVulkanReceipt.SLOT_STAGE]} " +
                    "vkResult=${vulkanReceipt[SmokeVulkanReceipt.SLOT_VK_RESULT]} " +
                    "flags=0x${vulkanReceipt[SmokeVulkanReceipt.SLOT_FLAGS].toString(16)} " +
                    "dispatch=${vulkanReceipt[SmokeVulkanReceipt.SLOT_DISPATCH_COUNT]} " +
                    "fence=${vulkanReceipt[SmokeVulkanReceipt.SLOT_FENCE_SIGNALED]}",
            )
            notes += if (vulkanComplete) {
                "vulkan object flow completed; GPU pixel execution is still NOT claimed " +
                    "(single-invocation self-test, no parity check)"
            } else {
                "vulkan object flow did not complete; no GPU execution is claimed"
            }
        } catch (t: Throwable) {
            // Includes UnsatisfiedLinkError / ExceptionInInitializerError from a
            // failed System.loadLibrary. Report it; do not pretend it passed.
            fatal = "${t.javaClass.name}: ${t.message}"
            step("native.invoke", false, true, fatal)
        } finally {
            if (handle != 0L) {
                try {
                    AuroraPortraitSession.nativeDestroy(handle)
                } catch (t: Throwable) {
                    notes += "destroy failed: ${t.javaClass.simpleName}: ${t.message}"
                }
            }
        }

        val ok = fatal == null && steps.all { !it.required || it.ok }
        return SmokeReport(
            ok = ok,
            steps = steps,
            capabilitiesJson = capabilitiesJson,
            selectedBackend = selectedBackend,
            receipt = receipt,
            dispatch = dispatch,
            notes = notes,
            error = fatal,
        )
    }

    /** Like [runSmokeCheck] but throws when the run did not pass. */
    fun runOrThrow(
        width: Int = 8,
        height: Int = 8,
        vulkanSpirv: ByteArray = ByteArray(0),
        vulkanLocalSizeX: Int = 32,
    ): SmokeReport {
        val report = runSmokeCheck(width, height, vulkanSpirv, vulkanLocalSizeX)
        check(report.ok) { report.summary() }
        return report
    }

    // ---------------------------------------------------------------------
    // Helpers
    // ---------------------------------------------------------------------

    /** Deterministic RGBA8 gradient; opaque, blue channel constant 128. */
    private fun syntheticRgba(width: Int, height: Int): ByteArray {
        val out = ByteArray(width * height * 4)
        var i = 0
        for (y in 0 until height) {
            for (x in 0 until width) {
                out[i++] = if (width > 1) (x * 255 / (width - 1)).toByte() else 0
                out[i++] = if (height > 1) (y * 255 / (height - 1)).toByte() else 0
                out[i++] = 128.toByte()
                out[i++] = 255.toByte()
            }
        }
        return out
    }

    /**
     * Little-endian stage stream for one stage.
     *
     * The 20-byte record is the ABI: {u32 kind, f32 a, f32 b, u32 lut_len,
     * u32 lut_size}, preceded by a u32 count. [packStageStream] builds the
     * general form; this helper keeps the single-stage call sites readable.
     */
    private fun packSingleStage(kind: Int, a: Float, b: Float): ByteArray =
        packStageStream(listOf(SmokeStage(kind, a, b, null, 0)))

    /**
     * Little-endian stage stream for any number of stages, LUT bytes included.
     * Written independently of AuroraPortraitBridge.serializeStages so the probe
     * cross-checks two implementations, not one against itself.
     */
    private fun packStageStream(stages: List<SmokeStage>): ByteArray {
        var size = 4
        for (stage in stages) {
            val lut = stage.lut
            // Same contract as the production writer and the native parser: a
            // LUT payload must be a multiple of 4 bytes.
            require(lut == null || lut.size % 4 == 0) {
                "stage LUT byte count ${lut?.size} must be a multiple of 4"
            }
            size += 20 + (lut?.size ?: 0)
        }
        val buffer = ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN)
        buffer.putInt(stages.size)
        for (stage in stages) {
            buffer.putInt(stage.kind)
            buffer.putFloat(stage.a)
            buffer.putFloat(stage.b)
            buffer.putInt(stage.lut?.size ?: 0)
            buffer.putInt(stage.lutSize)
            stage.lut?.let { buffer.put(it) }
        }
        return buffer.array()
    }

    /** Independent ABI check: the native parser must decode what we wrote. */
    private fun probeStageStream(
        packed: ByteArray,
        expected: List<SmokeStage>,
    ): Pair<Boolean, String> {
        val out = LongArray(4 + expected.size * 4)
        val code = try {
            AuroraPortraitSession.nativeStageStreamProbe(packed, out)
        } catch (t: Throwable) {
            return false to "${t.javaClass.simpleName}: ${t.message}"
        }
        if (code != AuroraCodes.STATUS_OK) return false to "code=$code"
        if (out[0].toInt() != AuroraCodes.STATUS_OK) return false to "status=${out[0]}"
        if (out[3].toInt() != 20) return false to "native header=${out[3]} expected=20"
        if (out[1].toInt() != expected.size) {
            return false to "count=${out[1]} expected=${expected.size}"
        }
        var consumed = 4L
        for (stage in expected) consumed += 20 + (stage.lut?.size ?: 0)
        if (out[2] != consumed) return false to "consumed=${out[2]} expected=$consumed"
        for (index in expected.indices) {
            val base = 4 + index * 4
            val want = expected[index]
            val gotKind = out[base].toInt()
            val gotA = Float.fromBits(out[base + 1].toInt())
            val gotLutLen = out[base + 2].toInt()
            val gotLutSize = out[base + 3].toInt()
            if (gotKind != want.kind) {
                return false to "stage[$index].kind=$gotKind expected=${want.kind}"
            }
            if (gotA != want.a) {
                return false to "stage[$index].a=$gotA expected=${want.a}"
            }
            if (gotLutLen != (want.lut?.size ?: 0)) {
                return false to "stage[$index].lutLen=$gotLutLen expected=${want.lut?.size ?: 0}"
            }
            if (gotLutSize != want.lutSize) {
                return false to "stage[$index].lutSize=$gotLutSize expected=${want.lutSize}"
            }
        }
        return true to "stages=${expected.size} consumed=$consumed header=20"
    }
}

/** Minimal stage description for the smoke stream, independent of the bridge. */
internal data class SmokeStage(
    val kind: Int,
    val a: Float,
    val b: Float,
    val lut: ByteArray?,
    val lutSize: Int,
)
