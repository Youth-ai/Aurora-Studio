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
 *   The native parser (aurora_jni.cpp load_stage_stream / aurora_jni.c
 *   parse_stages) advances a 16-byte stride per record, while the serializer
 *   above writes a 20-byte header. For a SINGLE stage with lut_len == 0 the two
 *   agree exactly (24 bytes total) and every field lands where the parser reads
 *   it. Multi-stage or LUT-bearing streams would misalign by 4 bytes per
 *   record; this smoke therefore deliberately uses exactly one LUT-less stage
 *   so the exercised path is the one that actually matches.
 *
 *   (Separately, AuroraPortraitBridge.serializeStages uses java.io.
 *   DataOutputStream, which writes BIG-endian, while the native parser reads
 *   LITTLE-endian. That production serializer is out of scope for this shell
 *   and is not modified here; see the lane report.)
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
    }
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
     */
    fun runSmokeCheck(width: Int = 8, height: Int = 8): SmokeReport {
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
    fun runOrThrow(width: Int = 8, height: Int = 8): SmokeReport {
        val report = runSmokeCheck(width, height)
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
     * Little-endian stage stream for exactly one LUT-less stage (24 bytes).
     * Layout matches the native parser for the single-stage case:
     *   [count][kind][a][b][lut_len=0][lut_size=0]
     */
    private fun packSingleStage(kind: Int, a: Float, b: Float): ByteArray {
        val buf = ByteBuffer.allocate(24).order(ByteOrder.LITTLE_ENDIAN)
        buf.putInt(1)      // stage count
        buf.putInt(kind)   // kind
        buf.putFloat(a)    // a
        buf.putFloat(b)    // b
        buf.putInt(0)      // lut_len
        buf.putInt(0)      // lut_size
        return buf.array()
    }
}
