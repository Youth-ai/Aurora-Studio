/*
 * Aurora Portrait Android bridge (Kotlin).
 *
 * Owns the native session/token handles, streams SAF/MediaStore URI bytes
 * without writing to the source, and forwards ADPF thermal/hint callbacks.
 * The Kotlin layer never holds raw native pointers in persistent state and
 * never mutates user photos, sidecars or export targets.
 *
 * Stage-stream ABI
 *   [serializeStages] writes little-endian: `u32 count`, then per stage a
 *   20-byte header {u32 kind, f32 a, f32 b, u32 lut_len, u32 lut_size} followed
 *   by `lut_len` bytes. The native parser in aurora_jni.cpp reads exactly this.
 *   Earlier revisions used `java.io.DataOutputStream` (big-endian) against a
 *   16-byte-stride parser; both sides are now aligned and [AuroraStageWire]
 *   carries the constants. [AuroraPortraitSession.probeStageStream] round-trips
 *   a stream through the native parser so a mismatch is caught before a frame
 *   is processed.
 *
 * Evidence level: DESIGNED. GPU/NPU execution is a caller-supplied fact;
 * this bridge only transports bytes and system signals.
 */
package com.aurora.portrait

import android.content.ContentResolver
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import android.os.PowerManager
import android.system.Os
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean

object AuroraStatus {
    const val OK = 0
    const val NULL_POINTER = 1
    const val INVALID_HANDLE = 2
    const val INVALID_ARGUMENT = 3
    const val BUFFER_TOO_SMALL = 4
    const val STRICT_REJECTED = 5
    const val CANCELLED = 6
    const val MODE_UNSUPPORTED = 7
    const val PANIC = 8
    const val INTERNAL = 9
    const val BUDGET_EXHAUSTED = 10
}

class AuroraFfiException(val code: Int) : RuntimeException("aurora ffi status=$code")

enum class AuroraMode(val code: Int) {
    STRICT(0),
    AUTO_FALLBACK(1),
}

data class AuroraReceipt(
    val fusedStages: Int,
    val pixelCount: Long,
    val memoryPasses: Int,
    val tiledFallback: Boolean,
    val backend: Int,
    val statusCode: Int,
)

/** Opaque cancellation token; cancellation is idempotent. */
class AuroraCancelToken internal constructor(
    internal val handle: Long,
) : AutoCloseable {
    private val closed = AtomicBoolean(false)

    fun cancel() {
        if (!closed.get()) nativeCancel(handle)
    }

    fun isCancelled(): Boolean {
        val flag = IntArray(1)
        nativeIsCancelled(handle, flag)
        return flag[0] != 0
    }

    override fun close() {
        if (closed.compareAndSet(false, true)) nativeDestroyToken(handle)
    }
}

/**
 * One Rust FFI session. All native calls are marshalled through the companion
 * object's JNI entry points; handles are Long values only.
 */
class AuroraPortraitSession(
    mode: AuroraMode = AuroraMode.STRICT,
) : AutoCloseable {
    private val handle: Long = nativeCreate(mode.code)
    private val closed = AtomicBoolean(false)
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val adpfHandle: Long = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        nativeAdpfCreate()
    } else {
        0L
    }

    init {
        require(handle != 0L) { "aurora_session_create returned null handle" }
    }

    fun capabilitiesJson(): String {
        val length = IntArray(1)
        nativeCapabilitiesJson(handle, null, 0, length)
        val size = length[0]
        require(size > 0) { "capability JSON length missing" }
        val bytes = ByteArray(size)
        checkCode(nativeCapabilitiesJson(handle, bytes, bytes.size, length))
        return String(bytes, 0, maxOf(0, length[0] - 1), Charsets.UTF_8)
    }

    fun createCancelToken(): AuroraCancelToken {
        val token = LongArray(1)
        checkCode(nativeCreateToken(token))
        return AuroraCancelToken(token[0])
    }

    fun notifyThermalStatus(status: Int, headroom: Float, lowMemory: Boolean) {
        checkOpen()
        nativeNotifyThermal(handle, status, headroom, lowMemory)
        if (adpfHandle != 0L) nativeAdpfUpdate(adpfHandle, status, headroom)
    }

    fun notifyMemoryPressure(pressure: Int) {
        checkOpen()
        nativeNotifyPressure(handle, pressure)
    }

    /**
     * Run the native Vulkan compute-pipeline self-test and return the raw
     * receipt array.
     *
     * `spirv` is the compiled fused-pixel module for this device's architecture
     * (`pixel_fusion_adreno.spv` for a 64-wide Adreno, `pixel_fusion_mali.spv`
     * otherwise); `localSizeX` must equal that module's `localSizeX`. The
     * receipt is evidence of the *object flow* (shader module, pipeline layout,
     * pipeline, descriptor set, command buffer, submit, fence) and nothing more:
     * the Rust side still has to verify it, and the self-test dispatches over a
     * single invocation.
     */
    fun vulkanSelfTest(spirv: ByteArray, localSizeX: Int): LongArray {
        checkOpen()
        require(spirv.isNotEmpty() && spirv.size % 4 == 0) {
            "SPIR-V module must be a non-empty multiple of 4 bytes"
        }
        require(localSizeX > 0) { "localSizeX must be positive" }
        val out = LongArray(AuroraVulkanReceipt.SLOTS)
        checkCode(nativeVulkanSelfTest(spirv, localSizeX, out))
        return out
    }

    /** `VkPhysicalDeviceProperties.deviceName`, or "" when no device enumerates. */
    fun vulkanDeviceName(): String = nativeVulkanDeviceName()

    /**
     * Process a caller-owned RGBA8 frame. `strict` selects the per-call mode;
     * null uses the session mode. Returns a receipt, never a native pointer.
     */
    fun processRgba8(
        width: Int,
        height: Int,
        src: ByteArray,
        stages: List<AuroraStage>,
        strict: Boolean? = null,
        token: AuroraCancelToken? = null,
    ): AuroraReceipt {
        checkOpen()
        require(width > 0 && height > 0 && stages.isNotEmpty() && stages.size <= AuroraStageWire.MAX_STAGES)
        require(src.size == width * height * 4) { "source must be RGBA8" }
        val dst = ByteArray(src.size)
        val packed = serializeStages(stages)
        val mode = when (strict) {
            null -> -1
            true -> AuroraMode.STRICT.code
            false -> AuroraMode.AUTO_FALLBACK.code
        }
        val code = nativeProcessRgba8(
            handle, width, height, packed, src, dst, mode, token?.handle ?: 0L,
        )
        checkCode(code)
        return receipt()
    }

    /**
     * Round-trips [stages] through the native parser without running pixels.
     *
     * Returns the header the native side decoded for every stage, so a caller
     * (or the smoke test) can prove the Kotlin writer and the C++ parser agree
     * on the byte order and the 20-byte record before any frame is processed.
     * Throws [AuroraFfiException] when the native parser rejects the stream.
     */
    fun probeStageStream(stages: List<AuroraStage>): List<AuroraDecodedStage> {
        checkOpen()
        require(stages.isNotEmpty()) { "at least one stage is required" }
        val packed = serializeStages(stages)
        val out = LongArray(AuroraStageWire.PREAMBLE_BYTES + stages.size * 4)
        checkCode(nativeStageStreamProbe(packed, out))
        require(out[0].toInt() == AuroraStatus.OK) { "native stage probe returned ${out[0]}" }
        require(out[3].toInt() == AuroraStageWire.HEADER_BYTES) {
            "native parser header is ${out[3]} bytes, Kotlin writes ${AuroraStageWire.HEADER_BYTES}"
        }
        val count = out[1].toInt()
        require(count == stages.size) { "native parsed $count of ${stages.size} stages" }
        return (0 until count).map { index ->
            val base = 4 + index * 4
            AuroraDecodedStage(
                kind = out[base].toInt(),
                a = Float.fromBits(out[base + 1].toInt()),
                lutLen = out[base + 2].toInt(),
                lutSize = out[base + 3].toInt(),
            )
        }
    }

    fun receipt(): AuroraReceipt {
        val values = LongArray(7)
        checkCode(nativeReceipt(handle, values))
        return AuroraReceipt(
            fusedStages = values[0].toInt(),
            pixelCount = values[1],
            memoryPasses = values[2].toInt(),
            tiledFallback = values[3] != 0L,
            backend = values[4].toInt(),
            statusCode = values[5].toInt(),
        )
    }

    /**
     * SAF/MediaStore URI import: reads bytes only. The source document and its
     * metadata are never modified; EXIF/GPS remains in the original file.
     */
    suspend fun loadRgba8FromUri(
        context: Context,
        uri: Uri,
        maxDimension: Int = 4096,
    ): Pair<Int, Int, ByteArray> = withContext(scope.coroutineContext) {
        val resolver: ContentResolver = context.contentResolver
        val bytes = resolver.openInputStream(uri)?.use { input ->
            val out = ByteArrayOutputStream()
            val buffer = ByteArray(64 * 1024)
            while (true) {
                val read = input.read(buffer)
                if (read < 0) break
                out.write(buffer, 0, read)
            }
            out.toByteArray()
        } ?: throw IllegalArgumentException("cannot open SAF URI")
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
        require(bounds.outWidth > 0 && bounds.outHeight > 0) { "not a decodable image" }
        val scale = maxOf(1, (maxOf(bounds.outWidth, bounds.outHeight) + maxDimension - 1) / maxDimension)
        val decoded = BitmapFactory.Options().apply { inSampleSize = scale }
        val bitmap = BitmapFactory.decodeByteArray(bytes, 0, bytes.size, decoded)
            ?: throw IllegalArgumentException("bitmap decode failed")
        val width = bitmap.width
        val height = bitmap.height
        val rgba = ByteArray(width * height * 4)
        bitmap.copyPixelsToBuffer(ByteBuffer.wrap(rgba).order(ByteOrder.nativeOrder()))
        bitmap.recycle()
        Triple(width, height, rgba)
    }

    override fun close() {
        if (closed.compareAndSet(false, true)) {
            if (adpfHandle != 0L) nativeAdpfDestroy(adpfHandle)
            nativeDestroy(handle)
            scope.cancel()
        }
    }

    private fun checkOpen() {
        check(!closed.get()) { "session closed" }
    }

    private companion object {
        init {
            System.loadLibrary("aurora_portrait_ffi")
        }

        @JvmStatic external fun nativeCreate(mode: Int): Long
        @JvmStatic external fun nativeDestroy(handle: Long)
        @JvmStatic external fun nativeCreateToken(out: LongArray): Int
        @JvmStatic external fun nativeCancel(token: Long)
        @JvmStatic external fun nativeIsCancelled(token: Long, out: IntArray)
        @JvmStatic external fun nativeDestroyToken(token: Long)
        @JvmStatic external fun nativeNotifyThermal(handle: Long, status: Int, headroom: Float, lowMemory: Boolean)
        @JvmStatic external fun nativeNotifyPressure(handle: Long, pressure: Int)
        @JvmStatic external fun nativeProcessRgba8(
            handle: Long, width: Int, height: Int, stages: ByteArray,
            src: ByteArray, dst: ByteArray, mode: Int, token: Long,
        ): Int
        @JvmStatic external fun nativeReceipt(handle: Long, out: LongArray): Int
        @JvmStatic external fun nativeCapabilitiesJson(handle: Long, out: ByteArray?, capacity: Int, outLen: IntArray): Int

        @JvmStatic external fun nativeAdpfCreate(): Long
        @JvmStatic external fun nativeAdpfUpdate(handle: Long, status: Int, headroom: Float)
        @JvmStatic external fun nativeAdpfDestroy(handle: Long)

        @JvmStatic external fun nativeStageStreamProbe(packed: ByteArray, out: LongArray): Int
        @JvmStatic external fun nativeVulkanSelfTest(spirv: ByteArray?, localSizeX: Int, out: LongArray): Int
        @JvmStatic external fun nativeVulkanDeviceName(): String

        fun checkCode(code: Int) {
            if (code != AuroraStatus.OK) throw AuroraFfiException(code)
        }

        /**
         * Little-endian stage stream; must match `load_stage_stream` in
         * aurora_jni.cpp byte for byte.
         *
         *   u32 stage_count
         *   per stage: u32 kind, f32 a, f32 b, u32 lut_len, u32 lut_size,
         *              then lut_len bytes
         *
         * The record header is 20 bytes. `java.io.DataOutputStream` writes
         * big-endian, which the native parser would misread, so the buffer is
         * built with an explicit [ByteOrder.LITTLE_ENDIAN] [ByteBuffer].
         */
        fun serializeStages(stages: List<AuroraStage>): ByteArray {
            require(stages.isNotEmpty()) { "at least one stage is required" }
            require(stages.size <= AuroraStageWire.MAX_STAGES) {
                "stage count ${stages.size} exceeds ${AuroraStageWire.MAX_STAGES}"
            }
            var size = 4
            for (stage in stages) {
                val lut = stage.lut
                // The native parser rejects a LUT payload that is not a
                // multiple of 4 (it keeps the next 20-byte header aligned),
                // so refuse it here with a Kotlin-side message instead.
                require(lut == null || lut.size % 4 == 0) {
                    "stage LUT byte count ${lut?.size} must be a multiple of 4"
                }
                size += AuroraStageWire.HEADER_BYTES + (lut?.size ?: 0)
            }
            val buffer = ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN)
            buffer.putInt(stages.size)
            for (stage in stages) {
                val lut = stage.lut
                buffer.putInt(stage.kind)
                buffer.putFloat(stage.a)
                buffer.putFloat(stage.b)
                buffer.putInt(lut?.size ?: 0)
                buffer.putInt(if (lut == null) 0 else stage.lutSize)
                lut?.let { buffer.put(it) }
            }
            check(buffer.position() == size) {
                "stage stream wrote ${buffer.position()} of $size bytes"
            }
            return buffer.array()
        }
    }
}

/**
 * Wire format shared by [AuroraPortraitSession.serializeStages] and the native
 * parser. Kept as constants so the smoke test can assert the ABI instead of
 * hard-coding 20 and 4.
 */
internal object AuroraStageWire {
    /** u32 stage_count. */
    const val PREAMBLE_BYTES = 4

    /** kind, a, b, lut_len, lut_size. */
    const val HEADER_BYTES = 20
    const val LUT_LEN_OFFSET = 12
    const val LUT_SIZE_OFFSET = 16

    /** Must equal AURORA_MAX_STAGES in native/include/aurora_portrait_ffi.h. */
    const val MAX_STAGES = 64

    const val STAGE_LUT1D = 5
    const val STAGE_LUT3D = 6
}

/** Mirror of the C `AuroraPixelStage`. `lut` is copied into the native call. */
data class AuroraStage(
    val kind: Int,
    val a: Float = 0f,
    val b: Float = 0f,
    val lut: ByteArray? = null,
    val lutSize: Int = 0,
) {
    companion object {
        fun brightness(delta: Float) = AuroraStage(0, a = delta)
        fun whiten(strength: Float) = AuroraStage(1, a = strength)
        fun rosy(strength: Float) = AuroraStage(2, a = strength)
        fun temperature(warmth: Float, tint: Float) = AuroraStage(3, a = warmth, b = tint)
        fun saturation(amount: Float) = AuroraStage(4, a = amount)
        fun lut1D(table: ByteArray): AuroraStage {
            require(table.size == 768)
            return AuroraStage(AuroraStageWire.STAGE_LUT1D, lut = table.copyOf())
        }
        fun lut3D(size: Int, table: FloatArray): AuroraStage {
            require(size >= 2 && table.size == size * size * size * 3)
            val byteBuffer = ByteBuffer.allocate(table.size * 4).order(ByteOrder.LITTLE_ENDIAN)
            table.forEach { byteBuffer.putFloat(it) }
            return AuroraStage(AuroraStageWire.STAGE_LUT3D, lut = byteBuffer.array(), lutSize = size)
        }
    }
}

/** One stage header as the native parser decoded it ([AuroraPortraitSession.probeStageStream]). */
data class AuroraDecodedStage(
    val kind: Int,
    val a: Float,
    val lutLen: Int,
    val lutSize: Int,
) {
    companion object {
        /** Header size the native parser reports; the bridge writes the same. */
        const val HEADER_BYTES = 20
    }
}

/**
 * Wire ABI of `nativeVulkanSelfTest`, mirroring `VULKAN_NATIVE_*` in
 * crates/portrait/src/android_qnn_vulkan.rs. Slot indices are exposed so a
 * caller can read the receipt without re-deriving offsets.
 */
object AuroraVulkanReceipt {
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
    const val FLAG_DESCRIPTOR_POOL = 1L shl 3
    const val FLAG_DESCRIPTOR_SET = 1L shl 4
    const val FLAG_COMMAND_RECORDED = 1L shl 5
    const val FLAG_SUBMITTED = 1L shl 6
    const val FLAG_FENCE_WAITED = 1L shl 7
    const val FLAG_READBACK = 1L shl 8

    const val ARCH_ADRENO = 0L
    const val ARCH_MALI = 1L
    const val ARCH_IMMORTALIS = 2L
    const val ARCH_XCLIPSE = 3L
    const val ARCH_GENERIC = 4L

    /** `VK_SUCCESS`. */
    const val VK_SUCCESS = 0L
    /** `VK_NOT_READY`, reported when the self-test could not start. */
    const val VK_NOT_READY = 1L

    /** Every flag the self-test must set before the receipt is a dispatch. */
    const val REQUIRED_FLAGS = FLAG_SHADER_MODULE or FLAG_PIPELINE_LAYOUT or
        FLAG_PIPELINE or FLAG_DESCRIPTOR_SET or FLAG_COMMAND_RECORDED

    /** `true` when the receipt reports a completed object flow and a fence. */
    fun isComplete(receipt: LongArray): Boolean =
        receipt.size >= SLOTS &&
            receipt[SLOT_ABI] == ABI &&
            receipt[SLOT_STATUS] == 0L &&
            receipt[SLOT_VK_RESULT] == VK_SUCCESS &&
            // The object-flow flags the Rust receipt verifier requires; the
            // pool/submit/fence flags are implied by the counters below.
            (receipt[SLOT_FLAGS] and REQUIRED_FLAGS) == REQUIRED_FLAGS &&
            receipt[SLOT_DISPATCH_COUNT] > 0 &&
            receipt[SLOT_SUBMIT_OK] > 0 &&
            receipt[SLOT_FENCE_SIGNALED] > 0
}
