package eu.indukto.zoombox.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/**
 * LiteRT wrapper for Depth Anything V2 Small INT8 (`depth_anything_v2_small_wi8_afp32.tflite`, ~27.7 MB).
 * Safely degrades to unavailable (`isAvailable == false`) if optional model asset is not bundled.
 */
object DepthAnythingV2Estimator {
    const val MODEL_ASSET = "depth_anything_v2_small_wi8_afp32.tflite"
    private const val INPUT_W = 686
    private const val INPUT_H = 518

    @Volatile
    private var interpreter: Interpreter? = null
    @Volatile
    private var disabled = false

    fun isModelBundled(context: Context): Boolean = runCatching {
        context.assets.openFd(MODEL_ASSET).close()
        true
    }.getOrDefault(false)

    @Synchronized
    private fun ensureInitialized(context: Context): Interpreter? {
        if (disabled) return null
        interpreter?.let { return it }
        if (!isModelBundled(context)) {
            disabled = true
            return null
        }
        return try {
            val afd = context.applicationContext.assets.openFd(MODEL_ASSET)
            val modelBuf: MappedByteBuffer = FileInputStream(afd.fileDescriptor).use { fis ->
                fis.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
            }
            val opts = Interpreter.Options().apply {
                setNumThreads(4)
                setUseXNNPACK(true)
            }
            Interpreter(modelBuf, opts).also { interpreter = it }
        } catch (_: Throwable) {
            disabled = true
            null
        }
    }

    /** Returns normalized 0..1 depth stats (near, mid, far ratios) for 3-layer framing. */
    @Synchronized
    fun estimateLayerRatios(context: Context?, bitmap: Bitmap): FloatArray? {
        if (context == null || bitmap.isRecycled) return null
        val t0 = System.nanoTime()
        val interp = ensureInitialized(context) ?: return null
        val scaled = runCatching { Bitmap.createScaledBitmap(bitmap, INPUT_W, INPUT_H, true) }.getOrNull()
            ?: return null
        return try {
            val px = IntArray(INPUT_W * INPUT_H)
            scaled.getPixels(px, 0, INPUT_W, 0, 0, INPUT_W, INPUT_H)
            val inBuf = ByteBuffer.allocateDirect(3 * INPUT_H * INPUT_W * 4).order(ByteOrder.nativeOrder())
            // NCHW normalized RGB
            for (c in 0..2) {
                for (i in px.indices) {
                    val col = px[i]
                    val v = when (c) {
                        0 -> Color.red(col) / 255f
                        1 -> Color.green(col) / 255f
                        else -> Color.blue(col) / 255f
                    }
                    inBuf.putFloat((v - 0.5f) / 0.5f)
                }
            }
            inBuf.rewind()
            val outBuf = ByteBuffer.allocateDirect(INPUT_H * INPUT_W * 4).order(ByteOrder.nativeOrder())
            interp.run(inBuf, outBuf)
            outBuf.rewind()
            var minD = Float.MAX_VALUE
            var maxD = -Float.MAX_VALUE
            val sampleStep = 16
            val sampled = FloatArray((INPUT_H * INPUT_W) / sampleStep)
            var idx = 0
            var si = 0
            while (idx < INPUT_H * INPUT_W && si < sampled.size) {
                val d = outBuf.getFloat(idx * 4)
                if (d < minD) minD = d
                if (d > maxD) maxD = d
                sampled[si++] = d
                idx += sampleStep
            }
            val span = (maxD - minD).coerceAtLeast(1e-5f)
            var near = 0; var mid = 0; var far = 0
            for (i in 0 until si) {
                val n = (sampled[i] - minD) / span
                when {
                    n >= 0.66f -> near++
                    n >= 0.33f -> mid++
                    else -> far++
                }
            }
            val tot = si.coerceAtLeast(1).toFloat()
            AiTelemetryTracker.record("DepthAnythingV2", (System.nanoTime() - t0) / 1_000_000f)
            floatArrayOf(near / tot, mid / tot, far / tot)
        } catch (_: Throwable) {
            null
        } finally {
            if (scaled !== bitmap) runCatching { scaled.recycle() }
        }
    }
}
