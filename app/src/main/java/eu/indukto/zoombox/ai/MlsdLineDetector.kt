package eu.indukto.zoombox.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.exp

/**
 * LiteRT wrapper for M-LSD-tiny FP16 (`mlsd_fp16.tflite`, 1.4 MB, Apache-2.0).
 * Detects straight architectural lines, horizon edges, and document borders.
 * Safely degrades to empty list if optional asset is not bundled.
 */
object MlsdLineDetector {
    const val MODEL_ASSET = "mlsd_fp16.tflite"
    private const val SIZE = 512
    private const val MAP = 256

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
            val buf = FileInputStream(afd.fileDescriptor).use { fis ->
                fis.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
            }
            val opts = Interpreter.Options().apply {
                setNumThreads(2)
                setUseXNNPACK(true)
            }
            Interpreter(buf, opts).also { interpreter = it }
        } catch (_: Throwable) {
            disabled = true
            null
        }
    }

    @Synchronized
    fun detectLines(context: Context?, bitmap: Bitmap, scoreThreshold: Float = 0.25f): List<LineMathSolver.Segment> {
        if (context == null || bitmap.isRecycled) return emptyList()
        val t0 = System.nanoTime()
        val interp = ensureInitialized(context) ?: return emptyList()
        val scaled = runCatching { Bitmap.createScaledBitmap(bitmap, SIZE, SIZE, true) }.getOrNull()
            ?: return emptyList()
        return try {
            val px = IntArray(SIZE * SIZE)
            scaled.getPixels(px, 0, SIZE, 0, 0, SIZE, SIZE)
            val inBuf = ByteBuffer.allocateDirect(4 * SIZE * SIZE * 4).order(ByteOrder.nativeOrder())
            // NCHW 4-channel (RGB + ones)
            for (c in 0..3) {
                for (i in px.indices) {
                    val v = when (c) {
                        0 -> Color.red(px[i]) / 127.5f - 1f
                        1 -> Color.green(px[i]) / 127.5f - 1f
                        2 -> Color.blue(px[i]) / 127.5f - 1f
                        else -> 1f
                    }
                    inBuf.putFloat(v)
                }
            }
            inBuf.rewind()
            val outBuf = ByteBuffer.allocateDirect(9 * MAP * MAP * 4).order(ByteOrder.nativeOrder())
            interp.run(inBuf, outBuf)
            val segments = ArrayList<LineMathSolver.Segment>(48)
            val plane = MAP * MAP
            var y = 2
            while (y < MAP - 2 && segments.size < 48) {
                var x = 2
                while (x < MAP - 2 && segments.size < 48) {
                    val idx = y * MAP + x
                    val centerLogit = outBuf.getFloat(idx * 4)
                    val prob = 1f / (1f + exp(-centerLogit))
                    if (prob >= scoreThreshold) {
                        val dx0 = outBuf.getFloat((plane + idx) * 4)
                        val dy0 = outBuf.getFloat((2 * plane + idx) * 4)
                        val dx1 = outBuf.getFloat((3 * plane + idx) * 4)
                        val dy1 = outBuf.getFloat((4 * plane + idx) * 4)
                        val x0 = ((x + dx0) / MAP).coerceIn(0f, 1f)
                        val y0 = ((y + dy0) / MAP).coerceIn(0f, 1f)
                        val x1 = ((x + dx1) / MAP).coerceIn(0f, 1f)
                        val y1 = ((y + dy1) / MAP).coerceIn(0f, 1f)
                        val seg = LineMathSolver.Segment(x0, y0, x1, y1)
                        if (seg.length >= 0.12f) segments.add(seg)
                    }
                    x += 4
                }
                y += 4
            }
            AiTelemetryTracker.record("M-LSD", (System.nanoTime() - t0) / 1_000_000f)
            segments
        } catch (_: Throwable) {
            emptyList()
        } finally {
            if (scaled !== bitmap) runCatching { scaled.recycle() }
        }
    }
}
