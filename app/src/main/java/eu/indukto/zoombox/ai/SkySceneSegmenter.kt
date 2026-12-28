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
 * v6.6.0 On-Device Neural Sky & Scene Semantic Segmenter powered by Qualcomm FFNet-40S (LiteRT).
 *
 * Bundled model: `assets/ffnet40s_w8a8.tflite` (13.53 MB, W8A8 Cityscapes 19-class segmentation).
 * - Input:  `[1, 1024, 2048, 3]` UINT8 RGB (`0..255`)
 * - Output: `[1, 128, 256, 19]` UINT8 Cityscapes class logits
 *   (class 2 = building, 8 = vegetation/trees, 10 = sky, 11 = person)
 *
 * Provides pixel-level neural sky & outdoor/indoor verification so sky protection stays 100%
 * accurate even under gray overcast clouds, and enriches architecture/landscape hero ranking.
 */
object SkySceneSegmenter {
    const val MODEL_ASSET = "ffnet40s_w8a8.tflite"
    private const val IN_H = 1024
    private const val IN_W = 2048
    private const val OUT_H = 128
    private const val OUT_W = 256
    private const val NUM_CLASSES = 19

    const val CLS_BUILDING = 2
    const val CLS_VEGETATION = 8
    const val CLS_SKY = 10
    const val CLS_PERSON = 11

    data class SceneSegmentation(
        val skyRatio: Float,
        val skyTopHalfRatio: Float,
        val vegetationRatio: Float,
        val architectureRatio: Float,
        val personRatio: Float,
        val isOutdoorScene: Boolean
    )

    @Volatile private var interpreter: Interpreter? = null
    @Volatile private var disabled = false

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

    /**
     * Runs FFNet-40S semantic segmentation on [bitmap] and returns pixel ratios for sky,
     * vegetation, architecture/buildings, and people.
     */
    @Synchronized
    fun analyzeScene(context: Context?, bitmap: Bitmap): SceneSegmentation? {
        if (context == null || bitmap.isRecycled || bitmap.width < 64 || bitmap.height < 64) return null
        val t0 = System.nanoTime()
        val interp = ensureInitialized(context) ?: return null
        val scaled = runCatching { Bitmap.createScaledBitmap(bitmap, IN_W, IN_H, true) }.getOrNull()
            ?: return null
        return try {
            val inBuf = ByteBuffer.allocateDirect(1 * IN_H * IN_W * 3).order(ByteOrder.nativeOrder())
            val rowPx = IntArray(IN_W)
            for (y in 0 until IN_H) {
                scaled.getPixels(rowPx, 0, IN_W, 0, y, IN_W, 1)
                for (x in 0 until IN_W) {
                    val c = rowPx[x]
                    inBuf.put(((c ushr 16) and 0xFF).toByte())
                    inBuf.put(((c ushr 8) and 0xFF).toByte())
                    inBuf.put((c and 0xFF).toByte())
                }
            }
            inBuf.rewind()
            val outBuf = ByteBuffer.allocateDirect(1 * OUT_H * OUT_W * NUM_CLASSES).order(ByteOrder.nativeOrder())
            interp.run(inBuf, outBuf)
            outBuf.rewind()

            val raw = ByteArray(OUT_H * OUT_W * NUM_CLASSES)
            outBuf.get(raw)

            var skyAll = 0
            var skyTop = 0
            var vegAll = 0
            var archAll = 0
            var personAll = 0
            var topCount = 0
            var totalCount = 0
            val halfH = OUT_H / 2

            // Sample every 2nd cell (64x128 = 8192 cells) for fast argmax
            var y = 0
            while (y < OUT_H) {
                val isTop = y < halfH
                var x = 0
                while (x < OUT_W) {
                    val base = (y * OUT_W + x) * NUM_CLASSES
                    var bestCls = 0
                    var bestVal = -1
                    for (c in 0 until NUM_CLASSES) {
                        val v = raw[base + c].toInt() and 0xFF
                        if (v > bestVal) {
                            bestVal = v
                            bestCls = c
                        }
                    }
                    totalCount++
                    if (isTop) topCount++
                    when (bestCls) {
                        CLS_SKY -> {
                            skyAll++
                            if (isTop) skyTop++
                        }
                        CLS_VEGETATION -> vegAll++
                        CLS_BUILDING -> archAll++
                        CLS_PERSON -> personAll++
                    }
                    x += 2
                }
                y += 2
            }

            val tot = totalCount.coerceAtLeast(1).toFloat()
            val topTot = topCount.coerceAtLeast(1).toFloat()
            val skyRatio = skyAll / tot
            val skyTopHalfRatio = skyTop / topTot
            val vegRatio = vegAll / tot
            val archRatio = archAll / tot
            val personRatio = personAll / tot
            val isOutdoor = skyTopHalfRatio >= 0.04f || skyRatio >= 0.05f || (vegRatio >= 0.22f && skyRatio >= 0.02f)

            AiTelemetryTracker.record("FFNet-40S-Sky", (System.nanoTime() - t0) / 1_000_000f)
            SceneSegmentation(
                skyRatio = skyRatio,
                skyTopHalfRatio = skyTopHalfRatio,
                vegetationRatio = vegRatio,
                architectureRatio = archRatio,
                personRatio = personRatio,
                isOutdoorScene = isOutdoor
            )
        } catch (_: Throwable) {
            null
        } finally {
            if (scaled !== bitmap && !scaled.isRecycled) runCatching { scaled.recycle() }
        }
    }

    data class ZoneMask(
        val width: Int,
        val height: Int,
        val classIds: ByteArray
    )

    /**
     * v8.7.0 Extracts a compact 64x128 Cityscapes class mask using FFNet-40S
     * for post-capture Smart Zone Grading (sky, vegetation, architecture; skin protected).
     */
    @Synchronized
    fun extractZoneMask(context: Context?, bitmap: Bitmap): ZoneMask? {
        if (context == null || bitmap.isRecycled) return null
        val interp = ensureInitialized(context) ?: return null
        val scaled = runCatching { Bitmap.createScaledBitmap(bitmap, IN_W, IN_H, true) }.getOrNull()
            ?: return null
        return try {
            val inBuf = ByteBuffer.allocateDirect(1 * IN_H * IN_W * 3).order(ByteOrder.nativeOrder())
            val rowPx = IntArray(IN_W)
            for (y in 0 until IN_H) {
                scaled.getPixels(rowPx, 0, IN_W, 0, y, IN_W, 1)
                for (x in 0 until IN_W) {
                    val c = rowPx[x]
                    inBuf.put(((c ushr 16) and 0xFF).toByte())
                    inBuf.put(((c ushr 8) and 0xFF).toByte())
                    inBuf.put((c and 0xFF).toByte())
                }
            }
            inBuf.rewind()
            val outBuf = ByteBuffer.allocateDirect(1 * OUT_H * OUT_W * NUM_CLASSES).order(ByteOrder.nativeOrder())
            interp.run(inBuf, outBuf)
            outBuf.rewind()
            val raw = ByteArray(OUT_H * OUT_W * NUM_CLASSES)
            outBuf.get(raw)
            val mw = OUT_W / 2
            val mh = OUT_H / 2
            val clsIds = ByteArray(mw * mh)
            var outIdx = 0
            var y = 0
            while (y < OUT_H && outIdx < clsIds.size) {
                var x = 0
                while (x < OUT_W && outIdx < clsIds.size) {
                    val base = (y * OUT_W + x) * NUM_CLASSES
                    var bestCls = 0
                    var bestVal = -1
                    for (c in 0 until NUM_CLASSES) {
                        val v = raw[base + c].toInt() and 0xFF
                        if (v > bestVal) {
                            bestVal = v
                            bestCls = c
                        }
                    }
                    clsIds[outIdx++] = bestCls.toByte()
                    x += 2
                }
                y += 2
            }
            ZoneMask(mw, mh, clsIds)
        } catch (_: Throwable) {
            null
        } finally {
            if (scaled !== bitmap && !scaled.isRecycled) scaled.recycle()
        }
    }
}
