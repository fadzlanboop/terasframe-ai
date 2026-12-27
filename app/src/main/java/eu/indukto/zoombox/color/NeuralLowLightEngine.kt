package eu.indukto.zoombox.color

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
 * v6.2.0 On-Device Neural Low-Light / Night Engine powered by Zero-DCE LiteRT.
 *
 * Bundled model: `assets/zerodce_512.tflite` (0.32 MB, MIT/Apache, LiteRT FLOAT32).
 * - Input:  `[1, 512, 512, 3]` FLOAT32 (`0..1` RGB)
 * - Output: `[1, 512, 512, 3]` FLOAT32 (`0..1` RGB neural curve-enhanced frame)
 *
 * Activates automatically during post-capture ONLY on genuinely dark scenes (`meanLuma < 82f`).
 * Instead of downscaling the user's 15 MP photo to 512x512, it extracts the smooth neural
 * per-pixel illumination gain map `enhanced512 / orig512` and applies it to the FULL 15 MP
 * bitmap with highlight roll-off protection (`luma > 210` fades gain smoothly to `1.0`),
 * preserving crisp 15 MP sharpness while lifting night shadows cleanly without blown lights.
 */
object NeuralLowLightEngine {
    private const val MODEL_ASSET = "zerodce_512.tflite"
    private const val SIZE = 512
    const val DARK_SCENE_LUMA_THRESHOLD = 82f

    @Volatile private var interpreter: Interpreter? = null
    @Volatile private var disabled = false

    private var inputBuf: ByteBuffer? = null
    private var outputBuf: ByteBuffer? = null

    private fun loadModelMapped(context: Context, assetName: String): MappedByteBuffer {
        val afd = context.assets.openFd(assetName)
        FileInputStream(afd.fileDescriptor).use { fis ->
            return fis.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
        }
    }

    @Synchronized
    private fun ensureInitialized(context: Context): Interpreter? {
        if (disabled) return null
        interpreter?.let { return it }
        return try {
            val opts = Interpreter.Options().apply {
                setNumThreads(4)
                setUseXNNPACK(true)
            }
            val interp = Interpreter(loadModelMapped(context.applicationContext, MODEL_ASSET), opts)
            inputBuf = ByteBuffer.allocateDirect(1 * SIZE * SIZE * 3 * 4).order(ByteOrder.nativeOrder())
            outputBuf = ByteBuffer.allocateDirect(1 * SIZE * SIZE * 3 * 4).order(ByteOrder.nativeOrder())
            interpreter = interp
            interp
        } catch (_: Throwable) {
            disabled = true
            null
        }
    }

    /**
     * Pure-math adaptive blend weight (unit-testable):
     * Returns `0f` for bright/daylight scenes (`meanLuma >= 82`), scaling smoothly up to `0.78f`
     * for very dark night scenes (`meanLuma <= 28`).
     */
    fun computeNightBlendStrength(meanLuma: Float): Float {
        if (meanLuma >= DARK_SCENE_LUMA_THRESHOLD) return 0f
        val t = ((DARK_SCENE_LUMA_THRESHOLD - meanLuma) / (DARK_SCENE_LUMA_THRESHOLD - 28f)).coerceIn(0f, 1f)
        return (t * t * (3f - 2f * t)) * 0.78f
    }

    private fun estimateMeanLuma(bitmap: Bitmap): Float {
        val cols = 16
        val rows = 16
        var sum = 0.0
        for (ry in 0 until rows) {
            val y = ((ry + 0.5f) * bitmap.height / rows).toInt().coerceIn(0, bitmap.height - 1)
            for (rx in 0 until cols) {
                val x = ((rx + 0.5f) * bitmap.width / cols).toInt().coerceIn(0, bitmap.width - 1)
                val px = bitmap.getPixel(x, y)
                val r = (px ushr 16) and 0xFF
                val g = (px ushr 8) and 0xFF
                val b = px and 0xFF
                sum += (0.2126 * r + 0.7152 * g + 0.0722 * b)
            }
        }
        return (sum / (cols * rows)).toFloat()
    }

    /**
     * Enhances dark/night full-resolution captures in place using Zero-DCE neural illumination
     * curves while keeping highlights intact and full 15 MP sharpness untouched.
     */
    @Synchronized
    fun enhanceNightCapture(context: Context?, bitmap: Bitmap): Bitmap {
        if (context == null || bitmap.isRecycled || bitmap.width < 64 || bitmap.height < 64) return bitmap
        val meanLuma = estimateMeanLuma(bitmap)
        val blendStrength = computeNightBlendStrength(meanLuma)
        if (blendStrength < 0.04f) return bitmap

        val interp = ensureInitialized(context) ?: return bitmap
        val inBuf = inputBuf ?: return bitmap
        val outBuf = outputBuf ?: return bitmap

        val scaled = runCatching { Bitmap.createScaledBitmap(bitmap, SIZE, SIZE, true) }.getOrNull()
            ?: return bitmap
        return try {
            val px512 = IntArray(SIZE * SIZE)
            scaled.getPixels(px512, 0, SIZE, 0, 0, SIZE, SIZE)
            inBuf.rewind()
            for (c in px512) {
                inBuf.putFloat(Color.red(c) / 255f)
                inBuf.putFloat(Color.green(c) / 255f)
                inBuf.putFloat(Color.blue(c) / 255f)
            }
            inBuf.rewind()
            outBuf.rewind()
            interp.run(inBuf, outBuf)
            outBuf.rewind()

            val outFloats = FloatArray(SIZE * SIZE * 3)
            outBuf.asFloatBuffer().get(outFloats)

            // Compute smooth luminance gain map at 512x512 (preserves natural white balance)
            val gainMap = FloatArray(SIZE * SIZE)
            var fi = 0
            for (i in 0 until SIZE * SIZE) {
                val orig = px512[i]
                val or = Color.red(orig) / 255f
                val og = Color.green(orig) / 255f
                val ob = Color.blue(orig) / 255f
                val er = outFloats[fi++].coerceIn(0f, 1f)
                val eg = outFloats[fi++].coerceIn(0f, 1f)
                val eb = outFloats[fi++].coerceIn(0f, 1f)
                val lOrig = (0.2126f * or + 0.7152f * og + 0.0722f * ob).coerceAtLeast(0.025f)
                val lEnh = (0.2126f * er + 0.7152f * eg + 0.0722f * eb)
                val rawGain = (lEnh / lOrig).coerceIn(0.95f, 2.15f)
                // v6.3.2 iPhone Night Mode Calibration:
                // 1) Night-sky black anchor: taper gain near pure black (<0.075) so night skies stay
                //    deep, clean ink-black instead of noisy grey-blue.
                // 2) Neon / streetlamp anti-blowout guard: fade gain starting at 0.62 so bright
                //    signs and lamps retain color instead of clipping to flat white.
                val blkT = ((lOrig - 0.015f) / 0.060f).coerceIn(0f, 1f)
                val blackAnchor = blkT * blkT * (3f - 2f * blkT)
                val hiGuard = if (lOrig > 0.62f) ((0.96f - lOrig) / 0.34f).coerceIn(0f, 1f) else 1f
                gainMap[i] = 1f + (rawGain - 1f) * blendStrength * hiGuard * blackAnchor
            }

            val out = if (bitmap.isMutable) bitmap else bitmap.copy(Bitmap.Config.ARGB_8888, true)
            val w = out.width
            val h = out.height
            val row = IntArray(w)
            for (y in 0 until h) {
                val gy = ((y * SIZE) / h).coerceIn(0, SIZE - 1)
                val rowOff = gy * SIZE
                out.getPixels(row, 0, w, 0, y, w, 1)
                for (x in 0 until w) {
                    val gx = ((x * SIZE) / w).coerceIn(0, SIZE - 1)
                    val gain = gainMap[rowOff + gx]
                    if (gain > 1.01f) {
                        val p = row[x]
                        val r = (((p ushr 16) and 0xFF) * gain).toInt().coerceIn(0, 255)
                        val g = (((p ushr 8) and 0xFF) * gain).toInt().coerceIn(0, 255)
                        val b = ((p and 0xFF) * gain).toInt().coerceIn(0, 255)
                        row[x] = (p and 0xFF000000.toInt()) or (r shl 16) or (g shl 8) or b
                    }
                }
                out.setPixels(row, 0, w, 0, y, w, 1)
            }
            out
        } catch (_: Throwable) {
            bitmap
        } finally {
            if (scaled !== bitmap && !scaled.isRecycled) scaled.recycle()
        }
    }
}
