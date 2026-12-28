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
 * v8.6.6 On-Device Neural Low-Light / Night Engine.
 *
 * Primary model: `assets/cpga_fp16.tflite` (CPGA-Net Channel-Prior + Gamma Correction, LiteRT FP16, ~2 ms)
 *   -> Cleaner night color fidelity without Zero-DCE global color shift.
 *   -> Dynamically inspects input/output tensor layout (`NHWC` or `NCHW`) and tile resolution.
 * Automatic fallback: `assets/zerodce_512.tflite` (0.32 MB, LiteRT FLOAT32).
 *
 * Activates automatically during background post-capture ONLY on genuinely dark scenes
 * (`meanLuma < 82f`). Extracts a smooth per-pixel luminance gain map and applies it to the
 * FULL resolution bitmap with highlight roll-off protection (`luma > 210` fades gain smoothly
 * to `1.0`), preserving full sensor sharpness while lifting night shadows cleanly.
 */
object NeuralLowLightEngine {
    private const val CPGA_ASSET = "cpga_fp16.tflite"
    private const val ZERODCE_ASSET = "zerodce_512.tflite"
    const val DARK_SCENE_LUMA_THRESHOLD = 82f

    @Volatile private var interpreter: Interpreter? = null
    @Volatile private var activeModelName: String = ""
    @Volatile private var disabled = false

    private var inH = 256
    private var inW = 256
    private var outH = 256
    private var outW = 256
    private var isNchw = false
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
        val appCtx = context.applicationContext
        val candidates = listOf(CPGA_ASSET, ZERODCE_ASSET)
        for (assetName in candidates) {
            try {
                val opts = Interpreter.Options().apply {
                    setNumThreads(4)
                    setUseXNNPACK(true)
                }
                val interp = Interpreter(loadModelMapped(appCtx, assetName), opts)
                val inShape = interp.getInputTensor(0).shape()
                val outShape = interp.getOutputTensor(0).shape()
                if (inShape.size == 4 && outShape.size == 4) {
                    if (inShape[1] == 3 && inShape[3] != 3) {
                        isNchw = true
                        inH = inShape[2].coerceAtLeast(64)
                        inW = inShape[3].coerceAtLeast(64)
                        outH = outShape[2].coerceAtLeast(64)
                        outW = outShape[3].coerceAtLeast(64)
                    } else {
                        isNchw = false
                        inH = inShape[1].coerceAtLeast(64)
                        inW = inShape[2].coerceAtLeast(64)
                        outH = outShape[1].coerceAtLeast(64)
                        outW = outShape[2].coerceAtLeast(64)
                    }
                }
                inputBuf = ByteBuffer.allocateDirect(1 * inH * inW * 3 * 4).order(ByteOrder.nativeOrder())
                outputBuf = ByteBuffer.allocateDirect(1 * outH * outW * 3 * 4).order(ByteOrder.nativeOrder())
                interpreter = interp
                activeModelName = assetName
                return interp
            } catch (_: Throwable) {
                // Try next candidate
            }
        }
        disabled = true
        return null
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
     * Enhances dark/night full-resolution captures in place using CPGA-Net (with Zero-DCE fallback)
     * illumination gain maps while keeping highlights intact and full sensor sharpness untouched.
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

        val scaled = runCatching { Bitmap.createScaledBitmap(bitmap, inW, inH, true) }.getOrNull()
            ?: return bitmap
        return try {
            val pxIn = IntArray(inW * inH)
            scaled.getPixels(pxIn, 0, inW, 0, 0, inW, inH)
            inBuf.rewind()
            if (isNchw) {
                val plane = inW * inH
                for (i in 0 until plane) inBuf.putFloat(Color.red(pxIn[i]) / 255f)
                for (i in 0 until plane) inBuf.putFloat(Color.green(pxIn[i]) / 255f)
                for (i in 0 until plane) inBuf.putFloat(Color.blue(pxIn[i]) / 255f)
            } else {
                for (c in pxIn) {
                    inBuf.putFloat(Color.red(c) / 255f)
                    inBuf.putFloat(Color.green(c) / 255f)
                    inBuf.putFloat(Color.blue(c) / 255f)
                }
            }
            inBuf.rewind()
            outBuf.rewind()
            interp.run(inBuf, outBuf)
            outBuf.rewind()

            val outFloats = FloatArray(outW * outH * 3)
            outBuf.asFloatBuffer().get(outFloats)

            val gainMap = FloatArray(outW * outH)
            val planeOut = outW * outH
            for (y in 0 until outH) {
                val sy = ((y * inH) / outH).coerceIn(0, inH - 1)
                for (x in 0 until outW) {
                    val sx = ((x * inW) / outW).coerceIn(0, inW - 1)
                    val outIdx = y * outW + x
                    val orig = pxIn[sy * inW + sx]
                    val or = Color.red(orig) / 255f
                    val og = Color.green(orig) / 255f
                    val ob = Color.blue(orig) / 255f
                    val er: Float
                    val eg: Float
                    val eb: Float
                    if (isNchw) {
                        er = outFloats[outIdx].coerceIn(0f, 1f)
                        eg = outFloats[planeOut + outIdx].coerceIn(0f, 1f)
                        eb = outFloats[planeOut * 2 + outIdx].coerceIn(0f, 1f)
                    } else {
                        val fi = outIdx * 3
                        er = outFloats[fi].coerceIn(0f, 1f)
                        eg = outFloats[fi + 1].coerceIn(0f, 1f)
                        eb = outFloats[fi + 2].coerceIn(0f, 1f)
                    }
                    val lOrig = (0.2126f * or + 0.7152f * og + 0.0722f * ob).coerceAtLeast(0.025f)
                    val lEnh = (0.2126f * er + 0.7152f * eg + 0.0722f * eb)
                    val maxGain = if (activeModelName == CPGA_ASSET) 2.25f else 2.15f
                    val rawGain = (lEnh / lOrig).coerceIn(0.95f, maxGain)
                    gainMap[outIdx] = 1f + (rawGain - 1f) * blendStrength
                }
            }

            for (v in gainMap) {
                if (!v.isFinite()) return bitmap
            }
            val w = bitmap.width
            val h = bitmap.height
            val out = if (bitmap.isMutable) bitmap else bitmap.copy(Bitmap.Config.ARGB_8888, true)
            val rowPx = IntArray(w)
            val scaleX = if (w > 1) (outW - 1).toFloat() / (w - 1).toFloat() else 0f
            val scaleY = if (h > 1) (outH - 1).toFloat() / (h - 1).toFloat() else 0f
            for (y in 0 until h) {
                val fy = y * scaleY
                val gy0 = fy.toInt().coerceIn(0, outH - 1)
                val gy1 = (gy0 + 1).coerceAtMost(outH - 1)
                val wy = fy - gy0
                val gRow0 = gy0 * outW
                val gRow1 = gy1 * outW
                out.getPixels(rowPx, 0, w, 0, y, w, 1)
                for (x in 0 until w) {
                    val fx = x * scaleX
                    val gx0 = fx.toInt().coerceIn(0, outW - 1)
                    val gx1 = (gx0 + 1).coerceAtMost(outW - 1)
                    val wx = fx - gx0
                    val gTop = gainMap[gRow0 + gx0] * (1f - wx) + gainMap[gRow0 + gx1] * wx
                    val gBot = gainMap[gRow1 + gx0] * (1f - wx) + gainMap[gRow1 + gx1] * wx
                    val gain = gTop * (1f - wy) + gBot * wy
                    if (gain > 1.005f) {
                        val c = rowPx[x]
                        val r = (c ushr 16) and 0xFF
                        val g = (c ushr 8) and 0xFF
                        val b = c and 0xFF
                        val luma = 0.2126f * r + 0.7152f * g + 0.0722f * b
                        val hiProtect = ((245f - luma) / 45f).coerceIn(0f, 1f)
                        val effGain = 1f + (gain - 1f) * hiProtect
                        val nr = (r * effGain).toInt().coerceIn(0, 255)
                        val ng = (g * effGain).toInt().coerceIn(0, 255)
                        val nb = (b * effGain).toInt().coerceIn(0, 255)
                        rowPx[x] = (c and 0xFF000000.toInt()) or (nr shl 16) or (ng shl 8) or nb
                    }
                }
                out.setPixels(rowPx, 0, w, 0, y, w, 1)
            }
            out
        } catch (_: Throwable) {
            bitmap
        } finally {
            if (scaled !== bitmap && !scaled.isRecycled) scaled.recycle()
        }
    }
}
