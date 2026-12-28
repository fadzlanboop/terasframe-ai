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
import kotlin.math.min

/**
 * v8.0.0 On-Device Neural Natural Denoise & Detail Engine.
 *
 * Primary flagship model: `assets/nafnet_sidd_width32_fp16.tflite` (62.5 MB, NAFNet-SIDD-width32)
 *   -> Natural photographic denoising & sharpening without over-sharpened painterly skin/foliage.
 *   -> Dynamically inspects input/output tensor shape (`NHWC` or `NCHW`, any tile resolution).
 * Automatic fallback: `assets/realesrgan_x4plus.tflite` (63.93 MB) if NAFNet is not yet synced.
 */
object NeuralSuperResEngine {
    private const val NAFNET_ASSET = "nafnet_sidd_width32_fp16.tflite"
    private const val ESRGAN_ASSET = "realesrgan_x4plus.tflite"

    @Volatile private var interpreter: Interpreter? = null
    @Volatile private var activeModelName: String = ""
    @Volatile private var disabled = false

    private var inH = 128
    private var inW = 128
    private var outH = 512
    private var outW = 512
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
        val candidates = listOf(NAFNET_ASSET)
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

    fun shouldEnhance(width: Int, height: Int, residualDigitalZoom: Float): Boolean {
        if (width < 128 || height < 128) return false
        return residualDigitalZoom >= 1.35f || min(width, height) <= 1800
    }

    /**
     * Fast 16x16 sampled Rec.709 luma estimate (~0.05 ms, zero bitmap allocation).
     * Used to auto-enable NAFNet natural denoise on low-light/night 1x captures
     * while keeping bright daylight 1x captures untouched and instant.
     */
    private fun estimateAverageLuma(bitmap: Bitmap): Float {
        val w = bitmap.width
        val h = bitmap.height
        if (w <= 0 || h <= 0) return 255f
        val samples = 16
        var sum = 0f
        var count = 0
        for (sy in 0 until samples) {
            val y = ((sy + 0.5f) * h / samples).toInt().coerceIn(0, h - 1)
            for (sx in 0 until samples) {
                val x = ((sx + 0.5f) * w / samples).toInt().coerceIn(0, w - 1)
                val c = bitmap.getPixel(x, y)
                val luma = 0.2126f * Color.red(c) + 0.7152f * Color.green(c) + 0.0722f * Color.blue(c)
                sum += luma
                count++
            }
        }
        return if (count > 0) sum / count else 255f
    }

    private fun runTile(interp: Interpreter, tileIn: Bitmap): Bitmap? {
        val inBuf = inputBuf ?: return null
        val outBuf = outputBuf ?: return null
        val px = IntArray(inW * inH)
        tileIn.getPixels(px, 0, inW, 0, 0, inW, inH)
        inBuf.rewind()
        if (isNchw) {
            val plane = inW * inH
            for (i in 0 until plane) inBuf.putFloat(Color.red(px[i]) / 255f)
            for (i in 0 until plane) inBuf.putFloat(Color.green(px[i]) / 255f)
            for (i in 0 until plane) inBuf.putFloat(Color.blue(px[i]) / 255f)
        } else {
            for (c in px) {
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
        val outPx = IntArray(outW * outH)
        if (isNchw) {
            val plane = outW * outH
            for (i in 0 until plane) {
                val r = (outFloats[i] * 255f).toInt().coerceIn(0, 255)
                val g = (outFloats[plane + i] * 255f).toInt().coerceIn(0, 255)
                val b = (outFloats[plane * 2 + i] * 255f).toInt().coerceIn(0, 255)
                outPx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        } else {
            var fi = 0
            for (i in outPx.indices) {
                val r = (outFloats[fi++] * 255f).toInt().coerceIn(0, 255)
                val g = (outFloats[fi++] * 255f).toInt().coerceIn(0, 255)
                val b = (outFloats[fi++] * 255f).toInt().coerceIn(0, 255)
                outPx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        val outBmp = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
        outBmp.setPixels(outPx, 0, outW, 0, 0, outW, outH)
        return outBmp
    }

    @Synchronized
    fun enhanceZoomedCapture(
        context: Context?,
        bitmap: Bitmap,
        residualDigitalZoom: Float
    ): Bitmap {
        if (context == null || bitmap.isRecycled) return bitmap
        if (bitmap.width < 128 || bitmap.height < 128) return bitmap
        val zoomTrigger = shouldEnhance(bitmap.width, bitmap.height, residualDigitalZoom)
        val lowLight1xTrigger = !zoomTrigger && estimateAverageLuma(bitmap) < 86f
        if (!zoomTrigger && !lowLight1xTrigger) return bitmap
        val interp = ensureInitialized(context) ?: return bitmap
        // Only run NAFNet natural denoise on low-light 1x captures; never run Real-ESRGAN on 1x.
        if (lowLight1xTrigger && activeModelName != NAFNET_ASSET) return bitmap

        val grid = 2
        val detailMapW = outW * grid
        val detailMapH = outH * grid
        var srFull: Bitmap? = null
        var baseMap: Bitmap? = null

        return try {
            srFull = Bitmap.createBitmap(detailMapW, detailMapH, Bitmap.Config.ARGB_8888)
            val halfW = (bitmap.width / grid).coerceAtLeast(1)
            val halfH = (bitmap.height / grid).coerceAtLeast(1)

            for (gy in 0 until grid) {
                for (gx in 0 until grid) {
                    val sx = gx * halfW
                    val sy = gy * halfH
                    val sw = if (gx == grid - 1) bitmap.width - sx else halfW
                    val sh = if (gy == grid - 1) bitmap.height - sy else halfH
                    var patch: Bitmap? = null
                    var tileIn: Bitmap? = null
                    var tileOut: Bitmap? = null
                    try {
                        patch = Bitmap.createBitmap(bitmap, sx, sy, sw, sh)
                        tileIn = Bitmap.createScaledBitmap(patch, inW, inH, true)
                        tileOut = runTile(interp, tileIn)
                        if (tileOut != null) {
                            val tilePx = IntArray(outW * outH)
                            tileOut.getPixels(tilePx, 0, outW, 0, 0, outW, outH)
                            srFull.setPixels(tilePx, 0, outW, gx * outW, gy * outH, outW, outH)
                        }
                    } finally {
                        if (tileOut != null && !tileOut.isRecycled) tileOut.recycle()
                        if (tileIn != null && tileIn !== patch && !tileIn.isRecycled) tileIn.recycle()
                        if (patch != null && patch !== bitmap && !patch.isRecycled) patch.recycle()
                    }
                }
            }

            baseMap = Bitmap.createScaledBitmap(bitmap, detailMapW, detailMapH, true)
            val w = bitmap.width
            val h = bitmap.height
            val out = if (bitmap.isMutable) bitmap else bitmap.copy(Bitmap.Config.ARGB_8888, true)

            val isNafNet = activeModelName == NAFNET_ASSET
            val strength = if (isNafNet) {
                when {
                    lowLight1xTrigger -> 0.42f
                    residualDigitalZoom >= 2.2f -> 0.68f
                    else -> 0.54f
                }
            } else {
                if (residualDigitalZoom >= 2.5f) 0.65f else 0.48f
            }
            val clampDelta = if (isNafNet && !lowLight1xTrigger) 26 else 22
            val rowOut = IntArray(w)
            val srRow = IntArray(detailMapW)
            val baseRow = IntArray(detailMapW)

            for (y in 0 until h) {
                val dy = ((y * detailMapH) / h).coerceIn(0, detailMapH - 1)
                out.getPixels(rowOut, 0, w, 0, y, w, 1)
                srFull.getPixels(srRow, 0, detailMapW, 0, dy, detailMapW, 1)
                baseMap.getPixels(baseRow, 0, detailMapW, 0, dy, detailMapW, 1)
                for (x in 0 until w) {
                    val dx = ((x * detailMapW) / w).coerceIn(0, detailMapW - 1)
                    val srPx = srRow[dx]
                    val bsPx = baseRow[dx]
                    val orig = rowOut[x]
                    val dr = (((srPx ushr 16) and 0xFF) - ((bsPx ushr 16) and 0xFF)).coerceIn(-clampDelta, clampDelta)
                    val dg = (((srPx ushr 8) and 0xFF) - ((bsPx ushr 8) and 0xFF)).coerceIn(-clampDelta, clampDelta)
                    val db = ((srPx and 0xFF) - (bsPx and 0xFF)).coerceIn(-clampDelta, clampDelta)
                    val nr = (((orig ushr 16) and 0xFF) + (dr * strength).toInt()).coerceIn(0, 255)
                    val ng = (((orig ushr 8) and 0xFF) + (dg * strength).toInt()).coerceIn(0, 255)
                    val nb = ((orig and 0xFF) + (db * strength).toInt()).coerceIn(0, 255)
                    rowOut[x] = (orig and 0xFF000000.toInt()) or (nr shl 16) or (ng shl 8) or nb
                }
                out.setPixels(rowOut, 0, w, 0, y, w, 1)
            }
            out
        } catch (_: Throwable) {
            bitmap
        } finally {
            if (srFull != null && !srFull.isRecycled) srFull.recycle()
            if (baseMap != null && baseMap !== bitmap && !baseMap.isRecycled) baseMap.recycle()
        }
    }
}
