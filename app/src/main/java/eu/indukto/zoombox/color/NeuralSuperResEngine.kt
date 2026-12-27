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
 * v6.5.0 On-Device Neural Super-Resolution Engine powered by Qualcomm AI Hub Real-ESRGAN-x4plus.
 *
 * Primary bundled model: `assets/realesrgan_x4plus.tflite` (63.93 MB, Universal TFLite FLOAT32).
 * - Input:  `[1, 128, 128, 3]` FLOAT32 (`0..1` RGB)
 * - Output: `[1, 512, 512, 3]` FLOAT32 (`0..1` RGB, 4x flagship neural super-resolution)
 *
 * Thread-safe (`@Synchronized`) with strict `try/finally` native Bitmap cleanup to prevent
 * leaks or OOM under rapid burst shooting on Samsung Galaxy A56.
 */
object NeuralSuperResEngine {
    private const val MODEL_ASSET = "realesrgan_x4plus.tflite"
    private const val IN_SIZE = 128
    private const val OUT_SIZE = 512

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
            inputBuf = ByteBuffer.allocateDirect(1 * IN_SIZE * IN_SIZE * 3 * 4).order(ByteOrder.nativeOrder())
            outputBuf = ByteBuffer.allocateDirect(1 * OUT_SIZE * OUT_SIZE * 3 * 4).order(ByteOrder.nativeOrder())
            interpreter = interp
            interp
        } catch (_: Throwable) {
            disabled = true
            null
        }
    }

    fun shouldEnhance(width: Int, height: Int, residualDigitalZoom: Float): Boolean {
        if (width < 128 || height < 128) return false
        return residualDigitalZoom >= 1.5f || min(width, height) <= 1600
    }

    private fun runTileSr(interp: Interpreter, tile128: Bitmap): Bitmap? {
        val inBuf = inputBuf ?: return null
        val outBuf = outputBuf ?: return null
        val px = IntArray(IN_SIZE * IN_SIZE)
        tile128.getPixels(px, 0, IN_SIZE, 0, 0, IN_SIZE, IN_SIZE)
        inBuf.rewind()
        for (c in px) {
            inBuf.putFloat(Color.red(c) / 255f)
            inBuf.putFloat(Color.green(c) / 255f)
            inBuf.putFloat(Color.blue(c) / 255f)
        }
        inBuf.rewind()
        outBuf.rewind()
        interp.run(inBuf, outBuf)
        outBuf.rewind()

        val outFloats = FloatArray(OUT_SIZE * OUT_SIZE * 3)
        outBuf.asFloatBuffer().get(outFloats)
        val outPx = IntArray(OUT_SIZE * OUT_SIZE)
        var fi = 0
        for (i in outPx.indices) {
            val r = (outFloats[fi++] * 255f).toInt().coerceIn(0, 255)
            val g = (outFloats[fi++] * 255f).toInt().coerceIn(0, 255)
            val b = (outFloats[fi++] * 255f).toInt().coerceIn(0, 255)
            outPx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
        val outBmp = Bitmap.createBitmap(OUT_SIZE, OUT_SIZE, Bitmap.Config.ARGB_8888)
        outBmp.setPixels(outPx, 0, OUT_SIZE, 0, 0, OUT_SIZE, OUT_SIZE)
        return outBmp
    }

    @Synchronized
    fun enhanceZoomedCapture(
        context: Context?,
        bitmap: Bitmap,
        residualDigitalZoom: Float
    ): Bitmap {
        if (context == null || bitmap.isRecycled) return bitmap
        if (!shouldEnhance(bitmap.width, bitmap.height, residualDigitalZoom)) return bitmap
        val interp = ensureInitialized(context) ?: return bitmap

        val grid = 2
        val detailMapW = OUT_SIZE * grid
        val detailMapH = OUT_SIZE * grid
        var srFull: Bitmap? = null
        var base1024: Bitmap? = null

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
                    var tile128: Bitmap? = null
                    var sr512: Bitmap? = null
                    try {
                        patch = Bitmap.createBitmap(bitmap, sx, sy, sw, sh)
                        tile128 = Bitmap.createScaledBitmap(patch, IN_SIZE, IN_SIZE, true)
                        sr512 = runTileSr(interp, tile128)
                        if (sr512 != null) {
                            val tilePx = IntArray(OUT_SIZE * OUT_SIZE)
                            sr512.getPixels(tilePx, 0, OUT_SIZE, 0, 0, OUT_SIZE, OUT_SIZE)
                            srFull.setPixels(tilePx, 0, OUT_SIZE, gx * OUT_SIZE, gy * OUT_SIZE, OUT_SIZE, OUT_SIZE)
                        }
                    } finally {
                        if (sr512 != null && !sr512.isRecycled) sr512.recycle()
                        if (tile128 != null && tile128 !== patch && !tile128.isRecycled) tile128.recycle()
                        if (patch != null && patch !== bitmap && !patch.isRecycled) patch.recycle()
                    }
                }
            }

            base1024 = Bitmap.createScaledBitmap(bitmap, detailMapW, detailMapH, true)
            val w = bitmap.width
            val h = bitmap.height
            val out = if (bitmap.isMutable) bitmap else bitmap.copy(Bitmap.Config.ARGB_8888, true)

            val strength = if (residualDigitalZoom >= 2.5f) 0.65f else 0.48f
            val rowOut = IntArray(w)
            val srRow = IntArray(detailMapW)
            val baseRow = IntArray(detailMapW)

            for (y in 0 until h) {
                val dy = ((y * detailMapH) / h).coerceIn(0, detailMapH - 1)
                out.getPixels(rowOut, 0, w, 0, y, w, 1)
                srFull.getPixels(srRow, 0, detailMapW, 0, dy, detailMapW, 1)
                base1024.getPixels(baseRow, 0, detailMapW, 0, dy, detailMapW, 1)
                for (x in 0 until w) {
                    val dx = ((x * detailMapW) / w).coerceIn(0, detailMapW - 1)
                    val srPx = srRow[dx]
                    val bsPx = baseRow[dx]
                    val orig = rowOut[x]
                    val dr = (((srPx ushr 16) and 0xFF) - ((bsPx ushr 16) and 0xFF)).coerceIn(-22, 22)
                    val dg = (((srPx ushr 8) and 0xFF) - ((bsPx ushr 8) and 0xFF)).coerceIn(-22, 22)
                    val db = ((srPx and 0xFF) - (bsPx and 0xFF)).coerceIn(-22, 22)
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
            if (base1024 != null && base1024 !== bitmap && !base1024.isRecycled) base1024.recycle()
        }
    }
}
