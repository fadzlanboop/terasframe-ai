package eu.indukto.zoombox.color

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.abs
import kotlin.math.min

/**
 * v8.6.6 On-Device Flagship Photo Enhancement Suite (Zero Real-ESRGAN, Zero Plastic GAN Look):
 *
 * 1. `assets/realplksr_x4.onnx` (28.3 MB, darktable-org RealPLKSR 4x MSSIM-pretrain, ONNX Runtime)
 *    -> Pure-CNN Partial Large Kernel super-resolution for digital zoom >= 1.35x & tight AI crops.
 *    -> Static 256x256 -> 1024x1024 RGB [0,1] NCHW; conservative photographic detail with zero hallucination.
 * 2. `assets/nafnet_sidd_width32_fp16.tflite` (59.6 MB, NAFNet-SIDD-width32, LiteRT FP16)
 *    -> Natural photographic denoising for low-light/night & zoomed captures without painterly skin/foliage.
 * 3. `assets/nafnet_gopro_width32_fp16.tflite` (36.5 MB, NAFNet-GoPro-width32, LiteRT FP16)
 *    -> Automatic handheld motion-deblur rescue when fast Laplacian sharpness indicates subtle softness.
 */
object NeuralSuperResEngine {
    private const val NAFNET_DENOISE_ASSET = "nafnet_sidd_width32_fp16.tflite"
    private const val NAFNET_DEBLUR_ASSET = "nafnet_gopro_width32_fp16.tflite"
    private const val REALPLKSR_ONNX_ASSET = "realplksr_x4.onnx"

    private class LiteRtRunner(
        val interpreter: Interpreter,
        val inW: Int,
        val inH: Int,
        val outW: Int,
        val outH: Int,
        val isNchw: Boolean,
        val inputBuf: ByteBuffer,
        val outputBuf: ByteBuffer
    )

    @Volatile private var denoiseRunner: LiteRtRunner? = null
    @Volatile private var denoiseDisabled = false

    @Volatile private var deblurRunner: LiteRtRunner? = null
    @Volatile private var deblurDisabled = false

    @Volatile private var plksrSession: OrtSession? = null
    @Volatile private var plksrInputName: String = ""
    @Volatile private var plksrDisabled = false

    private fun loadModelMapped(context: Context, assetName: String): MappedByteBuffer {
        val afd = context.assets.openFd(assetName)
        FileInputStream(afd.fileDescriptor).use { fis ->
            return fis.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
        }
    }

    private fun createLiteRtRunner(context: Context, assetName: String): LiteRtRunner? {
        return try {
            val opts = Interpreter.Options().apply {
                setNumThreads(4)
                setUseXNNPACK(true)
            }
            val interp = Interpreter(loadModelMapped(context.applicationContext, assetName), opts)
            val inShape = interp.getInputTensor(0).shape()
            val outShape = interp.getOutputTensor(0).shape()
            var isNchw = false
            var inH = 256
            var inW = 256
            var outH = 256
            var outW = 256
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
            LiteRtRunner(
                interpreter = interp,
                inW = inW,
                inH = inH,
                outW = outW,
                outH = outH,
                isNchw = isNchw,
                inputBuf = ByteBuffer.allocateDirect(1 * inH * inW * 3 * 4).order(ByteOrder.nativeOrder()),
                outputBuf = ByteBuffer.allocateDirect(1 * outH * outW * 3 * 4).order(ByteOrder.nativeOrder())
            )
        } catch (_: Throwable) {
            null
        }
    }

    @Synchronized
    private fun ensureDenoise(context: Context): LiteRtRunner? {
        if (denoiseDisabled) return null
        denoiseRunner?.let { return it }
        val r = createLiteRtRunner(context, NAFNET_DENOISE_ASSET)
        if (r != null) denoiseRunner = r else denoiseDisabled = true
        return r
    }

    @Synchronized
    private fun ensureDeblur(context: Context): LiteRtRunner? {
        if (deblurDisabled) return null
        deblurRunner?.let { return it }
        val r = createLiteRtRunner(context, NAFNET_DEBLUR_ASSET)
        if (r != null) deblurRunner = r else deblurDisabled = true
        return r
    }

    @Synchronized
    private fun ensureRealPlksr(context: Context): OrtSession? {
        if (plksrDisabled) return null
        plksrSession?.let { return it }
        return try {
            val bytes = context.applicationContext.assets.open(REALPLKSR_ONNX_ASSET).use { it.readBytes() }
            val env = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(4)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            val session = env.createSession(bytes, opts)
            plksrInputName = session.inputNames.iterator().next()
            plksrSession = session
            session
        } catch (_: Throwable) {
            plksrDisabled = true
            null
        }
    }

    fun shouldEnhance(width: Int, height: Int, residualDigitalZoom: Float): Boolean {
        if (width < 128 || height < 128) return false
        return residualDigitalZoom >= 1.35f || min(width, height) <= 1800
    }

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
                sum += 0.2126f * Color.red(c) + 0.7152f * Color.green(c) + 0.0722f * Color.blue(c)
                count++
            }
        }
        return if (count > 0) sum / count else 255f
    }

    /**
     * Fast sampled Laplacian sharpness estimate on a 64x64 center probe (~0.2 ms).
     * Low score (< 135f) indicates subtle handheld motion softness that benefits from NAFNet-GoPro deblur.
     */
    private fun estimateCenterSharpness(bitmap: Bitmap): Float {
        val w = bitmap.width
        val h = bitmap.height
        if (w < 64 || h < 64) return 255f
        val probe = 48
        val x0 = (w - probe) / 2
        val y0 = (h - probe) / 2
        val px = IntArray(probe * probe)
        bitmap.getPixels(px, 0, probe, x0, y0, probe, probe)
        val luma = FloatArray(probe * probe) { i ->
            val c = px[i]
            0.2126f * ((c ushr 16) and 0xFF) + 0.7152f * ((c ushr 8) and 0xFF) + 0.0722f * (c and 0xFF)
        }
        var sumAbsLap = 0f
        var count = 0
        for (y in 1 until probe - 1) {
            val row = y * probe
            for (x in 1 until probe - 1) {
                val lap = 4f * luma[row + x] -
                    luma[row + x - 1] - luma[row + x + 1] -
                    luma[row - probe + x] - luma[row + probe + x]
                sumAbsLap += abs(lap)
                count++
            }
        }
        return if (count > 0) (sumAbsLap / count) * 12f else 255f
    }

    private fun runLiteRtTile(runner: LiteRtRunner, tileIn: Bitmap): Bitmap? {
        val inW = runner.inW
        val inH = runner.inH
        val outW = runner.outW
        val outH = runner.outH
        val px = IntArray(inW * inH)
        tileIn.getPixels(px, 0, inW, 0, 0, inW, inH)
        val inBuf = runner.inputBuf
        val outBuf = runner.outputBuf
        inBuf.rewind()
        if (runner.isNchw) {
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
        runner.interpreter.run(inBuf, outBuf)
        outBuf.rewind()

        val outFloats = FloatArray(outW * outH * 3)
        outBuf.asFloatBuffer().get(outFloats)
        val outPx = IntArray(outW * outH)
        if (runner.isNchw) {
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

    private fun runRealPlksrTile(session: OrtSession, tileIn256: Bitmap): Bitmap? {
        val inSize = 256
        val outSize = 1024
        val planeIn = inSize * inSize
        val px = IntArray(planeIn)
        tileIn256.getPixels(px, 0, inSize, 0, 0, inSize, inSize)
        val inFloats = FloatArray(planeIn * 3)
        for (i in 0 until planeIn) {
            val c = px[i]
            inFloats[i] = ((c ushr 16) and 0xFF) / 255f
            inFloats[planeIn + i] = ((c ushr 8) and 0xFF) / 255f
            inFloats[planeIn * 2 + i] = (c and 0xFF) / 255f
        }
        val env = OrtEnvironment.getEnvironment()
        return OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(inFloats),
            longArrayOf(1L, 3L, inSize.toLong(), inSize.toLong())
        ).use { tensor ->
            session.run(mapOf(plksrInputName to tensor)).use { results ->
                val outTensor = results[0] as? OnnxTensor ?: return@use null
                val fb = outTensor.floatBuffer ?: return@use null
                val planeOut = outSize * outSize
                if (fb.remaining() < planeOut * 3) return@use null
                val outFloats = FloatArray(planeOut * 3)
                fb.get(outFloats)
                val outPx = IntArray(planeOut)
                for (i in 0 until planeOut) {
                    val r = (outFloats[i].coerceIn(0f, 1f) * 255f).toInt()
                    val g = (outFloats[planeOut + i].coerceIn(0f, 1f) * 255f).toInt()
                    val b = (outFloats[planeOut * 2 + i].coerceIn(0f, 1f) * 255f).toInt()
                    outPx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                }
                val outBmp = Bitmap.createBitmap(outSize, outSize, Bitmap.Config.ARGB_8888)
                outBmp.setPixels(outPx, 0, outSize, 0, 0, outSize, outSize)
                outBmp
            }
        }
    }

    private fun applyDetailTransfer(
        bitmap: Bitmap,
        inW: Int,
        inH: Int,
        outW: Int,
        outH: Int,
        strength: Float,
        clampDelta: Int,
        tileFn: (Bitmap) -> Bitmap?
    ): Bitmap {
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
                        tileOut = tileFn(tileIn)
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

    @Synchronized
    fun enhanceZoomedCapture(
        context: Context?,
        bitmap: Bitmap,
        residualDigitalZoom: Float
    ): Bitmap {
        if (context == null || bitmap.isRecycled) return bitmap
        if (bitmap.width < 128 || bitmap.height < 128) return bitmap

        val zoomTrigger = shouldEnhance(bitmap.width, bitmap.height, residualDigitalZoom)
        val avgLuma = estimateAverageLuma(bitmap)
        val lowLightTrigger = avgLuma < 86f
        val softnessTrigger = (zoomTrigger || lowLightTrigger) && estimateCenterSharpness(bitmap) < 135f
        if (!zoomTrigger && !lowLightTrigger) return bitmap

        var current = bitmap

        // Stage 1: NAFNet-SIDD-width32 natural photographic denoise (low-light or zoomed shots)
        if (lowLightTrigger || zoomTrigger) {
            val denoise = ensureDenoise(context)
            if (denoise != null) {
                val denoiseStrength = when {
                    lowLightTrigger && !zoomTrigger -> 0.44f
                    residualDigitalZoom >= 2.2f -> 0.56f
                    else -> 0.48f
                }
                current = applyDetailTransfer(
                    bitmap = current,
                    inW = denoise.inW,
                    inH = denoise.inH,
                    outW = denoise.outW,
                    outH = denoise.outH,
                    strength = denoiseStrength,
                    clampDelta = 24
                ) { tile -> runLiteRtTile(denoise, tile) }
            }
        }

        // Stage 2: RealPLKSR 4x ONNX photographic super-resolution (digital zoom >= 1.35x or tight AI crop)
        if (zoomTrigger) {
            val plksr = ensureRealPlksr(context)
            if (plksr != null) {
                val srStrength = if (residualDigitalZoom >= 2.2f) 0.72f else 0.58f
                current = applyDetailTransfer(
                    bitmap = current,
                    inW = 256,
                    inH = 256,
                    outW = 1024,
                    outH = 1024,
                    strength = srStrength,
                    clampDelta = 28
                ) { tile -> runRealPlksrTile(plksr, tile) }
            }
        }

        // Stage 3: NAFNet-GoPro-width32 motion-deblur rescue (only when subtle handheld softness is detected)
        if (softnessTrigger) {
            val deblur = ensureDeblur(context)
            if (deblur != null) {
                current = applyDetailTransfer(
                    bitmap = current,
                    inW = deblur.inW,
                    inH = deblur.inH,
                    outW = deblur.outW,
                    outH = deblur.outH,
                    strength = 0.45f,
                    clampDelta = 24
                ) { tile -> runLiteRtTile(deblur, tile) }
            }
        }

        return current
    }
}
