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
 * v8.7.8 On-Device Flagship Photo Enhancement Suite (Seamless, Seam-Free & Artifact-Guarded):
 *
 * 1. `assets/realplksr_x4.onnx` (28.3 MB, darktable-org RealPLKSR 4x MSSIM-pretrain, ONNX Runtime)
 *    -> Pure-CNN Partial Large Kernel super-resolution for digital zoom >= 1.35x & tight AI crops.
 *    -> Uses overlapping feathered tiles + bilinear detail transfer + per-tile artifact guard (zero 50% seam, zero blocks).
 * 2. `assets/nafnet_sidd_width32_fp16.tflite` (59.6 MB, NAFNet-SIDD-width32, LiteRT FP16)
 *    -> Strictly gated to genuine low-light/night scenes (avgLuma < 72f; never runs on clean ISO 50 daylight/sunset shots).
 *    -> Single-pass seamless full-frame + bilinear residual + strict noise-reduction invariant guard.
 * 3. `assets/nafnet_gopro_width32_fp16.tflite` (36.5 MB, NAFNet-GoPro-width32, LiteRT FP16)
 *    -> Automatic handheld motion-deblur rescue only on textured soft scenes (ignores smooth sky/walls).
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
     * Fast sampled Laplacian sharpness estimate on a 48x48 center probe (~0.2 ms).
     * Returns 255f (skip deblur) on smooth/low-contrast centers (e.g., open sky or flat walls)
     * so NAFNet-GoPro never triggers falsely on clean sunset/sky frames.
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
        var minL = 255f
        var maxL = 0f
        val luma = FloatArray(probe * probe) { i ->
            val c = px[i]
            val l = 0.2126f * ((c ushr 16) and 0xFF) + 0.7152f * ((c ushr 8) and 0xFF) + 0.0722f * (c and 0xFF)
            if (l < minL) minL = l
            if (l > maxL) maxL = l
            l
        }
        // Smooth sky/wall patch: low contrast does NOT mean motion blur
        if (maxL - minL < 42f) return 255f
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

    /**
     * Strict mathematical artifact guard against FP16 overflow, checkerboard ringing, or mosaic corruption.
     * - Rejects any tile with excessive global color/luma drift (meanAbsDiff > 22).
     * - For denoisers (expectNoiseReduction = true), enforces that high-frequency Laplacian energy
     *   must NOT increase significantly above input (a denoiser that injects mosaic energy is rejected).
     */
    private fun isTileOutputSafe(
        tileIn: Bitmap,
        tileOut: Bitmap,
        expectNoiseReduction: Boolean
    ): Boolean {
        val w = tileOut.width
        val h = tileOut.height
        if (w < 16 || h < 16) return false
        val ref = if (tileIn.width == w && tileIn.height == h) {
            tileIn
        } else {
            Bitmap.createScaledBitmap(tileIn, w, h, true)
        }
        return try {
            val step = (min(w, h) / 48).coerceAtLeast(1)
            val cols = (w - 2) / step
            val rows = (h - 2) / step
            if (cols <= 2 || rows <= 2) return true

            val inPx = IntArray(w * h)
            val outPx = IntArray(w * h)
            ref.getPixels(inPx, 0, w, 0, 0, w, h)
            tileOut.getPixels(outPx, 0, w, 0, 0, w, h)

            var sumDiff = 0.0
            var sumInLap = 0.0
            var sumOutLap = 0.0
            var samples = 0

            var y = 1
            while (y < h - 1) {
                val row = y * w
                var x = 1
                while (x < w - 1) {
                    val idx = row + x
                    val ic = inPx[idx]
                    val oc = outPx[idx]
                    val ir = (ic ushr 16) and 0xFF
                    val ig = (ic ushr 8) and 0xFF
                    val ib = ic and 0xFF
                    val or = (oc ushr 16) and 0xFF
                    val og = (oc ushr 8) and 0xFF
                    val ob = oc and 0xFF

                    sumDiff += (abs(or - ir) + abs(og - ig) + abs(ob - ib)) / 3.0

                    fun lumaAt(arr: IntArray, p: Int): Double {
                        val c = arr[p]
                        return 0.2126 * ((c ushr 16) and 0xFF) +
                            0.7152 * ((c ushr 8) and 0xFF) +
                            0.0722 * (c and 0xFF)
                    }
                    val inLap = abs(
                        4.0 * lumaAt(inPx, idx) -
                            lumaAt(inPx, idx - 1) - lumaAt(inPx, idx + 1) -
                            lumaAt(inPx, idx - w) - lumaAt(inPx, idx + w)
                    )
                    val outLap = abs(
                        4.0 * lumaAt(outPx, idx) -
                            lumaAt(outPx, idx - 1) - lumaAt(outPx, idx + 1) -
                            lumaAt(outPx, idx - w) - lumaAt(outPx, idx + w)
                    )
                    sumInLap += inLap
                    sumOutLap += outLap
                    samples++
                    x += step
                }
                y += step
            }
            if (samples <= 0) return false
            val meanDiff = sumDiff / samples
            val meanInLap = sumInLap / samples
            val meanOutLap = sumOutLap / samples

            if (meanDiff > 22.0) return false
            if (expectNoiseReduction) {
                if (meanOutLap > meanInLap * 1.15 + 2.5) return false
            } else {
                if (meanOutLap > meanInLap * 2.35 + 12.0) return false
            }
            true
        } catch (_: Throwable) {
            false
        } finally {
            if (ref !== tileIn && !ref.isRecycled) ref.recycle()
        }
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
        // Guard against FP16 NaN / Inf overflow
        for (i in outFloats.indices step 17) {
            if (!outFloats[i].isFinite()) return null
        }

        val outPx = IntArray(outW * outH)
        if (runner.isNchw) {
            val plane = outW * outH
            for (i in 0 until plane) {
                val rf = outFloats[i]
                val gf = outFloats[plane + i]
                val bf = outFloats[plane * 2 + i]
                if (!rf.isFinite() || !gf.isFinite() || !bf.isFinite()) return null
                val r = (rf.coerceIn(0f, 1f) * 255f).toInt()
                val g = (gf.coerceIn(0f, 1f) * 255f).toInt()
                val b = (bf.coerceIn(0f, 1f) * 255f).toInt()
                outPx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        } else {
            var fi = 0
            for (i in outPx.indices) {
                val rf = outFloats[fi++]
                val gf = outFloats[fi++]
                val bf = outFloats[fi++]
                if (!rf.isFinite() || !gf.isFinite() || !bf.isFinite()) return null
                val r = (rf.coerceIn(0f, 1f) * 255f).toInt()
                val g = (gf.coerceIn(0f, 1f) * 255f).toInt()
                val b = (bf.coerceIn(0f, 1f) * 255f).toInt()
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
                    val rf = outFloats[i]
                    val gf = outFloats[planeOut + i]
                    val bf = outFloats[planeOut * 2 + i]
                    if (!rf.isFinite() || !gf.isFinite() || !bf.isFinite()) return@use null
                    val r = (rf.coerceIn(0f, 1f) * 255f).toInt()
                    val g = (gf.coerceIn(0f, 1f) * 255f).toInt()
                    val b = (bf.coerceIn(0f, 1f) * 255f).toInt()
                    outPx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                }
                val outBmp = Bitmap.createBitmap(outSize, outSize, Bitmap.Config.ARGB_8888)
                outBmp.setPixels(outPx, 0, outSize, 0, 0, outSize, outSize)
                outBmp
            }
        }
    }

    /**
     * Bilinear sample of signed RGB delta `(srMap - baseMap)` at normalized coordinates `(fx, fy)` in `[0, mw-1] x [0, mh-1]`.
     * Eliminates nearest-neighbor blockiness completely.
     */
    private fun applyBilinearDeltaTransfer(
        bitmap: Bitmap,
        srMap: Bitmap,
        baseMap: Bitmap,
        strength: Float,
        clampDelta: Int
    ): Bitmap {
        val mw = srMap.width
        val mh = srMap.height
        val srPx = IntArray(mw * mh)
        val bsPx = IntArray(mw * mh)
        srMap.getPixels(srPx, 0, mw, 0, 0, mw, mh)
        baseMap.getPixels(bsPx, 0, mw, 0, 0, mw, mh)

        // Precompute clamped per-pixel RGB deltas at map resolution
        val dR = FloatArray(mw * mh)
        val dG = FloatArray(mw * mh)
        val dB = FloatArray(mw * mh)
        for (i in srPx.indices) {
            val s = srPx[i]
            val b = bsPx[i]
            dR[i] = (((s ushr 16) and 0xFF) - ((b ushr 16) and 0xFF)).coerceIn(-clampDelta, clampDelta).toFloat()
            dG[i] = (((s ushr 8) and 0xFF) - ((b ushr 8) and 0xFF)).coerceIn(-clampDelta, clampDelta).toFloat()
            dB[i] = ((s and 0xFF) - (b and 0xFF)).coerceIn(-clampDelta, clampDelta).toFloat()
        }

        val w = bitmap.width
        val h = bitmap.height
        val out = if (bitmap.isMutable) bitmap else bitmap.copy(Bitmap.Config.ARGB_8888, true)
        val rowOut = IntArray(w)
        val scaleX = if (w > 1) (mw - 1).toFloat() / (w - 1).toFloat() else 0f
        val scaleY = if (h > 1) (mh - 1).toFloat() / (h - 1).toFloat() else 0f

        for (y in 0 until h) {
            val fy = y * scaleY
            val y0 = fy.toInt().coerceIn(0, mh - 1)
            val y1 = (y0 + 1).coerceAtMost(mh - 1)
            val wy = fy - y0
            val wy0 = 1f - wy
            val row0 = y0 * mw
            val row1 = y1 * mw

            out.getPixels(rowOut, 0, w, 0, y, w, 1)
            for (x in 0 until w) {
                val fx = x * scaleX
                val x0 = fx.toInt().coerceIn(0, mw - 1)
                val x1 = (x0 + 1).coerceAtMost(mw - 1)
                val wx = fx - x0
                val wx0 = 1f - wx

                val w00 = wx0 * wy0
                val w10 = wx * wy0
                val w01 = wx0 * wy
                val w11 = wx * wy

                val i00 = row0 + x0
                val i10 = row0 + x1
                val i01 = row1 + x0
                val i11 = row1 + x1

                val dr = (dR[i00] * w00 + dR[i10] * w10 + dR[i01] * w01 + dR[i11] * w11) * strength
                val dg = (dG[i00] * w00 + dG[i10] * w10 + dG[i01] * w01 + dG[i11] * w11) * strength
                val db = (dB[i00] * w00 + dB[i10] * w10 + dB[i01] * w01 + dB[i11] * w11) * strength

                val orig = rowOut[x]
                val nr = (((orig ushr 16) and 0xFF) + dr.toInt()).coerceIn(0, 255)
                val ng = (((orig ushr 8) and 0xFF) + dg.toInt()).coerceIn(0, 255)
                val nb = ((orig and 0xFF) + db.toInt()).coerceIn(0, 255)
                rowOut[x] = (orig and 0xFF000000.toInt()) or (nr shl 16) or (ng shl 8) or nb
            }
            out.setPixels(rowOut, 0, w, 0, y, w, 1)
        }
        return out
    }

    /**
     * Seamless single-pass full-frame residual transfer (zero tile seams, bilinear upsampling, artifact-guarded).
     */
    private fun applySeamlessSinglePass(
        bitmap: Bitmap,
        inW: Int,
        inH: Int,
        strength: Float,
        clampDelta: Int,
        expectNoiseReduction: Boolean,
        tileFn: (Bitmap) -> Bitmap?
    ): Bitmap {
        var scaledIn: Bitmap? = null
        var tileOut: Bitmap? = null
        var baseMap: Bitmap? = null
        return try {
            scaledIn = Bitmap.createScaledBitmap(bitmap, inW, inH, true)
            tileOut = tileFn(scaledIn) ?: return bitmap
            if (!isTileOutputSafe(scaledIn, tileOut, expectNoiseReduction)) {
                return bitmap
            }
            baseMap = if (tileOut.width == inW && tileOut.height == inH) {
                scaledIn
            } else {
                Bitmap.createScaledBitmap(bitmap, tileOut.width, tileOut.height, true)
            }
            applyBilinearDeltaTransfer(bitmap, tileOut, baseMap, strength, clampDelta)
        } catch (_: Throwable) {
            bitmap
        } finally {
            if (baseMap != null && baseMap !== scaledIn && baseMap !== bitmap && !baseMap.isRecycled) baseMap.recycle()
            if (tileOut != null && !tileOut.isRecycled) tileOut.recycle()
            if (scaledIn != null && scaledIn !== bitmap && !scaledIn.isRecycled) scaledIn.recycle()
        }
    }

    /**
     * Feathered overlapping 2x2 super-resolution for RealPLKSR 4x (zero 50% horizontal/vertical seam,
     * bilinear detail transfer, and strict per-tile artifact guard).
     */
    private fun applyFeatheredTiledSuperRes(
        bitmap: Bitmap,
        inW: Int,
        inH: Int,
        outW: Int,
        outH: Int,
        strength: Float,
        clampDelta: Int,
        tileFn: (Bitmap) -> Bitmap?
    ): Bitmap {
        val w = bitmap.width
        val h = bitmap.height
        val overlapFrac = 0.10f
        val halfW = w / 2
        val halfH = h / 2
        val ovX = (w * overlapFrac).toInt().coerceIn(8, halfW / 2)
        val ovY = (h * overlapFrac).toInt().coerceIn(8, halfH / 2)

        val mapW = outW * 2 - (outW * 2 * overlapFrac / (1f + overlapFrac)).toInt().coerceAtLeast(16)
        val mapH = outH * 2 - (outH * 2 * overlapFrac / (1f + overlapFrac)).toInt().coerceAtLeast(16)

        val accR = FloatArray(mapW * mapH)
        val accG = FloatArray(mapW * mapH)
        val accB = FloatArray(mapW * mapH)
        val accW = FloatArray(mapW * mapH)

        var srComposite: Bitmap? = null
        var baseMap: Bitmap? = null
        return try {
            val tTilesStart = System.currentTimeMillis()
            for (gy in 0..1) {
                for (gx in 0..1) {
                    if (System.currentTimeMillis() - tTilesStart > 3_500L) {
                        plksrDisabled = true
                        return bitmap
                    }
                    val sx = if (gx == 0) 0 else (halfW - ovX).coerceAtLeast(0)
                    val sy = if (gy == 0) 0 else (halfH - ovY).coerceAtLeast(0)
                    val ex = if (gx == 0) (halfW + ovX).coerceAtMost(w) else w
                    val ey = if (gy == 0) (halfH + ovY).coerceAtMost(h) else h
                    val sw = (ex - sx).coerceAtLeast(1)
                    val sh = (ey - sy).coerceAtLeast(1)

                    var patch: Bitmap? = null
                    var tileIn: Bitmap? = null
                    var tileOut: Bitmap? = null
                    try {
                        patch = Bitmap.createBitmap(bitmap, sx, sy, sw, sh)
                        tileIn = Bitmap.createScaledBitmap(patch, inW, inH, true)
                        tileOut = tileFn(tileIn)
                        // If ANY tile fails or triggers artifact guard, abort cleanly and keep original intact
                        if (tileOut == null || !isTileOutputSafe(tileIn, tileOut, expectNoiseReduction = false)) {
                            return bitmap
                        }
                        val tilePx = IntArray(outW * outH)
                        tileOut.getPixels(tilePx, 0, outW, 0, 0, outW, outH)

                        val dstX0 = ((sx.toLong() * mapW) / w).toInt().coerceIn(0, mapW - 1)
                        val dstY0 = ((sy.toLong() * mapH) / h).toInt().coerceIn(0, mapH - 1)
                        val dstX1 = ((ex.toLong() * mapW) / w).toInt().coerceIn(dstX0 + 1, mapW)
                        val dstY1 = ((ey.toLong() * mapH) / h).toInt().coerceIn(dstY0 + 1, mapH)
                        val dw = (dstX1 - dstX0).coerceAtLeast(1)
                        val dh = (dstY1 - dstY0).coerceAtLeast(1)
                        val featherX = (dw * 0.22f).coerceAtLeast(4f)
                        val featherY = (dh * 0.22f).coerceAtLeast(4f)

                        for (dy in 0 until dh) {
                            val ty = ((dy * (outH - 1)) / dh.coerceAtLeast(1)).coerceIn(0, outH - 1)
                            val wy = when {
                                gy == 0 && dy > dh - featherY -> ((dh - dy) / featherY).coerceIn(0.01f, 1f)
                                gy == 1 && dy < featherY -> ((dy + 1) / featherY).coerceIn(0.01f, 1f)
                                else -> 1f
                            }
                            val dstRow = (dstY0 + dy) * mapW
                            val srcRow = ty * outW
                            for (dx in 0 until dw) {
                                val tx = ((dx * (outW - 1)) / dw.coerceAtLeast(1)).coerceIn(0, outW - 1)
                                val wx = when {
                                    gx == 0 && dx > dw - featherX -> ((dw - dx) / featherX).coerceIn(0.01f, 1f)
                                    gx == 1 && dx < featherX -> ((dx + 1) / featherX).coerceIn(0.01f, 1f)
                                    else -> 1f
                                }
                                val wt = wx * wy
                                val c = tilePx[srcRow + tx]
                                val idx = dstRow + dstX0 + dx
                                accR[idx] += ((c ushr 16) and 0xFF) * wt
                                accG[idx] += ((c ushr 8) and 0xFF) * wt
                                accB[idx] += (c and 0xFF) * wt
                                accW[idx] += wt
                            }
                        }
                    } finally {
                        if (tileOut != null && !tileOut.isRecycled) tileOut.recycle()
                        if (tileIn != null && tileIn !== patch && !tileIn.isRecycled) tileIn.recycle()
                        if (patch != null && patch !== bitmap && !patch.isRecycled) patch.recycle()
                    }
                }
            }

            val compPx = IntArray(mapW * mapH)
            for (i in compPx.indices) {
                val wt = accW[i].coerceAtLeast(1e-4f)
                val r = (accR[i] / wt).toInt().coerceIn(0, 255)
                val g = (accG[i] / wt).toInt().coerceIn(0, 255)
                val b = (accB[i] / wt).toInt().coerceIn(0, 255)
                compPx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
            srComposite = Bitmap.createBitmap(mapW, mapH, Bitmap.Config.ARGB_8888)
            srComposite.setPixels(compPx, 0, mapW, 0, 0, mapW, mapH)
            baseMap = Bitmap.createScaledBitmap(bitmap, mapW, mapH, true)
            applyBilinearDeltaTransfer(bitmap, srComposite, baseMap, strength, clampDelta)
        } catch (_: Throwable) {
            bitmap
        } finally {
            if (srComposite != null && !srComposite.isRecycled) srComposite.recycle()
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
        // Strictly gate NAFNet-SIDD denoise to genuine low-light/night scenes (never clean daylight/sunset ISO 50)
        val lowLightTrigger = avgLuma < 72f
        val softnessTrigger = (zoomTrigger || lowLightTrigger) && estimateCenterSharpness(bitmap) < 115f
        if (!zoomTrigger && !lowLightTrigger) return bitmap

        var current = bitmap

        val tBudgetStart = System.currentTimeMillis()

        // Stage 1: NAFNet-SIDD-width32 natural photographic denoise (strictly genuine low-light only, seamless single-pass)
        if (lowLightTrigger) {
            val denoise = ensureDenoise(context)
            if (denoise != null) {
                val t0 = System.currentTimeMillis()
                current = applySeamlessSinglePass(
                    bitmap = current,
                    inW = denoise.inW,
                    inH = denoise.inH,
                    strength = 0.34f,
                    clampDelta = 14,
                    expectNoiseReduction = true
                ) { tile -> runLiteRtTile(denoise, tile) }
                // Circuit breaker: if a single CPU pass exceeds 4s on this device, disable for session so queue never stalls
                if (System.currentTimeMillis() - t0 > 4_000L) {
                    denoiseDisabled = true
                }
            }
        }

        // Stage 2: RealPLKSR 4x ONNX photographic super-resolution (overlapping feathered tiles + artifact guard + 3.5s budget)
        if (zoomTrigger && (System.currentTimeMillis() - tBudgetStart) < 2_500L) {
            val plksr = ensureRealPlksr(context)
            if (plksr != null) {
                val srStrength = if (residualDigitalZoom >= 2.2f) 0.62f else 0.48f
                current = applyFeatheredTiledSuperRes(
                    bitmap = current,
                    inW = 256,
                    inH = 256,
                    outW = 1024,
                    outH = 1024,
                    strength = srStrength,
                    clampDelta = 22
                ) { tile -> runRealPlksrTile(plksr, tile) }
            }
        }

        // Stage 3: NAFNet-GoPro-width32 motion-deblur rescue (textured soft scenes only, seamless single-pass)
        if (softnessTrigger && (System.currentTimeMillis() - tBudgetStart) < 2_500L) {
            val deblur = ensureDeblur(context)
            if (deblur != null) {
                val t0 = System.currentTimeMillis()
                current = applySeamlessSinglePass(
                    bitmap = current,
                    inW = deblur.inW,
                    inH = deblur.inH,
                    strength = 0.36f,
                    clampDelta = 16,
                    expectNoiseReduction = false
                ) { tile -> runLiteRtTile(deblur, tile) }
                if (System.currentTimeMillis() - t0 > 4_000L) {
                    deblurDisabled = true
                }
            }
        }

        return current
    }
}
