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
import kotlin.math.exp

/**
 * v6.2.0 Apple Photonic-Style Semantic Portrait Refiner powered by Google MediaPipe LiteRT.
 *
 * Bundled model: `assets/selfie_multiclass_256x256.tflite` (15.61 MB, Apache-2.0).
 * - Input:  `[1, 256, 256, 3]` FLOAT32 (`0..1` RGB)
 * - Output: `[1, 256, 256, 6]` FLOAT32 semantic classes:
 *   `0 = Background`, `1 = Hair`, `2 = Body-Skin`, `3 = Face-Skin`, `4 = Clothes`, `5 = Accessories`
 *
 * Performs genuine per-region **Skin-Tone Protection**:
 * When micro-contrast sharpening (`OpticalMicroContrastEngine`) runs on a portrait, applying 100%
 * high-frequency sharpening directly onto facial skin exaggerates pores/blemishes. This engine
 * computes a `256x256` face+body skin mask and blends micro-contrast to **30% on skin** while
 * keeping **100% razor-sharp detail on hair, eyes, clothes, and scenery**.
 */
object SemanticPortraitRefiner {
    private const val MODEL_ASSET = "selfie_multiclass_256x256.tflite"
    private const val SIZE = 256
    private const val NUM_CLASSES = 6
    private const val SKIN_MICRO_CONTRAST_WEIGHT = 0.30f

    @Volatile private var interpreter: Interpreter? = null
    @Volatile private var disabled = false

    private var inputBuf: ByteBuffer? = null
    private var outputBuf: ByteBuffer? = null
    private var argbPixels: IntArray? = null

    data class SkinMaskResult(
        val width: Int,
        val height: Int,
        val skinWeights: FloatArray,
        val skinCoverage: Float
    )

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
            outputBuf = ByteBuffer.allocateDirect(1 * SIZE * SIZE * NUM_CLASSES * 4).order(ByteOrder.nativeOrder())
            argbPixels = IntArray(SIZE * SIZE)
            interpreter = interp
            interp
        } catch (_: Throwable) {
            disabled = true
            null
        }
    }

    /**
     * Extracts a `256x256` skin-probability mask (`body-skin + face-skin`).
     * Returns null when the scene has negligible human skin (<1.5% of pixels), avoiding any
     * unnecessary blending pass on landscapes, pets, or architecture.
     */
    @Synchronized
    fun extractSkinMask(context: Context?, bitmap: Bitmap): SkinMaskResult? {
        if (context == null || bitmap.isRecycled || bitmap.width < 64 || bitmap.height < 64) return null
        val interp = ensureInitialized(context) ?: return null
        val inBuf = inputBuf ?: return null
        val outBuf = outputBuf ?: return null
        val px = argbPixels ?: return null

        val scaled = runCatching { Bitmap.createScaledBitmap(bitmap, SIZE, SIZE, true) }.getOrNull()
            ?: return null
        return try {
            scaled.getPixels(px, 0, SIZE, 0, 0, SIZE, SIZE)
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

            val logits = FloatArray(SIZE * SIZE * NUM_CLASSES)
            outBuf.asFloatBuffer().get(logits)

            val weights = FloatArray(SIZE * SIZE)
            var skinPixels = 0
            for (i in 0 until SIZE * SIZE) {
                val base = i * NUM_CLASSES
                // Softmax across 6 classes to robustly handle both logits and probabilities
                var maxL = logits[base]
                for (c in 1 until NUM_CLASSES) {
                    if (logits[base + c] > maxL) maxL = logits[base + c]
                }
                var sumExp = 0f
                var skinExp = 0f
                for (c in 0 until NUM_CLASSES) {
                    val e = exp((logits[base + c] - maxL).toDouble()).toFloat()
                    sumExp += e
                    if (c == 2 || c == 3) skinExp += e // 2=body-skin, 3=face-skin
                }
                val skinProb = if (sumExp > 1e-6f) (skinExp / sumExp).coerceIn(0f, 1f) else 0f
                weights[i] = skinProb
                if (skinProb >= 0.45f) skinPixels++
            }
            val coverage = skinPixels.toFloat() / (SIZE * SIZE)
            if (coverage < 0.015f) return null
            SkinMaskResult(SIZE, SIZE, weights, coverage)
        } catch (_: Throwable) {
            null
        } finally {
            if (scaled !== bitmap && !scaled.isRecycled) scaled.recycle()
        }
    }

    /**
     * Pure-math pixel blend factor for skin-protected micro-contrast (unit-testable).
     * Returns `1.0f` for non-skin (hair/clothes/background) and `0.30f` for full skin.
     */
    fun computeSharpenBlendFactor(skinProbability: Float): Float {
        val p = skinProbability.coerceIn(0f, 1f)
        return 1f - p * (1f - SKIN_MICRO_CONTRAST_WEIGHT)
    }

    /**
     * Blends `baseBitmap` (pre-sharpen) and `sharpenedBitmap` (post-micro-contrast) in place on
     * `sharpenedBitmap` using the MediaPipe semantic skin mask.
     */
    fun applySkinProtectionInPlace(
        baseBitmap: Bitmap,
        sharpenedBitmap: Bitmap,
        mask: SkinMaskResult
    ) {
        val w = sharpenedBitmap.width
        val h = sharpenedBitmap.height
        if (!sharpenedBitmap.isMutable || sharpenedBitmap.isRecycled || baseBitmap.isRecycled) return
        if (w != baseBitmap.width || h != baseBitmap.height || w <= 0 || h <= 0) return

        val baseRow = IntArray(w)
        val sharpRow = IntArray(w)
        val mw = mask.width
        val mh = mask.height
        val skinW = mask.skinWeights

        for (y in 0 until h) {
            val my = ((y * mh) / h).coerceIn(0, mh - 1)
            val rowOff = my * mw
            baseBitmap.getPixels(baseRow, 0, w, 0, y, w, 1)
            sharpenedBitmap.getPixels(sharpRow, 0, w, 0, y, w, 1)
            var modified = false
            for (x in 0 until w) {
                val mx = ((x * mw) / w).coerceIn(0, mw - 1)
                val sp = skinW[rowOff + mx]
                if (sp > 0.10f) {
                    val alpha = computeSharpenBlendFactor(sp)
                    val inv = 1f - alpha
                    val bPx = baseRow[x]
                    val sPx = sharpRow[x]
                    val r = (((bPx ushr 16) and 0xFF) * inv + ((sPx ushr 16) and 0xFF) * alpha).toInt().coerceIn(0, 255)
                    val g = (((bPx ushr 8) and 0xFF) * inv + ((sPx ushr 8) and 0xFF) * alpha).toInt().coerceIn(0, 255)
                    val b = ((bPx and 0xFF) * inv + (sPx and 0xFF) * alpha).toInt().coerceIn(0, 255)
                    sharpRow[x] = (sPx and 0xFF000000.toInt()) or (r shl 16) or (g shl 8) or b
                    modified = true
                }
            }
            if (modified) {
                sharpenedBitmap.setPixels(sharpRow, 0, w, 0, y, w, 1)
            }
        }
    }

    /**
     * v6.3.2 Apple Photonic-Style AI Portrait Skin-Tone Protection.
     *
     * Uses the MediaPipe 6-class skin mask (`face-skin + body-skin`) to gently warm and
     * protect human skin luminosity against Samsung's cool-grey / pale cast while leaving
     * hair, eyes, clothes, and background 100% untouched.
     */
    fun refinePortraitSkinToneInPlace(bitmap: Bitmap, skinMask: SkinMaskResult?): Bitmap {
        if (skinMask == null || skinMask.skinCoverage < 0.025f) return bitmap
        val w = bitmap.width
        val h = bitmap.height
        if (w <= 0 || h <= 0) return bitmap

        val out = if (bitmap.isMutable && bitmap.config == Bitmap.Config.ARGB_8888) {
            bitmap
        } else {
            bitmap.copy(Bitmap.Config.ARGB_8888, true) ?: return bitmap
        }

        val mw = skinMask.width
        val mh = skinMask.height
        val weights = skinMask.skinWeights
        val rowBuf = IntArray(w)
        for (y in 0 until h) {
            val my = ((y * mh) / h).coerceIn(0, mh - 1)
            val mRow = my * mw
            out.getPixels(rowBuf, 0, w, 0, y, w, 1)
            var modified = false
            for (x in 0 until w) {
                val mx = ((x * mw) / w).coerceIn(0, mw - 1)
                val sw = weights[mRow + mx]
                if (sw > 0.35f) {
                    val p = rowBuf[x]
                    val a = p ushr 24
                    var r = ((p ushr 16) and 0xFF) / 255f
                    var g = ((p ushr 8) and 0xFF) / 255f
                    var b = (p and 0xFF) / 255f
                    val luma = 0.2126f * r + 0.7152f * g + 0.0722f * b
                    // Soft fade in deep shadows (<0.12) and bright specular highlights (>0.88)
                    val lGate = ((luma - 0.10f) / 0.14f).coerceIn(0f, 1f) *
                        ((0.92f - luma) / 0.14f).coerceIn(0f, 1f)
                    val k = ((sw - 0.35f) / 0.65f).coerceIn(0f, 1f) * lGate
                    if (k > 0.01f) {
                        // Gentle Apple warm-peach skin radiance (+2% shadow face lift, -cool cast)
                        val lift = 1f + 0.022f * k * (1f - luma)
                        r = (r * lift + 0.012f * k).coerceIn(0f, 1f)
                        g = (g * lift + 0.003f * k).coerceIn(0f, 1f)
                        b = (b * lift - 0.013f * k).coerceIn(0f, 1f)
                        val nr = (r * 255f + 0.5f).toInt().coerceIn(0, 255)
                        val ng = (g * 255f + 0.5f).toInt().coerceIn(0, 255)
                        val nb = (b * 255f + 0.5f).toInt().coerceIn(0, 255)
                        rowBuf[x] = (a shl 24) or (nr shl 16) or (ng shl 8) or nb
                        modified = true
                    }
                }
            }
            if (modified) out.setPixels(rowBuf, 0, w, 0, y, w, 1)
        }
        return out
    }
}
