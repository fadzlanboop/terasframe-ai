package eu.indukto.zoombox.color

import android.graphics.Bitmap
import kotlin.math.abs

/**
 * Dual-Frequency Edge-Aware Optical Micro-Contrast & Texture Rescue Engine (TerasFrame v6.0.0–v6.2.0).
 *
 * Specifically engineered for 12–15 MP Quad-Bayer Camera2 captures (such as Samsung Galaxy A56
 * SM-A566B) where hardware ISP denoise can leave fine textures (fur, hair, foliage, fabric)
 * looking slightly soft.
 *
 * v6.2.0 Zero-Copy Semantic Skin Protection:
 * Accepts an optional [SemanticPortraitRefiner.SkinMaskResult] and attenuates sharpening delta
 * to 30% on detected face/body skin in the exact same single pixel pass — avoiding a 59 MB
 * temporary 15 MP bitmap copy while keeping hair, eyes, clothes, and scenery 100% razor sharp.
 */
object OpticalMicroContrastEngine {

    data class Config(
        val fineTextureStrength: Float = 0.28f,
        val midtoneClarityStrength: Float = 0.08f,
        val noiseGateLuma: Int = 26,
        val maxHaloDelta: Int = 18
    )

    fun enhanceInPlace(
        source: Bitmap,
        config: Config = Config(),
        skinMask: SemanticPortraitRefiner.SkinMaskResult? = null
    ): Bitmap {
        if (source.isRecycled || source.width < 32 || source.height < 32) return source
        val w = source.width
        val h = source.height
        val mp = (w.toLong() * h.toLong()) / 1_000_000f
        if (mp > 26.5f) return source

        val srcPx = IntArray(w * h)
        source.getPixels(srcPx, 0, w, 0, 0, w, h)
        val outPx = srcPx.copyOf()

        val strength = config.fineTextureStrength.coerceIn(0f, 0.55f)
        val clarity = config.midtoneClarityStrength.coerceIn(0f, 0.20f)
        val gate = config.noiseGateLuma
        val clamp = config.maxHaloDelta

        val mw = skinMask?.width ?: 0
        val mh = skinMask?.height ?: 0
        val skinW = skinMask?.skinWeights

        for (y in 1 until h - 1) {
            val row = y * w
            val rowUp = (y - 1) * w
            val rowDn = (y + 1) * w
            val maskRowOff = if (skinW != null && mh > 0) (((y * mh) / h).coerceIn(0, mh - 1)) * mw else -1
            for (x in 1 until w - 1) {
                val idx = row + x
                val c = srcPx[idx]
                val cr = (c ushr 16) and 0xFF
                val cg = (c ushr 8) and 0xFF
                val cb = c and 0xFF
                val luma = (cr * 77 + cg * 150 + cb * 29) ushr 8

                if (luma < gate) continue

                val up = srcPx[rowUp + x]
                val dn = srcPx[rowDn + x]
                val lt = srcPx[idx - 1]
                val rt = srcPx[idx + 1]

                val avgR = (((up ushr 16) and 0xFF) + ((dn ushr 16) and 0xFF) + ((lt ushr 16) and 0xFF) + ((rt ushr 16) and 0xFF)) ushr 2
                val avgG = (((up ushr 8) and 0xFF) + ((dn ushr 8) and 0xFF) + ((lt ushr 8) and 0xFF) + ((rt ushr 8) and 0xFF)) ushr 2
                val avgB = ((up and 0xFF) + (dn and 0xFF) + (lt and 0xFF) + (rt and 0xFF)) ushr 2
                val avgLuma = (avgR * 77 + avgG * 150 + avgB * 29) ushr 8

                val diff = luma - avgLuma
                if (abs(diff) <= 2) continue

                var delta = computeClampedDetailDelta(diff, luma, strength, clarity, clamp)
                if (delta == 0) continue

                // v6.2.0 Single-pass zero-copy semantic skin protection
                if (skinW != null && maskRowOff >= 0 && mw > 0) {
                    val mx = ((x * mw) / w).coerceIn(0, mw - 1)
                    val sp = skinW[maskRowOff + mx]
                    if (sp > 0.10f) {
                        val factor = SemanticPortraitRefiner.computeSharpenBlendFactor(sp)
                        delta = (delta * factor).toInt()
                        if (delta == 0) continue
                    }
                }

                val nr = (cr + delta).coerceIn(0, 255)
                val ng = (cg + delta).coerceIn(0, 255)
                val nb = (cb + delta).coerceIn(0, 255)
                outPx[idx] = (c and -0x1000000) or (nr shl 16) or (ng shl 8) or nb
            }
        }

        val out = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        out.setPixels(outPx, 0, w, 0, 0, w, h)
        return out
    }

    fun computeClampedDetailDelta(
        lumaDiff: Int,
        centerLuma: Int,
        strength: Float,
        midtoneClarity: Float,
        maxHaloDelta: Int
    ): Int {
        if (abs(lumaDiff) <= 2 || centerLuma < 24) return 0
        val highlightFade = if (centerLuma > 232) ((255 - centerLuma) / 23f).coerceIn(0f, 1f) else 1f
        val midWeight = 1f - (abs(centerLuma - 132) / 132f).coerceIn(0f, 1f)
        val effectiveGain = (strength + midtoneClarity * midWeight) * highlightFade
        val raw = (lumaDiff * effectiveGain).toInt()
        return raw.coerceIn(-maxHaloDelta, maxHaloDelta)
    }
}
