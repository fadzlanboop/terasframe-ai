package eu.indukto.zoombox.ai

import android.graphics.Bitmap
import android.graphics.Color
import kotlin.math.pow

/**
 * Dual-Zone Low-Light & Backlight Real-World Shot Optimizer (TerasFrame v5.8.0).
 *
 * Solves the two hardest real-world mobile photography failure cases:
 *  1. Low-light / dim interiors: lifts shadow visibility on a temporary AI-inference
 *     bitmap via a fast 256-entry LUT so YOLO11m, M-LSD, U2NetP, and EfficientNet-Lite2
 *     lock accurately onto dark subjects & edges without altering the saved photo.
 *  2. Strong Backlight (Contre-jour): separates center-subject luminance from outer/sky
 *     luminance so faces in front of bright windows/sunsets aren't crushed to silhouettes,
 *     providing balanced EV compensation + AI shadow-only lift.
 */
object LowLightBacklightOptimizer {

    enum class LightingMode(val tag: String) {
        NORMAL("NORMAL"),
        LOW_LIGHT("LOW_LIGHT"),
        BACKLIGHT_CONTRE_JOUR("BACKLIGHT_CONTRE_JOUR"),
        HIGHLIGHT_HARSH("HIGHLIGHT_HARSH")
    }

    data class Analysis(
        val mode: LightingMode,
        val meanLuma: Float,
        val centerSubjectLuma: Float,
        val outerBgLuma: Float,
        val darkPixelRatio: Float,
        val brightPixelRatio: Float,
        val suggestedEvOffset: Float,
        val needsAiShadowLift: Boolean,
        val shadowLiftGamma: Float,
        val tightenSteadyGate: Boolean
    ) {
        fun toPromptCue(): String {
            if (mode == LightingMode.NORMAL) return ""
            return "LIGHTING_OPT: mode=${mode.tag}, subj_luma=${centerSubjectLuma.toInt()}, " +
                "bg_luma=${outerBgLuma.toInt()}, dark=${(darkPixelRatio * 100).toInt()}%, " +
                "bright=${(brightPixelRatio * 100).toInt()}%, ev=${"%.1f".format(suggestedEvOffset)}"
        }
    }

    fun analyze(bitmap: Bitmap): Analysis {
        if (bitmap.isRecycled || bitmap.width < 16 || bitmap.height < 16) {
            return Analysis(
                mode = LightingMode.NORMAL,
                meanLuma = 128f,
                centerSubjectLuma = 128f,
                outerBgLuma = 128f,
                darkPixelRatio = 0f,
                brightPixelRatio = 0f,
                suggestedEvOffset = 0f,
                needsAiShadowLift = false,
                shadowLiftGamma = 1.0f,
                tightenSteadyGate = false
            )
        }
        val w = bitmap.width
        val h = bitmap.height
        val stepX = (w / 48).coerceAtLeast(1)
        val stepY = (h / 48).coerceAtLeast(1)
        val cx0 = (w * 0.26f).toInt()
        val cx1 = (w * 0.74f).toInt()
        val cy0 = (h * 0.26f).toInt()
        val cy1 = (h * 0.74f).toInt()

        var total = 0
        var sumLuma = 0f
        var centerSum = 0f
        var centerCount = 0
        var outerSum = 0f
        var outerCount = 0
        var darkCount = 0
        var brightCount = 0

        var y = 0
        while (y < h) {
            var x = 0
            while (x < w) {
                val px = bitmap.getPixel(x, y)
                val luma = 0.299f * Color.red(px) + 0.587f * Color.green(px) + 0.114f * Color.blue(px)
                sumLuma += luma
                total++
                if (luma < 42f) darkCount++
                if (luma > 240f) brightCount++
                if (x in cx0..cx1 && y in cy0..cy1) {
                    centerSum += luma
                    centerCount++
                } else {
                    outerSum += luma
                    outerCount++
                }
                x += stepX
            }
            y += stepY
        }

        val mean = if (total > 0) sumLuma / total else 128f
        val center = if (centerCount > 0) centerSum / centerCount else mean
        val outer = if (outerCount > 0) outerSum / outerCount else mean
        val darkRatio = if (total > 0) darkCount.toFloat() / total else 0f
        val brightRatio = if (total > 0) brightCount.toFloat() / total else 0f

        return evaluateMetrics(mean, center, outer, darkRatio, brightRatio)
    }

    /** Pure JVM-testable dual-zone lighting classifier & EV/gamma solver. */
    fun evaluateMetrics(
        meanLuma: Float,
        centerSubjectLuma: Float,
        outerBgLuma: Float,
        darkPixelRatio: Float,
        brightPixelRatio: Float
    ): Analysis {
        val contrastGap = outerBgLuma - centerSubjectLuma

        // 1. Backlight / Contre-jour: bright background/sky with dark center subject
        if (contrastGap >= 55f && (outerBgLuma >= 165f || brightPixelRatio >= 0.12f) && centerSubjectLuma < 115f) {
            val ev = when {
                brightPixelRatio >= 0.34f -> -0.4f // Protect severely clipped sunset/sky
                centerSubjectLuma < 55f -> 0.6f    // Strong face/subject shadow recovery
                else -> 0.4f                       // Gentle fill exposure
            }
            val gamma = if (centerSubjectLuma < 60f) 0.56f else 0.68f
            return Analysis(
                mode = LightingMode.BACKLIGHT_CONTRE_JOUR,
                meanLuma = meanLuma,
                centerSubjectLuma = centerSubjectLuma,
                outerBgLuma = outerBgLuma,
                darkPixelRatio = darkPixelRatio,
                brightPixelRatio = brightPixelRatio,
                suggestedEvOffset = ev,
                needsAiShadowLift = true,
                shadowLiftGamma = gamma,
                tightenSteadyGate = false
            )
        }

        // 2. Low-Light / Dim Indoor / Night Street
        if (meanLuma < 64f || darkPixelRatio >= 0.48f) {
            val ev = when {
                brightPixelRatio >= 0.08f -> 0.2f // Keep neon/streetlights from blowing out
                meanLuma < 36f -> 0.6f
                else -> 0.4f
            }
            val gamma = if (meanLuma < 38f) 0.50f else 0.62f
            return Analysis(
                mode = LightingMode.LOW_LIGHT,
                meanLuma = meanLuma,
                centerSubjectLuma = centerSubjectLuma,
                outerBgLuma = outerBgLuma,
                darkPixelRatio = darkPixelRatio,
                brightPixelRatio = brightPixelRatio,
                suggestedEvOffset = ev,
                needsAiShadowLift = true,
                shadowLiftGamma = gamma,
                tightenSteadyGate = true
            )
        }

        // 3. Harsh Direct Highlight / Blown Sky
        if (brightPixelRatio >= 0.22f) {
            val ev = if (brightPixelRatio >= 0.35f) -0.7f else -0.4f
            return Analysis(
                mode = LightingMode.HIGHLIGHT_HARSH,
                meanLuma = meanLuma,
                centerSubjectLuma = centerSubjectLuma,
                outerBgLuma = outerBgLuma,
                darkPixelRatio = darkPixelRatio,
                brightPixelRatio = brightPixelRatio,
                suggestedEvOffset = ev,
                needsAiShadowLift = false,
                shadowLiftGamma = 1.0f,
                tightenSteadyGate = false
            )
        }

        return Analysis(
            mode = LightingMode.NORMAL,
            meanLuma = meanLuma,
            centerSubjectLuma = centerSubjectLuma,
            outerBgLuma = outerBgLuma,
            darkPixelRatio = darkPixelRatio,
            brightPixelRatio = brightPixelRatio,
            suggestedEvOffset = 0f,
            needsAiShadowLift = false,
            shadowLiftGamma = 1.0f,
            tightenSteadyGate = false
        )
    }

    /**
     * Builds a fast shadow-lifted copy ONLY for neural inference (YOLO11m / ML Kit / U2NetP /
     * EfficientNet-Lite2) when lighting is LOW_LIGHT or BACKLIGHT_CONTRE_JOUR.
     * Shadows (0..130) are lifted with [gamma] while highlights (>185) are rolled off smoothly.
     * Caller MUST recycle the returned bitmap if it !== source.
     */
    fun createAiInferenceBitmap(source: Bitmap, analysis: Analysis): Bitmap {
        if (!analysis.needsAiShadowLift || source.isRecycled) return source
        val w = source.width
        val h = source.height
        if (w < 16 || h < 16) return source

        val lut = IntArray(256)
        val g = analysis.shadowLiftGamma.coerceIn(0.45f, 0.95f).toDouble()
        val protectHighlights = (analysis.mode == LightingMode.BACKLIGHT_CONTRE_JOUR)
        for (i in 0..255) {
            val norm = i / 255.0
            val lifted = norm.pow(g)
            val finalVal = if (protectHighlights && i > 170) {
                // Blend back toward original in bright highlight region to preserve sky edges
                val blend = (i - 170) / 85.0
                lifted * (1.0 - blend) + norm * blend
            } else {
                lifted
            }
            lut[i] = (finalVal * 255.0).toInt().coerceIn(0, 255)
        }

        return runCatching {
            val pixels = IntArray(w * h)
            source.getPixels(pixels, 0, w, 0, 0, w, h)
            for (idx in pixels.indices) {
                val p = pixels[idx]
                val a = (p ushr 24) and 0xFF
                val r = lut[(p ushr 16) and 0xFF]
                val gr = lut[(p ushr 8) and 0xFF]
                val b = lut[p and 0xFF]
                pixels[idx] = (a shl 24) or (r shl 16) or (gr shl 8) or b
            }
            Bitmap.createBitmap(pixels, w, h, Bitmap.Config.ARGB_8888)
        }.getOrDefault(source)
    }
}
