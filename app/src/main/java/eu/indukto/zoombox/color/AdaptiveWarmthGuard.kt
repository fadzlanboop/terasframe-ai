package eu.indukto.zoombox.color

import android.graphics.Bitmap
import kotlin.math.abs

/**
 * v6.1.0 Apple-Style Adaptive Warmth Guard (Anti Double-Yellow Protection).
 *
 * The default Standard base look (`normal` -> `luts/iphone17_warm_base.cube`)
 * applies an iPhone 17 Ideal Warm Standard color science (+380K selective
 * midtone warmth with neutral-white highlight anchoring, peachy skin-tone
 * luminosity, golden-olive foliage, and clean daylight sky protection).
 *
 * Under strong warm indoor lighting (2700K–3200K tungsten / warm LED cafes),
 * stacking a warm LUT onto an already strongly yellow-orange frame can push
 * white walls or skin into excessive "double yellow". This lightweight guard
 * samples a fast 16x16 grid across the bitmap (<1 ms on Samsung Galaxy A56)
 * to measure ambient warmth bias `(meanR - meanB) / 255f` and applies a smooth
 * counter-temperature offset ONLY when:
 * 1. The active look is the warm Standard base (`"normal"`),
 * 2. The user has left their manual Temperature slider at neutral (`|temp| < 0.02f`),
 * 3. Ambient scene warmth exceeds the indoor warm-bulb threshold (`> 0.14f`).
 *
 * Daylight, cloudy skies, cool LEDs, and mixed natural light remain untouched
 * (`0.0f` delta), preserving 100% of the signature iPhone 17 warm look.
 */
object AdaptiveWarmthGuard {

    /** Warmth index `(meanR - meanB)/255` above which warm tungsten lighting is likely. */
    const val TUNGSTEN_WARMTH_THRESHOLD: Float = 0.14f

    /** Warmth index at which maximum anti-double-yellow pullback is reached. */
    const val TUNGSTEN_WARMTH_SATURATION: Float = 0.34f

    /** Maximum cool counter-temperature offset applied under heavy 2700K bulbs. */
    const val MAX_COUNTER_TEMP: Float = -0.14f

    /** Result of evaluating a scene's ambient warmth for the Standard base look. */
    data class GuardAssessment(
        val ambientWarmthIndex: Float,
        val counterTemperature: Float,
        val isWarmIndoorBulb: Boolean
    )

    /**
     * Pure-math calculation (unit-testable without Android Bitmap runtime).
     *
     * @param lookId active camera look ID (guard only applies to `"normal"`).
     * @param userTemperature current user manual temperature slider `[-1f, 1f]`.
     * @param ambientWarmthIndex `(meanR - meanB) / 255f` in `[-1f, 1f]`.
     */
    fun computeAdjustment(
        lookId: String,
        userTemperature: Float,
        ambientWarmthIndex: Float
    ): GuardAssessment {
        // Only guard the default iPhone 17 Warm Standard base; never interfere with film presets
        // or when the user has explicitly dialed their own manual White Balance temperature.
        if (lookId != "normal" || abs(userTemperature) >= 0.02f) {
            return GuardAssessment(
                ambientWarmthIndex = ambientWarmthIndex,
                counterTemperature = 0f,
                isWarmIndoorBulb = false
            )
        }
        if (ambientWarmthIndex <= TUNGSTEN_WARMTH_THRESHOLD) {
            return GuardAssessment(
                ambientWarmthIndex = ambientWarmthIndex,
                counterTemperature = 0f,
                isWarmIndoorBulb = false
            )
        }
        val span = (TUNGSTEN_WARMTH_SATURATION - TUNGSTEN_WARMTH_THRESHOLD).coerceAtLeast(0.01f)
        val t = ((ambientWarmthIndex - TUNGSTEN_WARMTH_THRESHOLD) / span).coerceIn(0f, 1f)
        // Smoothstep ramp so borderline golden-hour shots stay warm, while harsh 2700K bulbs pull back cleanly.
        val smooth = t * t * (3f - 2f * t)
        val counterTemp = (MAX_COUNTER_TEMP * smooth).coerceIn(MAX_COUNTER_TEMP, 0f)
        return GuardAssessment(
            ambientWarmthIndex = ambientWarmthIndex,
            counterTemperature = counterTemp,
            isWarmIndoorBulb = true
        )
    }

    /**
     * Measures ambient warmth `(meanR - meanB) / 255f` on a fast 16x16 sample grid,
     * ignoring extreme specular highlights (>245) and deep black shadows (<20) so
     * clipped lights or dark clothes do not bias the white-balance estimate.
     */
    fun measureAmbientWarmth(bitmap: Bitmap): Float {
        val w = bitmap.width
        val h = bitmap.height
        if (w <= 0 || h <= 0) return 0f

        val cols = 16
        val rows = 16
        var sumDiff = 0.0
        var count = 0

        for (ry in 0 until rows) {
            val y = ((ry + 0.5f) * h / rows).toInt().coerceIn(0, h - 1)
            for (rx in 0 until cols) {
                val x = ((rx + 0.5f) * w / cols).toInt().coerceIn(0, w - 1)
                val px = bitmap.getPixel(x, y)
                val r = (px ushr 16) and 0xFF
                val g = (px ushr 8) and 0xFF
                val b = px and 0xFF
                val luma = (r * 77 + g * 150 + b * 29) ushr 8
                if (luma in 20..245) {
                    sumDiff += (r - b)
                    count++
                }
            }
        }
        if (count < 12) return 0f
        return ((sumDiff / count) / 255.0).toFloat().coerceIn(-1f, 1f)
    }

    /**
     * Convenience entry point for post-capture pipeline in `CameraViewModel`.
     * Returns adjusted [RetroRenderParams] (or the exact input instance when no pullback is needed).
     */
    fun applyToRenderParams(
        bitmap: Bitmap,
        lookId: String,
        userTemperature: Float,
        params: RetroRenderParams
    ): RetroRenderParams {
        if (lookId != "normal" || abs(userTemperature) >= 0.02f) return params
        val warmth = measureAmbientWarmth(bitmap)
        val assessment = computeAdjustment(lookId, userTemperature, warmth)
        if (!assessment.isWarmIndoorBulb || abs(assessment.counterTemperature) < 0.005f) {
            return params
        }
        val adjustedTemp = (params.temperature + assessment.counterTemperature).coerceIn(-1f, 1f)
        return params.copy(temperature = adjustedTemp)
    }
}
