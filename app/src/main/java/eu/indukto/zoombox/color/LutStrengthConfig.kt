package eu.indukto.zoombox.color

/**
 * Shared state helper for adjustable 3D LUT intensity (0..100%) (v5.3).
 * Keeps AutoFilterMode.OFF as default while allowing gentle film-strength blending.
 */
object LutStrengthConfig {
    const val DEFAULT_STRENGTH = 1.0f

    fun clampStrength(value: Float): Float = value.coerceIn(0f, 1f)

    fun blendChannel(raw: Int, lut: Int, strength: Float): Int {
        val s = clampStrength(strength)
        val out = raw + (lut - raw) * s
        return out.toInt().coerceIn(0, 255)
    }
}
