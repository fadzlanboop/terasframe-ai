package eu.indukto.zoombox.color

/**
 * Pure geometry helper for the interactive 1px Before/After split-wipe review (v5.3).
 */
object BeforeAfterSplitMath {
    fun clampFraction(fraction: Float): Float = fraction.coerceIn(0.05f, 0.95f)

    fun dividerPixelX(widthPx: Int, fraction: Float): Int {
        if (widthPx <= 1) return 0
        return (widthPx * clampFraction(fraction)).toInt().coerceIn(1, widthPx - 1)
    }
}
