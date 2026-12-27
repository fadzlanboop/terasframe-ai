package eu.indukto.zoombox.ai

import android.graphics.Bitmap
import android.graphics.Color

/**
 * Fast sky/highlight clipping analyzer (v5.2).
 * Inspects the upper frame band for blown-out pixels (>248 luma) and suggests
 * a subtle EV compensation offset so clouds and silhouettes stay crisp.
 */
object HighlightGuardAnalyzer {

    data class Result(
        val clippedRatio: Float,
        val suggestedEvOffset: Float,
        val shouldGuard: Boolean
    )

    fun analyze(bitmap: Bitmap): Result {
        if (bitmap.isRecycled || bitmap.width < 16 || bitmap.height < 16) {
            return Result(0f, 0f, false)
        }
        val w = bitmap.width
        val h = bitmap.height
        val yEnd = (h * 0.45f).toInt().coerceAtLeast(2)
        val stepX = (w / 48).coerceAtLeast(1)
        val stepY = (yEnd / 24).coerceAtLeast(1)

        var total = 0
        var clipped = 0
        var y = 0
        while (y < yEnd) {
            var x = 0
            while (x < w) {
                val px = bitmap.getPixel(x, y)
                val luma = 0.299f * Color.red(px) + 0.587f * Color.green(px) + 0.114f * Color.blue(px)
                if (luma >= 248f) clipped++
                total++
                x += stepX
            }
            y += stepY
        }
        val ratio = if (total > 0) clipped.toFloat() / total else 0f
        return evaluateClippedRatio(ratio)
    }

    /** Pure JVM-testable decision curve. */
    fun evaluateClippedRatio(ratio: Float): Result {
        val r = ratio.coerceIn(0f, 1f)
        val offset = when {
            r >= 0.30f -> -0.7f
            r >= 0.18f -> -0.5f
            r >= 0.10f -> -0.3f
            else -> 0f
        }
        return Result(clippedRatio = r, suggestedEvOffset = offset, shouldGuard = offset < 0f)
    }
}
