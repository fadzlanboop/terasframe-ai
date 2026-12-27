package eu.indukto.zoombox.ai

import android.graphics.Bitmap
import android.graphics.Color
import kotlin.math.abs

/**
 * Converts a Ghost reference photo into a crisp monochrome edge-only wireframe (v5.3).
 * Makes aligning real-world compositions easier than a heavy semi-transparent photo.
 */
object EdgeWireframeGenerator {

    fun generateWireframe(source: Bitmap, maxEdge: Int = 512, threshold: Int = 34): Bitmap? {
        if (source.isRecycled || source.width < 8 || source.height < 8) return null
        val scale = (maxEdge.toFloat() / maxOf(source.width, source.height)).coerceAtMost(1f)
        val w = (source.width * scale).toInt().coerceAtLeast(8)
        val h = (source.height * scale).toInt().coerceAtLeast(8)
        val scaled = if (w != source.width || h != source.height) {
            Bitmap.createScaledBitmap(source, w, h, true)
        } else {
            source
        }

        return try {
            val px = IntArray(w * h)
            scaled.getPixels(px, 0, w, 0, 0, w, h)
            val luma = IntArray(w * h)
            for (i in px.indices) {
                val c = px[i]
                luma[i] = (77 * Color.red(c) + 150 * Color.green(c) + 29 * Color.blue(c)) shr 8
            }
            val outPx = IntArray(w * h)
            for (y in 1 until (h - 1)) {
                val row = y * w
                val up = (y - 1) * w
                val dn = (y + 1) * w
                for (x in 1 until (w - 1)) {
                    val gx = -luma[up + x - 1] + luma[up + x + 1] -
                        2 * luma[row + x - 1] + 2 * luma[row + x + 1] -
                        luma[dn + x - 1] + luma[dn + x + 1]
                    val gy = -luma[up + x - 1] - 2 * luma[up + x] - luma[up + x + 1] +
                        luma[dn + x - 1] + 2 * luma[dn + x] + luma[dn + x + 1]
                    val mag = abs(gx) + abs(gy)
                    if (mag >= threshold * 4) {
                        val alpha = ((mag - threshold * 3) / 2).coerceIn(90, 235)
                        outPx[row + x] = Color.argb(alpha, 255, 255, 255)
                    } else {
                        outPx[row + x] = Color.TRANSPARENT
                    }
                }
            }
            Bitmap.createBitmap(outPx, w, h, Bitmap.Config.ARGB_8888)
        } finally {
            if (scaled !== source) runCatching { scaled.recycle() }
        }
    }
}
