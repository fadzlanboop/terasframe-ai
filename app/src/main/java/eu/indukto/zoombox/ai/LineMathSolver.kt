package eu.indukto.zoombox.ai

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot

/**
 * Pure Kotlin geometric solver for M-LSD line segments (v5.5.0).
 * Computes dominant horizon tilt, leading-line score toward Rule-of-Thirds points,
 * and document quadrilateral candidate bounds (CamScanner/DocuCam-style geometry).
 */
object LineMathSolver {

    data class Segment(
        val x0: Float,
        val y0: Float,
        val x1: Float,
        val y1: Float
    ) {
        val length: Float get() = hypot(x1 - x0, y1 - y0)
        val angleDeg: Float get() = Math.toDegrees(atan2((y1 - y0).toDouble(), (x1 - x0).toDouble())).toFloat()
        val midX: Float get() = (x0 + x1) * 0.5f
        val midY: Float get() = (y0 + y1) * 0.5f
    }

    data class Analysis(
        val dominantHorizonTiltDeg: Float,
        val leadingLineScore: Float,
        val hasDocumentQuadCandidate: Boolean
    )

    fun analyze(segments: List<Segment>): Analysis {
        if (segments.isEmpty()) return Analysis(0f, 0f, false)

        val longSegments = segments.filter { it.length >= 0.14f }
        if (longSegments.isEmpty()) return Analysis(0f, 0f, false)

        // Weighted average of near-horizontal segments (|angle| <= 18°) for horizon tilt
        var hWeight = 0f
        var hAngleSum = 0f
        var horizCount = 0
        var vertCount = 0
        var diagonalScore = 0f

        val thirdPoints = arrayOf(
            0.333f to 0.333f,
            0.667f to 0.333f,
            0.333f to 0.667f,
            0.667f to 0.667f
        )

        for (seg in longSegments) {
            var ang = seg.angleDeg
            while (ang > 90f) ang -= 180f
            while (ang < -90f) ang += 180f
            val absAng = abs(ang)
            val w = seg.length

            when {
                absAng <= 18f -> {
                    hAngleSum += ang * w
                    hWeight += w
                    horizCount++
                }
                absAng >= 72f -> vertCount++
                else -> {
                    // Measure closeness of extended line midpoint to nearest Rule-of-Thirds intersection
                    val minD = thirdPoints.minOf { (tx, ty) -> hypot(seg.midX - tx, seg.midY - ty) }
                    diagonalScore += ((0.45f - minD).coerceAtLeast(0f) / 0.45f) * w
                }
            }
        }

        val tilt = if (hWeight > 0f) (hAngleSum / hWeight).coerceIn(-18f, 18f) else 0f
        val leading = (diagonalScore * 1.35f).coerceIn(0f, 1f)
        val hasQuad = horizCount >= 2 && vertCount >= 2
        return Analysis(
            dominantHorizonTiltDeg = tilt,
            leadingLineScore = leading,
            hasDocumentQuadCandidate = hasQuad
        )
    }
}
