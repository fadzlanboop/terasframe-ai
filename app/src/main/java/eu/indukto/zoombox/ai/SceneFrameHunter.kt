package eu.indukto.zoombox.ai

import kotlin.math.abs
import kotlin.math.hypot

/**
 * Upgraded AI Composition & Frame Hunter (v5.5.0).
 * Combines subject saliency, 3-layer depth, Rule-of-Thirds proximity,
 * leading lines from LineMathSolver, and negative-space balance to pick
 * the highest-scoring framing crop and subtle angle nudge.
 */
object SceneFrameHunter {

    data class FramingInput(
        val boxCenterX: Float,
        val boxCenterY: Float,
        val boxAreaRatio: Float,
        val hasThreeLayerDepth: Boolean,
        val leadingLineScore: Float,
        val distantLandmarkBonus: Boolean,
        val horizonTiltDeg: Float
    )

    data class FramingScore(
        val totalScore: Float,
        val nudgeX: Float,
        val nudgeY: Float,
        val isRuleOfThirdsBalanced: Boolean
    )

    private val THIRDS = arrayOf(
        0.333f to 0.333f,
        0.667f to 0.333f,
        0.333f to 0.667f,
        0.667f to 0.667f
    )

    fun score(input: FramingInput): FramingScore {
        // Nearest Rule-of-Thirds power point
        var bestTx = 0.5f
        var bestTy = 0.5f
        var bestDist = Float.MAX_VALUE
        for ((tx, ty) in THIRDS) {
            val d = hypot(input.boxCenterX - tx, input.boxCenterY - ty)
            if (d < bestDist) {
                bestDist = d
                bestTx = tx
                bestTy = ty
            }
        }
        val thirdsScore = (1f - (bestDist / 0.42f)).coerceIn(0f, 1f)
        val sizeScore = when {
            input.boxAreaRatio in 0.08f..0.42f -> 1f
            input.boxAreaRatio in 0.04f..0.60f -> 0.72f
            else -> 0.38f
        }
        val depthBonus = if (input.hasThreeLayerDepth) 0.14f else 0f
        val landmarkBonus = if (input.distantLandmarkBonus) 0.08f else 0f
        val lineBonus = input.leadingLineScore.coerceIn(0f, 1f) * 0.12f
        val levelPenalty = (abs(input.horizonTiltDeg) / 15f).coerceIn(0f, 1f) * 0.10f

        val total = (thirdsScore * 0.38f + sizeScore * 0.28f + depthBonus + landmarkBonus + lineBonus - levelPenalty)
            .coerceIn(0f, 1f)
        return FramingScore(
            totalScore = total,
            nudgeX = (bestTx - input.boxCenterX).coerceIn(-0.25f, 0.25f),
            nudgeY = (bestTy - input.boxCenterY).coerceIn(-0.25f, 0.25f),
            isRuleOfThirdsBalanced = bestDist <= 0.14f
        )
    }
}
