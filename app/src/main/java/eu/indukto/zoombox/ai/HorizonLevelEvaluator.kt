package eu.indukto.zoombox.ai

import kotlin.math.abs

/**
 * Pure Kotlin evaluator for the subtle 3D IMU horizon leveler guide (v5.3).
 * Shows only when roll exceeds 1.5° and snaps visually/haptically inside ±0.6°.
 */
object HorizonLevelEvaluator {
    const val SHOW_THRESHOLD_DEG = 1.5f
    const val LEVEL_SNAP_DEG = 0.6f

    data class LevelState(
        val rollDegrees: Float,
        val visible: Boolean,
        val isLevel: Boolean
    )

    fun evaluate(rawRollDegrees: Float): LevelState {
        val absRoll = abs(rawRollDegrees)
        return LevelState(
            rollDegrees = rawRollDegrees.coerceIn(-45f, 45f),
            visible = absRoll >= SHOW_THRESHOLD_DEG || absRoll <= LEVEL_SNAP_DEG,
            isLevel = absRoll <= LEVEL_SNAP_DEG
        )
    }
}
