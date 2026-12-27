package eu.indukto.zoombox.ai

import eu.indukto.zoombox.color.BeforeAfterSplitMath
import eu.indukto.zoombox.color.LutStrengthConfig
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class V54PhysicsAndAiTest {

    @Test
    fun highlightGuardSuggestsNegativeEvOnBrightSky() {
        assertFalse(HighlightGuardAnalyzer.evaluateClippedRatio(0.05f).shouldGuard)
        assertEquals(-0.3f, HighlightGuardAnalyzer.evaluateClippedRatio(0.12f).suggestedEvOffset, 0.001f)
        assertEquals(-0.5f, HighlightGuardAnalyzer.evaluateClippedRatio(0.22f).suggestedEvOffset, 0.001f)
        assertEquals(-0.7f, HighlightGuardAnalyzer.evaluateClippedRatio(0.40f).suggestedEvOffset, 0.001f)
    }

    @Test
    fun horizonLevelEvaluatorHysteresis() {
        assertTrue(HorizonLevelEvaluator.evaluate(0.2f).isLevel)
        assertFalse(HorizonLevelEvaluator.evaluate(1.0f).visible)
        assertTrue(HorizonLevelEvaluator.evaluate(2.8f).visible)
        assertFalse(HorizonLevelEvaluator.evaluate(2.8f).isLevel)
    }

    @Test
    fun thermalGovernorScalesCadenceSafely() {
        assertEquals(ThermalAiGovernor.Tier.NORMAL, ThermalAiGovernor.evaluate(0, 80))
        assertEquals(ThermalAiGovernor.Tier.WARM, ThermalAiGovernor.evaluate(2, 60))
        assertEquals(ThermalAiGovernor.Tier.HOT_OR_LOW_BATTERY, ThermalAiGovernor.evaluate(0, 12))
        assertEquals(ThermalAiGovernor.Tier.HOT_OR_LOW_BATTERY, ThermalAiGovernor.evaluate(3, 75))
    }

    @Test
    fun splitWipeAndLutStrengthClamp() {
        assertEquals(50, BeforeAfterSplitMath.dividerPixelX(1000, 0.0f))
        assertEquals(950, BeforeAfterSplitMath.dividerPixelX(1000, 1.0f))
        assertEquals(150, LutStrengthConfig.blendChannel(100, 200, 0.5f))
    }

    @Test
    fun kalmanColorSignatureSimilarity() {
        val a = floatArrayOf(0.5f, 0.5f, 0f, 0f, 0f, 0f)
        val b = floatArrayOf(0.48f, 0.52f, 0f, 0f, 0f, 0f)
        val c = floatArrayOf(0f, 0f, 0f, 0f, 0.5f, 0.5f)
        assertTrue(KalmanByteTracker.compareColorSignatures(a, b) > 0.90f)
        assertTrue(KalmanByteTracker.compareColorSignatures(a, c) < 0.20f)
    }
}
