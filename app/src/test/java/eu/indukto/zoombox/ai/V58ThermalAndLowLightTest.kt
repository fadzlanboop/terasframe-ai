package eu.indukto.zoombox.ai

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class V58ThermalAndLowLightTest {

    @Test
    fun thermalGovernor_throttlesByBatteryTemperatureBeforeOverheating() {
        val cool = ThermalAiGovernor.evaluate(thermalStatus = 0, batteryPct = 85, batteryTempC = 34.2f)
        assertEquals(ThermalAiGovernor.Tier.NORMAL, cool)
        assertEquals(4, cool.maxInferenceThreads)
        assertTrue(cool.allowHeavyBackgroundModels)

        val warm = ThermalAiGovernor.evaluate(thermalStatus = 0, batteryPct = 85, batteryTempC = 38.2f)
        assertEquals(ThermalAiGovernor.Tier.WARM, warm)
        assertEquals(2, warm.maxInferenceThreads)
        assertFalse(warm.allowHeavyBackgroundModels)

        val hot = ThermalAiGovernor.evaluate(thermalStatus = 0, batteryPct = 85, batteryTempC = 41.2f)
        assertEquals(ThermalAiGovernor.Tier.HOT_OR_LOW_BATTERY, hot)
        assertEquals(1, hot.maxInferenceThreads)
        assertTrue(hot.inferenceIntervalMs >= 400L)
    }

    @Test
    fun lowLightOptimizer_detectsDimRoomAndRequestsShadowLiftAndSteadyGate() {
        val res = LowLightBacklightOptimizer.evaluateMetrics(
            meanLuma = 42f,
            centerSubjectLuma = 38f,
            outerBgLuma = 45f,
            darkPixelRatio = 0.62f,
            brightPixelRatio = 0.01f
        )
        assertEquals(LowLightBacklightOptimizer.LightingMode.LOW_LIGHT, res.mode)
        assertTrue(res.needsAiShadowLift)
        assertTrue(res.tightenSteadyGate)
        assertTrue(res.suggestedEvOffset > 0f)
        assertTrue(res.shadowLiftGamma < 0.70f)
    }

    @Test
    fun lowLightOptimizer_detectsBacklightContreJourAndRecoversSubjectEv() {
        val res = LowLightBacklightOptimizer.evaluateMetrics(
            meanLuma = 135f,
            centerSubjectLuma = 48f,
            outerBgLuma = 205f,
            darkPixelRatio = 0.22f,
            brightPixelRatio = 0.18f
        )
        assertEquals(LowLightBacklightOptimizer.LightingMode.BACKLIGHT_CONTRE_JOUR, res.mode)
        assertTrue(res.needsAiShadowLift)
        assertTrue("Expected positive fill EV for dark backlit subject", res.suggestedEvOffset > 0f)
        assertTrue(res.toPromptCue().contains("BACKLIGHT_CONTRE_JOUR"))
    }

    @Test
    fun lowLightOptimizer_protectsHighlightsWhenBacklightSkySeverelyBlown() {
        val res = LowLightBacklightOptimizer.evaluateMetrics(
            meanLuma = 160f,
            centerSubjectLuma = 65f,
            outerBgLuma = 235f,
            darkPixelRatio = 0.15f,
            brightPixelRatio = 0.42f
        )
        assertEquals(LowLightBacklightOptimizer.LightingMode.BACKLIGHT_CONTRE_JOUR, res.mode)
        assertTrue("Expected negative EV to protect severely clipped sky", res.suggestedEvOffset < 0f)
    }
}
