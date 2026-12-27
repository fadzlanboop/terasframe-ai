package eu.indukto.zoombox.color

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Unit tests for v6.1.0 iPhone 17 Ideal Warm Standard Color Science & AdaptiveWarmthGuard.
 */
class V61AppleWarmColorScienceTest {

    @Test
    fun daylightScene_keepsFullIphone17WarmBase() {
        val result = AdaptiveWarmthGuard.computeAdjustment(
            lookId = "normal",
            userTemperature = 0f,
            ambientWarmthIndex = 0.05f
        )
        assertFalse(result.isWarmIndoorBulb)
        assertEquals(0f, result.counterTemperature, 0.0001f)
    }

    @Test
    fun coolOvercastScene_keepsFullIphone17WarmBase() {
        val result = AdaptiveWarmthGuard.computeAdjustment(
            lookId = "normal",
            userTemperature = 0f,
            ambientWarmthIndex = -0.08f
        )
        assertFalse(result.isWarmIndoorBulb)
        assertEquals(0f, result.counterTemperature, 0.0001f)
    }

    @Test
    fun heavy2700kIndoorTungsten_pullsBackToPreventDoubleYellow() {
        val result = AdaptiveWarmthGuard.computeAdjustment(
            lookId = "normal",
            userTemperature = 0f,
            ambientWarmthIndex = 0.30f
        )
        assertTrue(result.isWarmIndoorBulb)
        assertTrue(
            "Expected negative counter-temperature under 2700K bulb, got ${result.counterTemperature}",
            result.counterTemperature < -0.08f && result.counterTemperature >= AdaptiveWarmthGuard.MAX_COUNTER_TEMP
        )
    }

    @Test
    fun manualUserTemperatureSlider_isRespectedWithoutOverride() {
        val result = AdaptiveWarmthGuard.computeAdjustment(
            lookId = "normal",
            userTemperature = 0.25f,
            ambientWarmthIndex = 0.32f
        )
        assertFalse(result.isWarmIndoorBulb)
        assertEquals(0f, result.counterTemperature, 0.0001f)
    }

    @Test
    fun nonNormalFilmPreset_isNeverModifiedByStandardGuard() {
        val result = AdaptiveWarmthGuard.computeAdjustment(
            lookId = "golden_200",
            userTemperature = 0f,
            ambientWarmthIndex = 0.35f
        )
        assertFalse(result.isWarmIndoorBulb)
        assertEquals(0f, result.counterTemperature, 0.0001f)
    }
}
