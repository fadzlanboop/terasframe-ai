package eu.indukto.zoombox.color

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Unit tests for v6.3.1 Chroma-Aware SamsungCoolCastNeutralizer.
 */
class V62SamsungCoolCastNeutralizerTest {

    @Test
    fun indoorSkylightAndDarkBrick_killsHighSatBlueSpill() {
        val profile = SamsungCoolCastNeutralizer.buildSceneProfile(
            skyFraction = 0.0f,
            coolCastFraction = 0.25f
        )
        assertTrue(profile.isIndoorMixedLight)

        // Shadowed brick under skylight: R=46, G=58, B=92 (HSV sat=0.50, chroma=0.18)
        val darkBlueSpill = (0xFF shl 24) or (46 shl 16) or (58 shl 8) or 92
        val fixed = SamsungCoolCastNeutralizer.neutralizePixel(
            darkBlueSpill,
            profile.isIndoorMixedLight,
            profile.maxChromaCut,
            profile.maxSatCut,
            profile.baseStrength
        )
        val nr = (fixed ushr 16) and 0xFF
        val nb = fixed and 0xFF
        assertTrue("Expected shadowed skylight blue spill to be neutralized (nr=$nr, nb=$nb)", nb <= nr + 4)
    }

    @Test
    fun outdoorRealBlueSky_isProtectedFromNeutralization() {
        val profile = SamsungCoolCastNeutralizer.buildSceneProfile(
            skyFraction = 0.25f,
            coolCastFraction = 0.12f
        )
        assertFalse(profile.isIndoorMixedLight)

        // Real vibrant outdoor cerulean sky pixel: R=70, G=140, B=235 (chroma=0.65, sat=0.70)
        val realSky = (0xFF shl 24) or (70 shl 16) or (140 shl 8) or 235
        val out = SamsungCoolCastNeutralizer.neutralizePixel(
            realSky,
            profile.isIndoorMixedLight,
            profile.maxChromaCut,
            profile.maxSatCut,
            profile.baseStrength
        )
        assertEquals("Vibrant blue sky must remain untouched", realSky, out)
    }
}
