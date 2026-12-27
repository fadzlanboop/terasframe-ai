package eu.indukto.zoombox.zoom

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class V59SamsungA56SharpnessTest {

    @Test
    fun flagshipHdrProfile_hasCrispMicroContrastAndZeroWatercolorDenoise() {
        val p = AdaptiveHdrProfile.FLAGSHIP
        assertFalse("Must never run double CPU denoise over hardware ISP", p.denoiseOnBase)
        assertFalse("Must never run double CPU denoise on zoom", p.denoiseOnZoom)
        assertTrue("Base sharpness must be crisp (>=0.28f)", p.baseSharpStrength >= 0.28f)
        assertTrue("Clarity micro-contrast must be crisp (>=0.14f)", p.clarityStrength >= 0.14f)
        assertTrue("Skip CPU HDR ceiling must cover up to 24MP shots", p.skipCpuHdrAboveMegapixels >= 24.0f)
    }

    @Test
    fun optimalCapturePixels_unlocks50MpForSamsungA56And12GbRamPhones() {
        assertEquals(
            52_000_000L,
            DeviceHardwareProfiler.computeOptimalCapturePixels(
                isSamsungA56 = true,
                totalRamGb = 12
            )
        )
        assertEquals(
            52_000_000L,
            DeviceHardwareProfiler.computeOptimalCapturePixels(
                isSamsungA56 = false,
                totalRamGb = 12
            )
        )
        assertEquals(
            25_000_000L,
            DeviceHardwareProfiler.computeOptimalCapturePixels(
                isSamsungA56 = false,
                totalRamGb = 8
            )
        )
        assertEquals(
            13_500_000L,
            DeviceHardwareProfiler.computeOptimalCapturePixels(
                isSamsungA56 = false,
                totalRamGb = 4
            )
        )
    }
}
