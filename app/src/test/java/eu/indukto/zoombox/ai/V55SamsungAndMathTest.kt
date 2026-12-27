package eu.indukto.zoombox.ai

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class V55SamsungAndMathTest {

    @Test
    fun samsungPriorityAndGlobalDeviceTiers() {
        assertEquals(DeviceCompatProfile.DeviceTier.SAMSUNG_FLAGSHIP, DeviceCompatProfile.classify("Samsung", "SM-S928B", 12))
        assertEquals(DeviceCompatProfile.DeviceTier.SAMSUNG_MIDRANGE, DeviceCompatProfile.classify("samsung", "SM-A356E", 6))
        assertEquals(DeviceCompatProfile.DeviceTier.GLOBAL_HIGH_RAM, DeviceCompatProfile.classify("Google", "Pixel 9", 12))
        assertEquals(DeviceCompatProfile.DeviceTier.GLOBAL_STANDARD, DeviceCompatProfile.classify("Xiaomi", "Redmi Note 13", 6))
        assertEquals(DeviceCompatProfile.DeviceTier.GLOBAL_LOW_RAM, DeviceCompatProfile.classify("Realme", "C55", 4))
    }

    @Test
    fun lineMathSolverDetectsHorizonAndDocumentQuad() {
        val segs = listOf(
            LineMathSolver.Segment(0.1f, 0.2f, 0.9f, 0.22f),
            LineMathSolver.Segment(0.1f, 0.8f, 0.9f, 0.82f),
            LineMathSolver.Segment(0.1f, 0.2f, 0.1f, 0.8f),
            LineMathSolver.Segment(0.9f, 0.2f, 0.9f, 0.8f)
        )
        val res = LineMathSolver.analyze(segs)
        assertTrue(res.hasDocumentQuadCandidate)
        assertTrue(res.dominantHorizonTiltDeg > 0.5f && res.dominantHorizonTiltDeg < 3.0f)
    }

    @Test
    fun sceneFrameHunterRewardsRuleOfThirdsAndDepth() {
        val good = SceneFrameHunter.score(
            SceneFrameHunter.FramingInput(
                boxCenterX = 0.34f,
                boxCenterY = 0.35f,
                boxAreaRatio = 0.22f,
                hasThreeLayerDepth = true,
                leadingLineScore = 0.7f,
                distantLandmarkBonus = true,
                horizonTiltDeg = 0.3f
            )
        )
        val poor = SceneFrameHunter.score(
            SceneFrameHunter.FramingInput(
                boxCenterX = 0.92f,
                boxCenterY = 0.90f,
                boxAreaRatio = 0.02f,
                hasThreeLayerDepth = false,
                leadingLineScore = 0.0f,
                distantLandmarkBonus = false,
                horizonTiltDeg = 9.0f
            )
        )
        assertTrue(good.isRuleOfThirdsBalanced)
        assertFalse(poor.isRuleOfThirdsBalanced)
        assertTrue(good.totalScore > poor.totalScore + 0.35f)
    }
}
