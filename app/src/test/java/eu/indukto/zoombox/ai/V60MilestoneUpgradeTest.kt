package eu.indukto.zoombox.ai

import eu.indukto.zoombox.color.OpticalMicroContrastEngine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class V60MilestoneUpgradeTest {

    @Test
    fun heroRanker_prioritizesLivingPetHeroOverLargerBackgroundTable() {
        val cat = HeroSubjectRanker.HeroCandidate(
            label = "Kucing",
            box = AiNormalizedBox(top = 0.28f, left = 0.28f, bottom = 0.66f, right = 0.68f),
            confidence = 0.72f,
            isPerson = false,
            focusSharpness = 0.85f
        )
        val table = HeroSubjectRanker.HeroCandidate(
            label = "Meja",
            box = AiNormalizedBox(top = 0.05f, left = 0.05f, bottom = 0.95f, right = 0.95f),
            confidence = 0.88f,
            isPerson = false,
            focusSharpness = 0.40f
        )

        val catScore = HeroSubjectRanker.scoreCandidate(cat)
        val tableScore = HeroSubjectRanker.scoreCandidate(table)
        assertTrue("Living pet hero must outrank background table ($catScore vs $tableScore)", catScore > tableScore + 0.35f)
    }

    @Test
    fun heroRanker_respectsUserTapFocusPoint() {
        val leftCup = HeroSubjectRanker.HeroCandidate(
            label = "Cangkir",
            box = AiNormalizedBox(top = 0.40f, left = 0.12f, bottom = 0.65f, right = 0.32f),
            confidence = 0.75f,
            isPerson = false,
            focusSharpness = 0.7f
        )
        val rightCup = HeroSubjectRanker.HeroCandidate(
            label = "Cangkir",
            box = AiNormalizedBox(top = 0.40f, left = 0.68f, bottom = 0.65f, right = 0.88f),
            confidence = 0.80f,
            isPerson = false,
            focusSharpness = 0.7f
        )
        val scoreLeft = HeroSubjectRanker.scoreCandidate(leftCup, focusX = 0.22f, focusY = 0.52f)
        val scoreRight = HeroSubjectRanker.scoreCandidate(rightCup, focusX = 0.22f, focusY = 0.52f)
        assertTrue("Tapped subject must beat untapped higher-confidence subject", scoreLeft > scoreRight)
    }

    @Test
    fun microJitterStabilizer_dampensTinyShiversButTracksRealMotionImmediately() {
        val damped = HeroSubjectRanker.stabilizeBoxValue(0.500f, 0.504f, deadzone = 0.008f)
        assertEquals(0.501f, damped, 0.0005f)

        val fastMove = HeroSubjectRanker.stabilizeBoxValue(0.500f, 0.560f, deadzone = 0.008f)
        assertEquals(0.560f, fastMove, 0.0001f)
    }

    @Test
    fun opticalMicroContrast_gatesDarkNoiseAndClampsBrightHalos() {
        // Dark shadow noise (<24 luma) -> 0 delta
        assertEquals(0, OpticalMicroContrastEngine.computeClampedDetailDelta(12, 18, 0.30f, 0.08f, 18))
        // Tiny 2-luma grain -> 0 delta
        assertEquals(0, OpticalMicroContrastEngine.computeClampedDetailDelta(2, 128, 0.30f, 0.08f, 18))
        // Strong midtone fur detail -> boosted cleanly and clamped <= 18
        val boosted = OpticalMicroContrastEngine.computeClampedDetailDelta(40, 130, 0.30f, 0.08f, 18)
        assertTrue("Expected crisp midtone boost in 10..18, got $boosted", boosted in 10..18)
        // Extreme edge -> clamped to maxHaloDelta
        val clamped = OpticalMicroContrastEngine.computeClampedDetailDelta(120, 130, 0.30f, 0.08f, 18)
        assertEquals(18, clamped)
    }
}
