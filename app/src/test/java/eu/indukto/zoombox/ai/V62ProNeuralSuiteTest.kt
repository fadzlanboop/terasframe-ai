package eu.indukto.zoombox.ai

import eu.indukto.zoombox.color.NeuralLowLightEngine
import eu.indukto.zoombox.color.NeuralSuperResEngine
import eu.indukto.zoombox.color.SemanticPortraitRefiner
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Unit tests for TerasFrame v6.2.0 Pro Neural Suite:
 * - FacePosePrecisionEngine (Eye-Lock & Anti-Amputation Joint Guard)
 * - SemanticPortraitRefiner (Apple Photonic-style Skin-Tone Protection)
 * - NeuralSuperResEngine (QuickSRNetLarge Zoom / Crop Trigger)
 * - NeuralLowLightEngine (Zero-DCE Night Adaptive Blending)
 */
class V62ProNeuralSuiteTest {

    @Test
    fun eyeLockAndJointGuard_alignsEyeLineAndAvoidsSlicingJoints() {
        val rawCrop = AiNormalizedBox(left = 0.20f, top = 0.10f, right = 0.80f, bottom = 0.70f)
        val precision = FacePosePrecisionEngine.PortraitPrecisionResult(
            hasFace = true,
            eyeCenterX = 0.50f,
            eyeCenterY = 0.22f,
            eyeAspectRatio = 0.28f,
            isBlinking = false,
            hasPose = true,
            visibleJointYs = listOf(0.69f), // knee sitting right on bottom crop border
            posePresence = 0.92f
        )
        val refined = FacePosePrecisionEngine.refineCropForEyeLockAndJoints(rawCrop, precision)
        // Bottom should expand safely past the 0.69 knee joint instead of slicing it
        assertTrue("Expected bottom > 0.72 to protect joint, got ${refined.bottom}", refined.bottom >= 0.72f)
        assertTrue(refined.top >= 0f && refined.bottom <= 1f)
    }

    @Test
    fun semanticPortraitRefiner_protectsSkinWhileKeepingHairAndClothesRazorSharp() {
        assertEquals(1.0f, SemanticPortraitRefiner.computeSharpenBlendFactor(0.0f), 0.001f)
        assertEquals(0.30f, SemanticPortraitRefiner.computeSharpenBlendFactor(1.0f), 0.001f)
        val mid = SemanticPortraitRefiner.computeSharpenBlendFactor(0.5f)
        assertTrue("Expected mid blend around 0.65, got $mid", mid in 0.60f..0.70f)
    }

    @Test
    fun neuralSuperRes_activatesOnlyOnDigitalZoomOrTightCrop() {
        assertFalse(NeuralSuperResEngine.shouldEnhance(3264, 4522, residualDigitalZoom = 1.0f))
        assertTrue(NeuralSuperResEngine.shouldEnhance(3264, 4522, residualDigitalZoom = 2.0f))
        assertTrue(NeuralSuperResEngine.shouldEnhance(1200, 1600, residualDigitalZoom = 1.0f))
    }

    @Test
    fun neuralLowLight_staysOffInDaylightAndRampsSmoothlyAtNight() {
        assertEquals(0f, NeuralLowLightEngine.computeNightBlendStrength(140f), 0.0001f)
        assertEquals(0f, NeuralLowLightEngine.computeNightBlendStrength(85f), 0.0001f)
        val nightWeight = NeuralLowLightEngine.computeNightBlendStrength(35f)
        assertTrue("Expected strong night blend > 0.55, got $nightWeight", nightWeight > 0.55f && nightWeight <= 0.80f)
    }
}
