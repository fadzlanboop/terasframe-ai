package eu.indukto.zoombox.ai

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

class V57HybridFusionTest {

    @Before
    fun setUp() {
        HybridAiFusionHub.clearPriorForTest()
    }

    @Test
    fun refineBoxWithLocalBoxes_snapsLooseOnlineBoxToCrispYoloBox() {
        // Note: AiNormalizedBox constructor order is (top, left, bottom, right)
        val onlineLoose = AiNormalizedBox(top = 0.20f, left = 0.28f, bottom = 0.72f, right = 0.74f)
        val localCrisp = AiNormalizedBox(top = 0.24f, left = 0.32f, bottom = 0.68f, right = 0.70f)

        val refined = HybridAiFusionHub.refineBoxWithLocalBoxes(onlineLoose, listOf(localCrisp))

        // 65% local + 35% online -> closer to localCrisp than onlineLoose
        assertTrue("Expected left closer to local crisp box", refined.left > 0.30f && refined.left < 0.32f)
        assertTrue("Expected top closer to local crisp box", refined.top > 0.22f && refined.top < 0.24f)
        assertTrue("Expected right closer to local crisp box", refined.right > 0.70f && refined.right < 0.72f)
        assertTrue("Expected bottom closer to local crisp box", refined.bottom > 0.68f && refined.bottom < 0.70f)
    }

    @Test
    fun refineBoxWithLocalBoxes_ignoresUnrelatedDistantBox() {
        val onlineBox = AiNormalizedBox(top = 0.10f, left = 0.10f, bottom = 0.35f, right = 0.35f)
        val farLocal = AiNormalizedBox(top = 0.65f, left = 0.65f, bottom = 0.90f, right = 0.90f)

        val refined = HybridAiFusionHub.refineBoxWithLocalBoxes(onlineBox, listOf(farLocal))
        assertEquals(onlineBox, refined)
    }

    @Test
    fun onlineCalibrationPrior_expiresAfter90SecondsAndEnrichesOfflineFallback() {
        val box = AiNormalizedBox(top = 0.2f, left = 0.2f, bottom = 0.8f, right = 0.8f)
        val angle = AiAngleOption(
            label = "Arsitektur 35mm",
            box = box,
            zoom = 1.8f,
            composition = "Simetri",
            tip = "Sejajarkan garis vertikal"
        )
        val subj = AiDetectedSubject(
            name = "Gapura Batu",
            box = box,
            angles = listOf(angle),
            angleTip = "Sejajarkan garis",
            zoomReason = "Isi bingkai",
            sceneCategory = SceneCategory.TREE_ARCH
        )
        val onlineResult = AiFramingResult(subjects = listOf(subj))

        val t0 = 1_000_000L
        HybridAiFusionHub.recordOnlineCalibration(onlineResult, nowMs = t0)

        val fresh = HybridAiFusionHub.getFreshOnlinePrior(nowMs = t0 + 30_000L)
        assertNotNull(fresh)
        assertEquals(SceneCategory.TREE_ARCH, fresh?.sceneCategory)
        assertEquals("Gapura Batu", fresh?.heroLabel)

        val resolved = HybridAiFusionHub.resolveHybridOfflineCategory(
            baseCategory = SceneCategory.OBJECT,
            offlineTopLabel = null,
            nowMs = t0 + 30_000L
        )
        assertEquals(SceneCategory.TREE_ARCH, resolved)

        val expired = HybridAiFusionHub.getFreshOnlinePrior(nowMs = t0 + 95_000L)
        assertNull(expired)
    }

    @Test
    fun resolveHybridOfflineCategory_mapsImageNet1000SemanticsAccurately() {
        assertEquals(
            SceneCategory.LANDSCAPE,
            HybridAiFusionHub.resolveHybridOfflineCategory(SceneCategory.OBJECT, "seashore")
        )
        assertEquals(
            SceneCategory.TREE_ARCH,
            HybridAiFusionHub.resolveHybridOfflineCategory(SceneCategory.OBJECT, "suspension bridge")
        )
        assertEquals(
            SceneCategory.OBJECT,
            HybridAiFusionHub.resolveHybridOfflineCategory(SceneCategory.LANDSCAPE, "espresso")
        )
    }
}
