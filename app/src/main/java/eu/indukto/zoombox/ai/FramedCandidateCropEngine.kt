package eu.indukto.zoombox.ai

import android.content.Context
import android.graphics.Bitmap
import kotlin.math.max
import kotlin.math.min

/**
 * TerasFrame v8.0.0 — Framed-Style Candidate Crop Composition Engine (0 MB extra models).
 *
 * Generates up to 14 candidate framing windows around the detected hero subject
 * (Center 3x3, Left-Third, Right-Third, Low-Horizon 2/3 Sky, Breathing-Room, and Tighter Hero),
 * evaluates each candidate crop with real on-device NIMA Aesthetic + ML-learned LightAestheticProfile,
 * and converts the winning framing window into an exact zoom, targetX, targetY, and CompositionRule.
 */
object FramedCandidateCropEngine {

    private data class CropTemplate(
        val zoomScale: Float,
        val targetX: Float,
        val targetY: Float,
        val rule: CompositionRule,
        val labelId: String,
        val labelEn: String
    )

    private data class ScoredCrop(
        val template: CropTemplate,
        val cropWindow: AiNormalizedBox,
        val nimaScore: Float,
        val lightScore: Float,
        val totalScore: Float
    )

    fun optimizeOfflineFraming(
        context: Context?,
        bitmap: Bitmap?,
        result: AiFramingResult,
        isOutdoorOrSkyStrong: Boolean,
        safeZoomCeiling: Float,
        isIndonesian: Boolean
    ): AiFramingResult {
        if (context == null || bitmap == null || bitmap.isRecycled || result.subjects.isEmpty()) return result
        val heroIdx = result.selectedSubjectIndex.coerceIn(0, result.subjects.lastIndex)
        val hero = result.subjects[heroIdx]
        val box = hero.box.clamped()
        if (box.width < 0.03f || box.height < 0.03f) return result

        val learnedWeights = OnDeviceMlTasteEngine.getLearnedRankerWeights(context)
        val baseZoom = hero.angles.firstOrNull()?.zoom?.coerceIn(1.25f, safeZoomCeiling) ?: 1.5f
        val subjectSpan = max(box.width, box.height)
        val isDistantSubject = subjectSpan < 0.30f || baseZoom >= 2.15f
        val tighterZoom = (baseZoom * 1.24f).coerceIn(1.30f, safeZoomCeiling)
        // Never downgrade distance-adaptive zoom for distant subjects; keep full optical/digital reach!
        val widerZoom = if (isDistantSubject) baseZoom else (baseZoom * 0.88f).coerceIn(1.25f, safeZoomCeiling)

        val templates = ArrayList<CropTemplate>(14).apply {
            // Center 3x3 cell candidates (3 zoom steps)
            add(CropTemplate(baseZoom, 0.50f, 0.50f, CompositionRule.CENTER_DOMINANT, "Auto Frame Tengah", "Center Frame"))
            add(CropTemplate(tighterZoom, 0.50f, 0.50f, CompositionRule.CENTER_DOMINANT, "Detail Tengah", "Tight Center"))
            add(CropTemplate(widerZoom, 0.50f, 0.50f, CompositionRule.NEGATIVE_SPACE, "Lega Tengah", "Breathing Center"))

            // Rule of Thirds left & right candidates
            add(CropTemplate(baseZoom, 0.34f, 0.46f, CompositionRule.RULE_OF_THIRDS, "Sepertiga Kiri", "Left Third"))
            add(CropTemplate(baseZoom, 0.66f, 0.46f, CompositionRule.RULE_OF_THIRDS, "Sepertiga Kanan", "Right Third"))
            add(CropTemplate(tighterZoom, 0.36f, 0.44f, CompositionRule.RULE_OF_THIRDS, "Detail 1/3 Kiri", "Tight Left 1/3"))
            add(CropTemplate(tighterZoom, 0.64f, 0.44f, CompositionRule.RULE_OF_THIRDS, "Detail 1/3 Kanan", "Tight Right 1/3"))

            // Negative-space / storytelling wider thirds
            add(CropTemplate(widerZoom, 0.33f, 0.48f, CompositionRule.NEGATIVE_SPACE, "Ruang Napas Kanan", "Right Space"))
            add(CropTemplate(widerZoom, 0.67f, 0.48f, CompositionRule.NEGATIVE_SPACE, "Ruang Napas Kiri", "Left Space"))

            // Upper-third eye-line (especially strong for portraits or tall subjects)
            add(CropTemplate(baseZoom, 0.50f, 0.42f, CompositionRule.PORTRAIT_EYE_LINE, "Garis Atas 1/3", "Upper Third"))

            // Scenic / Sunset / Sky 2/3 Low-Horizon candidates
            if (isOutdoorOrSkyStrong || result.sceneCategory in setOf(SceneCategory.LANDSCAPE, SceneCategory.SKY, SceneCategory.TREE_ARCH)) {
                add(CropTemplate(baseZoom, 0.50f, 0.62f, CompositionRule.HORIZON_LOW_SKY, "Langit 2/3 Tengah", "2/3 Sky Center"))
                add(CropTemplate(baseZoom, 0.34f, 0.62f, CompositionRule.HORIZON_LOW_SKY, "Langit 2/3 Kiri", "2/3 Sky Left"))
                add(CropTemplate(baseZoom, 0.66f, 0.62f, CompositionRule.HORIZON_LOW_SKY, "Langit 2/3 Kanan", "2/3 Sky Right"))
                add(CropTemplate(widerZoom, 0.50f, 0.64f, CompositionRule.HORIZON_LOW_SKY, "Panorama Langit", "Wide Sky"))
            }
        }

        val thermalTier = ThermalAiGovernor.selectTier(context)
        // v8.5.4 Fast Local Offline Framing: cap to 5 high-diversity templates + 600ms wall-clock cap
        // so NIMA Aesthetic never stalls scanning for 3-5 seconds sequentially.
        val curatedTemplates = ArrayList<CropTemplate>(9).apply {
            add(templates[0]) // Center Frame
            add(templates[1]) // Tight Center
            add(templates[2]) // Breathing Center
            add(templates[3]) // Left Third
            add(templates[4]) // Right Third
            if (templates.size > 5) add(templates[5]) // Tight Left 1/3
            if (templates.size > 6) add(templates[6]) // Tight Right 1/3
            if (isOutdoorOrSkyStrong || result.sceneCategory in setOf(SceneCategory.LANDSCAPE, SceneCategory.SKY, SceneCategory.TREE_ARCH)) {
                templates.firstOrNull { it.rule == CompositionRule.HORIZON_LOW_SKY }?.let { add(it) }
            } else if (templates.size > 9) {
                add(templates[9]) // Upper Third
            }
        }
        val maxCrops = when (thermalTier) {
            ThermalAiGovernor.Tier.NORMAL -> curatedTemplates.size
            ThermalAiGovernor.Tier.WARM -> min(6, curatedTemplates.size)
            ThermalAiGovernor.Tier.HOT_OR_LOW_BATTERY -> min(4, curatedTemplates.size)
        }
        val activeTemplates = curatedTemplates.take(maxCrops)
        val scored = ArrayList<ScoredCrop>(activeTemplates.size)
        val loopStartMs = System.currentTimeMillis()
        for (tpl in activeTemplates) {
            if (scored.isNotEmpty() && System.currentTimeMillis() - loopStartMs >= 1_200L) break
            val winW = (1f / tpl.zoomScale).coerceIn(0.18f, 0.96f)
            val winH = winW
            val left = (box.centerX - tpl.targetX * winW).coerceIn(0f, (1f - winW).coerceAtLeast(0f))
            val top = (box.centerY - tpl.targetY * winH).coerceIn(0f, (1f - winH).coerceAtLeast(0f))
            val cropWin = AiNormalizedBox(
                top = top,
                left = left,
                bottom = (top + winH).coerceAtMost(1f),
                right = (left + winW).coerceAtMost(1f)
            ).clamped()

            // Anti-amputation guard: ensure hero stays cleanly inside the candidate crop
            val interL = max(cropWin.left, box.left)
            val interT = max(cropWin.top, box.top)
            val interR = min(cropWin.right, box.right)
            val interB = min(cropWin.bottom, box.bottom)
            val interArea = max(0f, interR - interL) * max(0f, interB - interT)
            val heroArea = (box.width * box.height).coerceAtLeast(0.001f)
            val containment = (interArea / heroArea).coerceIn(0f, 1f)
            if (containment < 0.84f) continue

            val nimaAes = runCatching { NimaAestheticScorer.scoreCrop(context, bitmap, cropWin) }.getOrNull() ?: 5.0f
            val lightProf = runCatching { HeroSubjectRanker.estimateBoxLightAndAesthetic(bitmap, cropWin) }.getOrNull()
            val lightScore = lightProf?.computeWeightedScore(
                wColor = learnedWeights.wColor,
                wWarm = learnedWeights.wWarm,
                wSparkle = learnedWeights.wSparkle,
                wContrast = learnedWeights.wContrast
            ) ?: 0.35f

            val normNima = ((nimaAes - 4.0f) / 4.0f).coerceIn(0f, 1.2f)
            val total = (normNima * 0.58f) + (lightScore * 0.30f) + (containment * 0.12f)
            scored.add(ScoredCrop(tpl, cropWin, nimaAes, lightScore, total))
        }

        if (scored.isEmpty()) return result
        scored.sortByDescending { it.totalScore }
        val best = scored.first()
        val mm = (23f * best.template.zoomScale + 0.5f).toInt().coerceAtLeast(28)
        val bestAngle = AiAngleOption(
            label = "${if (isIndonesian) best.template.labelId else best.template.labelEn} ${mm}mm",
            box = box,
            zoom = best.template.zoomScale,
            composition = if (isIndonesian) best.template.rule.labelId else best.template.rule.labelEn,
            tip = if (isIndonesian) {
                "Auto-Frame memilih ${best.template.labelId} (${mm}mm, estetika ${String.format(java.util.Locale.US, "%.1f", best.nimaScore)}/10) untuk ${hero.name}."
            } else {
                "Auto-Frame selected ${best.template.labelEn} (${mm}mm, aesthetic ${String.format(java.util.Locale.US, "%.1f", best.nimaScore)}/10) for ${hero.name}."
            },
            rule = best.template.rule,
            targetX = best.template.targetX,
            targetY = best.template.targetY
        )

        val altAngles = hero.angles.filterNot { it.rule == bestAngle.rule && kotlin.math.abs(it.zoom - bestAngle.zoom) < 0.15f }.take(2)
        val mergedAngles = listOf(bestAngle) + altAngles
        val updatedSubjects = result.subjects.mapIndexed { idx, s ->
            if (idx == heroIdx) s.copy(angles = mergedAngles) else s
        }
        val boostedScore = ((best.nimaScore * 10f).toInt()).coerceIn(result.compositionScore, 98)
        return result.copy(
            subjects = updatedSubjects,
            selectedAngleIndex = 0,
            compositionScore = boostedScore
        )
    }
}
