package eu.indukto.zoombox.ai

import android.content.Context
import android.graphics.Bitmap

/**
 * Bidirectional Hybrid AI Fusion Hub (TerasFrame v5.8.0).
 *
 * Tightly couples all 3 intelligence layers with thermal & lighting governance:
 *  1. Offline LiteRT Vision (EfficientNet-Lite2 1000-class + DepthAnythingV2 + M-LSD + NIMA Aes/Tech
 *     + LowLightBacklightOptimizer + HighlightGuard + YOLO11m) -> injects compact neural telemetry
 *     into Online REST Vision AI prompts, with thermal-aware caching to keep the phone cool.
 *  2. Online REST Vision AI -> records a 90s semantic calibration prior for offline fallback AND snaps
 *     loose LLM boxes onto crisp local YOLO11m edges before handing off to KalmanByteTracker + 3D Gyro Lock.
 */
object HybridAiFusionHub {

    private const val PRIOR_TTL_MS = 90_000L

    data class OfflineVisionBrief(
        val topSceneLabel: String?,
        val topSceneConfidence: Float,
        val highlightClipRatio: Float,
        val suggestedEvOffset: Float,
        val nimaAesthetic: Float?,
        val nimaTechnical: Float?,
        val lightingMode: LowLightBacklightOptimizer.LightingMode = LowLightBacklightOptimizer.LightingMode.NORMAL,
        val lightingEvOffset: Float = 0f,
        val promptBlock: String
    )

    data class OnlineCalibrationPrior(
        val sceneCategory: SceneCategory,
        val heroLabel: String,
        val preferredZoom: Float,
        val timestampMs: Long
    )

    @Volatile
    private var lastOnlinePrior: OnlineCalibrationPrior? = null

    @Volatile
    private var cachedBrief: OfflineVisionBrief? = null

    @Volatile
    private var cachedBriefAtMs: Long = 0L

    /** Stage A: Offline -> Online pre-analysis telemetry packet (thermal- & low-light-aware). */
    fun buildOfflineBriefForOnline(context: Context?, bitmap: Bitmap): OfflineVisionBrief {
        val nowMs = System.currentTimeMillis()
        val thermalTier = if (context != null) {
            runCatching { ThermalAiGovernor.selectTier(context) }.getOrDefault(ThermalAiGovernor.Tier.NORMAL)
        } else {
            ThermalAiGovernor.Tier.NORMAL
        }
        val prev = cachedBrief
        if (prev != null && nowMs - cachedBriefAtMs < thermalTier.briefCacheTtlMs) {
            return prev
        }

        val lightingOpt = runCatching { LowLightBacklightOptimizer.analyze(bitmap) }
            .getOrDefault(LowLightBacklightOptimizer.evaluateMetrics(128f, 128f, 128f, 0f, 0f))
        val inferenceBmp = LowLightBacklightOptimizer.createAiInferenceBitmap(bitmap, lightingOpt)

        return try {
            val semantics = if (context != null) {
                runCatching { OfflineVisionSemanticClassifier.classifyTopK(context, inferenceBmp, 3) }.getOrDefault(emptyList())
            } else emptyList()
            val hl = runCatching { HighlightGuardAnalyzer.analyze(bitmap) }
                .getOrDefault(HighlightGuardAnalyzer.Result(0f, 0f, false))

            // Skip NIMA during HOT thermal tier so chassis cools down immediately
            val runNima = context != null && thermalTier != ThermalAiGovernor.Tier.HOT_OR_LOW_BATTERY
            val aes = if (runNima) runCatching { NimaAestheticScorer.scoreBitmap(context, bitmap) }.getOrNull() else null
            val tech = if (runNima) runCatching { NimaTechnicalScorer.scoreBitmap(context, bitmap) }.getOrNull() else null

            val topSemantic = semantics.firstOrNull()
            val parts = ArrayList<String>(5)
            if (semantics.isNotEmpty()) {
                val semStr = semantics.joinToString(", ") { "${it.label}(${(it.probability * 100).toInt()}%)" }
                parts.add("OFFLINE_VISION_1000: $semStr")
            }
            val lightingCue = lightingOpt.toPromptCue()
            if (lightingCue.isNotBlank()) {
                parts.add(lightingCue)
            } else if (hl.shouldGuard) {
                parts.add("HIGHLIGHT_GUARD: sky_clip=${(hl.clippedRatio * 100).toInt()}%, ev=${hl.suggestedEvOffset}")
            }
            if (aes != null || tech != null) {
                val aStr = aes?.let { "%.1f".format(it) } ?: "-"
                val tStr = tech?.let { "%.1f".format(it) } ?: "-"
                parts.add("NIMA_BASELINE: aesthetic=$aStr/10, technical=$tStr/10")
            }
            val activePrior = getFreshOnlinePrior(nowMs)
            if (activePrior != null) {
                parts.add("SESSION_PRIOR: prev_scene=${activePrior.sceneCategory.name}, prev_hero=${activePrior.heroLabel}")
            }
            val effectiveEv = if (lightingOpt.mode != LowLightBacklightOptimizer.LightingMode.NORMAL) {
                lightingOpt.suggestedEvOffset
            } else {
                hl.suggestedEvOffset
            }
            OfflineVisionBrief(
                topSceneLabel = topSemantic?.label,
                topSceneConfidence = topSemantic?.probability ?: 0f,
                highlightClipRatio = hl.clippedRatio,
                suggestedEvOffset = effectiveEv,
                nimaAesthetic = aes,
                nimaTechnical = tech,
                lightingMode = lightingOpt.mode,
                lightingEvOffset = effectiveEv,
                promptBlock = parts.joinToString(" | ")
            ).also {
                cachedBrief = it
                cachedBriefAtMs = nowMs
            }
        } finally {
            if (inferenceBmp !== bitmap) {
                runCatching { inferenceBmp.recycle() }
            }
        }
    }

    /** Stage B1: Online -> Offline semantic calibration memory (90s TTL). */
    fun recordOnlineCalibration(result: AiFramingResult, nowMs: Long = System.currentTimeMillis()) {
        val hero = result.subject.ifBlank { result.activeAngle.label }
        val zoom = result.activeAngle.zoom.coerceIn(1.0f, 8.0f)
        lastOnlinePrior = OnlineCalibrationPrior(
            sceneCategory = result.sceneCategory,
            heroLabel = hero,
            preferredZoom = zoom,
            timestampMs = nowMs
        )
    }

    fun getFreshOnlinePrior(nowMs: Long = System.currentTimeMillis()): OnlineCalibrationPrior? {
        val p = lastOnlinePrior ?: return null
        return if (nowMs - p.timestampMs <= PRIOR_TTL_MS) p else null
    }

    fun clearPriorForTest() {
        lastOnlinePrior = null
        cachedBrief = null
        cachedBriefAtMs = 0L
    }

    /**
     * Stage B2: Online -> Tracking precision snapper.
     * Blends a slightly loose Online LLM box with the highest-IoU local YOLO11m box (IoU >= 0.42)
     * so KalmanByteTracker + 3D Gyro Lock anchors onto exact physical object edges.
     */
    fun refineBoxWithLocalBoxes(
        onlineBox: AiNormalizedBox,
        localBoxes: List<AiNormalizedBox>
    ): AiNormalizedBox {
        if (localBoxes.isEmpty()) return onlineBox
        var bestBox: AiNormalizedBox? = null
        var bestIoU = 0.42f
        for (lb in localBoxes) {
            val iou = KalmanByteTracker.computeIoU(
                onlineBox.left, onlineBox.top, onlineBox.right, onlineBox.bottom,
                lb.left, lb.top, lb.right, lb.bottom
            )
            if (iou > bestIoU) {
                bestIoU = iou
                bestBox = lb
            }
        }
        val match = bestBox ?: return onlineBox
        // 65% local pixel-accurate YOLO edge + 35% online compositional intent
        val l = (match.left * 0.65f + onlineBox.left * 0.35f).coerceIn(0f, 0.95f)
        val t = (match.top * 0.65f + onlineBox.top * 0.35f).coerceIn(0f, 0.95f)
        val r = (match.right * 0.65f + onlineBox.right * 0.35f).coerceIn(l + 0.05f, 1f)
        val b = (match.bottom * 0.65f + onlineBox.bottom * 0.35f).coerceIn(t + 0.05f, 1f)
        return AiNormalizedBox(top = t, left = l, bottom = b, right = r).clamped()
    }

    /**
     * Offline Fallback Enricher: combines EfficientNet-Lite2 offline semantics + recent Online prior
     * so offline mode stays semantically aligned even when internet drops mid-session.
     */
    fun resolveHybridOfflineCategory(
        baseCategory: SceneCategory,
        offlineTopLabel: String?,
        nowMs: Long = System.currentTimeMillis()
    ): SceneCategory {
        val lbl = offlineTopLabel?.lowercase().orEmpty()
        if (lbl.isNotEmpty()) {
            when {
                lbl.contains("sky") || lbl.contains("cloud") || lbl.contains("balloon") ->
                    return SceneCategory.SKY
                lbl.contains("bridge") || lbl.contains("palace") || lbl.contains("mosque") ||
                    lbl.contains("church") || lbl.contains("castle") || lbl.contains("arch") ||
                    lbl.contains("tower") || lbl.contains("viaduct") || lbl.contains("dome") ||
                    lbl.contains("monastery") || lbl.contains("stupa") || lbl.contains("fountain") ->
                    return SceneCategory.TREE_ARCH
                lbl.contains("seashore") || lbl.contains("lakeside") || lbl.contains("valley") ||
                    lbl.contains("alp") || lbl.contains("cliff") || lbl.contains("volcano") ||
                    lbl.contains("coral") || lbl.contains("sandbar") || lbl.contains("promontory") ||
                    lbl.contains("geyser") || lbl.contains("forest") || lbl.contains("mountain") ->
                    return SceneCategory.LANDSCAPE
                lbl.contains("espresso") || lbl.contains("coffee") || lbl.contains("cup") ||
                    lbl.contains("plate") || lbl.contains("bakery") || lbl.contains("restaurant") ||
                    lbl.contains("pizza") || lbl.contains("burger") || lbl.contains("ice cream") ->
                    return SceneCategory.OBJECT
            }
        }
        val prior = getFreshOnlinePrior(nowMs)
        if (prior != null && baseCategory == SceneCategory.OBJECT) {
            return prior.sceneCategory
        }
        return baseCategory
    }
}
