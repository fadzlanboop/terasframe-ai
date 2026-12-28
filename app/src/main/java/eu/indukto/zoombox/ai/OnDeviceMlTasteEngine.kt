package eu.indukto.zoombox.ai

import android.content.Context
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Locale
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.sqrt

/**
 * TerasFrame v7.0.0 On-Device Self-Learning Machine Learning Engine.
 *
 * Runs 100% locally on-device (zero cloud training, < 0.1 ms per inference):
 * 1. Contextual Online Ridge Regression per scene cluster (subject x lighting) for
 *    personalized Zoom bias & Exposure (EV) bias.
 * 2. Contextual Bandit (UCB-smoothed empirical rewards) for GudoCam Guidelines
 *    (Cross / Center Vertical / 1/3 Vertical / Radial) and AiEmphasisMode.
 * 3. DINOv2 Visual Taste Prototype Bank (up to 48 Positive + 24 Negative 64-dim
 *    L2-normalized embeddings) for visual-similarity scoring and taste recall.
 * 4. Supervised learning from manual user corrections (EV/zoom overrides, GudoCam
 *    zoom confirmation, Emphasis switch, manual "Your Frame" boxes, filter taps).
 */
object OnDeviceMlTasteEngine {

    private const val PREFS_NAME = "terasframe_ml_brain_prefs_v7"
    private const val KEY_ENABLED = "ml_self_learning_enabled"
    private const val KEY_PRESET_ID = "ml_initial_style_preset_id"
    private const val BRAIN_FILENAME = "terasframe_ml_brain_v7.json"
    private const val PRESET_ASSET = "dinov2_style_bank_presets.json"

    const val PRESET_EDITORIAL_NATURAL = "editorial_natural"
    const val PRESET_GOLDEN_CINEMATIC = "golden_cinematic"
    const val PRESET_STREET_MINIMAL = "street_minimal"

    data class StyleBankPresetOption(
        val id: String,
        val labelId: String,
        val labelEn: String,
        val descriptionId: String,
        val descriptionEn: String
    )

    val availablePresets: List<StyleBankPresetOption> = listOf(
        StyleBankPresetOption(
            id = PRESET_EDITORIAL_NATURAL,
            labelId = "Editorial Natural",
            labelEn = "Editorial Natural",
            descriptionId = "Gaya DSLR & iPhone bersih, highlight aman, komposisi seimbang.",
            descriptionEn = "Clean DSLR & iPhone editorial taste, safe highlights, balanced framing."
        ),
        StyleBankPresetOption(
            id = PRESET_GOLDEN_CINEMATIC,
            labelId = "Hangat Senja",
            labelEn = "Golden Cinematic",
            descriptionId = "Nuansa golden hour hangat, framing lebih rapat, proteksi langit kuat.",
            descriptionEn = "Warm golden-hour aesthetic, tighter compression, strong sky protection."
        ),
        StyleBankPresetOption(
            id = PRESET_STREET_MINIMAL,
            labelId = "Street & Arsitektur",
            labelEn = "Street & Architecture",
            descriptionId = "Simetri tegas, leading lines, kontras bersih untuk gedung, poster & jalanan.",
            descriptionEn = "Crisp symmetry, leading lines, bold contrast for architecture, posters & street."
        )
    )

    private const val MAX_POS_PROTOTYPES = 48
    private const val MAX_NEG_PROTOTYPES = 24
    private const val EMBED_DIM = 64
    private const val RIDGE_LAMBDA = 0.04f

    data class SceneWeights(
        var samples: Int = 0,
        var zoomBias: Float = 0f,
        var evBias: Float = 0f,
        val guidelineWins: MutableMap<String, Float> = mutableMapOf(),
        val guidelineTrials: MutableMap<String, Float> = mutableMapOf(),
        val emphasisWins: MutableMap<String, Float> = mutableMapOf(),
        val lookWins: MutableMap<String, Float> = mutableMapOf(),
        val compositionWins: MutableMap<String, Float> = mutableMapOf(),
        val compositionTrials: MutableMap<String, Float> = mutableMapOf()
    )

    data class VisualPrototype(
        val embedding: FloatArray,
        val sceneKey: String,
        val zoom: Float,
        val ev: Float,
        val guideline: String,
        val emphasis: String,
        val lookId: String,
        val timestampMs: Long
    )

    data class MlBrainSnapshot(
        val enabled: Boolean = true,
        val totalSamples: Int = 0,
        val manualCorrections: Int = 0,
        val positivePrototypes: Int = 0,
        val negativePrototypes: Int = 0,
        val learnedScenes: Int = 0,
        val level: Int = 1,
        val levelProgress: Float = 0f,
        val favoriteGuideline: GudoGuidelineType? = null,
        val favoriteEmphasis: AiEmphasisMode? = null,
        val avgZoomBias: Float = 0f,
        val avgEvBias: Float = 0f,
        val activePresetId: String = PRESET_EDITORIAL_NATURAL,
        val activePresetLabelId: String = "Editorial Natural",
        val activePresetLabelEn: String = "Editorial Natural",
        val seededPresetScenes: Int = 0
    )

    private val _snapshot = MutableStateFlow(MlBrainSnapshot())
    val snapshot: StateFlow<MlBrainSnapshot> = _snapshot.asStateFlow()

    @Volatile private var loaded = false
    @Volatile private var enabledFlag = true
    @Volatile private var activePresetId: String = PRESET_EDITORIAL_NATURAL
    private var seededPresetScenesCount = 0
    private var totalSamples = 0
    private var manualCorrections = 0
    private val sceneMap = LinkedHashMap<String, SceneWeights>()
    private val posPrototypes = ArrayList<VisualPrototype>()
    private val negPrototypes = ArrayList<VisualPrototype>()

    // v7.6.0: Online-learned lighting/color preference weights & indoor subject biases
    private var learnedWColor = 0.32f
    private var learnedWWarm = 0.28f
    private var learnedWSparkle = 0.22f
    private var learnedWContrast = 0.18f
    private var learnedElectronicsBias = 0f
    private var learnedCafeBias = 0f

    fun isEnabled(context: Context?): Boolean {
        if (context == null) return enabledFlag
        ensureLoaded(context)
        return enabledFlag
    }

    @Synchronized
    fun setEnabled(context: Context, enabled: Boolean) {
        ensureLoaded(context)
        enabledFlag = enabled
        runCatching {
            context.applicationContext
                .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putBoolean(KEY_ENABLED, enabled)
                .apply()
        }
        emitSnapshotLocked()
    }

    @Synchronized
    fun refreshSnapshot(context: Context) {
        ensureLoaded(context)
        emitSnapshotLocked()
    }

    /**
     * v8.7.1: Switches the Pre-Seeded Initial Style Bank preset (Editorial Natural / Golden Cinematic / Street & Architecture).
     * Refreshes baseline scene priors & aesthetic weights without erasing the user's real DINOv2 prototypes or captured samples.
     */
    @Synchronized
    fun selectInitialPreset(context: Context, presetId: String) {
        ensureLoaded(context)
        val validId = availablePresets.firstOrNull { it.id == presetId }?.id ?: PRESET_EDITORIAL_NATURAL
        activePresetId = validId
        val appCtx = context.applicationContext
        runCatching {
            appCtx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putString(KEY_PRESET_ID, validId)
                .apply()
        }
        seedPresetBaselineLocked(
            context = appCtx,
            presetId = validId,
            overwriteExistingScenes = (totalSamples < 4),
            applyAesWeights = (totalSamples < 6)
        )
        persistLocked(appCtx)
        emitSnapshotLocked()
    }

    fun deriveSceneKey(
        category: SceneCategory,
        suggestedEv: Float = 0f,
        lightingNote: String = "",
        orientationSnapDeg: Int = 0
    ): String {
        val subj = when (category) {
            SceneCategory.PORTRAIT -> "person"
            SceneCategory.LANDSCAPE, SceneCategory.SKY, SceneCategory.TREE_ARCH -> "scene"
            else -> "object"
        }
        val low = lightingNote.lowercase(Locale.US)
        val light = when {
            low.contains("night") || low.contains("malam") || low.contains("gelap") ||
                low.contains("low-light") || suggestedEv >= 0.45f -> "night"
            low.contains("sky") || low.contains("langit") || low.contains("outdoor") ||
                low.contains("terang") || suggestedEv <= -0.35f -> "bright"
            else -> "indoor"
        }
        val orient = if (abs(orientationSnapDeg) == 90) "land" else "port"
        return "${subj}_${light}_${orient}"
    }

    /**
     * Online Stochastic Ridge Regression + Contextual Bandit + DINOv2 Positive Prototype update
     * when the user accepts/locks/captures an AI-guided shot.
     */
    @Synchronized
    fun recordShotAccepted(
        context: Context?,
        result: AiFramingResult,
        actualZoom: Float,
        actualEv: Float,
        emphasisMode: AiEmphasisMode,
        embedding: FloatArray? = null,
        weight: Float = 1.0f,
        lightProfile: HeroSubjectRanker.LightAestheticProfile? = HeroSubjectRanker.lastHeroLightProfile
    ) {
        if (context == null) return
        ensureLoaded(context)
        if (!enabledFlag) return

        val sceneKey = deriveSceneKey(result.sceneCategory, result.suggestedEv, result.lightingNote, result.orientationSnapDeg)
        val sw = sceneMap.getOrPut(sceneKey) { SceneWeights() }
        val zoomDelta = (actualZoom - result.suggestedZoom).coerceIn(-1.5f, 1.5f)
        val evDelta = (actualEv - result.suggestedEv).coerceIn(-1.2f, 1.2f)

        updateSceneRegressionLocked(sw, zoomDelta, evDelta, weight)
        recordBanditOutcomeLocked(sw, result.guidelineType.name, emphasisMode.name, result.recommendedLookId, reward = weight)
        recordCompositionOutcomeLocked(sw, result.rule.name, reward = weight)
        updateAestheticAndSubjectWeightsLocked(result.subject, lightProfile, positive = true, weight = weight)

        totalSamples++
        if (embedding != null && embedding.size == EMBED_DIM) {
            addPrototypeLocked(
                target = posPrototypes,
                maxSize = MAX_POS_PROTOTYPES,
                proto = VisualPrototype(
                    embedding = embedding.copyOf(),
                    sceneKey = sceneKey,
                    zoom = actualZoom.coerceIn(1.0f, 6.0f),
                    ev = actualEv.coerceIn(-2.0f, 2.0f),
                    guideline = result.guidelineType.name,
                    emphasis = emphasisMode.name,
                    lookId = result.recommendedLookId,
                    timestampMs = System.currentTimeMillis()
                )
            )
        }
        persistLocked(context)
        emitSnapshotLocked()
    }

    /**
     * Supervised Teacher Update when user manually adjusts Zoom/EV or confirms GudoCam Zoom pill.
     */
    @Synchronized
    fun recordManualZoomOrEvCorrection(
        context: Context?,
        result: AiFramingResult?,
        userZoom: Float?,
        userEv: Float?,
        emphasisMode: AiEmphasisMode,
        embedding: FloatArray? = null
    ) {
        if (context == null || result == null) return
        ensureLoaded(context)
        if (!enabledFlag) return

        val sceneKey = deriveSceneKey(result.sceneCategory, result.suggestedEv, result.lightingNote, result.orientationSnapDeg)
        val sw = sceneMap.getOrPut(sceneKey) { SceneWeights() }
        val zoomDelta = if (userZoom != null) (userZoom - result.suggestedZoom).coerceIn(-1.5f, 1.5f) else 0f
        val evDelta = if (userEv != null) (userEv - result.suggestedEv).coerceIn(-1.2f, 1.2f) else 0f

        updateSceneRegressionLocked(sw, zoomDelta, evDelta, weight = 1.45f)
        recordBanditOutcomeLocked(sw, result.guidelineType.name, emphasisMode.name, result.recommendedLookId, reward = 1.2f)

        totalSamples++
        manualCorrections++
        if (embedding != null && embedding.size == EMBED_DIM) {
            addPrototypeLocked(
                target = posPrototypes,
                maxSize = MAX_POS_PROTOTYPES,
                proto = VisualPrototype(
                    embedding = embedding.copyOf(),
                    sceneKey = sceneKey,
                    zoom = (userZoom ?: result.suggestedZoom).coerceIn(1.0f, 6.0f),
                    ev = (userEv ?: result.suggestedEv).coerceIn(-2.0f, 2.0f),
                    guideline = result.guidelineType.name,
                    emphasis = emphasisMode.name,
                    lookId = result.recommendedLookId,
                    timestampMs = System.currentTimeMillis()
                )
            )
        }
        persistLocked(context)
        emitSnapshotLocked()
    }

    /** Supervised update when user manually picks a composition angle (Center / Rule of Thirds / Low Sky / etc.). */
    @Synchronized
    fun recordCompositionRuleSelection(
        context: Context?,
        result: AiFramingResult?,
        chosenRule: CompositionRule
    ) {
        if (context == null || result == null) return
        ensureLoaded(context)
        if (!enabledFlag) return
        val sceneKey = deriveSceneKey(result.sceneCategory, result.suggestedEv, result.lightingNote, result.orientationSnapDeg)
        val sw = sceneMap.getOrPut(sceneKey) { SceneWeights() }
        recordCompositionOutcomeLocked(sw, chosenRule.name, reward = 1.4f)
        sw.samples++
        totalSamples++
        manualCorrections++
        persistLocked(context)
        emitSnapshotLocked()
    }

    /** Returns the user's ML-learned lighting/color weights and indoor subject biases for HeroSubjectRanker. */
    @Synchronized
    fun getLearnedRankerWeights(context: Context?): HeroSubjectRanker.LearnedRankerWeights {
        if (context == null) return HeroSubjectRanker.LearnedRankerWeights()
        ensureLoaded(context)
        if (!enabledFlag || (totalSamples < 2 && seededPresetScenesCount == 0)) return HeroSubjectRanker.LearnedRankerWeights()
        return HeroSubjectRanker.LearnedRankerWeights(
            wColor = learnedWColor,
            wWarm = learnedWWarm,
            wSparkle = learnedWSparkle,
            wContrast = learnedWContrast,
            electronicsBias = learnedElectronicsBias,
            cafeBias = learnedCafeBias
        )
    }

    /** Supervised update when user taps right-edge Person / AUTO / Background emphasis selector. */
    @Synchronized
    fun recordEmphasisSelection(
        context: Context?,
        result: AiFramingResult?,
        emphasisMode: AiEmphasisMode
    ) {
        if (context == null) return
        ensureLoaded(context)
        if (!enabledFlag) return
        val sceneKey = if (result != null) {
            deriveSceneKey(result.sceneCategory, result.suggestedEv, result.lightingNote, result.orientationSnapDeg)
        } else {
            "object_indoor"
        }
        val sw = sceneMap.getOrPut(sceneKey) { SceneWeights() }
        sw.emphasisWins[emphasisMode.name] = (sw.emphasisWins[emphasisMode.name] ?: 0f) + 1.3f
        sw.samples++
        totalSamples++
        manualCorrections++
        persistLocked(context)
        emitSnapshotLocked()
    }

    /** Supervised update when user draws a custom "Your Frame" manual box. */
    @Synchronized
    fun recordManualBoxDrawn(
        context: Context?,
        result: AiFramingResult,
        emphasisMode: AiEmphasisMode,
        embedding: FloatArray? = null
    ) {
        if (context == null) return
        ensureLoaded(context)
        if (!enabledFlag) return
        val sceneKey = deriveSceneKey(result.sceneCategory, result.suggestedEv, result.lightingNote, result.orientationSnapDeg)
        val sw = sceneMap.getOrPut(sceneKey) { SceneWeights() }
        recordBanditOutcomeLocked(sw, result.guidelineType.name, emphasisMode.name, result.recommendedLookId, reward = 1.35f)
        recordCompositionOutcomeLocked(sw, result.rule.name, reward = 1.25f)
        updateAestheticAndSubjectWeightsLocked(result.subject, HeroSubjectRanker.lastHeroLightProfile, positive = true, weight = 1.2f)
        sw.samples++
        totalSamples++
        manualCorrections++
        if (embedding != null && embedding.size == EMBED_DIM) {
            addPrototypeLocked(
                target = posPrototypes,
                maxSize = MAX_POS_PROTOTYPES,
                proto = VisualPrototype(
                    embedding = embedding.copyOf(),
                    sceneKey = sceneKey,
                    zoom = result.suggestedZoom.coerceIn(1.0f, 6.0f),
                    ev = result.suggestedEv.coerceIn(-2.0f, 2.0f),
                    guideline = result.guidelineType.name,
                    emphasis = emphasisMode.name,
                    lookId = result.recommendedLookId,
                    timestampMs = System.currentTimeMillis()
                )
            )
        }
        persistLocked(context)
        emitSnapshotLocked()
    }

    /** Supervised feedback when user applies or undoes an AI-recommended color filter look. */
    @Synchronized
    fun recordFilterChoice(
        context: Context?,
        result: AiFramingResult?,
        lookId: String,
        accepted: Boolean
    ) {
        if (context == null || lookId.isBlank()) return
        ensureLoaded(context)
        if (!enabledFlag) return
        val sceneKey = if (result != null) {
            deriveSceneKey(result.sceneCategory, result.suggestedEv, result.lightingNote, result.orientationSnapDeg)
        } else {
            "object_indoor"
        }
        val sw = sceneMap.getOrPut(sceneKey) { SceneWeights() }
        val prev = sw.lookWins[lookId] ?: 0f
        sw.lookWins[lookId] = (prev + if (accepted) 1.2f else -0.8f).coerceIn(-5f, 30f)
        if (accepted) {
            totalSamples++
            manualCorrections++
        }
        persistLocked(context)
        emitSnapshotLocked()
    }

    /** Negative bandit & DINOv2 prototype feedback on quick dismiss (< 6s without locking). */
    @Synchronized
    fun recordDismissNegative(
        context: Context?,
        result: AiFramingResult,
        shownDurationMs: Long,
        didLockOrCapture: Boolean,
        embedding: FloatArray? = null
    ) {
        if (context == null || didLockOrCapture || shownDurationMs > 6_500L) return
        ensureLoaded(context)
        if (!enabledFlag) return

        val sceneKey = deriveSceneKey(result.sceneCategory, result.suggestedEv, result.lightingNote, result.orientationSnapDeg)
        val sw = sceneMap.getOrPut(sceneKey) { SceneWeights() }
        val gKey = result.guidelineType.name
        sw.guidelineTrials[gKey] = (sw.guidelineTrials[gKey] ?: 0f) + 1.0f
        sw.guidelineWins[gKey] = max(0f, (sw.guidelineWins[gKey] ?: 0f) - 0.35f)
        val cKey = result.rule.name
        sw.compositionTrials[cKey] = (sw.compositionTrials[cKey] ?: 0f) + 1.0f
        sw.compositionWins[cKey] = max(0f, (sw.compositionWins[cKey] ?: 0f) - 0.40f)
        updateAestheticAndSubjectWeightsLocked(result.subject, HeroSubjectRanker.lastHeroLightProfile, positive = false, weight = 0.85f)

        if (embedding != null && embedding.size == EMBED_DIM) {
            addPrototypeLocked(
                target = negPrototypes,
                maxSize = MAX_NEG_PROTOTYPES,
                proto = VisualPrototype(
                    embedding = embedding.copyOf(),
                    sceneKey = sceneKey,
                    zoom = result.suggestedZoom,
                    ev = result.suggestedEv,
                    guideline = gKey,
                    emphasis = AiEmphasisMode.AUTO.name,
                    lookId = result.recommendedLookId,
                    timestampMs = System.currentTimeMillis()
                )
            )
        }
        persistLocked(context)
        emitSnapshotLocked()
    }

    /**
     * DINOv2 Visual Taste Multiplier [0.78..1.26] for offline candidate ranking.
     * Boosts candidate boxes visually similar to user's favorite shots and dampens rejected ones.
     */
    @Synchronized
    fun scoreCandidateEmbedding(context: Context?, candidateEmbedding: FloatArray?): Float {
        if (context == null || candidateEmbedding == null || candidateEmbedding.size != EMBED_DIM) return 1.0f
        ensureLoaded(context)
        if (!enabledFlag || (posPrototypes.isEmpty() && negPrototypes.isEmpty())) return 1.0f

        var bestPos = 0f
        for (p in posPrototypes) {
            val sim = cosineSim(candidateEmbedding, p.embedding)
            if (sim > bestPos) bestPos = sim
        }
        var bestNeg = 0f
        for (n in negPrototypes) {
            val sim = cosineSim(candidateEmbedding, n.embedding)
            if (sim > bestNeg) bestNeg = sim
        }
        val posBoost = if (bestPos > 0.62f) ((bestPos - 0.62f) * 0.68f).coerceIn(0f, 0.26f) else 0f
        val negPenalty = if (bestNeg > 0.66f) ((bestNeg - 0.66f) * 0.65f).coerceIn(0f, 0.22f) else 0f
        return (1.0f + posBoost - negPenalty).coerceIn(0.78f, 1.26f)
    }

    /**
     * Applies learned per-scene Online Regression (zoom/EV bias), Contextual Bandit
     * (GudoCam guideline preference), and DINOv2 nearest-taste prototype to an [AiFramingResult].
     */
    @Synchronized
    fun applyLearnedAdjustments(
        context: Context?,
        result: AiFramingResult,
        sceneEmbedding: FloatArray? = null
    ): AiFramingResult {
        if (context == null || result.subjects.isEmpty()) return result
        ensureLoaded(context)
        if (!enabledFlag || (totalSamples < 2 && seededPresetScenesCount == 0)) return result

        val sceneKey = deriveSceneKey(result.sceneCategory, result.suggestedEv, result.lightingNote, result.orientationSnapDeg)
        val sw = sceneMap[sceneKey]

        // 1. Contextual Online Regression bias (scaled smoothly by confidence)
        var zoomShift = 0f
        var evShift = 0f
        if (sw != null && sw.samples >= 2) {
            val conf = (sw.samples / 8f).coerceIn(0.25f, 1.0f)
            zoomShift += sw.zoomBias * conf
            evShift += sw.evBias * conf
        }

        // 2. DINOv2 Visual Taste Prototype recall (when current scene visually matches a saved shot)
        var matchedProto: VisualPrototype? = null
        var bestSim = 0f
        if (sceneEmbedding != null && sceneEmbedding.size == EMBED_DIM && posPrototypes.isNotEmpty()) {
            for (p in posPrototypes) {
                val sim = cosineSim(sceneEmbedding, p.embedding)
                if (sim > bestSim) {
                    bestSim = sim
                    matchedProto = p
                }
            }
            if (matchedProto != null && bestSim >= 0.74f) {
                val blend = ((bestSim - 0.74f) / 0.26f).coerceIn(0.15f, 0.45f)
                zoomShift += (matchedProto.zoom - result.suggestedZoom) * blend * 0.5f
                evShift += (matchedProto.ev - result.suggestedEv) * blend * 0.5f
            }
        }

        // 3. Contextual Bandit GudoCam Guideline selection (only overrides if user has strong learned preference)
        var learnedGuideline = result.guidelineType
        if (sw != null && sw.samples >= 3) {
            val bestBandit = pickBestGuidelineLocked(sw)
            if (bestBandit != null) {
                learnedGuideline = bestBandit
            }
        } else if (matchedProto != null && bestSim >= 0.82f) {
            runCatching { GudoGuidelineType.valueOf(matchedProto.guideline) }.getOrNull()?.let {
                learnedGuideline = it
            }
        }

        // 4. Contextual Bandit CompositionRule preference (v7.6.0: promotes preferred angle per scene)
        val preferredRule = if (sw != null && sw.samples >= 3) pickBestCompositionRuleLocked(sw) else null

        val adjustedEv = (result.suggestedEv + evShift).coerceIn(-1.5f, 1.5f)
        val updatedSubjects = result.subjects.mapIndexed { idx, subj ->
            if (idx != result.selectedSubjectIndex) {
                subj
            } else {
                val zoomedAngles = if (abs(zoomShift) >= 0.06f) {
                    subj.angles.map { ang -> ang.copy(zoom = (ang.zoom + zoomShift).coerceIn(1.0f, 6.0f)) }
                } else {
                    subj.angles
                }
                val orderedAngles = if (preferredRule != null && zoomedAngles.size > 1) {
                    val matchIdx = zoomedAngles.indexOfFirst { it.rule == preferredRule }
                    if (matchIdx > 0) {
                        val reordered = ArrayList<AiAngleOption>(zoomedAngles.size)
                        reordered.add(zoomedAngles[matchIdx])
                        zoomedAngles.forEachIndexed { aIdx, a -> if (aIdx != matchIdx) reordered.add(a) }
                        reordered
                    } else zoomedAngles
                } else zoomedAngles
                subj.copy(angles = orderedAngles)
            }
        }

        // 5. v8.7.1: Taste-bank LUT look recall when current result is still neutral ("normal")
        var learnedLookId = result.recommendedLookId
        if (learnedLookId.isBlank() || learnedLookId == "normal") {
            if (matchedProto != null && bestSim >= 0.78f && matchedProto.lookId.isNotBlank() && matchedProto.lookId != "normal") {
                learnedLookId = matchedProto.lookId
            } else if (sw != null) {
                val topLook = sw.lookWins.maxByOrNull { it.value }
                if (topLook != null && topLook.value >= 2.0f && topLook.key.isNotBlank() && topLook.key != "normal") {
                    learnedLookId = topLook.key
                }
            }
        }

        return result.copy(
            subjects = updatedSubjects,
            suggestedEv = adjustedEv,
            guidelineType = learnedGuideline,
            recommendedLookId = learnedLookId
        )
    }

    /**
     * Compact ML taste summary injected into Online REST & SmolVLM2 prompts.
     */
    @Synchronized
    fun buildMlPromptHint(context: Context?, sceneKey: String? = null): String {
        if (context == null) return ""
        ensureLoaded(context)
        if (!enabledFlag || (totalSamples < 2 && seededPresetScenesCount == 0)) return ""

        val snap = computeSnapshotLocked()
        val parts = ArrayList<String>(4)
        snap.favoriteGuideline?.let { parts.add("fav_guideline=${it.name}") }
        snap.favoriteEmphasis?.let { parts.add("fav_emphasis=${it.name}") }
        if (abs(snap.avgZoomBias) >= 0.08f) {
            parts.add(String.format(Locale.US, "zoom_bias=%+.2fx", snap.avgZoomBias))
        }
        if (abs(snap.avgEvBias) >= 0.08f) {
            parts.add(String.format(Locale.US, "ev_bias=%+.2fEV", snap.avgEvBias))
        }
        if (sceneKey != null) {
            sceneMap[sceneKey]?.let { sw ->
                if (sw.samples >= 2) {
                    val bestComp = pickBestCompositionRuleLocked(sw)?.name
                    val compPart = if (bestComp != null) ",comp=$bestComp" else ""
                    parts.add(String.format(Locale.US, "scene(%s):z=%+.2f,ev=%+.2f%s", sceneKey, sw.zoomBias, sw.evBias, compPart))
                }
            }
        }
        val topLight = listOf(
            "vibrant" to learnedWColor,
            "warm_glow" to learnedWWarm,
            "sparkle" to learnedWSparkle,
            "dramatic_contrast" to learnedWContrast
        ).maxByOrNull { it.second }
        if (topLight != null && topLight.second >= 0.30f) {
            parts.add("light_taste=${topLight.first}")
        }
        if (abs(learnedElectronicsBias) >= 0.06f) {
            parts.add(if (learnedElectronicsBias > 0f) "likes_styled_electronics" else "avoids_plain_electronics")
        }
        parts.add(0, "preset=${activePresetId}")
        if (parts.isEmpty()) return ""
        return "ON_DEVICE_ML_TASTE(L${snap.level},n=$totalSamples,dino=${posPrototypes.size},seeded=$seededPresetScenesCount): ${parts.joinToString(", ")}."
    }

    /**
     * v8.4.7 DINOv2 Visual RAG Reference Photo Importer:
     * Lets the user import 1..20 favorite aesthetic photos (Pinterest/Instagram/gallery) so TerasFrame
     * extracts real on-device DINOv2 ViT-S/14 embeddings + light/warmth/framing profiles immediately
     * without waiting weeks to learn from scratch.
     */
    fun importReferencePhotos(context: Context?, uris: List<android.net.Uri>): Int {
        if (context == null || uris.isEmpty()) return 0
        val appCtx = context.applicationContext
        var imported = 0
        for (uri in uris.take(20)) {
            var bmp: android.graphics.Bitmap? = null
            try {
                val bounds = android.graphics.BitmapFactory.Options().apply { inJustDecodeBounds = true }
                appCtx.contentResolver.openInputStream(uri)?.use {
                    android.graphics.BitmapFactory.decodeStream(it, null, bounds)
                }
                val maxSrc = maxOf(bounds.outWidth, bounds.outHeight).coerceAtLeast(1)
                var sample = 1
                while (maxSrc / (sample * 2) >= 480) sample *= 2
                val opts = android.graphics.BitmapFactory.Options().apply {
                    inSampleSize = sample
                    inPreferredConfig = android.graphics.Bitmap.Config.ARGB_8888
                }
                bmp = appCtx.contentResolver.openInputStream(uri)?.use {
                    android.graphics.BitmapFactory.decodeStream(it, null, opts)
                }
                val validBmp = bmp ?: continue
                DINOv2SemanticEngine.extractPatchGrid(appCtx, validBmp)
                val emb = DINOv2SemanticEngine.getRecentSceneEmbedding(maxAgeMs = 15_000L)
                val lightProf = runCatching {
                    HeroSubjectRanker.estimateBoxLightAndAesthetic(
                        validBmp,
                        AiNormalizedBox(0.06f, 0.06f, 0.94f, 0.94f)
                    )
                }.getOrNull()
                val inferredLook = when {
                    (lightProf?.warmGlowRatio ?: 0f) >= 0.22f -> "senja_iphone"
                    (lightProf?.directionalContrast ?: 0f) >= 0.55f -> "iphone17_rich_contrast"
                    else -> "iphone17_neutral_clean"
                }
                val inferredEv = when {
                    (lightProf?.highlightSparkle ?: 0f) >= 0.55f -> -0.3f
                    else -> 0.0f
                }
                val inferredGuideline = if (validBmp.height >= validBmp.width) {
                    GudoGuidelineType.ONE_THIRD_VERTICAL.name
                } else {
                    GudoGuidelineType.CROSS.name
                }
                synchronized(this) {
                    ensureLoaded(appCtx)
                    val sw = sceneMap.getOrPut("REF_STYLE") { SceneWeights() }
                    recordBanditOutcomeLocked(sw, inferredGuideline, AiEmphasisMode.AUTO.name, inferredLook, reward = 1.6f)
                    recordCompositionOutcomeLocked(sw, CompositionRule.RULE_OF_THIRDS.name, reward = 1.4f)
                    updateAestheticAndSubjectWeightsLocked("Reference", lightProf, positive = true, weight = 1.6f)
                    totalSamples++
                    if (emb != null && emb.size == EMBED_DIM) {
                        addPrototypeLocked(
                            target = posPrototypes,
                            maxSize = MAX_POS_PROTOTYPES,
                            proto = VisualPrototype(
                                embedding = emb.copyOf(),
                                sceneKey = "REF_STYLE",
                                zoom = 1.6f,
                                ev = inferredEv,
                                guideline = inferredGuideline,
                                emphasis = AiEmphasisMode.AUTO.name,
                                lookId = inferredLook,
                                timestampMs = System.currentTimeMillis()
                            )
                        )
                    }
                    persistLocked(appCtx)
                    emitSnapshotLocked()
                }
                imported++
            } catch (_: Throwable) {
                // Skip unreadable URI gracefully
            } finally {
                runCatching { if (bmp != null && !bmp.isRecycled) bmp.recycle() }
            }
        }
        return imported
    }

    @Synchronized
    fun reset(context: Context) {
        ensureLoaded(context)
        totalSamples = 0
        manualCorrections = 0
        sceneMap.clear()
        posPrototypes.clear()
        negPrototypes.clear()
        learnedWColor = 0.32f
        learnedWWarm = 0.28f
        learnedWSparkle = 0.22f
        learnedWContrast = 0.18f
        learnedElectronicsBias = 0f
        learnedCafeBias = 0f
        seededPresetScenesCount = 0
        runCatching {
            val f = File(context.applicationContext.filesDir, BRAIN_FILENAME)
            if (f.exists()) f.delete()
        }
        seedPresetBaselineLocked(
            context = context.applicationContext,
            presetId = activePresetId,
            overwriteExistingScenes = true,
            applyAesWeights = true
        )
        emitSnapshotLocked()
    }

    private fun updateSceneRegressionLocked(sw: SceneWeights, zoomDelta: Float, evDelta: Float, weight: Float) {
        sw.samples++
        val lr = (0.24f / (1f + 0.08f * sw.samples)) * weight
        // Online Ridge-Regularized Gradient Step: w <- (1 - lr * lambda) * w + lr * target
        val decay = (1f - lr * RIDGE_LAMBDA).coerceIn(0.85f, 1.0f)
        sw.zoomBias = (sw.zoomBias * decay + lr * zoomDelta).coerceIn(-0.85f, 1.20f)
        sw.evBias = (sw.evBias * decay + lr * evDelta).coerceIn(-0.80f, 0.80f)
    }

    private fun recordBanditOutcomeLocked(
        sw: SceneWeights,
        guidelineName: String,
        emphasisName: String,
        lookId: String,
        reward: Float
    ) {
        sw.guidelineTrials[guidelineName] = (sw.guidelineTrials[guidelineName] ?: 0f) + 1f
        sw.guidelineWins[guidelineName] = (sw.guidelineWins[guidelineName] ?: 0f) + reward
        sw.emphasisWins[emphasisName] = (sw.emphasisWins[emphasisName] ?: 0f) + reward
        if (lookId.isNotBlank() && lookId != "normal") {
            sw.lookWins[lookId] = (sw.lookWins[lookId] ?: 0f) + reward
        }
    }

    private fun recordCompositionOutcomeLocked(sw: SceneWeights, ruleName: String, reward: Float) {
        sw.compositionTrials[ruleName] = (sw.compositionTrials[ruleName] ?: 0f) + 1f
        sw.compositionWins[ruleName] = (sw.compositionWins[ruleName] ?: 0f) + reward
    }

    private fun pickBestCompositionRuleLocked(sw: SceneWeights): CompositionRule? {
        val totalTrials = sw.compositionTrials.values.sum()
        if (totalTrials < 3f) return null
        var bestKey: String? = null
        var bestUcb = -1f
        var bestTrials = 0f
        for ((k, trials) in sw.compositionTrials) {
            if (trials < 1.5f) continue
            val wins = sw.compositionWins[k] ?: 0f
            val mean = wins / trials
            val bonus = sqrt(0.35f * ln((totalTrials + 1f).toDouble()).toFloat() / trials)
            val score = mean + bonus
            if (score > bestUcb) {
                bestUcb = score
                bestKey = k
                bestTrials = trials
            }
        }
        if (bestKey == null || bestTrials < 2f) return null
        return runCatching { CompositionRule.valueOf(bestKey) }.getOrNull()
    }

    private fun updateAestheticAndSubjectWeightsLocked(
        subjectLabel: String,
        lightProfile: HeroSubjectRanker.LightAestheticProfile?,
        positive: Boolean,
        weight: Float
    ) {
        val sign = if (positive) 1f else -1f
        val step = (0.025f * weight).coerceIn(0.01f, 0.05f)
        if (lightProfile != null) {
            // Online normalized ridge step toward features present in accepted shots (away from dismissed ones)
            val decay = 0.985f
            learnedWColor = (learnedWColor * decay + sign * step * (lightProfile.colorVibrancy - 0.30f)).coerceIn(0.14f, 0.50f)
            learnedWWarm = (learnedWWarm * decay + sign * step * (lightProfile.warmGlowRatio - 0.25f)).coerceIn(0.12f, 0.48f)
            learnedWSparkle = (learnedWSparkle * decay + sign * step * (lightProfile.highlightSparkle - 0.20f)).coerceIn(0.08f, 0.40f)
            learnedWContrast = (learnedWContrast * decay + sign * step * (lightProfile.directionalContrast - 0.30f)).coerceIn(0.08f, 0.36f)
            val sum = learnedWColor + learnedWWarm + learnedWSparkle + learnedWContrast
            if (sum > 0.01f) {
                learnedWColor /= sum
                learnedWWarm /= sum
                learnedWSparkle /= sum
                learnedWContrast /= sum
            }
        }
        if (HeroSubjectRanker.isElectronicLabel(subjectLabel)) {
            learnedElectronicsBias = (learnedElectronicsBias * 0.96f + sign * 0.045f * weight).coerceIn(-0.22f, 0.22f)
        }
        if (HeroSubjectRanker.isCafeLifestyleLabel(subjectLabel)) {
            learnedCafeBias = (learnedCafeBias * 0.96f + sign * 0.035f * weight).coerceIn(-0.10f, 0.18f)
        }
    }

    private fun pickBestGuidelineLocked(sw: SceneWeights): GudoGuidelineType? {
        val totalTrials = sw.guidelineTrials.values.sum()
        if (totalTrials < 3f) return null
        var bestKey: String? = null
        var bestUcb = -1f
        var bestTrials = 0f
        for ((k, trials) in sw.guidelineTrials) {
            if (trials < 1.5f) continue
            val wins = sw.guidelineWins[k] ?: 0f
            val mean = wins / trials
            val bonus = sqrt(0.35f * ln((totalTrials + 1f).toDouble()).toFloat() / trials)
            val score = mean + bonus
            if (score > bestUcb) {
                bestUcb = score
                bestKey = k
                bestTrials = trials
            }
        }
        if (bestKey == null || bestTrials < 2f) return null
        return runCatching { GudoGuidelineType.valueOf(bestKey) }.getOrNull()
    }

    private fun addPrototypeLocked(
        target: ArrayList<VisualPrototype>,
        maxSize: Int,
        proto: VisualPrototype
    ) {
        // Deduplicate near-identical prototypes (cosine > 0.96) by replacing with newer preference
        val dupIdx = target.indexOfFirst { cosineSim(it.embedding, proto.embedding) > 0.96f }
        if (dupIdx >= 0) {
            target[dupIdx] = proto
            return
        }
        target.add(proto)
        while (target.size > maxSize) {
            target.removeAt(0)
        }
    }

    private fun cosineSim(a: FloatArray, b: FloatArray): Float {
        if (a.size != b.size || a.isEmpty()) return 0f
        var dot = 0f
        for (i in a.indices) dot += a[i] * b[i]
        return dot.coerceIn(-1f, 1f)
    }

    private fun computeSnapshotLocked(): MlBrainSnapshot {
        val xp = totalSamples + manualCorrections + posPrototypes.size
        val (lvl, prog) = when {
            xp < 8 -> 1 to (xp / 8f)
            xp < 24 -> 2 to ((xp - 8) / 16f)
            xp < 56 -> 3 to ((xp - 24) / 32f)
            xp < 110 -> 4 to ((xp - 56) / 54f)
            else -> 5 to 1f
        }
        val gTotals = HashMap<String, Float>()
        val eTotals = HashMap<String, Float>()
        var zSum = 0f
        var eSum = 0f
        var wSum = 0
        for (sw in sceneMap.values) {
            zSum += sw.zoomBias * sw.samples
            eSum += sw.evBias * sw.samples
            wSum += sw.samples
            for ((k, v) in sw.guidelineWins) gTotals[k] = (gTotals[k] ?: 0f) + v
            for ((k, v) in sw.emphasisWins) eTotals[k] = (eTotals[k] ?: 0f) + v
        }
        val favG = gTotals.maxByOrNull { it.value }?.takeIf { it.value >= 1.5f }?.key
            ?.let { runCatching { GudoGuidelineType.valueOf(it) }.getOrNull() }
        val favE = eTotals.maxByOrNull { it.value }?.takeIf { it.value >= 1.5f }?.key
            ?.let { runCatching { AiEmphasisMode.valueOf(it) }.getOrNull() }

        return MlBrainSnapshot(
            enabled = enabledFlag,
            totalSamples = totalSamples,
            manualCorrections = manualCorrections,
            positivePrototypes = posPrototypes.size,
            negativePrototypes = negPrototypes.size,
            learnedScenes = sceneMap.size,
            level = lvl,
            levelProgress = prog.coerceIn(0f, 1f),
            favoriteGuideline = favG,
            favoriteEmphasis = favE,
            avgZoomBias = if (wSum > 0) zSum / wSum else 0f,
            avgEvBias = if (wSum > 0) eSum / wSum else 0f,
            activePresetId = activePresetId,
            activePresetLabelId = availablePresets.firstOrNull { it.id == activePresetId }?.labelId ?: "Editorial Natural",
            activePresetLabelEn = availablePresets.firstOrNull { it.id == activePresetId }?.labelEn ?: "Editorial Natural",
            seededPresetScenes = seededPresetScenesCount
        )
    }

    private fun emitSnapshotLocked() {
        _snapshot.value = computeSnapshotLocked()
    }

    @Synchronized
    private fun ensureLoaded(context: Context) {
        if (loaded) return
        loaded = true
        val appCtx = context.applicationContext
        val prefs = runCatching {
            appCtx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        }.getOrNull()
        enabledFlag = prefs?.getBoolean(KEY_ENABLED, true) ?: true
        activePresetId = prefs?.getString(KEY_PRESET_ID, PRESET_EDITORIAL_NATURAL)
            ?.takeIf { id -> availablePresets.any { it.id == id } }
            ?: PRESET_EDITORIAL_NATURAL

        runCatching {
            val file = File(appCtx.filesDir, BRAIN_FILENAME)
            if (!file.exists()) return@runCatching
            val root = JSONObject(file.readText())
            totalSamples = root.optInt("totalSamples", 0)
            manualCorrections = root.optInt("manualCorrections", 0)

            val scenesObj = root.optJSONObject("scenes")
            if (scenesObj != null) {
                val keys = scenesObj.keys()
                while (keys.hasNext()) {
                    val k = keys.next()
                    val obj = scenesObj.optJSONObject(k) ?: continue
                    val sw = SceneWeights(
                        samples = obj.optInt("samples", 0),
                        zoomBias = obj.optDouble("zoomBias", 0.0).toFloat(),
                        evBias = obj.optDouble("evBias", 0.0).toFloat()
                    )
                    readFloatMap(obj.optJSONObject("gWins"), sw.guidelineWins)
                    readFloatMap(obj.optJSONObject("gTrials"), sw.guidelineTrials)
                    readFloatMap(obj.optJSONObject("eWins"), sw.emphasisWins)
                    readFloatMap(obj.optJSONObject("lWins"), sw.lookWins)
                    readFloatMap(obj.optJSONObject("cWins"), sw.compositionWins)
                    readFloatMap(obj.optJSONObject("cTrials"), sw.compositionTrials)
                    sceneMap[k] = sw
                }
            }
            root.optJSONObject("aesWeights")?.let { aw ->
                learnedWColor = aw.optDouble("wColor", 0.32).toFloat().coerceIn(0.14f, 0.50f)
                learnedWWarm = aw.optDouble("wWarm", 0.28).toFloat().coerceIn(0.12f, 0.48f)
                learnedWSparkle = aw.optDouble("wSparkle", 0.22).toFloat().coerceIn(0.08f, 0.40f)
                learnedWContrast = aw.optDouble("wContrast", 0.18).toFloat().coerceIn(0.08f, 0.36f)
                learnedElectronicsBias = aw.optDouble("elecBias", 0.0).toFloat().coerceIn(-0.22f, 0.22f)
                learnedCafeBias = aw.optDouble("cafeBias", 0.0).toFloat().coerceIn(-0.10f, 0.18f)
            }
            seededPresetScenesCount = root.optInt("seededPresetScenes", 0)
            readPrototypes(root.optJSONArray("posProtos"), posPrototypes, MAX_POS_PROTOTYPES)
            readPrototypes(root.optJSONArray("negProtos"), negPrototypes, MAX_NEG_PROTOTYPES)
        }
        if (sceneMap.isEmpty()) {
            seedPresetBaselineLocked(
                context = appCtx,
                presetId = activePresetId,
                overwriteExistingScenes = false,
                applyAesWeights = (totalSamples == 0)
            )
        }
        emitSnapshotLocked()
    }

    /**
     * v8.7.1: Loads curated pro photography scene priors from assets/dinov2_style_bank_presets.json.
     * Does NOT inject fake DINOv2 vectors into posPrototypes; real 64-dim DINOv2 prototypes are
     * populated strictly from genuine user captures and imported reference photos.
     */
    private fun seedPresetBaselineLocked(
        context: Context,
        presetId: String,
        overwriteExistingScenes: Boolean,
        applyAesWeights: Boolean
    ) {
        runCatching {
            val raw = context.assets.open(PRESET_ASSET).bufferedReader().use { it.readText() }
            val root = JSONObject(raw)
            val presetsArr = root.optJSONArray("presets") ?: return@runCatching
            var chosen: JSONObject? = null
            for (i in 0 until presetsArr.length()) {
                val item = presetsArr.optJSONObject(i) ?: continue
                if (item.optString("id") == presetId) {
                    chosen = item
                    break
                }
            }
            if (chosen == null && presetsArr.length() > 0) {
                chosen = presetsArr.optJSONObject(0)
            }
            val presetObj = chosen ?: return@runCatching

            if (applyAesWeights) {
                presetObj.optJSONObject("aesWeights")?.let { aw ->
                    learnedWColor = aw.optDouble("wColor", 0.30).toFloat().coerceIn(0.14f, 0.50f)
                    learnedWWarm = aw.optDouble("wWarm", 0.30).toFloat().coerceIn(0.12f, 0.48f)
                    learnedWSparkle = aw.optDouble("wSparkle", 0.22).toFloat().coerceIn(0.08f, 0.40f)
                    learnedWContrast = aw.optDouble("wContrast", 0.18).toFloat().coerceIn(0.08f, 0.36f)
                    learnedElectronicsBias = aw.optDouble("elecBias", -0.05).toFloat().coerceIn(-0.22f, 0.22f)
                    learnedCafeBias = aw.optDouble("cafeBias", 0.06).toFloat().coerceIn(-0.10f, 0.18f)
                }
            }

            val scenesObj = presetObj.optJSONObject("scenes") ?: return@runCatching
            var seeded = 0
            val keys = scenesObj.keys()
            while (keys.hasNext()) {
                val sceneKey = keys.next()
                val existing = sceneMap[sceneKey]
                if (existing != null && !overwriteExistingScenes && existing.samples > 3) {
                    continue
                }
                val sObj = scenesObj.optJSONObject(sceneKey) ?: continue
                val sw = SceneWeights(
                    samples = sObj.optInt("samples", 3).coerceIn(2, 4),
                    zoomBias = sObj.optDouble("zoomBias", 0.0).toFloat().coerceIn(-0.85f, 1.20f),
                    evBias = sObj.optDouble("evBias", 0.0).toFloat().coerceIn(-0.80f, 0.80f)
                )
                val gName = sObj.optString("guideline", GudoGuidelineType.CROSS.name)
                if (runCatching { GudoGuidelineType.valueOf(gName) }.isSuccess) {
                    sw.guidelineTrials[gName] = 3.0f
                    sw.guidelineWins[gName] = 2.7f
                }
                val cName = sObj.optString("composition", CompositionRule.RULE_OF_THIRDS.name)
                if (runCatching { CompositionRule.valueOf(cName) }.isSuccess) {
                    sw.compositionTrials[cName] = 3.0f
                    sw.compositionWins[cName] = 2.7f
                }
                val eName = sObj.optString("emphasis", AiEmphasisMode.AUTO.name)
                if (runCatching { AiEmphasisMode.valueOf(eName) }.isSuccess) {
                    sw.emphasisWins[eName] = 2.4f
                }
                val lookId = sObj.optString("lookId", "normal")
                if (lookId.isNotBlank() && lookId != "normal") {
                    sw.lookWins[lookId] = 2.4f
                }
                sceneMap[sceneKey] = sw
                seeded++
            }
            if (seeded > 0) {
                seededPresetScenesCount = seeded
            }
        }
    }

    private fun persistLocked(context: Context) {
        runCatching {
            val root = JSONObject().apply {
                put("version", 871)
                put("activePresetId", activePresetId)
                put("seededPresetScenes", seededPresetScenesCount)
                put(
                    "aesWeights",
                    JSONObject().apply {
                        put("wColor", learnedWColor.toDouble())
                        put("wWarm", learnedWWarm.toDouble())
                        put("wSparkle", learnedWSparkle.toDouble())
                        put("wContrast", learnedWContrast.toDouble())
                        put("elecBias", learnedElectronicsBias.toDouble())
                        put("cafeBias", learnedCafeBias.toDouble())
                    }
                )
                put("totalSamples", totalSamples)
                put("manualCorrections", manualCorrections)
                val scenesObj = JSONObject()
                for ((k, sw) in sceneMap) {
                    scenesObj.put(
                        k,
                        JSONObject().apply {
                            put("samples", sw.samples)
                            put("zoomBias", sw.zoomBias.toDouble())
                            put("evBias", sw.evBias.toDouble())
                            put("gWins", writeFloatMap(sw.guidelineWins))
                            put("gTrials", writeFloatMap(sw.guidelineTrials))
                            put("eWins", writeFloatMap(sw.emphasisWins))
                            put("lWins", writeFloatMap(sw.lookWins))
                            put("cWins", writeFloatMap(sw.compositionWins))
                            put("cTrials", writeFloatMap(sw.compositionTrials))
                        }
                    )
                }
                put("scenes", scenesObj)
                put("posProtos", writePrototypes(posPrototypes))
                put("negProtos", writePrototypes(negPrototypes))
            }
            val file = File(context.applicationContext.filesDir, BRAIN_FILENAME)
            file.writeText(root.toString())
        }
    }

    private fun readFloatMap(obj: JSONObject?, out: MutableMap<String, Float>) {
        if (obj == null) return
        val it = obj.keys()
        while (it.hasNext()) {
            val k = it.next()
            out[k] = obj.optDouble(k, 0.0).toFloat()
        }
    }

    private fun writeFloatMap(map: Map<String, Float>): JSONObject {
        val obj = JSONObject()
        for ((k, v) in map) obj.put(k, v.toDouble())
        return obj
    }

    private fun readPrototypes(arr: JSONArray?, out: ArrayList<VisualPrototype>, maxSize: Int) {
        if (arr == null) return
        val start = max(0, arr.length() - maxSize)
        for (i in start until arr.length()) {
            val obj = arr.optJSONObject(i) ?: continue
            val embArr = obj.optJSONArray("e") ?: continue
            if (embArr.length() != EMBED_DIM) continue
            val vec = FloatArray(EMBED_DIM) { idx -> embArr.optDouble(idx, 0.0).toFloat() }
            out.add(
                VisualPrototype(
                    embedding = vec,
                    sceneKey = obj.optString("s", "object_indoor"),
                    zoom = obj.optDouble("z", 1.0).toFloat(),
                    ev = obj.optDouble("ev", 0.0).toFloat(),
                    guideline = obj.optString("g", GudoGuidelineType.CROSS.name),
                    emphasis = obj.optString("m", AiEmphasisMode.AUTO.name),
                    lookId = obj.optString("l", "normal"),
                    timestampMs = obj.optLong("t", 0L)
                )
            )
        }
    }

    private fun writePrototypes(list: List<VisualPrototype>): JSONArray {
        val arr = JSONArray()
        for (p in list) {
            val embArr = JSONArray()
            for (v in p.embedding) {
                // Round to 4 decimals for compact JSON storage
                embArr.put(kotlin.math.round(v * 10000f) / 10000.0)
            }
            arr.put(
                JSONObject().apply {
                    put("e", embArr)
                    put("s", p.sceneKey)
                    put("z", p.zoom.toDouble())
                    put("ev", p.ev.toDouble())
                    put("g", p.guideline)
                    put("m", p.emphasis)
                    put("l", p.lookId)
                    put("t", p.timestampMs)
                }
            )
        }
        return arr
    }
}
