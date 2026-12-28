package eu.indukto.zoombox.ai

import android.content.Context
import android.graphics.Bitmap
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

/**
 * v8.0.0 On-Demand Offline Multimodal Vision-Language Director (LiteRT-LM).
 *
 * Flagship model (ungated Apache-2.0 on Hugging Face):
 *   `litert-community/InternVL3_5-2B` (`InternVL3_5-2B.litertlm`, ~1.62 GB, InternViT 448x448 + Qwen3-1.7B)
 *
 * Also stays backward-compatible with an already-installed `SmolVLM2-500M.litertlm` (~346 MB)
 * until the user upgrades to InternVL3.5-2B in Settings.
 */
object OfflineVlmDirectorEngine {

    const val MODEL_FILENAME = "gemma-4-E2B-it.litertlm"
    const val MODEL_LABEL = "Gemma-4-E2B"
    const val MODEL_DOWNLOAD_URL =
        "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it.litertlm"
    const val EXPECTED_MIN_BYTES = 2_250_000_000L
    const val EXPECTED_TOTAL_BYTES = 2_660_000_000L

    private const val LEGACY_INTERN_FILENAME = "InternVL3_5-2B.litertlm"
    private const val LEGACY_INTERN_MIN_BYTES = 1_480_000_000L
    private const val LEGACY_SMOL_FILENAME = "SmolVLM2-500M.litertlm"
    private const val LEGACY_SMOL_MIN_BYTES = 340_000_000L

    sealed class VlmDownloadState {
        data object NotInstalled : VlmDownloadState()
        data class Downloading(
            val progress: Float,
            val downloadedMb: Int,
            val totalMb: Int
        ) : VlmDownloadState()
        data class Ready(val sizeMb: Int, val modelLabel: String = MODEL_LABEL) : VlmDownloadState()
        data class Error(val message: String) : VlmDownloadState()
    }

    data class VlmDirectorAdvice(
        val coachingLine: String,
        val compositionRule: CompositionRule? = null,
        val targetX: Float? = null,
        val targetY: Float? = null,
        val recommendedZoom: Float? = null,
        val suggestedEv: Float? = null,
        val recommendedLookId: String? = null,
        val recommendedLookName: String? = null,
        val heroName: String? = null,
        val suggestedTemp: Float? = null,
        val suggestedTint: Float? = null,
        val exposureMood: String? = null,
        val heroFocusX: Float? = null,
        val heroFocusY: Float? = null
    )

    private val downloadScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val _state = MutableStateFlow<VlmDownloadState>(VlmDownloadState.NotInstalled)
    val state: StateFlow<VlmDownloadState> = _state.asStateFlow()

    @Volatile private var downloadJob: Job? = null
    @Volatile private var idleUnloadJob: Job? = null
    @Volatile private var engine: Engine? = null
    @Volatile private var engineModelPath: String? = null
    @Volatile private var engineInitFailed = false

    private fun internalModelFile(context: Context, filename: String = MODEL_FILENAME): File {
        val dir = File(context.applicationContext.filesDir, "vlm_models")
        if (!dir.exists()) dir.mkdirs()
        return File(dir, filename)
    }

    private fun resolveExistingModelFile(context: Context): Pair<File, String>? {
        val appCtx = context.applicationContext
        val flagshipCandidates = listOfNotNull(
            internalModelFile(appCtx, MODEL_FILENAME),
            appCtx.getExternalFilesDir(null)?.let { File(it, MODEL_FILENAME) }
        )
        flagshipCandidates.firstOrNull { it.exists() && it.length() >= EXPECTED_MIN_BYTES }?.let {
            return it to MODEL_LABEL
        }
        val legacyInternCandidates = listOfNotNull(
            internalModelFile(appCtx, LEGACY_INTERN_FILENAME),
            appCtx.getExternalFilesDir(null)?.let { File(it, LEGACY_INTERN_FILENAME) },
            appCtx.getExternalFilesDir(null)?.let { File(it, "model.litertlm") }
        )
        legacyInternCandidates.firstOrNull { it.exists() && it.length() >= LEGACY_INTERN_MIN_BYTES }?.let {
            return it to "InternVL3.5-2B"
        }
        val legacySmolCandidates = listOfNotNull(
            internalModelFile(appCtx, LEGACY_SMOL_FILENAME),
            appCtx.getExternalFilesDir(null)?.let { File(it, LEGACY_SMOL_FILENAME) }
        )
        legacySmolCandidates.firstOrNull { it.exists() && it.length() >= LEGACY_SMOL_MIN_BYTES }?.let {
            return it to "SmolVLM2-500M"
        }
        return null
    }

    fun isFlagshipInstalled(context: Context?): Boolean {
        if (context == null) return false
        return resolveExistingModelFile(context)?.second == MODEL_LABEL
    }

    /**
     * v8.4.6 Silent GPU Pre-Load on Camera Open (Galaxy A56 12 GB RAM prioritized):
     * Warms Gemma-4-E2B into Xclipse 540 GPU (~676 MB CPU RAM) right after camera opens
     * so the very first AI scan responds without a 2-4s cold-load stall.
     */
    fun prewarmAsync(context: Context?) {
        if (context == null || engineInitFailed) return
        val appCtx = context.applicationContext
        if (!isModelReady(appCtx)) return
        if (ThermalAiGovernor.selectTier(appCtx) == ThermalAiGovernor.Tier.HOT_OR_LOW_BATTERY) return
        downloadScope.launch {
            runCatching { ensureEngine(appCtx) }
        }
    }

    fun refreshStatus(context: Context) {
        if (downloadJob?.isActive == true) return
        val existing = resolveExistingModelFile(context)
        if (existing != null) {
            val mb = (existing.first.length() / (1024L * 1024L)).toInt().coerceAtLeast(1)
            _state.value = VlmDownloadState.Ready(mb, existing.second)
        } else {
            _state.value = VlmDownloadState.NotInstalled
        }
    }

    fun isModelReady(context: Context?): Boolean {
        if (context == null) return false
        return resolveExistingModelFile(context) != null
    }

    fun startDownload(context: Context) {
        if (downloadJob?.isActive == true) return
        val appCtx = context.applicationContext
        if (isFlagshipInstalled(appCtx)) {
            refreshStatus(appCtx)
            return
        }
        engineInitFailed = false
        downloadJob = downloadScope.launch {
            val target = internalModelFile(appCtx, MODEL_FILENAME)
            val partFile = File(target.parentFile, "$MODEL_FILENAME.part")
            var conn: HttpURLConnection? = null
            try {
                val existingPartBytes = if (partFile.exists()) partFile.length() else 0L
                val initTotalMb = (EXPECTED_TOTAL_BYTES / (1024L * 1024L)).toInt()
                val initDownMb = (existingPartBytes / (1024L * 1024L)).toInt()
                _state.value = VlmDownloadState.Downloading(
                    progress = (existingPartBytes.toFloat() / EXPECTED_TOTAL_BYTES.toFloat()).coerceIn(0f, 0.99f),
                    downloadedMb = initDownMb,
                    totalMb = initTotalMb
                )

                var currentUrl = MODEL_DOWNLOAD_URL
                var redirects = 0
                while (redirects < 6) {
                    val c = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                        connectTimeout = 20_000
                        readTimeout = 30_000
                        instanceFollowRedirects = false
                        setRequestProperty("User-Agent", "TerasFrame-Android/8.0.0")
                        if (existingPartBytes > 0L) {
                            setRequestProperty("Range", "bytes=$existingPartBytes-")
                        }
                    }
                    val code = c.responseCode
                    if (code in 301..308) {
                        val loc = c.getHeaderField("Location")
                        c.disconnect()
                        if (loc.isNullOrBlank()) error("Redirect tanpa tujuan ($code)")
                        currentUrl = if (loc.startsWith("http")) loc else URL(URL(currentUrl), loc).toString()
                        redirects++
                    } else {
                        conn = c
                        break
                    }
                }
                val activeConn = conn ?: error("Gagal terhubung ke server model.")
                val code = activeConn.responseCode
                val appendMode = (code == 206 && existingPartBytes > 0L)
                if (code != 200 && code != 206) {
                    error("Server mengembalikan HTTP $code")
                }

                val contentLen = activeConn.contentLengthLong
                val totalBytes = when {
                    appendMode && contentLen > 0L -> existingPartBytes + contentLen
                    !appendMode && contentLen > 0L -> contentLen
                    else -> EXPECTED_TOTAL_BYTES
                }
                val totalMb = (totalBytes / (1024L * 1024L)).toInt().coerceAtLeast(1)
                var downloaded = if (appendMode) existingPartBytes else 0L

                activeConn.inputStream.use { input ->
                    FileOutputStream(partFile, appendMode).use { output ->
                        val buf = ByteArray(64 * 1024)
                        var lastEmitMs = 0L
                        while (isActive) {
                            val read = input.read(buf)
                            if (read == -1) break
                            output.write(buf, 0, read)
                            downloaded += read
                            val now = System.currentTimeMillis()
                            if (now - lastEmitMs >= 250L) {
                                lastEmitMs = now
                                val prog = (downloaded.toFloat() / totalBytes.toFloat()).coerceIn(0f, 0.99f)
                                _state.value = VlmDownloadState.Downloading(
                                    progress = prog,
                                    downloadedMb = (downloaded / (1024L * 1024L)).toInt(),
                                    totalMb = totalMb
                                )
                            }
                        }
                        output.flush()
                    }
                }

                if (!isActive) {
                    refreshStatus(appCtx)
                    return@launch
                }

                if (partFile.length() < EXPECTED_MIN_BYTES) {
                    error("Unduhan tidak lengkap (${partFile.length() / (1024L * 1024L)} MB). Coba lagi.")
                }

                if (target.exists()) target.delete()
                if (!partFile.renameTo(target)) {
                    partFile.copyTo(target, overwrite = true)
                    partFile.delete()
                }
                // Automatically clean up legacy slow/older VLM files once Gemma-4-E2B is ready
                runCatching { internalModelFile(appCtx, LEGACY_INTERN_FILENAME).delete() }
                runCatching { internalModelFile(appCtx, LEGACY_SMOL_FILENAME).delete() }
                runCatching { engine?.close() }
                engine = null
                engineModelPath = null
                val finalMb = (target.length() / (1024L * 1024L)).toInt().coerceAtLeast(1)
                _state.value = VlmDownloadState.Ready(finalMb, MODEL_LABEL)
            } catch (ce: CancellationException) {
                refreshStatus(appCtx)
                throw ce
            } catch (t: Throwable) {
                _state.value = VlmDownloadState.Error(t.message ?: "Gagal mengunduh model")
            } finally {
                runCatching { conn?.disconnect() }
            }
        }
    }

    fun cancelDownload(context: Context) {
        downloadJob?.cancel()
        downloadJob = null
        refreshStatus(context)
    }

    @Synchronized
    fun deleteModel(context: Context) {
        downloadJob?.cancel()
        downloadJob = null
        runCatching { engine?.close() }
        engine = null
        engineModelPath = null
        engineInitFailed = false
        val appCtx = context.applicationContext
        runCatching { internalModelFile(appCtx, MODEL_FILENAME).delete() }
        runCatching { File(internalModelFile(appCtx, MODEL_FILENAME).parentFile, "$MODEL_FILENAME.part").delete() }
        runCatching { internalModelFile(appCtx, LEGACY_INTERN_FILENAME).delete() }
        runCatching { File(internalModelFile(appCtx, LEGACY_INTERN_FILENAME).parentFile, "$LEGACY_INTERN_FILENAME.part").delete() }
        runCatching { internalModelFile(appCtx, LEGACY_SMOL_FILENAME).delete() }
        runCatching { File(internalModelFile(appCtx, LEGACY_SMOL_FILENAME).parentFile, "$LEGACY_SMOL_FILENAME.part").delete() }
        _state.value = VlmDownloadState.NotInstalled
    }

    @Synchronized
    private fun ensureEngine(context: Context): Pair<Engine, String>? {
        if (engineInitFailed) return null
        val resolved = resolveExistingModelFile(context) ?: return null
        val (modelFile, label) = resolved
        val existing = engine
        if (existing != null && existing.isInitialized() && engineModelPath == modelFile.absolutePath) {
            return existing to label
        }
        return try {
            runCatching { existing?.close() }
            val cacheDir = File(context.applicationContext.cacheDir, "litertlm_cache").apply { mkdirs() }
            val created = runCatching {
                val gpuCfg = EngineConfig(
                    modelPath = modelFile.absolutePath,
                    backend = Backend.GPU(),
                    visionBackend = Backend.GPU(),
                    maxNumTokens = 256,
                    maxNumImages = 1,
                    cacheDir = cacheDir.absolutePath
                )
                Engine(gpuCfg).also { it.initialize() }
            }.getOrElse {
                val cpuCfg = EngineConfig(
                    modelPath = modelFile.absolutePath,
                    backend = Backend.CPU(),
                    visionBackend = Backend.CPU(),
                    maxNumTokens = 256,
                    maxNumImages = 1,
                    cacheDir = cacheDir.absolutePath
                )
                Engine(cpuCfg).also { it.initialize() }
            }
            engine = created
            engineModelPath = modelFile.absolutePath
            created to label
        } catch (_: Throwable) {
            engineInitFailed = true
            engine = null
            null
        }
    }

    /**
     * Runs InternVL3.5-2B (or legacy SmolVLM2-500M) completely offline on a downscaled preview bitmap,
     * grounded with exact YOLO/NIMA/lighting telemetry for sharp photography coaching.
     */
    @Synchronized
    fun describeAndDirectOffline(
        context: Context?,
        bitmap: Bitmap,
        isIndonesian: Boolean,
        subjectHint: String? = null,
        telemetryHint: String? = null
    ): VlmDirectorAdvice? {
        if (context == null || bitmap.isRecycled || bitmap.width < 32 || bitmap.height < 32) return null
        val (activeEngine, modelLabel) = ensureEngine(context) ?: return null

        val maxSide = if (modelLabel == "InternVL3.5-2B") 448 else 384
        val scale = minOf(1f, maxSide.toFloat() / maxOf(bitmap.width, bitmap.height).toFloat())
        val w = (bitmap.width * scale).toInt().coerceAtLeast(64)
        val h = (bitmap.height * scale).toInt().coerceAtLeast(64)
        val scaled = if (scale < 0.99f) {
            runCatching { Bitmap.createScaledBitmap(bitmap, w, h, true) }.getOrNull() ?: bitmap
        } else {
            bitmap
        }

        return try {
            val baos = ByteArrayOutputStream()
            scaled.compress(Bitmap.CompressFormat.JPEG, 84, baos)
            val jpegBytes = baos.toByteArray()

            val hintClause = if (!subjectHint.isNullOrBlank()) " Subjek: $subjectHint." else ""
            val sensorClause = if (!telemetryHint.isNullOrBlank()) " Sensor: $telemetryHint." else ""
            // v8.6.0 AI Frame Hunter & Full-Control Director Prompt:
            // Gemma-4-E2B hunts the best frame across architecture (monuments, temples, carvings, bridges),
            // nature & water (flowers, leaves, lakes, sea, swamp, mountains, sky/sunset), and travel portraits —
            // combining foreground framing + hero background and controlling AF focus, hardware EV, mood, WB, zoom, & LUT!
            val prompt = if (isIndonesian) {
                "Kamu pemburu bingkai & fotografer wisata/alam/arsitektur pro.$hintClause$sensorClause " +
                    "Kenali bintang utama paling estetik (tugu/candi/ukiran/bangunan/jembatan/poster/mural/papan/karya seni/bunga/daun/danau/laut/rawa/gunung/senja/orang/interior). Jika ada orang, beri arahan postur/pose & fokus mata; jika poster/mural/papan, sejajarkan lurus simetris agar teks tidak terpotong. " +
                    "PENTING: Jangan selalu incar jendela/luar jika celahnya sempit atau pemandangannya biasa saja — jika objek/suasana dalam lebih bagus pilih MOOD=SHADOW_LIFT/BRIGHT_CLEAN & FOCUS ke dalam; pilih HIGHLIGHT_MOODY hanya jika area luar benar-benar estetik & luas. Balas TEPAT 1 baris: " +
                    "HERO=<nama objek 1-3 kata>|" +
                    "RULE=<THIRD_LEFT|THIRD_RIGHT|CENTER|SKY_2_3|LAND_2_3|UPPER_THIRD|DIAGONAL|SYMMETRY|FRAME_IN_FRAME|SILHOUETTE|LOW_ANGLE>|" +
                    "ZOOM=<1.2-3.2>|EV=<-1.8..1.2>|MOOD=<HIGHLIGHT_MOODY|BRIGHT_CLEAN|SHADOW_LIFT|ADAPTIVE>|" +
                    "WB=<GOLDEN|WARM|NEUTRAL|COOL|CRISP>|FOCUS=<0.2-0.8,0.2-0.8>|" +
                    "LOOK=<golden_200|warm_portrait|senja_iphone|muted_meadow|sunlit_spill|moody|vivid_cool_400|street_mono_400|iphone17_neutral_clean|iphone17_warm_gold|iphone17_rich_contrast|normal>|" +
                    "TIP=<arahan komposisi, fokus & cahaya maks 14 kata>"
            } else {
                "You are a pro travel, nature & architecture frame hunter.$hintClause$sensorClause " +
                    "Identify the most aesthetic hero (monument/carving/building/bridge/poster/mural/signage/artwork/flower/leaves/lake/sea/swamp/mountain/sunset/person/interior). For people, coach posture/pose & eye focus; for posters/murals/signs, frame straight & symmetric without cutting text. " +
                    "IMPORTANT: Never blindly target narrow/ordinary window slits — compare indoor vs outdoor beauty first; if indoor subject is better choose MOOD=SHADOW_LIFT/BRIGHT_CLEAN & FOCUS indoors; use HIGHLIGHT_MOODY only when the outdoor view is genuinely wide & scenic. Reply with EXACTLY 1 line: " +
                    "HERO=<1-3 word hero>|" +
                    "RULE=<THIRD_LEFT|THIRD_RIGHT|CENTER|SKY_2_3|LAND_2_3|UPPER_THIRD|DIAGONAL|SYMMETRY|FRAME_IN_FRAME|SILHOUETTE|LOW_ANGLE>|" +
                    "ZOOM=<1.2-3.2>|EV=<-1.8..1.2>|MOOD=<HIGHLIGHT_MOODY|BRIGHT_CLEAN|SHADOW_LIFT|ADAPTIVE>|" +
                    "WB=<GOLDEN|WARM|NEUTRAL|COOL|CRISP>|FOCUS=<0.2-0.8,0.2-0.8>|" +
                    "LOOK=<golden_200|warm_portrait|senja_iphone|muted_meadow|sunlit_spill|moody|vivid_cool_400|street_mono_400|iphone17_neutral_clean|iphone17_warm_gold|iphone17_rich_contrast|normal>|" +
                    "TIP=<framing, focus & light tip max 14 words>"
            }

            val rawReply = activeEngine.createConversation().use { conv ->
                val contents = Contents.of(
                    Content.ImageBytes(jpegBytes),
                    Content.Text(prompt)
                )
                val msg = conv.sendMessage(contents)
                val textParts = msg.contents.contents
                    .filterIsInstance<Content.Text>()
                    .joinToString(" ") { it.text }
                textParts.ifBlank { msg.toString() }
            }

            val cleaned = rawReply
                .replace(Regex("""<\|[^|>]+\|>"""), "")
                .replace("*", "")
                .replace("`", "")
                .replace(Regex("""\s+"""), " ")
                .trim()

            if (cleaned.length < 6) null else parseStructuredDirectorReply(cleaned)
        } catch (_: Throwable) {
            null
        } finally {
            if (scaled !== bitmap && !scaled.isRecycled) runCatching { scaled.recycle() }
            scheduleIdleUnload(context)
        }
    }

    private val validLooks: Map<String, String> = mapOf(
        "golden_200" to "Golden 200",
        "warm_portrait" to "Warm Portrait",
        "senja_iphone" to "Senja i12",
        "muted_meadow" to "Muted Meadow",
        "sunlit_spill" to "Sunlit Spill",
        "moody" to "Moody",
        "vivid_cool_400" to "Vivid Cool 400",
        "street_mono_400" to "Street Mono 400",
        "monochrome_400" to "Monochrome 400",
        "iphone17_neutral_clean" to "iPhone 17 Clean",
        "iphone17_warm_gold" to "iPhone 17 Gold",
        "iphone17_rich_contrast" to "iPhone 17 Contrast",
        "normal" to "Standard"
    )

    private fun parseStructuredDirectorReply(cleaned: String): VlmDirectorAdvice {
        val heroRaw = Regex("""HERO\s*=\s*([^|]+)""", RegexOption.IGNORE_CASE)
            .find(cleaned)?.groupValues?.getOrNull(1)
            ?.trim()?.trim('"', ' ')
            ?.take(36)
            ?.takeIf { it.length >= 2 && !it.startsWith("<") }

        val ruleToken = Regex("""RULE\s*=\s*([A-Z0-9_]+)""", RegexOption.IGNORE_CASE)
            .find(cleaned)?.groupValues?.getOrNull(1)?.uppercase()
        val (rule, tx, ty) = when (ruleToken) {
            "THIRD_LEFT", "LEFT_THIRD" -> Triple(CompositionRule.RULE_OF_THIRDS, 0.34f, 0.46f)
            "THIRD_RIGHT", "RIGHT_THIRD" -> Triple(CompositionRule.RULE_OF_THIRDS, 0.66f, 0.46f)
            "CENTER", "CENTER_DOMINANT" -> Triple(CompositionRule.CENTER_DOMINANT, 0.50f, 0.50f)
            "SKY_2_3", "HORIZON_LOW_SKY", "LOW_HORIZON" -> Triple(CompositionRule.HORIZON_LOW_SKY, 0.50f, 0.62f)
            "LAND_2_3", "HORIZON_HIGH_LAND", "HIGH_HORIZON" -> Triple(CompositionRule.HORIZON_HIGH_LAND, 0.50f, 0.38f)
            "UPPER_THIRD", "PORTRAIT_EYE_LINE", "EYE_LINE" -> Triple(CompositionRule.PORTRAIT_EYE_LINE, 0.50f, 0.40f)
            "DIAGONAL", "DIAGONAL_DYNAMIC" -> Triple(CompositionRule.DIAGONAL_DYNAMIC, 0.40f, 0.48f)
            "SYMMETRY", "SYMMETRY_LEADING", "LEADING" -> Triple(CompositionRule.SYMMETRY_LEADING, 0.50f, 0.48f)
            "FRAME_IN_FRAME", "NATURAL_FRAME" -> Triple(CompositionRule.NATURAL_FRAME, 0.50f, 0.48f)
            "SILHOUETTE", "SILHOUETTE_BACKLIGHT" -> Triple(CompositionRule.SILHOUETTE_BACKLIGHT, 0.50f, 0.50f)
            "LOW_ANGLE", "LOW_ANGLE_HERO" -> Triple(CompositionRule.LOW_ANGLE_HERO, 0.50f, 0.42f)
            else -> Triple(null, null, null)
        }
        val zoomVal = Regex("""ZOOM\s*=\s*([0-9]+(?:\.[0-9]+)?)""", RegexOption.IGNORE_CASE)
            .find(cleaned)?.groupValues?.getOrNull(1)?.toFloatOrNull()?.coerceIn(1.20f, 3.5f)
        val evVal = Regex("""EV\s*=\s*([+-]?[0-9]+(?:\.[0-9]+)?)""", RegexOption.IGNORE_CASE)
            .find(cleaned)?.groupValues?.getOrNull(1)?.toFloatOrNull()?.coerceIn(-2.0f, 1.5f)
        val moodToken = Regex("""MOOD\s*=\s*([A-Z_]+)""", RegexOption.IGNORE_CASE)
            .find(cleaned)?.groupValues?.getOrNull(1)?.uppercase()
            ?.takeIf { it in setOf("HIGHLIGHT_MOODY", "BRIGHT_CLEAN", "SHADOW_LIFT", "ADAPTIVE") }
        val wbToken = Regex("""WB\s*=\s*([A-Z_]+)""", RegexOption.IGNORE_CASE)
            .find(cleaned)?.groupValues?.getOrNull(1)?.uppercase()
        val (wbTemp, wbTint) = when (wbToken) {
            "GOLDEN" -> 0.52f to 0.08f
            "WARM" -> 0.28f to 0.04f
            "COOL" -> -0.28f to -0.02f
            "CRISP" -> -0.16f to 0.0f
            "NEUTRAL" -> 0.0f to 0.0f
            else -> null to null
        }
        val focusMatch = Regex("""FOCUS\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)""", RegexOption.IGNORE_CASE)
            .find(cleaned)
        val focusX = focusMatch?.groupValues?.getOrNull(1)?.toFloatOrNull()?.coerceIn(0.15f, 0.85f)
        val focusY = focusMatch?.groupValues?.getOrNull(2)?.toFloatOrNull()?.coerceIn(0.15f, 0.85f)

        val lookRaw = Regex("""LOOK\s*=\s*([a-z0-9_]+)""", RegexOption.IGNORE_CASE)
            .find(cleaned)?.groupValues?.getOrNull(1)?.lowercase()
        val lookId = lookRaw?.takeIf { validLooks.containsKey(it) }
        val lookName = lookId?.let { validLooks[it] }

        val tipExtracted = Regex("""TIP\s*=\s*(.+)$""", RegexOption.IGNORE_CASE)
            .find(cleaned)?.groupValues?.getOrNull(1)
            ?.trim()?.trim('"', ' ')
            ?.take(150)
        val finalTip = if (!tipExtracted.isNullOrBlank() && tipExtracted.length >= 5) {
            tipExtracted
        } else {
            cleaned.replace(Regex("""(HERO|RULE|ZOOM|EV|MOOD|WB|FOCUS|LOOK)\s*=\s*[^|]+\|?""", RegexOption.IGNORE_CASE), "")
                .trim('|', ' ', '"')
                .take(150)
                .ifBlank { cleaned.take(150) }
        }
        return VlmDirectorAdvice(
            coachingLine = finalTip,
            compositionRule = rule,
            targetX = tx,
            targetY = ty,
            recommendedZoom = zoomVal,
            suggestedEv = evVal,
            recommendedLookId = lookId,
            recommendedLookName = lookName,
            heroName = heroRaw,
            suggestedTemp = wbTemp,
            suggestedTint = wbTint,
            exposureMood = moodToken,
            heroFocusX = focusX,
            heroFocusY = focusY
        )
    }

    /** v8.1.0 Releases 1.5-2.4 GB VLM RAM automatically after 45s idle (or 10s when phone is warm/hot). */
    private fun scheduleIdleUnload(context: Context?) {
        idleUnloadJob?.cancel()
        val delayMs = when (if (context != null) ThermalAiGovernor.selectTier(context) else ThermalAiGovernor.Tier.NORMAL) {
            ThermalAiGovernor.Tier.HOT_OR_LOW_BATTERY -> 10_000L
            ThermalAiGovernor.Tier.WARM -> 45_000L
            ThermalAiGovernor.Tier.NORMAL -> 180_000L
        }
        idleUnloadJob = downloadScope.launch {
            kotlinx.coroutines.delay(delayMs)
            unloadEngineNow()
        }
    }

    @Synchronized
    fun unloadEngineNow() {
        runCatching { engine?.close() }
        engine = null
        engineModelPath = null
    }
}
