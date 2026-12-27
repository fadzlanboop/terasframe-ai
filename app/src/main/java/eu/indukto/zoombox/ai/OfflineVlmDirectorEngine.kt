package eu.indukto.zoombox.ai

import android.content.Context
import android.graphics.Bitmap
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.CoroutineScope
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
 * v6.7.0 On-Demand Offline Multimodal Vision-Language Director (LiteRT-LM).
 *
 * Uses official un-gated Hugging Face model:
 *   `litert-community/SmolVLM2-500M` (`SmolVLM2-500M.litertlm`, ~346.3 MB / 363,085,824 bytes, Apache-2.0)
 *
 * The model file is NEVER bundled inside the APK or GitHub repo (keeping APK & CI fast).
 * Instead, the user downloads it once directly inside TerasFrame Settings (with HTTP Range resume),
 * or places it manually in `filesDir/vlm_models/` or `getExternalFilesDir(null)`.
 * Once installed, offline AI Guide automatically upgrades generic coaching text into real
 * image-grounded multimodal director advice with zero internet connection.
 */
object OfflineVlmDirectorEngine {

    const val MODEL_FILENAME = "SmolVLM2-500M.litertlm"
    const val MODEL_DOWNLOAD_URL =
        "https://huggingface.co/litert-community/SmolVLM2-500M/resolve/main/SmolVLM2-500M.litertlm"
    const val EXPECTED_MIN_BYTES = 340_000_000L
    const val EXPECTED_TOTAL_BYTES = 363_085_824L

    sealed class VlmDownloadState {
        data object NotInstalled : VlmDownloadState()
        data class Downloading(
            val progress: Float,
            val downloadedMb: Int,
            val totalMb: Int
        ) : VlmDownloadState()
        data class Ready(val sizeMb: Int) : VlmDownloadState()
        data class Error(val message: String) : VlmDownloadState()
    }

    data class VlmDirectorAdvice(
        val coachingLine: String
    )

    private val downloadScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val _state = MutableStateFlow<VlmDownloadState>(VlmDownloadState.NotInstalled)
    val state: StateFlow<VlmDownloadState> = _state.asStateFlow()

    @Volatile private var downloadJob: Job? = null
    @Volatile private var engine: Engine? = null
    @Volatile private var engineModelPath: String? = null
    @Volatile private var engineInitFailed = false

    private fun internalModelFile(context: Context): File {
        val dir = File(context.applicationContext.filesDir, "vlm_models")
        if (!dir.exists()) dir.mkdirs()
        return File(dir, MODEL_FILENAME)
    }

    private fun resolveExistingModelFile(context: Context): File? {
        val candidates = listOfNotNull(
            internalModelFile(context),
            context.applicationContext.getExternalFilesDir(null)?.let { File(it, MODEL_FILENAME) }
        )
        return candidates.firstOrNull { it.exists() && it.length() >= EXPECTED_MIN_BYTES }
    }

    fun refreshStatus(context: Context) {
        if (downloadJob?.isActive == true) return
        val existing = resolveExistingModelFile(context)
        if (existing != null) {
            val mb = (existing.length() / (1024L * 1024L)).toInt().coerceAtLeast(1)
            _state.value = VlmDownloadState.Ready(mb)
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
        val existing = resolveExistingModelFile(appCtx)
        if (existing != null) {
            refreshStatus(appCtx)
            return
        }
        engineInitFailed = false
        downloadJob = downloadScope.launch {
            val target = internalModelFile(appCtx)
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
                        setRequestProperty("User-Agent", "TerasFrame-Android/6.7.0")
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
                    _state.value = VlmDownloadState.NotInstalled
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
                val finalMb = (target.length() / (1024L * 1024L)).toInt().coerceAtLeast(1)
                _state.value = VlmDownloadState.Ready(finalMb)
            } catch (ce: CancellationException) {
                _state.value = VlmDownloadState.NotInstalled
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
        val internal = internalModelFile(appCtx)
        runCatching { internal.delete() }
        runCatching { File(internal.parentFile, "$MODEL_FILENAME.part").delete() }
        _state.value = VlmDownloadState.NotInstalled
    }

    @Synchronized
    private fun ensureEngine(context: Context): Engine? {
        if (engineInitFailed) return null
        val modelFile = resolveExistingModelFile(context) ?: return null
        val existing = engine
        if (existing != null && existing.isInitialized() && engineModelPath == modelFile.absolutePath) {
            return existing
        }
        return try {
            runCatching { existing?.close() }
            val cacheDir = File(context.applicationContext.cacheDir, "litertlm_cache").apply { mkdirs() }
            val config = EngineConfig(
                modelPath = modelFile.absolutePath,
                backend = Backend.CPU(),
                visionBackend = Backend.CPU(),
                maxNumTokens = 512,
                maxNumImages = 1,
                cacheDir = cacheDir.absolutePath
            )
            val created = Engine(config)
            created.initialize()
            engine = created
            engineModelPath = modelFile.absolutePath
            created
        } catch (_: Throwable) {
            engineInitFailed = true
            engine = null
            null
        }
    }

    /**
     * Runs SmolVLM2-500M completely offline on a downscaled preview bitmap to produce
     * one concise, image-grounded photography coaching tip (used when offline or when REST AI is down).
     */
    @Synchronized
    fun describeAndDirectOffline(
        context: Context?,
        bitmap: Bitmap,
        isIndonesian: Boolean,
        subjectHint: String? = null
    ): VlmDirectorAdvice? {
        if (context == null || bitmap.isRecycled || bitmap.width < 32 || bitmap.height < 32) return null
        val activeEngine = ensureEngine(context) ?: return null

        val maxSide = 384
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
            scaled.compress(Bitmap.CompressFormat.JPEG, 82, baos)
            val jpegBytes = baos.toByteArray()

            val hintClause = if (!subjectHint.isNullOrBlank()) " Main subject: $subjectHint." else ""
            val prompt = if (isIndonesian) {
                "Kamu fotografer pro.$hintClause Pilih garis komposisi terbaik (Cross, Center Vertical, 1/3 Vertical, atau Radial) lalu tulis 1 kalimat ringkas arahan posisi & sudut (maks 16 kata, bahasa Indonesia natural)."
            } else {
                "You are a pro photographer.$hintClause Pick the best guideline (Cross, Center Vertical, 1/3 Vertical, or Radial) and write 1 crisp framing & level instruction (max 16 words)."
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
                .replace(Regex("<\\|[^|>]+\\|>"), "")
                .replace(Regex("\\s+"), " ")
                .trim()
                .take(150)

            if (cleaned.length < 6) null else VlmDirectorAdvice(coachingLine = cleaned)
        } catch (_: Throwable) {
            null
        } finally {
            if (scaled !== bitmap && !scaled.isRecycled) runCatching { scaled.recycle() }
        }
    }
}
