package eu.indukto.zoombox

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.ExifInterface
import android.util.Log
import eu.indukto.zoombox.ai.AiNormalizedBox
import eu.indukto.zoombox.color.AiHdrEnhancer
import eu.indukto.zoombox.color.CameraProfileRegistry
import eu.indukto.zoombox.color.CubeLut
import eu.indukto.zoombox.color.CubeLutParser
import eu.indukto.zoombox.color.GpuCaptureProcessor
import eu.indukto.zoombox.zoom.DeviceHardwareProfile
import eu.indukto.zoombox.color.MAX_GRAIN_SEED
import eu.indukto.zoombox.color.UserLookStore
import eu.indukto.zoombox.color.UserLutStore
import eu.indukto.zoombox.color.applyRetroFilter
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.ConcurrentHashMap

/**
 * Process-scoped 2-stage Progressive Background Photo Renderer (Pixel / iPhone / texture-streaming style).
 *
 * Stage 1 (inside CameraViewModel) saves the upright, cropped JPEG immediately (< 250ms) so the
 * photo appears instantaneously in the gallery & viewfinder thumbnail with zero blocking.
 *
 * Stage 2 (here) runs the full AI enhancement + LUT + frame pipeline serially in the background,
 * emits live per-photo progress to [activeRenders] for the progressive UI bar in [GalleryScreen],
 * persists pending jobs to disk (`pending_render_jobs.json`) so force-swiped sessions automatically
 * finish on next launch, keeps [PhotoRenderService] alive while jobs exist, and stops the service
 * immediately when idle so 0% RAM remains in the background.
 */
object PhotoRenderQueueManager {

    private const val TAG = "PhotoRenderQueue"
    private const val QUEUE_FILE_NAME = "pending_render_jobs.json"
    private const val SRC_DIR_NAME = "render_queue"

    data class RenderProgress(
        val fileName: String,
        val progress: Float,
        val stageLabelId: String,
        val stageLabelEn: String
    )

    data class PendingRenderJob(
        val fileName: String,
        val srcPath: String,
        val targetPath: String,
        val lookId: String,
        val temperature: Float,
        val tint: Float,
        val exposure: Float,
        val aiHdrEnabled: Boolean,
        val residualDigitalZoom: Float,
        val captureFocalLength: Int,
        val originalExposureTime: Double,
        val originalIso: Int,
        val showGalleryFrame: Boolean,
        val polaroidFrameStyleName: String,
        val preservedExifTags: Map<String, String>,
        val dualCropLeft: Float? = null,
        val dualCropTop: Float? = null,
        val dualCropRight: Float? = null,
        val dualCropBottom: Float? = null,
        val enqueuedAtMs: Long = System.currentTimeMillis(),
        val attempts: Int = 0
    )

    private val workerScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val queueLock = Any()
    private val workerMutex = Mutex()
    private val pendingJobs = ArrayDeque<PendingRenderJob>()
    private val cancelledFiles = ConcurrentHashMap.newKeySet<String>()

    private val _activeRenders = MutableStateFlow<Map<String, RenderProgress>>(emptyMap())
    val activeRenders: StateFlow<Map<String, RenderProgress>> = _activeRenders.asStateFlow()

    private val _photoRevisions = MutableStateFlow<Map<String, Int>>(emptyMap())
    val photoRevisions: StateFlow<Map<String, Int>> = _photoRevisions.asStateFlow()

    private val _onPhotoUpgraded = MutableSharedFlow<String>(extraBufferCapacity = 16)
    val onPhotoUpgraded = _onPhotoUpgraded.asSharedFlow()

    @Volatile
    private var sharedGpuProcessor: GpuCaptureProcessor? = null
    @Volatile
    private var cachedHardwareProfile: DeviceHardwareProfile = DeviceHardwareProfile.DEFAULT
    private val lutCache = ConcurrentHashMap<String, CubeLut>()

    fun updateHardwareProfile(profile: DeviceHardwareProfile) {
        cachedHardwareProfile = profile
    }

    fun renderQueueSourceDir(context: Context): File {
        return File(context.cacheDir, SRC_DIR_NAME).apply { mkdirs() }
    }

    fun hasPendingWork(): Boolean = synchronized(queueLock) {
        pendingJobs.isNotEmpty() || _activeRenders.value.isNotEmpty()
    }

    fun pendingCount(): Int = synchronized(queueLock) {
        pendingJobs.size.coerceAtLeast(_activeRenders.value.size)
    }

    fun enqueue(context: Context, job: PendingRenderJob) {
        val appCtx = context.applicationContext
        cancelledFiles.remove(job.fileName)
        synchronized(queueLock) {
            pendingJobs.removeAll { it.fileName == job.fileName }
            pendingJobs.addLast(job)
            persistQueueLocked(appCtx)
        }
        publishProgress(
            fileName = job.fileName,
            progress = 0.12f,
            labelId = "Menyiapkan render AI...",
            labelEn = "Preparing AI render..."
        )
        PhotoRenderService.start(appCtx)
        kickWorker(appCtx)
    }

    fun cancelForFileName(context: Context, fileName: String) {
        val appCtx = context.applicationContext
        cancelledFiles.add(fileName)
        var removedSrc: String? = null
        synchronized(queueLock) {
            val iter = pendingJobs.iterator()
            while (iter.hasNext()) {
                val j = iter.next()
                if (j.fileName == fileName) {
                    removedSrc = j.srcPath
                    iter.remove()
                }
            }
            persistQueueLocked(appCtx)
        }
        removedSrc?.let { runCatching { File(it).delete() } }
        clearProgress(fileName)
        if (!hasPendingWork()) {
            PhotoRenderService.stopIfIdle(appCtx)
        }
    }

    fun resumePendingIfAny(context: Context) {
        val appCtx = context.applicationContext
        workerScope.launch {
            val loaded = loadPersistedQueue(appCtx)
            if (loaded.isNotEmpty()) {
                var added = 0
                synchronized(queueLock) {
                    val existing = pendingJobs.map { it.fileName }.toHashSet()
                    for (job in loaded) {
                        if (job.fileName !in existing && File(job.srcPath).exists()) {
                            pendingJobs.addLast(job)
                            added++
                        } else if (!File(job.srcPath).exists()) {
                            // Source already cleaned up
                        }
                    }
                    persistQueueLocked(appCtx)
                }
                if (added > 0) {
                    loaded.forEach { j ->
                        if (File(j.srcPath).exists()) {
                            publishProgress(
                                fileName = j.fileName,
                                progress = 0.15f,
                                labelId = "Melanjutkan render foto...",
                                labelEn = "Resuming photo render..."
                            )
                        }
                    }
                    PhotoRenderService.start(appCtx)
                    kickWorker(appCtx)
                }
            }
            cleanupStaleTempSources(appCtx)
        }
    }

    fun kickWorker(context: Context) {
        val appCtx = context.applicationContext
        workerScope.launch {
            workerMutex.withLock {
                while (true) {
                    val nextJob = synchronized(queueLock) {
                        if (pendingJobs.isEmpty()) {
                            null
                        } else {
                            val head = pendingJobs.removeFirst()
                            val bumped = head.copy(attempts = head.attempts + 1)
                            pendingJobs.addFirst(bumped)
                            persistQueueLocked(appCtx)
                            bumped
                        }
                    } ?: break

                    if (cancelledFiles.contains(nextJob.fileName)) {
                        finishJobCleanup(appCtx, nextJob, upgraded = false)
                        continue
                    }

                    val ok = try {
                        executeRenderJob(appCtx, nextJob)
                    } catch (e: Throwable) {
                        Log.e(TAG, "Background render failed for ${nextJob.fileName}", e)
                        false
                    }
                    finishJobCleanup(appCtx, nextJob, upgraded = ok)
                }
                if (!hasPendingWork()) {
                    runCatching { sharedGpuProcessor?.release() }
                    sharedGpuProcessor = null
                    PhotoRenderService.stopIfIdle(appCtx)
                }
            }
        }
    }

    private fun finishJobCleanup(appCtx: Context, job: PendingRenderJob, upgraded: Boolean) {
        synchronized(queueLock) {
            pendingJobs.removeAll { it.fileName == job.fileName }
            persistQueueLocked(appCtx)
        }
        runCatching { File(job.srcPath).delete() }
        clearProgress(job.fileName)
        if (upgraded && !cancelledFiles.contains(job.fileName)) {
            _photoRevisions.update { cur ->
                cur + (job.fileName to ((cur[job.fileName] ?: 0) + 1))
            }
            _onPhotoUpgraded.tryEmit(job.fileName)
        }
    }

    private suspend fun executeRenderJob(context: Context, job: PendingRenderJob): Boolean {
        val tStart = System.currentTimeMillis()
        val srcFile = File(job.srcPath)
        if (!srcFile.exists()) return false

        publishProgress(job.fileName, 0.22f, "Memuat data piksel...", "Loading image pixels...")
        var finalBitmap = BitmapFactory.decodeFile(
            srcFile.absolutePath,
            BitmapFactory.Options().apply { inMutable = true }
        ) ?: return false

        if (cancelledFiles.contains(job.fileName)) {
            finalBitmap.recycle()
            return false
        }

        val hwProfile = cachedHardwareProfile
        val userLookStore = UserLookStore(UserLookStore.defaultDir(context))
        val registry = CameraProfileRegistry(context, userLookStore)
        val renderParams = registry.renderParamsFor(
            job.lookId,
            temperature = job.temperature,
            tint = job.tint,
            exposure = job.exposure
        ) ?: registry.renderParamsFor(
            FilmPreset.NORMAL,
            temperature = job.temperature,
            tint = job.tint,
            exposure = job.exposure
        )
        val currentLut = loadLutForLook(context, registry, job.lookId)

        val queueSizeAtStart = synchronized(queueLock) { pendingJobs.size }
        // Poison-pill & stale-job recovery: if a job was interrupted/killed >=2 times or is >10m old,
        // run Fast-Safe mode (HDR + LUT + Frame + EXIF without heavy TFLite/ONNX) so it NEVER stalls.
        val fastSafeMode = job.attempts >= 2 || (System.currentTimeMillis() - job.enqueuedAtMs) > 10L * 60L * 1000L

        if (job.aiHdrEnabled && !fastSafeMode) {
            publishProgress(job.fileName, 0.36f, "Menyempurnakan cahaya & warna...", "Enhancing light & color...")
            val nightResult = try {
                eu.indukto.zoombox.color.NeuralLowLightEngine.enhanceNightCapture(context, finalBitmap)
            } catch (_: Throwable) { finalBitmap }
            if (nightResult !== finalBitmap) {
                finalBitmap.recycle()
                finalBitmap = nightResult
            }

            if (cancelledFiles.contains(job.fileName)) {
                finalBitmap.recycle()
                return false
            }

            val sharedZoneAnalysis = if ((System.currentTimeMillis() - tStart) < 1_800L) {
                runCatching {
                    eu.indukto.zoombox.ai.SkySceneSegmenter.analyzeAndExtractZoneMask(context, finalBitmap)
                }.getOrNull()
            } else null

            val neutralResult = try {
                eu.indukto.zoombox.color.SamsungCoolCastNeutralizer.neutralize(
                    source = finalBitmap,
                    lookId = job.lookId,
                    userTemperature = job.temperature,
                    context = context,
                    precomputedScene = sharedZoneAnalysis?.segmentation
                )
            } catch (_: Throwable) { finalBitmap }
            if (neutralResult !== finalBitmap) {
                finalBitmap.recycle()
                finalBitmap = neutralResult
            }

            publishProgress(job.fileName, 0.54f, "Meningkatkan AI HDR & ketajaman...", "Boosting AI HDR & detail...")
            val hdrResult = try {
                AiHdrEnhancer.enhance(
                    finalBitmap,
                    zoomRatio = job.residualDigitalZoom,
                    profile = hwProfile.hdrProfile
                )
            } catch (_: Throwable) { finalBitmap }
            if (hdrResult !== finalBitmap) {
                finalBitmap.recycle()
                finalBitmap = hdrResult
            }

            val allowNeuralSr = queueSizeAtStart <= 1 && (System.currentTimeMillis() - tStart) < 1_800L
            val srResult = if (allowNeuralSr) {
                try {
                    eu.indukto.zoombox.color.NeuralSuperResEngine.enhanceZoomedCapture(
                        context = context,
                        bitmap = finalBitmap,
                        residualDigitalZoom = job.residualDigitalZoom
                    )
                } catch (_: Throwable) { finalBitmap }
            } else finalBitmap
            if (srResult !== finalBitmap) {
                finalBitmap.recycle()
                finalBitmap = srResult
            }

            if (cancelledFiles.contains(job.fileName)) {
                finalBitmap.recycle()
                return false
            }

            publishProgress(job.fileName, 0.72f, "Merender kedalaman & subjek...", "Rendering depth & subject...")
            val needSkinMask = (job.lookId == "normal") || (job.residualDigitalZoom >= 1.35f)
            val sharedSkinMask = if (needSkinMask) {
                try {
                    eu.indukto.zoombox.color.SemanticPortraitRefiner.extractSkinMask(context, finalBitmap)
                } catch (_: Throwable) { null }
            } else null

            val queueSizeNow = synchronized(queueLock) { pendingJobs.size }
            val allowHeavySceneModels = queueSizeNow <= 1 && (System.currentTimeMillis() - tStart) < 1_400L
            val sceneMasterResult = try {
                eu.indukto.zoombox.color.SemanticSceneMasterEngine.enhanceNaturalScene(
                    context = context,
                    bitmap = finalBitmap,
                    skinMask = sharedSkinMask?.skinWeights,
                    skinMaskSize = sharedSkinMask?.width ?: 256,
                    precomputedZoneMask = sharedZoneAnalysis?.zoneMask,
                    allowHeavyDepthAndSaliency = allowHeavySceneModels
                )
            } catch (_: Throwable) { finalBitmap }
            if (sceneMasterResult !== finalBitmap) {
                finalBitmap.recycle()
                finalBitmap = sceneMasterResult
            }

            if (job.lookId == "normal" && sharedSkinMask != null) {
                val skinResult = try {
                    eu.indukto.zoombox.color.SemanticPortraitRefiner.refinePortraitSkinToneInPlace(
                        bitmap = finalBitmap,
                        skinMask = sharedSkinMask
                    )
                } catch (_: Throwable) { finalBitmap }
                if (skinResult !== finalBitmap) {
                    finalBitmap.recycle()
                    finalBitmap = skinResult
                }
            }

            if (job.residualDigitalZoom >= 1.35f) {
                val crispResult = try {
                    eu.indukto.zoombox.color.OpticalMicroContrastEngine.enhanceInPlace(
                        source = finalBitmap,
                        skinMask = sharedSkinMask
                    )
                } catch (_: Throwable) { finalBitmap }
                if (crispResult !== finalBitmap) {
                    finalBitmap.recycle()
                    finalBitmap = crispResult
                }
            }
        }

        if (cancelledFiles.contains(job.fileName)) {
            finalBitmap.recycle()
            return false
        }

        publishProgress(job.fileName, 0.88f, "Menerapkan profil warna & LUT...", "Applying color profile & LUT...")
        val guardedRenderParams = eu.indukto.zoombox.color.AdaptiveWarmthGuard.applyToRenderParams(
            bitmap = finalBitmap,
            lookId = job.lookId,
            userTemperature = job.temperature,
            params = renderParams
        )

        if (currentLut != null || guardedRenderParams.needsProcessing) {
            val grainSeed = kotlin.random.Random.nextInt(0, MAX_GRAIN_SEED)
            val gpuProc = sharedGpuProcessor ?: GpuCaptureProcessor().also { sharedGpuProcessor = it }
            val filtered = try {
                gpuProc.process(
                    finalBitmap,
                    guardedRenderParams,
                    lut = currentLut,
                    grainSeed = grainSeed
                )
            } catch (_: Throwable) { null } ?: finalBitmap.applyRetroFilter(
                guardedRenderParams,
                lut = currentLut,
                grainSeed = grainSeed
            )
            if (filtered !== finalBitmap) {
                finalBitmap.recycle()
                finalBitmap = filtered
            }
        }

        val style = runCatching { PolaroidFrameStyle.valueOf(job.polaroidFrameStyleName) }
            .getOrDefault(PolaroidFrameStyle.CLASSIC_CREAM)
        val framedBitmap = if (job.showGalleryFrame) {
            bakeGalleryFrame(
                photo = finalBitmap,
                focalLength = job.captureFocalLength,
                exposureTime = job.originalExposureTime,
                iso = job.originalIso,
                style = style
            )
        } else {
            finalBitmap
        }
        if (framedBitmap !== finalBitmap) finalBitmap.recycle()

        if (cancelledFiles.contains(job.fileName)) {
            framedBitmap.recycle()
            return false
        }

        publishProgress(job.fileName, 0.96f, "Menyimpan hasil akhir...", "Saving final photo...")
        val targetFile = File(job.targetPath)
        val tmpOut = File(targetFile.parentFile ?: context.cacheDir, ".tmp_${job.fileName}")
        FileOutputStream(tmpOut).use { out ->
            framedBitmap.compress(Bitmap.CompressFormat.JPEG, 98, out)
        }

        // Write EXIF metadata onto temp file before atomic swap
        runCatching {
            val exifOut = ExifInterface(tmpOut.absolutePath)
            for ((tag, value) in job.preservedExifTags) {
                exifOut.setAttribute(tag, value)
            }
            if (ExifInterface.TAG_MAKE !in job.preservedExifTags && android.os.Build.MANUFACTURER.isNotBlank()) {
                exifOut.setAttribute(ExifInterface.TAG_MAKE, android.os.Build.MANUFACTURER)
            }
            if (ExifInterface.TAG_MODEL !in job.preservedExifTags && android.os.Build.MODEL.isNotBlank()) {
                exifOut.setAttribute(ExifInterface.TAG_MODEL, android.os.Build.MODEL)
            }
            if (job.originalExposureTime > 0.0) {
                exifOut.setAttribute(ExifInterface.TAG_EXPOSURE_TIME, job.originalExposureTime.toString())
            }
            if (job.originalIso > 0) {
                exifOut.setAttribute(ExifInterface.TAG_ISO_SPEED_RATINGS, job.originalIso.toString())
            }
            if (ExifInterface.TAG_FOCAL_LENGTH !in job.preservedExifTags) {
                exifOut.setAttribute(ExifInterface.TAG_FOCAL_LENGTH, "${job.captureFocalLength}/1")
            }
            exifOut.setAttribute(ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM, job.captureFocalLength.toString())
            exifOut.setAttribute(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL.toString())
            exifOut.saveAttributes()
        }

        if (cancelledFiles.contains(job.fileName)) {
            runCatching { tmpOut.delete() }
            framedBitmap.recycle()
            return false
        }

        // Atomic swap onto app-private mirror + in-place MediaStore overwrite (zero duplicates!)
        if (!tmpOut.renameTo(targetFile)) {
            tmpOut.copyTo(targetFile, overwrite = true)
            runCatching { tmpOut.delete() }
        }
        targetFile.setLastModified(System.currentTimeMillis())

        val photoStore = PhotoStore(context)
        photoStore.updateOrSaveJpeg(targetFile)

        // Optional Dual-Save AI Framed Crop
        if (job.dualCropLeft != null && job.dualCropTop != null &&
            job.dualCropRight != null && job.dualCropBottom != null &&
            eu.indukto.zoombox.ai.ProCameraPrefs.isDualSaveAiCropEnabled(context) &&
            job.captureFocalLength <= 35 &&
            framedBitmap.width >= 600 &&
            framedBitmap.height >= 600
        ) {
            runCatching {
                val dualCropBox = AiNormalizedBox(
                    top = job.dualCropTop,
                    left = job.dualCropLeft,
                    bottom = job.dualCropBottom,
                    right = job.dualCropRight
                )
                val bw = (dualCropBox.right - dualCropBox.left).coerceIn(0.15f, 0.95f)
                val bh = (dualCropBox.bottom - dualCropBox.top).coerceIn(0.15f, 0.95f)
                if (bw < 0.88f || bh < 0.88f) {
                    val padX = bw * 0.18f
                    val padY = bh * 0.18f
                    val leftN = (dualCropBox.left - padX).coerceIn(0f, 0.78f)
                    val topN = (dualCropBox.top - padY).coerceIn(0f, 0.78f)
                    val rightN = (dualCropBox.right + padX).coerceIn(leftN + 0.22f, 1f)
                    val bottomN = (dualCropBox.bottom + padY).coerceIn(topN + 0.22f, 1f)
                    val cx = (leftN * framedBitmap.width).toInt().coerceIn(0, framedBitmap.width - 240)
                    val cy = (topN * framedBitmap.height).toInt().coerceIn(0, framedBitmap.height - 240)
                    val cw = ((rightN - leftN) * framedBitmap.width).toInt().coerceIn(240, framedBitmap.width - cx)
                    val ch = ((bottomN - topN) * framedBitmap.height).toInt().coerceIn(240, framedBitmap.height - cy)
                    val rawCrop = Bitmap.createBitmap(framedBitmap, cx, cy, cw, ch)
                    val refinedCrop = try {
                        eu.indukto.zoombox.color.NeuralSuperResEngine.enhanceZoomedCapture(
                            context = context,
                            bitmap = rawCrop,
                            residualDigitalZoom = (1f / kotlin.math.max(bw, bh)).coerceIn(1.5f, 3.0f)
                        )
                    } catch (_: Throwable) { rawCrop }
                    if (refinedCrop !== rawCrop) rawCrop.recycle()
                    val stem = targetFile.nameWithoutExtension
                    val ext = targetFile.extension.ifBlank { "jpg" }
                    val cropFile = File(targetFile.parentFile, "${stem}_AI_CROP.$ext")
                    try {
                        FileOutputStream(cropFile).use { out -> refinedCrop.compress(Bitmap.CompressFormat.JPEG, 96, out) }
                    } finally {
                        if (!refinedCrop.isRecycled) refinedCrop.recycle()
                    }
                    runCatching {
                        val cropExif = ExifInterface(cropFile.absolutePath)
                        cropExif.setAttribute(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL.toString())
                        cropExif.saveAttributes()
                    }
                    photoStore.saveJpeg(cropFile)
                }
            }
        }

        framedBitmap.recycle()
        Log.i(TAG, "Stage-2 render finished for ${job.fileName} in ${System.currentTimeMillis() - tStart}ms")
        return true
    }

    private fun loadLutForLook(
        context: Context,
        registry: CameraProfileRegistry,
        lookId: String
    ): CubeLut? {
        val lutPath = registry.profileFor(lookId)?.look?.lutPath.orEmpty()
        if (lutPath.isBlank()) return null
        lutCache[lutPath]?.let { return it }
        return try {
            val lut = if (UserLutStore.isUserPath(lutPath)) {
                val userFile = UserLutStore.fileFor(context, lutPath) ?: return null
                CubeLutParser.parse(userFile)
            } else {
                CubeLutParser.parse(lutPath, context)
            }
            lutCache[lutPath] = lut
            lut
        } catch (_: Throwable) {
            null
        }
    }

    private fun publishProgress(fileName: String, progress: Float, labelId: String, labelEn: String) {
        _activeRenders.update { cur ->
            cur + (fileName to RenderProgress(fileName, progress.coerceIn(0f, 1f), labelId, labelEn))
        }
    }

    private fun clearProgress(fileName: String) {
        _activeRenders.update { cur -> cur - fileName }
    }

    private fun persistQueueLocked(context: Context) {
        runCatching {
            val arr = JSONArray()
            for (j in pendingJobs) {
                val obj = JSONObject().apply {
                    put("fileName", j.fileName)
                    put("srcPath", j.srcPath)
                    put("targetPath", j.targetPath)
                    put("lookId", j.lookId)
                    put("temperature", j.temperature.toDouble())
                    put("tint", j.tint.toDouble())
                    put("exposure", j.exposure.toDouble())
                    put("aiHdrEnabled", j.aiHdrEnabled)
                    put("residualDigitalZoom", j.residualDigitalZoom.toDouble())
                    put("captureFocalLength", j.captureFocalLength)
                    put("originalExposureTime", j.originalExposureTime)
                    put("originalIso", j.originalIso)
                    put("showGalleryFrame", j.showGalleryFrame)
                    put("polaroidFrameStyleName", j.polaroidFrameStyleName)
                    put("enqueuedAtMs", j.enqueuedAtMs)
                    put("attempts", j.attempts)
                    val exifObj = JSONObject()
                    for ((k, v) in j.preservedExifTags) exifObj.put(k, v)
                    put("exif", exifObj)
                    if (j.dualCropLeft != null && j.dualCropTop != null &&
                        j.dualCropRight != null && j.dualCropBottom != null
                    ) {
                        put("dcL", j.dualCropLeft.toDouble())
                        put("dcT", j.dualCropTop.toDouble())
                        put("dcR", j.dualCropRight.toDouble())
                        put("dcB", j.dualCropBottom.toDouble())
                    }
                }
                arr.put(obj)
            }
            File(context.filesDir, QUEUE_FILE_NAME).writeText(arr.toString())
        }
    }

    private fun loadPersistedQueue(context: Context): List<PendingRenderJob> {
        val file = File(context.filesDir, QUEUE_FILE_NAME)
        if (!file.exists()) return emptyList()
        return runCatching {
            val arr = JSONArray(file.readText())
            val out = ArrayList<PendingRenderJob>(arr.length())
            for (i in 0 until arr.length()) {
                val o = arr.getJSONObject(i)
                val exifMap = linkedMapOf<String, String>()
                val exifObj = o.optJSONObject("exif")
                if (exifObj != null) {
                    val keys = exifObj.keys()
                    while (keys.hasNext()) {
                        val k = keys.next()
                        exifMap[k] = exifObj.optString(k, "")
                    }
                }
                out.add(
                    PendingRenderJob(
                        fileName = o.getString("fileName"),
                        srcPath = o.getString("srcPath"),
                        targetPath = o.getString("targetPath"),
                        lookId = o.optString("lookId", "normal"),
                        temperature = o.optDouble("temperature", 0.0).toFloat(),
                        tint = o.optDouble("tint", 0.0).toFloat(),
                        exposure = o.optDouble("exposure", 0.0).toFloat(),
                        aiHdrEnabled = o.optBoolean("aiHdrEnabled", true),
                        residualDigitalZoom = o.optDouble("residualDigitalZoom", 1.0).toFloat(),
                        captureFocalLength = o.optInt("captureFocalLength", 24),
                        originalExposureTime = o.optDouble("originalExposureTime", 0.0),
                        originalIso = o.optInt("originalIso", 0),
                        showGalleryFrame = o.optBoolean("showGalleryFrame", false),
                        polaroidFrameStyleName = o.optString("polaroidFrameStyleName", PolaroidFrameStyle.CLASSIC_CREAM.name),
                        preservedExifTags = exifMap,
                        dualCropLeft = if (o.has("dcL")) o.optDouble("dcL").toFloat() else null,
                        dualCropTop = if (o.has("dcT")) o.optDouble("dcT").toFloat() else null,
                        dualCropRight = if (o.has("dcR")) o.optDouble("dcR").toFloat() else null,
                        dualCropBottom = if (o.has("dcB")) o.optDouble("dcB").toFloat() else null,
                        enqueuedAtMs = o.optLong("enqueuedAtMs", System.currentTimeMillis()),
                        attempts = o.optInt("attempts", 0)
                    )
                )
            }
            out
        }.getOrDefault(emptyList())
    }

    private fun cleanupStaleTempSources(context: Context) {
        val now = System.currentTimeMillis()
        val maxAgeMs = 24L * 60L * 60L * 1000L
        val activeSrcPaths = synchronized(queueLock) { pendingJobs.map { it.srcPath }.toSet() }
        renderQueueSourceDir(context).listFiles()?.forEach { f ->
            if (f.absolutePath !in activeSrcPaths && (now - f.lastModified()) > maxAgeMs) {
                runCatching { f.delete() }
            }
        }
    }
}
