package eu.indukto.zoombox.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.os.SystemClock
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * v6.2.0 On-Device Face & Pose Precision Engine powered by Google MediaPipe LiteRT.
 *
 * Bundled models (Apache-2.0, official Google MediaPipe):
 * 1. `assets/face_landmarks_detector.tflite` (2.44 MB)
 *    - Input:  `[1, 256, 256, 3]` FLOAT32 (`0..1` RGB)
 *    - Output: dynamically bound by tensor element count (`1434` = 478x3 landmarks, `1` = presence)
 * 2. `assets/pose_landmarks_detector.tflite` (26.42 MB, MediaPipe PoseLandmarker Heavy FP16)
 *    - Input:  `[1, 256, 256, 3]` FLOAT32 (`0..1` RGB)
 *    - Output: dynamically bound by tensor element count (`195` = 39x5 keypoints, `1` = presence)
 *
 * Includes a 450 ms thermal/rate-limit cache so continuous Live Scout sessions stay cool on
 * Samsung Galaxy A56 while preserving smooth Eye-Lock & Anti-Amputation Joint Guard framing.
 */
object FacePosePrecisionEngine {
    private const val FACE_MODEL = "face_landmarks_detector.tflite"
    private const val BLENDSHAPES_MODEL = "face_blendshapes.tflite"
    private const val POSE_MODEL = "pose_landmarks_detector.tflite"
    // Official MediaPipe 146 canonical landmark indices for face_blendshapes.tflite ([1, 146, 2] -> [52])
    private val BLENDSHAPE_LANDMARK_INDICES = intArrayOf(
        0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61, 63, 65, 66,
        67, 70, 78, 80, 81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133, 136, 144, 145,
        146, 148, 149, 150, 152, 153, 154, 155, 157, 158, 159, 160, 161, 162, 163, 168, 172, 173, 176, 178,
        181, 185, 191, 195, 197, 234, 246, 249, 251, 263, 267, 269, 270, 276, 282, 283, 284, 285, 288, 291,
        293, 295, 296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324, 332, 334, 336, 338, 356,
        361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382, 384, 385, 386, 387, 388, 389, 390, 397,
        398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477
    )
    private const val INPUT_SIZE = 256
    private const val MIN_INFERENCE_INTERVAL_MS = 450L

    private const val LEFT_EYE_OUTER = 33
    private const val LEFT_EYE_INNER = 133
    private const val LEFT_EYE_TOP = 159
    private const val LEFT_EYE_BOTTOM = 145
    private const val RIGHT_EYE_INNER = 362
    private const val RIGHT_EYE_OUTER = 263
    private const val RIGHT_EYE_TOP = 386
    private const val RIGHT_EYE_BOTTOM = 374

    private val CRITICAL_JOINT_INDICES = intArrayOf(13, 14, 15, 16, 25, 26, 27, 28)

    data class PortraitPrecisionResult(
        val hasFace: Boolean,
        val eyeCenterX: Float,
        val eyeCenterY: Float,
        val eyeAspectRatio: Float,
        val isBlinking: Boolean,
        val hasPose: Boolean,
        val visibleJointYs: List<Float>,
        val posePresence: Float,
        val smileScore: Float = 0f,
        val blendshapeBlinkScore: Float = 0f,
        val shoulderTiltDeg: Float = 0f,
        val postureTipId: String? = null,
        val postureTipEn: String? = null
    )

    @Volatile private var faceInterpreter: Interpreter? = null
    @Volatile private var blendshapesInterpreter: Interpreter? = null
    @Volatile private var poseInterpreter: Interpreter? = null
    @Volatile private var faceDisabled = false
    @Volatile private var blendshapesDisabled = false
    @Volatile private var poseDisabled = false

    private var inputBuf: ByteBuffer? = null
    private var argbPixels: IntArray? = null

    private var faceOutMap: HashMap<Int, Any>? = null
    private var faceLandmarksIdx = 0
    private var facePresenceIdx = 1

    private var poseOutMap: HashMap<Int, Any>? = null
    private var poseLandmarksIdx = 0
    private var posePresenceIdx = 1

    private var lastRunMs: Long = 0L
    private var cachedResult: PortraitPrecisionResult? = null

    private fun loadModelMapped(context: Context, assetName: String): MappedByteBuffer {
        val afd = context.assets.openFd(assetName)
        FileInputStream(afd.fileDescriptor).use { fis ->
            return fis.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
        }
    }

    @Synchronized
    private fun ensureSharedBuffers() {
        if (inputBuf == null) {
            inputBuf = ByteBuffer.allocateDirect(1 * INPUT_SIZE * INPUT_SIZE * 3 * 4)
                .order(ByteOrder.nativeOrder())
        }
        if (argbPixels == null) {
            argbPixels = IntArray(INPUT_SIZE * INPUT_SIZE)
        }
    }

    @Synchronized
    private fun ensureFace(context: Context): Interpreter? {
        if (faceDisabled) return null
        faceInterpreter?.let { return it }
        return try {
            ensureSharedBuffers()
            val opts = Interpreter.Options().apply {
                setNumThreads(2)
                setUseXNNPACK(true)
            }
            val interp = Interpreter(loadModelMapped(context.applicationContext, FACE_MODEL), opts)
            val map = HashMap<Int, Any>(interp.outputTensorCount)
            var lmIdx = 0
            var presIdx = 1
            for (i in 0 until interp.outputTensorCount) {
                val t = interp.getOutputTensor(i)
                map[i] = ByteBuffer.allocateDirect(t.numBytes()).order(ByteOrder.nativeOrder())
                val elems = t.numElements()
                if (elems == 1434) lmIdx = i
                else if (elems == 1 && i != lmIdx) presIdx = i
            }
            faceLandmarksIdx = lmIdx
            facePresenceIdx = presIdx
            faceOutMap = map
            faceInterpreter = interp
            interp
        } catch (_: Throwable) {
            faceDisabled = true
            null
        }
    }

    @Synchronized
    private fun ensureBlendshapes(context: Context): Interpreter? {
        if (blendshapesDisabled) return null
        blendshapesInterpreter?.let { return it }
        return try {
            val opts = Interpreter.Options().apply {
                setNumThreads(2)
                setUseXNNPACK(true)
            }
            Interpreter(loadModelMapped(context.applicationContext, BLENDSHAPES_MODEL), opts)
                .also { blendshapesInterpreter = it }
        } catch (_: Throwable) {
            blendshapesDisabled = true
            null
        }
    }

    @Synchronized
    private fun ensurePose(context: Context): Interpreter? {
        if (poseDisabled) return null
        poseInterpreter?.let { return it }
        return try {
            ensureSharedBuffers()
            val opts = Interpreter.Options().apply {
                setNumThreads(2)
                setUseXNNPACK(true)
            }
            val interp = Interpreter(loadModelMapped(context.applicationContext, POSE_MODEL), opts)
            val map = HashMap<Int, Any>(interp.outputTensorCount)
            var lmIdx = 0
            var presIdx = 1
            for (i in 0 until interp.outputTensorCount) {
                val t = interp.getOutputTensor(i)
                map[i] = ByteBuffer.allocateDirect(t.numBytes()).order(ByteOrder.nativeOrder())
                val elems = t.numElements()
                if (elems == 195) lmIdx = i
                else if (elems == 1) presIdx = i
            }
            poseLandmarksIdx = lmIdx
            posePresenceIdx = presIdx
            poseOutMap = map
            poseInterpreter = interp
            interp
        } catch (_: Throwable) {
            poseDisabled = true
            null
        }
    }

    private fun fillInputBuffer(bitmap: Bitmap): Boolean {
        val inBuf = inputBuf ?: return false
        val px = argbPixels ?: return false
        val scaled = runCatching { Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true) }.getOrNull()
            ?: return false
        return try {
            scaled.getPixels(px, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
            inBuf.rewind()
            for (c in px) {
                inBuf.putFloat(Color.red(c) / 255f)
                inBuf.putFloat(Color.green(c) / 255f)
                inBuf.putFloat(Color.blue(c) / 255f)
            }
            inBuf.rewind()
            true
        } finally {
            if (scaled !== bitmap && !scaled.isRecycled) scaled.recycle()
        }
    }

    @Synchronized
    fun analyzePortraitPrecision(
        context: Context?,
        bitmap: Bitmap,
        personBox: AiNormalizedBox? = null
    ): PortraitPrecisionResult? {
        if (context == null || bitmap.isRecycled || bitmap.width < 64 || bitmap.height < 64) return null

        val now = runCatching { SystemClock.elapsedRealtime() }.getOrDefault(0L)
        if (now > 0L && (now - lastRunMs) < MIN_INFERENCE_INTERVAL_MS && cachedResult != null) {
            return cachedResult
        }

        val roiLeft = ((personBox?.left ?: 0f) - 0.06f).coerceIn(0f, 0.9f)
        val roiTop = ((personBox?.top ?: 0f) - 0.06f).coerceIn(0f, 0.9f)
        val roiRight = ((personBox?.right ?: 1f) + 0.06f).coerceIn(roiLeft + 0.1f, 1f)
        val roiBottom = ((personBox?.bottom ?: 1f) + 0.06f).coerceIn(roiTop + 0.1f, 1f)

        val cropX = (roiLeft * bitmap.width).toInt().coerceIn(0, bitmap.width - 1)
        val cropY = (roiTop * bitmap.height).toInt().coerceIn(0, bitmap.height - 1)
        val cropW = ((roiRight - roiLeft) * bitmap.width).toInt().coerceIn(32, bitmap.width - cropX)
        val cropH = ((roiBottom - roiTop) * bitmap.height).toInt().coerceIn(32, bitmap.height - cropY)

        val roiBmp = if (personBox != null && (cropW < bitmap.width || cropH < bitmap.height)) {
            runCatching { Bitmap.createBitmap(bitmap, cropX, cropY, cropW, cropH) }.getOrDefault(bitmap)
        } else {
            bitmap
        }

        return try {
            if (!fillInputBuffer(roiBmp)) return null
            val inBuf = inputBuf ?: return null

            var hasFace = false
            var eyeX = 0.5f
            var eyeY = 0.33f
            var ear = 0.28f
            var isBlinking = false
            var smileScore = 0f
            var bsBlinkScore = 0f

            ensureFace(context)?.let { faceInterp ->
                val outMap = faceOutMap ?: return@let
                outMap.values.forEach { (it as? ByteBuffer)?.rewind() }
                runCatching {
                    inBuf.rewind()
                    faceInterp.runForMultipleInputsOutputs(arrayOf(inBuf), outMap)
                    val presBuf = outMap[facePresenceIdx] as? ByteBuffer
                    presBuf?.rewind()
                    val rawPres = presBuf?.float ?: 0f
                    val faceScore = if (rawPres in 0f..1f) rawPres else (1f / (1f + exp(-rawPres)))
                    if (faceScore >= 0.50f) {
                        val lmBuf = (outMap[faceLandmarksIdx] as? ByteBuffer) ?: return@runCatching
                        lmBuf.rewind()
                        val coords = FloatArray(1434)
                        lmBuf.asFloatBuffer().get(coords)
                        fun lx(idx: Int) = (coords[idx * 3] / INPUT_SIZE.toFloat()).coerceIn(0f, 1f)
                        fun ly(idx: Int) = (coords[idx * 3 + 1] / INPUT_SIZE.toFloat()).coerceIn(0f, 1f)

                        val lCx = (lx(LEFT_EYE_OUTER) + lx(LEFT_EYE_INNER)) * 0.5f
                        val lCy = (ly(LEFT_EYE_TOP) + ly(LEFT_EYE_BOTTOM)) * 0.5f
                        val rCx = (lx(RIGHT_EYE_OUTER) + lx(RIGHT_EYE_INNER)) * 0.5f
                        val rCy = (ly(RIGHT_EYE_TOP) + ly(RIGHT_EYE_BOTTOM)) * 0.5f

                        val lW = hypot(lx(LEFT_EYE_OUTER) - lx(LEFT_EYE_INNER), ly(LEFT_EYE_OUTER) - ly(LEFT_EYE_INNER)).coerceAtLeast(1e-4f)
                        val lH = hypot(lx(LEFT_EYE_TOP) - lx(LEFT_EYE_BOTTOM), ly(LEFT_EYE_TOP) - ly(LEFT_EYE_BOTTOM))
                        val rW = hypot(lx(RIGHT_EYE_OUTER) - lx(RIGHT_EYE_INNER), ly(RIGHT_EYE_OUTER) - ly(RIGHT_EYE_INNER)).coerceAtLeast(1e-4f)
                        val rH = hypot(lx(RIGHT_EYE_TOP) - lx(RIGHT_EYE_BOTTOM), ly(RIGHT_EYE_TOP) - ly(RIGHT_EYE_BOTTOM))

                        ear = ((lH / lW) + (rH / rW)) * 0.5f
                        ensureBlendshapes(context)?.let { bsInterp ->
                            runCatching {
                                val bsIn = ByteBuffer.allocateDirect(146 * 2 * 4).order(ByteOrder.nativeOrder())
                                for (lmIndex in BLENDSHAPE_LANDMARK_INDICES) {
                                    bsIn.putFloat(coords[lmIndex * 3])
                                    bsIn.putFloat(coords[lmIndex * 3 + 1])
                                }
                                bsIn.rewind()
                                val bsOut = ByteBuffer.allocateDirect(52 * 4).order(ByteOrder.nativeOrder())
                                bsInterp.run(bsIn, bsOut)
                                bsOut.rewind()
                                val scores = FloatArray(52)
                                bsOut.asFloatBuffer().get(scores)
                                val bL = scores[9]; val bR = scores[10]
                                val sL = scores[44]; val sR = scores[45]
                                if (!bL.isNaN() && !bR.isNaN()) {
                                    bsBlinkScore = ((bL + bR) * 0.5f).coerceIn(0f, 1f)
                                }
                                if (!sL.isNaN() && !sR.isNaN()) {
                                    smileScore = ((sL + sR) * 0.5f).coerceIn(0f, 1f)
                                }
                            }
                        }
                        isBlinking = (ear < 0.16f) || (bsBlinkScore >= 0.55f)
                        eyeX = (roiLeft + ((lCx + rCx) * 0.5f) * (roiRight - roiLeft)).coerceIn(0f, 1f)
                        eyeY = (roiTop + ((lCy + rCy) * 0.5f) * (roiBottom - roiTop)).coerceIn(0f, 1f)
                        hasFace = true
                    }
                }
            }

            var hasPose = false
            var shoulderTiltDeg = 0f
            var posePresence = 0f
            val jointYs = ArrayList<Float>(CRITICAL_JOINT_INDICES.size)
            ensurePose(context)?.let { poseInterp ->
                val outMap = poseOutMap ?: return@let
                outMap.values.forEach { (it as? ByteBuffer)?.rewind() }
                runCatching {
                    inBuf.rewind()
                    poseInterp.runForMultipleInputsOutputs(arrayOf(inBuf), outMap)
                    val presBuf = outMap[posePresenceIdx] as? ByteBuffer
                    presBuf?.rewind()
                    val rawPres = presBuf?.float ?: 0f
                    posePresence = if (rawPres in 0f..1f) rawPres else (1f / (1f + exp(-rawPres)))
                    if (posePresence >= 0.50f) {
                        val lmBuf = (outMap[poseLandmarksIdx] as? ByteBuffer) ?: return@runCatching
                        lmBuf.rewind()
                        val data = FloatArray(195)
                        lmBuf.asFloatBuffer().get(data)
                        for (idx in CRITICAL_JOINT_INDICES) {
                            val base = idx * 5
                            val rawVis = data[base + 3]
                            val vis = if (rawVis in 0f..1f) rawVis else (1f / (1f + exp(-rawVis)))
                            if (vis >= 0.55f) {
                                val jy = (data[base + 1] / INPUT_SIZE.toFloat()).coerceIn(0f, 1f)
                                val globalY = (roiTop + jy * (roiBottom - roiTop)).coerceIn(0f, 1f)
                                jointYs.add(globalY)
                            }
                        }
                        val lsBase = 11 * 5
                        val rsBase = 12 * 5
                        val lsVis = if (data[lsBase + 3] in 0f..1f) data[lsBase + 3] else (1f / (1f + exp(-data[lsBase + 3])))
                        val rsVis = if (data[rsBase + 3] in 0f..1f) data[rsBase + 3] else (1f / (1f + exp(-data[rsBase + 3])))
                        if (lsVis >= 0.45f && rsVis >= 0.45f) {
                            val dx = (data[rsBase] - data[lsBase])
                            val dy = (data[rsBase + 1] - data[lsBase + 1])
                            if (kotlin.math.abs(dx) > 4f) {
                                shoulderTiltDeg = Math.toDegrees(kotlin.math.atan2(dy.toDouble(), dx.toDouble())).toFloat()
                            }
                        }
                        hasPose = true
                    }
                }
            }

            lastRunMs = now
            if (!hasFace && !hasPose) {
                cachedResult = null
                return null
            }
            val (tipId, tipEn) = when {
                isBlinking -> "Tunggu sejenak — subjek sedang berkedip" to "Hold a beat — subject is blinking"
                kotlin.math.abs(shoulderTiltDeg) >= 11f -> "Rilekskan & sejajarkan bahu agar postur lebih proporsional" to "Level shoulders slightly for balanced posture"
                hasFace && smileScore < 0.14f && hasPose -> "Arahkan dagu sedikit maju & ekspresi rileks" to "Extend chin gently & keep expression relaxed"
                hasFace && smileScore >= 0.45f -> "Ekspresi natural bagus — kunci fokus mata & jepret" to "Great natural smile — eye focus locked"
                else -> null to null
            }
            val res = PortraitPrecisionResult(
                hasFace = hasFace,
                eyeCenterX = eyeX,
                eyeCenterY = eyeY,
                eyeAspectRatio = ear,
                isBlinking = isBlinking,
                hasPose = hasPose,
                visibleJointYs = jointYs,
                posePresence = posePresence,
                smileScore = smileScore,
                blendshapeBlinkScore = bsBlinkScore,
                shoulderTiltDeg = shoulderTiltDeg,
                postureTipId = tipId,
                postureTipEn = tipEn
            )
            cachedResult = res
            res
        } finally {
            if (roiBmp !== bitmap && !roiBmp.isRecycled) roiBmp.recycle()
        }
    }

    fun refineCropForEyeLockAndJoints(
        cropBox: AiNormalizedBox,
        precision: PortraitPrecisionResult
    ): AiNormalizedBox {
        val left = cropBox.left.coerceIn(0f, 0.95f)
        var top = cropBox.top.coerceIn(0f, 0.95f)
        val right = cropBox.right.coerceIn(left + 0.05f, 1f)
        var bottom = cropBox.bottom.coerceIn(top + 0.05f, 1f)
        val height = (bottom - top).coerceAtLeast(0.05f)

        if (precision.hasFace) {
            val relEyeY = (precision.eyeCenterY - top) / height
            if (relEyeY in 0.08f..0.75f) {
                val targetTop = (precision.eyeCenterY - 0.33f * height).coerceIn(0f, 1f - height)
                val blendedTop = top + (targetTop - top) * 0.55f
                val delta = blendedTop - top
                top = (top + delta).coerceIn(0f, 1f - height)
                bottom = (top + height).coerceIn(top + 0.05f, 1f)
            }
        }

        if (precision.hasPose && precision.visibleJointYs.isNotEmpty()) {
            val margin = 0.035f
            for (jy in precision.visibleJointYs) {
                if (abs(bottom - jy) <= margin) {
                    bottom = if (jy + 0.045f <= 1f) {
                        max(bottom, jy + 0.045f)
                    } else {
                        min(bottom, (jy - 0.045f).coerceAtLeast(top + 0.15f))
                    }
                }
            }
        }

        return AiNormalizedBox(
            left = left,
            top = top,
            right = right,
            bottom = bottom.coerceIn(top + 0.05f, 1f)
        )
    }

    /** v8.7.0 Returns true if a tracked face was detected blinking within [maxAgeMs]. */
    fun isRecentBlinkActive(maxAgeMs: Long = 750L): Boolean {
        val r = cachedResult ?: return false
        if (!r.hasFace || !r.isBlinking) return false
        return (System.currentTimeMillis() - lastRunMs) <= maxAgeMs
    }

    /** v8.7.0 Returns fresh Eye-AF pupil coordinates (x, y) if a face was tracked within [maxAgeMs]. */
    fun getRecentEyeFocus(maxAgeMs: Long = 2800L): Pair<Float, Float>? {
        val r = cachedResult ?: return null
        if (!r.hasFace) return null
        if ((System.currentTimeMillis() - lastRunMs) > maxAgeMs) return null
        return r.eyeCenterX.coerceIn(0.15f, 0.85f) to r.eyeCenterY.coerceIn(0.15f, 0.85f)
    }

    /** v8.7.0 Returns the freshest portrait precision result if within [maxAgeMs]. */
    fun getFreshResult(maxAgeMs: Long = 2800L): PortraitPrecisionResult? {
        val r = cachedResult ?: return null
        return if ((System.currentTimeMillis() - lastRunMs) <= maxAgeMs) r else null
    }
}
