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

/**
 * v6.6.0 On-Device MediaPipe Hand Gesture Auto-Shutter Engine (LiteRT).
 *
 * Bundled official MediaPipe GestureRecognizer sub-models (Apache-2.0):
 * 1. `assets/hand_detector.tflite` (2.23 MB)
 * 2. `assets/hand_landmarks_detector.tflite` (5.23 MB) — `[1, 224, 224, 3]` -> 21x3 landmarks + presence + handedness + world landmarks
 * 3. `assets/gesture_embedder.tflite` (0.52 MB) — `(hand, handedness, world_hand)` -> `[1, 128]`
 * 4. `assets/canned_gesture_classifier.tflite` (0.01 MB) — `[1, 128]` -> 8 gesture probabilities
 *
 * Detects Open Palm (angkat telapak tangan) and Victory (peace sign) with a 2.5s cooldown guard
 * for hands-free shutter triggering across all lenses (including Ultrawide .5x).
 */
object HandGestureShutterEngine {
    const val HAND_DETECTOR_MODEL = "hand_detector.tflite"
    const val HAND_LANDMARKS_MODEL = "hand_landmarks_detector.tflite"
    const val GESTURE_EMBEDDER_MODEL = "gesture_embedder.tflite"
    const val GESTURE_CLASSIFIER_MODEL = "canned_gesture_classifier.tflite"

    private const val INPUT_SIZE = 224
    private const val COOLDOWN_MS = 2500L

    // Official MediaPipe canned gesture class indices
    private const val IDX_OPEN_PALM = 2
    private const val IDX_VICTORY = 6

    enum class ShutterGesture { NONE, OPEN_PALM, VICTORY }

    data class GestureResult(
        val gesture: ShutterGesture,
        val confidence: Float,
        val shouldTriggerShutter: Boolean
    )

    @Volatile private var landmarksInterp: Interpreter? = null
    @Volatile private var embedderInterp: Interpreter? = null
    @Volatile private var classifierInterp: Interpreter? = null
    @Volatile private var disabled = false

    private var lastTriggerMs: Long = 0L

    private fun loadModelMapped(context: Context, assetName: String): MappedByteBuffer {
        val afd = context.assets.openFd(assetName)
        FileInputStream(afd.fileDescriptor).use { fis ->
            return fis.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
        }
    }

    @Synchronized
    private fun ensureInitialized(context: Context): Boolean {
        if (disabled) return false
        if (landmarksInterp != null && embedderInterp != null && classifierInterp != null) return true
        return try {
            val appCtx = context.applicationContext
            val opts = Interpreter.Options().apply {
                setNumThreads(2)
                setUseXNNPACK(true)
            }
            landmarksInterp = Interpreter(loadModelMapped(appCtx, HAND_LANDMARKS_MODEL), opts)
            embedderInterp = Interpreter(loadModelMapped(appCtx, GESTURE_EMBEDDER_MODEL), opts)
            classifierInterp = Interpreter(loadModelMapped(appCtx, GESTURE_CLASSIFIER_MODEL), opts)
            true
        } catch (_: Throwable) {
            disabled = true
            false
        }
    }

    /**
     * Evaluates a camera frame for Open Palm or Victory (peace) hand gesture.
     * Enforces a 2.5s cooldown so hands-free shutter never double-fires.
     */
    @Synchronized
    fun detectShutterGesture(context: Context?, bitmap: Bitmap): GestureResult {
        if (context == null || bitmap.isRecycled || bitmap.width < 64 || bitmap.height < 64) {
            return GestureResult(ShutterGesture.NONE, 0f, false)
        }
        if (!ensureInitialized(context)) return GestureResult(ShutterGesture.NONE, 0f, false)
        val lmInterp = landmarksInterp ?: return GestureResult(ShutterGesture.NONE, 0f, false)
        val embInterp = embedderInterp ?: return GestureResult(ShutterGesture.NONE, 0f, false)
        val clsInterp = classifierInterp ?: return GestureResult(ShutterGesture.NONE, 0f, false)

        val scaled = runCatching { Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true) }.getOrNull()
            ?: return GestureResult(ShutterGesture.NONE, 0f, false)
        return try {
            val px = IntArray(INPUT_SIZE * INPUT_SIZE)
            scaled.getPixels(px, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
            val inBuf = ByteBuffer.allocateDirect(1 * INPUT_SIZE * INPUT_SIZE * 3 * 4).order(ByteOrder.nativeOrder())
            for (c in px) {
                inBuf.putFloat(Color.red(c) / 255f)
                inBuf.putFloat(Color.green(c) / 255f)
                inBuf.putFloat(Color.blue(c) / 255f)
            }
            inBuf.rewind()

            val lmOut = HashMap<Int, Any>(4)
            val outHand = ByteBuffer.allocateDirect(63 * 4).order(ByteOrder.nativeOrder())
            val outPres = ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder())
            val outHanded = ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder())
            val outWorld = ByteBuffer.allocateDirect(63 * 4).order(ByteOrder.nativeOrder())
            lmOut[0] = outHand
            lmOut[1] = outPres
            lmOut[2] = outHanded
            lmOut[3] = outWorld
            lmInterp.runForMultipleInputsOutputs(arrayOf(inBuf), lmOut)

            outPres.rewind()
            val presence = outPres.float
            if (presence < 0.55f) {
                return GestureResult(ShutterGesture.NONE, 0f, false)
            }

            // Normalize 21x3 landmarks to 0..1 for gesture_embedder
            outHand.rewind()
            outWorld.rewind()
            outHanded.rewind()
            val handArr = FloatArray(63)
            val worldArr = FloatArray(63)
            outHand.asFloatBuffer().get(handArr)
            outWorld.asFloatBuffer().get(worldArr)
            val handedness = outHanded.float

            val handIn = ByteBuffer.allocateDirect(63 * 4).order(ByteOrder.nativeOrder())
            for (i in 0 until 63) {
                handIn.putFloat(handArr[i] / INPUT_SIZE.toFloat())
            }
            handIn.rewind()

            val handedIn = ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder())
            handedIn.putFloat(handedness)
            handedIn.rewind()

            val worldIn = ByteBuffer.allocateDirect(63 * 4).order(ByteOrder.nativeOrder())
            for (i in 0 until 63) {
                worldIn.putFloat(worldArr[i])
            }
            worldIn.rewind()

            val embOutBuf = ByteBuffer.allocateDirect(128 * 4).order(ByteOrder.nativeOrder())
            val embOutputs = HashMap<Int, Any>(1)
            embOutputs[0] = embOutBuf
            embInterp.runForMultipleInputsOutputs(arrayOf(handIn, handedIn, worldIn), embOutputs)
            embOutBuf.rewind()

            val clsOutBuf = ByteBuffer.allocateDirect(8 * 4).order(ByteOrder.nativeOrder())
            clsInterp.run(embOutBuf, clsOutBuf)
            clsOutBuf.rewind()
            val probs = FloatArray(8)
            clsOutBuf.asFloatBuffer().get(probs)

            val palmProb = probs[IDX_OPEN_PALM]
            val victoryProb = probs[IDX_VICTORY]
            val (gesture, conf) = when {
                palmProb >= 0.68f && palmProb >= victoryProb -> ShutterGesture.OPEN_PALM to palmProb
                victoryProb >= 0.68f -> ShutterGesture.VICTORY to victoryProb
                else -> ShutterGesture.NONE to 0f
            }

            val now = runCatching { SystemClock.elapsedRealtime() }.getOrDefault(0L)
            val canFire = gesture != ShutterGesture.NONE && (now == 0L || (now - lastTriggerMs) >= COOLDOWN_MS)
            if (canFire && now > 0L) {
                lastTriggerMs = now
            }
            GestureResult(gesture, conf, canFire)
        } catch (_: Throwable) {
            GestureResult(ShutterGesture.NONE, 0f, false)
        } finally {
            if (scaled !== bitmap && !scaled.isRecycled) runCatching { scaled.recycle() }
        }
    }
}
