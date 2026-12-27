package eu.indukto.zoombox.ai

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/**
 * Offline Vision Semantic Classifier (TerasFrame v5.7.0).
 *
 * Uses Google MediaPipe's official EfficientNet-Lite2 INT8 (`efficientnet_lite2_int8.tflite`,
 * 6.83 MB, 1,000 fine-grained object, food, architecture, and landscape classes) with
 * native uint8 NHWC input [1, 260, 260, 3] and uint8 output [1, 1000] (scale 1/256).
 *
 * Always active offline on Samsung Galaxy A56 & global Android devices to enrich:
 *  - Offline -> Online REST Vision AI prompt context (Top-3 fine-grained scene/object semantics)
 *  - Offline fallback scene categorization when network is unavailable.
 */
object OfflineVisionSemanticClassifier {

    private const val TAG = "OfflineVision1000"
    private const val MODEL_ASSET = "efficientnet_lite2_int8.tflite"
    private const val LABELS_ASSET = "imagenet_labels_1000.txt"
    private const val INPUT_SIZE = 260
    private const val NUM_CLASSES = 1000

    data class Prediction(
        val label: String,
        val probability: Float
    )

    @Volatile
    private var interpreter: Interpreter? = null

    @Volatile
    private var labels: List<String> = emptyList()

    @Volatile
    private var initAttempted = false

    private val lock = Any()

    private fun ensureInitialized(context: Context): Interpreter? {
        interpreter?.let { return it }
        if (initAttempted) return null
        synchronized(lock) {
            interpreter?.let { return it }
            if (initAttempted) return null
            initAttempted = true
            return runCatching {
                val modelBuffer = loadModelFile(context, MODEL_ASSET)
                val options = Interpreter.Options().apply {
                    setNumThreads(minOf(if (DeviceCompatProfile.detectTier(context).enableHeavyDepth) 4 else 2, ThermalAiGovernor.selectTier(context).maxInferenceThreads))
                }
                labels = context.assets.open(LABELS_ASSET).bufferedReader().useLines { seq ->
                    seq.map { it.trim() }.filter { it.isNotEmpty() }.toList()
                }
                Interpreter(modelBuffer, options).also {
                    interpreter = it
                    Log.i(TAG, "Loaded $MODEL_ASSET (${labels.size} labels)")
                }
            }.onFailure { e ->
                Log.w(TAG, "Failed to initialize $MODEL_ASSET: ${e.message}")
            }.getOrNull()
        }
    }

    private fun loadModelFile(context: Context, assetName: String): MappedByteBuffer {
        val afd = context.assets.openFd(assetName)
        FileInputStream(afd.fileDescriptor).use { fis ->
            return fis.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
        }
    }

    /**
     * Classifies a bitmap offline and returns the Top-K fine-grained semantic predictions.
     */
    fun classifyTopK(context: Context, bitmap: Bitmap, topK: Int = 3): List<Prediction> {
        val itp = ensureInitialized(context) ?: return emptyList()
        if (labels.isEmpty()) return emptyList()
        val scaled = if (bitmap.width == INPUT_SIZE && bitmap.height == INPUT_SIZE) {
            bitmap
        } else {
            Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true)
        }
        return try {
            val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
            scaled.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)

            val inputBuf = ByteBuffer.allocateDirect(INPUT_SIZE * INPUT_SIZE * 3).order(ByteOrder.nativeOrder())
            for (px in pixels) {
                inputBuf.put(((px shr 16) and 0xFF).toByte())
                inputBuf.put(((px shr 8) and 0xFF).toByte())
                inputBuf.put((px and 0xFF).toByte())
            }
            inputBuf.rewind()

            val outputArr = Array(1) { ByteArray(NUM_CLASSES) }
            synchronized(lock) {
                itp.run(inputBuf, outputArr)
            }
            val raw = outputArr[0]
            val limit = minOf(raw.size, labels.size)
            val scored = ArrayList<Prediction>(limit)
            for (i in 0 until limit) {
                val prob = (raw[i].toInt() and 0xFF) / 256f
                if (prob >= 0.06f) {
                    scored.add(Prediction(labels[i], prob))
                }
            }
            scored.sortByDescending { it.probability }
            scored.take(topK.coerceIn(1, 5))
        } catch (e: Throwable) {
            Log.w(TAG, "Inference failed: ${e.message}")
            emptyList()
        } finally {
            if (scaled !== bitmap) {
                runCatching { scaled.recycle() }
            }
        }
    }
}
