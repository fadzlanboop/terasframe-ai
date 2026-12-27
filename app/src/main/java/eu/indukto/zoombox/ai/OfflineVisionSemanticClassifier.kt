package eu.indukto.zoombox.ai

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/**
 * Offline Vision Semantic Classifier (TerasFrame v6.5.0).
 *
 * Uses Google MediaPipe's full-precision EfficientNet-Lite2 FP32 (`efficientnet_lite2_float32.tflite`,
 * 23.20 MB, 1,000 fine-grained object, food, architecture, and landscape classes) with
 * dynamic FLOAT32 / UINT8 tensor adaptation (`[1, 260, 260, 3]` -> `[1, 1000]` Softmax).
 *
 * Always active offline on Samsung Galaxy A56 & global Android devices to enrich:
 *  - Offline scene/object semantic categorization (Top-3 fine-grained predictions)
 *  - Offline fallback scene understanding when network is unavailable.
 */
object OfflineVisionSemanticClassifier {

    private const val TAG = "OfflineVision1000"
    private const val MODEL_ASSET_PRIMARY = "efficientnet_lite2_float32.tflite"
    private const val MODEL_ASSET_FALLBACK = "efficientnet_lite2_int8.tflite"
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
    private var isFloatInput: Boolean = true

    @Volatile
    private var isFloatOutput: Boolean = true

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
                val modelBuffer = runCatching { loadModelFile(context, MODEL_ASSET_PRIMARY) }
                    .getOrElse { loadModelFile(context, MODEL_ASSET_FALLBACK) }
                val options = Interpreter.Options().apply {
                    setNumThreads(minOf(if (DeviceCompatProfile.detectTier(context).enableHeavyDepth) 4 else 2, ThermalAiGovernor.selectTier(context).maxInferenceThreads))
                    setUseXNNPACK(true)
                }
                labels = context.assets.open(LABELS_ASSET).bufferedReader().useLines { seq ->
                    seq.map { it.trim() }.filter { it.isNotEmpty() }.toList()
                }
                Interpreter(modelBuffer, options).also { itp ->
                    isFloatInput = (itp.getInputTensor(0).dataType() == DataType.FLOAT32)
                    isFloatOutput = (itp.getOutputTensor(0).dataType() == DataType.FLOAT32)
                    interpreter = itp
                    Log.i(TAG, "Loaded $MODEL_ASSET_PRIMARY (floatIn=$isFloatInput, floatOut=$isFloatOutput, ${labels.size} labels)")
                }
            }.onFailure { e ->
                Log.w(TAG, "Failed to initialize $MODEL_ASSET_PRIMARY: ${e.message}")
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

            val inputBuf = if (isFloatInput) {
                ByteBuffer.allocateDirect(INPUT_SIZE * INPUT_SIZE * 3 * 4).order(ByteOrder.nativeOrder()).also { buf ->
                    for (px in pixels) {
                        buf.putFloat((((px shr 16) and 0xFF) - 127.5f) / 127.5f)
                        buf.putFloat((((px shr 8) and 0xFF) - 127.5f) / 127.5f)
                        buf.putFloat(((px and 0xFF) - 127.5f) / 127.5f)
                    }
                    buf.rewind()
                }
            } else {
                ByteBuffer.allocateDirect(INPUT_SIZE * INPUT_SIZE * 3).order(ByteOrder.nativeOrder()).also { buf ->
                    for (px in pixels) {
                        buf.put(((px shr 16) and 0xFF).toByte())
                        buf.put(((px shr 8) and 0xFF).toByte())
                        buf.put((px and 0xFF).toByte())
                    }
                    buf.rewind()
                }
            }

            val scored = ArrayList<Prediction>(labels.size)
            if (isFloatOutput) {
                val outputArr = Array(1) { FloatArray(NUM_CLASSES) }
                synchronized(lock) {
                    itp.run(inputBuf, outputArr)
                }
                val raw = outputArr[0]
                val limit = minOf(raw.size, labels.size)
                for (i in 0 until limit) {
                    val prob = raw[i]
                    if (prob >= 0.06f) {
                        scored.add(Prediction(labels[i], prob))
                    }
                }
            } else {
                val outputArr = Array(1) { ByteArray(NUM_CLASSES) }
                synchronized(lock) {
                    itp.run(inputBuf, outputArr)
                }
                val raw = outputArr[0]
                val limit = minOf(raw.size, labels.size)
                for (i in 0 until limit) {
                    val prob = (raw[i].toInt() and 0xFF) / 256f
                    if (prob >= 0.06f) {
                        scored.add(Prediction(labels[i], prob))
                    }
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
