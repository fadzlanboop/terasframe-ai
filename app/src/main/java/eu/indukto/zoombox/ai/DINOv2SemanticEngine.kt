package eu.indukto.zoombox.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.sqrt

/**
 * v6.6.0 On-Device DINOv2 ViT-S/14 Dense Semantic Vision Foundation Engine (LiteRT).
 *
 * Bundled model: `assets/dinov2_s_fp16.tflite` (42.81 MB, Apache-2.0, Meta DINOv2 ViT-S/14).
 * - Input:  `[1, 3, 448, 448]` FLOAT32 NCHW RGB ImageNet-normalized
 * - Output: `[1, 1024, 384]` FLOAT32 (32x32 spatial grid of 384-dim semantic patch embeddings)
 *
 * Runs once per AI scan to compute [computeSemanticDistinctiveness] for every candidate box,
 * allowing TerasFrame to recognize photogenic non-COCO objects (lamps, fans, latte art, decor,
 * sculptures, architecture) by their deep semantic separation from surrounding walls/tables.
 */
object DINOv2SemanticEngine {
    const val MODEL_ASSET = "dinov2_s_fp16.tflite"
    private const val INPUT_SIZE = 448
    private const val GRID_SIZE = 32
    private const val EMBED_DIM = 384

    data class SemanticGrid(
        val gridSize: Int,
        val dim: Int,
        val tokens: FloatArray
    )

    @Volatile private var interpreter: Interpreter? = null
    @Volatile private var disabled = false
    @Volatile private var lastGlobalEmbedding: FloatArray? = null
    @Volatile private var lastEmbeddingAtMs: Long = 0L

    private var inputBuf: ByteBuffer? = null
    private var outputBuf: ByteBuffer? = null
    private var argbPixels: IntArray? = null

    fun isModelBundled(context: Context): Boolean = runCatching {
        context.assets.openFd(MODEL_ASSET).close()
        true
    }.getOrDefault(false)

    @Synchronized
    private fun ensureInitialized(context: Context): Interpreter? {
        if (disabled) return null
        interpreter?.let { return it }
        if (!isModelBundled(context)) {
            disabled = true
            return null
        }
        return try {
            val afd = context.applicationContext.assets.openFd(MODEL_ASSET)
            val modelBuf: MappedByteBuffer = FileInputStream(afd.fileDescriptor).use { fis ->
                fis.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
            }
            val opts = Interpreter.Options().apply {
                setNumThreads(4)
                setUseXNNPACK(true)
            }
            val interp = Interpreter(modelBuf, opts)
            inputBuf = ByteBuffer.allocateDirect(1 * 3 * INPUT_SIZE * INPUT_SIZE * 4)
                .order(ByteOrder.nativeOrder())
            outputBuf = ByteBuffer.allocateDirect(1 * GRID_SIZE * GRID_SIZE * EMBED_DIM * 4)
                .order(ByteOrder.nativeOrder())
            argbPixels = IntArray(INPUT_SIZE * INPUT_SIZE)
            interpreter = interp
            interp
        } catch (_: Throwable) {
            disabled = true
            null
        }
    }

    /** Extracts a 32x32 dense 384-dim semantic feature grid once per AI scan. */
    @Synchronized
    fun extractPatchGrid(context: Context?, bitmap: Bitmap): SemanticGrid? {
        if (context == null || bitmap.isRecycled || bitmap.width < 64 || bitmap.height < 64) return null
        val t0 = System.nanoTime()
        val interp = ensureInitialized(context) ?: return null
        val inBuf = inputBuf ?: return null
        val outBuf = outputBuf ?: return null
        val px = argbPixels ?: return null
        val scaled = runCatching { Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true) }.getOrNull()
            ?: return null
        return try {
            scaled.getPixels(px, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
            inBuf.rewind()
            // NCHW [1, 3, 448, 448] ImageNet normalized
            for (c in px) {
                inBuf.putFloat((Color.red(c) / 255f - 0.485f) / 0.229f)
            }
            for (c in px) {
                inBuf.putFloat((Color.green(c) / 255f - 0.456f) / 0.224f)
            }
            for (c in px) {
                inBuf.putFloat((Color.blue(c) / 255f - 0.406f) / 0.225f)
            }
            inBuf.rewind()
            outBuf.rewind()
            interp.run(inBuf, outBuf)
            outBuf.rewind()
            val tokens = FloatArray(GRID_SIZE * GRID_SIZE * EMBED_DIM)
            outBuf.asFloatBuffer().get(tokens)
            AiTelemetryTracker.record("DINOv2-ViT-S14", (System.nanoTime() - t0) / 1_000_000f)
            val grid = SemanticGrid(GRID_SIZE, EMBED_DIM, tokens)
            lastGlobalEmbedding = computePooledTasteEmbedding(grid, null)
            lastEmbeddingAtMs = System.currentTimeMillis()
            grid
        } catch (_: Throwable) {
            null
        } finally {
            if (scaled !== bitmap && !scaled.isRecycled) runCatching { scaled.recycle() }
        }
    }

    /**
     * Computes semantic distinctiveness [0..1] of [box] compared to its surrounding background ring
     * in DINOv2 384-dim embedding space (`1 - cosineSimilarity(inside, backgroundRing)`).
     */
    fun computeSemanticDistinctiveness(grid: SemanticGrid, box: AiNormalizedBox): Float {
        val g = grid.gridSize
        val d = grid.dim
        val tokens = grid.tokens
        if (g <= 0 || d <= 0 || tokens.size < g * g * d) return 0f

        val ix0 = (box.left * g).toInt().coerceIn(0, g - 1)
        val ix1 = (box.right * g).toInt().coerceIn(ix0, g - 1)
        val iy0 = (box.top * g).toInt().coerceIn(0, g - 1)
        val iy1 = (box.bottom * g).toInt().coerceIn(iy0, g - 1)

        val ox0 = ((box.left - 0.10f) * g).toInt().coerceIn(0, g - 1)
        val ox1 = ((box.right + 0.10f) * g).toInt().coerceIn(ox0, g - 1)
        val oy0 = ((box.top - 0.10f) * g).toInt().coerceIn(0, g - 1)
        val oy1 = ((box.bottom + 0.10f) * g).toInt().coerceIn(oy0, g - 1)

        val inMean = FloatArray(d)
        val bgMean = FloatArray(d)
        var inCnt = 0
        var bgCnt = 0

        for (y in oy0..oy1) {
            val inY = y in iy0..iy1
            for (x in ox0..ox1) {
                val base = (y * g + x) * d
                if (inY && x in ix0..ix1) {
                    for (k in 0 until d) inMean[k] += tokens[base + k]
                    inCnt++
                } else {
                    for (k in 0 until d) bgMean[k] += tokens[base + k]
                    bgCnt++
                }
            }
        }
        if (inCnt == 0 || bgCnt == 0) return 0f

        var dot = 0f
        var normA = 0f
        var normB = 0f
        for (k in 0 until d) {
            val a = inMean[k] / inCnt
            val b = bgMean[k] / bgCnt
            dot += a * b
            normA += a * a
            normB += b * b
        }
        val denom = sqrt(normA * normB)
        if (denom <= 1e-6f) return 0f
        val cosSim = (dot / denom).coerceIn(-1f, 1f)
        // Typical object-vs-background cosine similarity is 0.25..0.85 -> map to [0..1]
        return ((1f - cosSim) / 0.75f).coerceIn(0f, 1f)
    }

    /**
     * v7.0.0: Pools DINOv2 384-dim patch tokens (inside [box] or full frame if null)
     * into a compact 64-dim L2-normalized visual taste embedding for [OnDeviceMlTasteEngine].
     */
    fun computePooledTasteEmbedding(grid: SemanticGrid, box: AiNormalizedBox? = null): FloatArray? {
        val g = grid.gridSize
        val d = grid.dim
        val tokens = grid.tokens
        if (g <= 0 || d != EMBED_DIM || tokens.size < g * g * d) return null

        val x0 = if (box != null) (box.left * g).toInt().coerceIn(0, g - 1) else 0
        val x1 = if (box != null) (box.right * g).toInt().coerceIn(x0, g - 1) else g - 1
        val y0 = if (box != null) (box.top * g).toInt().coerceIn(0, g - 1) else 0
        val y1 = if (box != null) (box.bottom * g).toInt().coerceIn(y0, g - 1) else g - 1

        val outDim = 64
        val block = d / outDim // 384 / 64 = 6
        val pooled = FloatArray(outDim)
        var count = 0
        for (y in y0..y1) {
            for (x in x0..x1) {
                val base = (y * g + x) * d
                for (o in 0 until outDim) {
                    var sum = 0f
                    val s = base + o * block
                    for (b in 0 until block) sum += tokens[s + b]
                    pooled[o] += sum / block
                }
                count++
            }
        }
        if (count <= 0) return null
        var normSq = 0f
        for (o in 0 until outDim) {
            pooled[o] /= count
            normSq += pooled[o] * pooled[o]
        }
        val norm = sqrt(normSq)
        if (norm <= 1e-6f) return null
        for (o in 0 until outDim) pooled[o] /= norm
        return pooled
    }

    /** Returns the most recent cached 64-dim scene embedding (within [maxAgeMs]) with zero extra inference. */
    fun getRecentSceneEmbedding(maxAgeMs: Long = 90_000L): FloatArray? {
        val emb = lastGlobalEmbedding ?: return null
        if (System.currentTimeMillis() - lastEmbeddingAtMs > maxAgeMs) return null
        return emb
    }
}
