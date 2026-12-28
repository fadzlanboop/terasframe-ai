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
import kotlin.math.max
import kotlin.math.min

/**
 * LiteRT wrapper for Depth Anything V2 Small INT8 (`depth_anything_v2_small_wi8_afp32.tflite`, ~27.7 MB).
 * v6.4.0 adds reusable normalized [DepthMap] (86x65) + [computeForegroundPop] so depth inference
 * runs once per AI scan and scores how cleanly each candidate stands out against its background.
 * Safely degrades to unavailable (`null`) if optional model asset is not bundled.
 */
object DepthAnythingV2Estimator {
    const val MODEL_ASSET = "depth_anything_v2_small_wi8_afp32.tflite"
    private const val INPUT_W = 686
    private const val INPUT_H = 518
    private const val MAP_W = 86
    private const val MAP_H = 65

    /** Compact normalized depth map (0f = farthest background, 1f = nearest foreground). */
    data class DepthMap(
        val width: Int,
        val height: Int,
        val data: FloatArray
    )

    @Volatile
    private var interpreter: Interpreter? = null
    @Volatile
    private var disabled = false
    private var cachedPx: IntArray? = null
    private var cachedInBuf: ByteBuffer? = null
    private var cachedOutBuf: ByteBuffer? = null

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
            Interpreter(modelBuf, opts).also { interpreter = it }
        } catch (_: Throwable) {
            disabled = true
            null
        }
    }

    /**
     * Runs Depth Anything V2 once and returns a normalized compact [DepthMap] (86x65) where
     * values are scaled to 0..1 (1 = nearest foreground, 0 = farthest background).
     */
    @Synchronized
    fun estimateDepthMap(context: Context?, bitmap: Bitmap): DepthMap? {
        if (context == null || bitmap.isRecycled) return null
        val t0 = System.nanoTime()
        val interp = ensureInitialized(context) ?: return null
        val scaled = runCatching { Bitmap.createScaledBitmap(bitmap, INPUT_W, INPUT_H, true) }.getOrNull()
            ?: return null
        return try {
            val px = cachedPx ?: IntArray(INPUT_W * INPUT_H).also { cachedPx = it }
            scaled.getPixels(px, 0, INPUT_W, 0, 0, INPUT_W, INPUT_H)
            val inBuf = cachedInBuf ?: ByteBuffer.allocateDirect(3 * INPUT_H * INPUT_W * 4)
                .order(ByteOrder.nativeOrder()).also { cachedInBuf = it }
            val outBuf = cachedOutBuf ?: ByteBuffer.allocateDirect(INPUT_H * INPUT_W * 4)
                .order(ByteOrder.nativeOrder()).also { cachedOutBuf = it }
            inBuf.clear()
            // NCHW normalized RGB
            for (c in 0..2) {
                for (i in px.indices) {
                    val col = px[i]
                    val v = when (c) {
                        0 -> Color.red(col) / 255f
                        1 -> Color.green(col) / 255f
                        else -> Color.blue(col) / 255f
                    }
                    inBuf.putFloat((v - 0.5f) / 0.5f)
                }
            }
            inBuf.rewind()
            outBuf.clear()
            interp.run(inBuf, outBuf)
            outBuf.rewind()

            val grid = FloatArray(MAP_W * MAP_H)
            var minD = Float.MAX_VALUE
            var maxD = -Float.MAX_VALUE
            for (my in 0 until MAP_H) {
                val srcY = ((my + 0.5f) * INPUT_H / MAP_H).toInt().coerceIn(0, INPUT_H - 1)
                val rowOff = srcY * INPUT_W
                for (mx in 0 until MAP_W) {
                    val srcX = ((mx + 0.5f) * INPUT_W / MAP_W).toInt().coerceIn(0, INPUT_W - 1)
                    val d = outBuf.getFloat((rowOff + srcX) * 4)
                    grid[my * MAP_W + mx] = d
                    if (d < minD) minD = d
                    if (d > maxD) maxD = d
                }
            }
            val span = (maxD - minD).coerceAtLeast(1e-5f)
            for (i in grid.indices) {
                grid[i] = ((grid[i] - minD) / span).coerceIn(0f, 1f)
            }
            AiTelemetryTracker.record("DepthAnythingV2", (System.nanoTime() - t0) / 1_000_000f)
            DepthMap(MAP_W, MAP_H, grid)
        } catch (_: Throwable) {
            null
        } finally {
            if (scaled !== bitmap) runCatching { scaled.recycle() }
        }
    }

    /**
     * Computes foreground separation pop [0..1] for [box] by comparing mean depth inside [box]
     * against mean depth in its surrounding padded ring (margin = 0.08 normalized).
     * Higher values indicate a crisp subject standing cleanly in front of the background.
     */
    fun computeForegroundPop(depthMap: DepthMap, box: AiNormalizedBox): Float {
        val mw = depthMap.width
        val mh = depthMap.height
        val data = depthMap.data
        if (mw <= 0 || mh <= 0 || data.size < mw * mh) return 0f

        val ix0 = (box.left * mw).toInt().coerceIn(0, mw - 1)
        val ix1 = (box.right * mw).toInt().coerceIn(ix0, mw - 1)
        val iy0 = (box.top * mh).toInt().coerceIn(0, mh - 1)
        val iy1 = (box.bottom * mh).toInt().coerceIn(iy0, mh - 1)

        val ox0 = ((box.left - 0.08f) * mw).toInt().coerceIn(0, mw - 1)
        val ox1 = ((box.right + 0.08f) * mw).toInt().coerceIn(ox0, mw - 1)
        val oy0 = ((box.top - 0.08f) * mh).toInt().coerceIn(0, mh - 1)
        val oy1 = ((box.bottom + 0.08f) * mh).toInt().coerceIn(oy0, mh - 1)

        var inSum = 0f
        var inCnt = 0
        var ringSum = 0f
        var ringCnt = 0

        for (y in oy0..oy1) {
            val row = y * mw
            val inY = y in iy0..iy1
            for (x in ox0..ox1) {
                val d = data[row + x]
                if (inY && x in ix0..ix1) {
                    inSum += d
                    inCnt++
                } else {
                    ringSum += d
                    ringCnt++
                }
            }
        }
        if (inCnt == 0 || ringCnt == 0) return 0f
        val diff = (inSum / inCnt) - (ringSum / ringCnt)
        // Map typical separation [-0.15..+0.45] smoothly to [0..1]
        return ((diff + 0.08f) / 0.45f).coerceIn(0f, 1f)
    }

    /** Returns normalized 0..1 depth stats (near, mid, far ratios) for 3-layer framing. */
    @Synchronized
    fun estimateLayerRatios(context: Context?, bitmap: Bitmap): FloatArray? {
        val map = estimateDepthMap(context, bitmap) ?: return null
        var near = 0
        var mid = 0
        var far = 0
        for (n in map.data) {
            when {
                n >= 0.66f -> near++
                n >= 0.33f -> mid++
                else -> far++
            }
        }
        val tot = map.data.size.coerceAtLeast(1).toFloat()
        return floatArrayOf(near / tot, mid / tot, far / tot)
    }
}
