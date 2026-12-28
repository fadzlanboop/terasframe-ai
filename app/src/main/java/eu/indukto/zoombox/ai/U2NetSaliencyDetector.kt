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
import kotlin.math.min

/**
 * On-Device U2-Net Full FP16 Multi-Blob Salient Object Segmentation Detector powered by Google LiteRT (v6.5.0).
 *
 * Primary bundled model: `assets/u2net_fp16.tflite` (84.14 MB, Full 44M-parameter U2-Net FP16, Apache-2.0).
 * Automatically adapts to NCHW `[1, 3, 320, 320]` (U2-Net Full FP16) or NHWC `[1, 320, 320, 3]` (U2-Net-P)
 * and splits distinct foreground objects via iterative 4-connected component flood-fill on an 80x80 grid
 * so separate items (cup, lamp, fan, decor) are ranked individually instead of merging into one giant box.
 */
object U2NetSaliencyDetector {
    private const val MODEL_ASSET_PRIMARY = "u2net_fp16.tflite"
    private const val MODEL_ASSET_FALLBACK = "u2netp.tflite"
    private const val INPUT_SIZE = 320
    private const val GRID_SIZE = 80
    private const val GRID_STRIDE = INPUT_SIZE / GRID_SIZE // 4

    @Volatile
    private var interpreter: Interpreter? = null
    @Volatile
    private var disabled: Boolean = false

    private var isInputNchw: Boolean = true
    private var fusedOutputIdx: Int = 0
    private var inputBuffer: ByteBuffer? = null
    private var outputBuffers: MutableMap<Int, ByteBuffer>? = null
    private var argbPixels: IntArray? = null

    @Synchronized
    private fun ensureInitialized(context: Context): Interpreter? {
        if (disabled) return null
        interpreter?.let { return it }
        return try {
            val appCtx = context.applicationContext
            val modelBuf = runCatching { loadModelMapped(appCtx, MODEL_ASSET_PRIMARY) }
                .getOrElse { loadModelMapped(appCtx, MODEL_ASSET_FALLBACK) }
            val opts = Interpreter.Options().apply {
                setNumThreads(4)
                setUseXNNPACK(true)
            }
            val interp = Interpreter(modelBuf, opts)
            val inShape = interp.getInputTensor(0).shape()
            isInputNchw = (inShape.size == 4 && inShape[1] == 3)

            val outCount = interp.outputTensorCount
            var bestIdx = 0
            val outMap = HashMap<Int, ByteBuffer>(outCount)
            for (i in 0 until outCount) {
                val t = interp.getOutputTensor(i)
                if (outCount > 1 && t.name().endsWith(":0")) bestIdx = i
                outMap[i] = ByteBuffer.allocateDirect(t.numBytes()).order(ByteOrder.nativeOrder())
            }
            fusedOutputIdx = bestIdx
            outputBuffers = outMap
            inputBuffer = ByteBuffer.allocateDirect(1 * INPUT_SIZE * INPUT_SIZE * 3 * 4)
                .order(ByteOrder.nativeOrder())
            argbPixels = IntArray(INPUT_SIZE * INPUT_SIZE)
            interpreter = interp
            interp
        } catch (_: Throwable) {
            disabled = true
            null
        }
    }

    private fun loadModelMapped(context: Context, assetName: String): MappedByteBuffer {
        val afd = context.assets.openFd(assetName)
        FileInputStream(afd.fileDescriptor).use { fis ->
            return fis.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
        }
    }

    /**
     * Backward-compatible single-hero wrapper returning the strongest salient foreground object.
     */
    @Synchronized
    fun detectSalientHeroBox(context: Context?, bitmap: Bitmap): Pair<AiNormalizedBox, Float>? {
        return detectSalientHeroBoxes(context, bitmap, maxBoxes = 1).firstOrNull()
    }

    /**
     * Runs U2-Net Full FP16 saliency inference once and extracts up to [maxBoxes] distinct salient
     * foreground objects using iterative 4-connected component clustering on an 80x80 grid.
     */
    @Synchronized
    fun detectSalientHeroBoxes(
        context: Context?,
        bitmap: Bitmap,
        maxBoxes: Int = 4
    ): List<Pair<AiNormalizedBox, Float>> {
        if (context == null || bitmap.isRecycled || bitmap.width < 48 || bitmap.height < 48) return emptyList()
        val limit = maxBoxes.coerceIn(1, 8)
        val t0 = System.nanoTime()
        val interp = ensureInitialized(context) ?: return emptyList()
        val inBuf = inputBuffer ?: return emptyList()
        val outMap = outputBuffers ?: return emptyList()
        val px = argbPixels ?: return emptyList()
        val scaled = runCatching { Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true) }.getOrNull()
            ?: return emptyList()
        return try {
            scaled.getPixels(px, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
            var maxVal = 1f
            for (c in px) {
                val r = Color.red(c).toFloat()
                val g = Color.green(c).toFloat()
                val b = Color.blue(c).toFloat()
                if (r > maxVal) maxVal = r
                if (g > maxVal) maxVal = g
                if (b > maxVal) maxVal = b
            }
            inBuf.rewind()
            if (isInputNchw) {
                // NCHW [1, 3, 320, 320] for U2-Net Full FP16
                for (c in px) {
                    inBuf.putFloat(((Color.red(c) / maxVal) - 0.485f) / 0.229f)
                }
                for (c in px) {
                    inBuf.putFloat(((Color.green(c) / maxVal) - 0.456f) / 0.224f)
                }
                for (c in px) {
                    inBuf.putFloat(((Color.blue(c) / maxVal) - 0.406f) / 0.225f)
                }
            } else {
                // NHWC [1, 320, 320, 3] fallback for U2-Net-P
                for (c in px) {
                    inBuf.putFloat(((Color.red(c) / maxVal) - 0.485f) / 0.229f)
                    inBuf.putFloat(((Color.green(c) / maxVal) - 0.456f) / 0.224f)
                    inBuf.putFloat(((Color.blue(c) / maxVal) - 0.406f) / 0.225f)
                }
            }
            inBuf.rewind()
            for (buf in outMap.values) buf.rewind()

            val outputs = HashMap<Int, Any>(outMap.size)
            for ((k, v) in outMap) outputs[k] = v
            interp.runForMultipleInputsOutputs(arrayOf(inBuf), outputs)

            val fused = outMap[fusedOutputIdx] ?: return emptyList()
            fused.rewind()
            val total = INPUT_SIZE * INPUT_SIZE
            val mask = FloatArray(total)
            var mMin = Float.MAX_VALUE
            var mMax = -Float.MAX_VALUE
            for (i in 0 until total) {
                val v = fused.float
                mask[i] = v
                if (v < mMin) mMin = v
                if (v > mMax) mMax = v
            }
            val span = mMax - mMin
            if (span < 0.20f) return emptyList()

            // Downsample 320x320 saliency mask to 80x80 via 4x4 block average
            val grid = FloatArray(GRID_SIZE * GRID_SIZE)
            val blockSamples = (GRID_STRIDE * GRID_STRIDE).toFloat()
            for (gy in 0 until GRID_SIZE) {
                val baseY = gy * GRID_STRIDE
                for (gx in 0 until GRID_SIZE) {
                    val baseX = gx * GRID_STRIDE
                    var sum = 0f
                    for (dy in 0 until GRID_STRIDE) {
                        val row = (baseY + dy) * INPUT_SIZE + baseX
                        for (dx in 0 until GRID_STRIDE) {
                            sum += (mask[row + dx] - mMin) / span
                        }
                    }
                    grid[gy * GRID_SIZE + gx] = sum / blockSamples
                }
            }

            // Iterative 4-connected component flood-fill (zero recursion)
            val threshold = 0.48f
            val visited = BooleanArray(GRID_SIZE * GRID_SIZE)
            val queue = IntArray(GRID_SIZE * GRID_SIZE)
            data class RawBlob(val box: AiNormalizedBox, val conf: Float, val score: Float)
            val blobs = ArrayList<RawBlob>(8)

            for (gy in 0 until GRID_SIZE) {
                for (gx in 0 until GRID_SIZE) {
                    val startIdx = gy * GRID_SIZE + gx
                    if (visited[startIdx] || grid[startIdx] < threshold) continue

                    var head = 0
                    var tail = 0
                    visited[startIdx] = true
                    queue[tail++] = startIdx

                    var minX = gx
                    var maxX = gx
                    var minY = gy
                    var maxY = gy
                    var cellCount = 0
                    var sumSal = 0f

                    while (head < tail) {
                        val cur = queue[head++]
                        val cy = cur / GRID_SIZE
                        val cx = cur % GRID_SIZE
                        val sal = grid[cur]
                        cellCount++
                        sumSal += sal
                        if (cx < minX) minX = cx
                        if (cx > maxX) maxX = cx
                        if (cy < minY) minY = cy
                        if (cy > maxY) maxY = cy

                        if (cx > 0) {
                            val n = cur - 1
                            if (!visited[n] && grid[n] >= threshold) {
                                visited[n] = true
                                queue[tail++] = n
                            }
                        }
                        if (cx < GRID_SIZE - 1) {
                            val n = cur + 1
                            if (!visited[n] && grid[n] >= threshold) {
                                visited[n] = true
                                queue[tail++] = n
                            }
                        }
                        if (cy > 0) {
                            val n = cur - GRID_SIZE
                            if (!visited[n] && grid[n] >= threshold) {
                                visited[n] = true
                                queue[tail++] = n
                            }
                        }
                        if (cy < GRID_SIZE - 1) {
                            val n = cur + GRID_SIZE
                            if (!visited[n] && grid[n] >= threshold) {
                                visited[n] = true
                                queue[tail++] = n
                            }
                        }
                    }

                    // Ignore tiny speckle noise (< 18 cells ≈ 0.28% of frame)
                    if (cellCount < 18) continue

                    val left = (minX.toFloat() / GRID_SIZE).coerceIn(0.01f, 0.93f)
                    val right = ((maxX + 1).toFloat() / GRID_SIZE).coerceIn(left + 0.06f, 0.99f)
                    val top = (minY.toFloat() / GRID_SIZE).coerceIn(0.01f, 0.93f)
                    val bottom = ((maxY + 1).toFloat() / GRID_SIZE).coerceIn(top + 0.06f, 0.99f)
                    val box = AiNormalizedBox(top = top, left = left, bottom = bottom, right = right).clamped()
                    val area = box.width * box.height

                    // Reject tiny slivers, full-frame haze (>65%), or bottom floor-only strips
                    if (box.width < 0.06f || box.height < 0.06f) continue
                    if (area < 0.012f || area > 0.65f) continue
                    if (box.centerY > 0.80f && box.height < 0.28f) continue

                    val meanSal = sumSal / cellCount
                    val conf = (0.60f + (meanSal - threshold) * 0.68f).coerceIn(0.60f, 0.94f)
                    val areaBoost = if (area in 0.03f..0.42f) 1.0f else 0.72f
                    val rankScore = meanSal * areaBoost * (0.45f + min(area * 2.2f, 0.55f))
                    blobs.add(RawBlob(box, conf, rankScore))
                }
            }

            AiTelemetryTracker.record("U2Net-Full-FP16", (System.nanoTime() - t0) / 1_000_000f)
            blobs.sortedByDescending { it.score }
                .take(limit)
                .map { it.box to it.conf }
        } catch (_: Throwable) {
            emptyList()
        } finally {
            if (scaled !== bitmap) runCatching { scaled.recycle() }
        }
    }

    /**
     * v8.7.0 Extracts a normalized [0..1] saliency grid (gridSize x gridSize) using the
     * already-loaded U2-Net FP16 model for natural post-capture Subject Pop-Out.
     */
    @Synchronized
    fun extractSaliencyGrid(context: Context?, bitmap: Bitmap, gridSize: Int = 64): FloatArray? {
        if (context == null || bitmap.isRecycled) return null
        val interp = ensureInitialized(context) ?: return null
        val inBuf = inputBuffer ?: return null
        val outMap = outputBuffers ?: return null
        val px = argbPixels ?: return null
        val scaled = runCatching { Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true) }.getOrNull()
            ?: return null
        return try {
            scaled.getPixels(px, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
            var maxVal = 1f
            for (c in px) {
                val r = Color.red(c).toFloat()
                val g = Color.green(c).toFloat()
                val b = Color.blue(c).toFloat()
                if (r > maxVal) maxVal = r
                if (g > maxVal) maxVal = g
                if (b > maxVal) maxVal = b
            }
            inBuf.rewind()
            if (isInputNchw) {
                for (c in px) inBuf.putFloat(((Color.red(c) / maxVal) - 0.485f) / 0.229f)
                for (c in px) inBuf.putFloat(((Color.green(c) / maxVal) - 0.456f) / 0.224f)
                for (c in px) inBuf.putFloat(((Color.blue(c) / maxVal) - 0.406f) / 0.225f)
            } else {
                for (c in px) {
                    inBuf.putFloat(((Color.red(c) / maxVal) - 0.485f) / 0.229f)
                    inBuf.putFloat(((Color.green(c) / maxVal) - 0.456f) / 0.224f)
                    inBuf.putFloat(((Color.blue(c) / maxVal) - 0.406f) / 0.225f)
                }
            }
            inBuf.rewind()
            for (buf in outMap.values) buf.rewind()
            val outputs = HashMap<Int, Any>(outMap.size)
            for ((k, v) in outMap) outputs[k] = v
            interp.runForMultipleInputsOutputs(arrayOf(inBuf), outputs)
            val fused = outMap[fusedOutputIdx] ?: return null
            fused.rewind()
            val total = INPUT_SIZE * INPUT_SIZE
            val mask = FloatArray(total)
            var mMin = Float.MAX_VALUE
            var mMax = -Float.MAX_VALUE
            for (i in 0 until total) {
                val v = fused.float
                mask[i] = v
                if (v < mMin) mMin = v
                if (v > mMax) mMax = v
            }
            val span = mMax - mMin
            if (span < 0.20f) return null
            val gSize = gridSize.coerceIn(16, 80)
            val outGrid = FloatArray(gSize * gSize)
            for (gy in 0 until gSize) {
                val sy = ((gy + 0.5f) * INPUT_SIZE / gSize).toInt().coerceIn(0, INPUT_SIZE - 1)
                val rowOff = sy * INPUT_SIZE
                for (gx in 0 until gSize) {
                    val sx = ((gx + 0.5f) * INPUT_SIZE / gSize).toInt().coerceIn(0, INPUT_SIZE - 1)
                    outGrid[gy * gSize + gx] = ((mask[rowOff + sx] - mMin) / span).coerceIn(0f, 1f)
                }
            }
            outGrid
        } catch (_: Throwable) {
            null
        } finally {
            if (scaled !== bitmap && !scaled.isRecycled) scaled.recycle()
        }
    }
}
