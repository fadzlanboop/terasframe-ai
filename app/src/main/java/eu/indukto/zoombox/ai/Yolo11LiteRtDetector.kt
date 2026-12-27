package eu.indukto.zoombox.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * On-Device YOLO11m INT8 Detector powered by Google LiteRT + XNNPACK (v6.4.0).
 *
 * Primary bundled model: `assets/yolo11m_int8.tflite` (20 MB Arm-optimized INT8 YOLO11m, COCO 80 classes)
 * with automatic fallback to `assets/yolo11n_int8.tflite` on GLOBAL_LOW_RAM devices.
 * Excels at detecting distant / fast-moving people, vehicles (motorcycles, cars, bicycles, buses),
 * animals, and sports objects at 640x640 letterboxed resolution.
 *
 * Dynamically adapts to the loaded model's exact tensor layout (NCHW [1,3,640,640] or
 * NHWC [1,640,640,3]), input quantization (INT8 / UINT8 / FLOAT32), and output shape
 * ([1,84,8400] or [1,8400,84]).
 */
class Yolo11LiteRtDetector(context: Context) {

    private val appContext = context.applicationContext

    @Volatile
    private var interpreter: Interpreter? = null

    @Volatile
    private var disabled: Boolean = false

    private var inputW = 640
    private var inputH = 640
    private var isNchw = true
    private var inputDataType: DataType = DataType.INT8
    private var inputScale = 1f / 255f
    private var inputZeroPoint = -128

    private var outputDataType: DataType = DataType.FLOAT32
    private var outputScale = 1f
    private var outputZeroPoint = 0
    private var outputDim1 = 84
    private var outputDim2 = 8400

    // Reusable buffers to avoid GC spikes during 18Hz live tracking
    private var letterboxBitmap: Bitmap? = null
    private var letterboxCanvas: Canvas? = null
    private val letterboxPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private var argbPixels: IntArray? = null
    private var inputBuffer: ByteBuffer? = null
    private var outputBuffer: ByteBuffer? = null
    private var outputBuffer2: ByteBuffer? = null
    private var isDualOutput: Boolean = false
    private var output2DataType: DataType = DataType.FLOAT32
    private var output2Scale: Float = 1f
    private var output2ZeroPoint: Int = 0
    private var output2Dim1: Int = 80
    private var output2Dim2: Int = 8400

    companion object {
        private const val MODEL_ASSET_PRIMARY = "yolo11m_int8.tflite"
        private const val MODEL_ASSET = "yolo11n_int8.tflite"
        private const val LOW_CONF_THRESHOLD = 0.14f // ByteTrack Stage-2 floor
        private const val NMS_IOU_THRESHOLD = 0.55f
        private const val MAX_CANDIDATES = 180
        private const val MAX_DETECTIONS = 24
        private val LETTERBOX_BG = Color.rgb(114, 114, 114)
    }

    @Synchronized
    private fun ensureInitialized(): Interpreter? {
        if (disabled) return null
        interpreter?.let { return it }
        return try {
            val tier = DeviceCompatProfile.detectTier(appContext)
            val preferMedium = tier != DeviceCompatProfile.DeviceTier.GLOBAL_LOW_RAM
            val modelBuf = if (preferMedium) {
                runCatching { loadModelMapped(appContext, MODEL_ASSET_PRIMARY) }
                    .getOrElse { loadModelMapped(appContext, MODEL_ASSET) }
            } else {
                loadModelMapped(appContext, MODEL_ASSET)
            }
            val opts = Interpreter.Options().apply {
                setNumThreads(4)
                setUseXNNPACK(true)
            }
            val interp = Interpreter(modelBuf, opts)

            val inTensor = interp.getInputTensor(0)
            val inShape = inTensor.shape()
            // Support both NCHW [1, 3, H, W] and NHWC [1, H, W, 3]
            if (inShape.size == 4 && inShape[1] == 3) {
                isNchw = true
                inputH = inShape[2]
                inputW = inShape[3]
            } else if (inShape.size == 4 && inShape[3] == 3) {
                isNchw = false
                inputH = inShape[1]
                inputW = inShape[2]
            }
            inputDataType = inTensor.dataType()
            val inQuant = inTensor.quantizationParams()
            if (inQuant.scale > 0f) {
                inputScale = inQuant.scale
                inputZeroPoint = inQuant.zeroPoint
            }

            val outTensor = interp.getOutputTensor(0)
            val outShape = outTensor.shape()
            if (outShape.size == 3) {
                outputDim1 = outShape[1]
                outputDim2 = outShape[2]
            }
            outputDataType = outTensor.dataType()
            val outQuant = outTensor.quantizationParams()
            if (outQuant.scale > 0f) {
                outputScale = outQuant.scale
                outputZeroPoint = outQuant.zeroPoint
            }

            val lb = Bitmap.createBitmap(inputW, inputH, Bitmap.Config.ARGB_8888)
            letterboxBitmap = lb
            letterboxCanvas = Canvas(lb)
            argbPixels = IntArray(inputW * inputH)

            val inBytesPerElem = if (inputDataType == DataType.FLOAT32) 4 else 1
            inputBuffer = ByteBuffer.allocateDirect(1 * 3 * inputW * inputH * inBytesPerElem)
                .order(ByteOrder.nativeOrder())

            val outBytesPerElem = if (outputDataType == DataType.FLOAT32) 4 else 1
            outputBuffer = ByteBuffer.allocateDirect(1 * outputDim1 * outputDim2 * outBytesPerElem)
                .order(ByteOrder.nativeOrder())

            isDualOutput = interp.outputTensorCount >= 2
            if (isDualOutput) {
                val out2 = interp.getOutputTensor(1)
                val out2Shape = out2.shape()
                if (out2Shape.size == 3) {
                    output2Dim1 = out2Shape[1]
                    output2Dim2 = out2Shape[2]
                }
                output2DataType = out2.dataType()
                val q2 = out2.quantizationParams()
                if (q2.scale > 0f) {
                    output2Scale = q2.scale
                    output2ZeroPoint = q2.zeroPoint
                }
                val out2Bytes = if (output2DataType == DataType.FLOAT32) 4 else 1
                outputBuffer2 = ByteBuffer.allocateDirect(1 * output2Dim1 * output2Dim2 * out2Bytes)
                    .order(ByteOrder.nativeOrder())
            }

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
            val channel = fis.channel
            return channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
        }
    }

    @Synchronized
    fun detect(frame: Bitmap): List<KalmanByteTracker.Detection> {
        if (frame.isRecycled || frame.width < 16 || frame.height < 16) return emptyList()
        val interp = ensureInitialized() ?: return emptyList()
        val lb = letterboxBitmap ?: return emptyList()
        val canvas = letterboxCanvas ?: return emptyList()
        val pixels = argbPixels ?: return emptyList()
        val inBuf = inputBuffer ?: return emptyList()
        val outBuf = outputBuffer ?: return emptyList()

        return try {
            val srcW = frame.width
            val srcH = frame.height
            val scale = min(inputW.toFloat() / srcW.toFloat(), inputH.toFloat() / srcH.toFloat())
            val newW = (srcW * scale).roundToInt().coerceIn(1, inputW)
            val newH = (srcH * scale).roundToInt().coerceIn(1, inputH)
            val padX = (inputW - newW) / 2
            val padY = (inputH - newH) / 2

            canvas.drawColor(LETTERBOX_BG)
            val dstRect = Rect(padX, padY, padX + newW, padY + newH)
            canvas.drawBitmap(frame, null, dstRect, letterboxPaint)
            lb.getPixels(pixels, 0, inputW, 0, 0, inputW, inputH)

            fillInputBuffer(pixels, inBuf)
            val t0 = System.nanoTime()
            if (isDualOutput) {
                val outBuf2 = outputBuffer2 ?: return emptyList()
                outBuf.rewind()
                outBuf2.rewind()
                interp.runForMultipleInputsOutputs(arrayOf<Any>(inBuf), mapOf(0 to outBuf, 1 to outBuf2))
                outBuf.rewind()
                outBuf2.rewind()
                AiTelemetryTracker.record("YOLO11m", (System.nanoTime() - t0) / 1_000_000f)
                decodeDualYoloOutput(outBuf, outBuf2, srcW, srcH, scale, padX, padY)
            } else {
                outBuf.rewind()
                interp.run(inBuf, outBuf)
                outBuf.rewind()
                AiTelemetryTracker.record("YOLO11n", (System.nanoTime() - t0) / 1_000_000f)
                decodeYoloOutput(outBuf, srcW, srcH, scale, padX, padY)
            }
        } catch (_: Throwable) {
            emptyList()
        }
    }

    private fun fillInputBuffer(pixels: IntArray, inBuf: ByteBuffer) {
        inBuf.rewind()
        val count = inputW * inputH
        val inv255 = 1f / 255f
        val invScale = if (inputScale > 0f) 1f / inputScale else 255f
        val zp = inputZeroPoint

        when (inputDataType) {
            DataType.INT8 -> {
                if (isNchw) {
                    // Plane 0: R, Plane 1: G, Plane 2: B
                    for (i in 0 until count) {
                        val r = ((pixels[i] ushr 16) and 0xFF) * inv255
                        inBuf.put((r * invScale + zp).roundToInt().coerceIn(-128, 127).toByte())
                    }
                    for (i in 0 until count) {
                        val g = ((pixels[i] ushr 8) and 0xFF) * inv255
                        inBuf.put((g * invScale + zp).roundToInt().coerceIn(-128, 127).toByte())
                    }
                    for (i in 0 until count) {
                        val b = (pixels[i] and 0xFF) * inv255
                        inBuf.put((b * invScale + zp).roundToInt().coerceIn(-128, 127).toByte())
                    }
                } else {
                    for (i in 0 until count) {
                        val p = pixels[i]
                        val r = ((p ushr 16) and 0xFF) * inv255
                        val g = ((p ushr 8) and 0xFF) * inv255
                        val b = (p and 0xFF) * inv255
                        inBuf.put((r * invScale + zp).roundToInt().coerceIn(-128, 127).toByte())
                        inBuf.put((g * invScale + zp).roundToInt().coerceIn(-128, 127).toByte())
                        inBuf.put((b * invScale + zp).roundToInt().coerceIn(-128, 127).toByte())
                    }
                }
            }
            DataType.UINT8 -> {
                if (isNchw) {
                    for (i in 0 until count) {
                        val r = ((pixels[i] ushr 16) and 0xFF) * inv255
                        inBuf.put((r * invScale + zp).roundToInt().coerceIn(0, 255).toByte())
                    }
                    for (i in 0 until count) {
                        val g = ((pixels[i] ushr 8) and 0xFF) * inv255
                        inBuf.put((g * invScale + zp).roundToInt().coerceIn(0, 255).toByte())
                    }
                    for (i in 0 until count) {
                        val b = (pixels[i] and 0xFF) * inv255
                        inBuf.put((b * invScale + zp).roundToInt().coerceIn(0, 255).toByte())
                    }
                } else {
                    for (i in 0 until count) {
                        val p = pixels[i]
                        val r = ((p ushr 16) and 0xFF) * inv255
                        val g = ((p ushr 8) and 0xFF) * inv255
                        val b = (p and 0xFF) * inv255
                        inBuf.put((r * invScale + zp).roundToInt().coerceIn(0, 255).toByte())
                        inBuf.put((g * invScale + zp).roundToInt().coerceIn(0, 255).toByte())
                        inBuf.put((b * invScale + zp).roundToInt().coerceIn(0, 255).toByte())
                    }
                }
            }
            else -> {
                // FLOAT32 [0..1]
                if (isNchw) {
                    for (i in 0 until count) inBuf.putFloat(((pixels[i] ushr 16) and 0xFF) * inv255)
                    for (i in 0 until count) inBuf.putFloat(((pixels[i] ushr 8) and 0xFF) * inv255)
                    for (i in 0 until count) inBuf.putFloat((pixels[i] and 0xFF) * inv255)
                } else {
                    for (i in 0 until count) {
                        val p = pixels[i]
                        inBuf.putFloat(((p ushr 16) and 0xFF) * inv255)
                        inBuf.putFloat(((p ushr 8) and 0xFF) * inv255)
                        inBuf.putFloat((p and 0xFF) * inv255)
                    }
                }
            }
        }
        inBuf.rewind()
    }

    private fun decodeYoloOutput(
        outBuf: ByteBuffer,
        srcW: Int,
        srcH: Int,
        scale: Float,
        padX: Int,
        padY: Int
    ): List<KalmanByteTracker.Detection> {
        // Standard YOLO11 output is [1, 84, 8400] (channelsFirst = true)
        val channelsFirst = outputDim1 < outputDim2
        val numChannels = if (channelsFirst) outputDim1 else outputDim2
        val numAnchors = if (channelsFirst) outputDim2 else outputDim1
        val numClasses = (numChannels - 4).coerceAtLeast(1)

        val floatView = if (outputDataType == DataType.FLOAT32) outBuf.asFloatBuffer() else null

        fun readVal(ch: Int, anchor: Int): Float {
            val idx = if (channelsFirst) ch * numAnchors + anchor else anchor * numChannels + ch
            return when (outputDataType) {
                DataType.FLOAT32 -> floatView!!.get(idx)
                DataType.INT8 -> (outBuf.get(idx).toInt() - outputZeroPoint) * outputScale
                DataType.UINT8 -> ((outBuf.get(idx).toInt() and 0xFF) - outputZeroPoint) * outputScale
                else -> 0f
            }
        }

        val raw = ArrayList<KalmanByteTracker.Detection>(32)
        for (a in 0 until numAnchors) {
            var bestScore = LOW_CONF_THRESHOLD
            var bestCls = -1
            for (c in 0 until numClasses) {
                val sc = readVal(4 + c, a)
                if (sc > bestScore) {
                    bestScore = sc
                    bestCls = c
                }
            }
            if (bestCls < 0) continue

            var bx = readVal(0, a)
            var by = readVal(1, a)
            var bw = readVal(2, a)
            var bh = readVal(3, a)

            // Auto-detect whether model outputs pixel [0..640] or normalized [0..1]
            if (bx <= 2.0f && by <= 2.0f && bw <= 2.0f && bh <= 2.0f) {
                bx *= inputW.toFloat()
                by *= inputH.toFloat()
                bw *= inputW.toFloat()
                bh *= inputH.toFloat()
            }

            // Un-letterbox back to normalized [0..1] original viewfinder frame
            val x1Px = ((bx - bw * 0.5f) - padX) / scale
            val y1Px = ((by - bh * 0.5f) - padY) / scale
            val x2Px = ((bx + bw * 0.5f) - padX) / scale
            val y2Px = ((by + bh * 0.5f) - padY) / scale

            val nL = (x1Px / srcW.toFloat()).coerceIn(0f, 1f)
            val nT = (y1Px / srcH.toFloat()).coerceIn(0f, 1f)
            val nR = (x2Px / srcW.toFloat()).coerceIn(0f, 1f)
            val nB = (y2Px / srcH.toFloat()).coerceIn(0f, 1f)
            if (nR - nL < 0.015f || nB - nT < 0.015f) continue

            raw.add(
                KalmanByteTracker.Detection(
                    left = nL,
                    top = nT,
                    right = nR,
                    bottom = nB,
                    score = bestScore.coerceIn(0f, 1f),
                    classId = bestCls,
                    source = KalmanByteTracker.Source.YOLO
                )
            )
            if (raw.size >= MAX_CANDIDATES) break
        }

        if (raw.isEmpty()) return emptyList()
        raw.sortByDescending { it.score }

        // Greedy class-aware NMS
        val kept = ArrayList<KalmanByteTracker.Detection>(min(raw.size, MAX_DETECTIONS))
        for (cand in raw) {
            var suppressed = false
            for (k in kept) {
                if (k.classId == cand.classId) {
                    val iou = KalmanByteTracker.computeIoU(
                        k.left, k.top, k.right, k.bottom,
                        cand.left, cand.top, cand.right, cand.bottom
                    )
                    if (iou > NMS_IOU_THRESHOLD) {
                        suppressed = true
                        break
                    }
                }
            }
            if (!suppressed) {
                kept.add(cand)
                if (kept.size >= MAX_DETECTIONS) break
            }
        }
        return kept
    }

    @Synchronized
    fun close() {
        runCatching { interpreter?.close() }
        interpreter = null
        runCatching { letterboxBitmap?.recycle() }
        letterboxBitmap = null
        letterboxCanvas = null
    }

    private fun readTensorValue(buf: ByteBuffer, idx: Int, dt: DataType, sc: Float, zp: Int): Float = when (dt) {
        DataType.FLOAT32 -> buf.getFloat(idx * 4)
        DataType.INT8 -> (buf.get(idx).toInt() - zp) * sc
        DataType.UINT8 -> ((buf.get(idx).toInt() and 0xFF) - zp) * sc
        else -> 0f
    }

    private fun decodeDualYoloOutput(
        boxBuf: ByteBuffer,
        clsBuf: ByteBuffer,
        srcW: Int,
        srcH: Int,
        scale: Float,
        padX: Int,
        padY: Int
    ): List<KalmanByteTracker.Detection> {
        val numBoxes = outputDim2.coerceAtLeast(1)
        val numClasses = output2Dim1.coerceAtMost(80)
        val raw = ArrayList<KalmanByteTracker.Detection>(32)

        for (i in 0 until numBoxes) {
            var bestScore = LOW_CONF_THRESHOLD
            var bestCls = -1
            for (c in 0 until numClasses) {
                val sc = readTensorValue(clsBuf, c * numBoxes + i, output2DataType, output2Scale, output2ZeroPoint)
                if (sc > bestScore) {
                    bestScore = sc
                    bestCls = c
                }
            }
            if (bestCls < 0) continue

            var cx = readTensorValue(boxBuf, 0 * numBoxes + i, outputDataType, outputScale, outputZeroPoint)
            var cy = readTensorValue(boxBuf, 1 * numBoxes + i, outputDataType, outputScale, outputZeroPoint)
            var bw = readTensorValue(boxBuf, 2 * numBoxes + i, outputDataType, outputScale, outputZeroPoint)
            var bh = readTensorValue(boxBuf, 3 * numBoxes + i, outputDataType, outputScale, outputZeroPoint)

            if (cx <= 2f && cy <= 2f && bw <= 2f && bh <= 2f) {
                cx *= inputW
                cy *= inputH
                bw *= inputW
                bh *= inputH
            }

            val leftPx = (cx - bw * 0.5f - padX) / scale
            val topPx = (cy - bh * 0.5f - padY) / scale
            val rightPx = (cx + bw * 0.5f - padX) / scale
            val bottomPx = (cy + bh * 0.5f - padY) / scale

            val left = (leftPx / srcW).coerceIn(0f, 0.99f)
            val top = (topPx / srcH).coerceIn(0f, 0.99f)
            val right = (rightPx / srcW).coerceIn(left + 0.02f, 1f)
            val bottom = (bottomPx / srcH).coerceIn(top + 0.02f, 1f)
            if (right - left > 0.94f && bottom - top > 0.94f) continue

            raw.add(
                KalmanByteTracker.Detection(
                    left = left,
                    top = top,
                    right = right,
                    bottom = bottom,
                    score = bestScore.coerceIn(0f, 1f),
                    classId = bestCls,
                    trackingId = null,
                    source = KalmanByteTracker.Source.YOLO
                )
            )
            if (raw.size >= MAX_CANDIDATES) break
        }

        if (raw.isEmpty()) return emptyList()
        raw.sortByDescending { it.score }
        val kept = ArrayList<KalmanByteTracker.Detection>(min(raw.size, MAX_DETECTIONS))
        for (cand in raw) {
            var suppressed = false
            for (k in kept) {
                if (k.classId == cand.classId) {
                    val iou = KalmanByteTracker.computeIoU(cand.left, cand.top, cand.right, cand.bottom, k.left, k.top, k.right, k.bottom)
                    if (iou >= NMS_IOU_THRESHOLD) {
                        suppressed = true
                        break
                    }
                }
            }
            if (!suppressed) {
                kept.add(cand)
                if (kept.size >= MAX_DETECTIONS) break
            }
        }
        return kept
    }
}
