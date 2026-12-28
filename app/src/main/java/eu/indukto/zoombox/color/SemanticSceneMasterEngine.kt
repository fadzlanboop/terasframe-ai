package eu.indukto.zoombox.color

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import eu.indukto.zoombox.ai.DepthAnythingV2Estimator
import eu.indukto.zoombox.ai.SkySceneSegmenter
import eu.indukto.zoombox.ai.U2NetSaliencyDetector
import kotlin.math.abs

/**
 * v8.7.0 Natural DSLR/iPhone Multi-Model Post-Capture Scene Master.
 *
 * Unlocks the full photographic potential of three already-bundled local vision models
 * in background post-capture (zero extra APK size, natural optical restraint):
 *  1. U2-Net (84.1 MB)          -> Subtle Natural Subject Pop-Out (lifts hero +4.5%, tames busy bg -5.5%)
 *  2. DepthAnythingV2 (26.5 MB) -> Graduated Natural Depth Bokeh & Far-Plane Clarity (no sticker cutout)
 *  3. FFNet-40S (13.5 MB)       -> Smart Zone Grading (sky depth, fresh foliage, crisp architecture; skin protected)
 */
object SemanticSceneMasterEngine {

    /**
     * Applies natural, highlight-safe & skin-safe multi-model scene polish in place.
     * Gracefully skips any model that isn't bundled or doesn't apply to the current scene.
     */
    @Synchronized
    fun enhanceNaturalScene(
        context: Context?,
        bitmap: Bitmap,
        skinMask: FloatArray? = null,
        skinMaskSize: Int = 256,
        precomputedZoneMask: SkySceneSegmenter.ZoneMask? = null,
        allowHeavyDepthAndSaliency: Boolean = true
    ): Bitmap {
        if (context == null || bitmap.isRecycled || bitmap.width < 256 || bitmap.height < 256) return bitmap

        val tStartMs = System.currentTimeMillis()
        val zoneMask = precomputedZoneMask ?: runCatching { SkySceneSegmenter.extractZoneMask(context, bitmap) }.getOrNull()
        val saliency = if (allowHeavyDepthAndSaliency && (System.currentTimeMillis() - tStartMs) < 750L) {
            runCatching { U2NetSaliencyDetector.extractSaliencyGrid(context, bitmap, 64) }.getOrNull()
        } else null
        val depthMap = if (allowHeavyDepthAndSaliency && (System.currentTimeMillis() - tStartMs) < 1_100L) {
            runCatching { DepthAnythingV2Estimator.estimateDepthMap(context, bitmap) }.getOrNull()
        } else null

        if (saliency == null && depthMap == null && zoneMask == null) return bitmap

        // Check if U2-Net found a clean, well-proportioned hero (8%..62% of frame)
        var usePopOut = false
        if (saliency != null && saliency.size == 64 * 64) {
            var fgCount = 0
            for (v in saliency) if (v >= 0.55f) fgCount++
            val fgRatio = fgCount.toFloat() / saliency.size
            usePopOut = fgRatio in 0.08f..0.62f
        }

        // Check if DepthAnythingV2 has strong foreground-background depth separation
        var useDepthBokeh = false
        var heroDepthThreshold = 0.62f
        if (depthMap != null && depthMap.data.isNotEmpty()) {
            var nearSum = 0f
            var nearCnt = 0
            var farSum = 0f
            var farCnt = 0
            for (d in depthMap.data) {
                if (d >= 0.65f) { nearSum += d; nearCnt++ }
                else if (d <= 0.35f) { farSum += d; farCnt++ }
            }
            val nearRatio = nearCnt.toFloat() / depthMap.data.size
            val farRatio = farCnt.toFloat() / depthMap.data.size
            if (nearRatio in 0.08f..0.58f && farRatio >= 0.16f) {
                val nearMean = nearSum / nearCnt.coerceAtLeast(1)
                val farMean = farSum / farCnt.coerceAtLeast(1)
                if (nearMean - farMean >= 0.36f) {
                    useDepthBokeh = true
                    heroDepthThreshold = (nearMean - 0.18f).coerceIn(0.45f, 0.72f)
                }
            }
        }

        val w = bitmap.width
        val h = bitmap.height
        val out = if (bitmap.isMutable) bitmap else bitmap.copy(Bitmap.Config.ARGB_8888, true)

        // Optional Pass A: Subtle Natural 3D Depth-of-Field (only on far background pixels, never cutting hero)
        var softBg: Bitmap? = null
        if (useDepthBokeh && depthMap != null) {
            softBg = runCatching {
                val downW = (w / 5).coerceAtLeast(120)
                val downH = (h / 5).coerceAtLeast(120)
                val small = Bitmap.createScaledBitmap(out, downW, downH, true)
                val up = Bitmap.createScaledBitmap(small, w, h, true)
                if (small !== up && !small.isRecycled) small.recycle()
                up
            }.getOrNull()
        }

        return try {
            val rowPx = IntArray(w)
            val blurRow = if (softBg != null) IntArray(w) else null
            val dW = depthMap?.width ?: 1
            val dH = depthMap?.height ?: 1
            val dData = depthMap?.data
            val zW = zoneMask?.width ?: 1
            val zH = zoneMask?.height ?: 1
            val zCls = zoneMask?.classIds
            val hasSkin = skinMask != null && skinMask.size >= skinMaskSize * skinMaskSize

            for (y in 0 until h) {
                out.getPixels(rowPx, 0, w, 0, y, w, 1)
                if (softBg != null && blurRow != null) {
                    softBg.getPixels(blurRow, 0, w, 0, y, w, 1)
                }
                val sy64 = ((y * 64) / h).coerceIn(0, 63)
                val dy = ((y * dH) / h).coerceIn(0, dH - 1)
                val zy = ((y * zH) / h).coerceIn(0, zH - 1)
                val skyY = if (hasSkin) ((y * skinMaskSize) / h).coerceIn(0, skinMaskSize - 1) else 0

                for (x in 0 until w) {
                    val c = rowPx[x]
                    var r = ((c ushr 16) and 0xFF).toFloat()
                    var g = ((c ushr 8) and 0xFF).toFloat()
                    var b = (c and 0xFF).toFloat()

                    val isSkin = if (hasSkin) {
                        val sxSkin = ((x * skinMaskSize) / w).coerceIn(0, skinMaskSize - 1)
                        skinMask!![skyY * skinMaskSize + sxSkin] >= 0.35f
                    } else false

                    // 1. Natural Graduated Depth Bokeh (strictly far background behind hero)
                    if (useDepthBokeh && dData != null && blurRow != null && !isSkin) {
                        val dx = ((x * dW) / w).coerceIn(0, dW - 1)
                        val depthVal = dData[dy * dW + dx]
                        val salVal = if (saliency != null) {
                            val sx64 = ((x * 64) / w).coerceIn(0, 63)
                            saliency[sy64 * 64 + sx64]
                        } else 0f
                        if (depthVal < heroDepthThreshold && salVal < 0.42f) {
                            val distBehind = ((heroDepthThreshold - depthVal) / heroDepthThreshold.coerceAtLeast(0.15f))
                                .coerceIn(0f, 1f)
                            // Gentle optical falloff (max 42% blend -> silky natural bokeh, never fake cutout)
                            val bokehMix = (distBehind * distBehind) * 0.42f
                            if (bokehMix > 0.02f) {
                                val bc = blurRow[x]
                                val br = ((bc ushr 16) and 0xFF).toFloat()
                                val bg = ((bc ushr 8) and 0xFF).toFloat()
                                val bb = (bc and 0xFF).toFloat()
                                r = r + (br - r) * bokehMix
                                g = g + (bg - g) * bokehMix
                                b = b + (bb - b) * bokehMix
                            }
                        }
                    }

                    // 2. U2-Net Subtle Subject Pop-Out (natural DSLR micro-lighting)
                    if (usePopOut && saliency != null) {
                        val sx64 = ((x * 64) / w).coerceIn(0, 63)
                        val sal = saliency[sy64 * 64 + sx64]
                        val luma = 0.2126f * r + 0.7152f * g + 0.0722f * b
                        val hiProtect = ((245f - luma) / 55f).coerceIn(0f, 1f)
                        val popGain = when {
                            sal >= 0.62f -> 1f + 0.045f * ((sal - 0.62f) / 0.38f).coerceIn(0f, 1f) * hiProtect
                            sal <= 0.25f -> 1f - 0.055f * ((0.25f - sal) / 0.25f).coerceIn(0f, 1f)
                            else -> 1f
                        }
                        if (abs(popGain - 1f) > 0.004f) {
                            r *= popGain
                            g *= popGain
                            b *= popGain
                        }
                    }

                    // 3. FFNet-40S Smart Zone Grading (sky, foliage, architecture — skin & people protected)
                    if (zCls != null && !isSkin) {
                        val zx = ((x * zW) / w).coerceIn(0, zW - 1)
                        val cls = zCls[zy * zW + zx].toInt() and 0xFF
                        when (cls) {
                            SkySceneSegmenter.CLS_SKY -> {
                                val luma = 0.2126f * r + 0.7152f * g + 0.0722f * b
                                if (luma in 95f..242f) {
                                    // Gentle highlight depth + rich natural sky tone
                                    val skyDeep = 0.965f
                                    r *= skyDeep
                                    g *= 0.975f
                                    b *= 1.015f
                                }
                            }
                            SkySceneSegmenter.CLS_VEGETATION -> {
                                // Subtle natural foliage freshness without neon green
                                val luma = 0.2126f * r + 0.7152f * g + 0.0722f * b
                                if (luma in 25f..215f) {
                                    r *= 0.985f
                                    g *= 1.035f
                                    b *= 0.985f
                                }
                            }
                            SkySceneSegmenter.CLS_BUILDING -> {
                                // Gentle S-curve clarity for monuments, walls, posters, bridges
                                val luma = 0.2126f * r + 0.7152f * g + 0.0722f * b
                                val pivot = 128f
                                val cGain = 1f + ((luma - pivot) / 128f) * 0.035f
                                r *= cGain
                                g *= cGain
                                b *= cGain
                            }
                        }
                    }

                    val nr = r.toInt().coerceIn(0, 255)
                    val ng = g.toInt().coerceIn(0, 255)
                    val nb = b.toInt().coerceIn(0, 255)
                    rowPx[x] = (c and 0xFF000000.toInt()) or (nr shl 16) or (ng shl 8) or nb
                }
                out.setPixels(rowPx, 0, w, 0, y, w, 1)
            }
            out
        } catch (_: Throwable) {
            bitmap
        } finally {
            if (softBg != null && !softBg.isRecycled) softBg.recycle()
        }
    }
}
