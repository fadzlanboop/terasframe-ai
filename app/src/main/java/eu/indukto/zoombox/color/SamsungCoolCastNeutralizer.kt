package eu.indukto.zoombox.color

import android.content.Context
import android.graphics.Bitmap
import eu.indukto.zoombox.ai.SkySceneSegmenter
import kotlin.math.max
import kotlin.math.min

/**
 * v6.3.6 True Indoor-Only Sky-Safe Anti-Samsung Cool-Blue & Fluorescent Green-Tint Neutralizer.
 *
 * Why v6.3.6 separates static LUT from scene-aware anti-blue:
 * - A static 3D LUT cannot distinguish indoor cool white paper RGB(159,164,185) from muted
 *   overcast blue sky RGB(140,150,165). Keeping the base LUT sky-safe and running anti-blue
 *   ONLY in verified indoor scenes solves both without turning overcast skies gray.
 *
 * Scene Classification:
 * - Outdoor (Pass A Cool-Blue OFF = 0f): Triggered if >= 2.5% blue sky OR >= 30% bright
 *   overcast clouds are detected in the upper half of the frame.
 * - Indoor (Pass A Cool-Blue ON):
 *   - Bright/midtones (luma >= 0.34): Strictly cleans low-chroma/low-sat neutral cool cast
 *     (chroma <= 0.14 AND sat <= 0.25, e.g. white paper, gray walls, ceramic floors) while
 *     keeping real blue sky seen through windows untouched.
 *   - Dark shadows (luma < 0.34): Smoothly expands AND-gate (chroma <= 0.30 AND sat <= 0.72)
 *     to remove deep blue skylight spill on shadowed brick/concrete.
 */
object SamsungCoolCastNeutralizer {

    data class SceneCoolProfile(
        val skyFraction: Float,
        val coolCastFraction: Float,
        val isIndoorMixedLight: Boolean,
        val maxChromaCut: Float,
        val maxSatCut: Float,
        val baseStrength: Float
    )

    private fun smoothstep(e0: Float, e1: Float, x: Float): Float {
        val denom = (e1 - e0).coerceAtLeast(1e-6f)
        val t = ((x - e0) / denom).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    /**
     * Pure-math scene classification from sampled grid ratios (unit-testable).
     * Outdoor scenes (clear blue sky OR bright overcast clouds) set baseStrength = 0f so
     * muted/overcast blue skies are NEVER desaturated to gray.
     */
    fun buildSceneProfile(
        skyFraction: Float,
        coolCastFraction: Float,
        topBrightCloudFraction: Float = 0f
    ): SceneCoolProfile {
        val indoor = (skyFraction < 0.025f) && (topBrightCloudFraction < 0.30f)
        return SceneCoolProfile(
            skyFraction = skyFraction,
            coolCastFraction = coolCastFraction,
            isIndoorMixedLight = indoor,
            maxChromaCut = if (indoor) 0.30f else 0.10f,
            maxSatCut = if (indoor) 0.72f else 0.18f,
            baseStrength = if (indoor) 0.94f else 0.0f
        )
    }

    /**
     * Pure-math single-pixel sky-safe chroma-aware cool-blue & fluorescent green-tint neutralizer
     * (unit-testable). Returns packed ARGB Int.
     */
    fun neutralizePixel(
        argb: Int,
        isIndoor: Boolean,
        maxChromaCut: Float,
        maxSatCut: Float,
        baseStrength: Float
    ): Int {
        val a = argb ushr 24
        var r = ((argb ushr 16) and 0xFF) / 255f
        var g = ((argb ushr 8) and 0xFF) / 255f
        var b = (argb and 0xFF) / 255f

        val mx = max(r, max(g, b))
        if (mx <= 1e-5f) return argb
        val mn = min(r, min(g, b))
        val sat = (mx - mn) / mx

        val luma = 0.2126f * r + 0.7152f * g + 0.0722f * b
        if (luma <= 0.015f || luma >= 0.999f) return argb

        var changed = false

        // Pass A: True Indoor-Only Chroma-Aware Cool-Blue Neutralizer (Strict AND-logic)
        // Completely bypassed outdoors (baseStrength <= 0f) so overcast & blue skies stay 100% pure.
        val blueExcess = b - r
        if (isIndoor && baseStrength > 1e-4f && blueExcess > 0.008f) {
            val hasCool = smoothstep(0.008f, 0.038f, blueExcess) * smoothstep(-0.01f, 0.015f, b - g * 0.95f)
            if (hasCool > 1e-4f) {
                val darkShadowBlend = 1f - smoothstep(0.24f, 0.34f, luma)
                val effChromaCut = 0.14f + (maxChromaCut - 0.14f).coerceAtLeast(0f) * darkShadowBlend
                val effSatCut = 0.25f + (maxSatCut - 0.25f).coerceAtLeast(0f) * darkShadowBlend
                val effStrength = 0.86f + (baseStrength - 0.86f).coerceAtLeast(0f) * darkShadowBlend

                val chromaGate = 1f - smoothstep(effChromaCut * 0.75f, effChromaCut, blueExcess)
                val satGate = 1f - smoothstep(effSatCut * 0.75f, effSatCut, sat)
                val colorGate = chromaGate * satGate
                if (colorGate > 1e-4f) {
                    val lumaGate = smoothstep(0.015f, 0.06f, luma) * (1f - smoothstep(0.97f, 0.999f, luma))
                    val mask = hasCool * colorGate * lumaGate * effStrength
                    if (mask > 1e-4f) {
                        val rNeu = (luma * 1.012f).coerceIn(0f, 1f)
                        val gNeu = (luma * 1.002f).coerceIn(0f, 1f)
                        val bNeu = (luma * 0.984f).coerceIn(0f, 1f)
                        r += (rNeu - r) * mask
                        g += (gNeu - g) * mask
                        b += (bNeu - b) * mask
                        changed = true
                    }
                }
            }
        }

        // Pass B: Fluorescent / Cheap LED Green-Tint Guard (indoor near-neutrals only, S < 0.24)
        val greenExcess = g - 0.5f * (r + b)
        if (isIndoor && greenExcess > 0.015f && sat < 0.24f && luma in 0.08f..0.94f) {
            val gMask = smoothstep(0.015f, 0.055f, greenExcess) *
                (1f - smoothstep(0.14f, 0.24f, sat)) *
                smoothstep(0.08f, 0.16f, luma) *
                (1f - smoothstep(0.86f, 0.94f, luma)) *
                0.58f
            if (gMask > 1e-4f) {
                val shift = greenExcess * gMask
                g = (g - shift * 0.65f).coerceIn(0f, 1f)
                r = (r + shift * 0.38f).coerceIn(0f, 1f)
                b = (b + shift * 0.27f).coerceIn(0f, 1f)
                changed = true
            }
        }

        if (!changed) return argb
        val nr = (r.coerceIn(0f, 1f) * 255f + 0.5f).toInt().coerceIn(0, 255)
        val ng = (g.coerceIn(0f, 1f) * 255f + 0.5f).toInt().coerceIn(0, 255)
        val nb = (b.coerceIn(0f, 1f) * 255f + 0.5f).toInt().coerceIn(0, 255)
        return (a shl 24) or (nr shl 16) or (ng shl 8) or nb
    }

    /**
     * Scans a 24x24 grid across [bitmap] to classify outdoor (blue sky OR bright overcast clouds)
     * vs indoor mixed-lighting scenes.
     */
    fun analyzeScene(bitmap: Bitmap): SceneCoolProfile {
        val w = bitmap.width
        val h = bitmap.height
        if (w <= 0 || h <= 0) return buildSceneProfile(0f, 0f, 0f)

        val grid = 24
        var topSamples = 0
        var topSkyCount = 0
        var topBrightCloudCount = 0
        var totalSamples = 0
        var coolCount = 0

        for (gy in 0 until grid) {
            val y = ((gy + 0.5f) * h / grid).toInt().coerceIn(0, h - 1)
            val isTopHalf = gy < (grid / 2)
            for (gx in 0 until grid) {
                val x = ((gx + 0.5f) * w / grid).toInt().coerceIn(0, w - 1)
                val px = bitmap.getPixel(x, y)
                val r = ((px ushr 16) and 0xFF) / 255f
                val g = ((px ushr 8) and 0xFF) / 255f
                val b = (px and 0xFF) / 255f
                val mx = max(r, max(g, b))
                val mn = min(r, min(g, b))
                val sat = if (mx > 1e-5f) (mx - mn) / mx else 0f
                val luma = 0.2126f * r + 0.7152f * g + 0.0722f * b

                totalSamples++
                if (isTopHalf) {
                    topSamples++
                    // Catch vivid cerulean, hazy pale blue, and muted overcast sky pockets
                    if (sat > 0.18f && (b - r) > 0.08f && luma > 0.28f) {
                        topSkyCount++
                    }
                    // Catch bright white/gray overcast cloud canopy so cloudy outdoor shots never trigger indoor mode
                    if (luma > 0.72f && sat < 0.20f) {
                        topBrightCloudCount++
                    }
                }
                if (sat in 0.04f..0.55f && (b - r) > 0.02f && luma in 0.05f..0.97f) {
                    coolCount++
                }
            }
        }
        val skyFrac = if (topSamples > 0) topSkyCount.toFloat() / topSamples else 0f
        val cloudFrac = if (topSamples > 0) topBrightCloudCount.toFloat() / topSamples else 0f
        val coolFrac = if (totalSamples > 0) coolCount.toFloat() / totalSamples else 0f
        return buildSceneProfile(skyFrac, coolFrac, cloudFrac)
    }

    /**
     * Neutralizes Samsung indoor cool-blue cast & fluorescent green tint in place (or returns a
     * mutable copy if [source] is immutable). Completely bypasses outdoor/overcast sky scenes.
     */
    fun neutralize(
        source: Bitmap,
        lookId: String,
        userTemperature: Float,
        context: Context? = null,
        precomputedScene: SkySceneSegmenter.SceneSegmentation? = null
    ): Bitmap {
        if (lookId != "normal" || userTemperature < -0.05f) return source
        val w = source.width
        val h = source.height
        if (w <= 0 || h <= 0) return source

        val profile = analyzeScene(source)
        if (!profile.isIndoorMixedLight) return source
        val neuralScene = precomputedScene ?: if (context != null) {
            runCatching { SkySceneSegmenter.analyzeScene(context, source) }.getOrNull()
        } else null
        if (neuralScene != null && neuralScene.isOutdoorScene) return source

        val out = if (source.isMutable && source.config == Bitmap.Config.ARGB_8888) {
            source
        } else {
            source.copy(Bitmap.Config.ARGB_8888, true) ?: return source
        }

        val rowBuf = IntArray(w)
        val isIndoor = profile.isIndoorMixedLight
        val maxChromaCut = profile.maxChromaCut
        val maxSatCut = profile.maxSatCut
        val baseStrength = profile.baseStrength
        for (y in 0 until h) {
            out.getPixels(rowBuf, 0, w, 0, y, w, 1)
            var modified = false
            for (x in 0 until w) {
                val orig = rowBuf[x]
                val adj = neutralizePixel(orig, isIndoor, maxChromaCut, maxSatCut, baseStrength)
                if (adj != orig) {
                    rowBuf[x] = adj
                    modified = true
                }
            }
            if (modified) {
                out.setPixels(rowBuf, 0, w, 0, y, w, 1)
            }
        }
        return out
    }
}
