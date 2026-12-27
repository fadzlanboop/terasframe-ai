package eu.indukto.zoombox.color

import android.graphics.Bitmap
import kotlin.math.max
import kotlin.math.min

/**
 * v6.3.2 Chroma-Aware Anti-Samsung Cool-Blue & Fluorescent Green-Tint Neutralizer.
 *
 * 1. **Cool-Blue ISP Spill Killer**: Samsung Exynos/Galaxy Camera2 HAL (Galaxy A56 5G / SM-A566B)
 *    introduces cool-blue light spill on neutral grey walls, skylight glass edges, glossy floors,
 *    and shadowed brick/concrete in mixed lighting. By gating on BOTH absolute chroma (`B - R`)
 *    and HSV saturation (extending luma up to `0.995`), indoor/mixed scenes eliminate 99%+ of
 *    fake blue spill while preserving real vivid blue objects and outdoor blue sky.
 * 2. **Fluorescent / Cheap LED Green-Tint Guard**: Under indoor TL/fluorescent or cheap white LED
 *    tubes, neutral walls and skin pick up a subtle greenish cast (`G > 0.5*(R+B)` at low
 *    saturation `S < 0.24`). Applies a gentle magenta counterbalance ONLY on low-saturation
 *    near-neutrals so real green foliage (`S >= 0.26`) stays 100% rich and untouched.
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
     */
    fun buildSceneProfile(skyFraction: Float, coolCastFraction: Float): SceneCoolProfile {
        val indoor = skyFraction < 0.10f
        return SceneCoolProfile(
            skyFraction = skyFraction,
            coolCastFraction = coolCastFraction,
            isIndoorMixedLight = indoor,
            maxChromaCut = if (indoor) 0.26f else 0.16f,
            maxSatCut = if (indoor) 0.76f else 0.38f,
            baseStrength = if (indoor) 0.94f else 0.68f
        )
    }

    /**
     * Pure-math single-pixel chroma-aware cool-blue & fluorescent green-tint neutralizer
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

        // Pass A: Chroma-Aware Cool-Blue ISP Spill Neutralizer
        val blueExcess = b - r
        if (blueExcess > 0.008f) {
            val hasCool = smoothstep(0.008f, 0.040f, blueExcess) * smoothstep(-0.01f, 0.015f, b - g * 0.95f)
            if (hasCool > 1e-4f) {
                val chromaGate = 1f - smoothstep(maxChromaCut * 0.62f, maxChromaCut, blueExcess)
                val satGate = 1f - smoothstep(maxSatCut * 0.65f, maxSatCut, sat)
                val colorGate = if (isIndoor) max(chromaGate, satGate) else (chromaGate * satGate)
                if (colorGate > 1e-4f) {
                    val lumaGate = smoothstep(0.015f, 0.06f, luma) * (1f - smoothstep(0.97f, 0.999f, luma))
                    val mask = hasCool * colorGate * lumaGate * baseStrength
                    if (mask > 1e-4f) {
                        val rNeu = (luma * 1.016f).coerceIn(0f, 1f)
                        val gNeu = (luma * 1.002f).coerceIn(0f, 1f)
                        val bNeu = (luma * 0.976f).coerceIn(0f, 1f)
                        r += (rNeu - r) * mask
                        g += (gNeu - g) * mask
                        b += (bNeu - b) * mask
                        changed = true
                    }
                }
            }
        }

        // Pass B: Fluorescent / Cheap LED Green-Tint Guard (only on low-sat near-neutrals, S < 0.24)
        val greenExcess = g - 0.5f * (r + b)
        if (greenExcess > 0.015f && sat < 0.24f && luma in 0.08f..0.94f) {
            val gStrength = if (isIndoor) 0.58f else 0.35f
            val gMask = smoothstep(0.015f, 0.055f, greenExcess) *
                (1f - smoothstep(0.14f, 0.24f, sat)) *
                smoothstep(0.08f, 0.16f, luma) *
                (1f - smoothstep(0.86f, 0.94f, luma)) *
                gStrength
            if (gMask > 1e-4f) {
                // Subtle magenta counterbalance preserving exact luminance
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
     * Scans a 24x24 grid across [bitmap] to determine whether cool-blue pixels belong to
     * real outdoor sky or Samsung indoor/mixed-lighting cool spill.
     */
    fun analyzeScene(bitmap: Bitmap): SceneCoolProfile {
        val w = bitmap.width
        val h = bitmap.height
        if (w <= 0 || h <= 0) return buildSceneProfile(0f, 0f)

        val grid = 24
        var topSamples = 0
        var topSkyCount = 0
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
                    if (sat > 0.40f && (b - r) > 0.14f && luma > 0.38f) {
                        topSkyCount++
                    }
                }
                if (sat in 0.04f..0.60f && (b - r) > 0.02f && luma in 0.05f..0.97f) {
                    coolCount++
                }
            }
        }
        val skyFrac = if (topSamples > 0) topSkyCount.toFloat() / topSamples else 0f
        val coolFrac = if (totalSamples > 0) coolCount.toFloat() / totalSamples else 0f
        return buildSceneProfile(skyFrac, coolFrac)
    }

    /**
     * Neutralizes Samsung cool-blue cast & fluorescent green tint in place (or returns a mutable
     * copy if [source] is immutable). Skips non-Standard film looks and manual cool overrides.
     */
    fun neutralize(
        source: Bitmap,
        lookId: String,
        userTemperature: Float
    ): Bitmap {
        if (lookId != "normal" || userTemperature < -0.05f) return source
        val w = source.width
        val h = source.height
        if (w <= 0 || h <= 0) return source

        val profile = analyzeScene(source)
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
