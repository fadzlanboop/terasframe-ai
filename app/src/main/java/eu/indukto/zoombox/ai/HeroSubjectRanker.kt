package eu.indukto.zoombox.ai

import android.graphics.Bitmap
import android.graphics.Color
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Multi-Model Photographer Hero Subject Ranker (TerasFrame v7.5.0).
 *
 * Scans ALL 9 cells of the 3x3 viewfinder grid equally (zero dead-center selection bias
 * on auto scan), evaluating:
 * - Real lighting quality, warm glow, highlight sparkle, and color vibrancy
 * - Aesthetic-conditional electronics scoring (lit/colorful electronics win; flat dark unlit ones lose)
 * - Café / food / drink / warm-light hero priority
 * - NIMA Aesthetic & Technical (1..10), Depth Anything V2 pop, M-LSD leading lines, DINOv2 distinctiveness
 * - Partial foot/leg/limb edge guard & pure utility clutter suppression (cables/power strips/trash)
 */
object HeroSubjectRanker {

    @Volatile
    var lastHeroLightProfile: LightAestheticProfile? = null

    data class LearnedRankerWeights(
        val wColor: Float = 0.32f,
        val wWarm: Float = 0.28f,
        val wSparkle: Float = 0.22f,
        val wContrast: Float = 0.18f,
        val electronicsBias: Float = 0f,
        val cafeBias: Float = 0f
    )

    data class LightAestheticProfile(
        val avgLuma: Float = 0.5f,
        val warmGlowRatio: Float = 0f,
        val highlightSparkle: Float = 0f,
        val colorVibrancy: Float = 0.25f,
        val directionalContrast: Float = 0.35f,
        val isFlatDarkUnlit: Boolean = false
    ) {
        /** Composite 0..1 photogenic lighting & color score using default or ML-learned weights. */
        fun computeWeightedScore(
            wColor: Float = 0.32f,
            wWarm: Float = 0.28f,
            wSparkle: Float = 0.22f,
            wContrast: Float = 0.18f
        ): Float = (
            (colorVibrancy * wColor) +
                (warmGlowRatio * wWarm) +
                (highlightSparkle * wSparkle) +
                (directionalContrast * wContrast) -
                (if (isFlatDarkUnlit) 0.22f else 0f)
            ).coerceIn(0f, 1f)

        val score: Float
            get() = computeWeightedScore()
    }

    data class HeroCandidate(
        val label: String,
        val box: AiNormalizedBox,
        val confidence: Float,
        val isPerson: Boolean,
        val focusSharpness: Float = 0.5f,
        val nimaAesthetic: Float? = null,
        val nimaTechnical: Float? = null,
        val depthPop: Float? = null,
        val leadingLineBonus: Float = 0f,
        val isPet: Boolean = false,
        val semanticDistinctiveness: Float? = null,
        val sceneOutdoorBonus: Float = 0f,
        val lightProfile: LightAestheticProfile? = null
    )

    private val petKeywords = setOf(
        "cat", "kucing", "dog", "anjing", "bird", "burung", "horse", "kuda",
        "sheep", "domba", "cow", "sapi", "rabbit", "kelinci", "pet"
    )

    private val livingHeroKeywords = setOf(
        "person", "orang", "man", "woman", "child", "anak", "wajah", "face", "portrait"
    )

    private val architectureKeywords = setOf(
        "building", "gedung", "tower", "menara", "roof", "atap", "genteng",
        "bridge", "jembatan", "tree", "pohon", "silhouette", "siluet", "landmark", "tiang"
    )

    private val cafeAndLifestyleHeroKeywords = setOf(
        "cup", "cangkir", "coffee", "kopi", "latte", "espresso", "matcha", "tea", "teh",
        "cake", "kue", "food", "makanan", "dessert", "pastry", "roti", "minuman", "drink",
        "juice", "glass", "gelas", "mug", "plate", "piring", "bowl", "mangkok",
        "pizza", "donut", "donat", "pasta", "ramen", "burger", "salad", "snack",
        "ice cream", "es krim", "teapot", "teko",
        "flower", "bunga", "plant", "tanaman", "lamp", "lampu", "candle", "lilin",
        "neon", "vase", "vas", "painting", "lukisan", "art", "sculpture", "patung",
        "decor", "dekor", "ornament", "book", "buku", "guitar", "gitar",
        "car", "mobil", "motorcycle", "motor", "bicycle", "sepeda", "bottle", "botol"
    )

    /**
     * Electronics are ALLOWED as hero subjects when aesthetically lit or styled,
     * and penalized ONLY when flat, dark, unlit, and lacking visual interest.
     */
    private val electronicsKeywords = setOf(
        "speaker", "sound system", "subwoofer", "amplifier", "audio", "woofer",
        "tv", "television", "monitor", "screen", "laptop", "computer", "pc",
        "keyboard", "mouse", "headphone", "earphone", "camera", "kamera",
        "console", "radio", "gadget", "microphone", "mic", "fan", "kipas",
        "clock", "jam", "projector", "printer", "appliance"
    )

    private val backgroundClutterKeywords = setOf(
        "floor", "lantai", "table", "meja", "dining table", "couch", "sofa",
        "bed", "kasur", "chair", "kursi", "wall", "dinding", "carpet", "karpet",
        "bench", "cable", "kabel", "wire", "cord", "power strip", "stop kontak",
        "colokan", "outlet", "socket", "charger", "plug", "trash", "sampah",
        "bucket", "ember", "plastic stool", "bangku plastik"
    )

    /** Pure JVM-testable multi-model hero score (higher = stronger hero). */
    fun scoreCandidate(
        candidate: HeroCandidate,
        focusX: Float? = null,
        focusY: Float? = null,
        recentHeroLabel: String? = null,
        learnedWeights: LearnedRankerWeights = LearnedRankerWeights()
    ): Float {
        val lbl = candidate.label.lowercase()
        val lp = candidate.lightProfile

        // 1. Semantic Hero Weight (v7.5.0: café/food/drink boost + aesthetic-conditional electronics + v7.4.0 foot guard)
        val userTappedThis = focusX != null && focusY != null &&
            focusX in candidate.box.left..candidate.box.right &&
            focusY in candidate.box.top..candidate.box.bottom
        val isPartialLimbOrFoot = candidate.isPerson && !userTappedThis && (
            candidate.box.top >= 0.44f ||
                (candidate.box.bottom >= 0.88f && candidate.box.top >= 0.30f) ||
                (candidate.box.top >= 0.32f && (candidate.box.left >= 0.60f || candidate.box.right <= 0.40f))
            )
        val isElectronic = electronicsKeywords.any { lbl.contains(it) }
        val lpScore = lp?.computeWeightedScore(
            wColor = learnedWeights.wColor,
            wWarm = learnedWeights.wWarm,
            wSparkle = learnedWeights.wSparkle,
            wContrast = learnedWeights.wContrast
        )
        val isAestheticElectronic = isElectronic && (
            (lp != null && !lp.isFlatDarkUnlit && (lpScore ?: 0f) >= 0.40f) ||
                (candidate.nimaAesthetic != null && candidate.nimaAesthetic >= 5.5f)
            )
        val isFlatUnlitElectronic = isElectronic && !isAestheticElectronic && (
            (lp != null && (lp.isFlatDarkUnlit || (lpScore ?: 0f) < 0.28f)) ||
                (candidate.nimaAesthetic != null && candidate.nimaAesthetic < 4.7f)
            )
        val semanticWeight = when {
            isPartialLimbOrFoot -> -0.65f
            candidate.isPerson -> 0.36f
            candidate.isPet || petKeywords.any { lbl.contains(it) } -> 0.34f
            livingHeroKeywords.any { lbl.contains(it) } -> 0.30f
            cafeAndLifestyleHeroKeywords.any { lbl.contains(it) } -> (0.26f + learnedWeights.cafeBias).coerceIn(0.12f, 0.42f)
            architectureKeywords.any { lbl.contains(it) } -> 0.20f
            isAestheticElectronic -> (0.20f + learnedWeights.electronicsBias).coerceIn(0.05f, 0.38f)
            isFlatUnlitElectronic -> (-0.28f + learnedWeights.electronicsBias * 0.5f).coerceIn(-0.42f, -0.08f)
            isElectronic -> (0.04f + learnedWeights.electronicsBias).coerceIn(-0.18f, 0.26f)
            backgroundClutterKeywords.any { lbl.contains(it) } -> -0.34f
            else -> 0.06f
        }

        // 2. Tap-Focus Proximity ONLY when user explicitly tapped.
        // Auto-scan gives ZERO center bias so all 9 cells of the 3x3 grid compete fairly!
        val proximityWeight = if (focusX != null && focusY != null) {
            val dist = hypot(candidate.box.centerX - focusX, candidate.box.centerY - focusY)
            (1f - (dist / 0.55f).coerceIn(0f, 1f)) * 0.42f
        } else {
            0f
        }

        // 3. Ideal Frame Coverage (sweet spot: 4%..55% of frame; penalize giant background walls >78%)
        val area = candidate.box.width * candidate.box.height
        val sizeWeight = when {
            area in 0.04f..0.55f -> 0.14f
            area > 0.78f -> -0.20f
            area < 0.015f -> -0.10f
            else -> 0.05f
        }

        // 4. Focus Sharpness Bonus (dampened when box is flat dark unlit so white text on black plastic can't fake focus)
        val sharpnessScale = if (lp?.isFlatDarkUnlit == true) 0.35f else 1.0f
        val focusWeight = candidate.focusSharpness.coerceIn(0f, 1f) * 0.14f * sharpnessScale

        // 5. Real Photogenic Lighting & Color Vibrancy Bonus (v7.6.0 ML-weighted)
        val lightingAestheticWeight = lpScore?.let {
            ((it - 0.30f) * 0.55f).coerceIn(-0.18f, 0.28f)
        } ?: 0f

        // 6. Cross-Frame Stability Bonus (matches recent Online/Session hero)
        val stabilityWeight = if (!recentHeroLabel.isNullOrBlank() &&
            (lbl.contains(recentHeroLabel.lowercase()) || recentHeroLabel.lowercase().contains(lbl))
        ) 0.12f else 0f

        // 7. Neural Aesthetic, Technical, Depth Pop & Leading Lines (v6.4.0)
        val nimaAestheticWeight = candidate.nimaAesthetic?.let {
            ((it - 4.8f) / 3.2f).coerceIn(-0.18f, 0.28f)
        } ?: 0f

        val nimaTechnicalWeight = candidate.nimaTechnical?.let {
            ((it - 4.5f) / 3.5f).coerceIn(-0.16f, 0.18f)
        } ?: 0f

        val depthPopWeight = candidate.depthPop?.let {
            (it - 0.15f).coerceIn(-0.08f, 0.22f)
        } ?: 0f

        val leadingLinesWeight = candidate.leadingLineBonus.coerceIn(0f, 1f) * 0.14f

        // 8. DINOv2 Semantic Distinctiveness & FFNet-40S Outdoor Scene Bonus (v6.6.0)
        val dinoWeight = candidate.semanticDistinctiveness?.let {
            (it - 0.20f).coerceIn(-0.06f, 0.24f)
        } ?: 0f
        val sceneBonusWeight = candidate.sceneOutdoorBonus.coerceIn(0f, 0.14f)

        return (candidate.confidence.coerceIn(0f, 1f) * 0.42f) +
            semanticWeight + proximityWeight + sizeWeight + focusWeight + lightingAestheticWeight +
            stabilityWeight + nimaAestheticWeight + nimaTechnicalWeight + depthPopWeight +
            leadingLinesWeight + dinoWeight + sceneBonusWeight
    }

    /** Fast lighting, warm glow, highlight sparkle, and color vibrancy estimator (0..1). */
    fun estimateBoxLightAndAesthetic(bitmap: Bitmap, box: AiNormalizedBox): LightAestheticProfile {
        if (bitmap.isRecycled || bitmap.width < 24 || bitmap.height < 24) return LightAestheticProfile()
        val w = bitmap.width
        val h = bitmap.height
        val x0 = (box.left * w).toInt().coerceIn(0, w - 1)
        val x1 = (box.right * w).toInt().coerceIn(x0 + 1, w)
        val y0 = (box.top * h).toInt().coerceIn(0, h - 1)
        val y1 = (box.bottom * h).toInt().coerceIn(y0 + 1, h)
        val stepX = ((x1 - x0) / 14).coerceAtLeast(1)
        val stepY = ((y1 - y0) / 14).coerceAtLeast(1)

        var lumaSum = 0f
        var warmCount = 0
        var highlightCount = 0
        var satSum = 0f
        var satCount = 0
        val lumas = ArrayList<Float>(225)
        var count = 0

        var y = y0
        while (y < y1) {
            var x = x0
            while (x < x1) {
                val px = bitmap.getPixel(x, y)
                val r = Color.red(px) / 255f
                val g = Color.green(px) / 255f
                val b = Color.blue(px) / 255f
                val l = 0.299f * r + 0.587f * g + 0.114f * b
                val mx = max(r, max(g, b))
                val mn = min(r, min(g, b))
                val sat = if (mx > 0.05f) (mx - mn) / mx else 0f

                lumaSum += l
                lumas.add(l)
                if (l >= 0.42f && r > b + 0.09f && r > 0.48f) warmCount++
                if (l >= 0.72f) highlightCount++
                if (l > 0.12f) {
                    satSum += sat
                    satCount++
                }
                count++
                x += stepX
            }
            y += stepY
        }
        if (count == 0) return LightAestheticProfile()

        lumas.sort()
        val avgLuma = lumaSum / count
        val warmRatio = (warmCount.toFloat() / count).coerceIn(0f, 1f)
        val highlightRatio = (highlightCount.toFloat() / count).coerceIn(0f, 1f)
        val avgSat = if (satCount > 0) (satSum / satCount).coerceIn(0f, 1f) else 0f
        val p15 = lumas[(lumas.size * 0.15f).toInt().coerceIn(0, lumas.lastIndex)]
        val p85 = lumas[(lumas.size * 0.85f).toInt().coerceIn(0, lumas.lastIndex)]
        val spread = (p85 - p15).coerceIn(0f, 1f)
        // Sweet spot directional light contrast (not completely flat, not blown-out harsh text-on-black)
        val directional = when {
            spread in 0.22f..0.68f -> (spread / 0.68f).coerceIn(0f, 1f)
            spread > 0.68f -> ((1f - (spread - 0.68f) * 0.9f)).coerceIn(0.25f, 1f)
            else -> (spread / 0.22f) * 0.35f
        }
        val isFlatDarkUnlit = avgLuma < 0.27f && highlightRatio < 0.10f && avgSat < 0.24f && warmRatio < 0.06f

        return LightAestheticProfile(
            avgLuma = avgLuma,
            warmGlowRatio = (warmRatio * 2.4f).coerceIn(0f, 1f),
            highlightSparkle = (highlightRatio * 2.6f).coerceIn(0f, 1f),
            colorVibrancy = (avgSat * 1.45f).coerceIn(0f, 1f),
            directionalContrast = directional,
            isFlatDarkUnlit = isFlatDarkUnlit
        )
    }

    /** Fast normalized Laplacian focus-sharpness estimator inside a normalized bounding box (0..1). */
    fun estimateBoxSharpness(bitmap: Bitmap, box: AiNormalizedBox): Float {
        if (bitmap.isRecycled || bitmap.width < 32 || bitmap.height < 32) return 0.5f
        val w = bitmap.width
        val h = bitmap.height
        val x0 = (box.left * w).toInt().coerceIn(1, w - 2)
        val x1 = (box.right * w).toInt().coerceIn(x0 + 1, w - 1)
        val y0 = (box.top * h).toInt().coerceIn(1, h - 2)
        val y1 = (box.bottom * h).toInt().coerceIn(y0 + 1, h - 1)
        val stepX = ((x1 - x0) / 14).coerceAtLeast(1)
        val stepY = ((y1 - y0) / 14).coerceAtLeast(1)

        var edgeSum = 0f
        var count = 0
        var y = y0
        while (y < y1) {
            var x = x0
            while (x < x1) {
                val c = luma(bitmap.getPixel(x, y))
                val rx = luma(bitmap.getPixel((x + 1).coerceAtMost(w - 1), y))
                val dy = luma(bitmap.getPixel(x, (y + 1).coerceAtMost(h - 1)))
                edgeSum += abs(c - rx) + abs(c - dy)
                count++
                x += stepX
            }
            y += stepY
        }
        val avgGrad = if (count > 0) edgeSum / count else 0f
        return (avgGrad / 28f).coerceIn(0f, 1f)
    }


    fun isElectronicLabel(label: String): Boolean {
        val low = label.lowercase()
        return electronicsKeywords.any { low.contains(it) }
    }

    fun isCafeLifestyleLabel(label: String): Boolean {
        val low = label.lowercase()
        return cafeAndLifestyleHeroKeywords.any { low.contains(it) }
    }

    private fun luma(px: Int): Float =
        0.299f * Color.red(px) + 0.587f * Color.green(px) + 0.114f * Color.blue(px)

    /**
     * Micro-jitter deadzone stabilizer for live framing boxes:
     * dampens tiny 1% quantization shivers while preserving full speed on real motion.
     */
    fun stabilizeBoxValue(prev: Float, current: Float, deadzone: Float = 0.008f): Float {
        val delta = current - prev
        val mag = abs(delta)
        return when {
            mag < deadzone -> prev + delta * 0.25f
            mag < deadzone * 3f -> prev + delta * 0.65f
            else -> current
        }
    }
}
