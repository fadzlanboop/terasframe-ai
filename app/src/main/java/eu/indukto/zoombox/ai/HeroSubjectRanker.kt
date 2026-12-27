package eu.indukto.zoombox.ai

import android.graphics.Bitmap
import android.graphics.Color
import kotlin.math.abs
import kotlin.math.hypot

/**
 * Multi-Model Photographer Hero Subject Ranker (TerasFrame v6.4.0).
 *
 * Combines 5-factor semantic/composition heuristics with real on-device neural signals:
 * - NIMA Aesthetic (1..10)
 * - NIMA Technical sharpness/noise/exposure (1..10)
 * - Depth Anything V2 foreground separation pop (0..1)
 * - M-LSD leading-line convergence bonus (0..1)
 *
 * Excels across people/portraits, pets, cafe/everyday aesthetic objects (coffee, food,
 * lamps, fans, decor), and architecture/landscape silhouettes while suppressing background clutter.
 */
object HeroSubjectRanker {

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
        val sceneOutdoorBonus: Float = 0f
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

    private val propHeroKeywords = setOf(
        "cup", "cangkir", "coffee", "kopi", "cake", "kue", "food", "makanan",
        "dessert", "pastry", "roti", "minuman", "drink", "glass", "gelas",
        "flower", "bunga", "plant", "tanaman", "car", "mobil", "motorcycle", "motor",
        "bicycle", "sepeda", "guitar", "gitar", "book", "buku", "bottle", "botol",
        "lamp", "lampu", "fan", "kipas", "vase", "vas", "clock", "jam",
        "camera", "kamera", "poster", "lukisan", "painting", "art", "frame", "bingkai",
        "decor", "dekor", "sculpture", "patung", "ornament", "laptop", "candle", "lilin",
        "teapot", "teko", "pizza", "donut", "donat"
    )

    private val backgroundClutterKeywords = setOf(
        "floor", "lantai", "table", "meja", "dining table", "couch", "sofa",
        "bed", "kasur", "chair", "kursi", "wall", "dinding", "carpet", "karpet", "bench"
    )

    /** Pure JVM-testable multi-model hero score (higher = stronger hero). */
    fun scoreCandidate(
        candidate: HeroCandidate,
        focusX: Float? = null,
        focusY: Float? = null,
        recentHeroLabel: String? = null
    ): Float {
        val lbl = candidate.label.lowercase()

        // 1. Semantic Hero Weight
        val semanticWeight = when {
            candidate.isPerson -> 0.36f
            candidate.isPet || petKeywords.any { lbl.contains(it) } -> 0.34f
            livingHeroKeywords.any { lbl.contains(it) } -> 0.30f
            architectureKeywords.any { lbl.contains(it) } -> 0.20f
            propHeroKeywords.any { lbl.contains(it) } -> 0.18f
            backgroundClutterKeywords.any { lbl.contains(it) } -> -0.30f
            else -> 0.05f
        }

        // 2. Tap-Focus or Golden/Center Composition Proximity
        val anchorX = focusX ?: 0.5f
        val anchorY = focusY ?: 0.48f
        val dist = hypot(candidate.box.centerX - anchorX, candidate.box.centerY - anchorY)
        val proximityWeight = if (focusX != null && focusY != null) {
            (1f - (dist / 0.55f).coerceIn(0f, 1f)) * 0.42f
        } else {
            (1f - (dist / 0.72f).coerceIn(0f, 1f)) * 0.18f
        }

        // 3. Ideal Frame Coverage (sweet spot: 4%..55% of frame; penalize giant background walls >78%)
        val area = candidate.box.width * candidate.box.height
        val sizeWeight = when {
            area in 0.04f..0.55f -> 0.14f
            area > 0.78f -> -0.20f
            area < 0.015f -> -0.10f
            else -> 0.05f
        }

        // 4. Focus Sharpness Bonus (in-focus hero beats blurry background)
        val focusWeight = candidate.focusSharpness.coerceIn(0f, 1f) * 0.16f

        // 5. Cross-Frame Stability Bonus (matches recent Online/Session hero)
        val stabilityWeight = if (!recentHeroLabel.isNullOrBlank() &&
            (lbl.contains(recentHeroLabel.lowercase()) || recentHeroLabel.lowercase().contains(lbl))
        ) 0.12f else 0f

        // 6. Neural Aesthetic, Technical, Depth Pop & Leading Lines (v6.4.0)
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

        // 7. DINOv2 Semantic Distinctiveness & FFNet-40S Outdoor Scene Bonus (v6.6.0)
        val dinoWeight = candidate.semanticDistinctiveness?.let {
            (it - 0.20f).coerceIn(-0.06f, 0.24f)
        } ?: 0f
        val sceneBonusWeight = candidate.sceneOutdoorBonus.coerceIn(0f, 0.14f)

        return (candidate.confidence.coerceIn(0f, 1f) * 0.45f) +
            semanticWeight + proximityWeight + sizeWeight + focusWeight + stabilityWeight +
            nimaAestheticWeight + nimaTechnicalWeight + depthPopWeight + leadingLinesWeight +
            dinoWeight + sceneBonusWeight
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
