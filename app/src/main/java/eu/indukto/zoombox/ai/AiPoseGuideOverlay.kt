package eu.indukto.zoombox.ai

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

enum class PoseCategory(val labelId: String, val labelEn: String) {
    STAND("Berdiri", "Stand"),
    SIT("Duduk", "Sit"),
    SELFIE("Selfie", "Selfie"),
    DUO("Berdua", "Duo"),
    EDITORIAL("Editorial", "Editorial")
}

data class PosePreset(
    val id: String,
    val nameId: String,
    val nameEn: String,
    val category: PoseCategory,
    val tipId: String,
    val tipEn: String
)

object AiPoseCatalog {
    val presets: List<PosePreset> = listOf(
        // STAND
        PosePreset("stand_casual", "Berdiri Santai", "Casual Stand", PoseCategory.STAND,
            "Berat badan di satu kaki, bahu rileks 15°.", "Shift weight to one leg, relax shoulders 15°."),
        PosePreset("stand_shoulder", "Toleh Bahu", "Over Shoulder", PoseCategory.STAND,
            "Badan menyamping 45°, menoleh santai ke lensa.", "Turn body 45°, glance naturally over shoulder."),
        PosePreset("stand_walk", "Jalan Candid", "Walking Candid", PoseCategory.STAND,
            "Melangkah pelan ke depan sambil menatap santai.", "Take a slow step forward, candid natural gaze."),
        PosePreset("stand_pocket", "Tangan Saku", "Hands in Pocket", PoseCategory.STAND,
            "Satu tangan di saku, dagu sedikit terangkat.", "One hand in pocket, chin lifted subtly."),
        PosePreset("stand_editorial", "Editorial Tengah", "Center Editorial", PoseCategory.STAND,
            "Berdiri tegak simetris tepat di tengah frame.", "Stand centered symmetrically for clean editorial look."),
        PosePreset("stand_lean", "Sandar Bingkai", "Wall / Frame Lean", PoseCategory.STAND,
            "Sandarkan bahu ke dinding/tiang, satu kaki silang.", "Lean shoulder lightly on wall/pillar, cross one foot."),
        // SIT
        PosePreset("sit_cafe", "Meja Kafe", "Cafe Table", PoseCategory.SIT,
            "Siku di meja, pegang cangkir santai, badan condong ringan.", "Rest elbow on table, hold cup gently, lean slightly."),
        PosePreset("sit_window", "Tepi Jendela", "Window Gaze", PoseCategory.SIT,
            "Menghadap cahaya jendela, profil lembut.", "Face window light softly for natural side profile."),
        PosePreset("sit_stairs", "Duduk Tangga", "Stairs Sit", PoseCategory.SIT,
            "Satu lutut lebih tinggi, tangan bertumpu santai.", "One knee higher than the other, hands relaxed."),
        PosePreset("sit_cross", "Santai Silang", "Cross-Legged", PoseCategory.SIT,
            "Duduk miring 30°, kaki disilang agar tampak jenjang.", "Angle torso 30°, cross legs to elongate posture."),
        // SELFIE
        PosePreset("selfie_chin", "Topang Dagu", "Chin Rest", PoseCategory.SELFIE,
            "Posisikan mata di garis 1/3 atas, tangan menopang ringan.", "Place eyes on upper third, rest chin lightly."),
        PosePreset("selfie_profile", "Profil Samping", "Soft Profile", PoseCategory.SELFIE,
            "Miringkan wajah 25° ke arah datangnya cahaya.", "Turn face 25° toward the soft light source."),
        PosePreset("selfie_high", "High Angle", "High Angle", PoseCategory.SELFIE,
            "Angkat kamera sedikit di atas mata, dagu rileks.", "Hold camera slightly above eye level, relax chin."),
        PosePreset("selfie_center", "Close-Up Tengah", "Center Close-Up", PoseCategory.SELFIE,
            "Pusatkan wajah di tengah dengan headroom rapi.", "Center face cleanly with balanced headroom."),
        // DUO
        PosePreset("duo_walk", "Jalan Berdua", "Couple Walk", PoseCategory.DUO,
            "Berjalan berdampingan santai, saling menoleh ringan.", "Walk side-by-side naturally, light glance."),
        PosePreset("duo_candid", "Candid Tawa", "Candid Duo", PoseCategory.DUO,
            "Saling mendekat di tengah frame, ekspresi natural.", "Bring shoulders close in center frame, candid laugh."),
        // v8.4.7 Pro Photographer Pose Bank (+20 curated Framed/GudoCam templates = 36 total)
        PosePreset("stand_back_view", "Tampak Belakang", "Scenic Back View", PoseCategory.STAND,
            "Menghadap pemandangan, kepala sedikit menoleh 20°.", "Face the scenery, turn head slightly 20°."),
        PosePreset("stand_coat_drape", "Jaket Bahu", "Jacket Over Shoulder", PoseCategory.STAND,
            "Satu tangan memegang jaket di bahu, pinggul miring ringan.", "Hold jacket casually over shoulder, slight hip shift."),
        PosePreset("stand_hair_tuck", "Rapikan Rambut", "Hair Tuck Candid", PoseCategory.STAND,
            "Satu tangan merapikan rambut, tatapan santai ke samping.", "Tuck hair lightly with one hand, relaxed off-camera gaze."),
        PosePreset("stand_street_cross", "Zebra Cross", "Street Stride", PoseCategory.STAND,
            "Langkah lebar natural di sepertiga kiri/kanan jalan.", "Confident natural stride placed on the side third."),
        PosePreset("stand_archway", "Bingkai Pintu", "Archway Frame", PoseCategory.STAND,
            "Berdiri di tengah lengkungan pintu/lorong simetris.", "Stand centered inside doorway or corridor arch."),
        PosePreset("stand_sunset_arms", "Siluet Senja", "Sunset Arms Open", PoseCategory.STAND,
            "Rentangkan tangan ringan menghadap cahaya langit senja.", "Open arms softly toward sunset sky silhouette."),
        PosePreset("sit_floor_editorial", "Duduk Lantai", "Floor Editorial", PoseCategory.SIT,
            "Satu lutut ditekuk, siku bertumpu santai di lutut.", "Bend one knee up, rest elbow naturally on knee."),
        PosePreset("sit_bench_side", "Bangku Taman", "Park Bench Side", PoseCategory.SIT,
            "Duduk menyamping di tepi bangku, kaki menjulur diagonal.", "Sit sideways on bench edge, legs angled diagonally."),
        PosePreset("sit_balcony_lean", "Sandar Balkon", "Balcony Lean", PoseCategory.SIT,
            "Kedua siku bertumpu di pagar balkon, lihat ke kejauhan.", "Rest both elbows on balcony rail, gaze into distance."),
        PosePreset("sit_coffee_overhead", "Kopi & Tangan", "Coffee Lean-In", PoseCategory.SIT,
            "Condong sedikit ke depan di meja kafe, dua tangan di cangkir.", "Lean slightly forward over cafe table, hands around cup."),
        PosePreset("selfie_mirror_fit", "Mirror OOTD", "Mirror Fit Check", PoseCategory.SELFIE,
            "HP sedikit miring di dada, satu kaki maju agar jenjang.", "Tilt phone lightly at chest, step one foot forward."),
        PosePreset("selfie_sun_kissed", "Cahaya Emas", "Golden Sun-Kissed", PoseCategory.SELFIE,
            "Hadapkan pipi ke cahaya matahari sore dari samping 35°.", "Angle cheek 35° into warm side sunlight."),
        PosePreset("selfie_hand_frame", "Tangan di Pipi", "Soft Cheek Frame", PoseCategory.SELFIE,
            "Tempelkan jari lembut di pipi/rahang, bahu sedikit naik.", "Rest fingers lightly along cheek, soften shoulders."),
        PosePreset("selfie_shoulder_pop", "Bahu Serong", "Shoulder Pop", PoseCategory.SELFIE,
            "Putar bahu 30° ke samping agar garis leher lebih tegas.", "Angle shoulders 30° to define neckline cleanly."),
        PosePreset("duo_back_hug", "Peluk Belakang", "Warm Back Hug", PoseCategory.DUO,
            "Berdiri rapat di tengah frame, kepala saling mendekat.", "Stand close in center frame, bring heads gently together."),
        PosePreset("duo_forehead", "Dahi Bertemu", "Forehead Touch", PoseCategory.DUO,
            "Profil samping saling berhadapan dekat di sepertiga tengah.", "Side profiles facing closely in the center third."),
        PosePreset("duo_cafe_opposite", "Kafe Berhadapan", "Cafe Across Table", PoseCategory.DUO,
            "Duduk berseberangan di meja kafe, fokus ke interaksi hangat.", "Sit across cafe table, capture warm natural interaction."),
        PosePreset("duo_height_diff", "Sandar Bahu", "Shoulder Lean Duo", PoseCategory.DUO,
            "Satu orang bersandar santai di bahu pasangan, senyum tipis.", "Lean lightly onto partner's shoulder, relaxed smile."),
        PosePreset("edit_low_angle_power", "Low Angle Pro", "Low-Angle Hero", PoseCategory.EDITORIAL,
            "Turunkan kamera sejajar pinggang agar tubuh tampak megah.", "Lower camera to waist level for heroic editorial height."),
        PosePreset("edit_silhouette_frame", "Frame Minimalis", "Minimalist Negative Space", PoseCategory.EDITORIAL,
            "Tempatkan subjek kecil di 1/3 bawah dengan 2/3 ruang lega.", "Place subject compact on lower third with 2/3 clean space.")
    )
}

/**
 * Clean Framed-style minimalist translucent vector Pose Guide overlay drawn directly on Canvas
 * (0 APK bloat, 120fps, works on both rear and front/selfie cameras).
 */
@Composable
fun AiPoseGuideCanvas(
    poseIndex: Int,
    isFrontCamera: Boolean,
    modifier: Modifier = Modifier
) {
    val preset = AiPoseCatalog.presets.getOrNull(poseIndex) ?: return
    Canvas(
        modifier = modifier
            .fillMaxSize()
            .graphicsLayer {
                if (isFrontCamera) scaleX = -1f
            }
    ) {
        val w = size.width
        val h = size.height
        val shadowStroke = Stroke(width = 3.2.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round)
        val mainStroke = Stroke(width = 1.6.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round)
        val shadowColor = Color.Black.copy(alpha = 0.36f)
        val lineColor = Color.White.copy(alpha = 0.78f)

        fun strokePath(path: Path) {
            drawPath(path, shadowColor, style = shadowStroke)
            drawPath(path, lineColor, style = mainStroke)
        }

        fun drawHead(cx: Float, cy: Float, rx: Float, ry: Float) {
            val p = Path().apply {
                addOval(
                    androidx.compose.ui.geometry.Rect(
                        left = cx - rx,
                        top = cy - ry,
                        right = cx + rx,
                        bottom = cy + ry
                    )
                )
            }
            strokePath(p)
        }

        when (preset.id) {
            "stand_casual", "stand_editorial" -> {
                val shift = if (preset.id == "stand_casual") 0.02f else 0f
                drawHead(w * (0.50f + shift), h * 0.24f, w * 0.055f, h * 0.055f)
                val body = Path().apply {
                    // Shoulders & torso
                    moveTo(w * (0.37f + shift), h * 0.35f)
                    quadraticTo(w * (0.50f + shift), h * 0.31f, w * (0.63f + shift), h * 0.35f)
                    // Left & right torso silhouette
                    moveTo(w * (0.40f + shift), h * 0.35f)
                    lineTo(w * (0.42f + shift), h * 0.58f)
                    lineTo(w * (0.41f + shift), h * 0.88f)
                    moveTo(w * (0.60f + shift), h * 0.35f)
                    lineTo(w * (0.58f + shift), h * 0.58f)
                    lineTo(w * (0.61f + shift), h * 0.88f)
                    // Arms relaxed
                    moveTo(w * (0.37f + shift), h * 0.35f)
                    quadraticTo(w * (0.33f + shift), h * 0.49f, w * (0.36f + shift), h * 0.62f)
                    moveTo(w * (0.63f + shift), h * 0.35f)
                    quadraticTo(w * (0.67f + shift), h * 0.49f, w * (0.64f + shift), h * 0.62f)
                }
                strokePath(body)
            }
            "stand_shoulder" -> {
                drawHead(w * 0.47f, h * 0.25f, w * 0.055f, h * 0.055f)
                val body = Path().apply {
                    moveTo(w * 0.37f, h * 0.35f)
                    quadraticTo(w * 0.49f, h * 0.32f, w * 0.62f, h * 0.38f)
                    lineTo(w * 0.60f, h * 0.62f)
                    lineTo(w * 0.63f, h * 0.88f)
                    moveTo(w * 0.39f, h * 0.36f)
                    lineTo(w * 0.43f, h * 0.61f)
                    lineTo(w * 0.42f, h * 0.88f)
                }
                strokePath(body)
            }
            "stand_walk" -> {
                drawHead(w * 0.50f, h * 0.23f, w * 0.052f, h * 0.052f)
                val body = Path().apply {
                    moveTo(w * 0.39f, h * 0.34f)
                    quadraticTo(w * 0.50f, h * 0.30f, w * 0.61f, h * 0.34f)
                    moveTo(w * 0.41f, h * 0.34f)
                    lineTo(w * 0.43f, h * 0.57f)
                    lineTo(w * 0.36f, h * 0.88f)
                    moveTo(w * 0.59f, h * 0.34f)
                    lineTo(w * 0.56f, h * 0.57f)
                    lineTo(w * 0.64f, h * 0.86f)
                    moveTo(w * 0.39f, h * 0.34f)
                    lineTo(w * 0.33f, h * 0.56f)
                    moveTo(w * 0.61f, h * 0.34f)
                    lineTo(w * 0.66f, h * 0.53f)
                }
                strokePath(body)
            }
            "stand_pocket", "stand_lean" -> {
                val leanX = if (preset.id == "stand_lean") -0.05f else 0f
                drawHead(w * (0.50f + leanX), h * 0.24f, w * 0.054f, h * 0.054f)
                val body = Path().apply {
                    moveTo(w * (0.37f + leanX), h * 0.34f)
                    quadraticTo(w * (0.50f + leanX), h * 0.31f, w * (0.63f + leanX), h * 0.35f)
                    // Bent arm to pocket
                    moveTo(w * (0.37f + leanX), h * 0.34f)
                    lineTo(w * (0.31f + leanX), h * 0.48f)
                    lineTo(w * (0.42f + leanX), h * 0.57f)
                    // Relaxed arm
                    moveTo(w * (0.63f + leanX), h * 0.35f)
                    lineTo(w * (0.65f + leanX), h * 0.58f)
                    // Legs
                    moveTo(w * (0.42f + leanX), h * 0.57f)
                    lineTo(w * (0.43f + leanX), h * 0.88f)
                    moveTo(w * (0.58f + leanX), h * 0.57f)
                    lineTo(w * (0.55f + leanX), h * 0.88f)
                }
                strokePath(body)
            }
            "sit_cafe", "sit_window" -> {
                drawHead(w * 0.50f, h * 0.31f, w * 0.068f, h * 0.068f)
                val body = Path().apply {
                    moveTo(w * 0.34f, h * 0.44f)
                    quadraticTo(w * 0.50f, h * 0.39f, w * 0.66f, h * 0.44f)
                    // Forearms resting on table line
                    moveTo(w * 0.34f, h * 0.44f)
                    lineTo(w * 0.30f, h * 0.62f)
                    lineTo(w * 0.46f, h * 0.66f)
                    moveTo(w * 0.66f, h * 0.44f)
                    lineTo(w * 0.70f, h * 0.62f)
                    lineTo(w * 0.54f, h * 0.66f)
                    // Subtle table horizon
                    moveTo(w * 0.16f, h * 0.72f)
                    lineTo(w * 0.84f, h * 0.72f)
                }
                strokePath(body)
            }
            "sit_stairs", "sit_cross" -> {
                drawHead(w * 0.48f, h * 0.28f, w * 0.058f, h * 0.058f)
                val body = Path().apply {
                    moveTo(w * 0.36f, h * 0.40f)
                    quadraticTo(w * 0.48f, h * 0.36f, w * 0.60f, h * 0.40f)
                    lineTo(w * 0.62f, h * 0.62f)
                    lineTo(w * 0.44f, h * 0.66f)
                    lineTo(w * 0.52f, h * 0.86f)
                    moveTo(w * 0.38f, h * 0.41f)
                    lineTo(w * 0.36f, h * 0.64f)
                    lineTo(w * 0.56f, h * 0.74f)
                    lineTo(w * 0.40f, h * 0.86f)
                }
                strokePath(body)
            }
            "selfie_chin", "selfie_profile", "selfie_high", "selfie_center" -> {
                val headY = if (preset.id == "selfie_high") 0.38f else 0.35f
                val headX = if (preset.id == "selfie_profile") 0.53f else 0.50f
                drawHead(w * headX, h * headY, w * 0.145f, h * 0.135f)
                val body = Path().apply {
                    // Neck & shoulders
                    moveTo(w * (headX - 0.05f), h * (headY + 0.13f))
                    lineTo(w * (headX - 0.06f), h * (headY + 0.20f))
                    quadraticTo(w * (headX - 0.24f), h * (headY + 0.23f), w * (headX - 0.30f), h * 0.84f)
                    moveTo(w * (headX + 0.05f), h * (headY + 0.13f))
                    lineTo(w * (headX + 0.06f), h * (headY + 0.20f))
                    quadraticTo(w * (headX + 0.24f), h * (headY + 0.23f), w * (headX + 0.30f), h * 0.84f)
                    // Eye-line subtle reference ticks
                    moveTo(w * (headX - 0.10f), h * (headY - 0.01f))
                    lineTo(w * (headX - 0.04f), h * (headY - 0.01f))
                    moveTo(w * (headX + 0.04f), h * (headY - 0.01f))
                    lineTo(w * (headX + 0.10f), h * (headY - 0.01f))
                }
                strokePath(body)
            }
            else -> {
                // DUO poses
                drawHead(w * 0.39f, h * 0.26f, w * 0.052f, h * 0.052f)
                drawHead(w * 0.61f, h * 0.29f, w * 0.050f, h * 0.050f)
                val body = Path().apply {
                    // Left person
                    moveTo(w * 0.28f, h * 0.37f)
                    quadraticTo(w * 0.39f, h * 0.33f, w * 0.49f, h * 0.37f)
                    moveTo(w * 0.30f, h * 0.38f)
                    lineTo(w * 0.32f, h * 0.60f)
                    lineTo(w * 0.31f, h * 0.87f)
                    moveTo(w * 0.47f, h * 0.38f)
                    lineTo(w * 0.46f, h * 0.60f)
                    lineTo(w * 0.47f, h * 0.87f)
                    // Right person
                    moveTo(w * 0.51f, h * 0.40f)
                    quadraticTo(w * 0.61f, h * 0.36f, w * 0.72f, h * 0.40f)
                    moveTo(w * 0.53f, h * 0.41f)
                    lineTo(w * 0.54f, h * 0.62f)
                    lineTo(w * 0.53f, h * 0.87f)
                    moveTo(w * 0.70f, h * 0.41f)
                    lineTo(w * 0.68f, h * 0.62f)
                    lineTo(w * 0.69f, h * 0.87f)
                }
                strokePath(body)
            }
            "stand_back_view", "stand_archway", "edit_low_angle_power" -> {
                val headY = if (preset.id == "edit_low_angle_power") 0.18f else 0.25f
                drawHead(w * 0.50f, h * headY, w * 0.052f, h * 0.050f)
                val body = Path().apply {
                    moveTo(w * 0.36f, h * (headY + 0.11f))
                    quadraticTo(w * 0.50f, h * (headY + 0.07f), w * 0.64f, h * (headY + 0.11f))
                    moveTo(w * 0.39f, h * (headY + 0.11f))
                    lineTo(w * 0.42f, h * 0.60f)
                    lineTo(w * 0.40f, h * 0.90f)
                    moveTo(w * 0.61f, h * (headY + 0.11f))
                    lineTo(w * 0.58f, h * 0.60f)
                    lineTo(w * 0.62f, h * 0.90f)
                    if (preset.id == "stand_archway") {
                        moveTo(w * 0.18f, h * 0.92f)
                        lineTo(w * 0.18f, h * 0.30f)
                        quadraticTo(w * 0.50f, h * 0.05f, w * 0.82f, h * 0.30f)
                        lineTo(w * 0.82f, h * 0.92f)
                    }
                }
                strokePath(body)
            }
            "stand_coat_drape", "stand_hair_tuck", "stand_street_cross" -> {
                val cx = if (preset.id == "stand_street_cross") 0.44f else 0.50f
                drawHead(w * cx, h * 0.24f, w * 0.054f, h * 0.052f)
                val body = Path().apply {
                    moveTo(w * (cx - 0.12f), h * 0.35f)
                    quadraticTo(w * cx, h * 0.31f, w * (cx + 0.13f), h * 0.34f)
                    moveTo(w * (cx - 0.09f), h * 0.35f)
                    lineTo(w * (cx - 0.07f), h * 0.58f)
                    lineTo(w * (cx - 0.13f), h * 0.88f)
                    moveTo(w * (cx + 0.09f), h * 0.34f)
                    lineTo(w * (cx + 0.08f), h * 0.58f)
                    lineTo(w * (cx + 0.15f), h * 0.88f)
                    // Raised candid arm (hair tuck or coat over shoulder)
                    moveTo(w * (cx + 0.13f), h * 0.34f)
                    quadraticTo(w * (cx + 0.20f), h * 0.29f, w * (cx + 0.07f), h * 0.24f)
                    moveTo(w * (cx - 0.12f), h * 0.35f)
                    lineTo(w * (cx - 0.16f), h * 0.56f)
                }
                strokePath(body)
            }
            "stand_sunset_arms", "edit_silhouette_frame" -> {
                val isMini = preset.id == "edit_silhouette_frame"
                val headY = if (isMini) 0.56f else 0.28f
                val scale = if (isMini) 0.65f else 1.0f
                drawHead(w * 0.50f, h * headY, w * 0.052f * scale, h * 0.050f * scale)
                val body = Path().apply {
                    moveTo(w * (0.50f - 0.12f * scale), h * (headY + 0.10f * scale))
                    lineTo(w * (0.50f + 0.12f * scale), h * (headY + 0.10f * scale))
                    moveTo(w * (0.50f - 0.08f * scale), h * (headY + 0.10f * scale))
                    lineTo(w * (0.50f - 0.07f * scale), h * (headY + 0.58f * scale))
                    moveTo(w * (0.50f + 0.08f * scale), h * (headY + 0.10f * scale))
                    lineTo(w * (0.50f + 0.07f * scale), h * (headY + 0.58f * scale))
                    if (!isMini) {
                        moveTo(w * 0.38f, h * 0.38f)
                        lineTo(w * 0.18f, h * 0.28f)
                        moveTo(w * 0.62f, h * 0.38f)
                        lineTo(w * 0.82f, h * 0.28f)
                    }
                }
                strokePath(body)
            }
            "sit_floor_editorial", "sit_bench_side", "sit_balcony_lean", "sit_coffee_overhead" -> {
                val cx = if (preset.id == "sit_bench_side") 0.43f else 0.50f
                drawHead(w * cx, h * 0.32f, w * 0.060f, h * 0.058f)
                val body = Path().apply {
                    moveTo(w * (cx - 0.14f), h * 0.44f)
                    quadraticTo(w * cx, h * 0.39f, w * (cx + 0.14f), h * 0.44f)
                    moveTo(w * (cx - 0.12f), h * 0.44f)
                    lineTo(w * (cx - 0.16f), h * 0.66f)
                    lineTo(w * (cx + 0.08f), h * 0.72f)
                    moveTo(w * (cx + 0.12f), h * 0.44f)
                    lineTo(w * (cx + 0.18f), h * 0.66f)
                    lineTo(w * (cx + 0.22f), h * 0.86f)
                    if (preset.id == "sit_balcony_lean" || preset.id == "sit_coffee_overhead") {
                        moveTo(w * 0.14f, h * 0.68f)
                        lineTo(w * 0.86f, h * 0.68f)
                    }
                }
                strokePath(body)
            }
            "selfie_mirror_fit", "selfie_sun_kissed", "selfie_hand_frame", "selfie_shoulder_pop" -> {
                val cx = if (preset.id == "selfie_sun_kissed") 0.54f else 0.50f
                drawHead(w * cx, h * 0.34f, w * 0.105f, h * 0.105f)
                val body = Path().apply {
                    moveTo(w * (cx - 0.24f), h * 0.58f)
                    quadraticTo(w * cx, h * 0.48f, w * (cx + 0.24f), h * 0.60f)
                    moveTo(w * (cx - 0.22f), h * 0.58f)
                    lineTo(w * (cx - 0.26f), h * 0.88f)
                    moveTo(w * (cx + 0.22f), h * 0.60f)
                    lineTo(w * (cx + 0.25f), h * 0.88f)
                    if (preset.id == "selfie_hand_frame") {
                        moveTo(w * (cx - 0.15f), h * 0.56f)
                        quadraticTo(w * (cx - 0.12f), h * 0.44f, w * (cx - 0.08f), h * 0.40f)
                    }
                }
                strokePath(body)
            }
            "duo_back_hug", "duo_forehead", "duo_cafe_opposite", "duo_height_diff" -> {
                val sep = if (preset.id == "duo_cafe_opposite") 0.22f else 0.10f
                val leftY = if (preset.id == "duo_height_diff") 0.25f else 0.28f
                val rightY = if (preset.id == "duo_height_diff") 0.31f else 0.29f
                drawHead(w * (0.50f - sep), h * leftY, w * 0.056f, h * 0.055f)
                drawHead(w * (0.50f + sep), h * rightY, w * 0.054f, h * 0.053f)
                val body = Path().apply {
                    moveTo(w * (0.50f - sep - 0.11f), h * (leftY + 0.11f))
                    quadraticTo(w * (0.50f - sep), h * (leftY + 0.08f), w * (0.50f - sep + 0.10f), h * (leftY + 0.12f))
                    moveTo(w * (0.50f - sep - 0.09f), h * (leftY + 0.11f))
                    lineTo(w * (0.50f - sep - 0.08f), h * 0.86f)
                    moveTo(w * (0.50f + sep - 0.10f), h * (rightY + 0.11f))
                    quadraticTo(w * (0.50f + sep), h * (rightY + 0.08f), w * (0.50f + sep + 0.11f), h * (rightY + 0.12f))
                    moveTo(w * (0.50f + sep + 0.09f), h * (rightY + 0.12f))
                    lineTo(w * (0.50f + sep + 0.08f), h * 0.86f)
                }
                strokePath(body)
            }
        }
    }
}

/**
 * Compact horizontal pose picker strip designed to sit neatly in the black letterbox area
 * without obstructing the live camera viewfinder.
 */
@Composable
fun AiPoseSelectorStrip(
    activePoseIndex: Int,
    isIndonesian: Boolean,
    onSelectPose: (Int) -> Unit,
    onClose: () -> Unit,
    modifier: Modifier = Modifier
) {
    val activePreset = AiPoseCatalog.presets.getOrNull(activePoseIndex)
    Column(
        modifier = modifier
            .fillMaxWidth()
            .background(Color.Black.copy(alpha = 0.88f))
            .padding(horizontal = 12.dp, vertical = 6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp)
    ) {
        if (activePreset != null) {
            Text(
                text = if (isIndonesian) activePreset.tipId else activePreset.tipEn,
                color = Color(0xFFFBBF24),
                fontSize = 11.sp,
                fontWeight = FontWeight.Medium,
                maxLines = 1
            )
        }
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Box(
                modifier = Modifier
                    .clip(RoundedCornerShape(10.dp))
                    .background(if (activePoseIndex < 0) Color(0xFFFBBF24).copy(alpha = 0.22f) else Color.White.copy(alpha = 0.10f))
                    .border(
                        width = 1.dp,
                        color = if (activePoseIndex < 0) Color(0xFFFBBF24) else Color.White.copy(alpha = 0.16f),
                        shape = RoundedCornerShape(10.dp)
                    )
                    .clickable {
                        onSelectPose(-1)
                        onClose()
                    }
                    .padding(horizontal = 10.dp, vertical = 5.dp)
            ) {
                Text(
                    text = if (isIndonesian) "Off" else "Off",
                    color = if (activePoseIndex < 0) Color(0xFFFBBF24) else Color.White.copy(alpha = 0.85f),
                    fontSize = 11.sp,
                    fontWeight = FontWeight.SemiBold
                )
            }
            AiPoseCatalog.presets.forEachIndexed { idx, preset ->
                val selected = idx == activePoseIndex
                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(10.dp))
                        .background(if (selected) Color(0xFFFBBF24).copy(alpha = 0.22f) else Color.White.copy(alpha = 0.09f))
                        .border(
                            width = 1.dp,
                            color = if (selected) Color(0xFFFBBF24) else Color.White.copy(alpha = 0.14f),
                            shape = RoundedCornerShape(10.dp)
                        )
                        .clickable { onSelectPose(idx) }
                        .padding(horizontal = 10.dp, vertical = 5.dp)
                ) {
                    Text(
                        text = if (isIndonesian) preset.nameId else preset.nameEn,
                        color = if (selected) Color(0xFFFBBF24) else Color.White.copy(alpha = 0.90f),
                        fontSize = 11.sp,
                        fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium
                    )
                }
            }
        }
    }
}
