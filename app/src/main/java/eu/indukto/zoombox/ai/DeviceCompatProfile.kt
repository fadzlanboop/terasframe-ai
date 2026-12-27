package eu.indukto.zoombox.ai

import android.app.ActivityManager
import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorManager
import android.os.Build

/**
 * Samsung-priority & global Android compatibility profile (v5.5.0).
 * Ensures smooth 60 FPS preview, reliable gyro tracking, and safe LiteRT fallbacks
 * on Samsung One UI (Snapdragon & Exynos) as well as all Android 10+ devices.
 */
object DeviceCompatProfile {

    enum class DeviceTier(
        val label: String,
        val preferredAiIntervalMs: Long,
        val enableHeavyDepth: Boolean,
        val enableLineModel: Boolean,
        val preferCpuXnnpackFallback: Boolean
    ) {
        SAMSUNG_FLAGSHIP("Samsung Flagship", 85L, true, true, false),
        SAMSUNG_MIDRANGE("Samsung Galaxy A/M", 125L, true, true, true),
        GLOBAL_HIGH_RAM("Global High-RAM", 95L, true, true, false),
        GLOBAL_STANDARD("Global Standard", 140L, false, true, true),
        GLOBAL_LOW_RAM("Global Entry", 220L, false, false, true)
    }

    data class GyroSelection(
        val sensorType: Int,
        val sensorName: String,
        val needsBiasCalibration: Boolean
    )

    fun detectTier(context: Context): DeviceTier {
        val am = runCatching { context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager }.getOrNull()
        val memInfo = ActivityManager.MemoryInfo()
        val totalRamGb = if (am != null) {
            am.getMemoryInfo(memInfo)
            (memInfo.totalMem / (1024L * 1024L * 1024L)).toInt()
        } else 6
        return classify(Build.MANUFACTURER.orEmpty(), Build.MODEL.orEmpty(), totalRamGb)
    }

    /** Pure JVM-testable device tier classification. */
    fun classify(manufacturer: String, model: String, totalRamGb: Int): DeviceTier {
        val mfr = manufacturer.trim().lowercase()
        val mdl = model.trim().uppercase()
        val isSamsung = mfr.contains("samsung")
        if (isSamsung) {
            val isFlagshipModel = mdl.startsWith("SM-A566") || mdl.contains("A56") ||
                mdl.startsWith("SM-S") || mdl.startsWith("SM-F") ||
                mdl.startsWith("SM-G9") || mdl.startsWith("SM-N9")
            return if (isFlagshipModel || totalRamGb >= 8) {
                DeviceTier.SAMSUNG_FLAGSHIP
            } else {
                DeviceTier.SAMSUNG_MIDRANGE
            }
        }
        return when {
            totalRamGb >= 8 -> DeviceTier.GLOBAL_HIGH_RAM
            totalRamGb >= 5 -> DeviceTier.GLOBAL_STANDARD
            else -> DeviceTier.GLOBAL_LOW_RAM
        }
    }

    /** Safe global gyro sensor hierarchy for all Android OEMs. */
    fun selectBestGyroSensor(context: Context): GyroSelection? {
        val sm = runCatching { context.getSystemService(Context.SENSOR_SERVICE) as? SensorManager }.getOrNull()
            ?: return null
        return when {
            sm.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR) != null ->
                GyroSelection(Sensor.TYPE_GAME_ROTATION_VECTOR, "GameRotationVector", false)
            sm.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR) != null ->
                GyroSelection(Sensor.TYPE_ROTATION_VECTOR, "RotationVector", false)
            sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE) != null ->
                GyroSelection(Sensor.TYPE_GYROSCOPE, "RawGyroscope", true)
            else -> null
        }
    }
}
