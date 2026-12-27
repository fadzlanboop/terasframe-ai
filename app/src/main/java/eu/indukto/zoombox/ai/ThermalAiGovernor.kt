package eu.indukto.zoombox.ai

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager

/**
 * Adaptive thermal & battery cadence governor for LiteRT inference (v5.8.0).
 *
 * Reads BOTH Android PowerManager thermal status AND real-time Samsung/global
 * BatteryManager.EXTRA_TEMPERATURE (°C) with a 4-second cache so the phone stays
 * cool during long sessions while keeping 3D Gyro tracking at full 60fps rate.
 */
object ThermalAiGovernor {

    enum class Tier(
        val inferenceIntervalMs: Long,
        val label: String,
        val maxInferenceThreads: Int,
        val allowHeavyBackgroundModels: Boolean,
        val briefCacheTtlMs: Long
    ) {
        NORMAL(
            inferenceIntervalMs = 135L,
            label = "Normal",
            maxInferenceThreads = 4,
            allowHeavyBackgroundModels = true,
            briefCacheTtlMs = 1_500L
        ),
        WARM(
            inferenceIntervalMs = 240L,
            label = "Hemat Suhu",
            maxInferenceThreads = 2,
            allowHeavyBackgroundModels = false,
            briefCacheTtlMs = 3_500L
        ),
        HOT_OR_LOW_BATTERY(
            inferenceIntervalMs = 420L,
            label = "Mode Dingin",
            maxInferenceThreads = 1,
            allowHeavyBackgroundModels = false,
            briefCacheTtlMs = 6_000L
        )
    }

    @Volatile
    private var cachedTier: Tier = Tier.NORMAL

    @Volatile
    private var lastSampleMs: Long = 0L

    private const val SAMPLE_CACHE_MS = 4_000L

    fun selectTier(context: Context): Tier {
        val now = System.currentTimeMillis()
        if (now - lastSampleMs < SAMPLE_CACHE_MS) {
            return cachedTier
        }
        val bm = runCatching { context.getSystemService(Context.BATTERY_SERVICE) as? BatteryManager }.getOrNull()
        val batteryPct = bm?.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY) ?: 100
        val batteryTempC = readBatteryTempCelsius(context)
        val thermalStatus = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val pm = runCatching { context.getSystemService(Context.POWER_SERVICE) as? PowerManager }.getOrNull()
            pm?.currentThermalStatus ?: PowerManager.THERMAL_STATUS_NONE
        } else {
            PowerManager.THERMAL_STATUS_NONE
        }
        return evaluate(thermalStatus, batteryPct, batteryTempC).also {
            cachedTier = it
            lastSampleMs = now
        }
    }

    private fun readBatteryTempCelsius(context: Context): Float {
        return runCatching {
            val intent = context.applicationContext.registerReceiver(
                null,
                IntentFilter(Intent.ACTION_BATTERY_CHANGED)
            )
            val rawTenths = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 340) ?: 340
            if (rawTenths in 50..800) rawTenths / 10f else 34.0f
        }.getOrDefault(34.0f)
    }

    /** Pure JVM-testable tier decision (backward-compatible 2-arg & thermal-temp 3-arg). */
    fun evaluate(thermalStatus: Int, batteryPct: Int, batteryTempC: Float = 34.0f): Tier {
        if (batteryPct in 1..15 || thermalStatus >= 3 || batteryTempC >= 40.5f) {
            return Tier.HOT_OR_LOW_BATTERY
        }
        if (batteryPct in 16..25 || thermalStatus >= 1 || batteryTempC >= 37.5f) {
            return Tier.WARM
        }
        return Tier.NORMAL
    }
}
