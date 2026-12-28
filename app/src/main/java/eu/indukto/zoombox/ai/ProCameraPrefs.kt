package eu.indukto.zoombox.ai

import android.content.Context
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager

/**
 * Lightweight pro-photographer preferences & tactile hardware feedback helper.
 * Keeps dual-save and tactile lock-tick cleanly decoupled from DataStore migrations.
 */
object ProCameraPrefs {
    private const val PREFS_NAME = "terasframe_pro_prefs"
    private const val KEY_DUAL_SAVE_AI_CROP = "dual_save_ai_crop"
    private const val KEY_AUTO_FORCE_STOP = "auto_force_stop_on_close"
    private const val KEY_CLOUD_AI_ASSIST = "cloud_ai_assist_optional"

    @Volatile
    var suppressAutoKillForSystemPicker: Boolean = false

    fun isAutoForceStopEnabled(context: Context?): Boolean {
        if (context == null) return true
        return runCatching {
            context.applicationContext
                .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .getBoolean(KEY_AUTO_FORCE_STOP, true)
        }.getOrDefault(true)
    }

    fun isCloudAiAssistEnabled(context: Context?): Boolean {
        if (context == null) return false
        return runCatching {
            context.applicationContext
                .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .getBoolean(KEY_CLOUD_AI_ASSIST, false)
        }.getOrDefault(false)
    }

    fun setCloudAiAssistEnabled(context: Context?, enabled: Boolean) {
        if (context == null) return
        runCatching {
            context.applicationContext
                .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putBoolean(KEY_CLOUD_AI_ASSIST, enabled)
                .apply()
        }
    }

    fun setAutoForceStopEnabled(context: Context?, enabled: Boolean) {
        if (context == null) return
        runCatching {
            context.applicationContext
                .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putBoolean(KEY_AUTO_FORCE_STOP, enabled)
                .apply()
        }
    }

    fun isDualSaveAiCropEnabled(context: Context?): Boolean {
        if (context == null) return false
        return runCatching {
            context.applicationContext
                .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .getBoolean(KEY_DUAL_SAVE_AI_CROP, false)
        }.getOrDefault(false)
    }

    fun setDualSaveAiCropEnabled(context: Context?, enabled: Boolean) {
        if (context == null) return
        runCatching {
            context.applicationContext
                .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putBoolean(KEY_DUAL_SAVE_AI_CROP, enabled)
                .apply()
        }
    }

    /**
     * Fires a crisp iOS-like physical tick (VibrationEffect.EFFECT_TICK) when the
     * AI framing box snaps to GREEN / LOCKED on Android Q+ (including Galaxy A56).
     */
    @Suppress("DEPRECATION")
    fun triggerTactileTick(context: Context?) {
        if (context == null) return
        runCatching {
            val appCtx = context.applicationContext
            val vibrator: Vibrator? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                val vm = appCtx.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager
                vm?.defaultVibrator
            } else {
                appCtx.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
            }
            if (vibrator == null || !vibrator.hasVibrator()) return
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                vibrator.vibrate(VibrationEffect.createPredefined(VibrationEffect.EFFECT_TICK))
            } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                vibrator.vibrate(VibrationEffect.createOneShot(18L, VibrationEffect.DEFAULT_AMPLITUDE))
            } else {
                vibrator.vibrate(18L)
            }
        }
    }
}
