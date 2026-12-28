package eu.indukto.zoombox

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.util.Log
import androidx.core.app.NotificationCompat

/**
 * Short-lived Foreground Service (`shortService` on Android 14+/API 34+) that keeps
 * queued Stage-2 AI photo rendering alive if the user presses Home/Back right after
 * capturing, then immediately calls [stopSelf] as soon as the queue empties so 0% RAM
 * stays occupied in the background.
 */
class PhotoRenderService : Service() {

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        ensureChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val count = PhotoRenderQueueManager.pendingCount().coerceAtLeast(1)
        val notification = buildNotification(count)
        // Always enter foreground BEFORE any early stopSelf() to avoid
        // Android 12-16 ForegroundServiceDidNotStartInTimeException when jobs finish in <200ms.
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                startForeground(
                    NOTIFICATION_ID,
                    notification,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_SHORT_SERVICE
                )
            } else {
                startForeground(NOTIFICATION_ID, notification)
            }
            isRunningForeground = true
        } catch (e: Exception) {
            Log.w(TAG, "startForeground unavailable; continuing in process queue", e)
        }
        if (intent?.action == ACTION_STOP_IF_IDLE || !PhotoRenderQueueManager.hasPendingWork()) {
            stopGracefully()
            return START_NOT_STICKY
        }
        PhotoRenderQueueManager.kickWorker(applicationContext)
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        isRunningForeground = false
        super.onDestroy()
    }

    override fun onTimeout(startId: Int) {
        // Android 14+ shortService timeout safety: stop cleanly; remaining jobs stay in
        // pending_render_jobs.json on disk and resume automatically on next launch.
        Log.w(TAG, "shortService timeout reached; stopping foreground cleanly")
        stopGracefully()
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        Log.w(TAG, "shortService timeout reached (type=$fgsType); stopping foreground cleanly")
        stopGracefully()
    }

    private fun stopGracefully() {
        runCatching { stopForeground(STOP_FOREGROUND_REMOVE) }
        stopSelf()
    }

    private fun ensureChannel() {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager ?: return
        val existing = nm.getNotificationChannel(CHANNEL_ID)
        if (existing != null) return
        val channel = NotificationChannel(
            CHANNEL_ID,
            "Photo Processing",
            NotificationManager.IMPORTANCE_LOW
        ).apply {
            description = "Menyelesaikan penyempurnaan foto AI di latar belakang"
            setShowBadge(false)
            enableLights(false)
            enableVibration(false)
        }
        nm.createNotificationChannel(channel)
    }

    private fun buildNotification(pendingCount: Int): Notification {
        val isId = AppLanguage.getCurrent(applicationContext) == AppLanguage.INDONESIAN
        val title = if (isId) "TerasFrame" else "TerasFrame"
        val body = if (isId) {
            if (pendingCount > 1) "Menyempurnakan $pendingCount foto di latar belakang..."
            else "Menyempurnakan foto di latar belakang..."
        } else {
            if (pendingCount > 1) "Enhancing $pendingCount photos in background..."
            else "Enhancing photo in background..."
        }
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setContentTitle(title)
            .setContentText(body)
            .setOngoing(true)
            .setSilent(true)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .setProgress(0, 0, true)
            .build()
    }

    companion object {
        private const val TAG = "PhotoRenderService"
        private const val CHANNEL_ID = "terasframe_photo_render"
        private const val NOTIFICATION_ID = 8761
        private const val ACTION_START = "eu.indukto.zoombox.action.RENDER_START"
        private const val ACTION_STOP_IF_IDLE = "eu.indukto.zoombox.action.RENDER_STOP_IF_IDLE"
        @Volatile
        private var isRunningForeground = false

        fun start(context: Context) {
            val appCtx = context.applicationContext
            val intent = Intent(appCtx, PhotoRenderService::class.java).setAction(ACTION_START)
            try {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    appCtx.startForegroundService(intent)
                } else {
                    appCtx.startService(intent)
                }
            } catch (e: Exception) {
                Log.w(TAG, "Could not start foreground service (background restriction); worker still active", e)
            }
        }

        fun stopIfIdle(context: Context) {
            if (PhotoRenderQueueManager.hasPendingWork()) return
            // If startForegroundService() is still in-flight (isRunningForeground == false),
            // let onStartCommand() call startForeground() + stopGracefully() safely.
            if (!isRunningForeground) return
            val appCtx = context.applicationContext
            runCatching {
                appCtx.stopService(Intent(appCtx, PhotoRenderService::class.java))
            }
        }
    }
}
