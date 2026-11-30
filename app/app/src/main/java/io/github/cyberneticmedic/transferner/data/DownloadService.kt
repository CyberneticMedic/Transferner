package io.github.cyberneticmedic.transferner.data

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import io.github.cyberneticmedic.transferner.R
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch

/**
 * Runs [Downloads]' request as a dataSync foreground service (D-051), with a progress notification and a Cancel
 * action. Started only by [start], from the Download tap while the app is visible; the bundle-server probe runs
 * in the job, not before the start. START_NOT_STICKY: after a process kill the user resumes from the app (the
 * installed bundle and the .part files are kept).
 *
 * Every onStartCommand and the job's end run on the main thread, so the service always stops with the id of the
 * last start it handled: a start queued meanwhile is never torn down before its startForeground (the system would
 * crash the app), and a Cancel tap after the job ended stops a service it created instead of leaving it running.
 */
class DownloadService : Service() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val main = Handler(Looper.getMainLooper())
    private var job: Job? = null
    private var lastStartId = 0
    private var destroyed = false
    private var wake: PowerManager.WakeLock? = null
    @Volatile private var lastNote = 0L

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        channel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        lastStartId = startId
        if (intent?.action == ACTION_CANCEL) {
            // from the notification, through startService: no startForeground is owed, so none is made
            Downloads.cancel()
            if (job == null) stopNow()
            return START_NOT_STICKY
        }
        // from Downloads.start, through startForegroundService: go foreground within seconds or the app is killed
        try {
            ServiceCompat.startForeground(this, NOTE_ID, note(null, "Starting the model download…"),
                ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        } catch (e: Exception) {
            // Android 15+: the day's dataSync time is used up, or the start came too late for a foreground service
            if (job == null) {
                Downloads.fail("Android did not let the model download start (${e.message ?: e.javaClass.simpleName}). Open the app and try again.")
                stopNow()
            }
            return START_NOT_STICKY
        }
        if (job == null) launchNext()
        return START_NOT_STICKY
    }

    /** Runs the pending request, or stops when there is none (a start the controller already gave up on). */
    private fun launchNext() {
        val req = Downloads.take() ?: run { stopNow(); return }
        // the screen may go off during the 2-10 min download: keep the CPU up (1 h cap; released at the end)
        wake?.takeIf { it.isHeld }?.release()
        wake = runCatching {
            (getSystemService(POWER_SERVICE) as PowerManager)
                .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "transferner:bundle-download").apply { acquire(60 * 60_000L) }
        }.getOrNull()
        getSystemService(NotificationManager::class.java)?.cancel(RESULT_ID)
        job = scope.launch {
            try {
                Downloads.run(req) { p ->
                    val now = System.currentTimeMillis()
                    if (now - lastNote >= 1000) { lastNote = now; notifyProgress(p) }   // the system drops faster updates
                }
            } finally {
                main.post { jobEnded() }
            }
        }
    }

    private fun jobEnded() {
        job = null
        postResult()
        if (destroyed) return
        if (Downloads.hasPending()) { launchNext(); return }     // a Download tap while this job was finishing
        stopNow()
    }

    private fun stopNow() {
        wake?.takeIf { it.isHeld }?.release()
        wake = null
        ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
        stopSelf(lastStartId)
    }

    /** Android 15+: dataSync services get 6 h a day in the background. Stop within seconds, or the app is crashed. */
    override fun onTimeout(startId: Int, fgsType: Int) {
        Downloads.cancel("Android stopped the model download: its daily time for background transfers is used up. Open the app and tap Download to resume.")
        stopNow()
    }

    override fun onDestroy() {
        destroyed = true
        // only when nothing stopped it yet: after onTimeout (or a user Cancel) the job may still be unwinding here,
        // and the controller keeps that first reason
        if (job?.isActive == true) Downloads.cancel("The model download service was stopped. Tap Download to resume.")
        scope.cancel()
        wake?.takeIf { it.isHeld }?.release()
        wake = null
        super.onDestroy()
    }

    private fun channel() {
        val nm = getSystemService(NotificationManager::class.java) ?: return
        if (nm.getNotificationChannel(CHANNEL) == null)
            nm.createNotificationChannel(NotificationChannel(CHANNEL, "Model downloads", NotificationManager.IMPORTANCE_LOW))
    }

    /** Opens the app where it was (the launcher intent brings the existing task forward). */
    private fun openApp(): PendingIntent? = packageManager.getLaunchIntentForPackage(packageName)?.let {
        PendingIntent.getActivity(this, 0, it, PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
    }

    private fun note(p: Progress?, text: String): Notification {
        val cancel = PendingIntent.getService(this, 1, Intent(this, DownloadService::class.java).setAction(ACTION_CANCEL),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
        val pct = p?.takeIf { it.totalBytes > 0 }?.let { (100 * it.doneBytes / it.totalBytes).toInt().coerceIn(0, 100) }
        return NotificationCompat.Builder(this, CHANNEL)
            .setSmallIcon(R.drawable.ic_list)
            .setContentTitle("Downloading models")
            .setContentText(text)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setSilent(true)
            .setContentIntent(openApp())
            .setProgress(100, pct ?: 0, pct == null)
            .addAction(0, "Cancel", cancel)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .build()
    }

    private fun notifyProgress(p: Progress) {
        val text = "%.0f of %.0f MB".format(p.doneBytes / 1048576.0, p.totalBytes / 1048576.0)
        // without POST_NOTIFICATIONS (Android 13+, denied) this shows nothing; the download runs regardless
        runCatching { getSystemService(NotificationManager::class.java)?.notify(NOTE_ID, note(p, text)) }
    }

    private fun postResult() {
        val (title, text) = when (val s = Downloads.state.value) {
            is DownloadController.State.Done -> "New models installed" to "Models ${s.version} are ready."
            is DownloadController.State.Failed -> if (s.cancelled) return else "Model download stopped" to s.message
            else -> return
        }
        runCatching {
            getSystemService(NotificationManager::class.java)?.notify(RESULT_ID, NotificationCompat.Builder(this, CHANNEL)
                .setSmallIcon(R.drawable.ic_list).setContentTitle(title).setContentText(text)
                .setStyle(NotificationCompat.BigTextStyle().bigText(text))
                .setContentIntent(openApp()).setAutoCancel(true).build())
        }
    }

    companion object {
        const val CHANNEL = "downloads"
        const val NOTE_ID = 41
        const val RESULT_ID = 42
        const val ACTION_START = "io.github.cyberneticmedic.transferner.START_DOWNLOAD"
        const val ACTION_CANCEL = "io.github.cyberneticmedic.transferner.CANCEL_DOWNLOAD"

        /** [Downloads.start]'s launcher: must run while the app is visible (it throws otherwise on Android 12+). */
        fun start(ctx: Context) {
            ContextCompat.startForegroundService(ctx, Intent(ctx, DownloadService::class.java).setAction(ACTION_START))
        }
    }
}
