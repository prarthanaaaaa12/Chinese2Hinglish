package com.offline.zhhitranslator.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.media.AudioDeviceCallback
import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.os.Binder
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import com.offline.zhhitranslator.R
import com.offline.zhhitranslator.data.ConvoLogger
import com.offline.zhhitranslator.data.ModelStore
import com.offline.zhhitranslator.pipeline.PipelineController
import com.offline.zhhitranslator.pipeline.StageState
import com.offline.zhhitranslator.pipeline.TranslatedTurn
import com.offline.zhhitranslator.ui.MainActivity
import com.offline.zhhitranslator.ui.UiState
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.io.File

/**
 * Foreground microphone service that owns:
 *  - PipelineController
 *  - RadioGuard
 *  - ConvoLogger
 *  - PowerManager PARTIAL_WAKE_LOCK
 */
class TranslatorService : Service() {

    inner class LocalBinder : Binder() {
        fun getService(): TranslatorService = this@TranslatorService
    }

    private val binder = LocalBinder()
    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

    private lateinit var modelStore: ModelStore
    private lateinit var convoLogger: ConvoLogger
    private lateinit var radioGuard: RadioGuard
    private lateinit var pipelineController: PipelineController
    private lateinit var audioManager: AudioManager
    private lateinit var notificationManager: NotificationManager

    private var wakeLock: PowerManager.WakeLock? = null
    private var lastNotifyUpdateMs = 0L

    private val _uiState = MutableStateFlow(UiState())
    val uiState: StateFlow<UiState> = _uiState.asStateFlow()

    private val audioDeviceCallback = object : AudioDeviceCallback() {
        override fun onAudioDevicesAdded(addedDevices: Array<out AudioDeviceInfo>) {
            refreshMics()
        }

        override fun onAudioDevicesRemoved(removedDevices: Array<out AudioDeviceInfo>) {
            refreshMics()
        }
    }

    override fun onCreate() {
        super.onCreate()
        notificationManager = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        audioManager = getSystemService(Context.AUDIO_SERVICE) as AudioManager
        createNotificationChannel()

        modelStore = ModelStore(applicationContext)
        convoLogger = ConvoLogger(File(filesDir, "logs"))
        radioGuard = RadioGuard(applicationContext)

        pipelineController = PipelineController(
            context = applicationContext,
            modelStore = modelStore,
            convoLogger = convoLogger,
            callbacks = object : PipelineController.Callbacks {
                override fun onModelLoadProgress(label: String, progress: Float) {
                    _uiState.update {
                        it.copy(
                            modelInitLabel = if (progress >= 1f) null else label,
                            modelInitProgress = progress
                        )
                    }
                }

                override fun onStageChanged(stage: StageState, detail: String) {
                    _uiState.update {
                        it.copy(
                            isRunning = pipelineController.isRunning() || stage == StageState.INIT_MODELS,
                            stage = stage,
                            stageDetail = detail,
                            errorMessage = if (stage != StageState.ERROR) null else it.errorMessage
                        )
                    }
                    if (pipelineController.isRunning()) {
                        val now = System.currentTimeMillis()
                        if (now - lastNotifyUpdateMs >= 1200L) {
                            lastNotifyUpdateMs = now
                            notificationManager.notify(NOTIFICATION_ID, buildNotification(detail))
                        }
                    }
                }

                override fun onAudioLevel(rms: Float) {
                    _uiState.update { it.copy(audioLevel = rms) }
                }

                override fun onTurnTranslated(turn: TranslatedTurn) {
                    _uiState.update { current ->
                        if (turn.isFinal) {
                            current.copy(
                                sessionTurns = current.sessionTurns + turn,
                                liveInterimTurn = null
                            )
                        } else {
                            current.copy(liveInterimTurn = turn)
                        }
                    }
                }

                override fun onError(message: String) {
                    convoLogger.endSession()
                    releaseWakeLock()
                    val sessionsSnapshot = convoLogger.listAllSessions()
                    _uiState.update {
                        it.copy(
                            isRunning = false,
                            stage = StageState.ERROR,
                            stageDetail = "ERROR",
                            modelInitLabel = null,
                            liveInterimTurn = null,
                            savedSessions = sessionsSnapshot,
                            errorMessage = message
                        )
                    }
                    stopForeground(STOP_FOREGROUND_REMOVE)
                }
            }
        )

        radioGuard.start()
        serviceScope.launch {
            radioGuard.status.collect { radio ->
                _uiState.update { it.copy(radioStatus = radio) }
            }
        }

        val allSessions = convoLogger.listAllSessions()
        val lastVisible = allSessions.firstOrNull { !it.deletedFromMain }
        _uiState.update {
            it.copy(
                availableMics = pipelineController.listInputMics(),
                activeSessionTitle = lastVisible?.title,
                sessionTurns = lastVisible?.turns.orEmpty(),
                savedSessions = allSessions
            )
        }

        audioManager.registerAudioDeviceCallback(audioDeviceCallback, Handler(Looper.getMainLooper()))
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_START -> startPipelineForeground()
            ACTION_STOP -> stopPipeline()
        }
        return START_NOT_STICKY
    }

    override fun onBind(intent: Intent?): IBinder = binder

    fun startPipelineForeground() {
        val session = convoLogger.startSession()
        val notification = buildNotification("${session.title} • STARTING")
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
            )
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }

        acquireWakeLock()
        _uiState.update {
            it.copy(
                isRunning = true,
                activeSessionTitle = session.title,
                sessionTurns = emptyList(),
                liveInterimTurn = null,
                errorMessage = null
            )
        }
        pipelineController.start()
    }

    fun stopPipeline() {
        pipelineController.stop()

        // If user tapped Stop mid-sentence with an uncommitted interim translation, commit it to the session
        val trailingInterim = _uiState.value.liveInterimTurn
        val committedTrailing = if (trailingInterim != null && trailingInterim.romanHindi.isNotBlank()) {
            val finalized = trailingInterim.copy(isFinal = true)
            convoLogger.bufferTurn(finalized)
            finalized
        } else {
            null
        }

        convoLogger.endSession()
        releaseWakeLock()

        _uiState.update { current ->
            current.copy(
                isRunning = false,
                stage = StageState.IDLE,
                stageDetail = "IDLE",
                modelInitLabel = null,
                liveInterimTurn = null,
                sessionTurns = if (committedTrailing != null) {
                    current.sessionTurns + committedTrailing
                } else {
                    current.sessionTurns
                },
                audioLevel = 0f,
                savedSessions = convoLogger.listAllSessions()
            )
        }
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    fun deleteLogsFromMain() {
        convoLogger.softDeleteAllVisibleLogs()
        _uiState.update {
            it.copy(
                sessionTurns = emptyList(),
                liveInterimTurn = null,
                activeSessionTitle = if (it.isRunning) it.activeSessionTitle else null,
                savedSessions = convoLogger.listAllSessions()
            )
        }
    }

    fun selectMic(deviceId: Int?) {
        pipelineController.setSelectedMic(deviceId)
        _uiState.update { it.copy(selectedMicId = deviceId) }
    }

    fun refreshMics() {
        val mics = pipelineController.listInputMics()
        val currentId = _uiState.value.selectedMicId
        val validSelection = if (currentId != null && mics.none { it.id == currentId }) {
            pipelineController.setSelectedMic(null)
            null
        } else {
            currentId
        }
        _uiState.update {
            it.copy(
                availableMics = mics,
                selectedMicId = validSelection
            )
        }
    }

    private fun acquireWakeLock() {
        val existing = wakeLock
        if (existing != null && existing.isHeld) return
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        val wl = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "SnyptrTranslator::PipelineWakeLock")
        wl.setReferenceCounted(false)
        wl.acquire(4 * 60 * 60 * 1000L)
        wakeLock = wl
    }

    private fun releaseWakeLock() {
        val wl = wakeLock
        if (wl != null && wl.isHeld) {
            runCatching { wl.release() }
        }
    }

    private fun createNotificationChannel() {
        val channel = NotificationChannel(
            CHANNEL_ID,
            "SNYPTR Translator",
            NotificationManager.IMPORTANCE_LOW
        ).apply {
            description = "Offline Chinese to Roman Hindi translation"
            setShowBadge(false)
        }
        notificationManager.createNotificationChannel(channel)
    }

    private fun buildNotification(contentText: String): Notification {
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val stopIntent = PendingIntent.getService(
            this,
            1,
            Intent(this, TranslatorService::class.java).apply { action = ACTION_STOP },
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("SNYPTR Translator")
            .setContentText(contentText)
            .setSmallIcon(R.drawable.ic_launcher_fg)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(openIntent)
            .addAction(0, "Stop", stopIntent)
            .build()
    }

    override fun onDestroy() {
        runCatching { audioManager.unregisterAudioDeviceCallback(audioDeviceCallback) }
        radioGuard.stop()
        pipelineController.release()
        convoLogger.close()
        releaseWakeLock()
        serviceScope.cancel()
        super.onDestroy()
    }

    companion object {
        const val ACTION_START = "com.offline.zhhitranslator.action.START"
        const val ACTION_STOP = "com.offline.zhhitranslator.action.STOP"
        private const val CHANNEL_ID = "zh_hi_translator_channel"
        private const val NOTIFICATION_ID = 1001
    }
}
