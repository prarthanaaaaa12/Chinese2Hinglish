package com.offline.zhhitranslator.ui

import android.app.Application
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.IBinder
import androidx.core.content.ContextCompat
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.offline.zhhitranslator.service.TranslatorService
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

class MainViewModel(application: Application) : AndroidViewModel(application) {

    private val appContext = application.applicationContext
    private val _uiState = MutableStateFlow(UiState())
    val uiState: StateFlow<UiState> = _uiState.asStateFlow()

    private var service: TranslatorService? = null
    private var collectJob: Job? = null
    private var isBound = false

    private val connection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, binder: IBinder?) {
            val local = (binder as? TranslatorService.LocalBinder)?.getService() ?: return
            service = local
            collectJob?.cancel()
            collectJob = viewModelScope.launch {
                local.uiState.collect { state ->
                    _uiState.value = state
                }
            }
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            collectJob?.cancel()
            service = null
        }
    }

    init {
        bindService()
    }

    private fun bindService() {
        val intent = Intent(appContext, TranslatorService::class.java)
        isBound = appContext.bindService(intent, connection, Context.BIND_AUTO_CREATE)
    }

    fun startTranslation() {
        val intent = Intent(appContext, TranslatorService::class.java).apply {
            action = TranslatorService.ACTION_START
        }
        ContextCompat.startForegroundService(appContext, intent)
    }

    fun stopTranslation() {
        val boundService = service
        if (boundService != null) {
            boundService.stopPipeline()
        } else {
            val intent = Intent(appContext, TranslatorService::class.java).apply {
                action = TranslatorService.ACTION_STOP
            }
            appContext.startService(intent)
        }
    }

    fun deleteLogs() {
        service?.deleteLogsFromMain()
    }

    fun selectMic(deviceId: Int?) {
        service?.selectMic(deviceId)
    }

    fun refreshMics() {
        service?.refreshMics()
    }

    override fun onCleared() {
        collectJob?.cancel()
        if (isBound) {
            runCatching { appContext.unbindService(connection) }
            isBound = false
        }
        super.onCleared()
    }
}
