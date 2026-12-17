package com.offline.zhhitranslator.ui

import com.offline.zhhitranslator.pipeline.MicOption
import com.offline.zhhitranslator.pipeline.RadioStatus
import com.offline.zhhitranslator.pipeline.SessionLog
import com.offline.zhhitranslator.pipeline.StageState
import com.offline.zhhitranslator.pipeline.TranslatedTurn

data class UiState(
    val isRunning: Boolean = false,
    val stage: StageState = StageState.IDLE,
    val stageDetail: String = "IDLE",
    val modelInitLabel: String? = null,
    val modelInitProgress: Float = 0f,
    val activeSessionTitle: String? = null,
    val sessionTurns: List<TranslatedTurn> = emptyList(),
    val liveInterimTurn: TranslatedTurn? = null,
    val savedSessions: List<SessionLog> = emptyList(),
    val availableMics: List<MicOption> = listOf(MicOption(null, "System Default", "Auto")),
    val selectedMicId: Int? = null,
    val audioLevel: Float = 0f,
    val radioStatus: RadioStatus = RadioStatus(
        isInternetPermAbsent = true,
        airplaneMode = false,
        wifiActive = false,
        cellularActive = false,
        bluetoothActive = false
    ),
    val errorMessage: String? = null
)
