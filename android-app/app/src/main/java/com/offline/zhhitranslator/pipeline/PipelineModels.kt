package com.offline.zhhitranslator.pipeline

data class MicOption(
    val id: Int?,
    val name: String,
    val typeLabel: String
)

enum class StageState {
    IDLE,
    INIT_MODELS,
    LISTENING,
    VAD_SPEECH,
    LANG_GATE,
    ASR,
    ZH_GATE,
    TRANSLATING,
    TRANSLIT,
    ERROR
}

data class RadioStatus(
    val isInternetPermAbsent: Boolean,
    val airplaneMode: Boolean,
    val wifiActive: Boolean,
    val cellularActive: Boolean,
    val bluetoothActive: Boolean
) {
    val summary: String
        get() = buildString {
            append(if (isInternetPermAbsent) "NO NET PERM" else "NET PERM!")
            append(" • ")
            when {
                airplaneMode && !wifiActive && !cellularActive -> append("AIRPLANE")
                wifiActive && cellularActive -> append("WIFI+CELL ON")
                wifiActive -> append("WIFI ON")
                cellularActive -> append("CELL ON")
                else -> append("RADIOS OFF")
            }
        }

    val hasActiveExternalRadio: Boolean
        get() = wifiActive || cellularActive
}

data class TranslatedTurn(
    val id: Long,
    val timestampIso: String,
    val chinese: String,
    val hindiDeva: String,
    val romanHindi: String,
    val english: String = "",
    val langTag: String,
    val zhRatio: Float,
    val asrMs: Long,
    val nllbMs: Long,
    val isFinal: Boolean = true
)

data class SessionLog(
    val sessionNumber: Int,
    val title: String,
    val startedAtIso: String,
    val endedAtIso: String?,
    val deletedFromMain: Boolean,
    val turns: List<TranslatedTurn>
)
