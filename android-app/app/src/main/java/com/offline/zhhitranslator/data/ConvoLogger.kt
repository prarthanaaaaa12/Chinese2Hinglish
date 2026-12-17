package com.offline.zhhitranslator.data

import com.offline.zhhitranslator.pipeline.SessionLog
import com.offline.zhhitranslator.pipeline.TranslatedTurn
import java.io.BufferedWriter
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStreamWriter
import java.nio.charset.StandardCharsets
import java.time.Instant
import java.time.LocalDate
import java.time.format.DateTimeFormatter
import java.util.Locale

/**
 * Buffers active session turns during live translation and stores the full
 * session log (`Session 1`, `Session 2`, ...) when the session ends (on Stop).
 *
 * Soft-deleting clears visible logs from the main screen while keeping all
 * previous session logs viewable under Logs ("even after deleting").
 */
class ConvoLogger(private val logsDir: File) {

    private data class SessionMeta(
        val sessionNumber: Int,
        val title: String,
        val startedAtIso: String,
        var endedAtIso: String? = null,
        var deletedFromMain: Boolean = false
    )

    private val lock = Any()
    private val indexFile = File(logsDir, "sessions_index.json")

    private var nextSessionNumber = 1
    private val sessions = ArrayList<SessionMeta>()

    private var activeMeta: SessionMeta? = null
    private val activeBuffer = ArrayList<TranslatedTurn>()

    init {
        if (!logsDir.exists()) {
            logsDir.mkdirs()
        }
        loadIndex()
    }

    fun startSession(): SessionLog {
        synchronized(lock) {
            if (activeMeta != null) {
                endSessionLocked()
            }
            val num = nextSessionNumber++
            val meta = SessionMeta(
                sessionNumber = num,
                title = "Session $num",
                startedAtIso = Instant.now().toString(),
                endedAtIso = null,
                deletedFromMain = false
            )
            activeMeta = meta
            activeBuffer.clear()
            return SessionLog(
                sessionNumber = meta.sessionNumber,
                title = meta.title,
                startedAtIso = meta.startedAtIso,
                endedAtIso = null,
                deletedFromMain = false,
                turns = emptyList()
            )
        }
    }

    fun bufferTurn(turn: TranslatedTurn) {
        if (!turn.isFinal) return
        synchronized(lock) {
            if (activeMeta == null) {
                startSession()
            }
            activeBuffer.add(turn)
        }
    }

    fun endSession(): SessionLog? {
        synchronized(lock) {
            return endSessionLocked()
        }
    }

    private fun endSessionLocked(): SessionLog? {
        val meta = activeMeta ?: return null
        meta.endedAtIso = Instant.now().toString()
        val turnsSnapshot = activeBuffer.toList()
        activeBuffer.clear()
        activeMeta = null

        // Persist completed session at end of session
        sessions.add(meta)
        saveIndex()

        val sFile = sessionFile(meta.sessionNumber)
        BufferedWriter(
            OutputStreamWriter(FileOutputStream(sFile, false), StandardCharsets.UTF_8)
        ).use { sw ->
            for (t in turnsSnapshot) {
                sw.write(formatJsonLine(t, meta.sessionNumber, meta.title))
                sw.newLine()
            }
            sw.flush()
        }

        if (turnsSnapshot.isNotEmpty()) {
            val today = LocalDate.now().format(DateTimeFormatter.ISO_LOCAL_DATE)
            val dailyFile = File(logsDir, "$today.jsonl")
            BufferedWriter(
                OutputStreamWriter(FileOutputStream(dailyFile, true), StandardCharsets.UTF_8)
            ).use { dw ->
                for (t in turnsSnapshot) {
                    dw.write(formatJsonLine(t, meta.sessionNumber, meta.title))
                    dw.newLine()
                }
                dw.flush()
            }
        }

        return SessionLog(
            sessionNumber = meta.sessionNumber,
            title = meta.title,
            startedAtIso = meta.startedAtIso,
            endedAtIso = meta.endedAtIso,
            deletedFromMain = meta.deletedFromMain,
            turns = turnsSnapshot
        )
    }

    fun softDeleteAllVisibleLogs() {
        synchronized(lock) {
            for (s in sessions) {
                s.deletedFromMain = true
            }
            activeMeta?.deletedFromMain = true
            saveIndex()
        }
    }

    fun listAllSessions(): List<SessionLog> {
        synchronized(lock) {
            return sessions.asReversed().map { meta ->
                SessionLog(
                    sessionNumber = meta.sessionNumber,
                    title = meta.title,
                    startedAtIso = meta.startedAtIso,
                    endedAtIso = meta.endedAtIso,
                    deletedFromMain = meta.deletedFromMain,
                    turns = readSessionTurns(meta.sessionNumber)
                )
            }
        }
    }

    fun close() {
        synchronized(lock) {
            endSessionLocked()
        }
    }

    private fun readSessionTurns(sessionNum: Int): List<TranslatedTurn> {
        val file = sessionFile(sessionNum)
        if (!file.exists()) return emptyList()
        return file.readLines(StandardCharsets.UTF_8)
            .mapNotNull { if (it.isBlank()) null else parseJsonLine(it) }
    }

    private fun sessionFile(sessionNum: Int): File {
        val padded = sessionNum.toString().padStart(4, '0')
        return File(logsDir, "session_$padded.jsonl")
    }

    private fun saveIndex() {
        if (!logsDir.exists()) logsDir.mkdirs()
        val json = buildString {
            append('{')
            append("\"next_session\":").append(nextSessionNumber)
            append(",\"sessions\":[")
            sessions.forEachIndexed { idx, s ->
                if (idx > 0) append(',')
                append('{')
                append("\"num\":").append(s.sessionNumber)
                append(",\"title\":\"").append(escapeJson(s.title)).append('"')
                append(",\"start\":\"").append(escapeJson(s.startedAtIso)).append('"')
                if (s.endedAtIso != null) {
                    append(",\"end\":\"").append(escapeJson(s.endedAtIso!!)).append('"')
                } else {
                    append(",\"end\":null")
                }
                append(",\"deleted\":").append(s.deletedFromMain)
                append('}')
            }
            append("]}")
        }
        val tmp = File(logsDir, "sessions_index.json.tmp")
        tmp.writeText(json, StandardCharsets.UTF_8)
        if (indexFile.exists()) indexFile.delete()
        tmp.renameTo(indexFile)
    }

    private fun loadIndex() {
        if (!indexFile.exists()) return
        runCatching {
            val raw = indexFile.readText(StandardCharsets.UTF_8)
            val nextMatch = Regex("\"next_session\"\\s*:\\s*(\\d+)").find(raw)
            if (nextMatch != null) {
                nextSessionNumber = nextMatch.groupValues[1].toInt().coerceAtLeast(1)
            }
            val arrStart = raw.indexOf('[')
            val arrEnd = raw.lastIndexOf(']')
            if (arrStart in 0 until arrEnd) {
                val arrBody = raw.substring(arrStart + 1, arrEnd)
                var pos = 0
                while (pos < arrBody.length) {
                    val objStart = arrBody.indexOf('{', pos)
                    if (objStart < 0) break
                    val objEnd = arrBody.indexOf('}', objStart)
                    if (objEnd < 0) break
                    val objStr = arrBody.substring(objStart, objEnd + 1)
                    val fields = parseObjectFields(objStr)
                    val num = fields["num"]?.toIntOrNull()
                    if (num != null) {
                        val meta = SessionMeta(
                            sessionNumber = num,
                            title = fields["title"].orEmpty().ifEmpty { "Session $num" },
                            startedAtIso = fields["start"].orEmpty(),
                            endedAtIso = fields["end"]?.takeIf { it != "null" && it.isNotEmpty() },
                            deletedFromMain = fields["deleted"] == "true"
                        )
                        sessions.add(meta)
                        if (num >= nextSessionNumber) {
                            nextSessionNumber = num + 1
                        }
                    }
                    pos = objEnd + 1
                }
            }
        }
    }

    private fun formatJsonLine(
        turn: TranslatedTurn,
        sessionNum: Int,
        sessionTitle: String
    ): String {
        val ratioStr = String.format(Locale.US, "%.3f", turn.zhRatio)
        return buildString(256) {
            append('{')
            append("\"id\":").append(turn.id)
            append(",\"session\":").append(sessionNum)
            append(",\"session_title\":\"").append(escapeJson(sessionTitle)).append('"')
            append(",\"ts\":\"").append(escapeJson(turn.timestampIso)).append('"')
            append(",\"lang\":\"").append(escapeJson(turn.langTag)).append('"')
            append(",\"zh_ratio\":").append(ratioStr)
            append(",\"zh\":\"").append(escapeJson(turn.chinese)).append('"')
            append(",\"en\":\"").append(escapeJson(turn.english)).append('"')
            append(",\"hi_deva\":\"").append(escapeJson(turn.hindiDeva)).append('"')
            append(",\"hi_roman\":\"").append(escapeJson(turn.romanHindi)).append('"')
            append(",\"asr_ms\":").append(turn.asrMs)
            append(",\"nllb_ms\":").append(turn.nllbMs)
            append('}')
        }
    }

    companion object {
        private fun escapeJson(s: String): String {
            val sb = StringBuilder(s.length + 8)
            for (ch in s) {
                when (ch) {
                    '\\' -> sb.append("\\\\")
                    '"' -> sb.append("\\\"")
                    '\n' -> sb.append("\\n")
                    '\r' -> sb.append("\\r")
                    '\t' -> sb.append("\\t")
                    else -> if (ch.code < 0x20) {
                        sb.append(String.format(Locale.US, "\\u%04x", ch.code))
                    } else {
                        sb.append(ch)
                    }
                }
            }
            return sb.toString()
        }

        internal fun parseJsonLine(line: String): TranslatedTurn? {
            return runCatching {
                val fields = parseObjectFields(line)
                TranslatedTurn(
                    id = fields["id"]?.toLongOrNull() ?: 0L,
                    timestampIso = fields["ts"].orEmpty(),
                    chinese = fields["zh"].orEmpty(),
                    hindiDeva = fields["hi_deva"].orEmpty(),
                    romanHindi = fields["hi_roman"].orEmpty(),
                    english = fields["en"].orEmpty(),
                    langTag = fields["lang"].orEmpty().ifEmpty { "<|zh|>" },
                    zhRatio = fields["zh_ratio"]?.toFloatOrNull() ?: 1.0f,
                    asrMs = fields["asr_ms"]?.toLongOrNull() ?: 0L,
                    nllbMs = fields["nllb_ms"]?.toLongOrNull() ?: 0L,
                    isFinal = true
                )
            }.getOrNull()
        }

        private fun parseObjectFields(line: String): Map<String, String> {
            val fields = HashMap<String, String>(12)
            var i = 0
            val n = line.length
            while (i < n) {
                while (i < n && line[i] != '"') i++
                if (i >= n) break
                val (key, nextIdx) = readJsonString(line, i)
                i = nextIdx
                while (i < n && line[i] != ':') i++
                if (i >= n) break
                i++
                while (i < n && line[i].isWhitespace()) i++
                if (i >= n) break
                if (line[i] == '"') {
                    val (v, afterV) = readJsonString(line, i)
                    fields[key] = v
                    i = afterV
                } else {
                    val start = i
                    while (i < n && line[i] != ',' && line[i] != '}') i++
                    fields[key] = line.substring(start, i).trim()
                }
            }
            return fields
        }

        private fun readJsonString(s: String, startQuote: Int): Pair<String, Int> {
            val sb = StringBuilder()
            var i = startQuote + 1
            while (i < s.length) {
                val c = s[i++]
                if (c == '"') return sb.toString() to i
                if (c == '\\' && i < s.length) {
                    val esc = s[i++]
                    when (esc) {
                        '"' -> sb.append('"')
                        '\\' -> sb.append('\\')
                        '/' -> sb.append('/')
                        'n' -> sb.append('\n')
                        'r' -> sb.append('\r')
                        't' -> sb.append('\t')
                        'u' -> if (i + 4 <= s.length) {
                            val code = s.substring(i, i + 4).toIntOrNull(16)
                            if (code != null) sb.append(code.toChar())
                            i += 4
                        }
                        else -> sb.append(esc)
                    }
                } else {
                    sb.append(c)
                }
            }
            return sb.toString() to i
        }
    }
}
