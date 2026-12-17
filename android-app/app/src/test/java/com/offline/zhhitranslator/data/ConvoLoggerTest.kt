package com.offline.zhhitranslator.data

import com.offline.zhhitranslator.pipeline.TranslatedTurn
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class ConvoLoggerTest {

    @get:Rule
    val tmpDir = TemporaryFolder()

    @Test
    fun storesSessionOnEndAndPreservesAfterSoftDelete() {
        val logger = ConvoLogger(tmpDir.root)
        val s1 = logger.startSession()
        assertEquals("Session 1", s1.title)

        // Interim turns are not stored in session logs
        logger.bufferTurn(
            TranslatedTurn(
                id = 1L,
                timestampIso = "2026-12-09T09:30:00Z",
                chinese = "你好",
                hindiDeva = "नमस्ते",
                romanHindi = "namaste",
                langTag = "<|zh|>",
                zhRatio = 1.0f,
                asrMs = 30L,
                nllbMs = 150L,
                isFinal = false
            )
        )
        assertEquals(0, logger.listAllSessions().size)

        // Final turn buffered and stored when session ends
        logger.bufferTurn(
            TranslatedTurn(
                id = 1L,
                timestampIso = "2026-12-09T09:30:01Z",
                chinese = "你好世界",
                hindiDeva = "नमस्ते दुनिया",
                romanHindi = "namaste duniya",
                langTag = "<|zh|>",
                zhRatio = 1.0f,
                asrMs = 42L,
                nllbMs = 195L,
                isFinal = true
            )
        )
        logger.endSession()
        assertEquals(1, logger.listAllSessions().size)

        val s2 = logger.startSession()
        assertEquals("Session 2", s2.title)
        logger.bufferTurn(
            TranslatedTurn(
                id = 2L,
                timestampIso = "2026-12-09T09:31:00Z",
                chinese = "你叫什么名字？",
                hindiDeva = "आपका नाम क्या है?",
                romanHindi = "aapka naam kya hai?",
                langTag = "<|zh|>",
                zhRatio = 1.0f,
                asrMs = 50L,
                nllbMs = 210L,
                isFinal = true
            )
        )
        logger.endSession()

        val before = logger.listAllSessions()
        assertEquals(2, before.size)
        assertFalse(before[0].deletedFromMain)

        logger.softDeleteAllVisibleLogs()
        logger.close()

        val reloaded = ConvoLogger(tmpDir.root)
        val sessions = reloaded.listAllSessions()
        assertEquals(2, sessions.size)
        assertEquals("Session 2", sessions[0].title)
        assertEquals("Session 1", sessions[1].title)
        assertTrue(sessions[0].deletedFromMain)
        assertTrue(sessions[1].deletedFromMain)
        assertEquals("aapka naam kya hai?", sessions[0].turns[0].romanHindi)
        assertEquals("namaste duniya", sessions[1].turns[0].romanHindi)

        val s3 = reloaded.startSession()
        assertEquals("Session 3", s3.title)
        reloaded.close()
    }
}
