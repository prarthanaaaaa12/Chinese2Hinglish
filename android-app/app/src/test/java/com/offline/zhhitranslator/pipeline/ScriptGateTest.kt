package com.offline.zhhitranslator.pipeline

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ScriptGateTest {

    @Test
    fun tibetanUnicodePasses() {
        val res = ScriptGate.evaluate("བུ་ཆུང་སོ་པ་ཀའི་རྡོག་རྟགས་བཀྲོལ་ནས།", "bo")
        assertTrue(res.passed)
        assertTrue(res.scriptCharCount > 10)
        assertTrue(res.ratio >= 0.99f)
    }

    @Test
    fun borderScriptsPass() {
        assertTrue(ScriptGate.evaluate("မင်္ဂလာပါ", "my").passed)
        assertTrue(ScriptGate.evaluate("নমস্কাৰ", "as").passed)
        assertTrue(ScriptGate.evaluate("नमस्ते", "ne").passed)
    }

    @Test
    fun rejectsEnglishOrPunctuationOnlyOrWrongScript() {
        assertFalse(ScriptGate.evaluate("Hello world test", "bo").passed)
        assertFalse(ScriptGate.evaluate("། ། ་ །", "bo").passed)
        assertFalse(ScriptGate.evaluate("བོད Hello", "bo").passed)
        assertFalse(ScriptGate.evaluate("नमस्ते", "bo").passed)
        assertFalse(ScriptGate.evaluate("aaaaaaaaaa", "my").passed)
    }
}
