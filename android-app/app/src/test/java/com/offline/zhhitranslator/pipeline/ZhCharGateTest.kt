package com.offline.zhhitranslator.pipeline

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ZhCharGateTest {

    @Test
    fun pureChineseWithPunctuationPasses() {
        val res = ZhCharGate.evaluate("你好，请问现在几点了？")
        assertTrue(res.passed)
        assertEquals(9, res.zhCharCount)
        assertEquals(1.0f, res.ratio, 0.001f)
    }

    @Test
    fun chineseWithNumbersPasses() {
        val res = ZhCharGate.evaluate("45年的中美关系历经风风雨雨。")
        assertTrue(res.passed)
    }

    @Test
    fun englishOnlyFails() {
        val res = ZhCharGate.evaluate("Hello how are you doing today?")
        assertFalse(res.passed)
        assertEquals(0, res.zhCharCount)
        assertEquals(0f, res.ratio, 0.001f)
    }

    @Test
    fun englishLeakageAndRepeatedHallucinationsFail() {
        assertFalse(ZhCharGate.evaluate("呀鹅鹅鹅鹅hello哎。").passed)
        assertFalse(ZhCharGate.evaluate("我用WiFi连接了").passed)
        assertFalse(ZhCharGate.evaluate("Testing pipeline one two 你").passed)
    }

    @Test
    fun fillerAndSingleCharHallucinationsFail() {
        assertFalse(ZhCharGate.evaluate("嗯。").passed)
        assertFalse(ZhCharGate.evaluate("嗯嗯。").passed)
        assertFalse(ZhCharGate.evaluate("嗯系呢诶。").passed)
        assertFalse(ZhCharGate.evaluate("嘅。").passed)
        assertFalse(ZhCharGate.evaluate("弄。").passed)
    }

    @Test
    fun shortTwoCharChinesePhrasesPass() {
        assertTrue(ZhCharGate.evaluate("你好。").passed)
        assertTrue(ZhCharGate.evaluate("谢谢。").passed)
        assertTrue(ZhCharGate.evaluate("好的。").passed)
    }
}
