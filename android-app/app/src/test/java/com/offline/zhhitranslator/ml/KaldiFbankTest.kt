package com.offline.zhhitranslator.ml

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.sin

class KaldiFbankTest {

    @Test
    fun fbankAndLfrProduceExpectedShapesAndFiniteValues() {
        val fbank = KaldiFbank()
        val samples = FloatArray(16000) { i ->
            (0.25 * sin(2.0 * PI * 440.0 * i / 16000.0)).toFloat()
        }
        val mel = fbank.compute(samples)
        assertEquals(100, mel.size)
        assertEquals(80, mel[0].size)

        val negMean = FloatArray(560) { 0f }
        val invStd = FloatArray(560) { 1f }
        val (lfr, tLfr) = fbank.applyLfrAndCmvn(mel, 7, 6, negMean, invStd)
        assertEquals(17, tLfr)
        assertEquals(17 * 560, lfr.size)
        assertTrue(lfr.all { it.isFinite() })
    }
}
