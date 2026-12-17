package com.offline.zhhitranslator.ml

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

class WhisperMelExtractorTest {

    private fun resolveMelFilters(): File {
        val p1 = File("src/main/assets/models/whisper_common/mel_filters.bin")
        if (p1.exists()) return p1
        return File("app/src/main/assets/models/whisper_common/mel_filters.bin")
    }

    @Test
    fun matchesHuggingFaceWhisperFeatureExtractor() {
        val melFile = resolveMelFilters()
        assertTrue("Missing mel_filters.bin at ${melFile.absolutePath}", melFile.exists())
        val extractor = WhisperMelExtractor(melFile)

        val wav = FloatArray(32000) { n ->
            val t = n / 16000.0
            (0.3 * sin(2.0 * PI * 440.0 * t) + 0.1 * cos(2.0 * PI * 880.0 * t)).toFloat()
        }
        val feats = extractor.extract(wav)
        assertEquals(80 * 3000, feats.size)

        assertEquals(-0.672719f, feats.min(), 1e-3f)
        assertEquals(1.327281f, feats.max(), 1e-3f)

        val expectedMel0 = floatArrayOf(0.8723544f, 0.36034662f, -0.672719f, -0.672719f, -0.672719f)
        for (i in expectedMel0.indices) {
            assertEquals("mel[0, $i]", expectedMel0[i], feats[i], 1e-3f)
        }

        val expectedMel10 = floatArrayOf(1.2253166f, 1.2392716f, 1.2378135f, 1.2378136f, 1.2378135f)
        for (i in expectedMel10.indices) {
            assertEquals("mel[10, $i]", expectedMel10[i], feats[10 * 3000 + i], 1e-3f)
        }

        assertEquals(-0.672719f, feats[40 * 3000 + 100], 1e-3f)
        assertEquals(-0.672719f, feats[500], 1e-3f)
    }
}
