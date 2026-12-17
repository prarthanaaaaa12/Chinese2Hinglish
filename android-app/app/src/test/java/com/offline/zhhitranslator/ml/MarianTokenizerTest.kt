package com.offline.zhhitranslator.ml

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class MarianTokenizerTest {

    private fun resolveVocab(): File {
        val p1 = File("src/main/assets/models/marian_zh_en/marian_vocab.json")
        if (p1.exists()) return p1
        return File("app/src/main/assets/models/marian_zh_en/marian_vocab.json")
    }

    @Test
    fun encodesChineseAndDecodesEnglishIdenticallyToSentencePiece() {
        val vf = resolveVocab()
        assertTrue("Missing marian_vocab.json at ${vf.absolutePath}", vf.exists())
        val tok = MarianTranslatorEngine.MarianTokenizer(vf)

        val ids1 = tok.encode("你好，请问去拉萨的路怎么走？")
        assertArrayEquals(
            longArrayOf(5349, 2, 965, 3186, 605, 920, 2414, 11, 2668, 4188, 1356, 23, 0),
            ids1
        )

        val ids2 = tok.encode("前方三百米有哨卡，请保持警惕。")
        assertArrayEquals(
            longArrayOf(8105, 1542, 1222, 5564, 2449, 123, 23773, 1349, 2, 965, 42725, 9, 0),
            ids2
        )

        assertEquals("Hello, how are you?", tok.decode(longArrayOf(1496, 26607, 2, 7, 10828, 44, 37, 23, 0)))
    }
}
