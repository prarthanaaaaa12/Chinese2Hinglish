package com.offline.zhhitranslator.ml

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class VoxLinguaAndWhisperTokenizerTest {

    private fun assetFile(rel: String): File {
        val p1 = File("src/main/assets/$rel")
        return if (p1.exists()) p1 else File("app/src/main/assets/$rel")
    }

    @Test
    fun parsesVoxLinguaLangMapAccurately() {
        val mapFile = assetFile("models/voxlingua/lang_map.json")
        assertTrue("Missing lang_map.json", mapFile.exists())
        val arr = VoxLingua107Engine.parseLangMap(mapFile.readText(Charsets.UTF_8))
        assertEquals(107, arr.size)
        assertEquals("ab", arr[0])
        assertEquals("as", arr[4])
        assertEquals("bn", arr[9])
        assertEquals("bo", arr[10])
        assertEquals("en", arr[20])
        assertTrue("Expected my in VoxLingua map", arr.contains("my"))
        assertTrue("Expected ne in VoxLingua map", arr.contains("ne"))
        assertTrue("Expected zh in VoxLingua map", arr.contains("zh"))
    }

    @Test
    fun parsesWhisperVocabJsonAndUnicodeToByteMap() {
        val vocabFile = assetFile("models/whisper_common/vocab.json")
        assertTrue("Missing vocab.json", vocabFile.exists())
        val arr = WhisperOnnxEngine.parseVocabJson(vocabFile.readText(Charsets.UTF_8))
        assertEquals(50258, arr.size)
        assertEquals("!", arr[0])
        assertEquals("\"", arr[1])
        assertEquals("<|endoftext|>", arr[50257])

        val uniMap = WhisperOnnxEngine.buildUnicodeToByteMap()
        assertEquals(256, uniMap.size)
        assertEquals(' '.code.toByte(), uniMap['Ġ'])
    }
}
