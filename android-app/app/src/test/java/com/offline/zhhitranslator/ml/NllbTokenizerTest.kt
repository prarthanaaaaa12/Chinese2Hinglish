package com.offline.zhhitranslator.ml

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class NllbTokenizerTest {

    private fun resolveTokenizer(): File {
        val p1 = File("src/main/assets/models/nllb/tokenizer.json")
        if (p1.exists()) return p1
        return File("app/src/main/assets/models/nllb/tokenizer.json")
    }

    @Test
    fun encodesTibetanAndBurmeseIdenticallyToHuggingFaceTokenizer() {
        val tf = resolveTokenizer()
        assertTrue("Missing pruned nllb tokenizer.json at ${tf.absolutePath}", tf.exists())
        val tok = NllbTokenizer(tf)

        val boId = tok.langIdFor("bod_Tibt")
        assertEquals(42791, boId)
        assertEquals(42793, tok.langIdFor("eng_Latn"))

        // Match HuggingFace Tokenizer outputs verified on pruned tokenizer.json:
        // བསྟན་འཛིན་ལགས། -> [bod_Tibt, 33552, 394, 12012, 22820, 2]
        assertArrayEquals(
            longArrayOf(42791, 33552, 394, 12012, 22820, 2),
            tok.encode("བསྟན་འཛིན་ལགས།", boId)
        )

        // ཁྱེད་རང་གི་ཕ་མ་ག་པར་ཡོད་པ་རེད། -> [bod_Tibt, 4414, 5568, 12396, 756, 35324, 12488, 10351, 2]
        assertArrayEquals(
            longArrayOf(42791, 4414, 5568, 12396, 756, 35324, 12488, 10351, 2),
            tok.encode("ཁྱེད་རང་གི་ཕ་མ་ག་པར་ཡོད་པ་རེད།", boId)
        )

        // བཀྲ་ཤིས་བདེ་ལེགས། -> [bod_Tibt, 2284, 13669, 35891, 17053, 34045, 2]
        assertArrayEquals(
            longArrayOf(42791, 2284, 13669, 35891, 17053, 34045, 2),
            tok.encode("བཀྲ་ཤིས་བདེ་ལེགས།", boId)
        )

        // မင်္ဂလာပါ -> [mya_Mymr, 1098, 27927, 4094, 1290, 2]
        val myId = tok.langIdFor("mya_Mymr")
        assertArrayEquals(
            longArrayOf(myId.toLong(), 1098, 27927, 4094, 1290, 2),
            tok.encode("မင်္ဂလာပါ", myId)
        )
    }
}
