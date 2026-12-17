package com.offline.zhhitranslator.ml

import org.junit.Assert.assertEquals
import org.junit.Test

class WylieToUnicodeTest {

    @Test
    fun matchesPyewtsGoldenVectors() {
        val cases = listOf(
            "bu chung so pa ka'i rdog rtags bkrol nas" to "བུ་ཆུང་སོ་པ་ཀའི་རྡོག་རྟགས་བཀྲོལ་ནས",
            "spen pa'i a mas lam sang / a tsi khyed rang" to "སྤེན་པའི་ཨ་མས་ལམ་སང་། ཨ་ཙི་ཁྱེད་རང",
            "da res da ga'i ma 'grig pa gtan nas yod ma red ces" to "ད་རེས་ད་གའི་མ་འགྲིག་པ་གཏན་ནས་ཡོད་མ་རེད་ཅེས",
            "bod skad / bkra shis bde legs /" to "བོད་སྐད་། བཀྲ་ཤིས་བདེ་ལེགས་།",
            "rgyal po'i sras mo dang sgrung gtam" to "རྒྱལ་པོའི་སྲས་མོ་དང་སྒྲུང་གཏམ",
            "oM ma Ni pad+me hU~M" to "ཨོཾ་མ་ཎི་པདྨེ་ཧཱུྃ",
            "bsgrubs pa'i sangs rgyas chos tshogs" to "བསྒྲུབས་པའི་སངས་རྒྱས་ཆོས་ཚོགས",
            "dgos pa dang dngos po dang dmas pa" to "དགོས་པ་དང་དངོས་པོ་དང་དམས་པ",
            "123 / hello _ world [test] \\u0f04" to "༡༢༣་། ཧེལློ་  ཝོརལད་test་༄",
            "khri srong lde btsan gyi skabs su" to "ཁྲི་སྲོང་ལྡེ་བཙན་གྱི་སྐབས་སུ"
        )
        for ((wylie, expectedUni) in cases) {
            assertEquals("Mismatch for: $wylie", expectedUni, WylieToUnicode.toUnicode(wylie))
        }
    }

    @Test
    fun alreadyUnicodePassesThroughUnchanged() {
        val uni = "བོད་སྐད་ཡིན།"
        assertEquals(uni, WylieToUnicode.toUnicode(uni))
    }
}
