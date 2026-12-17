package com.offline.zhhitranslator.ml

import org.junit.Assert.assertEquals
import org.junit.Test

class IcuTransliteratorTest {

    private val translit = IcuTransliterator()

    @Test
    fun realConversationTurnsTransliterateNaturally() {
        assertEquals(
            "kya aap cheeni bolte hain?",
            translit.toRomanHindi("क्या आप चीनी बोलते हैं?")
        )
        assertEquals(
            "aapka naam kya hai?",
            translit.toRomanHindi("आपका नाम क्या है?")
        )
        assertEquals(
            "tum jo kar rahe ho woh main hoon.",
            translit.toRomanHindi("तुम जो कर रहे हो वह मैं हूँ।")
        )
        assertEquals(
            "yeh hawa mein bhi phailta hai.",
            translit.toRomanHindi("यह हवा में भी फैलता है।")
        )
    }

    @Test
    fun ohalaSchwaDeletionAndConjunctsWorkAccurately() {
        assertEquals("makkhan", translit.toRomanHindi("मक्खन"))
        assertEquals("samajhta", translit.toRomanHindi("समझता"))
        assertEquals("ladki", translit.toRomanHindi("लड़की"))
        assertEquals("aadmi", translit.toRomanHindi("आदमी"))
        assertEquals("shahar", translit.toRomanHindi("शहर"))
        assertEquals("sambhav", translit.toRomanHindi("संभव"))
        assertEquals("zaroorat", translit.toRomanHindi("ज़रूरत"))
        assertEquals("mitra", translit.toRomanHindi("मित्र"))
        assertEquals("gyaan", translit.toRomanHindi("ज्ञान"))
        assertEquals("kshama", translit.toRomanHindi("क्षमा"))
        assertEquals("paryaapt", translit.toRomanHindi("पर्याप्त"))
        assertEquals("aawaaz", translit.toRomanHindi("आवाज"))
        assertEquals("zaroorat", translit.toRomanHindi("जरूरत"))
    }
}
