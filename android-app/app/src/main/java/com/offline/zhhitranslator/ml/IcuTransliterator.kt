package com.offline.zhhitranslator.ml

import android.icu.text.Transliterator
import java.text.Normalizer

/**
 * Natural Roman Hindi (Hinglish) transliterator from Devanagari Hindi,
 * combining Hindi phonological schwa-deletion (Ohala rule), conversational
 * orthography (ch/chh/sh/aa/ee/oo/n/m), and Android ICU fallback for any
 * non-Devanagari characters.
 */
class IcuTransliterator {

    private val icuFallback: Transliterator? = runCatching {
        val available = Transliterator.getAvailableIDs().toList().toSet()
        when {
            "Any-Latin" in available && "Latin-ASCII" in available ->
                Transliterator.getInstance("Any-Latin; Latin-ASCII")
            "Any-Latin" in available ->
                Transliterator.getInstance("Any-Latin")
            else -> null
        }
    }.getOrNull()

    fun toRomanHindi(devanagari: String): String {
        val normalized = Normalizer.normalize(devanagari, Normalizer.Form.NFC).trim()
        if (normalized.isEmpty()) return ""

        val out = StringBuilder(normalized.length * 2)
        var i = 0
        while (i < normalized.length) {
            val ch = normalized[i]
            when {
                isDevanagariLetterOrMark(ch) -> {
                    val start = i
                    while (i < normalized.length && isDevanagariLetterOrMark(normalized[i])) {
                        i++
                    }
                    val word = normalized.substring(start, i)
                    out.append(transliterateDevanagariWord(word))
                }
                ch == '।' || ch == '॥' -> {
                    out.append('.')
                    i++
                }
                ch in '\u0966'..'\u096F' -> {
                    out.append(('0'.code + (ch.code - '\u0966'.code)).toChar())
                    i++
                }
                ch.code < 128 -> {
                    out.append(ch)
                    i++
                }
                else -> {
                    val start = i
                    while (
                        i < normalized.length &&
                        !isDevanagariLetterOrMark(normalized[i]) &&
                        normalized[i] != '।' &&
                        normalized[i] != '॥' &&
                        normalized[i].code >= 128
                    ) {
                        i++
                    }
                    val chunk = normalized.substring(start, i)
                    val roman = icuFallback?.transliterate(chunk) ?: chunk
                    out.append(stripDiacritics(roman))
                }
            }
        }

        return out.toString()
            .replace(SPACE_BEFORE_PUNCT, "$1")
            .replace(MULTI_SPACE, " ")
            .trim()
    }

    companion object {
        private val COMBINING_MARKS = Regex("\\p{InCombiningDiacriticalMarks}+")
        private val MULTI_SPACE = Regex("\\s{2,}")
        private val SPACE_BEFORE_PUNCT = Regex("\\s+([.,?!:;])")

        private enum class VowelKind {
            NONE,       // Halant / virama
            SCHWA,      // Inherent 'a'
            MATRA,      // Explicit vowel sign
            INDEP       // Independent vowel
        }

        private data class Syllable(
            val onsetRoman: String,
            val firstDevaConsonant: Char?,
            val lastDevaConsonant: Char?,
            val hasConjunct: Boolean,
            val vowelKind: VowelKind,
            val vowelChar: Char?,
            val nasalMark: Char?,
            val hasVisarga: Boolean
        )

        private val LEXICON: Map<String, String> = mapOf(
            "यह" to "yeh",
            "ये" to "ye",
            "वह" to "woh",
            "वे" to "we",
            "मैं" to "main",
            "में" to "mein",
            "हैं" to "hain",
            "है" to "hai",
            "हूँ" to "hoon",
            "हूं" to "hoon",
            "नहीं" to "nahin",
            "नही" to "nahi",
            "क्यों" to "kyon",
            "क्योंकि" to "kyonki",
            "क्या" to "kya",
            "आप" to "aap",
            "आपका" to "aapka",
            "आपकी" to "aapki",
            "आपके" to "aapke",
            "आपको" to "aapko",
            "तुम" to "tum",
            "तुम्हारा" to "tumhara",
            "तुम्हारी" to "tumhari",
            "तुम्हें" to "tumhein",
            "हम" to "hum",
            "हमारा" to "hamara",
            "हमारी" to "hamari",
            "हमारे" to "hamare",
            "हमें" to "hamein",
            "मेरा" to "mera",
            "मेरी" to "meri",
            "मेरे" to "mere",
            "मुझे" to "mujhe",
            "मुझको" to "mujhko",
            "उसे" to "use",
            "इसे" to "ise",
            "उन्हें" to "unhein",
            "इन्हें" to "inhein",
            "उनका" to "unka",
            "उनकी" to "unki",
            "उनके" to "unke",
            "इसका" to "iska",
            "इसकी" to "iski",
            "इसके" to "iske",
            "उसका" to "uska",
            "उसकी" to "uski",
            "उसके" to "uske",
            "और" to "aur",
            "बहुत" to "bahut",
            "कुछ" to "kuch",
            "सब" to "sab",
            "कोई" to "koi",
            "अच्छा" to "achha",
            "अच्छी" to "achhi",
            "अच्छे" to "achhe",
            "ठीक" to "theek",
            "हाँ" to "haan",
            "हां" to "haan",
            "जी" to "ji",
            "ना" to "na",
            "अभी" to "abhi",
            "कभी" to "kabhi",
            "सभी" to "sabhi",
            "यहाँ" to "yahan",
            "यहां" to "yahan",
            "वहाँ" to "wahan",
            "वहां" to "wahan",
            "कहाँ" to "kahan",
            "कहां" to "kahan",
            "जहाँ" to "jahan",
            "जहां" to "jahan",
            "कैसे" to "kaise",
            "कैसा" to "kaisa",
            "कैसी" to "kaisi",
            "कितना" to "kitna",
            "कितने" to "kitne",
            "कितनी" to "kitni",
            "कौन" to "kaun",
            "कब" to "kab",
            "कहीं" to "kahin",
            "यहीं" to "yahin",
            "वहीं" to "wahin",
            "भी" to "bhi",
            "ही" to "hi",
            "तो" to "toh",
            "से" to "se",
            "को" to "ko",
            "का" to "ka",
            "की" to "ki",
            "के" to "ke",
            "ने" to "ne",
            "पर" to "par",
            "तक" to "tak",
            "लिए" to "liye",
            "साथ" to "saath",
            "पास" to "paas",
            "बाद" to "baad",
            "पहले" to "pehle",
            "कर" to "kar",
            "करना" to "karna",
            "करते" to "karte",
            "करता" to "karta",
            "करती" to "karti",
            "करो" to "karo",
            "किया" to "kiya",
            "रहा" to "raha",
            "रहे" to "rahe",
            "रही" to "rahi",
            "था" to "tha",
            "थे" to "the",
            "थी" to "thi",
            "थीं" to "thin",
            "हो" to "ho",
            "होता" to "hota",
            "होती" to "hoti",
            "होते" to "hote",
            "होगा" to "hoga",
            "होगी" to "hogi",
            "होंगे" to "honge",
            "गया" to "gaya",
            "गई" to "gayi",
            "गयी" to "gayi",
            "गए" to "gaye",
            "गये" to "gaye",
            "जा" to "jaa",
            "जाना" to "jaana",
            "जाते" to "jaate",
            "जाता" to "jaata",
            "जाती" to "jaati",
            "आना" to "aana",
            "आता" to "aata",
            "आती" to "aati",
            "आते" to "aate",
            "देना" to "dena",
            "लेना" to "lena",
            "नाम" to "naam",
            "काम" to "kaam",
            "बात" to "baat",
            "आज" to "aaj",
            "कल" to "kal",
            "अब" to "ab",
            "जब" to "jab",
            "तब" to "tab",
            "चीनी" to "cheeni",
            "हिंदी" to "hindi",
            "हिन्दी" to "hindi",
            "भारत" to "bharat",
            "दुनिया" to "duniya",
            "समय" to "samay",
            "हवा" to "hawa",
            "नमस्ते" to "namaste",
            "धन्यवाद" to "dhanyavaad",
            "शुक्रिया" to "shukriya",
            "माफ़" to "maaf",
            "माफ" to "maaf",
            "कृपया" to "kripya",
            "ज़रूर" to "zaroor",
            "जरूर" to "zaroor",
            "ज़रूरत" to "zaroorat",
            "जरूरत" to "zaroorat",
            "ज़रूरी" to "zaroori",
            "जरूरी" to "zaroori",
            "ज़्यादा" to "zyada",
            "ज्यादा" to "zyada",
            "आवाज़" to "aawaaz",
            "आवाज" to "aawaaz",
            "बिल्कुल" to "bilkul",
            "बर्फ" to "barf",
            "बर्फ़" to "barf",
            "स्थिति" to "sthiti",
            "चाहिए" to "chahiye",
            "पता" to "pata",
            "समझ" to "samajh",
            "मदद" to "madad",
            "दोस्त" to "dost",
            "घर" to "ghar",
            "पानी" to "paani",
            "खाना" to "khaana"
        )

        private val CONSONANTS: Map<Char, String> = mapOf(
            'क' to "k", 'ख' to "kh", 'ग' to "g", 'घ' to "gh", 'ङ' to "ng",
            'च' to "ch", 'छ' to "chh", 'ज' to "j", 'झ' to "jh", 'ञ' to "ny",
            'ट' to "t", 'ठ' to "th", 'ड' to "d", 'ढ' to "dh", 'ण' to "n",
            'त' to "t", 'थ' to "th", 'द' to "d", 'ध' to "dh", 'न' to "n",
            'प' to "p", 'फ' to "ph", 'ब' to "b", 'भ' to "bh", 'म' to "m",
            'य' to "y", 'र' to "r", 'ल' to "l", 'ळ' to "l", 'व' to "v",
            'श' to "sh", 'ष' to "sh", 'स' to "s", 'ह' to "h",
            'क़' to "q", 'ख़' to "kh", 'ग़' to "gh", 'ज़' to "z",
            'ड़' to "d", 'ढ़' to "dh", 'फ़' to "f", 'य़' to "y"
        )

        private val NUKTA_CONSONANTS: Map<Char, String> = mapOf(
            'क' to "q", 'ख' to "kh", 'ग' to "gh", 'ज' to "z",
            'ड' to "d", 'ढ' to "dh", 'फ' to "f", 'य' to "y"
        )

        private val INDEP_VOWELS = setOf(
            'अ', 'आ', 'इ', 'ई', 'उ', 'ऊ', 'ऋ', 'ॠ', 'ए', 'ऐ', 'ओ', 'औ', 'ऑ', 'ऍ'
        )

        private val MATRAS = setOf(
            'ा', 'ि', 'ी', 'ु', 'ू', 'ृ', 'े', 'ै', 'ो', 'ौ', 'ॉ', 'ॅ'
        )

        private val LABIALS = setOf('प', 'फ', 'ब', 'भ', 'म')
        private val FINAL_SCHWA_CONJUNCT_ENDINGS = setOf('य', 'र', 'ल', 'व', 'न', 'म', 'ह', 'ष', 'ञ')

        internal fun transliterateDevanagariWord(word: String): String {
            LEXICON[word]?.let { return it }

            val syllables = parseSyllables(word)
            if (syllables.isEmpty()) return word

            // Right-to-left Ohala Hindi schwa deletion
            val keepVowel = BooleanArray(syllables.size)
            var nextKeptVowel = false
            for (idx in syllables.size - 1 downTo 0) {
                val syl = syllables[idx]
                val kept = when (syl.vowelKind) {
                    VowelKind.INDEP, VowelKind.MATRA -> true
                    VowelKind.NONE -> false
                    VowelKind.SCHWA -> when {
                        idx == 0 -> true
                        syl.nasalMark != null || syl.hasVisarga -> true
                        syl.hasConjunct && idx == syllables.size - 1 &&
                            (syl.lastDevaConsonant in FINAL_SCHWA_CONJUNCT_ENDINGS) -> true
                        idx == syllables.size - 1 -> false
                        !nextKeptVowel -> true // kept if following schwa deleted
                        else -> false // medial schwa between two vowels -> deleted!
                    }
                }
                keepVowel[idx] = kept
                nextKeptVowel = kept
            }

            val sb = StringBuilder(word.length * 2)
            for (idx in syllables.indices) {
                val syl = syllables[idx]
                sb.append(syl.onsetRoman)

                if (keepVowel[idx]) {
                    val isFinal = (idx == syllables.size - 1)
                    val nextDeletedSchwa = (idx + 1 == syllables.size - 1 && !keepVowel[idx + 1])
                    val vowelStr = renderVowel(
                        syl = syl,
                        isFirst = (idx == 0),
                        isFinal = isFinal,
                        nextDeletedSchwa = nextDeletedSchwa,
                        totalSyllables = syllables.size
                    )
                    sb.append(vowelStr)
                }

                when (syl.nasalMark) {
                    'ं' -> {
                        val nextCons = syllables.getOrNull(idx + 1)?.firstDevaConsonant
                        sb.append(if (nextCons != null && nextCons in LABIALS) "m" else "n")
                    }
                    'ँ' -> sb.append("n")
                }
                if (syl.hasVisarga) sb.append("h")
            }

            return sb.toString()
        }

        private fun parseSyllables(word: String): List<Syllable> {
            val out = ArrayList<Syllable>(word.length)
            var i = 0
            val n = word.length

            while (i < n) {
                val ch = word[i]
                if (ch in INDEP_VOWELS) {
                    i++
                    var nasal: Char? = null
                    var visarga = false
                    while (i < n && (word[i] == 'ं' || word[i] == 'ँ' || word[i] == 'ः')) {
                        if (word[i] == 'ः') visarga = true else nasal = word[i]
                        i++
                    }
                    out.add(
                        Syllable(
                            onsetRoman = "",
                            firstDevaConsonant = null,
                            lastDevaConsonant = null,
                            hasConjunct = false,
                            vowelKind = VowelKind.INDEP,
                            vowelChar = ch,
                            nasalMark = nasal,
                            hasVisarga = visarga
                        )
                    )
                    continue
                }

                if (ch in CONSONANTS) {
                    val onsetSb = StringBuilder()
                    var firstCons: Char? = null
                    var lastCons: Char? = null
                    var conjunct = false
                    var endedWithHalant = false

                    while (i < n && word[i] in CONSONANTS) {
                        val c = word[i++]
                        if (firstCons == null) firstCons = c
                        lastCons = c

                        // Handle special traditional conjuncts: क्ष, त्र, ज्ञ, श्र
                        val hasHalantNext = (i < n && word[i] == '्')
                        val afterHalant = if (hasHalantNext && i + 1 < n) word[i + 1] else null
                        if (c == 'क' && hasHalantNext && afterHalant == 'ष') {
                            onsetSb.append("ksh")
                            lastCons = 'ष'
                            i += 2
                            conjunct = true
                            if (i < n && word[i] == '्') {
                                i++
                                continue
                            } else {
                                endedWithHalant = false
                                break
                            }
                        } else if (c == 'ज' && hasHalantNext && afterHalant == 'ञ') {
                            onsetSb.append("gy")
                            lastCons = 'ञ'
                            i += 2
                            conjunct = true
                            if (i < n && word[i] == '्') {
                                i++
                                continue
                            } else {
                                endedWithHalant = false
                                break
                            }
                        } else if (c == 'त' && hasHalantNext && afterHalant == 'र') {
                            onsetSb.append("tr")
                            lastCons = 'र'
                            i += 2
                            conjunct = true
                            if (i < n && word[i] == '्') {
                                i++
                                continue
                            } else {
                                endedWithHalant = false
                                break
                            }
                        } else if (c == 'श' && hasHalantNext && afterHalant == 'र') {
                            onsetSb.append("shr")
                            lastCons = 'र'
                            i += 2
                            conjunct = true
                            if (i < n && word[i] == '्') {
                                i++
                                continue
                            } else {
                                endedWithHalant = false
                                break
                            }
                        }

                        var hasNukta = false
                        if (i < n && word[i] == '़') {
                            hasNukta = true
                            i++
                        }
                        val romanC = if (hasNukta) {
                            NUKTA_CONSONANTS[c] ?: CONSONANTS.getValue(c)
                        } else {
                            CONSONANTS.getValue(c)
                        }
                        onsetSb.append(romanC)

                        if (i < n && word[i] == '्') {
                            i++
                            if (i < n && word[i] in CONSONANTS) {
                                conjunct = true
                                continue
                            } else {
                                endedWithHalant = true
                                break
                            }
                        } else {
                            endedWithHalant = false
                            break
                        }
                    }

                    var vKind = if (endedWithHalant) VowelKind.NONE else VowelKind.SCHWA
                    var vChar: Char? = null
                    if (!endedWithHalant && i < n && word[i] in MATRAS) {
                        vKind = VowelKind.MATRA
                        vChar = word[i++]
                    }

                    var nasal: Char? = null
                    var visarga = false
                    while (i < n && (word[i] == 'ं' || word[i] == 'ँ' || word[i] == 'ः')) {
                        if (word[i] == 'ः') visarga = true else nasal = word[i]
                        i++
                    }

                    out.add(
                        Syllable(
                            onsetRoman = onsetSb.toString(),
                            firstDevaConsonant = firstCons,
                            lastDevaConsonant = lastCons,
                            hasConjunct = conjunct,
                            vowelKind = vKind,
                            vowelChar = vChar,
                            nasalMark = nasal,
                            hasVisarga = visarga
                        )
                    )
                    continue
                }

                // Skip standalone combining marks if malformed
                i++
            }
            return out
        }

        private fun renderVowel(
            syl: Syllable,
            isFirst: Boolean,
            isFinal: Boolean,
            nextDeletedSchwa: Boolean,
            totalSyllables: Int
        ): String {
            if (syl.vowelKind == VowelKind.SCHWA) return "a"
            return when (syl.vowelChar) {
                'अ' -> "a"
                'आ', 'ा' -> when {
                    isFinal && totalSyllables > 1 -> "a"
                    isFirst || nextDeletedSchwa -> "aa"
                    else -> "a"
                }
                'इ', 'ि' -> "i"
                'ई', 'ी' -> if (isFinal) "i" else "ee"
                'उ', 'ु' -> "u"
                'ऊ', 'ू' -> if (isFinal && totalSyllables > 1) "u" else "oo"
                'ऋ', 'ॠ', 'ृ' -> "ri"
                'ए', 'े' -> "e"
                'ऐ', 'ै' -> "ai"
                'ओ', 'ो', 'ऑ', 'ॉ' -> "o"
                'औ', 'ौ' -> "au"
                'ऍ', 'ॅ' -> "e"
                else -> ""
            }
        }

        private fun isDevanagariLetterOrMark(ch: Char): Boolean {
            return ch in '\u0900'..'\u0963' || ch in '\u0970'..'\u097F'
        }

        private fun stripDiacritics(s: String): String {
            val nfd = Normalizer.normalize(s, Normalizer.Form.NFD)
            return COMBINING_MARKS.replace(nfd, "")
        }
    }
}
