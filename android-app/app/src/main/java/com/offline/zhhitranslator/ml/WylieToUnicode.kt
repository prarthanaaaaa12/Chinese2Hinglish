package com.offline.zhhitranslator.ml

/**
 * Pure-Kotlin Extended Wylie Transliteration Scheme (EWTS) -> Tibetan Unicode converter.
 * Ported from pyewts / jskad EWTS algorithm (Apache License 2.0) to convert
 * OpenPecha Whisper-Small Tibetan ASR output cleanly on Android with zero Python/GPL deps.
 */
object WylieToUnicode {

    private enum class State {
        PREFIX,
        MAIN,
        SUFF1,
        SUFF2,
        NONE
    }

    private data class StackResult(
        val uniString: String,
        val tokensUsed: Int,
        val singleConsonant: String?,
        val singleConsA: String?,
        val visarga: Boolean
    )

    private data class TsekbarResult(
        val uniString: String,
        val tokensUsed: Int
    )

    private val CONSONANT = mapOf(
        "k" to "\u0f40",
        "kh" to "\u0f41",
        "g" to "\u0f42",
        "gh" to "\u0f42\u0fb7",
        "g+h" to "\u0f42\u0fb7",
        "ng" to "\u0f44",
        "c" to "\u0f45",
        "ch" to "\u0f46",
        "j" to "\u0f47",
        "ny" to "\u0f49",
        "T" to "\u0f4a",
        "-t" to "\u0f4a",
        "Th" to "\u0f4b",
        "-th" to "\u0f4b",
        "D" to "\u0f4c",
        "-d" to "\u0f4c",
        "Dh" to "\u0f4c\u0fb7",
        "D+h" to "\u0f4c\u0fb7",
        "-dh" to "\u0f4c\u0fb7",
        "-d+h" to "\u0f4c\u0fb7",
        "N" to "\u0f4e",
        "-n" to "\u0f4e",
        "t" to "\u0f4f",
        "th" to "\u0f50",
        "d" to "\u0f51",
        "dh" to "\u0f51\u0fb7",
        "d+h" to "\u0f51\u0fb7",
        "n" to "\u0f53",
        "p" to "\u0f54",
        "ph" to "\u0f55",
        "b" to "\u0f56",
        "bh" to "\u0f56\u0fb7",
        "b+h" to "\u0f56\u0fb7",
        "m" to "\u0f58",
        "ts" to "\u0f59",
        "tsh" to "\u0f5a",
        "dz" to "\u0f5b",
        "dzh" to "\u0f5b\u0fb7",
        "dz+h" to "\u0f5b\u0fb7",
        "w" to "\u0f5d",
        "zh" to "\u0f5e",
        "z" to "\u0f5f",
        "'" to "\u0f60",
        "y" to "\u0f61",
        "r" to "\u0f62",
        "l" to "\u0f63",
        "sh" to "\u0f64",
        "Sh" to "\u0f65",
        "-sh" to "\u0f65",
        "s" to "\u0f66",
        "h" to "\u0f67",
        "W" to "\u0f5d",
        "Y" to "\u0f61",
        "R" to "\u0f6a",
        "f" to "\u0f55\u0f39",
        "v" to "\u0f56\u0f39"
    )

    private val SUBJOINED = mapOf(
        "k" to "\u0f90",
        "kh" to "\u0f91",
        "g" to "\u0f92",
        "gh" to "\u0f92\u0fb7",
        "g+h" to "\u0f92\u0fb7",
        "ng" to "\u0f94",
        "c" to "\u0f95",
        "ch" to "\u0f96",
        "j" to "\u0f97",
        "ny" to "\u0f99",
        "T" to "\u0f9a",
        "-t" to "\u0f9a",
        "Th" to "\u0f9b",
        "-th" to "\u0f9b",
        "D" to "\u0f9c",
        "-d" to "\u0f9c",
        "Dh" to "\u0f9c\u0fb7",
        "D+h" to "\u0f9c\u0fb7",
        "-dh" to "\u0f9c\u0fb7",
        "-d+h" to "\u0f9c\u0fb7",
        "N" to "\u0f9e",
        "-n" to "\u0f9e",
        "t" to "\u0f9f",
        "th" to "\u0fa0",
        "d" to "\u0fa1",
        "dh" to "\u0fa1\u0fb7",
        "d+h" to "\u0fa1\u0fb7",
        "n" to "\u0fa3",
        "p" to "\u0fa4",
        "ph" to "\u0fa5",
        "b" to "\u0fa6",
        "bh" to "\u0fa6\u0fb7",
        "b+h" to "\u0fa6\u0fb7",
        "m" to "\u0fa8",
        "ts" to "\u0fa9",
        "tsh" to "\u0faa",
        "dz" to "\u0fab",
        "dzh" to "\u0fab\u0fb7",
        "dz+h" to "\u0fab\u0fb7",
        "w" to "\u0fad",
        "zh" to "\u0fae",
        "z" to "\u0faf",
        "'" to "\u0fb0",
        "y" to "\u0fb1",
        "r" to "\u0fb2",
        "l" to "\u0fb3",
        "sh" to "\u0fb4",
        "Sh" to "\u0fb5",
        "-sh" to "\u0fb5",
        "s" to "\u0fb6",
        "h" to "\u0fb7",
        "a" to "\u0fb8",
        "W" to "\u0fba",
        "Y" to "\u0fbb",
        "R" to "\u0fbc"
    )

    private val VOWEL = mapOf(
        "a" to "\u0f68",
        "A" to "\u0f71",
        "i" to "\u0f72",
        "I" to "\u0f71\u0f72",
        "u" to "\u0f74",
        "U" to "\u0f71\u0f74",
        "e" to "\u0f7a",
        "ai" to "\u0f7b",
        "o" to "\u0f7c",
        "au" to "\u0f7d",
        "-i" to "\u0f80",
        "-I" to "\u0f71\u0f80"
    )

    private val FINAL_UNI = mapOf(
        "M" to "\u0f7e",
        "~M`" to "\u0f82",
        "~M" to "\u0f83",
        "X" to "\u0f37",
        "~X" to "\u0f35",
        "H" to "\u0f7f",
        "?" to "\u0f84",
        "^" to "\u0f39",
        "&" to "\u0f85"
    )

    private val FINAL_CLASS = mapOf(
        "M" to "M",
        "~M`" to "M",
        "~M" to "M",
        "X" to "X",
        "~X" to "X",
        "H" to "H",
        "?" to "?",
        "^" to "^",
        "&" to "&"
    )

    private val OTHER = mapOf(
        "0" to "\u0f20",
        "1" to "\u0f21",
        "2" to "\u0f22",
        "3" to "\u0f23",
        "4" to "\u0f24",
        "5" to "\u0f25",
        "6" to "\u0f26",
        "7" to "\u0f27",
        "8" to "\u0f28",
        "9" to "\u0f29",
        " " to "\u0f0b",
        "*" to "\u0f0c",
        "/" to "\u0f0d",
        "//" to "\u0f0e",
        ";" to "\u0f0f",
        "|" to "\u0f11",
        "!" to "\u0f08",
        ":" to "\u0f14",
        "_" to " ",
        "=" to "\u0f34",
        "<" to "\u0f3a",
        ">" to "\u0f3b",
        "(" to "\u0f3c",
        ")" to "\u0f3d",
        "@" to "\u0f04",
        "#" to "\u0f05",
        "$" to "\u0f06",
        "%" to "\u0f07"
    )

    private val SUPERSCRIPTS = mapOf(
        "r" to setOf("k", "g", "ng", "j", "ny", "t", "d", "n", "b", "m", "ts", "dz", "k+y", "g+y", "m+y", "b+w", "ts+w", "g+w"),
        "l" to setOf("k", "g", "ng", "c", "j", "t", "d", "p", "b", "h"),
        "s" to setOf("k", "g", "ng", "ny", "t", "d", "n", "p", "b", "m", "ts", "k+y", "g+y", "p+y", "b+y", "m+y", "k+r", "g+r", "p+r", "b+r", "m+r", "n+r"),
        "y" to setOf("k", "kh", "g", "p", "ph", "b", "m", "r+k", "r+g", "r+m", "s+k", "s+g", "s+p", "s+b", "s+m")
    )

    private val SUBSCRIPTS = mapOf(
        "y" to setOf("k", "kh", "g", "p", "ph", "b", "m", "r+k", "r+g", "r+m", "s+k", "s+g", "s+p", "s+b", "s+m"),
        "r" to setOf("k", "kh", "g", "t", "th", "d", "n", "p", "ph", "b", "m", "sh", "s", "h", "dz", "s+k", "s+g", "s+p", "s+b", "s+m", "s+n"),
        "l" to setOf("k", "g", "b", "r", "s", "z"),
        "w" to setOf("k", "kh", "g", "c", "ny", "t", "d", "ts", "tsh", "zh", "z", "r", "l", "sh", "s", "h", "g+r", "d+r", "ph+y", "r+g", "r+ts")
    )

    private val TOKENS_START = mapOf(
        'S' to 2,
        '/' to 2,
        'd' to 4,
        'g' to 3,
        'b' to 3,
        'D' to 3,
        'z' to 2,
        '~' to 3,
        '-' to 4,
        'T' to 2,
        'a' to 2,
        'k' to 2,
        't' to 3,
        's' to 2,
        'c' to 2,
        'n' to 2,
        'p' to 2,
        '\r' to 2
    )

    private val MULTI_TOKENS = setOf(
        "-d+h", "dz+h", "-dh", "-sh", "-th", "D+h", "b+h", "d+h", "dzh", "g+h", "tsh", "~M`",
        "-I", "-d", "-i", "-n", "-t", "//", "Dh", "Sh", "Th", "ai", "au", "bh", "ch", "dh", "dz",
        "gh", "kh", "ng", "ny", "ph", "sh", "th", "ts", "zh", "~M", "~X", "\r\n"
    )

    private val REPLS = listOf(
        "ʼ" to "'",
        "ʹ" to "'",
        "‘" to "'",
        "’" to "'",
        "ʾ" to "'",
        "x" to "\\u0fbe",
        "X" to "\\u0fbe",
        "..." to "\\u0f0b\\u0f0b\\u0f0b",
        " (" to "_(",
        ") " to ")_",
        "/ " to "/_",
        " 0" to "_0",
        " 1" to "_1",
        " 2" to "_2",
        " 3" to "_3",
        " 4" to "_4",
        " 5" to "_5",
        " 6" to "_6",
        " 7" to "_7",
        " 8" to "_8",
        " 9" to "_9",
        "_ " to "__",
        "G" to "g",
        "K" to "k",
        "C" to "c",
        "B" to "b",
        "P" to "p",
        "L" to "l",
        "Z" to "z",
        " b " to " ba ",
        " b'i " to " ba'i ",
        " m " to " ma ",
        " m'i " to " ma'i ",
        " M" to " m",
        "(M" to "(m"
    )

    /**
     * Converts EWTS Wylie text (or already-Unicode Tibetan text passed through unchanged)
     * into Tibetan Unicode.
     */
    fun toUnicode(rawInput: String, sloppy: Boolean = true, fixSpacing: Boolean = true): String {
        if (rawInput.isBlank()) return ""
        // Fast pass-through if already Tibetan Unicode with no ASCII Wylie letters
        val hasTibetan = rawInput.any { it in '\u0F00'..'\u0FFF' }
        val hasAsciiAlpha = rawInput.any { it in 'a'..'z' || it in 'A'..'Z' }
        if (hasTibetan && !hasAsciiAlpha) {
            return rawInput.trim()
        }

        var inputStr = if (fixSpacing) rawInput.trimStart() else rawInput
        if (sloppy) {
            inputStr = normalizeSloppyWylie(inputStr)
        }

        val tokens = splitIntoTokens(inputStr)
        val out = StringBuilder(inputStr.length)
        var i = 0
        val lenTokens = tokens.size

        while (i < lenTokens) {
            val t = tokens[i]

            // [non-tibetan text] passthrough
            if (t == "[") {
                var finished = false
                while (i + 1 < lenTokens) {
                    i++
                    val inner = tokens[i]
                    if (inner == "]") {
                        finished = true
                        break
                    }
                    if (inner.startsWith("\\u") || inner.startsWith("\\U")) {
                        val u = unicodeEscape(inner)
                        if (u != null) {
                            out.append(u)
                            continue
                        }
                    }
                    out.append(if (inner.startsWith("\\") && inner.length > 1) inner[1] else inner)
                }
                if (!finished) break
                i++
                continue
            }

            val otherUni = OTHER[t]
            if (otherUni != null) {
                out.append(otherUni)
                i++
                if (t == " " && fixSpacing) {
                    while (i < lenTokens && tokens[i] == " ") {
                        i++
                    }
                }
                continue
            }

            if (VOWEL[t] != null || CONSONANT[t] != null) {
                val tb = toUnicodeOneTsekbar(tokens, i)
                out.append(tb.uniString)
                i += tb.tokensUsed
                continue
            }

            if (t == "\ufeff" || t == "\u200b") {
                i++
                continue
            }

            if (t.startsWith("\\u") || t.startsWith("\\U")) {
                val u = unicodeEscape(t)
                if (u != null) {
                    out.append(u)
                    i++
                    continue
                }
            }

            if (t.startsWith("\\")) {
                if (t.length > 1) out.append(t[1])
                i++
                continue
            }

            if (t == "\r\n" || t == "\n" || t == "\r") {
                out.append(t)
                i++
                if (fixSpacing) {
                    while (i < lenTokens && tokens[i] == " ") {
                        i++
                    }
                }
                continue
            }

            out.append(t)
            i++
        }

        return out.toString()
    }

    private fun normalizeSloppyWylie(input: String): String {
        var s = input
        for ((k, v) in REPLS) {
            s = s.replace(k, v)
        }
        s = s.replace("Sh", "ZZZ").replace("S", "s").replace("ZZZ", "Sh")
        if (s.startsWith("M") && s.length > 1) {
            s = "m" + s.substring(1)
        }
        return s
    }

    private fun splitIntoTokens(input: String): List<String> {
        val tokens = ArrayList<String>(input.length)
        var i = 0
        val maxLen = input.length
        while (i < maxLen) {
            val c = input[i]
            val maxTokLen = TOKENS_START[c]
            if (maxTokLen != null) {
                var lenVal = maxTokLen
                var matched = 0
                while (lenVal > 1) {
                    if (i <= maxLen - lenVal) {
                        val sub = input.substring(i, i + lenVal)
                        if (sub in MULTI_TOKENS) {
                            matched = lenVal
                            break
                        }
                    }
                    lenVal--
                }
                if (matched > 0) {
                    tokens.add(input.substring(i, i + matched))
                    i += matched
                    continue
                }
            }
            if (c == '\\' && i <= maxLen - 2) {
                val next = input[i + 1]
                if (next == 'u' && i <= maxLen - 6) {
                    tokens.add(input.substring(i, i + 6))
                    i += 6
                } else if (next == 'U' && i <= maxLen - 10) {
                    tokens.add(input.substring(i, i + 10))
                    i += 10
                } else {
                    tokens.add(input.substring(i, i + 2))
                    i += 2
                }
                continue
            }
            tokens.add(c.toString())
            i++
        }
        return tokens
    }

    private fun unicodeEscape(tok: String): String? {
        if (tok.length <= 2) return null
        val hex = tok.substring(2)
        for (c in hex) {
            val valid = (c in '0'..'9') || (c in 'a'..'f') || (c in 'A'..'F')
            if (!valid) return ""
        }
        val cp = hex.toInt(16)
        return String(Character.toChars(cp))
    }

    private fun toUnicodeOneTsekbar(tokens: List<String>, startIdx: Int): TsekbarResult {
        var i = startIdx
        var visarga = false
        val out = StringBuilder()
        val lenTokens = tokens.size
        var t = if (i < lenTokens) tokens[i] else null
        while (t != null && (VOWEL[t] != null || CONSONANT[t] != null) && !visarga) {
            val stack = toUnicodeOneStack(tokens, i)
            i += stack.tokensUsed
            t = if (i < lenTokens) tokens[i] else null
            out.append(stack.uniString)
            visarga = stack.visarga
        }
        return TsekbarResult(
            uniString = out.toString(),
            tokensUsed = i - startIdx
        )
    }

    private fun toUnicodeOneStack(tokens: List<String>, origIdx: Int): StackResult {
        var i = origIdx
        val lenTokens = tokens.size
        val out = StringBuilder()
        var consonants = 0
        var vowelFound: String? = null
        var singleConsonant: String? = null
        var plus = false
        var caret = 0
        val finalFound = HashMap<String, String>(4)

        val t = if (i < lenTokens) tokens[i] else null
        val t2 = if (i + 1 < lenTokens) tokens[i + 1] else null
        if (t != null && t2 != null && isSuperscript(t) && superscript(t, t2)) {
            out.append(CONSONANT.getValue(t))
            consonants++
            i++
            while (i < lenTokens && tokens[i] == "^") {
                caret++
                i++
            }
        }

        while (true) {
            var cur = if (i < lenTokens) tokens[i] else null
            if (cur != null && CONSONANT[cur] != null) {
                if (out.isNotEmpty()) {
                    out.append(SUBJOINED[cur] ?: CONSONANT[cur])
                } else {
                    out.append(CONSONANT.getValue(cur))
                }
                i++
                if (cur == "a") {
                    vowelFound = "a"
                } else {
                    consonants++
                    singleConsonant = cur
                }
                while (i < lenTokens && tokens[i] == "^") {
                    caret++
                    i++
                }
                var z = 0
                while (z < 2) {
                    val subTok = if (i < lenTokens) tokens[i] else null
                    if (subTok != null && SUBSCRIPTS.containsKey(subTok)) {
                        if (subTok == "l" && consonants > 1) break
                        out.append(SUBJOINED.getValue(subTok))
                        i++
                        consonants++
                        while (i < lenTokens && tokens[i] == "^") {
                            caret++
                            i++
                        }
                    } else {
                        break
                    }
                    z++
                }
            }

            if (caret > 0) {
                finalFound["^"] = "^"
                out.append(FINAL_UNI.getValue("^"))
                caret = 0
            }

            cur = if (i < lenTokens) tokens[i] else null
            if (cur != null && VOWEL[cur] != null) {
                if (out.isEmpty()) {
                    out.append(VOWEL.getValue("a"))
                }
                if (cur != "a") {
                    out.append(VOWEL.getValue(cur))
                }
                i++
                vowelFound = cur
            }

            cur = if (i < lenTokens) tokens[i] else null
            if (cur == "+") {
                i++
                plus = true
                val afterPlus = if (i < lenTokens) tokens[i] else null
                if (afterPlus == null || (VOWEL[afterPlus] == null && SUBJOINED[afterPlus] == null)) {
                    break
                }
                continue
            }
            break
        }

        var finTok = if (i < lenTokens) tokens[i] else null
        while (finTok != null && FINAL_CLASS[finTok] != null) {
            val uni = FINAL_UNI.getValue(finTok)
            val klass = FINAL_CLASS.getValue(finTok)
            if (!finalFound.containsKey(klass)) {
                finalFound[klass] = finTok
                out.append(uni)
            }
            i++
            singleConsonant = null
            finTok = if (i < lenTokens) tokens[i] else null
        }

        if (i < lenTokens && tokens[i] == ".") {
            i++
        }

        var finalOut = out.toString()
        if (consonants > 1 && vowelFound == null && !plus) {
            i = origIdx + 1
            consonants = 1
            singleConsonant = tokens[origIdx]
            finalOut = CONSONANT.getValue(singleConsonant)
        }
        if (consonants != 1 || plus) {
            singleConsonant = null
        }

        return StackResult(
            uniString = finalOut,
            tokensUsed = i - origIdx,
            singleConsonant = if (vowelFound != null) null else singleConsonant,
            singleConsA = if (vowelFound == "a") singleConsonant else null,
            visarga = finalFound.containsKey("H")
        )
    }

    private fun isSuperscript(s: String): Boolean = SUPERSCRIPTS.containsKey(s)

    private fun superscript(sup: String, below: String): Boolean =
        SUPERSCRIPTS[sup]?.contains(below) == true
}
