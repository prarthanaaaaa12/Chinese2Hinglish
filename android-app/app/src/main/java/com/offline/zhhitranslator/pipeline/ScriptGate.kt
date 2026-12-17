package com.offline.zhhitranslator.pipeline

data class ScriptGateResult(
    val passed: Boolean,
    val scriptCharCount: Int,
    val ratio: Float,
    val cleanedText: String
)

/**
 * Verifies that Whisper-transcribed Tibetan or Arunachal-border text actually belongs to
 * the expected target script (rejecting hallucinated English, Latin, silence, or punctuation loops).
 */
object ScriptGate {

    const val DEFAULT_MIN_CHARS = 2
    const val DEFAULT_MIN_RATIO = 0.70f

    private val REPEAT_RUN_REGEX = Regex("(.)\\1{5,}")

    fun evaluate(
        rawText: String,
        iso: String,
        minRatio: Float = DEFAULT_MIN_RATIO,
        minChars: Int = DEFAULT_MIN_CHARS
    ): ScriptGateResult {
        val cleaned = rawText.trim()
        if (cleaned.isEmpty()) {
            return ScriptGateResult(passed = false, scriptCharCount = 0, ratio = 0f, cleanedText = "")
        }

        val range = rangeForIso(iso)
            ?: return ScriptGateResult(passed = false, scriptCharCount = 0, ratio = 0f, cleanedText = cleaned)

        if (REPEAT_RUN_REGEX.containsMatchIn(cleaned)) {
            return ScriptGateResult(passed = false, scriptCharCount = 0, ratio = 0f, cleanedText = cleaned)
        }

        var scriptCount = 0
        var totalContentChars = 0
        var asciiAlphaCount = 0

        var i = 0
        while (i < cleaned.length) {
            val cp = cleaned.codePointAt(i)
            val charLen = Character.charCount(cp)
            i += charLen

            if (Character.isWhitespace(cp) || isNeutralPunctuation(cp)) {
                continue
            }
            totalContentChars++
            if (cp in range) {
                scriptCount++
            } else if (cp in 'A'.code..'Z'.code || cp in 'a'.code..'z'.code) {
                asciiAlphaCount++
            }
        }

        if (asciiAlphaCount >= 3) {
            return ScriptGateResult(passed = false, scriptCharCount = scriptCount, ratio = 0f, cleanedText = cleaned)
        }

        if (totalContentChars == 0) {
            return ScriptGateResult(passed = false, scriptCharCount = 0, ratio = 0f, cleanedText = cleaned)
        }

        val ratio = scriptCount.toFloat() / totalContentChars.toFloat()
        val passed = scriptCount >= minChars && ratio >= minRatio
        return ScriptGateResult(
            passed = passed,
            scriptCharCount = scriptCount,
            ratio = ratio,
            cleanedText = cleaned
        )
    }

    private fun rangeForIso(iso: String): IntRange? = when (iso) {
        "bo" -> 0x0F00..0x0FFF
        "my" -> 0x1000..0x109F
        "as" -> 0x0980..0x09FF
        "ne" -> 0x0900..0x097F
        else -> null
    }

    private fun isNeutralPunctuation(cp: Int): Boolean {
        if (cp in 0x0F0B..0x0F14) return true // Tibetan tsheg / shad / marks
        if (cp == 0x0964 || cp == 0x0965) return true // Devanagari danda
        if (cp == 0x104A || cp == 0x104B) return true // Myanmar little/section sign
        val type = Character.getType(cp)
        return type == Character.CONNECTOR_PUNCTUATION.toInt() ||
            type == Character.DASH_PUNCTUATION.toInt() ||
            type == Character.START_PUNCTUATION.toInt() ||
            type == Character.END_PUNCTUATION.toInt() ||
            type == Character.OTHER_PUNCTUATION.toInt() ||
            type == Character.DECIMAL_DIGIT_NUMBER.toInt()
    }
}
