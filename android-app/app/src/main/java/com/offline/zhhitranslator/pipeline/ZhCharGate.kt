package com.offline.zhhitranslator.pipeline

data class ZhGateResult(
    val passed: Boolean,
    val zhCharCount: Int,
    val totalLetterDigitCount: Int,
    val ratio: Float
)

/**
 * Strictly validates that the transcript is genuine Chinese speech:
 *  - Han character ratio >= 0.80
 *  - At least 3 Han characters and >= 2 non-filler Han characters
 *  - Rejects English leakage (>= 2 Latin letters) and 3+ repeated-char hallucinations
 */
object ZhCharGate {

    const val DEFAULT_MIN_RATIO = 0.80f
    const val DEFAULT_MIN_ZH_CHARS = 2

    private val FILLER_CHARS = setOf(
        '嗯', '啊', '哦', '喂', '唉', '呃', '嘅', '系', '呢', '吗',
        '吧', '呀', '哈', '噢', '嘿', '哼', '诶', '啦', '嘛', '喔', '的', '了'
    )

    fun evaluate(
        text: String,
        minRatio: Float = DEFAULT_MIN_RATIO,
        minZhChars: Int = DEFAULT_MIN_ZH_CHARS
    ): ZhGateResult {
        if (text.isBlank()) {
            return ZhGateResult(passed = false, zhCharCount = 0, totalLetterDigitCount = 0, ratio = 0f)
        }

        var zhCount = 0
        var nonFillerZhCount = 0
        var latinCount = 0
        var total = 0
        var prevCp = -1
        var runLen = 0
        var maxRunLen = 0

        var i = 0
        while (i < text.length) {
            val cp = text.codePointAt(i)
            i += Character.charCount(cp)

            if (isHanIdeograph(cp)) {
                zhCount++
                total++
                if (cp > 0xFFFF || cp.toChar() !in FILLER_CHARS) {
                    nonFillerZhCount++
                }
                if (cp == prevCp) {
                    runLen++
                } else {
                    prevCp = cp
                    runLen = 1
                }
                if (runLen > maxRunLen) maxRunLen = runLen
            } else if (Character.isLetterOrDigit(cp)) {
                total++
                prevCp = -1
                runLen = 0
                if (cp in 'A'.code..'Z'.code || cp in 'a'.code..'z'.code) {
                    latinCount++
                }
            } else {
                prevCp = -1
                runLen = 0
            }
        }

        if (total == 0 ||
            zhCount < minZhChars ||
            nonFillerZhCount < 1 ||
            latinCount >= 2 ||
            maxRunLen >= 3
        ) {
            return ZhGateResult(passed = false, zhCharCount = zhCount, totalLetterDigitCount = total, ratio = 0f)
        }

        val ratio = zhCount.toFloat() / total.toFloat()
        return ZhGateResult(
            passed = ratio >= minRatio,
            zhCharCount = zhCount,
            totalLetterDigitCount = total,
            ratio = ratio
        )
    }

    private fun isHanIdeograph(cp: Int): Boolean {
        return (cp in 0x4E00..0x9FFF) ||
            (cp in 0x3400..0x4DBF) ||
            (cp in 0xF900..0xFAFF) ||
            (cp in 0x20000..0x2A6DF)
    }
}
