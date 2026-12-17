package com.offline.zhhitranslator.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer
import java.nio.IntBuffer
import kotlin.math.exp

data class SenseVoiceDecodeResult(
    val langTag: String,
    val langConfidence: Float,
    val chineseDialectConfidence: Float,
    val emotionTag: String,
    val eventTag: String,
    val itnTag: String,
    val text: String
) {
    val isChineseDialect: Boolean
        get() = langTag in SenseVoiceEngine.CHINESE_DIALECT_TAGS

    val isNoiseEvent: Boolean
        get() = eventTag in SenseVoiceEngine.NOISE_EVENT_TAGS
}

/**
 * SenseVoiceSmall int8 ONNX engine loaded once by filesystem path.
 * Supports both:
 *  - LangGate: auto-language tag + softmax confidence inspection
 *  - Asr: full utterance CTC greedy decoding with language verification
 */
class SenseVoiceEngine(
    private val env: OrtEnvironment,
    modelFile: File,
    tokensFile: File
) : AutoCloseable {

    private val session: OrtSession
    private val fbank = KaldiFbank()
    private val idToToken: Array<String>
    private val langTokenIds: IntArray

    private val lfrWindowSize: Int
    private val lfrWindowShift: Int
    private val negMean: FloatArray
    private val invStddev: FloatArray

    val langAuto: Int
    val langZh: Int
    val langYue: Int
    val withItn: Int

    private val sessionLock = Any()

    init {
        val opts = OnnxKvCacheHelper.createSessionOptions(
            threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4),
            enableXnnpack = true
        )
        session = env.createSession(modelFile.absolutePath, opts)
        opts.close()

        val meta = session.metadata.customMetadata
        lfrWindowSize = meta["lfr_window_size"]?.toIntOrNull() ?: 7
        lfrWindowShift = meta["lfr_window_shift"]?.toIntOrNull() ?: 6
        negMean = parseFloatCsv(meta["neg_mean"], 80 * lfrWindowSize, 0f)
        invStddev = parseFloatCsv(meta["inv_stddev"], 80 * lfrWindowSize, 1f)

        langAuto = meta["lang_auto"]?.toIntOrNull() ?: 0
        langZh = meta["lang_zh"]?.toIntOrNull() ?: 3
        langYue = meta["lang_yue"]?.toIntOrNull() ?: 7
        withItn = meta["with_itn"]?.toIntOrNull() ?: 14

        idToToken = loadTokens(tokensFile)
        langTokenIds = idToToken.indices.filter { id ->
            val t = idToToken[id]
            t.startsWith("<|") && t.endsWith("|>") &&
                (t == "<|nospeech|>" || (id in 24884..24988))
        }.toIntArray()
    }

    fun detectLanguage(audio16k: FloatArray): SenseVoiceDecodeResult {
        return infer(audio16k, languageId = langAuto, textNormId = withItn)
    }

    fun transcribe(audio16k: FloatArray, languageId: Int = langAuto): SenseVoiceDecodeResult {
        return infer(audio16k, languageId = languageId, textNormId = withItn)
    }

    private fun infer(
        audio16k: FloatArray,
        languageId: Int,
        textNormId: Int
    ): SenseVoiceDecodeResult {
        val melFrames = fbank.compute(audio16k)
        if (melFrames.isEmpty()) {
            return SenseVoiceDecodeResult("<|nospeech|>", 1f, 0f, "", "", "", "")
        }
        val (lfrData, numLfrFrames) = fbank.applyLfrAndCmvn(
            fbank = melFrames,
            lfrWindowSize = lfrWindowSize,
            lfrWindowShift = lfrWindowShift,
            negMean = negMean,
            invStddev = invStddev
        )
        if (numLfrFrames <= 0) {
            return SenseVoiceDecodeResult("<|nospeech|>", 1f, 0f, "", "", "", "")
        }

        val featDim = 80 * lfrWindowSize
        val xTensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(lfrData),
            longArrayOf(1L, numLfrFrames.toLong(), featDim.toLong())
        )
        val xLenTensor = OnnxTensor.createTensor(
            env,
            IntBuffer.wrap(intArrayOf(numLfrFrames)),
            longArrayOf(1L)
        )
        val langTensor = OnnxTensor.createTensor(
            env,
            IntBuffer.wrap(intArrayOf(languageId)),
            longArrayOf(1L)
        )
        val normTensor = OnnxTensor.createTensor(
            env,
            IntBuffer.wrap(intArrayOf(textNormId)),
            longArrayOf(1L)
        )

        try {
            val inputs = mapOf(
                "x" to xTensor,
                "x_length" to xLenTensor,
                "language" to langTensor,
                "text_norm" to normTensor
            )
            synchronized(sessionLock) {
                session.run(inputs).use { result ->
                    @Suppress("UNCHECKED_CAST")
                    val logits = (result[0].value as Array<Array<FloatArray>>)[0]
                    return decodeCtc(logits)
                }
            }
        } finally {
            xTensor.close()
            xLenTensor.close()
            langTensor.close()
            normTensor.close()
        }
    }

    private fun decodeCtc(logits: Array<FloatArray>): SenseVoiceDecodeResult {
        val rawTokens = ArrayList<String>(logits.size)
        var prevId = -1
        var langTagConfidence = 0f
        var zhDialectProbSum = 0f

        for (frameIdx in logits.indices) {
            val frameLogits = logits[frameIdx]
            var bestId = 0
            var bestScore = Float.NEGATIVE_INFINITY
            for (i in frameLogits.indices) {
                val s = frameLogits[i]
                if (s > bestScore) {
                    bestScore = s
                    bestId = i
                }
            }
            if (bestId != 0 && bestId != prevId && bestId < idToToken.size) {
                val tok = idToToken[bestId]
                if (frameIdx == 0 || (langTagConfidence == 0f && tok.startsWith("<|"))) {
                    val (tagProb, zhSum) = computeLangTagProbs(frameLogits, bestId)
                    langTagConfidence = tagProb
                    zhDialectProbSum = zhSum
                }
                rawTokens.add(tok)
            }
            prevId = bestId
        }

        // First 4 tokens in SenseVoice CTC output are: lang, emotion, event, itn
        var langTag = "<|unknown|>"
        var emotionTag = ""
        var eventTag = ""
        var itnTag = ""
        val textSb = StringBuilder()

        for (tok in rawTokens) {
            if (tok.startsWith("<|") && tok.endsWith("|>")) {
                when {
                    langTag == "<|unknown|>" -> langTag = tok
                    emotionTag.isEmpty() -> emotionTag = tok
                    eventTag.isEmpty() -> eventTag = tok
                    itnTag.isEmpty() -> itnTag = tok
                }
            } else {
                textSb.append(tok)
            }
        }

        val cleanText = textSb.toString()
            .replace('▁', ' ')
            .replace(MULTI_SPACE_REGEX, " ")
            .trim()

        return SenseVoiceDecodeResult(
            langTag = langTag,
            langConfidence = langTagConfidence,
            chineseDialectConfidence = zhDialectProbSum,
            emotionTag = emotionTag,
            eventTag = eventTag,
            itnTag = itnTag,
            text = cleanText
        )
    }

    private fun computeLangTagProbs(frameLogits: FloatArray, targetId: Int): Pair<Float, Float> {
        if (langTokenIds.isEmpty()) return 1f to 0f
        var maxLogit = frameLogits[targetId]
        for (id in langTokenIds) {
            if (id < frameLogits.size && frameLogits[id] > maxLogit) {
                maxLogit = frameLogits[id]
            }
        }
        var sumExp = 0.0
        var zhSumExp = 0.0
        for (id in langTokenIds) {
            if (id < frameLogits.size) {
                val e = exp((frameLogits[id] - maxLogit).toDouble())
                sumExp += e
                if (idToToken[id] in CHINESE_DIALECT_TAGS) {
                    zhSumExp += e
                }
            }
        }
        if (sumExp <= 0.0) return 0f to 0f
        val targetProb = (exp((frameLogits[targetId] - maxLogit).toDouble()) / sumExp).toFloat()
        val zhSumProb = (zhSumExp / sumExp).toFloat()
        return targetProb to zhSumProb
    }

    private fun loadTokens(file: File): Array<String> {
        val pairs = ArrayList<Pair<Int, String>>(25100)
        var maxId = 0
        file.bufferedReader().useLines { lines ->
            for (line in lines) {
                val trimmed = line.trimEnd()
                if (trimmed.isEmpty()) continue
                val splitIdx = trimmed.lastIndexOf(' ')
                if (splitIdx <= 0) continue
                val token = trimmed.substring(0, splitIdx)
                val id = trimmed.substring(splitIdx + 1).toIntOrNull() ?: continue
                if (id > maxId) maxId = id
                pairs.add(id to token)
            }
        }
        val arr = Array(maxId + 1) { "" }
        for ((id, tok) in pairs) {
            if (id in arr.indices) {
                arr[id] = tok
            }
        }
        return arr
    }

    private fun parseFloatCsv(raw: String?, expectedSize: Int, defaultVal: Float): FloatArray {
        if (raw.isNullOrBlank()) return FloatArray(expectedSize) { defaultVal }
        val parts = raw.split(',')
        val out = FloatArray(expectedSize) { defaultVal }
        val count = minOf(parts.size, expectedSize)
        for (i in 0 until count) {
            out[i] = parts[i].toFloatOrNull() ?: defaultVal
        }
        return out
    }

    override fun close() {
        session.close()
    }

    companion object {
        private val MULTI_SPACE_REGEX = Regex("\\s{2,}")

        val CHINESE_DIALECT_TAGS = setOf(
            "<|zh|>",
            "<|yue|>",
            "<|minnan|>",
            "<|wuyu|>",
            "<|dialect|>"
        )

        val NOISE_EVENT_TAGS = setOf(
            "<|BGM|>",
            "<|Laughter|>",
            "<|Applause|>",
            "<|Cry|>",
            "<|Sneeze|>",
            "<|Breath|>",
            "<|Cough|>",
            "<|Speech_Noise|>"
        )
    }
}
