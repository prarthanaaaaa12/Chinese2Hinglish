package com.offline.zhhitranslator.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.LongBuffer

data class TranslationOutputs(
    val hiDeva: String,
    val english: String = ""
)

/**
 * NLLB-200 distilled 600M quantized ONNX translation engine supporting Chinese (`zho_Hans` /
 * `yue_Hant`), Tibetan (`bod_Tibt` via `eng_Latn` pivot), and Arunachal-border languages
 * (`mya_Mymr` direct; `asm_Beng` / `npi_Deva` via `eng_Latn` pivot) -> `hin_Deva`.
 * Loads encoder, merged KV-cache decoder, and tokenizer once by filesystem path.
 */
class NllbTranslatorEngine(
    private val env: OrtEnvironment,
    encoderFile: File,
    decoderFile: File,
    tokenizerFile: File
) : AutoCloseable {

    private val tokenizer = NllbTokenizer(tokenizerFile)
    private val encoderSession: OrtSession
    private val decoderSession: OrtSession
    private var logitScratch = FloatArray(0)
    private val translationCache = object : LinkedHashMap<String, TranslationOutputs>(64, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, TranslationOutputs>?): Boolean {
            return size > 256
        }
    }

    init {
        val opts = OnnxKvCacheHelper.createSessionOptions(
            threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4),
            enableXnnpack = true
        )
        encoderSession = env.createSession(encoderFile.absolutePath, opts)
        decoderSession = env.createSession(decoderFile.absolutePath, opts)
        opts.close()
    }

    fun translateZhToHi(
        zhText: String,
        srcLangTag: String = "<|zh|>",
        maxNewTokens: Int = 44
    ): String = translateAuto(zhText, srcLangTag, maxNewTokens).hiDeva

    /**
     * Translates verified Tibetan, Arunachal-border, or fallback Chinese utterances cleanly.
     * By default (`includeHindi = false`), executes ONE fast pass directly into `eng_Latn` so
     * mobile latency is halved while preserving maximum translation accuracy.
     */
    @Synchronized
    fun translateAuto(
        zhText: String,
        srcLangTag: String = "<|zh|>",
        maxNewTokens: Int = 44,
        includeHindi: Boolean = false
    ): TranslationOutputs {
        val cleanInput = zhText.trim()
        if (cleanInput.isEmpty()) return TranslationOutputs("", "")

        val cacheKey = "$srcLangTag|$includeHindi|$cleanInput"
        translationCache[cacheKey]?.let { return it }

        val (nllbCode, usePivotForHindi) = ROUTE_BY_TAG[srcLangTag] ?: ("zho_Hans" to false)
        val srcLangId = tokenizer.langIdFor(nllbCode)

        val out = if (!includeHindi) {
            val enText = translatePair(
                text = cleanInput,
                srcLangId = srcLangId,
                tgtLangId = tokenizer.engLatnId,
                maxNewTokens = maxNewTokens
            )
            TranslationOutputs(hiDeva = "", english = enText)
        } else if (usePivotForHindi) {
            val enText = translatePair(
                text = cleanInput,
                srcLangId = srcLangId,
                tgtLangId = tokenizer.engLatnId,
                maxNewTokens = maxNewTokens
            )
            val hiDeva = if (enText.isNotEmpty()) {
                translatePair(
                    text = enText,
                    srcLangId = tokenizer.engLatnId,
                    tgtLangId = tokenizer.hinDevaId,
                    maxNewTokens = maxNewTokens
                )
            } else {
                ""
            }
            TranslationOutputs(hiDeva = hiDeva, english = enText)
        } else {
            val hiDeva = translatePair(
                text = cleanInput,
                srcLangId = srcLangId,
                tgtLangId = tokenizer.hinDevaId,
                maxNewTokens = maxNewTokens
            )
            TranslationOutputs(hiDeva = hiDeva, english = "")
        }

        if (out.english.isNotEmpty() || out.hiDeva.isNotEmpty()) {
            translationCache[cacheKey] = out
        }
        return out
    }

    @Synchronized
    fun translatePair(
        text: String,
        srcLangId: Int,
        tgtLangId: Int,
        maxNewTokens: Int = 72,
        repetitionPenalty: Float = 1.15f
    ): String {
        val cleanInput = text.trim()
        if (cleanInput.isEmpty()) return ""

        val inputIds = tokenizer.encode(cleanInput, srcLangId)
        val encLen = inputIds.size.toLong()
        val attentionMask = LongArray(inputIds.size) { 1L }

        val encIdsTensor = OnnxTensor.createTensor(
            env,
            LongBuffer.wrap(inputIds),
            longArrayOf(1L, encLen)
        )
        val encMaskTensor = OnnxTensor.createTensor(
            env,
            LongBuffer.wrap(attentionMask),
            longArrayOf(1L, encLen)
        )

        var encHiddenTensor: OnnxTensor? = null
        try {
            val encResult = encoderSession.run(
                mapOf(
                    "input_ids" to encIdsTensor,
                    "attention_mask" to encMaskTensor
                )
            )
            encResult.use { res ->
                val outTensor = res[0] as OnnxTensor
                encHiddenTensor = OnnxKvCacheHelper.cloneFloatTensor(env, outTensor)
            }

            val hidden = encHiddenTensor ?: return ""
            val tokenCap = minOf(maxNewTokens, maxOf(16, cleanInput.length * 3 + 8))
            val generated = greedyDecode(
                encMaskTensor = encMaskTensor,
                encHiddenTensor = hidden,
                tgtLangId = tgtLangId.toLong(),
                maxNewTokens = tokenCap,
                repetitionPenalty = repetitionPenalty
            )
            val decoded = tokenizer.decode(generated).trim()
            return if (isMeaningfulTranslation(decoded)) decoded else ""
        } finally {
            encHiddenTensor?.close()
            encIdsTensor.close()
            encMaskTensor.close()
        }
    }

    private fun isMeaningfulTranslation(text: String): Boolean {
        return text.isNotEmpty() && text.any { it.isLetterOrDigit() }
    }

    private fun greedyDecode(
        encMaskTensor: OnnxTensor,
        encHiddenTensor: OnnxTensor,
        tgtLangId: Long,
        maxNewTokens: Int,
        repetitionPenalty: Float
    ): LongArray {
        val generatedIds = ArrayList<Long>(32)
        val eosId = tokenizer.eosId.toLong()

        // Initialize empty past_key_values for step 0: shape [1, 16, 0, 64]
        var kvTensors = OnnxKvCacheHelper.createEmptyKvTensors(env, NUM_LAYERS, NUM_HEADS, HEAD_DIM)
        var currentInputIds = longArrayOf(eosId, tgtLangId) // NLLB decoder start: [</s>, tgt_lang]
        var useCache = false
        var repeatCount = 0
        var prevToken = -1L

        try {
            for (step in 0 until maxNewTokens) {
                val decIdsTensor = OnnxTensor.createTensor(
                    env,
                    LongBuffer.wrap(currentInputIds),
                    longArrayOf(1L, currentInputIds.size.toLong())
                )
                val useCacheTensor = OnnxTensor.createTensor(
                    env,
                    booleanArrayOf(useCache)
                )

                val inputs = HashMap<String, OnnxTensor>(52)
                inputs["encoder_attention_mask"] = encMaskTensor
                inputs["input_ids"] = decIdsTensor
                inputs["encoder_hidden_states"] = encHiddenTensor
                inputs["use_cache_branch"] = useCacheTensor
                inputs.putAll(kvTensors)

                var nextKvTensors: Map<String, OnnxTensor>? = null
                var nextToken = eosId

                try {
                    decoderSession.run(inputs).use { result ->
                        val logitsTensor = result[0] as OnnxTensor
                        val blocked = OnnxKvCacheHelper.bannedByNoRepeat3Gram(generatedIds)
                        val (tok, buf) = OnnxKvCacheHelper.argmaxLastStep(
                            logitsTensor = logitsTensor,
                            scratch = logitScratch,
                            bannedIds = blocked,
                            extraBannedIds = null,
                            generatedIds = generatedIds,
                            repetitionPenalty = repetitionPenalty
                        )
                        logitScratch = buf
                        nextToken = tok

                        val cloned = HashMap<String, OnnxTensor>(NUM_LAYERS * 4)
                        var outIdx = 1
                        for (layer in 0 until NUM_LAYERS) {
                            cloned["past_key_values.$layer.decoder.key"] =
                                OnnxKvCacheHelper.cloneFloatTensor(env, result[outIdx++] as OnnxTensor)
                            cloned["past_key_values.$layer.decoder.value"] =
                                OnnxKvCacheHelper.cloneFloatTensor(env, result[outIdx++] as OnnxTensor)

                            val encKeyName = "past_key_values.$layer.encoder.key"
                            val encValName = "past_key_values.$layer.encoder.value"
                            if (!useCache) {
                                cloned[encKeyName] = OnnxKvCacheHelper.cloneFloatTensor(env, result[outIdx++] as OnnxTensor)
                                cloned[encValName] = OnnxKvCacheHelper.cloneFloatTensor(env, result[outIdx++] as OnnxTensor)
                            } else {
                                outIdx += 2
                                cloned[encKeyName] = kvTensors.getValue(encKeyName)
                                cloned[encValName] = kvTensors.getValue(encValName)
                            }
                        }
                        nextKvTensors = cloned
                    }
                } finally {
                    decIdsTensor.close()
                    useCacheTensor.close()
                }

                OnnxKvCacheHelper.closeOldKvTensors(kvTensors, keepEncoderKv = useCache)
                kvTensors = nextKvTensors ?: emptyMap()
                useCache = true

                if (nextToken == eosId) break
                generatedIds.add(nextToken)

                if (nextToken == prevToken) {
                    repeatCount++
                    if (repeatCount >= 3) break
                } else {
                    repeatCount = 0
                    prevToken = nextToken
                }

                currentInputIds = longArrayOf(nextToken)
            }
        } finally {
            OnnxKvCacheHelper.closeOldKvTensors(kvTensors, keepEncoderKv = false)
        }

        return generatedIds.toLongArray()
    }

    override fun close() {
        encoderSession.close()
        decoderSession.close()
    }

    companion object {
        private const val NUM_LAYERS = 12
        private const val NUM_HEADS = 16
        private const val HEAD_DIM = 64

        // Pair(nllbCode, usePivotEn)
        private val ROUTE_BY_TAG = mapOf(
            "<|zh|>" to ("zho_Hans" to false),
            "<|yue|>" to ("yue_Hant" to false),
            "<|bo|>" to ("bod_Tibt" to true),
            "<|my|>" to ("mya_Mymr" to false),
            "<|as|>" to ("asm_Beng" to true),
            "<|ne|>" to ("npi_Deva" to true)
        )
    }
}
