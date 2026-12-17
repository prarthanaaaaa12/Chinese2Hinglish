package com.offline.zhhitranslator.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer

/**
 * Parameterized INT8 ONNX Whisper engine (encoder + merged KV-cached decoder).
 * Reused cleanly for both:
 *  - OpenPecha Tibetan Whisper-Small (12 layers, 12 heads)
 *  - Whisper-Base Arunachal-border ASR (6 layers, 8 heads; my/as/ne)
 */
class WhisperOnnxEngine(
    private val env: OrtEnvironment,
    encoderFile: File,
    decoderFile: File,
    vocabFile: File,
    private val melExtractor: WhisperMelExtractor,
    private val numLayers: Int,
    private val numHeads: Int
) : AutoCloseable {

    private val encoderSession: OrtSession
    private val decoderSession: OrtSession
    private val idToToken: Array<String?>
    private val unicodeToByte: Map<Char, Byte> = buildUnicodeToByteMap()
    private val lock = Any()
    private var logitScratch: FloatArray? = null

    init {
        val opts = OnnxKvCacheHelper.createSessionOptions(
            threads = Runtime.getRuntime().availableProcessors().coerceIn(3, 6),
            enableXnnpack = true
        )
        encoderSession = env.createSession(encoderFile.absolutePath, opts)
        decoderSession = env.createSession(decoderFile.absolutePath, opts)
        opts.close()
        idToToken = parseVocabJson(vocabFile.readText(Charsets.UTF_8))
    }

    /**
     * Transcribes 16 kHz mono float audio using the specified Whisper prompt token sequence.
     */
    fun transcribe(
        audio16k: FloatArray,
        promptIds: LongArray,
        maxNewTokens: Int = 44,
        repetitionPenalty: Float = 1.0f
    ): String {
        if (audio16k.isEmpty()) return ""
        val mel = melExtractor.extract(audio16k)

        return synchronized(lock) {
            val melTensor = OnnxTensor.createTensor(
                env,
                FloatBuffer.wrap(mel),
                longArrayOf(1L, WhisperMelExtractor.N_MELS.toLong(), WhisperMelExtractor.N_FRAMES.toLong())
            )
            var encHiddenTensor: OnnxTensor? = null
            try {
                encoderSession.run(mapOf("input_features" to melTensor)).use { res ->
                    encHiddenTensor = OnnxKvCacheHelper.cloneFloatTensor(env, res[0] as OnnxTensor)
                }
                val hidden = encHiddenTensor ?: return@synchronized ""
                val tokenIds = greedyDecode(
                    encHiddenTensor = hidden,
                    promptIds = promptIds,
                    maxNewTokens = maxNewTokens,
                    repetitionPenalty = repetitionPenalty
                )
                decodeTokens(tokenIds).trim()
            } finally {
                encHiddenTensor?.close()
                melTensor.close()
            }
        }
    }

    private fun greedyDecode(
        encHiddenTensor: OnnxTensor,
        promptIds: LongArray,
        maxNewTokens: Int,
        repetitionPenalty: Float
    ): LongArray {
        val generatedIds = ArrayList<Long>(32)
        var kvTensors = OnnxKvCacheHelper.createEmptyKvTensors(env, numLayers, numHeads, HEAD_DIM)
        var currentInputIds = promptIds
        var useCache = false
        var prevToken = -1L
        var repeatCount = 0

        try {
            for (step in 0 until maxNewTokens) {
                val decIdsTensor = OnnxTensor.createTensor(
                    env,
                    LongBuffer.wrap(currentInputIds),
                    longArrayOf(1L, currentInputIds.size.toLong())
                )
                val useCacheTensor = OnnxTensor.createTensor(env, booleanArrayOf(useCache))

                val inputs = HashMap<String, OnnxTensor>(numLayers * 4 + 4)
                inputs["input_ids"] = decIdsTensor
                inputs["encoder_hidden_states"] = encHiddenTensor
                inputs["use_cache_branch"] = useCacheTensor
                inputs.putAll(kvTensors)

                var nextKvTensors: Map<String, OnnxTensor>? = null
                var nextToken = EOS_TOKEN_ID

                try {
                    decoderSession.run(inputs).use { result ->
                        val logitsTensor = result[0] as OnnxTensor
                        val blocked2Gram = OnnxKvCacheHelper.bannedByNoRepeatNgram(generatedIds, ngramSize = 2)
                        val extraBanned = if (step == 0) STEP0_SUPPRESS else TIMESTAMP_AND_EOT_CONTROL
                        val (tok, buf) = OnnxKvCacheHelper.argmaxLastStep(
                            logitsTensor = logitsTensor,
                            scratch = logitScratch,
                            bannedIds = blocked2Gram,
                            extraBannedIds = extraBanned,
                            generatedIds = generatedIds,
                            repetitionPenalty = repetitionPenalty
                        )
                        logitScratch = buf
                        nextToken = tok

                        val cloned = HashMap<String, OnnxTensor>(numLayers * 4)
                        var outIdx = 1
                        for (layer in 0 until numLayers) {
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

                if (nextToken == EOS_TOKEN_ID) break
                generatedIds.add(nextToken)

                if (nextToken == prevToken) {
                    repeatCount++
                    if (repeatCount >= 4) break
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

    internal fun decodeTokens(ids: LongArray): String {
        if (ids.isEmpty()) return ""
        val bytes = ArrayList<Byte>(ids.size * 3)
        for (rawId in ids) {
            val id = rawId.toInt()
            if (id < 0 || id >= SPECIAL_TOKEN_START) continue
            val tok = if (id < idToToken.size) idToToken[id] else null
            if (tok.isNullOrEmpty()) continue
            for (ch in tok) {
                val b = unicodeToByte[ch]
                if (b != null) {
                    bytes.add(b)
                } else {
                    val utf = ch.toString().toByteArray(Charsets.UTF_8)
                    for (ub in utf) bytes.add(ub)
                }
            }
        }
        return String(bytes.toByteArray(), Charsets.UTF_8)
    }

    override fun close() {
        synchronized(lock) {
            encoderSession.close()
            decoderSession.close()
        }
    }

    companion object {
        private const val HEAD_DIM = 64
        const val SOT_TOKEN_ID = 50258L
        const val TRANSCRIBE_TOKEN_ID = 50359L
        const val NO_TIMESTAMPS_TOKEN_ID = 50363L
        const val EOS_TOKEN_ID = 50257L
        private const val SPECIAL_TOKEN_START = 50257

        // OpenPecha Whisper-Small uses suppress_tokens=[]; suppress ONLY timestamp tokens 50364..51864
        // (NEVER block ASCII '/' or '_' which mark Wylie phrase endings /__)
        private val TIMESTAMP_AND_EOT_CONTROL = IntArray(51865 - 50364) { i -> 50364 + i }
        private val STEP0_SUPPRESS = intArrayOf(220, EOS_TOKEN_ID.toInt()) + TIMESTAMP_AND_EOT_CONTROL

        // Whisper prompt IDs verified against tokenizer & ONNX exports
        val PROMPT_BO_TIBETAN = longArrayOf(SOT_TOKEN_ID, TRANSCRIBE_TOKEN_ID, NO_TIMESTAMPS_TOKEN_ID)
        val PROMPT_MY_BURMESE = longArrayOf(SOT_TOKEN_ID, 50346L, TRANSCRIBE_TOKEN_ID, NO_TIMESTAMPS_TOKEN_ID)
        val PROMPT_AS_ASSAMESE = longArrayOf(SOT_TOKEN_ID, 50350L, TRANSCRIBE_TOKEN_ID, NO_TIMESTAMPS_TOKEN_ID)
        val PROMPT_NE_NEPALI = longArrayOf(SOT_TOKEN_ID, 50313L, TRANSCRIBE_TOKEN_ID, NO_TIMESTAMPS_TOKEN_ID)

        fun promptForBorderIso(iso: String): LongArray? = when (iso) {
            "my" -> PROMPT_MY_BURMESE
            "as" -> PROMPT_AS_ASSAMESE
            "ne" -> PROMPT_NE_NEPALI
            else -> null
        }

        internal fun buildUnicodeToByteMap(): Map<Char, Byte> {
            val map = HashMap<Char, Byte>(256)
            val direct = BooleanArray(256)
            for (b in 33..126) direct[b] = true
            for (b in 161..172) direct[b] = true
            for (b in 174..255) direct[b] = true

            var extra = 0
            for (b in 0..255) {
                val ch = if (direct[b]) {
                    b.toChar()
                } else {
                    val c = (256 + extra).toChar()
                    extra++
                    c
                }
                map[ch] = b.toByte()
            }
            return map
        }

        /**
         * Pure-Kotlin JSON object parser for Whisper vocab.json: { "token": id, ... }
         */
        internal fun parseVocabJson(json: String): Array<String?> {
            val len = json.length
            var i = 0
            val pairs = ArrayList<Pair<Int, String>>(51000)
            var maxId = -1

            fun skipWs() {
                while (i < len && json[i].isWhitespace()) i++
            }

            fun readJsonString(): String {
                // assumes json[i] == '"'
                i++
                val sb = StringBuilder()
                while (i < len) {
                    val c = json[i++]
                    if (c == '"') break
                    if (c == '\\' && i < len) {
                        when (val esc = json[i++]) {
                            '"' -> sb.append('"')
                            '\\' -> sb.append('\\')
                            '/' -> sb.append('/')
                            'b' -> sb.append('\b')
                            'f' -> sb.append('\u000C')
                            'n' -> sb.append('\n')
                            'r' -> sb.append('\r')
                            't' -> sb.append('\t')
                            'u' -> {
                                if (i + 4 <= len) {
                                    val hex = json.substring(i, i + 4)
                                    val code = hex.toIntOrNull(16)
                                    if (code != null) sb.append(code.toChar())
                                    i += 4
                                }
                            }
                            else -> sb.append(esc)
                        }
                    } else {
                        sb.append(c)
                    }
                }
                return sb.toString()
            }

            skipWs()
            if (i < len && json[i] == '{') i++
            while (i < len) {
                skipWs()
                if (i >= len || json[i] == '}') break
                if (json[i] == ',') {
                    i++
                    continue
                }
                if (json[i] != '"') {
                    i++
                    continue
                }
                val token = readJsonString()
                skipWs()
                if (i < len && json[i] == ':') i++
                skipWs()
                val numStart = i
                while (i < len && (json[i] in '0'..'9' || json[i] == '-')) i++
                val id = json.substring(numStart, i).toIntOrNull()
                if (id != null && id >= 0) {
                    pairs.add(id to token)
                    if (id > maxId) maxId = id
                }
            }
            val arr = arrayOfNulls<String>(maxId + 1)
            for ((id, tok) in pairs) {
                arr[id] = tok
            }
            return arr
        }
    }
}
