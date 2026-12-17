package com.offline.zhhitranslator.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.LongBuffer
import java.text.Normalizer

/**
 * Ultra-fast (~100-200 ms on phone CPU) INT8 ONNX MarianMT translator (6 enc + 6 dec layers, ~78M params)
 * fine-tuned on Mandarin, Cantonese, and border-domain Chinese -> English.
 */
class MarianTranslatorEngine(
    private val env: OrtEnvironment,
    encoderFile: File,
    decoderFile: File,
    vocabFile: File
) : AutoCloseable {

    internal class MarianTokenizer(vocabFile: File) {
        val eosId: Int
        val padId: Int
        val unkId: Int
        val decoderStartId: Int
        private val pieceMap = HashMap<String, Pair<Float, Int>>(40000)
        private val idToPiece: Array<String>
        private val maxPieceLen: Int

        init {
            val parsed = parseMarianVocabJson(vocabFile.readText(Charsets.UTF_8))
            eosId = parsed.eosId
            padId = parsed.padId
            unkId = parsed.unkId
            decoderStartId = parsed.decoderStartId
            idToPiece = parsed.idToPiece
            var maxL = 1
            for (entry in parsed.spPieces) {
                pieceMap[entry.piece] = entry.score to entry.modelId
                if (entry.piece.length > maxL) maxL = entry.piece.length
            }
            maxPieceLen = maxL
        }

        fun encode(rawText: String): LongArray {
            val cleaned = Normalizer.normalize(rawText, Normalizer.Form.NFKC)
                .replace(MULTI_SPACE, " ")
                .trim()
            if (cleaned.isEmpty()) return longArrayOf(eosId.toLong())

            val norm = "\u2581" + cleaned.replace(' ', '\u2581')
            val n = norm.length
            val bestScore = FloatArray(n + 1) { Float.NEGATIVE_INFINITY }
            val backIdx = IntArray(n + 1) { -1 }
            val backId = IntArray(n + 1) { unkId }
            bestScore[0] = 0f

            for (i in 0 until n) {
                if (bestScore[i] == Float.NEGATIVE_INFINITY) continue
                val limit = minOf(n, i + maxPieceLen)
                var matchedAny = false
                for (j in i + 1..limit) {
                    val sub = norm.substring(i, j)
                    val hit = pieceMap[sub]
                    if (hit != null) {
                        matchedAny = true
                        val cand = bestScore[i] + hit.first
                        if (cand > bestScore[j]) {
                            bestScore[j] = cand
                            backIdx[j] = i
                            backId[j] = hit.second
                        }
                    }
                }
                if (!matchedAny) {
                    val cand = bestScore[i] - 100f
                    if (cand > bestScore[i + 1]) {
                        bestScore[i + 1] = cand
                        backIdx[i + 1] = i
                        backId[i + 1] = unkId
                    }
                }
            }

            val reversed = ArrayList<Long>(32)
            var pos = n
            while (pos > 0) {
                reversed.add(backId[pos].toLong())
                val prev = backIdx[pos]
                if (prev < 0) break
                pos = prev
            }
            reversed.reverse()
            reversed.add(eosId.toLong())
            return reversed.toLongArray()
        }

        fun decode(ids: LongArray): String {
            if (ids.isEmpty()) return ""
            val sb = StringBuilder(ids.size * 4)
            for (raw in ids) {
                val id = raw.toInt()
                if (id == eosId || id == padId || id == unkId || id == decoderStartId) continue
                if (id in idToPiece.indices) {
                    val p = idToPiece[id]
                    if (p == "<s>" || p == "</s>" || p == "<pad>" || p == "<unk>") continue
                    sb.append(p)
                }
            }
            return sb.toString().replace('\u2581', ' ').replace(MULTI_SPACE, " ").trim()
        }
    }

    private val tokenizer = MarianTokenizer(vocabFile)
    private val encoderSession: OrtSession
    private val decoderSession: OrtSession
    private var logitScratch: FloatArray? = null
    private val cache = object : LinkedHashMap<String, String>(64, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, String>?): Boolean = size > 256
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

    @Synchronized
    fun translateZhToEn(zhText: String, maxNewTokens: Int = 56): String {
        val clean = zhText.trim()
        if (clean.isEmpty()) return ""
        cache[clean]?.let { return it }

        val inputIds = tokenizer.encode(clean)
        val encLen = inputIds.size.toLong()
        val mask = LongArray(inputIds.size) { 1L }

        val encIdsTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(inputIds), longArrayOf(1L, encLen))
        val encMaskTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(mask), longArrayOf(1L, encLen))
        var encHidden: OnnxTensor? = null

        try {
            encoderSession.run(mapOf("input_ids" to encIdsTensor, "attention_mask" to encMaskTensor)).use { res ->
                encHidden = OnnxKvCacheHelper.cloneFloatTensor(env, res[0] as OnnxTensor)
            }
            val hidden = encHidden ?: return ""
            val cap = minOf(maxNewTokens, maxOf(16, clean.length * 3 + 10))
            val outIds = greedyDecode(encMaskTensor, hidden, cap)
            val decoded = tokenizer.decode(outIds)
            if (decoded.isNotEmpty() && decoded.any { it.isLetterOrDigit() }) {
                cache[clean] = decoded
                return decoded
            }
            return ""
        } finally {
            encHidden?.close()
            encIdsTensor.close()
            encMaskTensor.close()
        }
    }

    private fun greedyDecode(
        encMaskTensor: OnnxTensor,
        encHiddenTensor: OnnxTensor,
        maxNewTokens: Int
    ): LongArray {
        val generatedIds = ArrayList<Long>(24)
        val eosId = tokenizer.eosId.toLong()
        var kvTensors = OnnxKvCacheHelper.createEmptyKvTensors(env, NUM_LAYERS, NUM_HEADS, HEAD_DIM)
        var currentInputIds = longArrayOf(tokenizer.decoderStartId.toLong())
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
                val useCacheTensor = OnnxTensor.createTensor(env, booleanArrayOf(useCache))

                val inputs = HashMap<String, OnnxTensor>(NUM_LAYERS * 4 + 4)
                inputs["encoder_attention_mask"] = encMaskTensor
                inputs["input_ids"] = decIdsTensor
                inputs["encoder_hidden_states"] = encHiddenTensor
                inputs["use_cache_branch"] = useCacheTensor
                inputs.putAll(kvTensors)

                var nextKv: Map<String, OnnxTensor>? = null
                var nextToken = eosId

                try {
                    decoderSession.run(inputs).use { res ->
                        val logitsTensor = res[0] as OnnxTensor
                        val blocked = OnnxKvCacheHelper.bannedByNoRepeat3Gram(generatedIds)
                        val (tok, buf) = OnnxKvCacheHelper.argmaxLastStep(
                            logitsTensor = logitsTensor,
                            scratch = logitScratch,
                            bannedIds = blocked,
                            extraBannedIds = null,
                            generatedIds = generatedIds,
                            repetitionPenalty = 1.12f
                        )
                        logitScratch = buf
                        nextToken = tok

                        val cloned = HashMap<String, OnnxTensor>(NUM_LAYERS * 4)
                        var outIdx = 1
                        for (layer in 0 until NUM_LAYERS) {
                            cloned["past_key_values.$layer.decoder.key"] =
                                OnnxKvCacheHelper.cloneFloatTensor(env, res[outIdx++] as OnnxTensor)
                            cloned["past_key_values.$layer.decoder.value"] =
                                OnnxKvCacheHelper.cloneFloatTensor(env, res[outIdx++] as OnnxTensor)
                            val encKey = "past_key_values.$layer.encoder.key"
                            val encVal = "past_key_values.$layer.encoder.value"
                            if (!useCache) {
                                cloned[encKey] = OnnxKvCacheHelper.cloneFloatTensor(env, res[outIdx++] as OnnxTensor)
                                cloned[encVal] = OnnxKvCacheHelper.cloneFloatTensor(env, res[outIdx++] as OnnxTensor)
                            } else {
                                outIdx += 2
                                cloned[encKey] = kvTensors.getValue(encKey)
                                cloned[encVal] = kvTensors.getValue(encVal)
                            }
                        }
                        nextKv = cloned
                    }
                } finally {
                    decIdsTensor.close()
                    useCacheTensor.close()
                }

                OnnxKvCacheHelper.closeOldKvTensors(kvTensors, keepEncoderKv = useCache)
                kvTensors = nextKv ?: emptyMap()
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

    internal data class SpPieceEntry(val piece: String, val score: Float, val modelId: Int)
    internal data class ParsedMarianVocab(
        val padId: Int,
        val eosId: Int,
        val unkId: Int,
        val decoderStartId: Int,
        val spPieces: List<SpPieceEntry>,
        val idToPiece: Array<String>
    )

    companion object {
        private const val NUM_LAYERS = 6
        private const val NUM_HEADS = 8
        private const val HEAD_DIM = 64
        private val MULTI_SPACE = Regex("\\s+")

        internal fun parseMarianVocabJson(json: String): ParsedMarianVocab {
            val len = json.length
            var i = 0
            var padId = 65000
            var eosId = 0
            var unkId = 1
            var decoderStartId = 65000
            val spPieces = ArrayList<SpPieceEntry>(32500)
            val idToPiece = ArrayList<String>(65010)

            fun skipWs() {
                while (i < len && json[i].isWhitespace()) i++
            }

            fun readStr(): String {
                i++ // skip '"'
                val sb = StringBuilder()
                while (i < len) {
                    val c = json[i++]
                    if (c == '"') break
                    if (c == '\\' && i < len) {
                        when (val e = json[i++]) {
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
                                    json.substring(i, i + 4).toIntOrNull(16)?.let { sb.append(it.toChar()) }
                                    i += 4
                                }
                            }
                            else -> sb.append(e)
                        }
                    } else {
                        sb.append(c)
                    }
                }
                return sb.toString()
            }

            fun readNum(): String {
                val start = i
                while (i < len && (json[i] in '0'..'9' || json[i] == '-' || json[i] == '.' || json[i] == 'e' || json[i] == 'E' || json[i] == '+')) i++
                return json.substring(start, i)
            }

            skipWs()
            if (i < len && json[i] == '{') i++
            while (i < len) {
                skipWs()
                if (i >= len || json[i] == '}') break
                if (json[i] == ',') { i++; continue }
                val key = readStr()
                skipWs()
                if (i < len && json[i] == ':') i++
                skipWs()
                when (key) {
                    "pad_id" -> padId = readNum().toInt()
                    "eos_id" -> eosId = readNum().toInt()
                    "unk_id" -> unkId = readNum().toInt()
                    "decoder_start_id" -> decoderStartId = readNum().toInt()
                    "sp_pieces" -> {
                        if (i < len && json[i] == '[') i++
                        while (i < len) {
                            skipWs()
                            if (i >= len || json[i] == ']') { i++; break }
                            if (json[i] == ',') { i++; continue }
                            if (json[i] == '[') i++
                            skipWs()
                            val p = readStr()
                            skipWs(); if (i < len && json[i] == ',') i++; skipWs()
                            val sc = readNum().toFloat()
                            skipWs(); if (i < len && json[i] == ',') i++; skipWs()
                            val mid = readNum().toInt()
                            skipWs(); if (i < len && json[i] == ']') i++
                            spPieces.add(SpPieceEntry(p, sc, mid))
                        }
                    }
                    "id_to_piece" -> {
                        if (i < len && json[i] == '[') i++
                        while (i < len) {
                            skipWs()
                            if (i >= len || json[i] == ']') { i++; break }
                            if (json[i] == ',') { i++; continue }
                            idToPiece.add(readStr())
                        }
                    }
                    else -> {
                        // skip unknown primitive/array
                        readNum()
                    }
                }
            }
            return ParsedMarianVocab(padId, eosId, unkId, decoderStartId, spPieces, idToPiece.toTypedArray())
        }
    }
}
