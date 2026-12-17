package com.offline.zhhitranslator.ml

import java.io.BufferedReader
import java.io.File
import java.io.FileInputStream
import java.io.InputStreamReader
import java.nio.charset.StandardCharsets
import java.text.Normalizer

/**
 * Pure-Kotlin HuggingFace SentencePiece-BPE tokenizer for NLLB-200 (`tokenizer.json`).
 * Uses a zero-Android-stub streaming JSON reader + compact primitive open-addressing merge
 * table so it works identically in both Android runtime and JVM unit tests.
 */
class NllbTokenizer(tokenizerFile: File) {

    private val vocab = HashMap<String, Int>(65536)
    private val idToToken: Array<String?>
    private val mergeRanks = LongIntOpenHashMap(1 shl 18) // 262k slots (~3 MB)
    private val specialIds = HashSet<Int>(256)

    val bosId: Int
    val padId: Int
    val eosId: Int
    val unkId: Int
    val zhoHansId: Int
    val yueHantId: Int
    val hinDevaId: Int
    val engLatnId: Int

    init {
        var maxId = 4
        val addedSpecials = ArrayList<Pair<String, Int>>(64)

        BufferedReader(
            InputStreamReader(FileInputStream(tokenizerFile), StandardCharsets.UTF_8),
            128 * 1024
        ).use { br ->
            val jr = FastJsonScanner(br)
            jr.expect('{')
            while (jr.hasNextInObject()) {
                when (jr.readString()) {
                    "added_tokens" -> {
                        jr.expectColon()
                        jr.expect('[')
                        while (jr.hasNextInArray()) {
                            var content: String? = null
                            var id = -1
                            var special = false
                            jr.expect('{')
                            while (jr.hasNextInObject()) {
                                val k = jr.readString()
                                jr.expectColon()
                                when (k) {
                                    "id" -> id = jr.readInt()
                                    "content" -> content = jr.readString()
                                    "special" -> special = jr.readBoolean()
                                    else -> jr.skipValue()
                                }
                            }
                            if (content != null && id >= 0) {
                                addedSpecials.add(content to id)
                                if (special || id <= 3 || content.contains("_")) {
                                    specialIds.add(id)
                                }
                                if (id > maxId) maxId = id
                            }
                        }
                    }
                    "model" -> {
                        jr.expectColon()
                        jr.expect('{')
                        while (jr.hasNextInObject()) {
                            val k = jr.readString()
                            jr.expectColon()
                            when (k) {
                                "vocab" -> {
                                    jr.expect('{')
                                    while (jr.hasNextInObject()) {
                                        val token = jr.readString()
                                        jr.expectColon()
                                        val id = jr.readInt()
                                        vocab[token] = id
                                        if (id > maxId) maxId = id
                                    }
                                }
                                "merges" -> {
                                    jr.expect('[')
                                    var rank = 0
                                    while (jr.hasNextInArray()) {
                                        val a: String
                                        val b: String
                                        if (jr.peekChar() == '[') {
                                            jr.expect('[')
                                            a = jr.readString()
                                            jr.hasNextInArray()
                                            b = jr.readString()
                                            while (jr.hasNextInArray()) jr.skipValue()
                                        } else {
                                            val pairStr = jr.readString()
                                            val sp = pairStr.indexOf(' ')
                                            if (sp <= 0) {
                                                rank++
                                                continue
                                            }
                                            a = pairStr.substring(0, sp)
                                            b = pairStr.substring(sp + 1)
                                        }
                                        val idA = vocab[a]
                                        val idB = vocab[b]
                                        if (idA != null && idB != null) {
                                            mergeRanks.put(packPair(idA, idB), rank)
                                        }
                                        rank++
                                    }
                                }
                                else -> jr.skipValue()
                            }
                        }
                    }
                    else -> {
                        jr.expectColon()
                        jr.skipValue()
                    }
                }
            }
        }

        for ((tok, id) in addedSpecials) {
            vocab.putIfAbsent(tok, id)
        }

        idToToken = arrayOfNulls(maxId + 1)
        for ((tok, id) in vocab) {
            if (id in idToToken.indices) {
                idToToken[id] = tok
            }
        }
        for ((tok, id) in addedSpecials) {
            if (id in idToToken.indices) {
                idToToken[id] = tok
            }
        }

        bosId = vocab["<s>"] ?: 0
        padId = vocab["<pad>"] ?: 1
        eosId = vocab["</s>"] ?: 2
        unkId = vocab["<unk>"] ?: 3
        zhoHansId = vocab["zho_Hans"] ?: 256200
        yueHantId = vocab["yue_Hant"] ?: zhoHansId
        hinDevaId = vocab["hin_Deva"] ?: 256068
        engLatnId = vocab["eng_Latn"] ?: 256047
    }

    fun langIdFor(nllbCode: String): Int = vocab[nllbCode] ?: zhoHansId

    fun encode(text: String, srcLangId: Int = zhoHansId): LongArray {
        val normalized = Normalizer.normalize(text, Normalizer.Form.NFKC)
            .replace(MULTI_SPACE, " ")
            .trim()
        if (normalized.isEmpty()) {
            return longArrayOf(srcLangId.toLong(), eosId.toLong())
        }

        // Metaspace pre-tokenizer: add_prefix_space=true, replacement='▁'
        val metaspace = "▁" + normalized.replace(' ', '▁')
        val chunks = splitMetaspace(metaspace)

        val outIds = ArrayList<Long>(chunks.size * 2 + 2)
        outIds.add(srcLangId.toLong())

        for (chunk in chunks) {
            bpeEncodeChunk(chunk, outIds)
        }

        outIds.add(eosId.toLong())
        return outIds.toLongArray()
    }

    fun decode(tokenIds: LongArray): String {
        val sb = StringBuilder()
        for (rawId in tokenIds) {
            val id = rawId.toInt()
            if (id in specialIds || id < 0 || id >= idToToken.size) continue
            val tok = idToToken[id] ?: continue
            sb.append(tok)
        }
        return sb.toString()
            .replace('▁', ' ')
            .replace(MULTI_SPACE, " ")
            .trim()
    }

    private fun splitMetaspace(s: String): List<String> {
        val result = ArrayList<String>()
        var start = 0
        for (i in 1 until s.length) {
            if (s[i] == '▁') {
                result.add(s.substring(start, i))
                start = i
            }
        }
        if (start < s.length) {
            result.add(s.substring(start))
        }
        return result
    }

    private fun bpeEncodeChunk(chunk: String, outIds: MutableList<Long>) {
        // Direct whole-chunk vocab shortcut
        vocab[chunk]?.let {
            outIds.add(it.toLong())
            return
        }

        val pieces = ArrayList<String>(chunk.length)
        var i = 0
        while (i < chunk.length) {
            val cp = chunk.codePointAt(i)
            val charCount = Character.charCount(cp)
            pieces.add(chunk.substring(i, i + charCount))
            i += charCount
        }
        if (pieces.size == 1) {
            outIds.add((vocab[pieces[0]] ?: unkId).toLong())
            return
        }

        while (pieces.size > 1) {
            var bestRank = Int.MAX_VALUE
            var bestIdx = -1
            for (idx in 0 until pieces.size - 1) {
                val idA = vocab[pieces[idx]] ?: continue
                val idB = vocab[pieces[idx + 1]] ?: continue
                val rank = mergeRanks.get(packPair(idA, idB))
                if (rank in 0 until bestRank) {
                    bestRank = rank
                    bestIdx = idx
                }
            }
            if (bestIdx < 0) break

            val merged = pieces[bestIdx] + pieces[bestIdx + 1]
            pieces[bestIdx] = merged
            pieces.removeAt(bestIdx + 1)
        }

        for (piece in pieces) {
            outIds.add((vocab[piece] ?: unkId).toLong())
        }
    }

    private fun packPair(a: Int, b: Int): Long {
        return (a.toLong() shl 20) or (b.toLong() and 0xFFFFFL)
    }

    private class LongIntOpenHashMap(capacityPowerOfTwo: Int) {
        private val mask = capacityPowerOfTwo - 1
        private val keys = LongArray(capacityPowerOfTwo) { EMPTY_KEY }
        private val values = IntArray(capacityPowerOfTwo)

        fun put(key: Long, value: Int) {
            var idx = mix64(key) and mask
            while (true) {
                val existing = keys[idx]
                if (existing == EMPTY_KEY || existing == key) {
                    keys[idx] = key
                    values[idx] = value
                    return
                }
                idx = (idx + 1) and mask
            }
        }

        fun get(key: Long): Int {
            var idx = mix64(key) and mask
            while (true) {
                val existing = keys[idx]
                if (existing == key) return values[idx]
                if (existing == EMPTY_KEY) return -1
                idx = (idx + 1) and mask
            }
        }

        private fun mix64(k: Long): Int {
            var x = k xor (k ushr 33)
            x *= -0xae502812aa7333L
            x = x xor (x ushr 33)
            return x.toInt()
        }

        companion object {
            private const val EMPTY_KEY = -1L
        }
    }

    private class FastJsonScanner(private val br: BufferedReader) {
        private var pushed: Int = -2

        private fun nextChar(): Int {
            if (pushed != -2) {
                val c = pushed
                pushed = -2
                return c
            }
            return br.read()
        }

        private fun unread(c: Int) {
            pushed = c
        }

        fun peekChar(): Char {
            while (true) {
                val c = nextChar()
                if (c < 0) return '\u0000'
                if (!c.toChar().isWhitespace()) {
                    unread(c)
                    return c.toChar()
                }
            }
        }

        fun expect(expected: Char) {
            while (true) {
                val c = nextChar()
                if (c < 0) throw IllegalStateException("Unexpected EOF expecting $expected")
                val ch = c.toChar()
                if (ch.isWhitespace()) continue
                if (ch != expected) throw IllegalStateException("Expected '$expected' got '$ch'")
                return
            }
        }

        fun expectColon() = expect(':')

        fun hasNextInObject(): Boolean {
            val c = peekChar()
            if (c == '}') {
                nextChar()
                return false
            }
            if (c == ',') {
                nextChar()
            }
            return peekChar() != '}' || run { nextChar(); false }
        }

        fun hasNextInArray(): Boolean {
            val c = peekChar()
            if (c == ']') {
                nextChar()
                return false
            }
            if (c == ',') {
                nextChar()
            }
            return peekChar() != ']' || run { nextChar(); false }
        }

        fun readString(): String {
            expect('"')
            val sb = StringBuilder()
            while (true) {
                val c = nextChar()
                if (c < 0) break
                val ch = c.toChar()
                if (ch == '"') break
                if (ch == '\\') {
                    val e = nextChar().toChar()
                    when (e) {
                        '"' -> sb.append('"')
                        '\\' -> sb.append('\\')
                        '/' -> sb.append('/')
                        'b' -> sb.append('\b')
                        'f' -> sb.append('\u000C')
                        'n' -> sb.append('\n')
                        'r' -> sb.append('\r')
                        't' -> sb.append('\t')
                        'u' -> {
                            val hex = CharArray(4) { nextChar().toChar() }
                            String(hex).toIntOrNull(16)?.let { sb.append(it.toChar()) }
                        }
                        else -> sb.append(e)
                    }
                } else {
                    sb.append(ch)
                }
            }
            return sb.toString()
        }

        fun readInt(): Int {
            val c = peekChar()
            val sb = StringBuilder()
            if (c == '-') {
                sb.append(nextChar().toChar())
            }
            while (true) {
                val chInt = nextChar()
                if (chInt < 0) break
                val ch = chInt.toChar()
                if (ch in '0'..'9') {
                    sb.append(ch)
                } else {
                    unread(chInt)
                    break
                }
            }
            return sb.toString().toInt()
        }

        fun readBoolean(): Boolean {
            val c = peekChar()
            return if (c == 't') {
                repeat(4) { nextChar() }
                true
            } else {
                repeat(5) { nextChar() }
                false
            }
        }

        fun skipValue() {
            when (peekChar()) {
                '"' -> readString()
                '{' -> {
                    expect('{')
                    var depth = 1
                    while (depth > 0) {
                        val chInt = nextChar()
                        if (chInt < 0) break
                        val ch = chInt.toChar()
                        if (ch == '"') {
                            unread(chInt)
                            readString()
                        } else if (ch == '{') {
                            depth++
                        } else if (ch == '}') {
                            depth--
                        }
                    }
                }
                '[' -> {
                    expect('[')
                    var depth = 1
                    while (depth > 0) {
                        val chInt = nextChar()
                        if (chInt < 0) break
                        val ch = chInt.toChar()
                        if (ch == '"') {
                            unread(chInt)
                            readString()
                        } else if (ch == '[') {
                            depth++
                        } else if (ch == ']') {
                            depth--
                        }
                    }
                }
                else -> {
                    while (true) {
                        val chInt = nextChar()
                        if (chInt < 0) break
                        val ch = chInt.toChar()
                        if (ch == ',' || ch == '}' || ch == ']' || ch.isWhitespace()) {
                            unread(chInt)
                            break
                        }
                    }
                }
            }
        }
    }

    companion object {
        private val MULTI_SPACE = Regex("\\s{2,}")
    }
}
