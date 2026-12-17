package com.offline.zhhitranslator.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.exp

data class LidResult(
    val topIso: String,
    val topProb: Float,
    val probsByIso: Map<String, Float>
)

/**
 * VoxLingua-107 ECAPA-TDNN spoken language identification engine (ONNX).
 * Used to route incoming speech cleanly across:
 *   - Tibetan ("bo") -> OpenPecha Whisper-Small + EWTS->Unicode
 *   - Arunachal border ("my", "as", "ne", or "bn" w/ "as" mass) -> Whisper-Base
 *   - Non-target major languages ("en", "hi", "ja", etc.) -> blocked early
 *   - Everything else -> SenseVoice (Chinese / Cantonese / regional dialects)
 */
class VoxLingua107Engine(
    private val env: OrtEnvironment,
    modelFile: File,
    langMapFile: File
) : AutoCloseable {

    private val session: OrtSession
    private val inputName: String
    private val outputName: String
    private val isoByIndex: Array<String>
    private val lock = Any()

    init {
        val opts = OnnxKvCacheHelper.createSessionOptions(
            threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4),
            enableXnnpack = true
        )
        session = env.createSession(modelFile.absolutePath, opts)
        opts.close()
        inputName = session.inputNames.firstOrNull() ?: "audio"
        outputName = session.outputNames.firstOrNull() ?: "logits"
        isoByIndex = parseLangMap(langMapFile.readText(Charsets.UTF_8))
    }

    /**
     * Identifies the spoken language of 16 kHz mono float PCM audio.
     * Pads clips shorter than 1.0 s to 1.0 s (16000 samples) and crops to at most 8.0 s.
     */
    fun identify(samples: FloatArray): LidResult {
        if (samples.isEmpty()) {
            return LidResult("unknown", 0f, emptyMap())
        }
        val capped = if (samples.size > MAX_SAMPLES) samples.copyOf(MAX_SAMPLES) else samples
        val inputSamples = if (capped.size < MIN_SAMPLES) FloatArray(MIN_SAMPLES).also {
            capped.copyInto(it, 0, 0, capped.size)
        } else {
            capped
        }

        val logits: FloatArray = synchronized(lock) {
            val shape = longArrayOf(1L, inputSamples.size.toLong())
            OnnxTensor.createTensor(env, FloatBuffer.wrap(inputSamples), shape).use { tensor ->
                session.run(mapOf(inputName to tensor), setOf(outputName)).use { result ->
                    @Suppress("UNCHECKED_CAST")
                    val raw = result[0].value as Array<FloatArray>
                    raw[0]
                }
            }
        }

        val probs = softmax(logits)
        val probsByIso = LinkedHashMap<String, Float>(probs.size)
        var bestIdx = 0
        var bestProb = -1f
        for (i in probs.indices) {
            val p = probs[i]
            val iso = if (i < isoByIndex.size) isoByIndex[i] else "idx_$i"
            probsByIso[iso] = p
            if (p > bestProb) {
                bestProb = p
                bestIdx = i
            }
        }
        val bestIso = if (bestIdx < isoByIndex.size) isoByIndex[bestIdx] else "unknown"
        return LidResult(
            topIso = bestIso,
            topProb = bestProb.coerceAtLeast(0f),
            probsByIso = probsByIso
        )
    }

    override fun close() {
        synchronized(lock) {
            session.close()
        }
    }

    companion object {
        private const val MIN_SAMPLES = 16000
        private const val MAX_SAMPLES = 16000 * 8

        /**
         * Pure-Kotlin parser for VoxLingua107 lang_map.json:
         * { "0": { "iso": "ab", "name": "Abkhazian" }, ... }
         */
        internal fun parseLangMap(jsonText: String): Array<String> {
            val entryRegex = Regex(""""(\d+)"\s*:\s*\{[^}]*"iso"\s*:\s*"([^"]+)"""")
            val entries = HashMap<Int, String>(128)
            var maxIdx = -1
            for (m in entryRegex.findAll(jsonText)) {
                val idx = m.groupValues[1].toIntOrNull() ?: continue
                val iso = m.groupValues[2]
                entries[idx] = iso
                if (idx > maxIdx) maxIdx = idx
            }
            if (maxIdx < 0) return emptyArray()
            return Array(maxIdx + 1) { idx -> entries[idx] ?: "idx_$idx" }
        }

        private fun softmax(logits: FloatArray): FloatArray {
            if (logits.isEmpty()) return FloatArray(0)
            var maxVal = Float.NEGATIVE_INFINITY
            for (v in logits) {
                if (v > maxVal) maxVal = v
            }
            val out = FloatArray(logits.size)
            var sum = 0.0
            for (i in logits.indices) {
                val e = exp((logits[i] - maxVal).toDouble())
                out[i] = e.toFloat()
                sum += e
            }
            if (sum > 0.0) {
                val inv = (1.0 / sum).toFloat()
                for (i in out.indices) {
                    out[i] *= inv
                }
            }
            return out
        }
    }
}
