package com.offline.zhhitranslator.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * Shared ONNX session configuration, merged-decoder KV-cache, and greedy sampling utilities
 * used across Whisper, Marian, NLLB, SenseVoice, and VoxLingua engines.
 */
internal object OnnxKvCacheHelper {

    fun createSessionOptions(
        threads: Int = Runtime.getRuntime().availableProcessors().coerceIn(2, 4),
        enableXnnpack: Boolean = true
    ): OrtSession.SessionOptions {
        return OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads)
            setInterOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            if (enableXnnpack) {
                runCatching {
                    addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
                }
            }
        }
    }

    fun createEmptyKvTensors(
        env: OrtEnvironment,
        numLayers: Int,
        numHeads: Int,
        headDim: Int
    ): Map<String, OnnxTensor> {
        val map = HashMap<String, OnnxTensor>(numLayers * 4)
        val emptyShape = longArrayOf(1L, numHeads.toLong(), 0L, headDim.toLong())
        for (layer in 0 until numLayers) {
            map["past_key_values.$layer.decoder.key"] =
                OnnxTensor.createTensor(env, FloatBuffer.allocate(0), emptyShape)
            map["past_key_values.$layer.decoder.value"] =
                OnnxTensor.createTensor(env, FloatBuffer.allocate(0), emptyShape)
            map["past_key_values.$layer.encoder.key"] =
                OnnxTensor.createTensor(env, FloatBuffer.allocate(0), emptyShape)
            map["past_key_values.$layer.encoder.value"] =
                OnnxTensor.createTensor(env, FloatBuffer.allocate(0), emptyShape)
        }
        return map
    }

    fun cloneFloatTensor(env: OrtEnvironment, src: OnnxTensor): OnnxTensor {
        val shape = src.info.shape
        val srcBuf = src.floatBuffer
        val count = srcBuf.remaining()
        val copy = ByteBuffer.allocateDirect(count * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
        copy.put(srcBuf)
        copy.flip()
        return OnnxTensor.createTensor(env, copy, shape)
    }

    fun closeOldKvTensors(
        map: Map<String, OnnxTensor>,
        keepEncoderKv: Boolean
    ) {
        for ((name, tensor) in map) {
            if (keepEncoderKv && name.contains(".encoder.")) continue
            try {
                tensor.close()
            } catch (_: Exception) {
            }
        }
    }

    fun bannedByNoRepeatNgram(generated: List<Long>, ngramSize: Int = 3): Set<Int> {
        if (ngramSize < 2 || generated.size < ngramSize - 1) return emptySet()
        val prefixLen = ngramSize - 1
        val tailStart = generated.size - prefixLen
        val banned = HashSet<Int>(4)
        for (i in 0 until tailStart) {
            var match = true
            for (k in 0 until prefixLen) {
                if (generated[i + k] != generated[tailStart + k]) {
                    match = false
                    break
                }
            }
            if (match) {
                banned.add(generated[i + prefixLen].toInt())
            }
        }
        return banned
    }

    fun bannedByNoRepeat3Gram(generated: List<Long>): Set<Int> =
        bannedByNoRepeatNgram(generated, ngramSize = 3)

    fun argmaxLastStep(
        logitsTensor: OnnxTensor,
        scratch: FloatArray?,
        bannedIds: Set<Int>,
        extraBannedIds: IntArray?,
        generatedIds: List<Long>,
        repetitionPenalty: Float
    ): Pair<Long, FloatArray> {
        val shape = logitsTensor.info.shape // [1, dec_len, vocab_size]
        val seqLen = shape[1].toInt()
        val vocabSize = shape[2].toInt()
        val buf = logitsTensor.floatBuffer
        val offset = (seqLen - 1) * vocabSize
        buf.position(offset)

        val logits = if (scratch != null && scratch.size == vocabSize) scratch else FloatArray(vocabSize)
        buf.get(logits, 0, vocabSize)

        if (repetitionPenalty > 1.0f && generatedIds.isNotEmpty()) {
            val seen = HashSet<Int>(generatedIds.size)
            for (rawId in generatedIds) {
                val id = rawId.toInt()
                if (id in 0 until vocabSize && seen.add(id)) {
                    val v = logits[id]
                    logits[id] = if (v > 0f) v / repetitionPenalty else v * repetitionPenalty
                }
            }
        }
        for (bannedId in bannedIds) {
            if (bannedId in 0 until vocabSize) {
                logits[bannedId] = Float.NEGATIVE_INFINITY
            }
        }
        if (extraBannedIds != null) {
            for (bannedId in extraBannedIds) {
                if (bannedId in 0 until vocabSize) {
                    logits[bannedId] = Float.NEGATIVE_INFINITY
                }
            }
        }

        var bestId = 0
        var bestVal = Float.NEGATIVE_INFINITY
        for (i in 0 until vocabSize) {
            val v = logits[i]
            if (v > bestVal) {
                bestVal = v
                bestId = i
            }
        }
        return bestId.toLong() to logits
    }
}
