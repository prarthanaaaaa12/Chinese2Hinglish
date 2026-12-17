package com.offline.zhhitranslator.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer

/**
 * Silero VAD v5 ONNX runner for 16 kHz mono 512-sample frames (32 ms).
 * Model inputs:
 *   - input: float32 [1, 576] (64 context samples + 512 chunk samples)
 *   - state: float32 [2, 1, 128]
 *   - sr: int64 scalar (16000)
 * Outputs:
 *   - output: float32 [1, 1]
 *   - stateN: float32 [2, 1, 128]
 */
class SileroVadEngine(
    private val env: OrtEnvironment,
    modelFile: File
) : AutoCloseable {

    private val session: OrtSession
    private var state = FloatArray(STATE_SIZE)
    private var context = FloatArray(CONTEXT_SIZE)
    private val inputBuffer = FloatArray(CONTEXT_SIZE + CHUNK_SIZE)

    init {
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(1)
            setInterOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(modelFile.absolutePath, opts)
    }

    fun reset() {
        state.fill(0f)
        context.fill(0f)
    }

    fun predictSpeechProb(chunk512: FloatArray): Float {
        require(chunk512.size == CHUNK_SIZE) {
            "Expected $CHUNK_SIZE samples for 16kHz Silero VAD v5, got ${chunk512.size}"
        }
        System.arraycopy(context, 0, inputBuffer, 0, CONTEXT_SIZE)
        System.arraycopy(chunk512, 0, inputBuffer, CONTEXT_SIZE, CHUNK_SIZE)

        val inputTensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(inputBuffer),
            longArrayOf(1L, inputBuffer.size.toLong())
        )
        val stateTensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(state),
            longArrayOf(2L, 1L, 128L)
        )
        val srTensor = OnnxTensor.createTensor(
            env,
            LongBuffer.wrap(longArrayOf(SAMPLE_RATE)),
            longArrayOf()
        )

        try {
            val inputs = mapOf(
                "input" to inputTensor,
                "state" to stateTensor,
                "sr" to srTensor
            )
            session.run(inputs).use { result ->
                @Suppress("UNCHECKED_CAST")
                val probOut = result[0].value as Array<FloatArray>
                @Suppress("UNCHECKED_CAST")
                val nextState = result[1].value as Array<Array<FloatArray>>

                var idx = 0
                for (i in 0 until 2) {
                    val row = nextState[i][0]
                    System.arraycopy(row, 0, state, idx, 128)
                    idx += 128
                }
                System.arraycopy(chunk512, CHUNK_SIZE - CONTEXT_SIZE, context, 0, CONTEXT_SIZE)
                return probOut[0][0]
            }
        } finally {
            inputTensor.close()
            stateTensor.close()
            srTensor.close()
        }
    }

    override fun close() {
        session.close()
    }

    companion object {
        const val SAMPLE_RATE = 16000L
        const val CHUNK_SIZE = 512
        private const val CONTEXT_SIZE = 64
        private const val STATE_SIZE = 2 * 1 * 128
    }
}
