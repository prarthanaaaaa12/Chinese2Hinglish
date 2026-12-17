package com.offline.zhhitranslator.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sqrt

/**
 * Streaming GTCRN (~523 KB ONNX) neural noise canceller with pre-allocated reusable buffers
 * and single-thread SIMD execution to avoid JNI/thread-pool overhead on mobile CPU.
 */
class GtcrnDenoiser(
    private val env: OrtEnvironment,
    modelFile: File
) : AutoCloseable {

    private val session: OrtSession
    private val sqrtHannPeriodic = FloatArray(N_FFT) { i ->
        sqrt(0.5 * (1.0 - cos(2.0 * PI * i / N_FFT))).toFloat()
    }
    private val lock = Any()

    // Reusable direct buffers to avoid 500+ ByteBuffer allocations per utterance
    private val convBuf = ByteBuffer.allocateDirect(CONV_CACHE_SIZE * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val traBuf = ByteBuffer.allocateDirect(TRA_CACHE_SIZE * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val interBuf = ByteBuffer.allocateDirect(INTER_CACHE_SIZE * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val mixBufDirect = ByteBuffer.allocateDirect(N_BINS * 2 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val convScratch = FloatArray(CONV_CACHE_SIZE)
    private val traScratch = FloatArray(TRA_CACHE_SIZE)
    private val interScratch = FloatArray(INTER_CACHE_SIZE)

    init {
        val opts = OnnxKvCacheHelper.createSessionOptions(threads = 1, enableXnnpack = true)
        session = env.createSession(modelFile.absolutePath, opts)
        opts.close()
    }

    /**
     * Enhances a 16 kHz mono speech segment in a new FloatArray without modifying input.
     */
    fun enhance(audio16k: FloatArray): FloatArray {
        if (audio16k.size < N_FFT) return audio16k

        val padded = FloatArray(audio16k.size + HOP_LENGTH)
        audio16k.copyInto(padded, 0, 0, audio16k.size)
        val out = FloatArray(padded.size)

        val real = FloatArray(N_FFT)
        val imag = FloatArray(N_FFT)

        return synchronized(lock) {
            convScratch.fill(0f)
            traScratch.fill(0f)
            interScratch.fill(0f)

            var start = 0
            while (start + N_FFT <= padded.size) {
                for (i in 0 until N_FFT) {
                    real[i] = padded[start + i] * sqrtHannPeriodic[i]
                    imag[i] = 0f
                }
                AudioNoiseFilter.fftInPlace(real, imag)

                mixBufDirect.clear()
                for (k in 0 until N_BINS) {
                    mixBufDirect.put(real[k])
                    mixBufDirect.put(imag[k])
                }
                mixBufDirect.flip()

                convBuf.clear(); convBuf.put(convScratch); convBuf.flip()
                traBuf.clear(); traBuf.put(traScratch); traBuf.flip()
                interBuf.clear(); interBuf.put(interScratch); interBuf.flip()

                val mixTensor = OnnxTensor.createTensor(env, mixBufDirect, MIX_SHAPE)
                val convTensor = OnnxTensor.createTensor(env, convBuf, CONV_CACHE_SHAPE)
                val traTensor = OnnxTensor.createTensor(env, traBuf, TRA_CACHE_SHAPE)
                val interTensor = OnnxTensor.createTensor(env, interBuf, INTER_CACHE_SHAPE)

                try {
                    session.run(
                        mapOf(
                            "mix" to mixTensor,
                            "conv_cache" to convTensor,
                            "tra_cache" to traTensor,
                            "inter_cache" to interTensor
                        )
                    ).use { res ->
                        val enhBuf = (res[0] as OnnxTensor).floatBuffer
                        for (k in 0 until N_BINS) {
                            real[k] = enhBuf.get(k * 2)
                            imag[k] = enhBuf.get(k * 2 + 1)
                        }
                        (res[1] as OnnxTensor).floatBuffer.get(convScratch)
                        (res[2] as OnnxTensor).floatBuffer.get(traScratch)
                        (res[3] as OnnxTensor).floatBuffer.get(interScratch)
                    }
                } finally {
                    mixTensor.close()
                    convTensor.close()
                    traTensor.close()
                    interTensor.close()
                }

                AudioNoiseFilter.ifftFromHalfSpectrum(real, imag)
                for (i in 0 until N_FFT) {
                    out[start + i] += real[i] * sqrtHannPeriodic[i]
                }
                start += HOP_LENGTH
            }
            out.copyOf(audio16k.size)
        }
    }

    override fun close() {
        synchronized(lock) {
            session.close()
        }
    }

    companion object {
        private const val N_FFT = 512
        private const val HOP_LENGTH = 256
        private const val N_BINS = N_FFT / 2 + 1 // 257

        private val MIX_SHAPE = longArrayOf(1L, 257L, 1L, 2L)
        private val CONV_CACHE_SHAPE = longArrayOf(2L, 1L, 16L, 16L, 33L)
        private val TRA_CACHE_SHAPE = longArrayOf(2L, 3L, 1L, 1L, 16L)
        private val INTER_CACHE_SHAPE = longArrayOf(2L, 1L, 33L, 16L)

        private const val CONV_CACHE_SIZE = 2 * 1 * 16 * 16 * 33
        private const val TRA_CACHE_SIZE = 2 * 3 * 1 * 1 * 16
        private const val INTER_CACHE_SIZE = 2 * 1 * 33 * 16
    }
}
