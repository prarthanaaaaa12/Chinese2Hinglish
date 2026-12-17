package com.offline.zhhitranslator.ml

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.sin

/**
 * Exact HuggingFace Whisper log-Mel spectrogram extractor (80 x 3000):
 *  - n_fft = 400, hop_length = 160, chunk_samples = 480,000 (30 s @ 16 kHz)
 *  - Periodic Hann window, center reflect padding (200 samples), drops last frame (3001 -> 3000)
 *  - Uses Whisper's exact [80, 201] Slaney mel filterbank loaded from mel_filters.bin
 *  - Skips DFT on trailing zero-only frames for fast mobile inference (~15-30 ms per utterance)
 */
class WhisperMelExtractor(melFiltersFile: File) {

    private val melFilters = FloatArray(N_MELS * N_FREQ_BINS)
    private val cosWindowed = FloatArray(N_FREQ_BINS * N_FFT)
    private val sinWindowed = FloatArray(N_FREQ_BINS * N_FFT)

    init {
        val rawBytes = melFiltersFile.readBytes()
        require(rawBytes.size == N_MELS * N_FREQ_BINS * 4) {
            "Expected ${N_MELS * N_FREQ_BINS * 4} bytes in ${melFiltersFile.name}, got ${rawBytes.size}"
        }
        ByteBuffer.wrap(rawBytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(melFilters)

        val hann = DoubleArray(N_FFT)
        for (n in 0 until N_FFT) {
            // Periodic Hann of length N_FFT matches np.hanning(N_FFT + 1)[:-1]
            hann[n] = 0.5 * (1.0 - cos(2.0 * PI * n / N_FFT))
        }
        val baseAngle = 2.0 * PI / N_FFT
        for (k in 0 until N_FREQ_BINS) {
            val rowOff = k * N_FFT
            val freq = baseAngle * k
            for (n in 0 until N_FFT) {
                val angle = freq * n
                val w = hann[n]
                cosWindowed[rowOff + n] = (w * cos(angle)).toFloat()
                sinWindowed[rowOff + n] = (-w * sin(angle)).toFloat()
            }
        }
    }

    /**
     * Returns float32 [1, 80, 3000] flattened in row-major [mel * 3000 + frame] order.
     */
    fun extract(audio16k: FloatArray): FloatArray {
        val clippedLen = audio16k.size.coerceAtMost(N_SAMPLES)
        // Number of frames whose 400-sample reflect-padded window can overlap non-zero samples
        // Frame start in unpadded coords is (t * HOP - PAD). Non-zero if (t * HOP - PAD) < clippedLen.
        val activeFrames = if (clippedLen == 0) {
            0
        } else {
            ((clippedLen + PAD - 1) / HOP_LENGTH + 1).coerceAtMost(N_FRAMES)
        }

        val padded = FloatArray(N_FFT + N_SAMPLES) // 480_400; 0-filled beyond clippedLen
        if (clippedLen > 0) {
            // Center reflect padding on left [0..199] mirrors audio16k[200..1]
            for (i in 0 until PAD) {
                val src = PAD - i
                padded[i] = if (src < clippedLen) audio16k[src] else 0f
            }
            audio16k.copyInto(padded, destinationOffset = PAD, startIndex = 0, endIndex = clippedLen)
            if (clippedLen == N_SAMPLES) {
                // Right reflect padding when audio fills the entire 30 s buffer
                for (i in 0 until PAD) {
                    val src = N_SAMPLES - 2 - i
                    padded[PAD + N_SAMPLES + i] = audio16k[src]
                }
            }
        }

        val out = FloatArray(N_MELS * N_FRAMES)
        // Silence frames have power 0 -> clamped to MEL_FLOOR (1e-10) -> log10 = -10.0f
        out.fill(LOG_MEL_FLOOR)

        val power = FloatArray(N_FREQ_BINS)
        var maxLogMel = if (activeFrames < N_FRAMES) LOG_MEL_FLOOR else Float.NEGATIVE_INFINITY

        for (t in 0 until activeFrames) {
            val start = t * HOP_LENGTH
            for (k in 0 until N_FREQ_BINS) {
                val rowOff = k * N_FFT
                var re = 0.0
                var im = 0.0
                for (n in 0 until N_FFT) {
                    val x = padded[start + n].toDouble()
                    re += x * cosWindowed[rowOff + n]
                    im += x * sinWindowed[rowOff + n]
                }
                power[k] = (re * re + im * im).toFloat()
            }

            for (m in 0 until N_MELS) {
                val melRowOff = m * N_FREQ_BINS
                var acc = 0.0
                for (k in 0 until N_FREQ_BINS) {
                    acc += melFilters[melRowOff + k] * power[k]
                }
                val clamped = max(acc, MEL_FLOOR_D)
                val logVal = log10(clamped).toFloat()
                out[m * N_FRAMES + t] = logVal
                if (logVal > maxLogMel) maxLogMel = logVal
            }
        }

        if (maxLogMel == Float.NEGATIVE_INFINITY) maxLogMel = LOG_MEL_FLOOR
        val minAllowed = maxLogMel - 8.0f
        for (i in out.indices) {
            val clamped = if (out[i] < minAllowed) minAllowed else out[i]
            out[i] = (clamped + 4.0f) * 0.25f
        }
        return out
    }

    companion object {
        const val N_FFT = 400
        const val PAD = N_FFT / 2
        const val HOP_LENGTH = 160
        const val N_MELS = 80
        const val N_FREQ_BINS = N_FFT / 2 + 1 // 201
        const val N_FRAMES = 3000
        const val N_SAMPLES = 480_000
        private const val MEL_FLOOR_D = 1e-10
        private const val LOG_MEL_FLOOR = -10.0f
    }
}
