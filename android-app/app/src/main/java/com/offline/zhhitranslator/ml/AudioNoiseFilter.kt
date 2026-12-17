package com.offline.zhhitranslator.ml

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Real-time DSP pre-filter and acoustic noise gate for 16 kHz mono audio:
 *  - Stateful 120 Hz RC high-pass filter removes laptop/AC fan rumble & DC offset
 *  - 512-pt FFT speech-band spectral ratio (200 Hz .. 3500 Hz) rejects
 *    sub-180 Hz hum and high-frequency bird chirps (> 3500 Hz)
 *  - Adaptive SNR gate against ambient noise floor
 */
object AudioNoiseFilter {

    private const val SAMPLE_RATE = 16000f
    private const val FFT_SIZE = 512

    private val hann512 = FloatArray(FFT_SIZE) { i ->
        (0.5 * (1.0 - cos(2.0 * PI * i / (FFT_SIZE - 1)))).toFloat()
    }
    private val bitReverse = IntArray(FFT_SIZE).apply {
        val logN = Integer.numberOfTrailingZeros(FFT_SIZE)
        for (i in 0 until FFT_SIZE) {
            var rev = 0
            var x = i
            for (b in 0 until logN) {
                rev = (rev shl 1) or (x and 1)
                x = x ushr 1
            }
            this[i] = rev
        }
    }
    private val cosTable = FloatArray(FFT_SIZE / 2) { i ->
        cos(-2.0 * PI * i / FFT_SIZE).toFloat()
    }
    private val sinTable = FloatArray(FFT_SIZE / 2) { i ->
        sin(-2.0 * PI * i / FFT_SIZE).toFloat()
    }

    class HighPass120Hz {
        private val alpha = (1.0 / (1.0 + (2.0 * PI * 120.0 / SAMPLE_RATE))).toFloat()
        private var prevX = 0f
        private var prevY = 0f

        fun reset() {
            prevX = 0f
            prevY = 0f
        }

        fun processInPlace(samples: FloatArray) {
            for (i in samples.indices) {
                val x = samples[i]
                val y = alpha * (prevY + x - prevX)
                prevX = x
                prevY = y
                samples[i] = y
            }
        }
    }

    fun speechBandEnergyRatio(samples: FloatArray): Float {
        if (samples.size < FFT_SIZE) return 0f

        val real = FloatArray(FFT_SIZE)
        val imag = FloatArray(FFT_SIZE)
        val totalPower = DoubleArray(FFT_SIZE / 2 + 1)

        var start = 0
        var windows = 0
        while (start + FFT_SIZE <= samples.size) {
            for (i in 0 until FFT_SIZE) {
                real[i] = samples[start + i] * hann512[i]
                imag[i] = 0f
            }
            fftInPlace(real, imag)
            for (k in 0..FFT_SIZE / 2) {
                totalPower[k] += (real[k] * real[k] + imag[k] * imag[k]).toDouble()
            }
            windows++
            start += FFT_SIZE
        }
        if (windows == 0) return 0f

        var allEnergy = 0.0
        var speechEnergy = 0.0
        val binHz = SAMPLE_RATE / FFT_SIZE
        for (k in 0..FFT_SIZE / 2) {
            val e = totalPower[k]
            allEnergy += e
            val freq = k * binHz
            if (freq in 200f..3500f) {
                speechEnergy += e
            }
        }
        if (allEnergy <= 1e-12) return 0f
        return (speechEnergy / allEnergy).toFloat()
    }

    fun passesAcousticGate(audio16k: FloatArray, noiseFloorRms: Float): Boolean {
        if (audio16k.size < 3200) return false
        var sumSq = 0.0
        var peak = 0f
        for (v in audio16k) {
            sumSq += v * v
            val a = abs(v)
            if (a > peak) peak = a
        }
        val rms = sqrt(sumSq / audio16k.size).toFloat()
        val minRms = maxOf(0.003f, noiseFloorRms * 1.15f)
        if (rms < minRms || peak < 0.012f) return false
        return speechBandEnergyRatio(audio16k) >= 0.25f
    }

    internal fun fftInPlace(real: FloatArray, imag: FloatArray) {
        val n = FFT_SIZE
        for (i in 0 until n) {
            val j = bitReverse[i]
            if (i < j) {
                val tr = real[i]; real[i] = real[j]; real[j] = tr
                val ti = imag[i]; imag[i] = imag[j]; imag[j] = ti
            }
        }
        var size = 2
        while (size <= n) {
            val half = size ushr 1
            val step = n / size
            for (start in 0 until n step size) {
                var tableIdx = 0
                for (k in start until start + half) {
                    val wr = cosTable[tableIdx]
                    val wi = sinTable[tableIdx]
                    val m = k + half
                    val tr = wr * real[m] - wi * imag[m]
                    val ti = wr * imag[m] + wi * real[m]
                    real[m] = real[k] - tr
                    imag[m] = imag[k] - ti
                    real[k] += tr
                    imag[k] += ti
                    tableIdx += step
                }
            }
            size = size shl 1
        }
    }

    /**
     * Computes inverse 512-point real FFT from conjugate-symmetric 257-bin spectrum (in real[0..256], imag[0..256]).
     */
    internal fun ifftFromHalfSpectrum(real: FloatArray, imag: FloatArray) {
        real[0] = real[0]
        imag[0] = 0f
        imag[FFT_SIZE / 2] = 0f
        for (k in 1 until FFT_SIZE / 2) {
            // Conjugate X[k] -> (re, -im) and mirror to N - k -> (re, +im) before forward FFT
            val re = real[k]
            val im = imag[k]
            imag[k] = -im
            real[FFT_SIZE - k] = re
            imag[FFT_SIZE - k] = im
        }
        fftInPlace(real, imag)
        val invN = 1.0f / FFT_SIZE
        for (i in 0 until FFT_SIZE) {
            real[i] *= invN
        }
    }
}
