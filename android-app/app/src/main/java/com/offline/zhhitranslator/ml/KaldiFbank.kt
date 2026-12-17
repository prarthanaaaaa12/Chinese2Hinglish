package com.offline.zhhitranslator.ml

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sin

/**
 * Computes 80-dimensional Kaldi-compatible log-Mel filterbank features
 * matching FunASR / sherpa-onnx SenseVoice frontend:
 * - sampleRate = 16000 Hz
 * - frameLength = 400 samples (25 ms)
 * - frameShift = 160 samples (10 ms)
 * - fftSize = 512
 * - window = Hamming
 * - snipEdges = false
 * - preemphasis = 0.97f
 * - removeDcOffset = true
 * - 80 mel bins [20 Hz .. 8000 Hz]
 */
class KaldiFbank(
    private val sampleRate: Int = 16000,
    private val frameLength: Int = 400,
    private val frameShift: Int = 160,
    private val fftSize: Int = 512,
    private val numMelBins: Int = 80,
    lowFreq: Float = 20f,
    highFreq: Float = 8000f,
    private val preemphCoeff: Float = 0.97f,
    private val scaleFactor: Float = 32768f
) {
    private val numFftBins = fftSize / 2 + 1
    private val hammingWindow = FloatArray(frameLength) { i ->
        (0.54 - 0.46 * cos(2.0 * PI * i / (frameLength - 1))).toFloat()
    }
    private val melFilterBank: Array<FloatArray> = buildMelFilterBank(
        sampleRate = sampleRate,
        fftSize = fftSize,
        numMelBins = numMelBins,
        lowFreq = lowFreq,
        highFreq = highFreq
    )

    // Precompute Radix-2 FFT tables for fftSize = 512
    private val bitReverse = IntArray(fftSize)
    private val cosTable = FloatArray(fftSize / 2)
    private val sinTable = FloatArray(fftSize / 2)

    init {
        val logN = Integer.numberOfTrailingZeros(fftSize)
        for (i in 0 until fftSize) {
            var rev = 0
            var x = i
            for (b in 0 until logN) {
                rev = (rev shl 1) or (x and 1)
                x = x ushr 1
            }
            bitReverse[i] = rev
        }
        for (i in 0 until fftSize / 2) {
            val angle = -2.0 * PI * i / fftSize
            cosTable[i] = cos(angle).toFloat()
            sinTable[i] = sin(angle).toFloat()
        }
    }

    /**
     * Extracts [numFrames, numMelBins] log-mel features from [-1, 1] float samples.
     */
    fun compute(samples: FloatArray): Array<FloatArray> {
        if (samples.isEmpty()) return emptyArray()

        // kaldi-native-fbank snip_edges = false frame count
        val numFrames = (samples.size + frameShift / 2) / frameShift
        if (numFrames <= 0) return emptyArray()

        val result = Array(numFrames) { FloatArray(numMelBins) }
        val frame = FloatArray(frameLength)
        val real = FloatArray(fftSize)
        val imag = FloatArray(fftSize)
        val power = FloatArray(numFftBins)

        for (t in 0 until numFrames) {
            // Center window around t * frameShift + frameShift / 2 (Kaldi snip_edges=false)
            val center = t * frameShift + frameShift / 2
            val start = center - frameLength / 2

            var mean = 0.0
            for (i in 0 until frameLength) {
                val idx = reflectIndex(start + i, samples.size)
                val v = samples[idx] * scaleFactor
                frame[i] = v
                mean += v
            }
            val dc = (mean / frameLength).toFloat()

            // Remove DC offset + pre-emphasis + Hamming window
            // Apply pre-emphasis in reverse to preserve frame[i - 1]
            for (i in frameLength - 1 downTo 1) {
                val pre = (frame[i] - dc) - preemphCoeff * (frame[i - 1] - dc)
                frame[i] = pre * hammingWindow[i]
            }
            frame[0] = ((frame[0] - dc) * (1f - preemphCoeff)) * hammingWindow[0]

            // Zero-pad into FFT buffer
            real.fill(0f)
            imag.fill(0f)
            System.arraycopy(frame, 0, real, 0, frameLength)

            fftInPlace(real, imag)

            for (k in 0 until numFftBins) {
                val re = real[k]
                val im = imag[k]
                power[k] = re * re + im * im
            }

            val melOut = result[t]
            for (m in 0 until numMelBins) {
                val weights = melFilterBank[m]
                var energy = 0f
                for (k in 0 until numFftBins) {
                    energy += weights[k] * power[k]
                }
                melOut[m] = ln(max(energy, 1e-10f))
            }
        }
        return result
    }

    /**
     * Applies SenseVoice Low Frame Rate stacking (m=7, n=6) and CMVN normalization.
     * Returns flattened [numLfrFrames * (numMelBins * lfrM)] float array.
     */
    fun applyLfrAndCmvn(
        fbank: Array<FloatArray>,
        lfrWindowSize: Int,
        lfrWindowShift: Int,
        negMean: FloatArray,
        invStddev: FloatArray
    ): Pair<FloatArray, Int> {
        val t = fbank.size
        if (t == 0) return FloatArray(0) to 0

        val featDim = fbank[0].size
        val outDim = featDim * lfrWindowSize
        val leftPadCount = (lfrWindowSize - 1) / 2
        val tLfr = (t + lfrWindowShift - 1) / lfrWindowShift
        val out = FloatArray(tLfr * outDim)

        for (i in 0 until tLfr) {
            val baseStart = i * lfrWindowShift - leftPadCount
            val outOffset = i * outDim
            for (w in 0 until lfrWindowSize) {
                val srcIdx = (baseStart + w).coerceIn(0, t - 1)
                val srcFrame = fbank[srcIdx]
                val wOffset = outOffset + w * featDim
                for (d in 0 until featDim) {
                    val idx = w * featDim + d
                    out[wOffset + d] = (srcFrame[d] + negMean[idx]) * invStddev[idx]
                }
            }
        }
        return out to tLfr
    }

    private fun reflectIndex(idx: Int, len: Int): Int {
        if (len <= 1) return 0
        var i = idx
        while (i < 0 || i >= len) {
            if (i < 0) i = -i - 1
            if (i >= len) i = 2 * len - 1 - i
        }
        return i
    }

    private fun fftInPlace(real: FloatArray, imag: FloatArray) {
        val n = fftSize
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

    private fun buildMelFilterBank(
        sampleRate: Int,
        fftSize: Int,
        numMelBins: Int,
        lowFreq: Float,
        highFreq: Float
    ): Array<FloatArray> {
        fun hzToMel(hz: Double): Double = 1127.0 * ln(1.0 + hz / 700.0)
        fun melToHz(mel: Double): Double = 700.0 * (kotlin.math.exp(mel / 1127.0) - 1.0)

        val nyquist = sampleRate / 2.0
        val effectiveHigh = if (highFreq <= 0f) nyquist else highFreq.toDouble()
        val melLow = hzToMel(lowFreq.toDouble())
        val melHigh = hzToMel(effectiveHigh)
        val melDelta = (melHigh - melLow) / (numMelBins + 1)
        val fftBinWidth = sampleRate.toDouble() / fftSize

        return Array(numMelBins) { bin ->
            val leftMel = melLow + bin * melDelta
            val centerMel = melLow + (bin + 1) * melDelta
            val rightMel = melLow + (bin + 2) * melDelta

            val weights = FloatArray(fftSize / 2 + 1)
            for (k in 0 until fftSize / 2) {
                val freq = k * fftBinWidth
                val mel = hzToMel(freq)
                val up = (mel - leftMel) / (centerMel - leftMel)
                val down = (rightMel - mel) / (rightMel - centerMel)
                val w = max(0.0, kotlin.math.min(up, down))
                weights[k] = w.toFloat()
            }
            weights
        }
    }
}
