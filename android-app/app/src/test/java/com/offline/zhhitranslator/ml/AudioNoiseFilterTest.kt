package com.offline.zhhitranslator.ml

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.sin
import kotlin.math.sqrt

class AudioNoiseFilterTest {

    private fun sineWave(freqHz: Double, amp: Double, seconds: Double = 1.0, sampleRate: Int = 16000): FloatArray {
        val n = (sampleRate * seconds).toInt()
        return FloatArray(n) { i ->
            (amp * sin(2.0 * PI * freqHz * i / sampleRate)).toFloat()
        }
    }

    private fun rms(samples: FloatArray): Double {
        var sum = 0.0
        for (v in samples) sum += v * v
        return sqrt(sum / samples.size)
    }

    @Test
    fun highPass120HzAttenuates80HzFanAndPreservesSpeech() {
        val fanHum = sineWave(80.0, 0.15)
        val fanBefore = rms(fanHum)
        val hpfFan = AudioNoiseFilter.HighPass120Hz()
        hpfFan.processInPlace(fanHum)
        val fanAfter = rms(fanHum)
        assertTrue("Expected 80 Hz fan hum to be attenuated ($fanBefore -> $fanAfter)", fanAfter < fanBefore * 0.72)

        val speechTone = sineWave(850.0, 0.15)
        val speechBefore = rms(speechTone)
        val hpfSpeech = AudioNoiseFilter.HighPass120Hz()
        hpfSpeech.processInPlace(speechTone)
        val speechAfter = rms(speechTone)
        assertTrue("Expected 850 Hz speech to stay mostly intact ($speechBefore -> $speechAfter)", speechAfter > speechBefore * 0.85)
    }

    @Test
    fun acousticGateRejectsFanHumAndBirdChirpsButPassesSpeechBand() {
        val fanHum = sineWave(80.0, 0.12)
        val birdChirp = sineWave(5200.0, 0.12)
        val speechBand = sineWave(900.0, 0.12)
        val quiet = FloatArray(16000) { 0.001f }

        assertFalse("80 Hz fan hum must be rejected", AudioNoiseFilter.passesAcousticGate(fanHum, 0.006f))
        assertFalse("5200 Hz bird chirp must be rejected", AudioNoiseFilter.passesAcousticGate(birdChirp, 0.006f))
        assertFalse("Sub-floor quiet noise must be rejected", AudioNoiseFilter.passesAcousticGate(quiet, 0.006f))
        assertTrue("900 Hz speech band energy must pass", AudioNoiseFilter.passesAcousticGate(speechBand, 0.006f))
    }

    @Test
    fun fftAndIfftRoundTripMatchesInput() {
        val original = sineWave(620.0, 0.25, seconds = 0.04).copyOf(512)
        val real = original.copyOf()
        val imag = FloatArray(512)
        AudioNoiseFilter.fftInPlace(real, imag)
        AudioNoiseFilter.ifftFromHalfSpectrum(real, imag)
        var maxErr = 0f
        for (i in original.indices) {
            val err = kotlin.math.abs(original[i] - real[i])
            if (err > maxErr) maxErr = err
        }
        assertTrue("Expected FFT->IFFT max error < 1e-4, got $maxErr", maxErr < 1e-4f)
    }
}
