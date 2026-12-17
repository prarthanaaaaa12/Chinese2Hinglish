package com.offline.zhhitranslator.pipeline

import ai.onnxruntime.OrtEnvironment
import com.offline.zhhitranslator.data.ModelPaths
import com.offline.zhhitranslator.ml.GtcrnDenoiser
import com.offline.zhhitranslator.ml.IcuTransliterator
import com.offline.zhhitranslator.ml.MarianTranslatorEngine
import com.offline.zhhitranslator.ml.NllbTranslatorEngine
import com.offline.zhhitranslator.ml.SenseVoiceEngine
import com.offline.zhhitranslator.ml.SileroVadEngine
import com.offline.zhhitranslator.ml.VoxLingua107Engine
import com.offline.zhhitranslator.ml.WhisperMelExtractor
import com.offline.zhhitranslator.ml.WhisperOnnxEngine

/**
 * Holds ONNX sessions and ICU transliterator per service lifecycle.
 * Fast lightweight engines (VAD, GTCRN denoiser, VoxLingua-107, SenseVoice, Marian zh->en) load upfront;
 * Whisper Tibetan/Border and NLLB Tibetan/Border engines load lazily on first demand to save RAM & startup time.
 */
class ModelRuntime(private val paths: ModelPaths) : AutoCloseable {

    val env: OrtEnvironment = OrtEnvironment.getEnvironment()

    val sileroVad = SileroVadEngine(env, paths.sileroVad)
    val gtcrnDenoiser = GtcrnDenoiser(env, paths.gtcrnModel)
    val senseVoice = SenseVoiceEngine(env, paths.senseVoiceModel, paths.senseVoiceTokens)
    val voxLingua = VoxLingua107Engine(env, paths.voxLinguaModel, paths.voxLinguaMap)
    val marianTranslator = MarianTranslatorEngine(
        env = env,
        encoderFile = paths.marianEncoder,
        decoderFile = paths.marianDecoder,
        vocabFile = paths.marianVocab
    )
    val transliterator = IcuTransliterator()

    private val heavyLock = Any()
    @Volatile
    private var nllbTranslator: NllbTranslatorEngine? = null
    @Volatile
    private var whisperMel: WhisperMelExtractor? = null
    @Volatile
    private var tibetanWhisper: WhisperOnnxEngine? = null
    @Volatile
    private var borderWhisper: WhisperOnnxEngine? = null

    fun getNllbTranslator(): NllbTranslatorEngine {
        nllbTranslator?.let { return it }
        return synchronized(heavyLock) {
            nllbTranslator ?: NllbTranslatorEngine(
                env = env,
                encoderFile = paths.nllbEncoder,
                decoderFile = paths.nllbDecoder,
                tokenizerFile = paths.nllbTokenizer
            ).also { nllbTranslator = it }
        }
    }

    private fun getMelExtractor(): WhisperMelExtractor {
        whisperMel?.let { return it }
        return synchronized(heavyLock) {
            whisperMel ?: WhisperMelExtractor(paths.whisperMelFilters).also { whisperMel = it }
        }
    }

    fun getTibetanWhisper(): WhisperOnnxEngine {
        tibetanWhisper?.let { return it }
        return synchronized(heavyLock) {
            tibetanWhisper ?: WhisperOnnxEngine(
                env = env,
                encoderFile = paths.whisperBoEncoder,
                decoderFile = paths.whisperBoDecoder,
                vocabFile = paths.whisperVocab,
                melExtractor = getMelExtractor(),
                numLayers = 12,
                numHeads = 12
            ).also { tibetanWhisper = it }
        }
    }

    fun getBorderWhisper(): WhisperOnnxEngine {
        borderWhisper?.let { return it }
        return synchronized(heavyLock) {
            borderWhisper ?: WhisperOnnxEngine(
                env = env,
                encoderFile = paths.whisperBorderEncoder,
                decoderFile = paths.whisperBorderDecoder,
                vocabFile = paths.whisperVocab,
                melExtractor = getMelExtractor(),
                numLayers = 6,
                numHeads = 8
            ).also { borderWhisper = it }
        }
    }

    override fun close() {
        runCatching { sileroVad.close() }
        runCatching { gtcrnDenoiser.close() }
        runCatching { senseVoice.close() }
        runCatching { voxLingua.close() }
        runCatching { marianTranslator.close() }
        synchronized(heavyLock) {
            runCatching { nllbTranslator?.close() }
            runCatching { tibetanWhisper?.close() }
            runCatching { borderWhisper?.close() }
            nllbTranslator = null
            tibetanWhisper = null
            borderWhisper = null
            whisperMel = null
        }
    }
}
