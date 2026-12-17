package com.offline.zhhitranslator.pipeline

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.MediaRecorder
import android.media.audiofx.NoiseSuppressor
import android.util.Log
import com.offline.zhhitranslator.data.ConvoLogger
import com.offline.zhhitranslator.data.ModelStore
import com.offline.zhhitranslator.ml.AudioNoiseFilter
import com.offline.zhhitranslator.ml.SileroVadEngine
import com.offline.zhhitranslator.ml.WhisperOnnxEngine
import com.offline.zhhitranslator.ml.WylieToUnicode
import java.time.Instant
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.BlockingQueue
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.sqrt

/**
 * 8-stage offline translation pipeline:
 *   AudioCapture -> Vad -> LangGate -> Asr -> ZhGate -> Translator -> Translit -> Sink
 */
class PipelineController(
    private val context: Context,
    private val modelStore: ModelStore,
    private val convoLogger: ConvoLogger,
    private val callbacks: Callbacks
) {
    interface Callbacks {
        fun onModelLoadProgress(label: String, progress: Float)
        fun onStageChanged(stage: StageState, detail: String)
        fun onAudioLevel(rms: Float)
        fun onTurnTranslated(turn: TranslatedTurn)
        fun onError(message: String)
    }

    private data class SpeechSegment(
        val id: Long,
        val samples: FloatArray
    )

    private data class GatedSegment(
        val id: Long,
        val samples: FloatArray,
        val langTag: String,
        val preDecodedText: String? = null,
        val preAsrMs: Long = 0L
    )

    private data class AsrTranscript(
        val id: Long,
        val text: String,
        val langTag: String,
        val asrMs: Long
    )

    private data class ZhUtterance(
        val id: Long,
        val zhText: String,
        val langTag: String,
        val zhRatio: Float,
        val asrMs: Long
    )

    private data class HindiUtterance(
        val id: Long,
        val zhText: String,
        val hiDeva: String,
        val english: String,
        val langTag: String,
        val zhRatio: Float,
        val asrMs: Long,
        val nllbMs: Long
    )

    private val audioManager = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
    private val running = AtomicBoolean(false)
    private val segmentSeq = AtomicLong(0L)
    private val runtimeLock = Any()

    @Volatile
    private var runtime: ModelRuntime? = null

    @Volatile
    private var selectedMicId: Int? = null

    @Volatile
    private var activeAudioRecord: AudioRecord? = null

    private var workers: List<Thread> = emptyList()

    fun isRunning(): Boolean = running.get()

    fun setSelectedMic(deviceId: Int?) {
        selectedMicId = deviceId
        val record = activeAudioRecord
        if (record != null) {
            val device = findDeviceById(deviceId)
            record.preferredDevice = device
        }
    }

    fun listInputMics(): List<MicOption> {
        val devices = audioManager.getDevices(AudioManager.GET_DEVICES_INPUTS)
        val list = ArrayList<MicOption>(devices.size + 1)
        list.add(MicOption(id = null, name = "System Default", typeLabel = "Auto"))
        for (dev in devices) {
            val typeLabel = deviceTypeLabel(dev.type)
            val product = dev.productName?.toString()?.trim().orEmpty()
            val displayName = if (product.isNotEmpty() && !product.equals("Android", ignoreCase = true)) {
                "$product ($typeLabel)"
            } else {
                typeLabel
            }
            list.add(MicOption(id = dev.id, name = displayName, typeLabel = typeLabel))
        }
        return list
    }

    fun start() {
        if (!running.compareAndSet(false, true)) return

        val bootThread = Thread({
            try {
                val loadedRuntime = ensureRuntimeLoaded()
                if (!running.get()) return@Thread
                launchPipelineStages(loadedRuntime)
            } catch (t: Throwable) {
                Log.e(TAG, "Pipeline startup failed", t)
                running.set(false)
                callbacks.onError(t.message ?: "Failed to initialize pipeline")
            }
        }, "pipeline-boot")
        bootThread.start()
    }

    fun stop() {
        if (!running.compareAndSet(true, false)) {
            callbacks.onStageChanged(StageState.IDLE, "IDLE")
            return
        }

        val rec = activeAudioRecord
        activeAudioRecord = null
        try {
            rec?.stop()
        } catch (_: Exception) {
        }
        try {
            rec?.release()
        } catch (_: Exception) {
        }

        for (t in workers) {
            t.interrupt()
        }
        for (t in workers) {
            try {
                t.join(400L)
            } catch (_: InterruptedException) {
            }
        }
        workers = emptyList()
        callbacks.onAudioLevel(0f)
        callbacks.onStageChanged(StageState.IDLE, "IDLE")
    }

    fun release() {
        stop()
        synchronized(runtimeLock) {
            runtime?.close()
            runtime = null
        }
    }

    private fun ensureRuntimeLoaded(): ModelRuntime {
        runtime?.let { return it }
        synchronized(runtimeLock) {
            runtime?.let { return it }
            callbacks.onStageChanged(StageState.INIT_MODELS, "LOADING")
            val paths = modelStore.ensureModelsReady { label, progress ->
                callbacks.onModelLoadProgress(label, progress)
            }
            callbacks.onStageChanged(StageState.INIT_MODELS, "LOADING")
            callbacks.onModelLoadProgress("Loading engines", 0.99f)
            val created = ModelRuntime(paths)
            runtime = created
            callbacks.onModelLoadProgress("Ready", 1f)
            return created
        }
    }

    private fun launchPipelineStages(rt: ModelRuntime) {
        val pcmQueue = ArrayBlockingQueue<FloatArray>(64)
        val vadQueue = ArrayBlockingQueue<SpeechSegment>(8)
        val langQueue = ArrayBlockingQueue<GatedSegment>(8)
        val asrQueue = ArrayBlockingQueue<AsrTranscript>(4)
        val zhQueue = ArrayBlockingQueue<ZhUtterance>(3)
        val transQueue = ArrayBlockingQueue<HindiUtterance>(4)
        val sinkQueue = ArrayBlockingQueue<TranslatedTurn>(16)

        val stageThreads = listOf(
            Thread({ runAudioCapture(pcmQueue) }, "stage-AudioCapture"),
            Thread({ runVad(rt, pcmQueue, vadQueue) }, "stage-Vad"),
            Thread({ runLangGate(rt, vadQueue, langQueue) }, "stage-LangGate"),
            Thread({ runAsr(rt, langQueue, asrQueue) }, "stage-Asr"),
            Thread({ runZhGate(asrQueue, zhQueue) }, "stage-ZhGate"),
            Thread({ runTranslator(rt, zhQueue, transQueue) }, "stage-Translator"),
            Thread({ runTranslit(rt, transQueue, sinkQueue) }, "stage-Translit"),
            Thread({ runSink(sinkQueue) }, "stage-Sink")
        )
        workers = stageThreads
        for (t in stageThreads) {
            t.start()
        }
        callbacks.onStageChanged(StageState.LISTENING, "LISTENING")
    }

    @SuppressLint("MissingPermission")
    private fun runAudioCapture(outQueue: ArrayBlockingQueue<FloatArray>) {
        val sampleRate = 16000
        val minBuf = AudioRecord.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        ).coerceAtLeast(SileroVadEngine.CHUNK_SIZE * 4)

        val record = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            maxOf(minBuf, SileroVadEngine.CHUNK_SIZE * 8)
        )

        if (record.state != AudioRecord.STATE_INITIALIZED) {
            record.release()
            running.set(false)
            callbacks.onError("AudioRecord failed to initialize")
            return
        }

        record.preferredDevice = findDeviceById(selectedMicId)
        activeAudioRecord = record

        val hwNs = if (NoiseSuppressor.isAvailable()) {
            runCatching { NoiseSuppressor.create(record.audioSessionId)?.apply { enabled = true } }.getOrNull()
        } else {
            null
        }

        val shortBuf = ShortArray(SileroVadEngine.CHUNK_SIZE)
        val highPass = AudioNoiseFilter.HighPass120Hz()
        try {
            record.startRecording()
            while (running.get() && !Thread.currentThread().isInterrupted) {
                var offset = 0
                while (offset < shortBuf.size && running.get()) {
                    val read = record.read(
                        shortBuf,
                        offset,
                        shortBuf.size - offset,
                        AudioRecord.READ_BLOCKING
                    )
                    if (read < 0) {
                        throw IllegalStateException("AudioRecord read error: $read")
                    }
                    offset += read
                }
                if (!running.get()) break

                val floats = FloatArray(SileroVadEngine.CHUNK_SIZE)
                for (i in floats.indices) {
                    floats[i] = shortBuf[i] / 32768f
                }
                highPass.processInPlace(floats)

                var sumSq = 0.0
                for (f in floats) {
                    sumSq += f * f
                }
                val rms = sqrt(sumSq / floats.size).toFloat()
                callbacks.onAudioLevel(rms)

                if (!outQueue.offer(floats)) {
                    outQueue.poll()
                    outQueue.offer(floats)
                }
            }
        } catch (_: InterruptedException) {
        } catch (t: Throwable) {
            if (running.get()) {
                Log.e(TAG, "AudioCapture failure", t)
                callbacks.onError(t.message ?: "AudioCapture error")
                running.set(false)
            }
        } finally {
            activeAudioRecord = null
            runCatching { hwNs?.release() }
            runCatching { record.stop() }
            runCatching { record.release() }
        }
    }

    private fun runVad(
        rt: ModelRuntime,
        inQueue: BlockingQueue<FloatArray>,
        outQueue: BlockingQueue<SpeechSegment>
    ) {
        rt.sileroVad.reset()
        val preRoll = ArrayDeque<FloatArray>(PRE_ROLL_FRAMES)
        val activeFrames = ArrayList<FloatArray>(256)
        var inSpeech = false
        var silenceFrames = 0
        var onsetStreak = 0
        var speechFrames = 0
        var noiseFloorRms = INITIAL_NOISE_FLOOR_RMS

        try {
            while (running.get() && !Thread.currentThread().isInterrupted) {
                val frame = inQueue.take()
                val prob = rt.sileroVad.predictSpeechProb(frame)
                var sumSq = 0.0
                for (v in frame) {
                    sumSq += v * v
                }
                val rms = sqrt(sumSq / frame.size).toFloat()

                if (!inSpeech) {
                    if (prob < NOISE_FLOOR_PROB_MAX) {
                        noiseFloorRms = 0.96f * noiseFloorRms + 0.04f * rms
                    }
                    if (preRoll.size >= PRE_ROLL_FRAMES) preRoll.removeFirst()
                    preRoll.addLast(frame)

                    val onsetMinRms = maxOf(INITIAL_NOISE_FLOOR_RMS, noiseFloorRms * 1.5f)
                    if (prob >= VAD_ONSET_THRESHOLD && rms >= onsetMinRms) {
                        onsetStreak++
                        if (onsetStreak >= ONSET_DEBOUNCE_FRAMES) {
                            inSpeech = true
                            onsetStreak = 0
                            silenceFrames = 0
                            speechFrames = ONSET_DEBOUNCE_FRAMES
                            activeFrames.clear()
                            activeFrames.addAll(preRoll)
                            preRoll.clear()
                            callbacks.onStageChanged(StageState.VAD_SPEECH, "SPEECH")
                        }
                    } else {
                        onsetStreak = 0
                    }
                } else {
                    activeFrames.add(frame)
                    if (prob >= VAD_SUSTAIN_THRESHOLD) {
                        silenceFrames = 0
                        speechFrames++
                    } else {
                        silenceFrames++
                    }

                    val reachedEnd = silenceFrames >= TRAILING_SILENCE_FRAMES
                    val reachedMax = activeFrames.size >= MAX_SEGMENT_FRAMES
                    if (reachedEnd || reachedMax) {
                        val density = speechFrames.toFloat() / maxOf(activeFrames.size, 1)
                        if (activeFrames.size >= MIN_SEGMENT_FRAMES && density >= MIN_SPEECH_DENSITY) {
                            val totalSamples = activeFrames.size * SileroVadEngine.CHUNK_SIZE
                            val audio = FloatArray(totalSamples)
                            var pos = 0
                            for (f in activeFrames) {
                                System.arraycopy(f, 0, audio, pos, f.size)
                                pos += f.size
                            }
                            if (AudioNoiseFilter.passesAcousticGate(audio, noiseFloorRms)) {
                                val segId = segmentSeq.incrementAndGet()
                                putBoundedDropOldest(outQueue, SpeechSegment(segId, audio))
                            } else {
                                Log.d(TAG, "VAD acoustic gate dropped noise floor=$noiseFloorRms density=$density")
                            }
                        }

                        if (reachedEnd) {
                            activeFrames.clear()
                            inSpeech = false
                            silenceFrames = 0
                            speechFrames = 0
                            callbacks.onStageChanged(StageState.LISTENING, "LISTENING")
                        } else {
                            // Continuous speech rollover with zero gap
                            val overlap = activeFrames.takeLast(ROLLOVER_OVERLAP_FRAMES)
                            activeFrames.clear()
                            activeFrames.addAll(overlap)
                            speechFrames = activeFrames.size
                            silenceFrames = 0
                            rt.sileroVad.reset()
                        }
                    }
                }
            }
        } catch (_: InterruptedException) {
        } catch (t: Throwable) {
            if (running.get()) {
                Log.e(TAG, "VAD failure", t)
                callbacks.onError(t.message ?: "VAD error")
            }
        }
    }

    private fun runLangGate(
        rt: ModelRuntime,
        inQueue: BlockingQueue<SpeechSegment>,
        outQueue: BlockingQueue<GatedSegment>
    ) {
        try {
            while (running.get() && !Thread.currentThread().isInterrupted) {
                val seg = inQueue.take()
                callbacks.onStageChanged(StageState.LANG_GATE, "LANG GATE")

                // Apply GTCRN neural speech enhancement only when segment has noticeable off-band/ambient noise;
                // clean speech passes straight through without neural consonant smoothing or extra latency.
                val speechRatio = AudioNoiseFilter.speechBandEnergyRatio(seg.samples)
                val enhancedSamples = if (speechRatio < 0.65f) {
                    rt.gtcrnDenoiser.enhance(seg.samples)
                } else {
                    seg.samples
                }
                val isShort = enhancedSamples.size <= SINGLE_PASS_MAX_SAMPLES
                val probeAudio = if (isShort) enhancedSamples else enhancedSamples.copyOf(LANG_GATE_MAX_SAMPLES)

                // 1) VoxLingua-107 routing for Tibetan, Arunachal border languages, and strict non-target block
                val lid = rt.voxLingua.identify(probeAudio)
                if (lid.topIso == "bo" && lid.topProb >= MIN_BO_LID_PROB) {
                    Log.d(TAG, "LangGate routed seg=${seg.id} -> Tibetan (bo=${lid.topProb})")
                    putBoundedDropOldest(
                        outQueue,
                        GatedSegment(id = seg.id, samples = enhancedSamples, langTag = "<|bo|>")
                    )
                    continue
                }

                val borderIso = when {
                    lid.topIso in BORDER_TARGET_ISOS && lid.topProb >= MIN_BORDER_LID_PROB -> lid.topIso
                    lid.topIso == "bn" && (lid.probsByIso["as"] ?: 0f) >= MIN_BN_TO_AS_PROB -> "as"
                    else -> null
                }
                if (borderIso != null) {
                    Log.d(TAG, "LangGate routed seg=${seg.id} -> Border ($borderIso top=${lid.topIso}:${lid.topProb})")
                    putBoundedDropOldest(
                        outQueue,
                        GatedSegment(id = seg.id, samples = enhancedSamples, langTag = "<|$borderIso|>")
                    )
                    continue
                }

                if (lid.topIso in BLOCKED_NON_TARGET_ISOS && lid.topProb >= BLOCKED_LID_PROB) {
                    Log.d(TAG, "LangGate blocked non-target seg=${seg.id} iso=${lid.topIso} prob=${lid.topProb}")
                    callbacks.onStageChanged(StageState.LISTENING, "LISTENING")
                    continue
                }

                // 2) SenseVoice Chinese & Sinitic dialect verification
                val t0 = System.currentTimeMillis()
                val probe = rt.senseVoice.detectLanguage(probeAudio)
                val probeMs = System.currentTimeMillis() - t0
                val latinCount = probe.text.count { it in 'A'..'Z' || it in 'a'..'z' }
                val dialectConf = maxOf(probe.langConfidence, probe.chineseDialectConfidence)
                val accepted = (probe.isChineseDialect || probe.chineseDialectConfidence >= MIN_LANG_CONFIDENCE) &&
                    dialectConf >= MIN_LANG_CONFIDENCE &&
                    !probe.isNoiseEvent &&
                    latinCount < 2
                if (accepted) {
                    val effectiveTag = if (probe.isChineseDialect) probe.langTag else "<|zh|>"
                    putBoundedDropOldest(
                        outQueue,
                        GatedSegment(
                            id = seg.id,
                            samples = enhancedSamples,
                            langTag = effectiveTag,
                            preDecodedText = if (isShort) probe.text else null,
                            preAsrMs = if (isShort) probeMs else 0L
                        )
                    )
                } else {
                    Log.d(
                        TAG,
                        "LangGate dropped seg=${seg.id} lid=${lid.topIso}:${lid.topProb} svTag=${probe.langTag} conf=${probe.langConfidence} zhSum=${probe.chineseDialectConfidence} ev=${probe.eventTag}"
                    )
                    callbacks.onStageChanged(StageState.LISTENING, "LISTENING")
                }
            }
        } catch (_: InterruptedException) {
        } catch (t: Throwable) {
            if (running.get()) {
                Log.e(TAG, "LangGate failure", t)
                callbacks.onError(t.message ?: "LangGate error")
            }
        }
    }

    private fun runAsr(
        rt: ModelRuntime,
        inQueue: BlockingQueue<GatedSegment>,
        outQueue: BlockingQueue<AsrTranscript>
    ) {
        try {
            while (running.get() && !Thread.currentThread().isInterrupted) {
                val seg = inQueue.take()
                callbacks.onStageChanged(StageState.ASR, "ASR")
                val t0 = System.currentTimeMillis()

                // Tibetan ASR: OpenPecha Whisper-Small + pure-Kotlin EWTS->Unicode
                if (seg.langTag == "<|bo|>") {
                    val rawWylie = rt.getTibetanWhisper().transcribe(
                        audio16k = seg.samples,
                        promptIds = WhisperOnnxEngine.PROMPT_BO_TIBETAN
                    ).replace('_', ' ').trim()
                    val unicodeText = WylieToUnicode.toUnicode(rawWylie).trim()
                    val elapsed = System.currentTimeMillis() - t0
                    if (unicodeText.isNotBlank()) {
                        putBoundedDropOldest(
                            outQueue,
                            AsrTranscript(seg.id, unicodeText, "<|bo|>", elapsed)
                        )
                    } else {
                        callbacks.onStageChanged(StageState.LISTENING, "LISTENING")
                    }
                    continue
                }

                // Arunachal-border ASR: Whisper-Base parameterized by ISO prompt
                if (seg.langTag in BORDER_LANG_TAGS) {
                    val iso = seg.langTag.removePrefix("<|").removeSuffix("|>")
                    val prompt = WhisperOnnxEngine.promptForBorderIso(iso)
                    val rawText = if (prompt != null) {
                        rt.getBorderWhisper().transcribe(audio16k = seg.samples, promptIds = prompt)
                    } else {
                        ""
                    }
                    val elapsed = System.currentTimeMillis() - t0
                    if (rawText.isNotBlank()) {
                        putBoundedDropOldest(
                            outQueue,
                            AsrTranscript(seg.id, rawText, seg.langTag, elapsed)
                        )
                    } else {
                        callbacks.onStageChanged(StageState.LISTENING, "LISTENING")
                    }
                    continue
                }

                val pre = seg.preDecodedText
                if (pre != null) {
                    if (pre.isNotBlank()) {
                        putBoundedDropOldest(
                            outQueue,
                            AsrTranscript(seg.id, pre, seg.langTag, seg.preAsrMs)
                        )
                    } else {
                        callbacks.onStageChanged(StageState.LISTENING, "LISTENING")
                    }
                    continue
                }

                // Run auto-language ASR on full segment so English/Hindi speech is never forced into Chinese
                val res = rt.senseVoice.transcribe(seg.samples, rt.senseVoice.langAuto)
                val elapsed = System.currentTimeMillis() - t0
                val dialectConf = maxOf(res.langConfidence, res.chineseDialectConfidence)
                if ((res.isChineseDialect || res.chineseDialectConfidence >= MIN_LANG_CONFIDENCE) &&
                    dialectConf >= MIN_LANG_CONFIDENCE &&
                    !res.isNoiseEvent &&
                    res.text.isNotBlank()
                ) {
                    val effectiveTag = if (res.isChineseDialect) res.langTag else "<|zh|>"
                    putBoundedDropOldest(
                        outQueue,
                        AsrTranscript(seg.id, res.text, effectiveTag, elapsed)
                    )
                } else {
                    Log.d(TAG, "Asr dropped seg=${seg.id} tag=${res.langTag} conf=${res.langConfidence} zhSum=${res.chineseDialectConfidence} ev=${res.eventTag}")
                    callbacks.onStageChanged(StageState.LISTENING, "LISTENING")
                }
            }
        } catch (_: InterruptedException) {
        } catch (t: Throwable) {
            if (running.get()) {
                Log.e(TAG, "ASR failure", t)
                callbacks.onError(t.message ?: "ASR error")
            }
        }
    }

    private fun runZhGate(
        inQueue: BlockingQueue<AsrTranscript>,
        outQueue: BlockingQueue<ZhUtterance>
    ) {
        try {
            while (running.get() && !Thread.currentThread().isInterrupted) {
                val tr = inQueue.take()
                val passedRatio: Float? = if (tr.langTag == "<|bo|>" || tr.langTag in BORDER_LANG_TAGS) {
                    val iso = tr.langTag.removePrefix("<|").removeSuffix("|>")
                    val gate = ScriptGate.evaluate(tr.text, iso)
                    if (gate.passed) gate.ratio else null
                } else {
                    val gate = ZhCharGate.evaluate(tr.text)
                    if (gate.passed) gate.ratio else null
                }

                if (passedRatio != null) {
                    putBoundedDropOldest(
                        outQueue,
                        ZhUtterance(
                            id = tr.id,
                            zhText = tr.text,
                            langTag = tr.langTag,
                            zhRatio = passedRatio,
                            asrMs = tr.asrMs
                        )
                    )
                } else {
                    Log.d(TAG, "ScriptGate dropped seg=${tr.id} tag=${tr.langTag} text=${tr.text}")
                    callbacks.onStageChanged(StageState.LISTENING, "LISTENING")
                }
            }
        } catch (_: InterruptedException) {
        }
    }

    private fun runTranslator(
        rt: ModelRuntime,
        inQueue: BlockingQueue<ZhUtterance>,
        outQueue: BlockingQueue<HindiUtterance>
    ) {
        try {
            while (running.get() && !Thread.currentThread().isInterrupted) {
                val utt = inQueue.take()
                callbacks.onStageChanged(StageState.TRANSLATING, "TRANSLATING")
                val t0 = System.currentTimeMillis()
                val isTibetanOrBorder = utt.langTag == "<|bo|>" || utt.langTag in BORDER_LANG_TAGS
                val outputs = if (isTibetanOrBorder) {
                    rt.getNllbTranslator().translateAuto(
                        zhText = utt.zhText,
                        srcLangTag = utt.langTag,
                        maxNewTokens = 48,
                        includeHindi = false
                    )
                } else {
                    // Ultra-fast MarianMT fine-tuned Chinese/Mandarin/Cantonese -> English
                    val en = rt.marianTranslator.translateZhToEn(utt.zhText, maxNewTokens = 56)
                    com.offline.zhhitranslator.ml.TranslationOutputs(hiDeva = "", english = en)
                }
                val elapsed = System.currentTimeMillis() - t0
                if (outputs.english.isNotBlank() || outputs.hiDeva.isNotBlank()) {
                    putBoundedDropOldest(
                        outQueue,
                        HindiUtterance(
                            id = utt.id,
                            zhText = utt.zhText,
                            hiDeva = outputs.hiDeva,
                            english = outputs.english,
                            langTag = utt.langTag,
                            zhRatio = utt.zhRatio,
                            asrMs = utt.asrMs,
                            nllbMs = elapsed
                        )
                    )
                } else {
                    callbacks.onStageChanged(StageState.LISTENING, "LISTENING")
                }
            }
        } catch (_: InterruptedException) {
        } catch (t: Throwable) {
            if (running.get()) {
                Log.e(TAG, "Translator failure", t)
                callbacks.onError(t.message ?: "Translator error")
            }
        }
    }

    private fun runTranslit(
        rt: ModelRuntime,
        inQueue: BlockingQueue<HindiUtterance>,
        outQueue: BlockingQueue<TranslatedTurn>
    ) {
        try {
            while (running.get() && !Thread.currentThread().isInterrupted) {
                val utt = inQueue.take()
                val roman = if (utt.hiDeva.isNotBlank()) rt.transliterator.toRomanHindi(utt.hiDeva) else ""
                val turn = TranslatedTurn(
                    id = utt.id,
                    timestampIso = Instant.now().toString(),
                    chinese = utt.zhText,
                    hindiDeva = utt.hiDeva,
                    romanHindi = roman.ifBlank { utt.hiDeva },
                    english = utt.english,
                    langTag = utt.langTag,
                    zhRatio = utt.zhRatio,
                    asrMs = utt.asrMs,
                    nllbMs = utt.nllbMs,
                    isFinal = true
                )
                putBoundedDropOldest(outQueue, turn)
            }
        } catch (_: InterruptedException) {
        } catch (t: Throwable) {
            if (running.get()) {
                Log.e(TAG, "Translit failure", t)
                callbacks.onError(t.message ?: "Transliteration error")
            }
        }
    }

    private fun runSink(inQueue: BlockingQueue<TranslatedTurn>) {
        try {
            while (running.get() && !Thread.currentThread().isInterrupted) {
                val turn = inQueue.take()
                convoLogger.bufferTurn(turn)
                callbacks.onTurnTranslated(turn)
                callbacks.onStageChanged(StageState.LISTENING, "LISTENING")
            }
        } catch (_: InterruptedException) {
        } catch (t: Throwable) {
            if (running.get()) {
                Log.e(TAG, "Sink failure", t)
                callbacks.onError(t.message ?: "Logger sink error")
            }
        }
    }

    private fun <T> putBoundedDropOldest(queue: BlockingQueue<T>, item: T) {
        if (!queue.offer(item)) {
            queue.poll()
            queue.offer(item)
        }
    }

    private fun findDeviceById(deviceId: Int?): AudioDeviceInfo? {
        if (deviceId == null) return null
        return audioManager.getDevices(AudioManager.GET_DEVICES_INPUTS)
            .firstOrNull { it.id == deviceId }
    }

    private fun deviceTypeLabel(type: Int): String = when (type) {
        AudioDeviceInfo.TYPE_BUILTIN_MIC -> "Built-in Mic"
        AudioDeviceInfo.TYPE_WIRED_HEADSET -> "Wired Headset"
        AudioDeviceInfo.TYPE_BLUETOOTH_SCO, AudioDeviceInfo.TYPE_BLUETOOTH_A2DP -> "Bluetooth"
        AudioDeviceInfo.TYPE_USB_DEVICE, AudioDeviceInfo.TYPE_USB_HEADSET, AudioDeviceInfo.TYPE_USB_ACCESSORY -> "USB Mic"
        AudioDeviceInfo.TYPE_BLE_HEADSET -> "BLE Mic"
        else -> "Mic #$type"
    }

    companion object {
        private const val TAG = "PipelineController"
        private const val VAD_ONSET_THRESHOLD = 0.45f
        private const val VAD_SUSTAIN_THRESHOLD = 0.38f
        private const val NOISE_FLOOR_PROB_MAX = 0.35f
        private const val INITIAL_NOISE_FLOOR_RMS = 0.003f
        private const val ONSET_DEBOUNCE_FRAMES = 2 // ~64 ms
        private const val PRE_ROLL_FRAMES = 6 // ~192 ms
        private const val ROLLOVER_OVERLAP_FRAMES = 4 // ~128 ms
        private const val TRAILING_SILENCE_FRAMES = 10 // ~320 ms crisp phrase pause
        private const val MIN_SEGMENT_FRAMES = 10 // ~320 ms
        private const val MAX_SEGMENT_FRAMES = 80 // ~2.56 s chunk before zero-gap rollover
        private const val MIN_SPEECH_DENSITY = 0.25f
        private const val MIN_LANG_CONFIDENCE = 0.48f
        private const val MIN_BO_LID_PROB = 0.55f
        private const val MIN_BORDER_LID_PROB = 0.58f
        private const val MIN_BN_TO_AS_PROB = 0.25f
        private const val BLOCKED_LID_PROB = 0.55f
        private const val LANG_GATE_MAX_SAMPLES = 96000 // 6.0 s
        private const val SINGLE_PASS_MAX_SAMPLES = 96000 // 6.0 s single-pass ASR

        private val BORDER_TARGET_ISOS = setOf("my", "as", "ne")
        private val BORDER_LANG_TAGS = setOf("<|my|>", "<|as|>", "<|ne|>")
        private val BLOCKED_NON_TARGET_ISOS = setOf(
            "en", "hi", "ur", "ja", "fr", "de", "es", "it", "pt", "ru",
            "ar", "tr", "pl", "nl", "sv", "da", "no", "fi", "uk", "id",
            "ms", "tl", "ta", "te", "kn", "ml", "mr", "gu", "pa", "el",
            "cs", "ro", "hu"
        )
    }
}
