package com.offline.zhhitranslator.data

import android.content.Context
import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.io.IOException

data class ModelPaths(
    val sileroVad: File,
    val senseVoiceModel: File,
    val senseVoiceTokens: File,
    val nllbEncoder: File,
    val nllbDecoder: File,
    val nllbTokenizer: File,
    val voxLinguaModel: File,
    val voxLinguaMap: File,
    val whisperMelFilters: File,
    val whisperVocab: File,
    val whisperBoEncoder: File,
    val whisperBoDecoder: File,
    val whisperBorderEncoder: File,
    val whisperBorderDecoder: File,
    val gtcrnModel: File,
    val marianEncoder: File,
    val marianDecoder: File,
    val marianVocab: File
)

class ModelStore(private val context: Context) {

    private data class AssetSpec(
        val assetSubPath: String,
        val label: String
    )

    private val specs = listOf(
        AssetSpec("models/silero/silero_vad.onnx", "Silero VAD"),
        AssetSpec("models/gtcrn/gtcrn_simple.onnx", "GTCRN noise canceller"),
        AssetSpec("models/sensevoice/tokens.txt", "SenseVoice vocab"),
        AssetSpec("models/sensevoice/model.int8.onnx", "SenseVoice int8"),
        AssetSpec("models/marian_zh_en/marian_vocab.json", "Chinese-EN vocab"),
        AssetSpec("models/marian_zh_en/encoder_model_quantized.onnx", "Chinese-EN encoder"),
        AssetSpec("models/marian_zh_en/decoder_model_merged_quantized.onnx", "Chinese-EN decoder"),
        AssetSpec("models/nllb/tokenizer.json", "NLLB tokenizer"),
        AssetSpec("models/nllb/encoder_model_quantized.onnx", "NLLB encoder"),
        AssetSpec("models/nllb/decoder_model_merged_quantized.onnx", "NLLB decoder"),
        AssetSpec("models/voxlingua/lang_map.json", "VoxLingua map"),
        AssetSpec("models/voxlingua/voxlingua107.onnx", "VoxLingua-107 LID"),
        AssetSpec("models/whisper_common/mel_filters.bin", "Whisper mel filters"),
        AssetSpec("models/whisper_common/vocab.json", "Whisper vocab"),
        AssetSpec("models/whisper_bo/encoder_model_quantized.onnx", "Tibetan Whisper encoder"),
        AssetSpec("models/whisper_bo/decoder_model_merged_quantized.onnx", "Tibetan Whisper decoder"),
        AssetSpec("models/whisper_border/encoder_model_quantized.onnx", "Border Whisper encoder"),
        AssetSpec("models/whisper_border/decoder_model_merged_quantized.onnx", "Border Whisper decoder")
    )

    private val lock = Any()
    @Volatile
    private var cachedPaths: ModelPaths? = null

    fun ensureModelsReady(
        onProgress: (label: String, overallProgress: Float) -> Unit = { _, _ -> }
    ): ModelPaths {
        cachedPaths?.let { if (allExist(it)) return it }

        synchronized(lock) {
            cachedPaths?.let { if (allExist(it)) return it }

            val modelsRoot = File(context.filesDir, "models")
            if (!modelsRoot.exists() && !modelsRoot.mkdirs()) {
                throw IOException("Failed to create models directory: ${modelsRoot.absolutePath}")
            }

            val assetSizes = specs.associateWith { spec -> queryAssetLength(spec.assetSubPath) }
            val totalBytes = assetSizes.values.sumOf { if (it > 0L) it else 1L }.coerceAtLeast(1L)
            var completedBytes = 0L

            val resolved = HashMap<String, File>(specs.size)
            for (spec in specs) {
                val rel = spec.assetSubPath.removePrefix("models/")
                val dest = File(modelsRoot, rel)
                dest.parentFile?.mkdirs()

                val expectedLen = assetSizes[spec] ?: -1L
                val alreadyCopied = dest.exists() && dest.length() > 0L &&
                    (expectedLen <= 0L || dest.length() == expectedLen)

                if (alreadyCopied) {
                    completedBytes += if (expectedLen > 0L) expectedLen else dest.length()
                    onProgress(spec.label, (completedBytes.toFloat() / totalBytes).coerceIn(0f, 1f))
                    resolved[spec.assetSubPath] = dest
                    continue
                }

                Log.i(TAG, "Copying ${spec.assetSubPath} -> ${dest.absolutePath}")
                val extFallback = context.getExternalFilesDir(null)
                    ?.let { File(it, spec.assetSubPath) }
                    ?.takeIf { it.exists() && it.length() > 0L }

                val tmpFile = File(dest.parentFile, "${dest.name}.tmp")
                if (tmpFile.exists()) tmpFile.delete()

                val baseDone = completedBytes
                val itemTotal = if (expectedLen > 0L) expectedLen else (extFallback?.length() ?: 1L)
                var copiedForItem = 0L

                val buffer = ByteArray(1024 * 1024)
                val inputStream = if (extFallback != null) {
                    extFallback.inputStream()
                } else {
                    context.assets.open(spec.assetSubPath)
                }

                inputStream.use { input ->
                    FileOutputStream(tmpFile).use { out ->
                        var lastReportMs = 0L
                        while (true) {
                            val read = input.read(buffer)
                            if (read <= 0) break
                            out.write(buffer, 0, read)
                            copiedForItem += read
                            val now = System.currentTimeMillis()
                            if (now - lastReportMs >= 120L) {
                                lastReportMs = now
                                val overall = ((baseDone + copiedForItem).toFloat() / totalBytes)
                                    .coerceIn(0f, 0.99f)
                                onProgress("Copying ${spec.label}", overall)
                            }
                        }
                        out.fd.sync()
                    }
                }

                if (dest.exists()) dest.delete()
                if (!tmpFile.renameTo(dest)) {
                    throw IOException("Failed to rename ${tmpFile.absolutePath} to ${dest.absolutePath}")
                }
                completedBytes += copiedForItem.coerceAtLeast(itemTotal)
                onProgress(spec.label, (completedBytes.toFloat() / totalBytes).coerceIn(0f, 1f))
                resolved[spec.assetSubPath] = dest
            }

            val paths = ModelPaths(
                sileroVad = resolved.getValue("models/silero/silero_vad.onnx"),
                senseVoiceModel = resolved.getValue("models/sensevoice/model.int8.onnx"),
                senseVoiceTokens = resolved.getValue("models/sensevoice/tokens.txt"),
                nllbEncoder = resolved.getValue("models/nllb/encoder_model_quantized.onnx"),
                nllbDecoder = resolved.getValue("models/nllb/decoder_model_merged_quantized.onnx"),
                nllbTokenizer = resolved.getValue("models/nllb/tokenizer.json"),
                voxLinguaModel = resolved.getValue("models/voxlingua/voxlingua107.onnx"),
                voxLinguaMap = resolved.getValue("models/voxlingua/lang_map.json"),
                whisperMelFilters = resolved.getValue("models/whisper_common/mel_filters.bin"),
                whisperVocab = resolved.getValue("models/whisper_common/vocab.json"),
                whisperBoEncoder = resolved.getValue("models/whisper_bo/encoder_model_quantized.onnx"),
                whisperBoDecoder = resolved.getValue("models/whisper_bo/decoder_model_merged_quantized.onnx"),
                whisperBorderEncoder = resolved.getValue("models/whisper_border/encoder_model_quantized.onnx"),
                whisperBorderDecoder = resolved.getValue("models/whisper_border/decoder_model_merged_quantized.onnx"),
                gtcrnModel = resolved.getValue("models/gtcrn/gtcrn_simple.onnx"),
                marianEncoder = resolved.getValue("models/marian_zh_en/encoder_model_quantized.onnx"),
                marianDecoder = resolved.getValue("models/marian_zh_en/decoder_model_merged_quantized.onnx"),
                marianVocab = resolved.getValue("models/marian_zh_en/marian_vocab.json")
            )
            cachedPaths = paths
            return paths
        }
    }

    private fun queryAssetLength(assetPath: String): Long {
        return try {
            context.assets.openFd(assetPath).use { it.length }
        } catch (_: IOException) {
            -1L
        }
    }

    private fun allExist(paths: ModelPaths): Boolean {
        return paths.sileroVad.exists() &&
            paths.gtcrnModel.exists() &&
            paths.senseVoiceModel.exists() &&
            paths.senseVoiceTokens.exists() &&
            paths.marianEncoder.exists() &&
            paths.marianDecoder.exists() &&
            paths.marianVocab.exists() &&
            paths.nllbEncoder.exists() &&
            paths.nllbDecoder.exists() &&
            paths.nllbTokenizer.exists() &&
            paths.voxLinguaModel.exists() &&
            paths.voxLinguaMap.exists() &&
            paths.whisperMelFilters.exists() &&
            paths.whisperVocab.exists() &&
            paths.whisperBoEncoder.exists() &&
            paths.whisperBoDecoder.exists() &&
            paths.whisperBorderEncoder.exists() &&
            paths.whisperBorderDecoder.exists()
    }

    companion object {
        private const val TAG = "ModelStore"
    }
}
