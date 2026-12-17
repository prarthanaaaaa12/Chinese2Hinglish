# Phase A — Existing System Audit & Expansion Risk Assessment

## 1. Existing Codebase Inventory

### 1.1 Android Offline App (`/Users/prarthana/.gemini/antigravity/scratch/zh-hi-translator`)
- **Architecture**: Single-module Jetpack Compose Android app (`minSdk 29`, `targetSdk 36`, **no `INTERNET` permission**).
- **Pipeline** (`PipelineController.kt`, 1 worker thread per stage, bounded `ArrayBlockingQueue`s):
  - `AudioCapture` (16 kHz mono PCM16, `AudioDeviceInfo` mic picker)
  - → `Vad` (`silero_vad.onnx` v5, `2.1 MB`, threshold `0.50`, pre-roll `256 ms`, hangover `384 ms`)
  - → `LangGate` (`SenseVoiceSmall` int8 on `<=1.6 s` prefix, allows `<|zh|>`, `<|yue|>`, `<|minnan|>`, `<|wuyu|>`, `<|dialect|>`; rejects English, Hindi, Japanese, Korean, and non-speech events)
  - → `Asr` (`SenseVoiceSmall` int8 `model.int8.onnx`, `228 MB`, 80-mel Kaldi Fbank + LFR 7/6 + CMVN, `langAuto` re-verification)
  - → `ZhGate` (`ZhCharGate`, Han ratio `>= 0.80`, `>= 2` Han chars, `< 2` Latin letters, rejects filler-only/3+ repeat hallucinations)
  - → `Translator` (`Xenova/nllb-200-distilled-600M` quantized ONNX: `encoder_model_quantized.onnx` `400 MB`, `decoder_model_merged_quantized.onnx` `453 MB`, `tokenizer.json` `17 MB` with 256,204 BPE vocab & 514,098 merges; routes `zho_Hans` / `yue_Hant` → `hin_Deva`)
  - → `Translit` (`IcuTransliterator` — Ohala right-to-left Hindi schwa deletion + Hinglish orthography + Android ICU fallback)
  - → `Sink` (`UiState` live landscape display + `ConvoLogger` session JSONL logs)
- **Existing NLLB Language Codes Verified in `tokenizer.json`**:
  - `zho_Hans` (`256200`), `yue_Hant`, `zho_Hant`, `hin_Deva` (`256068`), `eng_Latn` (`256047`), `bod_Tibt`, `uig_Arab`, `kaz_Cyrl`, `khk_Cyrl`.

### 1.2 Laptop Multi-Dialect ASR Runner (`/Users/prarthana/.gemini/antigravity/scratch/cn-multidialect-asr`)
- Python runner (`transcribe.py`) for `ASLP-lab/CN-MultiDialect-ASR` (`Qwen3-ASR-1.7B`, MPS `float16`), `qwen-asr` installed in `/opt/anaconda3`.

## 2. Hardware & Deployment Constraints (Laptop Baseline)
- **Hardware**: Apple Silicon MacBook Air, **8 GB unified memory** (`hw.memsize = 8589934592`), `torch 2.15.0` with MPS, **~20 GB free disk**.
- **Consequences**:
  - Full fine-tuning of 1.7B–7B models (`CN-MultiDialect-ASR`, `Hunyuan-MT-7B`, `nllb-200-3.3B`) or downloading multi-terabyte audio corpora (`WenetSpeech-Yue` 21,800 h, `WenetSpeech-Wu` 8,000 h, `WenetSpeech-Chuan` 10,013 h) is impossible on this hardware.
  - **Viable, rigorous on-laptop adaptation**: Parameter-efficient **LoRA fine-tuning** on **`facebook/nllb-200-distilled-600M`** (exact base architecture of the phone app) fits within ~3–4 GB RAM on MPS/CPU, and supports direct evaluation of **Chinese/Cantonese/Sichuanese/Wu/Tibetan/Uyghur → English & Hindi (+ Roman Hindi)** with versioned adapter checkpoints and rollback.

## 3. Risk Assessment
1. **Dialect Coverage Honesty (L0–L5)**: NLLB-200 includes token entries for `zho_Hans`, `zho_Hant`, `yue_Hant`, `bod_Tibt`, `uig_Arab`, `kaz_Cyrl`, `khk_Cyrl`, but lacks dedicated codes for Sichuanese, Wu, Minnan, Hakka, Gan, Xiang, and Jin. Support must be tracked strictly by L0–L5 evidence and never overclaimed.
2. **Licensing & Provenance**: Datasets like `YuBao` (metadata-only / restricted audio), `Pangeanic`, `HKAllen`, and `botisan-ai` (machine-translated) carry mixed or restrictive licenses/provenance. Synthetic translations must never be used as gold evaluation references.
3. **Catastrophic Forgetting**: Adapting NLLB on Cantonese or Tibetan/Uyghur without Mandarin replay (`zho_Hans → hin_Deva / eng_Latn`) will degrade Mandarin accuracy. Balanced sampling + replay batches are mandatory.
4. **Abstain / Low-Confidence Path**: Non-Chinese speech (`en`, `hi`, `ja`, `ko`) and noisy/uncertain segments must trigger an explicit abstain state rather than emitting hallucinated Hindi/English.
