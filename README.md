# SNYPTR Translator (`Chinese2Hinglish`)

Offline real-time speech translation suite for **Chinese (Mandarin / Cantonese / regional dialects)**, **Tibetan (`bod_Tibt`)**, and **Arunachal-border languages** (`mya_Mymr`, `asm_Beng`, `npi_Deva`) -> **English** (plus Hinglish / Roman Hindi pipeline support), shipped with both:

1. **`android-app/`** — Single-module offline Android app (Jetpack Compose, foreground microphone service, **zero `INTERNET` permission**) using quantized ONNX models + XNNPACK + GTCRN neural denoising.
2. **`laptop-studio/`** — FastAPI + WebSocket real-time laptop studio, dataset ingestion & registry builders, fine-tuning / LoRA training scripts, pruned ONNX export/quantization tooling, and evaluation benchmarks.

---

## Repository Structure

```text
Chinese2Hinglish/
├── android-app/                  # Offline Kotlin/Compose Android app (SNYPTR Translator)
│   ├── app/src/main/java/...     # AudioCapture -> GTCRN Denoiser -> Silero VAD -> LID/ASR -> MT
│   ├── app/src/test/java/...     # JVM unit tests (23 tests)
│   └── app/src/main/assets/models/ # Tokenizers/configs + restored ONNX models
├── laptop-studio/                # Python training, evaluation & live FastAPI studio
│   ├── laptop_app/               # Real-time FastAPI + WebSocket UI & DSP/ONNX/PyTorch pipeline
│   ├── train/                    # Marian zh->en fine-tuning, NLLB Tibetan v3, LoRA, ONNX export
│   ├── eval/                     # Benchmark & evaluation scripts
│   ├── data/                     # Training datasets, manifests, and ingestion scripts
│   ├── checkpoints/              # LoRA adapters (in Git) + fine-tuned checkpoints (in Release)
│   ├── registry/                 # Model & dialect registry builders
│   └── reports/                  # Architecture docs & evaluation reports
└── scripts/
    └── download_models.sh        # Restores >45 MB ONNX models, PyTorch checkpoints & optional APK
```

---

## Quick Start: Restore Models & APK (`v1.0-models` Release)

Because Git rejects individual files larger than 100 MB, all source code, configs, tokenizers, `<45 MB` model files (`gtcrn_simple.onnx`, `silero_vad.onnx`, `whisper_border/encoder_model_quantized.onnx`), and LoRA adapters (`nllb-dialect-lora-v1`, `nllb-dialect-lora-v2`) live directly in Git, while the large binary models and prebuilt Android APK are hosted in GitHub Release **`v1.0-models`** with SHA-256 verification.

```bash
chmod +x scripts/download_models.sh

# Download and extract all ONNX models + PyTorch checkpoints
./scripts/download_models.sh

# Or also download the prebuilt Android APK (SNYPTR-Translator-debug.apk)
./scripts/download_models.sh --with-apk
```

### Included Release Assets (`v1.0-models`)
- `SNYPTR-Translator-debug.apk` — Prebuilt debug APK (`com.offline.zhhitranslator`, offline, no `INTERNET` permission)
- `android-onnx-models.tar` — All on-device ONNX models (`marian_zh_en` INT8, `nllb` pruned `42,800`-vocab Tibetan/border INT8, `sensevoice` INT8, `voxlingua107`, `whisper_bo` INT8, `whisper_border` decoder INT8, `gtcrn_simple`, `silero_vad`)
- `laptop-opus-mt-zh-en-snyptr.tar` — Fine-tuned `opus-mt-zh-en-snyptr` PyTorch checkpoint
- `laptop-nllb-bo-en-snyptr-v3.tar.part_aa` + `.part_ab` — Split archive for fine-tuned `nllb-bo-en-snyptr-v3` (`2.3 GB` `model.safetensors` + tokenizer)
- `SHA256SUMS.txt` — Integrity checksums for every release asset

---

## Running Laptop Studio

After restoring models with `./scripts/download_models.sh`:

```bash
cd laptop-studio
./run_laptop_studio.sh
# Open http://127.0.0.1:8765 in your browser
```

Note: Set `PYTHON_BIN=/path/to/python3` if `uvicorn`/PyTorch/ONNX Runtime live inside a specific conda/venv environment.

---

## Building & Installing Android App

After restoring ONNX assets with `./scripts/download_models.sh`:

```bash
cd android-app
./gradlew testDebugUnitTest assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb shell am start -n com.offline.zhhitranslator/.ui.MainActivity
```

Or install `SNYPTR-Translator-debug.apk` directly after running `./scripts/download_models.sh --with-apk`.
