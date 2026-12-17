# Phase J — Dialect Expansion & LoRA Adaptation Report

## 1. Summary
- **Base System Preserved**: Android app (`/Users/prarthana/.gemini/antigravity/scratch/zh-hi-translator`) and `facebook/nllb-200-distilled-600M` base weights remain untouched.
- **LoRA Adapter Trained**: `checkpoints/nllb-dialect-lora-v1` (`r=8, alpha=16`, `2,359,296` trainable params = **0.3821%** of 617M params, trained 320 micro-batches in **81.5s** on Apple Silicon MPS).
- **Training Data (Deduplicated & Leakage-Filtered)**: `14,000` pairs balanced (`3,500` each across `yue_Hant->eng_Latn`, `yue_Hant->zho_Hans`, `zho_Hans->eng_Latn`, `eng_Latn->hin_Deva`). Zero overlap with `FLORES-200 dev` or `devtest`.

## 2. Held-Out Evaluation (`FLORES-200 devtest`, `n=40` per pair)

| Direction / Route | Baseline BLEU / chrF | LoRA v1 BLEU / chrF | Δ chrF |
|---|---:|---:|---:|
| `zho_Hans → hin_Deva` | 15.41 / 40.08 | **15.79 / 40.70** | +0.62 |
| `zho_Hans → eng_Latn` | 19.66 / 52.28 | **21.52 / 54.61** | +2.33 |
| `yue_Hant → hin_Deva` | 15.69 / 40.12 | **15.71 / 40.86** | +0.74 |
| `yue_Hant → eng_Latn` | 22.24 / 55.33 | **23.23 / 55.56** | +0.23 |
| `zho_Hant → hin_Deva` | 14.56 / 39.37 | **14.84 / 39.60** | +0.23 |
| `bod_Tibt → hin_Deva` | 6.83 / 29.87 | **7.95 / 30.62** | +0.75 |
| `bod_Tibt → eng_Latn` | 11.07 / 38.51 | 10.65 / 38.47 | -0.04 |
| `uig_Arab → hin_Deva` | 11.92 / 35.97 | **12.97 / 37.69** | +1.72 |
| `uig_Arab → eng_Latn` | 20.63 / 48.66 | 20.49 / 48.88 | +0.22 |
| `pivot_yue→zh→hi` | 14.36 / 39.62 | 13.00 / 37.95 | -1.67 |
| **`pivot_yue→en→hi`** | 17.81 / 44.22 | **18.72 / 44.27** | **+0.05** |

### Key Routing Finding
For Cantonese (`yue_Hant`) → Hindi (`hin_Deva`), pivoting via English (`yue_Hant → eng_Latn → hin_Deva`, **chrF 44.27**) outperforms both direct translation (**chrF 40.86**) and Mandarin pivoting (`yue_Hant → zho_Hans → hin_Deva`, **chrF 37.95**).

## 3. Excluded Datasets & Reasons
- `CMLI-NLP/CUTE-Datasets`: Excluded from training after validation caught multi-paragraph misaligned `bo.txt` vs `zh.txt` lines and corrupted Tibetan tokens.
- `WenetSpeech-Yue` / `WenetSpeech-Wu` / `WenetSpeech-Chuan` / `KeSpeech`: Multi-terabyte or gated/private (`HTTP 401`) or README-only on HF; exceeds 20 GB local Mac storage.
- `botisan-ai/cantonese-mandarin-translations`: Synthetic (`cc-by-nc-sa-4.0`); excluded from gold evaluation.
- `YuBao`, `Zeteng/cantonese-llm-data`, `pkupie/mc2_corpus`, `XBMU-MC`: Metadata-only, gated (`[GATED]`), monolingual-only, or publication-only.
- `Hunyuan-MT-7B`: 7B weights exceed 8 GB unified RAM.

## 4. Known Limitations
- Zero-error translation is not claimed; `bod_Tibt` (`chrF 30.62`) and `uig_Arab` (`chrF 37.69`) remain L2/L3 experimental quality until clean sentence-aligned Tibetan/Uyghur parallel corpora are added.
- Regional Sinitic dialects without dedicated NLLB tokens (Sichuanese, Wu, Minnan, Hakka, Gan, Xiang, Jin) remain L0–L1 until ASR + aligned parallel datasets are ingested.
