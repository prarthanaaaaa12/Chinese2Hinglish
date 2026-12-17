#!/usr/bin/env python3
"""
Phase G & I: Evaluate baseline NLLB-200-distilled-600M vs LoRA-adapted model on
held-out FLORES-200 devtest per variety (Mandarin, Cantonese, Traditional ZH, Tibetan, Uyghur)
to Hindi (hin_Deva) and English (eng_Latn), plus Direct vs Pivot route comparison.
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import sacrebleu
import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
from roman_hindi import to_roman_hindi  # noqa: E402

MODEL_ID = "facebook/nllb-200-distilled-600M"


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def translate_batch(
    model,
    tokenizer,
    texts: List[str],
    src_lang: str,
    tgt_lang: str,
    device: torch.device,
    batch_size: int = 8,
    max_new_tokens: int = 72,
) -> List[str]:
    tokenizer.src_lang = src_lang
    forced_bos = tokenizer.convert_tokens_to_ids(tgt_lang)
    outputs: List[str] = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        inputs = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        ).to(device)
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                forced_bos_token_id=forced_bos,
                max_new_tokens=max_new_tokens,
                num_beams=1,
            )
        decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)
        outputs.extend([d.strip() for d in decoded])
    return outputs


def load_eval_pairs(test_path: Path, max_per_pair: int) -> Dict[str, List[Dict]]:
    grouped: Dict[str, List[Dict]] = defaultdict(list)
    with open(test_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            key = f"{row['src_lang']}->{row['tgt_lang']}"
            if len(grouped[key]) < max_per_pair:
                grouped[key].append(row)
    return grouped


def run_eval(adapter_dir: Optional[str], max_per_pair: int, out_json: Path) -> Dict:
    device = get_device()
    print(f"Evaluating on {device} (adapter={adapter_dir or 'BASELINE'}) ...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    base_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    if adapter_dir:
        model = PeftModel.from_pretrained(base_model, adapter_dir)
        tag = f"lora:{Path(adapter_dir).name}"
    else:
        model = base_model
        tag = "baseline"
    model = model.to(device)
    model.eval()

    grouped = load_eval_pairs(ROOT / "data" / "processed" / "test_flores.jsonl", max_per_pair)

    metrics = {}
    samples = {}

    for key, rows in grouped.items():
        src_lang, tgt_lang = key.split("->")
        srcs = [r["src"] for r in rows]
        refs = [r["tgt"] for r in rows]

        t0 = time.perf_counter()
        hyps = translate_batch(model, tokenizer, srcs, src_lang, tgt_lang, device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
        chrf = sacrebleu.corpus_chrf(hyps, [refs]).score
        metrics[key] = {
            "n": len(rows),
            "bleu": round(bleu, 2),
            "chrf": round(chrf, 2),
            "ms_per_sent": round(elapsed_ms / max(len(rows), 1), 1),
        }
        samples[key] = [
            {
                "src": srcs[i],
                "ref": refs[i],
                "hyp": hyps[i],
                "roman_hi": to_roman_hindi(hyps[i]) if tgt_lang == "hin_Deva" else "",
            }
            for i in range(min(3, len(rows)))
        ]
        print(f"  [{tag}] {key:22s} | BLEU={bleu:5.2f} | chrF={chrf:5.2f} | {metrics[key]['ms_per_sent']} ms/sent")

    # Phase I: Evaluate Direct vs Pivot routes for Cantonese (yue_Hant -> hin_Deva)
    if "yue_Hant->hin_Deva" in grouped:
        yue_rows = grouped["yue_Hant->hin_Deva"]
        yue_srcs = [r["src"] for r in yue_rows]
        hi_refs = [r["tgt"] for r in yue_rows]

        # Pivot 1: yue_Hant -> zho_Hans -> hin_Deva
        zh_mid = translate_batch(model, tokenizer, yue_srcs, "yue_Hant", "zho_Hans", device)
        hi_via_zh = translate_batch(model, tokenizer, zh_mid, "zho_Hans", "hin_Deva", device)
        chrf_via_zh = sacrebleu.corpus_chrf(hi_via_zh, [hi_refs]).score
        bleu_via_zh = sacrebleu.corpus_bleu(hi_via_zh, [hi_refs]).score

        # Pivot 2: yue_Hant -> eng_Latn -> hin_Deva
        en_mid = translate_batch(model, tokenizer, yue_srcs, "yue_Hant", "eng_Latn", device)
        hi_via_en = translate_batch(model, tokenizer, en_mid, "eng_Latn", "hin_Deva", device)
        chrf_via_en = sacrebleu.corpus_chrf(hi_via_en, [hi_refs]).score
        bleu_via_en = sacrebleu.corpus_bleu(hi_via_en, [hi_refs]).score

        metrics["pivot_yue->zh->hi"] = {"n": len(yue_rows), "bleu": round(bleu_via_zh, 2), "chrf": round(chrf_via_zh, 2)}
        metrics["pivot_yue->en->hi"] = {"n": len(yue_rows), "bleu": round(bleu_via_en, 2), "chrf": round(chrf_via_en, 2)}
        print(f"  [{tag}] pivot_yue->zh->hi     | BLEU={bleu_via_zh:5.2f} | chrF={chrf_via_zh:5.2f}")
        print(f"  [{tag}] pivot_yue->en->hi     | BLEU={bleu_via_en:5.2f} | chrF={chrf_via_en:5.2f}")

    result = {"tag": tag, "device": str(device), "metrics": metrics, "samples": samples}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default=None, help="Path to LoRA adapter directory (omit for baseline)")
    p.add_argument("--max-per-pair", type=int, default=50)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    run_eval(args.adapter, args.max_per_pair, Path(args.out))
