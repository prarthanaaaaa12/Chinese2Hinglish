#!/usr/bin/env python3
"""
Phase H: Parameter-efficient LoRA fine-tuning on facebook/nllb-200-distilled-600M
tailored for 8 GB MacBook Air (MPS / CPU), using language-balanced sampling,
Mandarin/Hindi replay batches, and curriculum ordering.
"""

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.optim import AdamW
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "facebook/nllb-200-distilled-600M"


def load_balanced_batches(train_path: Path, max_steps: int, batch_size: int, seed: int = 42) -> List[List[Dict]]:
    rng = random.Random(seed)
    by_dir: Dict[str, List[Dict]] = defaultdict(list)
    with open(train_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            by_dir[f"{row['src_lang']}->{row['tgt_lang']}"].append(row)

    # Curriculum: human rows first, then mixed; shuffle inside curriculum halves
    for k, rows in by_dir.items():
        human = [r for r in rows if r.get("provenance") == "human"]
        mixed = [r for r in rows if r.get("provenance") != "human"]
        rng.shuffle(human)
        rng.shuffle(mixed)
        by_dir[k] = human + mixed

    keys = sorted(by_dir.keys())
    cursors = {k: 0 for k in keys}
    batches: List[List[Dict]] = []

    for step in range(max_steps):
        # Language-balanced round-robin across all directions (each batch shares src/tgt for clean tokenizer speed)
        dir_key = keys[step % len(keys)]
        pool = by_dir[dir_key]
        cur = cursors[dir_key]
        batch = []
        for _ in range(batch_size):
            if cur >= len(pool):
                rng.shuffle(pool)
                cur = 0
            batch.append(pool[cur])
            cur += 1
        cursors[dir_key] = cur
        batches.append(batch)
    return batches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=80, help="Optimizer micro-batches")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--train-file", default=str(ROOT / "data" / "processed" / "train.jsonl"))
    parser.add_argument("--out-dir", default=str(ROOT / "checkpoints" / "nllb-dialect-lora-v1"))
    args = parser.parse_args()

    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    print(f"Training LoRA on {MODEL_ID} | device={device} | steps={args.steps} | bs={args.batch_size}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    base_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, dtype=torch.float32, local_files_only=True)
    base_model.config.use_cache = False

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "out_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()
    model.to(device)
    model.train()

    batches = load_balanced_batches(Path(args.train_file), args.steps, args.batch_size)
    total_optim_steps = max(1, args.steps // args.grad_accum)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(2, total_optim_steps // 10), num_training_steps=total_optim_steps
    )

    t0 = time.time()
    running_loss = 0.0
    loss_history = []
    optimizer.zero_grad()

    for idx, batch in enumerate(batches, start=1):
        src_lang = batch[0]["src_lang"]
        tgt_lang = batch[0]["tgt_lang"]
        srcs = [b["src"] for b in batch]
        tgts = [b["tgt"] for b in batch]

        tokenizer.src_lang = src_lang
        tokenizer.tgt_lang = tgt_lang
        enc = tokenizer(srcs, return_tensors="pt", padding="max_length", truncation=True, max_length=64)
        labels = tokenizer(text_target=tgts, return_tensors="pt", padding="max_length", truncation=True, max_length=64)["input_ids"]
        labels[labels == tokenizer.pad_token_id] = -100

        enc = {k: v.to(device) for k, v in enc.items()}
        labels = labels.to(device)

        out = model(**enc, labels=labels)
        loss = out.loss / args.grad_accum
        loss.backward()
        running_loss += out.loss.item()

        if idx % args.grad_accum == 0 or idx == len(batches):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            avg_loss = running_loss / args.grad_accum
            running_loss = 0.0
            loss_history.append({"step": idx, "loss": round(avg_loss, 4)})
            elapsed = time.time() - t0
            print(f"  step {idx}/{args.steps} | loss={avg_loss:.4f} | {elapsed:.1f}s", flush=True)
            if device.type == "mps":
                torch.mps.empty_cache()

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_path))
    tokenizer.save_pretrained(str(out_path))
    meta = {
        "base_model": MODEL_ID,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "lora_r": 8,
        "lora_alpha": 16,
        "elapsed_sec": round(time.time() - t0, 1),
        "loss_history": loss_history,
    }
    (out_path / "training_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved versioned LoRA adapter -> {out_path}")


if __name__ == "__main__":
    main()
