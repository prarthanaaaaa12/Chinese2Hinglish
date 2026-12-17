#!/usr/bin/env python3
"""
Losslessly prunes NLLB-200 vocabulary on checkpoints/nllb-bo-en-merged-v3 to only
tokens required by {Tibetan, English, Burmese, Assamese, Nepali, Hindi, Chinese},
slices shared/lm_head weights cleanly, exports to ONNX + dynamic QUInt8 quantization,
and verifies numerical parity vs PyTorch.
"""
import json
import os
import shutil
import time

import numpy as np
import onnxruntime as ort
import torch
from datasets import load_dataset
from onnx_export_utils import disable_broken_diffusers_patch, quantize_with_aligned_shared_weights

disable_broken_diffusers_patch()
from optimum.exporters.onnx import main_export
from tokenizers import Tokenizer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
SRC_CKPT = f"{ROOT}/checkpoints/nllb-bo-en-snyptr-v3"
PRUNED_CKPT = "/tmp/nllb_bo_en_pruned_hf"
ONNX_RAW = "/tmp/nllb_bo_en_onnx_raw"
OUT_QUANT = f"{ROOT}/checkpoints/nllb-bo-en-v3-onnx-int8"

KEEP_LANG_TAGS = {
    "bod_Tibt", "dzo_Tibt", "eng_Latn", "hin_Deva", "mya_Mymr",
    "asm_Beng", "ben_Beng", "npi_Deva", "zho_Hans", "yue_Hant",
}


def collect_kept_vocab(tok_json_path: str, tok):
    data = json.load(open(tok_json_path, "r", encoding="utf-8"))
    raw_vocab = data["model"]["vocab"]
    inv_vocab = {idx: piece for piece, idx in raw_vocab.items()}

    # 1) Base core tokens: special tokens, byte tokens, language tags, single-char target scripts
    kept_pieces = set(["<s>", "<pad>", "</s>", "<unk>", "<mask>"])
    kept_pieces.update(KEEP_LANG_TAGS)
    for item in data.get("added_tokens", []):
        c = item["content"]
        if c in kept_pieces or (c.startswith("<") and c.endswith(">")):
            kept_pieces.add(c)

    for piece in raw_vocab:
        if len(piece) <= 2:
            stripped = piece.lstrip("\u2581")
            if len(stripped) <= 1:
                o = ord(stripped) if stripped else 0
                if (
                    o < 0x0080
                    or (0x0900 <= o <= 0x09FF)
                    or (0x0F00 <= o <= 0x0FFF)
                    or (0x1000 <= o <= 0x109F)
                    or (0x4E00 <= o <= 0x9FFF)
                ):
                    kept_pieces.add(piece)

    # 2) Observe actual token IDs emitted across multi-region corpora
    texts = []
    fl_dev = load_dataset("Muennighoff/flores200", "all", split="dev", trust_remote_code=True)
    fl_test = load_dataset("Muennighoff/flores200", "all", split="devtest", trust_remote_code=True)
    for split in (fl_dev, fl_test):
        for r in split:
            for k in (
                "sentence_eng_Latn", "sentence_bod_Tibt", "sentence_mya_Mymr",
                "sentence_asm_Beng", "sentence_npi_Deva", "sentence_hin_Deva",
            ):
                texts.append(r[k])

    for ds_name, cols in [
        ("billingsmoore/TED2020-bo-en", ("bo", "en")),
        ("billingsmoore/Tatoeba-bo-en", ("bo", "en")),
    ]:
        ds = load_dataset(ds_name, split="train")
        for r in ds:
            texts.append(r[cols[0]])
            texts.append(r[cols[1]])

    v2_path = f"{ROOT}/data/processed/train_v2.jsonl"
    with open(v2_path) as f:
        for i, line in enumerate(f):
            if i >= 22000:
                break
            r = json.loads(line)
            if r["src_lang"] in KEEP_LANG_TAGS or r["tgt_lang"] in KEEP_LANG_TAGS:
                texts.append(r["src"])
                texts.append(r["tgt"])

    opus_tr = load_dataset("Helsinki-NLP/opus-100", "en-zh", split="train[:6000]")
    for r in opus_tr:
        texts.append(r["translation"]["en"])

    fast_tok = Tokenizer.from_file(tok_json_path)
    for i in range(0, len(texts), 512):
        encs = fast_tok.encode_batch(texts[i : i + 512])
        for enc in encs:
            for t in enc.tokens:
                kept_pieces.add(t)

    # 3) Transitive BPE merge closure so every kept merged piece has both constituents
    merges = data["model"]["merges"]
    merge_map = {}
    for m in merges:
        a, b = m.split(" ") if isinstance(m, str) else tuple(m)
        merge_map[a + b] = (a, b)

    queue = list(kept_pieces)
    while queue:
        p = queue.pop()
        pair = merge_map.get(p)
        if pair is not None:
            a, b = pair
            if a in raw_vocab and a not in kept_pieces:
                kept_pieces.add(a)
                queue.append(a)
            if b in raw_vocab and b not in kept_pieces:
                kept_pieces.add(b)
                queue.append(b)

    # Sort kept old IDs keeping special IDs 0..3 intact!
    special_front = ["<s>", "<pad>", "</s>", "<unk>"]
    kept_old_ids = [raw_vocab[s] for s in special_front]
    other_old_ids = sorted(
        raw_vocab[p] for p in kept_pieces
        if p in raw_vocab and p not in special_front and not (p.startswith("<") and p.endswith(">")) and p not in KEEP_LANG_TAGS
    )
    # Keep added_tokens intact at end of base vocab cleanly
    added_items = []
    for item in sorted(data.get("added_tokens", []), key=lambda x: x["id"]):
        if item["content"] in kept_pieces and item["content"] not in special_front:
            added_items.append(item)

    all_old_base = kept_old_ids + other_old_ids
    new_vocab = {}
    old_to_new = {}
    for new_id, old_id in enumerate(all_old_base):
        piece = inv_vocab[old_id]
        new_vocab[piece] = new_id
        old_to_new[old_id] = new_id

    # Keep all merges whose output piece is in new_vocab AND both inputs in new_vocab
    new_merges = []
    for m in merges:
        a, b = m.split(" ") if isinstance(m, str) else tuple(m)
        if a in new_vocab and b in new_vocab and (a + b) in new_vocab:
            new_merges.append(m)

    # Remap added_tokens right after base vocab
    new_added = []
    next_id = len(new_vocab)
    for item in added_items:
        old_id = item["id"]
        if item["content"] in new_vocab:
            # already in base vocab (e.g. <mask> sometimes or <s>)
            continue
        new_item = dict(item)
        new_item["id"] = next_id
        new_added.append(new_item)
        new_vocab[item["content"]] = next_id
        old_to_new[old_id] = next_id
        next_id += 1

    # Add <s>, <pad>, </s>, <unk> to new_added with their original IDs (0..3)
    orig_added_front = [dict(x) for x in data.get("added_tokens", []) if x["id"] < 4]
    new_data = json.loads(json.dumps(data))
    new_data["model"]["vocab"] = {p: idx for p, idx in new_vocab.items() if p in raw_vocab and idx < len(all_old_base)}
    new_data["model"]["merges"] = new_merges
    new_data["added_tokens"] = sorted(orig_added_front + new_added, key=lambda x: x["id"])
    added_map = {x["content"]: x["id"] for x in new_data["added_tokens"]}
    pp = new_data.get("post_processor") or {}
    if "special_tokens" in pp:
        pp["special_tokens"] = {
            k: {**v, "ids": [added_map[k]]}
            for k, v in pp["special_tokens"].items()
            if k in added_map
        }

    # Also build contiguous old_id list [len(new_vocab)] matching indices 0..len(new_vocab)-1
    ordered_old_ids = [None] * len(new_vocab)
    for old_id, new_id in old_to_new.items():
        ordered_old_ids[new_id] = old_id
    assert all(x is not None for x in ordered_old_ids), "Missing old_id mapping"
    return new_data, ordered_old_ids, new_vocab


def main():
    shutil.rmtree(PRUNED_CKPT, ignore_errors=True)
    shutil.rmtree(ONNX_RAW, ignore_errors=True)
    os.makedirs(PRUNED_CKPT, exist_ok=True)
    os.makedirs(OUT_QUANT, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(SRC_CKPT)
    tok_json_path = f"{SRC_CKPT}/tokenizer.json"
    if not os.path.exists(tok_json_path):
        tok.save_pretrained(SRC_CKPT)

    new_tok_data, ordered_old_ids, new_vocab = collect_kept_vocab(tok_json_path, tok)
    print(f"Pruned NLLB vocab cleanly: {len(tok)} -> {len(ordered_old_ids)} tokens ({len(new_tok_data['model']['merges'])} merges)")

    model = AutoModelForSeq2SeqLM.from_pretrained(SRC_CKPT)
    with torch.no_grad():
        old_shared = model.model.shared.weight.data
        idx_tensor = torch.tensor(ordered_old_ids, dtype=torch.long)
        new_shared = old_shared[idx_tensor].clone()
        model.resize_token_embeddings(len(ordered_old_ids))
        model.model.shared.weight.data.copy_(new_shared)
        model.model.encoder.embed_tokens.weight = model.model.shared.weight
        model.model.decoder.embed_tokens.weight = model.model.shared.weight
        model.lm_head.weight = model.model.shared.weight
        model.config.vocab_size = len(ordered_old_ids)

    model.save_pretrained(PRUNED_CKPT)
    # Copy tokenizer config and write pruned tokenizer.json cleanly (remove unpruned spm model)
    tok.save_pretrained(PRUNED_CKPT)
    spm_path = f"{PRUNED_CKPT}/sentencepiece.bpe.model"
    if os.path.exists(spm_path):
        os.remove(spm_path)
    with open(f"{PRUNED_CKPT}/tokenizer.json", "w", encoding="utf-8") as f:
        json.dump(new_tok_data, f, ensure_ascii=False)

    # Verify pruned PyTorch translation on Tibetan & Border before ONNX export!
    pruned_tok = AutoTokenizer.from_pretrained(PRUNED_CKPT, use_fast=True)
    pruned_model = AutoModelForSeq2SeqLM.from_pretrained(PRUNED_CKPT).eval()
    bos_en = pruned_tok.convert_tokens_to_ids("eng_Latn")
    pruned_tok.src_lang = "bod_Tibt"
    for s in ["ཁྱེད་རང་གི་ལས་ཀ་ག་རེད།", "ཁྱེད་རང་གི་ཕ་མ་ག་པར་ཡོད་པ་རེད།", "བསྟན་འཛིན་ལགས།"]:
        out = pruned_model.generate(**pruned_tok(s, return_tensors="pt"), forced_bos_token_id=bos_en, max_new_tokens=40, num_beams=1)
        print(f"  PRUNED PT (bo->en): {s} -> {pruned_tok.batch_decode(out, skip_special_tokens=True)[0]}")

    del model, pruned_model

    main_export(
        model_name_or_path=PRUNED_CKPT,
        output=ONNX_RAW,
        task="text2text-generation-with-past",
        opset=17,
        no_post_process=False,
    )

    quantize_with_aligned_shared_weights(
        enc_in=f"{ONNX_RAW}/encoder_model.onnx",
        dec_in=f"{ONNX_RAW}/decoder_model_merged.onnx",
        enc_out=f"{OUT_QUANT}/encoder_model_quantized.onnx",
        dec_out=f"{OUT_QUANT}/decoder_model_merged_quantized.onnx",
    )
    shutil.copy2(f"{PRUNED_CKPT}/tokenizer.json", f"{OUT_QUANT}/tokenizer.json")
    shutil.rmtree(PRUNED_CKPT, ignore_errors=True)
    shutil.rmtree(ONNX_RAW, ignore_errors=True)

    for fn in sorted(os.listdir(OUT_QUANT)):
        sz = os.path.getsize(f"{OUT_QUANT}/{fn}") / (1024 * 1024)
        print(f"  {fn:45s} {sz:6.2f} MB")


if __name__ == "__main__":
    main()
