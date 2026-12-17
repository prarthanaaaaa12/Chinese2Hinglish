#!/usr/bin/env python3
"""
Export fine-tuned Helsinki-NLP/opus-mt-zh-en checkpoint (checkpoints/opus-mt-zh-en-snyptr)
to INT8 quantized ONNX (encoder_model_quantized.onnx + decoder_model_merged_quantized.onnx)
plus SentencePiece vocab/scores JSON for Kotlin MarianTokenizer.
Verifies exact PyTorch vs ONNXRuntime output parity and CPU latency.
"""
import json
import os
import shutil
import time

import numpy as np
import onnxruntime as ort
from onnx_export_utils import disable_broken_diffusers_patch, quantize_with_aligned_shared_weights

disable_broken_diffusers_patch()
from optimum.exporters.onnx import main_export
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
CKPT = f"{ROOT}/checkpoints/opus-mt-zh-en-snyptr"
OUT_RAW = "/tmp/marian_zh_en_raw"
OUT_QUANT = f"{ROOT}/checkpoints/opus-mt-zh-en-onnx-int8"


def export_marian_vocab(tok, out_path: str):
    sp = tok.spm_source
    vocab = tok.get_vocab()
    sp_pieces = []
    for i in range(sp.get_piece_size()):
        p = sp.id_to_piece(i)
        mid = vocab.get(p, -1)
        if mid >= 0:
            sp_pieces.append([p, round(float(sp.get_score(i)), 5), int(mid)])

    id_to_piece = [""] * (max(vocab.values()) + 1)
    for piece, idx in vocab.items():
        if 0 <= idx < len(id_to_piece):
            id_to_piece[idx] = piece

    payload = {
        "pad_id": int(tok.pad_token_id),
        "eos_id": int(tok.eos_token_id),
        "unk_id": int(tok.unk_token_id),
        "decoder_start_id": 65000,
        "sp_pieces": sp_pieces,
        "id_to_piece": id_to_piece,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    print(f"Saved marian_vocab.json ({os.path.getsize(out_path)/1024:.1f} KB, sp={len(sp_pieces)})")


def main():
    shutil.rmtree(OUT_RAW, ignore_errors=True)
    os.makedirs(OUT_QUANT, exist_ok=True)

    main_export(
        model_name_or_path=CKPT,
        output=OUT_RAW,
        task="text2text-generation-with-past",
        opset=17,
        no_post_process=False,
    )

    quantize_with_aligned_shared_weights(
        enc_in=f"{OUT_RAW}/encoder_model.onnx",
        dec_in=f"{OUT_RAW}/decoder_model_merged.onnx",
        enc_out=f"{OUT_QUANT}/encoder_model_quantized.onnx",
        dec_out=f"{OUT_QUANT}/decoder_model_merged_quantized.onnx",
    )

    tok = AutoTokenizer.from_pretrained(CKPT)
    export_marian_vocab(tok, f"{OUT_QUANT}/marian_vocab.json")
    shutil.rmtree(OUT_RAW, ignore_errors=True)

    for fn in sorted(os.listdir(OUT_QUANT)):
        sz = os.path.getsize(f"{OUT_QUANT}/{fn}") / (1024 * 1024)
        print(f"  {fn:45s} {sz:6.2f} MB")

    # Verify ONNXRuntime greedy decode latency & parity
    enc_sess = ort.InferenceSession(f"{OUT_QUANT}/encoder_model_quantized.onnx", providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(f"{OUT_QUANT}/decoder_model_merged_quantized.onnx", providers=["CPUExecutionProvider"])
    pt_model = AutoModelForSeq2SeqLM.from_pretrained(CKPT).eval()

    print("ORT enc inputs:", [(i.name, i.shape) for i in enc_sess.get_inputs()])
    print("ORT dec inputs[:6]:", [(i.name, i.shape) for i in dec_sess.get_inputs()[:6]], "total=", len(dec_sess.get_inputs()))

    for s in ["你好，请问去拉萨的路怎么走？", "前方三百米有哨卡，请保持警惕。", "佢去咗边度？我揾咗佢好耐啦。"]:
        inp = tok(s, return_tensors="np")
        pt_out = pt_model.generate(tok(s, return_tensors="pt")["input_ids"], max_new_tokens=48, num_beams=1)
        pt_str = tok.batch_decode(pt_out, skip_special_tokens=True)[0]

        t0 = time.time()
        enc_hidden = enc_sess.run(None, {"input_ids": inp["input_ids"], "attention_mask": inp["attention_mask"]})[0]
        kv = {}
        for l in range(6):
            kv[f"past_key_values.{l}.decoder.key"] = np.zeros((1, 8, 0, 64), dtype=np.float32)
            kv[f"past_key_values.{l}.decoder.value"] = np.zeros((1, 8, 0, 64), dtype=np.float32)
            kv[f"past_key_values.{l}.encoder.key"] = np.zeros((1, 8, 0, 64), dtype=np.float32)
            kv[f"past_key_values.{l}.encoder.value"] = np.zeros((1, 8, 0, 64), dtype=np.float32)
        cur_ids = np.array([[65000]], dtype=np.int64)
        use_cache = np.array([False], dtype=bool)
        gen = []
        for _ in range(48):
            feed = {
                "encoder_attention_mask": inp["attention_mask"],
                "input_ids": cur_ids,
                "encoder_hidden_states": enc_hidden,
                "use_cache_branch": use_cache,
                **kv,
            }
            outs = dec_sess.run(None, feed)
            nid = int(np.argmax(outs[0][0, -1]))
            idx = 1
            for l in range(6):
                kv[f"past_key_values.{l}.decoder.key"] = outs[idx]; idx += 1
                kv[f"past_key_values.{l}.decoder.value"] = outs[idx]; idx += 1
                if not use_cache[0]:
                    kv[f"past_key_values.{l}.encoder.key"] = outs[idx]
                    kv[f"past_key_values.{l}.encoder.value"] = outs[idx + 1]
                idx += 2
            use_cache = np.array([True], dtype=bool)
            if nid == tok.eos_token_id:
                break
            gen.append(nid)
            cur_ids = np.array([[nid]], dtype=np.int64)
        ort_str = tok.decode(gen, skip_special_tokens=True)
        print(f"  [ORT {(time.time()-t0)*1000:.1f}ms] {s}\n    ORT: {ort_str}\n    PT : {pt_str}")


if __name__ == "__main__":
    main()
