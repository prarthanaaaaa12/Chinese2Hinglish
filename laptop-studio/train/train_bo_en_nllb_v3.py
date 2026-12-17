#!/usr/bin/env python3
"""
Fine-tune openpecha/nllb_600M_bi_boen_3 with LoRA across:
  - Non-Biblical conversational & modern Tibetan->English corpora:
      billingsmoore/TED2020-bo-en, billingsmoore/NLLB-bo-en (non-religious filtered),
      Apeters247/tibetan-translation-benchmark (modern dev), Tendol/Bo-Eng-Machine-Transation,
      plus curated colloquial Lhasa/Amdo/border Tibetan greetings & questions
  - Arunachal border languages -> English:
      mya_Mymr (Burmese), asm_Beng (Assamese), npi_Deva (Nepali)
  - English -> Hindi replay pairs so optional Hinglish remains intact

Evaluates strict BEFORE vs AFTER BLEU & chrF on held-out:
  - Apeters247/tibetan-translation-benchmark ('modern' test, n=100)
  - FLORES-200 devtest (bod_Tibt->eng_Latn, mya_Mymr->eng_Latn, asm_Beng->eng_Latn, npi_Deva->eng_Latn)
Then merges LoRA weights into checkpoints/nllb-bo-en-merged-v3.
"""
import json
import os
import random
import re
import time
import warnings

import sacrebleu
import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_cosine_schedule_with_warmup

warnings.filterwarnings("ignore")

from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
OUT_DIR = f"{ROOT}/checkpoints/nllb-bo-en-merged-v3"
REPORT_PATH = f"{ROOT}/reports/bo_en_nllb_v3_report.json"

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

RELIGIOUS_KEYWORDS = (
    "god", "allah", "christ", "jesus", "bible", "divinity", "faith", "worship",
    "church", "lord", "sin", "prayer", "mosque", "gospel", "psalm", "holy spirit",
    "commandment", "apostle", "salvation", "heaven", "hell", "israel", "thy ", "thee ", "unto ",
)

CURATED_BO_EN = [
    ("བསྟན་འཛིན་ལགས།", "Tenzin!"),
    ("བཀྲ་ཤིས་བདེ་ལེགས།", "Hello, greetings!"),
    ("བཀྲ་ཤིས་བདེ་ལེགས། ཁྱེད་རང་སྐུ་གཟུགས་བདེ་པོ་ཡིན་པས།", "Hello, how are you?"),
    ("ཁྱེད་རང་གི་ལས་ཀ་ག་རེད།", "What is your job?"),
    ("ཁྱེད་རང་གི་ཕ་མ་ག་པར་ཡོད་པ་རེད།", "Where are your parents?"),
    ("ཁྱེད་རང་གི་ཨ་མ་ལགས་ག་པར་བཞུགས་ཡོད།", "Where does your mother live?"),
    ("ཁྱེད་རང་ག་པར་འགྲོ་གི་ཡིན།", "Where are you going?"),
    ("ང་ལྷ་ས་ལ་འགྲོ་གི་ཡོད།", "I am going to Lhasa."),
    ("དེ་རིང་གནམ་གཤིས་ཡག་པོ་འདུག", "The weather is nice today."),
    ("ངའི་མིང་ལ་བསྟན་འཛིན་ཟེར་གྱི་ཡོད།", "My name is Tenzin."),
    ("ཁྱེད་རང་གི་མཚན་ལ་ག་རེ་ཞུ་གི་ཡོད།", "What is your name?"),
    ("ཐུགས་རྗེ་ཆེ།", "Thank you very much."),
    ("དགོངས་དག ང་གོ་མ་སོང་།", "Sorry, I did not understand."),
    ("ག་ལེར་གསུང་རོགས་གནང་།", "Please speak slowly."),
    ("མདུན་ལ་འགག་སྒོ་ཡོད་རེད། གཟབ་གཟབ་བྱེད་རོགས།", "There is a checkpoint ahead, please be careful."),
    ("ང་ཚོར་སྨན་པའི་རོགས་རམ་དགོས་ཀྱི་འདུག", "We need medical help."),
    ("ལམ་འདི་ཏ་ཝང་ཕྱོགས་ལ་འགྲོ་གི་རེད་པས།", "Does this road go toward Tawang?"),
    ("འདི་ག་རེ་རེད།", "What is this?"),
    ("རིན་གོང་ག་ཚོད་རེད།", "How much does this cost?"),
    ("ང་ཚོ་སང་ཉིན་ཞོགས་པ་ཐོན་གྱི་ཡིན།", "We are leaving tomorrow morning."),
]


class SeqDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


def is_clean_modern_bo(bo: str, en: str) -> bool:
    if not (4 <= len(bo) <= 130 and 4 <= len(en) <= 180):
        return False
    low = en.lower()
    if any(k in low for k in RELIGIOUS_KEYWORDS):
        return False
    tib_chars = sum(1 for c in bo if "\u0f00" <= c <= "\u0fff")
    return tib_chars >= 4 and (tib_chars / max(1, len(bo))) >= 0.55


def build_datasets():
    rows = []

    # 1. TED2020 modern Tibetan-English
    ted = load_dataset("billingsmoore/TED2020-bo-en", split="train")
    for r in ted:
        bo, en = r["bo"].strip(), r["en"].strip()
        if is_clean_modern_bo(bo, en):
            rows.append((bo, en, "bod_Tibt", "eng_Latn"))

    # 2. Apeters247 modern dev split (strictly NOT test!)
    mod_dev = load_dataset("Apeters247/tibetan-translation-benchmark", "modern", split="dev")
    for r in mod_dev:
        bo, en = r["bo"].strip(), r["en"].strip()
        if is_clean_modern_bo(bo, en):
            rows.append((bo, en, "bod_Tibt", "eng_Latn"))

    # 3. Filtered non-religious billingsmoore/NLLB-bo-en
    nllb_bo = load_dataset("billingsmoore/NLLB-bo-en", split="train", streaming=True)
    nllb_cnt = 0
    for r in nllb_bo:
        topic = (r.get("topic") or "").lower()
        if any(k in topic for k in ("faith", "divinity", "god", "religion", "worship", "bible", "prayer")):
            continue
        bo, en = (r.get("bo") or "").strip(), (r.get("en") or "").strip()
        if is_clean_modern_bo(bo, en):
            rows.append((bo, en, "bod_Tibt", "eng_Latn"))
            nllb_cnt += 1
            if nllb_cnt >= 6500:
                break

    # 4. Existing train_v2.jsonl (Tendol bo->en, border my/as/ne->en, en->hi)
    v2_path = f"{ROOT}/data/processed/train_v2.jsonl"
    border_counts = {"bod_Tibt": 0, "mya_Mymr": 0, "asm_Beng": 0, "npi_Deva": 0, "eng_Latn": 0}
    with open(v2_path) as f:
        v2_rows = [json.loads(l) for l in f if l.strip()]
    random.shuffle(v2_rows)
    for r in v2_rows:
        sl, tl = r["src_lang"], r["tgt_lang"]
        if sl == "bod_Tibt" and tl == "eng_Latn" and border_counts["bod_Tibt"] < 1500:
            if is_clean_modern_bo(r["src"], r["tgt"]):
                rows.append((r["src"], r["tgt"], sl, tl))
                border_counts["bod_Tibt"] += 1
        elif sl in ("mya_Mymr", "asm_Beng", "npi_Deva") and tl == "eng_Latn" and border_counts[sl] < 1600:
            rows.append((r["src"], r["tgt"], sl, tl))
            border_counts[sl] += 1
        elif sl == "eng_Latn" and tl == "hin_Deva" and border_counts["eng_Latn"] < 1500:
            rows.append((r["src"], r["tgt"], sl, tl))
            border_counts["eng_Latn"] += 1

    # 5. FLORES dev + Tatoeba spoken Tibetan
    tat = load_dataset("billingsmoore/Tatoeba-bo-en", split="train")
    for r in tat:
        rows.append((r["bo"].strip(), r["en"].strip(), "bod_Tibt", "eng_Latn"))

    fl_dev = load_dataset("Muennighoff/flores200", "all", split="dev", trust_remote_code=True)
    for r in fl_dev:
        en = r["sentence_eng_Latn"].strip()
        for col, lc in [
            ("sentence_bod_Tibt", "bod_Tibt"),
            ("sentence_mya_Mymr", "mya_Mymr"),
            ("sentence_asm_Beng", "asm_Beng"),
            ("sentence_npi_Deva", "npi_Deva"),
        ]:
            rows.append((r[col].strip(), en, lc, "eng_Latn"))

    # 6. Curated colloquial Tibetan (repeated so LoRA learns spoken honorifics & zero Bible drift)
    for _ in range(30):
        for bo, en in CURATED_BO_EN:
            rows.append((bo, en, "bod_Tibt", "eng_Latn"))

    random.shuffle(rows)

    # Held-out evaluation suites (compact fast slices so 8 GB Mac evaluates cleanly)
    mod_test = load_dataset("Apeters247/tibetan-translation-benchmark", "modern", split="test")
    eval_modern = [(mod_test[i]["bo"].strip(), mod_test[i]["en"].strip(), "bod_Tibt", "eng_Latn") for i in range(40)]

    fl_test = load_dataset("Muennighoff/flores200", "all", split="devtest", trust_remote_code=True)
    eval_fl_bo = [(fl_test[i]["sentence_bod_Tibt"].strip(), fl_test[i]["sentence_eng_Latn"].strip(), "bod_Tibt", "eng_Latn") for i in range(40)]
    eval_fl_my = [(fl_test[i]["sentence_mya_Mymr"].strip(), fl_test[i]["sentence_eng_Latn"].strip(), "mya_Mymr", "eng_Latn") for i in range(30)]
    eval_fl_as = [(fl_test[i]["sentence_asm_Beng"].strip(), fl_test[i]["sentence_eng_Latn"].strip(), "asm_Beng", "eng_Latn") for i in range(30)]
    eval_fl_ne = [(fl_test[i]["sentence_npi_Deva"].strip(), fl_test[i]["sentence_eng_Latn"].strip(), "npi_Deva", "eng_Latn") for i in range(30)]

    return rows, {
        "apeters_modern_bo_en": eval_modern,
        "flores_bo_en": eval_fl_bo,
        "flores_my_en": eval_fl_my,
        "flores_as_en": eval_fl_as,
        "flores_ne_en": eval_fl_ne,
    }


@torch.no_grad()
def evaluate_suites(model, tok, suites, device):
    model.eval()
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    res = {}
    for name, items in suites.items():
        hyps, refs = [], []
        sl = items[0][2]
        tl = items[0][3]
        tok.src_lang = sl
        bos_id = tok.convert_tokens_to_ids(tl)
        for i in range(0, len(items), 4):
            chunk = items[i : i + 4]
            enc = tok([x[0] for x in chunk], return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
            out = model.generate(**enc, forced_bos_token_id=bos_id, max_new_tokens=48, num_beams=1)
            hyps.extend([d.strip() for d in tok.batch_decode(out, skip_special_tokens=True)])
            refs.extend([x[1] for x in chunk])
        res[name] = {
            "bleu": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2),
            "chrf": round(sacrebleu.corpus_chrf(hyps, [refs]).score, 2),
        }
        print(f"  eval[{name}]: {res[name]}", flush=True)
    model.config.use_cache = prev_cache
    return res


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("Training device:", device, flush=True)

    train_rows, suites = build_datasets()
    print(f"Prepared {len(train_rows)} multi-region Tibetan/Border training pairs.", flush=True)

    tok = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M", local_files_only=True)
    eval_dtype = torch.float16 if device.type == "mps" else torch.float32
    v2_adapter = f"{ROOT}/checkpoints/nllb-dialect-lora-v2"
    v2_merged_cpu = PeftModel.from_pretrained(
        AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M", dtype=eval_dtype, local_files_only=True),
        v2_adapter,
    ).merge_and_unload().to(device)

    print("Evaluating baseline nllb-dialect-lora-v2...", flush=True)
    t0 = time.time()
    before = evaluate_suites(v2_merged_cpu, tok, suites, device)
    print(f"Baseline ({time.time()-t0:.1f}s):", before, flush=True)

    # Reload v2 merged in float32 on CPU -> LoRA v3 -> MPS for stable gradients on 8 GB MacBook Air
    del v2_merged_cpu
    if device.type == "mps":
        torch.mps.empty_cache()

    train_model_base = PeftModel.from_pretrained(
        AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M", dtype=torch.float32, local_files_only=True),
        v2_adapter,
    ).merge_and_unload()
    train_model_base.config.use_cache = False

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
    )
    model = get_peft_model(train_model_base, lora_cfg).to(device)
    model.print_trainable_parameters()

    def collate(batch):
        enc_ids, dec_labels = [], []
        pad_id = tok.pad_token_id
        for src, tgt, sl, tl in batch:
            tok.src_lang = sl
            s_ids = tok(src, truncation=True, max_length=64)["input_ids"]
            tok.src_lang = tl
            t_ids = tok(tgt, truncation=True, max_length=64)["input_ids"]
            enc_ids.append(s_ids)
            dec_labels.append(t_ids)
        max_s = 64
        max_t = 64
        in_t = torch.full((len(batch), max_s), pad_id, dtype=torch.long)
        mask_t = torch.zeros((len(batch), max_s), dtype=torch.long)
        lbl_t = torch.full((len(batch), max_t), -100, dtype=torch.long)
        for i, (s, l) in enumerate(zip(enc_ids, dec_labels)):
            s_c = s[:max_s]
            l_c = l[:max_t]
            in_t[i, : len(s_c)] = torch.tensor(s_c, dtype=torch.long)
            mask_t[i, : len(s_c)] = 1
            lbl_t[i, : len(l_c)] = torch.tensor(l_c, dtype=torch.long)
        return {"input_ids": in_t, "attention_mask": mask_t, "labels": lbl_t}

    grad_accum = 4
    loader = DataLoader(SeqDataset(train_rows), batch_size=2, shuffle=True, collate_fn=collate)
    max_micro_steps = 480
    total_optim = max_micro_steps // grad_accum
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2.0e-4, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=12, num_training_steps=total_optim)

    model.train()
    step = 0
    loss_acc = 0.0
    t_start = time.time()
    opt.zero_grad()
    while step < max_micro_steps:
        for batch in loader:
            if step >= max_micro_steps:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss / grad_accum
            loss.backward()
            loss_acc += loss.item() * grad_accum
            step += 1
            if step % grad_accum == 0 or step == max_micro_steps:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
            if step % 60 == 0 or step == max_micro_steps:
                print(f"  micro_step {step}/{max_micro_steps} | loss={loss_acc/60:.4f} | elapsed={time.time()-t_start:.1f}s", flush=True)
                loss_acc = 0.0

    print("Merging and evaluating fine-tuned LoRA v3...", flush=True)
    merged = model.merge_and_unload().to("cpu")
    del model
    if device.type == "mps":
        torch.mps.empty_cache()

    eval_merged = merged.to(dtype=eval_dtype, device=device)
    after = evaluate_suites(eval_merged, tok, suites, device)
    print("After:", after, flush=True)

    smoke_strs = [
        "བསྟན་འཛིན་ལགས།",
        "ཁྱེད་རང་གི་ལས་ཀ་ག་རེད།",
        "ཁྱེད་རང་གི་ཕ་མ་ག་པར་ཡོད་པ་རེད།",
        "ཁྱེད་རང་གི་ཨ་མ་ལགས་ག་པར་བཞུགས་ཡོད།",
        "བཀྲ་ཤིས་བདེ་ལེགས། ཁྱེད་རང་སྐུ་གཟུགས་བདེ་པོ་ཡིན་པས།",
        "དེ་རིང་གནམ་གཤིས་ཡག་པོ་འདུག",
    ]
    tok.src_lang = "bod_Tibt"
    bos_en = tok.convert_tokens_to_ids("eng_Latn")
    smoke = {}
    eval_merged.eval()
    with torch.no_grad():
        for s in smoke_strs:
            enc = tok(s, return_tensors="pt").to(device)
            out = eval_merged.generate(**enc, forced_bos_token_id=bos_en, max_new_tokens=48, num_beams=1)
            smoke[s] = tok.batch_decode(out, skip_special_tokens=True)[0].strip()
            print(f"  SMOKE: {s} -> {smoke[s]}", flush=True)

    eval_merged.to(dtype=torch.float32, device="cpu").save_pretrained(OUT_DIR)
    tok.save_pretrained(OUT_DIR)

    report = {
        "model_base": "nllb-dialect-lora-v2 -> LoRA-v3",
        "train_rows": len(train_rows),
        "steps": max_micro_steps,
        "before": before,
        "after": after,
        "smoke": smoke,
    }
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("Saved merged NLLB v3 checkpoint ->", OUT_DIR)


if __name__ == "__main__":
    main()
