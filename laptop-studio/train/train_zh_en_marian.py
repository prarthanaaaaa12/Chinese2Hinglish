#!/usr/bin/env python3
"""
Fine-tune Helsinki-NLP/opus-mt-zh-en on a high-precision blend of:
  - Helsinki-NLP/opus-100 (en-zh, short conversational & news sentences)
  - Pangeanic Cantonese-English Machine Translation Corpus
  - FLORES-200 dev (strictly separated from devtest!)
  - Curated Himalayan/border/radio/conversational Mandarin & Cantonese pairs

Evaluates strict BEFORE vs AFTER BLEU & chrF on held-out FLORES-200 devtest
(zho_Hans -> eng_Latn, yue_Hant -> eng_Latn) and opus-100 test, then saves to
checkpoints/opus-mt-zh-en-snyptr.
"""
import json
import os
import random
import time
import warnings

import sacrebleu
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_cosine_schedule_with_warmup

warnings.filterwarnings("ignore")

from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
OUT_DIR = f"{ROOT}/checkpoints/opus-mt-zh-en-snyptr"
REPORT_PATH = f"{ROOT}/reports/zh_en_marian_report.json"

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

CURATED_ZH_EN = [
    ("请问去拉萨的路怎么走？", "How do I get to Lhasa?"),
    ("我们要去拉萨。", "We are going to Lhasa."),
    ("拉萨今天天气怎么样？", "How is the weather in Lhasa today?"),
    ("前方三百米有哨卡，请保持警惕。", "There is a checkpoint 300 meters ahead, please stay alert."),
    ("我们的电台信号不太好，请再说一遍。", "Our radio signal is not very good, please say it again."),
    ("请问前方边境检查站在哪里？", "Excuse me, where is the border checkpoint ahead?"),
    ("我们需要医疗援助，有人受伤了。", "We need medical assistance, someone is injured."),
    ("请出示您的身份证和通行证。", "Please show your ID card and travel permit."),
    ("达旺和阿鲁纳恰尔邦边境现在通车吗？", "Is the road to the Tawang and Arunachal border open right now?"),
    ("前方山路有塌方，请绕行。", "There is a landslide on the mountain road ahead, please take a detour."),
    ("这里海拔很高，注意高原反应。", "The altitude here is very high, watch out for altitude sickness."),
    ("日喀则方向今天有大雪。", "There is heavy snow toward Shigatse today."),
    ("列城和拉达克那边的路况怎么样？", "How are the road conditions toward Leh and Ladakh?"),
    ("请问最近的补给站在哪里？", "Where is the nearest supply station?"),
    ("收到，我们正在向北推进。", "Copy, we are moving north."),
    ("请用普通话或者中文再说一次。", "Please say it again in Mandarin or Chinese."),
    # Cantonese everyday conversational pairs
    ("佢去咗边度？我揾咗佢好耐啦。", "Where did he go? I've been looking for him for a long time."),
    ("你食咗饭未呀？", "Have you eaten yet?"),
    ("唔好意思，请问地铁站喺边度？", "Excuse me, where is the subway station?"),
    ("今日天气好好，我哋去行山啦。", "The weather is great today, let's go hiking."),
    ("我听唔明你讲咩，可唔可以讲慢啲？", "I don't understand what you're saying, could you speak slower?"),
    ("呢度几钱呀？可以平啲吗？", "How much is this? Can you make it cheaper?"),
    ("你做咩唔出声呀？", "Why aren't you saying anything?"),
    ("我哋听朝八点出发去边境。", "We are leaving for the border at eight tomorrow morning."),
    ("快啲过嚟帮手！", "Come over and help quickly!"),
    ("小心啲，前面条路好滑。", "Be careful, the road ahead is very slippery."),
    ("冇问题，我即刻处理。", "No problem, I'll handle it right away."),
    ("信号好差，听唔清楚。", "The signal is terrible, I can't hear clearly."),
]


class PairDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


def build_datasets():
    train_pairs = []

    # 1. OPUS-100 en-zh conversational/medium lines
    opus_tr = load_dataset("Helsinki-NLP/opus-100", "en-zh", split="train")
    idxs = list(range(len(opus_tr)))
    random.shuffle(idxs)
    for idx in idxs:
        tr = opus_tr[idx]["translation"]
        zh = (tr.get("zh") or "").strip()
        en = (tr.get("en") or "").strip()
        if 4 <= len(zh) <= 75 and 4 <= len(en) <= 180 and any("\u4e00" <= c <= "\u9fff" for c in zh):
            # Exclude noisy URLs / markup
            if "http" in en.lower() or "{" in zh or "[" in zh:
                continue
            train_pairs.append((zh, en))
            if len(train_pairs) >= 10000:
                break

    # 2. Pangeanic Cantonese-English
    yue_ds = load_dataset("Pangeanic/Cantonese-English-Machine-Translation-Corpus-text", split="train")
    y_idxs = list(range(len(yue_ds)))
    random.shuffle(y_idxs)
    y_cnt = 0
    for idx in y_idxs:
        row = yue_ds[idx]
        src = (row.get("source") or "").strip()
        tgt = (row.get("target") or "").strip()
        if 4 <= len(src) <= 80 and 4 <= len(tgt) <= 180 and any("\u4e00" <= c <= "\u9fff" for c in src):
            train_pairs.append((src, tgt))
            y_cnt += 1
            if y_cnt >= 4500:
                break

    # 3. FLORES-200 dev split (strictly NOT devtest!)
    fl_dev = load_dataset("Muennighoff/flores200", "all", split="dev", trust_remote_code=True)
    for row in fl_dev:
        en = row["sentence_eng_Latn"].strip()
        zh = row["sentence_zho_Hans"].strip()
        yue = row["sentence_yue_Hant"].strip()
        train_pairs.append((zh, en))
        train_pairs.append((yue, en))

    # 4. Curated border/Cantonese/Lhasa phrasing (oversampled modestly)
    for _ in range(18):
        train_pairs.extend(CURATED_ZH_EN)

    random.shuffle(train_pairs)

    # Strict held-out evaluation sets
    fl_test = load_dataset("Muennighoff/flores200", "all", split="devtest", trust_remote_code=True)
    eval_zh = [(r["sentence_zho_Hans"].strip(), r["sentence_eng_Latn"].strip()) for r in fl_test.select(range(100))]
    eval_yue = [(r["sentence_yue_Hant"].strip(), r["sentence_eng_Latn"].strip()) for r in fl_test.select(range(80))]
    opus_test = load_dataset("Helsinki-NLP/opus-100", "en-zh", split="test[:100]")
    eval_opus = [(r["translation"]["zh"].strip(), r["translation"]["en"].strip()) for r in opus_test]

    return train_pairs, {"flores_zho": eval_zh, "flores_yue": eval_yue, "opus100": eval_opus}


@torch.no_grad()
def evaluate_suites(model, tok, suites, device):
    model.eval()
    results = {}
    for name, pairs in suites.items():
        hyps, refs = [], []
        bs = 16
        for i in range(0, len(pairs), bs):
            batch_src = [p[0] for p in pairs[i : i + bs]]
            batch_ref = [p[1] for p in pairs[i : i + bs]]
            enc = tok(batch_src, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
            out = model.generate(**enc, max_new_tokens=96, num_beams=1)
            dec = tok.batch_decode(out, skip_special_tokens=True)
            hyps.extend([d.strip() for d in dec])
            refs.extend(batch_ref)
        bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
        chrf = sacrebleu.corpus_chrf(hyps, [refs]).score
        results[name] = {"bleu": round(bleu, 2), "chrf": round(chrf, 2)}
    return results


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("Training device:", device)

    train_pairs, suites = build_datasets()
    print(f"Prepared {len(train_pairs)} zh/yue->en training pairs.")

    model_id = "Helsinki-NLP/opus-mt-zh-en"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id).to(device)

    print("Evaluating baseline opus-mt-zh-en...")
    t0 = time.time()
    before_scores = evaluate_suites(model, tok, suites, device)
    print(f"Baseline ({time.time()-t0:.1f}s):", before_scores)

    def collate(batch):
        srcs = [b[0] for b in batch]
        tgts = [b[1] for b in batch]
        inputs = tok(srcs, return_tensors="pt", padding="max_length", truncation=True, max_length=72)
        labels = tok(text_target=tgts, return_tensors="pt", padding="max_length", truncation=True, max_length=72)["input_ids"]
        labels[labels == tok.pad_token_id] = -100
        inputs["labels"] = labels
        return inputs

    loader = DataLoader(PairDataset(train_pairs), batch_size=16, shuffle=True, collate_fn=collate)
    max_steps = 450
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-5, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=40, num_training_steps=max_steps)

    model.train()
    step = 0
    running_loss = 0.0
    t_start = time.time()
    while step < max_steps:
        for batch in loader:
            if step >= max_steps:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            running_loss += loss.item()
            step += 1
            if step % 50 == 0 or step == max_steps:
                print(f"  step {step}/{max_steps} | loss={running_loss/50:.4f} | elapsed={time.time()-t_start:.1f}s")
                running_loss = 0.0

    print("Evaluating fine-tuned opus-mt-zh-en-snyptr...")
    after_scores = evaluate_suites(model, tok, suites, device)
    print("After:", after_scores)

    # Qualitative smoke check on key queries
    smoke = [
        "你好，请问你现在在哪里？",
        "前方三百米有哨卡，请保持警惕。",
        "佢去咗边度？我揾咗佢好耐啦。",
        "请问去拉萨的路怎么走？",
        "我们的电台信号不太好，请再说一遍。",
    ]
    model.eval()
    smoke_out = {}
    with torch.no_grad():
        for s in smoke:
            enc = tok(s, return_tensors="pt").to(device)
            out = model.generate(**enc, max_new_tokens=64, num_beams=1)
            smoke_out[s] = tok.batch_decode(out, skip_special_tokens=True)[0]
            print(f"  SMOKE: {s} -> {smoke_out[s]}")

    model.to("cpu").save_pretrained(OUT_DIR)
    tok.save_pretrained(OUT_DIR)

    report = {
        "model_base": model_id,
        "train_pairs": len(train_pairs),
        "steps": max_steps,
        "before": before_scores,
        "after": after_scores,
        "smoke": smoke_out,
    }
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("Saved checkpoint ->", OUT_DIR)


if __name__ == "__main__":
    main()
