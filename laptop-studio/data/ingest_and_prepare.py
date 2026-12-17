#!/usr/bin/env python3
"""
Phase D, E, F: Approved data ingestion, SHA-256 manifest generation, validation,
script checks, deduplication, and strict train/val/test leakage removal.

Targets NLLB-200 expansion pilot:
  - Cantonese (yue_Hant) <-> English (eng_Latn) / Chinese (zho_Hans, zho_Hant)
  - Tibetan (bod_Tibt) & Uyghur (uig_Arab) <-> Chinese (zho_Hans) & English (eng_Latn)
  - Mandarin (zho_Hans) <-> English (eng_Latn) & English (eng_Latn) <-> Hindi (hin_Deva) replay
  - Held-out gold benchmark: FLORES-200 dev (val) & devtest (test) — NEVER trained on!
"""

import hashlib
import json
import os
import re
import tarfile
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

from datasets import load_dataset
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MANIFEST_DIR = ROOT / "data" / "manifests"

for d in (RAW_DIR, PROCESSED_DIR, MANIFEST_DIR):
    d.mkdir(parents=True, exist_ok=True)

FLORES_URL = "https://tinyurl.com/flores200dataset"
FLORES_TAR = RAW_DIR / "flores200_dataset.tar.gz"
FLORES_LANGS = ["zho_Hans", "zho_Hant", "yue_Hant", "bod_Tibt", "uig_Arab", "hin_Deva", "eng_Latn"]

CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
SPACE_RE = re.compile(r"\s{2,}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "")
    s = CONTROL_RE.sub("", s)
    s = SPACE_RE.sub(" ", s).strip()
    return s


def norm_key(s: str) -> str:
    return re.sub(r"[\s\W_]+", "", norm_text(s).lower())


def has_expected_script(text: str, lang_code: str) -> bool:
    if len(text) < 2 or len(text) > 350:
        return False
    if lang_code in ("zho_Hans", "zho_Hant", "yue_Hant"):
        return any(0x4E00 <= ord(c) <= 0x9FFF for c in text)
    if lang_code == "bod_Tibt":
        return any(0x0F00 <= ord(c) <= 0x0FFF for c in text)
    if lang_code == "uig_Arab":
        return any(0x0600 <= ord(c) <= 0x06FF for c in text)
    if lang_code == "hin_Deva":
        return any(0x0900 <= ord(c) <= 0x097F for c in text)
    if lang_code == "eng_Latn":
        return any("a" <= c.lower() <= "z" for c in text)
    return True


def download_flores(manifest: List[Dict]) -> Path:
    extract_dir = RAW_DIR / "flores200_dataset"
    if not FLORES_TAR.exists():
        print(f"Downloading FLORES-200 -> {FLORES_TAR}")
        req = urllib.request.Request(FLORES_URL, headers={"User-Agent": "snyptr-data/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(FLORES_TAR, "wb") as out:
            while chunk := r.read(1024 * 1024):
                out.write(chunk)
    if not extract_dir.exists():
        with tarfile.open(FLORES_TAR, "r:gz") as tf:
            tf.extractall(RAW_DIR)
    manifest.append({
        "dataset": "flores200",
        "file": str(FLORES_TAR),
        "bytes": FLORES_TAR.stat().st_size,
        "sha256": sha256_file(FLORES_TAR),
        "license": "CC BY-SA 4.0",
        "provenance": "human",
    })
    return extract_dir


def load_flores_split(flores_dir: Path, split: str) -> Dict[str, List[str]]:
    # Handle either flores200_dataset/dev/<lang>.dev or nested path
    candidates = [flores_dir / split, flores_dir / "flores200_dataset" / split]
    split_dir = next((c for c in candidates if c.exists()), None)
    if split_dir is None:
        raise FileNotFoundError(f"Could not locate FLORES {split} in {flores_dir}")
    data = {}
    for lang in FLORES_LANGS:
        fpath = split_dir / f"{lang}.{split}"
        lines = [norm_text(line) for line in fpath.read_text(encoding="utf-8").splitlines()]
        data[lang] = lines
    return data


def ingest_pilot_datasets(manifest: List[Dict]) -> List[Dict]:
    raw_pairs: List[Dict] = []

    # 1. Pangeanic Cantonese-English (CC BY 4.0)
    print("Ingesting Pangeanic/Cantonese-English-Machine-Translation-Corpus-text ...")
    pangeanic = load_dataset(
        "Pangeanic/Cantonese-English-Machine-Translation-Corpus-text",
        split="train",
    )
    print("  Pangeanic columns:", pangeanic.column_names, "rows:", len(pangeanic))
    sample_cap = 12000
    for idx, row in enumerate(pangeanic):
        if idx >= sample_cap:
            break
        # Inspect possible column names ('src'/'tgt' or 'yue'/'en' or 'translation')
        if "translation" in row and isinstance(row["translation"], dict):
            tr = row["translation"]
            yue = tr.get("yue") or tr.get("zh") or ""
            eng = tr.get("en") or ""
        else:
            keys = list(row.keys())
            yue = str(row.get("yue") or row.get("src") or row.get("Cantonese") or row.get(keys[0]) or "")
            eng = str(row.get("en") or row.get("eng") or row.get("tgt") or row.get("English") or row.get(keys[1]) or "")
        # Ensure yue actually has Han chars and eng has Latin (swap if needed)
        if has_expected_script(eng, "yue_Hant") and has_expected_script(yue, "eng_Latn"):
            yue, eng = eng, yue
        raw_pairs.append({
            "src_lang": "yue_Hant",
            "tgt_lang": "eng_Latn",
            "src": yue,
            "tgt": eng,
            "source_ds": "pangeanic_cantonese_en",
            "provenance": "mixed",
            "license": "CC BY 4.0",
        })
    manifest.append({
        "dataset": "Pangeanic/Cantonese-English-Machine-Translation-Corpus-text",
        "rows_sampled": min(len(pangeanic), sample_cap),
        "license": "CC BY 4.0",
        "provenance": "mixed",
    })

    # 2. agentlans/cantonese-chinese (CC BY-SA 4.0)
    print("Ingesting agentlans/cantonese-chinese ...")
    ag = load_dataset("agentlans/cantonese-chinese", split="train")
    print("  agentlans columns:", ag.column_names, "rows:", len(ag))
    for idx, row in enumerate(ag):
        if idx >= 12000:
            break
        yue = str(row.get("yue") or row.get("cantonese") or row.get("source") or "")
        zh = str(row.get("zh") or row.get("zh_hans") or row.get("mandarin") or row.get("simplified") or row.get("target") or "")
        if not yue or not zh:
            vals = [str(v) for v in row.values() if isinstance(v, str)]
            if len(vals) >= 2:
                yue, zh = vals[0], vals[-1]
        raw_pairs.append({
            "src_lang": "yue_Hant",
            "tgt_lang": "zho_Hans",
            "src": yue,
            "tgt": zh,
            "source_ds": "agentlans_yue_zh",
            "provenance": "mixed",
            "license": "CC BY-SA 4.0",
        })
    manifest.append({
        "dataset": "agentlans/cantonese-chinese",
        "rows_sampled": min(len(ag), 12000),
        "license": "CC BY-SA 4.0",
        "provenance": "mixed",
    })

    # 3. CMLI-NLP/CUTE-Datasets (CC BY 4.0) — stream first 8000 aligned lines (~2MB) to respect disk limits
    print("Streaming CMLI-NLP/CUTE-Datasets (first 8,000 aligned lines) ...")
    cute_dir = RAW_DIR / "cute"
    cute_dir.mkdir(parents=True, exist_ok=True)
    cute_files = {}
    TARGET_CUTE_LINES = 8000
    for code in ("bo", "uy", "zh", "en"):
        url = f"https://huggingface.co/datasets/CMLI-NLP/CUTE-Datasets/resolve/main/parallel-corpus/{code}.txt"
        out_path = cute_dir / f"{code}.txt"
        lines: List[str] = []
        req = urllib.request.Request(url, headers={"User-Agent": "snyptr-data/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            while len(lines) < TARGET_CUTE_LINES:
                raw_line = resp.readline()
                if not raw_line:
                    break
                lines.append(raw_line.decode("utf-8", errors="ignore").rstrip("\r\n"))
        out_path.write_text("\n".join(lines), encoding="utf-8")
        cute_files[code] = lines
        manifest.append({
            "dataset": f"CMLI-NLP/CUTE-Datasets/{code}",
            "file": str(out_path),
            "lines": len(lines),
            "bytes": out_path.stat().st_size,
            "sha256": sha256_file(out_path),
            "license": "CC BY 4.0",
            "provenance": "mixed",
        })

    n_cute = min(len(cute_files["bo"]), len(cute_files["uy"]), len(cute_files["zh"]), len(cute_files["en"]))
    for i in range(n_cute):
        bo, uy, zh, en = cute_files["bo"][i], cute_files["uy"][i], cute_files["zh"][i], cute_files["en"][i]
        raw_pairs.append({
            "src_lang": "bod_Tibt", "tgt_lang": "eng_Latn",
            "src": bo, "tgt": en,
            "source_ds": "cute_datasets", "provenance": "mixed", "license": "CC BY 4.0",
        })
        raw_pairs.append({
            "src_lang": "bod_Tibt", "tgt_lang": "zho_Hans",
            "src": bo, "tgt": zh,
            "source_ds": "cute_datasets", "provenance": "mixed", "license": "CC BY 4.0",
        })
        raw_pairs.append({
            "src_lang": "uig_Arab", "tgt_lang": "eng_Latn",
            "src": uy, "tgt": en,
            "source_ds": "cute_datasets", "provenance": "mixed", "license": "CC BY 4.0",
        })
        raw_pairs.append({
            "src_lang": "uig_Arab", "tgt_lang": "zho_Hans",
            "src": uy, "tgt": zh,
            "source_ds": "cute_datasets", "provenance": "mixed", "license": "CC BY 4.0",
        })

    # 4. Replay datasets (streamed): Helsinki-NLP/opus-100 + cfilt/iitb-english-hindi
    print("Streaming OPUS-100 en-zh replay ...")
    opus_zh = load_dataset("Helsinki-NLP/opus-100", "en-zh", split="train", streaming=True)
    for idx, row in enumerate(opus_zh):
        if idx >= 8000:
            break
        tr = row["translation"]
        raw_pairs.append({
            "src_lang": "zho_Hans", "tgt_lang": "eng_Latn",
            "src": tr["zh"], "tgt": tr["en"],
            "source_ds": "opus_100_enzh", "provenance": "human", "license": "OPUS mixed",
        })

    print("Streaming cfilt/iitb-english-hindi replay ...")
    iitb = load_dataset("cfilt/iitb-english-hindi", split="train", streaming=True)
    for idx, row in enumerate(iitb):
        if idx >= 8000:
            break
        tr = row["translation"]
        raw_pairs.append({
            "src_lang": "eng_Latn", "tgt_lang": "hin_Deva",
            "src": tr["en"], "tgt": tr["hi"],
            "source_ds": "iitb_en_hi", "provenance": "human", "license": "Open research",
        })

    print("Streaming OPUS-100 en-hi replay ...")
    opus_hi = load_dataset("Helsinki-NLP/opus-100", "en-hi", split="train", streaming=True)
    for idx, row in enumerate(opus_hi):
        if idx >= 5000:
            break
        tr = row["translation"]
        raw_pairs.append({
            "src_lang": "eng_Latn", "tgt_lang": "hin_Deva",
            "src": tr["en"], "tgt": tr["hi"],
            "source_ds": "opus_100_enhi", "provenance": "human", "license": "OPUS mixed",
        })

    return raw_pairs


def main() -> None:
    manifest: List[Dict] = []
    flores_dir = download_flores(manifest)
    flores_dev = load_flores_split(flores_dir, "dev")
    flores_devtest = load_flores_split(flores_dir, "devtest")

    # Build strict leakage set from ALL FLORES dev + devtest sentences across all languages
    leakage_keys: Set[str] = set()
    for split_dict in (flores_dev, flores_devtest):
        for lang, lines in split_dict.items():
            for line in lines:
                k = norm_key(line)
                if k:
                    leakage_keys.add(k)

    # Save held-out test_flores.jsonl (NEVER trained on) and val.jsonl
    eval_pairs = [
        ("zho_Hans", "hin_Deva"),
        ("zho_Hans", "eng_Latn"),
        ("yue_Hant", "hin_Deva"),
        ("yue_Hant", "eng_Latn"),
        ("zho_Hant", "hin_Deva"),
        ("bod_Tibt", "hin_Deva"),
        ("bod_Tibt", "eng_Latn"),
        ("uig_Arab", "hin_Deva"),
        ("uig_Arab", "eng_Latn"),
    ]

    with open(PROCESSED_DIR / "val.jsonl", "w", encoding="utf-8") as f:
        for s_lang, t_lang in eval_pairs:
            for s, t in zip(flores_dev[s_lang], flores_dev[t_lang]):
                f.write(json.dumps({"src_lang": s_lang, "tgt_lang": t_lang, "src": s, "tgt": t}, ensure_ascii=False) + "\n")

    with open(PROCESSED_DIR / "test_flores.jsonl", "w", encoding="utf-8") as f:
        for s_lang, t_lang in eval_pairs:
            for s, t in zip(flores_devtest[s_lang], flores_devtest[t_lang]):
                f.write(json.dumps({"src_lang": s_lang, "tgt_lang": t_lang, "src": s, "tgt": t}, ensure_ascii=False) + "\n")

    # Ingest, validate, deduplicate & remove leakage
    raw_pairs = ingest_pilot_datasets(manifest)

    stats = Counter()
    seen_pairs: Set[Tuple[str, str, str, str]] = set()
    by_direction: Dict[Tuple[str, str], List[Dict]] = {}

    for row in raw_pairs:
        stats["raw_total"] += 1
        src = norm_text(row["src"])
        tgt = norm_text(row["tgt"])
        sl = row["src_lang"]
        tl = row["tgt_lang"]

        if not has_expected_script(src, sl) or not has_expected_script(tgt, tl):
            stats["rejected_script_or_len"] += 1
            continue

        sk, tk = norm_key(src), norm_key(tgt)
        if sk in leakage_keys or tk in leakage_keys:
            stats["removed_leakage"] += 1
            continue

        dedup_id = (sl, tl, sk, tk)
        if dedup_id in seen_pairs:
            stats["removed_duplicates"] += 1
            continue
        seen_pairs.add(dedup_id)

        clean_row = {
            "src_lang": sl,
            "tgt_lang": tl,
            "src": src,
            "tgt": tgt,
            "source_ds": row["source_ds"],
            "provenance": row["provenance"],
        }
        by_direction.setdefault((sl, tl), []).append(clean_row)
        stats["kept_total"] += 1

    # Language-balanced sampling: cap per direction so high-resource sets don't overwhelm dialects
    CAP_PER_DIRECTION = 3500
    balanced_train: List[Dict] = []
    direction_counts: Dict[str, int] = {}
    for (sl, tl), rows in sorted(by_direction.items()):
        # Curriculum order: human provenance first, then mixed
        rows.sort(key=lambda r: 0 if r["provenance"] == "human" else 1)
        chosen = rows[:CAP_PER_DIRECTION]
        balanced_train.extend(chosen)
        direction_counts[f"{sl}->{tl}"] = len(chosen)

    train_path = PROCESSED_DIR / "train.jsonl"
    with open(train_path, "w", encoding="utf-8") as f:
        for r in balanced_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "stats": dict(stats),
        "balanced_train_total": len(balanced_train),
        "direction_counts": direction_counts,
        "val_flores_dev_per_pair": len(flores_dev["eng_Latn"]),
        "test_flores_devtest_per_pair": len(flores_devtest["eng_Latn"]),
    }
    (PROCESSED_DIR / "data_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (MANIFEST_DIR / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Data prep complete:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
