#!/usr/bin/env python3
"""
Ingests verified open parallel corpora for Tibetan (Tendol/Bo-Eng-Machine-Transation +
billingsmoore) and Arunachal Pradesh border languages (Burmese, Assamese, Nepali, Manipuri),
filters by script purity & length, strips any overlap with FLORES-200 dev/devtest, and merges
with existing Chinese/Cantonese/English->Hindi training pairs into train_v2.jsonl.
"""

import json
import random
import re
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
RAW_FLORES = ROOT / "data" / "raw" / "flores200_dataset"

TENDOL_URL = "https://raw.githubusercontent.com/Tendol/Bo-Eng-Machine-Transation/main/data/bo-en.txt"
FOLIOS_RE = re.compile(r"\[[^\]]+\]")
MULTI_SPACE = re.compile(r"\s+")


def norm_text(s: str) -> str:
    return MULTI_SPACE.sub(" ", s.strip().lower())


def load_heldout_set() -> Set[str]:
    held: Set[str] = set()
    for sub in ("dev", "devtest"):
        d = RAW_FLORES / sub
        if not d.exists():
            continue
        for p in d.glob(f"*.{sub}"):
            for line in p.read_text(encoding="utf-8").splitlines():
                t = norm_text(line)
                if t:
                    held.add(t)
    return held


def script_ratio(text: str, lo: int, hi: int) -> float:
    letters = [c for c in text if not c.isspace() and not c.isdigit()]
    if not letters:
        return 0.0
    matched = sum(1 for c in letters if lo <= ord(c) <= hi)
    return matched / len(letters)


def english_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    lat = sum(1 for c in letters if ("a" <= c.lower() <= "z"))
    return lat / len(letters)


def clean_pair(src: str, tgt: str, lo: int, hi: int, held: Set[str], min_ratio: float = 0.50) -> Tuple[str, str] | None:
    s = FOLIOS_RE.sub("", src).strip()
    t = FOLIOS_RE.sub("", tgt).strip()
    if not (10 <= len(s) <= 160 and 8 <= len(t) <= 180):
        return None
    if script_ratio(s, lo, hi) < min_ratio:
        return None
    if english_ratio(t) < 0.70:
        return None
    if norm_text(s) in held or norm_text(t) in held:
        return None
    return s, t


def main():
    rng = random.Random(42)
    held = load_heldout_set()
    print(f"Loaded {len(held)} held-out FLORES strings to exclude.", flush=True)

    rows: List[Dict] = []
    seen_pairs: Set[Tuple[str, str, str, str]] = set()

    def add_row(src: str, tgt: str, src_lang: str, tgt_lang: str, source: str, prov: str = "human"):
        key = (src_lang, tgt_lang, norm_text(src), norm_text(tgt))
        if key in seen_pairs:
            return False
        seen_pairs.add(key)
        rows.append({
            "src": src.strip(),
            "tgt": tgt.strip(),
            "src_lang": src_lang,
            "tgt_lang": tgt_lang,
            "source": source,
            "provenance": prov,
        })
        return True

    # 1. Keep existing balanced Chinese / Cantonese / English->Hindi train.jsonl
    base_train = PROC_DIR / "train.jsonl"
    base_count = 0
    for line in base_train.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if add_row(r["src"], r["tgt"], r["src_lang"], r["tgt_lang"], r.get("source", "base_v1"), r.get("provenance", "human")):
            base_count += 1
    print(f"Retained {base_count} base v1 pairs.", flush=True)

    # 2. Tendol/Bo-Eng-Machine-Transation (bo-en.txt) -> up to 2200 concise Tibetan->English pairs
    print("Streaming Tendol/Bo-Eng-Machine-Transation...", flush=True)
    tendol_cache = ROOT / "data" / "raw" / "tendol_bo_en.txt"
    if not tendol_cache.exists():
        req = urllib.request.Request(TENDOL_URL, headers={"User-Agent": "SNYPTR-DataIngest/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            tendol_cache.write_bytes(resp.read())
    tendol_cands = []
    for line in tendol_cache.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            cleaned = clean_pair(parts[0], parts[1], 0x0F00, 0x0FFF, held, min_ratio=0.60)
            if cleaned:
                tendol_cands.append(cleaned)
    rng.shuffle(tendol_cands)
    t_cnt = 0
    for s, t in tendol_cands[:2200]:
        if add_row(s, t, "bod_Tibt", "eng_Latn", "Tendol/Bo-Eng-Machine-Transation"):
            t_cnt += 1
    print(f"Added {t_cnt} Tendol Tibetan->English pairs.", flush=True)

    # 3. billingsmoore/tibetan-to-english-translation-dataset -> up to 2200 pairs
    print("Streaming billingsmoore/tibetan-to-english-translation-dataset...", flush=True)
    ds_bo = load_dataset("billingsmoore/tibetan-to-english-translation-dataset", split="train", streaming=True)
    b_cnt = 0
    for r in ds_bo:
        if b_cnt >= 2200:
            break
        cleaned = clean_pair(r.get("tibetan", ""), r.get("english", ""), 0x0F00, 0x0FFF, held, min_ratio=0.55)
        if cleaned and add_row(cleaned[0], cleaned[1], "bod_Tibt", "eng_Latn", "billingsmoore/bo-en"):
            b_cnt += 1
    print(f"Added {b_cnt} billingsmoore Tibetan->English pairs.", flush=True)

    # 4. Burmese (Archx64/english-burmese-parallel) -> up to 2500 pairs (Tirap/Changlang/Longding border)
    print("Streaming Archx64/english-burmese-parallel...", flush=True)
    ds_my = load_dataset("Archx64/english-burmese-parallel", split="train", streaming=True)
    my_cnt = 0
    for r in ds_my:
        if my_cnt >= 2500:
            break
        cleaned = clean_pair(r.get("my", ""), r.get("en", ""), 0x1000, 0x109F, held, min_ratio=0.55)
        if cleaned and add_row(cleaned[0], cleaned[1], "mya_Mymr", "eng_Latn", "Archx64/en-my"):
            my_cnt += 1
    print(f"Added {my_cnt} Burmese->English pairs.", flush=True)

    # 5. Assamese (ai4bharat/samanantar as) -> up to 2500 pairs (Arunachal foothills)
    print("Streaming ai4bharat/samanantar (as)...", flush=True)
    ds_as = load_dataset("ai4bharat/samanantar", "as", split="train", streaming=True)
    as_cnt = 0
    for r in ds_as:
        if as_cnt >= 2500:
            break
        cleaned = clean_pair(r.get("tgt", ""), r.get("src", ""), 0x0980, 0x09FF, held, min_ratio=0.55)
        if cleaned and add_row(cleaned[0], cleaned[1], "asm_Beng", "eng_Latn", "ai4bharat/samanantar-as"):
            as_cnt += 1
    print(f"Added {as_cnt} Assamese->English pairs.", flush=True)

    # 6. Nepali (CohleM/english-to-nepali) -> up to 2000 pairs
    print("Streaming CohleM/english-to-nepali...", flush=True)
    ds_ne = load_dataset("CohleM/english-to-nepali", split="train", streaming=True)
    ne_cnt = 0
    for r in ds_ne:
        if ne_cnt >= 2000:
            break
        cleaned = clean_pair(r.get("ne", ""), r.get("en", ""), 0x0900, 0x097F, held, min_ratio=0.55)
        if cleaned and add_row(cleaned[0], cleaned[1], "npi_Deva", "eng_Latn", "CohleM/en-ne"):
            ne_cnt += 1
    print(f"Added {ne_cnt} Nepali->English pairs.", flush=True)

    # 7. Manipuri / Meitei (Sourabh2/Manipuri_English_to_mni) -> up to 2000 pairs
    print("Streaming Sourabh2/Manipuri_English_to_mni...", flush=True)
    ds_mni = load_dataset("Sourabh2/Manipuri_English_to_mni", split="train", streaming=True)
    mni_cnt = 0
    for r in ds_mni:
        if mni_cnt >= 2000:
            break
        cleaned = clean_pair(r.get("target", ""), r.get("source", ""), 0x0980, 0x09FF, held, min_ratio=0.50)
        if cleaned and add_row(cleaned[0], cleaned[1], "mni_Beng", "eng_Latn", "Sourabh2/mni-en"):
            mni_cnt += 1
    print(f"Added {mni_cnt} Manipuri->English pairs.", flush=True)

    out_path = PROC_DIR / "train_v2.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts = Counter(f"{r['src_lang']}->{r['tgt_lang']}" for r in rows)
    report = {
        "total_rows": len(rows),
        "direction_counts": dict(sorted(counts.items())),
        "heldout_flores_strings": len(held),
    }
    (PROC_DIR / "data_report_v2.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("DONE:", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
