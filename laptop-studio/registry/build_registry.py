#!/usr/bin/env python3
"""
Phase B & C: Build the machine-readable dataset & model registry (CSV, JSON, SQLite)
covering all candidate resources from the Research & Engineering Brief, and verify live
HTTP / HuggingFace / GitHub repository status, license metadata, and download availability.
"""

import csv
import json
import os
import sqlite3
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent.parent
REGISTRY_DIR = ROOT / "registry"
REGISTRY_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class RegistryEntry:
    id: str
    canonical_name: str
    alternate_names: str
    language_variety: str
    language_family: str
    iso_639_3: str
    script: str
    region: str
    task_type: str  # ASR | parallel_translation | monolingual_text | pronunciation_lexicon | benchmark | pretrained_model | directory
    reported_size: str
    fields_schema: str
    source_url: str
    hf_or_gh_id: str
    license_declared: str
    commercial_use_status: str  # allowed | restricted | unknown | verify_required
    provenance: str  # human | machine_generated | mixed | metadata_only | model_weights
    download_method: str
    known_limitations: str
    maturity_level: str  # L0..L5
    pilot_approved: bool
    exclusion_reason: str
    live_http_status: str = "UNCHECKED"
    live_license_detected: str = ""
    live_verified_at: str = ""


CANDIDATES: List[RegistryEntry] = [
    # --- 3.1 YuBao ---
    RegistryEntry(
        id="yubao_github",
        canonical_name="YuBao Benchmark",
        alternate_names="Chinese Language Resources Protection Project",
        language_variety="Mandarin, Yue, Min, Hakka, Wu, Xiang, Gan (1,300+ sites)",
        language_family="Sinitic",
        iso_639_3="zho/yue/nan/hak/wuu/hsn/gan",
        script="Hans/Hant/IPA",
        region="China (1,300+ survey sites)",
        task_type="benchmark",
        reported_size="1,000 chars, 1,200 words, 50 sentences per site",
        fields_schema="site_id, variety, transcript, IPA, Mandarin, English",
        source_url="https://github.com/kalvinchang/yubao",
        hf_or_gh_id="gh:kalvinchang/yubao",
        license_declared="Verify repository license",
        commercial_use_status="verify_required",
        provenance="metadata_only",
        download_method="git clone / inspect README",
        known_limitations="Metadata/benchmark only; original audio requires separate access and may carry copyright restrictions.",
        maturity_level="L1",
        pilot_approved=False,
        exclusion_reason="Metadata only; original recordings carry copyright/access restrictions.",
    ),
    RegistryEntry(
        id="yubao_sites_hf",
        canonical_name="YuBao Site Metadata (HF)",
        alternate_names="kalbin/yubao_sites",
        language_variety="Multi-dialect Sinitic (1,300+ sites)",
        language_family="Sinitic",
        iso_639_3="zho",
        script="Hans/IPA",
        region="China",
        task_type="pronunciation_lexicon",
        reported_size="Metadata table",
        fields_schema="site metadata, coordinates, dialect group",
        source_url="https://huggingface.co/datasets/kalbin/yubao_sites",
        hf_or_gh_id="hf_ds:kalbin/yubao_sites",
        license_declared="Verify HF card",
        commercial_use_status="verify_required",
        provenance="metadata_only",
        download_method="huggingface_hub",
        known_limitations="No downloadable audio; reference taxonomy only.",
        maturity_level="L1",
        pilot_approved=False,
        exclusion_reason="Site metadata only; no aligned ASR/translation pairs.",
    ),
    RegistryEntry(
        id="yubao_videos_hf",
        canonical_name="YuBao Video Metadata (HF)",
        alternate_names="kalbin/yubao_videos",
        language_variety="Multi-dialect Sinitic",
        language_family="Sinitic",
        iso_639_3="zho",
        script="Hans/IPA",
        region="China",
        task_type="benchmark",
        reported_size="Metadata table",
        fields_schema="video metadata, transcripts, site refs",
        source_url="https://huggingface.co/datasets/kalbin/yubao_videos",
        hf_or_gh_id="hf_ds:kalbin/yubao_videos",
        license_declared="Verify HF card",
        commercial_use_status="verify_required",
        provenance="metadata_only",
        download_method="huggingface_hub",
        known_limitations="Metadata only; restricted video/audio redistribution.",
        maturity_level="L1",
        pilot_approved=False,
        exclusion_reason="Metadata only; restricted original media.",
    ),
    # --- 3.2 Large-scale speech datasets ---
    RegistryEntry(
        id="wenetspeech_yue",
        canonical_name="WenetSpeech-Yue",
        alternate_names="ASLP-lab/WenetSpeech-Yue",
        language_variety="Cantonese (Yue)",
        language_family="Sinitic",
        iso_639_3="yue",
        script="Hant/Hans",
        region="Guangdong / Hong Kong / Macau",
        task_type="ASR",
        reported_size="~21,800 hours",
        fields_schema="audio, transcript, speaker/domain tags",
        source_url="https://huggingface.co/datasets/ASLP-lab/WenetSpeech-Yue",
        hf_or_gh_id="hf_ds:ASLP-lab/WenetSpeech-Yue",
        license_declared="Verify HF dataset license (non-commercial/research clauses common)",
        commercial_use_status="verify_required",
        provenance="mixed",
        download_method="HF streaming / partial shard",
        known_limitations="Multi-terabyte corpus; exceeds 20 GB local Mac disk; license requires review.",
        maturity_level="L1",
        pilot_approved=False,
        exclusion_reason="Full corpus (~TB) exceeds 20 GB laptop disk; inspect sample/license separately.",
    ),
    RegistryEntry(
        id="wenetspeech_wu",
        canonical_name="WenetSpeech-Wu",
        alternate_names="ASLP-lab/WenetSpeech-Wu",
        language_variety="Wu (8 subdialects incl. Shanghainese, Suzhou, Wuxi, Ningbo)",
        language_family="Sinitic",
        iso_639_3="wuu",
        script="Hans",
        region="Jiangsu / Zhejiang / Shanghai",
        task_type="ASR",
        reported_size="~8,000 hours",
        fields_schema="audio, transcript, subdialect",
        source_url="https://huggingface.co/datasets/ASLP-lab/WenetSpeech-Wu",
        hf_or_gh_id="hf_ds:ASLP-lab/WenetSpeech-Wu",
        license_declared="Verify HF dataset license",
        commercial_use_status="verify_required",
        provenance="mixed",
        download_method="HF streaming",
        known_limitations="Multi-hundred GB audio; exceeds local laptop storage.",
        maturity_level="L1",
        pilot_approved=False,
        exclusion_reason="Full audio corpus exceeds 20 GB laptop disk.",
    ),
    RegistryEntry(
        id="wenetspeech_chuan",
        canonical_name="WenetSpeech-Chuan",
        alternate_names="ASLP-lab/WenetSpeech-Chuan",
        language_variety="Sichuanese (Southwestern Mandarin)",
        language_family="Sinitic",
        iso_639_3="cmn-chuan",
        script="Hans",
        region="Sichuan / Chongqing",
        task_type="ASR",
        reported_size="~10,013 hours",
        fields_schema="audio, transcript",
        source_url="https://huggingface.co/datasets/ASLP-lab/WenetSpeech-Chuan",
        hf_or_gh_id="hf_ds:ASLP-lab/WenetSpeech-Chuan",
        license_declared="Verify HF dataset license",
        commercial_use_status="verify_required",
        provenance="mixed",
        download_method="HF streaming",
        known_limitations="Multi-terabyte audio; exceeds local laptop storage.",
        maturity_level="L1",
        pilot_approved=False,
        exclusion_reason="Full audio corpus exceeds 20 GB laptop disk.",
    ),
    RegistryEntry(
        id="wenetspeech_mandarin",
        canonical_name="WenetSpeech",
        alternate_names="wenet-e2e/WenetSpeech",
        language_variety="Standard Mandarin",
        language_family="Sinitic",
        iso_639_3="cmn",
        script="Hans",
        region="China",
        task_type="ASR",
        reported_size="10,000+ hours",
        fields_schema="audio, transcript",
        source_url="https://github.com/wenet-e2e/WenetSpeech",
        hf_or_gh_id="gh:wenet-e2e/WenetSpeech",
        license_declared="CC BY 4.0 / Research",
        commercial_use_status="verify_required",
        provenance="mixed",
        download_method="GitHub instructions / HF",
        known_limitations="Too large for 20 GB local disk; covered already by pretrained SenseVoiceSmall.",
        maturity_level="L2",
        pilot_approved=False,
        exclusion_reason="Full audio too large for laptop disk; Mandarin ASR already L4 via SenseVoiceSmall.",
    ),
    RegistryEntry(
        id="chinavoices_challenge",
        canonical_name="ChinaVoices Challenge",
        alternate_names="ASLP-lab/ChinaVoices-Challenge",
        language_variety="15+ Chinese regional dialects",
        language_family="Sinitic",
        iso_639_3="zho",
        script="Hans",
        region="China",
        task_type="directory",
        reported_size="Catalogue / benchmark",
        fields_schema="challenge metadata & links",
        source_url="https://github.com/ASLP-lab/ChinaVoices-Challenge",
        hf_or_gh_id="gh:ASLP-lab/ChinaVoices-Challenge",
        license_declared="Verify repo",
        commercial_use_status="verify_required",
        provenance="human",
        download_method="git clone",
        known_limitations="Challenge portal; raw competition data gated by registration.",
        maturity_level="L1",
        pilot_approved=False,
        exclusion_reason="Discovery portal / gated challenge data.",
    ),
    RegistryEntry(
        id="kespeech",
        canonical_name="KeSpeech",
        alternate_names="KeSpeech/KeSpeech",
        language_variety="Mandarin + 8 subdialects (Beijing, Zhongyuan, Ji-Lu, Jiang-Huai, Lan-Yin, Dongbei, Southwest, Jiao-Liao)",
        language_family="Sinitic",
        iso_639_3="cmn",
        script="Hans",
        region="China (8 Mandarin dialect regions)",
        task_type="ASR",
        reported_size="~1,542 hours",
        fields_schema="audio, transcript, subdialect label",
        source_url="https://github.com/KeSpeech/KeSpeech",
        hf_or_gh_id="gh:KeSpeech/KeSpeech",
        license_declared="Research / custom agreement",
        commercial_use_status="restricted",
        provenance="human",
        download_method="Form/request",
        known_limitations="Requires dataset application/form & large storage.",
        maturity_level="L1",
        pilot_approved=False,
        exclusion_reason="Requires external application & exceeds local storage.",
    ),
    # --- 3.3 Cantonese text & translation ---
    RegistryEntry(
        id="abc_cantonese_en",
        canonical_name="ABC Cantonese-English Parallel Corpus",
        alternate_names="ayaka14732/abc-cantonese-parallel-corpus",
        language_variety="Cantonese ↔ English",
        language_family="Sinitic",
        iso_639_3="yue",
        script="Hant/Latn",
        region="Hong Kong / Cantonese",
        task_type="parallel_translation",
        reported_size="~14,000 sentence pairs (scraper scripts in repo)",
        fields_schema="extract.py / scrape.py (no data files committed in repo)",
        source_url="https://github.com/ayaka14732/abc-cantonese-parallel-corpus",
        hf_or_gh_id="gh:ayaka14732/abc-cantonese-parallel-corpus",
        license_declared="CC0-1.0",
        commercial_use_status="allowed",
        provenance="human",
        download_method="GitHub repo contains scraper scripts only; no prebuilt corpus",
        known_limitations="Repository contains scraping/extraction scripts only, not pre-packaged corpus text.",
        maturity_level="L1",
        pilot_approved=False,
        exclusion_reason="Repo hosts scraper scripts only; no committed parallel data files.",
    ),
    RegistryEntry(
        id="pangeanic_cantonese_en",
        canonical_name="Pangeanic Cantonese-English Sample",
        alternate_names="Pangeanic/Cantonese-English-Machine-Translation-Corpus-text",
        language_variety="Cantonese ↔ English",
        language_family="Sinitic",
        iso_639_3="yue",
        script="Hant/Latn",
        region="Cantonese",
        task_type="parallel_translation",
        reported_size="~150,000 pairs (train.parquet)",
        fields_schema="src, tgt",
        source_url="https://huggingface.co/datasets/Pangeanic/Cantonese-English-Machine-Translation-Corpus-text",
        hf_or_gh_id="hf_ds:Pangeanic/Cantonese-English-Machine-Translation-Corpus-text",
        license_declared="CC BY 4.0",
        commercial_use_status="allowed",
        provenance="mixed",
        download_method="huggingface datasets (train.parquet)",
        known_limitations="Sample release; inspect quality and deduplicate before training.",
        maturity_level="L3",
        pilot_approved=True,
        exclusion_reason="",
    ),
    RegistryEntry(
        id="hkallen_yue_zh",
        canonical_name="Cantonese-Chinese Parallel Corpus",
        alternate_names="HKAllen/cantonese-chinese-parallel-corpus",
        language_variety="Cantonese ↔ Standard Written Chinese",
        language_family="Sinitic",
        iso_639_3="yue",
        script="Hant/Hans",
        region="Hong Kong",
        task_type="parallel_translation",
        reported_size="~472,298 pairs (data-wiki.json)",
        fields_schema="cantonese, mandarin/written_zh",
        source_url="https://huggingface.co/datasets/HKAllen/cantonese-chinese-parallel-corpus",
        hf_or_gh_id="hf_ds:HKAllen/cantonese-chinese-parallel-corpus",
        license_declared="CC BY 4.0",
        commercial_use_status="allowed",
        provenance="mixed",
        download_method="huggingface datasets (data-wiki.json)",
        known_limitations="Cantonese-to-written-Chinese normalization; deduplicate carefully.",
        maturity_level="L3",
        pilot_approved=True,
        exclusion_reason="",
    ),
    RegistryEntry(
        id="botisan_yue_zh",
        canonical_name="Cantonese-Mandarin Translations",
        alternate_names="botisan-ai/cantonese-mandarin-translations",
        language_variety="Cantonese ↔ Mandarin (Synthetic)",
        language_family="Sinitic",
        iso_639_3="yue",
        script="Hant/Hans",
        region="Cantonese",
        task_type="parallel_translation",
        reported_size="Synthetic parallel corpus",
        fields_schema="yue, zh",
        source_url="https://huggingface.co/datasets/botisan-ai/cantonese-mandarin-translations",
        hf_or_gh_id="hf_ds:botisan-ai/cantonese-mandarin-translations",
        license_declared="Verify HF license",
        commercial_use_status="verify_required",
        provenance="machine_generated",
        download_method="huggingface datasets",
        known_limitations="Machine-translated; must NEVER be used as gold evaluation data.",
        maturity_level="L1",
        pilot_approved=False,
        exclusion_reason="Machine-generated synthetic data; excluded from gold pilot.",
    ),
    RegistryEntry(
        id="zeteng_yue_llm",
        canonical_name="Cantonese LLM Data",
        alternate_names="Zeteng/cantonese-llm-data",
        language_variety="Cantonese",
        language_family="Sinitic",
        iso_639_3="yue",
        script="Hant",
        region="Cantonese",
        task_type="monolingual_text",
        reported_size="Multi-subset",
        fields_schema="instruction/audio/text",
        source_url="https://huggingface.co/datasets/Zeteng/cantonese-llm-data",
        hf_or_gh_id="hf_ds:Zeteng/cantonese-llm-data",
        license_declared="Mixed subset licenses",
        commercial_use_status="verify_required",
        provenance="mixed",
        download_method="huggingface datasets",
        known_limitations="Mixed subsets require per-subset license audit.",
        maturity_level="L1",
        pilot_approved=False,
        exclusion_reason="Mixed instruction collection; per-subset audit required.",
    ),
    RegistryEntry(
        id="agentlans_yue_zh",
        canonical_name="Cantonese-Chinese Variants",
        alternate_names="agentlans/cantonese-chinese",
        language_variety="Cantonese / Traditional Chinese / Simplified Chinese",
        language_family="Sinitic",
        iso_639_3="yue",
        script="Hant/Hans",
        region="Cantonese",
        task_type="parallel_translation",
        reported_size="Three-way text collection",
        fields_schema="yue, hant, hans",
        source_url="https://huggingface.co/datasets/agentlans/cantonese-chinese",
        hf_or_gh_id="hf_ds:agentlans/cantonese-chinese",
        license_declared="Verify HF card",
        commercial_use_status="verify_required",
        provenance="mixed",
        download_method="huggingface datasets",
        known_limitations="Inspect fields & deduplicate against other Cantonese corpora.",
        maturity_level="L2",
        pilot_approved=True,
        exclusion_reason="",
    ),
    # --- 3.4 Minority-language corpora ---
    RegistryEntry(
        id="mc2_corpus",
        canonical_name="MC2 Minority Languages Corpus",
        alternate_names="pkupie/mc2_corpus",
        language_variety="Tibetan, Uyghur, Kazakh, Mongolian",
        language_family="Tibetic / Turkic / Mongolic",
        iso_639_3="bod/uig/kaz/mon",
        script="Tibt/Arab/Mong",
        region="Western/Northern China",
        task_type="monolingual_text",
        reported_size="Tibetan 2.2GB, Uyghur 736MB, Kazakh 937MB, Mongolian 970MB",
        fields_schema="monolingual text",
        source_url="https://huggingface.co/datasets/pkupie/mc2_corpus",
        hf_or_gh_id="hf_ds:pkupie/mc2_corpus",
        license_declared="Verify HF card / ACL 2024",
        commercial_use_status="verify_required",
        provenance="human",
        download_method="huggingface datasets",
        known_limitations="Monolingual pretraining text only, not parallel translation pairs.",
        maturity_level="L1",
        pilot_approved=False,
        exclusion_reason="Monolingual pretraining corpus; not aligned translation pairs.",
    ),
    RegistryEntry(
        id="cute_datasets",
        canonical_name="CUTE Parallel Datasets",
        alternate_names="CMLI-NLP/CUTE-Datasets",
        language_variety="Chinese, Uyghur, Tibetan, English",
        language_family="Sinitic / Turkic / Tibetic / Indo-European",
        iso_639_3="zho/uig/bod/eng",
        script="Hans/Arab/Tibt/Latn",
        region="China",
        task_type="parallel_translation",
        reported_size="~934k parallel lines per language",
        fields_schema="zh, uig/bod, eng",
        source_url="https://huggingface.co/datasets/CMLI-NLP/CUTE-Datasets",
        hf_or_gh_id="hf_ds:CMLI-NLP/CUTE-Datasets",
        license_declared="Verify HF card / COLING 2025",
        commercial_use_status="verify_required",
        provenance="mixed",
        download_method="huggingface datasets (streaming sample)",
        known_limitations="Check whether pairs are human vs machine-generated; stream sample for pilot.",
        maturity_level="L2",
        pilot_approved=True,
        exclusion_reason="",
    ),
    RegistryEntry(
        id="cino_large",
        canonical_name="CINO Large Minority PLM",
        alternate_names="hfl/cino-large",
        language_variety="Tibetan, Mongolian, Uyghur, Kazakh, Korean, Zhuang, Cantonese, Chinese",
        language_family="Multilingual",
        iso_639_3="bod/mon/uig/kaz/kor/zha/yue/zho",
        script="Multi",
        region="China",
        task_type="pretrained_model",
        reported_size="~340M encoder",
        fields_schema="XLM-R encoder weights",
        source_url="https://huggingface.co/hfl/cino-large",
        hf_or_gh_id="hf:hfl/cino-large",
        license_declared="Apache 2.0",
        commercial_use_status="allowed",
        provenance="model_weights",
        download_method="huggingface_hub",
        known_limitations="NLU encoder only, not a translation or speech model.",
        maturity_level="L1",
        pilot_approved=False,
        exclusion_reason="Encoder PLM only; cannot generate translations directly.",
    ),
    RegistryEntry(
        id="xbmu_mc",
        canonical_name="XBMU-MC Parallel Corpus",
        alternate_names="XBMU-MC",
        language_variety="Chinese-Tibetan, Chinese-Uyghur, Chinese-Mongolian",
        language_family="Sinitic / Tibetic / Turkic / Mongolic",
        iso_639_3="zho/bod/uig/mon",
        script="Hans/Tibt/Arab/Mong",
        region="China",
        task_type="parallel_translation",
        reported_size="21,579 samples",
        fields_schema="zh, minority_lang",
        source_url="https://opaj.napstic.cn/periodicalArticle/0120260401758240",
        hf_or_gh_id="",
        license_declared="Publication only",
        commercial_use_status="unknown",
        provenance="human",
        download_method="Publication reference only",
        known_limitations="Article link is not a direct downloadable dataset archive.",
        maturity_level="L0",
        pilot_approved=False,
        exclusion_reason="Publication entry only; no verified direct download.",
    ),
    # --- 4. Pretrained Models ---
    RegistryEntry(
        id="cn_multidialect_asr",
        canonical_name="ASLP-lab/CN-MultiDialect-ASR",
        alternate_names="Qwen3-ASR-1.7B Multi-Dialect",
        language_variety="Mandarin, English, Yue, Chuan, Wu, Minnan + 15 ChinaVoices dialects",
        language_family="Sinitic",
        iso_639_3="zho/yue/wuu/nan",
        script="Hans/Hant",
        region="China",
        task_type="pretrained_model",
        reported_size="~1.7B–2B params (~3.5 GB BF16)",
        fields_schema="Audio -> Dialect/Mandarin text",
        source_url="https://huggingface.co/ASLP-lab/CN-MultiDialect-ASR",
        hf_or_gh_id="hf:ASLP-lab/CN-MultiDialect-ASR",
        license_declared="Apache 2.0",
        commercial_use_status="allowed",
        provenance="model_weights",
        download_method="huggingface_hub / qwen-asr",
        known_limitations="Too large for current phone APK; runs on laptop MPS float16.",
        maturity_level="L3",
        pilot_approved=True,
        exclusion_reason="",
    ),
    RegistryEntry(
        id="sensevoice_small_int8",
        canonical_name="SenseVoiceSmall INT8 (Baseline ASR)",
        alternate_names="csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
        language_variety="Mandarin (zh), Cantonese (yue), English, Japanese, Korean",
        language_family="Multilingual",
        iso_639_3="zho/yue/eng/jpn/kor",
        script="Hans/Latn",
        region="Existing Phone Baseline",
        task_type="pretrained_model",
        reported_size="228 MB INT8 ONNX",
        fields_schema="80-mel Fbank LFR(7,6) -> CTC tokens + lang tag",
        source_url="https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
        hf_or_gh_id="hf:csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
        license_declared="FunASR / MIT-style",
        commercial_use_status="allowed",
        provenance="model_weights",
        download_method="Already bundled locally in APK assets",
        known_limitations="Strong Mandarin/Cantonese; limited on Wu/Minnan/Hakka/Tibetan.",
        maturity_level="L4",
        pilot_approved=True,
        exclusion_reason="",
    ),
    RegistryEntry(
        id="nllb_200_distilled_600m",
        canonical_name="Meta NLLB-200 Distilled 600M",
        alternate_names="facebook/nllb-200-distilled-600M",
        language_variety="200 languages incl. zho_Hans, zho_Hant, yue_Hant, hin_Deva, eng_Latn, bod_Tibt, uig_Arab",
        language_family="Multilingual",
        iso_639_3="200 codes",
        script="Multi",
        region="Existing Base Translator",
        task_type="pretrained_model",
        reported_size="600M params (~2.4 GB FP32 / 853 MB INT8 ONNX)",
        fields_schema="Seq2Seq BPE 256k",
        source_url="https://huggingface.co/facebook/nllb-200-distilled-600M",
        hf_or_gh_id="hf:facebook/nllb-200-distilled-600M",
        license_declared="CC BY-NC 4.0",
        commercial_use_status="restricted",
        provenance="model_weights",
        download_method="huggingface transformers / peft LoRA",
        known_limitations="CC BY-NC 4.0 (non-commercial); lacks explicit Wu/Minnan/Sichuanese language tokens.",
        maturity_level="L4",
        pilot_approved=True,
        exclusion_reason="",
    ),
    RegistryEntry(
        id="hunyuan_mt_7b",
        canonical_name="Tencent Hunyuan-MT-7B",
        alternate_names="tencent/Hunyuan-MT-7B",
        language_variety="Multilingual translation + Chinese varieties",
        language_family="Multilingual",
        iso_639_3="multi",
        script="Multi",
        region="Global",
        task_type="pretrained_model",
        reported_size="7B params (~14 GB BF16)",
        fields_schema="Causal MT LLM",
        source_url="https://huggingface.co/tencent/Hunyuan-MT-7B",
        hf_or_gh_id="hf:tencent/Hunyuan-MT-7B",
        license_declared="Tencent Hunyuan Community License",
        commercial_use_status="verify_required",
        provenance="model_weights",
        download_method="huggingface_hub",
        known_limitations="Exceeds 8 GB MacBook Air RAM and phone RAM.",
        maturity_level="L1",
        pilot_approved=False,
        exclusion_reason="7B weights (~14 GB) exceed 8 GB laptop RAM.",
    ),
    RegistryEntry(
        id="seamless_m4t_v2_large",
        canonical_name="SeamlessM4T v2 Large",
        alternate_names="facebook/seamless-m4t-v2-large",
        language_variety="Speech/Text translation",
        language_family="Multilingual",
        iso_639_3="multi",
        script="Multi",
        region="Global",
        task_type="pretrained_model",
        reported_size="2.3B params (~9 GB)",
        fields_schema="S2TT / T2TT",
        source_url="https://huggingface.co/facebook/seamless-m4t-v2-large",
        hf_or_gh_id="hf:facebook/seamless-m4t-v2-large",
        license_declared="CC BY-NC 4.0",
        commercial_use_status="restricted",
        provenance="model_weights",
        download_method="huggingface_hub",
        known_limitations="Non-commercial CC BY-NC 4.0; limited regional Sinitic dialect support.",
        maturity_level="L1",
        pilot_approved=False,
        exclusion_reason="Preserving existing NLLB+SenseVoice baseline architecture.",
    ),
    RegistryEntry(
        id="whisper_large_v3_turbo",
        canonical_name="Whisper large-v3-turbo",
        alternate_names="openai/whisper-large-v3-turbo",
        language_variety="Multilingual ASR",
        language_family="Multilingual",
        iso_639_3="multi",
        script="Multi",
        region="Global",
        task_type="pretrained_model",
        reported_size="809M params",
        fields_schema="Audio -> Text",
        source_url="https://huggingface.co/openai/whisper-large-v3-turbo",
        hf_or_gh_id="hf:openai/whisper-large-v3-turbo",
        license_declared="MIT",
        commercial_use_status="allowed",
        provenance="model_weights",
        download_method="huggingface_hub",
        known_limitations="Tends to normalize Chinese dialects into Mandarin text.",
        maturity_level="L2",
        pilot_approved=False,
        exclusion_reason="Normalizes dialect speech; SenseVoice + CN-MultiDialect-ASR preferred.",
    ),
    # --- 5. Benchmarks & Open Parallel Corpora ---
    RegistryEntry(
        id="flores_200",
        canonical_name="FLORES-200 Evaluation Benchmark",
        alternate_names="facebook/flores",
        language_variety="200+ languages incl. zho_Hans, zho_Hant, yue_Hant, bod_Tibt, uig_Arab, hin_Deva, eng_Latn",
        language_family="Multilingual",
        iso_639_3="200 codes",
        script="Multi",
        region="Global Benchmark",
        task_type="benchmark",
        reported_size="997 dev / 1,012 devtest sentences per language",
        fields_schema="sentence_<lang_code>",
        source_url="https://huggingface.co/datasets/Muennighoff/flores200",
        hf_or_gh_id="hf_ds:Muennighoff/flores200",
        license_declared="CC BY-SA 4.0",
        commercial_use_status="allowed",
        provenance="human",
        download_method="huggingface datasets / GitHub",
        known_limitations="Held-out benchmark: devtest must NEVER be used for training.",
        maturity_level="L4",
        pilot_approved=True,
        exclusion_reason="",
    ),
    RegistryEntry(
        id="opus_tatoeba_zh_hi_en",
        canonical_name="OPUS / Tatoeba Parallel Pairs (zh/yue/hin/eng)",
        alternate_names="Helsinki-NLP/opus-100 / Tatoeba",
        language_variety="Chinese ↔ English ↔ Hindi",
        language_family="Sinitic / Indo-European",
        iso_639_3="zho/hin/eng",
        script="Hans/Deva/Latn",
        region="OPUS Replay",
        task_type="parallel_translation",
        reported_size="Filtered replay subset",
        fields_schema="src, tgt",
        source_url="https://huggingface.co/datasets/Helsinki-NLP/opus-100",
        hf_or_gh_id="hf_ds:Helsinki-NLP/opus-100",
        license_declared="CC BY 2.0 / CC0 (varies by corpus)",
        commercial_use_status="allowed",
        provenance="human",
        download_method="huggingface datasets / OPUS",
        known_limitations="Filter strictly by language pair and corpus license; deduplicate against FLORES.",
        maturity_level="L3",
        pilot_approved=True,
        exclusion_reason="",
    ),
    RegistryEntry(
        id="wikihan",
        canonical_name="WikiHan Sinitic Cognate Lexicon",
        alternate_names="cmu-llab/wikihan",
        language_variety="8 Sinitic varieties (Beijing, Cantonese, Hokkien, Hakka, Shanghainese, Taiyuan Jin, Old Xiang, Nanchang Gan)",
        language_family="Sinitic",
        iso_639_3="zho/yue/nan/hak/wuu/cjy/hsn/gan",
        script="Hant/IPA",
        region="China",
        task_type="pronunciation_lexicon",
        reported_size="67,943 pronunciation entries, 21,227 cognate sets",
        fields_schema="character, variety, IPA",
        source_url="https://github.com/cmu-llab/wikihan",
        hf_or_gh_id="gh:cmu-llab/wikihan",
        license_declared="CC BY-SA 4.0 / verify",
        commercial_use_status="verify_required",
        provenance="human",
        download_method="git clone",
        known_limitations="Pronunciation/cognate lexicon only; not sentence translation pairs.",
        maturity_level="L2",
        pilot_approved=False,
        exclusion_reason="Lexicon/cognate resource only; not sentence parallel text.",
    ),
]


def check_live_status(entry: RegistryEntry) -> None:
    now = datetime.now(timezone.utc).isoformat()
    entry.live_verified_at = now
    ref = entry.hf_or_gh_id

    try:
        if ref.startswith("gh:"):
            repo = ref[3:]
            api_url = f"https://api.github.com/repos/{repo}"
            req = urllib.request.Request(api_url, headers={"User-Agent": "snyptr-audit/1.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                entry.live_http_status = f"HTTP {resp.status} OK"
                lic = (data.get("license") or {}).get("spdx_id") or ""
                entry.live_license_detected = lic or "Not specified in GitHub API"
                return
        if ref.startswith("hf_ds:") or ref.startswith("hf:"):
            is_ds = ref.startswith("hf_ds:")
            repo = ref.split(":", 1)[1]
            api_url = (
                f"https://huggingface.co/api/datasets/{repo}"
                if is_ds
                else f"https://huggingface.co/api/models/{repo}"
            )
            req = urllib.request.Request(api_url, headers={"User-Agent": "snyptr-audit/1.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                entry.live_http_status = f"HTTP {resp.status} OK"
                tags = data.get("tags") or []
                lics = [t.split(":", 1)[1] for t in tags if t.startswith("license:")]
                gated = data.get("gated", False)
                entry.live_license_detected = (
                    f"{','.join(lics) or 'unspecified'}"
                    + (" [GATED]" if gated else "")
                )
                return
        # Fallback HEAD/GET check
        req = urllib.request.Request(entry.source_url, headers={"User-Agent": "snyptr-audit/1.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            entry.live_http_status = f"HTTP {resp.status} OK"
    except urllib.error.HTTPError as e:
        entry.live_http_status = f"HTTP {e.code}"
    except Exception as e:
        entry.live_http_status = f"ERR: {type(e).__name__}"


def export_all(entries: List[RegistryEntry]) -> None:
    json_path = REGISTRY_DIR / "datasets.json"
    csv_path = REGISTRY_DIR / "datasets.csv"
    sqlite_path = REGISTRY_DIR / "registry.sqlite"

    rows = [asdict(e) for e in entries]
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    if sqlite_path.exists():
        sqlite_path.unlink()
    conn = sqlite3.connect(sqlite_path)
    cols = ", ".join(
        f"{k} INTEGER" if k == "pilot_approved" else f"{k} TEXT" for k in fieldnames
    )
    conn.execute(f"CREATE TABLE registry ({cols})")
    placeholders = ", ".join("?" for _ in fieldnames)
    for r in rows:
        vals = [1 if r[k] is True else (0 if r[k] is False else str(r[k])) for k in fieldnames]
        conn.execute(f"INSERT INTO registry VALUES ({placeholders})", vals)
    conn.commit()
    conn.close()
    print(f"Wrote {len(entries)} registry entries -> {json_path}, {csv_path}, {sqlite_path}")


if __name__ == "__main__":
    skip_live = os.environ.get("SKIP_LIVE_CHECK") == "1"
    if not skip_live:
        for item in CANDIDATES:
            check_live_status(item)
            print(f"  {item.id:28s} | {item.live_http_status:14s} | {item.live_license_detected}")
    export_all(CANDIDATES)
