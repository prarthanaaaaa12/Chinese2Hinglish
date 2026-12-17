#!/usr/bin/env python3
"""
SNYPTR Translator — Laptop Studio & Coverage Dashboard (FastAPI + WebSocket)
Runs completely locally on this laptop:
  - Browser 16kHz Mic WebSocket (/ws/audio) -> Silero VAD -> SenseVoice INT8 -> Strict ZH/Dialect Gate -> LoRA NLLB-200 -> Roman Hindi + English
  - Direct Text & Audio File testing (/api/translate_text, /api/translate_file)
  - End-of-session logging (Session 1, 2...) with soft-delete vault (/api/sessions/*)
  - Dataset Registry & Baseline-vs-LoRA Evaluation Dashboard (/api/dashboard)
"""

import asyncio
import json
import sys
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import librosa
import numpy as np
import torch
from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from peft import PeftModel
from pydantic import BaseModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "laptop_app"))

from asr_pipeline import (  # noqa: E402
    MultiRegionAsrRouter,
    SenseVoiceRunner,
    SileroVadRunner,
    check_script_gate,
    check_zh_gate,
    highpass_120hz,
    passes_acoustic_gate,
)
from roman_hindi import to_roman_hindi  # noqa: E402

V3_NLLB_DIR = ROOT / "checkpoints" / "nllb-bo-en-snyptr-v3"
MARIAN_ZH_EN_DIR = ROOT / "checkpoints" / "opus-mt-zh-en-snyptr"
MODEL_ID = str(V3_NLLB_DIR) if V3_NLLB_DIR.exists() else "facebook/nllb-200-distilled-600M"
ADAPTER_V2 = ROOT / "checkpoints" / "nllb-dialect-lora-v2"
ADAPTER_V1 = ROOT / "checkpoints" / "nllb-dialect-lora-v1"
ADAPTER_DIR = V3_NLLB_DIR if V3_NLLB_DIR.exists() else (ADAPTER_V2 if ADAPTER_V2.exists() else ADAPTER_V1)

LANG_TAG_TO_NLLB = {
    "<|zh|>": "zho_Hans",
    "<|yue|>": "yue_Hant",
    "<|bo|>": "bod_Tibt",
    "<|dz|>": "dzo_Tibt",
    "<|my|>": "mya_Mymr",
    "<|as|>": "asm_Beng",
    "<|ne|>": "npi_Deva",
}

TARGET_TEXT_LANGS = {
    "zho_Hans": ("zh", "han"),
    "zho_Hant": ("zh", "han"),
    "yue_Hant": ("yue", "han"),
    "bod_Tibt": ("bo", "script"),
    "dzo_Tibt": ("dz", "script"),
    "mya_Mymr": ("my", "script"),
    "asm_Beng": ("as", "script"),
    "npi_Deva": ("ne", "script"),
    "mni_Beng": ("mni", "raw"),
    "kac_Latn": ("kac", "raw"),
    "lus_Latn": ("lus", "raw"),
    "uig_Arab": ("ug", "raw"),
}

PIVOT_EN_LANGS = {
    "yue_Hant", "bod_Tibt", "dzo_Tibt",
    "asm_Beng", "npi_Deva", "mni_Beng", "kac_Latn", "lus_Latn",
}
LOGS_DIR = ROOT / "laptop_app" / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
INDEX_FILE = LOGS_DIR / "sessions_index.json"

app = FastAPI(title="SNYPTR Translator Laptop Studio")
STATIC_DIR = ROOT / "laptop_app" / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class EngineManager:
    def __init__(self):
        self.device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        self.vad = SileroVadRunner()
        self.sensevoice = SenseVoiceRunner()
        self.asr = MultiRegionAsrRouter(self.sensevoice, device=str(self.device))
        self.tokenizer = None
        self.base_model = None
        self.lora_model = None
        self.bo_model = None
        self.marian_tok = None
        self.marian_model = None
        self.load_lock = asyncio.Lock()

    def ensure_mt_loaded(self):
        if self.tokenizer is not None:
            return
        print(f"Loading SNYPTR multi-region translation models on {self.device}...")
        mt_dtype = torch.float16 if self.device.type == "mps" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
        if V3_NLLB_DIR.exists():
            self.base_model = AutoModelForSeq2SeqLM.from_pretrained(
                str(V3_NLLB_DIR), dtype=mt_dtype, local_files_only=True
            ).to(self.device).eval()
            self.bo_model = self.base_model
        else:
            base = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, dtype=mt_dtype, local_files_only=True)
            if ADAPTER_DIR.exists():
                self.lora_model = PeftModel.from_pretrained(base, str(ADAPTER_DIR)).to(self.device)
                self.lora_model.eval()
                self.base_model = None
            else:
                self.base_model = base.to(self.device).eval()
        if MARIAN_ZH_EN_DIR.exists():
            self.marian_tok = AutoTokenizer.from_pretrained(str(MARIAN_ZH_EN_DIR), local_files_only=True)
            self.marian_model = AutoModelForSeq2SeqLM.from_pretrained(
                str(MARIAN_ZH_EN_DIR), dtype=mt_dtype, local_files_only=True
            ).to(self.device).eval()

    def ensure_bo_loaded(self):
        self.ensure_mt_loaded()
        if self.bo_model is not None:
            return
        self.bo_model = self.base_model or self.lora_model

    def translate_zh_en_marian(self, text: str) -> str:
        self.ensure_mt_loaded()
        if self.marian_model is None or self.marian_tok is None:
            return self.translate(text, "zho_Hans", "eng_Latn", use_lora=True)
        inputs = self.marian_tok(text, return_tensors="pt", truncation=True, max_length=96).to(self.device)
        with torch.no_grad():
            gen = self.marian_model.generate(**inputs, max_new_tokens=56, num_beams=1)
        return self.marian_tok.batch_decode(gen, skip_special_tokens=True)[0].strip()

    def translate_tibetan_en(self, text: str) -> str:
        self.ensure_bo_loaded()
        self.tokenizer.src_lang = "bod_Tibt"
        forced_bos = self.tokenizer.convert_tokens_to_ids("eng_Latn")
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(self.device)
        with torch.no_grad():
            gen = self.bo_model.generate(
                **inputs,
                forced_bos_token_id=forced_bos,
                max_new_tokens=56,
                num_beams=1,
                no_repeat_ngram_size=3,
                repetition_penalty=1.15,
            )
        return self.tokenizer.batch_decode(gen, skip_special_tokens=True)[0].strip()

    def translate(self, text: str, src_lang: str, tgt_lang: str, use_lora: bool = True) -> str:
        self.ensure_mt_loaded()
        self.tokenizer.src_lang = src_lang
        forced_bos = self.tokenizer.convert_tokens_to_ids(tgt_lang)
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(self.device)

        if self.lora_model is not None:
            if use_lora:
                with torch.no_grad():
                    gen = self.lora_model.generate(
                        **inputs,
                        forced_bos_token_id=forced_bos,
                        max_new_tokens=48,
                        num_beams=1,
                        no_repeat_ngram_size=3,
                        repetition_penalty=1.15,
                    )
            else:
                with self.lora_model.disable_adapter(), torch.no_grad():
                    gen = self.lora_model.generate(
                        **inputs,
                        forced_bos_token_id=forced_bos,
                        max_new_tokens=48,
                        num_beams=1,
                        no_repeat_ngram_size=3,
                        repetition_penalty=1.15,
                    )
        else:
            with torch.no_grad():
                gen = self.base_model.generate(
                    **inputs,
                    forced_bos_token_id=forced_bos,
                    max_new_tokens=48,
                    num_beams=1,
                    no_repeat_ngram_size=3,
                    repetition_penalty=1.15,
                )
        return self.tokenizer.batch_decode(gen, skip_special_tokens=True)[0].strip()

    def translate_full(self, text: str, src_lang: str, use_lora: bool = True, route: str = "auto", include_en: bool = True) -> Dict:
        t0 = time.perf_counter()
        if src_lang in ("zho_Hans", "zho_Hant", "yue_Hant") and use_lora and MARIAN_ZH_EN_DIR.exists():
            eng = self.translate_zh_en_marian(text)
            hi_deva = ""
            zh_pivot = ""
        elif src_lang in ("bod_Tibt", "dzo_Tibt") and use_lora and route in ("auto", "pivot_en", "direct"):
            eng = self.translate_tibetan_en(text)
            hi_deva = ""
            zh_pivot = ""
        else:
            eng = self.translate(text, src_lang, "eng_Latn", use_lora=use_lora)
            hi_deva = ""
            zh_pivot = ""
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "source": text,
            "src_lang": src_lang,
            "hindi_deva": hi_deva,
            "roman_hindi": to_roman_hindi(hi_deva),
            "english": eng,
            "pivot_zh": zh_pivot,
            "ms": ms,
        }


engines = EngineManager()


# --- Session Storage (End-of-session commit + soft delete vault) ---
def _load_index() -> Dict:
    if INDEX_FILE.exists():
        return json.loads(INDEX_FILE.read_text(encoding="utf-8"))
    return {"next_session": 1, "sessions": []}


def _save_index(idx: Dict) -> None:
    INDEX_FILE.write_text(json.dumps(idx, indent=2, ensure_ascii=False), encoding="utf-8")


class SaveSessionRequest(BaseModel):
    turns: List[Dict]
    started_at: str


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/status")
def status():
    return {
        "device": str(engines.device),
        "lora_available": ADAPTER_DIR.exists(),
        "models_ready": engines.tokenizer is not None,
    }


@app.post("/api/warmup")
async def warmup():
    async with engines.load_lock:
        await asyncio.to_thread(engines.ensure_mt_loaded)
    return {"ok": True, "lora_available": ADAPTER_DIR.exists(), "device": str(engines.device)}


class TextTranslateReq(BaseModel):
    text: str
    src_lang: str = "zho_Hans"
    use_lora: bool = True
    route: str = "direct"


@app.post("/api/translate_text")
async def translate_text(req: TextTranslateReq):
    txt = req.text.strip()
    if not txt:
        return {"accepted": False, "abstain_reason": "empty_input"}
    if req.src_lang not in TARGET_TEXT_LANGS:
        return {"accepted": False, "abstain_reason": f"unsupported_lang:{req.src_lang}"}
    iso, gate_kind = TARGET_TEXT_LANGS[req.src_lang]
    if gate_kind == "han":
        ok, _ratio, reason = check_zh_gate(txt, min_ratio=0.60, min_chars=1)
        if not ok:
            return {"accepted": False, "abstain_reason": f"abstained:{reason}"}
    elif gate_kind == "script":
        ok, reason = check_script_gate(txt, iso, min_ratio=0.45, min_chars=2)
        if not ok:
            return {"accepted": False, "abstain_reason": f"abstained:{reason}"}
    res = await asyncio.to_thread(engines.translate_full, txt, req.src_lang, req.use_lora, req.route)
    res["accepted"] = True
    return res


@app.post("/api/translate_file")
async def translate_file(
    file: UploadFile = File(...),
    use_lora: bool = Form(True),
    route: str = Form("auto"),
):
    tmp = LOGS_DIR / f"upload_{int(time.time())}_{Path(file.filename or 'audio.wav').name}"
    content = await file.read()
    tmp.write_bytes(content)
    try:
        audio, _ = librosa.load(str(tmp), sr=16000, mono=True)
        outcome = await asyncio.to_thread(engines.asr.transcribe, audio)
        if not outcome.accepted:
            return {
                "accepted": False,
                "lang_tag": outcome.lang_tag,
                "confidence": round(outcome.lang_confidence, 3),
                "abstain_reason": outcome.abstain_reason,
                "raw_asr": outcome.text,
            }
        src_code = LANG_TAG_TO_NLLB.get(outcome.lang_tag, "zho_Hans")
        tr = await asyncio.to_thread(engines.translate_full, outcome.text, src_code, use_lora, route)
        tr.update({
            "accepted": True,
            "lang_tag": outcome.lang_tag,
            "confidence": round(outcome.lang_confidence, 3),
        })
        return tr
    finally:
        tmp.unlink(missing_ok=True)


@app.get("/api/sessions")
def list_sessions():
    idx = _load_index()
    out = []
    for meta in reversed(idx["sessions"]):
        s_file = LOGS_DIR / f"session_{meta['num']:04d}.jsonl"
        turns = []
        if s_file.exists():
            turns = [json.loads(line) for line in s_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        out.append({**meta, "turns": turns})
    return {"sessions": out}


@app.post("/api/sessions/commit")
def commit_session(req: SaveSessionRequest):
    idx = _load_index()
    num = idx["next_session"]
    idx["next_session"] = num + 1
    meta = {
        "num": num,
        "title": f"Session {num}",
        "started_at": req.started_at,
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "deleted": False,
    }
    idx["sessions"].append(meta)
    _save_index(idx)
    s_file = LOGS_DIR / f"session_{num:04d}.jsonl"
    with open(s_file, "w", encoding="utf-8") as f:
        for t in req.turns:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    return {"ok": True, "session": meta}


@app.post("/api/sessions/delete_visible")
def delete_visible_sessions():
    idx = _load_index()
    for s in idx["sessions"]:
        s["deleted"] = True
    _save_index(idx)
    return {"ok": True}


@app.get("/api/dashboard")
def dashboard_data():
    reg_path = ROOT / "registry" / "datasets.json"
    registry = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else []
    data_rep_path = ROOT / "data" / "processed" / "data_report.json"
    data_rep = json.loads(data_rep_path.read_text(encoding="utf-8")) if data_rep_path.exists() else {}
    base_eval_path = ROOT / "reports" / "baseline_eval.json"
    lora_eval_path = ROOT / "reports" / "lora_eval.json"
    return {
        "registry": registry,
        "data_report": data_rep,
        "baseline_eval": json.loads(base_eval_path.read_text(encoding="utf-8")) if base_eval_path.exists() else None,
        "lora_eval": json.loads(lora_eval_path.read_text(encoding="utf-8")) if lora_eval_path.exists() else None,
    }


@app.websocket("/ws/audio")
async def audio_ws(ws: WebSocket):
    await ws.accept()
    qs = urllib.parse.parse_qs(ws.url.query)
    use_lora = qs.get("use_lora", ["true"])[0].lower() == "true"
    route = qs.get("route", ["auto"])[0]

    engines.vad.reset()
    pre_roll: List[np.ndarray] = []
    active: List[np.ndarray] = []
    in_speech = False
    onset_streak = 0
    speech_frames = 0
    silence_frames = 0
    noise_floor_rms = 0.005
    buf = np.zeros(0, dtype=np.float32)

    async def process_segment(audio_seg: np.ndarray, floor_rms: float):
        ok_ac, ac_reason = passes_acoustic_gate(audio_seg, floor_rms)
        if not ok_ac:
            await ws.send_json({
                "type": "abstain",
                "lang_tag": "<|noise|>",
                "confidence": 0.0,
                "reason": ac_reason,
            })
            return

        outcome = await asyncio.to_thread(engines.asr.transcribe, audio_seg)
        if not outcome.accepted:
            await ws.send_json({
                "type": "abstain",
                "lang_tag": outcome.lang_tag,
                "confidence": round(outcome.lang_confidence, 3),
                "reason": outcome.abstain_reason,
            })
            return

        await ws.send_json({"type": "status", "detail": "TRANSLATING"})
        src_code = LANG_TAG_TO_NLLB.get(outcome.lang_tag, "zho_Hans")
        tr = await asyncio.to_thread(engines.translate_full, outcome.text, src_code, use_lora, route, False)
        # Guard against degenerate punctuation-only outputs like ". . . . ."
        if not any(c.isalnum() or ord(c) >= 0x0900 for c in tr.get("hindi_deva", "")):
            await ws.send_json({
                "type": "abstain",
                "lang_tag": outcome.lang_tag,
                "confidence": round(outcome.lang_confidence, 3),
                "reason": "degenerate_translation_output",
            })
            return
        tr.update({
            "type": "turn",
            "lang_tag": outcome.lang_tag,
            "confidence": round(outcome.lang_confidence, 3),
            "ts": datetime.now(timezone.utc).isoformat(),
        })
        await ws.send_json(tr)
        await ws.send_json({"type": "status", "detail": "LISTENING"})

    try:
        await ws.send_json({"type": "status", "detail": "LISTENING"})
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if "bytes" in msg and msg["bytes"]:
                pcm16 = np.frombuffer(msg["bytes"], dtype=np.int16).astype(np.float32) / 32768.0
                filtered = highpass_120hz(pcm16)
                buf = np.concatenate([buf, filtered])
                while len(buf) >= 512:
                    chunk = buf[:512]
                    buf = buf[512:]
                    rms = float(np.sqrt(np.mean(chunk ** 2)))
                    prob = engines.vad.predict(chunk)
                    await ws.send_json({"type": "level", "rms": rms})

                    if not in_speech:
                        # Track ambient fan/room noise floor during non-speech
                        if prob < 0.35:
                            noise_floor_rms = 0.96 * noise_floor_rms + 0.04 * rms
                        pre_roll.append(chunk)
                        if len(pre_roll) > 8:
                            pre_roll.pop(0)
                        if prob >= 0.45 and rms >= max(0.003, noise_floor_rms * 1.15):
                            onset_streak += 1
                            if onset_streak >= 2:
                                in_speech = True
                                onset_streak = 0
                                silence_frames = 0
                                speech_frames = 2
                                active = list(pre_roll)
                                pre_roll.clear()
                                await ws.send_json({"type": "status", "detail": "SPEECH"})
                        else:
                            onset_streak = 0
                    else:
                        active.append(chunk)
                        if prob >= 0.38:
                            silence_frames = 0
                            speech_frames += 1
                        else:
                            silence_frames += 1

                        # 9 silence frames = ~288 ms natural phrase end for low-latency real-time streaming
                        if silence_frames >= 9 or len(active) >= 95:
                            density = speech_frames / max(len(active), 1)
                            if len(active) >= 10 and density >= 0.25:
                                seg = np.concatenate(active)
                                await process_segment(seg, noise_floor_rms)
                            if silence_frames >= 9:
                                in_speech = False
                                active.clear()
                                speech_frames = 0
                                silence_frames = 0
                                await ws.send_json({"type": "status", "detail": "LISTENING"})
                            else:
                                active = active[-4:]
                                speech_frames = len(active)
                                silence_frames = 0
                                engines.vad.reset()
            elif "text" in msg and msg["text"]:
                cfg = json.loads(msg["text"])
                if "use_lora" in cfg:
                    use_lora = bool(cfg["use_lora"])
                if "route" in cfg:
                    route = str(cfg["route"])
    except WebSocketDisconnect:
        pass
