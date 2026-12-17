"""
On-laptop DSP Noise Filter + Silero VAD + SenseVoice INT8 ONNX + Strict Chinese/Dialect Gate.
Filters out laptop fan rumble (<150 Hz), high-frequency bird chirps (>3.5 kHz),
and low-SNR ambient noise before SenseVoice inference.
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort

_REPO_MODELS = Path(__file__).resolve().parent.parent.parent / "android-app" / "app" / "src" / "main" / "assets" / "models"
ASSETS_MODELS = Path(os.environ.get("SNYPTR_ASSETS_MODELS", str(_REPO_MODELS)))
SILERO_PATH = ASSETS_MODELS / "silero" / "silero_vad.onnx"
GTCRN_PATH = ASSETS_MODELS / "gtcrn" / "gtcrn_simple.onnx"
SENSEVOICE_MODEL = ASSETS_MODELS / "sensevoice" / "model.int8.onnx"
SENSEVOICE_TOKENS = ASSETS_MODELS / "sensevoice" / "tokens.txt"

CHINESE_DIALECT_TAGS = {"<|zh|>", "<|yue|>", "<|minnan|>", "<|wuyu|>", "<|dialect|>"}
NOISE_EVENT_TAGS = {
    "<|BGM|>", "<|Laughter|>", "<|Applause|>", "<|Cry|>",
    "<|Sneeze|>", "<|Breath|>", "<|Cough|>", "<|Speech_Noise|>",
}
FILLER_CHARS = set("嗯啊哦喂唉呃嘅系呢吗吧呀哈噢嘿哼诶啦嘛喔的了")


def is_han(ch: str) -> bool:
    o = ord(ch)
    return (0x4E00 <= o <= 0x9FFF) or (0x3400 <= o <= 0x4DBF) or (0xF900 <= o <= 0xFAFF)


def highpass_120hz(samples: np.ndarray, sr: int = 16000) -> np.ndarray:
    """First-order RC high-pass filter (~120 Hz cutoff) to remove laptop fan hum & DC offset."""
    if len(samples) < 2:
        return samples
    alpha = 1.0 / (1.0 + (2.0 * np.pi * 120.0 / sr))
    out = np.empty_like(samples, dtype=np.float32)
    out[0] = samples[0]
    for i in range(1, len(samples)):
        out[i] = alpha * (out[i - 1] + samples[i] - samples[i - 1])
    return out


def speech_band_energy_ratio(samples: np.ndarray, sr: int = 16000) -> float:
    """
    Computes fraction of spectral energy inside core human speech band (200 Hz .. 3500 Hz).
    Rejects low-frequency fan hum (<180 Hz) and high-frequency bird chirps (>3500 Hz).
    """
    if len(samples) < 256:
        return 0.0
    win = np.hanning(len(samples)).astype(np.float32)
    spec = np.abs(np.fft.rfft(samples * win)) ** 2
    total = float(np.sum(spec))
    if total <= 1e-12:
        return 0.0
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / sr)
    mask = (freqs >= 200.0) & (freqs <= 3500.0)
    return float(np.sum(spec[mask]) / total)


def passes_acoustic_gate(audio_16k: np.ndarray, noise_floor_rms: float) -> Tuple[bool, str]:
    if len(audio_16k) < 3200:
        return False, "segment_too_short"
    rms = float(np.sqrt(np.mean(audio_16k ** 2)))
    peak = float(np.max(np.abs(audio_16k)))
    min_rms = max(0.003, noise_floor_rms * 1.15)
    if rms < min_rms or peak < 0.012:
        return False, f"low_snr (rms={rms:.4f}, floor={noise_floor_rms:.4f})"
    band_ratio = speech_band_energy_ratio(audio_16k)
    if band_ratio < 0.25:
        return False, f"non_speech_band (ratio={band_ratio:.2f})"
    return True, "ok"


def check_zh_gate(text: str, min_ratio: float = 0.80, min_chars: int = 2) -> Tuple[bool, float, str]:
    if not text or not text.strip():
        return False, 0.0, "empty_transcript"
    zh_cnt = 0
    non_filler = 0
    latin_cnt = 0
    total = 0
    prev = ""
    run = 0
    max_run = 0
    for ch in text:
        if is_han(ch):
            zh_cnt += 1
            total += 1
            if ch not in FILLER_CHARS:
                non_filler += 1
            run = run + 1 if ch == prev else 1
            prev = ch
            if run > max_run:
                max_run = run
        elif ch.isalnum():
            total += 1
            prev = ""
            run = 0
            if "a" <= ch.lower() <= "z":
                latin_cnt += 1
        else:
            prev = ""
            run = 0
    if total == 0 or zh_cnt < min_chars or non_filler < 1:
        return False, 0.0, "too_short_or_filler_only"
    if latin_cnt >= 2:
        return False, zh_cnt / total, "non_chinese_latin_leakage"
    if max_run >= 3:
        return False, zh_cnt / total, "repeated_char_hallucination"
    ratio = zh_cnt / total
    if ratio < min_ratio:
        return False, ratio, f"low_zh_ratio ({ratio:.2f})"
    return True, ratio, "ok"


class SileroVadRunner:
    def __init__(self, model_path: Path = SILERO_PATH):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self):
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros(64, dtype=np.float32)

    def predict(self, chunk512: np.ndarray) -> float:
        buf = np.concatenate([self.context, chunk512.astype(np.float32)])[None, :]
        sr = np.array(16000, dtype=np.int64)
        out, state_n = self.session.run(None, {"input": buf, "state": self.state, "sr": sr})
        self.state = state_n
        self.context = chunk512[-64:].astype(np.float32)
        return float(out[0][0])


class KaldiFbankExtractor:
    def __init__(self, sr=16000, frame_len=400, frame_shift=160, fft_size=512, n_mels=80):
        self.sr = sr
        self.frame_len = frame_len
        self.frame_shift = frame_shift
        self.fft_size = fft_size
        self.n_mels = n_mels
        self.hamming = np.hamming(frame_len).astype(np.float32)
        self.mel_fb = self._build_mel_fb()

    def _build_mel_fb(self) -> np.ndarray:
        def hz_to_mel(hz):
            return 1127.0 * np.log(1.0 + hz / 700.0)
        n_bins = self.fft_size // 2 + 1
        mel_low = hz_to_mel(20.0)
        mel_high = hz_to_mel(8000.0)
        mels = np.linspace(mel_low, mel_high, self.n_mels + 2)
        freqs = np.arange(n_bins) * (self.sr / self.fft_size)
        freq_mels = hz_to_mel(freqs)
        fb = np.zeros((self.n_mels, n_bins), dtype=np.float32)
        for m in range(self.n_mels):
            up = (freq_mels - mels[m]) / (mels[m + 1] - mels[m])
            down = (mels[m + 2] - freq_mels) / (mels[m + 2] - mels[m + 1])
            fb[m] = np.maximum(0.0, np.minimum(up, down)).astype(np.float32)
            fb[m, -1] = 0.0
        return fb

    def extract(self, samples: np.ndarray, lfr_m: int, lfr_n: int, neg_mean: np.ndarray, inv_std: np.ndarray) -> np.ndarray:
        n = len(samples)
        if n == 0:
            return np.zeros((0, 80 * lfr_m), dtype=np.float32)
        n_frames = (n + self.frame_shift // 2) // self.frame_shift
        if n_frames <= 0:
            return np.zeros((0, 80 * lfr_m), dtype=np.float32)
        scaled = samples.astype(np.float32) * 32768.0
        frames = np.zeros((n_frames, self.frame_len), dtype=np.float32)
        for t in range(n_frames):
            center = t * self.frame_shift + self.frame_shift // 2
            start = center - self.frame_len // 2
            idxs = np.arange(start, start + self.frame_len)
            idxs = np.where(idxs < 0, -idxs - 1, idxs)
            idxs = np.where(idxs >= n, 2 * n - 1 - idxs, idxs)
            idxs = np.clip(idxs, 0, n - 1)
            fr = scaled[idxs]
            fr = fr - np.mean(fr)
            pre = np.empty_like(fr)
            pre[0] = fr[0] * (1.0 - 0.97)
            pre[1:] = fr[1:] - 0.97 * fr[:-1]
            frames[t] = pre * self.hamming

        spec = np.fft.rfft(frames, n=self.fft_size, axis=-1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        mel = np.log(np.maximum(power @ self.mel_fb.T, 1e-10)).astype(np.float32)

        left_pad = (lfr_m - 1) // 2
        t_lfr = (n_frames + lfr_n - 1) // lfr_n
        lfr_out = np.empty((t_lfr, 80 * lfr_m), dtype=np.float32)
        for i in range(t_lfr):
            base = i * lfr_n - left_pad
            for w in range(lfr_m):
                src_idx = min(max(base + w, 0), n_frames - 1)
                lfr_out[i, w * 80 : (w + 1) * 80] = mel[src_idx]
        return ((lfr_out + neg_mean) * inv_std).astype(np.float32)


@dataclass
class AsrOutcome:
    accepted: bool
    lang_tag: str
    lang_confidence: float
    event_tag: str
    text: str
    abstain_reason: str = ""


class SenseVoiceRunner:
    def __init__(self, model_path: Path = SENSEVOICE_MODEL, tokens_path: Path = SENSEVOICE_TOKENS):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.lfr_m = int(meta.get("lfr_window_size", "7"))
        self.lfr_n = int(meta.get("lfr_window_shift", "6"))
        self.neg_mean = np.array([float(x) for x in meta["neg_mean"].split(",")], dtype=np.float32)
        self.inv_std = np.array([float(x) for x in meta["inv_stddev"].split(",")], dtype=np.float32)

        self.id_to_tok: Dict[int, str] = {}
        for line in tokens_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            sp = line.rfind(" ")
            if sp > 0:
                self.id_to_tok[int(line[sp + 1 :])] = line[:sp]
        self.lang_ids = [
            idx for idx, tok in self.id_to_tok.items()
            if tok.startswith("<|") and tok.endswith("|>") and (tok == "<|nospeech|>" or 24884 <= idx <= 24988)
        ]
        self.fbank = KaldiFbankExtractor()

    def transcribe(
        self,
        audio_16k: np.ndarray,
        language_id: int = 0,
        min_lang_conf: float = 0.48,
        min_zh_chars: int = 2,
    ) -> AsrOutcome:
        feats = self.fbank.extract(audio_16k, self.lfr_m, self.lfr_n, self.neg_mean, self.inv_std)
        if feats.shape[0] == 0:
            return AsrOutcome(False, "<|nospeech|>", 1.0, "", "", "empty_audio")
        x = feats[None, :, :]
        x_len = np.array([feats.shape[0]], dtype=np.int32)
        lang = np.array([language_id], dtype=np.int32)
        norm = np.array([14], dtype=np.int32)
        logits = self.session.run(None, {"x": x, "x_length": x_len, "language": lang, "text_norm": norm})[0][0]

        best_ids = np.argmax(logits, axis=-1)
        lang_conf = 0.0
        zh_sum = 0.0
        raw_toks: List[str] = []
        prev = -1
        for f_idx, tid in enumerate(best_ids):
            tid_int = int(tid)
            if tid_int != 0 and tid_int != prev and tid_int in self.id_to_tok:
                tok = self.id_to_tok[tid_int]
                if f_idx == 0 or (lang_conf == 0.0 and tok.startswith("<|")):
                    sub = logits[f_idx, self.lang_ids]
                    m = np.max(sub)
                    ex = np.exp(sub - m)
                    denom = float(np.sum(ex))
                    t_logit = logits[f_idx, tid_int]
                    lang_conf = float(np.exp(t_logit - m) / denom) if denom > 0 else 0.0
                    zh_sum = float(sum(ex[i] for i, lid in enumerate(self.lang_ids) if self.id_to_tok.get(lid) in CHINESE_DIALECT_TAGS) / denom) if denom > 0 else 0.0
                raw_toks.append(tok)
            prev = tid_int

        lang_tag = "<|unknown|>"
        emotion = ""
        event = ""
        itn = ""
        text_parts = []
        for tok in raw_toks:
            if tok.startswith("<|") and tok.endswith("|>"):
                if lang_tag == "<|unknown|>":
                    lang_tag = tok
                elif not emotion:
                    emotion = tok
                elif not event:
                    event = tok
                elif not itn:
                    itn = tok
            else:
                text_parts.append(tok)

        text = re.sub(r"\s{2,}", " ", "".join(text_parts).replace("▁", " ")).strip()
        eff_conf = max(lang_conf, zh_sum)
        if lang_tag not in CHINESE_DIALECT_TAGS and zh_sum < min_lang_conf:
            return AsrOutcome(False, lang_tag, eff_conf, event, text, f"non_chinese_lang:{lang_tag}")
        if eff_conf < min_lang_conf:
            return AsrOutcome(False, lang_tag, eff_conf, event, text, f"low_lang_conf:{eff_conf:.2f}")
        if event in NOISE_EVENT_TAGS:
            return AsrOutcome(False, lang_tag, eff_conf, event, text, f"noise_event:{event}")
        ok, ratio, reason = check_zh_gate(text, min_chars=min_zh_chars)
        if not ok:
            return AsrOutcome(False, lang_tag, eff_conf, event, text, reason)
        eff_tag = lang_tag if lang_tag in CHINESE_DIALECT_TAGS else "<|zh|>"
        return AsrOutcome(True, eff_tag, eff_conf, event, text, "")


BORDER_SCRIPT_RANGES: Dict[str, Tuple[int, int, str]] = {
    "bo": (0x0F00, 0x0FFF, "Tibetan"),
    "dz": (0x0F00, 0x0FFF, "Dzongkha"),
    "my": (0x1000, 0x109F, "Burmese"),
    "as": (0x0980, 0x09FF, "Assamese"),
    "ne": (0x0900, 0x097F, "Nepali"),
}

WHISPER_BORDER_LANGS: Dict[str, Tuple[str, str, str]] = {
    # voxlingua_iso -> (whisper_lang, nllb_code, ui_tag)
    "my": ("burmese", "mya_Mymr", "<|my|>"),
    "as": ("assamese", "asm_Beng", "<|as|>"),
    "ne": ("nepali", "npi_Deva", "<|ne|>"),
}

BLOCKED_NON_TARGET_ISOS = {
    "en", "hi", "ur", "ja", "fr", "de", "es", "it", "pt", "ru", "ar",
    "tr", "pl", "nl", "sv", "da", "no", "fi", "uk", "id", "ms", "tl",
    "ta", "te", "kn", "ml", "mr", "gu", "pa", "el", "cs", "ro", "hu",
}


def check_script_gate(text: str, iso: str, min_ratio: float = 0.45, min_chars: int = 2) -> Tuple[bool, str]:
    clean = (text or "").strip()
    if not clean:
        return False, "empty_transcript"
    if iso not in BORDER_SCRIPT_RANGES:
        return False, f"unsupported_iso:{iso}"
    lo, hi, label = BORDER_SCRIPT_RANGES[iso]
    chars = [c for c in clean if not c.isspace() and not c.isdigit()]
    if not chars:
        return False, "no_letters"
    matched = sum(1 for c in chars if lo <= ord(c) <= hi)
    latin_cnt = sum(1 for c in chars if "a" <= c.lower() <= "z")
    if matched < min_chars:
        return False, f"too_few_{label.lower()}_chars"
    if latin_cnt > matched:
        return False, "latin_hallucination"
    if matched / len(chars) < min_ratio:
        return False, f"low_{label.lower()}_ratio"
    return True, "ok"


class VoxLingua107Runner:
    """Fast 87 MB ONNX spoken language ID covering 107 languages incl. bo, zh, my, as, ne, en, hi."""

    REPO_ID = "christopherthompson81/voxlingua107-lid-onnx"

    def __init__(self):
        import json
        from huggingface_hub import hf_hub_download

        onnx_p = hf_hub_download(self.REPO_ID, "voxlingua107.onnx", local_files_only=True)
        map_p = hf_hub_download(self.REPO_ID, "lang_map.json", local_files_only=True)
        lmap = json.loads(Path(map_p).read_text(encoding="utf-8"))
        self.id_to_iso = [lmap[str(i)]["iso"] for i in range(len(lmap))]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(onnx_p, sess_options=opts, providers=["CPUExecutionProvider"])

    def predict(self, audio_16k: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        logits = self.session.run(["logits"], {"audio": audio_16k[None, :].astype(np.float32)})[0][0]
        ex = np.exp(logits - np.max(logits))
        probs = ex / np.sum(ex)
        top_idx = int(np.argmax(probs))
        prob_map = {self.id_to_iso[i]: float(probs[i]) for i in range(len(self.id_to_iso))}
        return self.id_to_iso[top_idx], float(probs[top_idx]), prob_map


class TibetanWhisperRunner:
    """OpenPecha fine-tuned Whisper-Small Tibetan ASR (Wylie output -> pyewts Unicode)."""

    MODEL_ID = "openpecha/op-whisper_small-ft-v2"

    def __init__(self, device: str = "cpu"):
        import pyewts
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.device = device
        self.dtype = torch.float16 if device == "mps" else torch.float32
        self.wylie = pyewts.pyewts()
        self.processor = WhisperProcessor.from_pretrained(self.MODEL_ID, local_files_only=True)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            self.MODEL_ID, dtype=self.dtype, local_files_only=True
        ).to(device).eval()

    def transcribe(self, audio_16k: np.ndarray, confidence: float = 1.0) -> AsrOutcome:
        import torch

        inp = self.processor(audio_16k, sampling_rate=16000, return_tensors="pt").input_features.to(
            self.device, dtype=self.dtype
        )
        with torch.no_grad():
            ids = self.model.generate(inp, max_new_tokens=160)
        raw_wylie = self.processor.batch_decode(ids, skip_special_tokens=True)[0]
        clean_wylie = raw_wylie.replace("_", " ").strip()
        text = self.wylie.toUnicode(clean_wylie).strip() if clean_wylie else ""
        ok, reason = check_script_gate(text, "bo", min_ratio=0.55, min_chars=3)
        if not ok:
            return AsrOutcome(False, "<|bo|>", confidence, "", text, f"tibetan_{reason}")
        return AsrOutcome(True, "<|bo|>", confidence, "", text, "")


class BorderWhisperRunner:
    """Whisper-Base runner for Arunachal border languages (Burmese, Assamese, Nepali)."""

    MODEL_ID = "openai/whisper-base"

    def __init__(self, device: str = "cpu"):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.device = device
        self.dtype = torch.float16 if device == "mps" else torch.float32
        self.processor = WhisperProcessor.from_pretrained(self.MODEL_ID, local_files_only=True)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            self.MODEL_ID, dtype=self.dtype, local_files_only=True
        ).to(device).eval()

    def transcribe(self, audio_16k: np.ndarray, iso: str, confidence: float = 1.0) -> AsrOutcome:
        import torch

        whisper_lang, _nllb_code, ui_tag = WHISPER_BORDER_LANGS[iso]
        inp = self.processor(audio_16k, sampling_rate=16000, return_tensors="pt").input_features.to(
            self.device, dtype=self.dtype
        )
        prompt_ids = self.processor.get_decoder_prompt_ids(language=whisper_lang, task="transcribe")
        with torch.no_grad():
            ids = self.model.generate(inp, forced_decoder_ids=prompt_ids, max_new_tokens=128)
        text = self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        ok, reason = check_script_gate(text, iso, min_ratio=0.40, min_chars=2)
        if not ok:
            return AsrOutcome(False, ui_tag, confidence, "", text, f"{whisper_lang}_{reason}")
        return AsrOutcome(True, ui_tag, confidence, "", text, "")


class GtcrnDenoiserRunner:
    """Streaming GTCRN neural speech enhancement (~523 KB ONNX) for fan/chirp/noise suppression."""

    def __init__(self, model_path: Path = GTCRN_PATH):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.n_fft = 512
        self.hop = 256
        self.win = np.sqrt(np.hanning(self.n_fft + 1)[:-1]).astype(np.float32)

    def enhance(self, audio_16k: np.ndarray) -> np.ndarray:
        if len(audio_16k) < self.n_fft:
            return audio_16k
        conv_c = np.zeros((2, 1, 16, 16, 33), dtype=np.float32)
        tra_c = np.zeros((2, 3, 1, 1, 16), dtype=np.float32)
        inter_c = np.zeros((2, 1, 33, 16), dtype=np.float32)

        padded = np.pad(audio_16k.astype(np.float32), (0, self.hop))
        out = np.zeros(len(padded), dtype=np.float32)
        n_frames = (len(padded) - self.n_fft) // self.hop + 1
        for idx in range(n_frames):
            s = idx * self.hop
            frame = padded[s : s + self.n_fft] * self.win
            spec = np.fft.rfft(frame)
            mix = np.stack([spec.real, spec.imag], axis=-1).astype(np.float32)[None, :, None, :]
            enh, conv_c, tra_c, inter_c = self.session.run(None, {
                "mix": mix, "conv_cache": conv_c, "tra_cache": tra_c, "inter_cache": inter_c
            })
            rec_spec = enh[0, :, 0, 0] + 1j * enh[0, :, 0, 1]
            out[s : s + self.n_fft] += np.fft.irfft(rec_spec, n=self.n_fft).real.astype(np.float32) * self.win
        return out[: len(audio_16k)]


class MultiRegionAsrRouter:
    """
    Routes spoken audio strictly across target languages ONLY:
      - Neural GTCRN noise cancellation pre-stage
      - Tibetan (<|bo|>) via VoxLingua107 -> OpenPecha Whisper-Small
      - Arunachal Border (<|my|> Burmese, <|as|> Assamese, <|ne|> Nepali) via VoxLingua107 -> Whisper-Base
      - Chinese & Dialects (<|zh|>, <|yue|>) via SenseVoiceSmall + strict Han gate
    Rejects English, Hindi, Japanese, European languages, fan noise, and gibberish.
    """

    def __init__(self, sensevoice: SenseVoiceRunner, device: str = "cpu"):
        self.sensevoice = sensevoice
        self.device = device
        self.denoiser = GtcrnDenoiserRunner() if GTCRN_PATH.exists() else None
        self.lid = VoxLingua107Runner()
        self._tibetan: TibetanWhisperRunner | None = None
        self._border: BorderWhisperRunner | None = None

    def _get_tibetan(self) -> TibetanWhisperRunner:
        if self._tibetan is None:
            self._tibetan = TibetanWhisperRunner(self.device)
        return self._tibetan

    def _get_border(self) -> BorderWhisperRunner:
        if self._border is None:
            self._border = BorderWhisperRunner(self.device)
        return self._border

    def transcribe(self, audio_16k: np.ndarray) -> AsrOutcome:
        clean_audio = self.denoiser.enhance(audio_16k) if self.denoiser is not None else audio_16k
        iso, prob, prob_map = self.lid.predict(clean_audio)

        # 1. Spoken Tibetan -> specialized Tibetan Whisper-Small
        if iso == "bo" and prob >= 0.55:
            return self._get_tibetan().transcribe(clean_audio, confidence=prob)

        # 2. Spoken Arunachal / Himalayan Border -> Whisper-Base forced language
        if iso in WHISPER_BORDER_LANGS and prob >= 0.58:
            return self._get_border().transcribe(clean_audio, iso=iso, confidence=prob)

        # Assamese sometimes splits with Bengali in VoxLingua107; allow Assamese if prob("as") is strong
        if iso == "bn" and prob_map.get("as", 0.0) >= 0.25:
            return self._get_border().transcribe(clean_audio, iso="as", confidence=prob_map["as"])

        # 3. Hard block non-target languages (English, Hindi, Urdu, Japanese, European, etc.)
        if iso in BLOCKED_NON_TARGET_ISOS and prob >= 0.55:
            return AsrOutcome(False, f"<|{iso}|>", prob, "", "", f"blocked_non_target_lang:{iso}")

        # 4. Chinese & Sinitic dialects (Mandarin, Cantonese, Wu, Sichuan, etc.) via SenseVoice
        return self.sensevoice.transcribe(clean_audio)
