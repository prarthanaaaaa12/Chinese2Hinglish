#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "laptop_app"))

from roman_hindi import to_roman_hindi  # noqa: E402
from asr_pipeline import (  # noqa: E402
    SenseVoiceRunner,
    SileroVadRunner,
    VoxLingua107Runner,
    check_script_gate,
    check_zh_gate,
    highpass_120hz,
    passes_acoustic_gate,
)


class TestLaptopPipeline(unittest.TestCase):
    def test_roman_hindi(self):
        self.assertEqual(to_roman_hindi("क्या आप चीनी बोलते हैं?"), "kya aap cheeni bolte hain?")
        self.assertEqual(to_roman_hindi("आपका नाम क्या है?"), "aapka naam kya hai?")
        self.assertEqual(to_roman_hindi("पर्याप्त"), "paryaapt")

    def test_zh_gate_strict_rejects_english_and_fillers(self):
        self.assertFalse(check_zh_gate("呀鹅鹅鹅鹅hello哎。")[0])
        self.assertFalse(check_zh_gate("Hello how are you")[0])
        self.assertFalse(check_zh_gate("嗯系呢诶。")[0])
        self.assertFalse(check_zh_gate("的了嗯")[0])
        self.assertTrue(check_zh_gate("的心情")[0])
        self.assertTrue(check_zh_gate("你好，请问现在几点了？")[0])
        self.assertTrue(check_zh_gate("45年的中美关系历经风风雨雨。")[0])

    def test_acoustic_gate_rejects_fan_hum_and_bird_chirps(self):
        t = np.arange(16000) / 16000.0
        # 80 Hz laptop fan hum (attenuated by 120Hz HPF + outside 200-3500 Hz speech band)
        fan = (0.05 * np.sin(2 * np.pi * 80.0 * t)).astype(np.float32)
        fan_hp = highpass_120hz(fan)
        self.assertFalse(passes_acoustic_gate(fan_hp, 0.005)[0])

        # 5200 Hz high-pitched bird chirp (outside human 200-3500 Hz speech band)
        bird = (0.08 * np.sin(2 * np.pi * 5200.0 * t)).astype(np.float32)
        self.assertFalse(passes_acoustic_gate(bird, 0.005)[0])

        # 500 Hz human-band tone above noise floor passes
        speech_like = (0.08 * np.sin(2 * np.pi * 500.0 * t)).astype(np.float32)
        self.assertTrue(passes_acoustic_gate(speech_like, 0.005)[0])

    def test_silero_and_sensevoice_abstain_on_silence(self):
        vad = SileroVadRunner()
        prob = vad.predict(np.zeros(512, dtype=np.float32))
        self.assertLess(prob, 0.2)

        sv = SenseVoiceRunner()
        out = sv.transcribe(np.zeros(16000, dtype=np.float32))
        self.assertFalse(out.accepted)

    def test_tibetan_and_border_script_gates(self):
        self.assertTrue(check_script_gate("ཁྱེད་རང་བདེ་པོ་ཡིན་པས།", "bo")[0])
        self.assertTrue(check_script_gate("আপুনি কেনে আছে?", "as")[0])
        self.assertTrue(check_script_gate("မင်္ဂလာပါ", "my")[0])
        self.assertTrue(check_script_gate("तपाईंलाई कस्तो छ?", "ne")[0])
        self.assertFalse(check_script_gate("Hello how are you doing?", "bo")[0])
        self.assertFalse(check_script_gate("Hello how are you doing?", "as")[0])
        self.assertFalse(check_script_gate("Hello how are you doing?", "my")[0])

        import pyewts
        bo_uni = pyewts.pyewts().toUnicode("spen pa'i a mas lam sang / a tsi khyed rang")
        self.assertTrue(check_script_gate(bo_uni, "bo", min_ratio=0.55, min_chars=3)[0])

    def test_voxlingua_loads_cleanly(self):
        lid = VoxLingua107Runner()
        iso, prob, _pmap = lid.predict(np.zeros(16000, dtype=np.float32))
        self.assertIsInstance(iso, str)
        self.assertGreater(prob, 0.0)


if __name__ == "__main__":
    unittest.main()
