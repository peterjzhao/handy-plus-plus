"""python3 -m unittest discover -s eval/tests -t eval   (from the repo root; needs numpy)"""

import os
import struct
import sys
import tempfile
import unittest
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    import signals as sg  # noqa: E402
    import voicing as vc  # noqa: E402


@unittest.skipIf(np is None, "numpy not installed")
class Tagger(unittest.TestCase):
    def tag(self, x):
        return vc.analyse(x, sg.SR)

    def test_voiced_vowel_is_not_whispered(self):
        r = self.tag(sg.with_pauses(sg.voiced_vowel(f0=120.0)))
        self.assertFalse(r["whispered"])
        self.assertGreater(r["voiced_fraction"], 0.8)

    def test_gliding_pitch_still_counts_as_voiced(self):
        for f0, f1 in ((90.0, 160.0), (180.0, 300.0)):
            r = self.tag(sg.with_pauses(sg.voiced_vowel(f0=f0, f0_end=f1)))
            self.assertGreater(r["voiced_fraction"], 0.8, (f0, f1))

    def test_noise_through_the_same_resonator_is_whispered(self):
        for seed in (1, 2, 3):
            r = self.tag(sg.with_pauses(sg.whispered_vowel(seed=seed)))
            self.assertTrue(r["whispered"], seed)
            self.assertLess(r["voiced_fraction"], 0.05)

    def test_silence_is_neither(self):
        r = self.tag(np.zeros(sg.SR * 2))
        self.assertIsNone(r["whispered"])
        self.assertIsNone(r["voiced_fraction"])
        r = self.tag(sg.at_level(np.random.default_rng(0).standard_normal(sg.SR * 2), -90.0))
        self.assertIsNone(r["whispered"])

    def test_quiet_voiced_speech_at_minus_42_dbfs_with_room_noise(self):
        v = sg.with_pauses(sg.voiced_vowel(dbfs=-42.0))
        for room in (None, -65.0, -58.0):
            x = v if room is None else v + sg.room_noise(len(v), room, hum_dbfs=room - 6)
            r = self.tag(x)
            self.assertFalse(r["whispered"], room)
            self.assertGreater(r["voiced_fraction"], 0.6, room)

    def test_quiet_whisper_with_mains_hum_stays_whispered(self):
        w = sg.with_pauses(sg.whispered_vowel(dbfs=-42.0))
        r = self.tag(w + sg.room_noise(len(w), -62.0, hum_dbfs=-60.0))
        self.assertTrue(r["whispered"])

    def test_level_does_not_change_the_answer(self):
        v = sg.with_pauses(sg.voiced_vowel(dbfs=-20.0))
        a, b = self.tag(v), self.tag(v * 10 ** (-25 / 20.0))
        self.assertAlmostEqual(a["voiced_fraction"], b["voiced_fraction"], places=2)

    def test_half_voiced_half_whispered(self):
        x = sg.with_pauses(np.concatenate([sg.voiced_vowel(dbfs=-30.0), sg.whispered_vowel(dbfs=-30.0)]))
        r = self.tag(x)
        self.assertGreater(r["voiced_fraction"], 0.35)
        self.assertLess(r["voiced_fraction"], 0.65)

    def test_too_little_speech_is_not_called(self):
        r = self.tag(sg.with_pauses(sg.voiced_vowel(seconds=0.15)))
        self.assertIsNone(r["whispered"])


@unittest.skipIf(np is None, "numpy not installed")
class ReadWav(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def test_pcm16_stereo_and_float32(self):
        x = sg.voiced_vowel(seconds=0.5, dbfs=-20.0)
        p16 = os.path.join(self.dir, "a.wav")
        pcm = np.round(np.repeat(x, 2) * 32767).astype("<i2")
        with wave.open(p16, "wb") as f:
            f.setnchannels(2)
            f.setsampwidth(2)
            f.setframerate(sg.SR)
            f.writeframes(pcm.tobytes())
        y, sr = vc.read_wav(p16)
        self.assertEqual(sr, sg.SR)
        self.assertEqual(len(y), len(x))
        self.assertLess(np.max(np.abs(y - x)), 1e-3)

        pf = os.path.join(self.dir, "b.wav")
        data = x.astype("<f4").tobytes()
        fmt = struct.pack("<HHIIHH", 3, 1, sg.SR, sg.SR * 4, 4, 32)
        with open(pf, "wb") as f:
            f.write(b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(data)) + b"WAVE")
            f.write(b"fmt " + struct.pack("<I", len(fmt)) + fmt)
            f.write(b"data" + struct.pack("<I", len(data)) + data)
        y, sr = vc.read_wav(pf)
        self.assertLess(np.max(np.abs(y - x)), 1e-6)

    def test_testset_mode(self):
        import json
        ts = os.path.join(self.dir, "ts")
        os.makedirs(os.path.join(ts, "wav"))
        for rid, x in (("v", sg.with_pauses(sg.voiced_vowel())), ("w", sg.with_pauses(sg.whispered_vowel()))):
            with wave.open(os.path.join(ts, "wav", rid + ".wav"), "wb") as f:
                f.setnchannels(1)
                f.setsampwidth(2)
                f.setframerate(sg.SR)
                f.writeframes(np.round(x * 32767).astype("<i2").tobytes())
        with open(os.path.join(ts, "manifest.jsonl"), "w") as f:
            f.write(json.dumps({"id": "v", "wav": "wav/v.wav"}) + "\n")
            f.write(json.dumps({"id": "w"}) + "\n")
            f.write(json.dumps({"id": "gone"}) + "\n")
        out = os.path.join(self.dir, "tags.jsonl")
        vc.main(["--testset", ts, "--out", out])
        with open(out) as f:
            tags = {r["id"]: r for r in (json.loads(x) for x in f)}
        self.assertFalse(tags["v"]["whispered"])
        self.assertTrue(tags["w"]["whispered"])
        self.assertIn("error", tags["gone"])


if __name__ == "__main__":
    unittest.main()
