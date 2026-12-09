import math
import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import augment as ag  # noqa: E402

try:
    import numpy as np
except ImportError:  # the VM has numpy; the plan tests below need only the standard library
    np = None


def rows(n):
    out = []
    for i in range(n):
        kind = "nospeech" if i % 40 == 0 else "rewrite"
        out.append({"id": "c%05d" % i, "kind": kind, "split": "dev" if i % 20 == 1 else "train"})
    return out


NOISE = {"train": ["/n/train_a.wav", "/n/train_b.wav"], "dev": ["/n/dev_a.wav"]}


class Plan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = rows(4000)
        cls.plan = ag.plan(cls.rows, NOISE, seed=5)

    def speech(self):
        return [self.plan[r["id"]] for r in self.rows if r["kind"] != "nospeech"]

    def test_about_30_percent_noisy_at_0_to_20_db(self):
        sp = self.speech()
        noisy = [d for d in sp if d["noise"]]
        self.assertAlmostEqual(len(noisy) / float(len(sp)), 0.30, delta=0.025)
        self.assertTrue(all(0.0 <= d["snr_db"] <= 20.0 for d in noisy))
        self.assertLess(min(d["snr_db"] for d in noisy), 1.0)
        self.assertGreater(max(d["snr_db"] for d in noisy), 19.0)

    def test_about_40_percent_quiet_down_to_minus_48(self):
        sp = self.speech()
        quiet = [d["level_dbfs"] for d in sp if d["level_dbfs"] is not None]
        self.assertAlmostEqual(len(quiet) / float(len(sp)), 0.40, delta=0.025)
        self.assertTrue(all(-48.0 <= q <= -32.0 for q in quiet))
        in_owners_range = sum(1 for q in quiet if -42 <= q <= -36) / float(len(quiet))
        self.assertAlmostEqual(in_owners_range, 6 / 16.0, delta=0.04)

    def test_no_speech_untouched_and_dev_uses_dev_noise(self):
        for r in self.rows:
            d = self.plan[r["id"]]
            if r["kind"] == "nospeech":
                self.assertIsNone(d["noise"])
                self.assertIsNone(d["level_dbfs"])
            elif d["noise"]:
                self.assertIn(d["noise"], NOISE[r["split"]])

    def test_seeded(self):
        self.assertEqual(ag.plan(self.rows, NOISE, seed=5), self.plan)
        self.assertNotEqual(ag.plan(self.rows, NOISE, seed=6), self.plan)

    def test_db(self):
        self.assertAlmostEqual(ag.db(ag.undb(-36.5)), -36.5)


@unittest.skipIf(np is None, "numpy not installed")
class Signal(unittest.TestCase):
    def tone(self, seconds=4.0, amp=0.1):
        t = np.arange(int(seconds * 16000)) / 16000.0
        x = amp * np.sin(2 * math.pi * 220 * t)
        x[: 16000] = 0.0  # a second of pause, which the active level ignores
        return x.astype(np.float32)

    def test_snr_and_level_are_what_was_asked(self):
        x = self.tone()
        noise = np.random.default_rng(0).standard_normal(16000 * 2).astype(np.float32)
        d = {"noise": "n", "snr_db": 7.5, "noise_pos": 0.3, "level_dbfs": None}
        y, gain = ag.apply(x, d, noise)
        n = y - x
        snr = ag.db(ag.active_rms(x)) - ag.db(float(np.sqrt(np.mean(n ** 2))))
        self.assertAlmostEqual(snr, 7.5, delta=0.05)
        self.assertEqual(gain, 0.0)
        d = {"noise": None, "snr_db": None, "noise_pos": None, "level_dbfs": -40.0}
        y, gain = ag.apply(x, d)
        self.assertAlmostEqual(ag.db(float(np.sqrt(np.mean(y ** 2)))), -40.0, delta=0.05)
        self.assertLess(gain, 0)

    def test_peak_limited(self):
        x = self.tone(amp=0.9)
        d = {"noise": "n", "snr_db": 0.0, "noise_pos": 0.0, "level_dbfs": None}
        y, _ = ag.apply(x, d, np.ones(100, dtype=np.float32))
        self.assertLessEqual(float(np.max(np.abs(y))), ag.PEAK + 1e-6)

    def test_short_noise_is_looped(self):
        n = ag.noise_stretch(np.arange(10, dtype=np.float32), 25, 0.5)
        self.assertEqual(len(n), 25)


if __name__ == "__main__":
    random.seed(0)
    unittest.main()
