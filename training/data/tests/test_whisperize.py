import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "eval"))
sys.path.insert(0, os.path.join(REPO, "eval", "tests"))

import whisperize as wz  # noqa: E402

try:
    import numpy as np
except ImportError:  # the plan tests need only the standard library
    np = None

if np is not None:
    import signals as sg  # noqa: E402
    import voicing as vc  # noqa: E402


def rows(n):
    out = []
    for i in range(n):
        kind = ("nospeech", "rewrite", "clean", "rewrite")[i % 4]
        out.append({"id": "c%05d" % i, "kind": kind, "whispered": i % 50 == 1})
    return out


class Plan(unittest.TestCase):
    def test_share_kinds_and_repeatability(self):
        rs = rows(8000)
        plan = wz.whisper_plan(rs, 0.12, seed=7, kinds=("rewrite", "clean"))
        eligible = [r for r in rs if r["kind"] != "nospeech" and not r["whispered"]]
        self.assertAlmostEqual(len(plan) / float(len(eligible)), 0.12, delta=0.015)
        kinds = {r["id"]: r for r in rs}
        for rid in plan:
            self.assertNotEqual(kinds[rid]["kind"], "nospeech")
            self.assertFalse(kinds[rid]["whispered"])
        self.assertEqual(plan, wz.whisper_plan(list(reversed(rs)), 0.12, seed=7, kinds=("rewrite", "clean")))
        self.assertNotEqual(set(plan), set(wz.whisper_plan(rs, 0.12, seed=8, kinds=("rewrite", "clean"))))
        only_rewrite = wz.whisper_plan(rs, 0.12, seed=7)
        self.assertTrue(only_rewrite)
        self.assertTrue(all(kinds[i]["kind"] == "rewrite" for i in only_rewrite))

    def test_share_for_counts_real_whispering(self):
        rs = [{"id": "a", "kind": "rewrite", "duration": 900.0},
              {"id": "b", "kind": "clean", "corpus": "ears", "duration": 50.0},
              {"id": "c", "kind": "clean", "whispered": True, "duration": 50.0}]
        # 10% of 1000 s is 100 s, all of it real already
        self.assertEqual(wz.share_for(rs, 0.10), 0.0)
        # 19% is 190 s: 90 s more from 900 s of rewrite rows
        self.assertAlmostEqual(wz.share_for(rs, 0.19), 0.1)
        self.assertEqual(wz.share_for(rs, 5.0), 1.0)

    def test_params_in_range_and_varied(self):
        ps = [wz.draw_params(wz.item_rng(7, "x%d" % i)) for i in range(300)]
        for k, (lo, hi) in wz.RANGES.items():
            vals = [p[k] for p in ps]
            self.assertGreaterEqual(min(vals), lo)
            self.assertLessEqual(max(vals), hi)
            self.assertGreater(len(set(vals)), 3, k)


@unittest.skipIf(np is None, "numpy not installed")
class Convert(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vowel = sg.with_pauses(sg.voiced_vowel(seconds=2.0, f0=120.0, dbfs=-20.0))
        cls.outs = [(wz.draw_params(wz.item_rng(s, "v")), None) for s in range(6)]
        cls.outs = [(p, wz.whisperize(cls.vowel, p)) for p, _ in cls.outs]

    def test_input_is_voiced_and_output_is_tagged_whispered(self):
        self.assertFalse(vc.analyse(self.vowel, sg.SR)["whispered"])
        for p, y in self.outs:
            r = vc.analyse(y, sg.SR)
            self.assertTrue(r["whispered"], p)
            self.assertLess(r["voiced_fraction"], 0.05)

    def test_envelope_above_1_khz_stays_close(self):
        # bands 1-1.5, 1.5-2, 2-3, 3-4 kHz, each relative to their total. The generated vowel has
        # nothing above its 3.5 kHz formant, so higher bands would only compare noise floors.
        ref = sg.ltas_db(self.vowel)
        for p, y in self.outs:
            d = sg.ltas_db(y) - ref
            self.assertLess(float(np.max(np.abs(d))), 7.0, (p, d))
            self.assertLess(float(np.mean(np.abs(d))), 4.0, (p, d))

    def test_low_end_weaker_than_input(self):
        def low_share(x):
            s = np.abs(np.fft.rfft(x)) ** 2
            f = np.fft.rfftfreq(len(x), 1.0 / sg.SR)
            return s[f < 500].sum() / s.sum()
        for p, y in self.outs:
            self.assertLess(low_share(y), low_share(self.vowel), p)

    def test_length_rate_level_and_no_clipping(self):
        tmp = tempfile.mkdtemp()
        src, dst = os.path.join(tmp, "in.wav"), os.path.join(tmp, "out.wav")
        loud = self.vowel / np.max(np.abs(self.vowel)) * 0.999  # peaks at full scale
        wz.write_wav16(src, loud)
        wz.main([src, dst, "--seed", "3"])
        y, sr = vc.read_wav(dst)
        x, _ = vc.read_wav(src)
        self.assertEqual(sr, sg.SR)
        self.assertEqual(len(y), len(x))
        self.assertLessEqual(float(np.max(np.abs(y))), 0.9991)
        self.assertLess(np.mean(np.abs(y) > 0.99), 1e-3)
        for p, y in self.outs:
            self.assertEqual(len(y), len(self.vowel))
            self.assertEqual(y.dtype, np.float32)
            drop = 20 * np.log10(wz.active_rms(y) / wz.active_rms(self.vowel))
            self.assertAlmostEqual(drop, -p["level_drop_db"], delta=0.5)

    def test_silence_stays_silent(self):
        y = wz.whisperize(np.zeros(sg.SR), wz.draw_params(wz.item_rng(1, "s")))
        self.assertEqual(len(y), sg.SR)
        self.assertEqual(float(np.max(np.abs(y))), 0.0)

    def test_same_params_same_output(self):
        p = self.outs[0][0]
        self.assertTrue(np.array_equal(wz.whisperize(self.vowel, p), self.outs[0][1]))

    def test_rejects_other_sample_rates(self):
        with self.assertRaises(ValueError):
            wz.whisperize(self.vowel, self.outs[0][0], sr=44100)

    def test_batch_mode(self):
        root = tempfile.mkdtemp()
        os.makedirs(os.path.join(root, "wav"))
        rs = []
        for i in range(12):
            path = os.path.join(root, "wav", "r%d.wav" % i)
            wz.write_wav16(path, self.vowel)
            rs.append({"id": "r%d" % i, "kind": "nospeech" if i == 0 else "rewrite", "audio": path,
                       "duration": len(self.vowel) / float(sg.SR)})
        with open(os.path.join(root, "manifest.jsonl"), "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rs))
        wz.main(["--root", root, "--share", "0.5", "--workers", "1"])
        with open(os.path.join(root, "whisper.jsonl")) as f:
            out = [json.loads(x) for x in f]
        self.assertEqual({o["id"] for o in out}, set(wz.whisper_plan(rs, 0.5, 7)))
        self.assertTrue(out)
        for o in out:
            self.assertNotEqual(o["id"], "r0")
            self.assertTrue(vc.analyse(vc.read_wav(o["audio"])[0], sg.SR)["whispered"])
        wz.main(["--root", root, "--share", "0.5", "--workers", "1", "--apply"])
        with open(os.path.join(root, "manifest.jsonl")) as f:
            man = {r["id"]: r for r in (json.loads(x) for x in f)}
        conv = {o["id"] for o in out}
        for rid, r in man.items():
            self.assertEqual(r["whispered"], rid in conv)
            self.assertEqual(r["audio"].endswith(os.path.join("wav_whisper", rid + ".wav")), rid in conv)
        self.assertTrue(os.path.exists(os.path.join(root, "manifest.prewhisper.jsonl")))


if __name__ == "__main__":
    unittest.main()
