import json
import math
import os
import random
import shutil
import struct
import sys
import tempfile
import unittest
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import build_jsonl as bj  # noqa: E402
import make_terms as mt  # noqa: E402
import prepare_corpora as pc  # noqa: E402


def write_wav(path, seconds, kind="sine", sr=16000, channels=1, seed=0):
    rng = random.Random(seed)
    n = int(seconds * sr)
    frames = bytearray()
    for i in range(n):
        v = 0.2 * math.sin(2 * math.pi * 220 * i / sr) if kind == "sine" else rng.uniform(-0.01, 0.01)
        frames += struct.pack("<h", int(v * 32767)) * channels
    with wave.open(path, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(bytes(frames))
    return path


def jl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.root, "wav"))
        dev_session = next(s for s in ("m%d" % i for i in range(1000)) if pc.is_dev("ami", s))
        train_session = next(s for s in ("m%d" % i for i in range(1000)) if not pc.is_dev("ami", s))
        spec = [
            ("a1", "ami", train_session, "rewrite", "UM SO CAN YOU ASK JEV ABOUT THE H100 UH THE H100 RUN", 4.0),
            ("a2", "ami", train_session, "rewrite", "YEAH I THINK WE SHOULD UM SHIP IT TOMORROW", 3.5),
            ("a3", "ami", dev_session, "rewrite", "OKAY SO THE REMOTE IS LIKE TOO BIG", 5.0),
            ("a4", "ami", train_session, "rewrite", "TEACHER WILL FAIL ON THIS ONE", 3.2),
            ("e1", "earnings22", "call7", "clean", "We expect margins to improve across the business.", 4.5),
            ("z1", "ascend", "s3", "rewrite", "嗯那个我们明天开会吧", 3.1),
            ("z2", "ascend", "s3", "rewrite", "嗯初次见面nice to meet you嗯", 3.3),
            ("n1", "nospeech", "noise_a.wav", "nospeech", "", 6.0),
        ]
        self.manifest, rewrites = [], []
        for i, (rid, corpus, sess, kind, text, dur) in enumerate(spec):
            path = write_wav(os.path.join(self.root, "wav", rid + ".wav"), dur,
                             "noise" if kind == "nospeech" else "sine", seed=i)
            row = {"id": rid, "corpus": corpus, "licence": "x",
                   "split": "dev" if pc.is_dev(corpus, sess) else "train", "session": sess, "speaker": "A",
                   "audio": path, "duration": dur, "verbatim": text, "kind": kind,
                   "language": pc.language_of(text), "parts": [rid]}
            if kind != "rewrite":
                row["target"] = text
            pc.validate_row(row)
            self.manifest.append(row)
        rewrites = [
            {"id": "a1", "rewrite": "Can you ask Jev about the H100 run?"},
            {"id": "a2", "rewrite": "We should ship it tomorrow."},
            {"id": "a3", "rewrite": "The remote is too big."},
            {"id": "a4", "rewrite": None, "error": "format: text outside <rewrite>"},
            {"id": "z1", "rewrite": "我们明天开会吧。"},
            {"id": "z2", "rewrite": "初次见面，nice to meet you。"},
        ]
        jl(os.path.join(self.root, "manifest.jsonl"), self.manifest)
        jl(os.path.join(self.root, "rewrites.jsonl"), rewrites)
        recs = mt.build(self.manifest, {r["id"]: r for r in rewrites}, seed=7)
        jl(os.path.join(self.root, "terms.jsonl"), recs)
        aug_path = write_wav(os.path.join(self.root, "wav", "a1_aug.wav"), 4.0, "noise", seed=9)
        jl(os.path.join(self.root, "aug.jsonl"), [{"id": "a1", "audio": aug_path}])
        jl(os.path.join(self.root, "recognised.jsonl"),
           [{"id": r["id"], "recognised": r["verbatim"].lower()} for r in self.manifest if r["id"] != "z2"])

    def tearDown(self):
        shutil.rmtree(self.root)

    def lines(self, name):
        return bj.read_jsonl(os.path.join(self.root, name))

    def test_build_both_arms(self):
        stats = bj.build(self.root)
        u = {r["id"]: r for r in self.lines("train_U.jsonl") + self.lines("dev_U.jsonl")}
        self.assertEqual(set(u), {"a1", "a2", "a3", "e1", "z1", "z2", "n1"})
        self.assertEqual(stats["drops"]["teacher_error"], 1)
        self.assertEqual(u["a1"]["text"], "language English<asr_text>Can you ask Jev about the H100 run?")
        self.assertTrue(u["a1"]["audio"].endswith("a1_aug.wav"))
        self.assertTrue(u["a2"]["audio"].endswith("a2.wav"))
        self.assertEqual(u["e1"]["text"], "language English<asr_text>We expect margins to improve across the business.")
        self.assertEqual(u["z1"]["text"], "language Chinese<asr_text>我们明天开会吧。")
        self.assertTrue(u["z2"]["text"].startswith("language Chinese<asr_text>"))
        self.assertEqual(u["n1"]["text"], "language None<asr_text>")
        for line in u.values():
            bj.validate_u(line)
        dev_ids = {r["id"] for r in self.lines("dev_U.jsonl")}
        self.assertIn("a3", dev_ids)
        self.assertNotIn("a1", dev_ids)
        r = {x["id"]: x for x in self.lines("train_R.jsonl") + self.lines("dev_R.jsonl")}
        self.assertNotIn("z2", r)  # no recognised text for it
        self.assertEqual(stats["drops"]["no_recognised"], 1)
        self.assertEqual(r["a1"]["messages"][2]["content"], "Can you ask Jev about the H100 run?")
        self.assertEqual(r["n1"]["messages"][2]["content"], "")
        for line in r.values():
            bj.validate_r(line)
        self.assertEqual(stats["nospeech"]["clips"], 1)
        self.assertEqual(stats["clean"]["clips"], 1)

    def test_arm_u_alone_needs_no_recogniser(self):
        os.remove(os.path.join(self.root, "recognised.jsonl"))
        with self.assertRaises(SystemExit):
            bj.build(self.root)
        bj.build(self.root, arms=("U",))
        self.assertFalse(os.path.exists(os.path.join(self.root, "train_R.jsonl")))

    def test_bad_audio_is_refused(self):
        write_wav(self.manifest[1]["audio"], 29.0)
        with self.assertRaises(ValueError):
            bj.build(self.root, arms=("U",))
        write_wav(self.manifest[1]["audio"], 4.0, sr=24000)
        with self.assertRaises(ValueError):
            bj.build(self.root, arms=("U",))

    def test_session_in_both_splits_is_refused(self):
        rows = self.lines("manifest.jsonl")
        rows[1]["split"] = "dev" if rows[0]["split"] == "train" else "train"
        jl(os.path.join(self.root, "manifest.jsonl"), rows)
        with self.assertRaises(SystemExit):
            bj.build(self.root, arms=("U",))


class Lines(unittest.TestCase):
    def test_u_validation(self):
        ok = {"id": "x", "audio": "/x.wav", "text": "language English<asr_text>Hi.", "prompt": "Jev H100"}
        bj.validate_u(ok, check_audio=False)
        bad = [dict(ok, text="Hi."), dict(ok, text="language English<asr_text>"),
               dict(ok, text="language None<asr_text>Hi."), dict(ok, prompt="Jev  H100"),
               dict(ok, prompt=" ".join("t%d" % i for i in range(41))), dict(ok, text="language English<asr_text>a\nb")]
        for b in bad:
            with self.assertRaises(ValueError, msg=b):
                bj.validate_u(b, check_audio=False)

    def test_language_tag(self):
        self.assertEqual(bj.language_tag("so um yes"), "English")
        self.assertEqual(bj.language_tag(""), "None")
        self.assertEqual(bj.language_tag("这个 model 的 latency 有点高"), "Chinese")
        self.assertEqual(bj.language_tag("so the thing is, 我妈妈 is visiting next week"), "English")


if __name__ == "__main__":
    unittest.main()
