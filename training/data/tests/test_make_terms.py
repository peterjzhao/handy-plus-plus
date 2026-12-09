import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import make_terms as mt  # noqa: E402

NAMES = ["Jev", "Siobhan", "Kubernetes", "Okonkwo", "Tauri", "Grafana", "Colab", "Parakeet", "Moonshine",
         "Zustand", "Haddad", "Quiroga", "Lindqvist", "Supabase", "Figueiredo", "Brennan"]
IDENTS = ["H100", "gate_recording", "useEffect", "Q4", "v2.14", "INC-4821", "A100", "PR-77"]
FILLER = ["um so", "uh", "like", "you know", "I mean"]


def fake_manifest(n, seed=1):
    """Made-up transcripts and rewrites with names and identifiers in them."""
    rng = random.Random(seed)
    manifest, rewrites = [], {}
    for i in range(n):
        picks = rng.sample(NAMES, rng.randint(0, 2)) + rng.sample(IDENTS, rng.randint(0, 2))
        body = "can you ask %s about the %s run tomorrow" % (
            " and ".join(picks[:1]) or "her", " ".join(picks[1:]) or "test")
        verbatim = "%s %s" % (rng.choice(FILLER), body)
        kind = "rewrite" if i % 10 else ("nospeech" if i % 20 == 0 else "clean")
        row = {"id": "s%05d" % i, "kind": kind, "session": "sess%d" % (i // 25), "verbatim": verbatim}
        if kind == "clean":
            row["target"] = body[0].upper() + body[1:] + "?"
        elif kind == "nospeech":
            row["verbatim"] = ""
            row["target"] = ""
        else:
            rewrites[row["id"]] = {"id": row["id"], "rewrite": "Ask " + body[len("can you ask "):] + "."}
        manifest.append(row)
    rewrites["s00001"] = {"id": "s00001", "rewrite": None, "error": "format"}
    return manifest, rewrites


class Proportions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest, cls.rewrites = fake_manifest(3000)
        cls.recs = mt.build(cls.manifest, cls.rewrites, seed=7)
        cls.by_id = {r["id"]: r for r in cls.recs}
        cls.stats = mt.summary(cls.recs)

    def test_error_lines_are_skipped(self):
        self.assertNotIn("s00001", self.by_id)
        self.assertEqual(len(self.recs), 2999)

    def test_about_15_percent_empty(self):
        self.assertAlmostEqual(self.stats["empty_share"], 0.15, delta=0.02)

    def test_about_30_percent_of_true_terms_left_out(self):
        self.assertGreater(self.stats["true_terms_in_nonempty_lists"], 1500)
        self.assertAlmostEqual(self.stats["omitted_share"], 0.30, delta=0.03)

    def test_lists_are_app_shaped(self):
        for r in self.recs:
            self.assertLessEqual(len(r["terms"]), 40)
            self.assertEqual(r["prompt"], " ".join(r["terms"]))
            self.assertNotIn("  ", r["prompt"])
            self.assertEqual(len({t.lower() for t in r["terms"]}), len(r["terms"]), r["id"])
            if not r["empty"]:
                self.assertGreaterEqual(len(r["terms"]), 1)
                self.assertGreaterEqual(len(r["terms"]), 3 if not r["decoys"] and not r["listed_true"] else 1)
        lens = [len(r["terms"]) for r in self.recs if not r["empty"]]
        self.assertAlmostEqual(sum(1 for n in lens if n >= 25) / float(len(lens)), 0.6, delta=0.05)

    def test_true_terms_come_from_the_text_and_decoys_do_not(self):
        verb = {m["id"]: m["verbatim"] for m in self.manifest}
        decoys = 0
        for r in self.recs:
            words = mt.word_set(verb[r["id"]])
            for t in r["true"]:
                self.assertTrue(all(p in words for p in mt.word_set(t) if p in mt.word_set(t)), t)
            for d in r["decoys"]:
                decoys += 1
                self.assertNotIn(d.lower(), words)
                self.assertIn(d, r["terms"])
            for t in r["terms"]:
                if t not in r["listed_true"]:
                    self.assertNotIn(t.lower(), words, (r["id"], t))
            self.assertEqual(set(r["listed_true"]) | set(r["omitted"]), set(r["true"]))
        self.assertGreater(decoys, 500)

    def test_true_terms_mostly_early(self):
        early = total = 0
        for r in self.recs:
            for t in r["listed_true"]:
                total += 1
                early += r["terms"].index(t) < 10
        self.assertGreater(early / float(total), 0.7)

    def test_no_speech_items_get_lists_with_nothing_true(self):
        ns = [self.by_id[m["id"]] for m in self.manifest if m["kind"] == "nospeech"]
        self.assertGreater(len(ns), 100)
        self.assertTrue(all(r["true"] == [] for r in ns))
        self.assertGreater(sum(1 for r in ns if r["terms"]), 0.7 * len(ns))

    def test_fixed_seed_repeats_and_another_seed_differs(self):
        again = mt.build(self.manifest, self.rewrites, seed=7)
        self.assertEqual([r["terms"] for r in again], [r["terms"] for r in self.recs])
        other = mt.build(self.manifest, self.rewrites, seed=8)
        self.assertNotEqual([r["terms"] for r in other], [r["terms"] for r in self.recs])


class Pieces(unittest.TestCase):
    def test_candidates(self):
        df = {}
        got = mt.candidates("Hey Jev, can you look at my PR for the H100 run? Ship gate_recording.",
                            "hey jev um can you look at my PR for the H100 run ship gate recording", df, 3)
        self.assertEqual(set(got), {"Jev", "PR", "H100", "gate_recording"})
        self.assertEqual(got[0:3], [g for g in got if g in ("Jev", "PR", "H100", "gate_recording")][0:3])
        # a capital at the start of a sentence is not a name; all-caps text gives no shape signal
        self.assertEqual(mt.candidates("Ship it. Measure it.", "ship it measure it", {"measure": 10, "ship": 10}, 3), [])
        self.assertEqual(mt.candidates("SHIP THE MODEL", "SHIP THE MODEL", {"model": 50, "ship": 50}, 3), [])

    def test_respellings(self):
        self.assertIn("Jeff", mt.respellings("Jev"))
        self.assertIn("A100", mt.respellings("H100"))
        self.assertIn("Kolab", mt.respellings("Colab"))
        self.assertNotIn("Jev", mt.respellings("Jev"))

    def test_phonetic_key(self):
        self.assertEqual(mt.phonetic_key("Jev"), mt.phonetic_key("Jeff"))
        self.assertEqual(mt.phonetic_key(""), "")


if __name__ == "__main__":
    unittest.main()
