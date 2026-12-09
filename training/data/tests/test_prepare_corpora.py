import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import prepare_corpora as pc  # noqa: E402


def utt(i, start, end, session="m1", speaker="A", text=None):
    return {"id": i, "session": session, "speaker": speaker, "start": start, "end": end,
            "text": text or "word%d" % i}


def run(builder, utts):
    out = []
    for u in utts:
        out += builder.add(u)
    return out + builder.flush()


class Cutting(unittest.TestCase):
    def test_long_enough_utterances_stand_alone(self):
        got = run(pc.GroupBuilder(), [utt(1, 0, 4), utt(2, 4.1, 10), utt(3, 10.2, 40)])
        self.assertEqual([[u["id"] for u in g] for g in got], [[1], [2]])

    def test_short_utterances_join_until_three_seconds_then_close(self):
        got = run(pc.GroupBuilder(), [utt(1, 0, 1), utt(2, 1.2, 2.0), utt(3, 2.3, 3.5), utt(4, 3.6, 8)])
        self.assertEqual([[u["id"] for u in g] for g in got], [[1, 2, 3], [4]])

    def test_no_join_across_speakers_sessions_or_long_gaps(self):
        b = pc.GroupBuilder()
        got = run(b, [utt(1, 0, 2), utt(2, 2.1, 3, speaker="B"), utt(3, 3.1, 4, session="m2"),
                      utt(4, 2.9, 4.5)])
        # 1 and 4 share speaker and session with a gap of 0.9 s: too long, both dropped
        self.assertEqual(got, [])
        self.assertEqual(b.dropped["too_short"], 4)

    def test_never_join_when_max_gap_negative(self):
        got = run(pc.GroupBuilder(max_gap=-1), [utt(1, 0, 2), utt(2, 2, 4), utt(3, 4, 9)])
        self.assertEqual([[u["id"] for u in g] for g in got], [[3]])

    def test_every_clip_is_within_three_to_28_seconds(self):
        import random
        rng = random.Random(3)
        t, utts = 0.0, []
        for i in range(3000):
            d = rng.choice([0.4, 1.0, 2.5, 3.2, 8, 15, 27.9, 28.5, 40])
            t += rng.choice([0.0, 0.2, 0.4, 0.6, 2.0])
            utts.append(utt(i, t, t + d, speaker=rng.choice("AB")))
            t += d
        clips = run(pc.GroupBuilder(), utts)
        self.assertGreater(len(clips), 1000)
        for g in clips:
            d = g[-1]["end"] - g[0]["start"]
            self.assertTrue(3.0 <= d <= 28.0, d)
            self.assertEqual(len({(u["session"], u["speaker"]) for u in g}), 1)
            for a, b in zip(g, g[1:]):
                self.assertLessEqual(b["start"] - a["end"], 0.5)

    def test_gaps_and_text(self):
        g = [utt(1, 0, 1, text="UM  YEAH"), utt(2, 1.3, 2, text="I THINK"), utt(3, 2.0, 3.5, text="SO")]
        self.assertEqual([round(x, 3) for x in pc.gaps(g)], [0.3, 0.0])
        self.assertEqual(pc.clip_text(g), "UM YEAH I THINK SO")


class Splits(unittest.TestCase):
    def test_dev_by_session_is_stable_and_about_five_percent(self):
        sessions = ["meeting%04d" % i for i in range(4000)]
        dev = [s for s in sessions if pc.is_dev("ami", s)]
        self.assertAlmostEqual(len(dev) / 4000.0, 0.05, delta=0.012)
        self.assertEqual(dev, [s for s in sessions if pc.is_dev("ami", s)])

    def test_session_in_both_splits_is_refused(self):
        rows = [{"corpus": "ami", "session": "m1", "split": "train"},
                {"corpus": "ami", "session": "m1", "split": "dev"}]
        with self.assertRaises(ValueError):
            pc.check_sessions_disjoint(rows)
        pc.check_sessions_disjoint(rows[:1] + [{"corpus": "earnings22", "session": "m1", "split": "dev"}])


class Budgets(unittest.TestCase):
    def test_caps(self):
        b = pc.Budget(hours=10 / 3600.0, session_cap_s=6, speaker_cap_s=4)
        self.assertTrue(b.take("s1", "A", 4))
        self.assertFalse(b.take("s1", "A", 1))  # speaker cap
        self.assertTrue(b.take("s1", "B", 2))
        self.assertFalse(b.take("s1", "C", 1))  # session cap
        self.assertTrue(b.take("s2", "A", 4))
        self.assertTrue(b.full())
        self.assertFalse(b.take("s3", "A", 1))


class Text(unittest.TestCase):
    def test_clean_sentences(self):
        self.assertTrue(pc.is_clean_sentence("We expect margins to improve across the business."))
        for t in ["Uh, morning, uh, Oliver and Stefan.", "on, on kind of visibility of, of this business.",
                  "We grew twenty percent this year in Europe.", "We w- we expect growth next year.",
                  "I think we expect growth next year.", "we expect growth next year in europe",
                  "Growth was strong <inaudible> in Europe.", "Thanks."]:
            self.assertFalse(pc.is_clean_sentence(t), t)

    def test_tags_and_language(self):
        self.assertTrue(pc.has_tags("so <crosstalk> yes"))
        self.assertTrue(pc.has_tags("so [laughter] yes"))
        self.assertFalse(pc.has_tags("so yes"))
        self.assertEqual(pc.language_of("UM YEAH"), "en")
        self.assertEqual(pc.language_of("嗯初次见面"), "zh")
        self.assertEqual(pc.language_of("嗯初次见面nice to meet you嗯"), "mixed")


class Rows(unittest.TestCase):
    def row(self, **kw):
        r = {"id": "ami_x", "corpus": "ami", "split": "train", "session": "m1", "audio": "/x.wav",
             "duration": 5.0, "verbatim": "UM YES", "kind": "rewrite", "language": "en"}
        r.update(kw)
        return r

    def test_validate(self):
        pc.validate_row(self.row())
        pc.validate_row(self.row(kind="nospeech", verbatim="", target=""))
        pc.validate_row(self.row(kind="clean", verbatim="Ship it now.", target="Ship it now."))
        for bad in [self.row(duration=2.5), self.row(duration=28.5), self.row(kind="nospeech", target=""),
                    self.row(kind="clean", target="other"), self.row(verbatim=""), self.row(split="test"),
                    self.row(verbatim="UM <inaudible>")]:
            with self.assertRaises(ValueError):
                pc.validate_row(bad)
        r = self.row()
        del r["language"]
        with self.assertRaises(ValueError):
            pc.validate_row(r)

    def test_length_stats(self):
        s = pc.length_stats([3.0, 4.0, 9.0, 12.0, 27.5])
        self.assertEqual(s["clips"], 5)
        self.assertEqual(s["max_s"], 27.5)
        self.assertEqual(sum(s["histogram"].values()), 5)
        self.assertEqual(s["histogram"]["25-28"], 1)
        rows = [self.row(duration=5.0), self.row(duration=10.0, kind="clean", corpus="libritts_r")]
        summ = pc.summarise(rows)
        self.assertEqual(summ["by_kind"]["clean"]["clips"], 1)
        self.assertAlmostEqual(summ["by_kind"]["clean"]["hour_share"], 10 / 15.0, places=3)


if __name__ == "__main__":
    unittest.main()


class RangeReads(unittest.TestCase):
    """The EARS reader pulls single members out of a remote zip by HTTP range requests."""

    def test_zip_member_over_http_ranges(self):
        import io
        import threading
        import zipfile
        from http.server import BaseHTTPRequestHandler, HTTPServer

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("p001/big_filler.bin", bytes(range(256)) * 4000)
            z.writestr("p001/rainbow_01_whisper.wav", b"RIFF-fake-audio" * 10)
        blob = buf.getvalue()
        seen = []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_HEAD(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()

            def do_GET(self):
                a, b = self.headers["Range"].split("=")[1].split("-")
                a, b = int(a), int(b)
                seen.append(b - a + 1)
                part = blob[a:b + 1]
                self.send_response(206)
                self.send_header("Content-Length", str(len(part)))
                self.end_headers()
                self.wfile.write(part)

        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            url = "http://127.0.0.1:%d/p001.zip" % srv.server_address[1]
            z = zipfile.ZipFile(io.BufferedReader(pc.HttpRange(url), buffer_size=4096))
            self.assertIn("p001/rainbow_01_whisper.wav", z.namelist())
            self.assertEqual(z.read("p001/rainbow_01_whisper.wav"), b"RIFF-fake-audio" * 10)
            self.assertLess(sum(seen), len(blob) / 2)  # the big member was never fetched
        finally:
            srv.shutdown()
