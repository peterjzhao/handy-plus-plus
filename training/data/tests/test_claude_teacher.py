"""Tests for training/data/claude_teacher (split, merge, heldout, make_instructions).

Invented text only. Run from the repo root:
    python3 -m unittest training/data/tests/test_claude_teacher.py
"""

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "claude_teacher"))

import ctlib  # noqa: E402
import heldout  # noqa: E402
import make_instructions  # noqa: E402
import merge  # noqa: E402
import split  # noqa: E402

T = ctlib.teacher


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def slurp(path, mode="r"):
    with open(path, mode) as f:
        return f.read()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def quiet(fn, *a, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn(*a, **kw)
    return out, buf.getvalue()


def corpus_rows(n):
    return [{"id": "c%03d" % i,
             "verbatim": "um so the blue kettle number %d needs, uh, a new lid" % i,
             "terms": ""} for i in range(n)]


def good_rewrite(i):
    return "Kettle %d needs a new lid." % i


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.chunks = os.path.join(self.tmp, "chunks")
        self.src = os.path.join(self.tmp, "toy.jsonl")
        self.rewrites = os.path.join(self.tmp, "rewrites", "toy.jsonl")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def in_files(self):
        return sorted(os.path.join(self.chunks, f) for f in os.listdir(self.chunks)
                      if f.endswith(".in.jsonl") and "-retry-" not in f)

    def answer(self, in_path, fn):
        """Write an out file for in_path; fn(i, row) gives the rewrite or a whole dict."""
        rows = read_jsonl(in_path)
        out = []
        for row in rows:
            i = int(str(row["id"])[1:])
            v = fn(i, row)
            out.append(v if isinstance(v, dict) else {"id": row["id"], "rewrite": v})
        write_jsonl(ctlib.out_path(in_path), out)


class Split(Base):
    def test_covers_every_line_once_and_is_deterministic(self):
        rows = corpus_rows(250)
        write_jsonl(self.src, rows)
        c, _ = quiet(split.split, self.src, self.chunks, 100, 2)
        self.assertEqual((c["chunks"], c["chunks_to_do"], c["shards"]), (3, 3, 2))
        files = self.in_files()
        snap = {f: slurp(f, "rb") for f in os.listdir(self.chunks) for f in
                [os.path.join(self.chunks, f)]}
        ids = [r["id"] for f in files for r in read_jsonl(f)]
        self.assertEqual(ids, [r["id"] for r in rows])
        listed = []
        for s in sorted(p for p in os.listdir(self.chunks) if "-shard-" in p):
            paths = slurp(os.path.join(self.chunks, s)).split()
            self.assertLessEqual(len(paths), 2)
            self.assertTrue(all(os.path.isabs(p) for p in paths))
            listed += paths
        self.assertEqual(listed, files)
        c2, _ = quiet(split.split, self.src, self.chunks, 100, 2)
        self.assertEqual(c2["chunks_written"], 0)
        again = {f: slurp(f, "rb") for f in os.listdir(self.chunks) for f in
                 [os.path.join(self.chunks, f)]}
        self.assertEqual(snap, again)

    def test_done_chunk_is_never_rewritten_or_listed(self):
        write_jsonl(self.src, corpus_rows(150))
        quiet(split.split, self.src, self.chunks, 100, 15)
        first = self.in_files()[0]
        self.answer(first, lambda i, r: good_rewrite(i))
        before = slurp(first, "rb")
        rows = corpus_rows(150)
        rows[0]["verbatim"] = "a changed line about kettle 0"
        write_jsonl(self.src, rows)
        c, _ = quiet(split.split, self.src, self.chunks, 100, 15)
        self.assertEqual((c["chunks_done"], c["chunks_to_do"]), (1, 1))
        self.assertEqual(slurp(first, "rb"), before)
        shard = slurp(os.path.join(self.chunks, "toy-shard-00.txt")).split()
        self.assertEqual(shard, [self.in_files()[1]])

    def test_prints_counts_only(self):
        write_jsonl(self.src, corpus_rows(5))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            split.main([self.src, "--out", self.chunks])
        self.assertNotIn("kettle", out.getvalue())

    def test_duplicate_id_refused(self):
        rows = corpus_rows(3)
        rows[2]["id"] = rows[0]["id"]
        write_jsonl(self.src, rows)
        with self.assertRaises(SystemExit):
            split.split(self.src, self.chunks)


class Merge(Base):
    def setUp(self):
        super(Merge, self).setUp()
        write_jsonl(self.src, corpus_rows(30))
        quiet(split.split, self.src, self.chunks, 10, 15)

    def run_merge(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            merge.main(["toy", "--chunks", self.chunks, "--out", self.rewrites, "--chunk", "10"])
        text = buf.getvalue()
        self.assertNotIn("kettle", text.lower())
        return json.loads(text)

    def retry_files(self):
        return sorted(os.path.join(self.chunks, f) for f in os.listdir(self.chunks)
                      if "-retry-" in f and f.endswith(".in.jsonl"))

    def test_catches_each_kind_of_failure(self):
        a, b, c = self.in_files()

        def bad(i, row):
            if i == 1:
                return "水壶一号需要新盖子。"  # translated
            if i == 2:
                return "The kettle needs a new lid."  # number lost
            if i == 3:
                return ("Kettle 3 needs a new lid and also a new handle and a new spout and a "
                        "whole new base.")  # longer than what was said
            return good_rewrite(i)
        self.answer(a, bad)
        rows_b = read_jsonl(b)
        write_jsonl(ctlib.out_path(b), [{"id": r["id"], "rewrite": good_rewrite(int(r["id"][1:]))}
                                         for r in rows_b if r["id"] != "c015"])  # missing id
        rows_c = read_jsonl(c)
        outs = [{"id": r["id"], "rewrite": good_rewrite(int(r["id"][1:]))} for r in rows_c]
        outs[0], outs[1] = outs[1], outs[0]  # reordered
        write_jsonl(ctlib.out_path(c), outs)

        r = self.run_merge()
        self.assertEqual(r["items"], 30)
        self.assertEqual(r["failed"], {"language": 1, "numbers": 1, "length": 1,
                                       "missing_id": 1, "reordered": 10})
        self.assertEqual(r["passed"], 30 - 14)
        self.assertEqual(r["chunks_reordered"], 1)
        good_ids = [x["id"] for x in read_jsonl(self.rewrites)]
        self.assertEqual(len(good_ids), 16)
        for bad_id in ["c001", "c002", "c003", "c015"] + ["c%03d" % i for i in range(20, 30)]:
            self.assertNotIn(bad_id, good_ids)
        self.assertEqual(good_ids, sorted(good_ids))

        # retry chunks hold exactly the failed items, as id, verbatim and terms only
        retry_rows = [x for f in self.retry_files() for x in read_jsonl(f)]
        failed = ["c001", "c002", "c003", "c015"] + ["c%03d" % i for i in range(20, 30)]
        self.assertEqual(sorted(x["id"] for x in retry_rows), failed)
        src = {x["id"]: x for x in corpus_rows(30)}
        for x in retry_rows:
            self.assertEqual(set(x), {"id", "verbatim", "terms"})
            self.assertEqual(x["verbatim"], src[x["id"]]["verbatim"])
        shards = [p for p in os.listdir(self.chunks) if p.startswith("toy-retry-shard-")]
        self.assertEqual(len(shards), 1)
        self.assertEqual(r["pending_retry"], 14)

        # rerunning creates no second copy of the retry chunks
        r2 = self.run_merge()
        self.assertEqual(r2["new_retry_chunks"], 0)
        self.assertEqual(len(self.retry_files()), 2)

    def test_second_failure_is_dropped_and_retry_pass_is_kept(self):
        a = self.in_files()[0]
        self.answer(a, lambda i, r: "The kettle needs a new lid." if i in (4, 5) else good_rewrite(i))
        for p in self.in_files()[1:]:
            self.answer(p, lambda i, r: good_rewrite(i))
        r = self.run_merge()
        self.assertEqual((r["failed"], r["new_retry_chunks"]), ({"numbers": 2}, 1))
        retry = self.retry_files()[0]
        self.assertEqual([x["id"] for x in read_jsonl(retry)], ["c004", "c005"])
        self.answer(retry, lambda i, r: good_rewrite(i) if i == 4 else "The kettle needs a lid.")
        r = self.run_merge()
        self.assertEqual((r["passed"], r["passed_on_retry"], r["dropped"]), (29, 1, 1))
        self.assertEqual(r["dropped_by_reason"], {"numbers": 1})
        self.assertEqual(r["new_retry_chunks"], 0)
        self.assertEqual(r["retry_shards"], 0)
        ids = [x["id"] for x in read_jsonl(self.rewrites)]
        self.assertIn("c004", ids)
        self.assertNotIn("c005", ids)
        self.assertEqual(ids, sorted(ids))

    def test_missing_out_file_and_invalid_json(self):
        a, b, _c = self.in_files()
        self.answer(a, lambda i, r: good_rewrite(i))
        rows = read_jsonl(b)
        with open(ctlib.out_path(b), "w", encoding="utf-8") as f:
            for row in rows:
                if row["id"] == "c012":
                    f.write('{"id": "c012", "rewrite": "Kettle 12 "needs" a lid."}\n')
                else:
                    f.write(json.dumps({"id": row["id"],
                                        "rewrite": good_rewrite(int(row["id"][1:]))}) + "\n")
        r = self.run_merge()
        # a chunk no agent has done is not retried (split.py lists it again); a broken line is
        self.assertEqual(r["failed"], {"invalid_json": 1})
        self.assertEqual((r["not_done"], r["chunks_missing_out"], r["invalid_json_lines"]),
                         (10, 1, 1))
        self.assertEqual([x["id"] for f in self.retry_files() for x in read_jsonl(f)], ["c012"])
        c, _ = quiet(split.split, self.src, self.chunks, 10, 15)
        self.assertEqual((c["chunks_done"], c["chunks_done_with_gaps"], c["chunks_to_do"]),
                         (1, 1, 1))
        self.assertEqual(slurp(os.path.join(self.chunks, "toy-shard-00.txt")).split(),
                         [self.in_files()[2]])

    def test_out_lines_match_teacher_shape(self):
        for p in self.in_files():
            self.answer(p, lambda i, r: good_rewrite(i))
        r = self.run_merge()
        self.assertEqual((r["passed"], r["new_retry_chunks"]), (30, 0))
        line = read_jsonl(self.rewrites)[0]
        self.assertEqual(set(line), {"id", "rewrite", "prompt_sha", "model"})
        self.assertEqual(line["prompt_sha"], T.prompt_sha(T.load_prompt()))


class ItemChecks(unittest.TestCase):
    def test_reuses_teacher_checks(self):
        self.assertEqual(ctlib.item_problems("", "", ""), [])
        self.assertTrue(ctlib.item_problems("", "", "Hello."))
        self.assertTrue(ctlib.item_problems("the red cup", "", "Here is the red cup."))
        self.assertTrue(ctlib.item_problems("the red cup", "", "a\nb"))
        self.assertTrue(ctlib.item_problems("the red cup", "", None))
        self.assertEqual(ctlib.item_problems("um the red cup", "", "The red cup."), [])


class Normalise(unittest.TestCase):
    def n(self, text):
        return ctlib.normalise(text)

    def test_trailing_comma_dash_or_ellipsis_becomes_a_full_stop(self):
        for raw, want in (("The kettle is ready,", "The kettle is ready."),
                          ("The kettle is ready -", "The kettle is ready."),
                          ("The kettle is ready —", "The kettle is ready."),
                          ("The kettle is ready...", "The kettle is ready."),
                          ("The kettle is ready…", "The kettle is ready."),
                          ("水壶好了，", "水壶好了。"),
                          ("苹果、香蕉、", "苹果、香蕉。"),
                          ("水壶好了……", "水壶好了。"),
                          ("我们买了 kettle,", "我们买了 kettle.")):
            self.assertEqual(self.n(raw), (want, ["final_punctuation"]), raw)

    def test_missing_mark_is_added(self):
        self.assertEqual(self.n("The kettle holds 2"), ("The kettle holds 2.", ["final_punctuation"]))
        self.assertEqual(self.n("水壶好了"), ("水壶好了。", ["final_punctuation"]))

    def test_finished_sentences_and_empty_are_left_alone(self):
        for raw in ("The kettle is ready.", "Is the kettle ready?", "Ready!", "水壶好了。", "好了吗？",
                    "好！", 'He said "the kettle is ready."', "他说：“水壶好了。”",
                    "(The kettle is ready.)", "The kettle (the blue one)", "Steps:", ""):
            self.assertEqual(self.n(raw), (raw, []), raw)

    def test_lowercase_start_is_capitalised(self):
        self.assertEqual(self.n("the kettle is ready."), ("The kettle is ready.", ["capital"]))
        self.assertEqual(self.n("make sure the kettle is off."),
                         ("Make sure the kettle is off.", ["capital"]))
        self.assertEqual(self.n("ok."), ("Ok.", ["capital"]))

    def test_identifiers_names_and_commands_keep_lowercase(self):
        for raw in ("iPhone sales rose.", "eBay is down.", "macOS needs an update.",
                    "v2 ships today.", "kettle_size is wrong.", "e.g. the blue one.",
                    "src/app.ts is wrong.", "npm install first.", "git status, then commit.",
                    "cd into the folder.", "ls shows nothing.", "pip install it.",
                    "sudo is needed.", "curl the endpoint."):
            self.assertEqual(self.n(raw), (raw, []), raw)

    def test_spaces(self):
        self.assertEqual(self.n("  The kettle   is ready .  "), ("The kettle is ready.", ["spaces"]))
        self.assertEqual(self.n("Is it ready ?"), ("Is it ready?", ["spaces"]))
        self.assertEqual(self.n("水壶 ， 好了 。"), ("水壶， 好了。", ["spaces"]))
        for raw in ("Edit .env first.", "Use port :8080 now."):
            self.assertEqual(self.n(raw), (raw, []), raw)

    def test_rules_combine_and_non_strings_pass_through(self):
        self.assertEqual(self.n(" the kettle is ready ,"),
                         ("The kettle is ready.", ["spaces", "final_punctuation", "capital"]))
        self.assertEqual(self.n(None), (None, []))

    def test_merge_writes_normalised_text_and_counts_each_rule(self):
        tmp = tempfile.mkdtemp()
        try:
            chunks = os.path.join(tmp, "chunks")
            src = os.path.join(tmp, "toy.jsonl")
            write_jsonl(src, corpus_rows(4))
            quiet(split.split, src, chunks, 10, 15)
            path = os.path.join(chunks, "toy-0000.in.jsonl")
            write_jsonl(ctlib.out_path(path), [
                {"id": "c000", "rewrite": "kettle 0 needs a new lid,"},
                {"id": "c001", "rewrite": "Kettle 1 needs  a new lid ."},
                {"id": "c002", "rewrite": "Kettle 2 needs a new lid"},
                {"id": "c003", "rewrite": "Kettle 3 needs a new lid."}])
            out = os.path.join(tmp, "rewrites.jsonl")
            r, _ = quiet(merge.merge, "toy", chunks, out)
            self.assertEqual(r["passed"], 4)
            self.assertEqual(r["normalised"],
                             {"spaces": 1, "final_punctuation": 2, "capital": 1})
            self.assertEqual([x["rewrite"] for x in read_jsonl(out)],
                             ["Kettle %d needs a new lid." % i for i in range(4)])
        finally:
            shutil.rmtree(tmp)


class Heldout(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_chunk_has_no_approved_answer(self):
        info, _ = quiet(heldout.prepare, self.tmp)
        text = slurp(info["chunk"])
        rows = read_jsonl(info["chunk"])
        self.assertEqual(len(rows), 11)
        self.assertNotIn("approved", text)
        for r in rows:
            self.assertEqual(set(r), {"id", "verbatim", "terms"})
        for h in heldout.items():
            a = h["approved"]
            if a.strip() and ctlib.teacher.tn.compact(a) != ctlib.teacher.tn.compact(h["verbatim"]):
                self.assertNotIn(a, text)
        self.assertEqual(slurp(info["shard"]).split(), [info["chunk"]])

    def test_score_prints_pairs_but_never_own_dictations(self):
        info, _ = quiet(heldout.prepare, self.tmp)
        items = heldout.items()
        write_jsonl(ctlib.out_path(info["chunk"]),
                    [{"id": h["id"], "rewrite": h["approved"]} for h in items])
        (counts, lines), printed = quiet(heldout.score, ctlib.out_path(info["chunk"]))
        self.assertEqual(counts["items"], 11)
        self.assertEqual(json.loads(printed.splitlines()[0])["items"], 11)
        # his own dictations are out of the teacher material; if any come back, they stay unprinted
        own = [h for h in items if h["category"] == "own"]
        self.assertEqual(own, [])
        for h in own:
            if h["approved"].strip():
                self.assertNotIn(h["approved"], printed)
            self.assertNotIn(h["verbatim"], printed)
            self.assertTrue(any(ln.startswith("%s " % h["id"]) for ln in printed.splitlines()))
        shown = [h for h in items if h["category"] != "own" and h["approved"].strip()]
        for h in shown:
            self.assertIn(h["approved"], printed)


class Instructions(unittest.TestCase):
    def test_current_and_carries_rules_and_examples(self):
        text = slurp(make_instructions.OUT)
        self.assertEqual(text, make_instructions.render(), "run make_instructions.py")
        prompt = T.load_prompt()
        for line in prompt.splitlines():
            if line[:3].rstrip(".").isdigit() or line.startswith("10."):
                self.assertIn(line, text)
        ex = T.prompt_examples(prompt)
        self.assertEqual(len(ex), 18)
        for terms, transcript, rewrite in ex:
            self.assertIn("<terms>%s</terms>\n<transcript>%s</transcript>\n<rewrite>%s</rewrite>"
                          % (terms, transcript, rewrite), text)
        self.assertNotIn("Reply with exactly one line", text)


if __name__ == "__main__":
    unittest.main()
