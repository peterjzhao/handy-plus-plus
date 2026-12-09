import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(REPO, "eval", "tests"))

import teacher  # noqa: E402
import fixture_data as fd  # noqa: E402

# Pairs 1 to 3 ("own") stand in for the owner's own dictations: in neither half, as the originals were.
OWN = {1, 2, 3}
CATEGORIES = {"agent", "message", "clean", "uncertain", "literal", "mandarin", "nothing"}


class PromptAndSplit(unittest.TestCase):
    def setUp(self):
        self.prompt = teacher.load_prompt()
        self.held = teacher.load_heldout()

    def test_eighteen_examples_eleven_held_out_disjoint_and_complete(self):
        ex = teacher.prompt_examples(self.prompt)
        self.assertEqual(len(ex), 18)
        held_ids = [h["id"] for h in self.held["items"]]
        self.assertEqual(len(held_ids), 11)
        self.assertEqual(len(self.held["prompt_ids"]), 18)
        self.assertFalse(set(held_ids) & set(self.held["prompt_ids"]))
        self.assertEqual(sorted(held_ids + self.held["prompt_ids"]), sorted(set(range(1, 33)) - OWN))

    def test_own_dictations_are_in_neither_half(self):
        pairs = {p[0]: p for p in fd.PAIRS}
        files = [teacher.PROMPT_PATH, teacher.HELDOUT_PATH]
        text = "".join(open(f, encoding="utf-8").read() for f in files)
        for pid in OWN:
            for s in (fd.raw_text(pid, pairs[pid][1]), pairs[pid][2]):
                self.assertNotIn(s, text, "pair %d" % pid)  # message names the pair, never the text
        self.assertFalse({str(i) for i in OWN} & set(self.held["category"]))

    def test_examples_match_the_approved_pairs(self):
        pairs = {p[0]: p for p in fd.PAIRS}
        ex = teacher.prompt_examples(self.prompt)
        for (terms, transcript, rewrite), pid in zip(ex, self.held["prompt_ids"]):
            p = pairs[pid]
            self.assertEqual(transcript, fd.raw_text(pid, p[1]))
            self.assertEqual(rewrite, p[2])
            self.assertEqual(terms, " ".join(p[3]))  # joined as the app joins them
        for h in self.held["items"]:
            p = pairs[h["id"]]
            self.assertEqual(h["approved"], p[2])
            self.assertEqual(h["terms"], p[3])

    def test_both_halves_cover_the_categories(self):
        cat = {int(k): v for k, v in self.held["category"].items()}
        held = {cat[h["id"]] for h in self.held["items"]}
        shown = {cat[i] for i in self.held["prompt_ids"]}
        self.assertEqual(held, CATEGORIES)
        # "nothing said" has one pair; empty input never reaches the model
        self.assertEqual(shown, CATEGORIES - {"nothing"})

    def test_prompt_has_the_ten_rules_and_the_format(self):
        for n in range(1, 11):
            self.assertIn("\n%d. " % n, self.prompt)
        self.assertIn("<rewrite>the text to paste</rewrite>", self.prompt)
        self.assertEqual(len(teacher.prompt_sha(self.prompt)), 12)

    def test_user_message(self):
        m = teacher.user_message("so  um\nyes", ["Jev", " TEN  VAD "])
        self.assertEqual(m, "<terms>Jev TEN VAD</terms>\n<transcript>so um yes</transcript>")
        self.assertEqual(teacher.user_message("hi", "a b"), "<terms>a b</terms>\n<transcript>hi</transcript>")
        self.assertEqual(teacher.user_message("hi", None), "<terms></terms>\n<transcript>hi</transcript>")


class Parsing(unittest.TestCase):
    def test_accepts_strict_reply(self):
        self.assertEqual(teacher.parse_reply("<rewrite>Start without me.</rewrite>"), "Start without me.")
        self.assertEqual(teacher.parse_reply("  <rewrite> x </rewrite>\n"), "x")
        self.assertEqual(teacher.parse_reply("<think>\n\n</think>\n<rewrite>x</rewrite>"), "x")
        self.assertEqual(teacher.parse_reply("<rewrite></rewrite>"), "")

    def test_rejects_everything_else(self):
        bad = [None, "Start without me.", "Here you go: <rewrite>x</rewrite>",
               "<rewrite>x</rewrite> (I removed the fillers)", "<rewrite>x</rewrite><rewrite>y</rewrite>",
               "<rewrite>Here is the rewrite: x</rewrite>", "<rewrite>- a\n- b</rewrite>",
               "<rewrite>a\nb</rewrite>", "<rewrite>x", "<think>hmm</think><think>x</think><rewrite>x</rewrite>",
               "<rewrite># Title</rewrite>"]
        for raw in bad:
            with self.assertRaises(teacher.ReplyError, msg=raw):
                teacher.parse_reply(raw)


class Checks(unittest.TestCase):
    def test_approved_pairs_pass(self):
        for pid, heard, pasted, terms, _lang in fd.PAIRS:
            self.assertEqual(teacher.check_rewrite(heard, terms, pasted), [], pid)

    def test_failures_are_named(self):
        heard = fd.heard()
        p = teacher.check_rewrite(heard[13], ["dB"], "Raise the gain cap to 35 and set the minimum gain.")
        self.assertTrue(any(x.startswith("numbers") for x in p), p)
        p = teacher.check_rewrite(heard[14], ["Jev", "Jeff"], "Hey Jeff, can you look at my PR today?")
        self.assertTrue(any(x.startswith("terms") for x in p), p)
        p = teacher.check_rewrite(heard[27], [], "Please look at this error: it can't find the model.")
        self.assertTrue(any(x.startswith("language") for x in p), p)
        self.assertEqual(teacher.check_rewrite("", ["Jev"], "Jev"), ["empty: text for empty input"])
        self.assertEqual(teacher.check_rewrite("ship it", [], ""), ["empty: no text for speech"])
        self.assertEqual(teacher.check_rewrite("um uh 嗯", [], ""), [])
        p = teacher.check_rewrite("yes do it", [], "Yes, please go ahead and do it right now.")
        self.assertTrue(any(x.startswith("length") for x in p), p)


class FakeServer(object):
    """An OpenAI-compatible endpoint on localhost that answers from a function."""

    def __init__(self, answer):
        outer = self
        self.bodies = []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(n))
                outer.bodies.append(body)
                content = answer(body)
                out = json.dumps({"choices": [{"message": {"role": "assistant", "content": content},
                                               "finish_reason": "stop"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = "http://127.0.0.1:%d/v1" % self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def transcript_of(body):
    user = [m for m in body["messages"] if m["role"] == "user"][0]["content"]
    return user.split("<transcript>", 1)[1].split("</transcript>", 1)[0]


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.approved = {" ".join(p[1].split()): p[2] for p in fd.PAIRS}

    def answer_approved(self, body):
        return "<rewrite>%s</rewrite>" % self.approved[transcript_of(body)]

    def test_run_writes_resumes_and_skips_empty(self):
        srv = FakeServer(self.answer_approved)
        try:
            inp = os.path.join(self.dir, "in.jsonl")
            out = os.path.join(self.dir, "out.jsonl")
            with open(inp, "w") as f:
                for pid, heard, _p, terms, _l in fd.PAIRS[:6] + fd.PAIRS[-1:]:
                    # heard as corrected: "collab" with Colab listed would count as an insertion
                    f.write(json.dumps({"id": pid, "verbatim": heard, "terms": terms}) + "\n")
            client = teacher.Client(srv.url, "fake")
            prompt = teacher.load_prompt()
            a = teacher.parse_args(["--in", inp, "--out", out, "--model", "fake", "--concurrency", "3"])
            c = teacher.run(a, client, prompt)
            self.assertEqual(c["ok"], 7)
            self.assertEqual(c["empty_in"], 1)
            self.assertEqual(len(srv.bodies), 6)  # the empty item made no call
            b = srv.bodies[0]
            self.assertEqual(b["temperature"], 0)
            self.assertEqual(b["chat_template_kwargs"], {"enable_thinking": False})
            self.assertEqual(b["messages"][0]["content"], prompt)
            rows = teacher.read_jsonl(out)
            self.assertEqual({r["id"] for r in rows}, {1, 2, 3, 4, 5, 6, 32})
            self.assertEqual([r["rewrite"] for r in rows if r["id"] == 32], [""])
            with self.assertRaises(SystemExit):
                teacher.run(a, client, prompt)
            a = teacher.parse_args(["--in", inp, "--out", out, "--model", "fake", "--resume"])
            c = teacher.run(a, client, prompt)
            self.assertEqual(c["ok"], 0)
            self.assertEqual(c["skipped_resume"], 7)
        finally:
            srv.close()

    def test_bad_reply_retried_once_then_error(self):
        srv = FakeServer(lambda body: "Sure! Here it is.")
        try:
            out, reason = teacher.rewrite_one(teacher.Client(srv.url, "fake"), "sys", "ship it", [])
            self.assertIsNone(out)
            self.assertTrue(reason.startswith("format"))
            self.assertEqual(len(srv.bodies), 2)
            self.assertIn("not usable", srv.bodies[1]["messages"][-1]["content"])
        finally:
            srv.close()

    def test_check_heldout_prints_counts(self):
        srv = FakeServer(self.answer_approved)
        try:
            c = teacher.check_heldout(teacher.Client(srv.url, "fake"), teacher.load_prompt())
            self.assertEqual(c["items"], 11)
            self.assertEqual(c["strict_pass"], 11)
            self.assertEqual(c["no_valid_reply"], 0)
            self.assertEqual(len(srv.bodies), 10)  # item 32 is empty
        finally:
            srv.close()

    def test_heldout_counts_catch_a_bad_teacher(self):
        held = teacher.load_heldout()["items"]
        outs = {h["id"]: h["verbatim"] for h in held}  # a teacher that copies
        c = teacher.heldout_counts(held, outs)
        self.assertEqual(c["unchanged_needed_rewrite"], 9)  # all but 19 (clean) and 32 (empty)
        self.assertEqual(c["fillers_left"] > 0, True)


if __name__ == "__main__":
    unittest.main()
