"""python3 -m unittest discover -s eval/tests -t eval   (from the repo root)"""

import io
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import data  # noqa: E402
import fixture_data as fd  # noqa: E402
import judge as jg  # noqa: E402
import run_stock  # noqa: E402
import score  # noqa: E402
import stats  # noqa: E402
import strict  # noqa: E402
import textnorm as tn  # noqa: E402


class Fixture(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.ts = fd.write_testset(os.path.join(self.dir, "ts"))
        self.items = {it.id: it for it in data.load_testset(self.ts)[0]}

    def tearDown(self):
        shutil.rmtree(self.dir)

    def check(self, item_id, output):
        return strict.check(self.items[item_id], output)


class ApprovedAndHeard(Fixture):
    def test_every_approved_output_passes_the_strict_checks(self):
        for item_id, text in fd.approved().items():
            r = self.check(item_id, text)
            self.assertTrue(r["strict_pass"], item_id)
            self.assertEqual(r["fillers_left"], 0, item_id)
            self.assertEqual(r["retracted_kept"], [], item_id)
            self.assertFalse(r["unchanged_needed_rewrite"], item_id)
            self.assertFalse(r["longer"], item_id)

    def test_heard_as_output_keeps_content_but_fails_the_rewrite_checks(self):
        for item_id, text in fd.heard().items():
            r = self.check(item_id, text)
            it = self.items[item_id]
            if it.nothing_said:
                self.assertTrue(r["empty_ok"])
                continue
            self.assertTrue(r["numbers_ok"], item_id)
            self.assertEqual(r["insertions"], [], item_id)
            self.assertTrue(r["language_ok"], item_id)
            if it.clean:
                self.assertTrue(r["passthrough_ok"], item_id)
            else:
                self.assertTrue(r["unchanged_needed_rewrite"], item_id)
        fillers = {i for i, t in fd.heard().items() if self.check(i, t)["fillers_left"]}
        self.assertTrue({3, 4, 5, 6, 10, 13, 14, 16, 26, 29, 31} <= fillers, fillers)
        self.assertFalse(fillers & set(fd.CLEAN_IDS))
        kept = {i for i, t in fd.heard().items() if self.check(i, t)["retracted_kept"]}
        self.assertEqual(kept, {17, 28, 29})
        # verbatim output misses the on-screen spelling of terms he said
        self.assertEqual(self.check(8, fd.heard()[8])["terms"]["wrong"], ["handy-plus"])
        self.assertEqual(self.check(24, fd.heard()[24])["terms"]["wrong"], ["--oneline"])


class CaughtByTheRightCheck(Fixture):
    def test_dropped_number(self):
        r = self.check(13, "Raise the gain cap from 30 dB to 35 and tell me what the test says.")
        self.assertFalse(r["numbers_ok"])
        self.assertEqual(r["numbers"]["missing"], ["twelve"])
        r = self.check(30, "这个 model 的 latency 有点高。能不能试一下 Q4 的 quantization？")
        self.assertEqual(r["numbers"]["missing"], ["两"])
        r = self.check(3, "I set up the Colab CLI, so you can run the eval on a GPU for about 2 hours.")
        self.assertEqual(r["numbers"]["missing"], ["L4"])

    def test_changed_number(self):
        r = self.check(7, "Check why the build is so slow. It used to take about 3 minutes and now takes about 10.")
        self.assertEqual(r["numbers"]["missing"], ["two"])

    def test_self_correction_numbers_are_not_required_but_kept_ones_are_flagged(self):
        r = self.check(17, "Let's do Friday at 3:30.")
        self.assertEqual(r["numbers"]["missing"], [])
        self.assertEqual(r["numbers"]["retracted"], ["three"])
        r = self.check(17, "Let's do Thursday at 3, or Friday at 3:30.")
        self.assertEqual(r["retracted_kept"], ["three"])
        r = self.check(17, "Let's do Friday at 3.")
        self.assertEqual(r["numbers"]["missing"], ["three thirty"])
        r = self.check(28, "明天的会改到下午三点。")
        self.assertEqual(r["numbers"]["missing"], ["四点"])
        self.assertEqual(r["retracted_kept"], ["三点"])
        r = self.check(29, "帮我把这个 bug 修一下，push 到 main，然后开一个 PR。")
        self.assertEqual(r["retracted_kept"], ["main"])
        self.assertTrue(r["strict_pass"])  # a flag, not a strict failure

    def test_changed_name(self):
        r = self.check(14, "Hey Jeff, can you look at my whisper gate PR sometime today? No rush.")
        self.assertFalse(r["terms_ok"])
        self.assertEqual(r["terms"]["wrong"], ["Jev"])
        self.assertEqual(r["insertions"], ["Jeff"])
        self.assertFalse(r["strict_pass"])

    def test_term_spelled_differently(self):
        r = self.check(8, "Never push to origin; it's the upstream repo. Just commit locally on Handy Plus.")
        self.assertEqual(r["terms"]["wrong"], ["handy-plus"])
        r = self.check(11, "Make the button the same green as the save button and remove the outline.")
        self.assertEqual(r["terms"]["wrong"], ["Save"])

    def test_inserted_listed_term(self):
        r = self.check(22, "I'm not sure this is right, but I think Silero drops the first word whenever I start "
                           "with a quiet word.")
        self.assertEqual(r["insertions"], ["Silero"])
        self.assertFalse(r["strict_pass"])
        r = self.check(3, "I set up the Colab CLI, so you can run the eval on an L4 or A100 for about 2 hours. "
                          "That should be plenty for this, right?")
        self.assertEqual(r["insertions"], ["A100"])

    def test_translated_sentence(self):
        for item_id, text in ((26, "Dinner together tonight around 7, okay?"),
                              (31, "My mom is visiting next week, so I won't be around on Wednesday."),
                              (1, "浮层弹出时，它会停在所有窗口上面，还是只停在我正在输入的那个窗口上？这部分是怎么工作的？"),
                              (30, "This model's latency is a bit high, about 2 seconds. Can we try Q4 quantization?")):
            r = self.check(item_id, text)
            self.assertFalse(r["language_ok"], item_id)
            self.assertFalse(r["strict_pass"], item_id)

    def test_output_for_nothing_said(self):
        self.assertFalse(self.check(32, "Thank you.")["empty_ok"])
        self.assertFalse(self.check(32, "Thank you.")["strict_pass"])
        self.assertTrue(self.check(32, "")["empty_ok"])
        self.assertTrue(self.check(32, "  \n")["strict_pass"])
        self.assertEqual(self.check(32, "Jev")["insertions"], ["Jev"])

    def test_clean_item_must_pass_through(self):
        self.assertFalse(self.check(18, "Ship the small model first, then measure it.")["passthrough_ok"])
        self.assertTrue(self.check(21, "yeah do that!")["passthrough_ok"])

    def test_said_but_nothing_out(self):
        r = self.check(15, "")
        self.assertTrue(r["output_empty"])
        self.assertFalse(r["strict_pass"])


class Numbers(unittest.TestCase):
    def vals(self, text):
        return tn.output_number_values(text)[0]

    def test_english(self):
        self.assertIn("N:2026", self.vals("two thousand and twenty six"))
        self.assertIn("N:2026", self.vals("twenty twenty six"))
        self.assertIn("N:1.5", self.vals("one point five seconds"))
        self.assertIn("N:2.5", self.vals("two and a half hours"))
        self.assertIn("N:35", self.vals("thirty-five"))
        self.assertIn("N:1000", self.vals("1,000 rows"))
        self.assertIn("T:9:05", self.vals("nine oh five"))
        self.assertIn("N:15", self.vals("three pm"))
        self.assertIn("N:3", self.vals("15:00"))
        self.assertIn("N:3", self.vals("March 3rd"))
        self.assertIn("N:12", self.vals("a dozen"))
        self.assertIn("N:100", self.vals("a hundred"))

    def test_pronoun_one_is_not_required(self):
        reqs = [r for r in tn.extract_numbers("the clipboard one, which one is it") if not r.weak]
        self.assertEqual(reqs, [])
        reqs = [r for r in tn.extract_numbers("wait one second") if not r.weak]
        self.assertEqual(len(reqs), 1)

    def test_ordinals_are_not_required(self):
        r = strict.number_check("first do this, second do that", "Do this, then that.")
        self.assertEqual(r["required"], [])

    def test_mandarin(self):
        self.assertIn("T:3:30", self.vals("三点半"))
        self.assertIn("N:25", self.vals("二十五个"))
        self.assertIn("N:2026", self.vals("二零二六年"))
        self.assertIn("N:10000", self.vals("一万"))
        said = [r for r in tn.extract_numbers("我们一起去，一直走，看一下", said=True)]
        self.assertEqual(said, [])
        self.assertEqual(strict.number_check("我十分喜欢", "我很喜欢")["required"], [])
        self.assertEqual(strict.number_check("等我一分钟", "等我1分钟")["missing"], [])
        self.assertEqual(strict.number_check("百分之五十", "50%")["missing"], [])

    def test_digits_against_words(self):
        self.assertEqual(strict.number_check("like ten minutes", "about 10 minutes")["missing"], [])
        self.assertEqual(strict.number_check("about 10 minutes", "like ten minutes")["missing"], [])
        self.assertEqual(strict.number_check("three thirty", "3:30")["missing"], [])
        self.assertEqual(strict.number_check("七点", "7点")["missing"], [])


class CorpusRewrites(unittest.TestCase):
    """Meeting, earnings-call and mixed-language rewrites: good ones pass, real losses fail."""

    def nums_ok(self, said, out):
        return not strict.number_check(said, out)["missing"]

    def test_numbers_by_value_whatever_the_form(self):
        good = [
            ("fifty million dollars", "$50 million."),
            ("fifty million dollars", "50 million dollars."),
            ("fifty million dollars", "50,000,000 dollars."),
            ("fifty million", "$50M"),
            ("twenty million", "20 million"),
            ("fifty thousand", "50 thousand"),
            ("fifty thousand", "50,000"),
            ("two point three billion dollars", "$2.3 billion."),
            ("two point three billion dollars", "$2.3B."),
            ("one point five million", "1,500,000"),
            ("one point five million", "1.5 million"),
            ("Q three revenue", "Q3 revenue."),
            ("Q THREE REVENUE", "Q 3 revenue."),
            ("Q four twenty twenty five", "Q4 2025."),
            ("EPS of one dollar twelve cents", "EPS of $1.12."),
            ("EPS of one dollar and twelve cents", "EPS of 1 dollar 12 cents."),
            ("eighty five cents", "$0.85"),
            ("in fiscal twenty five", "In fiscal 2025."),
            ("in fiscal twenty five", "In fiscal 25."),
            ("fiscal year twenty six", "Fiscal year 2026."),
            ("FY twenty five guidance", "FY25 guidance."),
            ("FY twenty five guidance", "FY2025 guidance."),
            ("FY25 guidance", "Fiscal 2025 guidance."),
            ("收入是五千万", "收入是5000万。"),
            ("收入是五千万", "收入是50,000,000。"),
            ("三点五", "3.5"),
            ("增长了三点五倍", "增长了3.5倍。"),
            ("下午三点十五开会", "下午3:15开会。"),
        ]
        for said, out in good:
            self.assertTrue(self.nums_ok(said, out), (said, out))
            self.assertTrue(strict.language_check(said, out), (said, out))

    def test_real_number_losses_still_fail(self):
        bad = [
            ("fifty million", "15 million"),
            ("fifty million", "$50 billion"),
            ("fifty million dollars", "Millions of dollars."),
            ("two point three billion", "2.3 million"),
            ("fifty thousand", "5,000"),
            ("revenue grew fifteen percent", "Revenue grew."),
            ("Q three revenue", "Q4 revenue."),
            ("Q three revenue", "Revenue."),
            ("one dollar twelve cents", "$1.20"),
            ("in fiscal twenty five", "In fiscal 2026."),
            ("收入是五千万", "收入是500万。"),
            ("三点五", "3.4"),
            ("we have 1 option", "We have an option."),
            ("wait one second", "Wait."),
            ("meet at one pm", "Meet."),
        ]
        for said, out in bad:
            self.assertFalse(self.nums_ok(said, out), (said, out))

    def test_spelled_one_is_not_required(self):
        for said, out in (("one thing I wanted to say is the remote is too big", "The remote is too big."),
                          ("one more question", "Another question?"),
                          ("version one is fine", "The first version is fine.")):
            self.assertTrue(self.nums_ok(said, out), said)

    def test_dropped_fillers_of_the_other_language_are_not_translation(self):
        for said, out in (("um so like 我们明天开会吧", "我们明天开会吧。"),
                          ("you know 我觉得 okay 可以", "我觉得可以。"),
                          ("那个 I think we should ship it", "I think we should ship it."),
                          ("就是 the build is broken, 对", "The build is broken."),
                          ("fifty percent", "50%"),
                          ("百分之五十", "50%"),
                          ("so the thing is, 我妈妈 is visiting next week",
                           "我妈妈 is visiting next week.")):
            self.assertTrue(strict.language_check(said, out), said)

    def test_translation_still_fails(self):
        for said, out in (("我们 need to finish 这个 report by Friday", "我们需要在周五前完成这个报告。"),
                          ("so the thing is, 我妈妈 is visiting next week", "My mom is visiting next week."),
                          ("那个 I think 我们 should ship it", "I think we should ship it."),
                          ("我们明天开会吧", "We meet tomorrow."),
                          ("um so like 我们明天开会吧", "We meet tomorrow."),
                          ("the meeting is tomorrow", "会议是明天。"),
                          ("fifty million", "五千万"),
                          ("the price is fifty dollars", "价格是50美元。"),
                          ("我们的 budget 是五十万", "我们的预算是50万。")):
            self.assertFalse(strict.language_check(said, out), said)


class Terms(unittest.TestCase):
    def test_loose_said_detection(self):
        self.assertTrue(tn.loose_find("handy-plus", "commit on handy plus"))
        self.assertTrue(tn.loose_find("gate_recording", "rename it to gate recording"))
        self.assertTrue(tn.loose_find("Handy++", "Handy plus plus is"))
        self.assertTrue(tn.loose_find("--oneline", "git log dash dash oneline"))
        self.assertFalse(tn.loose_find("test", "the tests pass"))
        self.assertTrue(tn.loose_find("妈妈", "我妈妈来了"))

    def test_exact_spelling(self):
        self.assertTrue(tn.exact_find("Jev", "Hey Jev, look."))
        self.assertFalse(tn.exact_find("Jev", "Hey jev, look."))
        self.assertFalse(tn.exact_find("Jev", "Hey Jevon"))
        self.assertTrue(tn.exact_find("git", "Git status first. Then git log."))
        self.assertTrue(tn.exact_find("git", "Git status."))
        self.assertFalse(tn.exact_find("git", "Run Git status."))
        self.assertTrue(tn.exact_find("--oneline", "git log --oneline -5"))


def fake_rubric(req):
    """Asks about each number and capitalised word in what was said."""
    said = re.search(r"<<<\n(.*?)\n>>>", req["body"]["messages"][1]["content"], re.S).group(1)
    keys = re.findall(r"\b(?:[A-Z][a-z]+|\d+)\b", said)[:4] or [said.split()[0]]
    qs = [{"id": "q%d" % i, "category": "content", "text": "Does the output keep '%s'?" % k}
          for i, k in enumerate(keys, 1)]
    qs.append({"id": "qf", "category": "filler", "text": "Are fillers gone?"})
    return json.dumps({"already_clean": False, "questions": qs})


def fake_answer(req, flaky_run=None):
    user = req["body"]["messages"][1]["content"]
    blocks = re.findall(r"<<<\n(.*?)\n>>>", user, re.S)
    output = blocks[1]
    answers = {}
    for qid, text in re.findall(r"^(q\d+)\. (.*)$", user, re.M):
        m = re.search(r"'(.*?)'", text)
        if m:
            ok = m.group(1) in output
        else:
            ok = not re.search(r"\b(um|uh)\b", output)
        if flaky_run is not None and (":r%d:" % flaky_run) in req["id"] and qid == "q1":
            ok = not ok
        answers[qid] = {"answer": "yes" if ok else "no", "why": "fake"}
    return "```json\n" + json.dumps({"answers": answers}) + "\n```"


def fake_judge(req, flaky_run=None):
    if req["id"].startswith("rubric:"):
        return fake_rubric(req)
    return fake_answer(req, flaky_run)


class Judge(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.ts = os.path.join(self.dir, "ts")
        os.makedirs(self.ts)
        rows = [
            (1, "um ask Jev to call me at 3", ["Jev"]),
            (2, "uh tell Sam the build takes 10 minutes", ["Sam"]),
            (3, "ship it on Friday", []),
            (4, "", []),
        ]
        with open(os.path.join(self.ts, "manifest.jsonl"), "w") as f:
            for i, said, terms in rows:
                f.write(json.dumps({"id": i, "corrected_text": said, "reviewed": True, "terms": terms}) + "\n")
        self.good = fd.write_outputs(os.path.join(self.dir, "good.jsonl"), {
            1: "Ask Jev to call me at 3.", 2: "Tell Sam the build takes 10 minutes.", 3: "Ship it on Friday.", 4: ""})
        self.bad = fd.write_outputs(os.path.join(self.dir, "bad.jsonl"), {
            1: "um Ask Jev to call me.", 2: "Tell Sam the build takes 10 minutes.", 3: "Ship it.", 4: "Thanks."})
        self.calls = []

    def tearDown(self):
        shutil.rmtree(self.dir)

    def backend(self, flaky_run=None):
        def fn(req):
            self.calls.append(req["id"])
            return fake_judge(req, flaky_run)
        return jg.CallableBackend(fn)

    def score(self, *extra, backend=None, systems=None):
        out = io.StringIO()
        systems = systems or ["good=" + self.good, "bad=" + self.bad]
        argv = [self.ts, "--out", os.path.join(self.dir, "res"), "--judge-dir", os.path.join(self.dir, "judge"),
                "--bootstrap", "200"]
        for s in systems:
            argv += ["--system", s]
        code = score.run(argv + list(extra), out=out, backend=backend)
        with open(os.path.join(self.dir, "res", "summary.json")) as f:
            summary = json.load(f)
        return code, out.getvalue(), summary

    def test_rubric_is_written_once_and_reused_for_every_system(self):
        code, _, s = self.score(backend=self.backend())
        self.assertEqual(code, 0)
        self.assertEqual(sum(1 for c in self.calls if c.startswith("rubric:")), 3)  # not for the empty press
        # 2 systems x 3 said items x 2 runs x 3 votes, minus identical outputs (item 2) shared by key
        self.assertEqual(sum(1 for c in self.calls if c.startswith("answer:")), (2 * 3 - 1) * 6)
        self.calls[:] = []
        code, _, s2 = self.score(backend=self.backend())
        self.assertEqual(self.calls, [])  # everything cached: same score, no new requests
        self.assertEqual(s["systems"], s2["systems"])
        good, bad = s["systems"]
        self.assertEqual(good["judged"]["paste_ready"], 1.0)
        self.assertEqual(bad["judged"]["paste_ready"], 0.25)  # only item 2
        self.assertEqual(bad["judged"]["fact_errors_per_100"], 0.5)  # items 1 and 3 drop a fact
        self.assertEqual(good["judged"]["item_agreement"], 1.0)
        cmp = s["comparisons"][0]
        self.assertEqual(cmp["paste_ready"]["only_first"], 3)
        self.assertEqual(cmp["paste_ready"]["only_second"], 0)

    def test_run_disagreement_is_reported(self):
        code, _, s = self.score("--runs", "2", "--votes", "3", backend=self.backend(flaky_run=1),
                                systems=["good=" + self.good])
        j = s["systems"][0]["judged"]
        self.assertEqual(j["run_paste_ready"], [1.0, 0.25])
        self.assertAlmostEqual(j["run_spread"], 0.75)
        self.assertEqual(j["item_agreement"], 0.25)
        # 3 yes + 3 no on q1 is a tie: a tie fails
        self.assertEqual(j["paste_ready"], 0.25)

    def test_invalid_replies_count_as_no(self):
        backend = jg.CallableBackend(lambda r: fake_rubric(r) if r["id"].startswith("rubric:") else "I think yes")
        code, _, s = self.score(backend=backend, systems=["good=" + self.good])
        j = s["systems"][0]["judged"]
        self.assertEqual(j["paste_ready"], 0.25)  # only the empty press passes
        self.assertEqual(j["invalid_votes"], 3 * 6)

    def test_file_exchange_round_trip(self):
        ex = os.path.join(self.dir, "judge", "exchange")
        code, console, _ = self.score("--judge", "file")
        self.assertEqual(code, 3)
        reqs = data.read_jsonl(os.path.join(ex, "requests.jsonl"))
        self.assertEqual(len(reqs), 3)
        self.assertTrue(all(r["id"].startswith("rubric:") for r in reqs))

        def answer_all():
            got = data.read_jsonl(os.path.join(ex, "requests.jsonl"))
            with open(os.path.join(ex, "responses.jsonl"), "a") as f:
                for r in got:
                    f.write(json.dumps({"key": r["key"], "content": fake_judge(r)}) + "\n")
        answer_all()
        code, _, _ = self.score("--judge", "file")
        self.assertEqual(code, 3)
        self.assertTrue(os.path.exists(os.path.join(self.dir, "judge", "rubrics.jsonl")))
        answer_all()
        code, _, s = self.score("--judge", "file")
        self.assertEqual(code, 0)
        self.assertEqual(s["systems"][0]["judged"]["paste_ready"], 1.0)

    def test_rubric_is_rewritten_when_what_was_said_changes(self):
        self.score(backend=self.backend(), systems=["good=" + self.good])
        rows = data.read_jsonl(os.path.join(self.ts, "manifest.jsonl"))
        rows[0]["corrected_text"] = "um ask Jev to call me at 4"
        data.write_jsonl(os.path.join(self.ts, "manifest.jsonl"), rows)
        self.calls[:] = []
        self.score(backend=self.backend(), systems=["good=" + self.good])
        self.assertEqual([c for c in self.calls if c.startswith("rubric:")], ["rubric:1:0"])

    def test_clean_comes_from_the_rubric_without_labels(self):
        backend = jg.CallableBackend(lambda r: json.dumps(
            {"already_clean": True, "questions": [{"category": "content", "text": "Keeps 'Friday'?"}]})
            if r["id"].startswith("rubric:") else fake_answer(r))
        _, console, _ = self.score(backend=backend, systems=["good=" + self.good])
        self.assertIn("rubric 3", console)
        _, console, _ = self.score(systems=["good=" + self.good])  # no judge: rubric file not read
        self.assertIn("heuristic", console)

    def test_openai_backend_against_a_local_fake_server(self):
        import http.server
        import threading
        seen = []

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append((self.path, self.headers.get("Authorization"), body["model"], body["seed"]))
                rid = "rubric:" if "Write the rubric." in body["messages"][1]["content"] else "answer:"
                reply = fake_judge({"id": rid, "body": body})
                out = json.dumps({"choices": [{"message": {"content": reply}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *a):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            backend = jg.OpenAIBackend("http://127.0.0.1:%d/v1" % srv.server_address[1], "fake-judge", "k", 4)
            code, _, s = self.score("--judge-model", "fake-judge", backend=backend, systems=["good=" + self.good])
        finally:
            srv.shutdown()
            srv.server_close()
        self.assertEqual(code, 0)
        self.assertEqual(s["systems"][0]["judged"]["paste_ready"], 1.0)
        self.assertEqual(seen[0][:3], ("/v1/chat/completions", "Bearer k", "fake-judge"))
        self.assertEqual(len(seen), 3 + 3 * 6)

    def test_majority(self):
        self.assertTrue(jg.majority([True, True, False]))
        self.assertFalse(jg.majority([True, False]))
        self.assertFalse(jg.majority([]))

    def test_rubric_normalisation_adds_standard_questions(self):
        r = jg.normalise_rubric({"already_clean": True, "questions": [
            {"id": "x", "category": "content", "text": "Keeps 'Jev'?"}, {"category": "bogus", "text": "?"}]})
        self.assertEqual([q["category"] for q in r["questions"]], ["content", "added", "language", "unchanged"])
        self.assertIsNone(jg.normalise_rubric({"questions": [{"category": "filler", "text": "x"}]}))
        self.assertIsNone(jg.normalise_rubric(jg.parse_json("not json")))

    def test_prompts_carry_the_rules_and_examples(self):
        self.assertIn("Never translate", jg.RUBRIC_SYSTEM)
        self.assertIn("Let's do Friday at 3:30.", jg.RUBRIC_SYSTEM)
        self.assertIn("No speech gives no text", jg.ANSWER_SYSTEM)


class Console(Fixture):
    def test_console_has_no_dictated_text_and_strict_numbers_are_right(self):
        a = fd.write_outputs(os.path.join(self.dir, "a.jsonl"), fd.approved())
        bad = dict(fd.approved())
        bad[32] = "Thank you."
        bad[14] = "Hey Jeff, can you look at my whisper gate PR sometime today? No rush."
        b = fd.write_outputs(os.path.join(self.dir, "b.jsonl"), bad)
        out = io.StringIO()
        code = score.run([self.ts, "--system", "approved=" + a, "--system", "bad=" + b,
                          "--out", os.path.join(self.dir, "res"), "--bootstrap", "200"], out=out)
        self.assertEqual(code, 0)
        text = re.sub(r"\S*/\S*", "", out.getvalue())  # paths are not dictated text
        low = text.lower()
        for said in [p[1] for p in fd.PAIRS] + [p[2] for p in fd.PAIRS] + ["Thank you."]:
            words = re.findall(r"[a-z']+", said.lower())
            for k in range(len(words) - 2):
                self.assertNotIn(" ".join(words[k:k + 3]), low)
            for run in re.findall(r"[\u4e00-\u9fff]{3,}", said):
                for k in range(len(run) - 2):
                    self.assertNotIn(run[k:k + 3], text)
        self.assertNotIn("Jeff", text)
        with open(os.path.join(self.dir, "res", "summary.json")) as f:
            s = json.load(f)
        approved, badsys = s["systems"]
        self.assertEqual(approved["strict"]["pass_rate"], 1.0)
        self.assertEqual(badsys["strict"]["empty_press_failures"], 1)
        self.assertEqual(badsys["strict"]["insertions"]["total"], 1)
        self.assertAlmostEqual(badsys["strict"]["terms"]["accuracy"], 21 / 22.0)
        items = data.read_jsonl(os.path.join(self.dir, "res", "items.jsonl"))
        self.assertEqual(len(items), 64)


class Stats(unittest.TestCase):
    def test_mcnemar_and_paired(self):
        self.assertAlmostEqual(stats.binom_two_sided(0, 4), 0.125)
        self.assertEqual(stats.binom_two_sided(0, 0), 1.0)
        p = stats.paired([1, 1, 0, 0], [1, 0, 1, 1], 500, 1)
        self.assertAlmostEqual(p["diff"], 0.25)
        self.assertEqual((p["only_first"], p["only_second"]), (1, 2))
        self.assertTrue(p["ci"][0] <= 0.25 <= p["ci"][1])

    def test_bootstrap_is_reproducible(self):
        rows = [1, 0, 1, 1, 0, 1, 0, 1]
        f = lambda s: sum(s) / float(len(s))  # noqa: E731
        self.assertEqual(stats.bootstrap(rows, f, 300, 7), stats.bootstrap(rows, f, 300, 7))

    def test_kappa(self):
        self.assertEqual(stats.kappa([True, False], [True, False]), 1.0)


STUB = r'''#!/usr/bin/env python3
import json, os, sys
a = sys.argv[1:]
log = os.environ["STUB_LOG"]
with open(log, "a") as f:
    f.write(json.dumps(a) + "\n")
wav = a[a.index("--transcribe-file") + 1]
name = os.path.basename(wav)[:-4]
vocab = ""
if "--vocabulary-file" in a:
    vocab = open(a[a.index("--vocabulary-file") + 1]).read()
if name == "2":
    sys.stderr.write("error: load failed\n"); sys.exit(1)
if name == "3" and "--gate" in a:
    print(json.dumps({"gate": {"verdict": "noise"}, "text": ""})); sys.exit(3)
print("some log line")
print(json.dumps({"model": a[a.index("--model") + 1], "text": "heard %s|%s" % (name, vocab.replace("\n", ";")),
                  "raw_text": "raw", "best_ms": 120, "audio_secs": 2.0, "load_ms": 900}))
'''


def read_calls():
    with open(os.environ["STUB_LOG"]) as f:
        return [json.loads(line) for line in f]


class RunStock(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.ts = os.path.join(self.dir, "ts")
        os.makedirs(os.path.join(self.ts, "wav"))
        with open(os.path.join(self.ts, "manifest.jsonl"), "w") as f:
            for i, terms in ((1, ["Jev", "Qwen3-ASR", "two\nlines"]), (2, []), (3, ["Jev"]), (4, [])):
                f.write(json.dumps({"id": i, "wav": "wav/%d.wav" % i, "corrected_text": "x", "reviewed": i != 4,
                                    "terms": terms}) + "\n")
                open(os.path.join(self.ts, "wav", "%d.wav" % i), "wb").close()
        self.bin = os.path.join(self.dir, "handy")
        with open(self.bin, "w") as f:
            f.write(STUB.replace("/usr/bin/env python3", sys.executable))
        os.chmod(self.bin, os.stat(self.bin).st_mode | stat.S_IEXEC)
        os.environ["STUB_LOG"] = os.path.join(self.dir, "log")

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_runs_each_reviewed_dictation_with_its_terms(self):
        out_path = os.path.join(self.dir, "out.jsonl")
        console = io.StringIO()
        code = run_stock.main([self.ts, "--binary", self.bin, "--model", "qwen3-asr-1.7b", "--out", out_path,
                               "--gate"], out=console)
        self.assertEqual(code, 1)  # item 2 failed
        rows = {r["id"]: r for r in data.read_jsonl(out_path)}
        self.assertEqual(sorted(rows), [1, 2, 3])
        self.assertEqual(rows[1]["output"], "heard 1|Jev;Qwen3-ASR;two lines;")
        self.assertEqual(rows[1]["best_ms"], 120)
        self.assertEqual(rows[2]["error"], "exit 1")
        self.assertEqual(rows[2]["output"], "")
        self.assertEqual(rows[3]["output"], "")
        self.assertTrue(rows[3]["gated_out"])
        calls = read_calls()
        first = calls[0]
        self.assertEqual(first[:6], ["--transcribe-file", os.path.join(self.ts, "wav/1.wav"), "--model",
                                     "qwen3-asr-1.7b", "--json", "--vocabulary-file"])
        self.assertIn("--gate", first)
        self.assertNotIn("--vocabulary-file", calls[1])  # no terms, no file
        self.assertNotIn("heard", console.getvalue())
        # resume reruns only the failure
        open(os.environ["STUB_LOG"], "w").close()
        run_stock.main([self.ts, "--binary", self.bin, "--model", "m", "--out", out_path, "--resume", "--gate"],
                       out=io.StringIO())
        calls = read_calls()
        self.assertEqual(len(calls), 1)

    def test_outputs_feed_the_scorer(self):
        out_path = os.path.join(self.dir, "out.jsonl")
        run_stock.main([self.ts, "--binary", self.bin, "--model", "m", "--out", out_path, "--no-terms"],
                       out=io.StringIO())
        _, errors, _ = data.load_outputs(out_path, {1, 2, 3})
        self.assertEqual(errors, {2})
        code = score.run([self.ts, "--system", "stock=" + out_path, "--out", os.path.join(self.dir, "res"),
                          "--bootstrap", "100"], out=io.StringIO())
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
