import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import make_bundle as mb  # noqa: E402

FAKE_PRIVATE = [
    "so this is the first private sentence I said\nand it carries on here.",
    "This is the first private sentence.",
    "second private thing that was dictated aloud",
    "Second private thing, dictated.",
    "third private remark about some private matter",
    "Third private remark about it.",
]


class Bundle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.repo = os.path.join(self.tmp, "repo")
        os.makedirs(os.path.join(self.repo, "training"))
        self.private = os.path.join(self.tmp, "own_dictations.json")
        json.dump(FAKE_PRIVATE, open(self.private, "w"))
        open(os.path.join(self.repo, "training", "ok.py"), "w").write("print('fine')\n")
        open(os.path.join(self.repo, "training", "other.py"), "w").write("not listed\n")

    def run_build(self, files, private=None):
        out = os.path.join(self.tmp, "out")
        os.makedirs(out, exist_ok=True)
        err, so = io.StringIO(), io.StringIO()
        with redirect_stderr(err), redirect_stdout(so):
            try:
                r = mb.build(out, repo=self.repo, private=private or self.private, files=files, optional=[])
            except SystemExit as e:
                return None, err.getvalue() + so.getvalue() + str(e)
        return r, err.getvalue() + so.getvalue()

    def test_reads_the_private_texts(self):
        self.assertEqual(mb.own_texts(self.private), FAKE_PRIVATE)

    def test_without_the_private_file_the_check_is_skipped_and_says_so(self):
        leak = os.path.join(self.repo, "training", "leak.md")
        open(leak, "w").write("second private thing that was dictated aloud\n")
        (tgz, chosen), log = self.run_build(["training/ok.py", "training/leak.md"],
                                            private=os.path.join(self.tmp, "absent.json"))
        self.assertIn("training/leak.md", tarfile.open(tgz).getnames())
        self.assertIn("leak check skipped", log)

    def test_a_malformed_private_file_is_refused(self):
        bad = os.path.join(self.tmp, "bad.json")
        open(bad, "w").write('{"not": "a list"}')
        r, log = self.run_build(["training/ok.py"], private=bad)
        self.assertIsNone(r)
        self.assertIn("JSON list", log)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "out", "bundle.tgz")))

    def test_clean_bundle_has_only_the_listed_files(self):
        (tgz, chosen), log = self.run_build(["training/ok.py"])
        names = tarfile.open(tgz).getnames()
        self.assertIn("training/ok.py", names)
        self.assertNotIn("training/other.py", names)
        self.assertIn("0 hits", log)

    def test_refuses_a_file_with_a_private_line_and_never_prints_it(self):
        leak = os.path.join(self.repo, "training", "leak.md")
        # a reflowed, recased copy of one line still counts
        open(leak, "w").write("notes\nSECOND private   thing that was\ndictated aloud\n")
        r, log = self.run_build(["training/ok.py", "training/leak.md"])
        self.assertIsNone(r)
        self.assertIn("refused", log)
        self.assertIn("training/leak.md", log)
        self.assertNotIn("private thing", log.lower())
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "out", "bundle.tgz")))

    def test_the_real_bundle_is_clean(self):
        # the actual file list, against the private file when this checkout has one
        out = tempfile.mkdtemp()
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            tgz, chosen = mb.build(out)
        names = tarfile.open(tgz).getnames()
        self.assertFalse(any(n.startswith(("docs", "eval/tests")) for n in names))
        self.assertIn("training/data/teacher_prompt.md", names)
        self.assertIn("eval/strict.py", names)


if __name__ == "__main__":
    unittest.main()
