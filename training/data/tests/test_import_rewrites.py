import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import import_rewrites as ir  # noqa: E402


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


class Import(unittest.TestCase):
    def test_good_bad_missing_unknown(self):
        d = tempfile.mkdtemp()
        write(os.path.join(d, "in.jsonl"), [
            {"id": "a", "verbatim": "um so we need uh three of them by friday", "terms": []},
            {"id": "b", "verbatim": "it costs twenty five dollars", "terms": []},
            {"id": "c", "verbatim": "那个我们明天见吧", "terms": []},
            {"id": "d", "verbatim": "okay let's go", "terms": []},
            {"id": "e", "verbatim": "send it now", "terms": []},
        ])
        write(os.path.join(d, "rw.jsonl"), [
            {"id": "a", "rewrite": "We need three of them by Friday."},
            {"id": "b", "rewrite": "It costs some dollars."},          # lost number
            {"id": "c", "rewrite": "See you tomorrow."},               # translated
            {"id": "e", "rewrite": "Sure! Here is the rewrite:\nSend it now."},  # format
            {"id": "zz", "rewrite": "Not asked for."},
        ])
        out = os.path.join(d, "rewrites.jsonl")
        with redirect_stdout(io.StringIO()):
            c = ir.run(os.path.join(d, "in.jsonl"), [os.path.join(d, "rw.jsonl")], out, "test")
        self.assertEqual(c["ok"], 1)
        self.assertEqual(c["rejected"], 3)
        self.assertEqual(c["missing"], 1)
        self.assertEqual(c["unknown_ids"], 1)
        self.assertEqual(c["reasons"].get("numbers"), 1)
        self.assertEqual(c["reasons"].get("language"), 1)
        lines = {r["id"]: r for r in map(json.loads, open(out, encoding="utf-8"))}
        self.assertEqual(lines["a"]["rewrite"], "We need three of them by Friday.")
        self.assertNotIn("error", lines["a"])
        self.assertIsNone(lines["b"]["rewrite"])
        self.assertIn("error", lines["b"])
        self.assertNotIn("d", lines)


if __name__ == "__main__":
    unittest.main()
