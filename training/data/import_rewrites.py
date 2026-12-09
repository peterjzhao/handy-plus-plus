#!/usr/bin/env python3
"""Turn rewrites written elsewhere into rewrites.jsonl, through the checks teacher.py applies to a
teacher's replies.

    python3 training/data/import_rewrites.py --in ROOT/teacher_in.jsonl \
        --rewrites FILE [FILE ...] --out ROOT/rewrites.jsonl --source NAME

Each rewrite file has lines {"id", "rewrite"}. A rewrite must pass the same format rules as the
inside of a teacher reply (one line, no commentary, no list, no tags) and `check_rewrite`
(language, numbers, terms, not longer than what was said). A reject is written with "error", as
teacher.py writes one, and build_jsonl.py leaves it out. Prints counts, never text:
{"items", "ok", "rejected", "missing", "unknown_ids", "duplicates", "reasons": {...}}.
Ids in teacher_in with no rewrite are counted as missing and not written.
"""

import argparse
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import teacher  # noqa: E402


def validate(verbatim, terms, rewrite):
    """[] if usable, else the problems (the same wording teacher.py records)."""
    if not isinstance(rewrite, str):
        return ["format: rewrite is not text"]
    try:
        inner = teacher.parse_reply("<rewrite>%s</rewrite>" % rewrite.strip())
    except teacher.ReplyError as e:
        return [str(e)]
    return teacher.check_rewrite(verbatim, terms, inner)


def run(inp, rewrite_files, out, source):
    rows = teacher.read_jsonl(inp)
    teacher.validate_input(rows)
    want = {r["id"]: r for r in rows}
    got, dup, unknown = {}, 0, 0
    for path in rewrite_files:
        for r in teacher.read_jsonl(path):
            rid = r.get("id")
            if rid not in want:
                unknown += 1
                continue
            if rid in got:
                dup += 1
                continue
            got[rid] = r.get("rewrite")
    c = Counter()
    reasons = Counter()
    with open(out, "w", encoding="utf-8") as f:
        for rid, row in want.items():
            if rid not in got:
                c["missing"] += 1
                continue
            text = got[rid]
            problems = validate(row["verbatim"], row.get("terms"), text)
            line = {"id": rid, "rewrite": text.strip() if not problems else text, "prompt_sha": None,
                    "model": source}
            if problems:
                line["error"] = "; ".join(problems)
                line["rewrite"] = None
                c["rejected"] += 1
                for p in problems:
                    reasons[p.split(":")[0]] += 1
            else:
                c["ok"] += 1
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    res = {"items": len(want), "ok": c["ok"], "rejected": c["rejected"], "missing": c["missing"],
           "unknown_ids": unknown, "duplicates": dup, "reasons": dict(reasons)}
    print(json.dumps(res, sort_keys=True))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--rewrites", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default="external")
    a = ap.parse_args(argv)
    run(a.inp, a.rewrites, a.out, a.source)


if __name__ == "__main__":
    main()
