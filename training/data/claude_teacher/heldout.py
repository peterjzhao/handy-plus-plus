"""Measure rewriting agents on the held-out approved pairs (teacher_heldout.json).

    python3 training/data/claude_teacher/heldout.py prepare --out training/out/chunks
        writes heldout-0000.in.jsonl ({"id", "verbatim", "terms"} only, no approved answers)
        and heldout-shard-00.txt; start one agent on the shard as for a corpus.

    python3 training/data/claude_teacher/heldout.py score training/out/chunks/heldout-0000.out.jsonl
        prints the counts line (teacher.heldout_counts, as teacher.py --check-heldout does), then
        each item: id, PASS or FAIL, what was written and the approved text. Items in category "own"
        (stand-ins for the owner's own dictations) show id and PASS or FAIL only.

A rewrite that fails the merge checks (format, language, numbers, terms, length) counts as no
valid reply, as it would for teacher.py.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ctlib  # noqa: E402

T = ctlib.teacher
NAME = "heldout"
PRIVATE = {"own"}  # pairs 1 to 3, stand-ins for the owner's own dictations: never printed


def items():
    return T.load_heldout()["items"]


def chunk_rows():
    return [{"id": h["id"], "verbatim": h["verbatim"], "terms": h["terms"]} for h in items()]


def prepare(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(os.path.abspath(out_dir), "%s-0000.in.jsonl" % NAME)
    ctlib.write_if_changed(path, ctlib.dumps_lines(chunk_rows()))
    shards = ctlib.write_shards(out_dir, NAME, [path], 15)
    return {"items": len(chunk_rows()), "chunk": path, "shard": shards[0]}


def score(out_file, show=True):
    its = items()
    results, stats = ctlib.check_chunk(chunk_rows(), out_file)
    outputs = {h["id"]: results[ctlib.key(h["id"])][0] for h in its}
    counts = T.heldout_counts(its, outputs)
    counts["rejected_by_checks"] = sum(1 for k, (_rw, why) in results.items() if why)
    counts["chunk"] = {k: v for k, v in stats.items() if k != "structural_ok"}
    lines = [json.dumps(counts, sort_keys=True)]
    written = {}
    if os.path.exists(out_file):
        with open(out_file, encoding="utf-8") as f:
            for line in f:
                try:
                    o = json.loads(line)
                    written.setdefault(ctlib.key(o["id"]), o.get("rewrite"))
                except (ValueError, TypeError, KeyError):
                    pass
    for h in its:
        out = outputs[h["id"]]
        it = T.eval_data.Item(h["id"], h["verbatim"], h["terms"], h.get("language"))
        it.clean = bool(h.get("clean"))
        ok = bool(T.strict.check(it, out or "", missing_output=out is None)["strict_pass"])
        lines.append("%s %s" % (h["id"], "PASS" if ok else "FAIL"))
        if h.get("category") in PRIVATE:
            continue
        why = results[ctlib.key(h["id"])][1]
        w = written.get(ctlib.key(h["id"]))
        lines.append("  wrote:    %s%s" % ("(none)" if w is None else w,
                                          "  [rejected: %s]" % why if why else ""))
        lines.append("  approved: %s" % h["approved"])
    if show:
        print("\n".join(lines))
    return counts, lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", required=True, help="folder for the chunk and shard file")
    s = sub.add_parser("score")
    s.add_argument("out_file", help="the agent's heldout-0000.out.jsonl")
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        print(json.dumps(prepare(a.out)))
    else:
        score(a.out_file)


if __name__ == "__main__":
    main()
