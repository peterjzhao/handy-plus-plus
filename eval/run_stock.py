#!/usr/bin/env python3
"""Run a stock model over a test set through the app's headless mode and
write an outputs file for score.py.

    python3 eval/run_stock.py TESTSET --binary PATH/TO/handy --model MODEL_ID --out outputs.jsonl
        [--gate] [--no-terms] [--resume] [--limit N] [--timeout 600]

Per dictation it runs:
    handy --transcribe-file TESTSET/wav/<id>.wav --model MODEL_ID --json
          [--vocabulary-file <terms, one per line>] [--gate]
and writes {"id", "output", "raw_text", "best_ms", "audio_secs", "load_ms",
"terms_sent", "exit"} per line, or {"id", "output": "", "error": ...} when the
run fails. The console shows counts only, never dictated text.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import data  # noqa: E402


def vocabulary_text(terms):
    """One term per line, as cli.rs parse_vocabulary reads it: whitespace
    (newlines included) collapsed, blanks dropped."""
    lines = []
    for t in terms or []:
        if not isinstance(t, str):
            continue
        t = re.sub(r"\s+", " ", t).strip()
        if t:
            lines.append(t)
    return "\n".join(lines) + ("\n" if lines else "")


def command(binary, wav, model, vocab_path=None, gate=False, extra=()):
    cmd = [binary, "--transcribe-file", wav, "--model", model, "--json"]
    if vocab_path:
        cmd += ["--vocabulary-file", vocab_path]
    if gate:
        cmd.append("--gate")
    cmd += list(extra)
    return cmd


def parse_stdout(stdout):
    """The last stdout line that is a JSON object with a 'text' field."""
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict) and "text" in obj:
            return obj
    return None


def run_one(args, row, folder, tmp):
    wav = os.path.join(folder, row.get("wav") or "wav/%s.wav" % row["id"])
    if not os.path.isfile(wav):
        return {"id": row["id"], "output": "", "error": "no wav"}
    terms = [] if args.no_terms else (row.get("terms") or [])
    vocab = vocabulary_text(terms)
    vocab_path = None
    if vocab:
        vocab_path = os.path.join(tmp, "terms-%s.txt" % row["id"])
        with open(vocab_path, "w", encoding="utf-8") as f:
            f.write(vocab)
    cmd = command(args.binary, wav, args.model, vocab_path, args.gate, args.extra_arg or ())
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=args.timeout)
    except subprocess.TimeoutExpired:
        return {"id": row["id"], "output": "", "error": "timeout"}
    except OSError as e:
        return {"id": row["id"], "output": "", "error": "cannot run binary: %s" % type(e).__name__}
    out = proc.stdout.decode("utf-8", "replace")
    obj = parse_stdout(out)
    rec = {"id": row["id"], "exit": proc.returncode, "terms_sent": len(vocab.splitlines())}
    if proc.returncode == 3 and args.gate:
        rec.update({"output": "", "gate": (obj or {}).get("gate"), "gated_out": True})
        return rec
    if proc.returncode != 0 or obj is None:
        rec.update({"output": "", "error": "exit %d" % proc.returncode if proc.returncode else "no JSON on stdout"})
        return rec
    rec.update({
        "output": obj.get("text") or "",
        "raw_text": obj.get("raw_text"),
        "best_ms": obj.get("best_ms"),
        "audio_secs": obj.get("audio_secs"),
        "load_ms": obj.get("load_ms"),
        "model": obj.get("model"),
    })
    if obj.get("gate") is not None:
        rec["gate"] = obj.get("gate")
    return rec


def main(argv=None, out=sys.stdout):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("testset")
    p.add_argument("--binary", required=True, help="path to the handy binary")
    p.add_argument("--model", required=True, help="model id (see handy --list-models)")
    p.add_argument("--out", required=True, help="outputs JSONL to write")
    p.add_argument("--gate", action="store_true", help="pass --gate: the dictation speech gate runs first, "
                                                       "as in the app; no speech gives empty output")
    p.add_argument("--no-terms", action="store_true", help="send no screen terms")
    p.add_argument("--all", action="store_true", help="include dictations not reviewed")
    p.add_argument("--resume", action="store_true", help="keep lines already in --out and skip their ids")
    p.add_argument("--limit", type=int, help="stop after this many dictations")
    p.add_argument("--timeout", type=float, default=600, help="seconds per dictation")
    p.add_argument("--extra-arg", action="append", help="extra argument for the binary (repeatable)")
    args = p.parse_args(argv)

    rows = data.read_jsonl(os.path.join(args.testset, "manifest.jsonl"))
    if not args.all:
        rows = [r for r in rows if r.get("reviewed") and r.get("corrected_text") is not None]
    done = {}
    if args.resume and os.path.exists(args.out):
        for r in data.read_jsonl(args.out):
            if not r.get("error"):
                done[r["id"]] = r
    todo = [r for r in rows if r["id"] not in done]
    if args.limit is not None:
        todo = todo[:args.limit]
    results = dict(done)
    counts = {"ok": 0, "error": 0, "gated_out": 0}
    with tempfile.TemporaryDirectory() as tmp:
        for i, row in enumerate(todo, 1):
            rec = run_one(args, row, args.testset, tmp)
            results[row["id"]] = rec
            key = "error" if rec.get("error") else ("gated_out" if rec.get("gated_out") else "ok")
            counts[key] += 1
            # rewrite after each dictation so an interrupted run can --resume
            data.write_jsonl(args.out, [results[k] for k in sorted(results, key=str)])
            if i % 10 == 0:
                out.write("%d of %d done\n" % (i, len(todo)))
    data.write_jsonl(args.out, [results[k] for k in sorted(results, key=str)])
    out.write("ran %d dictations: %d ok, %d gated out, %d errors; kept %d from before\n" % (
        len(todo), counts["ok"], counts["gated_out"], counts["error"], len(done)))
    return 1 if counts["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
