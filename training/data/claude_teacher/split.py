"""Split a corpus of transcripts into chunk files for rewriting agents, and shard lists for them.

    python3 training/data/claude_teacher/split.py training/out/transcripts/<corpus>.jsonl \
        --out training/out/chunks --chunk 100 --per-agent 15

Writes <corpus>-NNNN.in.jsonl (CHUNK lines each, {"id", "verbatim", "terms"}) and
<corpus>-shard-KK.txt (the absolute paths of at most PER_AGENT chunk files that still need an
agent). Deterministic. A chunk that already has a .out.jsonl is never rewritten and is left out of
the shards: rerun split.py after a wave to get shards for the chunks no agent finished. Lines of an
out file that are missing or bad are merge.py's job (retry chunks); "chunks_done_with_gaps" counts
out files that are not complete (an id missing, out of order, or not JSON). Prints counts only.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ctlib  # noqa: E402


def split(transcripts, out_dir, chunk=100, per_agent=15):
    if chunk < 1 or per_agent < 1:
        raise SystemExit("--chunk and --per-agent must be at least 1")
    name = os.path.basename(transcripts)
    corpus = name[:-len(".jsonl")] if name.endswith(".jsonl") else name
    rows = ctlib.read_rows(transcripts)
    ctlib.unique_or_exit(rows, transcripts)
    os.makedirs(out_dir, exist_ok=True)
    counts = {"corpus": corpus, "lines": len(rows), "chunks": 0, "chunks_written": 0,
              "chunks_done": 0, "chunks_done_with_gaps": 0, "chunks_to_do": 0, "shards": 0}
    todo = []
    for n, s in enumerate(range(0, len(rows), chunk)):
        part = [ctlib.chunk_row(r) for r in rows[s:s + chunk]]
        path = os.path.join(os.path.abspath(out_dir), "%s-%04d.in.jsonl" % (corpus, n))
        counts["chunks"] += 1
        if os.path.exists(ctlib.out_path(path)) and os.path.exists(path):
            # an agent has done it: lines that failed go through merge.py's retry chunks
            _results, stats = ctlib.check_chunk(ctlib.read_rows(path), ctlib.out_path(path))
            counts["chunks_done" if stats["structural_ok"] else "chunks_done_with_gaps"] += 1
            continue
        counts["chunks_written"] += int(ctlib.write_if_changed(path, ctlib.dumps_lines(part)))
        todo.append(path)
    counts["chunks_to_do"] = len(todo)
    counts["shards"] = len(ctlib.write_shards(out_dir, corpus, todo, per_agent))
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("transcripts")
    ap.add_argument("--out", required=True, help="folder for chunk and shard files")
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--per-agent", type=int, default=15)
    a = ap.parse_args(argv)
    print(json.dumps(split(a.transcripts, a.out, a.chunk, a.per_agent)))


if __name__ == "__main__":
    main()
