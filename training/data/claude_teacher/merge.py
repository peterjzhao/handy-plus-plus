"""Check the agents' out files for a corpus, collect the good rewrites, and set up retries.

    python3 training/data/claude_teacher/merge.py <corpus> --chunks training/out/chunks \
        --out training/out/rewrites/<corpus>.jsonl [--chunk 100 --per-agent 15]

Every <corpus>-NNNN.out.jsonl is checked against its .in.jsonl (missing file, missing, extra,
repeated or reordered ids, invalid JSON) and every rewrite with teacher.py's own checks (format,
empty, language, numbers, terms, length). Rerun it as often as you like: it recomputes everything
from the chunk files.

- A chunk with no out file yet is counted as "not_done" and nothing else happens to it: rerun
  split.py to get shards for those chunks.

- Good lines go to --out, in corpus order, as {"id", "rewrite", "prompt_sha", "model"}: the same
  shape teacher.py writes, so build_jsonl.py reads it as rewrites.jsonl.
- A line that fails its first try and is in no retry chunk yet goes into a new
  <corpus>-retry-NNNN.in.jsonl; <corpus>-retry-shard-KK.txt list the retry chunks that have no
  out file yet, for another round of agents.
- A line that fails in its retry chunk too is dropped and counted. A retry chunk with no out file
  yet is pending, not dropped.

Before it is checked, every rewrite goes through ctlib.normalise: spaces tidied, a trailing comma,
、, dash or ellipsis (or no mark at all) turned into a full stop or 。, and a lowercase first letter
capitalised unless the first word is an identifier or a command; "normalised" counts how many
rewrites each rule changed. Prints one line of counts. Never prints transcript or rewrite text.
"""

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ctlib  # noqa: E402


def merge(corpus, chunks_dir, out, chunk=100, per_agent=15):
    originals = ctlib.list_chunks(chunks_dir, corpus, ctlib.CHUNK_RE)
    retries = ctlib.list_chunks(chunks_dir, corpus, ctlib.RETRY_RE)
    if not originals:
        raise SystemExit("no %s-NNNN.in.jsonl chunk files in %s" % (corpus, chunks_dir))
    c = collections.OrderedDict([
        ("corpus", corpus), ("chunks", len(originals)), ("retry_chunks", len(retries)),
        ("items", 0), ("not_done", 0), ("passed", 0), ("passed_first_try", 0), ("passed_on_retry", 0),
        ("failed", collections.Counter()), ("in_retry", 0), ("pending_retry", 0),
        ("dropped", 0), ("dropped_by_reason", collections.Counter()),
        ("chunks_missing_out", 0), ("chunks_reordered", 0), ("extra_ids", 0),
        ("invalid_json_lines", 0), ("new_retry_chunks", 0), ("retry_shards", 0),
        ("normalised", {r: 0 for r in ctlib.NORMALISE_RULES}),
    ])

    def tally(stats):
        for rule, n in stats["normalised"].items():
            c["normalised"][rule] += n
        c["chunks_missing_out"] += stats["missing_out_file"]
        c["chunks_reordered"] += stats["reordered"]
        c["extra_ids"] += stats["extra_ids"]
        c["invalid_json_lines"] += stats["invalid_json_lines"]

    first, rows = collections.OrderedDict(), {}
    for _n, path in originals:
        in_rows = ctlib.read_rows(path)
        results, stats = ctlib.check_chunk(in_rows, ctlib.out_path(path))
        tally(stats)
        for r in in_rows:
            k = ctlib.key(r["id"])
            if k in first:
                raise SystemExit("%s: an id appears in two chunks" % os.path.basename(path))
            first[k] = results[k]
            rows[k] = r

    second = {}  # key -> (rewrite, reason) from a retry chunk; reason "pending" if not done yet
    retry_paths_open = []
    for _n, path in retries:
        in_rows = ctlib.read_rows(path)
        results, stats = ctlib.check_chunk(in_rows, ctlib.out_path(path))
        if stats["missing_out_file"]:
            results = {k: (None, "pending") for k in results}
            retry_paths_open.append(path)
        else:
            tally(stats)
        for r in in_rows:
            second[ctlib.key(r["id"])] = results[ctlib.key(r["id"])]

    good, new_failed = [], []
    for k, (rw, reason) in first.items():
        c["items"] += 1
        if reason == "missing_out_file" and k not in second:
            c["not_done"] += 1
            continue
        if reason is None:
            c["passed"] += 1
            c["passed_first_try"] += 1
            good.append((rows[k]["id"], rw))
            continue
        c["failed"][reason] += 1
        if k not in second:
            new_failed.append(rows[k])
            c["in_retry"] += 1
            c["pending_retry"] += 1
            continue
        c["in_retry"] += 1
        rw2, reason2 = second[k]
        if reason2 is None:
            c["passed"] += 1
            c["passed_on_retry"] += 1
            good.append((rows[k]["id"], rw2))
        elif reason2 == "pending":
            c["pending_retry"] += 1
        else:
            c["dropped"] += 1
            c["dropped_by_reason"][reason2] += 1

    # new retry chunks: only lines that failed and sit in no retry chunk yet
    nxt = (retries[-1][0] + 1) if retries else 0
    for s in range(0, len(new_failed), chunk):
        part = [ctlib.chunk_row(r) for r in new_failed[s:s + chunk]]
        path = os.path.join(os.path.abspath(chunks_dir), "%s-retry-%04d.in.jsonl" % (corpus, nxt))
        ctlib.write_if_changed(path, ctlib.dumps_lines(part))
        retry_paths_open.append(path)
        c["new_retry_chunks"] += 1
        nxt += 1
    c["retry_chunks"] += c["new_retry_chunks"]
    c["retry_shards"] = len(ctlib.write_shards(chunks_dir, corpus + "-retry", retry_paths_open,
                                               per_agent))

    sha = ctlib.teacher.prompt_sha(ctlib.teacher.load_prompt())
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    ctlib.write_if_changed(out, ctlib.dumps_lines(
        {"id": i, "rewrite": rw, "prompt_sha": sha, "model": ctlib.MODEL} for i, rw in good))
    c["failed"] = dict(sorted(c["failed"].items()))
    c["dropped_by_reason"] = dict(sorted(c["dropped_by_reason"].items()))
    return c


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("corpus")
    ap.add_argument("--chunks", required=True, help="folder with the chunk files")
    ap.add_argument("--out", required=True, help="rewrites file to write")
    ap.add_argument("--chunk", type=int, default=100, help="lines per new retry chunk")
    ap.add_argument("--per-agent", type=int, default=15, help="retry chunks per retry shard")
    a = ap.parse_args(argv)
    print(json.dumps(merge(a.corpus, a.chunks, a.out, a.chunk, a.per_agent)))


if __name__ == "__main__":
    main()
