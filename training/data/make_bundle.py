#!/usr/bin/env python3
"""Make the one tarball that goes to a Colab VM, from an explicit list of files.

    python3 training/data/make_bundle.py [--out DIR]     # from anywhere; prints the tarball path

Only the files in FILES (and OPTIONAL, when present) are copied into a staging folder and packed
as `training/...` and `eval/...`, to be unpacked in /content. Nothing else in the repo is read for
the bundle: not `docs/`, not `eval/tests/` (its fixture holds all 32 approved pairs), not logs.

The owner's own dictations must never leave his Mac. Their texts live only in a git-ignored local
file, `training/private/own_dictations.json` (a JSON list of strings; set HANDY_PRIVATE_NEEDLES to
use another path). Before packing, every staged file is searched for any of those texts (whole
text, each line and each sentence, case and spacing ignored). A hit fails the build. Only counts
are printed, never the text. Without the file (any checkout but his) there is nothing to look for,
so the check is skipped and says so.
"""

import argparse
import json
import os
import re
import shutil
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PRIVATE = os.path.join(REPO, "training", "private", "own_dictations.json")

FILES = [
    "training/vm_setup.sh",
    "training/launch.sh",
    "training/smoke_sft.py",
    "training/qwen3_asr_sft.py",
    "training/check_labels.py",
    "training/data/prepare_corpora.py",
    "training/data/teacher.py",
    "training/data/teacher_prompt.md",
    "training/data/teacher_heldout.json",
    "training/data/make_terms.py",
    "training/data/augment.py",
    "training/data/build_jsonl.py",
    "eval/strict.py",
    "eval/textnorm.py",
    "eval/data.py",
]
OPTIONAL = [
    "training/train_rewriter.py",
    "training/run_proof.sh",
    "training/serve_teacher.sh",
    "training/dryrun_data.sh",
    "training/setup_train.sh",
    "training/full_prep.sh",
    "training/setup_r.sh",
    "training/dry_checks.sh",
    "training/dev_eval.py",
    "training/data/import_rewrites.py",
]
MIN_FRAGMENT = 20  # characters; shorter pieces are too common to mean anything


def norm(s):
    return " ".join(s.casefold().split())


def private_path():
    return os.environ.get("HANDY_PRIVATE_NEEDLES") or PRIVATE


def own_texts(path=None):
    """The owner's private dictation texts, or [] when the local file is absent."""
    path = path or private_path()
    if not os.path.exists(path):
        return []
    try:
        data = json.load(open(path, encoding="utf-8"))
    except ValueError:
        raise SystemExit("make_bundle: %s is not valid JSON" % path)
    if not isinstance(data, list) or not all(isinstance(t, str) and t.strip() for t in data):
        raise SystemExit("make_bundle: %s must be a JSON list of non-empty strings" % path)
    return data


def needles(texts):
    """Whole texts, their lines and their sentences, normalised, long enough to be telling."""
    found = set()
    for t in texts:
        pieces = [t] + t.splitlines() + re.split(r"(?<=[.?!])\s+", " ".join(t.split()))
        for p in pieces:
            p = norm(p)
            if len(p) >= MIN_FRAGMENT:
                found.add(p)
    return sorted(found)


def leaks(path, needle_list):
    try:
        text = open(path, encoding="utf-8").read()
    except UnicodeDecodeError:
        text = open(path, "rb").read().decode("utf-8", "replace")
    hay = norm(text)
    return sum(1 for n in needle_list if n in hay)


def build(out_dir, repo=REPO, private=None, files=FILES, optional=OPTIONAL):
    stage = os.path.join(out_dir, "stage")
    if os.path.exists(stage):
        shutil.rmtree(stage)
    chosen = list(files) + [f for f in optional if os.path.exists(os.path.join(repo, f))]
    for rel in chosen:
        src = os.path.join(repo, rel)
        if not os.path.isfile(src):
            raise SystemExit("make_bundle: missing %s" % rel)
        dst = os.path.join(stage, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
    nl = needles(own_texts(private))
    if not nl:
        print("make_bundle: no private dictations to look for, leak check skipped", file=sys.stderr)
    hits = {rel: leaks(os.path.join(stage, rel), nl) for rel in chosen}
    bad = {k: v for k, v in hits.items() if v}
    if bad:
        shutil.rmtree(stage)
        for rel, n in sorted(bad.items()):
            print("make_bundle: %s holds %d piece(s) of a private dictation" % (rel, n), file=sys.stderr)
        raise SystemExit("make_bundle: refused; nothing packed")
    tgz = os.path.join(out_dir, "bundle.tgz")
    with tarfile.open(tgz, "w:gz") as tar:
        for top in ("training", "eval"):
            if os.path.isdir(os.path.join(stage, top)):
                tar.add(os.path.join(stage, top), arcname=top)
    print("make_bundle: %d files, %d checks each, 0 hits: %s" % (len(chosen), len(nl), tgz))
    return tgz, chosen


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(REPO, "training", "logs", "bundle"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    build(a.out)


if __name__ == "__main__":
    main()
