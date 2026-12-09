"""Loading the test set and system outputs."""

import json
import os


class Item(object):
    __slots__ = ("id", "said", "terms", "language", "raw_text", "clean", "clean_source", "wav")

    def __init__(self, id, said, terms, language=None, raw_text=None, wav=None):
        self.id = id
        self.said = said or ""
        self.terms = [t for t in (terms or []) if isinstance(t, str) and t.strip()]
        self.language = language
        self.raw_text = raw_text
        self.clean = None
        self.clean_source = None
        self.wav = wav

    @property
    def nothing_said(self):
        return not self.said.strip()


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                raise ValueError("%s: line %d is not JSON" % (path, n))
    return rows


def write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)


def load_testset(folder):
    """Reviewed items from manifest.jsonl, in id order, plus counts skipped.

    An item counts only when reviewed and corrected_text is not null; an
    empty corrected_text means nothing was said. labels.jsonl next to the
    manifest ({"id", "clean"}) marks items that were already clean.
    """
    rows = read_jsonl(os.path.join(folder, "manifest.jsonl"))
    items, skipped = [], 0
    seen = set()
    for r in rows:
        if not r.get("reviewed") or r.get("corrected_text") is None:
            skipped += 1
            continue
        if r["id"] in seen:
            raise ValueError("duplicate id in manifest")
        seen.add(r["id"])
        items.append(Item(r["id"], r.get("corrected_text"), r.get("terms"), r.get("language"),
                          r.get("raw_text"), r.get("wav")))
    labels_path = os.path.join(folder, "labels.jsonl")
    if os.path.exists(labels_path):
        labels = {r["id"]: bool(r.get("clean")) for r in read_jsonl(labels_path)}
        for it in items:
            it.clean = labels.get(it.id, False)
            it.clean_source = "labels"
    items.sort(key=lambda it: (str(type(it.id)), it.id))
    return items, skipped


def load_outputs(path, ids):
    """{id: output text} for one system; missing ids are left out.

    Returns (outputs, errors, unknown): errors are ids whose line carried an
    "error" field (counted as empty output), unknown counts ids not in the
    test set.
    """
    outputs, errors, unknown = {}, set(), 0
    for r in read_jsonl(path):
        if "id" not in r:
            raise ValueError("%s: a line has no id" % path)
        if r["id"] not in ids:
            unknown += 1
            continue
        if r.get("error"):
            errors.add(r["id"])
        out = r.get("output")
        outputs[r["id"]] = out if isinstance(out, str) else ""
    return outputs, errors, unknown
