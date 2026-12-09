"""Strict checks: no language model. One result dict per (item, output)."""

import textnorm as tn


def number_check(said, output):
    """Numbers said (outside spoken corrections) that the output lacks, and
    numbers taken back by a correction that the output still has."""
    spans = tn.retracted_spans(said)
    reqs = [r for r in tn.extract_numbers(said, said=True) if r.kind != "ordinal"]
    out_all, out_primary = tn.output_number_values(output)
    out_loose = "".join(tn.loose_tokens(output))
    required, retracted = [], []
    for r in reqs:
        if r.weak:
            continue
        (retracted if tn.in_spans(r.start, spans) else required).append(r)
    missing = []
    for r in required:
        ok = r.satisfied_by(out_all)
        if not ok and r.kind == "ident":
            # H100 written "H 100" still carries the number
            ok = all(v[2:] in out_loose for v in r.alts[0])
        if not ok:
            missing.append(said[r.start:r.end])
    required_vals = set()
    for r in required:
        required_vals |= r.primary()
    kept = []
    for r in retracted:
        prim = r.primary()
        if prim & required_vals:
            continue
        if prim and prim <= out_primary:
            kept.append(said[r.start:r.end])
    return {
        "required": [said[r.start:r.end] for r in required],
        "missing": missing,
        "retracted": [said[r.start:r.end] for r in retracted],
        "retracted_kept": kept,
    }


def term_check(said, terms, output):
    """Listed terms: which were said, which of those the output spells as
    listed, and which unsaid ones the output inserts."""
    spans = tn.retracted_spans(said)
    said_terms, retracted_terms, unsaid = [], [], []
    for t in terms:
        hits = tn.loose_find(t, said)
        if not hits:
            unsaid.append(t)
        elif any(not tn.in_spans(a, spans) for a, _ in hits):
            said_terms.append(t)
        else:
            retracted_terms.append(t)
    misspelled = [t for t in said_terms if not tn.exact_find(t, output)]
    inserted = [t for t in unsaid if tn.loose_find(t, output)]
    retracted_kept = [t for t in retracted_terms if tn.loose_find(t, output)]
    return {
        "said": said_terms,
        "right": [t for t in said_terms if t not in misspelled],
        "wrong": misspelled,
        "inserted": inserted,
        "retracted": retracted_terms,
        "retracted_kept": retracted_kept,
    }


def language_check(said, output):
    """Whether the output kept the script mix of what was said: nothing translated.

    Fails when the output brings in a script that was not said, or loses a script whose
    content words were said. Fillers of either language (English "um", "so", "you know" in a
    Mandarin line; 那个, 就是 in an English line) and numbers (digits are language-neutral,
    and Chinese numerals may become digits) do not count as content, so dropping them is fine.
    """
    if tn.is_blank(output):
        return True
    raw_cjk, raw_lat = tn.cjk_count(said), len(tn.latin_words(said))
    o_cjk, o_lat = tn.cjk_count(output), len(tn.latin_words(output))
    if raw_cjk == 0 and o_cjk > 0:
        return False
    if raw_lat == 0 and o_lat > 0:
        return False
    s_cjk, s_lat = tn.content_scripts(said)
    if s_cjk > 0 and o_cjk == 0:
        return False
    if s_lat > 0 and o_lat == 0:
        return False
    s_share = s_cjk / float(s_cjk + s_lat) if (s_cjk + s_lat) else 0.0
    o_share = o_cjk / float(o_cjk + o_lat) if (o_cjk + o_lat) else 0.0
    if s_share >= 0.3 and o_share < 0.5 * s_share:
        return False
    return True


def check(item, output, missing_output=False):
    said = item.said
    out = output or ""
    r = {"missing_output": bool(missing_output)}
    if item.nothing_said:
        r.update({
            "nothing_said": True,
            "empty_ok": tn.is_blank(out),
            "numbers_ok": True, "terms_ok": True, "insertions": [] if tn.is_blank(out) else
            [t for t in item.terms if tn.loose_find(t, out)],
            "language_ok": True, "passthrough_ok": None, "unchanged_needed_rewrite": False,
            "fillers_left": 0, "retracted_kept": [], "len_ratio": None, "longer": False,
            "numbers": None, "terms": None,
        })
        r["insertions_n"] = len(r["insertions"])
        r["strict_pass"] = r["empty_ok"]
        return r
    nums = number_check(said, out)
    terms = term_check(said, item.terms, out)
    same = tn.compact(said) == tn.compact(out)
    r["nothing_said"] = False
    r["empty_ok"] = True
    r["output_empty"] = tn.is_blank(out)
    r["numbers"] = nums
    r["numbers_ok"] = not nums["missing"]
    r["terms"] = terms
    r["terms_ok"] = not terms["wrong"]
    r["insertions"] = terms["inserted"]
    r["insertions_n"] = len(terms["inserted"])
    r["language_ok"] = language_check(said, out)
    r["clean"] = item.clean
    r["passthrough_ok"] = same if item.clean else None
    r["unchanged_needed_rewrite"] = (not item.clean) and same
    r["fillers_left"] = tn.fillers(out)
    r["retracted_kept"] = nums["retracted_kept"] + terms["retracted_kept"]
    s_len, o_len = tn.size(said), tn.size(out)
    r["len_ratio"] = (o_len / float(s_len)) if s_len else None
    r["longer"] = o_len > s_len
    r["strict_pass"] = bool(
        not r["output_empty"] and r["numbers_ok"] and r["terms_ok"] and not r["insertions"]
        and r["language_ok"] and r["passthrough_ok"] is not False
    )
    return r
