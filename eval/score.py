#!/usr/bin/env python3
"""Score dictation systems against the user's corrected dictations.

    python3 eval/score.py TESTSET --system NAME=outputs.jsonl [--system ...] --out DIR
        [--judge none|openai|file] [--judge-dir DIR] [--runs 2] [--votes 3]

The console shows counts and rates only, never dictated text. What each
item said and got is in DIR/items.jsonl; every number is in DIR/summary.json.
Exit codes: 0 done, 2 bad input, 3 judge requests waiting (file exchange).
"""

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import data  # noqa: E402
import judge as jg  # noqa: E402
import stats  # noqa: E402
import strict  # noqa: E402
import textnorm as tn  # noqa: E402


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("testset", help="folder with manifest.jsonl (and optional labels.jsonl)")
    p.add_argument("--system", action="append", required=True, metavar="NAME=PATH",
                   help="a system's outputs file (JSONL of {id, output}); repeat for more")
    p.add_argument("--out", required=True, help="folder for items.jsonl and summary.json")
    p.add_argument("--judge", choices=("none", "openai", "file"), default="none")
    p.add_argument("--judge-dir", help="rubrics, reply cache and file exchange (default OUT/judge); "
                                       "keep one per test set so every system answers the same rubric")
    p.add_argument("--judge-model", help="label for the judge model (default $HANDY_JUDGE_MODEL)")
    p.add_argument("--runs", type=int, default=2, help="independent judge runs (default 2)")
    p.add_argument("--votes", type=int, default=3, help="votes per question per run (default 3)")
    p.add_argument("--temperature", type=float, default=0.7, help="judge sampling temperature for answers")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=12345)
    return p.parse_args(argv)


def pct(x):
    return "n/a" if x is None else "%.1f%%" % (100 * x)


def per100(x):
    return "n/a" if x is None else "%.1f" % (100 * x)


def ci_txt(ci, fmt):
    return "" if not ci else " [%s, %s]" % (fmt(ci[0]), fmt(ci[1]))


def summarise(name, items, rows, judged, args, runs):
    """rows: per-item dicts with 'strict' and maybe 'judged'. Returns summary dict."""
    n = len(rows)
    said = [r for r in rows if not r["item"].nothing_said]
    empties = [r for r in rows if r["item"].nothing_said]
    S = lambda r: r["strict"]  # noqa: E731
    B, seed = args.bootstrap, args.seed

    def boot(subset, f):
        return stats.bootstrap(subset, f, B, seed)

    term_said = sum(len(S(r)["terms"]["said"]) for r in said)
    term_right = sum(len(S(r)["terms"]["right"]) for r in said)

    def term_acc(s):
        d = sum(len(S(r)["terms"]["said"]) for r in s if not r["item"].nothing_said)
        return stats.ratio(sum(len(S(r)["terms"]["right"]) for r in s if not r["item"].nothing_said), d)

    ins_total = sum(S(r)["insertions_n"] for r in rows)
    with_nums = [r for r in said if S(r)["numbers"]["required"]]
    clean = [r for r in said if r["item"].clean]
    not_clean = [r for r in said if not r["item"].clean]
    ratios = [S(r)["len_ratio"] for r in said if S(r)["len_ratio"] is not None and not S(r)["output_empty"]]
    strict_pass = lambda s: stats.ratio(sum(1 for r in s if S(r)["strict_pass"]), len(s))  # noqa: E731

    summ = {
        "system": name,
        "dictations": n, "said": len(said), "empty_presses": len(empties),
        "missing_outputs": sum(1 for r in rows if S(r)["missing_output"]),
        "error_outputs": sum(1 for r in rows if r.get("error")),
        "strict": {
            "pass_rate": strict_pass(rows), "pass_rate_ci": boot(rows, strict_pass),
            "numbers": {
                "dictations_with_numbers": len(with_nums),
                "dictations_missing_a_number": sum(1 for r in with_nums if not S(r)["numbers_ok"]),
                "numbers_required": sum(len(S(r)["numbers"]["required"]) for r in said),
                "numbers_missing": sum(len(S(r)["numbers"]["missing"]) for r in said),
            },
            "terms": {
                "said": term_said, "right": term_right, "accuracy": stats.ratio(term_right, term_said),
                "accuracy_ci": boot(rows, term_acc),
            },
            "insertions": {
                "total": ins_total, "per_100": stats.ratio(ins_total, n),
                "per_100_ci": boot(rows, lambda s: stats.ratio(sum(S(r)["insertions_n"] for r in s), len(s))),
                "dictations_with_insertion": sum(1 for r in rows if S(r)["insertions_n"]),
            },
            "empty_press_failures": sum(1 for r in empties if not S(r)["empty_ok"]),
            "said_but_empty_output": sum(1 for r in said if S(r)["output_empty"]),
            "language_changed": sum(1 for r in said if not S(r)["language_ok"]),
            "passthrough": {"clean": len(clean), "changed": sum(1 for r in clean if S(r)["passthrough_ok"] is False)},
            "unchanged_but_needed_rewrite": {"of": len(not_clean),
                                             "n": sum(1 for r in not_clean if S(r)["unchanged_needed_rewrite"])},
            "fillers_left_dictations": sum(1 for r in said if S(r)["fillers_left"]),
            "retracted_kept_dictations": sum(1 for r in said if S(r)["retracted_kept"]),
            "length": {
                "median_ratio": statistics.median(ratios) if ratios else None,
                "mean_ratio": (sum(ratios) / len(ratios)) if ratios else None,
                "longer_than_said": sum(1 for r in said if S(r)["longer"]),
            },
        },
    }
    if judged is None:
        summ["judged"] = None
        return summ
    jrows = [r for r in rows if r.get("judged") is not None]
    J = lambda r: r["judged"]  # noqa: E731
    pr = lambda s: stats.ratio(sum(1 for r in s if J(r)["pass"]), len(s))  # noqa: E731
    fe = lambda s: stats.ratio(sum(1 for r in s if J(r)["fact_error"]), len(s))  # noqa: E731
    both = lambda s: stats.ratio(sum(1 for r in s if J(r)["pass"] and S(r)["strict_pass"]), len(s))  # noqa: E731
    run_rates = [stats.ratio(sum(1 for r in jrows if J(r)["run_pass"][k]), len(jrows)) for k in range(runs)]
    agree = None
    kap = None
    q_agree = None
    if runs >= 2 and jrows:
        agree = stats.ratio(sum(1 for r in jrows if len(set(J(r)["run_pass"])) == 1), len(jrows))
        kap = stats.kappa([J(r)["run_pass"][0] for r in jrows], [J(r)["run_pass"][1] for r in jrows])
        qs = [q for r in jrows for q in J(r)["questions"] if q.get("run_pass")]
        q_agree = stats.ratio(sum(1 for q in qs if len(set(q["run_pass"])) == 1), len(qs))
    by_cat = {}
    for r in jrows:
        for q in J(r)["questions"]:
            c = by_cat.setdefault(q["category"], {"asked": 0, "failed": 0})
            c["asked"] += 1
            c["failed"] += 0 if q["pass"] else 1
    summ["judged"] = {
        "judged": len(jrows), "unjudged": n - len(jrows),
        "paste_ready": pr(jrows), "paste_ready_ci": boot(jrows, pr),
        "fact_errors_per_100": fe(jrows), "fact_errors_per_100_ci": boot(jrows, fe),
        "paste_ready_and_strict": both(jrows), "paste_ready_and_strict_ci": boot(jrows, both),
        "runs": runs, "votes": args.votes,
        "run_paste_ready": run_rates,
        "run_spread": (max(run_rates) - min(run_rates)) if run_rates and None not in run_rates else None,
        "run_sd": stats.sd([x for x in run_rates if x is not None]),
        "item_agreement": agree, "kappa_runs_1_2": kap, "question_agreement": q_agree,
        "invalid_votes": sum(J(r).get("invalid_votes", 0) for r in jrows),
        "failed_by_category": by_cat,
    }
    return summ


def print_summary(s, out):
    w = out.write
    st = s["strict"]
    w("\n== %s ==\n" % s["system"])
    w("dictations %d (said %d, empty presses %d); missing outputs %d, errors %d\n" % (
        s["dictations"], s["said"], s["empty_presses"], s["missing_outputs"], s["error_outputs"]))
    j = s.get("judged")
    if j:
        w("judged paste-ready      %s%s  (%d judged, %d unjudged)\n" % (
            pct(j["paste_ready"]), ci_txt(j["paste_ready_ci"], pct), j["judged"], j["unjudged"]))
        w("dropped/invented /100   %s%s\n" % (per100(j["fact_errors_per_100"]),
                                              ci_txt(j["fact_errors_per_100_ci"], per100)))
        w("judged and strict       %s%s\n" % (pct(j["paste_ready_and_strict"]),
                                              ci_txt(j["paste_ready_and_strict_ci"], pct)))
        w("judge runs %d x %d votes: per-run paste-ready %s; spread %s; item agreement %s; kappa %s; "
          "question agreement %s; invalid votes %d\n" % (
              j["runs"], j["votes"], ", ".join(pct(x) for x in j["run_paste_ready"]), pct(j["run_spread"]),
              pct(j["item_agreement"]), "n/a" if j["kappa_runs_1_2"] is None else "%.2f" % j["kappa_runs_1_2"],
              pct(j["question_agreement"]), j["invalid_votes"]))
        cats = ", ".join("%s %d/%d" % (c, v["failed"], v["asked"]) for c, v in sorted(j["failed_by_category"].items()))
        w("questions failed        %s\n" % cats)
    else:
        w("judged                  not judged\n")
    t = st["terms"]
    w("term accuracy           %s%s  (%d of %d said terms spelled as listed)\n" % (
        pct(t["accuracy"]), ci_txt(t["accuracy_ci"], pct), t["right"], t["said"]))
    ins = st["insertions"]
    w("false insertions /100   %s%s  (%d terms in %d dictations)\n" % (
        per100(ins["per_100"]), ci_txt(ins["per_100_ci"], per100), ins["total"], ins["dictations_with_insertion"]))
    w("empty-press failures    %d of %d\n" % (st["empty_press_failures"], s["empty_presses"]))
    w("strict pass             %s%s\n" % (pct(st["pass_rate"]), ci_txt(st["pass_rate_ci"], pct)))
    nm = st["numbers"]
    w("  numbers: %d of %d dictations with numbers miss one (%d of %d numbers missing)\n" % (
        nm["dictations_missing_a_number"], nm["dictations_with_numbers"], nm["numbers_missing"],
        nm["numbers_required"]))
    w("  said but empty output %d; language changed %d; clean items changed %d of %d\n" % (
        st["said_but_empty_output"], st["language_changed"], st["passthrough"]["changed"], st["passthrough"]["clean"]))
    w("  flags (not in strict pass): unchanged though a rewrite was needed %d of %d; fillers left %d; "
      "taken-back words kept %d; longer than said %d\n" % (
          st["unchanged_but_needed_rewrite"]["n"], st["unchanged_but_needed_rewrite"]["of"],
          st["fillers_left_dictations"], st["retracted_kept_dictations"], st["length"]["longer_than_said"]))
    ln = st["length"]
    if ln["median_ratio"] is not None:
        w("  length out/said: median %.2f, mean %.2f\n" % (ln["median_ratio"], ln["mean_ratio"]))


def compare(names, rows_by_system, judged_ok, args):
    out = []
    for i in range(len(names)):
        for k in range(i + 1, len(names)):
            a, b = names[i], names[k]
            ra, rb = rows_by_system[a], rows_by_system[b]
            c = {"first": a, "second": b}
            c["strict_pass"] = stats.paired([int(r["strict"]["strict_pass"]) for r in ra],
                                            [int(r["strict"]["strict_pass"]) for r in rb], args.bootstrap, args.seed)
            if judged_ok:
                ids = [j for j, (x, y) in enumerate(zip(ra, rb)) if x.get("judged") and y.get("judged")]
                c["paste_ready"] = stats.paired([int(ra[j]["judged"]["pass"]) for j in ids],
                                                [int(rb[j]["judged"]["pass"]) for j in ids], args.bootstrap, args.seed)
                c["fact_errors"] = stats.paired([int(ra[j]["judged"]["fact_error"]) for j in ids],
                                                [int(rb[j]["judged"]["fact_error"]) for j in ids], args.bootstrap,
                                                args.seed)
            out.append(c)
    return out


def print_compare(cs, out):
    for c in cs:
        out.write("\n== %s vs %s (second minus first, same dictations) ==\n" % (c["first"], c["second"]))
        for key, label in (("paste_ready", "judged paste-ready"), ("fact_errors", "dropped/invented rate"),
                           ("strict_pass", "strict pass")):
            p = c.get(key)
            if not p or p["diff"] is None:
                continue
            out.write("%-22s %+.1f points%s; only first %d, only second %d; McNemar p=%.3g\n" % (
                label, 100 * p["diff"], "" if not p["ci"] else " [%+.1f, %+.1f]" % (100 * p["ci"][0], 100 * p["ci"][1]),
                p["only_first"], p["only_second"], p["p_mcnemar"]))


def make_backend(args):
    if args.judge == "openai":
        return jg.OpenAIBackend()
    if args.judge == "file":
        return jg.FileExchangeBackend(os.path.join(args.judge_dir, "exchange"))
    return None


def run(argv=None, out=sys.stdout, backend=None):
    args = parse_args(argv)
    try:
        items, skipped = data.load_testset(args.testset)
    except (OSError, ValueError) as e:
        out.write("error: %s\n" % e)
        return 2
    ids = {it.id for it in items}
    systems = []
    for spec in args.system:
        if "=" not in spec:
            out.write("error: --system takes NAME=PATH\n")
            return 2
        name, path = spec.split("=", 1)
        if name in [s[0] for s in systems]:
            out.write("error: system name used twice\n")
            return 2
        try:
            outputs, errors, unknown = data.load_outputs(path, ids)
        except (OSError, ValueError) as e:
            out.write("error: %s\n" % e)
            return 2
        systems.append((name, outputs, errors, unknown))
    os.makedirs(args.out, exist_ok=True)
    args.judge_dir = args.judge_dir or os.path.join(args.out, "judge")
    out.write("test set: %d reviewed dictations (%d not reviewed, skipped)\n" % (len(items), skipped))
    for name, outputs, errors, unknown in systems:
        if unknown:
            out.write("%s: %d output lines with ids not in the test set, ignored\n" % (name, unknown))

    try:
        backend = backend or make_backend(args)
    except ValueError as e:
        out.write("error: %s\n" % e)
        return 2
    judging = backend is not None or args.judge != "none"
    rubrics, pending, failed = {}, None, []
    cache = None
    model_label = args.judge_model or os.environ.get("HANDY_JUDGE_MODEL") or "judge"
    if judging:
        os.makedirs(args.judge_dir, exist_ok=True)
        cache = jg.Cache(os.path.join(args.judge_dir, "replies.jsonl"))
        try:
            rubrics, failed = jg.ensure_rubrics(items, backend, cache, os.path.join(args.judge_dir, "rubrics.jsonl"),
                                                model_label)
        except jg.JudgePending as e:
            pending = e
            rubrics = jg.load_rubrics(os.path.join(args.judge_dir, "rubrics.jsonl"))

    # Which items were already clean: labels, else the rubric, else a heuristic.
    sources = {}
    for it in items:
        if it.clean_source is None:
            if it.id in rubrics:
                it.clean, it.clean_source = bool(rubrics[it.id].get("already_clean")), "rubric"
            else:
                it.clean, it.clean_source = (not it.nothing_said) and tn.looks_clean(it.said), "heuristic"
        sources[it.clean_source] = sources.get(it.clean_source, 0) + 1
    out.write("already-clean labels from: %s\n" % ", ".join("%s %d" % kv for kv in sorted(sources.items())))

    judged = None
    if judging and pending is None:
        try:
            judged = jg.judge_systems(items, {s[0]: s[1] for s in systems}, rubrics, backend, cache, args.runs,
                                      args.votes, model_label, args.temperature)
        except jg.JudgePending as e:
            pending = e

    rows_by_system, summaries, item_rows = {}, [], []
    for name, outputs, errors, unknown in systems:
        rows = []
        for it in items:
            o = outputs.get(it.id)
            r = {"item": it, "strict": strict.check(it, o or "", missing_output=o is None), "error": it.id in errors}
            if judged is not None:
                r["judged"] = judged[name].get(it.id)
            rows.append(r)
            item_rows.append({
                "system": name, "id": it.id, "said": it.said, "terms": it.terms, "output": o,
                "clean": it.clean, "clean_source": it.clean_source, "error": r["error"],
                "strict": r["strict"], "judged": r.get("judged"),
                "rubric": rubrics.get(it.id, {}).get("questions") if judged is not None else None,
            })
        rows_by_system[name] = rows
        summaries.append(summarise(name, items, rows, judged, args, args.runs))
    comparisons = compare([s[0] for s in systems], rows_by_system, judged is not None, args) if len(systems) > 1 else []

    data.write_jsonl(os.path.join(args.out, "items.jsonl"), item_rows)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"systems": summaries, "comparisons": comparisons,
                   "judge": None if not judging else {
                       "backend": getattr(backend, "name", "?"), "model": model_label, "runs": args.runs,
                       "votes": args.votes, "temperature": args.temperature,
                       "rubric_prompt": jg.RUBRIC_PROMPT_VERSION, "answer_prompt": jg.ANSWER_PROMPT_VERSION,
                       "rubrics": len(rubrics), "rubric_failures": len(failed),
                       "pending": None if pending is None else pending.n},
                   "bootstrap": {"resamples": args.bootstrap, "seed": args.seed}}, f, indent=2, sort_keys=True)
    for s in summaries:
        print_summary(s, out)
    print_compare(comparisons, out)
    if failed:
        out.write("\n%d dictations got no valid rubric and are unjudged\n" % len(failed))
    out.write("\nper-item results: %s\n" % os.path.join(args.out, "items.jsonl"))
    if pending is not None:
        out.write("judge: %d requests waiting in %s; write responses.jsonl beside it and run again\n" % (
            pending.n, pending.path))
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(run())
