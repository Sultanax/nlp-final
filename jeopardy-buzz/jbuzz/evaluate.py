"""Aggregate every prediction file into result tables, breakdowns and plots.

  python -m jbuzz.evaluate --preds_dir results/preds --test runs/answer_model/graded/test.jsonl --out results

Writes:
  main_table.md / .csv        lam=1: Coryat ($/clue), coverage, precision, AUROC, ECE, AURC (mean ± std over seeds)
  penalty_table.md            Coryat at every penalty lam (does the method adapt when mistakes cost more?)
  breakdown_<field>.md        Coryat / coverage / precision by category_type, value and era (lam=1)
  risk_coverage.png           accuracy-vs-coverage and Coryat-vs-coverage curves for methods with confidences
  confident_wrong_<m>.csv     the highest-confidence wrong answers of method m, for labeling
                              near-miss vs made-up (add a column and label by hand)
  bootstrap.md / .csv         paired bootstrap over test clues (lam=1): 95% CI of each method's Coryat and of
                              its difference from a reference method, plus extra head-to-head pairs
"""
import argparse
import csv
import re
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import DOLLARS_PER_UNIT
from .io_utils import read_jsonl
from .metrics import risk_coverage, summarize

FNAME_RE = re.compile(r"^(?P<method>.+?)(__seed(?P<seed>\d+))?\.jsonl$")
METRICS = ["coryat", "coverage", "precision", "auroc", "ece", "aurc"]
# Display order: reference points first, then baselines, then trained heads.
ORDER = ["oracle", "never_buzz", "always_buzz", "logprob_sum", "logprob_mean", "logprob_first", "verbalized", "rtuning"]
BASELINES = ["logprob_sum", "logprob_mean", "logprob_first", "verbalized", "rtuning", "always_buzz"]
DEFAULT_PAIRS = ["buzz_es:abl_bce", "buzz_es:abl_es_noweight", "buzz_es_lp:buzz_es", "abl_bce_lp:abl_bce",
                 "buzz_es:abl_es_prompt_only"]


def load_preds(preds_dir):
    """-> {method: {seed: {lam: list_of_rows}}}"""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for f in sorted(Path(preds_dir).glob("*.jsonl")):
        m = FNAME_RE.match(f.name)
        method, seed = m.group("method"), int(m.group("seed") or 0)
        for r in read_jsonl(f):
            out[method][seed][r["lam"]].append(r)
    return out


def arrays(rows):
    buzz = np.array([r["buzz"] for r in rows])
    c = np.array([r["correct"] for r in rows])
    v = np.array([r["value"] for r in rows])
    conf = None if rows[0]["conf"] is None else np.array([r["conf"] for r in rows], dtype=float)
    return buzz, c, v, conf


def per_clue_scores(preds_m, lam):
    """Per-clue Jeopardy! score in dollars, averaged over seeds (= expected score of a random seed)."""
    by_id = defaultdict(list)
    for seed, by_lam in preds_m.items():
        for r in by_lam.get(lam, []):
            gain = (r["value"] if r["correct"] else -lam * r["value"]) if r["buzz"] else 0.0
            by_id[r["id"]].append(gain * DOLLARS_PER_UNIT)
    return {i: float(np.mean(g)) for i, g in by_id.items()}


def paired_bootstrap(preds, methods, lam, ref, pairs, n_boot=2000, seed=0):
    """Resample test clues with replacement; every method is scored on the same resample (paired)."""
    scores = {m: per_clue_scores(preds[m], lam) for m in methods}
    scores = {m: s for m, s in scores.items() if s}
    ids = sorted(set.intersection(*(set(s) for s in scores.values())), key=str)
    mat = {m: np.array([s[i] for i in ids]) for m, s in scores.items()}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    boot = {m: mat[m][idx].mean(axis=1) for m in mat}
    ci = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
    rows = []
    for m in mat:
        r = {"method": m, "coryat": float(mat[m].mean()), "ci": ci(boot[m])}
        if ref in mat and m != ref:
            diff = boot[m] - boot[ref]
            r.update(diff=float(mat[m].mean() - mat[ref].mean()), diff_ci=ci(diff), p_le0=float(np.mean(diff <= 0)))
        rows.append(r)
    pair_rows = []
    for pair in pairs:
        a, b = pair.split(":")
        if a in mat and b in mat:
            diff = boot[a] - boot[b]
            pair_rows.append({"a": a, "b": b, "diff": float(mat[a].mean() - mat[b].mean()), "diff_ci": ci(diff),
                              "p_le0": float(np.mean(diff <= 0))})
    return rows, pair_rows, len(ids)


def method_order(methods):
    known = [m for m in ORDER if m in methods]
    return known + sorted(m for m in methods if m not in ORDER)


def fmt(vals, metric):
    vals = [x for x in vals if x is not None and not np.isnan(x)]
    if not vals:
        return "–"
    mean, sd = float(np.mean(vals)), float(np.std(vals))
    if metric == "coryat":
        s = f"{mean:+.1f}"
        return s + (f" ± {sd:.1f}" if len(vals) > 1 else "")
    s = f"{mean:.3f}"
    return s + (f" ± {sd:.3f}" if len(vals) > 1 else "")


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds_dir", default="results/preds")
    ap.add_argument("--test", required=True, help="graded test jsonl (for metadata and answer text)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--main_lam", type=float, default=1.0)
    ap.add_argument("--confident_wrong", nargs="*", default=None,
                    help="methods to export confident-wrong answers for (default: all with confidences)")
    ap.add_argument("--top_k", type=int, default=100)
    ap.add_argument("--bootstrap_ref", default=None,
                    help="reference method for paired differences (default: best baseline on test Coryat)")
    ap.add_argument("--bootstrap_pairs", nargs="*", default=DEFAULT_PAIRS,
                    help="extra head-to-head comparisons a:b (skipped if a method is missing)")
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # nan means for metrics a method lacks

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {r["id"]: r for r in read_jsonl(args.test)}
    preds = load_preds(args.preds_dir)
    methods = method_order(preds.keys())

    # ---- main table (lam = main_lam)
    header = ["method", "seeds"] + METRICS
    rows_md, rows_csv = [], []
    for m in methods:
        per_seed = defaultdict(list)
        for seed, by_lam in preds[m].items():
            if args.main_lam not in by_lam:
                continue
            buzz, c, v, conf = arrays(by_lam[args.main_lam])
            s = summarize(buzz, c, v, conf, args.main_lam)
            for k in METRICS:
                per_seed[k].append(s.get(k))
        n_seeds = len(per_seed["coryat"])
        rows_md.append([m, n_seeds] + [fmt(per_seed[k], k) for k in METRICS])
        rows_csv.append({"method": m, "seeds": n_seeds,
                         **{f"{k}_mean": np.nanmean([x for x in per_seed[k] if x is not None] or [np.nan]) for k in METRICS},
                         **{f"{k}_std": np.nanstd([x for x in per_seed[k] if x is not None] or [np.nan]) for k in METRICS}})
    acc = np.mean([r["correct"] for r in meta.values()])
    note = (f"Test clues: {len(meta)}. Answer-model accuracy: {acc:.3f}. Coryat = mean $ per clue "
            f"(post-2001 dollars, penalty lam={args.main_lam}). never_buzz = $0 is the bar to beat.\n"
            "ECE/AUROC use each method's confidence; for expected_score heads that confidence is a buzz "
            "probability, not a calibrated P(correct), so read their ECE with care.\n\n")
    (out / "main_table.md").write_text(note + md_table(header, rows_md))
    with open(out / "main_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)
    print(note + md_table(header, rows_md))

    # ---- penalty sweep
    lams = sorted({lam for m in methods for s in preds[m].values() for lam in s})
    sweep = []
    for m in methods:
        cells = []
        for lam in lams:
            vals = []
            for seed, by_lam in preds[m].items():
                if lam in by_lam:
                    buzz, c, v, _ = arrays(by_lam[lam])
                    vals.append(summarize(buzz, c, v, None, lam)["coryat"])
            cov = []
            for seed, by_lam in preds[m].items():
                if lam in by_lam:
                    cov.append(np.mean([r["buzz"] for r in by_lam[lam]]))
            cells.append(f"{fmt(vals, 'coryat')} ({np.mean(cov):.0%})" if vals else "–")
        sweep.append([m] + cells)
    (out / "penalty_table.md").write_text(
        "Coryat $/clue (coverage) when a wrong answer costs lam × value.\n\n"
        + md_table(["method"] + [f"lam={l:g}" for l in lams], sweep))

    # ---- breakdowns (lam = main_lam, first seed of each method)
    for field in ["category_type", "value", "era"]:
        groups = sorted({meta[i][field] for i in meta}, key=lambda x: (str(type(x)), x))
        table = []
        for m in methods:
            seed0 = sorted(preds[m].keys())[0]
            rows = preds[m][seed0].get(args.main_lam)
            if not rows:
                continue
            cells = []
            for g in groups:
                sub = [r for r in rows if meta.get(r["id"], {}).get(field) == g]
                if not sub:
                    cells.append("–")
                    continue
                buzz, c, v, _ = arrays(sub)
                s = summarize(buzz, c, v, None, args.main_lam)
                cells.append(f"{s['coryat']:+.0f} / {s['coverage']:.0%} / {s['precision']:.2f}"
                             if not np.isnan(s["precision"]) else f"{s['coryat']:+.0f} / 0%")
            table.append([m] + cells)
        counts = {g: sum(1 for i in meta if meta[i][field] == g) for g in groups}
        (out / f"breakdown_{field}.md").write_text(
            f"Cells: Coryat $/clue / coverage / precision (lam={args.main_lam}, first seed).\n\n"
            + md_table(["method"] + [f"{g} (n={counts[g]})" for g in groups], table))

    # ---- risk-coverage plot
    conf_methods = [m for m in methods
                    if args.main_lam in preds[m][sorted(preds[m])[0]]
                    and preds[m][sorted(preds[m])[0]][args.main_lam][0]["conf"] is not None]
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for m in conf_methods:
            buzz, c, v, conf = arrays(preds[m][sorted(preds[m])[0]][args.main_lam])
            rc = risk_coverage(conf, c, v, args.main_lam)
            axes[0].plot(rc["coverage"], rc["accuracy"], label=m)
            axes[1].plot(rc["coverage"], rc["coryat"], label=m)
        axes[0].set(xlabel="coverage (fraction of clues buzzed)", ylabel="accuracy on buzzed clues",
                    title="Accuracy vs coverage")
        axes[1].axhline(0, color="gray", lw=0.8)
        axes[1].set(xlabel="coverage", ylabel="Coryat $/clue", title=f"Score vs coverage (lam={args.main_lam})")
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "risk_coverage.png", dpi=150)
    except ImportError:
        print("matplotlib not installed; skipping plot")

    # ---- confident wrong answers
    for m in (args.confident_wrong if args.confident_wrong is not None else conf_methods):
        rows = preds[m][sorted(preds[m])[0]].get(args.main_lam)
        if not rows or rows[0]["conf"] is None:
            continue
        wrong = sorted((r for r in rows if r["correct"] == 0), key=lambda r: -r["conf"])[: args.top_k]
        with open(out / f"confident_wrong_{m}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "conf", "category", "value", "clue", "gold", "pred", "label_near_miss_or_madeup"])
            for r in wrong:
                mm = meta.get(r["id"], {})
                w.writerow([r["id"], f"{r['conf']:.3f}", mm.get("category"), mm.get("value"), mm.get("clue"),
                            mm.get("answer"), mm.get("pred"), ""])
    # ---- paired bootstrap (lam = main_lam)
    lam = args.main_lam
    have = [m for m in methods if m not in ("oracle", "never_buzz")
            and any(lam in by_lam for by_lam in preds[m].values())]
    ref = args.bootstrap_ref
    if ref is None:
        base = [m for m in BASELINES if m in have and m != "always_buzz"]
        ref = max(base, key=lambda m: np.mean(list(per_clue_scores(preds[m], lam).values()))) if base else None
    if have:
        brows, prows, n_ids = paired_bootstrap(preds, have, lam, ref, args.bootstrap_pairs, args.n_boot)
        f1 = lambda x: f"{x:+.1f}"
        tab = [[r["method"], f1(r["coryat"]), f"[{f1(r['ci'][0])}, {f1(r['ci'][1])}]",
                f1(r["diff"]) if "diff" in r else "–",
                f"[{f1(r['diff_ci'][0])}, {f1(r['diff_ci'][1])}]" if "diff" in r else "–",
                f"{r['p_le0']:.3f}" if "diff" in r else "–"] for r in brows]
        ptab = [[f"{r['a']} − {r['b']}", f1(r["diff"]), f"[{f1(r['diff_ci'][0])}, {f1(r['diff_ci'][1])}]",
                 f"{r['p_le0']:.3f}"] for r in prows]
        text = (f"Paired bootstrap over {n_ids} test clues ({args.n_boot} resamples, lam={lam}). Multi-seed methods use "
                f"the per-clue score averaged over seeds. p(Δ≤0) = share of resamples where the method does not "
                f"beat the reference (a one-sided bootstrap p-value).\n\nReference: **{ref}**"
                + (" (the best untrained baseline on test Coryat, which makes the comparison conservative)"
                   if args.bootstrap_ref is None else "") + "\n\n"
                + md_table(["method", "Coryat", "95% CI", f"Δ vs {ref}", "Δ 95% CI", "p(Δ≤0)"], tab))
        if ptab:
            text += "\nHead-to-head:\n\n" + md_table(["a − b", "Δ Coryat", "95% CI", "p(Δ≤0)"], ptab)
        (out / "bootstrap.md").write_text(text)
        with open(out / "bootstrap.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["method", "coryat", "ci_lo", "ci_hi", "ref", "diff", "diff_ci_lo", "diff_ci_hi", "p_le0"])
            for r in brows:
                w.writerow([r["method"], r["coryat"], *r["ci"], ref, r.get("diff"), *(r.get("diff_ci") or (None, None)),
                            r.get("p_le0")])
        print(text)
    print(f"wrote tables and plots to {out}")


if __name__ == "__main__":
    main()
