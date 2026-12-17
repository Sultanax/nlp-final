"""Aggregate every prediction file into result tables, breakdowns and plots.

  python -m jbuzz.evaluate --preds_dir results/preds --test runs/answer_model/graded/test.jsonl --out results

Writes:
  main_table.md / .csv        lam=1: Coryat ($/clue), coverage, precision, AUROC, ECE, AURC (mean ± std over seeds)
  penalty_table.md            Coryat at every penalty lam (does the method adapt when mistakes cost more?)
  breakdown_<field>.md        Coryat / coverage / precision by category_type, value and era (lam=1)
  risk_coverage.png / .pdf    accuracy-vs-coverage and Coryat-vs-coverage curves for the few main methods
                              (averaged over seeds); risk_coverage_all.png has every method
  say_confidence*.png / .pdf  before vs after teaching the model to say its confidence (if it was run)
  confident_wrong_<m>.csv     the highest-confidence wrong answers of method m, for labeling
                              near-miss vs made-up (add a column and label by hand)
  bootstrap.md / .csv         paired bootstrap over test clues (lam=1): 95% CI of each method's Coryat and of
                              its difference from a reference method, plus extra head-to-head pairs
  bootstrap_by_penalty.md / .csv   the head-to-head pairs at every penalty lam, not only main_lam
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
ORDER = ["oracle", "never_buzz", "always_buzz", "logprob_sum", "logprob_mean", "logprob_first", "verbalized_self", "verbalized_base",
         "verbalized", "rtuning", "say_probe", "say_probe_analytic", "say_label", "say_label_analytic"]
BASELINES = ["logprob_sum", "logprob_mean", "logprob_first", "verbalized_self", "verbalized_base", "verbalized", "rtuning",
             "always_buzz"]
DEFAULT_PAIRS = ["buzz_es:abl_bce", "buzz_es:abl_es_noweight", "buzz_es_lp:buzz_es", "abl_bce_lp:abl_bce",
                 "buzz_es:abl_es_prompt_only", "abl_wbce:abl_bce", "buzz_es_lp:abl_bce_lp", "abl_bce:logprob_sum",
                 "abl_bce_lp:logprob_sum", "spot_last_token:spot_end_marker", "verbalized_self:verbalized",
                 "say_probe:verbalized_self", "say_probe:rtuning", "say_probe:logprob_sum", "say_probe:abl_bce_lp",
                 "say_probe:say_label", "say_probe:say_probe_analytic"]
# Main figure: (method, label, color, line style). Few enough lines to tell apart, also in black and white.
KEY_CURVES = [("abl_bce_lp", "Buzz head (BCE) + token probs", "#257de0", "-"),
              ("logprob_sum", "Sequence probability", "#f47230", "--"),
              ("abl_bce", "Buzz head (BCE), hidden states", "#00b894", "-"),
              ("buzz_es", "Buzz head (expected score), hidden states", "#f2a600", "-."),
              ("verbalized_self", "Verbalized confidence", "#ee7fac", ":")]
# Before / after teaching the model to say its confidence, against the buzz head that taught it.
SAY_CURVES = [("abl_bce_lp", "Buzz head (the teacher)", "#257de0", "-"),
              ("say_probe", "Says confidence, taught by buzz head", "#f47230", "-"),
              ("say_label", "Says confidence, taught by right/wrong", "#00b894", "--"),
              ("verbalized_self", "Says confidence, before teaching", "#ee7fac", ":")]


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


def mean_curve(preds_m, lam):
    """risk_coverage averaged over seeds (every seed covers the same clues, so the coverage grids match)."""
    curves = []
    for by_lam in preds_m.values():
        if lam in by_lam and by_lam[lam][0]["conf"] is not None:
            _, c, v, conf = arrays(by_lam[lam])
            curves.append(risk_coverage(conf, c, v, lam))
    return {k: np.mean([rc[k] for rc in curves], axis=0) for k in ("coverage", "accuracy", "coryat")} if curves else None


def plot_key_curves(plt, preds, lam, base_acc, out, curves=None, name="risk_coverage", min_cov=0.05):
    """The figures for the paper. Curves start at min_cov: below that they rest on a handful of clues."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4))
    keys = [(m if m in preds else "verbalized" if m == "verbalized_self" else m, *rest) for m, *rest in curves or KEY_CURVES]
    for m, label, color, style in keys:
        rc = mean_curve(preds[m], lam) if m in preds else None
        if rc is None:
            continue
        if m == "verbalized":
            label += " (instruct model)"
        keep = rc["coverage"] >= min_cov
        axes[0].plot(rc["coverage"][keep], rc["accuracy"][keep], label=label, color=color, ls=style, lw=2)
        axes[1].plot(rc["coverage"], rc["coryat"], label=label, color=color, ls=style, lw=2)
    axes[0].axhline(base_acc, color="#898781", lw=1, label="Always buzz (left panel)")
    axes[1].axhline(0, color="#898781", lw=1)
    axes[0].set(xlabel="coverage (fraction of clues buzzed)", ylabel="accuracy on buzzed clues", xlim=(0, 1))
    axes[1].set(xlabel="coverage (fraction of clues buzzed)", ylabel="Coryat ($ per clue)", xlim=(0, 1))
    for ax in axes:
        ax.grid(color="#e1e0d9", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(out / f"{name}.png", dpi=200)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def plot_reliability(plt, preds, lam, out, min_n=30):
    """When the model says 70%, is it right 70% of the time? Before vs after teaching."""
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], color="#898781", lw=1, label="Perfectly honest")
    for m, label, color, style in SAY_CURVES[1:]:
        if m not in preds:
            continue
        _, c, _, conf = arrays(preds[m][min(preds[m])][lam])
        bins = np.minimum((conf * 10).astype(int), 9)
        pts = [(conf[bins == b].mean(), c[bins == b].mean()) for b in range(10) if (bins == b).sum() >= min_n]
        ax.plot(*zip(*pts), color=color, ls=style, lw=2, marker="o", ms=6, label=label)
    ax.set(xlabel="confidence the model says", ylabel="how often it was right", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    ax.grid(color="#e1e0d9", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "say_confidence_reliability.png", dpi=200)
    fig.savefig(out / "say_confidence_reliability.pdf")
    plt.close(fig)


def bootstrap_by_penalty(preds, methods, lams, ref, pairs, n_boot):
    """The head-to-head pairs at every penalty. -> list of dict(a, b, lam, diff, diff_ci)"""
    rows = []
    for lam in lams:
        have = [m for m in methods if any(lam in by_lam for by_lam in preds[m].values())]
        _, prows, _ = paired_bootstrap(preds, have, lam, ref, pairs, n_boot)
        rows += [{**r, "lam": lam} for r in prows]
    return rows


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

        plot_key_curves(plt, preds, args.main_lam, acc, out)
        if "say_probe" in preds:
            plot_key_curves(plt, preds, args.main_lam, acc, out, SAY_CURVES, "say_confidence")
            plot_reliability(plt, preds, args.main_lam, out)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        cmap = plt.get_cmap("tab20")
        for k, m in enumerate(conf_methods):
            sty = {"color": cmap(k % 20), "ls": "-" if k < 20 else "--"}
            buzz, c, v, conf = arrays(preds[m][sorted(preds[m])[0]][args.main_lam])
            rc = risk_coverage(conf, c, v, args.main_lam)
            axes[0].plot(rc["coverage"], rc["accuracy"], label=m, **sty)
            axes[1].plot(rc["coverage"], rc["coryat"], label=m, **sty)
        axes[0].set(xlabel="coverage (fraction of clues buzzed)", ylabel="accuracy on buzzed clues",
                    title="Accuracy vs coverage")
        axes[1].axhline(0, color="gray", lw=0.8)
        axes[1].set(xlabel="coverage", ylabel="Coryat $/clue", title=f"Score vs coverage (lam={args.main_lam})")
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "risk_coverage_all.png", dpi=150)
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

        # ---- the same head-to-head pairs at every penalty
        pen = bootstrap_by_penalty(preds, have, lams, ref, args.bootstrap_pairs, args.n_boot)
        cell = {(r["a"], r["b"], r["lam"]): r for r in pen}
        ptab = []
        for a, b in dict.fromkeys((r["a"], r["b"]) for r in pen):
            cells = []
            for l in lams:
                r = cell.get((a, b, l))
                if r is None:
                    cells.append("–")
                    continue
                lo, hi = r["diff_ci"]
                txt = f"{r['diff']:+.1f} [{lo:+.1f}, {hi:+.1f}]"
                cells.append(f"**{txt}**" if lo > 0 or hi < 0 else txt)
            ptab.append([f"{a} − {b}"] + cells)
        (out / "bootstrap_by_penalty.md").write_text(
            f"Difference in Coryat ($/clue) with a 95% paired bootstrap interval over {n_ids} test clues, at every penalty "
            "lam. Bold: the interval excludes 0, so the difference is unlikely to be luck. Not corrected for making "
            "many comparisons.\n\n" + md_table(["a − b"] + [f"lam={l:g}" for l in lams], ptab))
        with open(out / "bootstrap_by_penalty.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["a", "b", "lam", "diff", "ci_lo", "ci_hi"])
            for r in pen:
                w.writerow([r["a"], r["b"], r["lam"], r["diff"], *r["diff_ci"]])
    print(f"wrote tables and plots to {out}")


if __name__ == "__main__":
    main()
