"""Estimate grader error by hand-checking a sample of graded answers.

1) Sample (stratified so you see plenty of fuzzy matches and near misses, not just obvious cases):
     python scripts/hand_check.py sample --graded runs/answer_model/graded/dev.jsonl --n 200 --out hand_check.csv
2) Open hand_check.csv, fill the `human_correct` column with 1/0 (split rows between teammates).
3) Score:
     python scripts/hand_check.py score --csv hand_check.csv

Report grader accuracy, and false-positive / false-negative rates, in the paper. If the grader's
false-negative rate is high (correct answers marked wrong), all methods' Coryat is biased down,
and buzzing looks worse than it is.
"""
import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jbuzz.grader import SequenceMatcher, normalize  # noqa: E402
from jbuzz.io_utils import read_jsonl  # noqa: E402


def sample(args):
    rows = [r for r in read_jsonl(args.graded) if not r.get("passed")]
    rng = random.Random(args.seed)
    by_kind = {}
    for r in rows:
        kind = r["match"]
        if kind == "none":  # split wrong answers into "close" (likely grader misses) and "far"
            sim = SequenceMatcher(None, normalize(r["pred"]), normalize(r["answer"])).ratio()
            kind = "none_close" if sim >= 0.5 else "none_far"
        by_kind.setdefault(kind, []).append(r)
    quota = {"exact": 0.25, "fuzzy": 0.25, "none_close": 0.3, "none_far": 0.2}
    picked = []
    for kind, q in quota.items():
        pool = by_kind.get(kind, [])
        picked += rng.sample(pool, min(len(pool), int(q * args.n)))
    rest = [r for r in rows if r not in picked]
    picked += rng.sample(rest, min(len(rest), args.n - len(picked)))
    rng.shuffle(picked)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "category", "clue", "gold", "pred", "auto_correct", "match", "human_correct"])
        for r in picked:
            w.writerow([r["id"], r["category"], r["clue"], r["answer"], r["pred"], r["correct"], r["match"], ""])
    print(f"wrote {len(picked)} rows to {args.out}. NOTE: the sample is stratified, so reweight by match "
          f"kind (the score command does this) before quoting an overall error rate.")
    total = len(rows)
    print("population share by kind:", {k: round(len(v) / total, 3) for k, v in by_kind.items()})


def score(args):
    with open(args.csv) as f:
        rows = [r for r in csv.DictReader(f) if r["human_correct"].strip() in {"0", "1"}]
    if not rows:
        sys.exit("no rows with human_correct filled in")
    tp = sum(1 for r in rows if r["auto_correct"] == "1" and r["human_correct"] == "1")
    fp = sum(1 for r in rows if r["auto_correct"] == "1" and r["human_correct"] == "0")
    fn = sum(1 for r in rows if r["auto_correct"] == "0" and r["human_correct"] == "1")
    tn = sum(1 for r in rows if r["auto_correct"] == "0" and r["human_correct"] == "0")
    n = len(rows)
    print(f"n={n}  agreement={(tp + tn) / n:.3f}")
    print(f"grader says correct but human says wrong (false positives): {fp}  "
          f"precision={tp / max(tp + fp, 1):.3f}")
    print(f"grader says wrong but human says correct (false negatives): {fn}  "
          f"recall={tp / max(tp + fn, 1):.3f}")
    by = {}
    for r in rows:
        by.setdefault(r["match"], []).append(r["auto_correct"] == r["human_correct"])
    print("agreement by match kind (reweight by population share for an unbiased overall rate):")
    for k, v in sorted(by.items()):
        print(f"  {k:8s} n={len(v):3d} agreement={sum(v) / len(v):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--graded", required=True)
    s.add_argument("--n", type=int, default=200)
    s.add_argument("--out", default="hand_check.csv")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=sample)
    s = sub.add_parser("score")
    s.add_argument("--csv", required=True)
    s.set_defaults(fn=score)
    a = ap.parse_args()
    a.fn(a)
