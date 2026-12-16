"""Where do two methods disagree about buzzing, and who is right? (default: sequence probability vs the buzz head)

Both methods judge the same answers, so every test clue falls in one of four groups: both buzz, only A buzzes,
only B buzzes, neither buzzes. Accuracy in the two "only" groups shows whose judgment to trust when they differ,
and the breakdowns and examples show what kind of clue each one catches.

  python -m jbuzz.disagreement --preds_dir results/preds --test runs/answer_model/graded/test.jsonl --out results \\
      --a logprob_sum --b abl_bce

Methods with several seeds: counts and accuracies are averaged over seeds. The breakdowns and examples only use
clues where every seed makes the same decision, so they don't depend on one random start.

Writes <out>/disagreement_<a>_vs_<b>.md and <out>/disagreement_<a>_vs_<b>_examples.csv
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from .data import DOLLARS_PER_UNIT
from .evaluate import load_preds, md_table
from .io_utils import read_jsonl

GROUPS = [("both buzz", 1, 1), ("only {a}", 1, 0), ("only {b}", 0, 1), ("neither buzzes", 0, 0)]


def decisions(preds_m, lam, ids):
    """-> (buzz [seeds, clues], mean confidence [clues]), in the order of ids."""
    buzz, conf = [], []
    for seed in sorted(preds_m):
        by_id = {r["id"]: r for r in preds_m[seed][lam]}
        buzz.append([by_id[i]["buzz"] for i in ids])
        conf.append([np.nan if by_id[i]["conf"] is None else by_id[i]["conf"] for i in ids])
    return np.array(buzz), np.mean(np.array(conf, dtype=float), axis=0)


def split_groups(buzz_a, buzz_b, correct, value, lam):
    """For each of the four groups, over every pairing of seeds: mean count, mean accuracy, and the $ per group
    clue that buzzing on it would earn."""
    gain = np.where(correct == 1, value, -lam * value) * DOLLARS_PER_UNIT
    out = []
    for name, x, y in GROUPS:
        n, acc, money = [], [], []
        for a in buzz_a:
            for b in buzz_b:
                k = (a == x) & (b == y)
                n.append(k.sum())
                if k.any():
                    acc.append(correct[k].mean())
                    money.append(gain[k].mean())
        out.append({"group": name, "n": float(np.mean(n)), "accuracy": float(np.mean(acc)) if acc else float("nan"),
                    "dollars_if_buzzed": float(np.mean(money)) if money else float("nan")})
    return out


def answer_length(r):
    n = len(str(r.get("pred") or "").split())
    return "4+ words" if n >= 4 else f"{n} word" + ("" if n == 1 else "s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds_dir", default="results/preds")
    ap.add_argument("--test", required=True, help="graded test jsonl (clue text, answers, metadata)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--a", default="logprob_sum")
    ap.add_argument("--b", default="abl_bce")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--n_examples", type=int, default=40, help="clues per direction in the examples file")
    ap.add_argument("--seed", type=int, default=0, help="for the random choice of example clues")
    args = ap.parse_args()

    meta = {r["id"]: r for r in read_jsonl(args.test)}
    preds = load_preds(args.preds_dir)
    for m in (args.a, args.b):
        if m not in preds:
            raise SystemExit(f"no predictions for {m} in {args.preds_dir}")
    ids = [r["id"] for r in preds[args.a][min(preds[args.a])][args.lam]]
    correct = np.array([meta[i]["correct"] for i in ids])
    value = np.array([meta[i]["value"] for i in ids], dtype=float)
    ba, ca = decisions(preds[args.a], args.lam, ids)
    bb, cb = decisions(preds[args.b], args.lam, ids)

    label = lambda s: s.format(a=args.a, b=args.b)
    groups = split_groups(ba, bb, correct, value, args.lam)
    text = (f"Buzz decisions of **{args.a}** and **{args.b}** on {len(ids)} test clues at lam={args.lam:g}"
            f" (averaged over seeds).\n\n"
            + md_table(["who buzzes", "clues", "share", "answer was right", "$ per clue if buzzed"],
                       [[label(g["group"]), f"{g['n']:.0f}", f"{g['n'] / len(ids):.1%}", f"{g['accuracy']:.1%}",
                         f"{g['dollars_if_buzzed']:+.0f}"] for g in groups]))

    # Clues where every seed of each method agrees with itself.
    ua, ub = ba.mean(axis=0), bb.mean(axis=0)
    only_a, only_b = np.where((ua == 1) & (ub == 0))[0], np.where((ua == 0) & (ub == 1))[0]
    text += (f"\nThe rest uses the clues where every seed makes the same call: {len(only_a)} where only {args.a} buzzes "
             f"and {len(only_b)} where only {args.b} does. Cells: clues (share of that group's clues / accuracy).\n")
    fields = [("answer length", lambda r: answer_length(r)), ("category type", lambda r: r["category_type"]),
              ("clue value", lambda r: f"${int(r['value']) * DOLLARS_PER_UNIT}"), ("era", lambda r: r["era"])]
    for title, f in fields:
        rows = []
        keys = [f(meta[i]) for i in ids]
        order = sorted(set(keys), key=lambda k: (int(k[1:]) if k.startswith("$") else 0, k))
        for key in order:
            row = [key, f"{np.mean([k == key for k in keys]):.0%}"]
            for idx in (only_a, only_b):
                sub = [j for j in idx if keys[j] == key]
                row.append(f"{len(sub)} ({len(sub) / max(len(idx), 1):.0%} / {correct[sub].mean():.0%})" if sub else "0")
            rows.append(row)
        text += f"\n**By {title}**\n\n" + md_table([title, "share of all test clues", f"only {args.a}", f"only {args.b}"], rows)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"disagreement_{args.a}_vs_{args.b}"
    (out / f"{stem}.md").write_text(text)
    rng = np.random.default_rng(args.seed)
    with open(out / f"{stem}_examples.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["who_buzzes", "id", "category", "value", "clue", "gold", "pred", "correct", f"conf_{args.a}",
                    f"conf_{args.b}"])
        for who, idx in ((args.a, only_a), (args.b, only_b)):
            for j in sorted(rng.choice(idx, size=min(args.n_examples, len(idx)), replace=False)):
                r = meta[ids[j]]
                w.writerow([f"only {who}", ids[j], r["category"], int(r["value"]) * DOLLARS_PER_UNIT, r["clue"], r["answer"],
                            r["pred"], r["correct"], f"{ca[j]:.3f}", f"{cb[j]:.3f}"])
    print(text)
    print(f"wrote {out / (stem + '.md')} and {out / (stem + '_examples.csv')}")


if __name__ == "__main__":
    main()
