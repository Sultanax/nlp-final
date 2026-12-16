"""Look at what the answer model actually says.

  python scripts/inspect_outputs.py --graded runs_mini/answer_model/graded/test.jsonl \
      [--feats runs_mini/answer_model/feats/test.pt] [--n_examples 10]

Prints: overall accuracy, how answers were graded, the most common responses, random right and
wrong examples, accuracy by dollar value / category type / era, and (with --feats) whether the
model's own token probability is higher on its right answers than its wrong ones.
"""
import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jbuzz.data import DOLLARS_PER_UNIT  # noqa: E402
from jbuzz.io_utils import read_jsonl  # noqa: E402


def show(r, conf=None):
    c = f"  conf={conf:.2f}" if conf is not None else ""
    mark = "RIGHT" if r["correct"] else "WRONG"
    print(f"  [{mark}] {r['category']} ${r['value'] * DOLLARS_PER_UNIT}{c}")
    print(f"     clue: {r['clue']}")
    print(f"     gold: {r['answer']}   |   model: {r['pred']!r}   ({r['match']})")


def by(rows, key, label):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r["correct"])
    print(f"\nAccuracy by {label}:")
    for g in sorted(groups, key=lambda x: (str(type(x)), x)):
        v = groups[g]
        name = f"${g * DOLLARS_PER_UNIT}" if key == "value" else g
        bar = "#" * int(40 * sum(v) / len(v))
        print(f"  {str(name):16s} n={len(v):5d}  acc={sum(v) / len(v):.3f}  {bar}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graded", required=True)
    ap.add_argument("--feats", default=None)
    ap.add_argument("--n_examples", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rows = read_jsonl(args.graded)
    rng = random.Random(args.seed)
    n = len(rows)
    acc = sum(r["correct"] for r in rows) / n
    print(f"{n} clues   accuracy = {acc:.3f}")
    print(f"If it buzzed on everything, Coryat = "
          f"{sum((r['value'] if r['correct'] else -r['value']) for r in rows) / n * DOLLARS_PER_UNIT:+.0f} $/clue")
    print("How answers were graded:", dict(Counter(r["match"] for r in rows)))

    preds = Counter(r["pred"] for r in rows)
    print(f"\nDistinct responses: {len(preds)} of {n}. Most common responses:")
    right = defaultdict(int)
    for r in rows:
        right[r["pred"]] += r["correct"]
    for p, k in preds.most_common(20):
        print(f"  {k:5d}x  {p!r:40s} right {right[p]}/{k}")
    lens = [len(r["pred"].split()) for r in rows]
    print(f"Response length: mean {sum(lens) / n:.1f} words; empty responses: {sum(1 for r in rows if not r['pred'])}")

    conf = None
    if args.feats:
        import torch

        d = torch.load(args.feats)
        lp = dict(zip(d["ids"], d["logprob_mean"].exp().tolist()))
        conf = {r["id"]: lp.get(r["id"]) for r in rows}
        rc = [conf[r["id"]] for r in rows if r["correct"]]
        wc = [conf[r["id"]] for r in rows if not r["correct"]]
        print(f"\nModel's own confidence (exp mean token log-prob): "
              f"right answers {sum(rc) / max(len(rc), 1):.3f} vs wrong answers {sum(wc) / max(len(wc), 1):.3f}")
        top = sorted(rows, key=lambda r: -conf[r["id"]])
        k = max(1, n // 10)
        print(f"Accuracy on its 10% most confident answers: {sum(r['correct'] for r in top[:k]) / k:.3f}; "
              f"on its 10% least confident: {sum(r['correct'] for r in top[-k:]) / k:.3f}")

    get = (lambda r: conf[r["id"]]) if conf else (lambda r: None)
    print(f"\n--- {args.n_examples} random RIGHT answers")
    for r in rng.sample([r for r in rows if r["correct"]], min(args.n_examples, int(acc * n))):
        show(r, get(r))
    print(f"\n--- {args.n_examples} random WRONG answers")
    for r in rng.sample([r for r in rows if not r["correct"]], min(args.n_examples, n - int(acc * n))):
        show(r, get(r))
    if conf:
        print(f"\n--- most CONFIDENT WRONG answers (the hallucinations a buzz model must learn to skip)")
        for r in sorted((r for r in rows if not r["correct"]), key=lambda r: -conf[r["id"]])[: args.n_examples]:
            show(r, get(r))

    by(rows, "value", "clue value")
    by(rows, "category_type", "category type")
    by(rows, "era", "era")


if __name__ == "__main__":
    main()
