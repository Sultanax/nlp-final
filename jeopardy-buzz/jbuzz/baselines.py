"""Baselines that need no extra GPU training (plus R-Tuning data prep / scoring).

  simple         always_buzz, never_buzz, oracle, token-probability thresholds (sequence, mean, first; dev-tuned)
                   python -m jbuzz.baselines simple --feats_dir runs/answer_model/feats --preds_dir results/preds
  rtuning_data   relabel Train-B: target = gold answer if the answer model was right, else "PASS"
                   python -m jbuzz.baselines rtuning_data --graded runs/answer_model/graded/train_b.jsonl \
                       --out runs/rtuning/train.jsonl
  rtuning_preds  score the R-Tuning model's graded test outputs (PASS = abstain)
                   python -m jbuzz.baselines rtuning_preds --graded runs/rtuning/graded/test.jsonl \
                       --preds_dir results/preds

never_buzz scores exactly $0. If the answer model is right on fewer than half the clues, always_buzz
is negative, so $0 (not always_buzz) is the bar every method has to clear.

Note on R-Tuning: it retrains the answer model, so its accuracy on buzzed clues can change, not just
its abstention. Compare it on precision and coverage as well as Coryat. It also outputs a single
decision, so it cannot adapt to the penalty lam; its decisions are repeated for every lam.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from .io_utils import read_jsonl, write_jsonl
from .policy import DEFAULT_LAMS, pred_rows, threshold_preds
from .prompts import PASS_TOKEN

LOGPROB_SIGNALS = {
    "logprob_sum": "logprob_sum",     # sequence probability of the whole answer (strongest baseline in the milestone)
    "logprob_mean": "logprob_mean",   # proposal's baseline: average token log-prob of the answer
    "logprob_first": "logprob_first", # first-token log-prob
}


def cmd_simple(args):
    fd, out = Path(args.feats_dir), Path(args.preds_dir)
    dev, test = torch.load(fd / "dev.pt"), torch.load(fd / "test.pt")
    ids, c, v = test["ids"], test["correct"].numpy(), test["value"].numpy()
    n = len(ids)
    for name, buzz in [("always_buzz", np.ones(n)), ("never_buzz", np.zeros(n)), ("oracle", c)]:
        rows = []
        for lam in args.lams:
            rows += pred_rows(ids, buzz, None, c, v, lam)
        write_jsonl(out / f"{name}.jsonl", rows)
    for name, key in LOGPROB_SIGNALS.items():
        mk = lambda d: {"ids": d["ids"], "conf": np.exp(d[key].numpy()),
                        "correct": d["correct"].numpy(), "value": d["value"].numpy()}
        thr = threshold_preds(name, mk(dev), mk(test), args.lams, out / f"{name}.jsonl", rule="tuned")
        print(f"{name}: dev-tuned thresholds {thr}")
    print(f"wrote simple baselines to {out}")


def cmd_rtuning_data(args):
    rows = read_jsonl(args.graded)
    for r in rows:
        r["target"] = r["answer"] if r["correct"] else PASS_TOKEN
    write_jsonl(args.out, rows)
    frac = np.mean([r["target"] == PASS_TOKEN for r in rows])
    print(f"wrote {len(rows)} R-Tuning examples ({frac:.1%} PASS) -> {args.out}")


def cmd_rtuning_preds(args):
    rows = read_jsonl(args.graded)
    ids = [r["id"] for r in rows]
    buzz = [1 - r["passed"] for r in rows]
    c = [r["correct"] for r in rows]
    v = [r["value"] for r in rows]
    out = []
    for lam in args.lams:
        out += pred_rows(ids, buzz, None, c, v, lam)
    write_jsonl(Path(args.preds_dir) / f"{args.name}.jsonl", out)
    print(f"R-Tuning: coverage={np.mean(buzz):.3f} -> {args.preds_dir}/{args.name}.jsonl")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simple")
    s.add_argument("--feats_dir", required=True)
    s.add_argument("--preds_dir", default="results/preds")
    s.add_argument("--lams", type=float, nargs="+", default=list(DEFAULT_LAMS))
    s.set_defaults(fn=cmd_simple)
    s = sub.add_parser("rtuning_data")
    s.add_argument("--graded", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_rtuning_data)
    s = sub.add_parser("rtuning_preds")
    s.add_argument("--graded", required=True)
    s.add_argument("--preds_dir", default="results/preds")
    s.add_argument("--name", default="rtuning")
    s.add_argument("--lams", type=float, nargs="+", default=list(DEFAULT_LAMS))
    s.set_defaults(fn=cmd_rtuning_preds)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
