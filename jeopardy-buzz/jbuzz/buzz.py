"""The buzz head (our method) and its ablations, trained on cached answer-model features.

Losses (`--loss`), with p = sigmoid(head output), c in {0,1} the correctness label, v the clue value
and lam the wrong-answer penalty (lam = 1 is real Jeopardy!):

  expected_score             L = - sum_i v_i * p_i * (c_i - lam * (1 - c_i)) / sum_i v_i
                             The proposal's loss  -v * b * (2c - 1)  generalized to any penalty.
                             p is a buzz *policy*; decision: buzz iff p > 0.5.
  expected_score_unweighted  same with v = 1  (ablation ii: no value weighting)
  bce                        binary cross-entropy on c; p estimates P(correct);
                             decision: buzz iff p > lam / (1 + lam)   (ablation i, Kapoor et al.-style)
  weighted_bce               BCE weighted by v (a smooth, proper-scoring version of value weighting)

Why both families: expected_score is linear in p, so it is not a proper scoring rule. It pushes p
toward 0/1 (vanishing gradients once saturated) and p is not a calibrated probability. With
symmetric +v/-v scoring the optimal decision is p(correct) > 0.5 regardless of v, so a calibrated
BCE head plus the analytic threshold is a strong, principled competitor. Reporting both is the point.

Penalty handling:
  * expected_score heads without --condition_on_penalty: one head is trained per evaluation lam
    (each optimizes Jeopardy! scoring at that penalty).
  * --condition_on_penalty: a single head gets log(lam) as an input and is trained with lam sampled
    per example (stretch goal 2 / Kalai et al.'s "confidence target in the prompt").
  * bce heads: one head; the threshold moves analytically with lam (and a dev-tuned variant is written too).

Input features:
  --layer      which hidden-state layer to read (an index stored by jbuzz.features, e.g. 18), or "best"
               to use the layer chosen by jbuzz.layer_sweep (<feats_dir>/best_layer.json), or "best_for_spot"
               to use the best layer for the spot given by --features. Default: last stored.
  --features   reading spot: last_token (last token of the answer), end_marker (the <eos> after it),
               prompt (before answering), both (prompt + last_token), or "best" (chosen by the sweep).
               "answer" is the old name for end_marker.
  --logprob_feats  also feed the answer's token log-prob statistics (mean, sum, min, first, eos, length).
               Token probability is a strong baseline on its own, so this lets the head start from it.

Example (our method, 3 seeds, features chosen by the layer sweep):
  python -m jbuzz.buzz --feats_dir runs/answer_model/feats --loss expected_score --layer best --features best \
      --name buzz_es --preds_dir results/preds --seeds 0 1 2
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .io_utils import get_device, set_seed, write_json, write_jsonl
from .metrics import coryat
from .policy import DEFAULT_LAMS, pred_rows, threshold_preds

N_VALUES = 10  # normalized values 1..10
LAM_RANGE = (0.25, 4.0)
POLICY_LOSSES = {"expected_score", "expected_score_unweighted"}
PROB_LOSSES = {"bce", "weighted_bce"}


class BuzzHead(nn.Module):
    def __init__(self, d_feat, hidden=256, use_value=True, use_lam=False, dropout=0.1):
        super().__init__()
        self.use_value, self.use_lam = use_value, use_lam
        d_in = d_feat + (N_VALUES if use_value else 0) + (1 if use_lam else 0)
        if hidden > 0:
            self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_in, hidden), nn.GELU(),
                                     nn.Dropout(dropout), nn.Linear(hidden, 1))
        else:
            self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_in, 1))

    def forward(self, x, value, lam=None):
        parts = [x]
        if self.use_value:
            parts.append(F.one_hot((value.long() - 1).clamp(0, N_VALUES - 1), N_VALUES).float())
        if self.use_lam:
            parts.append(torch.log(lam).unsqueeze(-1))
        return self.net(torch.cat(parts, dim=-1)).squeeze(-1)


def buzz_loss(logit, c, v, kind, lam):
    p = torch.sigmoid(logit)
    if kind == "expected_score":
        gain = v * (c - lam * (1 - c))
        return -(p * gain).sum() / v.sum()
    if kind == "expected_score_unweighted":
        return -(p * (c - lam * (1 - c))).mean()
    if kind == "bce":
        return F.binary_cross_entropy_with_logits(logit, c)
    if kind == "weighted_bce":
        return (F.binary_cross_entropy_with_logits(logit, c, reduction="none") * v).sum() / v.sum()
    raise ValueError(kind)


LOGPROB_KEYS = ["logprob_mean", "logprob_sum", "logprob_min", "logprob_first", "logprob_eos", "n_answer_tokens"]


def read_best(feats_dir):
    """Layer/position chosen by jbuzz.layer_sweep."""
    path = Path(feats_dir) / "best_layer.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python -m jbuzz.layer_sweep --feats_dir {feats_dir}` first")
    return json.loads(path.read_text())


SPOTS = ("prompt", "last_token", "end_marker")


def spot_name(name):
    """"answer" was the only "after" spot in older files and commands; it always meant the end marker."""
    return "end_marker" if name == "answer" else name


def select_layer(d, layer):
    """-> ({spot: features at that layer}, layer index). Accepts old files, which have no last_token spot
    and store the end marker as feats_answer, and even older single-layer files ([N, d])."""
    stored = list(d.get("layers", [-1]))
    spots = {s: d[f"feats_{s}"] for s in SPOTS if f"feats_{s}" in d}
    if "end_marker" not in spots and "feats_answer" in d:
        spots["end_marker"] = d["feats_answer"]
    if spots["prompt"].dim() == 2:  # file written before per-layer storage: one (concatenated) vector per clue
        if layer is not None and layer != stored[-1] and [layer] != stored:
            raise ValueError(f"features in this file only cover layers {stored}")
        return spots, stored[-1]
    k = len(stored) - 1 if layer is None else stored.index(layer) if layer in stored else None
    if k is None:
        raise ValueError(f"layer {layer} not in saved features (have {stored}); re-run jbuzz.features --layers ...")
    return {s: x[:, k] for s, x in spots.items()}, stored[k]


def load_feats(path, which, layer=None, logprob_feats=False, raw=None):
    """-> dict(ids, x, c, v, layer). `raw` lets callers pass an already loaded torch file."""
    d = raw if raw is not None else torch.load(path)
    spots, used = select_layer(d, layer)
    need = ("prompt", "last_token") if which == "both" else (spot_name(which),)
    missing = [s for s in need if s not in spots]
    if missing:
        raise ValueError(f"this feature file has no {missing} spot (it has {sorted(spots)}); re-run jbuzz.features")
    x = torch.cat([spots[s] for s in need], dim=-1)
    x = x.float()
    if logprob_feats:
        x = torch.cat([x, torch.stack([d[k].float() for k in LOGPROB_KEYS], dim=-1)], dim=-1)
    return {"ids": d["ids"], "x": x, "c": d["correct"].float(), "v": d["value"].float(), "layer": used}


def sample_lam(n, generator):
    lo, hi = math.log(LAM_RANGE[0]), math.log(LAM_RANGE[1])
    return torch.exp(torch.rand(n, generator=generator) * (hi - lo) + lo)


@torch.no_grad()
def predict(head, x, v, lam_value, device, batch=4096):
    head.eval()
    out = []
    for i in range(0, len(x), batch):
        xb, vb = x[i : i + batch].to(device), v[i : i + batch].to(device)
        lam = torch.full((len(xb),), float(lam_value), device=device)
        out.append(torch.sigmoid(head(xb, vb, lam)).cpu())
    return torch.cat(out).numpy()


def dev_objective(head, dev, args, lam, device):
    """Higher is better. Policy heads: hard Coryat at the training penalty. Prob heads: -BCE."""
    p = predict(head, dev["x"], dev["v"], lam, device)
    c, v = dev["c"].numpy(), dev["v"].numpy()
    if args.loss in POLICY_LOSSES:
        if head.use_lam:
            return float(np.mean([coryat(predict(head, dev["x"], dev["v"], l, device) > 0.5, c, v, l)
                                  for l in args.eval_lams]))
        return coryat(p > 0.5, c, v, lam)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(np.mean(c * np.log(p) + (1 - c) * np.log(1 - p)))


def train_head(train, dev, args, seed, train_lam, device):
    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    head = BuzzHead(train["x"].shape[1], args.hidden, args.use_value, args.condition_on_penalty, args.dropout).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best, best_state, bad = -float("inf"), None, 0
    n = len(train["x"])
    for epoch in range(args.epochs):
        head.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, args.batch_size):
            idx = perm[i : i + args.batch_size]
            xb, cb, vb = train["x"][idx].to(device), train["c"][idx].to(device), train["v"][idx].to(device)
            if args.condition_on_penalty:
                lam = sample_lam(len(idx), gen).to(device)
            else:
                lam = torch.full((len(idx),), float(train_lam), device=device)
            loss = buzz_loss(head(xb, vb, lam), cb, vb, args.loss, lam)
            opt.zero_grad()
            loss.backward()
            opt.step()
        score = dev_objective(head, dev, args, train_lam, device)
        if score > best + 1e-6:
            best, bad = score, 0
            best_state = {k: t.detach().clone() for k, t in head.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    head.load_state_dict(best_state)
    return head, best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feats_dir", required=True, help="dir with train_b.pt, dev.pt, test.pt from jbuzz.features")
    ap.add_argument("--features", default="last_token",
                    choices=["last_token", "end_marker", "answer", "prompt", "both", "best"],
                    help="reading spot; 'best' = the one chosen by jbuzz.layer_sweep; 'answer' = end_marker")
    ap.add_argument("--layer", default=None,
                    help="hidden-state layer index stored by jbuzz.features (e.g. 18), 'best', or "
                         "'best_for_spot' (best layer for the --features spot). Default: last stored")
    ap.add_argument("--logprob_feats", action="store_true",
                    help="append token log-prob statistics of the answer to the head's input")
    ap.add_argument("--loss", default="expected_score",
                    choices=["expected_score", "expected_score_unweighted", "bce", "weighted_bce"])
    ap.add_argument("--no_value", dest="use_value", action="store_false",
                    help="ablation iii: do not feed the clue value to the head")
    ap.add_argument("--condition_on_penalty", action="store_true")
    ap.add_argument("--hidden", type=int, default=256, help="0 = linear probe")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--eval_lams", type=float, nargs="+", default=list(DEFAULT_LAMS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--name", required=True, help="method name used in result tables")
    ap.add_argument("--preds_dir", default="results/preds")
    ap.add_argument("--save_dir", default=None, help="optionally save trained heads here")
    args = ap.parse_args()

    device = get_device()
    fd = Path(args.feats_dir)
    best = read_best(fd) if args.features == "best" or args.layer in ("best", "best_for_spot") else {}
    args.features = spot_name(best["position"] if args.features == "best" else args.features)
    if args.layer == "best":
        args.layer = int(best["layer"])
    elif args.layer == "best_for_spot":
        args.layer = int(best["best_by_spot"][args.features]["layer"])
    elif args.layer is not None:
        args.layer = int(args.layer)
    train, dev, test = (load_feats(fd / f"{s}.pt", args.features, args.layer, args.logprob_feats)
                        for s in ("train_b", "dev", "test"))
    args.layer = train["layer"]
    mu, sd = train["x"].mean(0), train["x"].std(0) + 1e-5
    for d in (train, dev, test):
        d["x"] = (d["x"] - mu) / sd
    print(f"[{args.name}] layer {args.layer}, position {args.features}, logprob_feats={args.logprob_feats}")
    print(f"train {tuple(train['x'].shape)}  base accuracy: train={train['c'].mean():.3f} "
          f"dev={dev['c'].mean():.3f} test={test['c'].mean():.3f}")

    preds_dir = Path(args.preds_dir)
    summary = {}
    for seed in args.seeds:
        rows = []
        if args.loss in PROB_LOSSES:
            head, best = train_head(train, dev, args, seed, 1.0, device)
            p_dev = predict(head, dev["x"], dev["v"], 1.0, device)
            p_test = predict(head, test["x"], test["v"], 1.0, device)
            mk = lambda d, p: {"ids": d["ids"], "conf": p, "correct": d["c"].numpy(), "value": d["v"].numpy()}
            threshold_preds(args.name, mk(dev, p_dev), mk(test, p_test), args.eval_lams,
                            preds_dir / f"{args.name}__seed{seed}.jsonl", rule="analytic")
            threshold_preds(args.name, mk(dev, p_dev), mk(test, p_test), args.eval_lams,
                            preds_dir / f"{args.name}_devtuned__seed{seed}.jsonl", rule="tuned")
            summary[seed] = {"dev_loglik": best}
            heads = {"all": head}
        else:
            heads = {}
            lams_to_train = ["cond"] if args.condition_on_penalty else args.eval_lams
            for lam_key in lams_to_train:
                train_lam = 1.0 if lam_key == "cond" else lam_key
                head, best = train_head(train, dev, args, seed, train_lam, device)
                heads[lam_key] = head
                summary.setdefault(seed, {})[f"dev_coryat_lam{lam_key}"] = best
            for lam in args.eval_lams:
                head = heads["cond"] if args.condition_on_penalty else heads[lam]
                p = predict(head, test["x"], test["v"], lam, device)
                rows += pred_rows(test["ids"], (p > 0.5).astype(int), p, test["c"].numpy(), test["v"].numpy(), lam)
            write_jsonl(preds_dir / f"{args.name}__seed{seed}.jsonl", rows)
        if args.save_dir:
            sdir = Path(args.save_dir) / args.name / f"seed{seed}"
            sdir.mkdir(parents=True, exist_ok=True)
            for k, h in heads.items():
                torch.save({"state": h.state_dict(), "mu": mu, "sd": sd, "args": vars(args)}, sdir / f"head_{k}.pt")
        print(f"[{args.name}] seed {seed}: {summary[seed]}")
    write_json(preds_dir.parent / "train_summaries" / f"{args.name}.json", {"args": vars(args), "seeds": summary})


if __name__ == "__main__":
    main()
