"""Can the model learn to SAY how sure it is, instead of us reading its hidden states? (distillation)

A copy of the answer model is fine-tuned to put a number from 0 to 100 after "Confidence:", for its own answers on
Train-B. Two teachers:
  probe   the number is the buzz head's p (BCE head on hidden states + token log-probs), rounded to the nearest 5
  label   the number is 100 if the grader marked the answer right, else 0 (is the buzz head needed as a teacher?)

Details that matter:
  * Cross-fitting. A buzz head trained on Train-B is overconfident on those same clues. So Train-B is split into folds,
    and each clue is labeled by a head that never saw it. Dev targets come from a head trained on all of Train-B.
  * Keep-answers examples. A share of the training rows is the normal clue prompt with the model's own earlier answer
    (right or wrong) as the target, so the copy does not forget how to answer. `check` measures whether that worked.
  * At test time the buzz head is not used: the copy is asked with the same prompt as the verbalized_self baseline
    (its "before" score) and buzzes above a threshold.

  python -m jbuzz.say_confidence data  --teacher probe --feats_dir runs/answer_model/feats_spots \\
      --graded_dir runs/answer_model/graded --out runs/say_probe
  python -m jbuzz.train_sft --init_adapter runs/answer_model --train runs/say_probe/train.jsonl \\
      --dev runs/say_probe/dev.jsonl --target_field target --out runs/say_probe/model
  python -m jbuzz.verbalized --model Qwen/Qwen2.5-1.5B --adapter runs/say_probe/model --plain_prompt --also_analytic \\
      --name say_probe --dev ... --test ... --preds_dir results/preds
  python -m jbuzz.say_confidence check --before runs/answer_model/graded/test.jsonl \\
      --after runs/say_probe/graded/test.jsonl --out results/say_probe_answers.json
"""
import argparse
import random
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .io_utils import get_device, read_jsonl, write_json, write_jsonl
from .metrics import auroc, ece

STEP = 5  # say 0, 5, 10, ..., 100: coarse enough to learn, fine enough to move the threshold


def to_number(p):
    return int(STEP * round(float(p) * 100 / STEP))


def head_args(args):
    """Same settings as the abl_bce_lp head in jbuzz.buzz."""
    return SimpleNamespace(loss="bce", hidden=256, use_value=True, condition_on_penalty=False, dropout=0.1, lr=1e-3,
                           weight_decay=1e-2, epochs=args.epochs, patience=5, batch_size=512, eval_lams=[1.0])


def fit_predict(train, dev, targets, ha, seed, device):
    """Train a BCE head on train (early stopping on dev) and return p for every set in targets."""
    from .buzz import predict, train_head

    mu, sd = train["x"].mean(0), train["x"].std(0) + 1e-5
    z = lambda d: {**d, "x": (d["x"] - mu) / sd}
    head, _ = train_head(z(train), z(dev), ha, seed, 1.0, device)
    return [predict(head, z(t)["x"], t["v"], 1.0, device) for t in targets]


def crossfit(train, dev, ha, folds, seeds, device):
    """-> (p for every train clue from heads that never saw it, p for dev from heads trained on all of train)."""
    n = len(train["c"])
    fold = np.random.default_rng(0).permutation(n) % folds
    take = lambda mask: {k: train[k][mask] for k in ("x", "c", "v")}
    p_train, p_dev = np.zeros(n), np.zeros(len(dev["c"]))
    for seed in seeds:
        for f in range(folds):
            held = fold == f
            p_train[held] += fit_predict(take(~held), dev, [take(held)], ha, seed, device)[0] / len(seeds)
        p_dev += fit_predict(train, dev, [dev], ha, seed, device)[0] / len(seeds)
    return p_train, p_dev


def build_rows(graded, number, n_conf, n_keep, rng):
    """graded: rows of a graded split. number: {id: 0..100}. Confidence rows and keep-answers rows, shuffled."""
    rows = [r for r in graded if r.get("pred")]
    conf = rng.sample(rows, min(n_conf, len(rows)))
    keep = rng.sample(rows, min(n_keep, len(rows)))
    out = [{**r, "prompt_style": "confidence", "target": str(number[r["id"]])} for r in conf]
    out += [{**r, "prompt_style": "full", "target": r["pred"]} for r in keep]
    rng.shuffle(out)
    return out


def cmd_data(args):
    graded = {s: read_jsonl(Path(args.graded_dir) / f"{s}.jsonl") for s in ("train_b", "dev")}
    stats = {"teacher": args.teacher}
    number = {}
    if args.teacher == "label":
        for rows in graded.values():
            number.update({r["id"]: 100 * int(r["correct"]) for r in rows})
    else:
        from .buzz import load_feats, read_best

        best, fd = read_best(args.feats_dir), Path(args.feats_dir)
        train, dev = (load_feats(fd / f"{s}.pt", best["position"], int(best["layer"]), logprob_feats=True)
                      for s in ("train_b", "dev"))
        p_train, p_dev = crossfit(train, dev, head_args(args), args.folds, args.seeds, get_device())
        for d, p, split in ((train, p_train, "train_b"), (dev, p_dev, "dev")):
            number.update({i: to_number(x) for i, x in zip(d["ids"], p)})
            c = d["c"].numpy()
            stats[split] = {"auroc": auroc(p, c), "ece": ece(p, c), "mean_p": float(p.mean()), "accuracy": float(c.mean())}
        stats.update(layer=int(best["layer"]), spot=best["position"], folds=args.folds)
        print("teacher quality (train_b is cross-fitted, so it should look like dev, not better):")
        for split in ("train_b", "dev"):
            print(f"  {split}: " + "  ".join(f"{k}={v:.3f}" for k, v in stats[split].items()))
    rng = random.Random(args.seed)
    out = Path(args.out)
    for split, n_conf, n_keep in (("train_b", args.n_conf, args.n_keep),
                                  ("dev", args.n_conf, args.n_keep * len(graded["dev"]) // max(args.n_conf, 1))):
        rows = build_rows(graded[split], number, n_conf, n_keep, rng)
        write_jsonl(out / ("train.jsonl" if split == "train_b" else "dev.jsonl"), rows)
        kinds = Counter(r["prompt_style"] for r in rows)
        stats[f"rows_{split}"] = dict(kinds)
        print(f"{split}: {kinds['confidence']} confidence rows, {kinds['full']} keep-answers rows")
    said = Counter(int(number[r["id"]]) for r in graded["train_b"])
    stats["target_counts_train_b"] = {str(k): said[k] for k in sorted(said)}
    write_json(out / "data_stats.json", stats)


def cmd_check(args):
    """Did teaching it to say its confidence change how well it answers clues?"""
    before, after = ({r["id"]: r for r in read_jsonl(p)} for p in (args.before, args.after))
    ids = [i for i in before if i in after]
    res = {"n": len(ids),
           "accuracy_before": float(np.mean([before[i]["correct"] for i in ids])),
           "accuracy_after": float(np.mean([after[i]["correct"] for i in ids])),
           "same_answer_share": float(np.mean([before[i]["pred"] == after[i]["pred"] for i in ids]))}
    write_json(args.out, res)
    print(f"answers on {res['n']} test clues: accuracy before {res['accuracy_before']:.3f}, after "
          f"{res['accuracy_after']:.3f}; identical answer on {res['same_answer_share']:.1%} -> {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("data", help="write train.jsonl / dev.jsonl for jbuzz.train_sft")
    s.add_argument("--teacher", choices=["probe", "label"], default="probe")
    s.add_argument("--feats_dir", default="runs/answer_model/feats_spots")
    s.add_argument("--graded_dir", default="runs/answer_model/graded")
    s.add_argument("--out", required=True)
    s.add_argument("--folds", type=int, default=5)
    s.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="teacher heads averaged per clue")
    s.add_argument("--epochs", type=int, default=50)
    s.add_argument("--n_conf", type=int, default=20000, help="confidence rows from Train-B")
    s.add_argument("--n_keep", type=int, default=5000, help="keep-answers rows from Train-B")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_data)
    s = sub.add_parser("check", help="compare test answers before and after")
    s.add_argument("--before", required=True)
    s.add_argument("--after", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_check)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
