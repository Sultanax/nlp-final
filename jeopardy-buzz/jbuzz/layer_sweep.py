"""Which layer and token position carry the most "am I right?" signal? (TA feedback, milestone Sec. 2)

For every layer saved by jbuzz.features and three reading spots (end of prompt = before answering, last
answer token, and the end marker right after the answer), train a BCE probe (same MLP as the buzz head) on
Train-B and score it by dev AUROC. Each cell is trained from several random starts (--seeds) and averaged, so
one lucky start can't pick the layer. Dev only is used for the choice, so the test set stays untouched.

Writes
  <out>/layer_sweep.csv, layer_sweep.md   dev AUROC per (layer, spot): mean and std over the random starts
  <out>/layer_sweep.png                    AUROC vs layer, one line per spot (if matplotlib is installed)
  <feats_dir>/best_layer.json              {"layer", "position", "dev_auroc", "best_by_spot"}; read by
                                           `jbuzz.buzz --layer best` and `--layer best_for_spot`

  python -m jbuzz.layer_sweep --feats_dir runs/answer_model/feats --out results
"""
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .buzz import load_feats, predict, select_layer, train_head
from .io_utils import get_device, write_json
from .metrics import auroc

POSITIONS = {"prompt": "before answering", "last_token": "last answer token", "end_marker": "end marker"}
COLORS = {"prompt": "#898781", "last_token": "#257de0", "end_marker": "#f47230"}


def probe_args(args):
    return SimpleNamespace(loss="bce", hidden=args.hidden, use_value=True, condition_on_penalty=False,
                           dropout=args.dropout, lr=args.lr, weight_decay=args.weight_decay, epochs=args.epochs,
                           patience=args.patience, batch_size=args.batch_size, eval_lams=[1.0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feats_dir", required=True, help="dir with train_b.pt and dev.pt from jbuzz.features")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="random starts averaged per cell")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    args = ap.parse_args()

    device = get_device()
    fd, out = Path(args.feats_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw_train, raw_dev = torch.load(fd / "train_b.pt"), torch.load(fd / "dev.pt")
    layers = list(raw_train.get("layers", [-1]))
    if raw_train["feats_prompt"].dim() == 2:
        layers = layers[-1:]  # old single-layer file
    available = select_layer(raw_train, None)[0]
    positions = [p for p in POSITIONS if p in available]  # older files have no last_token spot
    pa = probe_args(args)

    rows = []
    for layer in layers:
        for pos in positions:
            train = load_feats(None, pos, layer if len(layers) > 1 else None, raw=raw_train)
            dev = load_feats(None, pos, layer if len(layers) > 1 else None, raw=raw_dev)
            mu, sd = train["x"].mean(0), train["x"].std(0) + 1e-5
            train["x"], dev["x"] = (train["x"] - mu) / sd, (dev["x"] - mu) / sd
            scores = []
            for seed in args.seeds:
                head, _ = train_head(train, dev, pa, seed, 1.0, device)
                scores.append(auroc(predict(head, dev["x"], dev["v"], 1.0, device), dev["c"].numpy()))
            mean, sd = float(np.mean(scores)), float(np.std(scores))
            rows.append({"layer": int(train["layer"]), "position": pos, "dev_auroc": round(mean, 4),
                         "dev_auroc_std": round(sd, 4), "n_seeds": len(scores)})
            print(f"layer {train['layer']:>3}  {POSITIONS[pos]:<18} dev AUROC {mean:.4f} ± {sd:.4f}")

    valid = [r for r in rows if r["dev_auroc"] == r["dev_auroc"]]  # drop NaN (dev labels all one class)
    if not valid:
        print("WARNING: dev AUROC undefined everywhere (all dev answers right or all wrong); using the last layer")
        valid = [r for r in rows if r["position"] == positions[-1]][-1:]
    best = max(valid, key=lambda r: r["dev_auroc"])
    by_spot = {p: max((r for r in valid if r["position"] == p), key=lambda r: r["dev_auroc"], default=best)
               for p in positions}
    write_json(fd / "best_layer.json", {**best, "best_by_spot": by_spot})
    with open(out / "layer_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["layer", "position", "dev_auroc", "dev_auroc_std", "n_seeds"])
        w.writeheader()
        w.writerows(rows)
    ls = sorted({r["layer"] for r in rows})
    cell = {(r["layer"], r["position"]): r["dev_auroc"] for r in rows}
    sds = {(r["layer"], r["position"]): r["dev_auroc_std"] for r in rows}
    lines = ["| reading spot | " + " | ".join(f"L{l}" for l in ls) + " |", "|---" * (len(ls) + 1) + "|"]
    for pos in positions:
        name = POSITIONS[pos]
        txt = {l: f"{cell[(l, pos)]:.3f} ± {sds[(l, pos)]:.3f}" for l in ls}
        vals = [f"**{txt[l]}**" if (l, pos) == (best["layer"], best["position"]) else txt[l] for l in ls]
        lines.append(f"| {name} | " + " | ".join(vals) + " |")
    (out / "layer_sweep.md").write_text(f"Dev AUROC of a BCE probe by layer and reading spot (mean ± std over {len(args.seeds)} random starts).\n\n" + "\n".join(lines) + "\n")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(5, 3.4))
        for pos in positions:
            plt.errorbar(ls, [cell[(l, pos)] for l in ls], yerr=[sds[(l, pos)] for l in ls], marker="o", lw=2,
                         capsize=2, color=COLORS[pos], label=POSITIONS[pos])
        plt.xlabel("layer")
        plt.ylabel("dev AUROC")
        plt.legend(fontsize=8)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(out / "layer_sweep.png", dpi=150)
    except ImportError:
        pass
    print(f"best: layer {best['layer']}, {POSITIONS[best['position']]} (dev AUROC {best['dev_auroc']:.4f}) "
          f"-> {fd / 'best_layer.json'}")


if __name__ == "__main__":
    main()
