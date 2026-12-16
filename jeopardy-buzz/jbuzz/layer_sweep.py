"""Which layer and token position carry the most "am I right?" signal? (TA feedback, milestone Sec. 2)

For every layer saved by jbuzz.features and both token positions (end of prompt = before answering,
end of answer = after answering), train a BCE probe (same MLP as the buzz head) on Train-B and score it
by dev AUROC. Dev only is used for the choice, so the test set stays untouched.

Writes
  <out>/layer_sweep.csv, layer_sweep.md   dev AUROC per (layer, position)
  <out>/layer_sweep.png                    AUROC vs layer, one line per position (if matplotlib is installed)
  <feats_dir>/best_layer.json              {"layer", "position", "dev_auroc"}; read by `jbuzz.buzz --layer best`

  python -m jbuzz.layer_sweep --feats_dir runs/answer_model/feats --out results
"""
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import torch

from .buzz import load_feats, predict, train_head
from .io_utils import get_device, write_json
from .metrics import auroc

POSITIONS = {"prompt": "end of prompt", "answer": "end of response"}


def probe_args(args):
    return SimpleNamespace(loss="bce", hidden=args.hidden, use_value=True, condition_on_penalty=False,
                           dropout=args.dropout, lr=args.lr, weight_decay=args.weight_decay, epochs=args.epochs,
                           patience=args.patience, batch_size=args.batch_size, eval_lams=[1.0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feats_dir", required=True, help="dir with train_b.pt and dev.pt from jbuzz.features")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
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
    if raw_train["feats_answer"].dim() == 2:
        layers = layers[-1:]  # old single-layer file
    pa = probe_args(args)

    rows = []
    for layer in layers:
        for pos in POSITIONS:
            train = load_feats(None, pos, layer if len(layers) > 1 else None, raw=raw_train)
            dev = load_feats(None, pos, layer if len(layers) > 1 else None, raw=raw_dev)
            mu, sd = train["x"].mean(0), train["x"].std(0) + 1e-5
            train["x"], dev["x"] = (train["x"] - mu) / sd, (dev["x"] - mu) / sd
            head, _ = train_head(train, dev, pa, args.seed, 1.0, device)
            score = auroc(predict(head, dev["x"], dev["v"], 1.0, device), dev["c"].numpy())
            rows.append({"layer": int(train["layer"]), "position": pos, "dev_auroc": round(score, 4)})
            print(f"layer {train['layer']:>3}  {POSITIONS[pos]:<16} dev AUROC {score:.4f}")

    valid = [r for r in rows if r["dev_auroc"] == r["dev_auroc"]]  # drop NaN (dev labels all one class)
    if not valid:
        print("WARNING: dev AUROC undefined everywhere (all dev answers right or all wrong); using the last layer")
        valid = [r for r in rows if r["position"] == "answer"][-1:]
    best = max(valid, key=lambda r: r["dev_auroc"])
    write_json(fd / "best_layer.json", best)
    with open(out / "layer_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["layer", "position", "dev_auroc"])
        w.writeheader()
        w.writerows(rows)
    ls = sorted({r["layer"] for r in rows})
    cell = {(r["layer"], r["position"]): r["dev_auroc"] for r in rows}
    lines = ["| position | " + " | ".join(f"L{l}" for l in ls) + " |", "|---" * (len(ls) + 1) + "|"]
    for pos, name in POSITIONS.items():
        vals = [f"**{cell[(l, pos)]:.3f}**" if (l, pos) == (best["layer"], best["position"]) else f"{cell[(l, pos)]:.3f}"
                for l in ls]
        lines.append(f"| {name} | " + " | ".join(vals) + " |")
    (out / "layer_sweep.md").write_text("Dev AUROC of a BCE probe by layer and token position.\n\n" + "\n".join(lines) + "\n")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(4.5, 3))
        for pos, name in POSITIONS.items():
            plt.plot(ls, [cell[(l, pos)] for l in ls], marker="o", label=name)
        plt.xlabel("layer")
        plt.ylabel("dev AUROC")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(out / "layer_sweep.png", dpi=150)
    except ImportError:
        pass
    print(f"best: layer {best['layer']}, {POSITIONS[best['position']]} (dev AUROC {best['dev_auroc']:.4f}) "
          f"-> {fd / 'best_layer.json'}")


if __name__ == "__main__":
    main()
