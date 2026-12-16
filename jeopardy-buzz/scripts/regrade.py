"""Re-grade saved answers with the current grader, without re-running the model.

Updates the graded jsonl files in place and patches the `correct` labels inside the matching
feature files, so the buzz heads and baselines can be retrained right away.

  python scripts/regrade.py --answer_model_dir runs_mini/answer_model
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from jbuzz.grader import is_pass, match  # noqa: E402
from jbuzz.io_utils import read_jsonl, write_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answer_model_dir", required=True)
    ap.add_argument("--show", type=int, default=12, help="print this many flipped examples")
    args = ap.parse_args()
    am = Path(args.answer_model_dir)
    flipped_all = []
    for f in sorted((am / "graded").glob("*.jsonl")):
        rows = read_jsonl(f)
        before = sum(r["correct"] for r in rows)
        labels = {}
        for r in rows:
            ok, kind = match(r["pred"], r["answer"])
            if int(ok) != r["correct"]:
                flipped_all.append((f.stem, r["correct"], int(ok), kind, r["pred"], r["answer"]))
            r.update(correct=int(ok), match=kind, passed=int(is_pass(r["pred"])))
            labels[r["id"]] = float(ok)
        write_jsonl(f, rows)
        after = sum(r["correct"] for r in rows)
        print(f"{f.stem:8s} accuracy {before / len(rows):.3f} -> {after / len(rows):.3f}   "
              f"kinds {dict(Counter(r['match'] for r in rows))}")
        for feats_dir in sorted(am.glob("feats*")):
            pt = feats_dir / f"{f.stem}.pt"
            if pt.exists():
                d = torch.load(pt)
                d["correct"] = torch.tensor([labels[i] for i in d["ids"]])
                torch.save(d, pt)
    print(f"\n{len(flipped_all)} labels changed. Examples:")
    for split, old, new, kind, pred, gold in flipped_all[: args.show]:
        print(f"  [{split}] {'wrong->RIGHT' if new else 'right->WRONG'} ({kind})  model: {pred!r}   gold: {gold!r}")


if __name__ == "__main__":
    main()
