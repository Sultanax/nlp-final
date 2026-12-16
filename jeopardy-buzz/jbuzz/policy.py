"""Turning confidences into buzz decisions and writing the common prediction format.

Every method writes  <preds_dir>/<method>__seed<k>.jsonl  with one row per (test clue, penalty lam):
    {"id", "lam", "buzz", "conf", "correct", "value"}
`conf` may be null for methods that only output a decision (always/never/R-Tuning).
jbuzz.evaluate reads every file in the directory, so adding a method means writing this format.
"""
import numpy as np

from .io_utils import write_jsonl
from .metrics import optimal_threshold, tune_threshold

DEFAULT_LAMS = (0.25, 0.5, 1.0, 2.0, 4.0)


def pred_rows(ids, buzz, conf, correct, value, lam):
    conf = [None] * len(ids) if conf is None else conf
    return [
        {"id": i, "lam": float(lam), "buzz": int(b), "conf": None if c is None else float(c),
         "correct": int(y), "value": float(v)}
        for i, b, c, y, v in zip(ids, buzz, conf, correct, value)
    ]


def threshold_preds(method, dev, test, lams, out_path, rule="tuned", seed=None):
    """dev/test: dicts with arrays conf, correct, value and list ids.

    rule="tuned":    pick the threshold that maximizes penalized Coryat on dev (for raw scores like log-probs)
    rule="analytic": buzz iff conf > lam/(1+lam) (for confidences trained to be calibrated P(correct))
    rule="policy":   buzz iff conf > 0.5 (for heads trained directly as a buzz policy at a given lam)
    """
    rows, thresholds = [], {}
    for lam in lams:
        if rule == "tuned":
            thr = tune_threshold(dev["conf"], dev["correct"], dev["value"], lam)
        elif rule == "analytic":
            thr = optimal_threshold(lam)
        elif rule == "policy":
            thr = 0.5
        else:
            raise ValueError(rule)
        thresholds[lam] = thr
        buzz = (np.asarray(test["conf"]) > thr).astype(int)
        rows += pred_rows(test["ids"], buzz, test["conf"], test["correct"], test["value"], lam)
    write_jsonl(out_path, rows)
    return thresholds
