"""Scoring rule, metrics and threshold tuning.

Penalized Jeopardy! scoring with penalty lam (lam=1 is real Jeopardy!/Coryat):
    score = +v        if buzz and correct
            -lam * v  if buzz and wrong
             0        if pass
With a calibrated p = P(correct), the expected score of buzzing is v * (p - lam * (1 - p)), so the
Bayes-optimal rule is: buzz iff p > lam / (1 + lam). Note that v does not appear in the threshold.
"""
import numpy as np

from .data import DOLLARS_PER_UNIT


def optimal_threshold(lam):
    return lam / (1.0 + lam)


def coryat(buzz, correct, value, lam=1.0, dollars=True):
    """Mean score per clue (in post-2001 dollars if dollars=True)."""
    buzz, correct, value = map(np.asarray, (buzz, correct, value))
    s = np.where(buzz == 1, np.where(correct == 1, value, -lam * value), 0.0)
    return float(s.mean() * (DOLLARS_PER_UNIT if dollars else 1.0))


def coverage(buzz):
    return float(np.mean(buzz))


def precision(buzz, correct):
    buzz, correct = np.asarray(buzz), np.asarray(correct)
    return float(correct[buzz == 1].mean()) if buzz.sum() > 0 else float("nan")


def auroc(conf, correct):
    """Probability that a random correct clue gets higher confidence than a random wrong one (ties = 1/2)."""
    conf, correct = np.asarray(conf, dtype=float), np.asarray(correct, dtype=int)
    pos, neg = conf[correct == 1], conf[correct == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    allv = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(allv))
    # average ranks for ties
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[i : j + 1] = (i + j) / 2.0 + 1
        i = j + 1
    r = np.empty(len(allv))
    r[order] = ranks
    r_pos = r[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def ece(conf, correct, n_bins=10):
    """Expected calibration error with equal-width bins. Only meaningful if conf is meant as P(correct)."""
    conf, correct = np.asarray(conf, dtype=float), np.asarray(correct, dtype=float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    err = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            err += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(err)


def risk_coverage(conf, correct, value=None, lam=1.0):
    """Sort clues by confidence (descending) and buzz on the top-k for every k.

    Returns dict of arrays: coverage, accuracy (precision on buzzed clues), coryat ($/clue over ALL clues),
    plus aurc (area under the risk=1-accuracy vs coverage curve; lower is better).
    """
    conf, correct = np.asarray(conf, dtype=float), np.asarray(correct, dtype=float)
    value = np.ones_like(conf) if value is None else np.asarray(value, dtype=float)
    order = np.argsort(-conf, kind="mergesort")
    c, v = correct[order], value[order]
    k = np.arange(1, len(c) + 1)
    acc = np.cumsum(c) / k
    score = np.cumsum(np.where(c == 1, v, -lam * v)) / len(c) * DOLLARS_PER_UNIT
    cov = k / len(c)
    return {"coverage": cov, "accuracy": acc, "coryat": score, "aurc": float(np.mean(1 - acc))}


def tune_threshold(conf, correct, value, lam=1.0):
    """Threshold on conf maximizing penalized Coryat on (dev) data. Passing on everything is allowed."""
    conf, correct, value = (np.asarray(x, dtype=float) for x in (conf, correct, value))
    order = np.argsort(-conf, kind="mergesort")
    gains = np.where(correct[order] == 1, value[order], -lam * value[order])
    cum = np.concatenate([[0.0], np.cumsum(gains)])
    sorted_conf = conf[order]
    # Only cut between distinct confidence values.
    valid = np.concatenate([[True], np.append(sorted_conf[1:] != sorted_conf[:-1], True)])
    cum_valid = np.where(valid, cum, -np.inf)
    k = int(np.argmax(cum_valid))
    if k == 0:
        return float("inf")  # never buzz
    if k == len(conf):
        return float(sorted_conf[-1]) - 1e-12
    return float((sorted_conf[k - 1] + sorted_conf[k]) / 2)


def summarize(buzz, correct, value, conf=None, lam=1.0):
    out = {
        "coryat": coryat(buzz, correct, value, lam),
        "coverage": coverage(buzz),
        "precision": precision(buzz, correct),
        "n": int(len(buzz)),
    }
    if conf is not None and not np.any(np.isnan(np.asarray(conf, dtype=float))):
        out["auroc"] = auroc(conf, correct)
        conf01 = np.clip(np.asarray(conf, dtype=float), 0, 1)
        out["ece"] = ece(conf01, correct)
        out["aurc"] = risk_coverage(conf, correct, value, lam)["aurc"]
    return out
