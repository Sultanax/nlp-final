"""Train buzz heads on synthetic features where P(correct) is known, and check the learned policies."""
import argparse

import numpy as np
import torch

from jbuzz.buzz import predict, train_head


def synthetic(n, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 8, generator=g)
    p = torch.sigmoid(2.0 * x[:, 0])  # true P(correct) depends on feature 0
    c = (torch.rand(n, generator=g) < p).float()
    v = torch.randint(1, 11, (n,), generator=g).float()
    return {"ids": list(range(n)), "x": x, "c": c, "v": v}, p.numpy()


def args_for(loss, cond):
    return argparse.Namespace(loss=loss, hidden=0, use_value=True, condition_on_penalty=cond, dropout=0.0,
                              lr=1e-2, weight_decay=0.0, epochs=40, patience=40, batch_size=256,
                              eval_lams=[0.5, 1.0, 2.0])


def test_bce_head_is_calibrated():
    train, _ = synthetic(6000, 0)
    dev, p_true = synthetic(2000, 1)
    head, _ = train_head(train, dev, args_for("bce", False), 0, 1.0, torch.device("cpu"))
    p = predict(head, dev["x"], dev["v"], 1.0, torch.device("cpu"))
    assert np.corrcoef(p, p_true)[0, 1] > 0.95


def test_penalty_conditioned_head_buzzes_less_when_mistakes_cost_more():
    train, _ = synthetic(6000, 0)
    dev, p_true = synthetic(2000, 1)
    head, _ = train_head(train, dev, args_for("expected_score", True), 0, 1.0, torch.device("cpu"))
    cov = [float((predict(head, dev["x"], dev["v"], lam, torch.device("cpu")) > 0.5).mean()) for lam in (0.5, 1.0, 2.0)]
    best = [float((p_true > lam / (1 + lam)).mean()) for lam in (0.5, 1.0, 2.0)]
    assert cov[0] > cov[1] > cov[2], cov
    assert all(abs(a - b) < 0.1 for a, b in zip(cov, best)), (cov, best)
