"""Tests for the pieces merged in from the milestone pipeline: per-layer features, layer selection,
log-prob inputs, the layer sweep, the sequence-probability baseline and the paired bootstrap."""
import json
import os
import subprocess
import sys
from collections import defaultdict

import numpy as np
import pytest
import torch

from jbuzz.buzz import LOGPROB_KEYS, load_feats, select_layer
from jbuzz.evaluate import paired_bootstrap, per_clue_scores
from jbuzz.features import parse_layers


# ---------------- layer parsing
def test_parse_layers_normalizes_and_sorts():
    # Qwen2.5-1.5B: 28 layers -> 29 hidden states (index 0 = embeddings)
    assert parse_layers("7,10,14,18,21,-1", 29) == [7, 10, 14, 18, 21, 28]
    assert parse_layers("-1,28,18", 29) == [18, 28]  # duplicates removed
    assert parse_layers("mid", 29) == [14]
    assert parse_layers("all", 5) == [1, 2, 3, 4]
    with pytest.raises(ValueError):
        parse_layers("40", 29)


# ---------------- feature files
def fake_feats(n=50, layers=(7, 18, 28), d=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = {"ids": list(range(n)), "layers": list(layers),
           "feats_prompt": torch.randn(n, len(layers), d, generator=g).half(),
           "feats_last_token": torch.randn(n, len(layers), d, generator=g).half(),
           "feats_end_marker": torch.randn(n, len(layers), d, generator=g).half(),
           "correct": (torch.rand(n, generator=g) > 0.5).float(),
           "value": torch.randint(1, 11, (n,), generator=g).float()}
    for k in LOGPROB_KEYS:
        out[k] = torch.randn(n, generator=g)
    return out


def test_select_layer_picks_the_right_slice():
    d = fake_feats()
    x, used = select_layer(d, 18)
    assert used == 18 and torch.equal(x["prompt"], d["feats_prompt"][:, 1])
    assert torch.equal(x["last_token"], d["feats_last_token"][:, 1])
    assert torch.equal(x["end_marker"], d["feats_end_marker"][:, 1])
    x_last, used_last = select_layer(d, None)
    assert used_last == 28 and torch.equal(x_last["last_token"], d["feats_last_token"][:, 2])
    with pytest.raises(ValueError):
        select_layer(d, 10)


def test_select_layer_reads_old_single_layer_files():
    d = fake_feats(layers=(-1,))
    d["feats_answer"], d["feats_prompt"] = d.pop("feats_end_marker")[:, 0], d["feats_prompt"][:, 0]
    del d["feats_last_token"]
    x, used = select_layer(d, None)
    assert x["end_marker"].shape == (50, 4) and used == -1


def test_load_feats_positions_and_logprob_inputs():
    d = fake_feats()
    assert torch.equal(load_feats(None, "last_token", 18, raw=d)["x"], d["feats_last_token"][:, 1].float())
    assert torch.equal(load_feats(None, "answer", 18, raw=d)["x"], d["feats_end_marker"][:, 1].float())  # old name
    assert load_feats(None, "both", 18, raw=d)["x"].shape == (50, 8)
    lp = load_feats(None, "last_token", 18, logprob_feats=True, raw=d)["x"]
    assert lp.shape == (50, 4 + len(LOGPROB_KEYS))
    assert torch.allclose(lp[:, 4], d["logprob_mean"])


# ---------------- layer sweep end to end on synthetic features (signal only at layer 18, last answer token)
def test_layer_sweep_finds_the_informative_layer(tmp_path):
    n, d = 1500, 8
    g = torch.Generator().manual_seed(0)

    def split(seed):
        f = fake_feats(n=n, d=d, seed=seed)
        p = torch.sigmoid(3.0 * f["feats_last_token"][:, 1, 0].float())
        f["correct"] = (torch.rand(n, generator=g) < p).float()
        return f
    torch.save(split(1), tmp_path / "train_b.pt")
    torch.save(split(2), tmp_path / "dev.pt")
    subprocess.run([sys.executable, "-m", "jbuzz.layer_sweep", "--feats_dir", str(tmp_path), "--out",
                    str(tmp_path / "res"), "--hidden", "0", "--epochs", "30", "--patience", "30"], check=True,
                   env=dict(os.environ, JBUZZ_DEVICE="cpu"))
    best = json.loads((tmp_path / "best_layer.json").read_text())
    assert best["layer"] == 18 and best["position"] == "last_token"
    assert set(best["best_by_spot"]) == {"prompt", "last_token", "end_marker"}
    assert best["best_by_spot"]["last_token"]["layer"] == 18 and best["n_seeds"] == 3
    assert (tmp_path / "res" / "layer_sweep.md").exists()


# ---------------- paired bootstrap
def preds_for(buzz, correct, value, seeds=(0,), lam=1.0):
    out = defaultdict(lambda: defaultdict(list))
    for s in seeds:
        for i, (b, c, v) in enumerate(zip(buzz, correct, value)):
            out[s][lam].append({"id": i, "lam": lam, "buzz": int(b), "correct": int(c), "value": float(v), "conf": None})
    return out


def test_per_clue_scores_match_coryat():
    rng = np.random.default_rng(0)
    c = rng.integers(0, 2, 400)
    v = rng.integers(1, 11, 400)
    b = rng.integers(0, 2, 400)
    s = per_clue_scores(preds_for(b, c, v), 1.0)
    expected = np.mean(np.where(b == 1, np.where(c == 1, v, -v), 0)) * 200
    assert np.isclose(np.mean(list(s.values())), expected)


def test_paired_bootstrap_detects_a_real_difference():
    rng = np.random.default_rng(0)
    n = 3000
    c = rng.integers(0, 2, n)
    v = rng.integers(1, 11, n)
    preds = {"oracle_like": preds_for(c, c, v), "always": preds_for(np.ones(n), c, v),
             "same": preds_for(c, c, v)}
    rows, pairs, n_ids = paired_bootstrap(preds, list(preds), 1.0, "always", ["oracle_like:same"], n_boot=500)
    by = {r["method"]: r for r in rows}
    assert n_ids == n
    assert by["oracle_like"]["diff_ci"][0] > 0 and by["oracle_like"]["p_le0"] == 0.0
    assert pairs[0]["diff"] == 0.0 and pairs[0]["diff_ci"] == (0.0, 0.0)


# ---------------- R-Tuning abstention detection
@pytest.mark.parametrize("pred,expected", [
    ("PASS", True), ("PASS.", True), ("PASS PASS Albany", True), ("", True), ("pass", True),
    ("Passaic", False), ("Passover", False), ("a mountain pass", False), ("Albany", False),
])
def test_is_pass_handles_trailing_generation(pred, expected):
    from jbuzz.grader import is_pass
    assert is_pass(pred) is expected
