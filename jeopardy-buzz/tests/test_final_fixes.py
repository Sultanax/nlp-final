"""Tests for the changes made after the milestone feedback: reading spots, the model rating itself,
bootstrap at every penalty, and the disagreement analysis."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from jbuzz.buzz import load_feats
from jbuzz.disagreement import split_groups
from jbuzz.evaluate import bootstrap_by_penalty
from jbuzz.features import extract
from jbuzz.modeling import encode_pair
from jbuzz.prompts import format_prompt, format_target
from jbuzz.verbalized import build_prompt, parse_conf


class FakeTok:
    """One token per character; id 0 is the end marker."""
    eos_token_id = pad_token_id = 0
    bos_token_id = None
    chat_template = "yes"

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[ord(c) for c in text])

    def apply_chat_template(self, msgs, **kw):
        return "<chat>" + msgs[0]["content"]


class FakeLM:
    """Hidden state of every token = its own id + 1000 * layer, so a feature shows which token it was read from."""
    config = SimpleNamespace(num_hidden_layers=2)

    def __call__(self, input_ids, attention_mask, output_hidden_states):
        h = input_ids.float().unsqueeze(-1).repeat(1, 1, 3)
        return SimpleNamespace(hidden_states=[h + 1000 * l for l in range(3)], logits=torch.zeros(*input_ids.shape, 200))


def clue(pred, i=0):
    return {"id": i, "category": "X", "value": 2, "clue": "some clue" + "!" * i, "pred": pred, "correct": 1}


def test_each_spot_reads_the_right_token():
    rows = [clue("Tennessee", 0), clue("Lake Mead", 3)]  # different lengths, so padding is exercised too
    f = extract(FakeLM(), FakeTok(), rows, "cpu", layers="1,2")
    assert f["layers"] == [1, 2]
    for k, last_char in enumerate("ed"):
        assert f["feats_prompt"][k, 0, 0] == ord(":") + 1000       # "Response:" -> before answering
        assert f["feats_last_token"][k, 0, 0] == ord(last_char) + 1000  # last token of the answer
        assert f["feats_end_marker"][k, 0, 0] == 0 + 1000          # end marker
        assert f["feats_last_token"][k, 1, 0] == ord(last_char) + 2000  # second stored layer


def test_empty_answer_falls_back_to_the_last_prompt_token():
    tok = FakeTok()
    ids, n_p = encode_pair(tok, format_prompt(clue("")), "")
    assert len(ids) == n_p + 1 and ids[-1] == 0
    f = extract(FakeLM(), tok, [clue("ok")], "cpu", layers="1")
    assert f["feats_last_token"][0, 0, 0] == ord(format_target("ok")[-1]) + 1000


def test_old_feature_files_refuse_the_spot_they_do_not_have():
    old = {"ids": [0], "layers": [7], "feats_prompt": torch.zeros(1, 1, 4), "feats_answer": torch.ones(1, 1, 4),
           "correct": torch.ones(1), "value": torch.ones(1)}
    assert load_feats(None, "end_marker", 7, raw=old)["x"].sum() == 4
    with pytest.raises(ValueError, match="last_token"):
        load_feats(None, "last_token", 7, raw=old)


@pytest.mark.parametrize("text,expected", [
    (" 85", 0.85),
    ("100", 1.0),
    ("0", 0.0),
    ("90%", 0.9),
    (" 70 \n", 0.7),
    ("I'd say 70 out of 100", None),
    ("There were 13 colonies", None),
    ("Tennessee", None),
    ("", None),
    ("1984", None),
    ("150", None),
    ("-5", None),
    ("0.85", None),
    ("101", None),
    ("85.5", None),
    ("50/100", None),
])
def test_parse_conf(text, expected):
    assert parse_conf(text) == expected

def test_plain_prompt_skips_the_chat_format():
    r = clue("Tennessee")
    assert build_prompt(FakeTok(), r).startswith("<chat>")
    assert build_prompt(FakeTok(), r, plain=True).endswith("\nConfidence:")


def preds(buzz, c, v, lams):
    return {0: {l: [{"id": i, "lam": l, "buzz": int(b), "correct": int(y), "value": float(w), "conf": None}
                    for i, (b, y, w) in enumerate(zip(buzz, c, v))] for l in lams}}


def test_bootstrap_by_penalty_uses_each_penalty():
    rng = np.random.default_rng(0)
    c, v, lams = rng.integers(0, 2, 2000), np.ones(2000), [1.0, 4.0]
    p = {"oracle_like": preds(c, c, v, lams), "always": preds(np.ones(2000), c, v, lams)}
    rows = bootstrap_by_penalty(p, list(p), lams, "always", ["oracle_like:always"], 200)
    d = {r["lam"]: r["diff"] for r in rows}
    wrong = float(np.mean(c == 0))
    assert np.isclose(d[1.0], 200 * wrong) and np.isclose(d[4.0], 800 * wrong)


def test_disagreement_groups():
    a, b = np.array([[1, 1, 0, 0, 1]]), np.array([[1, 0, 1, 0, 0]])
    c, v = np.array([1, 1, 0, 0, 0]), np.array([1, 2, 3, 4, 2.0])
    g = {x["group"]: x for x in split_groups(a, b, c, v, 1.0)}
    assert [g[k]["n"] for k in ("both buzz", "only {a}", "only {b}", "neither buzzes")] == [1, 2, 1, 1]
    assert g["only {a}"]["accuracy"] == 0.5 and g["only {a}"]["dollars_if_buzzed"] == 0.0
    assert g["only {b}"]["dollars_if_buzzed"] == -600.0
