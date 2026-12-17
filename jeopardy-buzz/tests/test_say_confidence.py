"""Tests for teaching the model to say its confidence."""
import random

import numpy as np
import pytest
import torch

from jbuzz.metrics import auroc
from jbuzz.prompts import format_prompt, format_target
from jbuzz.say_confidence import build_rows, crossfit, head_args, to_number
from jbuzz.train_sft import build_examples
from jbuzz.verbalized import build_prompt, parse_conf


def test_to_number_rounds_to_steps_of_five():
    assert [to_number(p) for p in (0.0, 0.12, 0.13, 0.5, 0.98, 1.0)] == [0, 10, 15, 50, 100, 100]
    assert parse_conf(format_target(to_number(0.87))) == 0.85  # what it is taught to say can be read back


def rows(n):
    return [{"id": i, "category": "C", "value": 1 + i % 5, "clue": f"clue {i}", "answer": "gold", "pred": f"ans{i}",
             "correct": i % 2} for i in range(n)]


def test_build_rows_mixes_confidence_and_keep_answers():
    g = rows(50) + [{**rows(1)[0], "id": 99, "pred": ""}]
    out = build_rows(g, {r["id"]: 40 for r in g}, 30, 10, random.Random(0))
    conf = [r for r in out if r["prompt_style"] == "confidence"]
    keep = [r for r in out if r["prompt_style"] == "full"]
    assert len(conf) == 30 and len(keep) == 10 and all(r["id"] != 99 for r in out)
    assert {r["target"] for r in conf} == {"40"}
    assert all(r["target"] == r["pred"] != r["answer"] for r in keep)  # its own answer, never the official one


def test_training_prompt_is_the_question_asked_at_test_time():
    r = rows(1)[0]
    assert format_prompt(r, "confidence") == build_prompt(None, r, plain=True)
    assert "gold" not in format_prompt(r, "confidence")


class CharTok:
    eos_token_id, bos_token_id = 0, None

    def __call__(self, text, add_special_tokens=False):
        return type("E", (), {"input_ids": [ord(c) for c in text]})


def test_each_training_row_uses_its_own_prompt():
    r = rows(1)[0]
    ex = build_examples([{**r, "prompt_style": "confidence", "target": "85"}, {**r, "prompt_style": "full", "target": "ans0"},
                         {**r, "target": "x"}], CharTok(), "target", "full", 4000)
    text = ["".join(map(chr, ids[:-1])) for ids, _ in ex]
    assert text[0].endswith("Confidence: 85") and text[1].endswith("Response: ans0") and text[2].endswith("Response: x")
    assert [l for l in ex[0][1] if l != -100] == [ord(c) for c in " 85"] + [0]  # the loss only covers the number


def test_crossfit_never_shows_a_clue_to_the_head_that_labels_it():
    """Labels are pure noise, so an honest p can't separate right from wrong. Memorizing the clue would."""
    g = torch.Generator().manual_seed(0)
    mk = lambda n: {"x": torch.randn(n, 64, generator=g), "c": (torch.rand(n, generator=g) > 0.5).float(),
                    "v": torch.ones(n)}
    from types import SimpleNamespace
    p_train, p_dev = crossfit(train := mk(600), mk(200), head_args(SimpleNamespace(epochs=15)), 3, [0], torch.device("cpu"))
    assert p_train.shape == (600,) and p_dev.shape == (200,) and (p_train > 0).all()
    assert auroc(p_train, train["c"].numpy()) == pytest.approx(0.5, abs=0.08)
