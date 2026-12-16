import numpy as np
import pytest
import torch

from jbuzz.categories import category_type
from jbuzz.data import board_row, clean_text, parse_value, process, split_by_episode
from jbuzz.grader import gold_variants, match, normalize
from jbuzz.metrics import auroc, coryat, ece, optimal_threshold, tune_threshold
from jbuzz.buzz import buzz_loss


# ---------------- grader
@pytest.mark.parametrize("pred,gold", [
    ("What is Albany?", "Albany"),
    ("Albany", "albany"),
    ("the Nile", "Nile"),
    ("Nile River", "the Nile River"),
    ("Hemingway", "(Ernest) Hemingway"),
    ("Ernest Hemingway", "(Ernest) Hemingway"),
    ("My Fair Lady", "Pygmalion (or My Fair Lady)"),
    ("Tchaikovski", "Tchaikovsky"),
    ("9", "nine"),
    ("O'Neill", "Eugene O'Neill (accept: O'Neill)"),
    ("Who is Beyoncé?", "Beyonce"),
    ("AT&T", "AT and T"),
])
def test_grader_accepts(pred, gold):
    assert match(pred, gold)[0], (pred, gold, gold_variants(gold))


@pytest.mark.parametrize("pred,gold", [
    ("Austria", "Australia"),
    ("Mars", "Venus"),
    ("John Adams", "John Quincy Adams"),
    ("PASS", "Albany"),
    ("", "Albany"),
])
def test_grader_rejects(pred, gold):
    assert not match(pred, gold)[0]


def test_pass_kind():
    assert match("PASS", "Albany") == (False, "pass")


def test_surname_rule_optional():
    assert not match("Washington", "George Washington")[0]
    assert match("Washington", "George Washington", allow_surname=True)[0]


def test_normalize_keeps_titles_starting_with_wh_words():
    assert normalize("Where the Wild Things Are") == "where wild things are"


# ---------------- data
def test_board_row_and_daily_doubles():
    assert board_row("Jeopardy!", 200, "1995-01-01") == 2
    assert board_row("Jeopardy!", 200, "2005-01-01") == 1
    assert board_row("Double Jeopardy!", 2000, "2005-01-01") == 5
    assert board_row("Double Jeopardy!", 1000, "1995-01-01") == 5
    assert board_row("Double Jeopardy!", 1237, "2005-01-01") is None  # wager
    assert board_row("Jeopardy!", 3000, "2005-01-01") is None


def test_parse_and_clean():
    assert parse_value("$1,200") == 1200
    assert parse_value("None") is None
    assert clean_text("'He wrote &quot;Hamlet&quot;'") == 'He wrote "Hamlet"'


def test_process_filters():
    raw = [
        {"show_number": "1", "air_date": "2005-01-01", "round": "Jeopardy!", "category": "SCIENCE",
         "value": "$400", "question": "'Red planet'", "answer": "Mars"},
        {"show_number": "1", "air_date": "2005-01-01", "round": "Jeopardy!", "category": "ART",
         "value": "$400", "question": "'<a href=\"x.jpg\">This</a> painting'", "answer": "Mona Lisa"},
        {"show_number": "1", "air_date": "2005-01-01", "round": "Final Jeopardy!", "category": "X",
         "value": None, "question": "'q'", "answer": "a"},
        {"show_number": "1", "air_date": "2005-01-01", "round": "Double Jeopardy!", "category": "X",
         "value": "$1,537", "question": "'q'", "answer": "a"},
    ]
    main, final, stats = process(raw)
    assert len(main) == 1 and main[0]["value"] == 2 and len(final) == 1
    assert stats["dropped_media"] == 1 and stats["dropped_daily_double_or_bad_value"] == 1


def test_episode_split_has_no_leakage():
    clues = [{"show_number": str(s), "x": k} for s in range(100) for k in range(5)]
    sp = split_by_episode(clues, seed=0)
    shows = {k: {c["show_number"] for c in v} for k, v in sp.items()}
    assert not (shows["train"] & shows["dev"]) and not (shows["train"] & shows["test"]) and not (shows["dev"] & shows["test"])
    assert sum(len(v) for v in sp.values()) == len(clues)


def test_category_types():
    assert category_type('"B" WORDS') == "wordplay"
    assert category_type("WORLD CAPITALS") == "geography"
    assert category_type("COOKING") != "history"  # KING must match at word start only


# ---------------- metrics
def test_coryat():
    buzz, c, v = [1, 1, 0], [1, 0, 1], [1, 2, 5]
    assert coryat(buzz, c, v, lam=1, dollars=False) == pytest.approx((1 - 2) / 3)
    assert coryat(buzz, c, v, lam=2, dollars=False) == pytest.approx((1 - 4) / 3)
    assert coryat([0, 0, 0], c, v) == 0


def test_optimal_threshold():
    assert optimal_threshold(1.0) == 0.5
    assert optimal_threshold(3.0) == 0.75


def test_auroc_ece():
    assert auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert auroc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert auroc([0.5, 0.5], [1, 0]) == 0.5
    assert ece([1.0, 0.0], [1, 0]) == 0.0


def test_tune_threshold():
    conf = np.array([0.9, 0.8, 0.3, 0.2])
    c = np.array([1, 1, 0, 0])
    v = np.ones(4)
    thr = tune_threshold(conf, c, v)
    assert ((conf > thr) == c.astype(bool)).all()
    # all wrong -> never buzz
    assert tune_threshold(conf, np.zeros(4), v) == float("inf")


# ---------------- buzz loss
def test_expected_score_loss_is_negative_winnings():
    logit = torch.tensor([10.0, 10.0, -10.0])  # buzz, buzz, pass
    c = torch.tensor([1.0, 0.0, 1.0])
    v = torch.tensor([1.0, 2.0, 5.0])
    lam = torch.ones(3)
    loss = buzz_loss(logit, c, v, "expected_score", lam)
    assert loss.item() == pytest.approx(-(1 - 2) / 8, abs=1e-3)


def test_expected_score_gradient_direction():
    logit = torch.zeros(2, requires_grad=True)
    loss = buzz_loss(logit, torch.tensor([1.0, 0.0]), torch.ones(2), "expected_score", torch.ones(2))
    loss.backward()
    assert logit.grad[0] < 0 < logit.grad[1]  # push buzz up on correct, down on wrong


def test_grader_rejects_short_near_words():
    assert not match("Iran", "Iraq")[0]  # short answers need exact match
    assert not match("Austrian", "Australian")[0]


def test_garbage_is_wrong_not_pass():
    assert match("::::::", "Albany") == (False, "none")
    assert match("   ", "Albany") == (False, "pass")


# Real confident "wrong" answers from the first Colab run that a human would mark right.
@pytest.mark.parametrize("pred,gold", [
    ("Northwestern", "Northwestern University"),
    ("Jonathan Swift", "Swift"),
    ("Plymouth", "Plymouth Colony"),
    ("Star Wars", "the Star Wars series"),
    ("grafting", "to graft"),
    ("a golden parachute", "golden"),
    ("soldiers", "a soldier"),
    ("glasses", "glass"),
])
def test_grader_accepts_partial_answers(pred, gold):
    assert match(pred, gold)[0], (pred, gold)


@pytest.mark.parametrize("pred,gold", [
    ("Marco Polo", "Sinbad"),
    ("Leaves of Grass", '"Song of Myself"'),
    ("John Adams", "John Quincy Adams"),
    ("University", "Northwestern University"),
    ("tobacco", "Meerschaum"),
])
def test_grader_partial_rule_still_rejects(pred, gold):
    assert not match(pred, gold)[0], (pred, gold)
