"""Prompt and target formats shared by training, generation and feature extraction.

The model is trained to output the bare answer ("Albany"), not the "What is ...?" phrasing:
the phrasing carries no information, and leaving it out makes token log-probabilities a cleaner
confidence signal. The grader strips "What is" anyway, so either works.
"""
from .data import DOLLARS_PER_UNIT

PASS_TOKEN = "PASS"


def format_prompt(rec, style="full"):
    """style="full": category + value + clue (default). style="no_meta": clue only (ablation iii)."""
    if style == "full":
        dollars = rec["value"] * DOLLARS_PER_UNIT
        return f"Category: {rec['category']}\nValue: ${dollars}\nClue: {rec['clue']}\nResponse:"
    if style == "no_meta":
        return f"Clue: {rec['clue']}\nResponse:"
    raise ValueError(f"unknown prompt style {style}")


def format_target(text):
    return " " + str(text).strip()
