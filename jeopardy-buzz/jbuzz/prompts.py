"""Prompt and target formats shared by training, generation and feature extraction.

The model is trained to output the bare answer ("Albany"), not the "What is ...?" phrasing:
the phrasing carries no information, and leaving it out makes token log-probabilities a cleaner
confidence signal. The grader strips "What is" anyway, so either works.
"""
from .data import DOLLARS_PER_UNIT

PASS_TOKEN = "PASS"

CONFIDENCE_QUESTION = (
    "Here is a Jeopardy! clue and a proposed response.\n"
    "Category: {category}\nClue: {clue}\nProposed response: {pred}\n\n"
    "How likely is it that the proposed response is correct? "
    "Reply with a single integer from 0 to 100 and nothing else."
)


def format_confidence_question(rec):
    return CONFIDENCE_QUESTION.format(category=rec["category"], clue=rec["clue"], pred=rec.get("pred") or "(no answer)")


def format_prompt(rec, style="full"):
    """style="full": category + value + clue (default). style="no_meta": clue only (ablation iii).
    style="confidence": the clue, the model's answer (rec["pred"]) and "how likely is it correct, 0-100?"."""
    if style == "full":
        dollars = rec["value"] * DOLLARS_PER_UNIT
        return f"Category: {rec['category']}\nValue: ${dollars}\nClue: {rec['clue']}\nResponse:"
    if style == "no_meta":
        return f"Clue: {rec['clue']}\nResponse:"
    if style == "confidence":
        return format_confidence_question(rec) + "\nConfidence:"
    raise ValueError(f"unknown prompt style {style}")


def format_target(text):
    return " " + str(text).strip()
