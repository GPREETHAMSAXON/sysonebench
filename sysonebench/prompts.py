"""One prompt format for every LLM baseline, so comparisons stay fair."""

from __future__ import annotations

import json
import string

from .schema import Item

LETTERS = string.ascii_uppercase  # A..Z

SYSTEM = (
    "You are a decision function. Read the STATE, answer the QUESTION, and reply "
    "with only the answer token, nothing else."
)


def render_state(state: str | dict) -> str:
    if isinstance(state, str):
        return state
    return json.dumps(state, ensure_ascii=False, indent=2)


def letter_prompt(item: Item) -> tuple[str, list[str]]:
    """Prompt whose answer is a single token: a letter, or Yes/No.

    Returns (user_prompt, answer_tokens) where answer_tokens[i] is the token for outcome i.
    """
    q = item.question
    head = f"STATE:\n{render_state(item.state)}\n\nQUESTION: {q.instructions}\n"
    if q.type == "noul":
        return head + "\nAnswer with Yes or No.", ["No", "Yes"]
    opts = q.options or []
    if len(opts) > len(LETTERS):
        raise ValueError(f"{len(opts)} options exceed the {len(LETTERS)}-letter prompt format")
    kind = "levels (lowest to highest)" if q.type == "score" else "options"
    lines = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts))
    letters = list(LETTERS[: len(opts)])
    return head + f"\n{kind.capitalize()}:\n{lines}\n\nAnswer with the letter only.", letters


def text_prompt(item: Item) -> tuple[str, list[str]]:
    """Prompt whose answer is the option text itself; works for any number of options."""
    q = item.question
    head = f"STATE:\n{render_state(item.state)}\n\nQUESTION: {q.instructions}\n"
    if q.type == "noul":
        return head + "\nAnswer with Yes or No.", ["No", "Yes"]
    opts = q.options or []
    kind = "levels (lowest to highest)" if q.type == "score" else "options"
    lines = "\n".join(f"- {o}" for o in opts)
    return head + f"\n{kind.capitalize()}:\n{lines}\n\nAnswer with the exact text of one option.", list(opts)


def readout_prompt(item: Item, readout: str = "text") -> tuple[str, list[str]]:
    """The prompt for a model's readout. "letters": answers are single tokens (A, B, ... or Yes/No), so a
    question needs no option continuations at all: the fast path (one pass over the question's own tokens).
    It covers up to 26 options; more options, or readout "text", use the option-text prompt."""
    n = len(item.question.options or ["No", "Yes"])
    if readout == "letters" and n <= len(LETTERS):
        return letter_prompt(item)
    return text_prompt(item)
