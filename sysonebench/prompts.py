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


# ---------------------------------------------------------------------------
# Questions-first ("qfirst") format, for many questions about one state at low latency.
#
#   [chat start + system + "QUESTIONS: Q1 ... Qn" + "STATE:"]  <- fixed per question set: computed once, cached
#   [the state + end of user turn + start of assistant turn]    <- once per call
#   ["Q3:"] -> " C"                                             <- one short row per question, all in one batch
#
# Each piece is tokenised on its own and the ids concatenated, so training and serving build the
# same ids by construction.
# ---------------------------------------------------------------------------

QFIRST_SYSTEM = ("You are a decision function. Read the QUESTIONS, then the STATE. When asked for one "
                 "question, reply with only that question's answer token.")
QFIRST_MAX_OPTIONS = len(LETTERS)
_MARK = "\u2063STATE_GOES_HERE\u2063"


def qfirst_fits(q) -> bool:
    return q.type == "noul" or len(q.options or []) <= QFIRST_MAX_OPTIONS


def qfirst_block(questions: list) -> str:
    lines = ["QUESTIONS:"]
    for i, q in enumerate(questions, 1):
        lines.append(f"Q{i}: {q.instructions}")
        if q.type == "noul":
            lines.append("   Answer: Yes or No")
        else:
            kind = "Levels (lowest to highest)" if q.type == "score" else "Options"
            lines.append(f"   {kind}: " + "  ".join(f"{LETTERS[j]}. {o}" for j, o in enumerate(q.options)))
    return "\n".join(lines) + "\n\nSTATE:\n"


def qfirst_answers(q) -> list[str]:
    """Answer strings in outcome order. The suffix "Q3:" ends in a space-less colon and the answer
    follows without a space, so each answer is a single token in byte-level tokenizers."""
    return ["No", "Yes"] if q.type == "noul" else [LETTERS[j] for j in range(len(q.options))]


def _qfirst_template(tok) -> tuple[str, str]:
    """(text before the questions block, text after the state) for this tokenizer's chat format."""
    if getattr(tok, "chat_template", None):
        msgs = [{"role": "system", "content": QFIRST_SYSTEM}, {"role": "user", "content": _MARK}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        head, tail = text.split(_MARK)
        return head, tail
    return f"{QFIRST_SYSTEM}\n\n", "\n\n"


def qfirst_parts(tok, questions: list, state) -> tuple[list[int], list[int], list[list[int]]]:
    """(prefix ids, state ids, one suffix per question). Prompt for question i = prefix + state + suffix[i]."""
    head, tail = _qfirst_template(tok)
    ids = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    prefix = ids(head + qfirst_block(questions))
    state_ids = ids(render_state(state) + tail)
    suffixes = [ids(f"Q{i}:") for i in range(1, len(questions) + 1)]
    return prefix, state_ids, suffixes


def qfirst_answer_ids(tok, q) -> list[int]:
    """One token id per outcome. Raises if an answer is not a single token (letters and Yes/No are
    in the Qwen tokenizers OS1 uses)."""
    out = []
    for a in qfirst_answers(q):
        t = tok(a, add_special_tokens=False)["input_ids"]
        if len(t) != 1:
            raise ValueError(f"answer {a!r} is {len(t)} tokens; the questions-first readout needs one")
        out.append(t[0])
    return out


def qfirst_state_ids(tok, state) -> list[int]:
    """The per-call part: the state and the end of the user turn (see qfirst_parts)."""
    _, tail = _qfirst_template(tok)
    return tok(render_state(state) + tail, add_special_tokens=False)["input_ids"]
