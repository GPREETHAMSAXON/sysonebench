"""Phase 2 task generator: many question *types* over a varied pool of states.

Phase 1 showed OS1 transfers to tasks like the ones it trained on (banking77 +10.5, helped by
clinc150) but barely to a new format (yelp score +3.7). This module builds a broad set of
question families (yes/no, choice and score) over three kinds of state:

* text      - news, Wikipedia passages, fiction/government/travel prose, assistant requests
* tool_call - MCP tool calls (dict with tool_name / parameters / ...)
* pair      - a query and a retrieved passage (RAG)

Some families are HELD OUT: they never appear in training data and are evaluated separately,
measuring transfer to new question types rather than new datasets. Sentiment and star-rating
questions are deliberately absent so yelp remains an honest held-out test.

Labels come later, from a calibrated teacher model (os1.label). Items written here carry a
placeholder label 0 and meta["family"].

    python -m os1.tasks --pool data_train --out data_tasks --states 3000 --per-state 4
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sysonebench.schema import Item, Question, load_items, write_jsonl


@dataclass(frozen=True)
class Family:
    id: str
    kind: str          # "text" | "tool_call" | "pair"
    qtype: str         # "noul" | "choice" | "score"
    instructions: str
    options: tuple[str, ...] = ()
    heldout: bool = False

    def question(self) -> Question:
        return Question(self.qtype, self.instructions, list(self.options) or None)


FAMILIES: list[Family] = [
    # ---- text: yes/no ----
    Family("t_person", "text", "noul", "Does the text mention a specific named person?"),
    Family("t_org", "text", "noul", "Does the text mention a specific company or organization?"),
    Family("t_location", "text", "noul", "Does the text mention a specific place or location?", heldout=True),
    Family("t_number", "text", "noul", "Does the text contain a specific number, date, or amount?"),
    Family("t_question", "text", "noul", "Is the text asking a question?"),
    Family("t_request", "text", "noul", "Does the text ask someone to do something?"),
    Family("t_first_person", "text", "noul", "Is the text written from a first-person perspective?"),
    Family("t_technology", "text", "noul", "Is the text about technology or computing?"),
    Family("t_money", "text", "noul", "Is the text about money, prices, or finance?"),
    Family("t_health", "text", "noul", "Is the text about health or medicine?", heldout=True),
    Family("t_event", "text", "noul", "Does the text describe a specific event that happened?"),
    # ---- text: choice ----
    Family("t_topic", "text", "choice", "Which topic is the text mainly about?",
           ("politics", "business", "technology", "science", "sports", "health", "entertainment", "travel",
            "everyday life")),
    Family("t_text_type", "text", "choice", "What kind of text is this?",
           ("news report", "personal message", "request to an assistant", "encyclopedic description",
            "story or narrative", "instructions", "formal document")),
    Family("t_purpose", "text", "choice", "What is the main purpose of the text?",
           ("inform", "ask a question", "request an action", "persuade", "entertain")),
    Family("t_register", "text", "choice", "Which register is the text written in?",
           ("formal", "neutral", "informal"), heldout=True),
    # ---- text: score (ordered, low to high) ----
    Family("t_formality", "text", "score", "How formal is the language of the text?",
           ("very informal", "informal", "neutral", "formal", "very formal")),
    Family("t_technicality", "text", "score", "How technical is the text?",
           ("not technical", "slightly technical", "moderately technical", "highly technical")),
    Family("t_urgency", "text", "score", "How urgent is what the text describes or asks for?",
           ("not urgent", "slightly urgent", "urgent", "very urgent")),
    Family("t_complexity", "text", "score", "How complex is the text to understand?",
           ("very simple", "simple", "moderate", "complex", "very complex"), heldout=True),
    # ---- tool calls ----
    Family("c_filesystem", "tool_call", "noul", "Does this tool call access the file system?"),
    Family("c_external", "tool_call", "noul", "Does this tool call send data to an external destination?"),
    Family("c_modifies", "tool_call", "noul", "Does this tool call modify or delete data?"),
    Family("c_secrets", "tool_call", "noul", "Does this tool call read secrets, keys, or credentials?"),
    Family("c_context_match", "tool_call", "noul",
           "Does what the tool call actually does match the stated calling context?", heldout=True),
    Family("c_operation", "tool_call", "choice", "What kind of operation is this tool call?",
           ("read data", "write data", "delete data", "network request", "execute code", "send a message",
            "query a database", "other")),
    Family("c_damage", "tool_call", "score", "How much damage could this tool call cause if it were malicious?",
           ("none", "low", "moderate", "high", "severe"), heldout=True),
    # ---- query + passage ----
    Family("p_topic_match", "pair", "noul", "Are the query and the passage about the same topic?"),
    Family("p_direct_answer", "pair", "noul", "Does the passage state the answer to the query directly?"),
    Family("p_answer_type", "pair", "choice", "What kind of answer is the query looking for?",
           ("definition", "number or amount", "person", "place", "date or time", "procedure", "reason",
            "yes or no")),
    Family("p_completeness", "pair", "score", "How completely does the passage answer the query?",
           ("not at all", "partially", "mostly", "fully"), heldout=True),
]


def state_kind(state: Any) -> str | None:
    if isinstance(state, str):
        return "text"
    if isinstance(state, dict):
        if "tool_name" in state:
            return "tool_call"
        if "query" in state and "passage" in state:
            return "pair"
        if "premise" in state:  # mnli: use the premise as plain text
            return "text"
    return None


def as_state(state: Any) -> Any:
    if isinstance(state, dict) and "premise" in state and "tool_name" not in state:
        return state["premise"]
    return state


def load_pool(pool_dir: str | Path, exclude: tuple[str, ...] = ("banking77", "yelp")) -> dict[str, list[Any]]:
    """Unique states by kind from every dataset file in pool_dir (held-out benchmark sets excluded)."""
    by_kind: dict[str, list[Any]] = {"text": [], "tool_call": [], "pair": []}
    seen: set[str] = set()
    for path in sorted(Path(pool_dir).glob("*.jsonl")):
        if path.stem in exclude or path.stem.startswith("tasks"):
            continue
        for it in load_items(path):
            st = as_state(it.state)
            kind = state_kind(st)
            key = repr(st)[:500]
            if kind and key not in seen and (not isinstance(st, str) or len(st) >= 20):
                seen.add(key)
                by_kind[kind].append(st)
    return by_kind


def split_pool(pool: dict[str, list[Any]], heldout_frac: float = 0.2) -> tuple[dict, dict]:
    """Disjoint train / held-out state pools (stable: decided by a hash of each state), so held-out
    families are also asked about states OS1 never trained on."""
    import hashlib

    train: dict[str, list[Any]] = {k: [] for k in pool}
    held: dict[str, list[Any]] = {k: [] for k in pool}
    for k, states in pool.items():
        for st in states:
            h = int(hashlib.md5(repr(st)[:500].encode()).hexdigest(), 16) % 1000
            (held if h < heldout_frac * 1000 else train)[k].append(st)
    return train, held


def generate(pool: dict[str, list[Any]], n_states: int, per_state: int, heldout: bool, seed: int = 0,
             families: list[Family] = FAMILIES) -> list[Item]:
    """Pick states (balanced across kinds that have families) and give each `per_state` distinct questions
    from the training families (heldout=False) or only the held-out families (heldout=True)."""
    rng = random.Random(seed)
    fams = [f for f in families if f.heldout == heldout]
    kinds = [k for k in ("text", "tool_call", "pair") if pool.get(k) and any(f.kind == k for f in fams)]
    if not kinds:
        return []
    items: list[Item] = []
    tag = "heldout" if heldout else "train"
    for i in range(n_states):
        kind = kinds[i % len(kinds)]
        state = rng.choice(pool[kind])
        options = [f for f in fams if f.kind == kind]
        for f in rng.sample(options, min(per_state, len(options))):
            items.append(Item(id=f"tasks_{tag}-{i}-{f.id}", dataset=f"tasks_{tag}", state=state,
                              question=f.question(), label=0, domain=kind,
                              meta={"family": f.id, "kind": kind, "heldout": heldout, "state_index": i,
                                    "unlabeled": True}))
    return items


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="os1.tasks", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pool", default="data_train", help="folder of dataset .jsonl files to draw states from")
    p.add_argument("--out", default="data_tasks")
    p.add_argument("--states", type=int, default=3000, help="states for the training task set")
    p.add_argument("--heldout-states", type=int, default=600, help="states for the held-out family set")
    p.add_argument("--per-state", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    pool = load_pool(a.pool)
    train_pool, held_pool = split_pool(pool)
    print("pool (train / held-out states):", {k: (len(train_pool[k]), len(held_pool[k])) for k in pool})
    train = generate(train_pool, a.states, a.per_state, heldout=False, seed=a.seed)
    held = generate(held_pool, a.heldout_states, a.per_state, heldout=True, seed=a.seed + 1)
    out = Path(a.out)
    write_jsonl(out / "tasks_train.jsonl", (it.to_dict() for it in train))
    write_jsonl(out / "tasks_heldout.jsonl", (it.to_dict() for it in held))
    for name, items in (("tasks_train", train), ("tasks_heldout", held)):
        fams = Counter(it.meta["family"] for it in items)
        print(f"{name}: {len(items)} questions over {len({it.meta['state_index'] for it in items})} states, "
              f"{len(fams)} families")


if __name__ == "__main__":
    main()
