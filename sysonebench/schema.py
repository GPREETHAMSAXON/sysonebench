"""Typed question/answer schema shared by every dataset, backend and metric.

Conventions
-----------
* choice: ``options`` are the option names; ``label`` is the index of the right one.
* score:  ``options`` are ordered levels, lowest first; ``label`` is the level index.
* noul:   yes/no question; ``label`` is 1 for yes, 0 for no. Probabilities are
          stored as ``[p_no, p_yes]`` so every type shares the "list of probs" shape.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Literal

QType = Literal["choice", "score", "noul"]
QTYPES: tuple[str, ...] = ("choice", "score", "noul")


@dataclass
class Question:
    type: QType
    instructions: str
    options: list[str] | None = None

    def __post_init__(self) -> None:
        if self.type not in QTYPES:
            raise ValueError(f"unknown question type {self.type!r}")
        if self.type == "noul":
            if self.options:
                raise ValueError("noul questions take no options")
            self.options = None
        else:
            if not self.options or len(self.options) < 2:
                raise ValueError(f"{self.type} questions need at least 2 options")
            if len(set(self.options)) != len(self.options):
                raise ValueError("options must be unique")

    @property
    def n_outcomes(self) -> int:
        return 2 if self.type == "noul" else len(self.options or [])

    def outcome_names(self) -> list[str]:
        return ["no", "yes"] if self.type == "noul" else list(self.options or [])


@dataclass
class Item:
    id: str
    dataset: str
    state: str | dict[str, Any]
    question: Question
    label: int
    domain: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0 <= self.label < self.question.n_outcomes:
            raise ValueError(
                f"{self.id}: label {self.label} out of range for {self.question.n_outcomes} outcomes"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Item":
        d = dict(d)
        d["question"] = Question(**d["question"])
        return cls(**d)


@dataclass
class Prediction:
    item_id: str
    dataset: str
    qtype: QType
    label: int
    backend: str
    model: str
    run: int
    probs: list[float] | None
    latency_ms: float
    error: str | None = None
    approx: bool = False  # True when the backend could only estimate part of the distribution

    @property
    def ok(self) -> bool:
        return self.error is None and self.probs is not None

    @property
    def pred(self) -> int:
        assert self.probs is not None
        return max(range(len(self.probs)), key=self.probs.__getitem__)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Prediction":
        return cls(**d)


def normalize(probs: Iterable[float]) -> list[float]:
    """Clip negatives/NaNs and renormalize; uniform if everything is zero."""
    p = [0.0 if (x is None or math.isnan(x) or x < 0) else float(x) for x in probs]
    s = sum(p)
    if s <= 0:
        return [1.0 / len(p)] * len(p)
    return [x / s for x in p]


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]], append: bool = False) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "a" if append else "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_items(path: str | Path) -> list[Item]:
    return [Item.from_dict(d) for d in read_jsonl(path)]
