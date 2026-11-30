"""Runtime calibration layer: fit once from labelled predictions, apply at answer time.

Phase 0 showed what each question type needs:
* up to 10 options: vector scaling (a shared scale + one bias per answer; Platt for yes/no),
  which removed answer bias and added up to 11 accuracy points;
* more options: label-free prior correction + temperature.

On top of the calibrated probability, an act/escalate threshold is fitted per question so
that, among answers the software acts on automatically, the error rate stays near a target
alpha. It is chosen by fixed-sequence testing from the most confident answers downward, using
the (errors + 1) / (accepted + 1) bound (checked once about 1/alpha answers are accepted), and
stops at the first threshold that breaks it. This
is a finite-sample-corrected estimate, not a strict guarantee: it holds approximately when new
questions look like the calibration data.

A calibration file maps a question definition (type + instructions + options) to its
calibrator, so a server applies it to any request that asks that same question.

    sysonebench fit-calibration "results/os1-*.jsonl" --data data --alpha 0.05 --out calib/os1-v0.json
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from sysonebench import metrics as M
from sysonebench.calibrate import (
    VECTOR_MAX_K,
    _logp,
    _softmax,
    apply_temperature,
    fit_temperature,
    fit_vector_params,
)
from sysonebench.schema import Item, Prediction, Question, load_items, read_jsonl

EPS = 1e-12


def question_key(q: Question) -> str:
    """Stable id for a question definition: same type, wording and options -> same key."""
    blob = json.dumps([q.type, q.instructions.strip(), q.options or []], ensure_ascii=False)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


@dataclass
class Calibrator:
    method: str                      # "vector" | "prior+temp" | "identity"
    k: int
    a: float = 1.0                   # vector: scale on log p
    b: list[float] = field(default_factory=list)          # vector: per-answer bias
    log_prior: list[float] = field(default_factory=list)  # prior+temp: subtracted from log p
    T: float = 1.0                   # prior+temp: temperature

    def apply(self, probs: list[float] | np.ndarray) -> list[float]:
        p = np.asarray(probs, dtype=float).reshape(1, -1)
        if p.shape[1] != self.k:
            raise ValueError(f"calibrator expects {self.k} outcomes, got {p.shape[1]}")
        if self.method == "vector":
            q = _softmax(self.a * _logp(p) + np.asarray(self.b))
        elif self.method == "prior+temp":
            q = apply_temperature(_softmax(_logp(p) - np.asarray(self.log_prior)), self.T)
        else:
            q = p / p.sum()
        return q[0].tolist()


def fit_calibrator(probs: np.ndarray, labels: np.ndarray) -> Calibrator:
    k = probs.shape[1]
    if k <= VECTOR_MAX_K:
        a, b = fit_vector_params(probs, labels)
        return Calibrator("vector", k, a=float(a), b=[float(x) for x in b])
    log_prior = np.log(np.clip(probs.mean(axis=0), EPS, 1.0))
    T = fit_temperature(_softmax(_logp(probs) - log_prior), labels)
    return Calibrator("prior+temp", k, log_prior=[float(x) for x in log_prior], T=float(T))


def conformal_threshold(conf: np.ndarray, correct: np.ndarray, alpha: float,
                        min_accept: int | None = None) -> tuple[float | None, float, float]:
    """Lowest confidence threshold whose accepted answers keep (errors+1)/(accepted+1) <= alpha.

    Fixed-sequence: walk from the most confident answer down and stop at the first violation.
    The +1 correction means even zero errors need about 1/alpha accepted answers before the
    bound can pass, so checking starts once ``min_accept`` (default ceil(1/alpha)) answers are in.
    Returns (threshold or None if nothing qualifies, coverage, error rate among accepted).
    """
    import math as _math

    if min_accept is None:
        min_accept = _math.ceil(1 / alpha)
    order = np.argsort(-conf, kind="stable")
    c, ok = conf[order], correct[order]
    n = len(c)
    best_i, errors, i = -1, 0, 0
    while i < n:
        j = i
        while j < n and c[j] == c[i]:  # accept ties together
            errors += int(not ok[j])
            j += 1
        if j >= min_accept:
            if (errors + 1) / (j + 1) > alpha:
                break
            best_i = j - 1
        i = j
    if best_i < 0:
        return None, 0.0, float("nan")
    acc_n = best_i + 1
    return float(c[best_i]), acc_n / n, float(1 - ok[:acc_n].mean())


@dataclass
class Entry:
    key: str
    dataset: str
    question: dict[str, Any]
    calibrator: Calibrator
    alpha: float
    threshold: float | None
    coverage: float
    error_at_threshold: float
    n: int
    ece_before: float
    ece_after: float


class CalibrationSet:
    def __init__(self, model: str, entries: dict[str, Entry] | None = None) -> None:
        self.model = model
        self.entries = entries or {}

    def lookup(self, q: Question) -> Entry | None:
        return self.entries.get(question_key(q))

    def apply(self, q: Question, probs: list[float]) -> tuple[list[float], float, bool | None]:
        """Returns (calibrated probs, p_correct of the top answer, act). act is None when this
        question has no calibration (the caller decides), else whether to act automatically."""
        e = self.lookup(q)
        if e is None:
            return list(probs), float(max(probs)), None
        cal = e.calibrator.apply(probs)
        top = float(max(cal))
        return cal, top, (e.threshold is not None and top >= e.threshold)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = {"model": self.model, "entries": {k: {**asdict(e)} for k, e in self.entries.items()}}
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationSet":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        entries = {}
        for k, e in data["entries"].items():
            e = dict(e)
            e["calibrator"] = Calibrator(**e["calibrator"])
            entries[k] = Entry(**e)
        return cls(data["model"], entries)


def fit_calibration_set(pred_paths: list[str | Path], data_dir: str | Path, alpha: float = 0.05,
                        min_items: int = 50) -> CalibrationSet:
    """Fit one calibrator + threshold per question definition from saved predictions (run 0)."""
    preds: dict[str, Prediction] = {}
    models = set()
    for path in pred_paths:
        for d in read_jsonl(path):
            p = Prediction.from_dict(d)
            if p.run == 0 and p.ok:
                preds[f"{p.dataset}\x00{p.item_id}"] = p
                models.add(f"{p.backend}:{p.model}")
    if len(models) != 1:
        raise ValueError(f"give predictions from exactly one model, found {sorted(models)}")

    items: dict[str, Item] = {}
    for ds in {p.dataset for p in preds.values()}:
        f = Path(data_dir) / f"{ds}.jsonl"
        if f.exists():
            items.update({f"{ds}\x00{it.id}": it for it in load_items(f)})

    groups: dict[str, list[tuple[Prediction, Item]]] = defaultdict(list)
    for key, p in preds.items():
        it = items.get(key)
        if it is not None:
            groups[question_key(it.question)].append((p, it))

    cs = CalibrationSet(models.pop())
    for qkey, pairs in groups.items():
        if len(pairs) < min_items:
            continue
        probs = np.array([p.probs for p, _ in pairs], dtype=float)
        labels = np.array([p.label for p, _ in pairs])
        cal = fit_calibrator(probs, labels)
        cprobs = np.array([cal.apply(row) for row in probs])
        conf, correct = cprobs.max(axis=1), (cprobs.argmax(axis=1) == labels).astype(int)
        thr, cov, err = conformal_threshold(conf, correct, alpha)
        q = pairs[0][1].question
        cs.entries[qkey] = Entry(
            key=qkey, dataset=pairs[0][1].dataset, question=asdict(q), calibrator=cal, alpha=alpha,
            threshold=thr, coverage=cov, error_at_threshold=err, n=len(pairs),
            ece_before=M.ece(probs.max(axis=1), (probs.argmax(axis=1) == labels).astype(int)),
            ece_after=M.ece(conf, correct),
        )
    return cs


def to_markdown(cs: CalibrationSet) -> str:
    lines = [f"Calibration for {cs.model} (fitted on all items; use `sysonebench calibrate` for held-out estimates)\n",
             "| Dataset | Type | k | Method | n | ECE before | ECE after | Act threshold | Auto-act coverage | Error when acting |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for e in sorted(cs.entries.values(), key=lambda e: e.dataset):
        thr = "none (always escalate)" if e.threshold is None else f"{e.threshold:.3f}"
        err = "–" if e.threshold is None else f"{e.error_at_threshold:.3f}"
        lines.append(f"| {e.dataset} | {e.question['type']} | {e.calibrator.k} | {e.calibrator.method} | {e.n} "
                     f"| {e.ece_before:.3f} | {e.ece_after:.3f} | {thr} | {e.coverage:.1%} | {err} |")
    return "\n".join(lines) + f"\n\nTarget error when acting automatically: alpha = {next(iter(cs.entries.values())).alpha if cs.entries else '–'}.\n"
