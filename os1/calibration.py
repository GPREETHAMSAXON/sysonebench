"""Runtime calibration layer: fit once from labelled predictions, apply at answer time.

Phase 0 showed what each question type needs:
* up to 10 options: vector scaling (a shared scale + one bias per answer; Platt for yes/no),
  which removed answer bias and added up to 11 accuracy points;
* more options: label-free prior correction + temperature.

The calibration method is chosen per question by cross-fitted NLL, with "identity" allowed:
a model trained with a proper scoring rule may already be calibrated.

On top of the calibrated probability, an act/escalate threshold is fitted per question with
Learn-then-Test (Bonferroni over a coverage grid, Clopper-Pearson bound): with
probability >= 1 - delta (default 0.9), the error rate among auto-acted answers is <= alpha,
for new questions that look like the calibration data.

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
    method: str                      # "vector" | "temp" | "prior+temp" | "identity"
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
        elif self.method == "temp":
            q = apply_temperature(p, self.T)
        else:
            q = p / p.sum()
        return q[0].tolist()


def _fit_method(method: str, probs: np.ndarray, labels: np.ndarray) -> Calibrator:
    k = probs.shape[1]
    if method == "vector":
        a, b = fit_vector_params(probs, labels)
        return Calibrator("vector", k, a=float(a), b=[float(x) for x in b])
    if method == "temp":
        return Calibrator("temp", k, T=float(fit_temperature(probs, labels)))
    if method == "prior+temp":
        log_prior = np.log(np.clip(probs.mean(axis=0), EPS, 1.0))
        T = fit_temperature(_softmax(_logp(probs) - log_prior), labels)
        return Calibrator("prior+temp", k, log_prior=[float(x) for x in log_prior], T=float(T))
    return Calibrator("identity", k)


def _nll_of(cal: Calibrator, probs: np.ndarray, labels: np.ndarray) -> float:
    q = np.array([cal.apply(row) for row in probs])
    return float(-np.mean(np.log(np.clip(q[np.arange(len(labels)), labels], EPS, 1.0))))


def fit_calibrator(probs: np.ndarray, labels: np.ndarray, seed: int = 0) -> Calibrator:
    """Pick the method with the lowest 2-fold cross-fitted NLL among identity, temp, vector
    (up to VECTOR_MAX_K options) and prior+temp, then refit it on all items.

    "identity" is a candidate on purpose: a model trained with a proper scoring rule may already
    be calibrated, and a forced correction can make it worse (seen on OS1 v0's clinc150)."""
    k = probs.shape[1]
    methods = ["identity", "temp", "prior+temp"] + (["vector"] if k <= VECTOR_MAX_K else [])
    perm = np.random.default_rng(seed).permutation(len(labels))
    halves = (perm[: len(perm) // 2], perm[len(perm) // 2 :])
    best, best_nll = "identity", float("inf")
    for m in methods:
        nll = 0.0
        for fit_idx, test_idx in (halves, halves[::-1]):
            cal = _fit_method(m, probs[fit_idx], labels[fit_idx])
            nll += _nll_of(cal, probs[test_idx], labels[test_idx]) * len(test_idx)
        nll /= len(labels)
        if nll < best_nll - 1e-9:
            best, best_nll = m, nll
    return _fit_method(best, probs, labels)


def binom_ucb(errors: int, n: int, delta: float) -> float:
    """Clopper-Pearson upper confidence bound on an error rate: the largest p with
    P(Binomial(n, p) <= errors) >= delta. Bisection on the exact binomial CDF (no scipy)."""
    import math as _math

    if n == 0:
        return 1.0
    if errors >= n:
        return 1.0

    def cdf(p: float) -> float:
        if p <= 0:
            return 1.0
        if p >= 1:
            return 0.0
        lp, lq = _math.log(p), _math.log1p(-p)
        terms = [_math.lgamma(n + 1) - _math.lgamma(i + 1) - _math.lgamma(n - i + 1) + i * lp + (n - i) * lq
                 for i in range(errors + 1)]
        m = max(terms)
        return _math.exp(m) * sum(_math.exp(t - m) for t in terms)

    lo, hi = errors / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if cdf(mid) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def conformal_threshold(conf: np.ndarray, correct: np.ndarray, alpha: float, delta: float = 0.1,
                        step: float = 0.05) -> tuple[float | None, float, float]:
    """Act threshold with a statistical guarantee (Learn-then-Test with a Bonferroni correction).

    Candidate thresholds sit on a coarse grid of coverage levels (5%, 10%, ... 100% of answers,
    most confident first). Every candidate is tested at level delta / (number of candidates): it
    passes if the Clopper-Pearson upper bound on the error rate of the answers it would act on is
    <= alpha. The largest passing coverage is chosen. With probability >= 1 - delta, the error
    among auto-acted answers is <= alpha, for new questions that look like the calibration data.
    Unlike stopping at the first failure, a few confidently-wrong items at the very top (a small
    first grid point) do not block a larger, well-supported coverage.
    Returns (threshold or None, coverage, observed error among accepted).
    """
    n = len(conf)
    order = np.argsort(-conf, kind="stable")
    c, ok = conf[order], correct[order]
    grid = np.arange(step, 1.0 + 1e-9, step)
    level = delta / len(grid)
    best: tuple[float, int] | None = None
    for cov in grid:
        m = max(1, int(np.ceil(cov * n)))
        thr = c[m - 1]
        m = int(np.sum(c >= thr))  # ties at the threshold are accepted together
        errors = int(m - ok[:m].sum())
        if binom_ucb(errors, m, level) <= alpha and (best is None or m > best[1]):
            best = (float(thr), m)
    if best is None:
        return None, 0.0, float("nan")
    thr, m = best
    return thr, m / n, float(1 - ok[:m].mean())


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
    heldout_coverage: float = float("nan")  # threshold fitted on one half, measured on the other
    heldout_error: float = float("nan")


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


def heldout_estimate(probs: np.ndarray, labels: np.ndarray, alpha: float, seed: int = 0) -> tuple[float, float]:
    """Honest estimate: fit calibrator + threshold on one half, measure coverage and error on the
    other half, both ways. Returns (coverage, error among acted answers); error is nan if nothing acted."""
    perm = np.random.default_rng(seed).permutation(len(labels))
    halves = (perm[: len(perm) // 2], perm[len(perm) // 2 :])
    acted, wrong, total = 0, 0, 0
    for fit_idx, test_idx in (halves, halves[::-1]):
        cal = fit_calibrator(probs[fit_idx], labels[fit_idx])
        fp = np.array([cal.apply(r) for r in probs[fit_idx]])
        thr, _, _ = conformal_threshold(fp.max(axis=1), (fp.argmax(axis=1) == labels[fit_idx]).astype(int), alpha)
        tp = np.array([cal.apply(r) for r in probs[test_idx]])
        total += len(test_idx)
        if thr is None:
            continue
        sel = tp.max(axis=1) >= thr
        acted += int(sel.sum())
        wrong += int((tp.argmax(axis=1)[sel] != labels[test_idx][sel]).sum())
    return acted / max(total, 1), (wrong / acted if acted else float("nan"))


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
                models.add(p.model if p.model.startswith(f"{p.backend}:") else f"{p.backend}:{p.model}")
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
        h_cov, h_err = heldout_estimate(probs, labels, alpha)
        q = pairs[0][1].question
        cs.entries[qkey] = Entry(
            key=qkey, dataset=pairs[0][1].dataset, question=asdict(q), calibrator=cal, alpha=alpha,
            threshold=thr, coverage=cov, error_at_threshold=err, n=len(pairs),
            ece_before=M.ece(probs.max(axis=1), (probs.argmax(axis=1) == labels).astype(int)),
            ece_after=M.ece(conf, correct), heldout_coverage=h_cov, heldout_error=h_err,
        )
    return cs


def to_markdown(cs: CalibrationSet) -> str:
    alpha = next(iter(cs.entries.values())).alpha if cs.entries else float("nan")
    lines = [f"Calibration for {cs.model}\n",
             "| Dataset | Type | k | Method | n | ECE before | ECE after | Act threshold | Coverage (fit) "
             "| Error (fit) | Coverage (held-out) | Error (held-out) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for e in sorted(cs.entries.values(), key=lambda e: e.dataset):
        thr = "none (always escalate)" if e.threshold is None else f"{e.threshold:.3f}"
        err = "–" if e.threshold is None else f"{e.error_at_threshold:.3f}"
        h_err = "–" if e.heldout_error != e.heldout_error else f"{e.heldout_error:.3f}"
        lines.append(f"| {e.dataset} | {e.question['type']} | {e.calibrator.k} | {e.calibrator.method} | {e.n} "
                     f"| {e.ece_before:.3f} | {e.ece_after:.3f} | {thr} | {e.coverage:.1%} | {err} "
                     f"| {e.heldout_coverage:.1%} | {h_err} |")
    return "\n".join(lines) + (
        f"\n\nAct threshold: with 90% confidence, the error among auto-acted answers is <= alpha = {alpha} "
        "(Learn-then-Test: Clopper-Pearson bound, Bonferroni over a 5%-step coverage grid). 'Fit' columns use all items; "
        "'held-out' columns fit on one half and measure on the other, which is the honest estimate.\n")
