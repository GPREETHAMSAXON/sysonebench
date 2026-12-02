"""Post-hoc calibration on saved predictions (no model or GPU needed).

Three calibrators, all fitted on one half of the items and tested on the other
(2-fold cross-fitting, split by item-id hash), with z = log(p):

* temp       q = softmax(z / T)                       1 parameter. Fixes over/under-confidence;
                                                      never changes the argmax.
* prior+temp q = softmax((z - log mean_p) / T)        mean_p = the model's average predicted
                                                      distribution on the fit half (no labels).
                                                      Removes a lean toward particular answers
                                                      ("calibrate before use"); works for any
                                                      number of options; can change the argmax.
* vector     q = softmax(a * z + b)                   1 + k parameters fitted on labels
                                                      (Platt scaling when k = 2). Only for
                                                      k <= VECTOR_MAX_K, where there is enough
                                                      data per answer.

``ece_floor`` is the ECE a perfectly calibrated model would still show at this n, from
sampling noise alone. ``label_skew`` is the total-variation distance between the
predicted-answer mix and the true-answer mix: a large value means the model leans
toward some answers.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import metrics as M
from .schema import Prediction, read_jsonl

T_GRID = np.exp(np.linspace(np.log(0.05), np.log(20.0), 400))
VECTOR_MAX_K = 10
EPS = 1e-12


# ---------- primitives ----------

def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _logp(probs: np.ndarray) -> np.ndarray:
    return np.log(np.clip(probs, EPS, 1.0))


def apply_temperature(probs: np.ndarray, T: float) -> np.ndarray:
    """probs: (n, k). Returns temperature-scaled probabilities, rows summing to 1."""
    return _softmax(_logp(probs) / T)


def _nll(probs: np.ndarray, labels: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(labels)), labels], EPS, 1.0))))


def fit_temperature(probs: np.ndarray, labels: np.ndarray) -> float:
    """Grid search over log T, then a local refinement around the best grid point."""
    losses = [_nll(apply_temperature(probs, t), labels) for t in T_GRID]
    i = int(np.argmin(losses))
    lo, hi = T_GRID[max(i - 1, 0)], T_GRID[min(i + 1, len(T_GRID) - 1)]
    fine = np.linspace(lo, hi, 50)
    return float(fine[int(np.argmin([_nll(apply_temperature(probs, t), labels) for t in fine]))])


# ---------- calibrators: fit(probs, labels) -> transform(probs) ----------

Calibrator = Callable[[np.ndarray, np.ndarray], Callable[[np.ndarray], np.ndarray]]


def fit_temp(probs: np.ndarray, labels: np.ndarray):
    T = fit_temperature(probs, labels)
    return lambda p: apply_temperature(p, T)


def fit_prior_temp(probs: np.ndarray, labels: np.ndarray):
    log_prior = np.log(np.clip(probs.mean(axis=0), EPS, 1.0))  # label-free bias estimate
    debiased = _softmax(_logp(probs) - log_prior)
    T = fit_temperature(debiased, labels)
    return lambda p: apply_temperature(_softmax(_logp(p) - log_prior), T)


def fit_vector_params(probs: np.ndarray, labels: np.ndarray, steps: int = 3000, lr: float = 0.5,
                      l2: float = 1e-3) -> tuple[float, np.ndarray]:
    """Multinomial logistic regression on z = log p with a shared scale a and per-answer bias b.

    The NLL is convex in (a, b), so plain gradient descent from (1, 0) converges.
    """
    z = _logp(probs)
    n, k = z.shape
    y = np.zeros_like(z)
    y[np.arange(n), labels] = 1.0
    a, b = 1.0, np.zeros(k)
    for _ in range(steps):
        g = (_softmax(a * z + b) - y) / n          # dNLL/dlogits, (n, k)
        ga = float(np.sum(g * z))
        gb = g.sum(axis=0) + l2 * b
        a -= lr * ga / max(1.0, float(np.mean(z ** 2)))  # scale step to the size of z
        b -= lr * gb
    return a, b


def fit_vector(probs: np.ndarray, labels: np.ndarray, steps: int = 3000, lr: float = 0.5,
               l2: float = 1e-3):
    a, b = fit_vector_params(probs, labels, steps, lr, l2)
    return lambda p: _softmax(a * _logp(p) + b)


METHODS: dict[str, Calibrator] = {"temp": fit_temp, "prior+temp": fit_prior_temp, "vector": fit_vector}


# ---------- diagnostics ----------

def ece_floor(probs: np.ndarray, sims: int = 300, seed: int = 0) -> float:
    """Mean ECE a PERFECTLY calibrated model with these confidences would show at this n.

    Labels are re-drawn from the model's own probabilities, so the model is calibrated by
    construction; any ECE left is sampling noise. An observed ECE near this floor cannot
    be improved by more calibration, only measured better with more items.
    """
    rng = np.random.default_rng(seed)
    conf = probs.max(axis=1)
    return float(np.mean([M.ece(conf, (rng.uniform(size=len(conf)) < conf).astype(int))
                          for _ in range(sims)]))


def label_skew(probs: np.ndarray, labels: np.ndarray) -> float:
    """Total-variation distance between predicted-answer and true-answer frequencies (0..1)."""
    k = probs.shape[1]
    pred = np.bincount(probs.argmax(axis=1), minlength=k) / len(labels)
    true = np.bincount(labels, minlength=k) / len(labels)
    return float(0.5 * np.abs(pred - true).sum())


def fold_of(item_id: str) -> int:
    return int(hashlib.md5(item_id.encode()).hexdigest(), 16) % 2


def _scores(qtype: str, probs: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(int)
    brier = (M.brier_binary(probs[:, 1], labels) if qtype == "noul"
             else M.brier_multiclass(probs.tolist(), labels.tolist()))
    return {"acc": float(correct.mean()), "ece": M.ece(conf, correct), "brier": brier,
            "nll": _nll(probs, labels), "aurc": M.aurc(conf, correct)}


def _cross_fit(fit: Calibrator, probs: np.ndarray, labels: np.ndarray, folds: np.ndarray) -> np.ndarray:
    out = np.empty_like(probs)
    for k in (0, 1):
        transform = fit(probs[folds != k], labels[folds != k])
        out[folds == k] = transform(probs[folds == k])
    return out


# ---------- per group ----------

def calibrate_group(preds: list[Prediction]) -> dict[str, Any] | None:
    """Uses run 0 only: repeats of a deterministic backend add no information."""
    run0 = min(p.run for p in preds)
    latest: dict[str, Prediction] = {}
    for p in preds:  # same item in several files / retried after an error: keep the last one
        if p.run == run0:
            latest[p.item_id] = p
    ok = [p for p in latest.values() if p.ok]
    if len(ok) < 20:
        return None
    qtype = ok[0].qtype
    probs = np.array([p.probs for p in ok], dtype=float)
    labels = np.array([p.label for p in ok])
    folds = np.array([fold_of(p.item_id) for p in ok])
    if len(set(folds)) < 2:
        return None
    k = probs.shape[1]

    row: dict[str, Any] = {
        "n": len(ok), "k": k, "qtype": qtype,
        "T": float(fit_temperature(probs, labels)),  # on all items, for reporting only
        "label_skew": label_skew(probs, labels),
    }
    for name, v in _scores(qtype, probs, labels).items():
        row[f"raw_{name}"] = v
    for method, fit in METHODS.items():
        if method == "vector" and k > VECTOR_MAX_K:
            continue
        cal = _cross_fit(fit, probs, labels, folds)
        for name, v in _scores(qtype, cal, labels).items():
            row[f"{method}_{name}"] = v
        if method == "temp":
            row["ece_floor"] = ece_floor(cal)
            row["temp_skew"] = label_skew(cal, labels)
        if method == "prior+temp":
            row["prior+temp_skew"] = label_skew(cal, labels)
    return row


def calibration_table(paths: list[str | Path]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str, int], list[Prediction]] = defaultdict(list)
    for path in paths:
        for d in read_jsonl(path):
            p = Prediction.from_dict(d)
            k = len(p.probs) if p.probs else 0
            groups[(p.backend, p.model, p.dataset, p.qtype, k)].append(p)
    # A dataset can mix question types and option counts (generated task families); calibration
    # needs a fixed number of outcomes, so each (type, option count) is calibrated on its own.
    shapes_per_ds: dict[str, set[tuple[str, int]]] = defaultdict(set)
    for (_, _, ds, qt, k) in groups:
        if k:
            shapes_per_ds[ds].add((qt, k))
    rows = []
    for (backend, model, ds, qt, k), preds in sorted(groups.items()):
        if not k:
            continue
        res = calibrate_group(preds)
        if res:
            dataset = f"{ds}:{qt}/{k}" if len(shapes_per_ds[ds]) > 1 else ds
            rows.append({"backend": backend, "model": model, "dataset": dataset, **res})
    return rows


def _f(r: dict[str, Any], key: str, fmt: str = "{:.3f}") -> str:
    v = r.get(key)
    return "–" if v is None else fmt.format(v)


def to_markdown(rows: list[dict[str, Any]]) -> str:
    cols = ["Model", "Dataset", "k", "Skew raw", "Skew prior+temp", "ECE floor", "ECE raw",
            "ECE temp", "ECE prior+temp", "ECE vector", "Acc raw", "Acc prior+temp", "Acc vector",
            "NLL temp", "NLL prior+temp", "NLL vector"]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for r in rows:
        model = r["model"].split("/")[-1]
        lines.append("| " + " | ".join([
            model, r["dataset"], str(r["k"]), _f(r, "label_skew"), _f(r, "prior+temp_skew"),
            _f(r, "ece_floor"), _f(r, "raw_ece"), _f(r, "temp_ece"), _f(r, "prior+temp_ece"),
            _f(r, "vector_ece"), _f(r, "raw_acc"), _f(r, "prior+temp_acc"), _f(r, "vector_acc"),
            _f(r, "temp_nll"), _f(r, "prior+temp_nll"), _f(r, "vector_nll"),
        ]) + " |")
    note = (
        "\nAll calibrators are fitted on one half of the items and tested on the other (2-fold). "
        "temp never changes accuracy; prior+temp and vector can. Skew = total-variation distance "
        "between the predicted and true answer mix (0 = no lean toward any answer). ECE is "
        "measured on the top answer only, so it cannot see a lean toward particular answers: "
        "read Skew, Acc and NLL for that. ECE floor = the ECE a perfectly calibrated model would "
        f"still show at this n. vector is skipped above {VECTOR_MAX_K} options. Brier and AURC "
        "for every method are in the .json file.\n"
    )
    return "\n".join(lines) + "\n" + note


def write_calibration(paths: list[str | Path], out: str | Path) -> list[dict[str, Any]]:
    rows = calibration_table(paths)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(to_markdown(rows), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows
