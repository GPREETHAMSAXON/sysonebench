"""Post-hoc temperature scaling on saved predictions (no model or GPU needed).

For each (backend, model, dataset) the items are split into two folds by a hash of
their id. A temperature T is fitted on one fold by minimising NLL and applied to the
other, then the folds swap (2-fold cross-fitting), so no item is calibrated with a
temperature that saw its own label.

    p_T = softmax(log(p) / T)     T > 1 softens an overconfident model, T < 1 sharpens it.

Temperature never changes the argmax, so accuracy is untouched; only ECE / Brier / NLL
move. If ECE falls to ~0.03 here, calibration is the easy part of OS1.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from . import metrics as M
from .schema import Prediction, read_jsonl

T_GRID = np.exp(np.linspace(np.log(0.05), np.log(20.0), 400))


def apply_temperature(probs: np.ndarray, T: float) -> np.ndarray:
    """probs: (n, k). Returns temperature-scaled probabilities, rows summing to 1."""
    logp = np.log(np.clip(probs, 1e-12, 1.0)) / T
    logp -= logp.max(axis=1, keepdims=True)
    e = np.exp(logp)
    return e / e.sum(axis=1, keepdims=True)


def _nll(probs: np.ndarray, labels: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0))))


def fit_temperature(probs: np.ndarray, labels: np.ndarray) -> float:
    """Grid search over log T, then a local refinement around the best grid point."""
    losses = [_nll(apply_temperature(probs, t), labels) for t in T_GRID]
    i = int(np.argmin(losses))
    lo, hi = T_GRID[max(i - 1, 0)], T_GRID[min(i + 1, len(T_GRID) - 1)]
    fine = np.linspace(lo, hi, 50)
    return float(fine[int(np.argmin([_nll(apply_temperature(probs, t), labels) for t in fine]))])


def fold_of(item_id: str) -> int:
    return int(hashlib.md5(item_id.encode()).hexdigest(), 16) % 2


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


def _scores(qtype: str, probs: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(int)
    brier = (M.brier_binary(probs[:, 1], labels) if qtype == "noul"
             else M.brier_multiclass(probs.tolist(), labels.tolist()))
    return {"ece": M.ece(conf, correct), "brier": brier, "nll": _nll(probs, labels),
            "aurc": M.aurc(conf, correct)}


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
    probs = np.array([p.probs for p in ok], dtype=float)
    labels = np.array([p.label for p in ok])
    folds = np.array([fold_of(p.item_id) for p in ok])
    if len(set(folds)) < 2:
        return None

    calibrated = np.empty_like(probs)
    temps = []
    for k in (0, 1):
        fit_mask, test_mask = folds != k, folds == k
        T = fit_temperature(probs[fit_mask], labels[fit_mask])
        temps.append(T)
        calibrated[test_mask] = apply_temperature(probs[test_mask], T)

    before = _scores(ok[0].qtype, probs, labels)
    after = _scores(ok[0].qtype, calibrated, labels)
    return {
        "n": len(ok),
        "acc": M.accuracy(probs.argmax(axis=1), labels),
        "T": float(fit_temperature(probs, labels)),  # on all items, for reporting only
        "T_folds": temps,
        "ece_floor": ece_floor(calibrated),
        **{f"{k}_before": v for k, v in before.items()},
        **{f"{k}_after": v for k, v in after.items()},
    }


def calibration_table(paths: list[str | Path]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[Prediction]] = defaultdict(list)
    for path in paths:
        for d in read_jsonl(path):
            p = Prediction.from_dict(d)
            groups[(p.backend, p.model, p.dataset)].append(p)
    rows = []
    for (backend, model, dataset), preds in sorted(groups.items()):
        res = calibrate_group(preds)
        if res:
            rows.append({"backend": backend, "model": model, "dataset": dataset, **res})
    return rows


def to_markdown(rows: list[dict[str, Any]]) -> str:
    head = ("| Model | Dataset | n | Acc | T | ECE before | ECE after | ECE floor | Brier before "
            "| Brier after | NLL before | NLL after |\n" + "| --- " * 12 + "|")
    lines = [head]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['dataset']} | {r['n']} | {r['acc']:.3f} | {r['T']:.2f} "
            f"| {r['ece_before']:.3f} | **{r['ece_after']:.3f}** | {r['ece_floor']:.3f} "
            f"| {r['brier_before']:.3f} | {r['brier_after']:.3f} "
            f"| {r['nll_before']:.3f} | {r['nll_after']:.3f} |")
    note = ("\nTemperature fitted on one half of the items and tested on the other (2-fold, "
            "split by item-id hash). T > 1 means the model was overconfident. Accuracy and AURC "
            "are unchanged by temperature scaling. ECE floor = the ECE a perfectly calibrated "
            "model would still show at this n (sampling noise); ECE after near the floor means "
            "no measurable miscalibration is left.\n")
    return "\n".join(lines) + "\n" + note


def write_calibration(paths: list[str | Path], out: str | Path) -> list[dict[str, Any]]:
    rows = calibration_table(paths)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(to_markdown(rows), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows
