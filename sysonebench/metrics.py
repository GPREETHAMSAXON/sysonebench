"""Accuracy, calibration, selective-prediction, determinism and latency metrics.

Inputs are plain lists/arrays so the functions are reusable outside the harness.
"""

from __future__ import annotations

import numpy as np


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def accuracy(preds, labels) -> float:
    p, y = np.asarray(preds), np.asarray(labels)
    return float((p == y).mean()) if len(y) else float("nan")


def macro_f1(preds, labels) -> float:
    p, y = np.asarray(preds), np.asarray(labels)
    if not len(y):
        return float("nan")
    f1s = []
    for c in np.unique(np.concatenate([p, y])):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s))


def ece(conf, correct, n_bins: int = 15) -> float:
    """Expected calibration error with equal-width bins on top-answer confidence."""
    c, k = _arr(conf), _arr(correct)
    if not len(c):
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(c, edges[1:-1], right=True), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(k[m].mean() - c[m].mean())
    return float(total)


def brier_multiclass(probs: list[list[float]], labels) -> float:
    """Mean over items of sum_k (p_k - y_k)^2. Range 0..2."""
    if not len(probs):
        return float("nan")
    out = []
    for p, y in zip(probs, labels):
        p = _arr(p)
        onehot = np.zeros_like(p)
        onehot[int(y)] = 1.0
        out.append(np.sum((p - onehot) ** 2))
    return float(np.mean(out))


def brier_binary(p_yes, labels) -> float:
    """Mean (p_yes - y)^2 for yes/no questions. Range 0..1."""
    p, y = _arr(p_yes), _arr(labels)
    return float(np.mean((p - y) ** 2)) if len(y) else float("nan")


def nll(probs: list[list[float]], labels, eps: float = 1e-12) -> float:
    if not len(probs):
        return float("nan")
    return float(np.mean([-np.log(max(p[int(y)], eps)) for p, y in zip(probs, labels)]))


def rps(probs: list[list[float]], labels) -> float:
    """Ranked probability score for ordinal (score) questions. Near misses cost less."""
    if not len(probs):
        return float("nan")
    out = []
    for p, y in zip(probs, labels):
        p = _arr(p)
        k = len(p)
        onehot = np.zeros(k)
        onehot[int(y)] = 1.0
        out.append(np.sum((np.cumsum(p) - np.cumsum(onehot))[:-1] ** 2) / (k - 1))
    return float(np.mean(out))


def ordinal_mae(probs: list[list[float]], labels) -> float:
    """Mean absolute level error of the argmax level."""
    if not len(probs):
        return float("nan")
    return float(np.mean([abs(int(np.argmax(p)) - int(y)) for p, y in zip(probs, labels)]))


def ordinal_bias(probs: list[list[float]], labels) -> float:
    """Mean signed level error of the argmax level (predicted minus true). Negative = answers lower on
    the scale than people do, e.g. the "one step milder" bias found in Phase 3b."""
    if not len(probs):
        return float("nan")
    return float(np.mean([int(np.argmax(p)) - int(y) for p, y in zip(probs, labels)]))


def auroc(scores, labels) -> float:
    """Area under the ROC curve of `scores` for the positive class (label 1); ties count half.
    NaN when only one class is present."""
    pos = [s for s, y in zip(scores, labels) if int(y) == 1]
    neg = [s for s, y in zip(scores, labels) if int(y) == 0]
    if not pos or not neg:
        return float("nan")
    allv = sorted((s, i) for i, s in enumerate(list(pos) + list(neg)))
    ranks = [0.0] * len(allv)
    i = 0
    while i < len(allv):  # average ranks over ties
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[allv[k][1]] = (i + j) / 2 + 1
        i = j + 1
    r_pos = sum(ranks[: len(pos)])
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def aurc(conf, correct) -> float:
    """Area under the risk-coverage curve (lower is better).

    Sort by confidence, most confident first; risk at coverage i/n is the error rate of
    the first i answers. A model whose confidence ranks right above wrong scores low.
    Ties are broken pessimistically (wrong answers first) so ties never look better.
    """
    c, k = _arr(conf), _arr(correct)
    n = len(c)
    if not n:
        return float("nan")
    order = np.lexsort((k, -c))  # primary: conf desc; secondary: correct asc (wrong first)
    errors = 1.0 - k[order]
    risks = np.cumsum(errors) / np.arange(1, n + 1)
    return float(risks.mean())


def jev_confidence(probs) -> float:
    """TypeSafe's documented Choice confidence: (p_max - 1/n) / (1 - 1/n)."""
    p = _arr(probs)
    n = len(p)
    return float((p.max() - 1.0 / n) / (1.0 - 1.0 / n))


def flip_rate(preds_a, preds_b) -> float:
    """Share of items whose decision changed between two identical runs."""
    a, b = np.asarray(preds_a), np.asarray(preds_b)
    return float((a != b).mean()) if len(a) else float("nan")


def percentile(xs, q: float) -> float:
    x = _arr(xs)
    return float(np.percentile(x, q)) if len(x) else float("nan")
