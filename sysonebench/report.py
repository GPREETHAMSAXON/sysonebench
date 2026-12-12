"""Aggregate prediction files into one comparison table (markdown + JSON)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from . import metrics as M
from .schema import Prediction, read_jsonl


def _metrics_for(preds: list[Prediction]) -> dict[str, float]:
    ok = [p for p in preds if p.ok]
    if not ok:
        return {}
    qtype = ok[0].qtype
    labels = [p.label for p in ok]
    probs = [p.probs for p in ok]
    hard = [p.pred for p in ok]
    conf = [max(p.probs) for p in ok]
    correct = [int(h == y) for h, y in zip(hard, labels)]
    out = {
        "acc": M.accuracy(hard, labels),
        "macro_f1": M.macro_f1(hard, labels),
        "ece": M.ece(conf, correct),
        "nll": M.nll(probs, labels),
        "aurc": M.aurc(conf, correct),
    }
    if qtype == "noul":
        out["brier"] = M.brier_binary([p[1] for p in probs], labels)
        out["auroc"] = M.auroc([p[1] for p in probs], labels)
    else:
        out["brier"] = M.brier_multiclass(probs, labels)
    if qtype == "score":
        out["rps"] = M.rps(probs, labels)
        out["mae_levels"] = M.ordinal_mae(probs, labels)
        out["bias_levels"] = M.ordinal_bias(probs, labels)
    return out


def summarize(paths: list[str | Path]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[Prediction]] = defaultdict(list)
    for path in paths:
        for d in read_jsonl(path):
            p = Prediction.from_dict(d)
            groups[(p.backend, p.model, p.dataset, p.qtype)].append(p)
    # Datasets that mix question types (e.g. generated task families) get one row per type:
    # metrics such as Brier are defined differently for yes/no and multi-option questions.
    types_per_ds: dict[str, set[str]] = defaultdict(set)
    for (_, _, ds, qt) in groups:
        types_per_ds[ds].add(qt)

    rows = []
    for (backend, model, ds, qt), preds in sorted(groups.items()):
        dataset = f"{ds}:{qt}" if len(types_per_ds[ds]) > 1 else ds
        # Keep the last attempt per (item, run): resumed runs may have retried failures.
        last: dict[tuple[str, int], Prediction] = {}
        for p in preds:
            last[(p.item_id, p.run)] = p
        preds = list(last.values())
        runs = sorted({p.run for p in preds})
        per_run = [_metrics_for([p for p in preds if p.run == r]) for r in runs]
        per_run = [m for m in per_run if m]
        keys = per_run[0].keys() if per_run else []
        agg = {k: float(np.mean([m[k] for m in per_run])) for k in keys}
        agg.update({f"{k}_std": float(np.std([m[k] for m in per_run])) for k in ("acc", "ece") if k in keys})

        # Determinism: compare each later run with run 0 on items both answered.
        base = {p.item_id: p.pred for p in preds if p.run == runs[0] and p.ok}
        flips = []
        for r in runs[1:]:
            pairs = [(base[p.item_id], p.pred) for p in preds if p.run == r and p.ok and p.item_id in base]
            if pairs:
                a, b = zip(*pairs)
                flips.append(M.flip_rate(a, b))
        lat = [p.latency_ms for p in preds if p.ok]
        rows.append({
            "backend": backend, "model": model, "dataset": dataset,
            "qtype": preds[0].qtype,
            "n_items": len({p.item_id for p in preds}),
            "runs": len(runs),
            "errors": sum(not p.ok for p in preds),
            "approx": sum(p.approx for p in preds if p.ok),
            **agg,
            "flip_rate": float(np.mean(flips)) if flips else float("nan"),
            "p50_ms": M.percentile(lat, 50),
            "p95_ms": M.percentile(lat, 95),
        })
    return rows


COLUMNS = [
    ("backend", "Backend", "{}"), ("model", "Model", "{}"), ("dataset", "Dataset", "{}"),
    ("n_items", "n", "{}"), ("acc", "Acc", "{:.3f}"), ("ece", "ECE", "{:.3f}"),
    ("brier", "Brier", "{:.3f}"), ("aurc", "AURC", "{:.3f}"), ("auroc", "AUROC", "{:.3f}"), ("mae_levels", "MAE lvl", "{:.2f}"),
    ("bias_levels", "Bias lvl", "{:+.2f}"), ("flip_rate", "Flip", "{:.3%}"),
    ("p50_ms", "p50 ms", "{:.0f}"), ("p95_ms", "p95 ms", "{:.0f}"), ("errors", "Err", "{}"),
    ("approx", "Approx", "{}"),
]


def to_markdown(rows: list[dict[str, Any]]) -> str:
    head = "| " + " | ".join(c[1] for c in COLUMNS) + " |"
    sep = "| " + " | ".join("---" for _ in COLUMNS) + " |"
    lines = [head, sep]
    for r in rows:
        cells = []
        for key, _, fmt in COLUMNS:
            v = r.get(key)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                cells.append("–")
            else:
                cells.append(fmt.format(v))
        lines.append("| " + " | ".join(cells) + " |")
    notes = (
        "\nAcc and ECE are means over runs. ECE uses 15 bins on top-answer probability. "
        "Brier is binary for noul, multi-class (0-2) otherwise. AURC: lower is better. "
        "AUROC (yes/no questions only): how well P(yes) separates yes from no, 0.5 = chance; for abstain sets "
        "it is the plan's abstain metric (target >= 0.90). "
        "MAE lvl / Bias lvl (score questions only): mean absolute and signed distance in levels between the "
        "top answer and the label; a negative bias means answers sit lower on the scale than the label. "
        "Flip: share of decisions that changed between identical runs. "
        "Approx: predictions where the backend could only estimate part of the distribution.\n"
    )
    return "\n".join(lines) + "\n" + notes


def write_report(paths: list[str | Path], out: str | Path) -> list[dict[str, Any]]:
    rows = summarize(paths)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(to_markdown(rows), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows
