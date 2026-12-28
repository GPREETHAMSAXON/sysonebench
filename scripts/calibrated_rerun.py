"""Apply OS1's calibration to its answers on the Jev sample, without letting the calibrator see
those items, so the Jev comparison can be rerun with calibrated OS1 at no credit cost.

For each dataset, a calibrator is fitted (same method as `fit-calibration`) on OS1's answers to
every OTHER item of that dataset, then applied to the sampled items. The shipped calibration file
is not used here, because it was fitted on these same evaluation answers, sampled items included.
It also prints a 5-fold cross-fitted before/after on all shared items, a far larger sample than
the 18 Jev items, to show what calibration does to OS1 on each set.

    python scripts\\calibrated_rerun.py --preds "results\\os1-7b-v2-results\\results\\v2-*.jsonl" ^
        --sample results\\jev\\jev-1.14.0.jsonl --out results\\jev\\os1-7b-v2-cal.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from os1.calibration import fit_calibrator  # noqa: E402
from sysonebench import metrics as M  # noqa: E402


def load_preds(patterns: list[str]) -> dict[str, dict[str, dict]]:
    """dataset -> item_id -> prediction (run 0, no error)."""
    out: dict[str, dict[str, dict]] = {}
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            for line in open(path, encoding="utf-8"):
                if line.strip():
                    p = json.loads(line)
                    if p.get("probs") and not p.get("error") and p.get("run", 0) == 0:
                        out.setdefault(p["dataset"], {}).setdefault(p["item_id"], p)
    return out


def _stats(probs: np.ndarray, labels: np.ndarray) -> tuple[float, float, float]:
    correct = (probs.argmax(1) == labels).astype(int)
    brier = (M.brier_binary(probs[:, 1], labels) if probs.shape[1] == 2 else M.brier_multiclass(probs, labels))
    return float(correct.mean()), float(M.ece(probs.max(1), correct)), float(brier)


def crossfit(probs: np.ndarray, labels: np.ndarray, folds: int = 5, seed: int = 0) -> np.ndarray:
    """Every item calibrated by a calibrator that never saw it."""
    idx = np.random.default_rng(seed).permutation(len(labels))
    out = np.zeros_like(probs)
    for f in range(folds):
        test = idx[f::folds]
        train = np.setdiff1d(idx, test)
        cal = fit_calibrator(probs[train], labels[train], seed=seed)
        out[test] = [cal.apply(r) for r in probs[test]]
    return out


def rerun(preds: dict[str, dict[str, dict]], sample_ids: dict[str, set[str]], suffix: str = "+cal",
          min_fit: int = 50) -> tuple[list[dict], list[str]]:
    rows, report = [], []
    report.append("| Dataset | n | Acc raw | Acc cal | ECE raw | ECE cal | Brier raw | Brier cal |")
    report.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for ds in sorted(sample_ids):
        have = preds.get(ds, {})
        if len(have) < min_fit:
            report.append(f"| {ds} | {len(have)} | skipped: fewer than {min_fit} items to fit on | | | | | |")
            continue
        ids = list(have)
        allp = np.array([have[i]["probs"] for i in ids], dtype=float)
        ally = np.array([have[i]["label"] for i in ids])
        rest = [k for k, i in enumerate(ids) if i not in sample_ids[ds]]
        if len(rest) >= min_fit:  # small sample: fit once on everything outside it
            cal = fit_calibrator(allp[rest], ally[rest])
            calibrated = {i: cal.apply(have[i]["probs"]) for i in sample_ids[ds] if i in have}
        else:  # the sample is most of the set: 5-fold cross-fit, each item calibrated without seeing it
            cf = crossfit(allp, ally)
            calibrated = {i: cf[k].tolist() for k, i in enumerate(ids) if i in sample_ids[ds]}
        for iid in sorted(calibrated):
            p = dict(have[iid])
            p["probs"] = calibrated[iid]
            p["model"] = p["model"] + suffix
            rows.append(p)
        a0, e0, b0 = _stats(allp, ally)
        a1, e1, b1 = _stats(crossfit(allp, ally), ally)
        report.append(f"| {ds} | {len(ally)} | {a0:.3f} | {a1:.3f} | {e0:.3f} | {e1:.3f} | {b0:.3f} | {b1:.3f} |")
    return rows, report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--preds", nargs="+", required=True, help="OS1 prediction .jsonl files or globs")
    ap.add_argument("--sample", required=True, help="predictions or items file whose items are the sample")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sample: dict[str, set[str]] = {}
    for line in open(a.sample, encoding="utf-8"):
        if line.strip():
            p = json.loads(line)  # a predictions file (item_id) or an items file (id)
            sample.setdefault(p["dataset"], set()).add(p.get("item_id") or p["id"])
    if not any(glob.glob(pat) for pat in a.preds):
        raise SystemExit(f"no prediction file matches {a.preds}: check the path (dir /s /b *.jsonl finds it)")
    preds = load_preds(a.preds)
    if not any(i in preds.get(ds, {}) for ds, ids in sample.items() for i in ids):
        raise SystemExit("the prediction files share no items with --sample: wrong file, or a different data build")
    rows, report = rerun(preds, sample)
    print("Calibration on all shared items, 5-fold cross-fitted (each item calibrated without seeing it):\n")
    print("\n".join(report))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"\nwrote {len(rows)} calibrated OS1 answers on the Jev sample to {a.out}")


if __name__ == "__main__":
    main()
