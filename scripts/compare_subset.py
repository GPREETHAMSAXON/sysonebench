"""Compare models on exactly the items every one of them answered (e.g. a small Jev sample against
OS1 runs that covered more items), with bootstrap 95% intervals.

    python scripts\\compare_subset.py "results/jev-*.jsonl" "results/os1-7b-v2-results/results/v2-*.jsonl" \\
        --reference jev:jev-1.14.0
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sysonebench import metrics as M  # noqa: E402


def load(patterns: list[str]) -> dict[tuple[str, str], dict[str, dict]]:
    """(model, dataset) -> item_id -> prediction (first run only, errors dropped)."""
    out: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            for line in open(path, encoding="utf-8"):
                if not line.strip():
                    continue
                p = json.loads(line)
                if p.get("probs") and not p.get("error") and p.get("run", 0) == 0:
                    key = (label(p), p["dataset"])
                    out[key].setdefault(p["item_id"], p)
    return out


def label(p: dict) -> str:
    """Model label: TypeSafe-API models are jev:<model>; gateway models with a vendor prefix
    (baseten/elephant-1, typesafe-ai/jev) are gateway:<model>; others keep their own name."""
    if p["backend"] == "jev":
        return f"gateway:{p['model']}" if "/" in p["model"] else f"jev:{p['model']}"
    return p["model"]


def boot_ci(diff: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--min-coverage", type=float, default=0.95,
                    help="leave out, per dataset, a model that answered fewer than this share of the usual number "
                         "of items (e.g. it errored on long texts), so it does not shrink everyone's shared set")
    ap.add_argument("--reference", default=None, help="model to compare the others against, e.g. jev:jev-1.14.0")
    a = ap.parse_args(argv)
    data = load(a.paths)
    models = sorted({m for m, _ in data})
    datasets = sorted({d for _, d in data})
    ref = a.reference or models[0]
    print(f"models: {models}\nreference: {ref}\n")
    print("| Dataset | n (shared) | Model | Acc | ECE | Brier | Acc vs reference (95% CI) |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    dropped: list[str] = []
    pooled: dict[str, list] = {}
    pooled_conf: dict[str, list] = {}
    for d in datasets:
        have = [m for m in models if (m, d) in data]
        base = float(np.median([len(data[(m, d)]) for m in have])) if have else 0
        low = [m for m in have if m != ref and len(data[(m, d)]) < a.min_coverage * base]
        if low:
            dropped.append(f"{d}: " + ", ".join(f"{m} ({len(data[(m, d)])} answers)" for m in low))
            have = [m for m in have if m not in low]
        if ref not in have or len(have) < 2:
            continue
        have = [ref] + [m for m in have if m != ref]  # reference first: the others are measured against it
        ids = set.intersection(*(set(data[(m, d)]) for m in have))
        if not ids:
            continue
        ids = sorted(ids)
        correct = {}
        for m in have:
            ps = [data[(m, d)][i] for i in ids]
            probs = [p["probs"] for p in ps]
            labels = [p["label"] for p in ps]
            top = [int(np.argmax(x)) for x in probs]
            corr = np.array([int(t == y) for t, y in zip(top, labels)])
            correct[m] = corr
            conf = [max(x) for x in probs]
            brier = (M.brier_binary([x[1] for x in probs], labels) if len(probs[0]) == 2
                     else M.brier_multiclass(probs, labels))
            vs = ""
            if m != ref:
                lo, hi = boot_ci(corr - correct[ref])
                vs = f"{(corr - correct[ref]).mean():+.3f} ({lo:+.3f} to {hi:+.3f})"
            print(f"| {d} | {len(ids)} | {m} | {corr.mean():.3f} | {M.ece(conf, corr):.3f} | {brier:.3f} | {vs} |")
            pooled.setdefault(m, []).append(corr)
            pooled_conf.setdefault(m, []).extend(conf)
    if pooled.get(ref) and len(pooled) > 1:
        print("\n**All datasets pooled** (items weighted equally):\n")
        print("| Model | n | Acc | ECE | Acc vs reference (95% CI) | Wins / losses vs reference |")
        print("| --- | --- | --- | --- | --- | --- |")
        r = np.concatenate(pooled[ref])
        for m, parts in sorted(pooled.items()):
            if sum(len(x) for x in parts) != len(r):
                continue  # did not cover every dataset the reference did
            c = np.concatenate(parts)
            vs, wl = "", ""
            if m != ref:
                lo, hi = boot_ci(c - r)
                vs = f"{(c - r).mean():+.3f} ({lo:+.3f} to {hi:+.3f})"
                wl = f"{int(((c == 1) & (r == 0)).sum())} / {int(((c == 0) & (r == 1)).sum())}"
            print(f"| {m} | {len(c)} | {c.mean():.3f} | {M.ece(pooled_conf[m], c):.3f} | {vs} | {wl} |")
    if dropped:
        print("\nLeft out for answering too few items (not counted in the pooled row): " + "; ".join(dropped))
    print("\nA 95% interval that includes 0 means the sample cannot tell the two models apart.")


if __name__ == "__main__":
    main()
