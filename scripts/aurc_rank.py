"""Rank models by AURC (area under the risk-coverage curve): how well confidence puts right answers above wrong
ones. Lower is better.

Give it prediction files (globs welcome) and it scores every model on the items ALL of them answered, per
set, so models run on different samples (OS1 on 400 items, the gateway sweep on 200) are compared fairly.
A single report .json (from `sysonebench report`) also works, but then each model keeps its own items.

AURC depends on each model's accuracy as well as on its ranking, so the table also shows the AURC of an
oracle with the same accuracy (every wrong answer ranked last) and the excess over it: the part due to ranking.

    python scripts/aurc_rank.py "results/gateway_v1/*.jsonl" "results/results_v1/*.jsonl" ^
        "results/os1-7b-v3-results/results_v3/v3-lb.jsonl" --datasets trec,emotion,dbpedia,sst5,offensive,banking77
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict


def oracle_aurc(acc: float) -> float:
    """AURC when every right answer outranks every wrong one: the risk is 0 until coverage passes `acc`."""
    err = 1.0 - acc
    if err <= 0:
        return 0.0
    # risk at coverage c (> acc) is (c - acc) / c; integrate over c from acc to 1
    import math

    return err + acc * math.log(acc) if acc > 0 else 1.0


def rank(rows: list[dict], datasets: list[str] | None = None, min_sets: int | None = None) -> list[tuple]:
    by: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        if r.get("aurc") is None or (datasets and r["dataset"] not in datasets):
            continue
        by[r["model"]][r["dataset"]] = r
    need = min_sets or (len(datasets) if datasets else 1)
    out = []
    for m, sets in by.items():
        if len(sets) < need:
            continue
        a = sum(s["aurc"] for s in sets.values()) / len(sets)
        o = sum(oracle_aurc(s["acc"]) for s in sets.values()) / len(sets)
        acc = sum(s["acc"] for s in sets.values()) / len(sets)
        out.append((m, len(sets), acc, a, o, a - o))
    return sorted(out, key=lambda t: t[3])


def rows_from_predictions(patterns: list[str], datasets: list[str] | None) -> tuple[list[dict], dict[str, int]]:
    """Per (model, dataset): accuracy and AURC on the items every model answered without error (run 0)."""
    import glob

    from sysonebench import metrics as M

    seen: dict[tuple[str, str], dict[str, tuple[float, int]]] = defaultdict(dict)
    files = sorted({f for p in patterns for f in glob.glob(p)})
    if not files:
        raise SystemExit(f"no prediction files match {patterns}")
    for f in files:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r.get("run", 0) != 0 or not r.get("probs") or r.get("error"):
                continue
            if datasets and r["dataset"] not in datasets:
                continue
            p = r["probs"]
            j = max(range(len(p)), key=p.__getitem__)
            seen[(r["model"], r["dataset"])][r["item_id"]] = (float(p[j]), int(j == r["label"]))
    sets = sorted({d for _, d in seen})
    need = datasets or sets
    models = sorted({m for m, _ in seen if all((m, d) in seen for d in need)})
    shared = {d: set.intersection(*(set(seen[(m, d)]) for m in models)) for d in need} if models else {}
    rows = []
    for m in models:
        for d in need:
            ids = sorted(shared[d])
            conf = [seen[(m, d)][i][0] for i in ids]
            corr = [seen[(m, d)][i][1] for i in ids]
            if ids:
                rows.append({"model": m, "dataset": d, "acc": sum(corr) / len(corr), "aurc": M.aurc(conf, corr)})
    return rows, {d: len(v) for d, v in shared.items()}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="prediction .jsonl files or globs, or one report .json")
    ap.add_argument("--datasets", default=None, help="comma separated; a model must have all of them")
    a = ap.parse_args(argv)
    ds = a.datasets.split(",") if a.datasets else None
    if len(a.inputs) == 1 and a.inputs[0].endswith(".json"):
        rows = json.load(open(a.inputs[0], encoding="utf-8"))
    else:
        rows, shared = rows_from_predictions(a.inputs, ds)
        print("shared items per set: " + ", ".join(f"{d} {n}" for d, n in shared.items()) + "\n")
    print("| Rank (by excess) | Model | Sets | Accuracy | AURC | Oracle AURC | Excess (ranking) |\n| --- | --- | --- | --- | --- | --- | --- |")
    for i, (m, n, acc, au, o, ex) in enumerate(sorted(rank(rows, ds), key=lambda t: t[5]), start=1):
        print(f"| {i} | {m} | {n} | {acc:.3f} | {au:.3f} | {o:.3f} | {ex:.3f} |")
    print("\nAURC is averaged over the sets; lower is better. Excess = AURC minus the AURC of a perfect ranker "
          "with the same accuracy, so it compares ranking quality across models of different accuracy.")


if __name__ == "__main__":
    main()
