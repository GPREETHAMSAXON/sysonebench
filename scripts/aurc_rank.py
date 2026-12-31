"""Rank models by AURC (area under the risk-coverage curve): how well confidence puts right answers above wrong
ones. Lower is better. Reads the .json a `sysonebench report` run writes next to its .md.

AURC depends on each model's accuracy as well as on its ranking, so the table also shows the AURC of an
oracle with the same accuracy (every wrong answer ranked last) and the excess over it: the part due to ranking.

    python -m sysonebench report "results/results_v1/*.jsonl" "results/os1-7b-v3-results/results_v3/v3-lb.jsonl" ^
        --out results/aurc/report.md
    python scripts/aurc_rank.py results/aurc/report.json --datasets trec,emotion,dbpedia,sst5,offensive,banking77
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


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report_json")
    ap.add_argument("--datasets", default=None, help="comma separated; a model must have all of them")
    a = ap.parse_args(argv)
    rows = json.load(open(a.report_json, encoding="utf-8"))
    ds = a.datasets.split(",") if a.datasets else None
    print("| Rank | Model | Sets | Accuracy | AURC | Oracle AURC | Excess (ranking) |\n| --- | --- | --- | --- | --- | --- | --- |")
    for i, (m, n, acc, au, o, ex) in enumerate(rank(rows, ds), start=1):
        print(f"| {i} | {m} | {n} | {acc:.3f} | {au:.3f} | {o:.3f} | {ex:.3f} |")
    print("\nAURC is averaged over the sets; lower is better. Excess = AURC minus the AURC of a perfect ranker "
          "with the same accuracy, so it compares ranking quality across models of different accuracy.")


if __name__ == "__main__":
    main()
