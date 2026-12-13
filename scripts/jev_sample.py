"""Pick a small, seeded, stratified sample for a Jev comparison: only items that the reference
OS1 run already answered, so the comparison is on shared items with no new GPU work.

One Jev call answers one item (one state), and costs one credit however many questions it
carries, so the sample size is the number of calls you can afford. Public datasets only: never
point this at private data.

    python scripts\\jev_sample.py --preds "results/os1-7b-v2-results/results/v2-*.jsonl" ^
        --datasets trec,emotion,dbpedia,sst5,offensive,banking77 --per-dataset 3 ^
        --data data --out data_jev\\jev_sample.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sysonebench.schema import Item  # noqa: E402

PRIVATE_HINTS = ("mcp", "guardrail", "check", "damage")


def answered(patterns: list[str]) -> dict[str, dict[str, int]]:
    """dataset -> item_id -> label, from run 0 predictions without errors."""
    out: dict[str, dict[str, int]] = {}
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            for line in open(path, encoding="utf-8"):
                if not line.strip():
                    continue
                p = json.loads(line)
                if p.get("probs") and not p.get("error") and p.get("run", 0) == 0:
                    out.setdefault(p["dataset"], {})[p["item_id"]] = p["label"]
    return out


def state_len(item: Item) -> int:
    return len(item.state if isinstance(item.state, str) else json.dumps(item.state))


def sample(preds: dict[str, dict[str, int]], data_dir: str, datasets: list[str], per_dataset: int,
           seed: int = 0, max_chars: int = 1500) -> tuple[list[Item], list[str]]:
    rng = random.Random(seed)
    chosen, notes = [], []
    for name in datasets:
        if any(h in name.lower() for h in PRIVATE_HINTS):
            raise SystemExit(f"{name}: looks like private data; the Jev comparison uses public datasets only")
        path = Path(data_dir) / f"{name}.jsonl"
        if not path.exists():
            notes.append(f"{name}: no {path}, skipped")
            continue
        if name not in preds:
            notes.append(f"{name}: no reference predictions, skipped")
            continue
        items = [Item.from_dict(json.loads(l)) for l in open(path, encoding="utf-8") if l.strip()]
        ok = [it for it in items if it.id in preds[name] and state_len(it) <= max_chars]
        bad = [it.id for it in ok if preds[name][it.id] != it.label]
        if bad:
            raise SystemExit(f"{name}: {len(bad)} labels differ from the reference predictions "
                             f"(e.g. {bad[0]}); rebuild data with the same --n and --seed as the run")
        if len(ok) < per_dataset:
            notes.append(f"{name}: only {len(ok)} usable items")
        pick = rng.sample(ok, min(per_dataset, len(ok)))
        chosen += pick
        notes.append(f"{name}: {len(pick)} of {len(ok)} shared items")
    return chosen, notes


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--preds", nargs="+", required=True, help="reference prediction .jsonl files or globs")
    ap.add_argument("--datasets", required=True, help="comma separated dataset names")
    ap.add_argument("--per-dataset", type=int, default=3)
    ap.add_argument("--data", default="data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-chars", type=int, default=1500, help="skip long states (input limits, cost)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    items, notes = sample(answered(a.preds), a.data, [d.strip() for d in a.datasets.split(",") if d.strip()],
                          a.per_dataset, a.seed, a.max_chars)
    print("\n".join(notes))
    if not items:
        raise SystemExit("nothing sampled")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it.to_dict(), ensure_ascii=False) + "\n")
    print(f"wrote {len(items)} items to {a.out}: that is {len(items)} Jev calls (one credit each)")


if __name__ == "__main__":
    main()
