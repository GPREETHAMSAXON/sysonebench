"""Phase 2 teacher labelling: soft labels from a larger model, calibrated first.

Phase 0 showed every open model is overconfident. Distilling a raw teacher's probabilities
would teach OS1 that overconfidence back, undoing what the Brier term achieved in Phase 1. So:

1. `temperature`: run the teacher on gold-labelled TRAINING items (never benchmark items) and fit
   one temperature T that makes its probabilities honest (minimum NLL).
2. `label`: answer every generated task with the teacher through the batched engine (all of a
   state's questions in one pass), apply T, and store the distribution as meta["soft"] with the
   most likely answer as the label.

    python -m os1.label temperature --model Qwen/Qwen2.5-7B-Instruct --quantize 4bit \\
        --data data_train --datasets boolq,mnli,ag_news,mcp_train --n 200 --out runs/teacher_T.json
    python -m os1.label label --model Qwen/Qwen2.5-7B-Instruct --quantize 4bit \\
        --temperature-file runs/teacher_T.json --inp data_tasks/tasks_train.jsonl \\
        --out data_train/tasks_train.jsonl --shard 0/2

Phase 3 adds `filter`, for gold-labelled yes/no sets whose "no" items are noisy (MS MARCO hard
negatives: passages retrieved for the same query that annotators did not select, some of which do
answer it). Gold labels are KEPT; the teacher only decides which negatives are trustworthy:

    python -m os1.label filter --model Qwen/Qwen2.5-7B-Instruct --quantize 4bit \\
        --inp data_raw/msmarco_hard.jsonl --out data/msmarco_hard.jsonl --max-yes 0.3 --balance
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from os1.engine import DecisionEngine
from sysonebench.calibrate import apply_temperature
from sysonebench.schema import Item, load_items, write_jsonl

T_GRID = np.exp(np.linspace(np.log(0.2), np.log(20.0), 300))


def fit_pooled_temperature(probs: list[list[float]], labels: list[int]) -> float:
    """One temperature over questions with different numbers of options (minimum pooled NLL)."""
    logs = [np.log(np.clip(np.asarray(p, dtype=float), 1e-12, 1.0)) for p in probs]

    def nll(T: float) -> float:
        total = 0.0
        for lp, y in zip(logs, labels):
            z = lp / T
            z = z - z.max()
            total -= z[y] - math.log(np.exp(z).sum())
        return total / len(labels)

    losses = [nll(t) for t in T_GRID]
    return float(T_GRID[int(np.argmin(losses))])


def group_by_state(items: list[Item]) -> "OrderedDict[str, list[Item]]":
    groups: "OrderedDict[str, list[Item]]" = OrderedDict()
    for it in items:
        groups.setdefault(json.dumps(it.state, sort_keys=True, default=str), []).append(it)
    return groups


def label_items(engine: DecisionEngine, items: list[Item], temperature: float = 1.0,
                progress: bool = True) -> list[Item]:
    """Teacher-label items in place; every question about one state goes through the engine together."""
    groups = group_by_state(items)
    t0, out = time.perf_counter(), []
    for gi, group in enumerate(groups.values(), start=1):
        res = engine.answer(group[0].state, {it.id: it.question for it in group})
        for it in group:
            p = apply_temperature(np.asarray([res.probs[it.id]]), temperature)[0].tolist()
            meta = {k: v for k, v in it.meta.items() if k != "unlabeled"}
            meta.update(soft=p, teacher=engine.model_name, teacher_T=temperature)
            out.append(Item(it.id, it.dataset, it.state, it.question, int(np.argmax(p)), it.domain, meta))
        if progress and (gi % 25 == 0 or gi == len(groups)):
            el = time.perf_counter() - t0
            print(f"\rlabelled {gi}/{len(groups)} states ({len(out)} questions) "
                  f"{el / gi:.2f}s/state eta {(len(groups) - gi) * el / gi / 60:.1f} min   ",
                  end="", file=sys.stderr, flush=True)
    if progress:
        print(file=sys.stderr)
    return out


def filter_negatives(labelled: list[Item], max_yes: float = 0.3, balance: bool = True,
                     seed: int = 0) -> tuple[list[Item], dict[str, int]]:
    """Keep every gold positive; keep a gold negative only if the teacher's P(yes) < max_yes.

    Input items carry the teacher's distribution in meta["soft"] (from label_items) and their GOLD label
    in meta["gold"]. Output items have the gold label back, the teacher's view moved to meta["teacher_soft"]
    (so os1.train trains on the gold label, not the teacher's), and, with balance, equal yes/no counts.
    """
    pos, neg, dropped = [], [], 0
    for it in labelled:
        meta = dict(it.meta)
        soft = meta.pop("soft")
        gold = int(meta.pop("gold"))
        meta["teacher_soft"] = soft
        out = Item(it.id, it.dataset, it.state, it.question, gold, it.domain, meta)
        if gold == 1:
            pos.append(out)
        elif soft[1] < max_yes:
            neg.append(out)
        else:
            dropped += 1
    stats = {"positives": len(pos), "negatives_kept": len(neg), "negatives_dropped": dropped}
    if balance:
        rng = random.Random(seed)
        k = min(len(pos), len(neg))
        pos, neg = rng.sample(pos, k), rng.sample(neg, k)
    out = pos + neg
    out.sort(key=lambda it: it.id)
    stats["written"] = len(out)
    return out, stats


def shard(items: list[Item], spec: str | None) -> list[Item]:
    """'i/n': keep the i-th of n shards, splitting by state so a state's questions stay together."""
    if not spec:
        return items
    i, n = (int(x) for x in spec.split("/"))
    keys = list(group_by_state(items))
    keep = set(keys[i::n])
    return [it for it in items if json.dumps(it.state, sort_keys=True, default=str) in keep]


def _engine(a: argparse.Namespace) -> DecisionEngine:
    return DecisionEngine.load("hf", a.model, quantize=a.quantize, dtype=a.dtype, batch_size=a.batch_size)


def cmd_temperature(a: argparse.Namespace) -> None:
    eng = _engine(a)
    rng = random.Random(0)
    items: list[Item] = []
    for name in a.datasets.split(","):
        ds = load_items(Path(a.data) / f"{name.strip()}.jsonl")
        rng.shuffle(ds)
        items += ds[: a.n]
    probs, labels = [], []
    for i, it in enumerate(items, start=1):
        p, _ = eng.be.predict(it)
        probs.append(p)
        labels.append(it.label)
        if i % 50 == 0:
            print(f"\rteacher on gold items: {i}/{len(items)}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    T = fit_pooled_temperature(probs, labels)
    acc = float(np.mean([int(np.argmax(p) == y) for p, y in zip(probs, labels)]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"teacher": eng.model_name, "temperature": T, "n": len(items),
                                       "accuracy": acc, "datasets": a.datasets}, indent=2), encoding="utf-8")
    print(f"teacher {eng.model_name}: accuracy {acc:.3f} on {len(items)} gold items, temperature T = {T:.2f} -> {a.out}")


def cmd_label(a: argparse.Namespace) -> None:
    T = json.loads(Path(a.temperature_file).read_text())["temperature"] if a.temperature_file else a.temperature
    items = shard(load_items(a.inp), a.shard)
    eng = _engine(a)
    print(f"labelling {len(items)} questions with {eng.model_name} at T = {T:.2f}", file=sys.stderr)
    out = label_items(eng, items, T)
    n = write_jsonl(a.out, (it.to_dict() for it in out))
    print(f"wrote {n} labelled questions to {a.out}")


def cmd_filter(a: argparse.Namespace) -> None:
    items = shard(load_items(a.inp), a.shard)
    if any(it.question.type != "noul" for it in items):
        raise SystemExit("filter is for yes/no (noul) datasets")
    T = json.loads(Path(a.temperature_file).read_text())["temperature"] if a.temperature_file else a.temperature
    for it in items:
        it.meta["gold"] = it.label
    eng = _engine(a)
    print(f"teacher-checking {len(items)} gold items with {eng.model_name} (T = {T:.2f})", file=sys.stderr)
    out, stats = filter_negatives(label_items(eng, items, T), a.max_yes, a.balance)
    n = write_jsonl(a.out, (it.to_dict() for it in out))
    print(f"{stats} -> wrote {n} items to {a.out}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="os1.label", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    for name, fn in (("temperature", cmd_temperature), ("label", cmd_label), ("filter", cmd_filter)):
        s = sub.add_parser(name)
        s.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
        s.add_argument("--quantize", default=None, help="'4bit' for 7B teachers on a T4")
        s.add_argument("--dtype", default="auto")
        s.add_argument("--batch-size", type=int, default=16)
        s.set_defaults(fn=fn)
        if name == "temperature":
            s.add_argument("--data", default="data_train")
            s.add_argument("--datasets", default="boolq,mnli,ag_news,mcp_train")
            s.add_argument("--n", type=int, default=200, help="gold items per dataset")
            s.add_argument("--out", default="runs/teacher_T.json")
        else:
            s.add_argument("--inp", required=True)
            s.add_argument("--out", required=True)
            s.add_argument("--temperature-file", default=None)
            s.add_argument("--temperature", type=float, default=1.0)
            s.add_argument("--shard", default=None, help="i/n, e.g. 0/2 on GPU 0 and 1/2 on GPU 1")
        if name == "filter":
            s.add_argument("--max-yes", type=float, default=0.3, help="keep a gold 'no' only if teacher P(yes) is below this")
            s.add_argument("--balance", action="store_true", help="downsample to equal yes/no counts")
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
