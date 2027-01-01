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

Phase 5 softens per question type. One pooled T (5.83) flattened graded-scale targets until the top
answer carried only 0.44-0.65 of the weight, and OS1 learned to answer "one step milder". Now
`temperature` also fits one T per question type that has gold items (yes/no, choice). Score (graded)
questions have no gold training items, so they take the choice T and are then sharpened: the target
mixes the softened distribution with the teacher's top answer (`--score-mix`, default 0.5).
`retemper` applies this to soft labels that were already stored at the pooled T, without running the
teacher again (the raw teacher distribution is recovered as soft ** T_old):

    python -m os1.label retemper --temperature-file runs/teacher_T_types.json \
        --inp data_train/tasks_train.jsonl --out data_train/tasks_train.jsonl

OS1 qfirst adds `keep`: a released OS1 labels its own training items before a new format is trained, and
the target becomes a mix of its answer distribution and the gold answer. Gold labels are KEPT. The new
model then learns the new prompt format while being pulled back to what the old one knew, which is what
was lost on the datasets neither was trained on (qfirst run: boolq -9, dbpedia -8 against OS1 v1.1).
Questions with more options than the old model's fast readout handles keep their plain gold label:

    python -m os1.label keep --adapter saxonx/os1-v1 --model Qwen/Qwen2.5-1.5B-Instruct \
        --inp data_train/boolq.jsonl --out data_keep/boolq.jsonl --mix 0.5 --max-options 26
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


def fit_temperatures_by_type(probs: list[list[float]], labels: list[int], qtypes: list[str],
                             min_items: int = 50) -> dict[str, float]:
    """One temperature per question type with at least `min_items` gold items."""
    out: dict[str, float] = {}
    for qt in sorted(set(qtypes)):
        idx = [i for i, q in enumerate(qtypes) if q == qt]
        if len(idx) >= min_items:
            out[qt] = fit_pooled_temperature([probs[i] for i in idx], [labels[i] for i in idx])
    return out


def resolve_temperature(qtype: str, temps: dict[str, Any]) -> float:
    """T for one question type: its own fitted T, else (score) the choice T, else the pooled T."""
    by_type = temps.get("by_type") or {}
    if qtype in by_type:
        return float(by_type[qtype])
    if qtype == "score" and "choice" in by_type:
        return float(by_type["choice"])
    return float(temps["temperature"])


def soften(raw: list[float] | np.ndarray, qtype: str, temps: dict[str, Any], score_mix: float = 0.5) -> list[float]:
    """Teacher distribution -> training target for one question (temperature, then score sharpening)."""
    T = resolve_temperature(qtype, temps)
    p = apply_temperature(np.asarray([raw], dtype=float), T)[0]
    if qtype == "score" and score_mix > 0:
        top = np.zeros_like(p)
        top[int(np.argmax(raw))] = 1.0
        p = (1.0 - score_mix) * p + score_mix * top
    return (p / p.sum()).tolist()


def unsoften(soft: list[float], T_old: float) -> np.ndarray:
    """Invert a stored softmax(log p / T_old): p is proportional to soft ** T_old."""
    lp = np.log(np.clip(np.asarray(soft, dtype=float), 1e-300, 1.0)) * T_old
    lp -= lp.max()
    p = np.exp(lp)
    return p / p.sum()


def retemper_items(items: list[Item], temps: dict[str, Any], score_mix: float = 0.5) -> tuple[list[Item], dict]:
    """Re-soften stored teacher labels (meta soft + teacher_T) with per-type temperatures."""
    out, stats = [], {"retempered": 0, "unchanged": 0, "top_weight_before": {}, "top_weight_after": {}}
    before: dict[str, list[float]] = {}
    after: dict[str, list[float]] = {}
    for it in items:
        soft = it.meta.get("soft")
        if not soft or "teacher_T" not in it.meta:
            out.append(it)
            stats["unchanged"] += 1
            continue
        qt = it.question.type
        raw = unsoften(soft, float(it.meta["teacher_T"]))
        new = soften(raw, qt, temps, score_mix)
        meta = dict(it.meta)
        meta.update(soft=new, teacher_T=resolve_temperature(qt, temps), soft_from_T=float(it.meta["teacher_T"]),
                    score_mix=score_mix if qt == "score" else 0.0)
        out.append(Item(it.id, it.dataset, it.state, it.question, int(np.argmax(new)), it.domain, meta))
        before.setdefault(qt, []).append(max(soft))
        after.setdefault(qt, []).append(max(new))
        stats["retempered"] += 1
    stats["top_weight_before"] = {k: round(float(np.mean(v)), 3) for k, v in before.items()}
    stats["top_weight_after"] = {k: round(float(np.mean(v)), 3) for k, v in after.items()}
    return out, stats


def group_by_state(items: list[Item]) -> "OrderedDict[str, list[Item]]":
    groups: "OrderedDict[str, list[Item]]" = OrderedDict()
    for it in items:
        groups.setdefault(json.dumps(it.state, sort_keys=True, default=str), []).append(it)
    return groups


def label_items(engine: DecisionEngine, items: list[Item], temperature: float | dict[str, Any] = 1.0,
                progress: bool = True, score_mix: float = 0.0) -> list[Item]:
    """Teacher-label items in place; every question about one state goes through the engine together."""
    groups = group_by_state(items)
    t0, out = time.perf_counter(), []
    for gi, group in enumerate(groups.values(), start=1):
        res = engine.answer(group[0].state, {it.id: it.question for it in group})
        for it in group:
            if isinstance(temperature, dict):  # per-type temperatures (Phase 5)
                T = resolve_temperature(it.question.type, temperature)
                p = soften(res.probs[it.id], it.question.type, temperature, score_mix)
            else:
                T = temperature
                p = apply_temperature(np.asarray([res.probs[it.id]]), temperature)[0].tolist()
            meta = {k: v for k, v in it.meta.items() if k != "unlabeled"}
            meta.update(soft=p, teacher=engine.model_name, teacher_T=T)
            out.append(Item(it.id, it.dataset, it.state, it.question, int(np.argmax(p)), it.domain, meta))
        if progress and (gi % 25 == 0 or gi == len(groups)):
            el = time.perf_counter() - t0
            print(f"\rlabelled {gi}/{len(groups)} states ({len(out)} questions) "
                  f"{el / gi:.2f}s/state eta {(len(groups) - gi) * el / gi / 60:.1f} min   ",
                  end="", file=sys.stderr, flush=True)
    if progress:
        print(file=sys.stderr)
    return out


def keep_items(engine: DecisionEngine, items: list[Item], mix: float = 0.5, max_options: int = 26,
               progress: bool = True) -> tuple[list[Item], dict[str, Any]]:
    """Soft targets = mix * the model's own distribution + (1 - mix) * one-hot gold; labels stay gold.
    Items whose question has more than max_options options are returned unchanged."""
    todo = [it for it in items if it.question.type == "noul" or len(it.question.options or []) <= max_options]
    skip = {it.id for it in items} - {it.id for it in todo}
    soft: dict[str, list[float]] = {}
    groups = group_by_state(todo)
    t0, agree = time.perf_counter(), 0
    for gi, group in enumerate(groups.values(), start=1):
        res = engine.answer(group[0].state, {it.id: it.question for it in group})
        for it in group:
            p = np.asarray(res.probs[it.id], dtype=float)
            agree += int(np.argmax(p)) == it.label
            gold = np.zeros_like(p)
            gold[it.label] = 1.0
            soft[it.id] = (mix * p + (1.0 - mix) * gold).tolist()
        if progress and (gi % 100 == 0 or gi == len(groups)):
            el = time.perf_counter() - t0
            print(f"\rkept {gi}/{len(groups)} states {el / gi:.3f}s/state eta {(len(groups) - gi) * el / gi / 60:.1f} min   ",
                  end="", file=sys.stderr, flush=True)
    if progress and groups:
        print(file=sys.stderr)
    out = []
    for it in items:
        if it.id in soft:
            it = Item(it.id, it.dataset, it.state, it.question, it.label, it.domain,
                      {**it.meta, "soft": soft[it.id], "teacher": engine.model_name, "keep_mix": mix})
        out.append(it)
    stats = {"labelled": len(soft), "unchanged": len(skip), "teacher_agrees_with_gold": agree / max(len(soft), 1)}
    return out, stats


def hard_items(engine: DecisionEngine, items: list[Item], unsure_below: float = 0.6,
               progress: bool = True) -> tuple[list[Item], dict[str, Any]]:
    """The items a released OS1 gets wrong or is unsure about (top probability below unsure_below), with
    their gold labels. Added to training as an extra set, they are seen twice: hard-example mining. It
    teaches the model where its confidence was misplaced, which is what confidence ranking (AURC) measures."""
    groups = group_by_state(items)
    hard: list[Item] = []
    wrong = unsure = 0
    t0 = time.perf_counter()
    for gi, group in enumerate(groups.values(), start=1):
        res = engine.answer(group[0].state, {it.id: it.question for it in group})
        for it in group:
            p = np.asarray(res.probs[it.id], dtype=float)
            top = int(np.argmax(p))
            is_wrong, is_unsure = top != it.label, float(p[top]) < unsure_below
            if is_wrong or is_unsure:
                wrong += is_wrong
                unsure += (not is_wrong) and is_unsure
                hard.append(Item(f"{it.id}::hard", f"{it.dataset}_hard", it.state, it.question, it.label, it.domain,
                                 {**it.meta, "hard": {"p_gold": round(float(p[it.label]), 4), "p_top": round(float(p[top]), 4),
                                                      "wrong": bool(is_wrong)}}))
        if progress and (gi % 100 == 0 or gi == len(groups)):
            el = time.perf_counter() - t0
            print(f"\rchecked {gi}/{len(groups)} states {el / gi:.3f}s/state eta {(len(groups) - gi) * el / gi / 60:.1f} min   ",
                  end="", file=sys.stderr, flush=True)
    if progress and groups:
        print(file=sys.stderr)
    return hard, {"checked": len(items), "wrong": wrong, "unsure": unsure}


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
    qtypes = [it.question.type for it in items]
    by_type = fit_temperatures_by_type(probs, labels, qtypes) if a.per_type else {}
    acc = float(np.mean([int(np.argmax(p) == y) for p, y in zip(probs, labels)]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    rec = {"teacher": eng.model_name, "temperature": T, "n": len(items), "accuracy": acc, "datasets": a.datasets}
    if by_type:
        rec["by_type"] = by_type
        rec["n_by_type"] = {q: qtypes.count(q) for q in by_type}
    Path(a.out).write_text(json.dumps(rec, indent=2), encoding="utf-8")
    extra = "".join(f", {q} T = {t:.2f}" for q, t in by_type.items())
    print(f"teacher {eng.model_name}: accuracy {acc:.3f} on {len(items)} gold items, pooled T = {T:.2f}{extra} -> {a.out}")


def _temps(a: argparse.Namespace) -> float | dict[str, Any]:
    """The temperature file's per-type temperatures if it has them, else its pooled T (or --temperature)."""
    if not a.temperature_file:
        return a.temperature
    rec = json.loads(Path(a.temperature_file).read_text())
    return rec if rec.get("by_type") else rec["temperature"]


def cmd_label(a: argparse.Namespace) -> None:
    T = _temps(a)
    items = shard(load_items(a.inp), a.shard)
    eng = _engine(a)
    shown = ", ".join(f"{q} {t:.2f}" for q, t in T["by_type"].items()) if isinstance(T, dict) else f"{T:.2f}"
    print(f"labelling {len(items)} questions with {eng.model_name} at T = {shown}", file=sys.stderr)
    if a.rubric:  # label with the annotators' level definitions in the prompt, keep the plain question
        from os1.checkset import anchor_item

        plain = {it.id: it.question for it in items}
        out = label_items(eng, [anchor_item(it, examples=a.rubric == "examples") for it in items], T,
                          score_mix=a.score_mix)
        out = [Item(it.id, it.dataset, it.state, plain[it.id], it.label, it.domain, {**it.meta, "teacher_rubric": a.rubric})
               for it in out]
    else:
        out = label_items(eng, items, T, score_mix=a.score_mix)
    n = write_jsonl(a.out, (it.to_dict() for it in out))
    print(f"wrote {n} labelled questions to {a.out}")


def cmd_keep(a: argparse.Namespace) -> None:
    items = shard(load_items(a.inp), a.shard)
    eng = DecisionEngine.load("os1", a.model, adapter=a.adapter, dtype=a.dtype)
    print(f"{eng.model_name} labels {len(items)} of its own training items (mix {a.mix})", file=sys.stderr)
    out, stats = keep_items(eng, items, a.mix, a.max_options)
    n = write_jsonl(a.out, (it.to_dict() for it in out))
    print(f"{a.inp}: {stats['labelled']} soft targets, {stats['unchanged']} kept gold only "
          f"(the model agrees with gold on {stats['teacher_agrees_with_gold']:.1%}) -> {n} written to {a.out}")


def cmd_hard(a: argparse.Namespace) -> None:
    items = shard(load_items(a.inp), a.shard)
    eng = DecisionEngine.load("os1", a.model, adapter=a.adapter, dtype=a.dtype)
    hard, st = hard_items(eng, items, a.unsure_below)
    n = write_jsonl(a.out, (it.to_dict() for it in hard))
    print(f"{a.inp}: {st['checked']} checked, {st['wrong']} wrong, {st['unsure']} right but unsure "
          f"(top < {a.unsure_below}) -> {n} hard items written to {a.out}")


def cmd_filter(a: argparse.Namespace) -> None:
    items = shard(load_items(a.inp), a.shard)
    if any(it.question.type != "noul" for it in items):
        raise SystemExit("filter is for yes/no (noul) datasets")
    T = _temps(a)
    for it in items:
        it.meta["gold"] = it.label
    eng = _engine(a)
    shown = f"{resolve_temperature('noul', T):.2f}" if isinstance(T, dict) else f"{T:.2f}"
    print(f"teacher-checking {len(items)} gold items with {eng.model_name} (T = {shown})", file=sys.stderr)
    out, stats = filter_negatives(label_items(eng, items, T), a.max_yes, a.balance)
    n = write_jsonl(a.out, (it.to_dict() for it in out))
    print(f"{stats} -> wrote {n} items to {a.out}")


def cmd_retemper(a: argparse.Namespace) -> None:
    temps = json.loads(Path(a.temperature_file).read_text())
    if not temps.get("by_type"):
        raise SystemExit(f"{a.temperature_file} has no per-type temperatures - run `temperature --per-type` first")
    out, stats = retemper_items(load_items(a.inp), temps, a.score_mix)
    n = write_jsonl(a.out, (it.to_dict() for it in out))
    print(f"retempered {stats['retempered']} questions ({stats['unchanged']} without stored soft labels kept as they "
          f"were) -> {n} written to {a.out}")
    print(f"mean weight on the top answer, before -> after: "
          + ", ".join(f"{q} {stats['top_weight_before'][q]:.2f} -> {stats['top_weight_after'][q]:.2f}"
                      for q in sorted(stats["top_weight_after"])))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="os1.label", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    r = sub.add_parser("retemper", help="re-soften stored teacher labels with per-type temperatures (no GPU)")
    r.add_argument("--inp", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--temperature-file", required=True)
    r.add_argument("--score-mix", type=float, default=0.5, help="weight of the teacher's top answer in score targets")
    r.set_defaults(fn=cmd_retemper)
    k = sub.add_parser("keep", help="mix a released OS1's own answers into its training targets (gold kept)")
    k.add_argument("--adapter", required=True, help="the OS1 to keep close to, e.g. saxonx/os1-v1")
    k.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    k.add_argument("--dtype", default="auto")
    k.add_argument("--inp", required=True)
    k.add_argument("--out", required=True)
    k.add_argument("--mix", type=float, default=0.5, help="weight of the model's own distribution in the target")
    k.add_argument("--max-options", type=int, default=26, help="questions with more options keep their gold label")
    k.add_argument("--shard", default=None, help="i/n, e.g. 0/2 on GPU 0 and 1/2 on GPU 1")
    k.set_defaults(fn=cmd_keep)
    h = sub.add_parser("hard", help="items a released OS1 gets wrong or is unsure about (gold labels kept)")
    h.add_argument("--adapter", required=True)
    h.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    h.add_argument("--dtype", default="auto")
    h.add_argument("--inp", required=True)
    h.add_argument("--out", required=True)
    h.add_argument("--unsure-below", type=float, default=0.6)
    h.add_argument("--shard", default=None)
    h.set_defaults(fn=cmd_hard)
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
            s.add_argument("--per-type", action="store_true", help="also fit one T per question type (Phase 5)")
        else:
            s.add_argument("--inp", required=True)
            s.add_argument("--out", required=True)
            s.add_argument("--temperature-file", default=None)
            s.add_argument("--temperature", type=float, default=1.0)
            s.add_argument("--shard", default=None, help="i/n, e.g. 0/2 on GPU 0 and 1/2 on GPU 1")
            s.add_argument("--rubric", nargs="?", const="defs", default=None, choices=["defs", "examples"],
                           help="label: put the check-set level definitions (and with 'examples', one worked example "
                                "per level) in the teacher's prompt; the student is still trained on the plain question")
            s.add_argument("--score-mix", type=float, default=0.0,
                           help="label: with per-type temperatures, weight of the top answer in score targets")
        if name == "filter":
            s.add_argument("--max-yes", type=float, default=0.3, help="keep a gold 'no' only if teacher P(yes) is below this")
            s.add_argument("--balance", action="store_true", help="downsample to equal yes/no counts")
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
