"""Run a backend over dataset files, with repeats, resume, and per-call latency."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from .backends import Backend
from .schema import Item, Prediction, read_jsonl, write_jsonl


def _one(backend: Backend, item: Item, run: int) -> Prediction:
    t0 = time.perf_counter()
    probs, approx, err = None, False, None
    try:
        probs, approx = backend.predict(item)
        if len(probs) != item.question.n_outcomes:
            raise ValueError(f"backend returned {len(probs)} probs for {item.question.n_outcomes} outcomes")
    except Exception as e:  # recorded, never fatal: one bad item must not kill a long run
        probs, err = None, f"{type(e).__name__}: {e}"[:500]
    ms = (time.perf_counter() - t0) * 1000.0
    return Prediction(item_id=item.id, dataset=item.dataset, qtype=item.question.type,
                      label=item.label, backend=backend.name, model=backend.model, run=run,
                      probs=probs, latency_ms=ms, error=err, approx=approx)


def done_keys(out: Path) -> set[tuple[str, int]]:
    if not out.exists():
        return set()
    return {(d["item_id"], d["run"]) for d in read_jsonl(out) if d.get("error") is None}


def run(backend: Backend, items: list[Item], out: str | Path, repeats: int = 3,
        concurrency: int = 1, progress: Callable[[int, int], None] | None = None) -> int:
    """Predict every item ``repeats`` times; append to ``out``; skip work already done.

    Keep ``concurrency=1`` when measuring latency, so calls do not queue behind each other.
    Failed items are retried on the next invocation.
    """
    out = Path(out)
    skip = done_keys(out)
    todo = [(it, r) for r in range(repeats) for it in items if (it.id, r) not in skip]
    total, n = len(todo), 0
    if concurrency <= 1:
        for it, r in todo:
            write_jsonl(out, [_one(backend, it, r).to_dict()], append=True)
            n += 1
            if progress:
                progress(n, total)
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for p in pool.map(lambda x: _one(backend, *x), todo):
                write_jsonl(out, [p.to_dict()], append=True)
                n += 1
                if progress:
                    progress(n, total)
    return n
