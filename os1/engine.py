"""Multi-question engine: read one state once, answer many typed questions.

This is the defining System One property (Jev: "questions are evaluated in parallel against
the same state; adding questions barely changes response time"). Every question's prompt is
built exactly as the single-question backends build it; the longest token prefix shared by
all of them (chat header + system prompt + the state) is run through the model ONCE, and each
question then only processes its own remaining tokens and its options. The token sequences are
identical to scoring each question separately, so the probabilities are the same (tested).

    from os1.engine import DecisionEngine
    eng = DecisionEngine.load("os1", "Qwen/Qwen2.5-1.5B-Instruct", adapter="runs/os1-v0/adapter")
    res = eng.answer(state, {"unsafe": Question("noul", "Is this tool call unsafe?"),
                             "category": Question("choice", "Which risk category?", [...])})
    res.probs["unsafe"]   -> [p_no, p_yes]

Benchmark the saving (separate prompts vs shared state):
    python -m os1.engine --backend hf --model Qwen/Qwen2.5-0.5B-Instruct --file data/ag_news.jsonl --questions 1,4,8
"""

from __future__ import annotations

import argparse
import copy
import math
import statistics
import time
from dataclasses import dataclass, field
from typing import Any

from sysonebench.backends import HFLocalBackend, chat_prefix_ids, make_backend
from sysonebench.prompts import text_prompt
from sysonebench.schema import Item, Question, load_items, normalize


@dataclass
class EngineResult:
    probs: dict[str, list[float]]
    shared_tokens: int = 0
    total_prompt_tokens: int = 0  # what separate per-question prompts would have processed
    latency_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


def common_prefix_len(seqs: list[list[int]]) -> int:
    if not seqs:
        return 0
    n = min(map(len, seqs))
    first = seqs[0]
    for i in range(n):
        t = first[i]
        if any(s[i] != t for s in seqs[1:]):
            return i
    return n


class DecisionEngine:
    def __init__(self, backend: HFLocalBackend) -> None:
        self.be = backend

    @classmethod
    def load(cls, backend: str, model: str, **kwargs: Any) -> "DecisionEngine":
        be = make_backend(backend, model=model, **kwargs)
        if not isinstance(be, HFLocalBackend):
            raise ValueError("the engine runs local model backends (hf, os1)")
        return cls(be)

    @property
    def model_name(self) -> str:
        return self.be.model

    def answer(self, state: str | dict, questions: dict[str, Question]) -> EngineResult:
        if not questions:
            return EngineResult(probs={})
        be, torch = self.be, self.be.torch
        t0 = time.perf_counter()
        prefixes: dict[str, list[int]] = {}
        conts: dict[str, list[list[int]]] = {}
        for qid, q in questions.items():
            prompt, answers = text_prompt(Item(qid, "engine", state, q, 0))
            prefixes[qid] = chat_prefix_ids(be.tok, prompt)
            conts[qid] = [be.tok(a, add_special_tokens=False)["input_ids"] for a in answers]

        # Keep at least one own token per question, so each question gets its own last-position logits.
        shared = min(common_prefix_len(list(prefixes.values())), min(map(len, prefixes.values())) - 1)
        shared = max(shared, 0)
        any_prefix = next(iter(prefixes.values()))
        probs: dict[str, list[float]] = {}
        with torch.inference_mode():
            shared_cache = None
            if shared:
                out = be.lm(input_ids=torch.tensor([any_prefix[:shared]], device=be.device), use_cache=True,
                            **be._keep_last())
                shared_cache = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
            for qid, prefix in prefixes.items():
                own = prefix[shared:]
                kw = dict(be._keep_last())
                if shared_cache is not None:
                    kw[be._cache_kw()] = copy.deepcopy(shared_cache)
                out = be.lm(input_ids=torch.tensor([own], device=be.device), use_cache=True, **kw)
                first_logp = torch.log_softmax(out.logits[0, -1].float(), dim=-1).cpu()
                cache = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
                scores = be._score_conts(first_logp, cache, len(prefix), conts[qid])
                if any(math.isnan(x) or math.isinf(x) for x in scores):
                    raise FloatingPointError(f"non-finite scores for question {qid!r}; retry with dtype float32")
                m = max(scores)
                probs[qid] = normalize([math.exp(x - m) for x in scores])
        return EngineResult(probs=probs, shared_tokens=shared,
                            total_prompt_tokens=sum(map(len, prefixes.values())),
                            latency_ms=(time.perf_counter() - t0) * 1000.0)


# ---------- latency benchmark ----------

def question_variants(q: Question, n: int) -> dict[str, Question]:
    """n distinct questions of the same shape, to measure cost as questions are added."""
    return {f"q{i}": Question(q.type, f"{q.instructions} (check {i + 1})", q.options) for i in range(n)}


def bench(engine: DecisionEngine, items: list[Item], counts: list[int]) -> list[dict[str, float]]:
    rows = []
    for n in counts:
        sep_ms, eng_ms = [], []
        for it in items:
            qs = question_variants(it.question, n)
            t0 = time.perf_counter()
            for qid, q in qs.items():  # what a single-question API does: re-read the state every time
                engine.be.predict(Item(qid, "bench", it.state, q, 0))
            sep_ms.append((time.perf_counter() - t0) * 1000)
            eng_ms.append(engine.answer(it.state, qs).latency_ms)
        rows.append({"questions": n, "separate_ms": statistics.median(sep_ms), "engine_ms": statistics.median(eng_ms),
                     "speedup": statistics.median(sep_ms) / max(statistics.median(eng_ms), 1e-9)})
    return rows


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="os1.engine", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", default="hf", choices=["hf", "os1"])
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", default=None)
    p.add_argument("--file", required=True, help="a dataset .jsonl to take states from")
    p.add_argument("--n-items", type=int, default=10)
    p.add_argument("--questions", default="1,4,8", help="question counts to time, comma separated")
    p.add_argument("--dtype", default="auto")
    a = p.parse_args(argv)
    kw: dict[str, Any] = {"dtype": a.dtype}
    if a.backend == "os1":
        kw["adapter"] = a.adapter
    eng = DecisionEngine.load(a.backend, a.model, **kw)
    items = load_items(a.file)[: a.n_items]
    engine_warm = eng.answer(items[0].state, {"w": items[0].question})  # load kernels / caches
    del engine_warm
    rows = bench(eng, items, [int(x) for x in a.questions.split(",")])
    print(f"model {eng.model_name}, {len(items)} states from {a.file} (median ms per state)")
    print("| Questions | Separate prompts (ms) | Shared state (ms) | Speedup |")
    print("| --- | --- | --- | --- |")
    for r in rows:
        print(f"| {r['questions']} | {r['separate_ms']:.0f} | {r['engine_ms']:.0f} | {r['speedup']:.2f}x |")


if __name__ == "__main__":
    main()
