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
from collections import OrderedDict
import math
import statistics
import time
from dataclasses import dataclass, field
from typing import Any

from sysonebench.backends import GGUFBackend, HFLocalBackend, chat_prefix_ids, make_backend
from sysonebench.prompts import qfirst_answer_ids, qfirst_fits, qfirst_parts, qfirst_state_ids, readout_prompt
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
    def __init__(self, backend: HFLocalBackend | GGUFBackend, qcache_size: int = 16, qfirst_packed: bool = True) -> None:
        self.be = backend
        # questions-first: the encoded question block per distinct question set (it is the same on every call)
        self._qcache: "OrderedDict[tuple, tuple]" = OrderedDict()
        self.qcache_size = qcache_size
        self.qfirst_packed = qfirst_packed  # state + all question rows in one pass (falls back if refused)

    @classmethod
    def load(cls, backend: str, model: str, **kwargs: Any) -> "DecisionEngine":
        be = make_backend(backend, model=model, **kwargs)
        if not isinstance(be, (HFLocalBackend, GGUFBackend)):
            raise ValueError("the engine runs local model backends (hf, os1, gguf)")
        return cls(be)

    @property
    def model_name(self) -> str:
        return self.be.model

    def answer(self, state: str | dict, questions: dict[str, Question], batched: bool = True) -> EngineResult:
        """batched=True: a fixed number of forward passes however many questions there are
        (shared state, all questions' own tokens together, all options together).
        batched=False: questions one after another on the shared state (reference path)."""
        if not questions:
            return EngineResult(probs={})
        if isinstance(self.be, GGUFBackend):  # llama.cpp re-uses its own KV cache across questions
            return self._answer_gguf(state, questions)
        if batched and getattr(self.be, "readout", "text") == "qfirst" and len(questions) > 1:
            return self._answer_qfirst_all(state, questions)
        if batched and len(questions) == 1 and hasattr(self.be, "predict"):
            # One question: a single pass over the whole prompt beats splitting it into a shared part
            # and an own part (measured on a T4: 40 ms against 72 ms for OS1 v1).
            (qid, q), = questions.items()
            t0 = time.perf_counter()
            probs, _ = self.be.predict(Item(qid, "engine", state, q, 0))
            return EngineResult(probs={qid: list(probs)}, latency_ms=(time.perf_counter() - t0) * 1000)
        if batched:
            return self._answer_batched(state, questions)
        return self._answer_sequential(state, questions)

    def _answer_qfirst_all(self, state: str | dict, questions: dict[str, Question]) -> EngineResult:
        """Questions-first adapters: questions with up to 26 options go through the cached block; any
        with more (banking77-sized) through the option-text path."""
        t0 = time.perf_counter()
        fit = {k: q for k, q in questions.items() if qfirst_fits(q)}
        rest = {k: q for k, q in questions.items() if k not in fit}
        probs: dict[str, list[float]] = {}
        extra: dict[str, Any] = {"batched": True, "qfirst": len(fit)}
        if len(fit) == 1 and not rest:
            (qid, q), = fit.items()
            probs[qid] = list(self.be.predict(Item(qid, "engine", state, q, 0))[0])
        elif fit:
            res = self._answer_qfirst(state, fit)
            probs.update(res.probs)
            extra["qcache_hit"] = res.extra.get("qcache_hit")
            extra["packed"] = res.extra.get("packed")
        if rest:
            probs.update((self._answer_batched(state, rest) if len(rest) > 1 else
                          EngineResult(probs={k: list(self.be.predict(Item(k, "engine", state, q, 0))[0])
                                              for k, q in rest.items()})).probs)
        return EngineResult(probs=probs, latency_ms=(time.perf_counter() - t0) * 1000.0, extra=extra)

    def _answer_qfirst(self, state: str | dict, questions: dict[str, Question]) -> EngineResult:
        """Three steps, the first one cached per question set:
        1. the question block (system prompt + every question and its lettered options), encoded once;
        2. the state on top of a copy of that cache (the only per-call work that grows with input size);
        3. one short row per question ("Q3:") in a single batch; its next token is the answer letter."""
        be, torch = self.be, self.be.torch
        dev = be.device
        t0 = time.perf_counter()
        qids = list(questions)
        qs = [questions[k] for k in qids]
        key = tuple((q.type, q.instructions, tuple(q.options or ())) for q in qs)
        cache_kw = be._cache_kw()
        entry = self._qcache.get(key)
        hit = entry is not None
        with torch.inference_mode():
            if entry is None:
                prefix, _, sufs = qfirst_parts(be.tok, qs, "")
                out = be.lm(input_ids=torch.tensor([prefix], device=dev), use_cache=True, **be._keep_last())
                pcache = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
                entry = (len(prefix), pcache, sufs, [qfirst_answer_ids(be.tok, q) for q in qs])
                self._qcache[key] = entry
                while len(self._qcache) > self.qcache_size:
                    self._qcache.popitem(last=False)
            else:
                self._qcache.move_to_end(key)
            n_prefix, pcache, sufs, ans = entry
            s_ids = qfirst_state_ids(be.tok, state)
            if self.qfirst_packed:
                try:
                    logits = self._qfirst_packed_logits(pcache, n_prefix, s_ids, sufs)
                    return self._qfirst_result(qids, sufs, ans, logits, n_prefix + len(s_ids), t0, hit, True)
                except FloatingPointError:
                    raise
                except Exception:  # an architecture that refuses custom 4D masks: use the two-pass path
                    self.qfirst_packed = False
                    if pcache.get_seq_length() != n_prefix:  # never reuse a block cache left dirty
                        self._qcache.pop(key, None)
                        return self._answer_qfirst(state, questions)
            cache = copy.deepcopy(pcache)  # the cached block stays untouched for the next call
            out = be.lm(input_ids=torch.tensor([s_ids], device=dev), use_cache=True, **be._keep_last(),
                        **{cache_kw: cache})
            cache = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
            Q, P = len(qs), n_prefix + len(s_ids)
            cache.batch_repeat_interleave(Q)
            Ls = max(map(len, sufs))
            ids = torch.full((Q, Ls), be._pad_id(), dtype=torch.long)
            att = torch.zeros((Q, P + Ls), dtype=torch.long)
            att[:, :P] = 1
            for i, sfx in enumerate(sufs):
                ids[i, : len(sfx)] = torch.tensor(sfx)
                att[i, P : P + len(sfx)] = 1
            pos = (P + torch.arange(Ls)).unsqueeze(0).expand(Q, Ls)
            logits = be.lm(input_ids=ids.to(dev), attention_mask=att.to(dev), position_ids=pos.to(dev),
                           use_cache=True, **{cache_kw: cache}).logits.float()
        last = torch.stack([logits[i, len(sufs[i]) - 1] for i in range(len(qids))])
        return self._qfirst_result(qids, sufs, ans, last, P, t0, hit, False)

    def _qfirst_packed_logits(self, pcache, n_prefix: int, s_ids: list[int], sufs: list[list[int]]):
        """State and every question row in ONE forward pass. A 4D mask lets each row see the cached block,
        the state and its own tokens, but not the other rows; rows reuse the same positions, exactly as if
        each were its own sequence. One pass instead of two halves the fixed per-pass cost (about 35-40 ms
        for a 1.5B model on a T4), and nothing is copied: the block's cache is cropped back afterwards."""
        be, torch = self.be, self.be.torch
        dev = be.device
        Ls = len(s_ids)
        flat = list(s_ids)
        pos = list(range(n_prefix, n_prefix + Ls))
        spans, last_idx = [], []
        for sfx in sufs:
            start = len(flat)
            flat += sfx
            pos += range(n_prefix + Ls, n_prefix + Ls + len(sfx))
            spans.append((start, len(flat)))
            last_idx.append(len(flat) - 1)
        T = len(flat)
        allow = torch.zeros((T, n_prefix + T), dtype=torch.bool)
        allow[:, :n_prefix] = True  # everything sees the cached question block
        allow[:, n_prefix:n_prefix + Ls] = torch.tril(torch.ones((T, Ls), dtype=torch.bool), diagonal=0)
        allow[Ls:, n_prefix:n_prefix + Ls] = True  # rows see the whole state
        for a, b in spans:  # each row sees itself, causally
            allow[a:b, n_prefix + a:n_prefix + b] = torch.tril(torch.ones((b - a, b - a), dtype=torch.bool))
        mask = allow[None, None].to(dev)
        cache_kw = be._cache_kw()
        kw = {"logits_to_keep": torch.tensor(last_idx, device=dev)} if be._keep_last() else {}
        try:
            out = be.lm(input_ids=torch.tensor([flat], device=dev), attention_mask=mask,
                        position_ids=torch.tensor([pos], device=dev), use_cache=True, **kw, **{cache_kw: pcache})
            logits = out.logits[0].float()
            if logits.shape[0] != len(last_idx):
                logits = logits[torch.tensor(last_idx, device=logits.device)]
        finally:  # back to just the question block for the next call (negative = tokens to remove,
            extra_tokens = pcache.get_seq_length() - n_prefix  # which every transformers version accepts)
            if extra_tokens > 0:
                pcache.crop(-extra_tokens)
            if pcache.get_seq_length() != n_prefix:
                raise RuntimeError("question-block cache could not be restored")
        return logits

    def _qfirst_result(self, qids, sufs, ans, last_logits, n_tokens, t0, hit, packed) -> EngineResult:
        torch = self.be.torch
        probs: dict[str, list[float]] = {}
        for i, qid in enumerate(qids):
            lp = torch.log_softmax(last_logits[i], dim=-1).cpu()
            sc = [float(lp[t]) for t in ans[i]]
            if any(math.isnan(x) or math.isinf(x) for x in sc):
                raise FloatingPointError(f"non-finite scores for question {qid!r}; retry with dtype float32")
            m = max(sc)
            probs[qid] = normalize([math.exp(x - m) for x in sc])
        return EngineResult(probs=probs, total_prompt_tokens=n_tokens, latency_ms=(time.perf_counter() - t0) * 1000.0,
                            extra={"qcache_hit": hit, "packed": packed})

    def _prepare(self, state: str | dict, questions: dict[str, Question]):
        be = self.be
        prefixes: dict[str, list[int]] = {}
        conts: dict[str, list[list[int]]] = {}
        for qid, q in questions.items():
            prompt, answers = readout_prompt(Item(qid, "engine", state, q, 0), getattr(be, "readout", "text"))
            prefixes[qid] = chat_prefix_ids(be.tok, prompt)
            conts[qid] = [be.tok(a, add_special_tokens=False)["input_ids"] for a in answers]
        # Keep at least one own token per question, so each question gets its own last-position logits.
        shared = min(common_prefix_len(list(prefixes.values())), min(map(len, prefixes.values())) - 1)
        return prefixes, conts, max(shared, 0)

    def _answer_batched(self, state: str | dict, questions: dict[str, Question]) -> EngineResult:
        be, torch = self.be, self.be.torch
        dev = be.device
        t0 = time.perf_counter()
        prefixes, conts, shared = self._prepare(state, questions)
        qids = list(prefixes)
        own = [prefixes[q][shared:] for q in qids]
        n_own = [len(o) for o in own]
        Q, Ls = len(qids), max(n_own)
        pad = be._pad_id()
        cache_kw = be._cache_kw()
        with torch.inference_mode():
            cache = None
            if shared:
                out = be.lm(input_ids=torch.tensor([prefixes[qids[0]][:shared]], device=dev), use_cache=True,
                            **be._keep_last())
                cache = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
                cache.batch_repeat_interleave(Q)

            # Pass 2: every question's own tokens in one batch (right-padded).
            ids = torch.full((Q, Ls), pad, dtype=torch.long)
            att = torch.zeros((Q, shared + Ls), dtype=torch.long)
            att[:, :shared] = 1
            for i, o in enumerate(own):
                ids[i, : len(o)] = torch.tensor(o)
                att[i, shared : shared + len(o)] = 1
            pos = (shared + torch.arange(Ls)).unsqueeze(0).expand(Q, Ls)
            last = sorted(set(n - 1 for n in n_own))
            kw = {"logits_to_keep": torch.tensor(last, device=dev)} if be._keep_last() else {}
            if cache is not None:
                kw[cache_kw] = cache
            out = be.lm(input_ids=ids.to(dev), attention_mask=att.to(dev), position_ids=pos.to(dev),
                        use_cache=True, **kw)
            logits = out.logits.float()
            col = {p: (last.index(p) if kw.get("logits_to_keep") is not None else p) for p in last}
            first_logp = [torch.log_softmax(logits[i, col[n_own[i] - 1]], dim=-1).cpu() for i in range(Q)]
            qcache = getattr(out, "cache", None) or getattr(out, "past_key_values", None)

            # Pass 3: every option of every question, in chunks of batch_size rows.
            rows = [(qi, c) for qi, q in enumerate(qids) for c in conts[q]]
            scores = [float(first_logp[qi][c[0]]) for qi, c in rows]
            for s in range(0, len(rows), be.batch_size):
                chunk = rows[s : s + be.batch_size]
                Lo = max(len(c) - 1 for _, c in chunk)
                if Lo == 0:
                    continue
                b = len(chunk)
                oids = torch.full((b, Lo), pad, dtype=torch.long)
                oatt = torch.zeros((b, shared + Ls + Lo), dtype=torch.long)
                opos = torch.zeros((b, Lo), dtype=torch.long)
                for r, (qi, c) in enumerate(chunk):
                    feed = c[:-1]
                    oatt[r, : shared + n_own[qi]] = 1  # state + this question's real tokens, not its padding
                    if feed:
                        oids[r, : len(feed)] = torch.tensor(feed)
                        oatt[r, shared + Ls : shared + Ls + len(feed)] = 1
                    # positions continue from this question's own length, skipping the padding slots
                    opos[r] = shared + n_own[qi] + torch.arange(Lo)
                c_rows = copy.deepcopy(qcache)
                c_rows.batch_select_indices(torch.tensor([qi for qi, _ in chunk], device=dev))
                ologits = be.lm(input_ids=oids.to(dev), attention_mask=oatt.to(dev), position_ids=opos.to(dev),
                                use_cache=True, **{cache_kw: c_rows}).logits
                logp = torch.log_softmax(ologits.float(), dim=-1).cpu()
                for r, (_, c) in enumerate(chunk):
                    for j in range(1, len(c)):
                        scores[s + r] += float(logp[r, j - 1, c[j]])

        probs: dict[str, list[float]] = {}
        k = 0
        for q in qids:
            sc = scores[k : k + len(conts[q])]
            k += len(conts[q])
            if any(math.isnan(x) or math.isinf(x) for x in sc):
                raise FloatingPointError(f"non-finite scores for question {q!r}; retry with dtype float32")
            m = max(sc)
            probs[q] = normalize([math.exp(x - m) for x in sc])
        return EngineResult(probs=probs, shared_tokens=shared,
                            total_prompt_tokens=sum(map(len, prefixes.values())),
                            latency_ms=(time.perf_counter() - t0) * 1000.0, extra={"batched": True})

    def _answer_sequential(self, state: str | dict, questions: dict[str, Question]) -> EngineResult:
        be, torch = self.be, self.be.torch
        t0 = time.perf_counter()
        prefixes, conts, shared = self._prepare(state, questions)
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


    def _answer_gguf(self, state: str | dict, questions: dict[str, Question]) -> EngineResult:
        t0 = time.perf_counter()
        prefixes, conts, shared = self._prepare(state, questions)
        probs: dict[str, list[float]] = {}
        for qid, prefix in prefixes.items():
            scores = self.be.score_options(prefix, conts[qid])
            if any(math.isnan(x) or math.isinf(x) for x in scores):
                raise FloatingPointError(f"non-finite scores for question {qid!r}")
            m = max(scores)
            probs[qid] = normalize([math.exp(x - m) for x in scores])
        return EngineResult(probs=probs, shared_tokens=shared,
                            total_prompt_tokens=sum(map(len, prefixes.values())),
                            latency_ms=(time.perf_counter() - t0) * 1000.0)


# ---------- latency benchmark ----------

def question_variants(q: Question, n: int) -> dict[str, Question]:
    """n distinct questions of the same shape, to measure cost as questions are added."""
    return {f"q{i}": Question(q.type, f"{q.instructions} (check {i + 1})", q.options) for i in range(n)}


def mixed_questions(item: Item, n: int) -> dict[str, Question]:
    """n realistic, different questions about one state: the item's own question plus the task
    families that fit the state's kind (tool call or text), then numbered variants once those run out."""
    from os1.tasks import FAMILIES

    st = item.state
    kind = "tool_call" if isinstance(st, dict) and "tool_name" in st else "text"
    base = [item.question] + [f.question() for f in FAMILIES if f.kind == kind]
    out: dict[str, Question] = {}
    for i in range(n):
        q = base[i % len(base)]
        rnd = i // len(base)
        out[f"q{i}"] = q if rnd == 0 else Question(q.type, f"{q.instructions} (check {rnd + 1})", q.options)
    return out


def _pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, math.ceil(p * len(xs)) - 1))]


def bench(engine: DecisionEngine, items: list[Item], counts: list[int], mixed: bool = False,
          separate: bool = True) -> list[dict[str, float]]:
    rows = []
    make = mixed_questions if mixed else (lambda it, n: question_variants(it.question, n))
    for n in counts:
        sep_ms, eng_ms, bat_ms, hits = [], [], [], []
        for it in items:
            qs = make(it, n)
            if separate:
                t0 = time.perf_counter()
                for qid, q in qs.items():  # what a single-question API does: re-read the state every time
                    engine.be.predict(Item(qid, "bench", it.state, q, 0))
                sep_ms.append((time.perf_counter() - t0) * 1000)
            if not isinstance(engine.be, GGUFBackend):
                eng_ms.append(engine.answer(it.state, qs, batched=False).latency_ms)
            res = engine.answer(it.state, qs, batched=True)
            bat_ms.append(res.latency_ms)
            if mixed and "q0" in res.probs:  # q0 is the item's own question: right answer while asked among n
                p0 = res.probs["q0"]
                hits.append(int(p0.index(max(p0)) == it.label))
        med = lambda x: statistics.median(x) if x else float("nan")  # noqa: E731
        sep = med(sep_ms)
        rows.append({"questions": n, "separate_ms": sep, "engine_ms": med(eng_ms), "batched_ms": med(bat_ms),
                     "batched_p95_ms": _pct(bat_ms, 0.95), "speedup": sep / max(med(eng_ms), 1e-9),
                     "batched_speedup": sep / max(med(bat_ms), 1e-9),
                     "first_call_ms": bat_ms[0] if bat_ms else float("nan"),  # includes encoding the question block
                     "own_question_acc": (sum(hits) / len(hits)) if hits else float("nan")})
    return rows


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="os1.engine", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", default="hf", choices=["hf", "os1", "gguf"])
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", default=None)
    p.add_argument("--tokenizer", default=None, help="gguf: the Hugging Face tokenizer (default: the .gguf's folder)")
    p.add_argument("--quantize", default=None, help="hf/os1: '4bit' for 7B models on a T4")
    p.add_argument("--file", required=True, help="a dataset .jsonl to take states from")
    p.add_argument("--n-items", type=int, default=10)
    p.add_argument("--questions", default="1,4,8", help="question counts to time, comma separated")
    p.add_argument("--mixed", action="store_true", help="different realistic questions per state (task families)")
    p.add_argument("--no-separate", action="store_true", help="skip the one-call-per-question baseline")
    p.add_argument("--json", default=None, help="also write the rows to this .json file")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--two-pass", action="store_true",
                   help="questions-first adapters: state and question rows in two passes, not one (for comparison)")
    a = p.parse_args(argv)
    kw: dict[str, Any] = {}
    if a.backend == "gguf":
        kw["tokenizer"] = a.tokenizer
    else:
        kw["dtype"] = a.dtype
        if a.quantize:
            kw["quantize"] = a.quantize
    if a.backend == "os1":
        kw["adapter"] = a.adapter
    eng = DecisionEngine.load(a.backend, a.model, **kw)
    eng.qfirst_packed = not a.two_pass
    items = load_items(a.file)[: a.n_items]
    engine_warm = eng.answer(items[0].state, {"w": items[0].question})  # load kernels / caches
    del engine_warm
    rows = bench(eng, items, [int(x) for x in a.questions.split(",")], a.mixed, not a.no_separate)
    print(f"model {eng.model_name}, {len(items)} states from {a.file} "
          f"({'mixed task questions' if a.mixed else 'variants of one question'}; median ms per state)")
    print("| Questions | Separate prompts (ms) | Shared state, one by one (ms) | Shared state, batched p50 (ms) "
          "| Batched p95 (ms) | Speedup (batched) | Own question right |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        print(f"| {r['questions']} | {r['separate_ms']:.0f} | {r['engine_ms']:.0f} | {r['batched_ms']:.0f} "
              f"| {r['batched_p95_ms']:.0f} | {r['batched_speedup']:.2f}x | {r['own_question_acc']:.3f} |")
    if getattr(eng.be, "readout", "text") == "qfirst":
        print(f"questions-first: {'one pass' if eng.qfirst_packed else 'two passes'} per call; first call per "
              f"question set (encodes the block): " + ", ".join(f"{r['questions']}q {r['first_call_ms']:.0f} ms" for r in rows))
    if a.json:
        import json

        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"model": eng.model_name, "file": a.file, "mixed": a.mixed, "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
