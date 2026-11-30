"""Backends turn an Item into a probability distribution over its outcomes.

* ``uniform``  - harness smoke test; every outcome equally likely.
* ``openai``   - any OpenAI-compatible chat endpoint that returns token logprobs
                 (OpenAI, vLLM, LM Studio, llama.cpp server). Reads the first answer
                 token's top-20 logprobs. Exact up to 20 outcomes; 21-26 are marked
                 ``approx``; more than 26 is refused (use ``hf``).
* ``hf``       - a local Hugging Face causal LM. Scores the full text of every option,
                 so it is exact for any number of options (banking77, clinc150).
* ``jev``      - TypeSafe's hosted API (``POST /v1/systemone``).

Every backend returns ``(probs, approx)``; errors are raised and recorded by the runner.
"""

from __future__ import annotations

import math
import os
from typing import Any, Protocol

import httpx

from .prompts import SYSTEM, letter_prompt, text_prompt
from .schema import Item, normalize


class Backend(Protocol):
    name: str
    model: str

    def predict(self, item: Item) -> tuple[list[float], bool]: ...


class UniformBackend:
    name = "uniform"

    def __init__(self, model: str = "uniform", **_: Any) -> None:
        self.model = model

    def predict(self, item: Item) -> tuple[list[float], bool]:
        n = item.question.n_outcomes
        return [1.0 / n] * n, False


def _raw(r: httpx.Response) -> dict[str, Any]:
    """Status + body of the last HTTP call, kept for `sysonebench probe`."""
    try:
        body: Any = r.json()
    except ValueError:
        body = r.text[:2000]
    return {"status": r.status_code, "body": body}


def _tok_key(token: str) -> str:
    return token.strip().strip(".:)").lower()


class OpenAICompatBackend:
    """Label-probability readout from the first generated token."""

    name = "openai"
    TOP = 20

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None,
                 timeout: float = 60.0, client: httpx.Client | None = None, **_: Any) -> None:
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.client = client or httpx.Client(timeout=timeout)
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}

    def predict(self, item: Item) -> tuple[list[float], bool]:
        n = item.question.n_outcomes
        if n > 26:
            raise ValueError(f"{n} options: openai backend supports at most 26, use the hf backend")
        prompt, answers = letter_prompt(item)
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            "max_tokens": 1,
            "temperature": 0,
            "logprobs": True,
            "top_logprobs": self.TOP,
        }
        r = self.client.post(f"{self.base_url}/chat/completions", json=body, headers=self.headers)
        self.last_response = _raw(r)
        r.raise_for_status()
        content = r.json()["choices"][0]["logprobs"]["content"]
        if not content:
            raise ValueError("no logprobs returned")
        top = content[0]["top_logprobs"]

        want = {_tok_key(a): i for i, a in enumerate(answers)}
        mass = [0.0] * n
        for t in top:
            i = want.get(_tok_key(t["token"]))
            if i is not None:
                mass[i] += math.exp(t["logprob"])
        seen = sum(mass)
        if seen <= 0:
            raise ValueError("none of the answer tokens appeared in the top logprobs")
        # Mass the model put on other tokens is ignored: we renormalize over valid answers,
        # which is the standard label-probability readout.
        approx = n > self.TOP
        return normalize(mass), approx


class HFLocalBackend:
    """Exact option likelihoods from a local causal LM: P(option text | prompt).

    The prompt (state + question + option list) is run through the model ONCE per item;
    its key/value cache is then reused to score every option's continuation. With 77
    options this is ~77x less work than re-reading the prompt for each option.

    dtype "auto" means float32 on CPU (laptop CPUs emulate bfloat16 very slowly) and
    float16 on CUDA.
    """

    name = "hf"

    def __init__(self, model: str, device: str | None = None, batch_size: int = 32,
                 dtype: str = "auto", prefix_cache: bool = True, **_: Any) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:  # pragma: no cover - optional extra
            raise SystemExit("pip install 'sysonebench[hf]' for the hf backend") from e
        self.torch = torch
        self.model = model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model)
        if dtype == "auto":
            torch_dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        else:
            torch_dtype = getattr(torch, dtype)
        self.lm = AutoModelForCausalLM.from_pretrained(model, dtype=torch_dtype).to(self.device).eval()
        self.batch_size = batch_size
        self.prefix_cache = prefix_cache

    def _prefix_ids(self, prompt: str) -> list[int]:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        if getattr(self.tok, "chat_template", None):
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            text = f"{SYSTEM}\n\n{prompt}\n\nAnswer: "
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def predict(self, item: Item) -> tuple[list[float], bool]:
        prompt, answers = text_prompt(item)
        prefix = self._prefix_ids(prompt)
        conts = [self.tok(a, add_special_tokens=False)["input_ids"] for a in answers]
        if self.prefix_cache:
            scores = self._scores_cached(prefix, conts)
        else:
            scores = self._scores_full(prefix, conts)
        if any(math.isnan(x) or math.isinf(x) for x in scores):
            # fp16 overflow shows up here; fail loudly instead of normalize() hiding it as uniform
            raise FloatingPointError("non-finite option scores; retry with --dtype float32")
        m = max(scores)
        return normalize([math.exp(x - m) for x in scores]), False

    def _pad_id(self) -> int:
        return self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

    def _scores_cached(self, prefix: list[int], conts: list[list[int]]) -> list[float]:
        import copy

        torch = self.torch
        dev = self.device
        # transformers >=5.2x renamed past_key_values -> cache; support both.
        import inspect

        cache_kw = "cache" if "cache" in inspect.signature(self.lm.forward).parameters else "past_key_values"
        with torch.inference_mode():
            out = self.lm(input_ids=torch.tensor([prefix], device=dev), use_cache=True)
            first_logp = torch.log_softmax(out.logits[0, -1].float(), dim=-1).cpu()  # predicts option token 0
            base_cache = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
            scores: list[float] = []
            pad = self._pad_id()
            for s in range(0, len(conts), self.batch_size):
                chunk = conts[s : s + self.batch_size]
                # Token 0 of each option is scored from the prefix's last position.
                totals = [float(first_logp[c[0]]) for c in chunk]
                rest = [c[1:] for c in chunk]
                L = max(map(len, rest))
                if L:
                    b = len(chunk)
                    ids = torch.full((b, L), pad, dtype=torch.long)
                    att = torch.zeros((b, len(prefix) + L), dtype=torch.long)
                    att[:, : len(prefix)] = 1
                    for i, c in enumerate(chunk):
                        # feed c[0..n-2]; their logits predict c[1..n-1]
                        feed = c[:-1]
                        if feed:
                            ids[i, : len(feed)] = torch.tensor(feed)
                            att[i, len(prefix) : len(prefix) + len(feed)] = 1
                    cache = copy.deepcopy(base_cache)
                    cache.batch_repeat_interleave(b)
                    logits = self.lm(input_ids=ids.to(dev), attention_mask=att.to(dev),
                                     use_cache=True, **{cache_kw: cache}).logits
                    logp = torch.log_softmax(logits.float(), dim=-1).cpu()
                    for i, c in enumerate(chunk):
                        for j in range(1, len(c)):
                            totals[i] += float(logp[i, j - 1, c[j]])
                scores.extend(totals)
        return scores

    def _scores_full(self, prefix: list[int], conts: list[list[int]]) -> list[float]:
        """Reference implementation: re-reads the prompt for every option (slow, used in tests)."""
        torch = self.torch
        scores: list[float] = []
        pad = self._pad_id()
        for s in range(0, len(conts), self.batch_size):
            chunk = conts[s : s + self.batch_size]
            seqs = [prefix + c for c in chunk]
            L = max(map(len, seqs))
            ids = torch.full((len(seqs), L), pad, dtype=torch.long)
            att = torch.zeros((len(seqs), L), dtype=torch.long)
            for i, sq in enumerate(seqs):
                ids[i, : len(sq)] = torch.tensor(sq)
                att[i, : len(sq)] = 1
            with torch.no_grad():
                logits = self.lm(input_ids=ids.to(self.device), attention_mask=att.to(self.device)).logits
            logp = torch.log_softmax(logits.float(), dim=-1).cpu()
            for i, c in enumerate(chunk):
                total = 0.0
                for j, tok_id in enumerate(c):
                    pos = len(prefix) + j - 1  # logits at pos predict token at pos + 1
                    total += float(logp[i, pos, tok_id])
                scores.append(total)
        return scores


class JevBackend:
    """TypeSafe Jev via its REST API. Request shape from docs.typesafe.ai quickstart.

    The response parsing is defensive because the docs do not publish the full schema:
    check a few raw responses (``--debug``) before trusting a large run.
    """

    name = "jev"
    URL = "https://api.typesafe.ai/v1/systemone"

    def __init__(self, model: str = "jev-1.14.0", api_key: str | None = None, url: str | None = None,
                 timeout: float = 30.0, client: httpx.Client | None = None, **_: Any) -> None:
        self.model = model
        self.url = url or self.URL
        key = api_key or os.environ.get("TYPESAFE_API_KEY", "")
        self.client = client or httpx.Client(timeout=timeout)
        self.headers = {"Authorization": f"Bearer {key}"}

    def request_body(self, item: Item) -> dict[str, Any]:
        q = item.question
        spec: dict[str, Any] = {"type": q.type, "instructions": q.instructions}
        if q.type == "choice":
            spec["criteria"] = {o: o for o in q.options or []}
        elif q.type == "score":
            spec["criteria"] = list(q.options or [])
        return {"state": item.state, "model": self.model, "questions": {"q": spec}}

    def predict(self, item: Item) -> tuple[list[float], bool]:
        r = self.client.post(self.url, json=self.request_body(item), headers=self.headers)
        self.last_response = _raw(r)
        r.raise_for_status()
        ans = r.json()["answers"]["q"]
        q = item.question
        if q.type == "noul":
            p = float(ans["noul"])
            return [1.0 - p, p], False
        probs = ans.get("probabilities")
        opts = q.options or []
        if isinstance(probs, dict) and probs:
            missing = [o for o in opts if o not in probs]
            vals = [float(probs.get(o, 0.0)) for o in opts]
            return normalize(vals), bool(missing)
        if isinstance(probs, list) and len(probs) == len(opts):
            return normalize(float(x) for x in probs), False
        # Fall back to a one-hot on the returned value; calibration metrics will be poor.
        val = ans.get(q.type)
        if q.type == "choice" and val in opts:
            return [1.0 if o == val else 0.0 for o in opts], True
        raise ValueError(f"cannot parse Jev answer: {ans!r}")


BACKENDS = {
    "uniform": UniformBackend,
    "openai": OpenAICompatBackend,
    "hf": HFLocalBackend,
    "jev": JevBackend,
}


def make_backend(name: str, **kwargs: Any) -> Backend:
    if name not in BACKENDS:
        raise ValueError(f"unknown backend {name!r}; choose from {sorted(BACKENDS)}")
    return BACKENDS[name](**kwargs)
