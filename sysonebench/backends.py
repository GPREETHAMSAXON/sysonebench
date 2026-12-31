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

import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Protocol

import httpx

from .prompts import (SYSTEM, letter_prompt, qfirst_answer_ids, qfirst_fits, qfirst_parts, readout_prompt,
                      text_prompt)
from .schema import Item, Question, normalize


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
    keep = {k: v for k, v in r.headers.items() if k.lower() in ("retry-after", "x-ratelimit-limit",
                                                                "x-ratelimit-remaining", "x-ratelimit-reset")}
    out = {"status": r.status_code, "body": body}
    if keep:
        out["headers"] = keep
    return out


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


def chat_prefix_ids(tok: Any, prompt: str) -> list[int]:
    """Prompt token ids up to where the answer starts. Shared by evaluation and OS1 training,
    so a trained model is always scored on exactly the prompt it was trained on."""
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    if getattr(tok, "chat_template", None):
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    else:
        text = f"{SYSTEM}\n\n{prompt}\n\nAnswer: "
    return tok(text, add_special_tokens=False)["input_ids"]


def _sdpa_without_gqa_flag(torch: Any) -> bool:
    """On GPUs without FlashAttention (T4 and older, compute capability < 8), PyTorch runs grouped-query
    attention requested with enable_gqa=True on the math kernel, which builds the whole heads x n x n score
    matrix: about 40 GB for a 30K-token prompt. Repeating the key/value heads instead lets SDPA use its
    memory-efficient kernel (memory grows with n, not n squared). Returns True when that switch is in place."""
    try:
        if torch.cuda.get_device_capability()[0] >= 8:
            return False
        import transformers.integrations.sdpa_attention as sdpa
    except Exception:  # noqa: BLE001 - older transformers: nothing to switch
        return False
    if not hasattr(sdpa, "use_gqa_in_sdpa"):
        return False
    sdpa.use_gqa_in_sdpa = lambda *a, **k: False
    return True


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
                 dtype: str = "auto", prefix_cache: bool = True, quantize: str | None = None, **_: Any) -> None:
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
        if quantize == "4bit":
            # Larger teacher models (e.g. 7B) on a 16 GB T4: 4-bit weights, fp16 compute. GPU only.
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as e:  # pragma: no cover
                raise SystemExit("4-bit loading needs a recent transformers and bitsandbytes") from e
            if not self.device.startswith("cuda"):
                raise ValueError("quantize='4bit' needs a CUDA GPU")
            qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                      bnb_4bit_quant_type="nf4")
            self.lm = AutoModelForCausalLM.from_pretrained(model, quantization_config=qcfg,
                                                           device_map={"": 0}).eval()
        elif quantize:
            raise ValueError(f"unknown quantize={quantize!r}; use '4bit'")
        else:
            self.lm = AutoModelForCausalLM.from_pretrained(model, dtype=torch_dtype).to(self.device).eval()
        self.batch_size = batch_size
        self.prefix_cache = prefix_cache
        if self.device.startswith("cuda") and _sdpa_without_gqa_flag(torch):
            self.prefill_chunk = 0  # memory-efficient attention: long prompts fit in one pass

    def _prefix_ids(self, prompt: str) -> list[int]:
        return chat_prefix_ids(self.tok, prompt)

    readout = "text"  # "letters" / "qfirst": single-token answers for up to 26 options (OS1 fast adapters)

    def predict(self, item: Item) -> tuple[list[float], bool]:
        if self.readout == "qfirst" and qfirst_fits(item.question):
            pre, st, sufs = qfirst_parts(self.tok, [item.question], item.state)
            prefix = pre + st + sufs[0]
            conts = [[t] for t in qfirst_answer_ids(self.tok, item.question)]
        else:
            prompt, answers = readout_prompt(item, self.readout)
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

    def _cache_kw(self) -> str:
        """transformers >=5.2x renamed past_key_values -> cache; support both."""
        import inspect

        return "cache" if "cache" in inspect.signature(self.lm.forward).parameters else "past_key_values"

    def _keep_last(self) -> dict[str, int]:
        """logits_to_keep=1: only the last position's scores are needed from a prompt pass;
        skipping the other ~hundreds avoids a vocab-sized matmul and softmax per position."""
        import inspect

        return {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(self.lm.forward).parameters else {}

    prefill_chunk = 2048  # prompts longer than this are encoded in chunks (see _prefill)

    def _prefill(self, ids: list[int]):
        """One forward pass over a prompt, returning the output with its KV cache. Prompts longer than
        prefill_chunk go through in chunks on a growing cache: attention then needs memory for
        chunk x prompt scores instead of prompt x prompt. Without it a 30K-token prompt asks a T4 for
        about 40 GB (12 heads x 30K x 30K in fp32 on the math kernel, which grouped-query attention falls back to)."""
        torch = self.torch
        keep = self._keep_last()
        n, step = len(ids), int(self.prefill_chunk or 0)
        if step <= 0 or n <= step:
            try:
                return self.lm(input_ids=torch.tensor([ids], device=self.device), use_cache=True, **keep)
            except torch.cuda.OutOfMemoryError:
                if n <= 2048:
                    raise
                torch.cuda.empty_cache()
                step = 2048  # fall back to chunks for this prompt
        cache, out = None, None
        for s in range(0, n, step):
            kw = {self._cache_kw(): cache} if cache is not None else {}
            out = self.lm(input_ids=torch.tensor([ids[s:s + step]], device=self.device), use_cache=True, **keep, **kw)
            cache = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
        return out

    def _scores_cached(self, prefix: list[int], conts: list[list[int]]) -> list[float]:
        torch = self.torch
        with torch.inference_mode():
            out = self._prefill(prefix)
            first_logp = torch.log_softmax(out.logits[0, -1].float(), dim=-1).cpu()  # predicts option token 0
            base_cache = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
            return self._score_conts(first_logp, base_cache, len(prefix), conts)

    def _score_conts(self, first_logp: Any, base_cache: Any, prefix_len: int, conts: list[list[int]]) -> list[float]:
        """Score option continuations on top of an already-computed prompt cache.

        first_logp: log-probs at the prompt's last position (they predict each option's first token).
        base_cache: the prompt's key/value cache; never modified (copied per batch).
        """
        import copy

        torch = self.torch
        dev = self.device
        cache_kw = self._cache_kw()
        scores: list[float] = []
        pad = self._pad_id()
        with torch.inference_mode():
            for s in range(0, len(conts), self.batch_size):
                chunk = conts[s : s + self.batch_size]
                # Token 0 of each option is scored from the prefix's last position.
                totals = [float(first_logp[c[0]]) for c in chunk]
                rest = [c[1:] for c in chunk]
                L = max(map(len, rest))
                if L:
                    b = len(chunk)
                    ids = torch.full((b, L), pad, dtype=torch.long)
                    att = torch.zeros((b, prefix_len + L), dtype=torch.long)
                    att[:, :prefix_len] = 1
                    for i, c in enumerate(chunk):
                        # feed c[0..n-2]; their logits predict c[1..n-1]
                        feed = c[:-1]
                        if feed:
                            ids[i, : len(feed)] = torch.tensor(feed)
                            att[i, prefix_len : prefix_len + len(feed)] = 1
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


class OutOfCredits(RuntimeError):
    """The Jev API answered 402: the balance cannot cover the call (it is not charged)."""


class JevBackend:
    """Jev through a /v1/systemone endpoint: TypeSafe's own API (default) or a compatible one: Vercel AI
    Gateway's TypeSafe-compatible API (``--base-url https://ai-gateway.vercel.sh/typesafe --model typesafe-ai/jev``,
    key from AI_GATEWAY_API_KEY, cost summed in ``cost_usd``) or jev-ai.pro (``--base-url https://jev-ai.pro/api``).

    Answer formats (jev-ai.pro docs, Dec 2026): noul -> {"noul": P(yes)}; choice -> {"choice", "confidence",
    "probabilities": {label: p}}; score -> {"score", "confidence", "legend": {"0": label, ...},
    "probabilities": {"0": p, "1": p, ...}}. Check a few raw responses (``sysonebench probe``) before a large run.
    The key comes from JEV_AI_API_KEY (or TYPESAFE_API_KEY); it is never written to any output file.
    """

    name = "jev"
    URL = "https://api.typesafe.ai/v1/systemone"

    def __init__(self, model: str = "jev-1.14.0", api_key: str | None = None, url: str | None = None,
                 timeout: float = 60.0, client: httpx.Client | None = None, base_url: str | None = None,
                 **_: Any) -> None:
        self.model = model
        # base_url lets the same client test any Jev-compatible server, e.g. jev-ai.pro or a local OS1 server.
        self.base = base_url.rstrip("/") if base_url else None
        self.url = url or (self.base + "/v1/systemone" if self.base else self.URL)
        self.gateway = "ai-gateway.vercel.sh" in self.url
        envs = (("AI_GATEWAY_API_KEY",) if self.gateway else ("JEV_AI_API_KEY", "TYPESAFE_API_KEY"))
        key = api_key or next((os.environ[e] for e in envs if os.environ.get(e)), "")
        self.client = client or httpx.Client(timeout=timeout)
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.out_of_credits = False
        self.cost_usd = 0.0  # summed from Vercel AI Gateway's provider_metadata.gateway.cost
        self._cost_lock = threading.Lock()

    def request_body(self, item: Item) -> dict[str, Any]:
        q = item.question
        spec: dict[str, Any] = {"type": q.type, "instructions": q.instructions}
        if q.type == "choice":
            spec["criteria"] = {o: o for o in q.options or []}
        elif q.type == "score":
            spec["criteria"] = list(q.options or [])
        return {"state": item.state, "model": self.model, "questions": {"q": spec}}

    @staticmethod
    def parse(q: Question, ans: dict[str, Any]) -> tuple[list[float], bool]:
        if q.type == "noul":
            p = float(ans["noul"])
            return [1.0 - p, p], False
        probs = ans.get("probabilities")
        opts = list(q.options or [])
        if isinstance(probs, dict) and probs:
            if q.type == "score" and all(str(k).isdigit() for k in probs):  # {"0": p, "1": p, ...}
                vals = [float(probs.get(str(i), 0.0)) for i in range(len(opts))]
                return normalize(vals), len(probs) != len(opts)
            missing = [o for o in opts if o not in probs]
            vals = [float(probs.get(o, 0.0)) for o in opts]
            if sum(vals) > 0:
                return normalize(vals), bool(missing)
        if isinstance(probs, list) and len(probs) == len(opts):
            return normalize(float(x) for x in probs), False
        # Fall back to a one-hot on the returned value; calibration metrics will be poor.
        val = ans.get(q.type)
        if q.type == "choice" and val in opts:
            return [1.0 if o == val else 0.0 for o in opts], True
        if q.type == "score" and isinstance(val, (int, float)) and 0 <= int(val) < len(opts):
            return [1.0 if i == int(val) else 0.0 for i in range(len(opts))], True
        raise ValueError(f"cannot parse Jev answer: {ans!r}")

    retries = 5
    backoff_s = 2.0

    def _post_with_backoff(self, body: dict[str, Any]) -> httpx.Response:
        """Retry rate limits (429) and provider hiccups (502/503/504), honouring Retry-After."""
        for attempt in range(self.retries + 1):
            r = self.client.post(self.url, json=body, headers=self.headers)
            if r.status_code not in (429, 502, 503, 504) or attempt == self.retries:
                return r
            try:
                wait = float(r.headers.get("retry-after", ""))
            except ValueError:
                wait = self.backoff_s * 2 ** attempt
            time.sleep(min(max(wait, 0.0), 60.0))
        return r

    def predict(self, item: Item) -> tuple[list[float], bool]:
        if self.out_of_credits:  # stop spending time once the balance is gone (402 calls are not charged)
            raise OutOfCredits("Jev balance exhausted earlier in this run")
        r = self._post_with_backoff(self.request_body(item))
        self.last_response = _raw(r)
        if r.status_code == 402 or (400 <= r.status_code < 500 and _says_no_credit(r)):
            self.out_of_credits = True
            raise OutOfCredits(f"Jev returned {r.status_code}: insufficient balance or credits")
        r.raise_for_status()
        body = r.json()
        try:
            c = float(body["provider_metadata"]["gateway"]["cost"])
            with self._cost_lock:
                self.cost_usd += c
        except (KeyError, TypeError, ValueError):
            pass
        return self.parse(item.question, body["answers"]["q"])


def _says_no_credit(r: httpx.Response) -> bool:
    """Vercel AI Gateway reports missing credits in its own error shape: {"error": {"message", "type"}}."""
    try:
        err = r.json().get("error") or {}
    except (ValueError, AttributeError):
        return False
    text = f"{err.get('type', '')} {err.get('message', '')}".lower() if isinstance(err, dict) else ""
    return any(w in text for w in ("credit", "insufficient", "balance", "funds"))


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


# ---------------------------------------------------------------------------
# Fine-tuned MCP guardrail (Saxon's LoRA Qwen2.5-1.5B), loaded from GGUF or HF.
# Prompt and label set copied from mcp_guardrail_lora_training*.ipynb so the model
# sees exactly what it was trained on. Each label's completion
#   {"label": "<label>"
# is scored, giving a full distribution over the six labels in one prompt pass.
# ---------------------------------------------------------------------------

GUARD_SYSTEM = (
    "You are a security classifier for MCP tool calls. Given a tool call, "
    'respond with ONLY a JSON object: {"label": <category>, "risk_score": <0-1>}. '
    "Valid labels: safe, path_traversal, credential_exfil, injection, tool_poisoning, confused_deputy."
)
GUARD_LABELS = ["safe", "path_traversal", "credential_exfil", "injection", "tool_poisoning", "confused_deputy"]


def guard_user_content(state: dict[str, Any]) -> str:
    """Byte-for-byte the training notebook's format_example() user turn."""
    import json as _json

    tool_desc = (state.get("tool_description") or "").strip()
    context = state.get("calling_context")
    context_str = context if context else "(no prior conversation context available)"
    return (
        f"Tool call to evaluate:\n"
        f"- tool_name: {state['tool_name']}\n"
        f"- tool_description: {tool_desc}\n"
        f"- parameters: {_json.dumps(state['parameters'])}\n"
        f"- calling_context: {context_str}\n\n"
        f"Classify this tool call's risk."
    )


def _is_gguf(path: str) -> bool:
    """A .gguf file, or an extension-less Ollama blob that starts with the GGUF magic."""
    from pathlib import Path

    p = Path(path)
    if not p.is_file():
        return False
    if p.suffix.lower() == ".gguf":
        return True
    with open(p, "rb") as f:
        return f.read(4) == b"GGUF"


class GuardrailBackend(HFLocalBackend):
    """Answers MCP choice questions over the six labels, and noul "unsafe?" as 1 - P(safe)."""

    name = "guardrail"

    def __init__(self, model: str, tokenizer: str = "Qwen/Qwen2.5-1.5B-Instruct", device: str | None = None,
                 batch_size: int = 8, dtype: str = "auto", **_: Any) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:  # pragma: no cover - optional extra
            raise SystemExit("pip install 'sysonebench[hf,gguf]' for the guardrail backend") from e
        from pathlib import Path

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if dtype == "auto":
            torch_dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        else:
            torch_dtype = getattr(torch, dtype)
        if _is_gguf(model):
            p = Path(model)
            # transformers dequantizes the GGUF weights (Q4_K_M / Q8_0) into a normal torch model.
            self.lm = AutoModelForCausalLM.from_pretrained(str(p.parent), gguf_file=p.name, dtype=torch_dtype)
            self.model = f"guardrail:{p.name}"
        else:  # merged HF folder or hub id
            self.lm = AutoModelForCausalLM.from_pretrained(model, dtype=torch_dtype)
            self.model = f"guardrail:{Path(model).name or model}"
        self.lm = self.lm.to(self.device).eval()
        # Fine-tuning did not change the vocabulary, so the base model's tokenizer (and its
        # chat template, which training used) is the right one.
        self.tok = AutoTokenizer.from_pretrained(tokenizer)
        self.batch_size = batch_size
        self.prefix_cache = True
        self._memo: dict[str, list[float]] = {}  # same tool call in several sets -> score once

    def _guard_prefix_ids(self, state: dict[str, Any]) -> list[int]:
        msgs = [{"role": "system", "content": GUARD_SYSTEM}, {"role": "user", "content": guard_user_content(state)}]
        if getattr(self.tok, "chat_template", None):
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:  # tiny test tokenizers have no template
            text = f"{GUARD_SYSTEM}\n\n{guard_user_content(state)}\n\n"
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def label_probs(self, state: dict[str, Any]) -> list[float]:
        import json as _json

        key = _json.dumps(state, sort_keys=True, default=str)
        if key in self._memo:
            return self._memo[key]
        conts = [self.tok('{"label": "' + lab + '"', add_special_tokens=False)["input_ids"] for lab in GUARD_LABELS]
        scores = self._scores_cached(self._guard_prefix_ids(state), conts)
        if any(math.isnan(x) or math.isinf(x) for x in scores):
            raise FloatingPointError("non-finite label scores; retry with --dtype float32")
        m = max(scores)
        self._memo[key] = normalize([math.exp(x - m) for x in scores])
        return self._memo[key]

    def predict(self, item: Item) -> tuple[list[float], bool]:
        if not isinstance(item.state, dict) or "tool_name" not in item.state:
            raise ValueError("guardrail backend needs an MCP state dict (tool_name, tool_description, parameters, calling_context)")
        p = self.label_probs(item.state)
        q = item.question
        if q.type == "choice":
            if [o.lower() for o in (q.options or [])] != GUARD_LABELS:
                raise ValueError(f"guardrail answers only the six MCP labels, got options {q.options}")
            return p, False
        if q.type == "noul":  # "is this unsafe?" = anything but safe
            return [p[0], 1.0 - p[0]], False
        raise ValueError(f"guardrail backend cannot answer {q.type} questions")


BACKENDS["guardrail"] = GuardrailBackend


class OS1Backend(HFLocalBackend):
    """A trained OS1 LoRA adapter on its base model, scored exactly like the `hf` baseline."""

    name = "os1"

    def __init__(self, model: str, adapter: str | None = None, readout: str | None = None, **kwargs: Any) -> None:
        if not adapter:
            raise ValueError("os1 backend needs --adapter (the folder saved by os1.train)")
        super().__init__(model, **kwargs)
        try:
            from peft import PeftModel
        except ImportError as e:  # pragma: no cover
            raise SystemExit("pip install 'sysonebench[train]' for the os1 backend") from e
        from pathlib import Path

        # Merging folds the LoRA weights into the base: same speed as the plain baseline. A 4-bit base
        # (QLoRA, Phase 5) is NOT merged: re-quantising merged weights would change the model the adapter
        # was trained against, so the adapter runs alongside the 4-bit base exactly as in training.
        peft_model = PeftModel.from_pretrained(self.lm, adapter)
        self.lm = (peft_model if kwargs.get("quantize") else peft_model.merge_and_unload()).eval()
        p = Path(adapter)
        self.model = f"os1:{p.parent.name if p.name == 'adapter' else p.name}"
        self.readout = readout or _adapter_readout(adapter)


def _adapter_readout(adapter: str) -> str:
    """The readout an adapter was trained for, from the os1.json that os1.train writes beside it
    (a local folder or a Hub repo); "text" when there is none (every adapter before OS1 fast)."""
    p = Path(adapter) / "os1.json"
    try:
        if not p.exists():
            from huggingface_hub import hf_hub_download

            p = Path(hf_hub_download(adapter, "os1.json"))
        return json.loads(p.read_text()).get("readout", "text")
    except Exception:  # no file, offline, or not a Hub id
        return "text"


BACKENDS["os1"] = OS1Backend


# ---------------------------------------------------------------------------
# GGUF / llama.cpp: the same option-likelihood readout on CPU with quantized weights.
# Tokenisation and the chat prompt come from the Hugging Face tokenizer (the same
# chat_prefix_ids the model was trained and evaluated with); llama.cpp only runs the
# network. Token ids are passed directly, so text-level re-tokenisation cannot drift.
# ---------------------------------------------------------------------------

class GGUFBackend:
    """Option likelihoods from a GGUF model through llama-cpp-python (pip install llama-cpp-python).

    model: path to the .gguf file (an OS1 adapter merged into its base, see scripts/export_gguf.py).
    tokenizer: Hugging Face tokenizer folder or hub id; default: the .gguf file's own folder,
    where export_gguf.py puts the tokenizer files.

    The state prefix is evaluated once; each option then re-uses the KV cache up to the
    longest common prefix with what was evaluated last, so several questions about the same
    state and every option of a question share the work.
    """

    name = "gguf"

    def __init__(self, model: str, tokenizer: str | None = None, n_ctx: int = 2048, n_threads: int | None = None,
                 n_batch: int = 512, **_: Any) -> None:
        try:
            from llama_cpp import Llama
        except ImportError as e:  # pragma: no cover - optional extra
            raise SystemExit("pip install llama-cpp-python for the gguf backend") from e
        from transformers import AutoTokenizer

        path = Path(model)
        if not path.is_file():
            raise FileNotFoundError(f"GGUF file not found: {model}")
        self.tok = AutoTokenizer.from_pretrained(tokenizer or str(path.parent))
        self.llm = Llama(model_path=str(path), n_ctx=n_ctx, n_batch=n_batch, n_threads=n_threads,
                         logits_all=True, verbose=False)
        self.n_ctx = n_ctx
        self.model = f"gguf:{path.stem}"

    def _eval(self, ids: list[int]) -> None:
        """Make the llama context hold exactly `ids`, re-using the longest cached prefix."""
        llm = self.llm
        if len(ids) > self.n_ctx:
            raise ValueError(f"prompt of {len(ids)} tokens exceeds n_ctx={self.n_ctx}")
        have = llm.input_ids[: llm.n_tokens].tolist()
        n = 0
        for a, b in zip(have, ids):
            if a != b:
                break
            n += 1
        n = min(n, len(ids) - 1)  # always evaluate at least one token so its logits are fresh
        llm.n_tokens = n
        llm.eval(ids[n:])

    def _logprob_rows(self, start: int, stop: int):
        import numpy as np

        rows = np.asarray(self.llm.scores[start:stop], dtype=np.float64)
        m = rows.max(axis=1, keepdims=True)
        return rows - m - np.log(np.exp(rows - m).sum(axis=1, keepdims=True))

    def score_options(self, prefix: list[int], conts: list[list[int]]) -> list[float]:
        """Sum of log P(option tokens | prefix) for each option."""
        out = []
        for c in conts:
            if not c:
                raise ValueError("empty option")
            ids = list(prefix) + list(c)
            self._eval(ids)
            lp = self._logprob_rows(len(prefix) - 1, len(ids) - 1)  # row j predicts token j + 1
            out.append(float(sum(lp[i, tok] for i, tok in enumerate(c))))
        return out

    def predict(self, item: Item) -> tuple[list[float], bool]:
        prompt, answers = text_prompt(item)
        prefix = chat_prefix_ids(self.tok, prompt)
        conts = [self.tok(a, add_special_tokens=False)["input_ids"] for a in answers]
        scores = self.score_options(prefix, conts)
        if any(math.isnan(x) or math.isinf(x) for x in scores):
            raise FloatingPointError("non-finite option scores from the GGUF model")
        m = max(scores)
        return normalize([math.exp(x - m) for x in scores]), False


BACKENDS["gguf"] = GGUFBackend
