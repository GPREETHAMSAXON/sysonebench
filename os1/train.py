"""OS1 v0 trainer: LoRA on a small open decoder, trained to score typed answers.

Readout (identical to the `hf` evaluation backend, so the harness scores OS1 unchanged):
the prompt (state + question + option list) is read once; each option's text is scored as
log P(option | prompt); a softmax over those scores is the answer distribution.

Loss per question: cross-entropy + brier_weight * Brier score on that distribution. The Brier
term is a proper scoring rule, so it rewards honest probabilities, not just right answers
(the RLCD idea, trained directly instead of through RL).

Questions with more than --max-options options train on the right option plus randomly
sampled wrong ones; evaluation always scores every option.

    python -m os1.train --base Qwen/Qwen2.5-1.5B-Instruct --data data_train \\
        --datasets boolq,mnli,ag_news,clinc150,mcp_train,mcp_train_unsafe \\
        --max-per-dataset 2000 --out runs/os1-v0

Phase 5 (7B, QLoRA, both T4s): --quantize 4bit loads the frozen base in 4-bit NF4; torchrun runs one
process per GPU and averages their gradients before every step.

    torchrun --nproc_per_node 2 -m os1.train --base Qwen/Qwen2.5-7B-Instruct --quantize 4bit \
        --max-prompt-tokens 1536 --max-minutes 330 --data data_train --datasets ... --out runs/os1-7b

Phase 3 (3B on a 16 GB T4): --dtype float16 keeps the frozen base in half precision and the LoRA
weights in float32, with dynamic loss scaling so small fp16 gradients do not underflow.
--max-minutes time-boxes the run: after a short warm-up it measures seconds per item and shortens
the run (and its learning-rate schedule, so it still decays to zero) to fit the budget.

    python -m os1.train --base Qwen/Qwen2.5-3B-Instruct --dtype float16 --max-prompt-tokens 1536 \\
        --max-minutes 130 --data data_train --datasets ... --out runs/os1-3b
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from sysonebench.backends import chat_prefix_ids
from dataclasses import replace

from sysonebench.prompts import (letter_prompt, qfirst_answer_ids, qfirst_fits, qfirst_parts, text_prompt)
from sysonebench.schema import Item, Question, load_items


@dataclass
class TrainConfig:
    base: str = "Qwen/Qwen2.5-1.5B-Instruct"
    data: str = "data_train"
    datasets: list[str] = field(default_factory=lambda: ["boolq", "mnli", "ag_news", "clinc150"])
    out: str = "runs/os1-v0"
    max_per_dataset: int = 2000
    caps: dict[str, int] = field(default_factory=dict)  # per-dataset overrides, e.g. {"tasks_train": 8000}
    max_options: int = 8
    max_prompt_tokens: int = 2048
    epochs: float = 1.0
    lr: float = 2e-4
    accum: int = 8
    warmup_frac: float = 0.05
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    brier_weight: float = 1.0
    dtype: str = "float32"
    quantize: str | None = None  # "4bit": QLoRA on a frozen NF4 base (7B on a 16 GB T4)
    seed: int = 0
    log_every: int = 50
    save_every: int = 1000
    max_minutes: float = 0.0  # 0 = no time limit
    retry_oom: bool = True  # retry an out-of-memory item with half the options, then with a detached prompt
    detach_prefix_tokens: int = 0  # prompts longer than this run without gradients from the start (0 = only on OOM)
    detach_keep_tokens: int = 1  # ...except their last this-many tokens (the question and options), which keep gradients
    init_adapter: str | None = None  # continue training this adapter (folder or Hub id) instead of a fresh LoRA
    hard_options: float = 0.0  # share of sampled wrong options picked by word overlap with the right one
    readout: str = "text"  # "text", "letters" or "mixed": letters train single-token answers (the fast path)
    letters_frac: float = 0.7  # with readout "mixed" or "qfirst", the share of items trained in that format
    qfirst_max_questions: int = 10  # questions-first: the item's question sits among up to this many
    device: str | None = None


# ---------- pieces that are unit-tested ----------

def _words(t: str) -> set[str]:
    return {w for w in "".join(c.lower() if c.isalnum() else " " for c in t).split() if len(w) > 2}


def sample_options(n: int, gold: int, k: int, rng: random.Random, names: list[str] | None = None,
                   hard: float = 0.0) -> tuple[list[int], int]:
    """All options if n <= k, else the gold option plus k-1 others. Returns (indices, gold position).

    With ``names`` and ``hard`` > 0, that share of the others are the options whose names share the most
    words with the right one (card arrival -> card delivery estimate), so a 77-way set trains on the
    near neighbours it confuses, not only on easy random ones. The rest are random."""
    if n <= k:
        return list(range(n)), gold
    pool = [i for i in range(n) if i != gold]
    n_hard = int(round((k - 1) * hard)) if names and hard > 0 else 0
    chosen: list[int] = []
    if n_hard:
        g = _words(names[gold])
        scored = [(len(g & _words(names[i])) / max(1, len(g | _words(names[i]))), rng.random(), i) for i in pool]
        near = [i for sim, _, i in sorted(scored, reverse=True) if sim > 0][:n_hard]
        chosen = near
    rest = [i for i in pool if i not in set(chosen)]
    others = chosen + rng.sample(rest, k - 1 - len(chosen))
    idxs = others + [gold]
    rng.shuffle(idxs)
    return idxs, idxs.index(gold)


def option_scores(lm: Any, prefix: list[int], conts: list[list[int]], device: str, pad_id: int,
                  detach_prefix: bool = False, keep_tokens: int = 1):
    """Sum of log-probabilities of each continuation given the prefix, differentiable.

    The prefix runs once; its key/value cache is repeated across the options. Same maths as
    HFLocalBackend._scores_cached, without the deepcopy (which would break autograd).

    detach_prefix: run all but the last `keep_tokens` prompt tokens without gradients (no activations
    kept), so a 1,500-token prompt fits on a T4 for a 7B model, or a 12K-token one for the 1.5B. The kept
    tail (the question and options, with keep_tokens ~ 256) and the answer tokens still get gradients, so
    the model learns to find the answer in the long state from there. The scores are identical.
    """
    import torch

    params = inspect.signature(lm.forward).parameters if hasattr(lm, "forward") else {}
    if "cache" not in params and hasattr(lm, "get_base_model"):  # peft wrapper: look at the real model
        params = inspect.signature(lm.get_base_model().forward).parameters
    cache_kw = "cache" if "cache" in params else "past_key_values"
    keep = {"logits_to_keep": 1} if "logits_to_keep" in params else {}

    k = max(1, min(int(keep_tokens), len(prefix) - 1)) if len(prefix) > 1 else 0
    if detach_prefix and k:
        with torch.no_grad():
            head = lm(input_ids=torch.tensor([prefix[:-k]], device=device), use_cache=True, **keep)
        head_cache = getattr(head, "cache", None) or getattr(head, "past_key_values", None)
        out = lm(input_ids=torch.tensor([prefix[-k:]], device=device), use_cache=True, **keep,
                 **{cache_kw: head_cache})
    else:
        out = lm(input_ids=torch.tensor([prefix], device=device), use_cache=True, **keep)
    first_logp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
    totals = torch.stack([first_logp[c[0]] for c in conts])
    L = max(len(c) - 1 for c in conts)
    if L == 0:
        return totals
    b, P = len(conts), len(prefix)
    ids = torch.full((b, L), pad_id, dtype=torch.long)
    att = torch.zeros((b, P + L), dtype=torch.long)
    att[:, :P] = 1
    for i, c in enumerate(conts):
        feed = c[:-1]
        if feed:
            ids[i, : len(feed)] = torch.tensor(feed)
            att[i, P : P + len(feed)] = 1
    cache = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
    cache.batch_repeat_interleave(b)
    logits = lm(input_ids=ids.to(device), attention_mask=att.to(device), use_cache=True, **{cache_kw: cache}).logits
    logp = torch.log_softmax(logits.float(), dim=-1)
    # target token for position j-1 is c[j]; mask out padding
    tgt = torch.zeros((b, L), dtype=torch.long)
    mask = torch.zeros((b, L))
    for i, c in enumerate(conts):
        for j in range(1, len(c)):
            tgt[i, j - 1] = c[j]
            mask[i, j - 1] = 1.0
    gathered = logp.gather(-1, tgt.to(device).unsqueeze(-1)).squeeze(-1)
    return totals + (gathered * mask.to(device)).sum(dim=1)


def decision_loss(scores, gold_pos: int, brier_weight: float, target=None):
    """Cross-entropy + Brier on the softmax over option scores. Returns (loss, ce, brier, correct).

    target: optional probability vector over the scored options (a calibrated teacher's soft label,
    renormalised over the sampled options). Without it the target is one-hot on gold_pos. Both terms
    are proper scoring rules, so the optimum is the target distribution itself.
    """
    import torch

    logp = torch.log_softmax(scores, dim=0)
    p = logp.exp()
    if target is None:
        t = torch.zeros_like(p)
        t[gold_pos] = 1.0
    else:
        t = torch.as_tensor(target, dtype=p.dtype, device=p.device)
        t = t / t.sum()
    ce = -(t * logp).sum()
    brier = ((p - t) ** 2).sum()
    correct = int(int(p.detach().argmax()) == int(t.argmax()))
    return ce + brier_weight * brier, float(ce.detach()), float(brier.detach()), correct


def load_training_items(cfg: TrainConfig, verbose: bool = True) -> list[Item]:
    rng = random.Random(cfg.seed)
    items: list[Item] = []
    for name in cfg.datasets:
        path = Path(cfg.data) / f"{name}.jsonl"
        ds = load_items(path)
        rng.shuffle(ds)
        cap = cfg.caps.get(name, cfg.max_per_dataset)
        items += ds[:cap] if cap else ds
        soft = sum(1 for it in ds[:cap or len(ds)] if "soft" in it.meta)
        if verbose:
            print(f"  {name}: {min(len(ds), cap or len(ds))} items from {path}" + (f" ({soft} soft-labelled)" if soft else ""))
    rng.shuffle(items)
    return items


def fit_items_to_budget(n_items: int, done: int, elapsed_s: float, budget_s: float, margin: float = 0.97) -> int:
    """How many items fit in the time budget, given the measured rate so far (never fewer than done + 1)."""
    if budget_s <= 0 or done <= 0:
        return n_items
    rate = elapsed_s / done
    return max(done + 1, min(n_items, int(budget_s * margin / rate)))


# ---------- training ----------

def _dist_env() -> tuple[int, int, int]:
    """(world size, rank, local rank) from torchrun's environment; (1, 0, 0) for a plain run."""
    import os

    return int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0")), int(os.environ.get("LOCAL_RANK", "0"))


def _all_reduce_max(value: float, world: int) -> float:
    """The largest value across processes (every process must call this at the same point)."""
    if world == 1:
        return value
    import torch
    import torch.distributed as dist

    dev = "cuda" if dist.get_backend() == "nccl" else "cpu"
    t = torch.tensor([value], dtype=torch.float64, device=dev)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def _sync_grads(params, world: int) -> None:
    """Average LoRA gradients across processes. A process whose items all ran out of memory has no
    gradients for the window; it contributes zeros, so every process still takes the same step."""
    if world == 1:
        return
    import torch
    import torch.distributed as dist

    grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
    flat = torch.cat([g.reshape(-1) for g in grads])
    dist.all_reduce(flat)
    flat /= world
    o = 0
    for p in params:
        n = p.numel()
        p.grad = flat[o:o + n].view_as(p).clone()
        o += n


def train(cfg: TrainConfig) -> list[dict[str, float]]:
    """Train one adapter. Run under `torchrun --nproc_per_node 2` to use two GPUs: each process loads
    its own copy of the model, takes every second item, and gradients are averaged before each step
    (plain data parallelism; no DDP wrapper, which would not survive the shared-prefix KV-cache trick).
    The effective batch stays `accum` items: each of N processes accumulates accum / N."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    world, rank, local = _dist_env()
    if world > 1:
        import torch.distributed as dist

        use_cuda = torch.cuda.is_available() and cfg.device != "cpu"
        if use_cuda:
            torch.cuda.set_device(local)
        dist.init_process_group("nccl" if use_cuda else "gloo")
        device = f"cuda:{local}" if use_cuda else "cpu"
    else:
        device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
    main_proc = rank == 0

    def log(*args, **kw) -> None:
        if main_proc:
            print(*args, **kw, flush=True)

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed + rank)  # option sampling differs per process; the item order does not
    out = Path(cfg.out)
    if main_proc:
        out.mkdir(parents=True, exist_ok=True)
        (out / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    log(f"loading {cfg.base} on {device} ({cfg.quantize or cfg.dtype}){f', {world} processes' if world > 1 else ''}")
    if device.startswith("cuda"):
        from sysonebench.backends import _sdpa_without_gqa_flag

        if _sdpa_without_gqa_flag(torch):  # long prompts: memory-efficient attention on a T4 (see backends)
            log("attention: memory-efficient SDPA (key/value heads repeated) for long prompts")
    tok = AutoTokenizer.from_pretrained(cfg.base)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    if cfg.quantize == "4bit":
        # QLoRA: frozen 4-bit NF4 base, fp16 compute, float32 LoRA weights. Same quantisation as the
        # `os1` evaluation backend with --quantize 4bit, so the adapter is scored on the base it trained on.
        from transformers import BitsAndBytesConfig

        if not device.startswith("cuda"):
            raise ValueError("quantize='4bit' needs a CUDA GPU")
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
        idx = int(device.split(":")[1]) if ":" in device else 0
        lm = AutoModelForCausalLM.from_pretrained(cfg.base, quantization_config=qcfg, device_map={"": idx})
    elif cfg.quantize:
        raise ValueError(f"unknown quantize={cfg.quantize!r}; use '4bit'")
    else:
        lm = AutoModelForCausalLM.from_pretrained(cfg.base, dtype=getattr(torch, cfg.dtype)).to(device)
    if cfg.init_adapter:  # continue an existing adapter (OS1-7B v3 starts from the published OS1-7B)
        from peft import PeftModel

        model = PeftModel.from_pretrained(lm, cfg.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(lm, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                                              target_modules="all-linear", task_type="CAUSAL_LM"))
    trainable = [p for p in model.parameters() if p.requires_grad]
    for p in trainable:  # LoRA weights always train in float32, whatever the base dtype
        p.data = p.data.float()
    fp16 = cfg.dtype == "float16" or cfg.quantize == "4bit"
    scaler = torch.amp.GradScaler("cuda" if device.startswith("cuda") else "cpu", init_scale=2.0**10, enabled=fp16)
    if main_proc:
        model.print_trainable_parameters()
    model.train()

    items = load_training_items(cfg, verbose=main_proc)
    seen_q: dict[str, Any] = {}
    for it in items:  # distinct questions with few options: the other questions of a questions-first block
        q = it.question
        if qfirst_fits(q) and len(q.options or []) <= 12 and q.instructions not in seen_q:
            seen_q[q.instructions] = q
    qpool = list(seen_q.values()) or [Question("noul", "Is the state non-empty?")]
    n_global = int(len(items) * cfg.epochs)
    planned_items = n_global
    order = [items[i % len(items)] for i in range(n_global)]
    n_items = math.ceil(n_global / world)  # items THIS process trains on (the same count on every process)
    mine = order[rank::world]
    mine += order[: n_items - len(mine)]
    accum = max(1, cfg.accum // world)
    sched_state = {"total": max(1, math.ceil(n_items / accum))}
    warm = max(1, int(sched_state["total"] * cfg.warmup_frac))
    opt = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=0.0)
    def lr_factor(s: int) -> float:  # linear warmup, then linear decay to 0 (total can shrink to fit --max-minutes)
        total = sched_state["total"]
        if s < warm:
            return (s + 1) / warm
        return max(0.0, (total - s) / max(1, total - warm))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

    history: list[dict[str, float]] = []
    win = {"loss": 0.0, "ce": 0.0, "brier": 0.0, "acc": 0.0, "n": 0}
    stats = {"skipped": 0, "oom": 0, "nonfinite": 0, "retried": 0, "detached": 0}
    t0 = time.perf_counter()
    oom_items: list[dict[str, Any]] = []  # which items ran out of memory, to tune the next run
    budget_s = cfg.max_minutes * 60
    check_at = min(200, max(1, n_items // 20)) + 1  # same step on every process
    OOM_ERRORS = (getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError),)

    def free_memory() -> None:
        opt.zero_grad(set_to_none=True)
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    def run_item(item: Item) -> tuple[float, float, float, int] | None:
        """Forward + backward for one item; None if it was skipped. Never raises out-of-memory.
        Out of memory -> retry with half the options -> retry with the prompt run without gradients
        (only its last token and the answer tokens get gradients) -> drop the item."""
        prompt, answers = text_prompt(item)
        prefix = text_prefix = chat_prefix_ids(tok, prompt)
        n_opts = len(item.question.options or ["No", "Yes"])
        use_letters = cfg.readout in ("letters", "mixed") and n_opts <= 26 and \
            (cfg.readout == "letters" or rng.random() < cfg.letters_frac)
        use_qfirst = cfg.readout == "qfirst" and n_opts <= 26 and rng.random() < cfg.letters_frac
        if use_qfirst:  # the item's question among others from the pool, at a random position
            k = rng.randint(1, int(cfg.qfirst_max_questions))
            own = item.question.instructions
            others = [q for q in rng.sample(qpool, min(len(qpool), k + 3)) if q.instructions != own][: k - 1]
            q_pos = rng.randint(0, len(others))
        if len(prefix) > cfg.max_prompt_tokens:
            stats["skipped"] += 1
            return None
        soft = item.meta.get("soft")
        k = cfg.max_options
        detach = bool(cfg.detach_prefix_tokens) and len(prefix) > cfg.detach_prefix_tokens
        if detach:
            stats["detached"] += 1
        halved = False
        while True:
            idxs, gold_pos = sample_options(len(answers), item.label, k, rng,
                                            names=item.question.options, hard=cfg.hard_options)
            if use_qfirst:
                q = item.question
                sub_q = replace(q, options=[q.options[i] for i in idxs]) if q.options else q
                block = others[:q_pos] + [sub_q] + others[q_pos:]
                while True:
                    pre, st, sufs = qfirst_parts(tok, block, item.state)
                    prefix = pre + st + sufs[block.index(sub_q)]
                    if len(prefix) <= cfg.max_prompt_tokens or len(block) == 1:
                        break
                    drop = [b for b in block if b is not sub_q][-1]  # too long: drop the last other question
                    block = [b for b in block if b is not drop]
                conts = [[t] for t in qfirst_answer_ids(tok, sub_q)]
            elif use_letters:  # the shown options get letters A.. in sampled order; answers are single tokens
                q = item.question
                sub = replace(item, question=replace(q, options=[q.options[i] for i in idxs]), label=gold_pos) \
                    if q.options else item
                lprompt, lans = letter_prompt(sub)
                prefix = chat_prefix_ids(tok, lprompt)
                conts = [tok(a, add_special_tokens=False)["input_ids"] for a in lans]
            else:
                prefix = text_prefix
                conts = [tok(answers[i], add_special_tokens=False)["input_ids"] for i in idxs]
            target = [soft[i] for i in idxs] if soft else None
            if target is not None and sum(target) <= 0:
                target = None
            stage = "forward"
            try:
                long_q = use_qfirst and bool(cfg.detach_prefix_tokens) and len(prefix) > cfg.detach_prefix_tokens
                scores = option_scores(model, prefix, conts, device, pad_id, detach_prefix=detach or long_q,
                                       keep_tokens=cfg.detach_keep_tokens)
                loss, ce, brier, correct = decision_loss(scores, gold_pos, cfg.brier_weight, target)
                if not torch.isfinite(loss):  # fp16 overflow on one item: skip it rather than poison the step
                    stats["nonfinite"] += 1
                    return None
                stage = "backward"
                scaler.scale(loss / accum).backward()
                return float(loss.detach()), ce, brier, correct
            except OOM_ERRORS:
                # One oversized item (long state x many options) must not end a multi-hour run.
                scores = loss = None
                free_memory()
                if cfg.retry_oom and not halved and len(idxs) > 2:
                    k, halved = max(2, len(idxs) // 2), True
                    stats["retried"] += 1
                    continue
                if cfg.retry_oom and not detach:
                    detach = True
                    stats["detached"] += 1
                    continue
                stats["oom"] += 1
                oom_items.append({"id": item.id, "dataset": item.dataset, "prompt_tokens": len(prefix),
                                  "options": len(idxs), "stage": stage})
                return None

    step_i = 0
    while step_i < n_items:
        step_i += 1
        el = time.perf_counter() - t0
        if budget_s > 0 and step_i == check_at:
            el = _all_reduce_max(el, world)  # the slowest process decides, identically everywhere
            new_n = fit_items_to_budget(n_items, step_i - 1, el, budget_s)
            if new_n < n_items:
                log(f"time box: {el / (step_i - 1):.2f}s/item per process, {cfg.max_minutes:.0f} min fit "
                    f"{new_n * world} of {n_items * world} items")
                n_items = new_n
                sched_state["total"] = max(warm + 1, math.ceil(n_items / accum))
        if budget_s > 0 and (step_i - 1) % accum == 0 and _all_reduce_max(el, world) > budget_s:
            log(f"time box: stopping at item {(step_i - 1) * world} ({el / 60:.0f} min)")
            n_items = step_i - 1
            break
        res = run_item(mine[step_i - 1])
        if res is not None:
            for key, v in zip(("loss", "ce", "brier", "acc"), res):
                win[key] += v
            win["n"] += 1
        if step_i % accum == 0 or step_i == n_items:  # every process reaches this at the same step
            _optimizer_step(scaler, opt, sched, trainable, world)
        if step_i % cfg.log_every == 0 or step_i == n_items:
            n = max(1, win["n"])
            el = time.perf_counter() - t0
            rec = {"item": step_i * world, **{k: win[k] / n for k in ("loss", "ce", "brier", "acc")},
                   "lr": sched.get_last_lr()[0], "s_per_item": el / (step_i * world)}
            history.append(rec)
            eta = (n_items - step_i) * el / step_i / 60
            log(f"item {step_i * world}/{n_items * world} loss {rec['loss']:.4f} ce {rec['ce']:.4f} "
                f"brier {rec['brier']:.4f} acc {rec['acc']:.3f} lr {rec['lr']:.2e} {rec['s_per_item']:.2f}s/item "
                f"eta {eta:.0f} min")
            win = {"loss": 0.0, "ce": 0.0, "brier": 0.0, "acc": 0.0, "n": 0}
        if main_proc and cfg.save_every and (step_i * world) % cfg.save_every < world:
            model.save_pretrained(out / "adapter")  # checkpoint in case the session ends early

    # Totals across processes (out-of-memory lists stay per process; process 0's is written).
    totals = {k: int(_all_reduce_sum(v, world)) for k, v in stats.items()}
    if main_proc:
        model.save_pretrained(out / "adapter")
        tok.save_pretrained(out / "adapter")
        (out / "adapter" / "os1.json").write_text(json.dumps(  # tells the backend which readout to use
            {"readout": {"letters": "letters", "mixed": "letters", "qfirst": "qfirst"}.get(cfg.readout, "text")}))
        (out / "history.json").write_text(json.dumps({
            "history": history, "items_trained": n_items * world, "items_planned": planned_items,
            "processes": world, "minutes": (time.perf_counter() - t0) / 60,
            "skipped_long_prompts": totals["skipped"], "skipped_out_of_memory": totals["oom"],
            "retried_out_of_memory": totals["retried"], "detached_prompts": totals["detached"],
            "skipped_nonfinite": totals["nonfinite"],
            "out_of_memory_items": oom_items}, indent=2), encoding="utf-8")
    log(f"saved adapter to {out / 'adapter'} (skipped {totals['skipped']} prompts longer than {cfg.max_prompt_tokens} "
        f"tokens, {totals['oom']} items that ran out of memory; {totals['retried']} retried with fewer options, "
        f"{totals['detached']} trained with the prompt detached)")
    if totals["nonfinite"]:
        log(f"{totals['nonfinite']} items had a non-finite loss (fp16 overflow) and were skipped")
    if totals["oom"] > 0.01 * max(1, n_items * world):
        log(f"WARNING: {totals['oom']} items ran out of memory (>1%); lower --max-prompt-tokens or --max-options")
    if world > 1:
        import torch.distributed as dist

        dist.barrier()
        dist.destroy_process_group()
    return history


def _all_reduce_sum(value: float, world: int) -> float:
    if world == 1:
        return value
    import torch
    import torch.distributed as dist

    dev = "cuda" if dist.get_backend() == "nccl" else "cpu"
    t = torch.tensor([value], dtype=torch.float64, device=dev)
    dist.all_reduce(t)
    return float(t.item())


def _optimizer_step(scaler, opt, sched, params, world: int = 1) -> None:
    import torch

    _sync_grads(params, world)
    scaler.unscale_(opt)  # no-op scaling when the scaler is disabled (float32 / bfloat16)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    scaler.step(opt)  # skipped automatically if fp16 gradients overflowed
    scaler.update()
    sched.step()
    opt.zero_grad(set_to_none=True)


def main(argv: list[str] | None = None) -> None:
    d = TrainConfig()
    p = argparse.ArgumentParser(prog="os1.train", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default=d.base)
    p.add_argument("--data", default=d.data)
    p.add_argument("--datasets", default=",".join(d.datasets), help="comma separated names in --data")
    p.add_argument("--out", default=d.out)
    for name in ("max_per_dataset", "max_options", "max_prompt_tokens", "accum", "lora_r", "lora_alpha",
                 "seed", "log_every", "save_every", "detach_keep_tokens"):
        p.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(d, name))
    for name in ("epochs", "lr", "warmup_frac", "lora_dropout", "brier_weight", "max_minutes", "hard_options",
                 "letters_frac", "qfirst_max_questions"):
        p.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(d, name))
    p.add_argument("--dtype", default=d.dtype,
                   help="float32 (1.5B on T4), float16 (3B on T4; loss-scaled), or bfloat16 on Ampere+ GPUs")
    p.add_argument("--detach-prefix-tokens", type=int, default=0,
                   help="prompts longer than this train without gradients through the prompt (0 = only after OOM)")
    p.add_argument("--quantize", default=None, help="'4bit' for QLoRA (Phase 5: 7B on a T4; GPU only)")
    p.add_argument("--caps", default="", help="per-dataset item caps, e.g. tasks_train=8000,msmarco=2000")
    p.add_argument("--device", default=None)
    p.add_argument("--readout", default="text", choices=["text", "letters", "mixed", "qfirst"],
                   help="letters/mixed: also train single-token answers (A, B, ... / Yes, No), the fast readout")
    p.add_argument("--init-adapter", default=None, help="continue this adapter (folder or Hub id, e.g. saxonx/os1-7b)")
    p.add_argument("--no-retry-oom", dest="retry_oom", action="store_false",
                   help="skip out-of-memory items at once instead of retrying with fewer options")
    a = p.parse_args(argv)
    caps = {k.strip(): int(v) for k, v in (kv.split("=") for kv in a.caps.split(",") if kv.strip())}
    cfg = TrainConfig(**{**vars(a), "caps": caps,
                         "datasets": [s.strip() for s in a.datasets.split(",") if s.strip()]})
    train(cfg)


if __name__ == "__main__":
    main()
