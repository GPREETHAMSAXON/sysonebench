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
from sysonebench.prompts import text_prompt
from sysonebench.schema import Item, load_items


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
    seed: int = 0
    log_every: int = 50
    save_every: int = 1000
    max_minutes: float = 0.0  # 0 = no time limit
    retry_oom: bool = True  # retry an out-of-memory item once with half the options
    device: str | None = None


# ---------- pieces that are unit-tested ----------

def sample_options(n: int, gold: int, k: int, rng: random.Random) -> tuple[list[int], int]:
    """All options if n <= k, else the gold option plus k-1 random others. Returns (indices, gold position)."""
    if n <= k:
        return list(range(n)), gold
    others = rng.sample([i for i in range(n) if i != gold], k - 1)
    idxs = others + [gold]
    rng.shuffle(idxs)
    return idxs, idxs.index(gold)


def option_scores(lm: Any, prefix: list[int], conts: list[list[int]], device: str, pad_id: int):
    """Sum of log-probabilities of each continuation given the prefix, differentiable.

    The prefix runs once; its key/value cache is repeated across the options. Same maths as
    HFLocalBackend._scores_cached, without the deepcopy (which would break autograd).
    """
    import torch

    params = inspect.signature(lm.forward).parameters if hasattr(lm, "forward") else {}
    if "cache" not in params and hasattr(lm, "get_base_model"):  # peft wrapper: look at the real model
        params = inspect.signature(lm.get_base_model().forward).parameters
    cache_kw = "cache" if "cache" in params else "past_key_values"
    keep = {"logits_to_keep": 1} if "logits_to_keep" in params else {}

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


def load_training_items(cfg: TrainConfig) -> list[Item]:
    rng = random.Random(cfg.seed)
    items: list[Item] = []
    for name in cfg.datasets:
        path = Path(cfg.data) / f"{name}.jsonl"
        ds = load_items(path)
        rng.shuffle(ds)
        cap = cfg.caps.get(name, cfg.max_per_dataset)
        items += ds[:cap] if cap else ds
        soft = sum(1 for it in ds[:cap or len(ds)] if "soft" in it.meta)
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

def train(cfg: TrainConfig) -> list[dict[str, float]]:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    print(f"loading {cfg.base} on {device} ({cfg.dtype})")
    tok = AutoTokenizer.from_pretrained(cfg.base)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    lm = AutoModelForCausalLM.from_pretrained(cfg.base, dtype=getattr(torch, cfg.dtype)).to(device)
    model = get_peft_model(lm, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                                          target_modules="all-linear", task_type="CAUSAL_LM"))
    trainable = [p for p in model.parameters() if p.requires_grad]
    for p in trainable:  # LoRA weights always train in float32, whatever the base dtype
        p.data = p.data.float()
    fp16 = cfg.dtype == "float16"
    scaler = torch.amp.GradScaler("cuda" if device.startswith("cuda") else "cpu", init_scale=2.0**10, enabled=fp16)
    model.print_trainable_parameters()
    model.train()

    items = load_training_items(cfg)
    n_items = int(len(items) * cfg.epochs)
    planned_items = n_items
    sched_state = {"total": max(1, math.ceil(n_items / cfg.accum))}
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
    skipped, oom, nonfinite, retried, t0 = 0, 0, 0, 0, time.perf_counter()
    oom_items: list[dict[str, Any]] = []  # which items ran out of memory, to tune the next run
    budget_s = cfg.max_minutes * 60
    budget_checked = budget_s <= 0
    OOM_ERRORS = (getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError),)
    order = [items[i % len(items)] for i in range(n_items)]
    pending = False  # gradients accumulated since the last optimizer step
    for step_i, item in enumerate(order, start=1):
        if step_i > n_items:
            break
        el = time.perf_counter() - t0
        if not budget_checked and step_i > min(200, max(1, n_items // 20)):
            new_n = fit_items_to_budget(n_items, step_i - 1, el, budget_s)
            if new_n < n_items:
                print(f"time box: {el / (step_i - 1):.2f}s/item, {cfg.max_minutes:.0f} min fit {new_n} of {n_items} items",
                      flush=True)
                n_items = new_n
                sched_state["total"] = max(warm + 1, math.ceil(n_items / cfg.accum))
            budget_checked = True
        if budget_s > 0 and el > budget_s:
            print(f"time box: stopping at item {step_i - 1} ({el / 60:.0f} min)", flush=True)
            n_items = step_i - 1
            break
        prompt, answers = text_prompt(item)
        prefix = chat_prefix_ids(tok, prompt)
        if len(prefix) > cfg.max_prompt_tokens:
            skipped += 1
            continue
        soft = item.meta.get("soft")
        k = cfg.max_options
        done = False
        while not done:
            idxs, gold_pos = sample_options(len(answers), item.label, k, rng)
            conts = [tok(answers[i], add_special_tokens=False)["input_ids"] for i in idxs]
            target = [soft[i] for i in idxs] if soft else None
            if target is not None and sum(target) <= 0:
                target = None
            try:
                scores = option_scores(model, prefix, conts, device, pad_id)
                loss, ce, brier, correct = decision_loss(scores, gold_pos, cfg.brier_weight, target)
                done = True
            except OOM_ERRORS:
                # One oversized item (long state x many options) must not end a multi-hour run. Free memory,
                # then retry once with half the options (gold kept); if that also fails, drop the item.
                # Phase 3 skipped 79 items this way, mostly long tool calls - the guardrail's training data.
                scores = loss = None
                opt.zero_grad(set_to_none=True)
                pending = False
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
                if cfg.retry_oom and len(idxs) > 2 and k == cfg.max_options:
                    k = max(2, len(idxs) // 2)
                    retried += 1
                    continue
                oom += 1
                oom_items.append({"id": item.id, "dataset": item.dataset, "prompt_tokens": len(prefix),
                                  "options": len(idxs), "stage": "forward"})
                break
        if not done:
            continue
        try:
            if not torch.isfinite(loss):  # fp16 overflow on one item: skip it rather than poison the step
                nonfinite += 1
                continue
            scaler.scale(loss / cfg.accum).backward()
            pending = True
        except OOM_ERRORS:  # out of memory in the backward pass: drop the item (gradients already partial)
            oom += 1
            oom_items.append({"id": item.id, "dataset": item.dataset, "prompt_tokens": len(prefix),
                              "options": len(conts), "stage": "backward"})
            scores = loss = None
            opt.zero_grad(set_to_none=True)
            pending = False
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            continue
        for k, v in (("loss", float(loss.detach())), ("ce", ce), ("brier", brier), ("acc", correct)):
            win[k] += v
        win["n"] += 1
        if step_i % cfg.accum == 0 or step_i == n_items:
            _optimizer_step(scaler, opt, sched, trainable)
            pending = False
        if step_i % cfg.log_every == 0 or step_i == n_items:
            n = max(1, win["n"])
            el = time.perf_counter() - t0
            rec = {"item": step_i, **{k: win[k] / n for k in ("loss", "ce", "brier", "acc")},
                   "lr": sched.get_last_lr()[0], "s_per_item": el / step_i}
            history.append(rec)
            eta = (n_items - step_i) * el / step_i / 60
            print(f"item {step_i}/{n_items} loss {rec['loss']:.4f} ce {rec['ce']:.4f} brier {rec['brier']:.4f} "
                  f"acc {rec['acc']:.3f} lr {rec['lr']:.2e} {rec['s_per_item']:.2f}s/item eta {eta:.0f} min",
                  flush=True)
            win = {"loss": 0.0, "ce": 0.0, "brier": 0.0, "acc": 0.0, "n": 0}
        if cfg.save_every and step_i % cfg.save_every == 0:
            model.save_pretrained(out / "adapter")  # checkpoint in case the session ends early

    if pending:  # the time box stopped mid-accumulation
        _optimizer_step(scaler, opt, sched, trainable)
    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    (out / "history.json").write_text(json.dumps({
        "history": history, "items_trained": n_items, "items_planned": planned_items,
        "minutes": (time.perf_counter() - t0) / 60, "skipped_long_prompts": skipped,
        "skipped_out_of_memory": oom, "retried_out_of_memory": retried, "skipped_nonfinite": nonfinite,
        "out_of_memory_items": oom_items}, indent=2), encoding="utf-8")
    print(f"saved adapter to {out / 'adapter'} (skipped {skipped} prompts longer than {cfg.max_prompt_tokens} tokens, "
          f"{oom} items that ran out of memory; {retried} retried with fewer options)")
    if nonfinite:
        print(f"{nonfinite} items had a non-finite loss (fp16 overflow) and were skipped")
    if oom > 0.01 * max(1, n_items):
        print(f"WARNING: {oom} items ran out of memory (>1%); lower --max-prompt-tokens or --max-options")
    return history


def _optimizer_step(scaler, opt, sched, params) -> None:
    import torch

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
                 "seed", "log_every", "save_every"):
        p.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(d, name))
    for name in ("epochs", "lr", "warmup_frac", "lora_dropout", "brier_weight", "max_minutes"):
        p.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(d, name))
    p.add_argument("--dtype", default=d.dtype,
                   help="float32 (1.5B on T4), float16 (3B on T4; loss-scaled), or bfloat16 on Ampere+ GPUs")
    p.add_argument("--caps", default="", help="per-dataset item caps, e.g. tasks_train=8000,msmarco=2000")
    p.add_argument("--device", default=None)
    p.add_argument("--no-retry-oom", dest="retry_oom", action="store_false",
                   help="skip out-of-memory items at once instead of retrying with fewer options")
    a = p.parse_args(argv)
    caps = {k.strip(): int(v) for k, v in (kv.split("=") for kv in a.caps.split(",") if kv.strip())}
    cfg = TrainConfig(**{**vars(a), "caps": caps,
                         "datasets": [s.strip() for s in a.datasets.split(",") if s.strip()]})
    train(cfg)


if __name__ == "__main__":
    main()
