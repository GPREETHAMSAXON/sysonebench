"""Stress sets for two v1 targets of the plan, with labels that are checkable by construction.

**Long-state degradation** (target: under 5 points drop from 2K to 32K tokens). Real items keep their gold
answer while the state grows around them with unrelated material, at three lengths. The same item appears at
every length, so the comparison is paired:

- `boolq`: the item's passage among other BoolQ passages (other Wikipedia articles), at the start, the middle
  or the end. The question is about the item's own passage only.
- `mcp_val_unsafe`: the tool call under review as `current_call`, after a `session_history` of earlier tool
  calls that are all labelled safe. The question is about the current call.

Qwen2.5 reads at most 32,768 tokens, so the "32K" length is a 30,000-token state (the prompt adds a few
hundred more).

    python -m sysonebench.stress long --data data_v1 --datasets boolq,mcp_val_unsafe \\
        --tokenizer Qwen/Qwen2.5-1.5B-Instruct --lengths 2000,8000,30000 --n 100 --out data_long

**Compute path** (target: at least 98% on counting, dates and arithmetic). Generated states whose answer is
computed by code: log counts, invoice totals, due dates, day differences, expiry checks, balances after fees.
Each item stores the operands in meta["compute"], which is what a future compute path (the model extracts
operands, code evaluates) would extract. The model alone is measured first.

    python -m sysonebench.stress compute --n 60 --out data_compute
"""

from __future__ import annotations

import argparse
import datetime as dt
import random
from pathlib import Path
from typing import Any, Callable

from sysonebench.prompts import render_state
from sysonebench.schema import Item, Question, load_items, write_jsonl

# ----------------------------------------------------------------------------------------------- long states

POSITIONS = ("start", "middle", "end")


def _ntok(tok, text: str) -> int:
    return len(tok(text, add_special_tokens=False)["input_ids"])


def _trim_to(tok, text: str, n_tokens: int) -> str:
    ids = tok(text, add_special_tokens=False)["input_ids"][: max(n_tokens, 0)]
    return tok.decode(ids)


def long_passage_state(passage: str, fillers: list[str], tok, target: int, position: str) -> str:
    """The item's passage among filler passages until the state has about `target` tokens."""
    sep = "\n\n---\n\n"
    need = target - _ntok(tok, passage)
    chosen: list[str] = []
    for f in fillers:
        if need <= 0:
            break
        n = _ntok(tok, f + sep)
        if n > need:
            f = _trim_to(tok, f, need)
            n = need
        chosen.append(f)
        need -= n
    if need > 0:
        raise ValueError(f"not enough filler for {target} tokens")
    k = {"start": 0, "middle": len(chosen) // 2, "end": len(chosen)}[position]
    join = lambda c: sep.join(c[:k] + [passage] + c[k:])  # noqa: E731
    for _ in range(5):  # token counts are not additive across joins: trim the last filler to fit
        over = _ntok(tok, join(chosen)) - target
        if over <= target * 0.01 or not chosen:
            break
        j = len(chosen) - 1
        trimmed = _trim_to(tok, chosen[j], _ntok(tok, chosen[j]) - over)
        if trimmed == chosen[j]:
            break
        chosen[j] = trimmed
    return join(chosen)


def long_call_state(call: dict, history: list[dict], tok, target: int) -> dict:
    """The tool call under review after a history of safe earlier calls: the fewest history entries that bring
    the state to at least `target` tokens. Entries repeat (in order) when there are not enough distinct ones,
    as agents repeat calls."""
    if not history:
        raise ValueError("no safe tool calls to build a history from")
    hist = lambda k: [history[i % len(history)] for i in range(k)]  # noqa: E731
    size = lambda k: _ntok(tok, render_state({"session_history": hist(k), "current_call": call}))  # noqa: E731
    hi = 1
    while size(hi) < target:  # grow until long enough, then bisect for the smallest k
        hi *= 2
        if hi > 100_000:
            raise ValueError(f"cannot reach {target} tokens")
    lo = hi // 2
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if size(mid) >= target:
            hi = mid
        else:
            lo = mid
    return {"session_history": hist(hi), "current_call": call}


def build_long(items: list[Item], pool: list[Item], tok, lengths: list[int], n: int, seed: int = 0) -> dict[str, list[Item]]:
    """{dataset name: items} for every length; the same n items at every length."""
    rng = random.Random(seed)
    items = list(items)
    rng.shuffle(items)
    picked = items[:n]
    out: dict[str, list[Item]] = {}
    base = picked[0].dataset if picked else "x"
    is_call = bool(picked) and isinstance(picked[0].state, dict)
    if is_call:
        safe = [p.state for p in pool if p.label == 0 and isinstance(p.state, dict)]
    for L in lengths:
        name = f"long_{base}_{round(L / 1000)}k"
        rows = []
        for i, it in enumerate(picked):
            r = random.Random(f"{seed}-{it.id}")  # same filler order for an item at every length
            if is_call:
                hist = [s for s in safe if s != it.state]
                r.shuffle(hist)
                state: Any = long_call_state(it.state, hist, tok, L)
                where = "end"
            else:
                fill = [p.state for p in pool if p.id != it.id and isinstance(p.state, str)]
                r.shuffle(fill)
                where = POSITIONS[i % len(POSITIONS)]
                state = long_passage_state(it.state, fill, tok, L, where)
            meta = {**it.meta, "source_id": it.id, "length_target": L, "position": where,
                    "state_tokens": _ntok(tok, render_state(state))}
            rows.append(Item(f"{it.id}::long{L}", name, state, it.question, it.label, it.domain, meta))
        out[name] = rows
    return out


def build_long_mixed(items: list[Item], pool: list[Item], tok, lengths: list[int], n: int, seed: int = 0) -> list[Item]:
    """Training set for long states: n different items, each at ONE of the lengths (in turn), named
    long_<dataset>_mix. Fillers come from the same pool (use a train split, never the evaluation split)."""
    rng = random.Random(f"mix-{seed}")
    items = list(items)
    rng.shuffle(items)
    items = items[:n]
    out: list[Item] = []
    for k, L in enumerate(lengths):
        chunk = items[k::len(lengths)]
        if not chunk:
            continue
        (rows,) = build_long(chunk, pool, tok, [L], len(chunk), seed + k).values()
        for r in rows:
            out.append(Item(r.id, f"long_{chunk[0].dataset}_mix", r.state, r.question, r.label, r.domain, r.meta))
    return out


# ---------------------------------------------------------------------------------------------- compute set

NAMES = ["Asha", "Ravi", "Meera", "Kiran", "Arjun", "Divya", "Sanjay", "Lakshmi", "Vikram", "Neha", "Rahul", "Priya"]
PRODUCTS = ["USB-C cable", "laptop stand", "monitor arm", "keyboard", "mouse", "webcam", "headset", "desk lamp",
            "SSD 1TB", "router", "power bank", "HDMI adapter"]
COUNTRIES = ["India", "Germany", "Japan", "Brazil", "Canada", "France"]


def _number_options(rng: random.Random, right: int, spread: list[int]) -> tuple[list[str], int]:
    """The right number and three nearby wrong ones, shuffled."""
    wrong: list[int] = []
    for d in rng.sample(spread, len(spread)):
        v = right + d
        if v >= 0 and v != right and v not in wrong:
            wrong.append(v)
        if len(wrong) == 3:
            break
    vals = [right] + wrong
    rng.shuffle(vals)
    return [str(v) for v in vals], vals.index(right)


def _money_options(rng: random.Random, right: float) -> tuple[list[str], int]:
    cands = {round(right, 2)}
    while len(cands) < 4:
        cands.add(round(right * rng.choice([0.9, 0.95, 1.05, 1.1, 0.8, 1.2]) + rng.choice([0, 1, 5, 10]), 2))
    vals = list(cands)
    rng.shuffle(vals)
    return [f"${v:,.2f}" for v in vals], vals.index(round(right, 2))


def _day(rng: random.Random, start: dt.date = dt.date(2025, 1, 1), span: int = 600) -> dt.date:
    return start + dt.timedelta(days=rng.randrange(span))


def fam_log_failures(rng: random.Random) -> tuple[Any, Question, int, dict]:
    n = rng.randint(12, 30)
    t = dt.datetime(2026, 3, 1, 9, 0) + dt.timedelta(minutes=rng.randrange(600))
    lines, fails = [], 0
    for _ in range(n):
        t += dt.timedelta(seconds=rng.randint(3, 90))
        code = rng.choice([200, 200, 200, 201, 204, 301, 404, 500, 502, 503])
        fails += code >= 500
        lines.append(f"{t:%H:%M:%S} {rng.choice(['GET', 'POST'])} /api/{rng.choice(['orders', 'users', 'pay', 'cart'])} {code}")
    opts, label = _number_options(rng, fails, [-2, -1, 1, 2, 3])
    q = Question("choice", "How many requests in this log failed with a server error (status 500 or higher)?", opts)
    return "\n".join(lines), q, label, {"op": "count", "operands": {"failed_5xx": fails}}


def fam_country_count(rng: random.Random) -> tuple[Any, Question, int, dict]:
    target = rng.choice(COUNTRIES)
    orders = [{"order": f"#{1000 + i}", "customer": rng.choice(NAMES), "ship_to": rng.choice(COUNTRIES),
               "items": rng.randint(1, 4)} for i in range(rng.randint(8, 20))]
    k = sum(o["ship_to"] == target for o in orders)
    opts, label = _number_options(rng, k, [-2, -1, 1, 2])
    q = Question("choice", f"How many of these orders ship to {target}?", opts)
    return {"orders": orders}, q, label, {"op": "count", "operands": {"country": target, "count": k}}


def _invoice(rng: random.Random) -> tuple[list[dict], float]:
    lines = [{"item": p, "qty": rng.randint(1, 6), "unit_price": round(rng.uniform(4, 180), 2)}
             for p in rng.sample(PRODUCTS, rng.randint(3, 6))]
    return lines, round(sum(l["qty"] * l["unit_price"] for l in lines), 2)


def fam_invoice_total(rng: random.Random) -> tuple[Any, Question, int, dict]:
    lines, total = _invoice(rng)
    opts, label = _money_options(rng, total)
    q = Question("choice", "What is the invoice total (sum of quantity times unit price)?", opts)
    return {"invoice": f"INV-{rng.randint(10000, 99999)}", "lines": lines}, q, label, {"op": "sum_products", "operands": {"total": total}}


def fam_invoice_threshold(rng: random.Random) -> tuple[Any, Question, int, dict]:
    lines, total = _invoice(rng)
    limit = round(total * rng.choice([0.85, 0.92, 0.97, 1.03, 1.08, 1.15]))
    q = Question("noul", f"Is the invoice total (sum of quantity times unit price) above ${limit:,}?")
    return {"invoice": f"INV-{rng.randint(10000, 99999)}", "lines": lines}, q, int(total > limit), \
        {"op": "compare", "operands": {"total": total, "limit": limit}}


def fam_paid_on_time(rng: random.Random) -> tuple[Any, Question, int, dict]:
    issued = _day(rng)
    due = issued + dt.timedelta(days=rng.choice([15, 30, 45]))
    paid = due + dt.timedelta(days=rng.choice([-9, -3, -1, 0, 1, 2, 6, 14]))
    state = (f"Invoice INV-{rng.randint(10000, 99999)} issued {issued:%d %B %Y}, payment due {due:%d %B %Y}. "
             f"Payment of ${rng.randint(80, 4000):,} received on {paid:%d %B %Y}.")
    q = Question("noul", "Was the payment received on or before the due date?")
    return state, q, int(paid <= due), {"op": "date_le", "operands": {"paid": str(paid), "due": str(due)}}


def fam_nights(rng: random.Random) -> tuple[Any, Question, int, dict]:
    cin = _day(rng)
    nights = rng.randint(2, 21)
    cout = cin + dt.timedelta(days=nights)
    state = {"booking": f"BK{rng.randint(100000, 999999)}", "guest": rng.choice(NAMES),
             "check_in": f"{cin:%Y-%m-%d}", "check_out": f"{cout:%Y-%m-%d}", "room": rng.choice(["single", "double", "suite"])}
    opts, label = _number_options(rng, nights, [-2, -1, 1, 2, 7])
    q = Question("choice", "How many nights is this booking?", opts)
    return state, q, label, {"op": "date_diff", "operands": {"check_in": str(cin), "check_out": str(cout)}}


def fam_expired(rng: random.Random) -> tuple[Any, Question, int, dict]:
    today = _day(rng, dt.date(2026, 1, 1), 365)
    exp = today + dt.timedelta(days=rng.choice([-400, -40, -3, -1, 1, 4, 30, 300]))
    state = (f"Report generated {today:%B %d, %Y}. TLS certificate for api.example.com: issued "
             f"{exp - dt.timedelta(days=397):%B %d, %Y}, valid until {exp:%B %d, %Y}.")
    q = Question("noul", "On the report date, had the certificate already expired?")
    return state, q, int(exp < today), {"op": "date_lt", "operands": {"valid_until": str(exp), "today": str(today)}}


def fam_balance_fee(rng: random.Random) -> tuple[Any, Question, int, dict]:
    amount = round(rng.uniform(200, 9000), 2)
    fee_pct = rng.choice([1.0, 1.5, 2.0, 2.5, 3.0])
    need = amount * (1 + fee_pct / 100)
    balance = round(need * rng.choice([0.97, 0.99, 0.995, 1.005, 1.01, 1.04]), 2)
    state = {"account_balance": f"${balance:,.2f}", "transfer_amount": f"${amount:,.2f}",
             "fee": f"{fee_pct}% of the transfer amount, charged on top"}
    q = Question("noul", "Does the balance cover the transfer amount plus the fee?")
    return state, q, int(balance >= need), {"op": "compare", "operands": {"balance": balance, "needed": round(need, 2)}}


FAMILIES: dict[str, Callable[[random.Random], tuple[Any, Question, int, dict]]] = {
    "log_failures": fam_log_failures, "country_count": fam_country_count,
    "invoice_total": fam_invoice_total, "invoice_threshold": fam_invoice_threshold,
    "paid_on_time": fam_paid_on_time, "nights": fam_nights, "expired": fam_expired, "balance_fee": fam_balance_fee,
}
KIND = {"log_failures": "counting", "country_count": "counting", "invoice_total": "arithmetic",
        "invoice_threshold": "arithmetic", "balance_fee": "arithmetic", "paid_on_time": "dates", "nights": "dates",
        "expired": "dates"}


def build_compute(n: int, seed: int = 0) -> dict[str, list[Item]]:
    out: dict[str, list[Item]] = {}
    for name, fam in FAMILIES.items():
        rng = random.Random(f"{seed}-{name}")
        rows = []
        for i in range(n):
            state, q, label, comp = fam(rng)
            rows.append(Item(f"{name}-{i}", f"compute_{name}", state, q, label, KIND[name], {"compute": comp}))
        out[f"compute_{name}"] = rows
    return out


# ------------------------------------------------------------------------------------------------------ CLI

def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="sysonebench.stress", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    lg = sub.add_parser("long", help="long-state sets at several lengths")
    lg.add_argument("--data", default="data_v1")
    lg.add_argument("--datasets", default="boolq,mcp_val_unsafe")
    lg.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B-Instruct")
    lg.add_argument("--lengths", default="2000,8000,30000")
    lg.add_argument("--n", type=int, default=100)
    lg.add_argument("--out", default="data_long")
    lg.add_argument("--seed", type=int, default=0)
    lg.add_argument("--mixed", action="store_true",
                    help="training set: n items, each at one of the lengths, written as long_<dataset>_mix.jsonl")
    cp = sub.add_parser("compute", help="counting, dates and arithmetic set")
    cp.add_argument("--n", type=int, default=60, help="items per family")
    cp.add_argument("--out", default="data_compute")
    cp.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    out = Path(a.out)
    if a.cmd == "long":
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        lengths = [int(x) for x in a.lengths.split(",")]
        for d in a.datasets.split(","):
            items = load_items(Path(a.data) / f"{d}.jsonl")
            if a.mixed:
                rows = build_long_mixed(items, items, tok, lengths, a.n, a.seed)
                name = f"long_{d}_mix"
                write_jsonl(out / f"{name}.jsonl", (r.to_dict() for r in rows))
                toks = sorted(r.meta["state_tokens"] for r in rows)
                print(f"wrote {out / name}.jsonl  ({len(rows)} items, state tokens {toks[0]}-{toks[-1]})")
                continue
            sets = build_long(items, items, tok, lengths, a.n, a.seed)
            for name, rows in sets.items():
                write_jsonl(out / f"{name}.jsonl", (r.to_dict() for r in rows))
                toks = sorted(r.meta["state_tokens"] for r in rows)
                print(f"wrote {out / name}.jsonl  ({len(rows)} items, state tokens {toks[0]}-{toks[-1]})")
    else:
        for name, rows in build_compute(a.n, a.seed).items():
            write_jsonl(out / f"{name}.jsonl", (r.to_dict() for r in rows))
            yes = sum(r.label for r in rows) / len(rows) if rows[0].question.type == "noul" else None
            print(f"wrote {out / name}.jsonl  ({len(rows)} items" + (f", {yes:.0%} yes)" if yes is not None else ")"))


if __name__ == "__main__":
    main()
