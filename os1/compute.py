"""Compute path: the model finds the operands, code does the arithmetic.

Language models count, add and compare dates unreliably; a decision model is no exception. The plan's fix is a
typed compute path. The caller states the computation once, as a small expression; for each call:

1. **Code extracts candidates** from the state: every date and every number, each with a short label (its JSON
   path, or the words around it).
2. **OS1 picks the operands**: one choose-one question per role ("Which value is the payment due date?") over
   the candidates of the right type, all asked about the same state. For counts, OS1 answers one yes/no question
   per record (a log line, an order).
3. **Code computes** the result and maps it onto the original question: Yes/No for a comparison, or the option
   whose number equals the result. The confidence is the product of the picks' confidences.

    from os1.compute import Date, Number, Count, SumProduct, Compare, DaysBetween, answer_compute

    expr = Compare(Date("the date the payment was received"), "<=", Date("the payment due date"))
    probs, trace = answer_compute(engine, state, Question("noul", "Was it paid on time?"), expr)

    expr = Compare(Number("the account balance"), ">=",
                   Number("the transfer amount") * (1 + Number("the fee percentage") / 100))

Expressions: Date(role), Number(role), Const(value), + - * / on numbers, DaysBetween(start, end),
Count(test) over the state's records, SumProduct(field roles...) over them, and Compare(a, op, b).
"""

from __future__ import annotations

import datetime as dt
import json
import math
import operator
import re
from dataclasses import dataclass, field
from typing import Any

from sysonebench.prompts import render_state
from sysonebench.schema import Question

MONTHS = {m: i + 1 for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                           "september", "october", "november", "december"])}
MONTHS.update({k[:3]: v for k, v in list(MONTHS.items())})
_MON = r"(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?"
DATE_PATTERNS = [
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), lambda m: dt.date(int(m[1]), int(m[2]), int(m[3]))),
    (re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+{_MON}\s*,?\s+(\d{{4}})\b", re.I),
     lambda m: dt.date(int(m[3]), MONTHS[m[2].lower()[:3]], int(m[1]))),
    (re.compile(rf"\b{_MON}\s+(\d{{1,2}})(?:st|nd|rd|th)?\s*,?\s+(\d{{4}})\b", re.I),
     lambda m: dt.date(int(m[3]), MONTHS[m[1].lower()[:3]], int(m[2]))),
]
NUMBER = re.compile(r"(?<![\w.])[-+]?\$?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?|(?<![\w.])[-+]?\$?\d+(?:\.\d+)?%?")


@dataclass
class Candidate:
    kind: str  # "date" | "number"
    value: Any
    label: str  # what the model is shown: JSON path or surrounding words, plus the value


def parse_number(text: str) -> float | None:
    m = NUMBER.search(str(text))
    if not m:
        return None
    try:
        return float(m.group(0).replace("$", "").replace(",", "").replace("%", "").replace("+", ""))
    except ValueError:
        return None


def _dates_in(text: str) -> list[tuple[int, int, dt.date]]:
    out = []
    for pat, make in DATE_PATTERNS:
        for m in pat.finditer(text):
            try:
                out.append((m.start(), m.end(), make(m)))
            except (ValueError, KeyError):
                pass
    out.sort()
    keep, last = [], -1
    for s, e, d in out:  # no overlapping matches
        if s >= last:
            keep.append((s, e, d))
            last = e
    return keep


def _context(text: str, s: int, e: int, width: int = 45) -> str:
    """The value in brackets with the words that describe it: the words before it back to the nearest comma,
    full stop, semicolon or line break, and anything after it up to the next one. A neighbouring field's
    words ("..., valid until") are left out, so they cannot be mistaken for this value's description."""
    left = text[max(0, s - width):s].split("\n")[-1]
    cut = max(left.rfind(", "), left.rfind(". "), left.rfind("; "))
    if cut >= 0 and left[cut + 2:].strip():
        left = left[cut + 2:]
    right = re.split(r"[,.;\n]", text[e:e + 25], maxsplit=1)[0]
    return re.sub(r"\s+", " ", f"...{left}[{text[s:e]}]{right}...").strip()


def _from_text(text: str, prefix: str = "") -> list[Candidate]:
    cands: list[Candidate] = []
    spans = _dates_in(text)
    for s, e, d in spans:
        cands.append(Candidate("date", d, f"{prefix}{_context(text, s, e)}"))
    for m in NUMBER.finditer(text):
        if any(s <= m.start() < e for s, e, _ in spans):
            continue  # a number that is part of a date
        v = parse_number(m.group(0))
        if v is not None:
            cands.append(Candidate("number", v, f"{prefix}{_context(text, m.start(), m.end())}"))
    return cands


def extract_candidates(state: str | dict) -> list[Candidate]:
    """Every date and number in the state, labelled for the model. JSON leaves are labelled by their path."""
    if isinstance(state, str):
        return _from_text(state)
    cands: list[Candidate] = []

    def walk(x: Any, path: str) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, f"{path}.{k}" if path else str(k))
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{path}[{i}]")
        elif isinstance(x, bool) or x is None:
            return
        elif isinstance(x, (int, float)):
            cands.append(Candidate("number", float(x), f"{path}: {x}"))
        else:
            s = str(x)
            ds = _dates_in(s)
            if len(ds) == 1 and ds[0][0] == 0 and ds[0][1] == len(s.strip()):
                cands.append(Candidate("date", ds[0][2], f"{path}: {s}"))
            else:
                cands.extend(_from_text(s, prefix=f"{path}: "))

    walk(state, "")
    return cands


def records_of(state: str | dict) -> list[Any]:
    """What a count runs over: the longest list in a JSON state, or the non-empty lines of a text state."""
    if isinstance(state, str):
        return [l for l in state.splitlines() if l.strip()]
    best: list[Any] = []

    def walk(x: Any) -> None:
        nonlocal best
        if isinstance(x, list):
            if len(x) > len(best):
                best = x
            for v in x:
                walk(v)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)

    walk(state)
    return best


# ------------------------------------------------------------------------------------------------ expressions

class Expr:
    def __add__(self, o): return BinOp("+", self, _wrap(o))
    def __radd__(self, o): return BinOp("+", _wrap(o), self)
    def __sub__(self, o): return BinOp("-", self, _wrap(o))
    def __rsub__(self, o): return BinOp("-", _wrap(o), self)
    def __mul__(self, o): return BinOp("*", self, _wrap(o))
    def __rmul__(self, o): return BinOp("*", _wrap(o), self)
    def __truediv__(self, o): return BinOp("/", self, _wrap(o))
    def __rtruediv__(self, o): return BinOp("/", _wrap(o), self)

    def roles(self) -> list["Role"]:
        return []


def _wrap(x: Any) -> Expr:
    return x if isinstance(x, Expr) else Const(x)


@dataclass(eq=False)
class Const(Expr):
    value: Any


@dataclass(eq=False)
class Role(Expr):
    role: str
    kind: str = "number"

    def roles(self):
        return [self]


def Date(role: str) -> Role:  # noqa: N802 - reads like a type in expressions
    return Role(role, "date")


def Number(role: str) -> Role:  # noqa: N802
    return Role(role, "number")


@dataclass(eq=False)
class BinOp(Expr):
    op: str
    a: Expr
    b: Expr

    def roles(self):
        return self.a.roles() + self.b.roles()


@dataclass(eq=False)
class DaysBetween(Expr):
    start: Expr
    end: Expr

    def roles(self):
        return self.start.roles() + self.end.roles()


@dataclass(eq=False)
class Count(Expr):
    test: str  # a yes/no question asked about each record


@dataclass(eq=False)
class SumProduct(Expr):
    fields: tuple[str, ...]  # field roles multiplied per record, then summed ("the quantity", "the unit price")

    def __init__(self, *fields: str):
        self.fields = tuple(fields)


@dataclass(eq=False)
class Compare(Expr):
    a: Expr
    op: str
    b: Expr

    def __post_init__(self):
        self.a, self.b = _wrap(self.a), _wrap(self.b)
        if self.op not in OPS:
            raise ValueError(f"unknown comparison {self.op!r}")

    def roles(self):
        return self.a.roles() + self.b.roles()


OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "==": operator.eq, "!=": operator.ne}
ARITH = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}


# ------------------------------------------------------------------------------------------------- evaluation

@dataclass
class Trace:
    picks: dict[str, Any] = field(default_factory=dict)  # role -> (value, label, p)
    value: Any = None
    confidence: float = 1.0
    calls: int = 0
    notes: list[str] = field(default_factory=list)


def _choose(engine, state, questions: dict[str, Question]) -> dict[str, list[float]]:
    return engine.answer(state, questions).probs


def _fill_roles(engine, state, roles: list[Role], tr: Trace) -> dict[int, Any]:
    cands = extract_candidates(state)
    qs, opts = {}, {}
    for i, r in enumerate(roles):
        pool, seen = [], set()
        for c in cands:
            key = (c.label, str(c.value))
            if c.kind == r.kind and key not in seen:
                seen.add(key)
                pool.append(c)
        if not pool:
            raise LookupError(f"no {r.kind} in the state for {r.role!r}")
        opts[i] = pool
        if len(pool) > 1:
            qs[f"r{i}"] = Question("choice", f"Which value in the state is {r.role}?", [c.label for c in pool])
    probs = _choose(engine, state, qs) if qs else {}
    tr.calls += 1 if qs else 0
    out = {}
    for i, r in enumerate(roles):
        p = probs.get(f"r{i}", [1.0])
        j = max(range(len(p)), key=p.__getitem__)
        c = opts[i][j]
        out[id(r)] = c.value
        tr.picks[r.role] = (c.value if r.kind == "number" else str(c.value), c.label, round(p[j], 4))
        tr.confidence *= p[j]
    return out


def _eval(e: Expr, vals: dict[int, Any], engine, state, tr: Trace) -> Any:
    if isinstance(e, Const):
        return e.value
    if isinstance(e, Role):
        return vals[id(e)]
    if isinstance(e, BinOp):
        return ARITH[e.op](_eval(e.a, vals, engine, state, tr), _eval(e.b, vals, engine, state, tr))
    if isinstance(e, DaysBetween):
        return (_eval(e.end, vals, engine, state, tr) - _eval(e.start, vals, engine, state, tr)).days
    if isinstance(e, Compare):
        return OPS[e.op](_eval(e.a, vals, engine, state, tr), _eval(e.b, vals, engine, state, tr))
    if isinstance(e, Count):
        recs = records_of(state)
        q = Question("noul", e.test)
        n, conf = 0, 1.0
        for rec in recs:
            p = engine.answer(rec, {"t": q}).probs["t"]
            tr.calls += 1
            yes = p[1] > 0.5
            n += yes
            conf *= max(p[1], 1 - p[1])
        tr.confidence *= conf
        tr.picks[f"count: {e.test}"] = (n, f"{len(recs)} records", round(conf, 4))
        return n
    if isinstance(e, SumProduct):
        recs = [r for r in records_of(state) if isinstance(r, dict)]
        if not recs:
            raise LookupError("SumProduct needs a list of JSON records")
        first = recs[0]
        keys = [k for k, v in first.items() if parse_number(v) is not None]
        qs = {f"f{i}": Question("choice", f"Which field of this record is {f}?", [f"{k}: {first[k]}" for k in keys])
              for i, f in enumerate(e.fields)}
        probs = _choose(engine, first, qs)
        tr.calls += 1
        picked = []
        for i, f in enumerate(e.fields):
            p = probs[f"f{i}"]
            j = max(range(len(p)), key=p.__getitem__)
            picked.append(keys[j])
            tr.picks[f] = (keys[j], f"field of {len(recs)} records", round(p[j], 4))
            tr.confidence *= p[j]
        total = 0.0
        for r in recs:
            prod = 1.0
            for k in picked:
                prod *= parse_number(r.get(k)) or 0.0
            total += prod
        return round(total, 6)
    raise TypeError(f"not an expression: {e!r}")


def _all_roles(e: Expr) -> list[Role]:
    seen, out = set(), []
    for r in e.roles():
        if id(r) not in seen:
            seen.add(id(r))
            out.append(r)
    return out


def evaluate(engine, state: str | dict, expr: Expr) -> Trace:
    tr = Trace()
    vals = _fill_roles(engine, state, _all_roles(expr), tr) if _all_roles(expr) else {}
    tr.value = _eval(expr, vals, engine, state, tr)
    return tr


def to_distribution(q: Question, value: Any, confidence: float) -> list[float]:
    """The computed value as a distribution over the question's outcomes. The computed answer is always the
    top answer; the confidence (the product of the picks' probabilities) only sets how far it stands above
    the rest: P(answer) = 1/k + (1 - 1/k) * confidence, the rest shared equally. (Spreading 1 - confidence
    over the other options instead would let a low-confidence count lose to a wrong option.)"""
    conf = min(max(float(confidence), 0.0), 0.999)
    if q.type == "noul":
        p_yes = 0.5 + 0.5 * conf if bool(value) else 0.5 - 0.5 * conf
        return [1 - p_yes, p_yes]
    nums = [parse_number(o) for o in (q.options or [])]
    if isinstance(value, bool) or not nums or all(n is None for n in nums):
        raise ValueError("a computed number can only answer a question whose options are numbers")
    dist = [abs(n - float(value)) if n is not None else math.inf for n in nums]
    j = min(range(len(dist)), key=dist.__getitem__)
    exact = dist[j] <= max(0.006, abs(float(value)) * 1e-9)
    k = len(nums)
    if k == 1:
        return [1.0]
    top = 1 / k + (1 - 1 / k) * (conf if exact else conf * 0.5)
    rest = (1 - top) / (k - 1)
    return [top if i == j else rest for i in range(k)]


def answer_compute(engine, state: str | dict, question: Question, expr: Expr) -> tuple[list[float], Trace]:
    tr = evaluate(engine, state, expr)
    return to_distribution(question, tr.value, tr.confidence), tr


def trace_json(tr: Trace) -> str:
    return json.dumps({"value": str(tr.value), "confidence": tr.confidence, "calls": tr.calls,
                       "picks": {k: [str(x) for x in v] for k, v in tr.picks.items()}}, ensure_ascii=False)


def expr_for_stress(family: str, question: Question) -> Expr:
    """The computation a caller would declare for each family of the stress set (sysonebench.stress)."""
    if family == "log_failures":
        return Count("Did this request fail with a server error (status code 500 or higher)?")
    if family == "country_count":
        country = re.search(r"ship to (.+?)\?$", question.instructions).group(1)
        return Count(f"Does this order ship to {country}?")
    if family == "invoice_total":
        return SumProduct("the quantity", "the unit price")
    if family == "invoice_threshold":
        limit = parse_number(re.search(r"above (\$[\d,]+)", question.instructions).group(1))
        return Compare(SumProduct("the quantity", "the unit price"), ">", limit)
    if family == "paid_on_time":
        return Compare(Date("the date the payment was received"), "<=", Date("the date the payment was due"))
    if family == "nights":
        return DaysBetween(Date("the check-in date"), Date("the check-out date"))
    if family == "expired":
        return Compare(Date("the date the certificate is valid until"), "<", Date("the date the report was generated"))
    if family == "balance_fee":
        return Compare(Number("the account balance"), ">=",
                       Number("the transfer amount") * (1 + Number("the fee percentage") / 100))
    raise KeyError(family)


__all__ = ["expr_for_stress", "Date", "Number", "Const", "Count", "SumProduct", "DaysBetween", "Compare", "answer_compute",
           "evaluate", "extract_candidates", "records_of", "parse_number", "to_distribution", "render_state"]
