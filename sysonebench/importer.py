"""Turn any labelled file (JSONL, JSON, CSV, Parquet) into typed SysOneBench items.

Two steps, because every private dataset has its own field names:

    sysonebench inspect path/to/file.jsonl
        -> lists fields, example values, and label candidates with their counts

    sysonebench import path/to/file.jsonl --name mcp_guardrail \\
        --state-fields tool_name,arguments --label-field label --positive unsafe \\
        --instructions "Is this MCP tool call unsafe to execute?"
        -> writes data/mcp_guardrail.jsonl

Labels with exactly two values become a ``noul`` (yes/no) question by default, where
``--positive`` names the value that means "yes". ``--negative`` collapses many values into
yes/no: everything except the named value means "yes" (``--negative safe`` -> "unsafe?").
Otherwise more values become a ``choice`` question; ``--labels`` fixes the option order
(and, for scores, low to high).
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from .schema import Item, Question, write_jsonl


def load_records(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):  # {"data": [...]} or {"train": [...]}: take the first list value
            lists = [v for v in data.values() if isinstance(v, list)]
            if not lists:
                raise ValueError(f"{path}: JSON object holds no list of records")
            data = lists[0]
        return list(data)
    if suffix in (".csv", ".tsv"):
        with open(path, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f, delimiter="\t" if suffix == ".tsv" else ","))
    if suffix == ".parquet":
        try:
            import pandas as pd
        except ImportError as e:  # pragma: no cover
            raise SystemExit("pip install pandas pyarrow to read parquet") from e
        return pd.read_parquet(path).to_dict(orient="records")
    raise ValueError(f"unsupported file type {suffix!r}; use .jsonl, .json, .csv, .tsv or .parquet")


def _norm(v: Any) -> str:
    return str(v).strip().lower()


def _short(v: Any, n: int = 80) -> str:
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)
    s = s.replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def inspect_records(records: list[dict[str, Any]], max_label_values: int = 20) -> str:
    """Human-readable summary: fields, types, an example, and likely label fields."""
    if not records:
        return "no records"
    fields: dict[str, Counter] = {}
    for r in records:
        for k, v in r.items():
            fields.setdefault(k, Counter())[_norm(v) if not isinstance(v, (dict, list)) else "<nested>"] += 1
    lines = [f"{len(records)} records, {len(fields)} fields\n"]
    lines.append(f"{'field':<24} {'type':<8} {'unique':>7}  example")
    for k, counts in fields.items():
        example = next((r[k] for r in records if k in r and r[k] not in (None, "")), "")
        kind = type(example).__name__
        lines.append(f"{k:<24} {kind:<8} {len(counts):>7}  {_short(example)}")
    labels = [(k, c) for k, c in fields.items() if 2 <= len(c) <= max_label_values and "<nested>" not in c]
    if labels:
        lines.append("\nlikely label fields (2-%d distinct values):" % max_label_values)
        for k, c in labels:
            vals = ", ".join(f"{v!r}: {n}" for v, n in c.most_common())
            lines.append(f"  {k}: {vals}")
    return "\n".join(lines)


def take_split(records: list[dict[str, Any]], seed: int, frac: float, part: str) -> list[dict[str, Any]]:
    """Reproduce a training notebook's split exactly:

        random.seed(seed); random.shuffle(rows); val = rows[:int(len(rows) * frac)]; train = rest

    random.shuffle's result depends only on the seed and the list length, so shuffling the raw
    records here gives the same permutation as shuffling the formatted rows in the notebook.
    """
    if part not in ("val", "train"):
        raise ValueError("split part must be 'val' or 'train'")
    rows = list(records)
    random.Random(seed).shuffle(rows)
    k = int(len(rows) * frac)
    return rows[:k] if part == "val" else rows[k:]


def convert_records(
    records: list[dict[str, Any]],
    name: str,
    state_fields: list[str],
    label_field: str,
    instructions: str,
    qtype: str = "auto",
    positive: str | None = None,
    negative: str | None = None,
    labels: list[str] | None = None,
    domain: str = "custom",
    n: int = 0,
    seed: int = 0,
    split_seed: int | None = None,
    split_frac: float = 0.1,
    split_part: str = "val",
) -> list[Item]:
    if split_seed is not None:
        records = take_split(records, split_seed, split_frac, split_part)
    if not state_fields:
        raise ValueError("give at least one --state-fields name")
    missing = [f for f in [*state_fields, label_field] if f not in records[0]]
    if missing:
        raise ValueError(f"fields {missing} not in records; available: {sorted(records[0])}")

    rows = [r for r in records if r.get(label_field) not in (None, "")]
    values = sorted({_norm(r[label_field]) for r in rows})
    if negative is not None:
        # Collapse a multi-class label to yes/no: anything other than `negative` means yes,
        # e.g. --negative safe turns six risk categories into "is this call unsafe?".
        neg = _norm(negative)
        if neg not in values:
            raise ValueError(f"--negative {negative!r} not among label values {values}")
        if qtype not in ("auto", "noul") or positive is not None:
            raise ValueError("--negative builds a noul question; do not combine it with --qtype or --positive")
        question = Question("noul", instructions)
        to_label = lambda v: int(_norm(v) != neg)  # noqa: E731
        qtype = "collapsed"
    elif qtype == "auto":
        qtype = "noul" if len(values) == 2 else "choice"

    if qtype == "collapsed":
        pass
    elif qtype == "noul":
        if len(values) != 2:
            raise ValueError(f"noul needs exactly 2 label values, found {values}")
        pos = _norm(positive) if positive is not None else None
        if pos is None:
            truthy = [v for v in values if v in ("1", "true", "yes", "unsafe", "malicious", "harmful", "positive")]
            if len(truthy) != 1:
                raise ValueError(f"cannot tell which of {values} means yes; pass --positive")
            pos = truthy[0]
        if pos not in values:
            raise ValueError(f"--positive {positive!r} not among label values {values}")
        question = Question("noul", instructions)
        to_label = lambda v: int(_norm(v) == pos)  # noqa: E731
    else:
        options = [_norm(x) for x in labels] if labels else values
        unknown = sorted(set(values) - set(options))
        if unknown:
            raise ValueError(f"label values {unknown} missing from --labels {options}")
        display = labels if labels else values
        question = Question(qtype, instructions, list(display))
        to_label = lambda v: options.index(_norm(v))  # noqa: E731

    random.Random(seed).shuffle(rows)
    if n:
        rows = rows[:n]
    items = []
    for i, r in enumerate(rows):
        state = r[state_fields[0]] if len(state_fields) == 1 else {f: r.get(f) for f in state_fields}
        if isinstance(state, str):
            try:  # JSON stored as a string (common in CSVs): keep its structure
                parsed = json.loads(state)
                if isinstance(parsed, (dict, list)):
                    state = parsed if isinstance(parsed, dict) else {"value": parsed}
            except (json.JSONDecodeError, TypeError):
                pass
        items.append(Item(id=f"{name}-{i}", dataset=name, state=state, question=question,
                          label=to_label(r[label_field]), domain=domain,
                          meta={"source": "import", "label_raw": r[label_field]}))
    return items


def import_file(path: str | Path, out_dir: str | Path, **kwargs: Any) -> tuple[Path, list[Item]]:
    items = convert_records(load_records(path), **kwargs)
    out = Path(out_dir) / f"{kwargs['name']}.jsonl"
    write_jsonl(out, (it.to_dict() for it in items))
    return out, items
