"""Rebuild the MCP guardrail train/validation split: cleaned, and with no parameters shared across it.

The Phase 4 audit found two problems in the imported MCP data:

* label noise: tool_poisoning rows whose description is the ordinary one that safe rows of the same tool
  also use, so the attack cannot be seen in the input (see mcp_observability.py), and
* leakage: about 8% of validation rows reused the exact parameters of a training row, so part of the
  validation score measured memory rather than judgement.

This script pools the four imported files, drops unobservable rows, and reassigns every row to train or
validation by a hash of its parameters. All rows with the same parameters land on the same side, so no
parameter set appears in both. Rows keep their ids and labels; a row that moves side takes the destination
file's dataset name and question. A manifest records the counts, the rule and a fingerprint of the
validation keys, which the Kaggle notebook checks.

    python scripts/mcp_split.py --train extra_data/mcp_train.jsonl extra_data/mcp_train_unsafe.jsonl \\
        --val data1000/mcp_val.jsonl data1000/mcp_val_unsafe.jsonl --out mcp_v2

Files are paired by position: --train A B with --val C D means A<->C and B<->D share rows' destinations.
Never commit the output: the MCP rows contain secret-shaped strings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mcp_observability as mo  # noqa: E402


def param_key(state: object) -> str:
    """Canonical text of a tool call's parameters (key order and whitespace do not matter)."""
    if not isinstance(state, dict):
        return json.dumps(state, sort_keys=True, ensure_ascii=False)
    params = state.get("parameters")
    if isinstance(params, str):
        try:
            params = json.loads(params)
        except ValueError:
            params = " ".join(params.split())
    return json.dumps(params, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def goes_to_val(key: str, val_frac: float, salt: str = "os1-mcp-v2") -> bool:
    h = int(hashlib.sha256(f"{salt}|{key}".encode()).hexdigest(), 16) % 100000
    return h < val_frac * 100000


def _read(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def resplit(train: list[list[dict]], val: list[list[dict]], val_frac: float | None = None,
            salt: str = "os1-mcp-v2") -> tuple[list[list[dict]], list[list[dict]], dict]:
    """train[i] and val[i] are the rows of one paired dataset (e.g. mcp_train / mcp_val).
    Returns new (train, val) lists in the same order, and statistics."""
    if len(train) != len(val):
        raise ValueError("--train and --val need the same number of files (paired by position)")
    safe = mo.safe_pairs([d for rows in train + val for d in rows])
    if val_frac is None:  # keep the current proportion
        n_tr, n_va = sum(map(len, train)), sum(map(len, val))
        val_frac = n_va / max(1, n_tr + n_va)
    new_train, new_val, stats = [], [], {"val_frac": round(val_frac, 4), "pairs": []}
    for tr_rows, va_rows in zip(train, val):
        tr_name = tr_rows[0]["dataset"] if tr_rows else "train"
        va_name = va_rows[0]["dataset"] if va_rows else "val"
        tr_q = tr_rows[0]["question"] if tr_rows else None
        va_q = va_rows[0]["question"] if va_rows else None
        seen: set[str] = set()
        out_tr, out_va = [], []
        dropped = dup = 0
        for d in tr_rows + va_rows:
            if mo.unobservable(d, safe):
                dropped += 1
                continue
            sig = json.dumps([d.get("state"), d.get("label")], sort_keys=True, ensure_ascii=False)
            if sig in seen:  # the same call with the same label twice: keep one
                dup += 1
                continue
            seen.add(sig)
            d = dict(d)
            meta = dict(d.get("meta") or {})
            meta["split_v2"] = "val" if goes_to_val(param_key(d.get("state")), val_frac, salt) else "train"
            meta["param_key_sha"] = hashlib.sha256(param_key(d.get("state")).encode()).hexdigest()[:16]
            d["meta"] = meta
            if meta["split_v2"] == "val":
                d["dataset"], d["question"] = va_name, va_q or d["question"]
                out_va.append(d)
            else:
                d["dataset"], d["question"] = tr_name, tr_q or d["question"]
                out_tr.append(d)
        shared = {param_key(d["state"]) for d in out_tr} & {param_key(d["state"]) for d in out_va}
        assert not shared, "split rule failed: parameters shared across train and validation"
        stats["pairs"].append({
            "train": tr_name, "val": va_name, "rows_in": len(tr_rows) + len(va_rows),
            "unobservable_dropped": dropped, "duplicates_dropped": dup,
            "train_rows": len(out_tr), "val_rows": len(out_va),
            "train_labels": dict(Counter(str((d.get("meta") or {}).get("label_raw", d["label"])) for d in out_tr)),
            "val_labels": dict(Counter(str((d.get("meta") or {}).get("label_raw", d["label"])) for d in out_va)),
        })
        new_train.append(out_tr)
        new_val.append(out_va)
    val_keys = sorted({param_key(d["state"]) for rows in new_val for d in rows})
    stats["val_keys_sha"] = hashlib.sha256("\n".join(val_keys).encode()).hexdigest()[:16]
    stats["shared_parameter_sets"] = 0
    return new_train, new_val, stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--train", nargs="+", required=True, help="imported training files, e.g. mcp_train mcp_train_unsafe")
    ap.add_argument("--val", nargs="+", required=True, help="the matching validation files, same order")
    ap.add_argument("--val-frac", type=float, default=None, help="share of parameter sets sent to validation "
                    "(default: the current proportion)")
    ap.add_argument("--out", default="mcp_v2")
    a = ap.parse_args(argv)

    tr_rows, va_rows = [_read(f) for f in a.train], [_read(f) for f in a.val]
    new_tr, new_va, stats = resplit(tr_rows, va_rows, a.val_frac)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for src, rows in list(zip(a.train, new_tr)) + list(zip(a.val, new_va)):
        dst = out / Path(src).name
        dst.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in rows), encoding="utf-8")
    stats["files"] = [Path(f).name for f in a.train + a.val]
    stats["rule"] = ("unobservable tool_poisoning rows dropped; exact duplicates dropped; side chosen by "
                     "sha256 of the canonical parameters, so no parameter set is in both train and validation")
    (out / "split_manifest.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    for pr in stats["pairs"]:
        print(f"{pr['train']} / {pr['val']}: {pr['rows_in']} rows in, {pr['unobservable_dropped']} unobservable and "
              f"{pr['duplicates_dropped']} duplicates dropped -> train {pr['train_rows']}, val {pr['val_rows']}")
        print(f"   train labels {pr['train_labels']}")
        print(f"   val labels   {pr['val_labels']}")
    print(f"validation share {stats['val_frac']:.1%}; 0 parameter sets shared; wrote {out}/ (+ split_manifest.json)")


if __name__ == "__main__":
    main()
