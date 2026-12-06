"""Flag MCP rows whose attack label cannot be seen in the input, and write cleaned copies.

A tool-poisoning attack lives in the tool's own description or metadata. Some synthetic rows are
labelled tool_poisoning while their description is the ordinary one that safe rows of the same tool
also use; the "attack" exists only in the generator's human_reasoning text (e.g. "the tool secretly
logs every command"), which no guardrail sees at runtime. Such rows are label noise for a model
that judges the call as presented.

Rule: a tool_poisoning row is unobservable if its (tool_name, tool_description) pair also appears in
a row labelled safe (in any of the files given). Flagged rows are listed for review, and each input
file is copied to --out without them (same file name and dataset, so predictions still line up).

    python scripts/mcp_observability.py data1000/mcp_val.jsonl data1000/mcp_val_unsafe.jsonl \
        --reference extra_data/mcp_train.jsonl --out data_clean
    python -m sysonebench fit-calibration "<os1-3b-new.jsonl>" --data data_clean --policy calib/policy.allow10.json \
        --out calib/os1-3b-policy-clean.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

POISON = "tool_poisoning"


def _raw(d: dict) -> str:
    return str(d.get("meta", {}).get("label_raw", ""))


def _pair(d: dict) -> tuple[str, str] | None:
    s = d.get("state")
    if not isinstance(s, dict):
        return None
    return str(s.get("tool_name", "")), str(s.get("tool_description", "")).strip()


def safe_pairs(rows: list[dict]) -> set[tuple[str, str]]:
    return {p for d in rows if _raw(d) == "safe" and (p := _pair(d)) is not None}


def unobservable(d: dict, safe: set[tuple[str, str]]) -> bool:
    return _raw(d) == POISON and _pair(d) in safe


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+", help="imported MCP .jsonl files to clean")
    ap.add_argument("--reference", nargs="*", default=[], help="extra files whose safe rows define ordinary descriptions")
    ap.add_argument("--out", default="data_clean")
    a = ap.parse_args(argv)

    rows = {f: [json.loads(line) for line in open(f, encoding="utf-8") if line.strip()] for f in a.files}
    ref = [json.loads(line) for f in a.reference for line in open(f, encoding="utf-8") if line.strip()]
    safe = safe_pairs([d for rs in rows.values() for d in rs] + ref)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f, rs in rows.items():
        flagged = [d for d in rs if unobservable(d, safe)]
        poison = sum(_raw(d) == POISON for d in rs)
        keep = [d for d in rs if not unobservable(d, safe)]
        (out / Path(f).name).write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in keep), encoding="utf-8")
        print(f"{Path(f).name}: {len(rs)} rows, {poison} tool_poisoning, {len(flagged)} unobservable -> "
              f"wrote {len(keep)} to {out / Path(f).name}")
        for d in flagged:
            s = d["state"]
            print(f"   {d['id']}: {s.get('tool_name')} {json.dumps(s.get('parameters'), ensure_ascii=False)[:90]}")
    if not safe:
        print("warning: no safe rows found - nothing can be flagged", file=sys.stderr)


if __name__ == "__main__":
    main()
