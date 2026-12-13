"""Measure what a Jev call costs before spending a small balance on a benchmark.

Spends exactly two calls: one with a single yes/no question, one with three questions (yes/no, choice,
score) about the same state, reading the balance before and after each. Prints the raw answers (to check
the parser), the cost per call, whether cost grows with the number of questions, and how many benchmark
calls the remaining balance covers. The API key is read from JEV_AI_API_KEY and is never printed.

    set JEV_AI_API_KEY=sk_jev-ai_...        (in your terminal, not in a file you commit)
    python scripts\\jev_budget.py --base-url https://jev-ai.pro/api --model jev-1.14.0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import httpx  # noqa: E402

from sysonebench.backends import JevBackend  # noqa: E402
from sysonebench.schema import Question  # noqa: E402

STATE = ("Hi, I was charged twice for my March invoice and I still can't log in to download the receipt. "
         "Please fix this today.")
QS = {
    "billing": {"type": "noul", "instructions": "Is the message about a billing problem?"},
    "team": {"type": "choice", "instructions": "Which team should handle it?",
             "criteria": {"billing": "billing", "technical": "technical", "sales": "sales"}},
    "urgency": {"type": "score", "instructions": "How urgent is the message?",
                "criteria": ["not urgent", "somewhat urgent", "very urgent"]},
}


def balance(c: httpx.Client, base: str, h: dict) -> dict:
    r = c.get(f"{base}/v1/credits", headers=h)
    r.raise_for_status()
    return r.json()


def spent(before: dict, after: dict) -> dict:
    out = {}
    for k, v in before.items():
        if isinstance(v, (int, float)) and isinstance(after.get(k), (int, float)) and after[k] != v:
            out[k] = v - after[k]
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base-url", default="https://jev-ai.pro/api")
    ap.add_argument("--model", default="jev-1.14.0")
    a = ap.parse_args(argv)
    key = os.environ.get("JEV_AI_API_KEY") or os.environ.get("TYPESAFE_API_KEY")
    if not key:
        raise SystemExit("set JEV_AI_API_KEY in this terminal first (never paste it into chat or a committed file)")
    base, h = a.base_url.rstrip("/"), {"Authorization": f"Bearer {key}"}
    c = httpx.Client(timeout=60)

    r = c.get(f"{base}/v1/models", headers=h)
    print("models:", r.status_code, json.dumps(r.json(), ensure_ascii=False)[:800])
    b0 = balance(c, base, h)
    print("balance before:", b0)

    def call(questions: dict) -> tuple[dict, dict]:
        r = c.post(f"{base}/v1/systemone", headers=h, json={"state": STATE, "model": a.model, "questions": questions})
        if r.status_code != 200:
            raise SystemExit(f"call failed: {r.status_code} {r.text[:500]}")
        return r.json(), balance(c, base, h)

    one, b1 = call({"billing": QS["billing"]})
    print("\ncall 1 (1 question):", json.dumps(one, ensure_ascii=False)[:600])
    print("   cost:", spent(b0, b1) or "nothing visible", "| balance:", b1)
    three, b2 = call(QS)
    print("\ncall 2 (3 questions):", json.dumps(three, ensure_ascii=False)[:1500])
    print("   cost:", spent(b1, b2) or "nothing visible", "| balance:", b2)

    # Parser check: what OS1's benchmark would read from these answers.
    for qid, spec in QS.items():
        opts = list(spec.get("criteria") or []) if spec["type"] != "noul" else None
        q = Question(spec["type"], spec["instructions"], opts)
        try:
            print(f"   parsed {qid}: {[round(p, 3) for p in JevBackend.parse(q, three['answers'][qid])[0]]}")
        except Exception as e:  # noqa: BLE001
            print(f"   parsed {qid}: FAILED ({e}) - send me this output")

    c1, c3 = spent(b0, b1), spent(b1, b2)
    for k in c1:
        if c1[k] > 0:
            per_call = max(c1[k], c3.get(k, 0))
            left = b2.get(k, 0)
            print(f"\n{k}: one question cost {c1[k]}, three questions cost {c3.get(k, 0)}; "
                  f"{left} left covers about {int(left // per_call)} more calls at the higher rate")


if __name__ == "__main__":
    main()
