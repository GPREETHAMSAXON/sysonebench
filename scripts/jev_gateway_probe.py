"""Check Jev through Vercel AI Gateway with ONE call before a benchmark run.

Lists the decision models the key can use, sends one request with a yes/no, a choice and a score
question about the same text, checks that SysOneBench parses the answers, and prints what the call
cost and what a run of N items would cost at that rate. The key is read from AI_GATEWAY_API_KEY
and never printed.

    set AI_GATEWAY_API_KEY=...            (Vercel dashboard > AI Gateway > API keys; terminal only)
    python scripts\\jev_gateway_probe.py --model typesafe-ai/jev --items 2400
    python scripts\\jev_gateway_probe.py --all     (one call per listed model: which ones your key can use)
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

BASE = "https://ai-gateway.vercel.sh/typesafe"
STATE = ("Hi, I was charged twice for my March invoice and I still can't log in to download the receipt. "
         "Please fix this today.")
QS = {
    "billing": {"type": "noul", "instructions": "Is the message about a billing problem?"},
    "team": {"type": "choice", "instructions": "Which team should handle it?",
             "criteria": {"billing": "billing", "technical": "technical", "sales": "sales"}},
    "urgency": {"type": "score", "instructions": "How urgent is the message?",
                "criteria": ["not urgent", "somewhat urgent", "very urgent"]},
}
PARSE = {
    "billing": Question(type="noul", instructions=""),
    "team": Question(type="choice", instructions="", options=["billing", "technical", "sales"]),
    "urgency": Question(type="score", instructions="", options=["not urgent", "somewhat urgent", "very urgent"]),
}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base-url", default=BASE)
    ap.add_argument("--model", default="typesafe-ai/jev")
    ap.add_argument("--items", type=int, default=2400, help="planned run size, for the cost estimate")
    ap.add_argument("--all", action="store_true",
                    help="try every listed decision model with one call each and report which ones your key can use")
    a = ap.parse_args(argv)
    key = os.environ.get("AI_GATEWAY_API_KEY")
    if not key:
        raise SystemExit("set AI_GATEWAY_API_KEY in this terminal first (never paste it into chat or a committed file)")
    base, h = a.base_url.rstrip("/"), {"Authorization": f"Bearer {key}"}
    c = httpx.Client(timeout=60)

    r = c.get(f"{base}/v1/models", headers=h)
    names = [m.get("name") for m in (r.json().get("models") or [])] if r.status_code == 200 else []
    print(f"models ({r.status_code}): {', '.join(n for n in names if n) or r.text[:300]}")
    if a.all:
        try_all(c, base, h, [n for n in names if n])
        return
    probe_one(c, base, h, a.model, a.items)


def try_all(c: httpx.Client, base: str, h: dict, names: list[str]) -> None:
    print("\n| Model | Usable | Parses | Cost of 1 call (3 questions) | Note |")
    print("| --- | --- | --- | --- | --- |")
    for name in names:
        r = c.post(f"{base}/v1/systemone", headers=h, json={"model": name, "state": STATE, "questions": QS})
        if r.status_code != 200:
            try:
                err = r.json().get("error") or {}
                note = f"{err.get('type', '')}: {str(err.get('message', ''))[:70]}"
            except ValueError:
                note = r.text[:80]
            print(f"| {name} | no ({r.status_code}) | | | {note} |")
            continue
        body = r.json()
        try:
            for q, spec in PARSE.items():
                JevBackend.parse(spec, body["answers"][q])
            parses = "yes"
        except (KeyError, ValueError, TypeError) as e:
            parses = f"NO: {str(e)[:60]}"
        cost = ((body.get("provider_metadata") or {}).get("gateway") or {}).get("cost", "?")
        print(f"| {name} | yes | {parses} | ${cost} | |")


def probe_one(c: httpx.Client, base: str, h: dict, model: str, items: int) -> None:
    r = c.post(f"{base}/v1/systemone", headers=h, json={"model": model, "state": STATE, "questions": QS})
    if r.status_code != 200:
        raise SystemExit(f"call failed: {r.status_code} {r.text[:600]}\n"
                         "If this says credits or the free tier, Jev may not be in your free-tier models.")
    body = r.json()
    meta = (body.get("provider_metadata") or {}).get("gateway") or {}
    print("\nanswers:", json.dumps(body.get("answers"), ensure_ascii=False))
    print("model:", body.get("model"), "| routed to:", (meta.get("routing") or {}).get("finalProvider"))
    print("usage:", body.get("usage"))
    for name, q in PARSE.items():
        probs, approx = JevBackend.parse(q, body["answers"][name])
        print(f"   parsed {name}: {[round(p, 3) for p in probs]}{'  (APPROXIMATE)' if approx else ''}")
    cost = float(meta.get("cost") or 0)
    if cost:
        print(f"\ncost of this call: ${cost:.8f}; a run of {items} single-question items costs about "
              f"${cost * items:.4f} (benchmark texts are often longer: treat it as a rough figure)")
    else:
        print("\nno cost in the response; check the AI Gateway usage page in the Vercel dashboard")


if __name__ == "__main__":
    main()
