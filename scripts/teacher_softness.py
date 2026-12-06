"""How soft were the teacher's training targets, per question type?

Usage:
    python scripts/teacher_softness.py path/to/tasks_train.jsonl

For each question family it prints: item count, the teacher's answer mix (argmax of meta["soft"]),
the average probability on the teacher's top answer, normalised entropy (0 = one-hot, 1 = uniform),
and for graded scales how far the soft target's expected level sits from its top answer
(negative = pulled toward the low end, positive = toward the high end).
"""

import json
import math
import sys
from collections import Counter, defaultdict


def main(path: str) -> None:
    fams: dict[str, list[dict]] = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            soft = d.get("meta", {}).get("soft")
            if soft:
                fams[d["meta"].get("family", d["dataset"])].append(d)
    if not fams:
        raise SystemExit("no items with meta.soft found - is this the teacher-labelled tasks_train.jsonl?")

    print(f"{'family':18s} {'type':6s} {'n':>5s}  {'top p':>5s}  {'entropy':>7s}  {'pull':>5s}  teacher answer mix")
    for fam, items in sorted(fams.items()):
        q = items[0]["question"]
        opts = q.get("options") or ["no", "yes"]
        k = len(items[0]["meta"]["soft"])
        top = [max(range(k), key=lambda j: it["meta"]["soft"][j]) for it in items]
        top_p = sum(max(it["meta"]["soft"]) for it in items) / len(items)
        ent = sum(-sum(p * math.log(p) for p in it["meta"]["soft"] if p > 0) for it in items) / len(items) / math.log(k)
        pull = ""
        if q["type"] == "score":
            pull = f"{sum(sum(j * p for j, p in enumerate(it['meta']['soft'])) - t for it, t in zip(items, top)) / len(items):+.2f}"
        mix = Counter(top)
        mix_s = ", ".join(f"{opts[j] if j < len(opts) else j}:{mix[j]}" for j in range(k) if mix[j])
        print(f"{fam:18s} {q['type']:6s} {len(items):5d}  {top_p:5.2f}  {ent:7.2f}  {pull:>5s}  {mix_s}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data_train/tasks_train.jsonl")
