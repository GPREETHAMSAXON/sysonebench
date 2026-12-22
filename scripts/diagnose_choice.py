"""Why does a model miss on a many-option choice set (e.g. banking77)? Offline, from saved predictions.

Reads one model's predictions, the items (for option names and texts) and, optionally, other
models' predictions on the same items. Prints:
  1. top-k accuracy: is the right answer near the top (a ranking/readout problem) or far down?
  2. prediction concentration: does the model pile onto a few options (a prior/bias problem)?
  3. option-name length bias: are short or long option names favoured (a likelihood readout problem)?
  4. the worst intents and the most common confusions;
  5. items the model misses that most other models get right, with the text, to read by eye.
No API calls, no GPU.

    python scripts\\diagnose_choice.py --dataset banking77 --data data ^
        --preds "results\\os1-7b-v2-results\\results\\v2-*.jsonl" --model os1:os1-7b-v2 ^
        --others "results\\gateway\\*.jsonl" > results\\gateway\\banking77_diagnosis.md
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sysonebench.schema import Item  # noqa: E402


def label(p: dict) -> str:
    if p.get("backend") == "jev":
        return f"gateway:{p['model']}" if "/" in p["model"] else f"jev:{p['model']}"
    return p["model"]


def load(patterns: list[str], dataset: str) -> dict[str, dict[str, dict]]:
    """model label -> item_id -> prediction (run 0, answered)."""
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            for line in open(path, encoding="utf-8"):
                if not line.strip():
                    continue
                p = json.loads(line)
                if p.get("dataset") == dataset and p.get("probs") and not p.get("error") and p.get("run", 0) == 0:
                    out[label(p)].setdefault(p["item_id"], p)
    return out


def diagnose(items: dict[str, Item], mine: dict[str, dict], others: dict[str, dict[str, dict]],
             show: int = 15) -> list[str]:
    L: list[str] = []
    ids = [i for i in mine if i in items]
    opts = {i: items[i].question.options for i in ids}
    probs = {i: np.asarray(mine[i]["probs"], dtype=float) for i in ids}
    y = {i: items[i].label for i in ids}
    pred = {i: int(probs[i].argmax()) for i in ids}
    rank = {i: int((probs[i] > probs[i][y[i]]).sum()) for i in ids}  # 0 = top
    n = len(ids)
    k_opts = st.median(len(opts[i]) for i in ids)
    L.append(f"# Diagnosis: {n} items, median {k_opts:.0f} options\n")

    L.append("## 1. Is the right answer near the top?\n")
    L.append("| top-1 | top-3 | top-5 | top-10 | median rank of the right answer when wrong |")
    L.append("| --- | --- | --- | --- | --- |")
    wrong = [i for i in ids if rank[i] > 0]
    med = st.median(rank[i] + 1 for i in wrong) if wrong else 0
    L.append("| " + " | ".join(f"{np.mean([rank[i] < k for i in ids]):.3f}" for k in (1, 3, 5, 10))
             + f" | {med:.0f} |")
    L.append("\nHigh top-3/top-5 with low top-1 means the model knows roughly where the answer is but ranks"
             " a near neighbour first: a readout or option-wording problem. Low top-5 means it does not know.\n")

    L.append("## 2. Does it pile onto a few options?\n")
    pc = Counter(opts[i][pred[i]] for i in ids)
    tc = Counter(opts[i][y[i]] for i in ids)
    share = sum(c for _, c in pc.most_common(5)) / n
    true_share = sum(c for _, c in tc.most_common(5)) / n
    L.append(f"The 5 most predicted options take {share:.1%} of predictions (the 5 most common true answers"
             f" take {true_share:.1%}). Distinct options predicted: {len(pc)} of {len(tc)} that occur.\n")
    L.append("| Most predicted option | Predicted | Truly | Precision |")
    L.append("| --- | --- | --- | --- |")
    for o, c in pc.most_common(8):
        right = sum(1 for i in ids if opts[i][pred[i]] == o and pred[i] == y[i])
        L.append(f"| {o} | {c} | {tc.get(o, 0)} | {right / c:.2f} |")

    L.append("\n## 3. Option-name length bias\n")
    plen = [len(opts[i][pred[i]]) for i in wrong]
    tlen = [len(opts[i][y[i]]) for i in wrong]
    if wrong:
        L.append(f"On wrong answers, the chosen option averages {st.mean(plen):.1f} characters and the right"
                 f" one {st.mean(tlen):.1f}; the chosen one is shorter in"
                 f" {np.mean([a < b for a, b in zip(plen, tlen)]):.0%} of misses"
                 f" (longer in {np.mean([a > b for a, b in zip(plen, tlen)]):.0%}).")
    allopt = sorted({o for i in ids for o in opts[i]}, key=len)
    if allopt:
        third = max(1, len(allopt) // 3)
        short, long_ = set(allopt[:third]), set(allopt[-third:])
        acc_s = [pred[i] == y[i] for i in ids if opts[i][y[i]] in short]
        acc_l = [pred[i] == y[i] for i in ids if opts[i][y[i]] in long_]
        if acc_s and acc_l:
            L.append(f" Accuracy when the right option is among the shortest third of names: {np.mean(acc_s):.3f}"
                     f" (n={len(acc_s)}); among the longest third: {np.mean(acc_l):.3f} (n={len(acc_l)}).")
    L.append(f"\nExample option names: {', '.join(repr(o) for o in allopt[:3])} ... "
             f"{', '.join(repr(o) for o in allopt[-3:])}\n")

    L.append("## 4. Worst intents and common confusions\n")
    per = defaultdict(list)
    for i in ids:
        per[opts[i][y[i]]].append(pred[i] == y[i])
    worst = sorted(((np.mean(v), len(v), k) for k, v in per.items() if len(v) >= 3))[:10]
    L.append("| Right answer | Items | Accuracy |")
    L.append("| --- | --- | --- |")
    for a, c, k in worst:
        L.append(f"| {k} | {c} | {a:.2f} |")
    conf = Counter((opts[i][y[i]], opts[i][pred[i]]) for i in wrong)
    L.append("\n| Right answer | Chosen instead | Times |")
    L.append("| --- | --- | --- |")
    for (t, p), c in conf.most_common(12):
        L.append(f"| {t} | {p} | {c} |")

    if others:
        L.append("\n## 5. Misses that most other models get right\n")
        def right_share(i: str) -> tuple[float, int]:
            votes = [int(np.argmax(m[i]["probs"])) == y[i] for m in others.values() if i in m]
            return (float(np.mean(votes)) if votes else 0.0), len(votes)
        easy = [(right_share(i), i) for i in wrong]
        easy = [(s, i) for (s, v), i in easy if v >= 3 and s >= 0.8]
        L.append(f"{len(easy)} of {len(wrong)} misses are answered correctly by at least 80% of the other"
                 f" {len(others)} models. Of all items, the others' median accuracy is"
                 f" {st.median(np.mean([int(np.argmax(m[i]['probs'])) == y[i] for i in ids if i in m]) for m in others.values() if any(i in m for i in ids)):.3f}.\n")
        L.append("| Text | Right answer | Chosen | P(right) | Rank |")
        L.append("| --- | --- | --- | --- | --- |")
        for s, i in sorted(easy, key=lambda t: -t[0])[:show]:
            text = items[i].state if isinstance(items[i].state, str) else json.dumps(items[i].state)
            text = text.replace("|", "/").replace("\n", " ")[:110]
            L.append(f"| {text} | {opts[i][y[i]]} | {opts[i][pred[i]]} | {probs[i][y[i]]:.2f} | {rank[i] + 1} |")
    return L


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--model", required=True, help="model label as compare_subset prints it")
    ap.add_argument("--others", nargs="*", default=[], help="other models' prediction files or globs")
    ap.add_argument("--show", type=int, default=15)
    a = ap.parse_args(argv)
    path = Path(a.data) / f"{a.dataset}.jsonl"
    items = {it.id: it for it in (Item.from_dict(json.loads(l)) for l in open(path, encoding="utf-8") if l.strip())}
    mine_all = load(a.preds, a.dataset)
    if a.model not in mine_all:
        raise SystemExit(f"{a.model} not found; models in --preds: {', '.join(sorted(mine_all))}")
    others = {m: v for m, v in load(a.others, a.dataset).items() if m != a.model} if a.others else {}
    print("\n".join(diagnose(items, mine_all[a.model], others, a.show)))


if __name__ == "__main__":
    main()
