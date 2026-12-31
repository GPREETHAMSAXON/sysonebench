"""Score OS1 with the compute path on the counting / dates / arithmetic stress set.

For every item the declared computation (os1.compute.expr_for_stress) runs: OS1 picks the operands, code
computes. Predictions are written in SysOneBench's format, so `python -m sysonebench report` puts them next to
the model-alone run. Also prints how often each family's operands were picked right and the time per item.

    python -m sysonebench.stress compute --n 60 --out data_compute
    python scripts/compute_eval.py --adapter saxonx/os1-v1 --data data_compute --out results/compute-v11.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from os1.compute import answer_compute, expr_for_stress, trace_json  # noqa: E402
from os1.engine import DecisionEngine  # noqa: E402
from sysonebench.schema import Prediction, load_items  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="os1", choices=["os1", "hf"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default="saxonx/os1-v1")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--data", default="data_compute")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    kw = {"dtype": a.dtype}
    if a.backend == "os1":
        kw["adapter"] = a.adapter
    eng = DecisionEngine.load(a.backend, a.model, **kw)
    name = f"{eng.model_name}+compute"
    files = sorted(glob.glob(f"{a.data}/compute_*.jsonl"))
    if not files:
        raise SystemExit(f"no compute_*.jsonl in {a.data} - run `python -m sysonebench.stress compute` first")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    stats: dict[str, dict] = defaultdict(lambda: {"n": 0, "right": 0, "ms": 0.0, "calls": 0, "errors": 0})
    with open(a.out, "w", encoding="utf-8") as out, open(a.out.replace(".jsonl", ".traces.jsonl"), "w", encoding="utf-8") as tf:
        for f in files:
            items = load_items(f)[: a.limit or None]
            fam = Path(f).stem[len("compute_"):]
            for it in items:
                t0 = time.perf_counter()
                err, probs = None, None
                try:
                    probs, tr = answer_compute(eng, it.state, it.question, expr_for_stress(fam, it.question))
                    tf.write(json.dumps({"id": it.id, "trace": json.loads(trace_json(tr))}) + "\n")
                    stats[fam]["calls"] += tr.calls
                except Exception as e:  # noqa: BLE001 - one failed item must not end the run
                    err = f"{type(e).__name__}: {e}"
                    stats[fam]["errors"] += 1
                ms = (time.perf_counter() - t0) * 1000
                p = Prediction(it.id, it.dataset, it.question.type, it.label, "os1+compute", name, 0, probs, ms, err)
                out.write(json.dumps(p.to_dict()) + "\n")
                s = stats[fam]
                s["n"] += 1
                s["ms"] += ms
                s["right"] += int(probs is not None and probs.index(max(probs)) == it.label)
    print(f"model {name} on {a.data}\n")
    print("| Family | n | Accuracy | Errors | Model calls / item | ms / item |\n| --- | --- | --- | --- | --- | --- |")
    tot_n = tot_r = 0
    for fam, s in stats.items():
        tot_n += s["n"]
        tot_r += s["right"]
        print(f"| {fam} | {s['n']} | {s['right'] / s['n']:.3f} | {s['errors']} | {s['calls'] / s['n']:.1f} | {s['ms'] / s['n']:.0f} |")
    print(f"\nall: {tot_r / max(tot_n, 1):.3f} over {tot_n} items (plan target >= 0.98)")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
