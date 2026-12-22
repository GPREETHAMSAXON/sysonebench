"""Run every usable Vercel AI Gateway decision model over one public sample, within a dollar budget,
then calibrate each model's answers the same way as OS1's, so the comparison is like for like.

For each model it writes results/gateway/<model>.jsonl (raw) and results/gateway/cal/<model>.jsonl
(calibrated per dataset by 5-fold cross-fitting: no item is calibrated by a calibrator that saw it).
It runs in chunks and stops before starting a chunk once the spend of THIS invocation reaches
--budget. Rerunning resumes and skips finished items (their earlier cost is not counted again).
The key comes from AI_GATEWAY_API_KEY and is never printed. Public datasets only.

    python scripts\\gateway_sweep.py --sample data_jev\\sweep_1200.jsonl --budget 3.0     (free tier: paced)
    python scripts\\gateway_sweep.py --sample data_jev\\sweep_1200.jsonl --errors    (why items failed, no calls)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrated_rerun import load_preds, rerun  # noqa: E402
from sysonebench.backends import JevBackend  # noqa: E402
from sysonebench.runner import _one, done_keys, run  # noqa: E402
from sysonebench.schema import write_jsonl  # noqa: E402
from sysonebench.schema import load_items  # noqa: E402

BASE = "https://ai-gateway.vercel.sh/typesafe"
# Usable on the free tier and parsed correctly in the Dec 13 probe. parallel/parallel-decisions-fast is left
# out by default: at ~$0.001 a call it alone would cost more than all the others together.
MODELS = [
    "baseten/bison-1", "baseten/elephant-1", "baseten/groundhog-1", "baseten/joey-1", "baseten/mammoth-1",
    "convaiinnovations/laya", "heygen/heygen-decision-1", "heygen/heygen-decision-1-turbo",
    "liquid/d1.2", "liquid/d1.2-ultra", "liquid/d1.3-ultra", "microsoft/decision-1.1", "modaic/mo",
    "nace-ai/drex-max-v1.2", "perplexity/pplx-decider-flash-v1.2", "perplexity/pplx-decider-flash-v1.3",
    "perplexity/pplx-decider-v1.2", "perplexity/pplx-decider-v1.3", "scaledown/scaledown-classify-1",
    "subquadratic/subq-snap-1.2",
]


def fname(model: str) -> str:
    return model.replace("/", "__") + ".jsonl"


def sweep(models: list[str], items: list, out_dir: Path, budget: float, chunk: int = 100,
          concurrency: int = 4, make=None, log=print) -> float:
    """Run each model over items in chunks; return the total spend of this call."""
    make = make or (lambda m: JevBackend(model=m, base_url=BASE))
    spent = 0.0
    out_dir.mkdir(parents=True, exist_ok=True)
    for m in models:
        be = make(m)
        out = out_dir / fname(m)
        t0, n = time.perf_counter(), 0
        for i in range(0, len(items), chunk):
            if spent + be.cost_usd >= budget:
                log(f"budget ${budget:.2f} reached: stopping before {m} items {i}+ (rerun later to resume)")
                return spent + be.cost_usd
            n += run(be, items[i:i + chunk], out, repeats=1, concurrency=concurrency)
            if getattr(be, "out_of_credits", False):
                log(f"{m}: out of credits; stopping the sweep")
                return spent + be.cost_usd
        spent += be.cost_usd
        ok, errs = status(out, {it.id for it in items})
        top = errs.most_common(1)
        log(f"{m}: {ok}/{len(items)} items answered, ${be.cost_usd:.4f}, {time.perf_counter() - t0:.0f}s "
            f"(total ${spent:.4f})" + (f"; most common error: {top[0][0]}" if ok < len(items) and top else ""))
    return spent


def paced(models: list[str], items: list, out_dir: Path, budget: float, make=None, max_hours: float = 12.0,
          min_gap: float = 1.0, max_gap: float = 300.0, clock=time.monotonic, sleep=time.sleep,
          log=print, log_every: float = 120.0) -> float:
    """Free-tier mode: the gateway limits each model separately, so take turns across models, one request
    at a time, and learn each model's pace. A model that answers waits a little less before its next turn;
    a model that returns 429 waits twice as long (or as long as Retry-After says) and the item goes back
    in its queue. Rate-limited attempts are not written to the results file."""
    make = make or (lambda m: JevBackend(model=m, base_url=BASE))
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = {it.id for it in items}
    backends, queue, gap, ready, outs = {}, {}, {}, {}, {}
    for m in models:
        outs[m] = out_dir / fname(m)
        done = {i for i, _ in done_keys(outs[m])}
        queue[m] = [it for it in items if it.id not in done]
        if queue[m]:
            be = make(m)
            if hasattr(be, "retries"):
                be.retries = 0  # pacing replaces the backend's own retry loop
            backends[m], gap[m], ready[m] = be, min_gap, 0.0
    start = last_log = clock()

    def spent() -> float:
        return sum(b.cost_usd for b in backends.values())

    while any(queue[m] for m in backends):
        now = clock()
        if spent() >= budget:
            log(f"budget ${budget:.2f} reached; rerun later to resume")
            break
        if now - start > max_hours * 3600:
            log(f"--max-hours {max_hours} reached; rerun to resume")
            break
        live = [m for m in backends if queue[m] and not getattr(backends[m], "out_of_credits", False)]
        if not live:
            break
        m = min(live, key=lambda k: ready[k])
        if ready[m] > now:
            sleep(ready[m] - now)
            continue
        it = queue[m][0]
        pred = _one(backends[m], it, 0)
        err = pred.error or ""
        if "429" in err:
            ra = None
            try:
                ra = float(((getattr(backends[m], "last_response", None) or {}).get("headers") or {}).get("retry-after"))
            except (TypeError, ValueError):
                pass
            gap[m] = min(gap[m] * 2, max_gap)
            ready[m] = clock() + max(gap[m], ra or 0.0)
        else:
            queue[m].pop(0)
            write_jsonl(outs[m], [pred.to_dict()], append=True)
            gap[m] = max(min_gap, gap[m] * 0.8)
            ready[m] = clock() + gap[m]
        if clock() - last_log >= log_every:
            last_log = clock()
            left = sum(len(q) for q in queue.values())
            pace = ", ".join(f"{k.split('/')[-1]} {60 / gap[k]:.0f}/min" for k in backends if queue[k])
            log(f"[{(clock() - start) / 60:.0f} min] {left} requests left, ${spent():.4f} spent; pace: {pace}")
    for m in models:
        ok, errs = status(outs[m], ids)
        log(f"{m}: {ok}/{len(ids)} answered" + (f"; other errors: {errs.most_common(1)[0][0]}" if errs else ""))
    return spent()


def status(out: Path, ids: set[str]) -> tuple[int, Counter]:
    """Items with a good answer in the file, and the latest error text of each item still unanswered."""
    good, last_err = set(), {}
    if out.exists():
        for line in open(out, encoding="utf-8"):
            if line.strip():
                p = json.loads(line)
                if p["item_id"] not in ids:
                    continue
                if p.get("error") is None and p.get("probs"):
                    good.add(p["item_id"])
                else:
                    last_err[p["item_id"]] = str(p.get("error"))[:160]
    return len(good), Counter(e for i, e in last_err.items() if i not in good)


def calibrate_all(raw_dir: Path, cal_dir: Path, sample_ids: dict[str, set[str]], log=print) -> None:
    cal_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted(raw_dir.glob("*.jsonl")):
        rows, _ = rerun(load_preds([str(f)]), sample_ids)
        with open(cal_dir / f.name, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        log(f"calibrated {f.stem}: {len(rows)} answers")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sample", required=True, help="items file from scripts/jev_sample.py")
    ap.add_argument("--models", default=",".join(MODELS), help="comma separated gateway model names")
    ap.add_argument("--budget", type=float, default=3.0, help="USD this invocation may spend")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--mode", choices=["paced", "chunks"], default="paced",
                    help="paced (default): take turns across models and slow down on 429, for the free tier; "
                         "chunks: one model after another, for a paid key without rate limits")
    ap.add_argument("--max-hours", type=float, default=12.0)
    ap.add_argument("--out", default="results/gateway")
    ap.add_argument("--calibrate-only", action="store_true", help="skip API calls; just recalibrate saved answers")
    ap.add_argument("--errors", action="store_true", help="no API calls: per model, answered items and top errors")
    a = ap.parse_args(argv)
    items = load_items(a.sample)
    sample_ids: dict[str, set[str]] = {}
    for it in items:
        sample_ids.setdefault(it.dataset, set()).add(it.id)
    out = Path(a.out)
    if a.errors:
        ids = {it.id for it in items}
        for f in sorted(out.glob("*.jsonl")):
            ok, errs = status(f, ids)
            print(f"\n{f.stem}: {ok}/{len(ids)} answered")
            for e, k in errs.most_common(3):
                print(f"   {k:5d} x {e}")
        return
    if not a.calibrate_only:
        models = [m.strip() for m in a.models.split(",") if m.strip()]
        if a.mode == "paced":
            total = paced(models, items, out, a.budget, max_hours=a.max_hours)
        else:
            total = sweep(models, items, out, a.budget, a.chunk, a.concurrency)
        print(f"spent this run: ${total:.4f}")
    calibrate_all(out, out / "cal", sample_ids)


if __name__ == "__main__":
    main()
