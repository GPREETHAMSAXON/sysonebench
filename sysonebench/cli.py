"""Command line: build datasets, run a backend, write the report.

    sysonebench build  --datasets all --n 500 --out data
    sysonebench run    --backend openai --model gpt-4o-mini --data data --datasets boolq,ag_news --limit 200 --out results/gpt4omini.jsonl
    sysonebench report results/*.jsonl --out results/report.md
"""

from __future__ import annotations

import argparse
import json
import glob
import sys
import time
from pathlib import Path

from .backends import BACKENDS, make_backend
from .datasets import CORE, GOLD, SPECS, build
from .report import to_markdown, write_report
from .runner import run
from .schema import load_items


def _names(arg: str, data_dir: str | None = None) -> list[str]:
    """Built-in names, imported names that exist in data_dir, or .jsonl paths.

    "all" means the core built-in sets plus anything imported into data_dir (Phase 3 extras that
    are already built there included). "gold" expands to the Phase 3 gold held-out sets; it can be
    mixed with other names, e.g. "gold,msmarco_hard".
    """
    if arg == "all":
        names = list(CORE)
        if data_dir and Path(data_dir).is_dir():
            names += sorted(p.stem for p in Path(data_dir).glob("*.jsonl") if p.stem not in CORE)
        return names
    names = []
    for s in (s.strip() for s in arg.split(",")):
        if s:
            names += GOLD if s == "gold" else [s]
    bad = [n for n in names if n not in SPECS and not n.endswith(".jsonl")
           and not (data_dir and (Path(data_dir) / f"{n}.jsonl").exists())]
    if bad:
        raise SystemExit(f"unknown dataset(s) {bad}; choose from {sorted(SPECS)}, a dataset "
                         f"imported into {data_dir or 'data'}, or a .jsonl path")
    return names


def coverage(path) -> str:
    """How many of the possible answers the sample's gold labels cover."""
    from collections import Counter

    items = load_items(path)
    if not items:
        return "0 items"
    k = max(len(it.question.options or [0, 1]) for it in items)
    c = Counter(it.label for it in items)
    top = c.most_common(1)[0][1] / len(items)
    return f"{len(items)} items, {len(c)}/{k} answers present, most common {top:.0%}"


def cmd_build(a: argparse.Namespace) -> None:
    failed = []
    for name in _names(a.datasets):
        try:
            path = build(name, a.n, a.out, seed=a.seed, split=a.split,
                         legacy_sampling=getattr(a, "legacy_sampling", False))
        except Exception as e:  # noqa: BLE001 - one unreachable Hub dataset must not stop the others
            if not a.skip_errors:
                raise
            failed.append(name)
            print(f"FAILED {name}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        print(f"wrote {path}  ({coverage(path)})")
    if failed:
        print(f"skipped {len(failed)} dataset(s) that failed to build: {', '.join(failed)}", file=sys.stderr)


def cmd_run(a: argparse.Namespace) -> None:
    kwargs = {"model": a.model} if a.model else {}
    if a.base_url:
        kwargs["base_url"] = a.base_url
    if a.backend in ("hf", "guardrail"):
        kwargs["dtype"] = a.dtype
        kwargs["batch_size"] = a.batch_size
    if a.backend in ("guardrail", "gguf") and a.tokenizer:
        kwargs["tokenizer"] = a.tokenizer
    if a.backend == "os1":
        kwargs.update(dtype=a.dtype, batch_size=a.batch_size, adapter=a.adapter)
    if a.quantize:
        if a.backend not in ("hf", "os1"):
            raise SystemExit("--quantize works with the hf and os1 backends")
        kwargs["quantize"] = a.quantize
    if a.backend == "jev" and a.repeats != 1:
        print(f"jev: --repeats {a.repeats} would pay for the same item {a.repeats} times; using 1", file=sys.stderr)
        a.repeats = 1
    backend = make_backend(a.backend, **kwargs)
    total = 0
    for name in _names(a.datasets, a.data):
        path = Path(name) if name.endswith(".jsonl") else Path(a.data) / f"{name}.jsonl"
        items = load_items(path)[: a.limit] if a.limit else load_items(path)
        t0 = time.perf_counter()

        def prog(i: int, n: int, label: str = path.stem, t0: float = t0) -> None:
            el = time.perf_counter() - t0
            eta = el / i * (n - i)
            print(f"\r{label}: {i}/{n}  {el / i:.1f}s/item  eta {eta / 60:.1f} min   ",
                  end="", file=sys.stderr, flush=True)

        total += run(backend, items, a.out, repeats=a.repeats, concurrency=a.concurrency, progress=prog)
        print(file=sys.stderr)
    print(f"{total} predictions appended to {a.out}")
    if getattr(backend, "cost_usd", 0):
        print(f"gateway cost of this run: ${backend.cost_usd:.6f}")


def cmd_report(a: argparse.Namespace) -> None:
    paths = sorted({p for pat in a.paths for p in glob.glob(pat)})
    if not paths:
        raise SystemExit("no prediction files matched")
    rows = write_report(paths, a.out)
    print(to_markdown(rows))
    print(f"wrote {a.out} and {Path(a.out).with_suffix('.json')}")


def cmd_fit_calibration(a: argparse.Namespace) -> None:
    from os1.calibration import fit_calibration_set, load_policy, to_markdown as cal_md

    paths = sorted({p for pat in a.paths for p in glob.glob(pat)})
    if not paths:
        raise SystemExit("no prediction files matched")
    policy = load_policy(a.policy) if a.policy else None
    cs = fit_calibration_set(paths, a.data, alpha=a.alpha, min_items=a.min_items, policy=policy,
                             per_answer=a.per_answer)
    cs.save(a.out)
    print(cal_md(cs))
    print(f"wrote {a.out} ({len(cs.entries)} question definitions)")


def cmd_inspect(a: argparse.Namespace) -> None:
    from .importer import inspect_records, load_records

    print(inspect_records(load_records(a.file)))


def cmd_import(a: argparse.Namespace) -> None:
    from collections import Counter

    from .importer import import_file

    out, items = import_file(
        a.file, a.out, name=a.name, state_fields=[s.strip() for s in a.state_fields.split(",") if s.strip()],
        label_field=a.label_field, instructions=a.instructions, qtype=a.qtype, positive=a.positive,
        negative=a.negative,
        labels=[s.strip() for s in a.labels.split(",")] if a.labels else None,
        domain=a.domain, n=a.n, seed=a.seed,
        split_seed=a.split_seed, split_frac=a.split_frac, split_part=a.split_part,
    )
    q = items[0].question
    counts = Counter(it.label for it in items)
    names = q.outcome_names()
    print(f"wrote {out}: {len(items)} items, type {q.type}")
    print("label balance: " + ", ".join(f"{names[k]}={v}" for k, v in sorted(counts.items())))
    print("first item:\n" + json.dumps(items[0].to_dict(), ensure_ascii=False, indent=2)[:1500])


def cmd_probe(a: argparse.Namespace) -> None:
    """Send a few items, print the raw HTTP response next to what the parser made of it."""
    kwargs = {"model": a.model} if a.model else {}
    if a.base_url:
        kwargs["base_url"] = a.base_url
    backend = make_backend(a.backend, **kwargs)
    for item in load_items(a.file)[: a.n]:
        print(f"=== {item.id} ({item.question.type}, label={item.question.outcome_names()[item.label]})")
        try:
            probs, approx = backend.predict(item)
            parsed = dict(zip(item.question.outcome_names(), (round(p, 4) for p in probs)))
            print("parsed:", json.dumps(parsed, ensure_ascii=False), "approx" if approx else "")
        except Exception as e:
            print(f"ERROR: {type(e).__name__}: {e}")
        raw = getattr(backend, "last_response", None)
        print("raw:", json.dumps(raw, ensure_ascii=False, indent=2)[:3000] if raw else "(no HTTP call recorded)")


def cmd_calibrate(a: argparse.Namespace) -> None:
    from .calibrate import to_markdown as cal_markdown, write_calibration

    paths = sorted({p for pat in a.paths for p in glob.glob(pat)})
    if not paths:
        raise SystemExit("no prediction files matched")
    rows = write_calibration(paths, a.out)
    print(cal_markdown(rows))
    print(f"wrote {a.out} and {Path(a.out).with_suffix('.json')}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="sysonebench")
    sub = p.add_subparsers(required=True)

    b = sub.add_parser("build", help="download public datasets as typed questions")
    b.add_argument("--datasets", default="all")
    b.add_argument("--n", type=int, default=500)
    b.add_argument("--out", default="data")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--skip-errors", action="store_true", help="report a dataset that fails to download and go on")
    b.add_argument("--split", default="eval", choices=["eval", "train"],
                   help="eval = benchmark items; train = the dataset's train split (for training OS1)")
    b.add_argument("--legacy-sampling", action="store_true",
                   help="reproduce the samples built before Dec 15 (label-skewed on some datasets)")
    b.set_defaults(fn=cmd_build)

    r = sub.add_parser("run", help="run one backend over datasets")
    r.add_argument("--backend", required=True, choices=sorted(BACKENDS))
    r.add_argument("--model", default=None)
    r.add_argument("--base-url", default=None, help="OpenAI-compatible server, e.g. http://localhost:8000/v1")
    r.add_argument("--data", default="data")
    r.add_argument("--datasets", default="all", help="names or .jsonl paths, comma separated")
    r.add_argument("--limit", type=int, default=0, help="first N items per dataset (0 = all)")
    r.add_argument("--repeats", type=int, default=3)
    r.add_argument("--concurrency", type=int, default=1, help="keep 1 when measuring latency")
    r.add_argument("--dtype", default="auto", help="hf backend: auto (float32 on CPU, float16 on GPU), float32, float16, bfloat16")
    r.add_argument("--batch-size", type=int, default=32, help="hf/guardrail: options scored per forward pass")
    r.add_argument("--tokenizer", default=None, help="guardrail: tokenizer repo (default Qwen/Qwen2.5-1.5B-Instruct); gguf: tokenizer folder (default: next to the .gguf)")
    r.add_argument("--adapter", default=None, help="os1: folder of a trained adapter, e.g. runs/os1-v0/adapter")
    r.add_argument("--quantize", default=None, help="hf/os1: '4bit' to load the base in 4-bit NF4 (7B models on a T4)")
    r.add_argument("--out", required=True)
    r.set_defaults(fn=cmd_run)

    rep = sub.add_parser("report", help="aggregate prediction files")
    rep.add_argument("paths", nargs="+", help="prediction .jsonl files or globs")
    rep.add_argument("--out", default="results/report.md")
    rep.set_defaults(fn=cmd_report)

    cal = sub.add_parser("calibrate", help="post-hoc temperature scaling on saved predictions")
    cal.add_argument("paths", nargs="+", help="prediction .jsonl files or globs")
    cal.add_argument("--out", default="results/calibration.md")
    cal.set_defaults(fn=cmd_calibrate)

    fc = sub.add_parser("fit-calibration", help="fit the runtime calibration file for one model (os1 server)")
    fc.add_argument("paths", nargs="+", help="prediction .jsonl files or globs, all from ONE model")
    fc.add_argument("--data", default="data", help="folder with the dataset .jsonl files the predictions came from")
    fc.add_argument("--alpha", type=float, default=0.05, help="target error rate when acting automatically")
    fc.add_argument("--min-items", type=int, default=50)
    fc.add_argument("--per-answer", action="store_true",
                    help="give every answer of every question its own act threshold at --alpha")
    fc.add_argument("--policy", default=None,
                    help='JSON file with per-answer error budgets, e.g. {"questions": {"mcp_val_unsafe": {"yes": 0.2, "no": 0.02}}}')
    fc.add_argument("--out", default="calib/calibration.json")
    fc.set_defaults(fn=cmd_fit_calibration)

    ins = sub.add_parser("inspect", help="show the fields and label values of any data file")
    ins.add_argument("file")
    ins.set_defaults(fn=cmd_inspect)

    imp = sub.add_parser("import", help="convert your own labelled file into typed questions")
    imp.add_argument("file", help=".jsonl, .json, .csv, .tsv or .parquet")
    imp.add_argument("--name", required=True, help="dataset name, e.g. mcp_guardrail")
    imp.add_argument("--state-fields", required=True, help="field(s) that form the state, comma separated")
    imp.add_argument("--label-field", required=True)
    imp.add_argument("--instructions", required=True, help="the question asked about each state")
    imp.add_argument("--qtype", default="auto", choices=["auto", "noul", "choice", "score"])
    imp.add_argument("--positive", default=None, help="noul: the label value that means yes")
    imp.add_argument("--negative", default=None,
                     help="collapse many labels to yes/no: this value means no, every other value yes")
    imp.add_argument("--labels", default=None, help="choice/score: label values in order, comma separated")
    imp.add_argument("--domain", default="custom")
    imp.add_argument("--split-seed", type=int, default=None,
                     help="reproduce a notebook split: random.seed(S); shuffle; first FRAC = val")
    imp.add_argument("--split-frac", type=float, default=0.1)
    imp.add_argument("--split-part", default="val", choices=["val", "train"])
    imp.add_argument("--n", type=int, default=1000, help="items to keep after shuffling (0 = all)")
    imp.add_argument("--seed", type=int, default=0)
    imp.add_argument("--out", default="data")
    imp.set_defaults(fn=cmd_import)

    pr = sub.add_parser("probe", help="send a few items to an API backend and show the raw response")
    pr.add_argument("--backend", required=True, choices=sorted(BACKENDS))
    pr.add_argument("--model", default=None)
    pr.add_argument("--base-url", default=None)
    pr.add_argument("--file", required=True, help="a dataset .jsonl, e.g. data/boolq.jsonl")
    pr.add_argument("--n", type=int, default=2)
    pr.set_defaults(fn=cmd_probe)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
