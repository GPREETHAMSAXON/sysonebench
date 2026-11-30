"""Command line: build datasets, run a backend, write the report.

    sysonebench build  --datasets all --n 500 --out data
    sysonebench run    --backend openai --model gpt-4o-mini --data data --datasets boolq,ag_news --limit 200 --out results/gpt4omini.jsonl
    sysonebench report results/*.jsonl --out results/report.md
"""

from __future__ import annotations

import argparse
import glob
import sys
import time
from pathlib import Path

from .backends import BACKENDS, make_backend
from .datasets import SPECS, build
from .report import to_markdown, write_report
from .runner import run
from .schema import load_items


def _names(arg: str) -> list[str]:
    names = list(SPECS) if arg == "all" else [s.strip() for s in arg.split(",") if s.strip()]
    bad = [n for n in names if n not in SPECS and not n.endswith(".jsonl")]
    if bad:
        raise SystemExit(f"unknown dataset(s) {bad}; choose from {sorted(SPECS)} or pass a .jsonl path")
    return names


def cmd_build(a: argparse.Namespace) -> None:
    for name in _names(a.datasets):
        path = build(name, a.n, a.out, seed=a.seed)
        print(f"wrote {path}")


def cmd_run(a: argparse.Namespace) -> None:
    kwargs = {"model": a.model} if a.model else {}
    if a.base_url:
        kwargs["base_url"] = a.base_url
    if a.backend == "hf":
        kwargs["dtype"] = a.dtype
        kwargs["batch_size"] = a.batch_size
    backend = make_backend(a.backend, **kwargs)
    total = 0
    for name in _names(a.datasets):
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


def cmd_report(a: argparse.Namespace) -> None:
    paths = sorted({p for pat in a.paths for p in glob.glob(pat)})
    if not paths:
        raise SystemExit("no prediction files matched")
    rows = write_report(paths, a.out)
    print(to_markdown(rows))
    print(f"wrote {a.out} and {Path(a.out).with_suffix('.json')}")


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
    r.add_argument("--batch-size", type=int, default=32, help="hf backend: options scored per forward pass")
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

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
