"""Abstain: "does one of these options fit?", asked next to any choice question; P(no) = abstain.

The master plan promises a built-in abstain signal on every question (Jev's "companion Noul"
pattern, made native). OS1 reads answers from option likelihoods, so abstain is a companion yes/no
question that lists the options and asks whether one of them fits; the abstain probability is P(no).
It runs in the same shared pass over the state as the choice question itself.

The question is phrased positively on purpose. The first version asked "does NONE of these options
fit?"; every model, untrained and trained, read the negation backwards (AUROC 0.06-0.24, i.e. the right
signal with the sign flipped: 0.76-0.94 once inverted).

Training and evaluation data come from labelled choice sets, with no teacher involved:

* the item's gold option is removed from the list -> "one fits" = no (abstain)
* the gold option is kept among the listed options -> "one fits" = yes
* clinc150's real out-of-scope requests -> no (their "out of scope" option is never listed)

Long option lists (clinc150 has 151) are cut to `k` options so prompts stay short; the gold option is
always among them when the answer is "no".

    python -m os1.abstain build --data data_train --datasets clinc150,ag_news --out data_train/abstain_train.jsonl --n 3000
    python -m os1.abstain build --data data --datasets clinc150,banking77,dbpedia --out data --per-source --n 400

The second command writes abstain_clinc150.jsonl (real out-of-scope requests), abstain_banking77.jsonl and
abstain_dbpedia.jsonl. banking77 and dbpedia are never trained on, so they test the signal on unseen families.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from sysonebench.schema import Item, Question, load_items, write_jsonl

OOS = "out of scope (none of these)"
SUFFIX = "Does one of these options fit?"


def abstain_question(q: Question, options: list[str] | None = None) -> Question:
    """The companion yes/no question for a choice question (no = abstain)."""
    opts = [o for o in (options if options is not None else (q.options or [])) if o != OOS]
    listed = "\n".join(f"- {o}" for o in opts)
    return Question("noul", f"{q.instructions}\nOptions:\n{listed}\n{SUFFIX}")


def make_items(items: list[Item], rng: random.Random, k: int = 20, drop_frac: float = 0.5,
               dataset: str | None = None) -> list[Item]:
    """Abstain items from labelled choice items (see the module docstring)."""
    out = []
    for it in items:
        q = it.question
        if q.type != "choice" or not q.options:
            continue
        opts = list(q.options)
        gold = opts[it.label]
        pool = [o for o in opts if o not in (gold, OOS)]
        if gold == OOS:  # a real out-of-scope request
            shown, label = rng.sample(pool, min(k, len(pool))), 0
        elif rng.random() < drop_frac:  # the right answer is not listed
            shown, label = rng.sample(pool, min(k, len(pool))), 0
        else:
            shown, label = rng.sample(pool, min(k - 1, len(pool))) + [gold], 1
        if len(shown) < 2:
            continue
        rng.shuffle(shown)
        out.append(Item(f"{it.id}::abstain", dataset or f"abstain_{it.dataset}", it.state,
                        abstain_question(q, shown), label, it.domain,
                        {"family": "abstain", "source": it.dataset, "options_shown": len(shown)}))
    return out


def cmd_build(a: argparse.Namespace) -> None:
    rng = random.Random(a.seed)
    names = [d.strip() for d in a.datasets.split(",") if d.strip()]
    per = {}
    for name in names:
        path = Path(a.data) / f"{name}.jsonl"
        if not path.exists():
            print(f"{name}: {path} not found - skipped")
            continue
        per[name] = make_items(load_items(path), rng, a.k, a.drop_frac,
                               None if a.per_source else Path(a.out).stem)
    if a.per_source:
        for name, rows in per.items():
            rows = rows[: a.n] if a.n else rows
            dst = Path(a.out) / f"abstain_{name}.jsonl"
            write_jsonl(dst, (it.to_dict() for it in rows))
            print(f"abstain_{name}: {len(rows)} items ({sum(1 - it.label for it in rows)} 'none fits') -> {dst}")
        return
    rows = [it for v in per.values() for it in v]
    rng.shuffle(rows)
    rows = rows[: a.n] if a.n else rows
    write_jsonl(a.out, (it.to_dict() for it in rows))
    print(f"{Path(a.out).stem}: {len(rows)} items ({sum(1 - it.label for it in rows)} 'none fits') from "
          f"{', '.join(per)} -> {a.out}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="os1.abstain", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    b = sub.add_parser("build", help="abstain items from labelled choice datasets")
    b.add_argument("--data", required=True)
    b.add_argument("--datasets", required=True)
    b.add_argument("--out", required=True, help="a .jsonl file, or a folder with --per-source")
    b.add_argument("--per-source", action="store_true", help="one abstain_<dataset>.jsonl per source")
    b.add_argument("--n", type=int, default=0, help="max items (per source with --per-source); 0 = all")
    b.add_argument("--k", type=int, default=20, help="options listed per question")
    b.add_argument("--drop-frac", type=float, default=0.5, help="share of in-scope items whose gold is removed")
    b.add_argument("--seed", type=int, default=0)
    b.set_defaults(fn=cmd_build)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
