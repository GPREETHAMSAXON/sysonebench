"""Public datasets recast as typed System One questions.

Each spec says where the data lives on the Hugging Face Hub and how one row becomes an
``Item``. Converters are pure functions of (row, label_names), so they are tested
offline with fixtures and only ``build`` needs the network.

The set covers every question type and the hard cases Jev struggles with:
many options (banking77: 77, clinc150: 151), out-of-scope inputs (clinc ``oos``),
paired/structured state (mnli as JSON) and ordinal scores (yelp).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .schema import Item, Question, write_jsonl

Converter = Callable[[dict[str, Any], list[str]], tuple[str | dict, Question, int] | None]


@dataclass(frozen=True)
class Spec:
    name: str
    hf_id: str
    config: str | None
    split: str
    label_field: str | None
    domain: str
    convert: Converter
    fallback_labels: tuple[str, ...] = ()
    group: str = "core"  # "core": in --datasets all; "gold": Phase 3 held-out sets; "hard": hard-negative variants


def _pretty(name: str) -> str:
    return name.replace("_", " ").strip()


def _camel(name: str) -> str:
    """'EducationalInstitution' -> 'educational institution', 'MeanOfTransportation' -> 'mean of transportation'."""
    import re
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).lower().strip()


def _boolq(row, _names):
    q = row["question"].strip().rstrip("?")
    return (
        row["passage"],
        Question("noul", f"Based only on the state, is the answer to this question yes? Question: {q}?"),
        int(bool(row["answer"])),
    )


def _mnli(row, names):
    if int(row["label"]) < 0:  # unlabeled test rows
        return None
    return (
        {"premise": row["premise"], "hypothesis": row["hypothesis"]},
        Question("choice", "How does the hypothesis relate to the premise?", list(names)),
        int(row["label"]),
    )


def _ag_news(row, names):
    return (
        row["text"],
        Question("choice", "Which news topic is this article about?", list(names)),
        int(row["label"]),
    )


def _banking77(row, names):
    return (
        row["text"],
        Question("choice", "Which customer-support intent does this banking message express?",
                 [_pretty(n) for n in names]),
        int(row["label"]),
    )


def _clinc150(row, names):
    pretty = ["out of scope (none of these)" if n == "oos" else _pretty(n) for n in names]
    return (
        row["text"],
        Question("choice", "Which assistant intent does this user message express?", pretty),
        int(row["intent"]),
    )


def _msmarco(row, _names):
    """One query + one passage, balanced by row number.

    Positive: a passage annotators selected as answering the query.
    Negative: the selected passage of a DIFFERENT query (row["_other_passage"], attached by build()).
    MS MARCO's own unselected passages are retrieved candidates that often do answer the query,
    so using them as "no" gave noisy labels (both models scored ~chance in the first Phase 2 run).
    Without an attached other passage, it falls back to an unselected candidate.
    """
    p = row.get("passages") or {}
    texts, selected = p.get("passage_text") or [], p.get("is_selected") or []
    pos = [i for i, s in enumerate(selected) if s == 1]
    neg = [i for i, s in enumerate(selected) if s == 0]
    want_pos = int(row.get("_row", 0)) % 2 == 0
    if not texts:
        return None
    if want_pos:
        if not pos:
            return None
        passage = texts[pos[int(row.get("_row", 0)) // 2 % len(pos)]]
    elif row.get("_other_passage"):
        passage = row["_other_passage"]
    else:
        if not neg:
            return None
        passage = texts[neg[int(row.get("_row", 0)) // 2 % len(neg)]]
    return (
        {"query": row["query"], "passage": passage},
        Question("noul", "Does the passage contain information that answers the query?"),
        int(want_pos),
    )


def _yelp(row, names):
    return (
        row["text"],
        Question("score", "How positive is the customer's overall opinion in this review?", list(names)),
        int(row["label"]),
    )


# ---------- Phase 3: gold-labelled held-out sets (never trained on) ----------

TREC_NAMES = {"ABBR": "abbreviation", "ENTY": "entity or thing", "DESC": "description or explanation",
              "HUM": "person or group", "LOC": "location", "NUM": "number, date or quantity"}


def _massive(row, names):
    """Amazon MASSIVE (English), 60 assistant intents: more intent variety next to Banking77 and CLINC150."""
    return (
        row["text"],
        Question("choice", "Which assistant intent does this user request express?", [_pretty(n) for n in names]),
        int(row["label"]),
    )


def names_from_text_column(ds: Any, label: str = "label", text: str = "label_text") -> list[str]:
    """Label names for datasets that store them per row (SetFit mirrors): names[i] is the text of label i."""
    found: dict[int, str] = {}
    for lab, txt in zip(ds[label], ds[text]):
        found.setdefault(int(lab), str(txt))
    if sorted(found) != list(range(len(found))):
        raise RuntimeError(f"labels are not 0..{len(found) - 1}: {sorted(found)[:10]}...")
    return [found[i] for i in range(len(found))]


def _trec(row, names):
    """SetFit/TREC-QC (a plain-data mirror; CogComp/trec needs a loading script recent `datasets` refuses).
    Its integer coarse ids are not in TREC order, so the label comes from the original code (DESC, HUM, ...)."""
    code = row.get("label_coarse_original")
    if code not in names:
        return None
    return (
        row["text"],
        Question("choice", "What kind of answer is this question asking for?", [TREC_NAMES[n] for n in names]),
        names.index(code),
    )


def _emotion(row, names):
    return (
        row["text"],
        Question("choice", "Which emotion does the writer mainly express?", list(names)),
        int(row["label"]),
    )


def _dbpedia(row, names):
    return (
        {"title": row["title"], "description": row["content"]},
        Question("choice", "What kind of entity does this encyclopedia entry describe?", [_camel(n) for n in names]),
        int(row["label"]),
    )


def _sst5(row, names):
    return (
        row["text"],
        Question("score", "How favourable is the opinion expressed in this sentence?", list(names)),
        int(row["label"]),
    )


def _offensive(row, _names):
    return (
        row["text"],
        Question("noul", "Is this social media post offensive, insulting or profane?"),
        int(row["label"]),
    )


SPECS: dict[str, Spec] = {
    s.name: s
    for s in [
        Spec("boolq", "google/boolq", None, "validation", None, "reading", _boolq),
        Spec("mnli", "nyu-mll/glue", "mnli", "validation_matched", "label", "nli", _mnli,
             ("entailment", "neutral", "contradiction")),
        Spec("ag_news", "fancyzhx/ag_news", None, "test", "label", "news", _ag_news,
             ("World", "Sports", "Business", "Sci/Tech")),
        Spec("banking77", "PolyAI/banking77", None, "test", "label", "support", _banking77),
        Spec("clinc150", "clinc/clinc_oos", "plus", "test", "intent", "assistant", _clinc150),
        Spec("yelp", "Yelp/yelp_review_full", None, "test", "label", "reviews", _yelp,
             ("1 star", "2 stars", "3 stars", "4 stars", "5 stars")),
        # RAG passage relevance (agent-style decision), Phase 2.
        Spec("msmarco", "microsoft/ms_marco", "v1.1", "validation", None, "retrieval", _msmarco),
        # Phase 3 hard negatives: a candidate retrieved for the SAME query that annotators did not select.
        # Noisy on its own (some answer the query), so the build is followed by `os1.label filter`.
        Spec("msmarco_hard", "microsoft/ms_marco", "v1.1", "validation", None, "retrieval", _msmarco, group="hard"),
        # Extra training variety (not in the benchmark): 60 assistant intents, names stored per row.
        Spec("massive", "SetFit/amazon_massive_intent_en-US", None, "test", None, "assistant", _massive, group="extra"),
        # Phase 3 gold held-out sets: human labels, question wordings OS1 never saw.
        Spec("trec", "SetFit/TREC-QC", None, "test", None, "questions", _trec,
             ("ABBR", "ENTY", "DESC", "HUM", "LOC", "NUM"), group="gold"),
        Spec("emotion", "dair-ai/emotion", "split", "test", "label", "emotion", _emotion,
             ("sadness", "joy", "love", "anger", "fear", "surprise"), group="gold"),
        Spec("dbpedia", "fancyzhx/dbpedia_14", None, "test", "label", "encyclopedia", _dbpedia,
             ("Company", "EducationalInstitution", "Artist", "Athlete", "OfficeHolder", "MeanOfTransportation",
              "Building", "NaturalPlace", "Village", "Animal", "Plant", "Album", "Film", "WrittenWork"), group="gold"),
        Spec("sst5", "SetFit/sst5", None, "test", "label", "opinion", _sst5,
             ("very negative", "negative", "neutral", "positive", "very positive"), group="gold"),
        Spec("offensive", "cardiffnlp/tweet_eval", "offensive", "test", "label", "social", _offensive,
             ("non-offensive", "offensive"), group="gold"),
    ]
}


CORE = [n for n, s in SPECS.items() if s.group == "core"]
GOLD = [n for n, s in SPECS.items() if s.group == "gold"]


def label_names(spec: Spec, features: Any | None) -> list[str]:
    if spec.label_field and features is not None:
        feat = features.get(spec.label_field) if hasattr(features, "get") else None
        names = getattr(feat, "names", None)
        if names:
            return list(names)
    if spec.fallback_labels or spec.label_field is None:
        return list(spec.fallback_labels)
    raise RuntimeError(f"{spec.name}: no label names in dataset features and no fallback")


def convert_rows(spec: Spec, rows: list[dict[str, Any]], names: list[str], start: int = 0,
                 split: str | None = None) -> list[Item]:
    items: list[Item] = []
    for i, row in enumerate(rows, start=start):
        out = spec.convert(row, names)
        if out is None:
            continue
        state, question, label = out
        hf_split = split or spec.split
        # Evaluation ids stay "<name>-<row>"; training ids carry the split so the two can never collide.
        item_id = f"{spec.name}-{i}" if hf_split == spec.split else f"{spec.name}-{hf_split}-{i}"
        items.append(Item(id=item_id, dataset=spec.name, state=state,
                          question=question, label=label, domain=spec.domain,
                          meta={"source": spec.hf_id, "split": hf_split, "row": i}))
    return items


def pick_rows(n_rows: int, n: int, seed: int = 0, legacy_sampling: bool = False) -> list[int]:
    """Row indices to try, in order (2n of them: some rows, e.g. unlabeled ones, get dropped)."""
    idx = list(range(n_rows))
    random.Random(seed).shuffle(idx)
    picked = idx[: n * 2]
    return sorted(picked) if legacy_sampling else picked


def build(name: str, n: int, out_dir: str | Path, seed: int = 0, split: str = "eval",
          legacy_sampling: bool = False) -> Path:
    """Download one dataset, sample ``n`` rows reproducibly, write ``<out_dir>/<name>.jsonl``.

    split="eval" uses the benchmark split (validation/test); split="train" uses the
    dataset's train split, which never overlaps the benchmark items.

    Rows are taken in shuffled order, so the sample covers the whole split. ``legacy_sampling``
    reproduces the pre-Dec-15 samples, which sorted the shuffled indices before taking the first
    ``n``: on splits stored grouped by label (banking77's test split) that kept only a few labels.
    """
    try:
        from datasets import load_dataset
    except ImportError as e:  # pragma: no cover - depends on optional extra
        raise SystemExit("pip install 'sysonebench[data]' to download datasets") from e

    spec = SPECS[name]
    hf_split = spec.split if split == "eval" else "train"
    ds = load_dataset(spec.hf_id, spec.config, split=hf_split)
    names = names_from_text_column(ds) if name == "massive" else label_names(spec, ds.features)
    picked = pick_rows(len(ds), n, seed, legacy_sampling)
    rows = [dict(ds[i], _row=i) for i in picked]
    if name == "msmarco":  # clean negatives (msmarco_hard keeps the same-query candidates instead): the selected passage of another query
        def answer_passage(r):
            p = r.get("passages") or {}
            texts, sel = p.get("passage_text") or [], p.get("is_selected") or []
            hits = [t for t, s in zip(texts, sel) if s == 1]
            return hits[0] if hits else (texts[0] if texts else None)
        for j, r in enumerate(rows):
            r["_other_passage"] = answer_passage(rows[(j + 7) % len(rows)])
    items: list[Item] = []
    for row in rows:
        items += convert_rows(spec, [row], names, start=row["_row"], split=hf_split)
        if len(items) >= n:
            break
    path = Path(out_dir) / f"{name}.jsonl"
    write_jsonl(path, (it.to_dict() for it in items))
    return path
