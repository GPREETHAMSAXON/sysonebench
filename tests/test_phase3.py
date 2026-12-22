"""Phase 3: gold held-out sets, hard-negative filtering, fp16 + time-boxed training."""

import json

import pytest

from sysonebench.datasets import CORE, GOLD, SPECS, convert_rows, label_names
from sysonebench.schema import Item, Question, load_items, write_jsonl


# ---------- datasets ----------

def test_gold_sets_are_separate_from_core():
    assert GOLD == ["trec", "emotion", "dbpedia", "sst5", "offensive"]
    assert "msmarco_hard" not in CORE and not set(GOLD) & set(CORE)
    assert CORE == ["boolq", "mnli", "ag_news", "banking77", "clinc150", "yelp", "msmarco"]


def test_names_expand_gold_and_keep_all_unchanged(tmp_path):
    from sysonebench.cli import _names

    assert _names("all") == CORE
    assert _names("gold,msmarco_hard") == GOLD + ["msmarco_hard"]
    (tmp_path / "trec.jsonl").write_text("")
    assert "trec" in _names("all", str(tmp_path))  # already built extras are picked up from the data folder


def _one(name, row, features=None):
    spec = SPECS[name]
    names = label_names(spec, features)
    items = convert_rows(spec, [row], names)
    return items[0] if items else None


def test_trec_label_comes_from_original_code_not_integer():
    it = _one("trec", {"text": "Who wrote Hamlet ?", "label_coarse": 0, "label_coarse_original": "HUM"})
    assert it.question.type == "choice" and len(it.question.options) == 6
    assert it.question.options[it.label] == "person or group"
    assert _one("trec", {"text": "x", "label_coarse_original": "???"}) is None


def test_emotion_dbpedia_sst5_offensive_converters():
    em = _one("emotion", {"text": "i feel great", "label": 1})
    assert em.question.options[em.label] == "joy"

    db = _one("dbpedia", {"title": "Ferrari", "content": "An Italian car maker.", "label": 5})
    assert db.state == {"title": "Ferrari", "description": "An Italian car maker."}
    assert db.question.options[db.label] == "mean of transportation" and len(db.question.options) == 14
    assert "educational institution" in db.question.options and "written work" in db.question.options

    s5 = _one("sst5", {"text": "a dull film", "label": 0, "label_text": "very negative"})
    assert s5.question.type == "score" and s5.question.options[0] == "very negative" and s5.label == 0

    off = _one("offensive", {"text": "you idiot", "label": 1})
    assert off.question.type == "noul" and off.label == 1


def test_msmarco_hard_uses_same_query_candidates():
    row = {"query": "capital of france", "_row": 1,  # odd row -> negative
           "passages": {"passage_text": ["Paris is the capital.", "France has many cheeses."], "is_selected": [1, 0]}}
    it = _one("msmarco_hard", row)
    assert it.label == 0 and it.state["passage"] == "France has many cheeses."
    assert it.dataset == "msmarco_hard"


def test_build_skip_errors(monkeypatch, tmp_path, capsys):
    import sysonebench.cli as cli

    def fake_build(name, n, out, seed=0, split="eval", legacy_sampling=False):
        if name == "trec":
            raise ConnectionError("hub down")
        p = tmp_path / f"{name}.jsonl"
        p.write_text("")
        return p

    monkeypatch.setattr(cli, "build", fake_build)
    cli.main(["build", "--datasets", "gold", "--out", str(tmp_path), "--skip-errors"])
    err = capsys.readouterr().err
    assert "FAILED trec" in err and "skipped 1" in err
    assert (tmp_path / "sst5.jsonl").exists()
    with pytest.raises(ConnectionError):
        cli.main(["build", "--datasets", "trec", "--out", str(tmp_path)])


# ---------- hard-negative filter ----------

def _labelled(i, gold, p_yes):
    q = Question("noul", "Does the passage answer the query?")
    return Item(f"m-{i}", "msmarco_hard", {"query": f"q{i}", "passage": "p"}, q, int(p_yes > 0.5),
                meta={"gold": gold, "soft": [1 - p_yes, p_yes], "teacher": "t"})


def test_filter_keeps_gold_labels_and_drops_doubtful_negatives():
    from os1.label import filter_negatives

    items = [_labelled(0, 1, 0.1),   # gold yes, teacher unsure: kept, label stays 1
             _labelled(1, 1, 0.9),
             _labelled(2, 1, 0.8),
             _labelled(3, 0, 0.05),  # confident no: kept
             _labelled(4, 0, 0.2),
             _labelled(5, 0, 0.6)]   # teacher thinks it answers: dropped
    out, stats = filter_negatives(items, max_yes=0.3, balance=False)
    assert stats == {"positives": 3, "negatives_kept": 2, "negatives_dropped": 1, "written": 5}
    by_id = {it.id: it for it in out}
    assert by_id["m-0"].label == 1  # gold, not the teacher's argmax
    assert "soft" not in by_id["m-0"].meta and "gold" not in by_id["m-0"].meta  # os1.train trains on gold
    assert by_id["m-0"].meta["teacher_soft"] == [0.9, 0.1]

    bal, st = filter_negatives(items, max_yes=0.3, balance=True)
    assert st["written"] == 4 and sum(it.label for it in bal) == 2


def test_filter_cli_end_to_end(tiny_model_dir, tmp_path):
    pytest.importorskip("torch", exc_type=ImportError)
    from os1.label import main

    q = Question("noul", "Does the passage answer the query?")
    items = [Item(f"m-{i}", "msmarco_hard", {"query": f"q{i}", "passage": f"Answer {i}"}, q, i % 2) for i in range(8)]
    write_jsonl(tmp_path / "raw.jsonl", [it.to_dict() for it in items])
    main(["filter", "--model", tiny_model_dir, "--dtype", "float32", "--inp", str(tmp_path / "raw.jsonl"),
          "--out", str(tmp_path / "out.jsonl"), "--max-yes", "1.01"])  # keep all: checks plumbing, not the model
    out = {it.id: it for it in load_items(tmp_path / "out.jsonl")}
    assert len(out) == 8
    assert all(out[f"m-{i}"].label == i % 2 for i in range(8))
    assert all(len(it.meta["teacher_soft"]) == 2 for it in out.values())

    with pytest.raises(SystemExit):
        bad = [Item("c", "x", "s", Question("choice", "q", ["a", "b"]), 0)]
        write_jsonl(tmp_path / "bad.jsonl", [it.to_dict() for it in bad])
        main(["filter", "--model", tiny_model_dir, "--inp", str(tmp_path / "bad.jsonl"), "--out", str(tmp_path / "x")])


# ---------- training: time box and fp16 ----------

def test_fit_items_to_budget():
    from os1.train import fit_items_to_budget

    assert fit_items_to_budget(1000, 100, 100.0, 0) == 1000          # no budget
    assert fit_items_to_budget(1000, 100, 100.0, 10_000) == 1000     # fits
    assert fit_items_to_budget(1000, 100, 100.0, 500) == 485         # 1 s/item, 3% margin
    assert fit_items_to_budget(1000, 100, 100.0, 1) == 101           # never below what is done


def _toy(tmp_path):
    items = []
    for i in range(8):
        items.append(Item(f"t-{i}", "toy", f"STATE Sports {i}", Question("choice", "Topic?", ["World", "Sports", "Business"]), 1))
        items.append(Item(f"n-{i}", "toy", f"STATE label {i}", Question("noul", "Is it a label?"), 1))
    write_jsonl(tmp_path / "data" / "toy.jsonl", [it.to_dict() for it in items])


def test_time_box_shortens_run_and_still_saves(tiny_model_dir, tmp_path, monkeypatch):
    pytest.importorskip("peft", exc_type=ImportError)
    import os1.train as T

    _toy(tmp_path)
    clock = {"t": 0.0}

    def fake_clock():  # every call to the training loop's clock advances one "second"
        clock["t"] += 1.0
        return clock["t"]

    monkeypatch.setattr(T.time, "perf_counter", fake_clock)
    cfg = T.TrainConfig(base=tiny_model_dir, data=str(tmp_path / "data"), datasets=["toy"], out=str(tmp_path / "run"),
                        max_per_dataset=0, epochs=4, lr=1e-3, accum=4, log_every=4, save_every=0, device="cpu",
                        lora_r=4, lora_alpha=8, lora_dropout=0.0, max_minutes=0.5)
    T.train(cfg)
    h = json.loads((tmp_path / "run" / "history.json").read_text())
    assert h["items_planned"] == 64
    assert 1 <= h["items_trained"] < 64
    assert (tmp_path / "run" / "adapter" / "adapter_config.json").exists()


def test_float16_training_keeps_lora_in_float32(tiny_qwen_dir, tmp_path):
    torch = pytest.importorskip("torch", exc_type=ImportError)
    pytest.importorskip("peft", exc_type=ImportError)
    import math

    from safetensors.torch import load_file

    from os1.train import TrainConfig, train

    _toy(tmp_path)
    cfg = TrainConfig(base=tiny_qwen_dir, data=str(tmp_path / "data"), datasets=["toy"], out=str(tmp_path / "run"),
                      max_per_dataset=0, epochs=1, lr=1e-3, accum=4, log_every=4, save_every=0, device="cpu",
                      lora_r=4, lora_alpha=8, lora_dropout=0.0, dtype="float16")
    hist = train(cfg)
    assert hist and all(math.isfinite(r["loss"]) for r in hist)
    w = load_file(str(tmp_path / "run" / "adapter" / "adapter_model.safetensors"))
    assert w and all(t.dtype == torch.float32 for t in w.values())
    h = json.loads((tmp_path / "run" / "history.json").read_text())
    assert h["items_trained"] == 16 and h["skipped_nonfinite"] == 0


def test_out_of_memory_item_is_retried_with_fewer_options(tiny_model_dir, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch", exc_type=ImportError)
    pytest.importorskip("peft", exc_type=ImportError)
    import os1.train as T

    _toy(tmp_path)  # 8 choice items (3 options) + 8 yes/no items (2 options)
    real = T.option_scores
    OOM = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)
    seen = []

    def big_fails(model, prefix, conts, *a, **kw):  # "memory" only fits 2 options at a time
        seen.append(len(conts))
        if len(conts) > 2:
            raise OOM("simulated CUDA out of memory")
        return real(model, prefix, conts, *a, **kw)

    monkeypatch.setattr(T, "option_scores", big_fails)
    cfg = T.TrainConfig(base=tiny_model_dir, data=str(tmp_path / "data"), datasets=["toy"], out=str(tmp_path / "run"),
                        max_per_dataset=0, epochs=1, lr=1e-3, accum=4, log_every=4, save_every=0, device="cpu",
                        lora_r=4, lora_alpha=8, lora_dropout=0.0)
    T.train(cfg)
    h = json.loads((tmp_path / "run" / "history.json").read_text())
    assert h["retried_out_of_memory"] == 8 and h["skipped_out_of_memory"] == 0
    assert seen.count(3) == 8 and seen.count(2) == 16  # each choice item: 3 options failed, then 2 options

    # without retries the same items are skipped and recorded
    cfg.retry_oom, cfg.out = False, str(tmp_path / "run2")
    T.train(cfg)
    h = json.loads((tmp_path / "run2" / "history.json").read_text())
    assert h["skipped_out_of_memory"] == 8 and h["retried_out_of_memory"] == 0
    assert {r["dataset"] for r in h["out_of_memory_items"]} == {"toy"} and h["out_of_memory_items"][0]["options"] == 3


def test_sampling_covers_label_sorted_splits():
    from sysonebench.datasets import pick_rows

    labels = [r // 40 for r in range(3080)]  # 77 labels, stored grouped like banking77's test split
    new = {labels[i] for i in pick_rows(3080, 1000)[:400]}
    old = {labels[i] for i in pick_rows(3080, 1000, legacy_sampling=True)[:400]}
    assert len(new) >= 70 and len(old) <= 20
    assert pick_rows(3080, 1000) == pick_rows(3080, 1000)  # still reproducible
