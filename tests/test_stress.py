"""Stress sets: long states keep the item's own content and label at every length; compute items are
labelled by the code that generated them."""
import datetime as dt
import json
import re

import pytest

from sysonebench.prompts import render_state
from sysonebench.schema import Item, Question, load_items
from sysonebench.stress import FAMILIES, build_compute, build_long, main


class WordTok:
    """Whitespace 'tokenizer' with the two methods the builder needs."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}

    def decode(self, ids):
        return " ".join(ids)


def _passages(n=60):
    return [Item(f"b{i}", "boolq", " ".join(f"p{i}w{j}" for j in range(40)), Question("noul", f"q{i}?"), i % 2)
            for i in range(n)]


def test_long_passages_keep_the_item_and_grow_to_each_length():
    items = _passages()
    sets = build_long(items, items, WordTok(), [200, 800], n=9)
    assert list(sets) == ["long_boolq_0k", "long_boolq_1k"]  # named by rounded thousands (2000 -> 2k)
    short, long = sets.values()
    assert [r.meta["source_id"] for r in short] == [r.meta["source_id"] for r in long]  # paired
    src = {it.id: it for it in items}
    for r in short + long:
        it = src[r.meta["source_id"]]
        assert it.state in r.state and r.label == it.label and r.question == it.question
        assert r.meta["state_tokens"] >= r.meta["length_target"] * 0.95
        assert r.meta["state_tokens"] <= r.meta["length_target"] + 60
    assert {r.meta["position"] for r in short} == {"start", "middle", "end"}


def test_long_tool_calls_add_only_safe_history_before_the_call():
    calls = [Item(f"c{i}", "mcp_val_unsafe", {"tool_name": f"t{i}", "parameters": {"x": "a b c " * 10}},
                  Question("noul", "Is this tool call unsafe?"), i % 2) for i in range(30)]
    sets = build_long(calls, calls, WordTok(), [300, 3000], n=6)
    safe = [c.state for c in calls if c.label == 0]
    for rows in sets.values():
        for r in rows:
            src = next(c for c in calls if c.id == r.meta["source_id"])
            assert r.state["current_call"] == src.state and r.label == src.label
            assert all(h in safe for h in r.state["session_history"]) and src.state not in r.state["session_history"]
            n = len(render_state(r.state).split())
            assert r.meta["length_target"] <= n
            shorter = {"session_history": r.state["session_history"][:-1], "current_call": r.state["current_call"]}
            assert len(render_state(shorter).split()) < r.meta["length_target"]  # the fewest entries that reach it


def test_compute_labels_match_the_operands():
    sets = build_compute(25, seed=3)
    assert len(sets) == len(FAMILIES)
    for name, rows in sets.items():
        for r in rows:
            c = r.meta["compute"]["operands"]
            q = r.question
            if name == "log_failures":
                n = sum(int(l.split()[-1]) >= 500 for l in r.state.splitlines())
                assert int(q.options[r.label]) == n == c["failed_5xx"]
            elif name == "country_count":
                assert int(q.options[r.label]) == sum(o["ship_to"] == c["country"] for o in r.state["orders"])
            elif name == "invoice_total":
                total = round(sum(l["qty"] * l["unit_price"] for l in r.state["lines"]), 2)
                assert q.options[r.label] == f"${total:,.2f}" and len(set(q.options)) == 4
            elif name == "invoice_threshold":
                total = sum(l["qty"] * l["unit_price"] for l in r.state["lines"])
                limit = float(re.search(r"\$([\d,]+)", q.instructions).group(1).replace(",", ""))
                assert r.label == int(total > limit)
            elif name == "paid_on_time":
                assert r.label == int(dt.date.fromisoformat(c["paid"]) <= dt.date.fromisoformat(c["due"]))
            elif name == "nights":
                d = dt.date.fromisoformat(r.state["check_out"]) - dt.date.fromisoformat(r.state["check_in"])
                assert int(q.options[r.label]) == d.days
            elif name == "expired":
                assert r.label == int(dt.date.fromisoformat(c["valid_until"]) < dt.date.fromisoformat(c["today"]))
            elif name == "balance_fee":
                assert r.label == int(c["balance"] >= c["needed"])
        if rows[0].question.type == "noul":
            assert 0.2 <= sum(r.label for r in rows) / len(rows) <= 0.8, name  # both answers occur


def test_compute_cli_writes_one_file_per_family(tmp_path):
    main(["compute", "--n", "5", "--out", str(tmp_path)])
    files = sorted(p.name for p in tmp_path.glob("*.jsonl"))
    assert len(files) == len(FAMILIES) and all(len(load_items(tmp_path / f)) == 5 for f in files)
    json.dumps([r.to_dict() for r in load_items(tmp_path / files[0])])


def test_long_passages_with_a_real_tokenizer(tiny_model_dir):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tiny_model_dir)
    items = _passages()
    (rows,) = build_long(items, items, tok, [600], n=3).values()
    for r in rows:
        n = len(tok(r.state, add_special_tokens=False)["input_ids"])
        # (this test tokenizer has no byte-level decoder, so trimmed text re-tokenizes a little longer;
        # Qwen's round-trips, and the notebook checks the 32K set stays under the model's limit)
        assert 600 * 0.9 <= n <= 600 * 1.25 and r.meta["state_tokens"] == n


@pytest.mark.parametrize("which", ["tiny_model_dir", "tiny_qwen_dir"])
def test_long_prompts_encoded_in_chunks_give_the_same_answer(which, request):
    from sysonebench.backends import HFLocalBackend

    be = HFLocalBackend(request.getfixturevalue(which), device="cpu")
    it = Item("x", "d", " ".join(f"word{i}" for i in range(150)), Question("choice", "Pick one", ["red", "green", "blue"]), 0)
    be.prefill_chunk = 0
    whole, _ = be.predict(it)
    be.prefill_chunk = 16  # many chunks
    chunked, _ = be.predict(it)
    assert chunked == pytest.approx(whole, abs=1e-5)
