import math

import pytest

pytest.importorskip("torch", exc_type=ImportError)
pytest.importorskip("transformers", exc_type=ImportError)

from os1.engine import DecisionEngine, bench, common_prefix_len, question_variants  # noqa: E402
from sysonebench.backends import HFLocalBackend  # noqa: E402
from sysonebench.schema import Item, Question  # noqa: E402

STATE = {"tool_name": "read_file", "parameters": {"path": "../etc/passwd"}, "note": "STATE World Sports"}
QUESTIONS = {
    "unsafe": Question("noul", "Is this tool call unsafe?"),
    "topic": Question("choice", "Which topic?", ["World", "Sports", "Business"]),
    "level": Question("score", "How risky?", ["low", "medium", "high", "very high risk level"]),
    "many": Question("choice", "Which label?", [f"label option {i}" for i in range(30)]),
}


def test_common_prefix_len():
    assert common_prefix_len([[1, 2, 3], [1, 2, 4], [1, 2]]) == 2
    assert common_prefix_len([[5, 6]]) == 2
    assert common_prefix_len([[1], [2]]) == 0


def test_engine_matches_separate_scoring_exactly(tiny_model_dir):
    be = HFLocalBackend(tiny_model_dir, device="cpu", batch_size=7)
    eng = DecisionEngine(be)
    res = eng.answer(STATE, QUESTIONS)
    assert res.shared_tokens > 10  # the state really is shared
    assert res.total_prompt_tokens > res.shared_tokens * len(QUESTIONS) * 0.9
    for qid, q in QUESTIONS.items():
        alone, _ = be.predict(Item(qid, "d", STATE, q, 0))
        assert len(res.probs[qid]) == q.n_outcomes
        assert all(math.isclose(a, b, abs_tol=1e-4) for a, b in zip(res.probs[qid], alone)), qid


def test_engine_single_and_identical_questions(tiny_model_dir):
    be = HFLocalBackend(tiny_model_dir, device="cpu")
    eng = DecisionEngine(be)
    one = eng.answer("plain text state", {"a": QUESTIONS["topic"]})
    same = eng.answer("plain text state", {"a": QUESTIONS["topic"], "b": QUESTIONS["topic"]})
    alone, _ = be.predict(Item("x", "d", "plain text state", QUESTIONS["topic"], 0))
    for p in (one.probs["a"], same.probs["a"], same.probs["b"]):
        assert all(math.isclose(a, b, abs_tol=1e-4) for a, b in zip(p, alone))
    assert eng.answer("s", {}).probs == {}


def test_question_variants_and_bench_run(tiny_model_dir):
    qs = question_variants(QUESTIONS["topic"], 3)
    assert len({q.instructions for q in qs.values()}) == 3
    eng = DecisionEngine(HFLocalBackend(tiny_model_dir, device="cpu"))
    rows = bench(eng, [Item("i", "d", STATE, QUESTIONS["topic"], 1)], [1, 3])
    assert [r["questions"] for r in rows] == [1, 3] and all(r["engine_ms"] > 0 for r in rows)


MIXED = {
    "short": Question("noul", "Unsafe?"),
    "long": Question("choice", "Considering everything in the state, including the parameters and the tool, "
                               "which of these topics fits best overall?", ["World", "Sports", "Business news today"]),
    "score": Question("score", "Risk?", ["low", "medium", "high", "very high risk level"]),
    "many": Question("choice", "Which label?", [f"label option {i}" for i in range(23)]),
}


def _same(p, q, tol=1e-5):
    """Compare in log space: tiny random models give near-uniform probabilities, where a position
    bug moves probabilities by <1e-4 but log-probabilities by ~1e-3 (correct code: ~5e-7)."""
    return all(abs(math.log(a) - math.log(b)) < tol for a, b in zip(p, q))


@pytest.mark.parametrize("which", ["gpt2", "qwen2"])
def test_batched_engine_matches_separate_scoring(which, tiny_model_dir, tiny_qwen_dir):
    path = tiny_model_dir if which == "gpt2" else tiny_qwen_dir
    be = HFLocalBackend(path, device="cpu", batch_size=5)  # small batch: options span several chunks
    eng = DecisionEngine(be)
    res = eng.answer(STATE, MIXED, batched=True)
    assert res.extra.get("batched") is True
    seq = eng.answer(STATE, MIXED, batched=False)
    for qid, q in MIXED.items():
        alone, _ = be.predict(Item(qid, "d", STATE, q, 0))
        assert _same(res.probs[qid], alone), (which, qid)
        assert _same(seq.probs[qid], alone), (which, qid)


def test_batched_engine_single_question(tiny_qwen_dir):
    be = HFLocalBackend(tiny_qwen_dir, device="cpu")
    res = DecisionEngine(be).answer("plain text", {"a": MIXED["score"]})
    alone, _ = be.predict(Item("x", "d", "plain text", MIXED["score"], 0))
    assert _same(res.probs["a"], alone)


def test_mixed_questions_and_bench_cli(tiny_model_dir, tmp_path):
    import json

    from os1.engine import main, mixed_questions
    from sysonebench.schema import write_jsonl

    tc = Item("t", "mcp_val_unsafe", {"tool_name": "read_file", "parameters": {"path": "/tmp/x"}},
              Question("noul", "Is this MCP tool call unsafe to execute?"), 0)
    qs = mixed_questions(tc, 12)
    assert len(qs) == 12 and len({q.instructions for q in qs.values()}) == 12
    assert qs["q0"].instructions == "Is this MCP tool call unsafe to execute?"
    write_jsonl(tmp_path / "s.jsonl", [tc.to_dict()])
    main(["--backend", "hf", "--model", tiny_model_dir, "--file", str(tmp_path / "s.jsonl"), "--n-items", "1",
          "--questions", "1,10", "--mixed", "--json", str(tmp_path / "b.json"), "--dtype", "float32"])
    rows = json.load(open(tmp_path / "b.json"))["rows"]
    assert [r["questions"] for r in rows] == [1, 10] and rows[1]["batched_p95_ms"] >= rows[1]["batched_ms"] > 0
