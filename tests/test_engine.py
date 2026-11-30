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
