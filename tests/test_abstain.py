import random

import pytest

from os1 import abstain as ab
from sysonebench import metrics as M
from sysonebench.schema import Item, Question, load_items, write_jsonl

OPTS = [f"intent {i}" for i in range(30)] + [ab.OOS]


def _items(n=60):
    q = Question("choice", "Which intent?", OPTS)
    return [Item(f"c{i}", "clinc150", f"text {i}", q, (len(OPTS) - 1) if i % 5 == 0 else i % 30) for i in range(n)]


def test_make_items_labels_follow_the_listed_options():
    out = ab.make_items(_items(), random.Random(0), k=8)
    assert out and all(it.question.type == "noul" and it.question.instructions.endswith(ab.SUFFIX) for it in out)
    src = {it.id: it for it in _items()}
    for a in out:
        orig = src[a.id.split("::")[0]]
        gold = OPTS[orig.label]
        listed = f"- {gold}\n" in a.question.instructions
        assert ab.OOS not in a.question.instructions
        assert a.label == (0 if listed else 1)  # "none fits" exactly when the right answer is missing
        assert a.meta["options_shown"] <= 8
    assert any(a.label == 0 for a in out) and any(a.label == 1 for a in out)


def test_build_cli_per_source(tmp_path):
    write_jsonl(tmp_path / "clinc150.jsonl", [it.to_dict() for it in _items()])
    ab.main(["build", "--data", str(tmp_path), "--datasets", "clinc150,missing", "--out", str(tmp_path),
             "--per-source", "--n", "20"])
    got = load_items(tmp_path / "abstain_clinc150.jsonl")
    assert len(got) == 20 and got[0].dataset == "abstain_clinc150"
    ab.main(["build", "--data", str(tmp_path), "--datasets", "clinc150", "--out", str(tmp_path / "abstain_train.jsonl")])
    assert load_items(tmp_path / "abstain_train.jsonl")[0].dataset == "abstain_train"


def test_auroc():
    assert M.auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert M.auroc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert M.auroc([0.5, 0.5], [1, 0]) == 0.5
    assert M.auroc([0.3], [1]) != M.auroc([0.3], [1])  # NaN with one class


def test_server_returns_abstain(tiny_model_dir):
    pytest.importorskip("fastapi", exc_type=ImportError)
    from fastapi.testclient import TestClient

    from os1.client import OS1, Choice
    from os1.engine import DecisionEngine
    from os1.server import create_app
    from sysonebench.backends import HFLocalBackend

    app = create_app(DecisionEngine(HFLocalBackend(tiny_model_dir, device="cpu")))
    c = OS1(http_client=TestClient(app))
    d = c.decide("book me a table for two", {"intent": Choice("Which intent?", ["restaurant", "weather"], abstain=True),
                                              "plain": Choice("Which topic?", ["food", "sport"])})
    assert 0.0 <= d["intent"].p_abstain <= 1.0 and d["plain"].p_abstain is None
    assert set(d) == {"intent", "plain"}
