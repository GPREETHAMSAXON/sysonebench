import math

import pytest

pytest.importorskip("fastapi", exc_type=ImportError)
pytest.importorskip("torch", exc_type=ImportError)

from fastapi.testclient import TestClient  # noqa: E402

from os1.calibration import CalibrationSet, Calibrator, Entry, question_key  # noqa: E402
from os1.engine import DecisionEngine  # noqa: E402
from os1.server import create_app, score_confidence  # noqa: E402
from sysonebench.backends import HFLocalBackend, JevBackend  # noqa: E402
from sysonebench.schema import Item, Question  # noqa: E402

STATE = {"tool_name": "read_file", "parameters": {"path": "../etc/passwd"}}
BODY = {"state": STATE, "questions": {
    "unsafe": {"type": "noul", "instructions": "Is this tool call unsafe?"},
    "topic": {"type": "choice", "instructions": "Which topic?",
              "criteria": {"World": "world news", "Sports": "sport", "Business": "money"}},
    "risk": {"type": "score", "instructions": "How risky?", "criteria": ["low", "medium", "high"]},
}}


@pytest.fixture(scope="module")
def engine(tiny_model_dir):
    return DecisionEngine(HFLocalBackend(tiny_model_dir, device="cpu"))


def test_score_confidence_matches_docs_shape():
    assert score_confidence([0, 0, 1, 0, 0]) == 1.0
    assert score_confidence([0.2] * 5) == 0.0
    near = score_confidence([0, 0.25, 0.5, 0.25, 0])
    far = score_confidence([0.25, 0, 0.5, 0, 0.25])
    assert near > far


def test_endpoint_shapes(engine):
    c = TestClient(create_app(engine))
    assert c.get("/health").json()["ok"] is True
    r = c.post("/v1/systemone", json=BODY)
    assert r.status_code == 200, r.text
    a = r.json()["answers"]
    assert 0 <= a["unsafe"]["noul"] <= 1 and a["unsafe"]["act"] is None
    assert a["topic"]["choice"] in ("World", "Sports", "Business")
    assert math.isclose(sum(a["topic"]["probabilities"].values()), 1.0, rel_tol=1e-6)
    assert 0 <= a["risk"]["score"] <= 1 and a["risk"]["level"] in ("low", "medium", "high")
    u = r.json()["usage"]
    assert u["shared_tokens"] > 0 and u["input_tokens"] > u["shared_tokens"]


def test_validation_and_auth(engine):
    c = TestClient(create_app(engine, api_key="secret"))
    assert c.post("/v1/systemone", json=BODY).status_code == 401
    h = {"Authorization": "Bearer secret"}
    assert c.post("/v1/systemone", json=BODY, headers=h).status_code == 200
    bad = {"state": "s", "questions": {"x": {"type": "choice", "instructions": "Pick"}}}
    assert c.post("/v1/systemone", json=bad, headers=h).status_code == 422
    assert c.post("/v1/systemone", json={"state": "s", "questions": {}}, headers=h).status_code == 422


def test_calibration_applied_when_question_known(engine):
    q = Question("choice", "Which topic?", ["World", "Sports", "Business"])
    cal = Calibrator("vector", 3, a=0.0, b=[0.0, 5.0, 0.0])  # forces "Sports"
    cs = CalibrationSet("m", {question_key(q): Entry(question_key(q), "demo", {}, cal, 0.05, 0.9, 0.5, 0.01, 100, 0.2, 0.02)})
    a = TestClient(create_app(engine, cs)).post("/v1/systemone", json=BODY).json()["answers"]
    assert a["topic"]["calibrated"] is True and a["topic"]["choice"] == "Sports" and a["topic"]["act"] is True
    assert a["unsafe"]["calibrated"] is False


def test_harness_jev_client_evaluates_server(engine):
    """The benchmark's Jev client talks to the OS1 server and gets the engine's own probabilities."""
    client = TestClient(create_app(engine))
    jev = JevBackend(model="os1", base_url="http://testserver", client=client)
    q = Question("choice", "Which topic?", ["World", "Sports", "Business"])
    item = Item("i", "d", STATE, q, 1)
    via_server, _ = jev.predict(item)
    direct, _ = engine.be.predict(item)
    assert all(math.isclose(a, b, abs_tol=1e-4) for a, b in zip(via_server, direct))
    noul, _ = jev.predict(Item("n", "d", STATE, Question("noul", "Is this tool call unsafe?"), 1))
    assert len(noul) == 2
