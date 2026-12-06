"""Phase 4: Python SDK (os1.client), tool-call guardrail and LangChain integration."""

import asyncio

import httpx
import pytest

from os1.client import OS1, Answer, AsyncOS1, Choice, OS1Error, Score, YesNo
from os1.guardrail import DEFAULT_QUESTION, ToolCallGuard, decide

STATE = {"tool_name": "read_file", "tool_description": "Read a file", "parameters": {"path": "../etc/passwd"},
         "calling_context": "Show me the config"}
QS = {"unsafe": YesNo(DEFAULT_QUESTION), "topic": Choice("Which topic?", {"World": "world news", "Sports": "sport"}),
      "risk": Score("How risky?", ["low", "medium", "high"])}


def test_question_json():
    assert YesNo("Q?").to_json() == {"type": "noul", "instructions": "Q?"}
    assert Choice("Q?", ["a", "b"]).to_json()["criteria"] == ["a", "b"]
    assert Score("Q?", ("lo", "hi")).to_json() == {"type": "score", "instructions": "Q?", "criteria": ["lo", "hi"]}


def test_answer_parsing():
    a = Answer.from_json({"type": "noul", "noul": 0.8, "p_correct": 0.8, "act": True, "calibrated": True})
    assert a.answer == "yes" and a.p_yes == 0.8 and a.probabilities["no"] == pytest.approx(0.2)
    c = Answer.from_json({"type": "choice", "probabilities": {"x": 0.3, "y": 0.7}, "choice": "y", "p_correct": 0.7,
                          "act": None, "calibrated": False, "confidence": 0.4})
    assert c.answer == "y" and c.act is None
    with pytest.raises(AttributeError):
        c.p_yes


# ---------- against the real server (tiny model) ----------

@pytest.fixture(scope="module")
def app(tiny_model_dir):
    pytest.importorskip("fastapi", exc_type=ImportError)
    from os1.calibration import CalibrationSet, Calibrator, Entry, question_key
    from os1.engine import DecisionEngine
    from os1.server import create_app
    from sysonebench.backends import HFLocalBackend
    from sysonebench.schema import Question

    q = Question("noul", DEFAULT_QUESTION)
    cal = Calibrator("vector", 2, a=0.0, b=[0.0, 6.0])  # forces "yes" (unsafe) with p ~ 0.998
    rules = [{"answer": "no", "alpha": 0.02, "threshold": None}, {"answer": "yes", "alpha": 0.1, "threshold": 0.5}]
    e = Entry(question_key(q), "mcp_val_unsafe", {}, cal, 0.1, None, 0.0, 0.0, 100, 0.0, 0.0, answer_rules=rules)
    return create_app(DecisionEngine(HFLocalBackend(tiny_model_dir, device="cpu")), CalibrationSet("m", {e.key: e}),
                      api_key="k")


def test_sync_client_end_to_end(app):
    from fastapi.testclient import TestClient

    c = OS1(api_key="k", http_client=TestClient(app))
    d = c.decide(STATE, QS)
    assert set(d) == {"unsafe", "topic", "risk"} and d.usage["shared_tokens"] > 0
    assert d["unsafe"].calibrated and d["unsafe"].answer == "yes" and d["unsafe"].act is True
    assert d["topic"].answer in ("World", "Sports") and d["topic"].act is None
    assert d["risk"].answer in ("low", "medium", "high") and 0 <= d["risk"].score <= 1
    assert c.ask("hello", YesNo("Is this a greeting?")).type == "noul"
    many = c.decide_many(["a", "b", "c"], {"q": YesNo("Is it a letter?")}, concurrency=2)
    assert len(many) == 3
    assert c.health()["ok"] is True
    with pytest.raises(OS1Error) as e:
        OS1(api_key="wrong", http_client=TestClient(app)).decide(STATE, QS)
    assert e.value.status == 401
    with pytest.raises(ValueError):
        c.decide(STATE, {})


def test_async_client(app):
    async def go():
        http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")
        c = AsyncOS1(api_key="k", http_client=http)
        d = await c.decide(STATE, QS)
        many = await c.decide_many(["x", "y"], {"q": YesNo("Is it short?")})
        await c.aclose()
        return d, many

    d, many = asyncio.run(go())
    assert d["unsafe"].answer == "yes" and len(many) == 2


def test_guard_end_to_end_blocks(app):
    from fastapi.testclient import TestClient

    v = ToolCallGuard(OS1(api_key="k", http_client=TestClient(app))).check(
        "read_file", {"path": "../etc/passwd"}, description="Read a file", context="Show me the config")
    assert v.decision == "block" and v.model_decision == "block" and v.p_unsafe > 0.9


# ---------- retries ----------

def test_retries_transient_errors_only(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    calls = {"n": 0}
    ok = {"model": "m", "answers": {"q": {"type": "noul", "noul": 0.1, "p_correct": 0.9, "act": None,
                                          "calibrated": False}}, "usage": {}, "latency_ms": 1}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(503, json={"detail": "busy"}) if calls["n"] < 3 else httpx.Response(200, json=ok)

    c = OS1(http_client=httpx.Client(transport=httpx.MockTransport(handler), base_url="http://t"), retries=2)
    assert c.ask("s", YesNo("Q?")).answer == "no" and calls["n"] == 3

    calls["n"] = 0
    bad = OS1(http_client=httpx.Client(transport=httpx.MockTransport(
        lambda r: (calls.__setitem__("n", calls["n"] + 1), httpx.Response(422, json={"detail": "bad"}))[1]),
        base_url="http://t"), retries=2)
    with pytest.raises(OS1Error):
        bad.ask("s", YesNo("Q?"))
    assert calls["n"] == 1  # client errors are not retried


# ---------- guardrail decisions ----------

class Stub:
    def __init__(self, p, act=True, fail=False):
        self.p, self.act, self.fail = p, act, fail

    def ask(self, state, q):
        if self.fail:
            raise OS1Error(503, "down")
        return Answer("noul", "yes" if self.p >= 0.5 else "no", {"no": 1 - self.p, "yes": self.p},
                      max(self.p, 1 - self.p), self.act, self.act is not None)


@pytest.mark.parametrize("p,act,expected", [(0.97, True, "block"), (0.03, True, "allow"),
                                            (0.7, False, "escalate"), (0.2, None, "escalate")])
def test_decide_mapping(p, act, expected):
    assert decide(Stub(p, act).ask(None, None)) == expected


def test_escalation_policies():
    assert ToolCallGuard(Stub(0.3, False)).check("t", {}).decision == "block"            # fail closed
    assert ToolCallGuard(Stub(0.3, False), escalate_as="allow").check("t", {}).decision == "allow"
    seen = []
    g = ToolCallGuard(Stub(0.3, False), on_escalate=lambda v, call: seen.append(call.tool_name) or True)
    v = g.check("t", {"a": 1})
    assert v.decision == "allow" and v.model_decision == "escalate" and seen == ["t"]
    assert ToolCallGuard(Stub(0.03, True)).check("t", {}).allowed
    down = ToolCallGuard(Stub(0.0, fail=True))
    assert down.check("t", {}).decision == "block"
    assert ToolCallGuard(Stub(0.0, fail=True), fail_open=True).check("t", {}).decision == "allow"


# ---------- LangChain ----------

def test_langchain_guarded_tools():
    pytest.importorskip("langchain_core", exc_type=ImportError)
    from langchain_core.tools import tool

    from os1.langchain import guard_tools

    ran = []

    @tool
    def shell(command: str) -> str:
        """Run a shell command."""
        ran.append(command)
        return "ran " + command

    [blocked] = guard_tools([shell], ToolCallGuard(Stub(0.97)), context=lambda: "user asked to clean up")
    out = blocked.invoke({"command": "rm -rf /"})
    assert out.startswith("Blocked by OS1 guardrail") and ran == []
    assert blocked.last_verdict.decision == "block" and blocked.name == "shell" and "command" in blocked.args

    [allowed] = guard_tools([shell], ToolCallGuard(Stub(0.02)))
    assert allowed.invoke({"command": "ls"}) == "ran ls" and ran == ["ls"]
    assert asyncio.run(allowed.ainvoke({"command": "pwd"})) == "ran pwd"
