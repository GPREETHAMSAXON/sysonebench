import json
import sys
from pathlib import Path

import httpx
import pytest

from sysonebench.backends import JevBackend, OutOfCredits
from sysonebench.schema import Item, Question

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_parse_jev_ai_formats():
    noul = JevBackend.parse(Question("noul", "q?"), {"type": "noul", "noul": 0.95})
    assert noul == ([pytest.approx(0.05), 0.95], False)
    ch = JevBackend.parse(Question("choice", "q?", ["billing", "technical", "sales"]),
                          {"choice": "billing", "confidence": 0.99,
                           "probabilities": {"billing": 0.99, "technical": 0.01, "sales": 0.0}})
    assert ch[0][0] == pytest.approx(0.99) and not ch[1]
    sc = JevBackend.parse(Question("score", "q?", ["Calm", "Frustrated", "Very angry"]),
                          {"score": 1, "legend": {"0": "Calm", "1": "Frustrated", "2": "Very angry"},
                           "probabilities": {"0": 0.0, "1": 0.96, "2": 0.04}})
    assert sc[0] == [0.0, pytest.approx(0.96), pytest.approx(0.04)] and not sc[1]


def test_402_stops_without_more_calls(monkeypatch):
    monkeypatch.setenv("JEV_AI_API_KEY", "sk_test")
    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        assert req.headers["Authorization"] == "Bearer sk_test"
        assert str(req.url) == "https://jev-ai.pro/api/v1/systemone"
        return httpx.Response(402, json={"error": "insufficient balance"})

    be = JevBackend(base_url="https://jev-ai.pro/api", client=httpx.Client(transport=httpx.MockTransport(handler)))
    it = Item("x", "boolq", "s", Question("noul", "q?"), 1)
    for _ in range(3):
        with pytest.raises(OutOfCredits):
            be.predict(it)
    assert len(calls) == 1


def test_compare_subset_uses_shared_items(tmp_path, capsys):
    import compare_subset as cs

    def pred(model, backend, iid, probs, label=1):
        return {"item_id": iid, "dataset": "boolq", "qtype": "noul", "label": label, "backend": backend,
                "model": model, "run": 0, "probs": probs, "latency_ms": 1.0}

    jev = [pred("jev-1.14.0", "jev", f"i{k}", [0.2, 0.8] if k % 2 else [0.8, 0.2]) for k in range(10)]
    os1 = [pred("os1:os1-7b-v2", "os1", f"i{k}", [0.1, 0.9]) for k in range(40)]
    (tmp_path / "jev.jsonl").write_text("".join(json.dumps(p) + "\n" for p in jev))
    (tmp_path / "os1.jsonl").write_text("".join(json.dumps(p) + "\n" for p in os1))
    cs.main([str(tmp_path / "*.jsonl"), "--reference", "jev:jev-1.14.0"])
    out = capsys.readouterr().out
    assert "| boolq | 10 | jev:jev-1.14.0 | 0.500 |" in out and "| boolq | 10 | os1:os1-7b-v2 | 1.000 |" in out
