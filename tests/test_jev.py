import json
import sys
from pathlib import Path

import httpx
import numpy as np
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
    assert "**All datasets pooled**" in out and "| os1:os1-7b-v2 | 10 | 1.000 |" in out and "5 / 0" in out


def _item(iid, ds, label=0, text="short text"):
    q = Question(type="choice", instructions="Which?", options=["a", "b"])
    return Item(id=iid, dataset=ds, state=text, question=q, label=label)


def test_jev_sample_shared_seeded_and_public_only(tmp_path):
    import jev_sample as js

    data = tmp_path / "data"
    data.mkdir()
    items = [_item(f"t{k}", "trec", k % 2) for k in range(20)] + [_item("long", "trec", 0, "x" * 5000)]
    (data / "trec.jsonl").write_text("".join(json.dumps(i.to_dict()) + "\n" for i in items))
    preds = {"trec": {f"t{k}": k % 2 for k in range(10)} | {"long": 0}}
    a, _ = js.sample(preds, str(data), ["trec"], 3, seed=1)
    b, _ = js.sample(preds, str(data), ["trec"], 3, seed=1)
    assert [i.id for i in a] == [i.id for i in b] and len(a) == 3
    assert all(i.id in preds["trec"] and i.id != "long" for i in a)
    with pytest.raises(SystemExit):
        js.sample(preds, str(data), ["mcp_guardrail"], 3)
    with pytest.raises(SystemExit):  # label mismatch: data built differently from the run
        js.sample({"trec": {"t1": 0}}, str(data), ["trec"], 1)


def test_run_forces_one_repeat_for_jev(tmp_path, monkeypatch, capsys):
    from sysonebench import cli

    calls = []

    class Fake:
        name, model = "jev", "jev-1.14.0"

        def predict(self, item):
            calls.append(item.id)
            return [0.5, 0.5], False

    monkeypatch.setattr(cli, "make_backend", lambda *a, **k: Fake())
    f = tmp_path / "s.jsonl"
    f.write_text("".join(json.dumps(_item(f"x{k}", "trec").to_dict()) + "\n" for k in range(2)))
    cli.main(["run", "--backend", "jev", "--datasets", str(f), "--out", str(tmp_path / "o.jsonl")])
    assert len(calls) == 2


def test_calibrated_rerun_never_fits_on_sample(tmp_path, capsys):
    import calibrated_rerun as cr
    import compare_subset as cs

    rng = np.random.default_rng(0)
    os1, jev = [], []
    for k in range(200):  # right 80% of the time but underconfident: 0.6 on its pick
        y = int(rng.integers(0, 2))
        pick = y if rng.random() < 0.8 else 1 - y
        probs = [0.6, 0.4] if pick == 0 else [0.4, 0.6]
        os1.append({"item_id": f"i{k}", "dataset": "offensive", "qtype": "noul", "label": y, "backend": "os1",
                    "model": "os1:os1-7b-v2", "run": 0, "probs": probs, "latency_ms": 1.0})
    for k in range(5):
        jev.append({**os1[k], "backend": "jev", "model": "jev-1.14.0", "probs": [0.5, 0.5]})
    (tmp_path / "os1.jsonl").write_text("".join(json.dumps(p) + "\n" for p in os1))
    (tmp_path / "jev.jsonl").write_text("".join(json.dumps(p) + "\n" for p in jev))
    out = tmp_path / "cal.jsonl"
    cr.main(["--preds", str(tmp_path / "os1.jsonl"), "--sample", str(tmp_path / "jev.jsonl"), "--out", str(out)])
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(rows) == 5 and all(r["model"] == "os1:os1-7b-v2+cal" for r in rows)
    assert all(max(r["probs"]) > 0.7 for r in rows)  # sharpened toward the 80% it actually earns
    capsys.readouterr()
    cs.main([str(tmp_path / "jev.jsonl"), str(tmp_path / "os1.jsonl"), str(out), "--reference", "jev:jev-1.14.0"])
    assert "os1:os1-7b-v2+cal" in capsys.readouterr().out
