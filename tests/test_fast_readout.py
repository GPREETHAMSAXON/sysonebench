"""OS1 fast readout: single-token answers (letters) train, load and run in one engine pass."""
import json
import math

import pytest

pytest.importorskip("torch", exc_type=ImportError)
pytest.importorskip("peft", exc_type=ImportError)

from os1.engine import DecisionEngine  # noqa: E402
from os1.train import TrainConfig, train  # noqa: E402
from sysonebench.backends import HFLocalBackend, OS1Backend  # noqa: E402
from sysonebench.prompts import readout_prompt  # noqa: E402
from sysonebench.schema import Item, Question, write_jsonl  # noqa: E402
from test_engine import QUESTIONS, STATE  # noqa: E402
from test_os1 import _toy_data, toy_model_dir  # noqa: E402,F401


def test_readout_prompt_letters_up_to_26_options():
    small = Item("a", "d", "s", Question("choice", "Which?", ["x", "y", "z"]), 0)
    big = Item("b", "d", "s", Question("choice", "Which?", [f"o{i}" for i in range(30)]), 0)
    yn = Item("c", "d", "s", Question("noul", "Ok?"), 1)
    assert readout_prompt(small, "letters")[1] == ["A", "B", "C"]
    assert readout_prompt(big, "letters")[1][0] == "o0"  # too many for letters: option text
    assert readout_prompt(yn, "letters")[1] == ["No", "Yes"]
    assert readout_prompt(small)[1] == ["x", "y", "z"]


def test_engine_letters_matches_predict_and_needs_no_option_pass(tiny_model_dir, monkeypatch):
    be = HFLocalBackend(tiny_model_dir, device="cpu", batch_size=7)
    be.readout = "letters"
    calls = []
    real = be.lm.forward
    monkeypatch.setattr(be.lm, "forward", lambda *a, **k: calls.append(1) or real(*a, **k))
    qs = {k: v for k, v in QUESTIONS.items() if k != "many"}
    res = DecisionEngine(be).answer(STATE, qs)
    assert len(calls) == 2  # shared state + all questions' own tokens; no option continuations
    for qid, q in qs.items():
        alone, _ = be.predict(Item(qid, "d", STATE, q, 0))
        assert all(math.isclose(a, b, abs_tol=1e-4) for a, b in zip(res.probs[qid], alone)), qid


def test_mixed_readout_training_writes_and_loads_letters(toy_model_dir, tmp_path):  # noqa: F811
    _toy_data(tmp_path)
    cfg = TrainConfig(base=toy_model_dir, data=str(tmp_path / "data"), datasets=["toy", "toy2"],
                      out=str(tmp_path / "run"), max_per_dataset=0, epochs=16, lr=1e-2, accum=2,
                      log_every=12, save_every=0, device="cpu", lora_r=8, lora_alpha=16, lora_dropout=0.0,
                      readout="mixed", letters_frac=1.0)
    hist = train(cfg)
    assert hist[-1]["loss"] < hist[0]["loss"] * 0.5, hist
    assert json.loads((tmp_path / "run" / "adapter" / "os1.json").read_text()) == {"readout": "letters"}
    be = OS1Backend(toy_model_dir, adapter=str(tmp_path / "run" / "adapter"), device="cpu")
    assert be.readout == "letters"
    probs, _ = be.predict(Item("e", "toy", "STATE Sports 9", Question("choice", "Topic?", ["World", "Sports", "Business"]), 1))
    assert probs.index(max(probs)) == 1
