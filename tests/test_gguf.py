"""GGUF / llama.cpp CPU backend: export an adapter, then check it scores exactly like the HF path.

Needs llama-cpp-python and a llama.cpp checkout (set LLAMA_CPP_DIR); skipped otherwise.
The tiny test tokenizer is not one llama.cpp's converter knows, so the test converter
patches its pre-tokenizer check; real Qwen models convert without that.
"""

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import export_gguf  # noqa: E402

LLAMA = os.environ.get("LLAMA_CPP_DIR")
needs_llama = pytest.mark.skipif(not LLAMA or not Path(LLAMA, "convert_hf_to_gguf.py").is_file(),
                                 reason="set LLAMA_CPP_DIR to a llama.cpp checkout")

PATCHED = '''import os, runpy, sys
d = os.environ["LLAMA_CPP_DIR"]
sys.path.insert(0, d)
import conversion.base as base
for n in dir(base):
    c = getattr(base, n)
    if isinstance(c, type) and "get_vocab_base_pre" in vars(c):
        c.get_vocab_base_pre = lambda self, tokenizer: "default"
sys.argv = [d + "/convert_hf_to_gguf.py", *sys.argv[1:]]
runpy.run_path(d + "/convert_hf_to_gguf.py", run_name="__main__")
'''


def test_export_needs_tools(tmp_path):
    with pytest.raises(FileNotFoundError, match="llama-cpp"):
        export_gguf.export("b", "a", tmp_path, llama_cpp=str(tmp_path / "nope"))
    with pytest.raises(FileNotFoundError, match="quantize-bin"):
        export_gguf.export("b", "a", tmp_path, converter="x.py", quantize="Q4_K_M")


@pytest.fixture(scope="module")
def exported(tiny_qwen_dir, tmp_path_factory):
    pytest.importorskip("llama_cpp", exc_type=ImportError)
    pytest.importorskip("peft", exc_type=ImportError)
    if not LLAMA or not Path(LLAMA, "convert_hf_to_gguf.py").is_file():
        pytest.skip("set LLAMA_CPP_DIR to a llama.cpp checkout")
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    d = tmp_path_factory.mktemp("gguf")
    lm = AutoModelForCausalLM.from_pretrained(tiny_qwen_dir)
    peft_lm = get_peft_model(lm, LoraConfig(r=4, lora_alpha=8, target_modules="all-linear", task_type="CAUSAL_LM"))
    torch.manual_seed(1)
    for n, p in peft_lm.named_parameters():
        if "lora_B" in n:  # non-zero B, so the merge actually changes the model
            torch.nn.init.normal_(p, std=0.5)
    peft_lm.save_pretrained(d / "adapter")
    conv = d / "conv.py"
    conv.write_text(PATCHED)
    cal = d / "cal.json"
    cal.write_text('{"model": "m", "entries": {}}')
    final = export_gguf.export(tiny_qwen_dir, str(d / "adapter"), d / "out", outtype="f32", converter=str(conv),
                               calibration=str(cal), name="tiny", merge_dtype="float32")
    return tiny_qwen_dir, d / "adapter", final


@needs_llama
def test_export_layout(exported):
    _, _, final = exported
    assert final.name == "tiny-f32.gguf" and final.stat().st_size > 0
    assert (final.parent / "tokenizer_config.json").exists() and (final.parent / "calibration.json").exists()


@needs_llama
def test_gguf_matches_hf_adapter_scores(exported):
    from sysonebench.backends import GGUFBackend, OS1Backend
    from sysonebench.schema import Item, Question

    base, adapter, final = exported
    g = GGUFBackend(str(final))  # tokenizer found next to the .gguf
    h = OS1Backend(base, adapter=str(adapter), device="cpu")
    assert g.model == "gguf:tiny-f32"
    qs = [Question("choice", "Which topic?", ["World", "Sports", "Business"]), Question("noul", "Is it Yes?"),
          Question("score", "How?", ["low", "mid", "high"])]
    for state in ({"text": "STATE World news"}, "Sports options levels"):
        for q in qs:
            it = Item("i", "d", state, q, 0)
            a, b = g.predict(it)[0], h.predict(it)[0]
            assert max(abs(x - y) for x, y in zip(a, b)) < 2e-3, (q.type, a, b)


@needs_llama
def test_engine_and_server_on_gguf(exported):
    from fastapi.testclient import TestClient

    from os1.client import OS1, Choice, YesNo
    from os1.engine import DecisionEngine
    from os1.server import create_app
    from sysonebench.schema import Question

    _, _, final = exported
    eng = DecisionEngine.load("gguf", str(final))
    qs = {"a": Question("noul", "Is it Yes?"), "b": Question("choice", "Which?", ["World", "Sports"])}
    first = eng.answer("STATE World", qs)
    again = eng.answer("STATE World", qs)  # cached prefix must not change the answer
    for q in qs:
        assert first.probs[q] == pytest.approx(again.probs[q], abs=1e-6)
    solo = eng.answer("STATE World", {"b": qs["b"]})
    assert solo.probs["b"] == pytest.approx(first.probs["b"], abs=1e-4)
    d = OS1(http_client=TestClient(create_app(eng))).decide("STATE World", {"y": YesNo("Is it Yes?"),
                                                                         "c": Choice("Which?", ["World", "Sports"])})
    assert d.model == "gguf:tiny-f32" and d["c"].answer in ("World", "Sports")
