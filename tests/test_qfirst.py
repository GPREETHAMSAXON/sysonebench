"""Questions-first readout: the question block is encoded once and cached; each call encodes only the
state plus one short row per question."""
import json
import math

import pytest

pytest.importorskip("torch", exc_type=ImportError)
pytest.importorskip("peft", exc_type=ImportError)

import torch  # noqa: E402

from os1.engine import DecisionEngine  # noqa: E402
from os1.train import TrainConfig, train  # noqa: E402
from sysonebench.backends import HFLocalBackend, OS1Backend  # noqa: E402
from sysonebench.prompts import qfirst_answer_ids, qfirst_block, qfirst_parts  # noqa: E402
from sysonebench.schema import Item, Question  # noqa: E402
from test_engine import QUESTIONS, STATE  # noqa: E402
from test_os1 import _toy_data, toy_model_dir  # noqa: E402,F401

FIT = {k: v for k, v in QUESTIONS.items() if k != "many"}


def _reference(be, qs, state):
    """Each question's answer distribution from one plain pass over its whole prompt, no cache."""
    pre, st, sufs = qfirst_parts(be.tok, list(qs.values()), state)
    out = {}
    with torch.inference_mode():
        for (qid, q), sfx in zip(qs.items(), sufs):
            logits = be.lm(input_ids=torch.tensor([pre + st + sfx])).logits[0, -1].float()
            lp = torch.log_softmax(logits, dim=-1)
            sc = [float(lp[t]) for t in qfirst_answer_ids(be.tok, q)]
            z = [math.exp(x - max(sc)) for x in sc]
            out[qid] = [x / sum(z) for x in z]
    return out


def test_block_lists_every_question_with_letters():
    block = qfirst_block(list(FIT.values()))
    assert "Q1: Is this tool call unsafe?" in block and "Answer: Yes or No" in block
    assert "Q2: Which topic?" in block and "A. World  B. Sports  C. Business" in block
    assert "Levels (lowest to highest): A. low" in block and block.endswith("STATE:\n")


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("which", ["tiny_model_dir", "tiny_qwen_dir"])
def test_cached_block_matches_plain_passes_and_is_reused(which, packed, request):
    be = HFLocalBackend(request.getfixturevalue(which), device="cpu")
    be.readout = "qfirst"
    eng = DecisionEngine(be, qfirst_packed=packed)
    first = eng.answer(STATE, FIT)
    second = eng.answer({"tool_name": "x", "parameters": {}}, FIT)
    third = eng.answer(STATE, FIT)
    assert first.extra["qcache_hit"] is False and second.extra["qcache_hit"] and third.extra["qcache_hit"]
    ref = _reference(be, FIT, STATE)
    for qid in FIT:
        assert all(math.isclose(a, b, abs_tol=1e-4) for a, b in zip(first.probs[qid], ref[qid])), qid
        assert first.probs[qid] == pytest.approx(third.probs[qid], abs=1e-6)  # the cached block was not altered
    if packed and which == "tiny_qwen_dir":
        assert third.extra["packed"] is True  # Qwen takes the one-pass path


def test_many_option_questions_fall_back_to_option_text(tiny_model_dir):
    be = HFLocalBackend(tiny_model_dir, device="cpu")
    be.readout = "qfirst"
    res = DecisionEngine(be).answer(STATE, QUESTIONS)
    assert res.extra["qfirst"] == 3 and len(res.probs["many"]) == 30
    alone, _ = be.predict(Item("m", "d", STATE, QUESTIONS["many"], 0))
    assert res.probs["many"] == pytest.approx(alone, abs=1e-4)


def test_qfirst_training_writes_and_loads(toy_model_dir, tmp_path):  # noqa: F811
    _toy_data(tmp_path)
    cfg = TrainConfig(base=toy_model_dir, data=str(tmp_path / "data"), datasets=["toy", "toy2"],
                      out=str(tmp_path / "run"), max_per_dataset=0, epochs=16, lr=1e-2, accum=2,
                      log_every=12, save_every=0, device="cpu", lora_r=8, lora_alpha=16, lora_dropout=0.0,
                      readout="qfirst", letters_frac=1.0, qfirst_max_questions=4)
    hist = train(cfg)
    assert hist[-1]["loss"] < hist[0]["loss"] * 0.7 and hist[-1]["acc"] == 1.0, hist
    assert json.loads((tmp_path / "run" / "adapter" / "os1.json").read_text()) == {"readout": "qfirst"}
    be = OS1Backend(toy_model_dir, adapter=str(tmp_path / "run" / "adapter"), device="cpu")
    assert be.readout == "qfirst"
    q = Question("choice", "Topic?", ["World", "Sports", "Business"])
    probs, _ = be.predict(Item("e", "toy", "STATE Sports 9", q, 1))
    assert len(probs) == 3 and abs(sum(probs) - 1) < 1e-6


def test_keep_mixes_own_answers_with_gold_and_skips_big_questions(tiny_qwen_dir):
    from os1.label import keep_items

    be = HFLocalBackend(tiny_qwen_dir, device="cpu")
    be.readout = "letters"
    items = [Item("a", "d", STATE, FIT["topic"], 2), Item("b", "d", "other text", FIT["unsafe"], 0),
             Item("c", "d", STATE, QUESTIONS["many"], 5)]
    out, stats = keep_items(DecisionEngine(be), items, mix=0.5, max_options=26, progress=False)
    assert stats["labelled"] == 2 and stats["unchanged"] == 1
    assert [it.label for it in out] == [2, 0, 5]  # gold labels stay
    own, _ = be.predict(items[0])
    soft = out[0].meta["soft"]
    assert sum(soft) == pytest.approx(1.0) and soft[2] == pytest.approx(0.5 + 0.5 * own[2], abs=1e-5)
    assert "soft" not in out[2].meta


def test_hard_items_are_the_wrong_or_unsure_ones_with_gold_labels(tiny_qwen_dir):
    from os1.label import hard_items

    be = HFLocalBackend(tiny_qwen_dir, device="cpu")
    be.readout = "letters"
    items = [Item(f"i{k}", "d", f"text {k}", FIT["topic"], k % 3) for k in range(6)]
    eng = DecisionEngine(be)
    hard, st = hard_items(eng, items, unsure_below=0.99, progress=False)  # an untrained model is unsure of all
    assert st["checked"] == 6 and len(hard) == 6 and st["wrong"] + st["unsure"] == 6
    assert [h.label for h in hard] == [it.label for it in items] and all(h.dataset == "d_hard" for h in hard)
    none, _ = hard_items(eng, items, unsure_below=0.0, progress=False)
    assert len(none) == st["wrong"]  # with no unsure bar only the wrong ones remain
