import math
import random

import pytest

torch = pytest.importorskip("torch", exc_type=ImportError)
pytest.importorskip("peft", exc_type=ImportError)

from os1.train import TrainConfig, decision_loss, option_scores, sample_options, train  # noqa: E402
from sysonebench.backends import HFLocalBackend, OS1Backend, chat_prefix_ids  # noqa: E402
from sysonebench.prompts import text_prompt  # noqa: E402
from sysonebench.schema import Item, Question, write_jsonl  # noqa: E402


def test_sample_options_small_and_large():
    rng = random.Random(0)
    idxs, pos = sample_options(4, 2, 8, rng)
    assert idxs == [0, 1, 2, 3] and pos == 2
    for gold in (0, 76):
        idxs, pos = sample_options(77, gold, 8, rng)
        assert len(idxs) == 8 == len(set(idxs)) and idxs[pos] == gold


def test_decision_loss_values():
    scores = torch.tensor([0.0, 0.0])
    loss, ce, brier, correct = decision_loss(scores, 0, 1.0)
    assert math.isclose(ce, math.log(2), rel_tol=1e-6)
    assert math.isclose(brier, 0.5, rel_tol=1e-6)        # (0.5-1)^2 + 0.5^2
    sure = decision_loss(torch.tensor([20.0, 0.0]), 0, 1.0)
    assert sure[1] < 1e-6 and sure[2] < 1e-12 and sure[3] == 1


def test_option_scores_match_eval_backend(tiny_model_dir):
    be = HFLocalBackend(tiny_model_dir, device="cpu", batch_size=3)
    item = Item("x", "d", {"k": "text"}, Question("choice", "Which?", ["Yes", "World Sports", "a longer option text"]), 0)
    prompt, answers = text_prompt(item)
    prefix = chat_prefix_ids(be.tok, prompt)
    conts = [be.tok(a, add_special_tokens=False)["input_ids"] for a in answers]
    want = be._scores_cached(prefix, conts)
    with torch.no_grad():
        got = option_scores(be.lm, prefix, conts, "cpu", be._pad_id()).tolist()
    assert all(math.isclose(a, b, abs_tol=1e-4) for a, b in zip(got, want)), (got, want)


@pytest.fixture(scope="module")
def toy_model_dir(tmp_path_factory):
    """Own tiny model for the training test: the shared fixture's random init starts confidently
    wrong (CE ~2.4) and a 2-layer random net then learns the mixed toy task unreliably."""
    transformers = pytest.importorskip("transformers", exc_type=ImportError)
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    d = tmp_path_factory.mktemp("toy")
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.train_from_iterator(["STATE QUESTION Answer Yes No World Sports Business options label " * 5],
                            trainers.BpeTrainer(vocab_size=300, special_tokens=["<unk>", "<pad>", "<eos>"],
                                                initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
    fast.save_pretrained(d)
    torch.manual_seed(0)
    transformers.GPT2LMHeadModel(transformers.GPT2Config(vocab_size=len(fast), n_positions=2048, n_embd=64,
                                                         n_layer=2, n_head=2)).save_pretrained(d)
    return str(d)


def _toy_data(tmp_path):
    items = []
    for i in range(6):
        items.append(Item(f"t-{i}", "toy", f"STATE Sports {i}", Question("choice", "Topic?", ["World", "Sports", "Business"]), 1))
        items.append(Item(f"n-{i}", "toy2", f"STATE label {i}", Question("noul", "Is it a label?"), 1))
    write_jsonl(tmp_path / "data" / "toy.jsonl", [it.to_dict() for it in items if it.dataset == "toy"])
    write_jsonl(tmp_path / "data" / "toy2.jsonl", [it.to_dict() for it in items if it.dataset == "toy2"])


def test_training_lowers_loss_and_adapter_loads(toy_model_dir, tmp_path):
    _toy_data(tmp_path)
    cfg = TrainConfig(base=toy_model_dir, data=str(tmp_path / "data"), datasets=["toy", "toy2"],
                      out=str(tmp_path / "run"), max_per_dataset=0, epochs=12, lr=1e-2, accum=2,
                      log_every=12, save_every=0, device="cpu", lora_r=8, lora_alpha=16, lora_dropout=0.0)
    hist = train(cfg)
    assert hist[-1]["loss"] < hist[0]["loss"] * 0.5, hist
    assert hist[-1]["acc"] == 1.0
    assert (tmp_path / "run" / "adapter" / "adapter_config.json").exists()

    be = OS1Backend(toy_model_dir, adapter=str(tmp_path / "run" / "adapter"), device="cpu")
    assert be.model == "os1:run"
    probs, _ = be.predict(Item("e", "toy", "STATE Sports 9", Question("choice", "Topic?", ["World", "Sports", "Business"]), 1))
    assert len(probs) == 3 and probs.index(max(probs)) == 1  # learned the toy rule


def test_os1_backend_requires_adapter(tiny_model_dir):
    with pytest.raises(ValueError):
        OS1Backend(tiny_model_dir, device="cpu")


def test_training_with_soft_labels_moves_toward_target(toy_model_dir, tmp_path):
    q = Question("choice", "Topic?", ["World", "Sports", "Business"])
    soft = [0.15, 0.7, 0.15]
    items = [Item(f"s-{i}", "softtoy", f"STATE Sports {i}", q, 1, meta={"soft": soft}) for i in range(8)]
    write_jsonl(tmp_path / "data" / "softtoy.jsonl", [it.to_dict() for it in items])
    cfg = TrainConfig(base=toy_model_dir, data=str(tmp_path / "data"), datasets=["softtoy"], out=str(tmp_path / "run"),
                      max_per_dataset=0, epochs=10, lr=1e-2, accum=2, log_every=16, save_every=0, device="cpu",
                      lora_r=8, lora_alpha=16, lora_dropout=0.0)
    train(cfg)
    be = OS1Backend(toy_model_dir, adapter=str(tmp_path / "run" / "adapter"), device="cpu")
    p, _ = be.predict(Item("e", "softtoy", "STATE Sports 99", q, 1))
    assert p.index(max(p)) == 1
    assert 0.45 < p[1] < 0.9  # learned the soft target (~0.7), not a one-hot certainty


def test_training_survives_out_of_memory_items(toy_model_dir, tmp_path, monkeypatch):
    import json as _json

    import os1.train as T

    _toy_data(tmp_path)
    real = T.option_scores
    calls = {"n": 0}
    OOM = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)

    def flaky(*a, **kw):
        calls["n"] += 1
        if calls["n"] in (3, 7):
            raise OOM("simulated CUDA out of memory")
        return real(*a, **kw)

    monkeypatch.setattr(T, "option_scores", flaky)
    cfg = TrainConfig(base=toy_model_dir, data=str(tmp_path / "data"), datasets=["toy", "toy2"], out=str(tmp_path / "run"),
                      max_per_dataset=0, epochs=2, lr=1e-2, accum=2, log_every=6, save_every=0, device="cpu",
                      lora_r=8, lora_alpha=16, lora_dropout=0.0, retry_oom=False)  # retries: test_phase3
    T.train(cfg)
    h = _json.loads((tmp_path / "run" / "history.json").read_text())
    assert h["skipped_out_of_memory"] == 2
    assert (tmp_path / "run" / "adapter" / "adapter_config.json").exists()
