"""Exercises the hf backend end to end with a tiny random model built offline."""

import math

import pytest

torch = pytest.importorskip("torch", exc_type=ImportError)
transformers = pytest.importorskip("transformers", exc_type=ImportError)
tokenizers = pytest.importorskip("tokenizers", exc_type=ImportError)

from sysonebench.backends import HFLocalBackend  # noqa: E402
from sysonebench.schema import Item, Question  # noqa: E402


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    d = tmp_path_factory.mktemp("tiny")
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    corpus = ["STATE QUESTION Answer Yes No World Sports Business options levels lowest highest " * 5]
    tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=300, special_tokens=["<unk>", "<pad>", "<eos>"],
                                                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
    fast.save_pretrained(d)
    cfg = transformers.GPT2Config(vocab_size=len(fast), n_positions=2048, n_embd=32, n_layer=2, n_head=2)
    torch.manual_seed(0)
    transformers.GPT2LMHeadModel(cfg).save_pretrained(d)
    return str(d)


def test_hf_backend_any_number_of_options(tiny_model_dir):
    be = HFLocalBackend(tiny_model_dir, device="cpu", batch_size=7)
    opts = [f"intent number {i}" for i in range(40)]  # more than the 26-letter limit
    probs, approx = be.predict(Item("x", "d", "some text", Question("choice", "Which?", opts), 3))
    assert len(probs) == 40 and not approx
    assert math.isclose(sum(probs), 1.0, rel_tol=1e-6)


def test_hf_backend_batching_is_consistent(tiny_model_dir):
    item = Item("x", "d", {"a": 1}, Question("score", "How?", ["low", "mid", "high"]), 0)
    p1, _ = HFLocalBackend(tiny_model_dir, device="cpu", batch_size=1).predict(item)
    p3, _ = HFLocalBackend(tiny_model_dir, device="cpu", batch_size=3).predict(item)
    assert all(math.isclose(a, b, abs_tol=1e-5) for a, b in zip(p1, p3))


def test_prefix_cache_matches_full_recompute(tiny_model_dir):
    # Options of very different token lengths, including single-token ones.
    opts = ["Yes", "No", "World", "intent number 12", "a much longer option about Sports and Business"]
    item = Item("x", "d", {"k": "STATE text"}, Question("choice", "Which?", opts), 0)
    cached, _ = HFLocalBackend(tiny_model_dir, device="cpu", batch_size=2, prefix_cache=True).predict(item)
    full, _ = HFLocalBackend(tiny_model_dir, device="cpu", batch_size=2, prefix_cache=False).predict(item)
    assert all(math.isclose(a, b, abs_tol=1e-5) for a, b in zip(cached, full)), (cached, full)


def test_cpu_defaults_to_float32(tiny_model_dir):
    be = HFLocalBackend(tiny_model_dir, device="cpu")
    assert next(be.lm.parameters()).dtype == torch.float32


def test_hf_backend_noul(tiny_model_dir):
    probs, _ = HFLocalBackend(tiny_model_dir, device="cpu").predict(Item("n", "d", "s", Question("noul", "urgent?"), 1))
    assert len(probs) == 2