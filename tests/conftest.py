import pytest


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory):
    """A tiny random GPT-2 + BPE tokenizer built offline, for exercising the hf/guardrail backends."""
    transformers = pytest.importorskip("transformers", exc_type=ImportError)
    torch = pytest.importorskip("torch", exc_type=ImportError)
    pytest.importorskip("tokenizers", exc_type=ImportError)
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    d = tmp_path_factory.mktemp("tiny")
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    corpus = ["STATE QUESTION Answer Yes No World Sports Business options levels lowest highest label safe "
              "path_traversal credential_exfil injection tool_poisoning confused_deputy " * 5]
    tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=300, special_tokens=["<unk>", "<pad>", "<eos>"],
                                                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
    fast.save_pretrained(d)
    cfg = transformers.GPT2Config(vocab_size=len(fast), n_positions=2048, n_embd=32, n_layer=2, n_head=2)
    torch.manual_seed(0)
    transformers.GPT2LMHeadModel(cfg).save_pretrained(d)
    return str(d)


@pytest.fixture(scope="session")
def tiny_qwen_dir(tmp_path_factory, tiny_model_dir):
    """Tiny random Qwen2-architecture model (rotary positions, grouped KV heads) sharing the tiny tokenizer.
    OS1 runs on Qwen, whose position handling differs from GPT-2's learned positions."""
    transformers = pytest.importorskip("transformers", exc_type=ImportError)
    torch = pytest.importorskip("torch", exc_type=ImportError)
    import shutil

    d = tmp_path_factory.mktemp("tinyqwen")
    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = f"{tiny_model_dir}/{f}"
        try:
            shutil.copy(src, d / f)
        except FileNotFoundError:
            pass
    tok = transformers.AutoTokenizer.from_pretrained(tiny_model_dir)
    cfg = transformers.Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                                   tie_word_embeddings=True)
    torch.manual_seed(0)
    transformers.Qwen2ForCausalLM(cfg).save_pretrained(d)
    return str(d)
