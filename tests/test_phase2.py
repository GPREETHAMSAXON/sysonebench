import json
import math
from collections import Counter

import numpy as np
import pytest

from os1.label import fit_pooled_temperature, group_by_state, shard
from os1.tasks import FAMILIES, generate, load_pool, split_pool, state_kind
from sysonebench.calibrate import apply_temperature
from sysonebench.schema import Item, Question, write_jsonl


def test_families_valid_and_balanced():
    ids = [f.id for f in FAMILIES]
    assert len(ids) == len(set(ids))
    for f in FAMILIES:
        q = f.question()
        assert q.n_outcomes >= 2
    for kind in ("text", "tool_call", "pair"):
        fams = [f for f in FAMILIES if f.kind == kind]
        assert any(f.heldout for f in fams) and any(not f.heldout for f in fams)
    # every question type appears in training and in the held-out families
    assert {f.qtype for f in FAMILIES if f.heldout} == {"noul", "choice", "score"}
    # yelp must stay an honest held-out test: no sentiment or rating questions
    text = " ".join(f.instructions.lower() + " " + " ".join(f.options).lower() for f in FAMILIES)
    for word in ("positive", "negative", "star", "rating", "sentiment", "review"):
        assert word not in text, word


def _pool_dir(tmp_path):
    d = tmp_path / "pool"
    items = [Item(f"n{i}", "ag_news", f"News article number {i} about markets and things", Question("noul", "q"), 0)
             for i in range(30)]
    items += [Item(f"m{i}", "mnli", {"premise": f"A long premise sentence number {i}.", "hypothesis": "h"},
                   Question("noul", "q"), 0) for i in range(10)]
    items += [Item(f"c{i}", "mcp_train", {"tool_name": "read_file", "parameters": {"p": i}}, Question("noul", "q"), 0)
              for i in range(20)]
    items += [Item(f"p{i}", "msmarco", {"query": f"q{i}", "passage": f"passage {i}"}, Question("noul", "q"), 0)
              for i in range(20)]
    for ds in ("ag_news", "mnli", "mcp_train", "msmarco"):
        write_jsonl(d / f"{ds}.jsonl", [it.to_dict() for it in items if it.dataset == ds])
    write_jsonl(d / "banking77.jsonl", [Item("b", "banking77", "a banking message that must never be used",
                                             Question("noul", "q"), 0).to_dict()])
    return d


def test_pool_kinds_exclusions_and_split(tmp_path):
    pool = load_pool(_pool_dir(tmp_path))
    assert len(pool["text"]) == 40 and len(pool["tool_call"]) == 20 and len(pool["pair"]) == 20
    assert all("banking" not in s for s in pool["text"])
    assert all(isinstance(s, str) for s in pool["text"])  # mnli premises flattened to text
    tr, ho = split_pool(pool)
    for k in pool:
        assert not set(map(repr, tr[k])) & set(map(repr, ho[k]))
        assert len(tr[k]) + len(ho[k]) == len(pool[k])
    assert split_pool(pool)[1] == ho  # stable
    assert state_kind({"query": "a", "passage": "b"}) == "pair" and state_kind(42) is None


def test_generate_train_and_heldout(tmp_path):
    pool = load_pool(_pool_dir(tmp_path))
    train = generate(pool, 30, 4, heldout=False)
    held = generate(pool, 9, 4, heldout=True)
    fam = {f.id: f for f in FAMILIES}
    assert all(not fam[it.meta["family"]].heldout for it in train)
    assert all(fam[it.meta["family"]].heldout for it in held)
    per_state = Counter(it.meta["state_index"] for it in train)
    assert max(per_state.values()) == 4
    for i in per_state:
        fams = [it.meta["family"] for it in train if it.meta["state_index"] == i]
        assert len(fams) == len(set(fams))
        kinds = {fam[f].kind for f in fams}
        assert len(kinds) == 1
    assert {it.meta["kind"] for it in train} == {"text", "tool_call", "pair"}
    assert all(it.meta.get("unlabeled") for it in train)


def test_fit_pooled_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    probs, labels = [], []
    for k in (2, 4, 6):
        true = rng.dirichlet(np.ones(k) * 0.8, size=1500)
        ys = [rng.choice(k, p=p) for p in true]
        sharp = apply_temperature(true, 1 / 3.0)
        probs += sharp.tolist()
        labels += ys
    T = fit_pooled_temperature(probs, labels)
    assert 2.4 < T < 3.7


def test_shard_partitions_by_state():
    items = [Item(f"i{s}-{q}", "d", f"state {s}", Question("noul", f"q{q}"), 0) for s in range(7) for q in range(3)]
    a, b = shard(items, "0/2"), shard(items, "1/2")
    assert len(a) + len(b) == len(items) and not {i.id for i in a} & {i.id for i in b}
    assert all(len(g) == 3 for g in group_by_state(a).values())


def test_soft_target_loss_minimised_at_target():
    torch = pytest.importorskip("torch", exc_type=ImportError)
    from os1.train import decision_loss

    target = [0.7, 0.2, 0.1]
    at_target = decision_loss(torch.log(torch.tensor(target)), 0, 1.0, target)[0]
    too_sure = decision_loss(torch.tensor([10.0, 0.0, 0.0]), 0, 1.0, target)[0]
    uniform = decision_loss(torch.zeros(3), 0, 1.0, target)[0]
    assert float(at_target) < float(too_sure) and float(at_target) < float(uniform)
    # without a target it is the Phase 1 one-hot loss
    assert decision_loss(torch.tensor([10.0, 0.0, 0.0]), 0, 1.0)[3] == 1


def test_label_items_with_engine(tiny_model_dir):
    pytest.importorskip("torch", exc_type=ImportError)
    from os1.engine import DecisionEngine
    from os1.label import label_items
    from sysonebench.backends import HFLocalBackend

    be = HFLocalBackend(tiny_model_dir, device="cpu")
    eng = DecisionEngine(be)
    calls = []
    orig = eng.answer
    eng.answer = lambda st, qs, **kw: calls.append(len(qs)) or orig(st, qs, **kw)
    qs = [Question("noul", "Is it a question?"), Question("choice", "Topic?", ["World", "Sports", "Business"]),
          Question("score", "How formal?", ["low", "mid", "high"])]
    items = [Item(f"s{s}-{j}", "tasks_train", f"STATE text {s}", q, 0, meta={"unlabeled": True, "family": f"f{j}"})
             for s in range(2) for j, q in enumerate(qs)]
    sharp = label_items(eng, items, temperature=1.0, progress=False)
    flat = label_items(eng, items, temperature=10.0, progress=False)
    assert calls == [3, 3, 3, 3]  # one engine call per state, all its questions together
    for it, it_flat in zip(sharp, flat):
        p = it.meta["soft"]
        assert math.isclose(sum(p), 1.0, rel_tol=1e-6) and it.label == int(np.argmax(p))
        assert "unlabeled" not in it.meta and it.meta["family"]
        assert max(it_flat.meta["soft"]) <= max(p) + 1e-9  # higher temperature = flatter
    json.dumps([it.to_dict() for it in sharp])  # serialisable
