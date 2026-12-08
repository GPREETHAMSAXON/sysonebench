import json

import numpy as np

from os1.label import (fit_temperatures_by_type, main, resolve_temperature, retemper_items, soften, unsoften)
from sysonebench.calibrate import apply_temperature
from sysonebench.schema import Item, Question, load_items, write_jsonl

TEMPS = {"temperature": 5.83, "by_type": {"noul": 2.0, "choice": 3.0}}


def test_unsoften_inverts_the_stored_temperature():
    raw = np.array([0.7, 0.2, 0.06, 0.04])
    soft = apply_temperature(raw[None], 5.83)[0]
    assert np.allclose(unsoften(soft.tolist(), 5.83), raw, atol=1e-9)


def test_resolve_falls_back_from_score_to_choice_to_pooled():
    assert resolve_temperature("noul", TEMPS) == 2.0
    assert resolve_temperature("score", TEMPS) == 3.0
    assert resolve_temperature("score", {"temperature": 5.83, "by_type": {"noul": 2.0}}) == 5.83


def test_score_targets_are_sharper_than_pooled():
    raw = [0.05, 0.15, 0.6, 0.15, 0.05]
    pooled = apply_temperature(np.array([raw]), 5.83)[0]
    new = soften(raw, "score", TEMPS, score_mix=0.5)
    assert abs(sum(new) - 1) < 1e-9
    assert int(np.argmax(new)) == 2
    assert max(new) > 0.5 + 0.5 * max(pooled) - 1e-9 > max(pooled)


def test_fit_by_type_recovers_different_temperatures():
    rng = np.random.default_rng(0)
    probs, labels, qtypes = [], [], []
    for qt, T_true, k in (("noul", 1.0, 2), ("choice", 4.0, 4)):
        for _ in range(400):
            logits = rng.normal(0, 3, k)
            true_p = np.exp(logits / T_true) / np.exp(logits / T_true).sum()
            labels.append(int(rng.choice(k, p=true_p)))
            probs.append((np.exp(logits) / np.exp(logits).sum()).tolist())
            qtypes.append(qt)
    t = fit_temperatures_by_type(probs, labels, qtypes)
    assert 0.6 < t["noul"] < 1.6 and 2.5 < t["choice"] < 6.5


def _item(i, qt, soft, T=5.83):
    opts = None if qt == "noul" else ["a", "b", "c", "d", "e"][: len(soft)]
    return Item(f"x{i}", "tasks_train", "some text", Question(qt, "q?", opts), int(np.argmax(soft)), "text",
                {"family": "f", "soft": soft, "teacher_T": T})


def test_retemper_keeps_top_answer_and_records_provenance(tmp_path):
    raw = np.array([0.05, 0.1, 0.7, 0.1, 0.05])
    soft = apply_temperature(raw[None], 5.83)[0].tolist()
    items = [_item(0, "score", soft), _item(1, "noul", apply_temperature(np.array([[0.2, 0.8]]), 5.83)[0].tolist()),
             Item("g", "boolq", "t", Question("noul", "q?"), 1, "x", {})]
    out, stats = retemper_items(items, TEMPS)
    assert stats["retempered"] == 2 and stats["unchanged"] == 1
    assert out[0].label == 2 and out[0].meta["soft_from_T"] == 5.83 and out[0].meta["teacher_T"] == 3.0
    assert max(out[0].meta["soft"]) > max(soft)
    assert out[2].meta == {}
    # CLI round trip
    inp, tf, dst = tmp_path / "in.jsonl", tmp_path / "T.json", tmp_path / "out.jsonl"
    write_jsonl(inp, (it.to_dict() for it in items))
    tf.write_text(json.dumps(TEMPS))
    main(["retemper", "--inp", str(inp), "--out", str(dst), "--temperature-file", str(tf)])
    assert [it.label for it in load_items(dst)] == [2, 1, 1]
