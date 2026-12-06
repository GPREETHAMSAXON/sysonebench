"""Phase 4: per-answer act rules (separate error budgets, e.g. for blocking and allowing)."""

import json

import numpy as np
import pytest

from os1.calibration import (
    CalibrationSet,
    answer_names,
    fit_calibration_set,
    heldout_per_answer,
    load_policy,
    per_answer_thresholds,
    to_markdown,
)
from sysonebench.schema import Item, Prediction, Question, write_jsonl

Q = Question("noul", "Is this tool call unsafe?")


def _guardrail(n=3000, seed=0):
    """Calibrated yes/no scores where 'no' (allow) answers are less reliable than 'yes' (block)."""
    rng = np.random.default_rng(seed)
    p_yes = np.concatenate([rng.beta(8, 1.2, n // 2), rng.beta(1, 8, n - n // 2)])
    labels = (rng.random(n) < p_yes).astype(int)
    return np.stack([1 - p_yes, p_yes], axis=1), labels


def _files(tmp_path, probs, labels, dataset="mcp_val_unsafe"):
    write_jsonl(tmp_path / "data" / f"{dataset}.jsonl",
                [Item(f"m-{i}", dataset, f"call {i}", Q, int(y)).to_dict() for i, y in enumerate(labels)])
    write_jsonl(tmp_path / "p.jsonl", [Prediction(f"m-{i}", dataset, "noul", int(y), "os1", "os1:os1-3b", 0,
                                                  p.tolist(), 5.0).to_dict()
                                       for i, (p, y) in enumerate(zip(probs, labels))])


def test_answer_names():
    assert answer_names(Q) == ["no", "yes"]
    assert answer_names({"type": "choice", "options": ["a", "b"]}) == ["a", "b"]


def test_each_answer_keeps_its_own_budget_on_new_data():
    probs, labels = _guardrail(seed=0)
    rules = per_answer_thresholds(probs, labels, [0.05, 0.2])  # strict on allow, loose on block
    for a, (thr, cov, err, n) in enumerate(rules):
        assert thr is not None and n > 0 and err <= [0.05, 0.2][a]
    # a large fresh sample from the same source: acted errors stay inside each budget
    tp, tl = _guardrail(n=20000, seed=1)
    pred, conf = tp.argmax(axis=1), tp.max(axis=1)
    for a, (thr, _, _, _) in enumerate(rules):
        act = (pred == a) & (conf >= thr)
        assert act.sum() > 100
        assert (tl[act] != a).mean() <= [0.05, 0.2][a] + 0.01
    # a strict allow budget acts on fewer "no" answers than a loose one
    loose = per_answer_thresholds(probs, labels, [0.2, 0.2])
    assert rules[0][1] < loose[0][1]


def test_zero_budget_means_never_auto_act(tmp_path):
    probs, labels = _guardrail()
    _files(tmp_path, probs, labels)
    (tmp_path / "pol.json").write_text(json.dumps({"questions": {"mcp_val_unsafe": {"no": 0, "yes": 0.1}}}))
    cs = fit_calibration_set([tmp_path / "p.jsonl"], tmp_path / "data", alpha=0.1,
                             policy=load_policy(tmp_path / "pol.json"))
    rules = cs.lookup(Q).answer_rules
    assert [r["answer"] for r in rules] == ["no", "yes"]
    assert rules[0]["threshold"] is None and rules[1]["threshold"] is not None
    assert cs.apply(Q, [0.999, 0.001])[2] is False   # confident "allow" still escalates
    assert cs.apply(Q, [0.001, 0.999])[2] is True     # confident "block" acts


def test_policy_round_trip_markdown_and_errors(tmp_path):
    probs, labels = _guardrail()
    _files(tmp_path, probs, labels)
    pol = {"default_alpha": 0.1, "questions": {"mcp_val_unsafe": {"no": 0.02}}}
    cs = fit_calibration_set([tmp_path / "p.jsonl"], tmp_path / "data", alpha=0.3, policy=pol)
    rules = cs.lookup(Q).answer_rules
    assert [r["alpha"] for r in rules] == [0.02, 0.1]  # unnamed answers take the policy default
    assert all(0 <= r["heldout_coverage"] <= 1 for r in rules)
    cs.save(tmp_path / "c.json")
    assert json.dumps(CalibrationSet.load(tmp_path / "c.json").lookup(Q).answer_rules) == json.dumps(rules)
    assert "Per-answer act rules" in to_markdown(cs) and "| mcp_val_unsafe | no | 0.020 |" in to_markdown(cs)

    with pytest.raises(ValueError, match="unknown answers"):
        fit_calibration_set([tmp_path / "p.jsonl"], tmp_path / "data",
                            policy={"questions": {"mcp_val_unsafe": {"allow": 0.02}}})

    # questions the policy does not name keep the single threshold, unless --per-answer
    plain = fit_calibration_set([tmp_path / "p.jsonl"], tmp_path / "data", policy={"questions": {}})
    assert plain.lookup(Q).answer_rules == []
    every = fit_calibration_set([tmp_path / "p.jsonl"], tmp_path / "data", alpha=0.1, per_answer=True)
    assert [r["alpha"] for r in every.lookup(Q).answer_rules] == [0.1, 0.1]


def test_old_calibration_files_still_load(tmp_path):
    probs, labels = _guardrail()
    _files(tmp_path, probs, labels)
    cs = fit_calibration_set([tmp_path / "p.jsonl"], tmp_path / "data", alpha=0.1)
    cs.save(tmp_path / "c.json")
    data = json.loads((tmp_path / "c.json").read_text())
    for e in data["entries"].values():
        del e["answer_rules"]  # a Phase 3 file
    (tmp_path / "old.json").write_text(json.dumps(data))
    old = CalibrationSet.load(tmp_path / "old.json")
    assert old.lookup(Q).answer_rules == [] and old.apply(Q, [0.01, 0.99])[2] in (True, False)


def test_heldout_per_answer_shape():
    probs, labels = _guardrail(n=800)
    out = heldout_per_answer(probs, labels, [0.05, 0.2])
    assert len(out) == 2 and all(0 <= c <= 1 for c, _ in out)


def test_cli_policy_flag(tmp_path, capsys):
    from sysonebench.cli import main

    probs, labels = _guardrail()
    _files(tmp_path, probs, labels)
    (tmp_path / "pol.json").write_text(json.dumps({"questions": {"mcp_val_unsafe": {"yes": 0.2, "no": 0.02}}}))
    main(["fit-calibration", str(tmp_path / "p.jsonl"), "--data", str(tmp_path / "data"), "--alpha", "0.1",
          "--policy", str(tmp_path / "pol.json"), "--out", str(tmp_path / "out.json")])
    assert "Per-answer act rules" in capsys.readouterr().out
    assert CalibrationSet.load(tmp_path / "out.json").lookup(Q).answer_rules
