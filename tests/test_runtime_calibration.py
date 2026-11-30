import numpy as np
import pytest

from os1.calibration import (
    CalibrationSet,
    Calibrator,
    conformal_threshold,
    fit_calibration_set,
    fit_calibrator,
    question_key,
    to_markdown,
)
from sysonebench.calibrate import _softmax
from sysonebench.schema import Item, Prediction, Question, write_jsonl


def _biased(n=2000, k=4, seed=0):
    rng = np.random.default_rng(seed)
    true = rng.dirichlet(np.ones(k) * 0.7, size=n)
    labels = np.array([rng.choice(k, p=p) for p in true])
    z = np.log(true) * 3.0
    z[:, 0] += 2.0
    return _softmax(z), labels


def test_question_key_stable_and_specific():
    q1 = Question("choice", "Topic?", ["a", "b"])
    assert question_key(q1) == question_key(Question("choice", "Topic? ", ["a", "b"]))
    assert question_key(q1) != question_key(Question("choice", "Topic?", ["b", "a"]))
    assert question_key(q1) != question_key(Question("score", "Topic?", ["a", "b"]))


def test_fit_calibrator_methods_and_apply():
    probs, labels = _biased()
    cal = fit_calibrator(probs, labels)
    assert cal.method == "vector" and len(cal.b) == 4
    out = cal.apply(probs[0])
    assert abs(sum(out) - 1) < 1e-9
    big = _softmax(np.random.default_rng(1).normal(size=(300, 40)))
    cal40 = fit_calibrator(big, np.random.default_rng(2).integers(0, 40, 300))
    assert cal40.method == "prior+temp" and len(cal40.log_prior) == 40
    with pytest.raises(ValueError):
        cal.apply([0.5, 0.5])


def test_conformal_threshold_controls_error():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.3, 1.0, 5000)
    correct = (rng.uniform(size=5000) < conf).astype(int)  # calibrated: P(correct) = conf
    thr, cov, err = conformal_threshold(conf, correct, alpha=0.05)
    assert thr is not None and thr > 0.85 and err <= 0.06 and 0.05 <= cov < 0.4
    assert conformal_threshold(np.full(50, 0.5), np.zeros(50, int), 0.05)[0] is None


def test_fit_set_from_files_save_load_apply(tmp_path):
    q = Question("choice", "Which?", ["w", "x", "y", "z"])
    probs, labels = _biased(n=600)
    items = [Item(f"d-{i}", "demo", f"s{i}", q, int(y)) for i, y in enumerate(labels)]
    write_jsonl(tmp_path / "data" / "demo.jsonl", [it.to_dict() for it in items])
    preds = [Prediction(f"d-{i}", "demo", "choice", int(y), "os1", "os1:v0", 0, p.tolist(), 5.0)
             for i, (p, y) in enumerate(zip(probs, labels))]
    write_jsonl(tmp_path / "preds.jsonl", [p.to_dict() for p in preds])

    cs = fit_calibration_set([tmp_path / "preds.jsonl"], tmp_path / "data", alpha=0.1)
    e = cs.lookup(q)
    assert e is not None and e.n == 600 and e.ece_after < e.ece_before
    cs.save(tmp_path / "cal.json")
    cs2 = CalibrationSet.load(tmp_path / "cal.json")
    cal_probs, p_correct, act = cs2.apply(q, probs[0].tolist())
    assert abs(sum(cal_probs) - 1) < 1e-9 and p_correct == max(cal_probs) and act in (True, False)
    raw, top, act_none = cs2.apply(Question("noul", "Unknown?"), [0.3, 0.7])
    assert raw == [0.3, 0.7] and act_none is None
    assert "demo" in to_markdown(cs2)


def test_fit_set_rejects_mixed_models(tmp_path):
    q = Question("noul", "Yes?")
    write_jsonl(tmp_path / "data" / "d.jsonl", [Item("a", "d", "s", q, 1).to_dict()])
    write_jsonl(tmp_path / "p.jsonl", [
        Prediction("a", "d", "noul", 1, "hf", "m1", 0, [0.2, 0.8], 1.0).to_dict(),
        Prediction("a", "d", "noul", 1, "os1", "m2", 0, [0.2, 0.8], 1.0).to_dict()])
    with pytest.raises(ValueError, match="exactly one model"):
        fit_calibration_set([tmp_path / "p.jsonl"], tmp_path / "data")


def test_binom_ucb_known_values():
    from os1.calibration import binom_ucb

    assert abs(binom_ucb(0, 50, 0.1) - (1 - 0.1 ** (1 / 50))) < 1e-6   # closed form for zero errors
    assert binom_ucb(5, 100, 0.1) > 0.05 > binom_ucb(0, 100, 0.1)
    assert binom_ucb(3, 3, 0.1) == 1.0 and binom_ucb(0, 0, 0.1) == 1.0


def test_identity_chosen_when_already_calibrated():
    rng = np.random.default_rng(4)
    probs = rng.dirichlet(np.ones(5), size=3000)
    labels = np.array([rng.choice(5, p=p) for p in probs])  # calibrated by construction
    cal = fit_calibrator(probs, labels)
    q = np.array([cal.apply(r) for r in probs[:200]])
    assert np.abs(q - probs[:200]).mean() < 0.02  # whichever method wins, it barely changes calibrated probs


def test_threshold_survives_a_few_confident_errors_at_the_top():
    """The ag_news failure: 2 confidently-wrong items at the very top must not block automation."""
    rng = np.random.default_rng(7)
    conf = np.sort(rng.uniform(0.5, 1.0, 1000))[::-1].copy()
    correct = (rng.uniform(size=1000) < conf).astype(int)
    correct[:200] = 1
    correct[[0, 3]] = 0  # two confident mistakes in the top 5
    thr, cov, err = conformal_threshold(conf, correct, alpha=0.05)
    assert thr is not None and cov >= 0.2 and err <= 0.05


def test_heldout_columns_and_model_label(tmp_path):
    q = Question("choice", "Which?", ["w", "x", "y", "z"])
    probs, labels = _biased(n=800)
    write_jsonl(tmp_path / "data" / "demo.jsonl", [Item(f"d-{i}", "demo", "s", q, int(y)).to_dict()
                                                   for i, y in enumerate(labels)])
    write_jsonl(tmp_path / "p.jsonl", [Prediction(f"d-{i}", "demo", "choice", int(y), "os1", "os1:v0", 0,
                                                  p.tolist(), 5.0).to_dict() for i, (p, y) in enumerate(zip(probs, labels))])
    cs = fit_calibration_set([tmp_path / "p.jsonl"], tmp_path / "data", alpha=0.1)
    assert cs.model == "os1:v0"
    e = cs.lookup(q)
    assert 0.0 <= e.heldout_coverage <= 1.0
    assert "Coverage (held-out)" in to_markdown(cs)
