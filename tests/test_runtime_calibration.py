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
    assert thr is not None and thr > 0.85 and err <= 0.06 and 0.05 < cov < 0.4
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
