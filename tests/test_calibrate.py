import numpy as np

from sysonebench import metrics as M
from sysonebench.calibrate import (
    _softmax,
    apply_temperature,
    calibration_table,
    ece_floor,
    fit_prior_temp,
    fit_temperature,
    fit_vector,
    fold_of,
    label_skew,
)
from sysonebench.schema import Prediction, write_jsonl


def _true_probs(n, k, seed):
    rng = np.random.default_rng(seed)
    true = rng.dirichlet(np.ones(k) * 0.7, size=n)
    labels = np.array([rng.choice(k, p=p) for p in true])
    return true, labels


def _overconfident(n=2000, k=4, sharpen=3.0, seed=0):
    """Labels drawn from true probs; the 'model' reports those probs sharpened (overconfident)."""
    true, labels = _true_probs(n, k, seed)
    return apply_temperature(true, 1.0 / sharpen), labels


def _biased(n=3000, k=4, sharpen=3.0, bias=2.0, seed=0):
    """Overconfident AND leaning toward answer 0 regardless of input."""
    true, labels = _true_probs(n, k, seed)
    z = np.log(true) * sharpen
    z[:, 0] += bias
    return _softmax(z), labels


def _write(tmp_path, probs, labels, qtype="choice", name="p"):
    preds = [Prediction(item_id=f"{name}-{i}", dataset="demo", qtype=qtype, label=int(y), backend="hf",
                        model="m", run=0, probs=p.tolist(), latency_ms=1.0)
             for i, (p, y) in enumerate(zip(probs, labels))]
    write_jsonl(tmp_path / f"{name}.jsonl", [p.to_dict() for p in preds])
    return tmp_path / f"{name}.jsonl"


def test_apply_temperature_keeps_argmax_and_sums_to_one():
    p = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    for T in (0.3, 1.0, 4.0):
        q = apply_temperature(p, T)
        assert np.allclose(q.sum(axis=1), 1)
        assert (q.argmax(axis=1) == p.argmax(axis=1)).all()
    assert np.allclose(apply_temperature(p, 1.0), p)


def test_fit_recovers_sharpening():
    probs, labels = _overconfident(sharpen=3.0)
    assert 2.4 < fit_temperature(probs, labels) < 3.6  # ideal is 3.0


def test_temperature_fixes_pure_overconfidence(tmp_path):
    probs, labels = _overconfident(n=1200)
    row = calibration_table([_write(tmp_path, probs, labels)])[0]
    assert row["T"] > 1.5
    assert row["temp_ece"] < row["raw_ece"] / 2
    assert row["temp_nll"] < row["raw_nll"]
    assert row["temp_acc"] == row["raw_acc"]


def test_bias_is_invisible_to_top_label_ece_but_debiasing_helps(tmp_path):
    probs, labels = _biased()
    row = calibration_table([_write(tmp_path, probs, labels)])[0]
    assert row["label_skew"] > 0.15                         # the lean is visible in skew...
    assert row["temp_ece"] < row["ece_floor"] + 0.01        # ...but temperature already hits the ECE floor
    assert row["temp_skew"] == row["label_skew"]            # temperature leaves the lean untouched
    assert row["prior+temp_skew"] < row["temp_skew"] * 0.8  # debiasing removes much of it
    assert row["vector_acc"] > row["raw_acc"] + 0.01        # and changes the argmax for the better
    assert row["vector_nll"] < row["temp_nll"]


def test_vector_is_identity_ish_on_calibrated_data():
    true, labels = _true_probs(4000, 3, seed=5)
    q = fit_vector(true, labels)(true)
    assert np.abs(q - true).mean() < 0.02


def test_prior_correction_works_for_many_options(tmp_path):
    probs, labels = _biased(n=4000, k=40, bias=2.5, seed=2)
    row = calibration_table([_write(tmp_path, probs, labels)])[0]
    assert "vector_ece" not in row                      # skipped above VECTOR_MAX_K
    assert row["prior+temp_acc"] > row["raw_acc"]
    assert row["prior+temp_skew"] < row["label_skew"] / 1.5
    assert row["prior+temp_nll"] < row["temp_nll"]


def test_prior_temp_transform_is_valid():
    probs, labels = _biased(n=500)
    q = fit_prior_temp(probs, labels)(probs)
    assert np.allclose(q.sum(axis=1), 1) and (q >= 0).all()


def test_label_skew():
    labels = np.array([0, 1, 0, 1])
    assert label_skew(np.eye(2)[labels], labels) == 0
    assert label_skew(np.tile([0.9, 0.1], (4, 1)), labels) == 0.5


def test_ece_floor_matches_calibrated_model_and_shrinks_with_n():
    rng = np.random.default_rng(3)
    small = rng.dirichlet(np.ones(3), size=200)
    big = rng.dirichlet(np.ones(3), size=5000)
    f_small, f_big = ece_floor(small), ece_floor(big)
    assert f_big < f_small / 3
    conf = small.max(axis=1)
    observed = np.mean([M.ece(conf, (rng.uniform(size=200) < conf).astype(int)) for _ in range(300)])
    assert abs(observed - f_small) < 0.01


def test_folds_are_stable_and_balanced():
    folds = [fold_of(f"item-{i}") for i in range(1000)]
    assert folds == [fold_of(f"item-{i}") for i in range(1000)]
    assert 400 < sum(folds) < 600


def test_noul_uses_binary_brier(tmp_path):
    rng = np.random.default_rng(1)
    p_yes = rng.uniform(0, 1, 400)
    y = (rng.uniform(0, 1, 400) < p_yes).astype(int)
    probs = np.stack([1 - p_yes, p_yes], axis=1)
    row = calibration_table([_write(tmp_path, probs, y, qtype="noul", name="n")])[0]
    assert abs(row["raw_brier"] - M.brier_binary(p_yes, y)) < 1e-9
    assert 0.7 < row["T"] < 1.4  # already calibrated -> T near 1
