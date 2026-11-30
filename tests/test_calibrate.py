import numpy as np

from sysonebench import metrics as M
from sysonebench.calibrate import apply_temperature, calibration_table, fit_temperature, fold_of
from sysonebench.schema import Prediction, write_jsonl


def _overconfident(n=2000, k=4, sharpen=3.0, seed=0):
    """Labels drawn from true probs; the 'model' reports those probs sharpened (overconfident)."""
    rng = np.random.default_rng(seed)
    true = rng.dirichlet(np.ones(k) * 0.7, size=n)
    labels = np.array([rng.choice(k, p=p) for p in true])
    reported = apply_temperature(true, 1.0 / sharpen)
    return reported, labels


def test_apply_temperature_keeps_argmax_and_sums_to_one():
    p = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    for T in (0.3, 1.0, 4.0):
        q = apply_temperature(p, T)
        assert np.allclose(q.sum(axis=1), 1)
        assert (q.argmax(axis=1) == p.argmax(axis=1)).all()
    assert np.allclose(apply_temperature(p, 1.0), p)


def test_fit_recovers_sharpening():
    probs, labels = _overconfident(sharpen=3.0)
    T = fit_temperature(probs, labels)
    assert 2.4 < T < 3.6  # ideal is 3.0


def test_calibration_lowers_ece_on_heldout_fold(tmp_path):
    probs, labels = _overconfident(n=1200)
    preds = [Prediction(item_id=f"x-{i}", dataset="demo", qtype="choice", label=int(y), backend="hf",
                        model="m", run=0, probs=p.tolist(), latency_ms=1.0)
             for i, (p, y) in enumerate(zip(probs, labels))]
    write_jsonl(tmp_path / "p.jsonl", [p.to_dict() for p in preds])
    row = calibration_table([tmp_path / "p.jsonl"])[0]
    assert row["T"] > 1.5  # overconfident model -> soften
    assert row["ece_after"] < row["ece_before"] / 2
    assert row["nll_after"] < row["nll_before"]


def test_ece_floor_matches_calibrated_model_and_shrinks_with_n():
    from sysonebench.calibrate import ece_floor

    rng = np.random.default_rng(3)
    small = rng.dirichlet(np.ones(3), size=200)
    big = rng.dirichlet(np.ones(3), size=5000)
    f_small, f_big = ece_floor(small), ece_floor(big)
    assert f_big < f_small / 3
    # A model calibrated by construction lands near its own floor.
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
    preds = [Prediction(f"n-{i}", "b", "noul", int(t), "hf", "m", 0, [1 - p, p], 1.0)
             for i, (p, t) in enumerate(zip(p_yes, y))]
    write_jsonl(tmp_path / "n.jsonl", [p.to_dict() for p in preds])
    row = calibration_table([tmp_path / "n.jsonl"])[0]
    assert abs(row["brier_before"] - M.brier_binary(p_yes, y)) < 1e-9
    assert 0.7 < row["T"] < 1.4  # already calibrated -> T near 1
