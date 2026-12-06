"""Storm weights and the block bootstrap behind the model comparison."""
import warnings

import numpy as np
import pandas as pd

from oculstorm.metrics import block_bootstrap_rmse, evaluate, rmse, storm_weights


def test_storm_weights_ramp_from_one_to_peak():
    w = storm_weights([20, 0, -50, -100, -400], peak=5)
    assert np.allclose(w, [1, 1, 3, 5, 5])
    assert np.allclose(storm_weights([-300, 10]), 1)  # peak 1 is the unweighted baseline


def test_bootstrap_is_centred_on_the_rmse_and_paired():
    rng = np.random.default_rng(1)
    y = rng.normal(size=5000)
    good, bad = y + rng.normal(scale=1.0, size=5000), y + rng.normal(scale=2.0, size=5000)
    mask = np.ones(5000, dtype=bool)
    boot = block_bootstrap_rmse(y, {"good": good, "bad": bad}, mask, n_boot=500, block=50)
    assert boot.shape == (500, 2)
    assert abs(np.median(boot[:, 0]) - rmse(y, good)) < 0.05
    assert (boot[:, 0] < boot[:, 1]).all()  # same resamples, so the clear winner wins every time


def test_bootstrap_only_scores_masked_hours():
    y = np.zeros(1000)
    pred = np.where(np.arange(1000) < 500, 0.0, 10.0)
    mask = np.arange(1000) < 500
    boot = block_bootstrap_rmse(y, {"p": pred}, mask, n_boot=200, block=20)
    assert np.allclose(boot[~np.isnan(boot)], 0.0)


def test_evaluate_scores_an_empty_regime_as_nan_without_a_warning():
    y = pd.Series([-20.0, -30.0, -40.0])  # no storm hours
    preds = {"persistence": np.array([-21.0, -29.0, -42.0]), "model": np.array([-20.0, -31.0, -40.0])}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        scores = evaluate(y, preds)
    storm = scores[scores["regime"] == "storm (Dst <= -50)"]
    assert (storm["n_hours"] == 0).all() and storm[["rmse", "mae", "skill_vs_persistence"]].isna().all().all()
    full = scores[(scores["regime"] == "all") & (scores["model"] == "model")].iloc[0]
    assert full["n_hours"] == 3 and np.isclose(full["rmse"], rmse(y.to_numpy(), preds["model"]))
