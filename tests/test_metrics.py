"""Storm weights and the block bootstrap behind the model comparison."""
import warnings

import numpy as np
import pandas as pd

from oculstorm.metrics import block_bootstrap_rmse, evaluate, paired_comparison, rmse, storm_weights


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


def test_paired_comparison_scores_every_regime_and_brackets_the_gain():
    rng = np.random.default_rng(2)
    y = np.concatenate([rng.normal(-10, 10, 4800), rng.normal(-120, 20, 200)])
    reference = y + rng.normal(scale=4.0, size=len(y))
    baseline = y + rng.normal(scale=2.0, size=len(y))
    candidate = y + rng.normal(scale=1.0, size=len(y))
    out = paired_comparison(y, reference, baseline, candidate, n_boot=300, block=50)
    assert set(out) == {"all", "quiet (Dst > -50)", "storm (Dst <= -50)", "intense (Dst <= -100)"}
    overall = out["all"]
    assert overall["n_hours"] == len(y)
    assert overall["rmse_baseline"] == round(rmse(y, baseline), 4)
    assert overall["mse_change_pct"] == round(100 * (rmse(y, candidate) ** 2 / rmse(y, baseline) ** 2 - 1), 2)
    low, high = overall["mse_change_pct_ci95"]
    assert low <= overall["mse_change_pct"] <= high < 0
    assert overall["share_candidate_better"] == 1.0 and overall["valid_resamples"] == 300
    assert overall["skill_candidate"] > overall["skill_baseline"] > 0


def test_paired_comparison_reports_an_empty_regime_as_zero_hours():
    y = np.full(500, -10.0)
    out = paired_comparison(y, y + 1, y + 0.5, y + 0.2, n_boot=50, block=20)
    assert out["storm (Dst <= -50)"] == {"n_hours": 0}
    assert out["all"]["n_hours"] == 500


def test_paired_comparison_rows_limit_every_regime():
    rng = np.random.default_rng(3)
    y = rng.normal(-20, 30, 2000)
    baseline, candidate = y + rng.normal(scale=2.0, size=len(y)), y + rng.normal(scale=1.0, size=len(y))
    rows = np.arange(len(y)) < 700
    out = paired_comparison(y, y + 3, baseline, candidate, n_boot=100, block=50, rows=rows)
    assert out["all"]["n_hours"] == 700
    assert out["storm (Dst <= -50)"]["n_hours"] == int(((y <= -50) & rows).sum())
    assert out["all"]["rmse_baseline"] == round(rmse(y[rows], baseline[rows]), 4)
    full = paired_comparison(y, y + 3, baseline, candidate, n_boot=100, block=50)
    assert full == paired_comparison(y, y + 3, baseline, candidate, n_boot=100, block=50, rows=np.ones(len(y), dtype=bool))
