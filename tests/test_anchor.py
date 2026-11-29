"""The revision aware correction of the newest Dst hour (issue 59): causality, zero on clean inputs, estimates."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from oculstorm.anchor import MIN_HOURS, WINDOW, blend, blend_weight, revision_correction
from oculstorm.augment import newest_hour_error

SPEC = importlib.util.spec_from_file_location("compare_models_anchor", Path(__file__).resolve().parent.parent / "scripts" / "compare_models.py")
compare_models = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare_models)

HOURS = pd.date_range("2018-01-01", periods=2000, freq="h")


def test_no_hour_at_or_after_t_changes_e_hat_of_t():
    revisions = newest_hour_error(HOURS, seed=3)
    base = revision_correction(revisions)
    for t in [0, 1, MIN_HOURS, WINDOW, 700, len(HOURS) - 1]:
        changed = revisions.copy()
        changed.iloc[t:] = 50.0 + np.arange(len(HOURS) - t)  # every hour from t on, t included
        got = revision_correction(changed)
        pd.testing.assert_frame_equal(got.iloc[: t + 1], base.iloc[: t + 1])


def test_an_earlier_revision_does_change_e_hat():
    revisions = newest_hour_error(HOURS, seed=3)
    changed = revisions.copy()
    changed.iloc[699] += 10.0
    assert revision_correction(changed)["e_hat"].iloc[700] != revision_correction(revisions)["e_hat"].iloc[700]


def test_no_revisions_give_exactly_zero():
    est = revision_correction(pd.Series(0.0, index=HOURS))
    assert (est["e_hat"] == 0).all() and (est["rho"] == 0).all() and (est["m"] == 0).all()


def test_warm_up_hours_stay_zero_and_rho_stays_in_range():
    est = revision_correction(newest_hour_error(HOURS, seed=4))
    assert (est["e_hat"].iloc[:MIN_HOURS] == 0).all()
    assert est["rho"].between(0, 1).all()
    anti = pd.Series(np.where(np.arange(len(HOURS)) % 2 == 0, 1.0, -1.0), index=HOURS)  # lag 1 autocorrelation -1
    assert (revision_correction(anti)["rho"] == 0).all()


def test_estimates_match_an_ar1_series():
    long = pd.date_range("2018-01-01", periods=20000, freq="h")
    revisions = newest_hour_error(long, seed=5)
    est = revision_correction(revisions).iloc[WINDOW:]
    assert abs(est["m"].mean() + 3.0) < 0.2
    assert abs(est["rho"].mean() - 0.6) < 0.05
    corrected = (revisions - revision_correction(revisions)["e_hat"]).iloc[WINDOW:]
    assert np.sqrt(np.mean(corrected**2)) < 0.7 * np.sqrt(np.mean(revisions.iloc[WINDOW:] ** 2))


def test_blend_weight_recovers_k_and_blend_keeps_missing_forecasts():
    rng = np.random.default_rng(0)
    settled, corrected = rng.normal(size=5000), rng.normal(size=5000)
    forecast = corrected + (settled - corrected) / 0.4 + rng.normal(scale=0.01, size=5000)
    assert abs(blend_weight(settled, corrected, forecast) - 0.4) < 0.01
    assert blend_weight(settled, corrected, corrected) == 0.0
    assert list(blend([1.0, 2.0], [3.0, np.nan], 0.5)) == [2.0, 2.0]


def test_ut_mean_profile_edges():
    hours = pd.date_range("2018-01-01", periods=24, freq="h")
    profile = compare_models.ut_mean_profile(hours)
    assert profile[5] == profile[6] == -8.0
    assert all(profile[h] == 0.0 for h in [17, 18, 23, 0, 1])
    assert -8.0 < profile[3] < 0.0 and -8.0 < profile[12] < 0.0
