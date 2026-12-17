"""Online quantile tracking of the error band (issue 197)."""
import numpy as np
import pandas as pd
import pytest

from oculstorm.conformal import band_statistics, interval_score, static_offsets, track_band

HOURS = pd.date_range("2018-01-01", periods=6000, freq="h")


def _series(seed: int, shift: float = 0.0):
    rng = np.random.default_rng(seed)
    forecast = pd.Series(rng.normal(-10, 5, len(HOURS)), index=HOURS)
    observed = forecast + rng.normal(shift, 3, len(HOURS))
    return forecast, observed


@pytest.mark.parametrize("delay", [1, 2, 5])
def test_band_of_hour_t_ignores_targets_not_settled_at_t(delay):
    forecast, observed = _series(1)
    band = track_band(forecast, observed, -3.0, 3.0, eta=0.5, delay=delay)
    t = 3000
    # Issue hours after t - delay have targets after t + 1 - delay: not settled when hour t is issued.
    changed = observed.copy()
    changed.iloc[t - delay + 1 :] = 500.0
    band_changed = track_band(forecast, changed, -3.0, 3.0, eta=0.5, delay=delay)
    pd.testing.assert_frame_equal(band.iloc[: t + 1], band_changed.iloc[: t + 1])
    # The newest settled target does reach hour t.
    settled = observed.copy()
    settled.iloc[t - delay] = 500.0
    assert track_band(forecast, settled, -3.0, 3.0, eta=0.5, delay=delay).iloc[t]["q_high"] > band.iloc[t]["q_high"]


def test_zero_eta_keeps_the_starting_band_and_delay_must_be_positive():
    forecast, observed = _series(2)
    band = track_band(forecast, observed, -2.5, 3.5, eta=0.0)
    np.testing.assert_allclose(band["low"], forecast - 2.5)
    np.testing.assert_allclose(band["high"], forecast + 3.5)
    with pytest.raises(ValueError):
        track_band(forecast, observed, -2.5, 3.5, eta=0.1, delay=0)


def test_tracking_restores_coverage_under_a_shift_the_static_band_misses():
    forecast, observed = _series(3, shift=6.0)
    static = band_statistics(observed, forecast - 3.84, forecast + 3.84)["all"]
    assert static["coverage"] < 0.5 and static["above"] > 0.4
    band = track_band(forecast, observed, -3.84, 3.84, eta=0.2)
    tracked = band_statistics(observed.iloc[1000:], band["low"], band["high"])["all"]
    assert 0.77 <= tracked["coverage"] <= 0.83
    assert abs(tracked["above"] - 0.1) < 0.03 and abs(tracked["below"] - 0.1) < 0.03


def test_base_offsets_and_gaps():
    forecast, observed = _series(4)
    base = pd.DataFrame({"low": -1.0, "high": 2.0}, index=HOURS)
    band = track_band(forecast, observed, 0.0, 0.0, eta=0.0, base=base)
    np.testing.assert_allclose(band["high"] - band["low"], 3.0)
    # Missing hours give no band and no feedback, and the result keeps the input index.
    holes = forecast.drop(HOURS[100:110])
    out = track_band(holes, observed, -3.0, 3.0, eta=0.2)
    assert out.index.equals(holes.index) and out.notna().all().all()


def test_interval_score_and_static_offsets():
    y = np.array([0.0, 5.0, -5.0])
    score = interval_score(y, np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0]))
    np.testing.assert_allclose(score, [2.0, 2.0 + 10 * 4, 2.0 + 10 * 4])
    regimes = [{"name": "quiet", "above": -50, "q10": -2.0, "q90": 2.0},
               {"name": "storm", "above": -100, "q10": -6.0, "q90": 7.0},
               {"name": "intense", "above": None, "q10": -15.0, "q90": 15.0}]
    offsets = static_offsets(pd.Series([-10.0, -50.0, -120.0]), regimes)
    assert offsets["low"].tolist() == [-2.0, -6.0, -15.0] and offsets["high"].tolist() == [2.0, 7.0, 15.0]
