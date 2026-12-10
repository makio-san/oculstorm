"""Regression calibrations must shrink noise, keep NaN, fit on train years only and never look ahead."""
import numpy as np
import pandas as pd
import pytest

from oculstorm import input_calibration as ic
from oculstorm.features import SOLAR_WIND


def _tables(n=6000, seed=0, start="2010-01-01"):
    rng = np.random.default_rng(seed)
    hours = pd.date_range(start, periods=n, freq="h")
    omni = pd.DataFrame({
        "proton_density": rng.gamma(3, 2, n), "proton_temp": rng.gamma(2, 5e4, n),
        "flow_speed": 300 + rng.gamma(4, 30, n), "b_mag_avg": rng.gamma(4, 1.5, n),
        "bz_gsm": rng.normal(0, 3, n), "by_gsm": rng.normal(0, 3, n),
    }, index=hours)
    rt = omni.copy()
    for col in ic.RAW_INPUTS:  # classical measurement error: the real-time value is noisier than OMNI
        rt[col] = omni[col] + rng.normal(0, omni[col].std(), n)
    rt["proton_density"] = 0.6 * rt["proton_density"]
    rt.iloc[::17] = np.nan
    return ic.derive(omni), ic.derive(rt)


@pytest.mark.parametrize("kind", ["linear", "binned", "jitter", "gated"])
def test_calibration_lowers_the_error_and_keeps_nan(kind):
    omni, rt = _tables()
    cal = ic.apply_calibration(rt, ic.fit_calibration(omni, rt, kind))
    assert list(cal.columns) == SOLAR_WIND
    assert cal.isna().equals(rt.isna())
    for col in ("bz_gsm", "flow_speed", "proton_density"):
        before = ((rt[col] - omni[col]) ** 2).mean()
        after = ((cal[col] - omni[col]) ** 2).mean()
        assert after < 0.75 * before
    np.testing.assert_allclose(cal["flow_pressure"], 2e-6 * cal["proton_density"] * cal["flow_speed"] ** 2)
    np.testing.assert_allclose(cal["electric_field"], -cal["flow_speed"] * cal["bz_gsm"] * 1e-3)


def test_linear_fit_recovers_a_known_line():
    m = ic.fit_linear(np.arange(100.0), 3 + 0.5 * np.arange(100.0))
    assert m["a"] == pytest.approx(3) and m["b"] == pytest.approx(0.5)


def test_binned_extends_with_the_linear_slope_beyond_the_ends():
    x = np.linspace(0, 100, 5000)
    m = ic.fit_binned(x, 2 * x + 1, bins=10)
    assert m["slope"] == pytest.approx(2)
    out = ic.apply_binned([-50.0, 500.0, np.nan], m)
    assert out[0] == pytest.approx(m["means"][0] + 2 * (-50 - m["centres"][0]))
    assert out[1] == pytest.approx(m["means"][-1] + 2 * (500 - m["centres"][-1]))  # storm values are not capped
    assert np.isnan(out[2])


def test_gated_leaves_extreme_values_raw():
    x = np.linspace(-10, 10, 2001)
    m = ic.fit_gated(x, 0.5 * x, quantile=0.9)
    out = ic.apply_gated([0.0, 4.0, 50.0], m)
    assert out[0] == pytest.approx(0.0, abs=1e-9) and out[1] == pytest.approx(2.0) and out[2] == 50.0


def test_plasma_only_variant_leaves_the_imf_untouched():
    omni, rt = _tables()
    cal = ic.apply_calibration(rt, ic.fit_calibration(omni, rt, "linear", ic.PLASMA))
    pd.testing.assert_series_equal(cal["bz_gsm"], rt["bz_gsm"])
    pd.testing.assert_series_equal(cal["by_gsm"], rt["by_gsm"])
    assert not np.allclose(cal["proton_density"].dropna(), rt["proton_density"].dropna())


def test_positive_inputs_stay_positive():
    omni, rt = _tables()
    low = rt.copy()
    low["proton_density"] = -5.0
    out = ic.apply_calibration(low, ic.fit_calibration(omni, rt, "linear"))
    assert (out["proton_density"] == 0).all()


def test_fitting_on_validation_or_test_hours_is_refused():
    omni, rt = _tables(start="2016-12-01")
    with pytest.raises(ValueError):
        ic.fit_calibration(omni, rt, "linear")


@pytest.mark.parametrize("kind", ["linear", "binned", "jitter", "gated"])
def test_calibration_never_looks_ahead(kind):
    omni, rt = _tables()
    calibration = ic.fit_calibration(omni, rt, kind)
    full = ic.apply_calibration(rt, calibration)
    cut = ic.apply_calibration(rt.iloc[:2500], calibration)
    pd.testing.assert_frame_equal(full.iloc[:2500], cut)
    changed = rt.copy()
    changed.iloc[2500:] = 99.0  # hours after t must not move the calibrated value at t
    pd.testing.assert_frame_equal(ic.apply_calibration(changed, calibration).iloc[:2500], full.iloc[:2500])


def _rolling_tables(days=400, seed=1, start="2015-06-01"):
    """OMNI and a real-time copy whose density is 0.5 * OMNI ** 1.1 before the switch day and 2 * OMNI after."""
    rng = np.random.default_rng(seed)
    hours = pd.date_range(start, periods=24 * days, freq="h")
    n = len(hours)
    omni = pd.DataFrame({
        "proton_density": rng.gamma(3, 2, n) + 0.1, "proton_temp": rng.gamma(2, 5e4, n) + 1e3,
        "flow_speed": 300 + rng.gamma(4, 30, n), "b_mag_avg": rng.gamma(4, 1.5, n),
        "bz_gsm": rng.normal(0, 3, n), "by_gsm": rng.normal(0, 3, n),
    }, index=hours)
    rt = omni.copy()
    switch = hours >= hours[0] + pd.Timedelta(days=200)
    rt["proton_density"] = np.where(switch, 2.0 * omni["proton_density"], 0.5 * omni["proton_density"] ** 1.1)
    rt["proton_temp"] = 1.4 * omni["proton_temp"]
    rt.iloc[::13, :] = np.nan
    return ic.derive(omni), ic.derive(rt)


def test_rolling_log_map_recovers_the_map_and_follows_a_switch():
    omni, rt = _rolling_tables()
    days = pd.date_range(rt.index[0] + pd.Timedelta(days=150), periods=240, freq="D")
    maps = ic.rolling_log_map(rt, omni, days, window_days=60, latency_days=10, min_hours=300)
    before, after = days[10], days[-1]  # window fully before, then fully after the switch
    for label in ic.SPEED_BINS:
        assert maps.loc[before, ("proton_density", label, "b")] == pytest.approx(1 / 1.1, rel=1e-6)
        assert maps.loc[after, ("proton_density", label, "b")] == pytest.approx(1.0, rel=1e-6)
        assert maps.loc[after, ("proton_density", label, "a")] == pytest.approx(-np.log(2.0), abs=1e-6)
        assert maps.loc[after, ("proton_temp", label, "a")] == pytest.approx(-np.log(1.4), abs=1e-6)
    hours = rt[rt.index.floor("D").isin(days[-30:])]
    mapped = ic.apply_rolling_log_map(hours, maps)
    seen = hours["proton_density"].notna()
    np.testing.assert_allclose(mapped["proton_density"][seen], omni["proton_density"].reindex(hours.index)[seen], rtol=1e-6)
    np.testing.assert_allclose(mapped["flow_pressure"], 2e-6 * mapped["proton_density"] * mapped["flow_speed"] ** 2)
    for col in ("flow_speed", "bz_gsm", "by_gsm", "b_mag_avg", "electric_field"):
        pd.testing.assert_series_equal(mapped[col], hours[col])
    assert mapped.isna().equals(hours.isna())


def test_rolling_log_map_is_the_identity_without_enough_hours():
    omni, rt = _rolling_tables(days=60)
    days = pd.date_range(rt.index[0] + pd.Timedelta(days=20), periods=5, freq="D")
    maps = ic.rolling_log_map(rt, omni, days, window_days=90, latency_days=28, min_hours=500)
    assert not maps.xs("fitted", axis=1, level=2).to_numpy().any()
    hours = rt[rt.index.floor("D").isin(days)]
    pd.testing.assert_frame_equal(ic.apply_rolling_log_map(hours, maps), hours)


def test_rolling_log_map_never_reads_omni_or_realtime_after_the_latency_cut():
    omni, rt = _rolling_tables()
    days = pd.date_range(rt.index[0] + pd.Timedelta(days=150), periods=120, freq="D")
    latency = 28
    maps = ic.rolling_log_map(rt, omni, days, window_days=90, latency_days=latency, min_hours=300)
    day = days[60]
    later = omni.index >= day - pd.Timedelta(days=latency)
    omni2, rt2 = omni.copy(), rt.copy()
    omni2.loc[later, ic.LOG_MAPPED] *= 7.0
    rt2.loc[rt2.index >= day + pd.Timedelta(days=1), ic.LOG_MAPPED] *= 0.1  # hours after day d
    maps2 = ic.rolling_log_map(rt2, omni2, days, window_days=90, latency_days=latency, min_hours=300)
    pd.testing.assert_series_equal(maps.loc[day], maps2.loc[day])
    on_day = rt.index.floor("D") == day
    pd.testing.assert_frame_equal(ic.apply_rolling_log_map(rt[on_day], maps), ic.apply_rolling_log_map(rt2[on_day], maps2))
    assert not maps.loc[days[-1]].equals(maps2.loc[days[-1]])  # the change does reach the later days


def test_rolling_log_map_refuses_the_test_years():
    omni, rt = _rolling_tables(days=10, start="2020-12-25")
    with pytest.raises(ValueError):
        ic.rolling_log_map(rt, omni, rt.index.floor("D").unique())
