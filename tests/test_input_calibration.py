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
