"""Quantile maps must be monotone, keep NaN, stay on the fit years and never look ahead."""
import numpy as np
import pandas as pd
import pytest

from oculstorm import quantile_map as qm
from oculstorm.features import SOLAR_WIND


def _tables(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2010-01-01", periods=n, freq="h")
    omni = pd.DataFrame({
        "proton_density": rng.gamma(3, 2, n), "proton_temp": rng.gamma(2, 5e4, n),
        "flow_speed": 300 + rng.gamma(4, 30, n), "b_mag_avg": rng.gamma(4, 1.5, n),
        "bz_gsm": rng.normal(0, 3, n), "by_gsm": rng.normal(0, 3, n),
    }, index=hours)
    ace = omni.copy()
    ace["proton_density"] = 0.6 * omni["proton_density"]
    ace["proton_temp"] = omni["proton_temp"] + 7000
    ace["bz_gsm"] = 1.2 * omni["bz_gsm"]
    ace.iloc[::17] = np.nan
    return qm.derive(omni), qm.derive(ace)


def test_only_fit_years_are_named():
    names = [qm.fit_file_name(m, k) for m in qm.fit_months() for k in ("mag", "swepam")]
    assert len(names) == 384
    assert names[0] == "200101_ace_mag_1h.txt" and names[-1] == "201612_ace_swepam_1h.txt"
    for month in ("200012", "201701", "202101", "202405"):
        with pytest.raises(ValueError):
            qm.fit_file_name(month, "mag")


def test_map_removes_a_bias_and_keeps_nan():
    omni, ace = _tables()
    maps = qm.fit_maps(omni, ace)
    mapped = qm.apply_maps(ace, maps)
    assert list(mapped.columns) == SOLAR_WIND
    assert mapped.isna().equals(ace.isna())
    for col in ("proton_density", "proton_temp", "bz_gsm"):
        before = (ace[col] - omni[col]).abs().mean()
        after = (mapped[col] - omni[col]).abs().mean()
        assert after < 0.2 * before
    np.testing.assert_allclose(mapped["flow_pressure"], 2e-6 * mapped["proton_density"] * mapped["flow_speed"] ** 2)
    np.testing.assert_allclose(mapped["electric_field"], -mapped["flow_speed"] * mapped["bz_gsm"] * 1e-3)


def test_map_is_monotone_and_holds_the_end_correction():
    m = qm.fit_map(np.arange(1000.0), 2 * np.arange(1000.0) + 5, quantiles=9)
    x = np.linspace(-500, 1500, 401)
    y = qm.apply_map(x, m)
    assert np.all(np.diff(y) >= 0)
    lo, hi = m["source"][0], m["source"][-1]
    assert y[0] == pytest.approx(x[0] + m["target"][0] - lo)  # not cut to the end quantile
    assert y[-1] == pytest.approx(x[-1] + m["target"][-1] - hi)
    assert np.isnan(qm.apply_map([np.nan], m)[0])


def test_magnitude_mode_keeps_the_sign_and_positive_inputs_stay_positive():
    omni, ace = _tables()
    mapped = qm.apply_maps(ace, qm.fit_maps(omni, ace, imf="magnitude"))
    both = ace["bz_gsm"].notna()
    assert (mapped["bz_gsm"][both] * ace["bz_gsm"][both] >= 0).all()  # never flips the sign
    low = ace.copy()
    low["proton_density"] = -5.0  # below the fitted range; the held end correction alone would stay negative
    out = qm.apply_maps(low, qm.fit_maps(omni, ace))
    assert (out["proton_density"] == 0).all()


def test_plasma_only_variant_leaves_the_imf_untouched():
    omni, ace = _tables()
    mapped = qm.apply_maps(ace, qm.fit_maps(omni, ace, columns=["proton_density", "proton_temp"]))
    pd.testing.assert_series_equal(mapped["bz_gsm"], ace["bz_gsm"])
    pd.testing.assert_series_equal(mapped["flow_speed"], ace["flow_speed"])


def test_mapping_is_per_hour_so_it_never_looks_ahead():
    omni, ace = _tables()
    maps = qm.fit_maps(omni, ace)
    full = qm.apply_maps(ace, maps)
    cut = qm.apply_maps(ace.iloc[:2500], maps)
    pd.testing.assert_frame_equal(full.iloc[:2500], cut)
