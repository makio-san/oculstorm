"""Perturbed input ensemble: train year pool only, missing stays missing, bounds kept, never looks ahead."""
import numpy as np
import pandas as pd
import pytest

from oculstorm import input_ensemble as ie
from oculstorm.input_calibration import derive
from oculstorm.features import SOLAR_WIND


def _tables(n=3000, seed=0, start="2010-01-01"):
    rng = np.random.default_rng(seed)
    hours = pd.date_range(start, periods=n, freq="h")
    omni = pd.DataFrame({
        "proton_density": rng.gamma(3, 2, n), "proton_temp": rng.gamma(2, 5e4, n),
        "flow_speed": 300 + rng.gamma(4, 30, n), "b_mag_avg": rng.gamma(4, 1.5, n),
        "bz_gsm": rng.normal(0, 3, n), "by_gsm": rng.normal(0, 3, n),
    }, index=hours)
    rt = omni.copy()
    for col in ie.RAW_INPUTS:
        rt[col] = omni[col] + rng.normal(0, omni[col].std(), n)
    rt.iloc[::23] = np.nan
    return derive(omni), derive(rt)


def test_pool_refuses_validation_hours():
    omni, rt = _tables(start="2016-12-01")
    with pytest.raises(ValueError):
        ie.fit_error_pool(omni, rt)


def test_draw_keeps_missing_bounds_and_derived_columns():
    omni, rt = _tables()
    pool = ie.fit_error_pool(omni, rt)
    copies = ie.draw(rt, pool, 4, seed=1)
    assert len(copies) == 4
    for c in copies:
        assert list(c.columns) == SOLAR_WIND
        assert c[ie.RAW_INPUTS].isna().equals(rt[ie.RAW_INPUTS].isna())
        for col in ie.POSITIVE:
            assert (c[col].dropna() >= 0).all()
        np.testing.assert_allclose(c["flow_pressure"], 2e-6 * c["proton_density"] * c["flow_speed"] ** 2)
        assert not np.allclose(c["bz_gsm"].dropna(), rt["bz_gsm"].dropna())
    # The perturbation is drawn from the residual pool: its spread is that of OMNI minus real-time.
    noise = (copies[0]["bz_gsm"] - rt["bz_gsm"]).dropna()
    assert noise.std() == pytest.approx((omni["bz_gsm"] - rt["bz_gsm"]).std(), rel=0.2)


def test_draw_never_looks_ahead():
    omni, rt = _tables()
    pool = ie.fit_error_pool(omni, rt)
    t = 1500
    changed = rt.copy()
    changed.iloc[t + 1:, :] = changed.iloc[t + 1:, :] * 3 - 50  # every hour after t is different
    a = ie.draw(rt, pool, 3, seed=7)
    b = ie.draw(changed, pool, 3, seed=7)
    for x, y in zip(a, b):
        pd.testing.assert_frame_equal(x.iloc[: t + 1], y.iloc[: t + 1])


def test_jitter_shares_sum_to_one_and_prefer_the_true_delay():
    omni, rt = _tables()
    l1 = rt.shift(-1)  # an L1 table whose 1 hour delay matches OMNI
    shares = ie.jitter_shares(omni, l1)
    assert sum(shares.values()) == pytest.approx(1.0, abs=1e-3)
    assert shares[1] == max(shares.values())


def test_scale_off_by_default_and_multiplies_the_same_blocks():
    omni, rt = _tables()
    pool = ie.fit_error_pool(omni, rt)
    plain = ie.draw(rt, pool, 2, seed=3)
    ones = ie.draw(rt, pool, 2, seed=3, scale=np.ones(len(rt)))
    double = ie.draw(rt, pool, 2, seed=3, scale=np.full(len(rt), 2.0))
    for p, o, d in zip(plain, ones, double):
        pd.testing.assert_frame_equal(p, o)
        free = (rt["bz_gsm"] - p["bz_gsm"]).notna()
        np.testing.assert_allclose((d["bz_gsm"] - rt["bz_gsm"])[free], 2 * (p["bz_gsm"] - rt["bz_gsm"])[free])
    with pytest.raises(ValueError):
        ie.draw(rt, pool, 1, scale=np.ones(10))


def test_scaled_draw_never_looks_ahead():
    omni, rt = _tables()
    pool = ie.fit_error_pool(omni, rt)
    t = 1500
    scale = np.linspace(0.5, 3, len(rt))
    later = scale.copy()
    later[t + 1:] = 10.0  # the factors of hours after t change
    a = ie.draw(rt, pool, 3, seed=5, scale=scale)
    b = ie.draw(rt, pool, 3, seed=5, scale=later)
    for x, y in zip(a, b):
        pd.testing.assert_frame_equal(x.iloc[: t + 1], y.iloc[: t + 1])


def test_disagreement_is_trailing_and_missing_without_both_monitors():
    hours = pd.date_range("2018-01-01", periods=8, freq="h")
    one = pd.DataFrame({"bz_gsm": 0.0, "by_gsm": 0.0}, index=hours)
    two = one.copy()
    two.loc[hours[2], "bz_gsm"] = 4.0  # (16 + 0) / 2 = 8 squared nT in hour 2
    two.loc[hours[6], "by_gsm"] = np.nan
    d = ie.disagreement(one, two, window=3)
    assert d.iloc[:2].tolist() == [0.0, 0.0]
    assert d.iloc[2] == pytest.approx(np.sqrt(8 / 3))
    assert d.iloc[4] == pytest.approx(np.sqrt(8 / 3))
    assert d.iloc[5] == 0.0
    assert np.isnan(d.iloc[6])
    changed = two.copy()
    changed.iloc[4:] = 99.0  # hours after t = 3 differ
    pd.testing.assert_series_equal(ie.disagreement(one, changed).iloc[:4], d.iloc[:4])
