"""SIMEX (issue 159): exact extrapolation, bounded variant T, scaled centered draws that never look ahead."""
import numpy as np
import pandas as pd

from oculstorm import input_ensemble as ie
from oculstorm import simex
from test_input_ensemble import _tables


def test_extrapolate_recovers_polynomials():
    lam = np.asarray(simex.LAMBDAS)
    quad = np.vstack([3 + 2 * lam - 0.5 * lam ** 2, -1 + 0 * lam])
    np.testing.assert_allclose(simex.extrapolate(quad, degree=2), [3 - 2 - 0.5, -1])
    line = np.vstack([10 - 4 * lam])
    np.testing.assert_allclose(simex.extrapolate(line, degree=1), [14])
    assert np.isnan(simex.extrapolate(np.vstack([[1, np.nan, 2, 3, 4]]), degree=1))[0]


def test_clip_change_mirrors_the_member_range():
    raw = np.array([0.0, 0.0, 0.0])
    low, high = np.array([-2.0, 1.0, -1.0]), np.array([1.0, 3.0, 1.0])
    out = simex.clip_change(np.array([5.0, -10.0, 0.5]), raw, low, high)
    np.testing.assert_allclose(out, [2.0, -3.0, 0.5])
    # The raw forecast is always allowed, even when every member lies on one side of it.
    assert simex.clip_change(np.array([0.0]), np.array([0.0]), np.array([1.0]), np.array([3.0]))[0] == 0.0


def test_default_draw_is_unchanged_and_simex_draw_is_scaled_and_centered():
    omni, rt = _tables()
    pool = ie.fit_error_pool(omni, rt)
    base = ie.draw(rt, pool, 2, seed=3)
    again = ie.draw(rt, pool, 2, seed=3, variance=1.0, sign=1, centered=False)
    for a, b in zip(base, again):
        pd.testing.assert_frame_equal(a, b)
    one = ie.draw(rt, pool, 1, seed=3, sign=-1, centered=True)[0]
    four = ie.draw(rt, pool, 1, seed=3, variance=4.0, sign=-1, centered=True)[0]
    rows = rt["bz_gsm"].notna()
    np.testing.assert_allclose((four["bz_gsm"] - rt["bz_gsm"])[rows], 2 * (one["bz_gsm"] - rt["bz_gsm"])[rows])
    # Same residual blocks as the default draw, opposite sign, cell mean removed.
    added = (base[0]["bz_gsm"] - rt["bz_gsm"])[rows]
    simex_noise = (one["bz_gsm"] - rt["bz_gsm"])[rows]
    shift = (-added - simex_noise).to_numpy()
    assert np.ptp(shift) > 0  # the subtracted mean differs between cells
    assert abs(simex_noise.mean()) < abs(added.mean()) + 0.2


def test_simex_draw_never_looks_ahead():
    omni, rt = _tables()
    pool = ie.fit_error_pool(omni, rt)
    t = 1500
    changed = rt.copy()
    changed.iloc[t + 1:, :] = changed.iloc[t + 1:, :] * 3 - 50
    for lam in simex.LAMBDAS[1:]:
        a = ie.draw(rt, pool, 2, seed=5, variance=lam, sign=-1, centered=True)
        b = ie.draw(changed, pool, 2, seed=5, variance=lam, sign=-1, centered=True)
        for x, y in zip(a, b):
            pd.testing.assert_frame_equal(x.iloc[: t + 1], y.iloc[: t + 1])


def test_simex_columns_use_only_the_same_issue_hour():
    hours = pd.date_range("2018-01-01", periods=6, freq="h")
    raw = pd.Series(np.arange(6.0), index=hours)
    levels = {lam: raw + lam for lam in simex.LAMBDAS[1:]}
    out = simex.simex_columns(raw, levels, raw + 1.0, raw + 3.0)
    np.testing.assert_allclose(out["simex_l"], raw - 1, atol=1e-9)
    np.testing.assert_allclose(out["simex_q"], raw - 1, atol=1e-9)
    np.testing.assert_allclose(out["simex_t"], raw - 1, atol=1e-9)  # inside the mirrored range [raw - 3, raw]
