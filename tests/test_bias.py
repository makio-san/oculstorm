"""Decaying average bias correction (issue 60): causality, the recursion and the variants."""
import numpy as np
import pandas as pd
import pytest

from oculstorm.bias import correct, decaying_bias, onset_hours, storm_gate


def _series(n=200, seed=0):
    hours = pd.date_range("2018-03-01", periods=n, freq="h")
    rng = np.random.default_rng(seed)
    observed = pd.Series(rng.normal(-10, 5, n), index=hours)
    forecast = observed + 2 + rng.normal(0, 1, n)
    return forecast, observed


@pytest.mark.parametrize("kwargs", [{}, {"blocks": 6}, {"gate": "min24"}])
def test_bias_at_t_ignores_every_target_after_t_minus_1(kwargs):
    forecast, observed = _series()
    gate = storm_gate(pd.Series(np.where(np.arange(len(forecast)) % 50 < 5, -60.0, -10.0), index=forecast.index))
    kw = {**kwargs, "gate": gate} if "gate" in kwargs else kwargs
    base = decaying_bias(forecast, observed, 0.1, **kw)
    t = 120
    changed_obs, changed_fc = observed.copy(), forecast.copy()
    # Row t-1 has target t (the unsettled newest hour); rows t-1 .. end are changed, targets t .. end.
    changed_obs.iloc[t - 1 :] += 1000.0
    changed_fc.iloc[t - 1 :] -= 1000.0
    after = decaying_bias(changed_fc, changed_obs, 0.1, **kw)
    assert np.allclose(base.iloc[: t + 1], after.iloc[: t + 1])
    assert not np.allclose(base.iloc[t + 1 :], after.iloc[t + 1 :])


def test_recursion_matches_the_formula_with_the_delay():
    hours = pd.date_range("2018-01-01", periods=5, freq="h")
    observed = pd.Series(0.0, index=hours)
    forecast = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=hours)
    b = decaying_bias(forecast, observed, 0.5)
    after = [0.5, 1.25, 2.125, 3.0625]
    assert list(b) == [0.0, 0.0, after[0], after[1], after[2]]
    assert list(correct(forecast, observed, 0.5)) == list(forecast - b)


def test_missing_rows_carry_the_estimate_and_keep_the_delay_in_hours():
    forecast, observed = _series(50)
    full = decaying_bias(forecast, observed, 0.2)
    dropped = forecast.drop(forecast.index[20:23])
    b = decaying_bias(dropped, observed, 0.2)
    assert np.allclose(b.iloc[:20], full.iloc[:20])
    # Row 23 uses errors up to row 21; rows 20 and 21 are missing, so b equals full b after row 19.
    assert b.loc[forecast.index[23]] == pytest.approx(full.loc[forecast.index[21]])


def test_constant_bias_is_learned_and_removed():
    hours = pd.date_range("2018-01-01", periods=500, freq="h")
    observed = pd.Series(np.sin(np.arange(500) / 10), index=hours)
    forecast = observed + 3.0
    fixed = correct(forecast, observed, 0.1)
    assert np.allclose(fixed.iloc[-100:], observed.iloc[-100:], atol=1e-6)


def test_blocks_keep_one_estimate_per_ut_block():
    hours = pd.date_range("2018-01-01", periods=24 * 20, freq="h")
    observed = pd.Series(0.0, index=hours)
    forecast = pd.Series(np.where(hours.hour < 6, 4.0, 0.0), index=hours)
    b = decaying_bias(forecast, observed, 0.2, blocks=6)
    late = b.iloc[-48:]
    assert (late[late.index.hour < 6] > 3.9).all()
    assert (late[late.index.hour >= 6].abs() < 1e-12).all()
    with pytest.raises(ValueError):
        decaying_bias(forecast, observed, 0.2, blocks=5)


def test_gate_neither_updates_nor_applies():
    hours = pd.date_range("2018-01-01", periods=10, freq="h")
    observed = pd.Series(0.0, index=hours)
    forecast = pd.Series([1, 1, 1, 50, 50, 50, 1, 1, 1, 1], index=hours, dtype=float)
    gate = pd.Series([False] * 3 + [True] * 3 + [False] * 4, index=hours)
    b = decaying_bias(forecast, observed, 0.5, gate=gate)
    assert (b[gate] == 0).all()
    assert b.max() < 1.0  # the large errors of the gated rows never entered b


def test_bad_arguments_are_refused():
    forecast, observed = _series(10)
    for w in (0, 1.5):
        with pytest.raises(ValueError):
            decaying_bias(forecast, observed, w)
    with pytest.raises(ValueError):
        decaying_bias(forecast, observed, 0.1, delay=0)


def test_onset_hours_marks_the_first_hours_after_a_quiet_spell():
    y = pd.Series([-10.0] * 30 + [-60.0] * 10 + [-10.0] * 5 + [-70.0] * 3)
    onset = onset_hours(y)
    assert onset.sum() == 6 and onset[30:36].all()  # the second fall follows only 5 quiet hours
