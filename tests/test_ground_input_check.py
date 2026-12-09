"""Issue 127 step 1: the input check of the cleaned ground rebuild on 2010 to 2016, offline."""
import numpy as np
import pandas as pd
import pytest

from oculstorm import ground_dst, ground_input_check as check


def fake_hourly(start, end, seed=0):
    index = pd.date_range(start, end, freq="h", inclusive="left")
    rng = np.random.default_rng(seed)
    return {name: pd.Series(rng.normal(size=len(index)).cumsum(), index=index) for name in ground_dst.STATIONS}


def settled_series(end="2018-01-01"):
    index = pd.date_range("2009-06-01", end, freq="h", inclusive="left")
    return pd.Series(np.random.default_rng(3).normal(-15, 20, size=len(index)), index=index)


def test_cross_fitted_scale_comes_from_the_other_block():
    hours = pd.date_range("2010-01-01", "2017-01-01", freq="h", inclusive="left")
    settled = pd.Series(np.random.default_rng(0).normal(size=len(hours)).cumsum(), index=hours)
    change = (settled - settled.shift(1)) / np.where(hours < pd.Timestamp("2013-01-01"), 2.0, 4.0)
    rebuilt, scales = check.cross_fitted_rebuild(settled, change)
    assert scales["fit 2010-2012, score 2013-2016"] == pytest.approx(2.0)
    assert scales["fit 2013-2016, score 2010-2012"] == pytest.approx(4.0)
    t = hours.get_loc(pd.Timestamp("2014-05-01 10:00"))
    assert rebuilt.iloc[t] == pytest.approx(settled.iloc[t - 1] + 2.0 * change.iloc[t])


def test_run_reads_no_hour_from_2017_on(monkeypatch):
    monkeypatch.setattr(check, "station_hours", lambda cache, start, end: fake_hourly(start, end))
    settled = settled_series()
    base = check.run(settled, cache=None)
    changed = settled.copy()
    changed[changed.index >= "2017-01-01"] += 1000.0
    assert check.run(changed, cache=None) == base


def test_gate_needs_both_conditions():
    hours = pd.date_range("2010-01-01", periods=6, freq="h")
    settled = pd.Series([-10, -60, -70, -20, -80, -5], index=hours, dtype=float)
    small = pd.Series([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], index=hours)
    big = pd.Series([0.0, 3.0, 3.0, 0.0, 3.0, 0.0], index=hours)
    assert check.gate({check.CLEANED: small, check.PREVIOUS: big}, settled)["passed"]
    worse_in_storms = pd.Series([0.0, 4.0, 4.0, 0.0, 4.0, 0.0], index=hours)
    result = check.gate({check.CLEANED: worse_in_storms, check.PREVIOUS: big}, settled)
    assert result["a_passed"] and not result["b_passed"] and not result["passed"]
