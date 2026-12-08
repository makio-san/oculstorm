"""GFZ Hp30 features of issue 136: only half hours that start at or before t:00 reach row t."""
import numpy as np
import pandas as pd
import pytest

from oculstorm import hp30
from oculstorm.features import build_features


def _halves(hours: int = 72, seed: int = 0) -> pd.Series:
    times = pd.date_range("2018-03-01", periods=hours * 2, freq="30min")
    rng = np.random.default_rng(seed)
    return pd.Series(np.round(rng.uniform(0, 6, len(times)), 3), index=times, name="hp30")


def _line(t: pd.Timestamp, value: float) -> str:
    """One line of the GFZ Hp30 file format (days columns are filler)."""
    hours = t.hour + t.minute / 60
    return f"{t.year:4d} {t.month:02d} {t.day:02d} {hours:04.1f} {hours + 0.25:05.2f} 12345.00000 12345.01042 {value:6.3f}   27 0\n"


def test_parse_lines_reads_start_times_and_missing_values():
    t0 = pd.Timestamp("2018-02-03 04:30")
    lines = ["# header\n", _line(t0, 3.333), _line(t0 + pd.Timedelta("30min"), -1.0)]
    series = hp30.parse_lines(lines)
    assert list(series.index) == [t0, t0 + pd.Timedelta("30min")]
    assert series.iloc[0] == pytest.approx(3.333) and np.isnan(series.iloc[1])


def test_parse_lines_stops_before_the_test_years():
    times = pd.date_range("2020-12-31 22:00", periods=8, freq="30min")
    lines = [_line(t, 2.0) for t in times]
    lines.append("not a valid line, never reached\n")
    series = hp30.parse_lines(lines)
    assert series.index.max() < pd.Timestamp("2021-01-01")
    assert len(series) == 4


def test_features_match_their_definitions():
    halves = _halves()
    out = hp30.hourly_features(halves)
    t = pd.Timestamp("2018-03-02 10:00")
    assert out.loc[t, "hp30_last"] == pytest.approx(halves[t])
    assert out.loc[t, "hp30_max3"] == pytest.approx(halves[t - pd.Timedelta("150min"):t].max())
    assert out.loc[t, "hp30_mean6"] == pytest.approx(halves[t - pd.Timedelta("330min"):t].mean())
    assert len(halves[t - pd.Timedelta("150min"):t]) == 6 and len(halves[t - pd.Timedelta("330min"):t]) == 12
    assert (out.index.minute == 0).all()


@pytest.mark.parametrize("offset", ["30min", "60min", "90min", "6h"])
def test_changing_any_half_hour_from_t30_on_leaves_row_t_unchanged(offset):
    halves = _halves()
    t = pd.Timestamp("2018-03-02 10:00")
    out = hp30.hourly_features(halves)
    changed = halves.copy()
    changed[changed.index >= t + pd.Timedelta(offset)] = 9.0
    out_changed = hp30.hourly_features(changed)
    upto = out.index <= t
    pd.testing.assert_frame_equal(out[upto], out_changed.loc[out.index[upto]])


def test_the_interval_starting_t00_does_reach_row_t():
    halves = _halves()
    t = pd.Timestamp("2018-03-02 10:00")
    changed = halves.copy()
    changed[t] = 9.0
    assert hp30.hourly_features(changed).loc[t, "hp30_last"] == 9.0


def test_build_features_adds_hp30_without_looking_past_t():
    hours = pd.date_range("2018-03-01", periods=72, freq="h")
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"dst": rng.normal(-20, 10, len(hours)), "f107": 100.0}, index=hours)
    halves = _halves()
    X, _ = build_features(df, use_solar_wind=False, hp30=hp30.hourly_features(halves))
    X_plain, _ = build_features(df, use_solar_wind=False)
    assert set(X.columns) - set(X_plain.columns) == set(hp30.FEATURES)
    t = pd.Timestamp("2018-03-02 10:00")
    changed = halves.copy()
    changed[changed.index >= t + pd.Timedelta("30min")] = 9.0
    X_changed, _ = build_features(df, use_solar_wind=False, hp30=hp30.hourly_features(changed))
    pd.testing.assert_frame_equal(X.loc[:t], X_changed.loc[:t])
    assert not X.loc[t + pd.Timedelta("1h"):].equals(X_changed.loc[t + pd.Timedelta("1h"):])


def test_missing_half_hours_give_nan_only_when_the_whole_window_is_missing():
    halves = _halves()
    t = pd.Timestamp("2018-03-02 10:00")
    halves[t] = np.nan
    out = hp30.hourly_features(halves)
    assert np.isnan(out.loc[t, "hp30_last"])
    assert np.isfinite(out.loc[t, "hp30_max3"]) and np.isfinite(out.loc[t, "hp30_mean6"])
