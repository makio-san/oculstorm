"""End of hour SYM-H features of issue 120: only minutes of hour t reach row t."""
import numpy as np
import pandas as pd
import pytest

from oculstorm import symh
from oculstorm.features import build_features


def _minutes(hours: int = 48, seed: int = 0) -> pd.Series:
    times = pd.date_range("2018-03-01", periods=hours * 12, freq="5min")
    rng = np.random.default_rng(seed)
    return pd.Series(np.cumsum(rng.normal(0, 2, len(times))) - 20, index=times, name="symh")


def _record(t: pd.Timestamp, value: int) -> str:
    """One fixed width HRO line with `value` in the SYM/H field and filler elsewhere."""
    head = f"{t.year:4d}{t.day_of_year:4d}{t.hour:3d}{t.minute:3d}{51:3d}{51:3d}"
    return head.ljust(symh.SYMH_COLUMNS.start) + f"{value:6d}" + "     0    0\n"


def test_parse_lines_reads_the_symh_field_and_drops_fill():
    t0 = pd.Timestamp("2018-02-03 04:55")
    series = symh.parse_lines([_record(t0, -17), _record(t0 + pd.Timedelta("5min"), 99999)])
    assert list(series.index) == [t0, t0 + pd.Timedelta("5min")]
    assert series.iloc[0] == -17 and np.isnan(series.iloc[1])


def test_features_match_their_definitions():
    minutes = _minutes()
    out = symh.end_of_hour_features(minutes)
    hour = pd.Timestamp("2018-03-01 05:00")
    inside = minutes[(minutes.index >= hour) & (minutes.index < hour + pd.Timedelta("1h"))]
    assert out.loc[hour, "symh_mean60"] == pytest.approx(inside.mean())
    assert out.loc[hour, "symh_end"] == pytest.approx(inside.iloc[-3:].mean() - inside.mean())
    last = inside.iloc[-6:]
    x = (last.index.minute + 2.5) / 60
    assert out.loc[hour, "symh_slope30"] == pytest.approx(np.polyfit(x, last.to_numpy(), 1)[0])


@pytest.mark.parametrize("cut_minute", [0, 5, 30, 55])
def test_changing_any_minute_after_hour_t_leaves_row_t_unchanged(cut_minute):
    minutes = _minutes()
    cut = pd.Timestamp("2018-03-01 10:00")
    out = symh.end_of_hour_features(minutes)
    changed = minutes.copy()
    changed[changed.index >= cut + pd.Timedelta(minutes=cut_minute)] = 500.0
    out_changed = symh.end_of_hour_features(changed)
    past = out.index < cut
    pd.testing.assert_frame_equal(out[past], out_changed.loc[out.index[past]])
    assert not out.loc[cut + pd.Timedelta("1h"):].equals(out_changed.loc[cut + pd.Timedelta("1h"):])


def test_too_few_records_give_nan():
    minutes = _minutes()
    hour = pd.Timestamp("2018-03-01 07:00")
    minutes[(minutes.index >= hour + pd.Timedelta("40min")) & (minutes.index < hour + pd.Timedelta("1h"))] = np.nan
    out = symh.end_of_hour_features(minutes)
    assert np.isnan(out.loc[hour, "symh_end"]) and np.isnan(out.loc[hour, "symh_slope30"])
    assert not np.isnan(out.loc[hour, "symh_mean60"])


def test_test_years_are_never_downloaded(tmp_path):
    with pytest.raises(ValueError):
        symh.download_year(2021, tmp_path)
    assert symh.YEARS[-1] == 2020


def _hourly(hours: int = 48) -> pd.DataFrame:
    index = pd.date_range("2018-03-01", periods=hours, freq="h")
    rng = np.random.default_rng(1)
    columns = ["dst", "bz_gsm", "by_gsm", "b_mag_avg", "flow_speed", "proton_density", "flow_pressure",
               "electric_field", "proton_temp", "f107"]
    df = pd.DataFrame(rng.normal(0, 1, (hours, len(columns))), index=index, columns=columns)
    df["flow_speed"], df["flow_pressure"] = 400 + df["flow_speed"], 2 + 0.1 * df["flow_pressure"]
    return df


def test_build_features_is_off_by_default_and_adds_only_the_two_columns():
    df = _hourly()
    X, y = build_features(df)
    assert not any(c.startswith("symh") for c in X.columns)
    feats = symh.end_of_hour_features(_minutes())
    X_s, y_s = build_features(df, symh=feats)
    assert sorted(set(X_s.columns) - set(X.columns)) == ["symh_end", "symh_slope30"]
    pd.testing.assert_frame_equal(X_s[X.columns], X)
    pd.testing.assert_series_equal(y_s, y)
    np.testing.assert_allclose(X_s["symh_end"], feats["symh_end"].reindex(X_s.index), rtol=1e-6)


def test_build_features_row_t_ignores_minutes_after_hour_t():
    df, minutes = _hourly(), _minutes()
    cut = pd.Timestamp("2018-03-01 20:00")
    changed = minutes.copy()
    changed[changed.index >= cut] = -400.0
    X, _ = build_features(df, symh=symh.end_of_hour_features(minutes))
    X_c, _ = build_features(df, symh=symh.end_of_hour_features(changed))
    past = X.index < cut
    pd.testing.assert_frame_equal(X[past], X_c[past])
