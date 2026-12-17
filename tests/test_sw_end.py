"""End of hour solar wind drivers of issue 190: only records of hour t reach row t."""
import numpy as np
import pandas as pd
import pytest

from oculstorm import sw_end, symh
from oculstorm.features import SW_END_FEATURES, build_features


def _records(hours: int = 48, seed: int = 0) -> pd.DataFrame:
    times = pd.date_range("2018-03-01", periods=hours * 12, freq="5min")
    rng = np.random.default_rng(seed)
    n = len(times)
    return pd.DataFrame({
        "by_gsm": rng.normal(0, 4, n),
        "bz_gsm": np.cumsum(rng.normal(0, 1, n)) / 3,
        "flow_speed": 450 + np.cumsum(rng.normal(0, 2, n)),
        "flow_pressure": 2 + np.abs(rng.normal(0, 1, n)),
        "symh": np.cumsum(rng.normal(0, 2, n)) - 20,
    }, index=times)


def _line(t: pd.Timestamp, by: float, bz: float, v: float, p: float, h: int) -> str:
    """One fixed width HRO line with the given fields and filler elsewhere."""
    line = list(f"{t.year:4d}{t.day_of_year:4d}{t.hour:3d}{t.minute:3d}".ljust(300))
    for (cut, _), text in zip(sw_end.FIELDS.values(), (f"{by:8.2f}", f"{bz:8.2f}", f"{v:8.1f}", f"{p:6.2f}", f"{h:6d}")):
        line[cut] = list(text)
    return "".join(line) + "\n"


def test_parse_lines_reads_the_fields_and_drops_fill():
    t0 = pd.Timestamp("2018-02-03 04:55")
    t1 = t0 + pd.Timedelta("5min")
    out = sw_end.parse_lines([_line(t0, 1.5, -3.25, 512.3, 4.44, -17), _line(t1, 9999.99, 9999.99, 99999.9, 99.99, 99999)])
    assert list(out.index) == [t0, t1]
    assert out.loc[t0].tolist() == pytest.approx([1.5, -3.25, 512.3, 4.44, -17])
    assert out.loc[t1].isna().all()


def test_features_match_their_definitions():
    records = _records()
    out = sw_end.end_of_hour_features(records)
    hour = pd.Timestamp("2018-03-01 05:00")
    inside = records[(records.index >= hour) & (records.index < hour + pd.Timedelta("1h"))]
    terms = sw_end.drivers(inside)
    vbs = inside["flow_speed"] * (-inside["bz_gsm"]).clip(lower=0) * 1e-3
    np.testing.assert_allclose(terms["vbs"], vbs)
    for name in sw_end.END:
        assert out.loc[hour, f"{name}_end"] == pytest.approx(terms[name].iloc[-3:].mean() - terms[name].mean())
    x = (inside.index.minute[-6:] + 2.5) / 60
    for name in sw_end.SLOPE:
        assert out.loc[hour, f"{name}_slope30"] == pytest.approx(np.polyfit(x, terms[name].iloc[-6:].to_numpy(), 1)[0])
    assert out.loc[hour, "bz_mean60"] == pytest.approx(inside["bz_gsm"].mean())
    pd.testing.assert_frame_equal(out[["symh_end", "symh_slope30"]], symh.end_of_hour_features(records["symh"])[["symh_end", "symh_slope30"]],
                                  check_names=False)


def test_newell_matches_the_hourly_coupling_formula():
    from oculstorm.features import _coupling

    records = _records()
    np.testing.assert_allclose(sw_end.drivers(records)["newell"], _coupling(records)["newell"])


@pytest.mark.parametrize("cut_minute", [0, 5, 30, 55])
def test_changing_any_record_after_hour_t_leaves_row_t_unchanged(cut_minute):
    records = _records()
    cut = pd.Timestamp("2018-03-01 10:00")
    out = sw_end.end_of_hour_features(records)
    changed = records.copy()
    changed[changed.index >= cut + pd.Timedelta(minutes=cut_minute)] = [9.0, -40.0, 900.0, 30.0, -400.0]
    out_changed = sw_end.end_of_hour_features(changed)
    past = out.index < cut
    pd.testing.assert_frame_equal(out[past], out_changed.loc[out.index[past]])
    assert not out.loc[cut + pd.Timedelta("1h"):].equals(out_changed.loc[cut + pd.Timedelta("1h"):])


def test_too_few_records_give_nan():
    records = _records()
    hour = pd.Timestamp("2018-03-01 07:00")
    records.loc[(records.index >= hour + pd.Timedelta("40min")) & (records.index < hour + pd.Timedelta("1h")), "bz_gsm"] = np.nan
    out = sw_end.end_of_hour_features(records)
    for name in ("bz_end", "vbs_end", "newell_end", "bz_slope30", "vbs_slope30"):
        assert np.isnan(out.loc[hour, name]), name
    assert not np.isnan(out.loc[hour, "pressure_end"]) and not np.isnan(out.loc[hour, "bz_mean60"])


def test_test_years_are_never_downloaded(tmp_path):
    with pytest.raises(ValueError):
        sw_end.download_year(2021, tmp_path)
    assert sw_end.YEARS[-1] == 2020


def test_alignment_peaks_at_lag_zero_when_the_hours_agree():
    hours = pd.date_range("2018-01-01", periods=2000, freq="h")
    rng = np.random.default_rng(0)
    bz = pd.Series(rng.normal(0, 3, len(hours)), index=hours)
    frame = pd.DataFrame({"bz_mean60": bz + rng.normal(0, 0.3, len(hours))}, index=hours)
    check = sw_end.alignment(frame, bz)
    assert check[0] > 0.9 and abs(check[-1]) < 0.1 and abs(check[1]) < 0.1


def _hourly(hours: int = 48) -> pd.DataFrame:
    index = pd.date_range("2018-03-01", periods=hours, freq="h")
    rng = np.random.default_rng(1)
    columns = ["dst", "bz_gsm", "by_gsm", "b_mag_avg", "flow_speed", "proton_density", "flow_pressure",
               "electric_field", "proton_temp", "f107"]
    df = pd.DataFrame(rng.normal(0, 1, (hours, len(columns))), index=index, columns=columns)
    df["flow_speed"], df["flow_pressure"] = 400 + df["flow_speed"], 2 + 0.1 * df["flow_pressure"]
    return df


def test_build_features_is_off_by_default_and_adds_only_the_six_columns():
    df = _hourly()
    X, y = build_features(df)
    assert not set(SW_END_FEATURES) & set(X.columns)
    feats = sw_end.end_of_hour_features(_records())
    X_s, y_s = build_features(df, sw_end=feats)
    assert sorted(set(X_s.columns) - set(X.columns)) == sorted(SW_END_FEATURES)
    pd.testing.assert_frame_equal(X_s[X.columns], X)
    pd.testing.assert_series_equal(y_s, y)
    np.testing.assert_allclose(X_s["bz_end"], feats["bz_end"].reindex(X_s.index), rtol=1e-6)
    with pytest.raises(ValueError):
        build_features(df, use_solar_wind=False, sw_end=feats)


def test_build_features_row_t_ignores_records_after_hour_t():
    df, records = _hourly(), _records()
    cut = pd.Timestamp("2018-03-01 20:00")
    changed = records.copy()
    changed[changed.index >= cut] = [9.0, -40.0, 900.0, 30.0, -400.0]
    X, _ = build_features(df, sw_end=sw_end.end_of_hour_features(records))
    X_c, _ = build_features(df, sw_end=sw_end.end_of_hour_features(changed))
    past = X.index < cut
    pd.testing.assert_frame_equal(X[past], X_c[past])
