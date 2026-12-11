"""L1 monitor position of issue 135: only records of hour t reach row t, and the option is off by default."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oculstorm import monitor_position as mp
from oculstorm.features import build_features

SPEC = importlib.util.spec_from_file_location("train_xgb", Path(__file__).resolve().parent.parent / "scripts" / "train_xgb.py")
train_xgb = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(train_xgb)


def _records(hours: int = 48, seed: int = 0) -> pd.DataFrame:
    """5 minute records of a slowly moving monitor, Wind first, then ACE."""
    times = pd.date_range("2018-03-01", periods=hours * 12, freq="5min")
    rng = np.random.default_rng(seed)
    step = np.arange(len(times))
    return pd.DataFrame({
        "imf_id": np.where(step < len(times) // 2, mp.WIND, mp.ACE).astype(float),
        "x": 230 + 0.01 * step + rng.normal(0, 0.1, len(times)),
        "y": 60 * np.sin(step / 500) + rng.normal(0, 0.1, len(times)),
        "z": 10 * np.cos(step / 700) + rng.normal(0, 0.1, len(times)),
    }, index=times)


def _line(t: pd.Timestamp, imf_id: int, x: float, y: float, z: float) -> str:
    """One fixed width HRO line with the IMF ID and the spacecraft position, filler elsewhere."""
    head = f"{t.year:4d}{t.day_of_year:4d}{t.hour:3d}{t.minute:3d}{imf_id:3d}{imf_id:3d}"
    return head.ljust(mp.POSITION["x"].start) + f"{x:8.2f}{y:8.2f}{z:8.2f}" + " " * 54 + "\n"


def _hourly(hours: int = 48) -> pd.DataFrame:
    index = pd.date_range("2018-03-01", periods=hours, freq="h")
    rng = np.random.default_rng(1)
    columns = ["dst", "bz_gsm", "by_gsm", "b_mag_avg", "flow_speed", "proton_density", "flow_pressure",
               "electric_field", "proton_temp", "f107"]
    df = pd.DataFrame(rng.normal(0, 1, (hours, len(columns))), index=index, columns=columns)
    df["flow_speed"], df["flow_pressure"] = 400 + df["flow_speed"], 2 + 0.1 * df["flow_pressure"]
    return df


def test_parse_lines_reads_the_position_and_drops_fill():
    t0 = pd.Timestamp("2018-02-03 04:55")
    lines = [_line(t0, 71, 230.5, -30.25, 4.0), _line(t0 + pd.Timedelta("5min"), 99, 9999.99, 9999.99, 9999.99)]
    out = mp.parse_lines(lines)
    assert list(out.index) == [t0, t0 + pd.Timedelta("5min")]
    assert out.iloc[0].tolist() == [71.0, 230.5, -30.25, 4.0]
    assert out.iloc[1].isna().all()


def test_hourly_position_matches_its_definition():
    records = _records()
    out = mp.hourly_position(records)
    hour = pd.Timestamp("2018-03-01 05:00")
    inside = records[(records.index >= hour) & (records.index < hour + pd.Timedelta("1h"))]
    assert out.loc[hour, "sc_x"] == pytest.approx(inside["x"].mean())
    assert out.loc[hour, "sc_rperp"] == pytest.approx(np.hypot(inside["y"], inside["z"]).mean())
    assert out.loc[hour, "imf_spacecraft"] == mp.WIND
    assert out["imf_spacecraft"].iloc[-1] == mp.ACE


@pytest.mark.parametrize("cut_minute", [0, 5, 30, 55])
def test_changing_any_record_after_hour_t_leaves_row_t_unchanged(cut_minute):
    records = _records()
    cut = pd.Timestamp("2018-03-01 10:00")
    out = mp.hourly_position(records)
    changed = records.copy()
    after = changed.index >= cut + pd.Timedelta(minutes=cut_minute)
    changed.loc[after, ["x", "y", "z"]] = 900.0
    changed.loc[after, "imf_id"] = mp.ACE
    out_changed = mp.hourly_position(changed)
    past = out.index < cut
    pd.testing.assert_frame_equal(out[past], out_changed.loc[out.index[past]])
    assert not out.loc[cut + pd.Timedelta("1h"):].equals(out_changed.loc[cut + pd.Timedelta("1h"):])


def test_build_features_row_t_ignores_records_after_hour_t():
    df, records = _hourly(), _records()
    cut = pd.Timestamp("2018-03-01 20:00")
    changed = records.copy()
    changed.loc[changed.index >= cut, ["x", "y", "z"]] = -500.0
    X, _ = build_features(df, monitor_position=mp.hourly_position(records))
    X_c, _ = build_features(df, monitor_position=mp.hourly_position(changed))
    past = X.index < cut
    pd.testing.assert_frame_equal(X[past], X_c[past])
    assert not X.loc[X.index >= cut, "sc_rperp"].equals(X_c.loc[X_c.index >= cut, "sc_rperp"])


def test_build_features_is_off_by_default_and_adds_only_the_two_columns():
    df = _hourly()
    X, y = build_features(df)
    assert not set(mp.FEATURES) & set(X.columns)
    position = mp.hourly_position(_records())
    X_p, y_p = build_features(df, monitor_position=position)
    assert sorted(set(X_p.columns) - set(X.columns)) == sorted(mp.FEATURES)
    pd.testing.assert_frame_equal(X_p[X.columns], X)
    pd.testing.assert_series_equal(y_p, y)
    np.testing.assert_allclose(X_p["sc_rperp"], position["sc_rperp"].reindex(X_p.index), rtol=1e-6)


def test_position_is_nan_where_the_imf_is_missing():
    df = _hourly()
    hour = pd.Timestamp("2018-03-01 12:00")
    df.loc[hour, "bz_gsm"] = np.nan
    X, _ = build_features(df, monitor_position=mp.hourly_position(_records()))
    assert X.loc[hour, ["sc_x", "sc_rperp"]].isna().all()
    assert X.drop(index=hour)[["sc_x", "sc_rperp"]].notna().all().all()


def test_position_needs_the_solar_wind():
    with pytest.raises(ValueError):
        build_features(_hourly(), use_solar_wind=False, monitor_position=mp.hourly_position(_records()))


def test_test_years_are_never_downloaded(tmp_path):
    with pytest.raises(ValueError):
        mp.download_year(2021, tmp_path)
    assert not (tmp_path / "omni_5min2021.asc").exists()


def test_from_gse_and_buckets():
    gse = pd.DataFrame({"x_gse": [230.0, 240.0], "y_gse": [30.0, -60.0], "z_gse": [40.0, 80.0]})
    out = mp.from_gse(gse)
    assert out["sc_rperp"].tolist() == [50.0, 100.0] and out["sc_x"].tolist() == [230.0, 240.0]
    masks = mp.bucket_masks([10.0, 50.0, 100.0, np.nan])
    assert [m.tolist() for m in masks.values()] == [[True, False, False, False], [False, True, False, False],
                                                    [False, False, True, False]]


def test_monitor_position_is_off_by_default_and_needs_validation_only():
    parser = train_xgb.build_parser()
    assert not parser.parse_args([]).monitor_position
    assert parser.parse_args(["--monitor-position", "--validation-only"]).monitor_position
