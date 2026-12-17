"""Issue 196: Dst trend columns that end at the last settled hour, or no trend columns.

The option is off by default, never looks past hour t and, in the settled and none layouts,
never reads Dst(t) through a difference column.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oculstorm.augment import newest_hour_error
from oculstorm.features import build_features

SPEC = importlib.util.spec_from_file_location("train_xgb_dst_trend", Path(__file__).resolve().parent.parent / "scripts" / "train_xgb.py")
train_xgb = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(train_xgb)

# Overwriting future hours with -1234 gives a negative flow pressure, so sqrt_pressure warns there.
NEGATIVE_PRESSURE = pytest.mark.filterwarnings("ignore:invalid value encountered in sqrt:RuntimeWarning")


def _table(start="2016-06-01", end="2017-03-01") -> pd.DataFrame:
    hours = pd.date_range(start, end, freq="h")
    rng = np.random.default_rng(3)
    n = len(hours)
    df = pd.DataFrame({c: rng.normal(size=n) for c in ["bz_gsm", "by_gsm", "b_mag_avg", "proton_density", "proton_temp", "electric_field"]}, index=hours)
    df["flow_speed"] = 400 + 50 * rng.random(n)
    df["flow_pressure"] = 2 + rng.random(n)
    df["f107"] = 100.0
    df["dst"] = -20 + 15 * np.sin(np.arange(n) / 40) + rng.normal(0, 2, n)
    return df


def test_default_is_the_production_layout():
    args = train_xgb.build_parser().parse_args([])
    assert args.dst_trend == "t"
    df = _table()
    X, y = build_features(df)
    Xt, yt = build_features(df, dst_trend="t")
    assert X.equals(Xt) and y.equals(yt)
    dst = df["dst"]
    np.testing.assert_allclose(X["dst_diff1"], (dst - dst.shift(1)).loc[X.index].astype("float32"))
    np.testing.assert_allclose(X["dst_diff3"], (dst - dst.shift(3)).loc[X.index].astype("float32"))


def test_settled_layout_ends_at_t_minus_1_and_keeps_every_other_column():
    df = _table()
    X, y = build_features(df)
    Xs, ys = build_features(df, dst_trend="settled")
    assert list(Xs.columns) == list(X.columns) and ys.equals(y)
    dst = df["dst"]
    np.testing.assert_allclose(Xs["dst_diff1"], (dst.shift(1) - dst.shift(2)).loc[X.index].astype("float32"))
    np.testing.assert_allclose(Xs["dst_diff3"], (dst.shift(1) - dst.shift(4)).loc[X.index].astype("float32"))
    other = [c for c in X.columns if c not in ("dst_diff1", "dst_diff3")]
    assert Xs[other].equals(X[other])
    # The settled differences of row t are the production differences of row t-1.
    pd.testing.assert_series_equal(Xs["dst_diff1"].iloc[1:], X["dst_diff1"].shift(1).iloc[1:])


def test_none_layout_drops_only_the_two_differences():
    df = _table()
    X, _ = build_features(df)
    Xn, _ = build_features(df, dst_trend="none")
    assert list(Xn.columns) == [c for c in X.columns if c not in ("dst_diff1", "dst_diff3")]
    assert Xn.equals(X[list(Xn.columns)])


@pytest.mark.parametrize("layout", ["settled", "none"])
def test_an_error_on_dst_t_leaves_the_trend_columns_unchanged(layout):
    df = _table()
    X, _ = build_features(df, dst_trend=layout)
    error = pd.Series(37.0, index=df.index)  # Dst(t) as seen from every row is 37 nT off
    Xe, _ = build_features(df, dst_trend=layout, newest_dst_error=error)
    for name in [c for c in ("dst_diff1", "dst_diff3") if c in X]:
        assert Xe[name].equals(X[name])
    assert np.allclose(Xe["dst_lag0"] - X["dst_lag0"], 37.0, atol=1e-3)


def test_settled_differences_ignore_the_newest_hour_value():
    df = _table()
    cut = pd.Timestamp("2016-11-10 12:00")
    X, _ = build_features(df, dst_trend="settled", require_target=False)
    changed = df.copy()
    changed.loc[cut, "dst"] = -999.0
    Xc, _ = build_features(changed, dst_trend="settled", require_target=False)
    for name in ("dst_diff1", "dst_diff3"):
        assert Xc.loc[cut, name] == X.loc[cut, name]
    assert Xc.loc[cut, "dst_lag0"] != X.loc[cut, "dst_lag0"]


def test_newest_error_reaches_the_differences_only_in_the_production_layout():
    df = _table()
    error = newest_hour_error(df.index, seed=7)
    X, _ = build_features(df)
    Xe, _ = build_features(df, newest_dst_error=error)
    assert not np.allclose(Xe["dst_diff1"].iloc[5:], X["dst_diff1"].iloc[5:])
    Xs, _ = build_features(df, dst_trend="settled")
    Xse, _ = build_features(df, dst_trend="settled", newest_dst_error=error)
    assert Xse[["dst_diff1", "dst_diff3"]].equals(Xs[["dst_diff1", "dst_diff3"]])


@pytest.mark.parametrize("layout", ["t", "settled", "none"])
@NEGATIVE_PRESSURE
def test_dst_trend_features_do_not_depend_on_the_future(layout):
    df = _table()
    cut = pd.Timestamp("2016-11-10 12:00")
    X, _ = build_features(df, dst_trend=layout, require_target=False)
    corrupted = df.copy()
    corrupted.loc[corrupted.index > cut] = -1234.0
    Xc, _ = build_features(corrupted, dst_trend=layout, require_target=False)
    past = X[X.index <= cut]
    assert past.equals(Xc.loc[past.index])


def test_unknown_layout_is_refused():
    with pytest.raises(ValueError):
        build_features(_table(), dst_trend="later")


@pytest.mark.parametrize("argv", [
    ["--dst-trend", "settled"],
    ["--dst-trend", "none"],
    ["--dst-trend", "settled", "--validation-only", "--dst-newest-noise", "1"],
    ["--dst-trend", "none", "--validation-only", "--dst-skip", "1"],
    ["--dst-trend", "settled", "--validation-only", "--dst-offset-aug", "1"],
])
def test_cli_needs_validation_only_and_refuses_dst_augmentations(argv, monkeypatch):
    monkeypatch.setattr("sys.argv", ["train_xgb.py", *argv])
    with pytest.raises(SystemExit):
        train_xgb.main()
