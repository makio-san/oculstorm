"""Storm specialist routing of issue 171: quiet hours keep production, the gate looks at row t only."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oculstorm.regime import SOFT_WEIGHT, active_hours, route
from oculstorm.shrink import quiet_condition

SPEC = importlib.util.spec_from_file_location("train_xgb", Path(__file__).resolve().parent.parent / "scripts" / "train_xgb.py")
train_xgb = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(train_xgb)


def test_active_hours_are_the_complement_of_the_quiet_condition():
    X = pd.DataFrame({"dst_lag0": [-10.0, -40.0, -10.0, -10.0, np.nan], "dst_min24": [-20.0, -40.0, -60.0, -20.0, -20.0],
                      "vbs_mean3": [0.1, 0.1, 0.1, 2.0, 0.1]})
    expected = ~quiet_condition(X["dst_lag0"], X["dst_min24"], X["vbs_mean3"])
    assert active_hours(X).tolist() == expected.tolist() == [False, True, True, True, True]


def test_active_hours_need_the_gate_columns():
    with pytest.raises(KeyError):
        active_hours(pd.DataFrame({"dst_lag0": [0.0], "dst_min24": [0.0]}))


def test_active_hours_depend_on_row_t_only():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"dst_lag0": rng.normal(-30, 20, 200), "dst_min24": rng.normal(-50, 20, 200), "vbs_mean3": rng.uniform(0, 1, 200)})
    changed = X.copy()
    changed.iloc[100:] = -500.0  # every later hour turns into a deep storm
    assert (active_hours(X)[:100] == active_hours(changed)[:100]).all()


def test_route_keeps_production_in_quiet_hours():
    production, specialist = np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0])
    active = np.array([False, True, False])
    assert route(production, specialist, active, "hard").tolist() == [1.0, 20.0, 3.0]
    soft = route(production, specialist, active, "soft")
    assert soft.tolist() == [1.0, SOFT_WEIGHT * 20 + (1 - SOFT_WEIGHT) * 2, 3.0]
    with pytest.raises(ValueError):
        route(production, specialist, active, "other")


def test_regime_split_is_off_by_default_and_needs_validation_only():
    parser = train_xgb.build_parser()
    assert parser.parse_args([]).regime_split is None
    assert parser.parse_args(["--regime-split", "soft", "--validation-only"]).regime_split == "soft"


def test_fit_specialist_uses_active_train_rows_only():
    hours = pd.date_range("2016-10-01", "2021-01-10", freq="h")
    rng = np.random.default_rng(1)
    dst = pd.Series(-20 + 40 * np.sin(np.arange(len(hours)) / 50) + rng.normal(0, 2, len(hours)), index=hours)
    X = pd.DataFrame({"dst_lag0": dst, "dst_min24": dst.rolling(24, min_periods=1).min(),
                      "vbs_mean3": rng.uniform(0, 1, len(hours))}, index=hours).astype("float32")
    y = dst.shift(-1).rename("dst_target")
    keep = y.notna()
    X, y = X[keep], y[keep]
    params = {**train_xgb.PARAMS, "n_estimators": 5, "early_stopping_rounds": 2}
    seen = {}
    original = train_xgb.xgb.XGBRegressor.fit

    def spy(self, X_fit, d_fit, **kwargs):
        seen["train"], seen["eval"] = X_fit, kwargs["eval_set"][0][0]
        return original(self, X_fit, d_fit, **kwargs)

    train_xgb.xgb.XGBRegressor.fit = spy
    try:
        train_xgb.fit_specialist(X, y, params=params)
    finally:
        train_xgb.xgb.XGBRegressor.fit = original
    assert active_hours(seen["train"]).all() and active_hours(seen["eval"]).all()
    assert seen["train"].index.max() < pd.Timestamp(train_xgb.VAL_START)
    assert seen["eval"].index.max() < pd.Timestamp(train_xgb.TEST_START)
    assert len(seen["train"]) == int(active_hours(train_xgb.split(X)[0]).sum())
