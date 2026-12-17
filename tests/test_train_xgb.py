"""The tuning options of scripts/train_xgb.py leave the production run unchanged."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location("train_xgb", Path(__file__).resolve().parent.parent / "scripts" / "train_xgb.py")
train_xgb = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(train_xgb)


def _frame() -> tuple[pd.DataFrame, pd.Series]:
    hours = pd.date_range("2016-12-01", "2021-01-10", freq="h")
    rng = np.random.default_rng(0)
    dst = pd.Series(-20 + 30 * np.sin(np.arange(len(hours)) / 30) + rng.normal(0, 2, len(hours)), index=hours)
    X = pd.DataFrame({"dst_lag0": dst, "dst_lag1": dst.shift(1)}, index=hours).astype("float32")
    return X, dst.shift(-1).rename("dst_target")


def test_defaults_are_the_production_params():
    args = vars(train_xgb.build_parser().parse_args([]))
    assert {name: args[name] for name in train_xgb.TUNABLE} == {name: train_xgb.PARAMS[name] for name in train_xgb.TUNABLE}
    assert args["n_lags"] == train_xgb.N_LAGS
    assert not args["validation_only"]
    assert args["timing_robust"] is None
    assert args["relative_plasma"] is None


def test_fit_without_test_never_predicts_the_test_years():
    X, y = _frame()
    keep = y.notna()
    X, y = X[keep], y[keep]
    params = {**train_xgb.PARAMS, "n_estimators": 5, "early_stopping_rounds": 2}
    model, val_pred, test_pred = train_xgb.fit(X, y, params=params, test=False)
    assert test_pred is None
    assert len(val_pred) == len(train_xgb.split(X)[1])
    _, _, test_pred = train_xgb.fit(X, y, params=params)
    assert len(test_pred) == len(train_xgb.split(X)[2])


def test_default_objective_leaves_params_unchanged():
    args = train_xgb.build_parser().parse_args([])
    assert args.objective == "squarederror"
    assert train_xgb.objective_params(args.objective, args.huber_slope) == {}


def test_robust_objectives_set_loss_and_matching_early_stopping_metric():
    assert train_xgb.objective_params("absolute") == {"objective": "reg:absoluteerror", "eval_metric": "mae"}
    assert train_xgb.objective_params("pseudohuber", 2.0) == {"objective": "reg:pseudohubererror", "eval_metric": "mphe", "huber_slope": 2.0}


def test_robust_objective_fits():
    X, y = _frame()
    keep = y.notna()
    X, y = X[keep], y[keep]
    for objective in ("pseudohuber", "absolute"):
        params = {**train_xgb.PARAMS, "n_estimators": 5, "early_stopping_rounds": 2, **train_xgb.objective_params(objective)}
        _, val_pred, _ = train_xgb.fit(X, y, params=params, test=False)
        assert np.isfinite(val_pred).all()


def test_main_validation_only_runs_with_a_robust_objective(monkeypatch, capsys):
    X, y = _frame()
    keep = y.notna()
    X, y = X[keep], y[keep]
    monkeypatch.setitem(train_xgb.PARAMS, "n_estimators", 5)
    monkeypatch.setitem(train_xgb.PARAMS, "early_stopping_rounds", 2)
    monkeypatch.setattr(train_xgb, "load_hourly", lambda: None)
    monkeypatch.setattr(train_xgb, "build_features", lambda *a, **k: (X, y))
    for objective in ("absolute", "pseudohuber"):
        monkeypatch.setattr(train_xgb.sys, "argv", ["train_xgb.py", "--validation-only", "--objective", objective])
        train_xgb.main()
        out = capsys.readouterr().out
        assert "reg:" in out and "Validation:" in out


def test_quantiles_are_off_by_default():
    args = train_xgb.build_parser().parse_args([])
    assert not args.quantiles


def test_quantile_model_gives_one_column_per_quantile():
    X, y = _frame()
    keep = y.notna()
    X, y = X[keep], y[keep]
    params = {**train_xgb.PARAMS, "n_estimators": 20, "early_stopping_rounds": 5, **train_xgb.quantile_params()}
    _, val_pred, test_pred = train_xgb.fit(X, y, params=params, test=False)
    assert test_pred is None
    assert val_pred.shape == (len(train_xgb.split(X)[1]), len(train_xgb.QUANTILES))
    scores = train_xgb.interval_scores(train_xgb.split(y)[1], val_pred)
    scores = scores[scores["n_hours"] > 0]  # an empty regime gives NaN
    assert (scores["mean_width"] >= 0).all() and scores["coverage"].between(0, 1).all()


def test_interval_scores_count_hours_inside_the_band():
    y = pd.Series([-10.0, -60.0, -120.0, 0.0])
    q = np.array([[-11, -10, -9], [-50, -55, -40], [-130, -120, -110], [5, 3, 1]], dtype=float)  # last row crosses
    scores = train_xgb.interval_scores(y, q).set_index("regime")
    assert scores.loc["all", "coverage"] == 0.5 and scores.loc["all", "n_hours"] == 4
    assert scores.loc["intense (Dst <= -100)", "coverage"] == 1.0
    assert scores.loc["quiet (Dst > -50)", "mean_width"] == 3.0


def test_main_quantiles_needs_validation_only(monkeypatch):
    monkeypatch.setattr(train_xgb.sys, "argv", ["train_xgb.py", "--quantiles"])
    try:
        train_xgb.main()
    except SystemExit as exit_:
        assert exit_.code == 2
    else:
        raise AssertionError("--quantiles without --validation-only must fail")


def test_main_validation_only_runs_with_quantiles(monkeypatch, capsys):
    X, y = _frame()
    keep = y.notna()
    X, y = X[keep], y[keep]
    monkeypatch.setitem(train_xgb.PARAMS, "n_estimators", 5)
    monkeypatch.setitem(train_xgb.PARAMS, "early_stopping_rounds", 2)
    monkeypatch.setattr(train_xgb, "load_hourly", lambda: None)
    monkeypatch.setattr(train_xgb, "build_features", lambda *a, **k: (X, y))
    monkeypatch.setattr(train_xgb.sys, "argv", ["train_xgb.py", "--validation-only", "--quantiles"])
    train_xgb.main()
    out = capsys.readouterr().out
    assert "quantile interval" in out and "coverage" in out and "Validation:" in out


def test_gap_options_are_off_by_default():
    args = train_xgb.build_parser().parse_args([])
    assert args.gap_aug == 0 and args.gap_aug_rate == 1.0 and not args.gap_age


def test_train_inputs_default_is_omni_and_adds_no_tag():
    args = train_xgb.build_parser().parse_args([])
    assert args.train_inputs == "omni" and train_xgb.TRAIN_INPUTS["omni"] == ""


def test_fit_with_replaced_train_rows_keeps_validation_and_never_trains_on_it():
    X, y = _frame()
    keep = y.notna()
    X, y = X[keep], y[keep]
    params = {**train_xgb.PARAMS, "n_estimators": 5, "early_stopping_rounds": 2}
    _, base, _ = train_xgb.fit(X, y, params=params, test=False)
    X_alt = X.copy()
    X_alt["dst_lag1"] = X_alt["dst_lag1"] + 50.0  # only the train rows of this copy may be read
    _, val_pred, _ = train_xgb.fit(X, y, params=params, test=False, train=(X_alt, y))
    assert len(val_pred) == len(base) == len(train_xgb.split(X)[1])
    leaked = X_alt.copy()
    leaked.loc[leaked.index >= train_xgb.VAL_START, "dst_lag0"] = 1e6  # validation rows of `train` are ignored
    _, same, _ = train_xgb.fit(X, y, params=params, test=False, train=(leaked, y))
    assert np.allclose(same, val_pred)


def _long_frame() -> tuple[pd.DataFrame, pd.Series]:
    hours = pd.date_range("2011-06-01", "2021-01-10", freq="6h")
    rng = np.random.default_rng(1)
    dst = pd.Series(-20 + 30 * np.sin(np.arange(len(hours)) / 7) + rng.normal(0, 2, len(hours)), index=hours)
    X = pd.DataFrame({"dst_lag0": dst, "dst_lag1": dst.shift(1)}, index=hours).astype("float32")
    y = dst.shift(-1).rename("dst_target")
    keep = y.notna()
    return X[keep], y[keep]


def test_backtest_split_keeps_validation_and_test_out_of_fit_and_early_stopping():
    X, _ = _long_frame()
    fit_rows, early_rows, scored = train_xgb.backtest_split(X, 4)
    assert fit_rows.index.max() < pd.Timestamp("2013-01-01") <= early_rows.index.min()
    assert early_rows.index.max() < pd.Timestamp(train_xgb.VAL_START) <= scored.index.min()
    assert scored.index.max() < pd.Timestamp(train_xgb.TEST_START)


def test_backtest_defaults_are_off():
    args = train_xgb.build_parser().parse_args([])
    assert args.backtest_shift == 0 and args.fixed_trees == 0


def test_backtest_options_never_see_the_scored_or_test_targets():
    X, y = _long_frame()
    params = {**train_xgb.PARAMS, "n_estimators": 20, "early_stopping_rounds": 3}
    hidden = y.copy()
    hidden[hidden.index >= train_xgb.VAL_START] = 500.0  # validation and test targets changed
    for options in ({"backtest_shift": 4}, {"fixed_trees": 7}):
        model, val_pred, test_pred = train_xgb.fit(X, y, params=params, **options)
        _, val_hidden, _ = train_xgb.fit(X, hidden, params=params, **options)
        assert test_pred is None
        assert len(val_pred) == len(train_xgb.split(X)[1])
        np.testing.assert_array_equal(val_pred, val_hidden)
    assert train_xgb.n_trees(model) == 7


def test_backtest_early_stopping_ignores_the_years_it_scores():
    X, y = _long_frame()
    params = {**train_xgb.PARAMS, "n_estimators": 20, "early_stopping_rounds": 3}
    model, _, _ = train_xgb.fit(X, y, params=params, backtest_shift=4)
    early = train_xgb.backtest_split(X, 4)[1]
    assert len(model.evals_result()["validation_0"]["rmse"]) >= train_xgb.n_trees(model)
    hidden = y.copy()
    hidden[(hidden.index >= train_xgb.VAL_START)] = 500.0
    model_hidden, _, _ = train_xgb.fit(X, hidden, params=params, backtest_shift=4)
    assert train_xgb.n_trees(model_hidden) == train_xgb.n_trees(model)
    assert len(early) > 0


def test_backtest_refuses_replaced_train_rows():
    X, y = _long_frame()
    params = {**train_xgb.PARAMS, "n_estimators": 5, "early_stopping_rounds": 2}
    for options in ({"backtest_shift": 4}, {"fixed_trees": 3}):
        with pytest.raises(ValueError):
            train_xgb.fit(X, y, params=params, train=(X, y), **options)


def test_ace_train_rows_downloads_the_train_years_and_keeps_only_training_rows(monkeypatch, tmp_path):
    from oculstorm import realtime_inputs as rt

    calls = []

    def fake_download(cache, kinds=tuple(rt.KINDS), years="validation"):
        calls.append((tuple(kinds), years))
        for kind in kinds:
            rt.file_name("200101", kind, years)  # raises for an unknown kind, like the real download
        cache.mkdir(parents=True, exist_ok=True)
        return []

    X, y = _frame()
    monkeypatch.setattr(rt, "download", fake_download)
    monkeypatch.setattr(rt, "load_ace", lambda cache, years="validation": years)
    monkeypatch.setattr(rt, "train_table", lambda df, ace: ace)
    monkeypatch.setattr(train_xgb, "build_features", lambda table, **k: (X, y) if table == "train" else None)
    cache = tmp_path / "ace_rt"
    X_ace, y_ace = train_xgb.ace_train_rows(None, {}, cache=cache)
    assert calls == [(tuple(rt.KINDS), "train")]
    assert len(X_ace) and X_ace.index.max() < pd.Timestamp(train_xgb.VAL_START)
    assert y_ace.index.equals(X_ace.index)
    assert not cache.exists()


def test_monotone_is_off_by_default_and_adds_no_params():
    args = train_xgb.build_parser().parse_args([])
    assert args.monotone is None and args.max_bin == train_xgb.MAX_BIN
    assert train_xgb.monotone_constraints(["vbs_lag0", "bz_gsm_lag0"], args.monotone) == {}


def test_monotone_constraints_follow_the_physical_sign():
    cols = ["dst_lag0", "dst_lag1", "dst_diff1", "vbs_lag0", "vbs_mean12", "vbs_ewm8", "newell_lag3", "electric_field_lag0",
            "bz_gsm_lag0", "bz_gsm_mean3", "by_gsm_lag0", "flow_pressure_lag0", "flow_speed_lag0", "proton_density_lag0"]
    drivers = train_xgb.monotone_constraints(cols, "drivers")
    assert drivers == {"vbs_lag0": -1, "vbs_mean12": -1, "vbs_ewm8": -1, "newell_lag3": -1, "electric_field_lag0": -1,
                       "bz_gsm_lag0": 1, "bz_gsm_mean3": 1}
    assert train_xgb.monotone_constraints(cols, "drivers_dst") == {**drivers, "dst_lag0": -1}
    with pytest.raises(ValueError):
        train_xgb.monotone_constraints(cols, "everything")


def test_monotone_fit_is_non_increasing_in_a_southward_driver():
    X, y = _frame()
    rng = np.random.default_rng(1)
    X["vbs_lag0"] = rng.gamma(1.0, 1.0, len(X)).astype("float32")
    y = y - 2 * X["vbs_lag0"] + np.where(X["vbs_lag0"] > 2, 3 * rng.normal(size=len(X)), 0)
    keep = y.notna()
    X, y = X[keep], y[keep]
    params = {**train_xgb.PARAMS, "n_estimators": 50, "early_stopping_rounds": 10,
              "monotone_constraints": train_xgb.monotone_constraints(X.columns, "drivers")}
    model, _, _ = train_xgb.fit(X, y, params=params, test=False)
    rows = train_xgb.split(X)[1].iloc[:200]
    grid = np.linspace(0, 6, 13)
    change = np.stack([model.predict(rows.assign(vbs_lag0=np.float32(v))) for v in grid], axis=1)
    assert (np.diff(change, axis=1) <= 1e-6).all()


def test_main_validation_only_runs_with_monotone(monkeypatch, capsys):
    X, y = _frame()
    keep = y.notna()
    X, y = X[keep], y[keep]
    X = X.assign(vbs_lag0=np.float32(0.5), bz_gsm_lag0=np.float32(-1.0))
    monkeypatch.setitem(train_xgb.PARAMS, "n_estimators", 5)
    monkeypatch.setitem(train_xgb.PARAMS, "early_stopping_rounds", 2)
    monkeypatch.setattr(train_xgb, "load_hourly", lambda: None)
    monkeypatch.setattr(train_xgb, "build_features", lambda *a, **k: (X, y))
    monkeypatch.setattr(train_xgb.sys, "argv", ["train_xgb.py", "--validation-only", "--monotone", "drivers_dst", "--max-bin", "1024"])
    train_xgb.main()
    out = capsys.readouterr().out
    assert "monotone_constraints" in out and "max_bin" in out and "Validation:" in out


def test_symh_trend_is_off_by_default_and_needs_validation_only():
    parser = train_xgb.build_parser()
    assert not parser.parse_args([]).symh_trend
    assert parser.parse_args(["--symh-trend", "--validation-only"]).symh_trend


def test_hp30_is_off_by_default_and_needs_validation_only(monkeypatch):
    parser = train_xgb.build_parser()
    assert not parser.parse_args([]).hp30
    assert parser.parse_args(["--hp30", "--validation-only"]).hp30
    monkeypatch.setattr(sys, "argv", ["train_xgb.py", "--hp30"])
    with pytest.raises(SystemExit):
        train_xgb.main()


def test_tilt_is_off_by_default_and_needs_validation_only(monkeypatch):
    """Issue 165: --tilt adds nothing by default and refuses to run outside --validation-only."""
    parser = train_xgb.build_parser()
    assert parser.parse_args([]).tilt is None
    assert parser.parse_args(["--tilt", "b", "--validation-only"]).tilt == "b"
    monkeypatch.setattr(sys, "argv", ["train_xgb.py", "--tilt", "a"])
    with pytest.raises(SystemExit):
        train_xgb.main()


def test_precondition_is_off_by_default_and_needs_validation_only(monkeypatch):
    """Issue 186: --precondition adds nothing by default and refuses to run outside --validation-only."""
    parser = train_xgb.build_parser()
    assert not parser.parse_args([]).precondition
    assert parser.parse_args(["--precondition", "--validation-only"]).precondition
    monkeypatch.setattr(sys, "argv", ["train_xgb.py", "--precondition"])
    with pytest.raises(SystemExit):
        train_xgb.main()


def test_dst_baseline_is_off_by_default_and_needs_validation_only(monkeypatch):
    """Issue 199: --dst-baseline adds nothing by default and refuses to run outside --validation-only."""
    parser = train_xgb.build_parser()
    assert not parser.parse_args([]).dst_baseline
    assert parser.parse_args(["--dst-baseline", "--validation-only"]).dst_baseline
    monkeypatch.setattr(sys, "argv", ["train_xgb.py", "--dst-baseline"])
    with pytest.raises(SystemExit):
        train_xgb.main()


def test_sw_end_is_off_by_default_and_needs_validation_only(monkeypatch):
    parser = train_xgb.build_parser()
    assert not parser.parse_args([]).sw_end
    assert parser.parse_args(["--sw-end", "--validation-only"]).sw_end
    for argv in (["--sw-end"], ["--sw-end", "--validation-only", "--driver-block", "imf"]):
        monkeypatch.setattr(sys, "argv", ["train_xgb.py", *argv])
        with pytest.raises(SystemExit):
            train_xgb.main()
