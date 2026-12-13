"""The refit backtest options of scripts/train_gru.py (issue 44) never read the years they score or the test years."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from oculstorm.data import TEST_START, VAL_START
from oculstorm.sequences import build_windows, channel_stats

# One thread: torch and xgboost each bring an OpenMP runtime on macOS, and a multi-threaded
# torch step after an xgboost fit in the same pytest process can deadlock.
torch.set_num_threads(1)

SPEC = importlib.util.spec_from_file_location("train_gru", Path(__file__).resolve().parent.parent / "scripts" / "train_gru.py")
train_gru = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(train_gru)


def _table(start: str, end: str, seed: int = 0) -> pd.DataFrame:
    """A synthetic hourly table with the columns the pipeline reads, positive plasma values."""
    hours = pd.date_range(start, end, freq="h", inclusive="left")
    rng = np.random.default_rng(seed)
    n = len(hours)
    df = pd.DataFrame(index=hours)
    df["bz_gsm"] = rng.normal(0, 4, n)
    df["by_gsm"] = rng.normal(0, 4, n)
    df["b_mag_avg"] = 6 + np.abs(rng.normal(0, 2, n))
    df["flow_speed"] = 420 + rng.normal(0, 60, n)
    df["proton_density"] = np.exp(rng.normal(1.5, 0.5, n))
    df["proton_temp"] = np.exp(rng.normal(11, 0.6, n))
    df["flow_pressure"] = 2e-6 * df["proton_density"] * df["flow_speed"] ** 2
    df["electric_field"] = -df["flow_speed"] * df["bz_gsm"] * 1e-3
    df["dst"] = -15 + 20 * np.sin(np.arange(n) / 40) + rng.normal(0, 2, n)
    df["f107"] = 100.0
    return df.astype("float32")


def test_backtest_parts_split_by_year_and_never_reach_the_test_years():
    df = _table("2015-10-01", "2021-02-01")
    windows, parts = train_gru.backtest_parts(df, shift=1)
    assert parts["train"].index.max() < pd.Timestamp("2016-01-01") <= parts["val"].index.min()
    assert parts["val"].index.max() < pd.Timestamp(VAL_START) <= parts["score"].index.min()
    assert parts["score"].index.max() < pd.Timestamp(TEST_START)
    assert all(p["row"].max() < len(windows) for p in parts.values())
    # later hours (early stopping, scored and test years) change neither scaling nor fit windows
    changed = df.copy()
    changed.loc[changed.index >= "2016-01-01", ["dst", "flow_speed"]] += 50.0
    windows_c, parts_c = train_gru.backtest_parts(changed, shift=1)
    rows = parts["train"]["row"].to_numpy()
    np.testing.assert_array_equal(windows[rows[:-1]], windows_c[rows[:-1]])
    assert channel_stats(df, end="2016-01-01") == channel_stats(changed, end="2016-01-01")


def test_validation_only_parts_are_the_production_split_without_test_rows():
    df = _table("2016-10-01", "2021-02-01")
    windows, parts = train_gru.backtest_parts(df)
    stats = channel_stats(df)
    full, meta = build_windows(df, stats)
    assert parts["val"].equals(parts["score"])
    assert parts["score"].index.max() < pd.Timestamp(TEST_START)
    rows = parts["score"]["row"].to_numpy()
    full_rows = meta.loc[parts["score"].index, "row"].to_numpy()
    np.testing.assert_array_equal(windows[rows], full[full_rows])


def _small_parts():
    df = _table("2016-11-01", "2017-02-01")
    windows, meta = build_windows(df, channel_stats(df))
    parts = {"train": meta[meta.index < VAL_START], "val": meta[meta.index >= VAL_START]}
    scale = float((parts["train"]["dst_target"] - parts["train"]["dst_lag0"]).std())
    return windows, parts, scale


def test_early_stopped_run_records_best_epoch_and_learning_rate_drops(monkeypatch):
    monkeypatch.setattr(train_gru, "MAX_EPOCHS", 4)
    windows, parts, scale = _small_parts()
    _, info = train_gru.train_one(0, windows, parts, scale)
    assert 1 <= info["best_epoch"] <= info["epochs"] <= 4
    assert all(1 <= e <= info["epochs"] for e in info["lr_drops"])


def test_fixed_epochs_ignore_validation_and_replay_the_schedule():
    windows, parts, scale = _small_parts()
    model, info = train_gru.train_one(0, windows, {"train": parts["train"]}, scale, fixed_epochs=2, lr_drops=(1,))
    assert info["epochs"] == 2 and info["lr_drops"] == [1] and "best_epoch" not in info
    garbage = parts["val"].assign(dst_target=500.0)
    same, _ = train_gru.train_one(0, windows, {"train": parts["train"], "val": garbage}, scale, fixed_epochs=2, lr_drops=(1,))
    for a, b in zip(model.state_dict().values(), same.state_dict().values()):
        assert torch.equal(a, b)
    other, _ = train_gru.train_one(0, windows, {"train": parts["train"]}, scale, fixed_epochs=2)
    assert any(not torch.equal(a, b) for a, b in zip(model.state_dict().values(), other.state_dict().values()))


def test_newest_flag_batch_moves_only_the_newest_dst_hour_and_sets_its_flag():
    windows, parts, _ = _small_parts()
    before = windows.copy()
    rows = parts["train"]["row"].to_numpy()[:5]
    shift = np.arange(1, 6, dtype="float32")
    clean = train_gru.batch_inputs(windows, rows, flag=True).numpy()
    moved = train_gru.batch_inputs(windows, rows, flag=True, newest_shift=shift).numpy()
    np.testing.assert_array_equal(windows, before)  # the shared view is never written to
    assert clean.shape == (5, windows.shape[1], windows.shape[2] + 1)
    np.testing.assert_array_equal(clean[..., :-1], windows[rows])
    assert not clean[..., -1].any()
    np.testing.assert_array_equal(moved[:, :-1], clean[:, :-1])  # older hours stay clean
    np.testing.assert_allclose(moved[:, -1, 0], clean[:, -1, 0] + shift)
    np.testing.assert_array_equal(moved[:, -1, 1:-1], clean[:, -1, 1:-1])
    assert (moved[:, -1, -1] == 1).all()


def test_widened_production_state_gives_the_same_forecast_with_the_flag_off():
    windows, parts, _ = _small_parts()
    torch.manual_seed(0)
    model = train_gru.DstGRU(windows.shape[2], train_gru.HIDDEN)
    wide = train_gru.DstGRU(windows.shape[2] + 1, train_gru.HIDDEN)
    wide.load_state_dict(train_gru.widen_state(model.state_dict()))
    rows = parts["val"]["row"].to_numpy()
    np.testing.assert_allclose(train_gru.predict(wide, windows, rows, flag=True), train_gru.predict(model, windows, rows), atol=1e-6)


def test_newest_flag_training_keeps_targets_clean_and_the_default_unchanged():
    windows, parts, scale = _small_parts()
    error = np.full(len(parts["train"]), 0.5, dtype="float32")
    flagged, info = train_gru.train_one(0, windows, {"train": parts["train"]}, scale, fixed_epochs=1, newest_error=error)
    assert flagged.gru.input_size == windows.shape[2] + 1 and info["epochs"] == 1
    plain, _ = train_gru.train_one(0, windows, {"train": parts["train"]}, scale, fixed_epochs=1)
    again, _ = train_gru.train_one(0, windows, {"train": parts["train"]}, scale, fixed_epochs=1)
    for a, b in zip(plain.state_dict().values(), again.state_dict().values()):
        assert torch.equal(a, b)


def test_newest_flag_errors_cover_fit_and_scored_rows_only():
    df = _table("2016-10-01", "2021-02-01")
    windows, parts = train_gru.backtest_parts(df)
    train, copy, shift = train_gru.newest_flag_errors(df, parts)
    assert len(train) == len(parts["train"]) and len(copy) == len(shift) == len(parts["score"])
    assert np.isfinite(train).all() and np.isfinite(copy).all()
    np.testing.assert_allclose(shift * channel_stats(df)["std"]["dst"], copy, rtol=1e-5)


def test_loss_option_defaults_to_huber3_and_tags_only_the_variants():
    assert train_gru.build_parser().parse_args([]).loss == "huber3"
    assert train_gru.loss_tag("huber3") == ""
    assert {train_gru.loss_tag("mse"), train_gru.loss_tag("huber10")} == {"_mse", "_hub10"}
    pred, target = torch.tensor([0.0, 0.0]), torch.tensor([1.0, 8.0])
    # Huber delta 3 is linear beyond 3, delta 10 and squared error are quadratic up to 8
    torch.testing.assert_close(train_gru.loss_function("huber3")(pred, target), torch.tensor([0.5, 3 * (8 - 1.5)]))
    torch.testing.assert_close(train_gru.loss_function("huber10")(pred, target), torch.tensor([0.5, 32.0]))
    torch.testing.assert_close(train_gru.loss_function("mse")(pred, target), torch.tensor([1.0, 64.0]))


def test_default_loss_gives_the_same_model_as_before(monkeypatch):
    monkeypatch.setattr(train_gru, "MAX_EPOCHS", 2)
    windows, parts, scale = _small_parts()
    base, _ = train_gru.train_one(0, windows, parts, scale)
    named, _ = train_gru.train_one(0, windows, parts, scale, loss="huber3")
    squared, _ = train_gru.train_one(0, windows, parts, scale, loss="mse")
    rows = parts["val"]["row"].to_numpy()
    np.testing.assert_array_equal(train_gru.predict(base, windows, rows), train_gru.predict(named, windows, rows))
    assert np.isfinite(train_gru.predict(squared, windows, rows)).all()


def test_plasma_type_is_off_by_default_and_adds_channels_to_validation_runs(monkeypatch):
    """Issue 178: --plasma-type needs --validation-only; backtest_parts adds its channels and keeps the rows."""
    import sys

    import pytest

    parser = train_gru.build_parser()
    assert parser.parse_args([]).plasma_type is None
    monkeypatch.setattr(sys, "argv", ["train_gru.py", "--plasma-type", "a"])
    with pytest.raises(SystemExit):
        train_gru.main()
    df = _table("2016-10-01", "2021-02-01")
    windows, parts = train_gru.backtest_parts(df)
    windows_b, parts_b = train_gru.backtest_parts(df, plasma_type="b")
    assert windows_b.shape[2] == windows.shape[2] + 4
    assert parts_b["score"].equals(parts["score"]) and parts_b["score"].index.max() < pd.Timestamp(TEST_START)
