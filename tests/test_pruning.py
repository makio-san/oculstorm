"""PARIS pruning and DenseWeight of issue 177: exact deletion effects, no validation or test hours."""
import numpy as np
import pandas as pd
import torch

from oculstorm.data import VAL_START
from oculstorm.gru import DstGRU
from oculstorm.pruning import (
    MAX_FRAC, PRUNE_START, STORM_DST, deletion_effects, dense_weights, kept_share_by_bin, paris_prune,
    penultimate_features, pruning_set,
)
from tests.test_train_gru import _table, train_gru


def _ridge(phi, y, ridge=1.0):
    return np.linalg.solve(phi.T @ phi + ridge * np.eye(phi.shape[1]), phi.T @ y)


def _problem(seed=0, n=300, m=40, d=5):
    rng = np.random.default_rng(seed)
    phi = np.hstack([rng.normal(size=(n, d - 1)), np.ones((n, 1))])
    y = phi @ rng.normal(size=d) + rng.normal(0, 0.5, n)
    y[:20] += 8  # a few rows that pull the fit away from the pruning set
    q = np.hstack([rng.normal(size=(m, d - 1)), np.ones((m, 1))])
    z = q @ _ridge(phi[20:], y[20:])  # the fit without the shifted rows is right on the pruning set
    return phi, y, q, z


def test_deletion_effects_equal_a_refit_without_each_row():
    phi, y, q, z = _problem()
    a = phi.T @ phi + np.eye(phi.shape[1])
    w = np.linalg.solve(a, phi.T @ y)
    effect = deletion_effects(np.linalg.inv(a), w, phi, y, q, z)
    base = np.mean((q @ w - z) ** 2)
    for i in [0, 5, 19, 20, 150, 299]:
        keep = np.arange(len(y)) != i
        refit = np.mean((q @ _ridge(phi[keep], y[keep]) - z) ** 2)
        np.testing.assert_allclose(effect[i], refit - base, rtol=1e-6, atol=1e-12)


def test_paris_prune_removes_harmful_rows_first_and_never_more_than_the_limit():
    phi, y, q, z = _problem()
    out = paris_prune(phi, y, q, z, step=0.05, max_frac=MAX_FRAC)
    assert out["path"][0]["removed_frac"] == 0
    assert out["path"][-1]["removed_frac"] <= MAX_FRAC + 1e-9
    assert out["path"][1]["pruning_mse"] < out["path"][0]["pruning_mse"]
    assert not out["keep"][:20].any()  # the shifted rows go in the first steps
    assert out["removed_frac"] == out["path"][int(np.argmin([p["pruning_mse"] for p in out["path"]]))]["removed_frac"]
    np.testing.assert_allclose(1 - out["keep"].mean(), out["removed_frac"])
    # the downdated system equals a fresh fit on the kept rows
    fresh = np.mean((q @ _ridge(phi[out["keep"]], y[out["keep"]]) - z) ** 2)
    np.testing.assert_allclose(fresh, out["path"][out["step"]]["pruning_mse"], rtol=1e-8)
    fixed = paris_prune(phi, y, q, z, frac=0.0)
    assert fixed["keep"].all() and fixed["removed_frac"] == 0


def test_pruning_set_is_storm_hours_of_the_late_train_years_only():
    index = pd.date_range("2012-12-31", "2017-01-02", freq="h", inclusive="left")
    meta = pd.DataFrame({"dst_target": np.where(np.arange(len(index)) % 7 == 0, -80.0, -10.0)}, index=index)
    mask = pruning_set(meta)
    assert mask.any()
    picked = meta[mask]
    assert picked.index.min() >= pd.Timestamp(PRUNE_START) and picked.index.max() < pd.Timestamp(VAL_START)
    assert (picked["dst_target"] <= STORM_DST).all()
    assert not pruning_set(meta.assign(dst_target=-10.0)).any()


def test_penultimate_features_give_the_model_output_through_the_last_layer():
    torch.manual_seed(0)
    model = DstGRU(4)
    windows = np.random.default_rng(0).normal(size=(30, 24, 4)).astype("float32")
    rows = np.arange(30)
    phi = penultimate_features(model, windows, rows)
    assert phi.shape == (30, 33) and (phi[:, :32] >= 0).all() and (phi[:, 32] == 1).all()
    last = model.head[3]
    weights = np.append(last.weight.detach().numpy()[0], last.bias.item())
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(windows)).numpy()
    np.testing.assert_allclose(phi @ weights, out, rtol=1e-4, atol=1e-5)


def test_dense_weight_favours_rare_changes_and_is_off_at_zero():
    d = np.concatenate([np.random.default_rng(0).normal(0, 1, 5000), [-12.0, -9.0]])
    np.testing.assert_allclose(dense_weights(d, 0.0), 1.0)
    w = dense_weights(d, 1.0)
    np.testing.assert_allclose(w.mean(), 1.0)
    assert w[-1] > w[np.argmin(np.abs(d))] and w[-2] > np.median(w) and (w > 0).all()


def test_kept_share_by_bin_counts_every_hour_once():
    dst = np.array([-150.0, -60.0, -40.0, -10.0, 5.0, -70.0])
    keep = np.array([True, False, True, True, False, True])
    out = kept_share_by_bin(dst, keep)
    assert sum(v["n_hours"] for v in out.values()) == len(dst)
    assert out["(-100, -50]"]["kept_share"] == 0.5


def test_prune_and_dense_options_are_off_by_default():
    args = train_gru.build_parser().parse_args([])
    assert args.prune_frac is None and args.dense_weight == 0


def test_unit_sample_weight_gives_the_same_model(monkeypatch):
    monkeypatch.setattr(train_gru, "MAX_EPOCHS", 2)
    df = _table("2016-11-01", "2017-02-01")
    from oculstorm.sequences import build_windows, channel_stats
    windows, meta = build_windows(df, channel_stats(df))
    parts = {"train": meta[meta.index < VAL_START], "val": meta[meta.index >= VAL_START]}
    scale = float((parts["train"]["dst_target"] - parts["train"]["dst_lag0"]).std())
    base, _ = train_gru.train_one(0, windows, parts, scale)
    ones, _ = train_gru.train_one(0, windows, parts, scale, sample_weight=np.ones(len(parts["train"])))
    rows = parts["val"]["row"].to_numpy()
    np.testing.assert_array_equal(train_gru.predict(base, windows, rows), train_gru.predict(ones, windows, rows))


def test_prune_train_keeps_the_pruning_set_and_never_reads_validation_as_train(monkeypatch):
    monkeypatch.setattr(train_gru, "MAX_EPOCHS", 1)
    df = _table("2016-09-01", "2017-02-01")
    df.loc[df.index.day % 5 == 0, "dst"] -= 70.0  # storm hours in the pruning years
    from oculstorm.sequences import build_windows, channel_stats
    windows, meta = build_windows(df, channel_stats(df))
    parts = {"train": meta[meta.index < VAL_START], "val": meta[meta.index >= VAL_START]}
    scale = float((parts["train"]["dst_target"] - parts["train"]["dst_lag0"]).std())
    kept, summary = train_gru.prune_train(windows, parts, scale, frac=0.1)
    held = parts["train"][pruning_set(parts["train"])]
    assert len(held) > 0 and held.index.isin(kept.index).all()
    assert kept.index.max() < pd.Timestamp(VAL_START) and kept.index.is_unique
    assert abs(summary["removed_frac"] - 0.1) < 0.01
    removed = round(summary["removed_frac"] * summary["n_candidates"])
    assert summary["kept_train_hours"] == len(kept) == len(held) + summary["n_candidates"] - removed
