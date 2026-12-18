"""Kyoto provisional Dst loader and the --dst-version provisional helpers of scripts/compare_models.py (issue 211)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oculstorm import kyoto_versions

SPEC = importlib.util.spec_from_file_location("compare_models", Path(__file__).resolve().parent.parent / "scripts" / "compare_models.py")
compare_models = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare_models)


def test_loader_refuses_the_test_years_before_any_request(tmp_path, monkeypatch):
    def no_network(address):
        raise AssertionError("no request may be made")

    monkeypatch.setattr(kyoto_versions, "_download", no_network)
    with pytest.raises(ValueError, match="test years"):
        kyoto_versions.fetch("dst_provisional", "2020-12-01", "2021-01-02", tmp_path)
    with pytest.raises(ValueError, match="test years"):
        kyoto_versions.url("dst_provisional", pd.Timestamp("2021-01-01"), pd.Timestamp("2021-02-01"))
    assert not list(tmp_path.iterdir())


def test_parse_csv_turns_the_fill_value_into_nan():
    text = "2017-01-01T00:00:00Z,-13\n2017-01-01T01:00:00Z,9999\n\n2017-01-01T02:00:00Z,-16\n"
    series = kyoto_versions.parse_csv(text)
    assert list(series.index) == list(pd.date_range("2017-01-01", periods=3, freq="h"))
    assert series.iloc[0] == -13 and np.isnan(series.iloc[1]) and series.iloc[2] == -16


def test_fetch_reads_one_request_per_month_and_fills_missing_hours(tmp_path, monkeypatch):
    calls = []

    def fake(address):
        calls.append(address)
        start = pd.Timestamp(address.split("time.min=")[1].split("&")[0]).tz_convert(None)
        hours = pd.date_range(start, start + pd.offsets.MonthBegin(1), freq="h", inclusive="left")[:-1]  # last hour missing
        return "\n".join(f"{h:%Y-%m-%dT%H:%M:%SZ},{-5}" for h in hours) + "\n"

    monkeypatch.setattr(kyoto_versions, "_download", fake)
    out = kyoto_versions.fetch("dst_final", "2019-01-15", "2019-03-01", tmp_path)
    assert len(calls) == 2 and "time.max=2019-02-01T00:00:00Z" in calls[0]
    assert out.index[0] == pd.Timestamp("2019-01-15") and out.index[-1] == pd.Timestamp("2019-02-28 23:00")
    assert np.isnan(out.loc["2019-01-31 23:00"]) and (out.dropna() == -5).all()
    again = kyoto_versions.fetch("dst_final", "2019-01-15", "2019-03-01", tmp_path)  # from the cache
    assert len(calls) == 2 and again.equals(out)


def test_dst_version_is_off_by_default():
    assert compare_models.DST_VERSIONS[0] == "final"


def test_offset_terciles_split_the_months_by_their_mean_offset():
    hours = pd.date_range("2017-01-01", "2017-07-01", freq="h", inclusive="left")
    offset = pd.Series(hours.month.to_numpy(dtype=float), index=hours)  # month k has offset k
    masks = compare_models.offset_terciles(offset, hours)
    assert len(masks) == 3
    stacked = np.vstack(list(masks.values()))
    assert (stacked.sum(axis=0) == 1).all()
    low, _, high = masks.values()
    assert set(hours[low].month) == {1, 2} and set(hours[high].month) == {5, 6}


def test_copy_shift_is_zero_for_an_identical_copy_and_sees_a_level_offset():
    hours = pd.date_range("2017-01-01", periods=24 * 60, freq="h")
    rng = np.random.default_rng(0)
    y = pd.Series(np.cumsum(rng.normal(0, 2, len(hours))) - 20, index=hours)
    lag0 = y.shift(1).bfill()
    clean = pd.DataFrame({"observed": y, "persistence": lag0, "model": 0.5 * lag0 + 0.5 * y})
    same = compare_models.copy_shift(clean, clean.copy(), ["model"], n_boot=50)
    assert same["all"]["model"]["mse_change_percent"] == 0 and same["all"]["persistence"]["mse_change_percent"] == 0
    shifted = clean.copy()
    shifted["observed"] += 5.0
    shifted["persistence"] += 5.0  # persistence moves with the level, the model here does not
    moved = compare_models.copy_shift(clean, shifted, ["model"], n_boot=50)
    assert moved["all"]["persistence"]["mse_change_percent"] == 0
    assert moved["all"]["model"]["mse_change_percent"] > 0 and moved["all"]["model"]["skill_copy"] < moved["all"]["model"]["skill_clean"]
