"""The reduced model router of issue 65 looks at hour t and earlier only and leaves the production model alone."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oculstorm import reduced
from oculstorm.features import SOLAR_WIND, build_features

SPEC = importlib.util.spec_from_file_location("train_xgb", Path(__file__).resolve().parent.parent / "scripts" / "train_xgb.py")
train_xgb = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(train_xgb)


def _table(n=400, seed=0, missing=0.2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2017-01-01", periods=n, freq="h")
    table = pd.DataFrame({"dst": -20 + 30 * np.sin(np.arange(n) / 9), "f107": 70.0}, index=hours)
    for i, col in enumerate(SOLAR_WIND):
        table[col] = i + 1 + np.cos(np.arange(n) / 7)
    for block in (reduced.IMF, reduced.PLASMA):
        gone = rng.random(n) < missing
        table.loc[gone, block[rng.integers(len(block))]] = np.nan
    return table


def test_rules_pick_dst_only_then_imf_only_then_full():
    table = _table(missing=0.0).iloc[:8].copy()
    table.loc[table.index[2], "bz_gsm"] = np.nan
    table.loc[table.index[5], "proton_density"] = np.nan
    assert reduced.route(table, k=1).tolist() == ["full", "full", "dst_only", "full", "full", "imf_only", "full", "full"]
    assert reduced.route(table, k=3).tolist() == ["full", "full", "dst_only", "dst_only", "dst_only", "imf_only", "imf_only", "imf_only"]
    assert reduced.route(table, k=1, imf_member="no_density").iloc[5] == "no_density"
    # Share router: one missing hour in six is below one half, so it stays with the full model.
    assert (reduced.route(table, share=0.5).iloc[3:] == "full").all()
    table.loc[table.index[3], "by_gsm"] = np.nan
    assert reduced.route(table, share=0.5).iloc[3] == "dst_only"  # 2 of the 4 hours so far
    with pytest.raises(ValueError):
        reduced.route(table)
    with pytest.raises(ValueError):
        reduced.route(table, k=0)


@pytest.mark.parametrize("spec", list(reduced.routers().values()))
def test_routing_of_row_t_ignores_every_hour_after_t(spec):
    table = _table()
    base = reduced.route(table, **spec)
    rng = np.random.default_rng(1)
    for t in (10, 100, 250, 398):
        later = table.copy()
        after = later.index > later.index[t]
        later.loc[after, SOLAR_WIND] = np.where(rng.random((after.sum(), len(SOLAR_WIND))) < 0.5, np.nan, 99.0)
        assert reduced.route(later, **spec).iloc[: t + 1].equals(base.iloc[: t + 1])


def test_driver_blocks_drop_what_needs_the_missing_inputs():
    X, _ = build_features(_table(missing=0.0))
    assert reduced.block_columns(X.columns, "all") == list(X.columns)
    imf = reduced.block_columns(X.columns, "imf")
    assert not [c for c in imf if c.split("_lag")[0].split("_mean")[0] in reduced.PLASMA_ROOTS]
    assert {"bz_gsm_lag0", "by_gsm_lag5", "b_mag_avg_lag0", "bz_gsm_mean12", "f107", "dst_lag0"} <= set(imf)
    no_density = reduced.block_columns(X.columns, "no-density")
    assert "flow_speed_lag0" in no_density and "vbs_mean3" in no_density
    assert not [c for c in no_density if c.startswith(("proton_density", "proton_temp", "flow_pressure", "sqrt_pressure"))]


def test_full_rows_are_the_production_forecast_exactly():
    table = _table()
    hours = table.index
    members = {"full": pd.Series(1.0, index=hours), "imf_only": pd.Series(2.0, index=hours), "dst_only": pd.Series(3.0, index=hours)}
    choice = reduced.route(table, k=1)
    out = reduced.routed(members, choice)
    assert (out[choice == "full"] == 1.0).all() and (out[choice == "imf_only"] == 2.0).all() and (out[choice == "dst_only"] == 3.0).all()
    assert set(choice) == {"full", "imf_only", "dst_only"}


def test_mask_copies_only_the_missing_pattern():
    omni = _table(missing=0.0)
    wind = _table(seed=3) + 100.0
    out = reduced.masked(omni, wind)
    for col in SOLAR_WIND:
        assert out[col].isna().equals(wind[col].isna())
        assert (out[col].dropna() == omni[col][wind[col].notna()]).all()
    assert out["dst"].equals(omni["dst"])


def test_driver_block_option_defaults_to_the_production_features():
    assert train_xgb.build_parser().parse_args([]).driver_block == "all"
    with pytest.raises(SystemExit):
        train_xgb.build_parser().parse_args(["--driver-block", "plasma"])
