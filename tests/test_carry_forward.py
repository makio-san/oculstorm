"""The short gap fill of issue 80 looks at hour t and earlier only and never changes an observed value."""
import numpy as np
import pandas as pd
import pytest

from oculstorm import carry_forward as cf
from oculstorm import reduced
from oculstorm.features import SOLAR_WIND


def _wind(n=300, seed=0, missing=0.3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2017-01-01", periods=n, freq="h")
    table = pd.DataFrame({col: i + 1 + np.cos(np.arange(n) / 7) for i, col in enumerate(SOLAR_WIND)}, index=hours)
    for block in cf.BLOCKS.values():
        gone = rng.random(n) < missing
        table.loc[gone, block] = np.nan
    table.loc[table[["flow_speed", "bz_gsm"]].isna().any(axis=1), "electric_field"] = np.nan
    return table


def test_fills_at_most_limit_hours_per_gap_and_keeps_observed_values():
    wind = _wind(n=10, missing=0.0)
    wind.loc[wind.index[2:6], cf.BLOCKS["imf"]] = np.nan  # a 4 hour IMF gap
    wind.loc[wind.index[2:6], "electric_field"] = np.nan
    for k in cf.LIMITS:
        out = cf.carry_forward(wind, k)
        assert out["bz_gsm"].iloc[2:2 + k].eq(wind["bz_gsm"].iloc[1]).all()
        assert out["bz_gsm"].iloc[2 + k:6].isna().all()
        assert np.allclose(out["electric_field"].iloc[2:2 + k], -wind["flow_speed"].iloc[2:2 + k] * wind["bz_gsm"].iloc[1] * 1e-3)
        observed = wind.notna()
        assert out[observed].equals(wind[observed])
    only_plasma = cf.carry_forward(wind, 3, blocks=("plasma",))
    assert only_plasma["bz_gsm"].iloc[2:6].isna().all()
    with pytest.raises(ValueError):
        cf.carry_forward(wind, 0)
    with pytest.raises(ValueError):
        cf.carry_forward(wind, 1, blocks=("dst",))


def test_filled_hours_marks_only_hours_that_changed():
    wind = _wind()
    out = cf.carry_forward(wind, 2)
    marked = cf.filled_hours(wind, out)
    assert marked.equals((wind.isna() & out.notna()).any(axis=1))
    assert not cf.filled_hours(wind, wind).any()


@pytest.mark.parametrize("k", cf.LIMITS)
@pytest.mark.parametrize("blocks", list(cf.BLOCK_SETS.values()))
def test_filled_row_t_and_its_route_ignore_every_hour_after_t(k, blocks):
    wind = _wind()
    base = cf.carry_forward(wind, k, blocks)
    route = reduced.route(base, k=1)
    rng = np.random.default_rng(1)
    for t in (5, 60, 150, 298):
        later = wind.copy()
        after = later.index > later.index[t]
        later.loc[after, SOLAR_WIND] = np.where(rng.random((after.sum(), len(SOLAR_WIND))) < 0.5, np.nan, 99.0)
        changed = cf.carry_forward(later, k, blocks)
        assert changed.iloc[: t + 1].equals(base.iloc[: t + 1])
        assert reduced.route(changed, k=1).iloc[: t + 1].equals(route.iloc[: t + 1])
