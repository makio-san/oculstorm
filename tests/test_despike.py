"""The despiking filter must be trailing, catch isolated spikes, and respect the plasma rule."""
import numpy as np
import pandas as pd
import pytest

from oculstorm import despike as ds
from oculstorm.features import SOLAR_WIND


def _wind(n=400, seed=0):
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2018-01-01", periods=n, freq="h")
    raw = pd.DataFrame({
        "bz_gsm": rng.normal(0, 2, n), "by_gsm": rng.normal(0, 2, n), "b_mag_avg": 5 + rng.normal(0, 0.5, n),
        "flow_speed": 400 + rng.normal(0, 10, n), "proton_density": 5 + rng.normal(0, 0.5, n),
        "proton_temp": 8e4 + rng.normal(0, 5e3, n),
    }, index=hours)
    return ds.derive(raw)


@pytest.mark.parametrize("mode", ds.MODES)
@pytest.mark.parametrize("rule", [False, True])
def test_hours_after_t_do_not_change_row_t(mode, rule):
    wind = _wind()
    t = 200
    changed = wind.copy()
    changed.iloc[t + 1:] = changed.iloc[t + 1:] * 7 + 300
    changed.iloc[t + 5:t + 9] = np.nan
    a = ds.despike(wind, 12, 3.0, mode, rule)
    b = ds.despike(changed, 12, 3.0, mode, rule)
    pd.testing.assert_frame_equal(a.iloc[:t + 1], b.iloc[:t + 1])


def test_isolated_spike_is_removed_and_derived_columns_follow():
    wind = _wind()
    wind.iloc[100, wind.columns.get_loc("proton_density")] = 60.0
    nan = ds.despike(wind, 6, 3.0, "nan")
    assert np.isnan(nan["proton_density"].iloc[100]) and np.isnan(nan["flow_pressure"].iloc[100])
    med = ds.despike(wind, 6, 3.0, "median")
    assert 4 < med["proton_density"].iloc[100] < 6
    assert med["flow_pressure"].iloc[100] == pytest.approx(2e-6 * med["proton_density"].iloc[100] * med["flow_speed"].iloc[100] ** 2)
    assert list(med.columns) == SOLAR_WIND
    assert med.drop(index=wind.index[100]).notna().all().all()


def test_plasma_rule_keeps_a_jump_that_the_field_shares():
    wind = _wind()
    col = wind.columns.get_loc
    wind.iloc[100, col("flow_speed")] = 700.0
    wind.iloc[100, col("b_mag_avg")] = 15.0
    assert ds.spikes(wind, 6, 3.0, plasma_rule=False)["flow_speed"].iloc[100]
    assert not ds.spikes(wind, 6, 3.0, plasma_rule=True)["flow_speed"].iloc[100]


def test_missing_stays_missing_and_short_history_flags_nothing():
    wind = _wind()
    wind.iloc[50:60] = np.nan
    out = ds.despike(wind, 6, 3.0, "median")
    assert out.iloc[50:60].isna().all().all()
    assert not ds.spikes(wind.iloc[:ds.MIN_OBSERVED - 1] * 100, 6, 3.0).any().any()


def test_grid_has_sixteen_settings():
    assert len(ds.settings()) == 16
    with pytest.raises(ValueError):
        ds.despike(_wind(), 6, 3.0, "zero")
