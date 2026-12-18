"""Online quiet baseline offset of the input Dst (issue 212)."""
import numpy as np
import pandas as pd
import pytest

from oculstorm.dst_offset import MIN_QUIET, design, fit_quiet_model, offset, quiet_hours


def table(start: str = "2016-01-01", hours: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Quiet synthetic hourly table: northward field, steady wind, Dst around a pressure term."""
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, periods=hours, freq="h")
    pressure = rng.uniform(0.5, 4.0, hours)
    df = pd.DataFrame({
        "flow_pressure": pressure,
        "flow_speed": np.full(hours, 400.0),
        "bz_gsm": np.full(hours, 2.0),
        "f107": np.full(hours, 100.0),
    }, index=index)
    df["dst"] = -10.0 + 7.0 * np.sqrt(pressure) + rng.normal(0, 1, hours)
    return df


def test_fit_recovers_the_pressure_term_and_uses_train_years_only():
    df = table("2016-06-01", 6000)  # runs into 2017
    model = fit_quiet_model(df)
    assert model["coef"]["sqrt_pressure"] == pytest.approx(7.0, abs=0.3)
    assert pd.Timestamp(model["end"]) < pd.Timestamp("2017-01-01")
    late = df.copy()
    late.loc[late.index >= "2017-01-01", "dst"] += 500.0  # validation hours never change the fit
    assert fit_quiet_model(late)["coef"] == model["coef"]


def test_fit_refuses_a_table_without_train_years():
    with pytest.raises(ValueError):
        fit_quiet_model(table("2017-02-01", 100))


def test_offset_finds_a_level_step_and_is_zero_without_enough_quiet_hours():
    df = table()
    model = fit_quiet_model(df)
    shifted = df.copy()
    shifted["dst"] += 12.0
    est = offset(shifted, model, 168) - offset(df, model, 168)
    assert (est.iloc[: MIN_QUIET + 1] == 0).all()  # too few quiet hours yet
    assert est.iloc[300:].to_numpy() == pytest.approx(12.0, abs=0.5)


def test_storm_hours_are_not_quiet():
    df = table(hours=200)
    df.loc[df.index[100:110], "dst"] = -60.0
    q = quiet_hours(df)
    assert not q.iloc[100:133].any()  # dst_min24 <= -30 for 24 hours after the last storm hour
    assert q.iloc[:100].all()


@pytest.mark.parametrize("window", [168, 648])
def test_offset_at_t_ignores_hours_t_minus_1_and_later(window):
    df = table(hours=1500)
    model = fit_quiet_model(df)
    t = 1200
    before = offset(df, model, window).iloc[t]
    for k in (-1, 0, 1):
        changed = df.copy()
        changed.iloc[t + k, changed.columns.get_loc("dst")] -= 80.0
        changed.iloc[t + k, changed.columns.get_loc("flow_pressure")] = 30.0
        assert offset(changed, model, window).iloc[t] == before


def test_design_has_no_value_for_a_missing_pressure():
    df = table(hours=10)
    df.iloc[3, df.columns.get_loc("flow_pressure")] = np.nan
    X = design(df)
    assert X.iloc[3].isna().any() and X.drop(index=df.index[3]).notna().all().all()
