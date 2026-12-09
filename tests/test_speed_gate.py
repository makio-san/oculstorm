"""The DSCOVR flow speed quality gate of issue 114: rules, fill order and causality."""
import numpy as np
import pandas as pd

from oculstorm import realtime_inputs as rt
from oculstorm import speed_gate as sg
from oculstorm.features import SOLAR_WIND

SETTING = {"max_std": 15.0, "min_minutes": 30, "max_jump": 40.0, "b_jump": 2.0}


def gate(speed, minutes=None, spread=None, bt=None, judged=None, **kw):
    n = len(speed)
    minutes = np.full(n, 60.0) if minutes is None else minutes
    spread = np.full(n, 5.0) if spread is None else spread
    bt = np.full(n, 5.0) if bt is None else bt
    judged = np.ones(n, dtype=bool) if judged is None else judged
    return sg.speed_gate(speed, minutes, spread, bt, judged, **{**SETTING, **kw})


def test_each_check_fails_an_hour():
    speed = np.array([400.0, 400, 400, 400, 500, 400])
    minutes = np.array([60.0, 20, 60, 60, 60, 60])
    spread = np.array([5.0, 5, 25, 5, 5, 5])
    failed, _ = gate(speed, minutes, spread)
    assert failed.tolist() == [False, True, True, False, True, False]


def test_a_jump_with_a_field_change_or_unknown_field_passes():
    speed = np.array([400.0, 500, 400, 500])
    bt = np.array([5.0, 9.0, 5.0, np.nan])
    failed, _ = gate(speed, bt=bt)
    assert failed.tolist() == [False, False, False, False]


def test_jump_reference_expires_after_max_age():
    speed = np.array([400.0, 500, 500, 500, 500])
    failed, carried = gate(speed)
    assert failed.tolist() == [False, True, True, True, False]  # after 3 h the old speed no longer vetoes
    assert carried[1:4].tolist() == [400.0, 400.0, 400.0]
    assert np.isnan(carried[0])


def test_unjudged_hours_are_accepted_and_missing_hours_are_skipped():
    speed = np.array([400.0, np.nan, 600, 610])
    judged = np.array([True, True, False, True])
    failed, carried = gate(speed, judged=judged)
    assert failed.tolist() == [False, False, False, False]
    assert carried[3] == 600.0


def frames(n=8):
    index = pd.date_range("2018-01-01", periods=n, freq="h")
    merged = pd.DataFrame({c: 1.0 for c in SOLAR_WIND}, index=index)
    merged["flow_speed"] = 400.0
    merged["b_mag_avg"] = 5.0
    quality = pd.DataFrame({"speed_minutes": 60.0, "speed_std": 5.0}, index=index)
    ace = merged.copy()
    ace["flow_speed"] = 410.0
    from_ace = pd.Series(False, index=index)
    return merged, quality, ace, from_ace


def test_fill_order_ace_then_carry_forward_then_missing():
    merged, quality, ace, from_ace = frames()
    quality.iloc[2:7, quality.columns.get_loc("speed_std")] = 50.0  # hours 2..6 fail
    ace.iloc[3, ace.columns.get_loc("flow_speed")] = np.nan
    with_ace, failed = sg.gated_copy(merged, quality, ace, from_ace, True, **SETTING)
    without, _ = sg.gated_copy(merged, quality, ace, from_ace, False, **SETTING)
    assert failed.tolist() == [False, False, True, True, True, True, True, False]
    assert with_ace["flow_speed"].iloc[2] == 410.0
    assert with_ace["flow_speed"].iloc[3] == 400.0  # no ACE: last accepted, 2 h old
    assert without["flow_speed"].iloc[2:5].tolist() == [400.0, 400.0, 400.0]
    assert without["flow_speed"].iloc[5:7].isna().all()  # older than 3 h
    expected = 2e-6 * with_ace["proton_density"] * with_ace["flow_speed"] ** 2
    assert np.allclose(with_ace["flow_pressure"], expected)


def test_gated_hour_does_not_change_when_later_hours_change():
    rng = np.random.default_rng(1)
    merged, quality, ace, from_ace = frames(60)
    merged["flow_speed"] = 400 + rng.normal(0, 60, len(merged))
    merged["b_mag_avg"] = 5 + rng.normal(0, 2, len(merged))
    quality["speed_std"] = rng.uniform(0, 30, len(merged))
    quality["speed_minutes"] = rng.integers(5, 61, len(merged)).astype(float)
    ace["flow_speed"] = np.where(rng.random(len(merged)) < 0.3, np.nan, 400.0)
    for ace_fill in (True, False):
        base, base_failed = sg.gated_copy(merged, quality, ace, from_ace, ace_fill, **SETTING)
        for t in (10, 30, 50):
            later = [merged.copy(), quality.copy(), ace.copy()]
            for frame in later:
                frame.iloc[t + 1:] = frame.iloc[t + 1:] * 1.7 + 13
            out, out_failed = sg.gated_copy(*later, from_ace, ace_fill, **SETTING)
            pd.testing.assert_frame_equal(out.iloc[:t + 1], base.iloc[:t + 1])
            pd.testing.assert_series_equal(out_failed.iloc[:t + 1], base_failed.iloc[:t + 1])


def test_speed_quality_counts_and_spreads_minutes_per_hour():
    index = pd.date_range("2018-01-01", periods=120, freq="min")
    speed = np.r_[np.full(60, 400.0), np.tile([390.0, 410.0], 30)]
    speed[:50] = np.nan
    out = rt.speed_quality(pd.DataFrame({"flow_speed": speed}, index=index))
    assert out["speed_minutes"].tolist() == [10.0, 60.0]
    assert out["speed_std"].iloc[0] == 0.0
    assert abs(out["speed_std"].iloc[1] - np.std([390.0, 410.0] * 30, ddof=1)) < 1e-9


def test_grid_has_the_eight_issue_settings():
    assert len(sg.settings()) == 8
