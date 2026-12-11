"""The live replay (issue 145) must rebuild what the live run saw and never read the test years."""
import numpy as np
import pandas as pd
import pytest

from oculstorm import live_replay as replay
from oculstorm.live import solar_wind_hourly
from oculstorm.sequences import WINDOW


def test_test_years_are_refused():
    with pytest.raises(ValueError):
        replay.refuse_test_days(pd.Timestamp("2026-10-30"))
    replay.refuse_test_days(pd.Timestamp("2026-10-31"))


def test_r0_history_holds_only_hours_before_the_target():
    target = pd.Timestamp("2026-11-20 10:00")
    rows = pd.date_range(target - pd.Timedelta(hours=30), target, freq="h")
    log = pd.DataFrame({"observed": np.arange(len(rows), dtype=float)}, index=rows)
    history = replay.r0_history(log, target)
    assert len(history) == WINDOW
    assert history.index.max() == target - pd.Timedelta(hours=1)
    assert target not in history.index


def test_r0_history_leaves_hours_without_a_row_missing():
    target = pd.Timestamp("2026-11-20 10:00")
    rows = pd.date_range(target - pd.Timedelta(hours=WINDOW), target - pd.Timedelta(hours=1), freq="h").delete(3)
    log = pd.DataFrame({"observed": 1.0}, index=rows)
    assert replay.r0_history(log, target).isna().sum() == 1


def test_histories_replace_the_newest_hour_then_all():
    hours = pd.date_range("2026-11-20", periods=WINDOW, freq="h")
    r0 = pd.Series(-10.0, index=hours)
    omni = pd.Series(5.0, index=pd.date_range("2026-11-19", periods=72, freq="h"))
    h = replay.histories(r0, omni)
    assert (h["R0"] == -10).all()
    assert h["R1"].iloc[-1] == 5 and (h["R1"].iloc[:-1] == -10).all()
    assert (h["R2"] == 5).all()


def test_same_run_commit_is_the_first_at_or_after_issue():
    commits = pd.DataFrame({"sha": ["a", "b", "c"]}, index=pd.to_datetime(["2026-11-20 09:08:30", "2026-11-20 10:08:40", "2026-11-20 13:08:00"]))
    assert replay.same_run_commit(commits, pd.Timestamp("2026-11-20 10:08")) == "b"
    assert replay.same_run_commit(commits, pd.Timestamp("2026-11-20 11:08")) is None


def test_propagation_delays_by_the_flat_l1_travel_time():
    minutes = pd.DataFrame(
        {"speed": 400.0, "density": 5.0, "temperature": 1e5, "by": 1.0, "bz": -2.0, "bt": 5.0},
        index=pd.date_range("2026-11-20 00:00", periods=180, freq="min"),
    )
    rows = replay.propagate(minutes)
    first = pd.Timestamp(rows[1][0])
    delay = (replay.L1_X_RE - replay.BOWSHOCK_RE) * replay.EARTH_RADIUS_KM / 400.0
    assert abs((first - minutes.index[0]).total_seconds() - delay) < 1
    hourly = solar_wind_hourly(rows)
    assert hourly.index.min() >= minutes.index[0]
    assert np.allclose(hourly["bz_gsm"].dropna(), -2.0)
