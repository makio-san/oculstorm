"""The revision aware correction of the newest Dst hour (issue 59): causality, zero on clean inputs, estimates."""
import importlib.util
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from oculstorm.anchor import MIN_HOURS, WINDOW, blend, blend_weight, log_revisions, quiet_gated, replay, revision_correction
from oculstorm.augment import newest_hour_error

SPEC = importlib.util.spec_from_file_location("compare_models_anchor", Path(__file__).resolve().parent.parent / "scripts" / "compare_models.py")
compare_models = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare_models)

HOURS = pd.date_range("2018-01-01", periods=2000, freq="h")


def test_no_hour_at_or_after_t_changes_e_hat_of_t():
    revisions = newest_hour_error(HOURS, seed=3)
    base = revision_correction(revisions)
    for t in [0, 1, MIN_HOURS, WINDOW, 700, len(HOURS) - 1]:
        changed = revisions.copy()
        changed.iloc[t:] = 50.0 + np.arange(len(HOURS) - t)  # every hour from t on, t included
        got = revision_correction(changed)
        pd.testing.assert_frame_equal(got.iloc[: t + 1], base.iloc[: t + 1])


def test_an_earlier_revision_does_change_e_hat():
    revisions = newest_hour_error(HOURS, seed=3)
    changed = revisions.copy()
    changed.iloc[699] += 10.0
    assert revision_correction(changed)["e_hat"].iloc[700] != revision_correction(revisions)["e_hat"].iloc[700]


def test_no_revisions_give_exactly_zero():
    est = revision_correction(pd.Series(0.0, index=HOURS))
    assert (est["e_hat"] == 0).all() and (est["rho"] == 0).all() and (est["m"] == 0).all()


def test_warm_up_hours_stay_zero_and_rho_stays_in_range():
    est = revision_correction(newest_hour_error(HOURS, seed=4))
    assert (est["e_hat"].iloc[:MIN_HOURS] == 0).all()
    assert est["rho"].between(0, 1).all()
    anti = pd.Series(np.where(np.arange(len(HOURS)) % 2 == 0, 1.0, -1.0), index=HOURS)  # lag 1 autocorrelation -1
    assert (revision_correction(anti)["rho"] == 0).all()


def test_estimates_match_an_ar1_series():
    long = pd.date_range("2018-01-01", periods=20000, freq="h")
    revisions = newest_hour_error(long, seed=5)
    est = revision_correction(revisions).iloc[WINDOW:]
    assert abs(est["m"].mean() + 3.0) < 0.2
    assert abs(est["rho"].mean() - 0.6) < 0.05
    corrected = (revisions - revision_correction(revisions)["e_hat"]).iloc[WINDOW:]
    assert np.sqrt(np.mean(corrected**2)) < 0.7 * np.sqrt(np.mean(revisions.iloc[WINDOW:] ** 2))


def test_blend_weight_recovers_k_and_blend_keeps_missing_forecasts():
    rng = np.random.default_rng(0)
    settled, corrected = rng.normal(size=5000), rng.normal(size=5000)
    forecast = corrected + (settled - corrected) / 0.4 + rng.normal(scale=0.01, size=5000)
    assert abs(blend_weight(settled, corrected, forecast) - 0.4) < 0.01
    assert blend_weight(settled, corrected, corrected) == 0.0
    assert list(blend([1.0, 2.0], [3.0, np.nan], 0.5)) == [2.0, 2.0]


def test_ut_mean_profile_edges():
    hours = pd.date_range("2018-01-01", periods=24, freq="h")
    profile = compare_models.ut_mean_profile(hours)
    assert profile[5] == profile[6] == -8.0
    assert all(profile[h] == 0.0 for h in [17, 18, 23, 0, 1])
    assert -8.0 < profile[3] < 0.0 and -8.0 < profile[12] < 0.0


def live_log(n: int = 400, seed: int = 7) -> pd.DataFrame:
    """A live log like forecasts.csv: persistence of row T is the unsettled quick-look of hour T - 1."""
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2026-11-14 12:00", periods=n, freq="h")
    observed = pd.Series(np.cumsum(rng.normal(size=n)), index=hours)
    error = newest_hour_error(hours, seed)
    persistence = (observed + error).shift(1)
    log = pd.DataFrame({"gru": persistence + rng.normal(size=n), "xgb": persistence + rng.normal(size=n),
                        "persistence": persistence, "observed": observed}, index=hours).iloc[1:]
    log.index.name = "target"
    return log.drop(log.index[[50, 51, 200]])  # hours the live run missed


def test_log_revisions_are_quick_look_minus_observed_of_the_newest_hour():
    log = live_log()
    r = log_revisions(log)
    t = log.index[100]
    assert r[t - pd.Timedelta(hours=1)] == log.loc[t, "persistence"] - log.loc[t - pd.Timedelta(hours=1), "observed"]
    assert r.index.freq == "h" or (r.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()


def test_replay_of_row_t_uses_rows_before_t_only():
    log = live_log()
    b = {"gru": 1.2, "xgb": 0.9}
    base = replay(log, b)
    for i in [0, 30, 120, 250, len(log) - 1]:
        changed = log.copy()
        changed.iloc[i:, :] = changed.iloc[i:, :] + 40.0  # row i and every later row, forecasts, persistence and observed
        got = replay(changed, b)
        pd.testing.assert_series_equal(got["e_hat"].iloc[: i + 1], base["e_hat"].iloc[: i + 1])
    t = log.index[300]
    assert base.loc[t, "gru"] == log.loc[t, "gru"] - 1.2 * base.loc[t, "e_hat"]
    assert base.loc[t, "xgb"] == log.loc[t, "xgb"] - 0.9 * base.loc[t, "e_hat"]


def test_replay_corrects_toward_the_settled_value_and_is_zero_without_revisions():
    log = live_log(2000)
    out = replay(log, {"persistence": 1.0})
    settled = log["observed"].shift(1, freq="h").reindex(log.index)
    ok = settled.notna() & (log.index >= log.index[WINDOW])
    raw = np.sqrt(np.mean((log["persistence"] - settled)[ok] ** 2))
    corrected = np.sqrt(np.mean((out["persistence"] - settled)[ok] ** 2))
    assert corrected < 0.7 * raw
    clean = log.copy()
    clean["persistence"] = clean["observed"].shift(1, freq="h").reindex(clean.index)
    assert (replay(clean.dropna(), {"gru": 1.0})["e_hat"] == 0).all()


def test_settled_values_replace_observed_in_the_revisions():
    log = live_log()
    settled = log["observed"] + 2.0
    r = log_revisions(log, settled)
    assert np.allclose((log_revisions(log) - r).dropna(), 2.0)


def test_observed_at_first_use_keeps_the_value_seen_two_rows_later(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    rows = ["2026-11-14T12:00,x,1,1,1,{a}", "2026-11-14T13:00,x,1,1,1,{b}", "2026-11-14T14:00,x,1,1,1,{c}",
            "2026-11-14T15:00,x,1,1,1,"]
    snapshots = [rows[:2], rows[:3], rows[:4], rows[:4]]
    values = [dict(a=1, b=""), dict(a=2, b=5, c=""), dict(a=3, b=6, c=9), dict(a=4, b=7, c=10)]
    for snap, val in zip(snapshots, values):
        text = "target,issued,gru,xgb,persistence,observed\n" + "\n".join(r.format(**{"a": "", "b": "", "c": "", **val}) for r in snap)
        (tmp_path / "forecasts.csv").write_text(text + "\n")
        git("add", "forecasts.csv")
        git("commit", "-q", "-m", "log")
    head = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    known = compare_models.observed_at_first_use(head, repo=tmp_path)
    # 12:00 is fixed by the commit that adds 14:00 (value 2), 13:00 by the one that adds 15:00 (value 6);
    # the last commit adds no target, so its revisions are never used.
    assert known.to_dict() == {pd.Timestamp("2026-11-14 12:00"): 2.0, pd.Timestamp("2026-11-14 13:00"): 6.0}


def test_quiet_gated_uses_the_remedy_only_in_gate_hours_with_a_value():
    hours = pd.date_range("2018-01-01", periods=5, freq="h")
    inside = pd.Series([1.0, 2.0, np.nan, 4.0, 5.0], index=hours)
    outside = pd.Series([-1.0, -2.0, -3.0, -4.0, -5.0], index=hours)
    gate = pd.Series([True, False, True, True], index=hours[:4])  # the last hour has no gate value: not gated
    assert quiet_gated(inside, outside, gate).tolist() == [1.0, -2.0, -3.0, 4.0, -5.0]


def test_quiet_gated_hour_depends_on_that_hour_only():
    rng = np.random.default_rng(0)
    inside, outside = (pd.Series(rng.normal(size=len(HOURS)), index=HOURS) for _ in range(2))
    gate = pd.Series(rng.random(len(HOURS)) < 0.6, index=HOURS)
    base = quiet_gated(inside, outside, gate)
    t = 1000
    changed_inside, changed_gate = inside.copy(), gate.copy()
    changed_inside.iloc[t:] += 50.0
    changed_gate.iloc[t:] = ~changed_gate.iloc[t:]
    moved = quiet_gated(changed_inside, outside, changed_gate)
    assert moved.iloc[:t].equals(base.iloc[:t])


def test_gate_is_off_by_default():
    source = Path(compare_models.__file__).read_text()
    assert 'add_argument("--gate", choices=GATES, default="none"' in source
    assert compare_models.GATES[0] == "none"
