"""The --symh-trend experiment of scripts/compare_models.py checks the hour convention of SYM-H."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

SPEC = importlib.util.spec_from_file_location("compare_models", Path(__file__).resolve().parent.parent / "scripts" / "compare_models.py")
compare_models = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare_models)


def test_symh_alignment_peaks_at_lag_zero_when_the_hours_agree():
    hours = pd.date_range("1995-01-01", "2020-12-31 23:00", freq="h")
    rng = np.random.default_rng(0)
    dst = pd.Series(np.cumsum(rng.normal(0, 3, len(hours))), index=hours)
    frame = pd.DataFrame({"symh_mean60": dst + rng.normal(0, 0.5, len(hours))}, index=hours)
    check = compare_models.symh_alignment(frame, dst)
    diffs = check["first_differences"]
    assert list(diffs) == ["-2", "-1", "0", "+1", "+2"]
    assert diffs["0"] > 0.9 and max(abs(diffs[k]) for k in ("-2", "-1", "+1", "+2")) < 0.1
    assert set(check["first_differences_by_period_lag_-1_0_+1"]) == set(compare_models.SYMH_PERIODS)



def test_sw_end_alignment_peaks_at_lag_zero_when_the_hours_agree():
    hours = pd.date_range("1995-01-01", "2020-12-31 23:00", freq="h")
    rng = np.random.default_rng(0)
    bz = pd.Series(rng.normal(0, 3, len(hours)), index=hours)
    frame = pd.DataFrame({"bz_mean60": bz + rng.normal(0, 0.3, len(hours))}, index=hours)
    check = compare_models.sw_end_alignment(frame, bz)
    assert check["peaks_at_lag_0"] and check["first_differences"]["0"] > 0.9
    assert set(check["first_differences_by_period_lag_-1_0_+1"]) == set(compare_models.SYMH_PERIODS)


def test_regime_comparison_adds_the_main_phase_hours():
    rng = np.random.default_rng(0)
    n = 2000
    y = np.where(np.arange(n) % 50 < 5, -80.0, -10.0) + rng.normal(0, 3, n)
    reference = y + rng.normal(0, 5, n)
    baseline, candidate = y + rng.normal(0, 3, n), y + rng.normal(0, 2, n)
    out = compare_models.regime_comparison(y, reference, baseline, candidate)
    main = (y <= -50) & (y < reference)
    assert out[compare_models.MAIN_PHASE]["n_hours"] == int(main.sum()) > 0
    assert out[compare_models.MAIN_PHASE]["n_hours"] < out["storm (Dst <= -50)"]["n_hours"]
