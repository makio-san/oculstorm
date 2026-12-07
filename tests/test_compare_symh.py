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

