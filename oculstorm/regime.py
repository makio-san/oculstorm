"""Route active hours to a storm specialist change model (issue 171).

The causal quiet gate of issue 32 (oculstorm.shrink.quiet_condition) splits the hours by what
hour t can tell: dst_lag0, dst_min24 and vbs_mean3 as the model sees them. A second XGBoost
change model is fitted only on the active training hours (not quiet, a missing value counts as
active). In the active hours the forecast is the specialist (hard) or the fixed mean of the
specialist and the production model (soft); quiet hours always keep the production model.
Nothing here looks at the target or at hours after t.
"""
import numpy as np
import pandas as pd

from oculstorm.shrink import quiet_condition

MODES = ("hard", "soft")
SOFT_WEIGHT = 0.5  # share of the specialist in the soft mode, fixed in advance, never tuned
GATE_COLUMNS = ("dst_lag0", "dst_min24", "vbs_mean3")


def active_hours(X: pd.DataFrame) -> np.ndarray:
    """Hours outside the causal quiet condition, from the feature columns of row t only."""
    missing = [c for c in GATE_COLUMNS if c not in X.columns]
    if missing:
        raise KeyError(f"the regime gate needs the feature columns {missing}")
    return ~quiet_condition(X["dst_lag0"], X["dst_min24"], X["vbs_mean3"])


def route(production, specialist, active, mode: str) -> np.ndarray:
    """Production forecast in quiet hours; specialist (hard) or their fixed mean (soft) in active hours."""
    if mode not in MODES:
        raise ValueError(f"unknown regime split mode {mode!r}")
    production, specialist = np.asarray(production, dtype=float), np.asarray(specialist, dtype=float)
    weight = 1.0 if mode == "hard" else SOFT_WEIGHT
    blended = weight * specialist + (1 - weight) * production
    return np.where(np.asarray(active, dtype=bool), blended, production)
