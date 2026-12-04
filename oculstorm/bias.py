"""Decaying average bias correction of the forecasts (issue 60). Off unless asked for.

b(s) = (1 - w) * b(s-1) + w * (F(s) - O(s)) is updated with the error of every forecast row s
once its target has settled, and the forecast of row t is issued as F(t) - b(t - delay).
Rows are indexed by the issue hour t, the target is t + horizon. With the default delay of 2
(1 hour ahead) the newest error in b is that of row t-2, whose target t-1 has settled when
row t is issued; the target t of row t-1 is the unsettled newest hour and is not used.

Variants: `blocks` keeps one estimate per UT block of the issue hour (quick-look Sq and
baseline errors depend on local time), and `gate` (True where the correction is off, for
example dst_min24 <= -50) neither applies nor updates b on those rows, so storms keep the
raw forecast. Everything works on the regular hourly grid of the index, so a missing row is a
missing error (b is carried) and never shortens the delay.
"""
import numpy as np
import pandas as pd

WEIGHTS = (0.02, 0.05, 0.1, 0.2)  # candidate w of the issue
DELAY = 2  # rows between the issue hour and the newest error in b, 1 hour ahead
BLOCK_HOURS = 6  # UT block length of the blocked variant
GATE_MIN24 = -50.0  # nT, dst_min24 at or below this switches the gated variant off


def _recursion(error: np.ndarray, w: float) -> np.ndarray:
    """b after each row; a NaN error leaves b as it was. Starts at 0."""
    out = np.empty(len(error))
    b = 0.0
    for i, e in enumerate(error):
        if not np.isnan(e):
            b = (1 - w) * b + w * e
        out[i] = b
    return out


def decaying_bias(forecast: pd.Series, observed: pd.Series, w: float, delay: int = DELAY,
                  blocks: int | None = None, gate: pd.Series | None = None) -> pd.Series:
    """Bias estimate usable at every row of `forecast`: built from rows at or before t - delay.

    `forecast` and `observed` (the target of each row) share an hourly DatetimeIndex. `blocks`
    hours per UT block (24 must be a multiple) gives one estimate per block of the issue hour;
    `gate` True rows are not used to update b and get b = 0.
    """
    if not 0 < w <= 1:
        raise ValueError("w must be in (0, 1]")
    if delay < 1:
        raise ValueError("delay must be at least 1: the newest target is not settled")
    if blocks is not None and (blocks <= 0 or 24 % blocks):
        raise ValueError("blocks must divide 24")
    index = forecast.index
    grid = pd.date_range(index.min(), index.max(), freq="h")
    error = (forecast - observed.reindex(index)).reindex(grid).to_numpy(dtype=float)
    off = np.zeros(len(grid), dtype=bool)
    if gate is not None:
        off = gate.reindex(grid).fillna(False).to_numpy(dtype=bool)
        error = np.where(off, np.nan, error)
    if blocks is None:
        settled = pd.Series(_recursion(error, w), index=grid).shift(delay).fillna(0.0)
    else:
        block = grid.hour // blocks
        settled = pd.Series(0.0, index=grid)
        for k in np.unique(block):
            mine = block == k
            b = pd.Series(_recursion(np.where(mine, error, np.nan), w), index=grid).shift(delay).fillna(0.0)
            settled[mine] = b[mine]
    settled[off] = 0.0
    return settled.reindex(index).rename("bias")


def correct(forecast: pd.Series, observed: pd.Series, w: float, **kwargs) -> pd.Series:
    """The bias corrected forecast F(t) - b(t - delay)."""
    return forecast - decaying_bias(forecast, observed, w, **kwargs)


def storm_gate(dst_min24: pd.Series, threshold: float = GATE_MIN24) -> pd.Series:
    """True where the gated variant is off: the 24 hour Dst minimum seen at t is at or below threshold."""
    return dst_min24 <= threshold


def onset_hours(observed: pd.Series, threshold: float = -50.0, hours: int = 6, quiet_before: int = 24) -> np.ndarray:
    """Rows whose target is one of the first `hours` hours after the observed Dst falls to `threshold`.

    An onset is a target at or below `threshold` after at least `quiet_before` targets above it.
    Defined by the observed target, like the other scoring regimes, so only used for scoring.
    """
    y = observed.to_numpy(dtype=float)
    below = y <= threshold
    out = np.zeros(len(y), dtype=bool)
    run_above = quiet_before  # the table start counts as quiet
    for i, b in enumerate(below):
        if b and run_above >= quiet_before:
            out[i : i + hours] = True
        run_above = 0 if b else run_above + 1
    return out
