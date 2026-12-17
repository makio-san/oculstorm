"""Revision aware correction of the unsettled newest quick-look Dst hour (issue 59).

At issue time t the newest quick-look value QL(t) is not settled yet, but the previous newest
hour has been revised since the last issue, so its error r(t-1) = QL(t-1) - Dst(t-1) is known.
The error is autocorrelated, so the corrected input is

    Dst_in(t) = QL(t) - e_hat(t),   e_hat(t) = m + rho * (r(t-1) - m),

with m the mean and rho the lag 1 autocorrelation (clipped to [0, 1]) of the last `window`
revisions, all of hours t-1 and earlier. With no revisions (r = 0 everywhere) e_hat is exactly
0, so clean inputs are left unchanged.

Variant B blends the corrected value with the model's own forecast of hour t issued at t-1:
Dst_in(t) = (1 - k) * (QL(t) - e_hat(t)) + k * F(t | t-1).
"""
import numpy as np
import pandas as pd

WINDOW = 168  # hours of past revisions for m and rho
MIN_HOURS = 24  # with fewer past revisions e_hat stays 0


def revision_correction(revisions: pd.Series, window: int = WINDOW, min_hours: int = MIN_HOURS) -> pd.DataFrame:
    """e_hat(t), m(t) and rho(t) for every hour of `revisions` (nT, indexed by hour, r(s) at hour s).

    Row t uses r(t-1), r(t-2), ... only: the series is shifted by one hour before anything is
    computed, so a change of r(t) or any later hour cannot change row t. Missing revisions are
    skipped by the rolling statistics; a missing r(t-1) gives e_hat(t) = m(t).
    """
    past = revisions.astype(float).shift(1)  # at row t: r(t-1)
    m = past.rolling(window, min_periods=min_hours).mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = past.rolling(window, min_periods=min_hours).corr(past.shift(1))
    rho = rho.where(np.isfinite(rho)).clip(0.0, 1.0).fillna(0.0)
    m = m.fillna(0.0)
    e_hat = m + rho * (past.fillna(m) - m)
    return pd.DataFrame({"e_hat": e_hat, "m": m, "rho": rho})


def blend_weight(settled, corrected, forecast) -> float:
    """Least squares k of settled = corrected + k * (forecast - corrected), clipped to [0, 1]."""
    d, a, f = (np.asarray(v, dtype=float) for v in (settled, corrected, forecast))
    ok = np.isfinite(d) & np.isfinite(a) & np.isfinite(f)
    step = f[ok] - a[ok]
    power = float(np.sum(step * step))
    if power == 0:
        return 0.0
    return float(np.clip(np.sum(step * (d[ok] - a[ok])) / power, 0.0, 1.0))


def blend(corrected, forecast, k: float) -> np.ndarray:
    """(1 - k) * corrected + k * forecast; where the forecast is missing the corrected value is kept."""
    a, f = np.asarray(corrected, dtype=float), np.asarray(forecast, dtype=float)
    return np.where(np.isfinite(f), (1 - k) * a + k * f, a)


def log_revisions(log: pd.DataFrame, settled: pd.Series | None = None) -> pd.Series:
    """Revision r(s) of every newest hour s of the live forecast log (issue 131), on a full hourly grid.

    The row of target hour T was issued with the quick-look value of hour s = T - 1 as its newest
    Dst hour (`persistence`), and `observed` of row s is the value that hour later settled to, so
    r(s) = persistence(s + 1) - observed(s). `settled` (indexed by hour) replaces `observed`, for
    example with the values the log held when they were first used. Hours without a value are missing.
    """
    hour = pd.Timedelta(hours=1)
    newest = pd.Series(log["persistence"].to_numpy(dtype=float), index=log.index - hour)
    settled = (log["observed"] if settled is None else settled).astype(float)
    grid = pd.date_range(min(newest.index.min(), settled.index.min()), settled.index.max(), freq="h")
    return (newest.reindex(grid) - settled.reindex(grid)).rename("revision")


def replay(log: pd.DataFrame, b: dict, window: int = WINDOW, min_hours: int = MIN_HOURS,
           settled: pd.Series | None = None) -> pd.DataFrame:
    """Logged forecasts corrected as if the newest hour had been corrected live (issue 131, variant A).

    `b` maps a forecast column of the log to its pass-through (forecast change per nT of the newest
    hour, measured on validation). Row T gets F(T) - b * e_hat(T - 1), where e_hat(T - 1) is the
    revision_correction of its newest hour, built from r(T - 2) and earlier, that is from rows T - 1
    and earlier only. `settled` is passed to log_revisions. Returns e_hat and one corrected column
    per key of `b`, indexed like `log`.
    """
    hour = pd.Timedelta(hours=1)
    e_hat = revision_correction(log_revisions(log, settled), window, min_hours)["e_hat"]
    e_row = e_hat.reindex(log.index - hour).fillna(0.0).to_numpy()
    out = pd.DataFrame({"e_hat": e_row}, index=log.index)
    for column, coef in b.items():
        out[column] = log[column].to_numpy(dtype=float) - float(coef) * e_row
    return out


def quiet_gated(inside: pd.Series, outside: pd.Series, gate: pd.Series) -> pd.Series:
    """Newest hour input error of a remedy used only in the hours of `gate` (issue 157).

    `inside` is the error of the remedy, `outside` the error of the input used elsewhere, both nT
    indexed by hour; `gate` is True in the hours where `inside` is wanted, computed from values
    known at t (oculstorm.shrink.quiet_condition). Where the gate is False or missing, or where
    `inside` has no value, the `outside` error is kept. Each hour depends on that hour only.
    """
    gate = gate.reindex(outside.index).eq(True)
    inside = inside.reindex(outside.index)
    return inside.where(gate & inside.notna(), outside)


REVISION_INPUTS = ("both", "prev")  # issue 158: r(t-1) and m(t), or r(t-1) only (variant R0)


def revision_inputs(revisions: pd.Series, variant: str = "both", window: int = WINDOW, min_hours: int = MIN_HOURS) -> pd.DataFrame:
    """Model inputs known at issue time from the revisions of earlier newest hours (issue 158).

    dst_prev_revision(t) is r(t-1), the revision of the previous newest hour, and with variant
    "both" dst_revision_mean(t) is m(t) of revision_correction, the online mean of r(t-1) and
    earlier. Both are 0 where fewer than `min_hours` past revisions exist (as e_hat) and where
    r(t-1) is missing, so a series of zeros (clean rows) gives zeros. Row t never reads r(t) or
    any later hour.
    """
    if variant not in REVISION_INPUTS:
        raise ValueError(f"variant must be one of {REVISION_INPUTS}")
    past = revisions.astype(float).shift(1)  # at row t: r(t-1)
    enough = past.rolling(window, min_periods=1).count() >= min_hours
    out = pd.DataFrame({"dst_prev_revision": past.where(enough, 0.0).fillna(0.0)}, index=revisions.index)
    if variant == "both":
        out["dst_revision_mean"] = revision_correction(revisions, window, min_hours)["m"].where(enough, 0.0)
    return out
