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
