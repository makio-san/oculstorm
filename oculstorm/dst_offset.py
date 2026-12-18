"""Online quiet baseline offset of the input Dst (issue 212). Off by default.

A Dst version made with a different baseline (real-time or provisional Kyoto Dst against the
final Dst the models were trained on) is shifted by a level offset that changes slowly, about
one step per month. Persistence does not care about a level offset; the change models do,
because they learned a level dependent recovery on final Dst.

`fit_quiet_model` fits the quiet time level of final Dst on the training years only, by least
squares on quiet hours, from the solar wind pressure term of the O'Brien and McPherron (2000)
Dst* correction, the season, the UT hour and F10.7. `offset` is the rolling median of the
observed Dst minus that model over the quiet hours in [t - window, t - 2]: hour t - 1 is left
out because live it may not be settled yet. With fewer than MIN_QUIET quiet hours the offset is
0. The estimate at hour t uses the table up to t - 2 only.
"""
import numpy as np
import pandas as pd

from .data import VAL_START
from .shrink import quiet_condition

QUIET_MIN24 = -30.0  # nT, dst_min24 must also be above this for a fitting or offset hour
MIN_QUIET = 48  # quiet hours a window needs, else the offset is 0
WINDOWS = (168, 648)  # hours, fixed by the issue, not tuned
SETTLED_LAG = 2  # the newest hour an estimate at t may use is t - 2
REGRESSORS = ("const", "sqrt_pressure", "doy_sin", "doy_cos", "hour_sin", "hour_cos", "f107")


def design(df: pd.DataFrame) -> pd.DataFrame:
    """Regressors of the quiet time model for every hour of the table (NaN where an input is missing)."""
    hour, doy = df.index.hour, df.index.day_of_year
    pressure = df["flow_pressure"].astype(float)
    return pd.DataFrame({
        "const": 1.0,
        "sqrt_pressure": np.sqrt(pressure.where(pressure >= 0)),
        "doy_sin": np.sin(2 * np.pi * doy / 365.25),
        "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "f107": df["f107"].astype(float),
    }, index=df.index)[list(REGRESSORS)]


def quiet_hours(df: pd.DataFrame) -> pd.Series:
    """Hours that are quiet as far as each hour itself can tell (issue 32 condition and dst_min24 > -30)."""
    dst = df["dst"].astype(float)
    min24 = dst.rolling(24, min_periods=1).min()
    v, bz = df["flow_speed"].astype(float), df["bz_gsm"].astype(float)
    vbs = (v * (-bz).clip(lower=0) * 1e-3).rolling(3, min_periods=1).mean()
    quiet = quiet_condition(dst, min24, vbs)
    with np.errstate(invalid="ignore"):
        quiet &= (min24 > QUIET_MIN24).to_numpy()
    return pd.Series(quiet, index=df.index)


def fit_quiet_model(train_df: pd.DataFrame) -> dict:
    """Least squares coefficients of dst ~ REGRESSORS on the quiet training hours (before VAL_START only)."""
    train = train_df[train_df.index < VAL_START]
    if not len(train):
        raise ValueError("no training hours before the validation years")
    X = design(train)
    y = train["dst"].astype(float)
    rows = quiet_hours(train) & X.notna().all(axis=1) & y.notna()
    coef, *_ = np.linalg.lstsq(X[rows].to_numpy(), y[rows].to_numpy(), rcond=None)
    residual = y[rows].to_numpy() - X[rows].to_numpy() @ coef
    return {"coef": dict(zip(REGRESSORS, map(float, coef))), "n_hours": int(rows.sum()),
            "residual_sd": float(np.std(residual)), "end": str(train.index.max())}


def quiet_level(df: pd.DataFrame, model: dict) -> pd.Series:
    """Quiet time Dst of the model for every hour (NaN where an input is missing)."""
    X = design(df)
    return X @ pd.Series(model["coef"])[X.columns]


def offset(df: pd.DataFrame, model: dict, window: int) -> pd.Series:
    """Median of dst - quiet_level over the quiet hours in [t - window, t - 2], 0 with fewer than MIN_QUIET.

    The index must be the regular hourly grid of load_hourly, so a shift of rows is a shift of hours.
    """
    if window <= SETTLED_LAG:
        raise ValueError("the window must reach past t - 2")
    residual = (df["dst"].astype(float) - quiet_level(df, model)).where(quiet_hours(df))
    span = window - SETTLED_LAG + 1  # hours t - window .. t - 2
    est = residual.shift(SETTLED_LAG).rolling(span, min_periods=MIN_QUIET).median()
    return est.fillna(0.0).rename(f"dst_offset_{window}h")
