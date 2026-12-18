"""Feature weighted stacking of persistence and one model (issue 207).

forecast = Dst(t) + w(m_t) * change, with change = model(t) - Dst(t) the predicted change and
w(m_t) = clip(a . m_t, 0, W_MAX) a linear function of meta features known at the issue time t
(Sill et al. 2009, feature weighted linear stacking). w = 1 is the model, w = 0 persistence.

The coefficients a are fitted by ridge least squares of y - Dst(t) on the columns m_j * change,
with the meta features standardized on the fitting hours and a fixed penalty LAMBDA on every
coefficient but the constant. Every meta feature is computed from the inputs as the model saw
them at t, never from the observed target.
"""
import numpy as np
import pandas as pd

from .shrink import quiet_condition

LAMBDA = 1.0  # ridge penalty on the standardized meta features, fixed in advance
W_MAX = 1.2  # upper clip of the weight; the lower clip is 0 (never reverse the change)
CHANGE_CLIP = 10.0  # nT, |change| is clipped here as a meta feature
META = ("constant", "quiet", "sign_change", "abs_change", "vbs_mean3", "abs_dst_diff1",
        "hour_sin", "hour_cos", "imf_age", "plasma_age")
INPUTS = ("dst_lag0", "dst_min24", "vbs_mean3", "dst_diff1", "hour_sin", "hour_cos", "imf_age", "plasma_age")


def meta_features(inputs: pd.DataFrame, change) -> np.ndarray:
    """Meta features of every hour, shape (n, len(META)), from the issue time inputs and the predicted change.

    A missing vbs_mean3 (solar wind gap) or dst_diff1 counts as 0; the gap ages carry the gap and
    the quiet gate treats a missing vbs_mean3 as not quiet.
    """
    change = np.asarray(change, dtype=float)
    col = {name: inputs[name].to_numpy(dtype=float) for name in INPUTS}
    quiet = quiet_condition(col["dst_lag0"], col["dst_min24"], col["vbs_mean3"]).astype(float)
    out = np.column_stack([
        np.ones(len(change)),
        quiet,
        np.sign(change),
        np.minimum(np.abs(change), CHANGE_CLIP),
        np.nan_to_num(col["vbs_mean3"], nan=0.0),
        np.nan_to_num(np.abs(col["dst_diff1"]), nan=0.0),
        col["hour_sin"],
        col["hour_cos"],
        col["imf_age"],
        col["plasma_age"],
    ])
    assert np.isfinite(out).all(), "meta features must be finite"
    return out


def fit(y, base, change, meta: np.ndarray, lam: float = LAMBDA) -> dict:
    """Ridge fit of y - base on meta * change. Returns the coefficients and the standardization."""
    y, base, change = (np.asarray(a, dtype=float) for a in (y, base, change))
    mean = meta.mean(axis=0)
    sd = meta.std(axis=0)
    mean[0], sd[0] = 0.0, 1.0  # the constant stays 1
    sd = np.where(sd > 0, sd, 1.0)
    z = (meta - mean) / sd
    design = z * change[:, None]
    penalty = lam * np.eye(z.shape[1])
    penalty[0, 0] = 0.0
    coef = np.linalg.solve(design.T @ design + penalty, design.T @ (y - base))
    return {"coef": coef, "mean": mean, "sd": sd}


def weight(model: dict, meta: np.ndarray) -> np.ndarray:
    """w = clip(a . m, 0, W_MAX) for every hour."""
    z = (meta - model["mean"]) / model["sd"]
    return np.clip(z @ model["coef"], 0.0, W_MAX)


def blend(base, change, model: dict, meta: np.ndarray) -> np.ndarray:
    """Dst(t) + w(m) * change."""
    base, change = np.asarray(base, dtype=float), np.asarray(change, dtype=float)
    return base + weight(model, meta) * change


def coefficients(model: dict) -> dict[str, float]:
    """Fitted coefficients by meta feature name (on the standardized features)."""
    return {name: round(float(c), 4) for name, c in zip(META, model["coef"])}
