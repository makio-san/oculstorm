"""Training hour selection and reweighting for the GRU change model (issue 177, experiment).

PARIS (Camporeale 2025, arXiv:2512.06950) prunes training hours by their representer theorem
deletion residual: a ridge last layer is fitted in closed form on the penultimate features
`phi` of a trained network, and for every training hour the change in the loss on a held out
pruning set is computed if that hour were removed. Hours whose removal lowers that loss the
most (harmful), then those whose removal raises it the least (useless), go first, in steps of
STEP up to MAX_FRAC of the candidate hours; the step with the lowest pruning set MSE wins.

The pruning set is the storm hours (target Dst <= STORM_DST) of PRUNE_START to VAL_START, inside
the train years. It is held out from the fit that produces `phi`, from the ridge fit and from
the removal. Validation hours never enter, so validation stays an honest score.

DenseWeight (Steininger et al. 2021) is the cheap control arm: weights that fall with the
density of the target change, from a Gaussian kernel density estimate of the train changes.

Nothing here runs unless `scripts/train_gru.py --prune-frac` or `--dense-weight` asks for it.
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

from .data import VAL_START

PRUNE_START = "2013-01-01"
STORM_DST = -50.0
STEP = 0.05
MAX_FRAC = 0.75
RIDGE = 1.0
DENSE_EPS = 1e-3


def pruning_set(meta: pd.DataFrame, start: str = PRUNE_START, end: str = VAL_START) -> np.ndarray:
    """Boolean mask of the pruning set: storm hours (target Dst <= STORM_DST) in [start, end)."""
    index = meta.index
    inside = (index >= pd.Timestamp(start)) & (index < pd.Timestamp(end))
    return np.asarray(inside & (meta["dst_target"].to_numpy() <= STORM_DST), dtype=bool)


def penultimate_features(model: nn.Module, windows: np.ndarray, rows: np.ndarray, batch: int = 4096) -> np.ndarray:
    """The 32 unit features after the ReLU of DstGRU.head, with a constant 1 appended for the bias.

    The model is put in eval mode, so the dropout before the head is off.
    """
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(rows), batch):
            x = torch.from_numpy(np.ascontiguousarray(windows[rows[start : start + batch]]))
            _, last = model.gru(x)
            out.append(model.head[:3](last[-1]).numpy().astype("float64"))
    phi = np.concatenate(out) if out else np.empty((0, 32))
    return np.hstack([phi, np.ones((len(phi), 1))])


def deletion_effects(a_inv: np.ndarray, w: np.ndarray, phi: np.ndarray, y: np.ndarray, q: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Exact change of the pruning set MSE if each row of `phi` is left out of the ridge fit.

    With A = phi' phi + ridge I and w = A^-1 phi' y, leaving row i out gives
    w_-i = w - A^-1 phi_i c_i with c_i = r_i / (1 - h_i), r_i = y_i - phi_i w, h_i = phi_i A^-1 phi_i
    (Sherman and Morrison). The pruning residual e = q w - z becomes e - c_i q A^-1 phi_i, so the
    change is (-2 c_i phi_i A^-1 q' e + c_i^2 phi_i A^-1 q' q A^-1 phi_i) / m, computed with
    33 x 33 matrices only.
    """
    r = y - phi @ w
    p = phi @ a_inv
    h = np.einsum("ij,ij->i", p, phi)
    c = r / (1 - h)
    e = q @ w - z
    g = a_inv @ (q.T @ e)
    m = a_inv @ (q.T @ q) @ a_inv
    quad = np.einsum("ij,jk,ik->i", phi, m, phi)
    return (-2 * c * (phi @ g) + c**2 * quad) / len(z)


def paris_prune(
    phi: np.ndarray, y: np.ndarray, q: np.ndarray, z: np.ndarray, frac: float | None = None,
    step: float = STEP, max_frac: float = MAX_FRAC, ridge: float = RIDGE,
) -> dict:
    """Remove candidate rows in steps of `step` up to `max_frac` and pick the kept set.

    `phi`, `y`: features and targets of the candidate training rows; `q`, `z`: those of the
    pruning set. Every step recomputes the deletion effects on the rows still kept, removes the
    `step` share (of all candidates) with the lowest effect, and downdates the ridge system by
    the removed rows. `frac` None picks the step with the lowest pruning set MSE (auto), else
    the step nearest to `frac`. Returns the kept mask, the chosen fraction and the path.
    """
    n, d = phi.shape
    n_steps = int(round(max_frac / step))
    per_step = int(round(step * n))
    removed_at = np.full(n, n_steps + 1)  # step after which a row is gone; n_steps + 1 = never
    a = phi.T @ phi + ridge * np.eye(d)
    b = phi.T @ y
    path = []
    for k in range(n_steps + 1):
        w = np.linalg.solve(a, b)
        path.append({"removed_frac": round(k * per_step / n, 4), "pruning_mse": float(np.mean((q @ w - z) ** 2))})
        if k == n_steps:
            break
        alive = np.flatnonzero(removed_at > n_steps)
        effect = deletion_effects(np.linalg.inv(a), w, phi[alive], y[alive], q, z)
        out = alive[np.argsort(effect, kind="stable")[:per_step]]
        removed_at[out] = k
        a -= phi[out].T @ phi[out]
        b -= phi[out].T @ y[out]
    mses = [p["pruning_mse"] for p in path]
    if frac is None:
        best = int(np.argmin(mses))
    else:
        best = int(np.argmin([abs(p["removed_frac"] - frac) for p in path]))
    return {"keep": removed_at >= best, "removed_frac": path[best]["removed_frac"], "step": best, "path": path}


def dense_weights(d: np.ndarray, alpha: float, eps: float = DENSE_EPS, grid: int = 4096) -> np.ndarray:
    """DenseWeight on the target change `d`: max(1 - alpha * normalised density, eps), mean 1.

    The density is a Gaussian kernel estimate (Silverman bandwidth) evaluated on a fine grid and
    interpolated, so it costs O(n) instead of O(n^2). It is scaled to [0, 1] over the rows.
    `alpha` 0 gives equal weights.
    """
    d = np.asarray(d, dtype=float)
    sigma = d.std()
    iqr = np.subtract(*np.percentile(d, [75, 25]))
    bw = 0.9 * min(sigma, iqr / 1.34 if iqr > 0 else sigma) * len(d) ** -0.2
    bw = bw if bw > 0 else 1.0
    lo, hi = d.min() - 4 * bw, d.max() + 4 * bw
    edges = np.linspace(lo, hi, grid + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    counts, _ = np.histogram(d, bins=edges)
    dx = edges[1] - edges[0]
    half = int(np.ceil(4 * bw / dx))
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) * dx / bw) ** 2)
    density = np.convolve(counts, kernel, mode="same")
    p = np.interp(d, centres, density)
    span = p.max() - p.min()
    p = (p - p.min()) / span if span > 0 else np.zeros_like(p)
    w = np.maximum(1 - alpha * p, eps)
    return w / w.mean()


def kept_share_by_bin(dst_target: np.ndarray, keep: np.ndarray, edges=(-np.inf, -100, -50, -30, 0, np.inf)) -> dict:
    """Share of candidate hours kept per bin of target Dst (nT)."""
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = (dst_target > lo) & (dst_target <= hi)
        out[f"({lo:g}, {hi:g}]"] = {"n_hours": int(inside.sum()),
                                     "kept_share": round(float(keep[inside].mean()), 4) if inside.any() else None}
    return out
