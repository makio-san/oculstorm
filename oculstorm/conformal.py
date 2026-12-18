"""Online quantile tracking of the 80% GRU error band with delayed settled feedback (issue 197).

Usage: python -m oculstorm.conformal [--out reports/experiments/197-tracked-error-band.json]
Reads : data/kaggle/omni2_hourly.parquet and the production 1 hour GRU (as scripts/compare_models.py
        loads it for the validation years)
Writes: the JSON report, nothing else

Off by default: nothing in the live forecast, docs/error_bands.json or the dashboard calls this module.

The band around a forecast f(t) is [f(t) + base_low(t) + q_low(t), f(t) + base_high(t) + q_high(t)].
Each side is tracked on its own (Angelopoulos, Candes and Tibshirani 2023):
    q_high(t+1) = q_high(t) + eta * (miss_above(t) - alpha)
    q_low(t+1)  = q_low(t)  - eta * (miss_below(t) - alpha)
with alpha = 0.1 per side for an 80% band. The feedback is delayed: the band of issue hour t only uses
the misses of target hours at or before t + 1 - delay, the hours already settled at issue time.

Variants scored here, every one against the static regime band of scripts/build_dashboard.py:
- plain: base 0, q starts at the static quiet q10 and q90.
- regime: base is the static regime band of the issue-time Dst, q starts at 0 (a tracked shift on top).
Each with eta 0.05, 0.2 and 0.5 nT and the equal weight average of their edges.

Split: the static band and the starting edges are fitted on 2017 to 2018; eta is chosen on 2017 to 2018
by a rule fixed in advance; both bands are scored on 2019 to 2020. The 2017 to 2020 comparison with the
production band (fitted in sample on 2017 to 2020) is reported too. Nothing from 2021 onwards is read.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ROOT, TEST_START, VAL_START

OUT = ROOT / "reports" / "experiments" / "197-tracked-error-band.json"
ALPHA = 0.1  # miss rate per side of the 80% band
DELAY = 2  # hours: at issue time t the newest settled target hour is t - 1
ETAS = (0.05, 0.2, 0.5)  # nT per hour, fixed in advance by the issue
FIT_END = "2019-01-01"  # static band, starting edges and eta from 2017 to 2018; 2019 to 2020 scored
SEED = 12345  # issue 30 newest hour error copy
SCENARIOS = {
    "a_clean": None,
    "b_newest_error": {"mean": -3.0, "std": 4.0},
    "c_newest_error_m4.7": {"mean": -4.7, "std": 4.0},
}
OBSERVED_REGIMES = {
    "all": lambda y: np.ones(len(y), dtype=bool),
    "quiet": lambda y: y > -50,
    "storm": lambda y: y <= -50,
    "intense": lambda y: y <= -100,
}
MIN_MONTH_HOURS = 200  # months with fewer scored hours are left out of the lowest monthly coverage


def track_band(forecast: pd.Series, observed: pd.Series, q_low0: float, q_high0: float, eta: float,
               alpha: float = ALPHA, delay: int = DELAY, base: pd.DataFrame | None = None) -> pd.DataFrame:
    """Lower and upper band edges per issue hour, tracked online from delayed misses.

    `forecast` and `observed` are indexed by the issue hour t; observed is the value of the target hour.
    `base` (columns low and high, offsets in nT per hour) is added under the tracked offsets; without
    it the tracked offsets are the band. Hour t only reads misses of issue hours at or before t - delay,
    whose targets are settled at issue time. Missing hours are skipped: they get no band and give no
    feedback, but the clock keeps running on the regular hourly grid.
    Returns columns low, high (edges, nT) and q_low, q_high (tracked offsets) on the index of forecast.
    """
    if delay < 1:
        raise ValueError("delay must be at least 1 hour: the target of hour t is not known at t")
    grid = pd.date_range(forecast.index.min(), forecast.index.max(), freq="h")
    f = forecast.reindex(grid).to_numpy(dtype=float)
    y = observed.reindex(forecast.index).reindex(grid).to_numpy(dtype=float)
    if base is None:
        b_low = b_high = np.zeros(len(grid))
    else:
        b_low = base["low"].reindex(grid).to_numpy(dtype=float)
        b_high = base["high"].reindex(grid).to_numpy(dtype=float)
    n = len(grid)
    q_low_out, q_high_out = np.empty(n), np.empty(n)
    low, high = np.full(n, np.nan), np.full(n, np.nan)
    q_low, q_high = float(q_low0), float(q_high0)
    for t in range(n):
        j = t - delay
        if j >= 0 and np.isfinite(y[j]) and np.isfinite(low[j]) and np.isfinite(high[j]):
            q_high += eta * (float(y[j] > high[j]) - alpha)
            q_low -= eta * (float(y[j] < low[j]) - alpha)
        q_low_out[t], q_high_out[t] = q_low, q_high
        low[t] = f[t] + b_low[t] + q_low
        high[t] = f[t] + b_high[t] + q_high
    out = pd.DataFrame({"low": low, "high": high, "q_low": q_low_out, "q_high": q_high_out}, index=grid)
    return out.reindex(forecast.index)


def interval_score(y: np.ndarray, low: np.ndarray, high: np.ndarray, coverage: float = 1 - 2 * ALPHA) -> np.ndarray:
    """Winkler interval score per hour: width plus 2 / (1 - coverage) times the distance outside."""
    a = 1 - coverage
    return (high - low) + (2 / a) * np.clip(low - y, 0, None) + (2 / a) * np.clip(y - high, 0, None)


def band_statistics(observed: pd.Series, low: pd.Series, high: pd.Series) -> dict:
    """Coverage, shares above and below, mean width and interval score per observed regime."""
    y = observed.to_numpy(dtype=float)
    lo, hi = low.reindex(observed.index).to_numpy(dtype=float), high.reindex(observed.index).to_numpy(dtype=float)
    score = interval_score(y, lo, hi)
    inside = (y >= lo) & (y <= hi)
    out = {}
    for name, mask_fn in OBSERVED_REGIMES.items():
        m = mask_fn(y)
        if not m.any():
            out[name] = {"hours": 0}
            continue
        out[name] = {
            "hours": int(m.sum()),
            "coverage": round(float(inside[m].mean()), 4),
            "above": round(float((y[m] > hi[m]).mean()), 4),
            "below": round(float((y[m] < lo[m]).mean()), 4),
            "mean_width": round(float((hi[m] - lo[m]).mean()), 3),
            "interval_score": round(float(score[m].mean()), 3),
        }
    monthly = pd.Series(inside, index=observed.index).groupby(observed.index.to_period("M")).agg(["mean", "size"])
    monthly = monthly[monthly["size"] >= MIN_MONTH_HOURS]
    out["all"]["lowest_monthly_coverage"] = round(float(monthly["mean"].min()), 4)
    out["all"]["lowest_month"] = str(monthly["mean"].idxmin())
    return out


def block_bootstrap_mean(values: np.ndarray, mask: np.ndarray, n_boot: int = 2000, block: int = 168, seed: int = 0) -> list:
    """95% interval of the mean of `values` over `mask` hours, by moving blocks of consecutive hours."""
    values, mask = np.asarray(values, dtype=float), np.asarray(mask, dtype=bool)
    n = len(values)
    block = min(block, n)
    starts = np.random.default_rng(seed).integers(0, n - block + 1, size=(n_boot, int(np.ceil(n / block))))

    def total(v: np.ndarray) -> np.ndarray:
        c = np.concatenate([[0.0], np.cumsum(v)])
        return c[block:] - c[:-block]  # sum over rows [s, s + block) for every start s

    counts = total(mask.astype(float))[starts].sum(axis=1)
    sums = total(np.where(mask, values, 0.0))[starts].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        means = sums / counts
    low, high = np.nanquantile(means, [0.025, 0.975])
    return [round(float(low), 3), round(float(high), 3)]




def static_offsets(dst_lag0: pd.Series, regimes: list[dict]) -> pd.DataFrame:
    """Static regime offsets (q10, q90) per hour, the regime of the issue-time Dst, as scripts/live_forecast.py picks it."""
    picked = [next(r for r in regimes if r["above"] is None or v > r["above"]) for v in dst_lag0.to_numpy(dtype=float)]
    return pd.DataFrame({"low": [r["q10"] for r in picked], "high": [r["q90"] for r in picked]}, index=dst_lag0.index)


def tracked_bands(frame: pd.DataFrame, regimes: list[dict]) -> dict:
    """Every tracked band of the issue on one scenario frame: name to DataFrame with low and high."""
    quiet = next(r for r in regimes if r["name"] == "quiet")
    base = static_offsets(frame["dst_lag0"], regimes)
    out = {}
    for variant, kwargs in {"plain": {"q_low0": quiet["q10"], "q_high0": quiet["q90"]},
                            "regime": {"q_low0": 0.0, "q_high0": 0.0, "base": base}}.items():
        runs = [track_band(frame["gru"], frame["observed"], eta=eta, **kwargs) for eta in ETAS]
        for eta, run in zip(ETAS, runs):
            out[f"{variant}_eta{eta}"] = run[["low", "high"]]
        out[f"{variant}_avg"] = sum(r[["low", "high"]] for r in runs) / len(runs)
    return out


def choose(fit_stats: dict, variant: str) -> str:
    """The rule fixed before scoring: among the bands of `variant` whose 2017 to 2018 coverage is within
    75% to 85% on every scenario, the lowest clean interval score; if none, the smallest worst coverage gap."""
    names = [f"{variant}_eta{eta}" for eta in ETAS] + [f"{variant}_avg"]
    cover = {n: [fit_stats[s][n]["all"]["coverage"] for s in SCENARIOS] for n in names}
    eligible = [n for n in names if all(0.75 <= c <= 0.85 for c in cover[n])]
    if eligible:
        return min(eligible, key=lambda n: fit_stats["a_clean"][n]["all"]["interval_score"])
    return min(names, key=lambda n: max(abs(c - 0.8) for c in cover[n]))


def paired(frame: pd.DataFrame, candidate: pd.DataFrame, reference: pd.DataFrame) -> dict:
    """Candidate minus reference: mean interval score and width, with 95% block bootstrap intervals."""
    y = frame["observed"].to_numpy(dtype=float)
    c, r = candidate.reindex(frame.index), reference.reindex(frame.index)
    score = interval_score(y, c["low"].to_numpy(), c["high"].to_numpy()) - interval_score(y, r["low"].to_numpy(), r["high"].to_numpy())
    width = (c["high"] - c["low"]).to_numpy() - (r["high"] - r["low"]).to_numpy()
    out = {}
    for name in ("all", "storm"):
        m = OBSERVED_REGIMES[name](y)
        if not m.any():
            continue
        out[name] = {"interval_score": {"value": round(float(score[m].mean()), 3), "ci95": block_bootstrap_mean(score, m)},
                     "mean_width": {"value": round(float(width[m].mean()), 3), "ci95": block_bootstrap_mean(width, m)}}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    started = time.time()

    sys.path.insert(0, str(ROOT / "scripts"))
    from build_dashboard import error_quantiles
    from compare_models import validation_predictions

    from .augment import newest_hour_error

    hours = pd.date_range(VAL_START, TEST_START, freq="h", inclusive="left")
    frames = {}
    for name, spec in SCENARIOS.items():
        error = None if spec is None else newest_hour_error(hours, SEED, mean=spec["mean"], std=spec["std"])
        frame = validation_predictions(dst_error=error)[["observed", "dst_lag0", "gru"]]
        assert frame.index.max() < pd.Timestamp(TEST_START)
        frames[name] = frame
        print(f"predicted {name}: {len(frame)} hours", flush=True)

    clean = frames["a_clean"]
    fit = clean[clean.index < FIT_END]
    fit_regimes = error_quantiles(fit["observed"], fit["gru"], fit["dst_lag0"])
    production = json.loads((ROOT / "docs" / "error_bands.json").read_text())["regimes"]

    bands, stats = {}, {"fit_2017_2018": {}, "scored_2019_2020": {}, "full_2017_2020": {}}
    windows = {"fit_2017_2018": (VAL_START, FIT_END), "scored_2019_2020": (FIT_END, TEST_START), "full_2017_2020": (VAL_START, TEST_START)}
    for name, frame in frames.items():
        b = tracked_bands(frame, fit_regimes)
        for label, regimes in (("static_fit_2017_2018", fit_regimes), ("static_production", production)):
            offsets = static_offsets(frame["dst_lag0"], regimes)
            b[label] = pd.DataFrame({"low": frame["gru"] + offsets["low"], "high": frame["gru"] + offsets["high"]})
        bands[name] = b
        for window, (start, end) in windows.items():
            part = frame[(frame.index >= start) & (frame.index < end)]
            stats[window][name] = {k: band_statistics(part["observed"], v["low"], v["high"]) for k, v in b.items()}
        print(f"scored {name}", flush=True)

    chosen = {variant: choose(stats["fit_2017_2018"], variant) for variant in ("plain", "regime")}
    comparisons = {}
    for window, reference in (("scored_2019_2020", "static_fit_2017_2018"), ("full_2017_2020", "static_production")):
        start, end = windows[window]
        comparisons[window] = {}
        for name, frame in frames.items():
            part = frame[(frame.index >= start) & (frame.index < end)]
            comparisons[window][name] = {f"{band} minus {reference}": paired(part, bands[name][band], bands[name][reference])
                                         for band in chosen.values()}

    def table(window: str, names: list[str]) -> dict:
        keep = ("coverage", "above", "below", "mean_width", "interval_score")
        return {s: {n: {r: {k: stats[window][s][n][r].get(k) for k in keep} for r in ("all", "storm")} for n in names} for s in SCENARIOS}

    report = {
        "issue": 197,
        "title": "Online quantile tracking of the 80% GRU error band with delayed settled feedback",
        "split": "static band, starting edges and eta chosen on validation 2017-01-01 .. 2018-12-31; scored on 2019-01-01 .. 2020-12-31; "
                 "the 2017 to 2020 table compares with the production band of docs/error_bands.json (fitted in sample on 2017 to 2020); "
                 "no training; nothing from 2021 onwards is read",
        "command": "python -m oculstorm.conformal",
        "configuration": {
            "base_forecast": "production 1 hour GRU, mean of models/gru_dst_1h_seed*.pt, via scripts/compare_models.py validation_predictions",
            "band": "80%: alpha 0.1 per side, lower and upper offsets tracked separately",
            "update": "q_high += eta * (miss_above - alpha); q_low -= eta * (miss_below - alpha)",
            "delay_hours": DELAY,
            "etas_nT": list(ETAS),
            "variants": {"plain": "offsets start at the static quiet q10 and q90 fitted on 2017 to 2018, no regime base",
                         "regime": "static regime band (issue-time Dst) plus a tracked shift per side starting at 0",
                         "avg": "equal weight average of the edges of the three etas"},
            "eta_rule": "per variant, among the bands with 2017 to 2018 coverage within 75% to 85% on all three scenarios, "
                        "the lowest clean interval score; if none, the smallest worst coverage gap",
            "scenarios": {"a_clean": "OMNI inputs as they are",
                          "b_newest_error": f"issue 30 newest hour Dst error, AR(1) mean -3.0 sd 4.0 coef 0.6, seed {SEED}, seen by the GRU and by the regime pick",
                          "c_newest_error_m4.7": f"same with mean -4.7 sd 4.0, seed {SEED}"},
            "regimes_scored": "by the observed Dst of the target hour: all, quiet (> -50), storm (<= -50), intense (<= -100)",
            "interval_score": "Winkler: width + 10 * distance outside the band",
            "static_fit_2017_2018": fit_regimes,
        },
        "chosen": chosen,
        "summary_scored_2019_2020": table("scored_2019_2020", ["static_fit_2017_2018", *chosen.values()]),
        "summary_full_2017_2020": table("full_2017_2020", ["static_production", *chosen.values()]),
        "paired_differences": comparisons,
        "bands": stats,
        "run_seconds": round(time.time() - started, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"chosen": chosen, "scored": report["summary_scored_2019_2020"]}, indent=1))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
