"""Regression calibration of real-time solar wind toward its expected OMNI value (issue 98).

Usage: python -m oculstorm.input_calibration [--out reports/experiments/98-regression-calibrated-inputs.json]
                                             [--dscovr] [--keep]
Reads : data/kaggle/omni2_hourly.parquet, the production models (as scripts/live_forecast.py loads
        them), the SWPC monthly ACE files for 2001 to 2020 (data/ace_rt) and, with --dscovr, the
        DSCOVR one minute files for 2017 to 2020 (data/dscovr); downloads are deleted at the end
        unless --keep
Writes: the JSON report, nothing else

Off by default: nothing in the live forecast or the training scripts calls this module. Each
real-time input x_rt is replaced by an estimate of E[x_OMNI | x_rt], fitted on the train years
2001 to 2016 only, on the hours where the real-time ACE value (delayed 1 hour as in issue 31) and
the OMNI value are both observed. The production models are then scored on validation 2017 to 2020
with the raw and the calibrated real-time copies. No model is trained and no file of the test
years is named, downloaded or read.

Variants (see VARIANTS): A linear per variable, B binned conditional mean, C linear in x_rt and
the mean of x_rt over t-2 .. t, D the linear map on plasma only, E the linear map only where
x_rt is within its train year 99th percentile distance of the median. Missing stays missing.
Pressure and the electric field are recomputed from the calibrated values as in oculstorm/live.py.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import realtime_inputs as rt
from .data import ROOT, TEST_START, VAL_START, load_hourly
from .features import SOLAR_WIND

OUT = ROOT / "reports" / "experiments" / "98-regression-calibrated-inputs.json"
FIT_START = rt.TRAIN_ACE_START  # 2001-01-01, first month of the archived real-time ACE stream
RAW_INPUTS = ["bz_gsm", "by_gsm", "b_mag_avg", "flow_speed", "proton_density", "proton_temp"]
PLASMA = ["flow_speed", "proton_density", "proton_temp"]
POSITIVE = ("proton_density", "proton_temp", "flow_speed", "b_mag_avg")  # physical bound: never below 0
BINS = 20
MEAN_HOURS = 3  # variant C: mean of x_rt over t-2 .. t
GATE_QUANTILE = 0.99  # variant E
DELAY = rt.DELAYS[0]

VARIANTS = {
    "ace_raw": "real-time ACE delayed 1 hour, uncalibrated (issue 31); the reference",
    "cal_a_linear": "A: x_cal = a + b * x_rt per variable, ordinary least squares on 2001 .. 2016",
    "cal_b_binned": f"B: conditional mean of OMNI in {BINS} quantile bins of x_rt, linear between bin centres, "
                    "beyond the end centres extended with the A slope",
    "cal_c_jitter": f"C: x_cal = a + b1 * x_rt + b2 * mean(x_rt over t-{MEAN_HOURS - 1} .. t); A where that mean is not complete",
    "cal_d_plasma": "D: A on speed, density and temperature only, the IMF raw",
    "cal_e_gated": f"E: A only where abs(x_rt - median) is at most its {GATE_QUANTILE:.0%} train year quantile, raw elsewhere",
}


def derive(wind: pd.DataFrame) -> pd.DataFrame:
    """The eight model inputs, with pressure and electric field computed as oculstorm/live.py does."""
    out = wind[RAW_INPUTS].copy()
    out["flow_pressure"] = 2e-6 * out["proton_density"] * out["flow_speed"] ** 2
    out["electric_field"] = -out["flow_speed"] * out["bz_gsm"] * 1e-3
    return out[SOLAR_WIND]


def rolling_mean(values: pd.Series, hours: int = MEAN_HOURS) -> pd.Series:
    """Mean over the hours t-hours+1 .. t, NaN unless every one of them is observed. Never looks ahead."""
    return values.rolling(hours, min_periods=hours).mean()


def _paired(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    both = np.isfinite(x) & np.isfinite(y)
    return x[both], y[both]


def fit_linear(source, target) -> dict:
    """Least squares a + b * source for target on the hours where both are observed."""
    x, y = _paired(source, target)
    if len(x) < 10:
        raise ValueError("too few overlapping hours to fit a calibration")
    b, a = np.polyfit(x, y, 1)
    return {"a": float(a), "b": float(b), "hours": int(len(x))}


def apply_linear(values, m: dict) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return m["a"] + m["b"] * values  # NaN stays NaN


def fit_binned(source, target, bins: int = BINS) -> dict:
    """Conditional mean of target in `bins` quantile bins of source; the slope of A beyond the ends."""
    x, y = _paired(source, target)
    if len(x) < 10 * bins:
        raise ValueError("too few overlapping hours to fit a binned calibration")
    edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
    which = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    centres, means = [], []
    for k in range(len(edges) - 1):
        rows = which == k
        if rows.any():
            centres.append(float(x[rows].mean()))
            means.append(float(y[rows].mean()))
    order = np.argsort(centres)
    return {"centres": np.asarray(centres)[order].tolist(), "means": np.asarray(means)[order].tolist(),
            "slope": fit_linear(x, y)["b"], "hours": int(len(x))}


def apply_binned(values, m: dict) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    xs, ys, slope = np.asarray(m["centres"]), np.asarray(m["means"]), m["slope"]
    out = np.interp(values, xs, ys)
    out = np.where(values < xs[0], ys[0] + slope * (values - xs[0]), out)
    out = np.where(values > xs[-1], ys[-1] + slope * (values - xs[-1]), out)
    return np.where(np.isfinite(values), out, np.nan)


def fit_jitter(source: pd.Series, target, hours: int = MEAN_HOURS) -> dict:
    """Least squares a + b1 * x_rt + b2 * mean(x_rt over the last `hours` hours) for target."""
    x = np.asarray(source, dtype=float)
    mean = rolling_mean(pd.Series(x), hours).to_numpy()
    y = np.asarray(target, dtype=float)
    rows = np.isfinite(x) & np.isfinite(mean) & np.isfinite(y)
    if rows.sum() < 10:
        raise ValueError("too few overlapping hours to fit a calibration")
    design = np.column_stack([np.ones(rows.sum()), x[rows], mean[rows]])
    coef, *_ = np.linalg.lstsq(design, y[rows], rcond=None)
    return {"a": float(coef[0]), "b_now": float(coef[1]), "b_mean": float(coef[2]), "hours": int(rows.sum()),
            "fallback": fit_linear(x, y)}


def apply_jitter(values: pd.Series, m: dict, hours: int = MEAN_HOURS) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    mean = rolling_mean(pd.Series(x), hours).to_numpy()
    full = m["a"] + m["b_now"] * x + m["b_mean"] * mean
    return np.where(np.isfinite(mean), full, apply_linear(x, m["fallback"]))


def fit_gated(source, target, quantile: float = GATE_QUANTILE) -> dict:
    """A, plus the median of source and the `quantile` of abs(source - median) on the fit hours."""
    x, y = _paired(source, target)
    median = float(np.median(x))
    return {**fit_linear(x, y), "median": median, "limit": float(np.quantile(np.abs(x - median), quantile))}


def apply_gated(values, m: dict) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    inside = np.abs(values - m["median"]) <= m["limit"]
    return np.where(inside, apply_linear(values, m), values)


FITS = {"linear": (fit_linear, apply_linear), "binned": (fit_binned, apply_binned),
        "jitter": (fit_jitter, apply_jitter), "gated": (fit_gated, apply_gated)}


def fit_calibration(omni: pd.DataFrame, rt_wind: pd.DataFrame, kind: str = "linear", columns=RAW_INPUTS) -> dict:
    """One calibration per input of `columns`, fitted on the common hours of `omni` and `rt_wind`.

    `rt_wind` must be a contiguous hourly table (variant C reads the previous hours of it).
    """
    if kind not in FITS:
        raise ValueError(f"unknown calibration kind {kind}")
    if rt_wind.index.max() >= pd.Timestamp(VAL_START) or omni.index.max() >= pd.Timestamp(VAL_START):
        raise ValueError("calibrations are fitted on the train years only")
    target = omni.reindex(rt_wind.index)
    fit = FITS[kind][0]
    return {col: {**fit(rt_wind[col] if kind == "jitter" else rt_wind[col].to_numpy(), target[col].to_numpy()),
                  "kind": kind} for col in columns}


def apply_calibration(rt_wind: pd.DataFrame, calibration: dict) -> pd.DataFrame:
    """`rt_wind` with every calibrated input replaced and pressure and electric field recomputed."""
    out = rt_wind[RAW_INPUTS].copy()
    for col, m in calibration.items():
        apply = FITS[m["kind"]][1]
        values = apply(out[col] if m["kind"] == "jitter" else out[col].to_numpy(), m)
        if col in POSITIVE:
            values = np.where(np.isfinite(values), np.maximum(values, 0.0), np.nan)
        out[col] = values
    return derive(out)



# Issue 144: a causal rolling log space map of the real-time plasma, refitted every day.
LOG_MAPPED = ["proton_density", "proton_temp"]
SPEED_SPLIT = 400.0  # km/s; one map below and one at or above, as OMNI does for the ACE density
SPEED_BINS = ("slow", "fast")
WINDOW_DAYS, LATENCY_DAYS, MIN_HOURS = 90, 28, 500


def speed_bin(speed) -> np.ndarray:
    """0 below SPEED_SPLIT, 1 at or above it, -1 where the real-time speed is missing."""
    speed = np.asarray(speed, dtype=float)
    return np.where(np.isfinite(speed), (speed >= SPEED_SPLIT).astype(int), -1)


def rolling_log_map(rt_wind: pd.DataFrame, omni: pd.DataFrame, days, window_days: int = WINDOW_DAYS,
                    latency_days: int = LATENCY_DAYS, min_hours: int = MIN_HOURS) -> pd.DataFrame:
    """Per day d of `days`, the least squares fit log x_omni = a + b log x_rt for each of LOG_MAPPED
    and speed bin, on the hours of [d - latency_days - window_days, d - latency_days).

    Only hours where the real-time value, the OMNI value and the real-time speed are observed and
    both values are above 0 enter. With fewer than `min_hours` such hours the map is the identity
    (a = 0, b = 1, fitted False). The fit of day d reads nothing at or after d - latency_days, so
    it only uses OMNI hours that were published at d. Columns: (variable, speed bin, a | b | hours | fitted).
    """
    if latency_days < 1 or window_days < 1:
        raise ValueError("the map needs a positive window and a latency of at least one day")
    days = pd.DatetimeIndex(days).floor("D")
    if days.max() >= pd.Timestamp(TEST_START) or rt_wind.index.max() >= pd.Timestamp(TEST_START):
        raise ValueError("nothing from the test years may be mapped or read")
    target = omni.reindex(rt_wind.index)
    first = min(rt_wind.index.min().floor("D"), days.min() - pd.Timedelta(days=latency_days + window_days))
    axis = pd.date_range(first, days.max(), freq="D")
    start = axis.searchsorted(days - pd.Timedelta(days=latency_days + window_days))
    stop = axis.searchsorted(days - pd.Timedelta(days=latency_days))
    which = speed_bin(rt_wind["flow_speed"])
    hour_day = rt_wind.index.floor("D")
    out = {}
    for col in LOG_MAPPED:
        x_all, y_all = rt_wind[col].to_numpy(dtype=float), target[col].to_numpy(dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            usable = np.isfinite(x_all) & np.isfinite(y_all) & (x_all > 0) & (y_all > 0)
            lx, ly = np.log(np.where(usable, x_all, 1.0)), np.log(np.where(usable, y_all, 1.0))
        for k, label in enumerate(SPEED_BINS):
            rows = usable & (which == k)
            sums = pd.DataFrame({"n": rows.astype(float), "x": lx * rows, "y": ly * rows,
                                 "xx": lx * lx * rows, "xy": lx * ly * rows}, index=rt_wind.index)
            daily = sums.groupby(hour_day).sum().reindex(axis, fill_value=0.0).to_numpy()
            cum = np.vstack([np.zeros((1, 5)), np.cumsum(daily, axis=0)])
            n, sx, sy, sxx, sxy = (cum[stop] - cum[start]).T
            denominator = n * sxx - sx * sx
            fitted = (n >= min_hours) & (denominator > 1e-9 * np.maximum(n, 1) ** 2)
            safe = np.where(fitted, denominator, 1.0)
            b = np.where(fitted, (n * sxy - sx * sy) / safe, 1.0)
            a = np.where(fitted, (sy - b * sx) / np.maximum(n, 1), 0.0)
            out[(col, label, "a")], out[(col, label, "b")] = a, b
            out[(col, label, "hours")], out[(col, label, "fitted")] = n.round().astype(int), fitted
    return pd.DataFrame(out, index=days)


def apply_rolling_log_map(rt_wind: pd.DataFrame, maps: pd.DataFrame) -> pd.DataFrame:
    """`rt_wind` with the map of each hour's day and speed bin applied to LOG_MAPPED, pressure and
    electric field recomputed. Hours without a speed or a value above 0 keep the real-time value;
    NaN stays NaN; speed and the IMF are not changed. Every day of `rt_wind` needs a row of `maps`.
    """
    out = rt_wind[RAW_INPUTS].copy()
    hour_day = out.index.floor("D")
    if not hour_day.isin(maps.index).all():
        raise ValueError("every day of the real-time table needs its map")
    which = speed_bin(out["flow_speed"])
    for col in LOG_MAPPED:
        x = out[col].to_numpy(dtype=float)
        mapped = x.copy()
        for k, label in enumerate(SPEED_BINS):
            a = maps[(col, label, "a")].reindex(hour_day).to_numpy()
            b = maps[(col, label, "b")].reindex(hour_day).to_numpy()
            rows = (which == k) & np.isfinite(x) & (x > 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                mapped = np.where(rows, np.exp(a + b * np.log(np.where(rows, x, 1.0))), mapped)
        out[col] = mapped
    return derive(out)

def fit_all(omni_fit: pd.DataFrame, ace_fit: pd.DataFrame) -> dict:
    return {"cal_a_linear": fit_calibration(omni_fit, ace_fit, "linear"),
            "cal_b_binned": fit_calibration(omni_fit, ace_fit, "binned"),
            "cal_c_jitter": fit_calibration(omni_fit, ace_fit, "jitter"),
            "cal_d_plasma": fit_calibration(omni_fit, ace_fit, "linear", PLASMA),
            "cal_e_gated": fit_calibration(omni_fit, ace_fit, "gated")}


def summary(scores: dict, reference: str) -> dict:
    """RMSE, skill against persistence and the MSE change against `reference`, per regime."""
    out = {}
    for regime, r in scores.items():
        if not r["n_hours"]:
            continue
        row = {"n_hours": r["n_hours"], "rmse_persistence": r["rmse_persistence"],
               "rmse": {m: v["rmse"] for m, v in r["inputs"].items()},
               "skill": {m: v["skill"] for m, v in r["inputs"].items()}}
        for key, d in r["differences"].items():
            row[key.split(" minus ")[0]] = {"mse_change_percent": d["mse_change_percent"],
                                            "ci95": d["mse_change_percent_ci95"], "significant": d["significant"]}
        out[regime] = row
    return out


def score_copy(name: str, omni: pd.DataFrame, raw: pd.DataFrame, calibrations: dict, predict: dict) -> tuple[dict, dict]:
    """Scores of one real-time copy (raw and every calibration) against the raw copy, and its input statistics."""
    winds = {f"{name}_raw": raw, **{f"{name}_{k[4:]}": apply_calibration(raw, c) for k, c in calibrations.items()}}
    tables = {"omni": omni, **{k: rt.with_solar_wind(omni, w) for k, w in winds.items()}}
    reference = f"{name}_raw"
    candidates = [k for k in tables if k != reference]
    frames = {m: rt.forecast_frame(tables, p, DELAY) for m, p in predict.items()}
    hours = next(iter(frames.values())).index
    complete = (rt.inputs_observed(tables["omni"]) & rt.inputs_observed(tables[reference])).reindex(hours).to_numpy()
    scores = {"all_hours": {m: rt.score(f, reference, candidates) for m, f in frames.items()},
              "inputs_observed": {m: rt.score(f, reference, candidates, complete) for m, f in frames.items()}}
    stamp = lambda t: t.strftime("%Y-%m-%dT%H:%M")  # noqa: E731
    return ({"reference": reference,
             "scored_hours": f"{len(hours):,} issue hours from {stamp(hours.min())} to {stamp(hours.max())}",
             "issue_hours": {"all": len(hours), "all_inputs_observed_last_6h": int(complete.sum())},
             "summary": {s: {m: summary(v, reference) for m, v in by_model.items()} for s, by_model in scores.items()},
             "scores": scores},
            {k: rt.input_statistics(omni, w) for k, w in winds.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path, default=rt.CACHE)
    parser.add_argument("--dscovr", action="store_true", help="also score the issue 90 DSCOVR first, ACE fallback copy")
    parser.add_argument("--dscovr-cache", type=Path, default=rt.DSCOVR_CACHE)
    parser.add_argument("--workers", type=int, default=rt.WORKERS)
    parser.add_argument("--keep", action="store_true", help="do not delete the downloaded files at the end")
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "scripts"))
    from live_forecast import predict_gru, predict_xgb

    started = time.time()
    try:
        files = rt.download(args.cache, years="train") + rt.download(args.cache)
        megabytes = sum(p.stat().st_size for p in files) / 1e6
        ace_fit = rt.delayed(rt.load_ace(args.cache, years="train"), DELAY)
        ace_l1 = rt.load_ace(args.cache)
        ace_val = rt.delayed(ace_l1, DELAY)
        dscovr = rt.load_dscovr(args.dscovr_cache, args.workers)[0] if args.dscovr else None
    finally:
        if not args.keep:
            shutil.rmtree(args.cache, ignore_errors=True)
            if args.dscovr:
                shutil.rmtree(args.dscovr_cache, ignore_errors=True)
    print(f"{len(files)} ACE files, {megabytes:.1f} MB", flush=True)

    df = load_hourly()
    omni_fit = df[(df.index >= FIT_START) & (df.index < VAL_START)]
    ace_fit = ace_fit[(ace_fit.index >= FIT_START) & (ace_fit.index < VAL_START)]
    omni = rt.validation_table(df)
    assert omni.index.max() < pd.Timestamp(TEST_START) and ace_val.index.max() < pd.Timestamp(TEST_START)

    calibrations = fit_all(omni_fit, ace_fit)
    predict = {"xgb": predict_xgb, "gru": lambda t: predict_gru(t).mean(axis=1)}
    copies = {"ace": ace_val}
    if dscovr is not None:
        merged, _ = rt.merge_primary(dscovr, ace_l1)  # merged at L1 time, then delayed, as in issue 90
        copies["dscovr_ace"] = rt.delayed(merged, DELAY)
    results, statistics = {}, {}
    for name, raw in copies.items():
        results[name], statistics[name] = score_copy(name, omni, raw, calibrations, predict)
        print(f"scored {name}", flush=True)

    report = {
        "issue": 98,
        "title": "Production 1 hour models on validation with real-time solar wind regression calibrated toward OMNI",
        "split": f"calibrations fitted on {FIT_START} .. 2016-12-31; scored on validation {VAL_START} .. 2020-12-31 only; "
                 "no training; no test year file is named, downloaded or read",
        "command": "python -m oculstorm.input_calibration" + (" --dscovr" if args.dscovr else ""),
        "source": {"url": rt.BASE_URL, "files": len(files), "megabytes": round(megabytes, 2), "kept": bool(args.keep),
                   "fit_months": "200101 .. 201612", "validation_months": "201701 .. 202012",
                   "dscovr": f"{rt.DSCOVR_URL} one minute files, validation days only" if args.dscovr else None},
        "configuration": {
            "models": "models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, loaded by scripts/live_forecast.py",
            "delay_hours": DELAY,
            "fit_hours": "hours of 2001 .. 2016 where both the delayed real-time ACE value and the OMNI value are observed, per input",
            "calibrated_inputs": RAW_INPUTS,
            "derived": "flow_pressure = 2e-6 * n * V^2, electric_field = -V * Bz * 1e-3 recomputed from the calibrated values, as oculstorm/live.py",
            "bounds": "density, temperature, speed and Bt are kept at or above 0; NaN stays NaN",
            "variants": VARIANTS,
            "dscovr_copy": "the issue 90 DSCOVR first, ACE fallback copy, calibrated with the same ACE fitted maps "
                           "(DSCOVR has no train year overlap with OMNI before 2016-07)" if args.dscovr else None,
            "reference": "the raw copy of the same stream; omni is listed for context",
        },
        "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired", "block_hours": 168, "resamples": 2000, "seed": 0,
                      "intervals": "95%; differences are each candidate minus the raw copy for the same model"},
        "calibrations": calibrations,
        "input_statistics_fit_years": {k: rt.input_statistics(omni_fit, w) for k, w in
                                       {"ace_raw": ace_fit, **{n: apply_calibration(ace_fit, c) for n, c in calibrations.items()}}.items()},
        "input_statistics_validation": statistics,
        "copies": results,
    }
    report["seconds"] = round(time.time() - started)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    for copy, by_variant in statistics.items():
        for name, stats in by_variant.items():
            print(f"\n{name}: minus OMNI on validation")
            for col, s in stats.items():
                print(f"  {col:15s} bias {s['bias']:10.3f}  std {s['std_difference']:10.3f}  r {s['correlation']:.3f}")
    for copy, r in results.items():
        for subset, by_model in r["summary"].items():
            for model, regimes in by_model.items():
                print(f"\n{copy} / {subset} / {model}")
                for regime, row in regimes.items():
                    print(f"  {regime} ({row['n_hours']:,} h): " + "  ".join(f"{m} {v:.3f}/{row['skill'][m]:.3f}" for m, v in row["rmse"].items()))
                    for m in row["rmse"]:
                        if m in row:
                            print(f"    {m}: MSE {row[m]['mse_change_percent']:+.2f}% {row[m]['ci95']}")
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
