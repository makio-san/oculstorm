"""Rolling OMNI-delayed log map of the real-time plasma inputs, scored on validation (issue 144).

Usage: python -m oculstorm.rolling_plasma_map [--out reports/experiments/144-rolling-plasma-map.json] [--keep]
Reads : data/kaggle/omni2_hourly.parquet (cut to before 2021 on load), the production models (as
        scripts/live_forecast.py loads them), the SWPC monthly real-time ACE files for 2001 to 2020
        (data/ace_rt) and the DSCOVR one minute files for 2017 to 2020 (data/dscovr); downloads are
        deleted at the end unless --keep
Writes: the JSON report, nothing else

Off by default: nothing in the live forecast or the training scripts calls this module. For each
day d the real-time proton density and temperature are mapped with log x = a + b log x_rt, fitted
per speed bin on the trailing WINDOW_DAYS days of hours that end LATENCY_DAYS before d
(oculstorm.input_calibration.rolling_log_map), so a fit only reads OMNI hours that were published
at d. Pressure is recomputed from the mapped density; speed and the IMF are untouched. The 2016
real-time ACE hours (train years) seed the first windows. No model is trained, and no hour from
2021 on is downloaded, read or scored.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import input_calibration as ic
from . import realtime_inputs as rt
from .data import ROOT, TEST_START, VAL_START, load_hourly

OUT = ROOT / "reports" / "experiments" / "144-rolling-plasma-map.json"
SEED_START = "2016-01-01"  # train year hours that seed the first windows
SWITCH = "2019-01-01"  # switch copy: ACE before, DSCOVR first from this day
AFTER_SWITCH = ("2019-01-01", "2019-07-01")  # the half year after the switch, scored separately
LATENCIES = (28, 14, 56)  # the first is the main variant; 14 and 56 are the sensitivity chosen in advance
DELAY = rt.DELAYS[0]


def variants(raw: pd.DataFrame, omni: pd.DataFrame, fixed: dict) -> tuple[dict, dict]:
    """Validation tables of one copy: raw, the issue 98 fixed map and the rolling map per latency."""
    days = pd.date_range(VAL_START, TEST_START, freq="D", inclusive="left")
    val = rt.validation_table(raw)
    winds = {"raw": val, "fixed98": ic.apply_calibration(val, fixed)}
    maps = {}
    for latency in LATENCIES:
        maps[latency] = ic.rolling_log_map(raw, omni, days, latency_days=latency)
        winds[f"rolling{latency}"] = ic.apply_rolling_log_map(val, maps[latency])
    return winds, maps


def map_summary(maps: pd.DataFrame) -> dict:
    """Share of fitted days and the yearly median of a and b per variable and speed bin."""
    out = {}
    for col in ic.LOG_MAPPED:
        for label in ic.SPEED_BINS:
            part = maps.xs((col, label), axis=1)
            years = part.groupby(part.index.year)
            out[f"{col}_{label}"] = {
                "fitted_share": round(float(part["fitted"].mean()), 4),
                "median_hours": int(part["hours"].median()),
                "median_a_by_year": {str(y): round(float(g.loc[g["fitted"], "a"].median()), 4) if g["fitted"].any() else None for y, g in years},
                "median_b_by_year": {str(y): round(float(g.loc[g["fitted"], "b"].median()), 4) if g["fitted"].any() else None for y, g in years},
            }
    return out


def score_copy(omni: pd.DataFrame, winds: dict, predict: dict, extra_rows: dict | None = None) -> dict:
    """Scores of every variant against the raw copy and of the main rolling map against the fixed map."""
    tables = {k: rt.with_solar_wind(omni, w) for k, w in winds.items()}
    frames = {m: rt.forecast_frame(tables, p, DELAY) for m, p in predict.items()}
    hours = next(iter(frames.values())).index
    complete = (rt.inputs_observed(omni) & rt.inputs_observed(tables["raw"])).reindex(hours).to_numpy()
    main = f"rolling{LATENCIES[0]}"
    subsets = {"all_hours": None, "inputs_observed": complete}
    for name, (start, stop) in (extra_rows or {}).items():
        subsets[name] = np.asarray((hours >= start) & (hours < stop))
    out = {"issue_hours": len(hours), "subset_hours": {k: int(len(hours) if v is None else v.sum()) for k, v in subsets.items()},
           "against_raw": {}, "against_fixed98": {}, "policy_bar_against_raw": {}}
    candidates = [k for k in tables if k != "raw"]
    for subset, rows in subsets.items():
        out["against_raw"][subset] = {m: rt.score(f, "raw", candidates, rows) for m, f in frames.items()}
        out["against_fixed98"][subset] = {m: rt.score(f, "fixed98", [main], rows) for m, f in frames.items()}
    out["policy_bar_against_raw"] = {m: {c: rt.policy_bar(out["against_raw"]["all_hours"][m], f"{c} minus raw") for c in candidates}
                                     for m in frames}
    return out


def table_rows(results: dict) -> dict:
    """Compact MSE change in percent with its 95% interval per copy, subset, model, comparison and regime."""
    out = {}
    for copy, r in results.items():
        for key, reference in (("against_raw", "raw"), ("against_fixed98", "fixed98")):
            for subset, by_model in r[key].items():
                for model, regimes in by_model.items():
                    for regime, s in regimes.items():
                        for diff, d in s.get("differences", {}).items():
                            out.setdefault(copy, {}).setdefault(subset, {}).setdefault(model, {}).setdefault(diff, {})[regime] = {
                                "n_hours": s["n_hours"], "mse_change_percent": d["mse_change_percent"],
                                "ci95": d["mse_change_percent_ci95"], "significant": d["significant"]}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path, default=rt.CACHE)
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
        ace_train = rt.load_ace(args.cache, years="train")
        ace_val = rt.load_ace(args.cache)
        dscovr, dscovr_source = rt.load_dscovr(args.dscovr_cache, args.workers)
    finally:
        if not args.keep:
            shutil.rmtree(args.cache, ignore_errors=True)
            shutil.rmtree(args.dscovr_cache, ignore_errors=True)
    print(f"{len(files)} ACE files, {megabytes:.1f} MB; DSCOVR {dscovr_source['files']} files", flush=True)

    df = load_hourly()
    df = df[df.index < TEST_START]  # nothing from the test years goes further
    omni_fit = df[(df.index >= ic.FIT_START) & (df.index < VAL_START)]
    omni_rolling = df[df.index >= SEED_START]  # OMNI of the seed year and validation, read only up to d - latency per day
    omni = rt.validation_table(df)

    seed = ace_train[ace_train.index >= SEED_START]
    ace_fit = rt.delayed(ace_train, DELAY)
    ace_fit = ace_fit[ace_fit.index >= ic.FIT_START]
    fixed = ic.fit_calibration(omni_fit, ace_fit, "linear", ic.LOG_MAPPED)

    merged, _ = rt.merge_primary(dscovr, ace_val)  # merged at L1 time, then delayed, as in issue 90
    ace = rt.delayed(pd.concat([seed, ace_val]), DELAY)
    dscovr_ace = rt.delayed(pd.concat([seed, merged]), DELAY)  # no DSCOVR file of the train years is read: 2016 is ACE
    switch = pd.concat([ace[ace.index < SWITCH], dscovr_ace[dscovr_ace.index >= SWITCH]])
    copies = {"ace": ace, "dscovr_ace": dscovr_ace, "switch": switch}
    assert all(c.index.max() < pd.Timestamp(TEST_START) for c in copies.values())

    predict = {"xgb": predict_xgb, "gru": lambda t: predict_gru(t).mean(axis=1)}
    results, statistics, summaries = {}, {}, {}
    for name, raw in copies.items():
        winds, maps = variants(raw, omni_rolling, fixed)
        summaries[name] = {f"latency{k}": map_summary(m) for k, m in maps.items()}
        statistics[name] = {k: {c: rt.input_statistics(omni, w)[c] for c in ("proton_density", "proton_temp", "flow_pressure")}
                            for k, w in winds.items()}
        extra = {"after_switch_2019h1": AFTER_SWITCH} if name == "switch" else None
        results[name] = score_copy(omni, winds, predict, extra)
        print(f"scored {name} ({time.time() - started:.0f} s)", flush=True)

    report = {
        "issue": 144,
        "title": "Production 1 hour models on validation with a rolling OMNI-delayed log map of the real-time plasma",
        "split": f"maps fitted per day on hours from {SEED_START} up to d minus the latency, fixed map on {ic.FIT_START} .. 2016-12-31; "
                 f"scored on validation {VAL_START} .. 2020-12-31 only; no training; no test year file is named, downloaded or read",
        "command": "python -m oculstorm.rolling_plasma_map",
        "source": {"ace_url": rt.BASE_URL, "ace_files": len(files), "ace_megabytes": round(megabytes, 2),
                   "dscovr": {"url": rt.DSCOVR_URL, **dscovr_source}, "omni": "data/kaggle/omni2_hourly.parquet (Kaggle)",
                   "kept": bool(args.keep)},
        "configuration": {
            "models": "models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, loaded by scripts/live_forecast.py",
            "delay_hours": DELAY,
            "map": f"log x_omni = a + b log x_rt per day, per variable {ic.LOG_MAPPED} and per real-time speed bin "
                   f"(below / at or above {ic.SPEED_SPLIT:g} km/s), least squares on the hours of "
                   f"[d - latency - {ic.WINDOW_DAYS} d, d - latency) where both values are above 0 and the speed is observed; "
                   f"identity with fewer than {ic.MIN_HOURS} hours; hours without a speed keep the real-time value",
            "latencies_days": {"main": LATENCIES[0], "sensitivity": list(LATENCIES[1:])},
            "derived": "flow_pressure = 2e-6 * n * V^2 recomputed from the mapped density; speed, IMF and electric field unchanged",
            "copies": {
                "ace": "real-time ACE delayed 1 hour (issue 31); 2016 seeds the windows",
                "dscovr_ace": "DSCOVR first, ACE fallback per block (issue 90), delayed 1 hour; the 2016 seed hours are ACE only, "
                              "because no train year DSCOVR file is read",
                "switch": f"the ace copy before {SWITCH}, the dscovr_ace copy from {SWITCH} on (a monitor change inside validation)",
            },
            "variants": {"raw": "the copy as it is; the reference (production configuration)",
                         "fixed98": "issue 98 variant A on density and temperature only: x = a + b x_rt fitted on 2001 .. 2016 real-time ACE",
                         **{f"rolling{k}": f"the rolling log map with a {k} day latency" for k in LATENCIES}},
            "subsets": {"all_hours": "every scored issue hour",
                        "inputs_observed": "hours where OMNI and the raw copy observed every solar wind input in the last 6 hours",
                        "after_switch_2019h1": f"switch copy only: issue hours {AFTER_SWITCH[0]} .. {AFTER_SWITCH[1]} (exclusive)"},
        },
        "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired", "block_hours": 168, "resamples": 2000, "seed": 0,
                      "intervals": "95%; differences are each candidate minus the reference for the same model and hours"},
        "fixed98_map": fixed,
        "map_summary": summaries,
        "input_statistics_validation": statistics,
        "mse_change_table": table_rows(results),
        "copies": results,
    }
    report["seconds"] = round(time.time() - started)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    for copy, by_subset in report["mse_change_table"].items():
        for subset, by_model in by_subset.items():
            for model, by_diff in by_model.items():
                for diff, regimes in by_diff.items():
                    print(f"{copy:10s} {subset:19s} {model:4s} {diff:28s} " + "  ".join(
                        f"{r.split()[0]} {v['mse_change_percent']:+.2f} {v['ci95']}" for r, v in regimes.items()))
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
