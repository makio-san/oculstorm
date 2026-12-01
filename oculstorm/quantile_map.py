"""Empirical quantile maps of real-time ACE solar wind onto the OMNI distribution (issue 64).

Usage: python -m oculstorm.quantile_map [--out reports/experiments/64-quantile-mapped-inputs.json] [--keep]
Reads : data/kaggle/omni2_hourly.parquet, the production models (as scripts/live_forecast.py loads
        them), and the SWPC monthly ACE files for 2001 to 2020 (downloaded into data/ace_rt,
        deleted at the end unless --keep)
Writes: the JSON report, nothing else

Off by default: nothing in the live forecast or the training scripts calls this module. The maps
are fitted on the train years 2001 to 2016 only, on the hours where both the real-time ACE value
(delayed 1 hour as in issue 31) and the OMNI value are observed. The production models are then
scored on validation 2017 to 2020 with the raw and the mapped real-time inputs. No model is
trained and no file of the test years is named, downloaded or read.

A map is monotone: the source quantiles at QUANTILES levels are matched to the OMNI quantiles at
the same levels, values in between are interpolated linearly, and beyond the end quantiles the
correction (target minus source at the end quantile) is held constant, so a storm value outside
the fitted range keeps its distance to the end quantile rather than being cut to it. Missing stays
missing. Pressure and the electric field are recomputed from the mapped values as in
oculstorm/live.py.
"""
import argparse
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import realtime_inputs as rt
from .data import ROOT, TEST_START, VAL_START, load_hourly
from .features import SOLAR_WIND

OUT = ROOT / "reports" / "experiments" / "64-quantile-mapped-inputs.json"
FIT_START = "2001-01-01"  # first month of the archived real-time ACE stream used for the fit
QUANTILES = 99
RAW_INPUTS = ["proton_density", "proton_temp", "flow_speed", "b_mag_avg", "bz_gsm", "by_gsm"]
SIGNED = ("bz_gsm", "by_gsm")
POSITIVE = ("proton_density", "proton_temp", "flow_speed", "b_mag_avg")  # physical bound: never below 0
DELAY = rt.DELAYS[0]


def fit_months() -> list[str]:
    """YYYYMM of every fit month, 2001-01 .. 2016-12."""
    return rt.months(FIT_START, VAL_START)


def fit_file_name(month: str, kind: str) -> str:
    """Name of one monthly file of the fit years; any other month is refused."""
    if month not in fit_months():
        raise ValueError(f"{month} is outside the fit years 2001 .. 2016")
    if kind not in rt.KINDS:
        raise ValueError(f"unknown file kind {kind}")
    return f"{month}_ace_{kind}_1h.txt"


def download_fit_years(cache: Path = rt.CACHE) -> list[Path]:
    """Fetch the 384 monthly files of 2001 .. 2016 that are not in `cache` yet."""
    cache.mkdir(parents=True, exist_ok=True)
    paths = []
    for month in fit_months():
        for kind in rt.KINDS:
            path = cache / fit_file_name(month, kind)
            if not path.exists():
                request = urllib.request.Request(f"{rt.BASE_URL}/{path.name}", headers={"User-Agent": rt.USER_AGENT})
                with urllib.request.urlopen(request, timeout=60) as response:
                    path.write_bytes(response.read())
            paths.append(path)
    return paths


def load_fit_years(cache: Path = rt.CACHE) -> pd.DataFrame:
    """Hourly real-time ACE table on 2001 .. 2016, named like the OMNI columns, not delayed."""
    index = pd.date_range(FIT_START, VAL_START, freq="h", inclusive="left")
    parts = []
    for kind in rt.KINDS:
        frames = []
        for month in fit_months():
            frame = rt.parse_month((cache / fit_file_name(month, kind)).read_text(), kind)
            frames.append(frame[frame.index.strftime("%Y%m") == month])
        joined = pd.concat(frames)
        parts.append(joined[~joined.index.duplicated(keep="last")].reindex(index))
    return derive(pd.concat(parts, axis=1))


def derive(wind: pd.DataFrame) -> pd.DataFrame:
    """The eight model inputs, with pressure and electric field computed as oculstorm/live.py does."""
    out = wind[RAW_INPUTS].copy()
    out["flow_pressure"] = 2e-6 * out["proton_density"] * out["flow_speed"] ** 2
    out["electric_field"] = -out["flow_speed"] * out["bz_gsm"] * 1e-3
    return out[SOLAR_WIND]


def levels(quantiles: int = QUANTILES) -> np.ndarray:
    """`quantiles` evenly spaced probability levels strictly inside (0, 1): 0.005 .. 0.995 for 99."""
    return (np.arange(quantiles) + 0.5) / quantiles


def fit_map(source: np.ndarray, target: np.ndarray, quantiles: int = QUANTILES) -> dict:
    """One monotone map from the distribution of `source` onto that of `target` (paired hours)."""
    source, target = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    both = np.isfinite(source) & np.isfinite(target)
    if both.sum() < quantiles:
        raise ValueError("too few overlapping hours to fit a map")
    p = levels(quantiles)
    xs, ys = np.quantile(source[both], p), np.quantile(target[both], p)
    # Ties in the source quantiles (coarse resolution) would make the map ambiguous: merge them.
    unique, inverse = np.unique(xs, return_inverse=True)
    ys = np.array([ys[inverse == k].mean() for k in range(len(unique))])
    return {"source": unique.tolist(), "target": np.maximum.accumulate(ys).tolist(), "hours": int(both.sum())}


def apply_map(values, m: dict) -> np.ndarray:
    """Values mapped through `m`; NaN stays NaN, the end corrections are held beyond the fitted range."""
    values = np.asarray(values, dtype=float)
    xs, ys = np.asarray(m["source"]), np.asarray(m["target"])
    out = np.interp(values, xs, ys)
    out = np.where(values < xs[0], values + (ys[0] - xs[0]), out)
    out = np.where(values > xs[-1], values + (ys[-1] - xs[-1]), out)
    return np.where(np.isfinite(values), out, np.nan)


def fit_maps(omni: pd.DataFrame, ace: pd.DataFrame, quantiles: int = QUANTILES,
             columns=RAW_INPUTS, imf: str = "signed") -> dict:
    """One map per raw input from `ace` onto `omni` on their common hours.

    `imf` "signed" maps Bz and By as signed values; "magnitude" maps |B| and the sign is restored
    when the map is applied.
    """
    if imf not in ("signed", "magnitude"):
        raise ValueError(f"unknown imf mode {imf}")
    hours = omni.index.intersection(ace.index)
    maps = {}
    for col in columns:
        a, o = ace.loc[hours, col].to_numpy(), omni.loc[hours, col].to_numpy()
        if col in SIGNED and imf == "magnitude":
            maps[col] = {**fit_map(np.abs(a), np.abs(o), quantiles), "mode": "magnitude"}
        else:
            maps[col] = {**fit_map(a, o, quantiles), "mode": "signed"}
    return maps


def apply_maps(ace: pd.DataFrame, maps: dict) -> pd.DataFrame:
    """`ace` with every mapped input replaced and pressure and electric field recomputed."""
    out = ace[RAW_INPUTS].copy()
    for col, m in maps.items():
        values = out[col].to_numpy()
        if m.get("mode") == "magnitude":
            mapped = np.sign(values) * np.maximum(apply_map(np.abs(values), m), 0.0)
        else:
            mapped = apply_map(values, m)
        if col in POSITIVE:
            mapped = np.maximum(mapped, 0.0)
        out[col] = mapped
    return derive(out)


def cross_fitted(omni: pd.DataFrame, ace: pd.DataFrame, split: str = "2019-01-01") -> pd.DataFrame:
    """Diagnostic only: hours before `split` mapped with maps fitted after it, and the reverse."""
    early, late = ace[ace.index < split], ace[ace.index >= split]
    return pd.concat([apply_maps(early, fit_maps(omni, late)), apply_maps(late, fit_maps(omni, early))])


def summary(scores: dict, reference: str) -> dict:
    """MSE change of every candidate against `reference`, per regime."""
    out = {}
    for regime, r in scores.items():
        if not r["n_hours"]:
            continue
        row = {"n_hours": r["n_hours"], "rmse": {m: v["rmse"] for m, v in r["inputs"].items()},
               "skill": {m: v["skill"] for m, v in r["inputs"].items()}}
        for key, d in r["differences"].items():
            row[key.split(" minus ")[0]] = {"mse_change_percent": d["mse_change_percent"],
                                            "ci95": d["mse_change_percent_ci95"], "significant": d["significant"]}
        out[regime] = row
    return out


VARIANTS = {
    "ace_raw": "real-time ACE delayed 1 hour, unmapped (issue 31)",
    "map_a_signed": "variant A: all six raw inputs mapped, Bz and By as signed values; fitted 2001 .. 2016",
    "map_a_magnitude": "variant A: all six raw inputs mapped, Bz and By by magnitude with the sign kept; fitted 2001 .. 2016",
    "map_b_plasma": "variant B: only density and temperature mapped; fitted 2001 .. 2016",
    "diag_c_cross_fit": "variant C, diagnostic and never a candidate: all six signed, fitted on 2019 .. 2020 for 2017 .. 2018 and the reverse",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path, default=rt.CACHE)
    parser.add_argument("--quantiles", type=int, default=QUANTILES)
    parser.add_argument("--keep", action="store_true", help="do not delete the downloaded files at the end")
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "scripts"))
    from live_forecast import predict_gru, predict_xgb

    started = time.time()
    try:
        files = download_fit_years(args.cache) + rt.download(args.cache)
        megabytes = sum(p.stat().st_size for p in files) / 1e6
        ace_fit = rt.delayed(load_fit_years(args.cache), DELAY)
        ace_val = rt.delayed(rt.load_ace(args.cache), DELAY)
    finally:
        if not args.keep:
            shutil.rmtree(args.cache, ignore_errors=True)
    print(f"{len(files)} files, {megabytes:.1f} MB", flush=True)

    df = load_hourly()
    omni_fit = df[(df.index >= FIT_START) & (df.index < VAL_START)]
    omni = rt.validation_table(df)
    ace_fit = ace_fit[(ace_fit.index >= FIT_START) & (ace_fit.index < VAL_START)]
    assert omni.index.max() < pd.Timestamp(TEST_START) and ace_val.index.max() < pd.Timestamp(TEST_START)

    maps = {"map_a_signed": fit_maps(omni_fit, ace_fit, args.quantiles),
            "map_a_magnitude": fit_maps(omni_fit, ace_fit, args.quantiles, imf="magnitude"),
            "map_b_plasma": fit_maps(omni_fit, ace_fit, args.quantiles, columns=["proton_density", "proton_temp"])}
    winds = {"ace_raw": ace_val, **{name: apply_maps(ace_val, m) for name, m in maps.items()},
             "diag_c_cross_fit": cross_fitted(omni, ace_val)}
    tables = {"omni": omni, **{name: rt.with_solar_wind(omni, w) for name, w in winds.items()}}
    candidates = [n for n in tables if n not in ("ace_raw",)]

    frames = {"xgb": rt.forecast_frame(tables, predict_xgb),
              "gru": rt.forecast_frame(tables, lambda t: predict_gru(t).mean(axis=1))}
    hours = frames["xgb"].index
    complete = rt.inputs_observed(tables["omni"]) & rt.inputs_observed(tables["ace_raw"])
    complete = complete.reindex(hours).to_numpy()

    scores = {"all_hours": {m: rt.score(f, "ace_raw", candidates) for m, f in frames.items()},
              "inputs_observed": {m: rt.score(f, "ace_raw", candidates, complete) for m, f in frames.items()}}
    stamp = lambda t: t.strftime("%Y-%m-%dT%H:%M")  # noqa: E731
    report = {
        "issue": 64,
        "title": "Production 1 hour models on validation with real-time ACE inputs quantile mapped onto OMNI",
        "split": f"maps fitted on {FIT_START} .. 2016-12-31; scored on validation {VAL_START} .. 2020-12-31 only; "
                 "no training; no test year file is named, downloaded or read",
        "source": {"url": rt.BASE_URL, "files": len(files), "megabytes": round(megabytes, 2), "kept": bool(args.keep),
                   "fit_months": f"{fit_months()[0]} .. {fit_months()[-1]}", "validation_months": "201701 .. 202012"},
        "configuration": {
            "models": "models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, loaded by scripts/live_forecast.py",
            "delay_hours": DELAY,
            "quantiles": args.quantiles,
            "levels": f"{levels(args.quantiles)[0]:.4f} .. {levels(args.quantiles)[-1]:.4f}, evenly spaced",
            "map": "linear interpolation between the matched quantiles; beyond the end quantiles the end correction "
                   "is held constant; density, temperature, speed and Bt are kept at or above 0; NaN stays NaN",
            "fit_hours": "hours of 2001 .. 2016 where both the delayed real-time value and the OMNI value are observed, per input",
            "derived": "flow_pressure = 2e-6 * n * V^2, electric_field = -V * Bz * 1e-3 recomputed from the mapped values, as oculstorm/live.py",
            "variants": VARIANTS,
            "reference": "ace_raw; omni is listed for context and equals production on clean inputs",
            "scored_hours": f"{len(hours):,} issue hours from {stamp(hours.min())} to {stamp(hours.max())}, the same for every input",
        },
        "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired", "block_hours": 168, "resamples": 2000, "seed": 0,
                      "intervals": "95%; differences are each input variant minus ace_raw for the same model"},
        "maps": maps,
        "input_statistics_validation": {name: rt.input_statistics(omni, w) for name, w in winds.items()},
        "input_statistics_fit_years": {name: rt.input_statistics(omni_fit, w) for name, w in
                                       {"ace_raw": ace_fit, **{n: apply_maps(ace_fit, m) for n, m in maps.items()}}.items()},
        "issue_hours": {"all": len(hours), "all_inputs_observed_last_6h": int(complete.sum())},
        "summary": {subset: {m: summary(s, "ace_raw") for m, s in by_model.items()} for subset, by_model in scores.items()},
        "scores": scores,
    }
    report["seconds"] = round(time.time() - started)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    for name, stats in report["input_statistics_validation"].items():
        print(f"\n{name}: real-time minus OMNI on validation")
        for col, s in stats.items():
            print(f"  {col:15s} bias {s['bias']:9.3f}  std {s['std_difference']:9.3f}  r {s['correlation']:.3f}")
    for subset, by_model in report["summary"].items():
        for model, regimes in by_model.items():
            print(f"\n{subset} / {model}")
            for regime, r in regimes.items():
                print(f"  {regime} ({r['n_hours']:,} h): " + "  ".join(f"{m} {v:.3f}" for m, v in r["rmse"].items()))
                for m in candidates:
                    print(f"    {m}: MSE {r[m]['mse_change_percent']:+.2f}% {r[m]['ci95']}")
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
