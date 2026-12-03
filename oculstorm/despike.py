"""Causal Hampel despiking of the hourly solar wind inputs (issue 81).

Usage: python -m oculstorm.despike [--out reports/experiments/81-causal-despiking.json] [--keep]
Reads : data/kaggle/omni2_hourly.parquet, the production models (as scripts/live_forecast.py loads
        them), and the SWPC monthly ACE files for 2017 to 2020 (downloaded into data/ace_rt by
        oculstorm.realtime_inputs, deleted at the end unless --keep)
Writes: the JSON report, nothing else

Off by default: nothing in the live forecast or the training scripts calls this module. No model
is trained; the production models are scored on validation 2017 to 2020 with the real-time ACE
inputs (delayed 1 hour as in issue 31) raw and despiked, and with clean OMNI raw and despiked.

The filter is trailing. At hour t the median and the median absolute deviation (MAD) of each raw
input are taken over the observed values of hours t-window+1 .. t, so nothing after t is read. A
value further than n_mad scaled MADs (1.4826 * MAD) from that median is a spike and becomes NaN
(mode "nan") or the trailing median (mode "median"). A window with fewer than MIN_OBSERVED
observed values, or with a MAD of 0, flags nothing. With the plasma consistency rule a spike in
speed, density or temperature is kept as real when the field magnitude jumps at the same hour
(further than B_JUMP_MAD scaled MADs from its own trailing median), as at a shock. Pressure and
the electric field are recomputed from the cleaned values as in oculstorm/live.py.
"""
import argparse
import itertools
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
from .metrics import REGIMES

OUT = ROOT / "reports" / "experiments" / "81-causal-despiking.json"
RAW_INPUTS = ["bz_gsm", "by_gsm", "b_mag_avg", "flow_speed", "proton_density", "proton_temp"]
PLASMA = ("flow_speed", "proton_density", "proton_temp")
MAD_SCALE = 1.4826  # MAD of a normal distribution times this is its standard deviation
MIN_OBSERVED = 4  # observed hours a window needs before it may flag anything
B_JUMP_MAD = 2.0  # scaled MADs of the field magnitude that count as a matching jump
MODES = ("nan", "median")
GRID = {"window": (6, 12), "n_mad": (3.0, 5.0), "mode": MODES, "plasma_rule": (False, True)}
DELAY = rt.DELAYS[0]
CROSS_SPLIT = "2019-01-01"
MIN_FLAGGED_SHARE = 0.005  # the issue stops when no setting flags at least this share of hours


def derive(wind: pd.DataFrame) -> pd.DataFrame:
    """The eight model inputs, with pressure and electric field computed as oculstorm/live.py does."""
    out = wind[RAW_INPUTS].copy()
    out["flow_pressure"] = 2e-6 * out["proton_density"] * out["flow_speed"] ** 2
    out["electric_field"] = -out["flow_speed"] * out["bz_gsm"] * 1e-3
    return out[SOLAR_WIND]


def trailing_stats(values: pd.Series, window: int) -> tuple[pd.Series, pd.Series]:
    """Median and scaled MAD of the observed values of hours t-window+1 .. t, for every hour t."""
    def mad(x: np.ndarray) -> float:
        x = x[np.isfinite(x)]
        return float(np.median(np.abs(x - np.median(x)))) if len(x) else np.nan

    rolling = values.rolling(window, min_periods=MIN_OBSERVED)
    return rolling.median(), MAD_SCALE * rolling.apply(mad, raw=True)


def spikes(wind: pd.DataFrame, window: int, n_mad: float, plasma_rule: bool = False) -> pd.DataFrame:
    """True where a raw input is a spike against its own trailing window (see the module text)."""
    if window < MIN_OBSERVED:
        raise ValueError(f"window must hold at least {MIN_OBSERVED} hours")
    flags, deviation = {}, {}
    for col in RAW_INPUTS:
        median, scale = trailing_stats(wind[col], window)
        z = (wind[col] - median).abs() / scale.where(scale > 0)
        deviation[col] = z
        flags[col] = (z > n_mad).fillna(False)
    out = pd.DataFrame(flags, index=wind.index)
    if plasma_rule:
        field_jump = (deviation["b_mag_avg"] > B_JUMP_MAD).fillna(False)
        for col in PLASMA:
            out[col] &= ~field_jump
    return out


def despike(wind: pd.DataFrame, window: int, n_mad: float, mode: str = "nan", plasma_rule: bool = False) -> pd.DataFrame:
    """`wind` with every spike set to NaN or to its trailing median, pressure and E recomputed."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode}")
    flags = spikes(wind, window, n_mad, plasma_rule)
    out = wind[RAW_INPUTS].copy()
    for col in RAW_INPUTS:
        replacement = np.nan if mode == "nan" else trailing_stats(wind[col], window)[0]
        out[col] = out[col].mask(flags[col], replacement)
    return derive(out)


def setting_name(window: int, n_mad: float, mode: str, plasma_rule: bool) -> str:
    return f"w{window}_n{n_mad:g}_{mode}" + ("_rule" if plasma_rule else "")


def settings() -> dict[str, dict]:
    """Every setting of the grid by name."""
    keys = list(GRID)
    return {setting_name(*v): dict(zip(keys, v)) for v in itertools.product(*GRID.values())}


def flag_counts(wind: pd.DataFrame, dst: pd.Series, window: int, n_mad: float, plasma_rule: bool) -> dict:
    """Share of observed hours flagged, per input and per regime of the Dst at that hour."""
    flags = spikes(wind, window, n_mad, plasma_rule)
    y = dst.reindex(wind.index).to_numpy()
    out = {}
    for regime, mask_fn in REGIMES.items():
        mask = mask_fn(y) & np.isfinite(y)
        row = {"n_hours": int(mask.sum()), "any_input": round(float(flags[mask].any(axis=1).mean()), 5) if mask.any() else None}
        for col in RAW_INPUTS:
            observed = mask & wind[col].notna().to_numpy()
            row[col] = round(float(flags[col].to_numpy()[observed].mean()), 5) if observed.any() else None
        out[regime] = row
    return out


def choose(frame: pd.DataFrame, names: list[str], hours) -> str:
    """The setting with the lowest MSE on `hours` (a boolean mask of the frame rows)."""
    y = frame["observed"].to_numpy()[hours]
    return min(names, key=lambda n: float(np.mean((y - frame[n].to_numpy()[hours]) ** 2)))


def cross_fit(frame: pd.DataFrame, prefix: str, names: list[str], split: str = CROSS_SPLIT) -> tuple[pd.Series, dict]:
    """Forecasts with the setting chosen on the other half: 2017 .. 2018 from 2019 .. 2020 and the reverse."""
    early = np.asarray(frame.index < split)
    columns = [f"{prefix}{n}" for n in names]
    pick_late, pick_early = choose(frame, columns, ~early), choose(frame, columns, early)
    out = pd.Series(np.where(early, frame[pick_late], frame[pick_early]), index=frame.index)
    return out, {"2017-2018 uses (chosen on 2019-2020)": pick_late, "2019-2020 uses (chosen on 2017-2018)": pick_early}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path, default=rt.CACHE)
    parser.add_argument("--keep", action="store_true", help="do not delete the downloaded files at the end")
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "scripts"))
    from live_forecast import predict_gru, predict_xgb

    started = time.time()
    try:
        files = rt.download(args.cache)
        megabytes = sum(p.stat().st_size for p in files) / 1e6
        ace = rt.delayed(rt.load_ace(args.cache), DELAY)
    finally:
        if not args.keep:
            shutil.rmtree(args.cache, ignore_errors=True)
    print(f"{len(files)} files, {megabytes:.1f} MB", flush=True)

    omni = rt.validation_table(load_hourly())
    ace = ace[(ace.index >= VAL_START) & (ace.index < TEST_START)]
    assert omni.index.max() < pd.Timestamp(TEST_START) and ace.index.max() < pd.Timestamp(TEST_START)
    omni_wind = omni[SOLAR_WIND]

    grid = settings()
    flags = {"ace": {}, "omni": {}}
    for source, wind in (("ace", ace), ("omni", omni_wind)):
        for w, n, rule in itertools.product(GRID["window"], GRID["n_mad"], GRID["plasma_rule"]):
            flags[source][setting_name(w, n, "any", rule).replace("_any", "")] = flag_counts(wind, omni["dst"], w, n, rule)
    flagged_max = max(r["all"]["any_input"] for r in flags["ace"].values())
    print(f"largest share of ACE hours with any input flagged: {100 * flagged_max:.2f}%", flush=True)

    tables = {"ace_raw": rt.with_solar_wind(omni, ace), "omni": omni}
    for name, s in grid.items():
        tables[f"ace_{name}"] = rt.with_solar_wind(omni, despike(ace, **s))
        tables[f"omni_{name}"] = rt.with_solar_wind(omni, despike(omni_wind, **s))

    frames = {"xgb": rt.forecast_frame(tables, predict_xgb),
              "gru": rt.forecast_frame(tables, lambda t: predict_gru(t).mean(axis=1))}
    hours = frames["xgb"].index
    print(f"predictions done after {time.time() - started:.0f} s", flush=True)

    chosen = {}
    for model, frame in frames.items():
        frame["ace_cross_fit"], chosen[model] = cross_fit(frame, "ace_", list(grid))
    ace_candidates = ["ace_cross_fit", *[f"ace_{n}" for n in grid]]
    omni_candidates = [f"omni_{n}" for n in grid]
    scores = {
        "ace": {m: rt.score(f, "ace_raw", ace_candidates) for m, f in frames.items()},
        "omni": {m: rt.score(f, "omni", omni_candidates) for m, f in frames.items()},
    }

    from .quantile_map import summary
    stamp = lambda t: t.strftime("%Y-%m-%dT%H:%M")  # noqa: E731
    report = {
        "issue": 81,
        "title": "Production 1 hour models on validation with causally despiked solar wind inputs",
        "split": f"validation only, {VAL_START} .. 2020-12-31; no training; no test year file is named, downloaded or read",
        "source": {"url": rt.BASE_URL, "files": len(files), "megabytes": round(megabytes, 2), "kept": bool(args.keep)},
        "configuration": {
            "models": "models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, loaded by scripts/live_forecast.py",
            "delay_hours": DELAY,
            "filter": f"trailing Hampel on {RAW_INPUTS}: median and {MAD_SCALE} * MAD over hours t-w+1 .. t, "
                      f"at least {MIN_OBSERVED} observed; a window with MAD 0 flags nothing",
            "plasma_rule": f"a spike in {list(PLASMA)} is kept when b_mag_avg is more than {B_JUMP_MAD:g} scaled MADs "
                           "from its own trailing median at the same hour",
            "derived": "flow_pressure and electric_field recomputed from the cleaned values, as oculstorm/live.py",
            "grid": {k: list(v) for k, v in GRID.items()},
            "cross_fit": f"per model, the setting with the lowest ACE MSE on one half ({VAL_START} .. {CROSS_SPLIT} or "
                         f"{CROSS_SPLIT} .. 2020-12-31) is applied to the other half; the joined forecast is ace_cross_fit",
            "chosen_settings": chosen,
            "references": "ace_* against ace_raw (production on raw real-time ACE); omni_* against omni (production on clean OMNI)",
            "scored_hours": f"{len(hours):,} issue hours from {stamp(hours.min())} to {stamp(hours.max())}, the same for every input",
        },
        "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired", "block_hours": 168, "resamples": 2000,
                      "seed": 0, "intervals": "95%; differences are each candidate minus its reference for the same model"},
        "flagged_share": flags,
        "flagged_share_note": f"share of observed hours flagged; the issue stops below {MIN_FLAGGED_SHARE:.1%} of hours",
        "issue_hours": len(hours),
        "summary": {source: {m: summary(s, "ace_raw" if source == "ace" else "omni") for m, s in by_model.items()}
                    for source, by_model in scores.items()},
        "scores": scores,
    }
    report["seconds"] = round(time.time() - started)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    for source, by_model in report["summary"].items():
        for model, regimes in by_model.items():
            print(f"\n{source} / {model}")
            for regime, r in regimes.items():
                cands = ace_candidates if source == "ace" else omni_candidates
                best = sorted(cands, key=lambda c: r[c]["mse_change_percent"])[:3]
                text = "  ".join(f"{c} {r[c]['mse_change_percent']:+.2f}% {r[c]['ci95']}" for c in best)
                extra = f"  cross_fit {r['ace_cross_fit']['mse_change_percent']:+.2f}% {r['ace_cross_fit']['ci95']}" if source == "ace" else ""
                print(f"  {regime} ({r['n_hours']:,} h):{extra}  best: {text}")
    print(f"\nchosen: {chosen}\n-> {args.out}")


if __name__ == "__main__":
    main()
