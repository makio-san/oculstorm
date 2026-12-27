"""Simulation extrapolation (SIMEX) of the forecast to zero real-time solar wind input error (issue 159).

Usage: python -m oculstorm.simex [--out reports/experiments/159-simex-inputs.json] [--k 32]
                                 [--seeds 0 1] [--keep]
Reads : data/kaggle/omni2_hourly.parquet, the production models (as scripts/live_forecast.py loads
        them), the SWPC monthly ACE files for 2001 to 2020 (data/ace_rt, deleted at the end unless
        --keep) and, only if it is already cached, the issue 90 hourly DSCOVR table
        (data/dscovr/dscovr_hourly.csv)
Writes: the JSON report, nothing else

Off by default: nothing in the live forecast or the training scripts calls this module. For each
error level lambda in {0.5, 1, 1.5, 2} the production models are run on K copies of the real-time
inputs with extra error added, `x_rt - sqrt(lambda) * (r - cell mean of r)`, where r = OMNI -
real-time is the issue 109 train year residual pool (2001 to 2016), drawn with the same blocks and
cells as issue 109. The mean forecast F(lambda) of each issue hour (F(0) is the raw forecast) is
fitted by least squares over the five levels and read at lambda = -1, the forecast without input
error. Variant L: linear fit. Q: quadratic. T: Q with the change from F(0) clipped to the range of
the lambda = 2 member forecasts mirrored around the raw forecast (the raw forecast itself always
allowed). No model is trained and no file of the test years is named, downloaded or read.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import input_ensemble as ie
from . import realtime_inputs as rt
from .data import ROOT, TEST_START, VAL_START, load_hourly

OUT = ROOT / "reports" / "experiments" / "159-simex-inputs.json"
LAMBDAS = (0.0, 0.5, 1.0, 1.5, 2.0)
TARGET = -1.0  # SIMEX reads the fit at lambda = -1: no input error
VARIANTS = ("simex_l", "simex_q", "simex_t")


def extrapolate(means: np.ndarray, lambdas=LAMBDAS, degree: int = 2, at: float = TARGET) -> np.ndarray:
    """Least squares polynomial of `degree` through F(lambda) per row, evaluated at `at`.

    `means` has one row per issue hour and one column per lambda. Rows with a missing level give NaN.
    """
    lambdas = np.asarray(lambdas, dtype=float)
    design = np.vander(lambdas, degree + 1, increasing=True)
    weights = np.vander(np.asarray([at]), degree + 1, increasing=True) @ np.linalg.pinv(design)  # (1, L)
    return (np.asarray(means, dtype=float) @ weights[0]).astype(float)


def clip_change(value: np.ndarray, raw: np.ndarray, member_low: np.ndarray, member_high: np.ndarray) -> np.ndarray:
    """Variant T: keep `value` inside the lambda = 2 member range mirrored around the raw forecast."""
    low = np.minimum(2 * raw - member_high, raw)
    high = np.maximum(2 * raw - member_low, raw)
    return np.clip(value, low, high)


def simex_columns(raw: pd.Series, level_means: dict, member_low: pd.Series, member_high: pd.Series) -> pd.DataFrame:
    """The three SIMEX variants from the raw forecast F(0) and the mean forecasts at the other levels."""
    means = np.column_stack([raw.to_numpy()] + [level_means[lam].reindex(raw.index).to_numpy() for lam in LAMBDAS[1:]])
    q = extrapolate(means, degree=2)
    out = pd.DataFrame({"simex_l": extrapolate(means, degree=1), "simex_q": q}, index=raw.index)
    out["simex_t"] = clip_change(q, raw.to_numpy(), member_low.reindex(raw.index).to_numpy(), member_high.reindex(raw.index).to_numpy())
    return out


def forecasts(name: str, omni: pd.DataFrame, wind: pd.DataFrame, pool: dict, k: int, seed: int, predict: dict,
              with_109: bool = True) -> dict:
    """Per model: a frame of the raw forecast, the SIMEX variants, the issue 109 A mean and the level means."""
    copies = {lam: ie.draw(wind, pool, k, seed, variance=lam, sign=-1, centered=True) for lam in LAMBDAS[1:]}
    if with_109:
        copies["a109"] = ie.draw(wind, pool, k, seed)  # issue 109 variant A, same seed as its report
    out = {}
    for model, fn in predict.items():
        raw = fn(rt.with_solar_wind(omni, wind))
        members = {key: ie.ensemble_forecasts(omni, c, fn).reindex(raw.index) for key, c in copies.items()}
        level_means = {lam: members[lam].mean(axis=1) for lam in LAMBDAS[1:]}
        frame = pd.DataFrame({f"{name}_raw": raw})
        variants = simex_columns(raw, level_means, members[LAMBDAS[-1]].min(axis=1), members[LAMBDAS[-1]].max(axis=1))
        for v in VARIANTS:
            frame[f"{name}_{v}"] = variants[v]
        if with_109:
            frame[f"{name}_109a_k{k}"] = members["a109"].mean(axis=1)
        for lam in LAMBDAS[1:]:
            frame[f"level_{lam}"] = level_means[lam]
        out[model] = frame
        print(f"forecast {name} seed {seed} / {model}", flush=True)
    return out


def gap_closed(summary: dict, raw: str, clean: str, candidates: list[str]) -> dict:
    """Share of the MSE gap between the raw real-time and the clean OMNI forecast that each candidate closes."""
    out = {}
    for regime, row in summary.items():
        mse = {m: v ** 2 for m, v in row["rmse"].items()}
        gap = mse[raw] - mse[clean]
        out[regime] = {c: (round(float((mse[raw] - mse[c]) / gap), 4) if gap > 0 else None) for c in candidates}
    return out


def level_trend(frame: pd.DataFrame, raw: str, rows: dict) -> dict:
    """Mean change F(lambda) - F(0) in nT per regime, to show how the forecast moves with the error level."""
    out = {}
    for regime, mask in rows.items():
        if mask.any():
            out[regime] = {f"lambda_{lam}": round(float((frame[f"level_{lam}"] - frame[raw]).to_numpy()[mask].mean()), 4)
                           for lam in LAMBDAS[1:]}
    return out


def score_model(name: str, frame: pd.DataFrame, omni: pd.DataFrame, clean: pd.Series | None, k: int, with_109: bool) -> dict:
    """Scores of the SIMEX variants against the raw forecast and, when present, against issue 109 A."""
    frame = frame.copy()
    frame.insert(0, "persistence", omni["dst"].reindex(frame.index))
    frame.insert(0, "observed", omni["dst"].shift(-rt.HORIZON).reindex(frame.index))
    if clean is not None:
        frame["omni_clean"] = clean.reindex(frame.index)
    keep = rt.issue_mask(frame.index, ie.LEAD) & frame.notna().all(axis=1).to_numpy()
    frame = frame[keep]
    assert frame.index.max() < pd.Timestamp(TEST_START)
    raw = f"{name}_raw"
    simex = [f"{name}_{v}" for v in VARIANTS]
    a109 = [f"{name}_109a_k{k}"] if with_109 else []
    extra = ["omni_clean"] if clean is not None else []
    scored = frame[["observed", "persistence", raw, *simex, *a109, *extra]]
    summary = ie.summary(ie.score_frame(scored, raw, simex + a109 + extra))
    out = {"scored_hours": int(len(frame)), "summary": summary,
           "mean_change_by_lambda_nT": level_trend(frame, raw, ie.regime_rows(frame))}
    if a109:
        out["against_109a"] = ie.summary(ie.score_frame(scored, a109[0], simex))
    if extra:
        out["omni_gap_closed"] = gap_closed(summary, raw, "omni_clean", simex + a109)
    return out


def dscovr_copy() -> pd.DataFrame | None:
    """The issue 90 DSCOVR first table, only if its hourly cache is already on disk (never downloaded here)."""
    cache = rt.DSCOVR_CACHE / "dscovr_hourly.csv"
    if not cache.exists():
        return None
    dscovr = pd.read_csv(cache, index_col=0, parse_dates=True)[rt.SOLAR_WIND]
    return dscovr


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path, default=rt.CACHE)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--omni-check", action=argparse.BooleanOptionalAction, default=True,
                        help="also run SIMEX on the clean OMNI inputs (first seed only) as a cost check")
    parser.add_argument("--keep", action="store_true", help="do not delete the downloaded files at the end")
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "scripts"))
    from live_forecast import predict_gru, predict_xgb

    started = time.time()
    dscovr = dscovr_copy()
    try:
        files = rt.download(args.cache, years="train") + rt.download(args.cache)
        megabytes = sum(p.stat().st_size for p in files) / 1e6
        l1_fit = rt.load_ace(args.cache, years="train")
        l1_val = rt.load_ace(args.cache)
    finally:
        if not args.keep:
            shutil.rmtree(args.cache, ignore_errors=True)
    print(f"{len(files)} ACE files, {megabytes:.1f} MB", flush=True)

    df = load_hourly()
    omni_fit = df[(df.index >= ie.FIT_START) & (df.index < VAL_START)]
    ace_fit = rt.delayed(l1_fit, ie.DELAY)
    ace_fit = ace_fit[(ace_fit.index >= ie.FIT_START) & (ace_fit.index < VAL_START)]
    omni = rt.validation_table(df)
    ace_val = rt.delayed(l1_val, ie.DELAY)
    assert omni.index.max() < pd.Timestamp(TEST_START) and ace_val.index.max() < pd.Timestamp(TEST_START)
    pool = ie.fit_error_pool(omni_fit, ace_fit)
    predict = {"xgb": predict_xgb, "gru": lambda t: predict_gru(t).mean(axis=1)}
    clean = {m: fn(omni) for m, fn in predict.items()}

    winds = {"ace": ace_val}
    if dscovr is not None:
        merged, _ = rt.merge_primary(dscovr, l1_val)
        winds["dscovr_ace"] = rt.delayed(merged, 1)
        assert winds["dscovr_ace"].index.max() < pd.Timestamp(TEST_START)

    results = {}
    for name, wind in winds.items():
        results[name] = {}
        for seed in args.seeds:
            frames = forecasts(name, omni, wind, pool, args.k, seed, predict)
            results[name][f"seed{seed}"] = {m: score_model(name, f, omni, clean[m], args.k, True) for m, f in frames.items()}
    if args.omni_check:
        frames = forecasts("omni", omni, omni[rt.SOLAR_WIND], pool, args.k, args.seeds[0], predict, with_109=False)
        results["omni"] = {f"seed{args.seeds[0]}": {m: score_model("omni", f, omni, None, args.k, False) for m, f in frames.items()}}

    report = {
        "issue": 159,
        "title": "SIMEX: production 1 hour forecasts extrapolated to zero real-time solar wind input error",
        "split": f"residual pool fitted on {ie.FIT_START} .. 2016-12-31; scored on validation {VAL_START} .. 2020-12-31 only; "
                 "no training; no test year file is named, downloaded or read",
        "command": "python -m oculstorm.simex" + f" --k {args.k} --seeds {' '.join(map(str, args.seeds))}"
                   + ("" if args.omni_check else " --no-omni-check"),
        "source": {"url": rt.BASE_URL, "files": len(files), "megabytes": round(megabytes, 2), "kept": bool(args.keep),
                   "fit_months": "200101 .. 201612", "validation_months": "201701 .. 202012",
                   "dscovr_copy": "issue 90 DSCOVR first copy scored from the cached hourly table" if dscovr is not None
                   else "skipped: no cached issue 90 DSCOVR hourly table on disk"},
        "configuration": {
            "models": "models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, loaded by scripts/live_forecast.py",
            "residual_pool": f"issue 109 pool: OMNI minus real-time ACE delayed {ie.DELAY} hour, all of {ie.RAW_INPUTS} jointly, "
                             f"{ie.FIT_START} .. 2016 in {ie.BLOCK} hour blocks; {len(pool['starts']):,} blocks in {len(pool['by_cell'])} cells",
            "perturbation": "x_rt - sqrt(lambda) * (r - train year mean of r in the block's cell); the cell is read at the first "
                            "hour of the block (carried forward, never from a later hour); bounds and derived columns as issue 109",
            "lambdas": list(LAMBDAS), "k_per_level": args.k, "lambda_0": "the raw forecast (K = 1)",
            "common_draws": "copies of one seed share their residual blocks across lambda, so F(lambda) is smooth in lambda",
            "extrapolation": f"least squares polynomial through the five F(lambda) of each issue hour, read at lambda = {TARGET}",
            "variants": {"simex_l": "linear", "simex_q": "quadratic",
                         "simex_t": "quadratic, clipped to [min(2 raw - max m, raw), max(2 raw - min m, raw)] with m the lambda = 2 members"},
            "baselines": {"raw": "the forecast from the real-time inputs (reference of every difference)",
                          f"109a_k{args.k}": "issue 109 variant A K = 32, same draw seed (adds r once, not centered)",
                          "omni_clean": "the forecast from the clean OMNI inputs, for the share of the gap closed"},
            "seeds": args.seeds,
            "omni_check": "SIMEX on the clean OMNI inputs (first seed), cost check; live the option would act only on real-time inputs",
            "scored_hours": f"issue hours with {ie.LEAD} hours of validation history in front of the first window, finite in every column",
            "main_phase": "storm hours (target Dst <= -50 nT) where the target is below the Dst of the issue hour",
        },
        "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired", "block_hours": 168, "resamples": 2000, "seed": 0,
                      "intervals": "95%; summary differences are each candidate minus the raw forecast of the same copy, model and seed; "
                                   "against_109a differences are each SIMEX variant minus issue 109 A"},
        "copies": results,
    }
    report["seconds"] = round(time.time() - started)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    for copy, by_seed in results.items():
        for seed, models in by_seed.items():
            for model, s in models.items():
                print(f"\n{copy} {seed} / {model}")
                for regime, row in s["summary"].items():
                    print(f"  {regime} ({row['n_hours']:,} h): " + "  ".join(f"{m} {v:.3f}" for m, v in row["rmse"].items()))
                    for m in row["rmse"]:
                        if m in row:
                            print(f"    {m}: MSE {row[m]['mse_change_percent']:+.2f}% {row[m]['ci95']}")
                for regime, row in s.get("against_109a", {}).items():
                    print(f"  vs 109A {regime}: " + "  ".join(f"{m} {row[m]['mse_change_percent']:+.2f}% {row[m]['ci95']}"
                                                         for m in row["rmse"] if m in row))
    print(f"\n-> {args.out}  ({report['seconds']} s)")


if __name__ == "__main__":
    main()
