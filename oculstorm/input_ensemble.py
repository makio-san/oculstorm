"""Perturbed input ensemble: average the forecast over the real-time solar wind input error (issue 109).

Usage: python -m oculstorm.input_ensemble [--out reports/experiments/109-input-error-ensemble.json]
                                          [--k 32] [--k-small 8] [--k-dst 8] [--keep]
Reads : data/kaggle/omni2_hourly.parquet, the production models (as scripts/live_forecast.py loads
        them) and the SWPC monthly ACE files for 2001 to 2020 (data/ace_rt, deleted at the end
        unless --keep)
Writes: the JSON report, nothing else

Off by default: nothing in the live forecast or the training scripts calls this module. Instead of
one forecast from the noisy real-time solar wind, the production models are run on K plausible true
inputs x_rt + r_k and their forecasts averaged. The residuals r = OMNI - real-time ACE (delayed
1 hour, the issue 31 and 98 pairing) are pooled per hour on the train years 2001 to 2016 only, all
six raw inputs jointly, so the cross correlation between the variables is kept. Each copy adds,
for each 6 hour block, a random 6 hour block of train year residuals from the same quantile cell of
the real-time Bz and speed at the first hour of the block (carried forward when missing), so the
perturbation of hour t never depends on a value after t. Pressure and the electric field are
recomputed from the perturbed values; every other derived feature comes from build_features.

Variants: A magnitude only (K small and K), B A plus a timing jitter (each copy uses the L1 table
delayed 0, 1 or 2 hours, shares fitted on the train years; never advanced), C the same averaging
over the issue 30 newest quick-look Dst hour error on clean OMNI inputs. No model is trained and
no file of the test years is named, downloaded or read.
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
from .input_calibration import POSITIVE, RAW_INPUTS, derive

OUT = ROOT / "reports" / "experiments" / "109-input-error-ensemble.json"
FIT_START = rt.TRAIN_ACE_START
DELAY = rt.DELAYS[0]  # 1 hour, the reference pairing
JITTER_DELAYS = (0, 1, 2)  # hours the L1 table is delayed in variant B; all causal
BLOCK = 6
BINS = 10
LEAD = max(JITTER_DELAYS)  # issue hours need this much history in front of them for every copy
BAND = (0.1, 0.9)
DISAGREEMENT_COLUMNS = ("bz_gsm", "by_gsm")  # issue 160: the IMF components the two monitors are compared on


def fit_error_pool(omni: pd.DataFrame, realtime: pd.DataFrame, block: int = BLOCK, bins: int = BINS) -> dict:
    """Train year residuals OMNI - real-time and the block starts per quantile cell of real-time Bz and speed.

    `realtime` is the delayed real-time table on the same hourly axis. Only blocks whose residuals
    are finite for every input at every hour are kept.
    """
    if realtime.index.max() >= pd.Timestamp(VAL_START) or omni.index.max() >= pd.Timestamp(VAL_START):
        raise ValueError("the residual pool is fitted on the train years only")
    rt_raw = realtime[RAW_INPUTS]
    residual = (omni[RAW_INPUTS].reindex(rt_raw.index) - rt_raw).to_numpy(dtype=float)
    finite = np.isfinite(residual).all(axis=1).astype(float)
    whole = np.convolve(finite, np.ones(block), "valid") == block  # rows s .. s+block-1 all finite
    starts = np.flatnonzero(whole)
    edges = {c: np.unique(np.nanquantile(rt_raw[c].to_numpy(dtype=float), np.linspace(0, 1, bins + 1))[1:-1])
             for c in ("bz_gsm", "flow_speed")}
    cells = cell_of(rt_raw["bz_gsm"].to_numpy(dtype=float)[starts], rt_raw["flow_speed"].to_numpy(dtype=float)[starts], edges, bins)
    keep = cells >= 0
    starts, cells = starts[keep], cells[keep]
    by_cell = {int(c): starts[cells == c] for c in np.unique(cells)}
    return {"residual": residual, "starts": starts, "by_cell": by_cell, "edges": edges, "block": block, "bins": bins,
            "columns": list(RAW_INPUTS), "cell_mean": {c: block_mean(residual, s, block) for c, s in by_cell.items()},
            "mean": block_mean(residual, starts, block)}


def block_mean(residual: np.ndarray, starts: np.ndarray, block: int) -> np.ndarray:
    """Mean residual per input over every hour of the blocks that begin at `starts` (issue 159 centering)."""
    if not len(starts):
        return np.zeros(residual.shape[1])
    rows = (np.asarray(starts)[:, None] + np.arange(block)[None, :]).ravel()
    return residual[rows].mean(axis=0)


def cell_of(bz, speed, edges: dict, bins: int) -> np.ndarray:
    """Joint quantile cell of Bz and speed, -1 where either is missing."""
    bz, speed = np.asarray(bz, dtype=float), np.asarray(speed, dtype=float)
    cell = np.searchsorted(edges["bz_gsm"], bz) * bins + np.searchsorted(edges["flow_speed"], speed)
    return np.where(np.isfinite(bz) & np.isfinite(speed), cell, -1)


def draw(realtime: pd.DataFrame, pool: dict, k: int, seed: int = 0, phase: bool = True, scale=None,
         variance: float = 1.0, sign: int = 1, centered: bool = False) -> list[pd.DataFrame]:
    """K perturbed copies of `realtime` (raw inputs), pressure and electric field recomputed.

    For each block of `pool['block']` hours the residual block comes from the train year cell of
    the real-time Bz and speed at the first hour of the block, carried forward from earlier hours
    when missing (never from later hours), or from all blocks when nothing is known yet. Missing
    real-time values stay missing; density, temperature, speed and Bt are kept at or above 0.

    `scale` (issue 160, off by default) is one factor per row of `realtime`: each residual block is
    multiplied by the factor at its first hour (1 where missing). The random draws do not depend on
    it, so a scaled and an unscaled call with the same seed use the same residual blocks.

    The defaults add the residual r = OMNI - real-time once (issue 109). Issue 159 (SIMEX) adds
    `sign * sqrt(variance) * (r - mean of r in its cell)` instead: `sign=-1` moves the input further
    along the measurement error, `variance` is the error variance multiple lambda, `centered` removes
    the train year cell mean. The random draws depend only on `seed`, so copies made with the
    same seed at different `variance` share their residual blocks.
    """
    rng = np.random.default_rng(seed)
    factor = None if scale is None else np.nan_to_num(np.asarray(scale, dtype=float), nan=1.0)
    if factor is not None and len(factor) != len(realtime):
        raise ValueError("scale needs one factor per row of the real-time table")
    block, residual = pool["block"], pool["residual"]
    raw = realtime[RAW_INPUTS]
    values = raw.to_numpy(dtype=float)
    known = raw[["bz_gsm", "flow_speed"]].ffill()
    cells = cell_of(known["bz_gsm"].to_numpy(), known["flow_speed"].to_numpy(), pool["edges"], pool["bins"])
    n = len(raw)
    positive = [RAW_INPUTS.index(c) for c in POSITIVE]
    copies = []
    for _ in range(k):
        offset = int(rng.integers(0, block)) if phase else 0
        heads = np.unique(np.r_[0, np.arange(offset, n, block)])
        noise = np.empty_like(values)
        for i, head in enumerate(heads):
            stop = heads[i + 1] if i + 1 < len(heads) else n
            options = pool["by_cell"].get(int(cells[head]), pool["starts"])
            if not len(options):
                options = pool["starts"]
            start = int(options[rng.integers(0, len(options))])
            noise[head:stop] = residual[start:start + stop - head]
            if centered:
                noise[head:stop] -= pool["cell_mean"].get(int(cells[head]), pool["mean"])
            if factor is not None:
                noise[head:stop] *= factor[head]
        if variance != 1.0 or sign != 1:
            noise = sign * np.sqrt(variance) * noise
        perturbed = values + noise
        perturbed[:, positive] = np.where(np.isfinite(perturbed[:, positive]), np.maximum(perturbed[:, positive], 0.0), np.nan)
        copies.append(derive(pd.DataFrame(perturbed, index=raw.index, columns=RAW_INPUTS)))
    return copies


def jitter_shares(omni: pd.DataFrame, l1: pd.DataFrame, delays=JITTER_DELAYS, block: int = BLOCK) -> dict:
    """Share of train year blocks in which each causal delay of the L1 table fits the OMNI Bz best."""
    if l1.index.max() >= pd.Timestamp(VAL_START) or omni.index.max() >= pd.Timestamp(VAL_START):
        raise ValueError("the timing shares are fitted on the train years only")
    target = omni["bz_gsm"].reindex(l1.index)
    errors = []
    for d in delays:
        sq = (rt.delayed(l1, d)["bz_gsm"] - target) ** 2
        errors.append(sq.groupby(np.arange(len(sq)) // block).mean())
    table = pd.concat(errors, axis=1).dropna()
    best = table.to_numpy().argmin(axis=1)
    return {int(d): round(float((best == i).mean()), 4) for i, d in enumerate(delays)}


def jitter_draw(l1: pd.DataFrame, pool: dict, k: int, shares: dict, seed: int = 0,
                scale=None) -> tuple[list[pd.DataFrame], list[int]]:
    """Variant B: each copy is the L1 table delayed by a drawn causal delay, then perturbed as in `draw`.

    `scale` is passed to `draw` per row of `l1` (the issue hour axis), whatever the drawn delay.
    """
    rng = np.random.default_rng(seed + 1000)
    delays = list(shares)
    chosen = [int(d) for d in rng.choice(delays, size=k, p=np.asarray([shares[d] for d in delays]) / sum(shares.values()))]
    copies = [draw(rt.delayed(l1, d), pool, 1, seed=seed + 2000 + i, scale=scale)[0] for i, d in enumerate(chosen)]
    return copies, chosen


def disagreement(primary: pd.DataFrame, secondary: pd.DataFrame, window: int = 3,
                 columns=DISAGREEMENT_COLUMNS) -> pd.Series:
    """Issue 160: trailing `window` hour RMS of the hourly difference of `columns` between two monitors, in nT.

    Per hour, the squared difference is averaged over `columns` (missing if either monitor misses
    one of them), then over the hours t - window + 1 .. t that hold it. The value of hour t is
    missing when the two monitors do not both report in hour t. Only hours up to t are read.
    """
    secondary = secondary.reindex(primary.index)
    diff = primary[list(columns)].to_numpy(dtype=float) - secondary[list(columns)].to_numpy(dtype=float)
    square = pd.Series((diff ** 2).mean(axis=1), index=primary.index)  # NaN where a value is missing
    trailing = square.rolling(window, min_periods=1).mean() ** 0.5
    return trailing.where(square.notna()).rename("disagreement_nT")


def ensemble_forecasts(omni: pd.DataFrame, copies: list[pd.DataFrame], predict) -> pd.DataFrame:
    """One column per copy: `predict` on the OMNI table with the copy's solar wind."""
    return pd.concat({i: predict(rt.with_solar_wind(omni, c)) for i, c in enumerate(copies)}, axis=1)


def band_statistics(observed: pd.Series, members: pd.DataFrame, rows: dict, band=BAND) -> dict:
    """Coverage of the member quantile band and its mean width, per regime."""
    low = members.quantile(band[0], axis=1).to_numpy()
    high = members.quantile(band[1], axis=1).to_numpy()
    y = observed.to_numpy()
    out = {}
    for regime, mask in rows.items():
        if mask.any():
            out[regime] = {"coverage": round(float(((y >= low) & (y <= high))[mask].mean()), 4),
                           "mean_width_nT": round(float((high - low)[mask].mean()), 3),
                           "mean_member_std_nT": round(float(members.std(axis=1).to_numpy()[mask].mean()), 3)}
    return out


def regime_rows(frame: pd.DataFrame) -> dict:
    y = frame["observed"].to_numpy()
    return {name: fn(y) for name, fn in rt.REGIMES.items()} | {"main phase (storm, Dst falling)": main_phase(frame)}


def main_phase(frame: pd.DataFrame) -> np.ndarray:
    """Storm target hours where Dst falls from the issue hour to the target hour."""
    y, p = frame["observed"].to_numpy(), frame["persistence"].to_numpy()
    return (y <= -50) & (y < p)


def score_frame(frame: pd.DataFrame, reference: str, candidates: list[str]) -> dict:
    """rt.score per regime, plus the main phase hours (storm hours with Dst falling)."""
    out = rt.score(frame, reference, candidates)
    out["main phase (storm, Dst falling)"] = rt.score(frame, reference, candidates, main_phase(frame))["storm (Dst <= -50)"]
    return out


def summary(scores: dict) -> dict:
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


def score_copy(name: str, omni: pd.DataFrame, raw: pd.DataFrame, variants: dict, predict: dict, k_small: int) -> dict:
    """Raw forecast against the ensemble means of every variant, for each model."""
    out = {"reference": f"{name}_raw", "models": {}}
    for model, fn in predict.items():
        frame = pd.DataFrame({"observed": omni["dst"].shift(-rt.HORIZON), "persistence": omni["dst"],
                              f"{name}_raw": fn(rt.with_solar_wind(omni, raw))})
        members = {}
        for vname, copies in variants.items():
            members[vname] = ensemble_forecasts(omni, copies, fn).reindex(frame.index)
            frame[f"{name}_{vname}_k{len(copies)}"] = members[vname].mean(axis=1)
            if vname == "a_magnitude" and k_small < len(copies):
                frame[f"{name}_{vname}_k{k_small}"] = members[vname].iloc[:, :k_small].mean(axis=1)
        keep = rt.issue_mask(frame.index, LEAD) & frame.notna().all(axis=1).to_numpy()
        frame = frame[keep]
        assert frame.index.max() < pd.Timestamp(TEST_START)
        reference = f"{name}_raw"
        candidates = [c for c in frame if c not in ("observed", "persistence", reference)]
        scores = score_frame(frame, reference, candidates)
        rows = regime_rows(frame)
        out["models"][model] = {
            "scored_hours": int(len(frame)),
            "summary": summary(scores),
            "band_10_90": {v: band_statistics(frame["observed"], m.reindex(frame.index), rows) for v, m in members.items()},
            "scores": scores,
        }
        print(f"scored {name} / {model}", flush=True)
    return out


def quicklook_variant(k: int, seed: int = 0) -> dict:
    """Variant C: clean OMNI inputs, the newest Dst hour with the issue 30 error, mean over K draws of that error removed."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from compare_models import validation_predictions

    from .augment import newest_hour_error

    hours = pd.date_range(VAL_START, TEST_START, freq="h", inclusive="left")
    observed_error = newest_hour_error(hours, seed)
    base = validation_predictions(dst_error=observed_error)
    frame = base[["observed", "persistence", "xgboost", "gru"]].copy()
    members = {"xgboost": [], "gru": []}
    for i in range(k):
        draw_error = newest_hour_error(hours, seed + 100 + i)
        member = validation_predictions(dst_error=observed_error - draw_error).reindex(frame.index)
        for m in members:
            members[m].append(member[m])
    out = {}
    for m in members:
        f = frame[["observed", "persistence", m]].rename(columns={m: "quicklook_raw"})
        f[f"quicklook_ens_k{k}"] = pd.concat(members[m], axis=1).mean(axis=1)
        f = f.dropna()
        assert f.index.max() < pd.Timestamp(TEST_START)
        out[m] = {"scored_hours": int(len(f)), "summary": summary(score_frame(f, "quicklook_raw", [f"quicklook_ens_k{k}"]))}
        print(f"scored quicklook / {m}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path, default=rt.CACHE)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--k-small", type=int, default=8)
    parser.add_argument("--k-dst", type=int, default=8, help="draws of variant C, 0 to skip it")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--keep", action="store_true", help="do not delete the downloaded files at the end")
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "scripts"))
    from live_forecast import predict_gru, predict_xgb

    started = time.time()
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
    omni_fit = df[(df.index >= FIT_START) & (df.index < VAL_START)]
    ace_fit = rt.delayed(l1_fit, DELAY)
    ace_fit = ace_fit[(ace_fit.index >= FIT_START) & (ace_fit.index < VAL_START)]
    omni = rt.validation_table(df)
    ace_val = rt.delayed(l1_val, DELAY)
    assert omni.index.max() < pd.Timestamp(TEST_START) and ace_val.index.max() < pd.Timestamp(TEST_START)

    pool = fit_error_pool(omni_fit, ace_fit)
    shares = jitter_shares(omni_fit, l1_fit[l1_fit.index >= FIT_START])
    predict = {"xgb": predict_xgb, "gru": lambda t: predict_gru(t).mean(axis=1)}

    jitter_copies, chosen = jitter_draw(l1_val, pool, args.k, shares, args.seed)
    results = {
        "ace": score_copy("ace", omni, ace_val, {"a_magnitude": draw(ace_val, pool, args.k, args.seed),
                                                 "b_jitter": jitter_copies}, predict, args.k_small),
        "omni": score_copy("omni", omni, omni[rt.SOLAR_WIND], {"a_magnitude": draw(omni[rt.SOLAR_WIND], pool, args.k, args.seed)},
                           predict, args.k_small),
    }
    quicklook = quicklook_variant(args.k_dst, args.seed) if args.k_dst else None

    report = {
        "issue": 109,
        "title": "Perturbed input ensemble: production 1 hour models averaged over the real-time solar wind input error",
        "split": f"residual pool and timing shares fitted on {FIT_START} .. 2016-12-31; scored on validation {VAL_START} .. 2020-12-31 only; "
                 "no training; no test year file is named, downloaded or read",
        "command": "python -m oculstorm.input_ensemble" + "".join(f" --{a} {getattr(args, a.replace('-', '_'))}" for a in ("k", "k-small", "k-dst", "seed")),
        "source": {"url": rt.BASE_URL, "files": len(files), "megabytes": round(megabytes, 2), "kept": bool(args.keep),
                   "fit_months": "200101 .. 201612", "validation_months": "201701 .. 202012"},
        "configuration": {
            "models": "models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, loaded by scripts/live_forecast.py",
            "residual_pool": f"OMNI minus real-time ACE delayed {DELAY} hour, all of {RAW_INPUTS} jointly, hours of {FIT_START} .. 2016 "
                             f"in {BLOCK} hour blocks finite in every input; {len(pool['starts']):,} blocks in {len(pool['by_cell'])} cells",
            "cells": f"{BINS} x {BINS} joint train year quantile cells of the real-time bz_gsm and flow_speed; the cell of a block is read "
                     "at its first hour (carried forward from earlier hours if missing), never from a later hour",
            "block_hours": BLOCK, "random_block_phase": True,
            "bounds": "density, temperature, speed and Bt kept at or above 0; missing real-time values stay missing; pressure and "
                      "electric field recomputed as oculstorm/live.py; every other feature from build_features",
            "k": args.k, "k_small": args.k_small, "seed": args.seed,
            "variants": {
                f"a_magnitude_k{args.k_small}": "A: magnitude only, the first K small of the K draws",
                f"a_magnitude_k{args.k}": "A: magnitude only",
                f"b_jitter_k{args.k}": f"B: each copy uses the L1 table delayed by one of {list(JITTER_DELAYS)} hours (drawn with the train year "
                                      "shares), then A; never advanced; ACE copy only",
                f"quicklook_ens_k{args.k_dst}": "C: clean OMNI solar wind, newest Dst hour with the issue 30 error "
                                               "(oculstorm.augment.newest_hour_error seed 0); the forecast is the mean over K draws "
                                               "(seeds 100 ..) of that error model subtracted from the newest hour; persistence stays the quick-look value",
            },
            "timing_shares": {"method": f"share of train year {BLOCK} hour blocks in which each L1 delay gives the lowest Bz MSE against OMNI",
                              "shares": {f"delay{d}h": s for d, s in shares.items()}, "delays_drawn": chosen},
            "omni_copy": "the same variant A perturbation added to the clean OMNI validation inputs (cells from the OMNI values), "
                         "as a cost check; live the option would act only on real-time inputs",
            "scored_hours": f"issue hours with {LEAD} hours of validation history in front of the first window, finite in every column",
            "main_phase": "storm hours (target Dst <= -50 nT) where the target is below the Dst of the issue hour",
        },
        "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired", "block_hours": 168, "resamples": 2000, "seed": 0,
                      "intervals": "95%; differences are each ensemble mean minus the raw forecast of the same copy and model"},
        "copies": results,
        "quicklook_dst": quicklook,
    }
    report["seconds"] = round(time.time() - started)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    for copy, r in {**results, **({"quicklook": {"models": quicklook}} if quicklook else {})}.items():
        for model, s in r["models"].items():
            print(f"\n{copy} / {model}")
            for regime, row in s["summary"].items():
                print(f"  {regime} ({row['n_hours']:,} h): " + "  ".join(f"{m} {v:.3f}/{row['skill'][m]:.3f}" for m, v in row["rmse"].items()))
                for m in row["rmse"]:
                    if m in row:
                        print(f"    {m}: MSE {row[m]['mse_change_percent']:+.2f}% {row[m]['ci95']}")
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
