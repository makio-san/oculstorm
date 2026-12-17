"""Perturbed input ensemble scaled by the hourly DSCOVR and ACE disagreement (issue 160).

Usage: python -m oculstorm.disagreement_ensemble [--out reports/experiments/160-disagreement-scaled-ensemble.json]
                                                 [--k 32] [--seeds 0 1] [--keep]
Reads : data/kaggle/omni2_hourly.parquet, the production models (as scripts/live_forecast.py loads them),
        the SWPC monthly ACE files for 2001 to 2020 and the NCEI DSCOVR one minute files for 2017 to 2020
        (streamed day by day and deleted; the ACE files are deleted at the end unless --keep)
Writes: the JSON report, nothing else

Off by default: nothing in the live forecast or the training scripts calls this module. The issue 109
ensemble draws the input error from a fixed train year pool; here each drawn residual block is
multiplied by a factor s(t) that follows the disagreement d(t) of the two real-time monitors
(trailing 3 hour RMS of the hourly Bz and By difference, oculstorm.input_ensemble.disagreement).

Variants, each with the same residual blocks as the issue 109 baseline of the same copy and seed:
- A, B: issue 109, s = 1 (B adds the timing jitter).
- D (and DJ with the jitter): s = clip(d / d50, 0.5, 3), s = 1 where d is missing; d50 is the median d
  of the validation hours (an input statistic, no Dst is read).
- DB (and DBJ with the jitter): one factor per disagreement tercile from the grid FACTORS, chosen by the
  dressed Gaussian log score of Dst (both models summed) on 2017 to 2018 and applied to 2019 to 2020, then
  the other way round. The log score of a factor is read from an ensemble with that factor on every hour.
- S: no ensemble, Dst(t) + alpha * (raw forecast - Dst(t)), alpha = 1 in the lowest tercile and where d is
  missing, one least squares alpha per higher tercile, cross fitted the same way, per model.
Issue hours next to the boundary of the two halves are not scored, so no scored hour reads an input
scaled with factors fitted on its own half. No model is trained and nothing from 2021 onwards is read.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import input_ensemble as ie
from . import realtime_inputs as rt
from .data import ROOT, TEST_START, VAL_START, load_hourly
from .features import N_LAGS
from .sequences import WINDOW

OUT = ROOT / "reports" / "experiments" / "160-disagreement-scaled-ensemble.json"
SPLIT = "2019-01-01"  # the two validation halves of the cross fit
FACTORS = (0.5, 1.0, 2.0, 3.0)  # grid of the tercile factors of DB; 1 is the issue 109 draw
CLIP = (0.5, 3.0)
TERCILES = ("low", "mid", "high")
GAP = max(WINDOW, N_LAGS) + ie.LEAD  # issue hours after SPLIT that are not scored (their inputs reach back)
DRESS_FLOOR = 1.0  # nT^2, the least extra variance of the dressed Gaussian


def tercile_of(d: pd.Series, edges) -> np.ndarray:
    """0, 1, 2 for the low, mid and high tercile of `edges`, -1 where d is missing."""
    v = d.to_numpy(dtype=float)
    return np.where(np.isfinite(v), np.searchsorted(np.asarray(edges), v), -1)


def edges_of(d: pd.Series) -> list:
    return [float(x) for x in np.nanquantile(d.to_numpy(dtype=float), [1 / 3, 2 / 3])]


def halves(index: pd.DatetimeIndex) -> dict:
    """Boolean rows of the two halves; the hours just before and after SPLIT belong to neither."""
    split = pd.Timestamp(SPLIT)
    first = index < split - pd.Timedelta(hours=1)
    second = index >= split + pd.Timedelta(hours=GAP)
    return {"2017-2018": np.asarray(first), "2019-2020": np.asarray(second)}


def log_score(y, mean, var, fit_rows) -> tuple[np.ndarray, float]:
    """Per hour Gaussian log density of y with the ensemble mean and variance dressed by a constant c.

    c = max(mean((y - mean)^2 - var), DRESS_FLOOR) over `fit_rows`, so the score rewards a spread that
    follows the error rather than a wide band everywhere.
    """
    c = max(float(np.nanmean(((y - mean) ** 2 - var)[fit_rows])), DRESS_FLOOR)
    total = var + c
    return -0.5 * (np.log(2 * np.pi * total) + (y - mean) ** 2 / total), c


def fit_factors(y: np.ndarray, stats: dict, terc: np.ndarray, fit_rows: np.ndarray) -> tuple[dict, dict]:
    """Factor per tercile with the highest log score (summed over models) on `fit_rows`."""
    scores = {}
    for f, by_model in stats.items():
        per_hour = sum(log_score(y, m, v, fit_rows)[0] for m, v in by_model.values())
        scores[f] = {t: float(np.nanmean(per_hour[fit_rows & (terc == i)])) for i, t in enumerate(TERCILES)}
    chosen = {t: max(FACTORS, key=lambda f: scores[f][t]) for t in TERCILES}
    return chosen, {str(f): {t: round(v, 4) for t, v in s.items()} for f, s in scores.items()}


def fit_alpha(y, persistence, raw, terc, fit_rows) -> dict:
    """Least squares shrink factor of the forecast change per mid and high tercile; 1 in the low tercile."""
    out = {"low": 1.0}
    change, target = raw - persistence, y - persistence
    for i, t in enumerate(TERCILES[1:], start=1):
        rows = fit_rows & (terc == i) & np.isfinite(change) & np.isfinite(target)
        out[t] = float((change[rows] * target[rows]).sum() / (change[rows] ** 2).sum())
    return out


def input_error(copy: pd.DataFrame, omni: pd.DataFrame, window: int = 3) -> pd.Series:
    """Trailing RMS of the copy minus OMNI Bz and By, the same form as the disagreement."""
    return ie.disagreement(copy, omni, window)


def correlation(d: pd.Series, error: pd.Series, terc: np.ndarray) -> dict:
    both = d.notna() & error.notna()
    out = {"n_hours": int(both.sum()),
           "pearson": round(float(np.corrcoef(d[both], error[both])[0, 1]), 4),
           "spearman": round(float(d[both].rank().corr(error[both].rank())), 4)}
    out["mean_input_error_nT_by_tercile"] = {t: round(float(error[(terc == i) & both.to_numpy()].mean()), 3) for i, t in enumerate(TERCILES)}
    out["mean_disagreement_nT_by_tercile"] = {t: round(float(d[(terc == i) & both.to_numpy()].mean()), 3) for i, t in enumerate(TERCILES)}
    return out


def tercile_rows(frame_index, terc_series: pd.Series) -> dict:
    t = terc_series.reindex(frame_index).to_numpy()
    rows = {f"{name} disagreement": t == i for i, name in enumerate(TERCILES)}
    rows["disagreement missing"] = t == -1
    return rows


def run_copy(name: str, omni: pd.DataFrame, raw: pd.DataFrame, l1: pd.DataFrame, d: pd.Series, pool: dict,
             shares: dict, predict: dict, k: int, seed: int) -> dict:
    """Every variant on one input copy and one draw seed, for both models."""
    started = time.time()
    index = omni.index
    d = d.reindex(index)
    d50 = float(np.nanmedian(d))
    s_d = np.clip(d.to_numpy() / d50, *CLIP)
    edges = edges_of(d)
    terc = pd.Series(tercile_of(d, edges), index=index)
    target = omni["dst"].shift(-rt.HORIZON)
    persistence = omni["dst"]

    def members(copies):
        return {m: ie.ensemble_forecasts(omni, copies, fn).reindex(index) for m, fn in predict.items()}

    def stats(ms):
        return {m: (x.mean(axis=1).to_numpy(), x.var(axis=1).to_numpy()) for m, x in ms.items()}

    ens = {"a": members(ie.draw(raw, pool, k, seed)),
           "d": members(ie.draw(raw, pool, k, seed, scale=s_d))}
    jit, chosen_delays = ie.jitter_draw(l1, pool, k, shares, seed)
    ens["b"] = members(jit)
    ens["dj"] = members(ie.jitter_draw(l1, pool, k, shares, seed, scale=s_d)[0])
    print(f"{name} seed {seed}: A, B, D, DJ done ({time.time() - started:.0f} s)", flush=True)

    # DB: grid of constant factors, scored by tercile on each half, then the cross fitted draw.
    y = target.to_numpy()
    valid = rt.issue_mask(index, ie.LEAD) & np.isfinite(y)
    grid = {1.0: stats(ens["a"])}
    for f in FACTORS:
        if f != 1.0:
            grid[f] = stats(members(ie.draw(raw, pool, k, seed, scale=np.full(len(index), f))))
    print(f"{name} seed {seed}: factor grid done ({time.time() - started:.0f} s)", flush=True)
    part = halves(index)
    fits, s_db = {}, np.ones(len(index))
    for fit_half, score_half in (("2017-2018", "2019-2020"), ("2019-2020", "2017-2018")):
        fit_rows = part[fit_half] & valid
        fit_terc = tercile_of(d, edges_of(d[fit_rows]))
        chosen, scores = fit_factors(y, grid, fit_terc, fit_rows)
        apply = np.asarray(index >= pd.Timestamp(SPLIT)) if score_half == "2019-2020" else np.asarray(index < pd.Timestamp(SPLIT))
        for i, t in enumerate(TERCILES):
            s_db[apply & (fit_terc == i)] = chosen[t]
        fits[f"fit {fit_half}, applied to {score_half}"] = {"tercile_edges_nT": [round(e, 3) for e in edges_of(d[fit_rows])],
                                                             "factors": chosen, "log_score_by_factor": scores}
    del grid
    ens["db"] = members(ie.draw(raw, pool, k, seed, scale=s_db))
    ens["dbj"] = members(ie.jitter_draw(l1, pool, k, shares, seed, scale=s_db)[0])
    print(f"{name} seed {seed}: DB, DBJ done ({time.time() - started:.0f} s)", flush=True)

    out = {"d50_nT": round(d50, 3), "tercile_edges_nT": [round(e, 3) for e in edges],
           "db_fits": fits, "delays_drawn": chosen_delays, "models": {}}
    for model, fn in predict.items():
        frame = pd.DataFrame({"observed": target, "persistence": persistence, "raw": fn(rt.with_solar_wind(omni, raw)).reindex(index)})
        for v in ("a", "b", "d", "dj", "db", "dbj"):
            frame[v] = ens[v][model].mean(axis=1)
        # S: cross fitted alpha per tercile on the raw forecast of this model.
        s_frame = np.full(len(index), np.nan)
        alphas = {}
        for fit_half, score_half in (("2017-2018", "2019-2020"), ("2019-2020", "2017-2018")):
            fit_rows = part[fit_half] & valid
            fit_terc = tercile_of(d, edges_of(d[fit_rows]))
            alpha = fit_alpha(y, persistence.to_numpy(), frame["raw"].to_numpy(), fit_terc, fit_rows)
            alphas[f"fit {fit_half}, applied to {score_half}"] = {t: round(a, 4) for t, a in alpha.items()}
            a_hour = np.select([fit_terc == i for i in range(3)], [alpha[t] for t in TERCILES], 1.0)
            rows = part[score_half]
            s_frame[rows] = persistence.to_numpy()[rows] + a_hour[rows] * (frame["raw"].to_numpy()[rows] - persistence.to_numpy()[rows])
        frame["s"] = s_frame
        keep = valid & (part["2017-2018"] | part["2019-2020"]) & frame.notna().all(axis=1).to_numpy()
        frame = frame[keep]
        assert frame.index.max() < pd.Timestamp(TEST_START)
        regimes = ie.regime_rows(frame)
        terc_rows = tercile_rows(frame.index, terc)
        band_rows = {**regimes, **terc_rows}
        out["models"][model] = {
            "scored_hours": int(len(frame)),
            "against_raw": ie.summary(ie.score_frame(frame, "raw", ["a", "b", "d", "dj", "db", "dbj", "s"])),
            "against_109_a": ie.summary(ie.score_frame(frame, "a", ["d", "db", "s"])),
            "against_109_b": ie.summary(ie.score_frame(frame, "b", ["dj", "dbj"])),
            "against_raw_by_tercile": {
                t: ie.summary(rt.score(frame, "raw", ["a", "b", "d", "db", "s"], rows))
                for t, rows in terc_rows.items() if rows.any()},
            "band_10_90": {v: ie.band_statistics(frame["observed"], ens[v][model].reindex(frame.index), band_rows)
                           for v in ("a", "b", "d", "dj", "db", "dbj")},
            "s_alpha": alphas,
        }
        print(f"{name} seed {seed}: scored {model} ({time.time() - started:.0f} s)", flush=True)
    out["seconds"] = round(time.time() - started)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path, default=rt.CACHE)
    parser.add_argument("--dscovr-cache", type=Path, default=rt.DSCOVR_CACHE)
    parser.add_argument("--workers", type=int, default=rt.WORKERS)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--keep", action="store_true", help="keep the downloaded ACE files and the DSCOVR hourly table")
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "scripts"))
    from live_forecast import predict_gru, predict_xgb

    started = time.time()
    try:
        fit_files = rt.download(args.cache, years="train")
        l1_fit = rt.load_ace(args.cache, years="train")
        ace, dscovr, source = rt.load_monitors(SimpleNamespace(cache=args.cache, dscovr_cache=args.dscovr_cache,
                                                               workers=args.workers, keep=True))
        source["ace_train"] = {"files": len(fit_files), "megabytes": round(sum(p.stat().st_size for p in fit_files) / 1e6, 2),
                               "months": "200101 .. 201612"}
    finally:
        if not args.keep:
            shutil.rmtree(args.cache, ignore_errors=True)
            shutil.rmtree(args.dscovr_cache, ignore_errors=True)
    source["kept"] = bool(args.keep)
    download_seconds = round(time.time() - started)
    print(f"monitors loaded ({download_seconds} s)", flush=True)

    df = load_hourly()
    omni_fit = df[(df.index >= ie.FIT_START) & (df.index < VAL_START)]
    ace_fit = rt.delayed(l1_fit, ie.DELAY)
    ace_fit = ace_fit[(ace_fit.index >= ie.FIT_START) & (ace_fit.index < VAL_START)]
    omni = rt.validation_table(df)
    pool = ie.fit_error_pool(omni_fit, ace_fit)
    shares = ie.jitter_shares(omni_fit, l1_fit[l1_fit.index >= ie.FIT_START])
    predict = {"xgb": predict_xgb, "gru": lambda t: predict_gru(t).mean(axis=1)}

    ace = ace.reindex(omni.index)
    dscovr = dscovr.reindex(omni.index)
    merged, used = rt.merge_primary(dscovr, ace)
    d = ie.disagreement(rt.delayed(dscovr, ie.DELAY), rt.delayed(ace, ie.DELAY))  # on the issue hour axis
    assert omni.index.max() < pd.Timestamp(TEST_START) and d.index.max() < pd.Timestamp(TEST_START)
    copies = {"dscovr_ace": (rt.delayed(merged, ie.DELAY), merged), "ace": (rt.delayed(ace, ie.DELAY), ace)}

    terc = pd.Series(tercile_of(d, edges_of(d)), index=d.index)
    diagnostics = {"hours_with_disagreement": int(d.notna().sum()), "share_of_hours": round(float(d.notna().mean()), 4),
                   "quantiles_nT": {q: round(float(d.quantile(float(q))), 3) for q in ("0.1", "0.25", "0.5", "0.75", "0.9", "0.99")},
                   "input_error_against_omni": {c: correlation(d, input_error(raw, omni), terc.to_numpy()) for c, (raw, _) in copies.items()}}

    results = {c: {} for c in copies}
    for seed in args.seeds:
        for c, (raw, l1) in copies.items():
            results[c][f"seed{seed}"] = run_copy(c, omni, raw, l1, d, pool, shares, predict, args.k, seed)

    report = {
        "issue": 160,
        "title": "Perturbed input ensemble scaled by the hourly DSCOVR and ACE disagreement",
        "split": f"residual pool and timing shares fitted on {ie.FIT_START} .. 2016-12-31; DB factors and S alphas cross fitted "
                 f"on validation halves 2017-2018 and 2019-2020; scored on validation {VAL_START} .. 2020-12-31 only; no training; "
                 "no test year file is named, downloaded or read",
        "command": f"python -m oculstorm.disagreement_ensemble --k {args.k} --seeds {' '.join(map(str, args.seeds))}",
        "source": source,
        "configuration": {
            "models": "models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, loaded by scripts/live_forecast.py",
            "copies": {"dscovr_ace": "issue 90: DSCOVR first, ACE real-time fallback per block, delayed 1 hour; second monitor ACE",
                       "ace": "issue 31: ACE real-time, delayed 1 hour; second monitor DSCOVR"},
            "disagreement": "oculstorm.input_ensemble.disagreement of DSCOVR and ACE, both delayed 1 hour: per hour the mean squared "
                            "difference of bz_gsm and by_gsm, RMS over the trailing 3 hours, missing when both monitors do not report "
                            "in the hour; the same series is used for both copies",
            "residual_pool": "issue 109: OMNI minus real-time ACE, train years 2001 .. 2016, 6 hour blocks, 10 x 10 Bz and speed cells",
            "scale": "each residual block multiplied by s at its first hour; with the same seed every variant draws the same blocks",
            "variants": {
                "a": "issue 109 A, s = 1", "b": "issue 109 B, s = 1 with the timing jitter",
                "d": f"s = clip(d / d50, {CLIP[0]}, {CLIP[1]}), s = 1 where d is missing", "dj": "D with the timing jitter",
                "db": f"s = one factor per disagreement tercile from {list(FACTORS)}, chosen by the dressed Gaussian log score "
                      "(ensemble mean, member variance plus a constant fitted on the same half, floor 1 nT^2) summed over both models "
                      "on one half, applied to the other half; s = 1 where d is missing; the score of a factor in a tercile is read "
                      "from an ensemble with that factor on every hour",
                "dbj": "DB with the timing jitter",
                "s": "no ensemble: Dst(t) + alpha * (raw forecast - Dst(t)), alpha = 1 in the low tercile and where d is missing, "
                     "one least squares alpha per mid and high tercile and model, cross fitted on the halves",
            },
            "k": args.k, "seeds": args.seeds, "tercile_edges": "for scoring and the band by tercile: validation wide terciles of d; "
                                                              "for DB and S: terciles of the fitting half",
            "scored_hours": f"issue hours with {ie.LEAD} hours of history in front of the first window, finite in every column, without "
                            f"the hour before {SPLIT} and the {GAP} hours from {SPLIT} on",
            "main_phase": "storm hours (target Dst <= -50 nT) where the target is below the Dst of the issue hour",
        },
        "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired", "block_hours": 168, "resamples": 2000, "seed": 0,
                      "intervals": "95%; against_raw: each variant minus the raw forecast of the same copy and model; against_109_a "
                                   "and against_109_b: the variant minus the issue 109 A or B ensemble of the same copy, seed and model"},
        "disagreement": diagnostics,
        "copies": results,
        "download_and_read_seconds": download_seconds,
    }
    report["seconds"] = round(time.time() - started)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    for c, by_seed in results.items():
        for seed, r in by_seed.items():
            for model, s in r["models"].items():
                print(f"\n{c} / {seed} / {model}")
                for ref in ("against_raw", "against_109_a", "against_109_b"):
                    for regime, row in s[ref].items():
                        changes = "  ".join(f"{m} {row[m]['mse_change_percent']:+.2f}% {row[m]['ci95']}" for m in row["rmse"] if m in row)
                        print(f"  {ref} {regime}: {changes}")
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
