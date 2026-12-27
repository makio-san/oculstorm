"""Bootstrap confidence intervals for the test RMSE of each model and the differences between them.

Usage: python scripts/compare_models.py [--horizon H] [--storm-weight K]
       python scripts/compare_models.py --ensemble [--out PATH]
       python scripts/compare_models.py --shrink [--shrink-bins size|sign] [--out PATH]
       python scripts/compare_models.py --bias-correct [--out PATH]
       python scripts/compare_models.py --anchor-correct [--gate quiet [--ground-cache DIR]] [--out PATH]
       python scripts/compare_models.py --live-replay-anchor [--out PATH]
       python scripts/compare_models.py --symh-trend [--out PATH]
       python scripts/compare_models.py --monitor-position [--out PATH]
       python scripts/compare_models.py --sw-end [--out PATH]
       python scripts/compare_models.py --hp30-driver [--no-realtime-copy] [--out PATH]
       python scripts/compare_models.py --ground-anchor [--ground-variant V] [--ground-cache DIR] [--out PATH]
       python scripts/compare_models.py --kyoto-anchor [--ground-cache DIR] [--out PATH]
       python scripts/compare_models.py --dst-version provisional [--kyoto-cache DIR] [--out PATH]
       python scripts/compare_models.py --feature-stack [--out PATH]
Reads : reports/xgb_test_predictions{_Hh}.parquet, reports/gru_test_predictions{_Hh}.parquet
        and, with --storm-weight, the {_swK} versions of both
Writes: reports/comparison{_Hh}.json

With --ensemble (experiment, validation only) it instead loads the production 1 hour models,
predicts the validation years 2017 to 2020 from a table cut before 2021, fits GRU plus XGBoost
weights on one half, scores them on the other (both ways round) and writes --out.

With --shrink (experiment, validation only, issue 32) it multiplies the predicted change of the
same production models by a factor alpha in causally quiet conditions, cross-fits alpha on the
two halves of validation and scores it against alpha 1, on clean inputs and on a copy whose
newest Dst hour carries a real-time like error. With --shrink-bins sign (issue 206) the factor is
fitted per sign of the predicted change (alpha_down, alpha_up, and a variant with a flat bin).

With --bias-correct (experiment, validation only, issue 60) it subtracts a decaying average of
the settled errors of the same production models from their forecasts, cross-fits the weight on
the two halves of validation and scores it on clean and quick-look like perturbed copies.

With --anchor-correct (experiment, validation only, issue 59) the newest Dst hour fed to the same
production models is corrected by the error predicted from the known revision of the previous
hour (oculstorm.anchor), on clean validation and on copies whose newest hour carries simulated
quick-look errors; persistence stays the uncorrected quick-look value. With --gate quiet (issue 157)
the issue 127 cleaned ground rebuild and the issue 59 B blend replace the newest hour only in the
hours of the causal quiet condition of issue 32 (oculstorm.shrink.quiet_condition), and the raw or
the issue 59 A corrected quick-look hour is kept elsewhere; USGS ground data is downloaded as for
--ground-anchor.

With --live-replay-anchor (experiment, issue 131) it measures on validation 2017 to 2020 only how
much the same production forecasts move per nT of the newest Dst hour (the pass-through b). Only if
the pre-registered gate passes (quiet median of b in [0.8, 1.2] for both families) it replays the
issue 59 correction on the archived live log (origin/live-archive forecasts.csv) as
F(T) - b * e_hat(T - 1) and scores it like agents/bin/live_score.py. The live forecast is not changed.

With --symh-trend (experiment, validation only, issue 120) it downloads the 5 minute SYM-H of
1995 to 2020 once (oculstorm.symh, deleted afterwards), checks its hour convention against OMNI
dst, fits the production XGBoost configuration with and without the end of hour SYM-H features
for the seeds 0, 1 and 2 (validation predictions only, the test years are never predicted), and
compares each seed, the seed means and the candidate seed 0 against models/xgb_dst_1h.ubj with
the paired block bootstrap of oculstorm.metrics.paired_comparison.
With --sw-end (experiment, validation only, issue 190) it downloads the same 5 minute files once
(oculstorm.sw_end, deleted afterwards), checks the hour convention of the 5 minute Bz against OMNI2
bz_gsm, fits the production XGBoost configuration without and with the end of hour solar wind
drivers, and both again on top of the end of hour SYM-H, for the seeds 0, 1 and 2 on a table cut
before 2021, and compares them per regime and on main phase hours with the paired block bootstrap.
With --monitor-position (experiment, validation only, issue 135) it does the same with the upstream
and off Sun-Earth line distance of the L1 monitor (oculstorm.monitor_position, from the same 5 minute
files), scores every regime by distance bucket and on ACE IMF hours only, and scores the same fitted
models on the issue 31 real-time ACE validation copy with ACE's own archived position.
With --hp30-driver (experiment, validation only, issue 136) it streams the GFZ Hp30 series up to
2020 (oculstorm.hp30, cached in data/hp30 and deleted afterwards) and fits the production XGBoost
configuration with and without the Hp30 features of the half hours up to t:30 (variant A), and
with --sw-noise-aug 1 --sw-noise-copies 2 with and without them (variant B), seeds 0, 1 and 2,
validation predictions only. Each is scored on clean validation and, unless --no-realtime-copy,
on the issue 31 copy with archived real-time ACE solar wind delayed 1 hour (downloaded into
data/ace_rt and deleted), against the production configuration with the paired block bootstrap.
With --ground-anchor (experiment, validation only, issue 119) the newest Dst hour of the same
copies is instead rebuilt as the settled previous hour plus the hourly change of the USGS ground
magnetometers (oculstorm.ground_dst), downloaded for the validation years into --ground-cache (by
default a scratch directory under data/raw/ that is deleted at the end). The input gate of the issue
is applied to the chosen ground variant before any model is scored.
With --kyoto-anchor (experiment, validation only, issue 140) the newest Dst hour of the issue 30
copy is rebuilt from the Kyoto station set (KAK, HON, SJG and, for the offline bound, HER) of the
INTERMAGNET GIN service with the Kyoto mean cosine normalisation and the scale fixed at 1, and the
production models fed it are compared with the same models fed the uncorrected copy.
With --dst-version provisional (experiment, validation only, issue 211) every Dst value of 2017 to
2020, inputs and target, is replaced by the Kyoto provisional Dst of the CCMC iSWA HAPI server
(oculstorm.kyoto_versions), and the production models, persistence and the merged level remedies
are scored on that copy, on the clean copy and on the copy plus the issue 30 newest hour error.
With --feature-stack (experiment, validation only, issue 207) the predicted change of the same
production models is scaled by a weight w = clip(a . m, 0, 1.2) that is linear in meta features
known at the issue time (oculstorm.stacking), cross-fitted on the two halves of validation and
compared with the models, the issue 32 shrink and the issue 7 ensemble, on clean validation, on
the issue 30 copy and fitted on the copy but scored on clean.

Test hours are resampled in one week blocks, because errors an hour apart are not independent.
Every model is scored on the same resamples, so a difference is significant when its 95%
interval does not contain zero.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from oculstorm.features import HORIZON, HORIZONS, suffix, weight_tag  # noqa: E402
from oculstorm.metrics import REGIMES, block_bootstrap_rmse, rmse  # noqa: E402

REPORTS = ROOT / "reports"
XGB, GRU = "xgboost (solar wind + Dst)", "gru (mean of 3 seeds)"


def load(h: int, peak: float) -> pd.DataFrame:
    """Observed Dst and every forecast, on the test hours all of them cover."""
    tag = suffix(h) + weight_tag(peak)
    xgb = pd.read_parquet(REPORTS / f"xgb_test_predictions{tag}.parquet")
    gru = pd.read_parquet(REPORTS / f"gru_test_predictions{tag}.parquet")
    name = "" if peak == 1 else " weighted"
    frame = pd.DataFrame({"observed": gru["dst_observed"], "persistence": gru["persistence"],
                          f"xgboost{name}": xgb[XGB], f"gru{name}": gru[GRU]})
    return frame.dropna()


def interval(values: np.ndarray) -> list[float]:
    return [round(float(v), 3) for v in np.nanpercentile(values, [2.5, 97.5])]


def newest_hour_features(X: pd.DataFrame, dst: pd.Series, error: pd.Series) -> pd.DataFrame:
    """Copy of the features where only the newest Dst hour of every row carries `error`.

    Row t sees Dst(t) + error(t) and the clean Dst of every earlier hour, as a real-time
    forecast sees an unsettled newest value. The lags 1 and older, the drivers and the target
    are untouched.
    """
    e = error.reindex(X.index).to_numpy(dtype=float)
    out = X.copy()
    newest = dst.reindex(X.index).to_numpy(dtype=float) + e
    out["dst_lag0"] = newest
    for name in ("dst_diff1", "dst_diff3"):
        out[name] = X[name].to_numpy(dtype=float) + e
    earlier = dst.shift(1).rolling(23, min_periods=1).min().reindex(X.index).to_numpy(dtype=float)
    out["dst_min24"] = np.fmin(earlier, newest)
    hours = dst.rolling(24, min_periods=1).count().reindex(X.index).to_numpy(dtype=float)
    out["dst_mean24"] = X["dst_mean24"].to_numpy(dtype=float) + e / hours
    return out.astype("float32")


def validation_predictions(dst_error: pd.Series | None = None, dst_offset: pd.Series | None = None,
                           extra: tuple[str, ...] = ()) -> pd.DataFrame:
    """Production 1 hour GRU (mean of the seeds) and XGBoost forecasts on the validation hours.

    The table is cut before TEST_START first, so no test hour is used, not even as a target.
    With `dst_error` (nT, indexed by hour) the newest Dst hour of every forecast carries that
    error: both models see it, dst_lag0 and persistence include it, the target stays clean.
    With `dst_offset` (nT, indexed by hour, 0 where missing) every Dst value of the table is
    moved by it first, inputs and target alike, like a drifting quick-look baseline.
    `extra` names further XGBoost features to return as the model saw them (issue 207).
    """
    import xgboost as xgb

    from oculstorm.data import TEST_START, load_hourly, split
    from oculstorm.features import build_features
    from oculstorm.gru import DstGRU
    from oculstorm.sequences import build_windows

    models = ROOT / "models"
    df = load_hourly()
    df = df[df.index < TEST_START]
    if dst_offset is not None:
        df = df.copy()
        df["dst"] = df["dst"] + dst_offset.reindex(df.index).fillna(0.0).to_numpy(dtype=float)

    booster = xgb.XGBRegressor(n_jobs=1)
    booster.load_model(models / "xgb_dst_1h.ubj")
    X, _ = build_features(df)
    names = booster.get_booster().feature_names
    if dst_error is not None:
        known = {f"dst_lag{lag}" for lag in range(24)} | {"dst_diff1", "dst_diff3", "dst_min24", "dst_mean24"}
        other = [c for c in names if ("dst" in c or "om" in c.split("_")) and c not in known]
        assert not other, f"Dst features the newest hour error does not cover: {other}"
        X = newest_hour_features(X, df["dst"], dst_error)
    X = split(X[names + [c for c in ("dst_min24", "vbs_mean3") if c not in names]])[1]
    quiet_inputs = X[["dst_min24", "vbs_mean3", *extra]]
    X = X[names]
    xgb_pred = pd.Series(X["dst_lag0"].to_numpy() + booster.predict(X), index=X.index)

    # torch and xgboost each bundle their own OpenMP runtime: as in scripts/live_forecast.py,
    # xgboost runs first and torch is imported after it, with one thread, or macOS crashes.
    import torch

    torch.set_num_threads(1)
    stats = json.loads((models / "gru_channels.json").read_text())
    windows, meta = build_windows(df, stats)
    meta = split(meta)[1]
    rows = meta["row"].to_numpy()
    shift = None
    if dst_error is not None:
        assert list(stats["mean"])[0] == "dst" and not any("dst_star" in c for c in stats["mean"])
        shift = (dst_error.reindex(meta.index).to_numpy(dtype=float) / stats["std"]["dst"]).astype("float32")

    def batch(i: int):
        """Windows of samples i .. i + 4096, the newest hour of the Dst channel shifted by the error."""
        part = np.ascontiguousarray(windows[rows[i : i + 4096]])
        if shift is not None:
            part[:, -1, 0] += shift[i : i + 4096]
        return torch.from_numpy(part)

    deltas = []
    for path in sorted(models.glob("gru_dst_1h_seed*.pt")):
        checkpoint = torch.load(path, weights_only=True)
        model = DstGRU(windows.shape[2], checkpoint["hidden"])
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        with torch.no_grad():
            parts = [model(batch(i)).numpy() for i in range(0, len(rows), 4096)]
        deltas.append(np.concatenate(parts) * checkpoint["scale"])
    lag0 = meta["dst_lag0"] if dst_error is None else meta["dst_lag0"] + dst_error.reindex(meta.index)
    gru_pred = pd.Series(lag0.to_numpy() + np.mean(deltas, axis=0), index=meta.index)

    frame = pd.DataFrame({"observed": meta["dst_target"], "dst_lag0": lag0,
                          "persistence": lag0, "gru": gru_pred, "xgboost": xgb_pred}).dropna()
    # Inputs of the causal quiet condition of --shrink; vbs_mean3 is missing in solar wind gaps.
    frame = frame.join(quiet_inputs)
    assert frame.index.max() < pd.Timestamp(TEST_START)
    return frame


def score(frame: pd.DataFrame, models: list[str], reference: str = "gru", extra: dict | None = None) -> dict:
    """RMSE per regime with block bootstrap intervals, and each model's paired difference to `reference`.

    `extra` adds subsets that are not defined by the observed Dst: name to boolean mask.
    """
    y = frame["observed"].to_numpy()
    out = {}
    masks = {regime: mask_fn(y) for regime, mask_fn in REGIMES.items()} | (extra or {})
    for regime, mask in masks.items():
        if not mask.any():
            out[regime] = {"n_hours": 0}  # e.g. no intense hours in 2019 to 2020
            continue
        boot = block_bootstrap_rmse(y, {m: frame[m] for m in models}, mask)
        col = {m: j for j, m in enumerate(models)}
        value ={m: rmse(y[mask], frame[m].to_numpy()[mask]) for m in models}
        result = {"n_hours": int(mask.sum()), "rmse": {}, "differences": {}}
        for m in models:
            result["rmse"][m] = {"value": round(value[m], 4), "ci95": interval(boot[:, col[m]])}
        for m in models:
            if m in (reference, "persistence"):
                continue
            diff = boot[:, col[m]] - boot[:, col[reference]]
            ratio = 100 * (boot[:, col[m]] ** 2 / boot[:, col[reference]] ** 2 - 1)
            low, high = interval(diff)
            result["differences"][f"{m} minus {reference}"] = {
                "rmse_value": round(value[m] - value[reference], 4),
                "rmse_ci95": [low, high],
                "mse_change_percent": round(100 * (value[m] ** 2 / value[reference] ** 2 - 1), 2),
                "mse_change_percent_ci95": [round(float(v), 2) for v in np.nanpercentile(ratio, [2.5, 97.5])],
                "significant": bool(low > 0 or high < 0),
                "share_first_better": round(float(np.nanmean(diff < 0)), 3),
            }
        out[regime] = result
    return out


def ensemble_experiment(out_path: Path) -> None:
    """Validation only: fit GRU plus XGBoost weights on one half of 2017 to 2020, score on the other."""
    from oculstorm.ensemble import BANDS, GRID, MIN_BAND_HOURS, band_of, combine, fit_band_weights, fit_weight

    started = time.time()
    frame = validation_predictions()
    halves = {"2017-2018": frame[frame.index < "2019-01-01"], "2019-2020": frame[frame.index >= "2019-01-01"]}
    models = ["persistence", "gru", "xgboost", "mean 50/50", "global weight", "band weights"]
    folds, held_out = {}, []
    for fit_name, score_name in [("2017-2018", "2019-2020"), ("2019-2020", "2017-2018")]:
        fit, held = halves[fit_name], halves[score_name].copy()
        w = fit_weight(fit["observed"], fit["gru"], fit["xgboost"])
        bands = fit_band_weights(fit["observed"], fit["gru"], fit["xgboost"], fit["dst_lag0"])
        held["mean 50/50"] = combine(held["gru"], held["xgboost"], 0.5)
        held["global weight"] = combine(held["gru"], held["xgboost"], w)
        held["band weights"] = combine(held["gru"], held["xgboost"], bands, held["dst_lag0"])
        held_out.append(held)
        band_hours = {b: int(n) for b, n in pd.Series(band_of(fit["dst_lag0"])).value_counts().items()}
        folds[f"fit {fit_name}, score {score_name}"] = {
            "gru_weight_global": w, "gru_weight_by_band": bands, "fit_hours_by_band": band_hours,
            "n_hours_scored": len(held), "scores": score(held, models),
        }
    pooled = pd.concat(held_out).sort_index()

    report = {
        "issue": 7,
        "experiment": "GRU plus XGBoost ensemble, pred = w * gru + (1 - w) * xgb",
        "horizon_hours": 1,
        "models": "production models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, not retrained",
        "data": f"validation {frame.index.min()} .. {frame.index.max()}, table cut before 2021-01-01, test years not used",
        "weight_grid": [float(g) for g in GRID],
        "bands": list(BANDS),
        "min_band_hours": MIN_BAND_HOURS,
        "scoring_regimes": "by the observed target Dst, as in oculstorm.metrics.REGIMES",
        "bootstrap": {"block_hours": 168, "resamples": 2000, "seed": 0},
        "folds": folds,
        "pooled_out_of_sample": {"n_hours": len(pooled), "scores": score(pooled, models)},
    }
    report["promising_bar"] = ("retrain policy on the pooled out of sample hours: overall MSE at least 2% lower, or storm MSE "
                               "at least 3% lower with overall at most 1% higher, intervals excluding zero")
    report["promising"] = {}
    pooled_scores = report["pooled_out_of_sample"]["scores"]
    for m in ["mean 50/50", "global weight", "band weights"]:
        d_all = pooled_scores["all"]["differences"][f"{m} minus gru"]
        d_storm = pooled_scores["storm (Dst <= -50)"]["differences"][f"{m} minus gru"]
        overall = d_all["mse_change_percent"] <= -2 and d_all["rmse_ci95"][1] < 0
        storm = d_storm["mse_change_percent"] <= -3 and d_storm["rmse_ci95"][1] < 0 and d_all["mse_change_percent"] <= 1
        report["promising"][m] = bool(overall or storm)
    report["seconds"] = round(time.time() - started)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    for name, block in [*folds.items(), ("pooled out of sample", report["pooled_out_of_sample"])]:
        print(f"\n{name}  global {block.get('gru_weight_global', '-')}  bands {block.get('gru_weight_by_band', '-')}")
        for regime, result in block["scores"].items():
            if not result["n_hours"]:
                print(f"  {regime}: no hours")
                continue
            print(f"  {regime} ({result['n_hours']:,} h): " + "  ".join(f"{m} {r['value']:.3f}" for m, r in result["rmse"].items()))
            for d, v in result["differences"].items():
                print(f"    {d:<28} MSE {v['mse_change_percent']:+6.2f}% {v['mse_change_percent_ci95']}  "
                      f"RMSE {v['rmse_value']:+.3f} {v['rmse_ci95']}")


def shrink_experiment(out_path: Path) -> None:
    """Validation only: cross-fit a shrink factor for the predicted change in quiet conditions."""
    from oculstorm.data import TEST_START, VAL_START
    from oculstorm.metrics import skill
    from oculstorm.shrink import (BINS, CHANGE_EDGE, ERROR_COEFFICIENT, ERROR_MEAN, ERROR_SD, MIN_FIT_HOURS, QUIET_DST,
                                  QUIET_MIN24, QUIET_VBS, ar1_error, fit_alpha, fit_bin_alphas, least_squares_alpha, quiet_condition,
                                  shrink)

    started = time.time()
    seed = 32
    hours = pd.date_range(VAL_START, TEST_START, freq="h", inclusive="left")
    error = pd.Series(ar1_error(len(hours), seed), index=hours)
    inputs = {"clean": None, "perturbed newest Dst hour": error}
    families = ["gru", "xgboost"]
    quiet_name = "causal quiet condition (the shrunk hours)"
    results = {}
    for input_name, dst_error in inputs.items():
        frame = validation_predictions(dst_error)
        frame["quiet"] = quiet_condition(frame["dst_lag0"], frame["dst_min24"], frame["vbs_mean3"])
        halves = {"2017-2018": frame[frame.index < "2019-01-01"], "2019-2020": frame[frame.index >= "2019-01-01"]}
        folds, held_out = {}, []
        for fit_name, score_name in [("2017-2018", "2019-2020"), ("2019-2020", "2017-2018")]:
            fit, held = halves[fit_name], halves[score_name].copy()
            fold = {"fit_hours_quiet": int(fit["quiet"].sum()), "n_hours_scored": len(held), "alpha": {}, "alpha_not_clipped": {},
                    "alpha_by_bin": {}}
            for m in families:
                change = fit[m] - fit["dst_lag0"]
                alpha = fit_alpha(fit["observed"], fit["dst_lag0"], change, fit["quiet"])
                bins = fit_bin_alphas(fit["observed"], fit["dst_lag0"], change, fit["quiet"])
                held_change = held[m] - held["dst_lag0"]
                held[f"{m} shrunk"] = shrink(held["dst_lag0"], held_change, alpha, held["quiet"])
                held[f"{m} shrunk 2 bins"] = shrink(held["dst_lag0"], held_change, bins, held["quiet"])
                fold["alpha"][m] = round(alpha, 4)
                fold["alpha_not_clipped"][m] = round(least_squares_alpha(fit["observed"], fit["dst_lag0"], change, fit["quiet"]), 4)
                fold["alpha_by_bin"][m] = {b: round(a, 4) for b, a in bins.items()}
            held_out.append(held)
            folds[f"fit {fit_name}, score {score_name}"] = fold
        pooled = pd.concat(held_out).sort_index()
        assert pooled.index.max() < pd.Timestamp(TEST_START) and len(pooled) == len(frame)

        y, quiet = pooled["observed"].to_numpy(), pooled["quiet"].to_numpy()
        block = {"n_hours": len(pooled), "n_hours_quiet_condition": int(quiet.sum()), "folds": folds,
                 "predicted_change_sd": {}, "scores": {}, "skill_vs_persistence": {}, "promising": {}}
        for m in families:
            variants = [m, f"{m} shrunk", f"{m} shrunk 2 bins"]
            block["predicted_change_sd"][m] = {
                subset: {v: round(float(np.std((pooled[v] - pooled["dst_lag0"]).to_numpy()[mask])), 4) for v in variants}
                for subset, mask in [("all", np.ones(len(pooled), dtype=bool)), (quiet_name, quiet)]
            }
            scores = score(pooled, ["persistence", *variants], reference=m, extra={quiet_name: quiet})
            block["scores"][m] = scores
            block["skill_vs_persistence"][m] = {
                regime: {v: round(skill(y[mask], pooled[v].to_numpy()[mask], pooled["persistence"].to_numpy()[mask]), 4) for v in variants}
                for regime, mask in [*((r, f(y)) for r, f in REGIMES.items()), (quiet_name, quiet)] if mask.any()
            }
            for v in variants[1:]:
                d_all = scores["all"]["differences"][f"{v} minus {m}"]
                d_storm = scores["storm (Dst <= -50)"]["differences"][f"{v} minus {m}"]
                overall = d_all["mse_change_percent"] <= -2 and d_all["rmse_ci95"][1] < 0
                storm = d_storm["mse_change_percent"] <= -3 and d_storm["rmse_ci95"][1] < 0 and d_all["mse_change_percent"] <= 1
                block["promising"][v] = bool(overall or storm)
        results[input_name] = block

    report = {
        "issue": 32,
        "experiment": "shrink the predicted change in quiet conditions: forecast = Dst(t) + alpha * change",
        "horizon_hours": 1,
        "models": "production models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, not retrained",
        "data": f"validation {hours[0]} .. {hours[-1]}, table cut before {TEST_START}, test years not used",
        "quiet_condition": f"dst_lag0 > {QUIET_DST:g} and dst_min24 > {QUIET_MIN24:g} and vbs_mean3 < {QUIET_VBS:g}, from the inputs as "
                           "the model saw them at t; a missing vbs_mean3 (solar wind gap) is not quiet; alpha = 1 outside it",
        "alpha": f"least squares on the quiet condition hours of the fitting half, clipped to [0, 1]; 1 with fewer than {MIN_FIT_HOURS} hours",
        "bins": {"edge_nt": CHANGE_EDGE, "names": list(BINS), "by": "absolute predicted change"},
        "cross_fit": "fit 2017 to 2018 and score 2019 to 2020, then the reverse; scores are on the pooled out of fold hours",
        "inputs": {
            "clean": "validation as it is",
            "perturbed newest Dst hour": f"Dst(t) + e(t) as the newest hour of every forecast, e an AR(1) series with mean {ERROR_MEAN:g} nT, "
                                         f"standard deviation {ERROR_SD:g} nT, coefficient {ERROR_COEFFICIENT:g}, seed {seed}; earlier hours and "
                                         "the target are clean; the forecast and persistence start from the perturbed value",
            "not_run": "perturbed solar wind: the issue 24 code is not on main",
        },
        "scoring_regimes": "by the observed target Dst, as in oculstorm.metrics.REGIMES, plus the causal quiet condition",
        "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired against alpha 1 of the same model",
                      "block_hours": 168, "resamples": 2000, "seed": 0},
        "promising_bar": "retrain policy on the pooled out of fold hours: overall MSE at least 2% lower, or storm MSE at least 3% lower "
                         "with overall at most 1% higher, intervals excluding zero",
        "results": results,
    }
    report["seconds"] = round(time.time() - started)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    for input_name, block in results.items():
        print(f"\n== {input_name}: {block['n_hours']:,} hours, {block['n_hours_quiet_condition']:,} in the quiet condition")
        for name, fold in block["folds"].items():
            print(f"  {name}: alpha {fold['alpha']}  not clipped {fold['alpha_not_clipped']}  by bin {fold['alpha_by_bin']}")
        for m in families:
            print(f"  sd of the predicted change: {block['predicted_change_sd'][m]}")
            for regime, result in block["scores"][m].items():
                if not result["n_hours"]:
                    continue
                print(f"  {regime} ({result['n_hours']:,} h): " + "  ".join(f"{k} {r['value']:.3f}" for k, r in result["rmse"].items()))
                for d, v in result["differences"].items():
                    print(f"    {d:<36} MSE {v['mse_change_percent']:+6.2f}% {v['mse_change_percent_ci95']}  "
                          f"RMSE {v['rmse_value']:+.4f} {v['rmse_ci95']}")


def sign_shrink_experiment(out_path: Path) -> None:
    """Validation only (issue 206): cross-fit one shrink factor per sign of the predicted change in the quiet gate."""
    from oculstorm.data import TEST_START, VAL_START
    from oculstorm.metrics import skill
    from oculstorm.shrink import (ERROR_COEFFICIENT, ERROR_MEAN, ERROR_SD, FLAT_EDGE, MIN_FIT_HOURS, QUIET_DST, QUIET_MIN24,
                                  QUIET_VBS, ar1_error, fit_alpha, fit_sign_alphas, quiet_condition, shrink, sign_bin)

    started = time.time()
    seed = 32  # the same issue 30 like copy as issue 32
    hours = pd.date_range(VAL_START, TEST_START, freq="h", inclusive="left")
    error = pd.Series(ar1_error(len(hours), seed), index=hours)
    inputs = {"clean": None, "perturbed newest Dst hour": error}
    families = ["gru", "xgboost"]
    quiet_name = "causal quiet condition (the shrunk hours)"
    results = {}
    for input_name, dst_error in inputs.items():
        frame = validation_predictions(dst_error)
        frame["quiet"] = quiet_condition(frame["dst_lag0"], frame["dst_min24"], frame["vbs_mean3"])
        halves = {"2017-2018": frame[frame.index < "2019-01-01"], "2019-2020": frame[frame.index >= "2019-01-01"]}
        folds, held_out = {}, []
        for fit_name, score_name in [("2017-2018", "2019-2020"), ("2019-2020", "2017-2018")]:
            fit, held = halves[fit_name], halves[score_name].copy()
            fold = {"fit_hours_quiet": int(fit["quiet"].sum()), "n_hours_scored": len(held), "alpha_single": {}, "alpha_s1": {},
                    "alpha_s2": {}}
            for m in families:
                change = fit[m] - fit["dst_lag0"]
                single = fit_alpha(fit["observed"], fit["dst_lag0"], change, fit["quiet"])
                s1 = fit_sign_alphas(fit["observed"], fit["dst_lag0"], change, fit["quiet"])
                s2 = fit_sign_alphas(fit["observed"], fit["dst_lag0"], change, fit["quiet"], flat=True)
                held_change = held[m] - held["dst_lag0"]
                held[f"{m} single alpha"] = shrink(held["dst_lag0"], held_change, single, held["quiet"])
                held[f"{m} S1"] = shrink(held["dst_lag0"], held_change, s1, held["quiet"])
                held[f"{m} S2"] = shrink(held["dst_lag0"], held_change, s2, held["quiet"])
                fold["alpha_single"][m] = round(single, 4)
                fold["alpha_s1"][m] = {b: round(a, 4) for b, a in s1.items()}
                fold["alpha_s2"][m] = {b: round(a, 4) for b, a in s2.items()}
            held_out.append(held)
            folds[f"fit {fit_name}, score {score_name}"] = fold
        pooled = pd.concat(held_out).sort_index()
        assert pooled.index.max() < pd.Timestamp(TEST_START) and len(pooled) == len(frame)

        y, quiet = pooled["observed"].to_numpy(), pooled["quiet"].to_numpy()
        block = {"n_hours": len(pooled), "n_hours_quiet_condition": int(quiet.sum()), "folds": folds, "gated_hours_by_sign": {},
                 "scores_vs_production": {}, "scores_vs_single_alpha": {}, "skill_vs_persistence": {}, "promising": {}}
        for m in families:
            change = (pooled[m] - pooled["dst_lag0"]).to_numpy()
            by_sign = {}
            for name, bins in [("S1", sign_bin(change)), ("S2", sign_bin(change, flat=True))]:
                by_sign[name] = {}
                for b in sorted(set(bins)):
                    sel = quiet & (bins == b)
                    by_sign[name][b] = {
                        "hours": int(sel.sum()), "share": round(float(sel.sum() / quiet.sum()), 4),
                        "mean_observed_change": round(float(np.mean(y[sel] - pooled["dst_lag0"].to_numpy()[sel])), 3),
                        "mse": {v: round(float(np.mean((y[sel] - pooled[v].to_numpy()[sel]) ** 2)), 3)
                                for v in ["persistence", m, f"{m} single alpha", f"{m} {name}"]},
                    }
            block["gated_hours_by_sign"][m] = by_sign
            variants = [m, f"{m} single alpha", f"{m} S1", f"{m} S2"]
            scores = score(pooled, ["persistence", *variants], reference=m, extra={quiet_name: quiet})
            block["scores_vs_production"][m] = scores
            block["scores_vs_single_alpha"][m] = score(pooled, [f"{m} single alpha", f"{m} S1", f"{m} S2"],
                                                       reference=f"{m} single alpha", extra={quiet_name: quiet})
            block["skill_vs_persistence"][m] = {
                regime: {v: round(skill(y[mask], pooled[v].to_numpy()[mask], pooled["persistence"].to_numpy()[mask]), 4) for v in variants}
                for regime, mask in [*((r, f(y)) for r, f in REGIMES.items()), (quiet_name, quiet)] if mask.any()
            }
            for v in variants[1:]:
                d_all = scores["all"]["differences"][f"{v} minus {m}"]
                d_storm = scores["storm (Dst <= -50)"]["differences"][f"{v} minus {m}"]
                overall = d_all["mse_change_percent"] <= -2 and d_all["rmse_ci95"][1] < 0
                storm = d_storm["mse_change_percent"] <= -3 and d_storm["rmse_ci95"][1] < 0 and d_all["mse_change_percent"] <= 1
                block["promising"][v] = bool(overall or storm)
        results[input_name] = block

    report = {
        "issue": 206,
        "experiment": "sign dependent shrink of the predicted change in the quiet gate: forecast = Dst(t) + alpha_sign * change",
        "horizon_hours": 1,
        "models": "production models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, not retrained",
        "data": f"validation {hours[0]} .. {hours[-1]}, table cut before {TEST_START}, test years not used",
        "quiet_condition": f"dst_lag0 > {QUIET_DST:g} and dst_min24 > {QUIET_MIN24:g} and vbs_mean3 < {QUIET_VBS:g}, from the inputs as "
                           "the model saw them at t (on the copy from the perturbed newest hour); alpha = 1 outside it",
        "variants": {
            "single alpha": "issue 32: one alpha in the quiet gate",
            "S1": "alpha_down for predicted change < 0, alpha_up for change >= 0, in the quiet gate",
            "S2": f"S1 with a third bin flat for |change| <= {FLAT_EDGE:g} nT",
        },
        "sign_source": "forecast minus dst_lag0 at t, as the model saw dst_lag0; never the target",
        "alpha": f"least squares on the gated hours of each bin of the fitting half, clipped to [0, 1]; 1 with fewer than {MIN_FIT_HOURS} hours",
        "cross_fit": "fit 2017 to 2018 and score 2019 to 2020, then the reverse; scores are on the pooled out of fold hours",
        "inputs": {
            "clean": "validation as it is",
            "perturbed newest Dst hour": f"issue 30 copy: Dst(t) + e(t) as the newest hour of every forecast, e an AR(1) series with mean "
                                         f"{ERROR_MEAN:g} nT, standard deviation {ERROR_SD:g} nT, coefficient {ERROR_COEFFICIENT:g}, seed {seed}; "
                                         "earlier hours and the target are clean",
            "not_run": "issue 124 live statistics copy: its generator (oculstorm.augment.live_newest_error) is not on main",
        },
        "scoring_regimes": "by the observed target Dst, as in oculstorm.metrics.REGIMES, plus the causal quiet condition",
        "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired against production (alpha 1) and against the single alpha",
                      "block_hours": 168, "resamples": 2000, "seed": 0},
        "promising_bar": "retrain policy on the pooled out of fold hours against production: overall MSE at least 2% lower, or storm "
                         "MSE at least 3% lower with overall at most 1% higher, intervals excluding zero",
        "results": results,
    }
    report["seconds"] = round(time.time() - started)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    for input_name, block in results.items():
        print(f"\n== {input_name}: {block['n_hours']:,} hours, {block['n_hours_quiet_condition']:,} in the quiet condition")
        for name, fold in block["folds"].items():
            print(f"  {name}: single {fold['alpha_single']}  S1 {fold['alpha_s1']}  S2 {fold['alpha_s2']}")
        for m in families:
            print(f"  {m} gated hours by sign: {block['gated_hours_by_sign'][m]}")
            for key in ("scores_vs_production", "scores_vs_single_alpha"):
                for regime, result in block[key][m].items():
                    if not result["n_hours"]:
                        continue
                    print(f"  [{key}] {regime} ({result['n_hours']:,} h): " + "  ".join(f"{k} {r['value']:.3f}" for k, r in result["rmse"].items()))
                    for d, v in result["differences"].items():
                        print(f"    {d:<40} MSE {v['mse_change_percent']:+6.2f}% {v['mse_change_percent_ci95']}  "
                              f"RMSE {v['rmse_value']:+.4f} {v['rmse_ci95']}")
        print(f"  promising {block['promising']}")


def bias_experiment(out_path: Path) -> None:
    """Validation only (issue 60): cross-fit the weight of a decaying average bias correction."""
    from oculstorm.augment import block_offsets, newest_hour_error
    from oculstorm.bias import BLOCK_HOURS, DELAY, GATE_MIN24, WEIGHTS, correct, onset_hours, storm_gate
    from oculstorm.data import TEST_START, VAL_START
    from oculstorm.metrics import skill

    started = time.time()
    seed = 12345
    hours = pd.date_range(VAL_START, TEST_START, freq="h", inclusive="left")
    newest = newest_hour_error(hours, seed)
    offset = pd.Series(block_offsets(hours, seed), index=hours)
    inputs = {
        "clean": {},
        "newest hour error (issue 30 copy)": {"dst_error": newest},
        "weekly baseline offset (issue 23 copy)": {"dst_offset": offset},
        "offset plus newest hour error": {"dst_error": newest, "dst_offset": offset},
    }
    variants = {
        "A single": {},
        "B 6 h UT blocks": {"blocks": BLOCK_HOURS},
        "C gated": {"gate": True},
    }
    families = ["gru", "xgboost"]
    onset_name = "first 6 h after Dst falls to -50"
    halves = [("2017-2018", lambda f: f.index < "2019-01-01"), ("2019-2020", lambda f: f.index >= "2019-01-01")]

    def corrected(frame: pd.DataFrame, m: str, w: float, kw: dict) -> pd.Series:
        kw = dict(kw)
        if kw.pop("gate", False):
            kw["gate"] = storm_gate(frame["dst_min24"])
        return correct(frame[m], frame["observed"], w, **kw)

    def mse(y, f) -> float:
        return float(np.mean((np.asarray(y) - np.asarray(f)) ** 2))

    results = {}
    for input_name, kw_in in inputs.items():
        frame = validation_predictions(**kw_in)
        assert frame.index.max() < pd.Timestamp(TEST_START)
        y = frame["observed"]
        out_of_fold = frame[["observed", "persistence", *families]].copy()
        fixed, chosen = {}, {}
        for m in families:
            for v, kw in variants.items():
                name = f"{m} {v}"
                # The filter runs causally over all of validation for every w; w only picks the column.
                runs = {w: corrected(frame, m, w, kw) for w in WEIGHTS}
                fixed[name] = {f"w={w:g}": {"mse_change_percent": round(100 * (mse(y, runs[w]) / mse(y, frame[m]) - 1), 2)}
                               for w in WEIGHTS}
                pick = {}
                column = pd.Series(np.nan, index=frame.index)
                for (fit_name, fit_mask), (score_name, score_mask) in [(halves[0], halves[1]), (halves[1], halves[0])]:
                    fit_rows, score_rows = fit_mask(frame), score_mask(frame)
                    w = min(WEIGHTS, key=lambda w: mse(y[fit_rows], runs[w][fit_rows]))
                    pick[f"fit {fit_name}, score {score_name}"] = w
                    column[score_rows] = runs[w][score_rows]
                out_of_fold[name] = column
                chosen[name] = pick
        assert out_of_fold.notna().all().all()

        onset = onset_hours(y)
        extra = {onset_name: onset}
        masks = {r: f(y.to_numpy()) for r, f in REGIMES.items()} | extra
        block = {"n_hours": len(frame), "n_hours_onset": int(onset.sum()), "w_chosen": chosen,
                 "mse_change_percent_fixed_w_all_validation": fixed, "scores": {}, "mean_error": {},
                 "skill_vs_persistence": {}, "promising": {}}
        for m in families:
            names = [m, *(f"{m} {v}" for v in variants)]
            scores = score(out_of_fold, ["persistence", *names], reference=m, extra=extra)
            block["scores"][m] = scores
            block["mean_error"][m] = {
                r: {n: round(float(np.mean(out_of_fold[n].to_numpy()[k] - y.to_numpy()[k])), 4) for n in ["persistence", *names]}
                for r, k in masks.items() if k.any()
            }
            block["skill_vs_persistence"][m] = {
                r: {n: round(skill(y.to_numpy()[k], out_of_fold[n].to_numpy()[k], out_of_fold["persistence"].to_numpy()[k]), 4)
                    for n in names}
                for r, k in masks.items() if k.any()
            }
            for n in names[1:]:
                d_all = scores["all"]["differences"][f"{n} minus {m}"]
                d_storm = scores["storm (Dst <= -50)"]["differences"][f"{n} minus {m}"]
                overall = d_all["mse_change_percent"] <= -2 and d_all["rmse_ci95"][1] < 0
                storm = d_storm["mse_change_percent"] <= -3 and d_storm["rmse_ci95"][1] < 0 and d_all["mse_change_percent"] <= 1
                block["promising"][n] = bool(overall or storm)
        results[input_name] = block

    report = {
        "issue": 60,
        "experiment": "decaying average bias correction: F(t) - b(t - delay), b(s) = (1 - w) b(s-1) + w (F(s) - O(s))",
        "horizon_hours": 1,
        "models": "production models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, not retrained",
        "data": f"validation {hours[0]} .. {hours[-1]}, table cut before {TEST_START}, test years not used",
        "delay_rows": DELAY,
        "causality": "b used at issue hour t holds the errors of rows up to t-2, whose targets (up to t-1) have settled; "
                     "the target t of row t-1 (the unsettled newest hour) is not used",
        "variants": {
            "A single": "one estimate for all hours",
            "B 6 h UT blocks": f"one estimate per {BLOCK_HOURS} hour UT block of the issue hour, updated and applied only in its block",
            "C gated": f"single estimate, neither updated nor applied on rows with dst_min24 <= {GATE_MIN24:g} nT as seen at t",
        },
        "weights": list(WEIGHTS),
        "cross_fit": "w with the lowest overall MSE on 2017 to 2018 scores 2019 to 2020, and the reverse; the filter itself runs "
                     "causally over all validation hours; scores are on the pooled out of fold hours",
        "inputs": {
            "clean": "validation as it is",
            "newest hour error (issue 30 copy)": f"oculstorm.augment.newest_hour_error seed {seed} (AR(1), mean -3, sd 4, lag 1 0.6 nT) on "
                                                 "the newest Dst hour of every row; earlier hours and the target clean",
            "weekly baseline offset (issue 23 copy)": f"oculstorm.augment.block_offsets seed {seed}: one Uniform(-25, 10) nT offset per 168 h "
                                                      "block counted from 2017-01-01, added to every validation Dst value, inputs and target; "
                                                      "all rows scored, also those whose window crosses a block edge",
            "offset plus newest hour error": "both of the above",
            "not_run": "issue 31 archived real-time ACE inputs (needs the SWPC download)",
        },
        "scoring_regimes": "by the observed target Dst, as in oculstorm.metrics.REGIMES, plus the first 6 target hours of every fall to "
                           "-50 nT after at least 24 hours above it",
        "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired against the uncorrected model",
                      "block_hours": 168, "resamples": 2000, "seed": 0},
        "promising_bar": "retrain policy on the pooled out of fold hours: overall MSE at least 2% lower, or storm MSE at least 3% lower "
                         "with overall at most 1% higher, intervals excluding zero",
        "results": results,
    }
    report["seconds"] = round(time.time() - started)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    for input_name, block in results.items():
        print(f"\n== {input_name}: {block['n_hours']:,} hours, {block['n_hours_onset']} onset hours")
        print(f"  w chosen: {block['w_chosen']}")
        for m in families:
            for regime, result in block["scores"][m].items():
                if not result["n_hours"]:
                    continue
                print(f"  {regime} ({result['n_hours']:,} h): " + "  ".join(f"{k} {r['value']:.3f}" for k, r in result["rmse"].items()))
                for d, v in result["differences"].items():
                    print(f"    {d:<32} MSE {v['mse_change_percent']:+6.2f}% {v['mse_change_percent_ci95']}")
            print(f"  mean error all: {block['mean_error'][m]['all']}")


def ut_mean_profile(index: pd.DatetimeIndex, low: float = -8.0) -> np.ndarray:
    """Mean of the newest hour error by UT hour: `low` nT at 05 to 06 UT, 0 at 17 to 01 UT, linear in between."""
    knots_hour = [1, 5, 6, 17, 25]  # 25 is 01 UT of the next day
    knots_value = [0.0, low, low, 0.0, 0.0]
    hour = index.hour.to_numpy(dtype=float)
    hour = np.where(hour < 1, hour + 24, hour)
    return np.interp(hour, knots_hour, knots_value)


def anchor_experiment(out_path: Path) -> None:
    """Validation only: correct the unsettled newest Dst hour by the error predicted from past revisions."""
    from oculstorm.anchor import MIN_HOURS, WINDOW, blend, blend_weight, revision_correction
    from oculstorm.augment import NEWEST_ERROR, newest_hour_error
    from oculstorm.data import TEST_START, VAL_START, load_hourly
    from oculstorm.metrics import skill

    started = time.time()
    seed = 12345  # the issue 30 validation copy
    hours = pd.date_range(VAL_START, TEST_START, freq="h", inclusive="left")
    settled = load_hourly()["dst"].reindex(hours).astype(float)
    copies = {
        "clean": pd.Series(0.0, index=hours),
        "issue 30 copy": newest_hour_error(hours, seed),
        "mismatch coefficient 0.3": newest_hour_error(hours, seed, coef=0.3),
        "mismatch coefficient 0.8": newest_hour_error(hours, seed, coef=0.8),
        "mismatch UT dependent mean": newest_hour_error(hours, seed, mean=0.0) + ut_mean_profile(hours),
    }
    families = ["gru", "xgboost"]
    halves = [("2017-2018", hours < "2019-01-01"), ("2019-2020", hours >= "2019-01-01")]
    production = validation_predictions()
    results = {}
    for copy_name, error in copies.items():
        assert error.index.equals(hours)
        raw = validation_predictions(error) if copy_name != "clean" else production
        est = revision_correction(error)  # the revision of hour s is its error, known once s has settled
        corrected_error = error - est["e_hat"]
        corr = validation_predictions(corrected_error)
        if copy_name == "clean":
            # e_hat is exactly 0, so the corrected input is the production input; the zero error path only
            # differs by float32 rounding of the GRU (below 1e-4 nT), so production is used as it is.
            assert (est["e_hat"] == 0).all()
            for m in families:
                assert np.allclose(corr[m].to_numpy(), production[m].to_numpy(), rtol=0, atol=1e-4)
            corr = production

        # Variant B: blend toward the forecast of hour t issued at t-1 (variant A run), k cross-fitted.
        corrected_input = settled + corrected_error
        blends, ks = {}, {}
        for m in families:
            previous = corr[m].reindex(hours).shift(1)  # F(t | t-1), the forecast row t-1 issued
            k_of_hour = pd.Series(np.nan, index=hours)
            ks[m] = {}
            for (fit_name, fit_mask), (score_name, score_mask) in [(halves[0], halves[1]), (halves[1], halves[0])]:
                k = blend_weight(settled[fit_mask], corrected_input[fit_mask], previous[fit_mask])
                k_of_hour[score_mask] = k
                ks[m][f"fit {fit_name}, score {score_name}"] = round(k, 4)
            blended = pd.Series(blend(corrected_input, previous, k_of_hour.to_numpy()), index=hours)
            blends[m] = validation_predictions(blended - settled)[m]

        frame = pd.DataFrame({"observed": raw["observed"], "persistence": raw["persistence"]})
        for m in families:
            frame[m] = raw[m]
            frame[f"{m} corrected"] = corr[m]
            frame[f"{m} corrected blend"] = blends[m]
            frame[f"{m} oracle"] = production[m]  # e_hat = e: the input is the settled Dst(t)
        frame = frame.dropna()
        assert frame.index.max() < pd.Timestamp(TEST_START)

        y = frame["observed"].to_numpy()
        valid = est.index >= hours[MIN_HOURS]
        lag1 = float(pd.Series(error.to_numpy()).autocorr(1)) if error.std() > 0 else 0.0
        block = {
            "n_hours": len(frame),
            "error_realised": {"mean": round(float(error.mean()), 3), "sd": round(float(error.std()), 3), "lag1": round(lag1, 3)},
            "estimate_realised": {
                "m_mean": round(float(est["m"][valid].mean()), 3), "m_sd": round(float(est["m"][valid].std()), 3),
                "rho_mean": round(float(est["rho"][valid].mean()), 3), "rho_sd": round(float(est["rho"][valid].std()), 3),
                "rmse_newest_input_raw": round(float(np.sqrt(np.mean(error**2))), 3),
                "rmse_newest_input_corrected": round(float(np.sqrt(np.mean(corrected_error**2))), 3),
            },
            "blend_k": ks,
            "scores": {}, "scores_vs_persistence": {}, "skill_vs_persistence": {}, "oracle_gain_recovered": {}, "meets_policy_bar": {},
        }
        for m in families:
            variants = [m, f"{m} corrected", f"{m} corrected blend", f"{m} oracle"]
            scores = score(frame, ["persistence", *variants], reference=m)
            block["scores"][m] = scores
            block["scores_vs_persistence"][m] = score(frame, ["persistence", *variants], reference="persistence")
            block["skill_vs_persistence"][m] = {}
            block["oracle_gain_recovered"][m] = {}
            for regime, mask_fn in REGIMES.items():
                mask = mask_fn(y)
                if not mask.any():
                    continue
                block["skill_vs_persistence"][m][regime] = {
                    v: round(skill(y[mask], frame[v].to_numpy()[mask], frame["persistence"].to_numpy()[mask]), 4) for v in variants}
                mse = {v: float(np.mean((y[mask] - frame[v].to_numpy()[mask]) ** 2)) for v in variants}
                ceiling = mse[m] - mse[f"{m} oracle"]
                block["oracle_gain_recovered"][m][regime] = {
                    v: (round((mse[m] - mse[v]) / ceiling, 3) if abs(ceiling) > 1e-9 else None) for v in variants[1:3]}
            for v in variants[1:3]:
                d_all = scores["all"]["differences"][f"{v} minus {m}"]
                d_storm = scores["storm (Dst <= -50)"]["differences"][f"{v} minus {m}"]
                overall = d_all["mse_change_percent"] <= -2 and d_all["rmse_ci95"][1] < 0
                storm = d_storm["mse_change_percent"] <= -3 and d_storm["rmse_ci95"][1] < 0 and d_all["mse_change_percent"] <= 1
                block["meets_policy_bar"][v] = bool(overall or storm)
        results[copy_name] = block

    report = {
        "issue": 59,
        "experiment": "revision aware correction of the newest Dst hour: Dst_in(t) = QL(t) - e_hat(t), e_hat(t) = m + rho * (r(t-1) - m)",
        "horizon_hours": 1,
        "models": "production models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, not retrained",
        "data": f"validation {hours[0]} .. {hours[-1]}, table cut before {TEST_START}, test years not used; the last validation "
                "hour has no target in the cut table and is not scored",
        "estimate": f"m = mean and rho = lag 1 autocorrelation (clipped to [0, 1]) of the revisions of the last {WINDOW} hours "
                    f"before t; e_hat = 0 with fewer than {MIN_HOURS} past revisions; the revision of hour t-1 is its full error, "
                    "known at t (it has settled, as in the issue 30 recipe)",
        "variants": {
            "corrected": "Dst_in(t) = QL(t) - e_hat(t) replaces Dst(t) in dst_lag0, dst_diff1, dst_diff3, dst_min24, dst_mean24 "
                         "of XGBoost and in the newest hour of the GRU window",
            "corrected blend": "variant B: Dst_in(t) = (1 - k) * (QL(t) - e_hat(t)) + k * F(t | t-1), F the same family's "
                               "corrected forecast issued at t-1, k least squares against the settled Dst(t) on one half "
                               "of validation, clipped to [0, 1], applied to the other half (both ways round)",
            "oracle": "e_hat = e, the input is the settled Dst(t): the ceiling",
        },
        "inputs": {
            "clean": "validation as it is; e_hat is exactly 0, so the corrected forecasts are the production forecasts (asserted within 1e-4 nT)",
            "issue 30 copy": f"oculstorm.augment.newest_hour_error, seed {seed}, mean {NEWEST_ERROR[0]:g} nT, sd {NEWEST_ERROR[1]:g} "
                             f"nT, coefficient {NEWEST_ERROR[2]:g}",
            "mismatch coefficient 0.3": "same seed, mean and sd, coefficient 0.3",
            "mismatch coefficient 0.8": "same seed, mean and sd, coefficient 0.8",
            "mismatch UT dependent mean": "same seed, sd 4 nT, coefficient 0.6 around a mean of -8 nT at 05 to 06 UT and 0 at "
                                          "17 to 01 UT, linear in between",
        },
        "persistence": "the uncorrected QL(t) of the copy, the live reference",
        "scoring_regimes": "by the clean target Dst(t+1), as in oculstorm.metrics.REGIMES",
        "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired against the uncorrected model on the same copy",
                      "block_hours": 168, "resamples": 2000, "seed": 0},
        "promising_bar": "retrain policy, applied per copy against the uncorrected model: overall MSE at least 2% lower, or storm "
                         "MSE at least 3% lower with overall at most 1% higher, intervals excluding zero",
        "results": results,
    }
    report["seconds"] = round(time.time() - started)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    for copy_name, block in results.items():
        print(f"\n== {copy_name}: {block['n_hours']:,} hours  error {block['error_realised']}  estimate {block['estimate_realised']}  "
              f"k {block['blend_k']}")
        for m in families:
            for regime, result in block["scores"][m].items():
                if not result["n_hours"]:
                    continue
                print(f"  {regime} ({result['n_hours']:,} h): " + "  ".join(f"{k} {r['value']:.4f}" for k, r in result["rmse"].items()))
                for d, v in result["differences"].items():
                    print(f"    {d:<36} MSE {v['mse_change_percent']:+7.2f}% {v['mse_change_percent_ci95']}")
            print(f"  skill {block['skill_vs_persistence'][m]}")
            print(f"  oracle share {block['oracle_gain_recovered'][m]}")
        print(f"  meets bar {block['meets_policy_bar']}")


PASSTHROUGH_STEP = 5.0  # nT added to and taken from the newest Dst hour to measure the pass-through b (issue 131)
PASSTHROUGH_GATE = (0.8, 1.2)  # the quiet median of b must lie here before the live log is replayed
LIVE_LOG_REF = "origin/live-archive"
UT_BLOCKS = {"00-05 UT": (0, 5), "06-11 UT": (6, 11), "12-17 UT": (12, 17), "18-23 UT": (18, 23)}


def anchor_passthrough() -> dict:
    """Validation only: b = (F(+5) - F(-5)) / 10 per hour for the production GRU mean and XGBoost.

    The newest Dst hour of every validation row is moved by +5 and -5 nT exactly as
    newest_hour_features does; b is the forecast change per nT of that hour. Returns, per family,
    the median b over all validation hours (the coefficient used for the replay) and the mean,
    10th, 50th and 90th percentile of b per regime of the clean target.
    """
    from oculstorm.data import TEST_START, VAL_START

    hours = pd.date_range(VAL_START, TEST_START, freq="h", inclusive="left")
    up = validation_predictions(pd.Series(PASSTHROUGH_STEP, index=hours))
    down = validation_predictions(pd.Series(-PASSTHROUGH_STEP, index=hours))
    both = up.index.intersection(down.index)
    up, down = up.loc[both], down.loc[both]
    assert both.max() < pd.Timestamp(TEST_START)
    y = up["observed"].to_numpy()
    out = {"n_hours": len(both), "families": {}}
    for m in ("gru", "xgboost"):
        b = (up[m].to_numpy() - down[m].to_numpy()) / (2 * PASSTHROUGH_STEP)
        regimes = {}
        for regime, mask_fn in REGIMES.items():
            mask = mask_fn(y)
            if mask.any():
                p10, p50, p90 = np.percentile(b[mask], [10, 50, 90])
                regimes[regime] = {"n_hours": int(mask.sum()), "mean": round(float(b[mask].mean()), 4),
                                   "p10": round(float(p10), 4), "median": round(float(p50), 4), "p90": round(float(p90), 4)}
        quiet = float(np.median(b[REGIMES["quiet (Dst > -50)"](y)]))
        out["families"][m] = {"b": round(float(np.median(b)), 4), "by_regime": regimes, "quiet_median": quiet,
                              "quiet_median_in_gate": bool(PASSTHROUGH_GATE[0] <= quiet <= PASSTHROUGH_GATE[1])}
    return out


def load_live_log(ref: str = LIVE_LOG_REF) -> tuple[pd.DataFrame, str]:
    """forecasts.csv of the live archive branch at its current commit, and that commit's SHA."""
    import io
    import subprocess

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True).stdout

    sha = git("rev-parse", ref).strip()
    log = pd.read_csv(io.StringIO(git("show", f"{sha}:forecasts.csv")), parse_dates=["target"], index_col="target",
                      dtype={"issued": str})
    return log, sha


def observed_at_first_use(sha: str, path: str = "forecasts.csv", repo: Path = ROOT) -> pd.Series:
    """observed of every hour s as the live log held it when row s + 2 or the first later row was issued.

    Walks the commits of the log up to `sha`; the first commit that adds a target at or after s + 2
    fixes the value of hour s, so a revision is only built from what the live run could have seen.
    """
    import io
    import subprocess

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout

    commits = git("rev-list", "--reverse", sha, "--", path).split()
    known: dict = {}
    newest = None
    for commit in commits:
        try:
            snap = pd.read_csv(io.StringIO(git("show", f"{commit}:{path}")), parse_dates=["target"], index_col="target")
        except (subprocess.CalledProcessError, pd.errors.EmptyDataError):
            continue
        if snap.empty or (newest is not None and snap.index.max() <= newest):
            continue
        newest = snap.index.max()
        seen = snap["observed"].dropna()
        for hour, value in seen[seen.index <= newest - pd.Timedelta(hours=2)].items():
            known.setdefault(hour, float(value))
    return pd.Series(known, dtype=float).sort_index()


def replay_scores(frame: pd.DataFrame, raw: str, variants: list[str], block: int = 24, n_boot: int = 2000) -> dict:
    """RMSE and skill against the logged persistence, and the paired block bootstrap MSE change of each variant against `raw`.

    `frame` holds only scored rows (observed, persistence and every column present), in time order.
    Blocks are `block` consecutive scored rows.
    """
    from oculstorm.metrics import skill

    y = frame["observed"].to_numpy(dtype=float)
    cols = ["persistence", raw, *variants]
    boot = block_bootstrap_rmse(y, {c: frame[c] for c in cols}, np.ones(len(y), dtype=bool), n_boot=n_boot, block=block)
    j = {c: i for i, c in enumerate(cols)}
    value = {c: rmse(y, frame[c].to_numpy(dtype=float)) for c in cols}
    out = {"hours": len(frame), "rmse": {c: round(value[c], 3) for c in cols},
           "skill": {c: round(skill(y, frame[c].to_numpy(dtype=float), frame["persistence"].to_numpy(dtype=float)), 4) for c in cols[1:]},
           "skill_ci95": {c: interval(1 - boot[:, j[c]] ** 2 / boot[:, j["persistence"]] ** 2) for c in cols[1:]},
           "versus_raw": {}}
    for v in variants:
        ratio = 100 * (boot[:, j[v]] ** 2 / boot[:, j[raw]] ** 2 - 1)
        low, high = (round(float(x), 2) for x in np.nanpercentile(ratio, [2.5, 97.5]))
        out["versus_raw"][v] = {"mse_change_percent": round(100 * (value[v] ** 2 / value[raw] ** 2 - 1), 2),
                                "mse_change_percent_ci95": [low, high], "significant": bool(low > 0 or high < 0),
                                "share_better": round(float(np.nanmean(boot[:, j[v]] < boot[:, j[raw]])), 3)}
    return out


def live_replay_experiment(out_path: Path) -> None:
    """Issue 131: replay the issue 59 newest hour correction (variant A) on the archived live log.

    Step 1 measures the pass-through b of the production models on validation 2017 to 2020 only.
    Step 2, only if the quiet median of b passes the gate for both families, corrects the logged
    forecasts as F(T) - b * e_hat(T - 1) (oculstorm.anchor.replay, merged defaults, nothing fitted on
    the log) and scores raw and corrected GRU and XGBoost against the logged observed and
    persistence on the rows agents/bin/live_score.py scores. The live forecast is not changed.
    If the gate fails the run stops after step 1, as the issue pre-registered. The replay is live log
    evidence, not a validation result, so it carries no retrain policy label.
    """
    from oculstorm.anchor import MIN_HOURS, WINDOW, log_revisions, replay

    started = time.time()
    families = {"gru": "gru", "xgb": "xgboost"}  # log column: validation column
    passthrough = anchor_passthrough()
    report = {
        "issue": 131,
        "experiment": "live log replay of the issue 59 newest hour correction, variant A: F_corr(T) = F(T) - b * e_hat(T - 1)",
        "horizon_hours": 1,
        "models": "production models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, not retrained; the live log "
                  "holds their real-time forecasts",
        "passthrough": {
            "method": f"validation 2017 to 2020 only (table cut before the test years): the newest Dst hour of every row moved by "
                      f"+{PASSTHROUGH_STEP:g} and -{PASSTHROUGH_STEP:g} nT as newest_hour_features does (and the last hour of the "
                      f"GRU window), b = (F(+{PASSTHROUGH_STEP:g}) - F(-{PASSTHROUGH_STEP:g})) / {2 * PASSTHROUGH_STEP:g}; the "
                      "replay uses the median b over all validation hours, one number per family, fixed before the log is read",
            "gate": f"quiet median of b in [{PASSTHROUGH_GATE[0]}, {PASSTHROUGH_GATE[1]}] for both families",
            "regimes": "by the clean target Dst(t+1), as in oculstorm.metrics.REGIMES",
            **passthrough,
        },
    }
    gate = all(f["quiet_median_in_gate"] for f in passthrough["families"].values())
    report["passthrough"]["gate_passed"] = gate
    if not gate:
        missed = [f for f, v in passthrough["families"].items() if not v["quiet_median_in_gate"]]
        report["result"] = (f"stopped at the pass-through gate (quiet median of b outside {list(PASSTHROUGH_GATE)} for "
                            f"{', '.join(missed)}); the live log was not replayed")
    else:
        log, sha = load_live_log()
        b = {col: passthrough["families"][fam]["b"] for col, fam in families.items()}
        known = observed_at_first_use(sha)
        corrected = replay(log, b, settled=known)  # strictly causal: observed as the live run saw it
        latest = replay(log, b)  # as the issue wrote it: observed as the log holds it now
        revisions = log_revisions(log, known)
        hour = pd.Timedelta(hours=1)
        frame = log[["observed", "persistence", "gru", "xgb"]].astype(float).copy()
        newest_error = log_revisions(log).reindex(log.index - hour).to_numpy()  # against observed as logged now
        frame["e_hat"] = corrected["e_hat"]
        for col in families:
            frame[f"{col} corrected"] = corrected[col]
            frame[f"{col} corrected latest observed"] = latest[col]
            frame[f"{col} oracle"] = frame[col] - newest_error  # shift by the full newest hour error: the ceiling
        until = log.index.max()
        windows = {"whole log": log.index >= log.index.min(),
                   "last 14 days": log.index >= until - pd.Timedelta(days=14),
                   "last 7 days": log.index >= until - pd.Timedelta(days=7)}
        windows |= {f"whole log, {name}": (log.index.hour >= lo) & (log.index.hour <= hi) for name, (lo, hi) in UT_BLOCKS.items()}
        scores = {}
        for name, mask in windows.items():
            rows = frame[mask].dropna(subset=["observed", "persistence", "gru", "xgb"])
            block = {"since": rows.index.min().strftime("%Y-%m-%dT%H:%M"), "until": rows.index.max().strftime("%Y-%m-%dT%H:%M")}
            for col in families:
                with_oracle = rows.dropna(subset=[f"{col} oracle"])
                block[col] = replay_scores(rows, col, [f"{col} corrected", f"{col} corrected latest observed"])
                block[f"{col} oracle"] = replay_scores(with_oracle, col, [f"{col} oracle"])
            block["storm_hours"] = int((rows["observed"] <= -50).sum())
            scores[name] = block
        valid = revisions.dropna()
        lag1 = float(valid.autocorr(1)) if len(valid) > 2 else None
        gru_all = scores["whole log"]["gru"]["versus_raw"]["gru corrected"]
        report |= {
            "live_log": {"ref": LIVE_LOG_REF, "commit": sha, "file": "forecasts.csv", "rows": len(log),
                         "since": log.index.min().strftime("%Y-%m-%dT%H:%M"), "until": until.strftime("%Y-%m-%dT%H:%M")},
            "replay": {
                "revisions": "r(s) = persistence of row s + 1 (the quick-look newest hour at issue) minus observed of row s; "
                             "row T uses r(T - 2) and earlier through e_hat(T - 1), so rows T - 1 and earlier only",
                "corrected": "observed of row s as the log held it in the first commit that added a target at or after s + 2 "
                             "(the live run could have seen it): strictly causal, the decision variant",
                "corrected latest observed": "observed of row s as the log holds it now, as the issue wrote it; later revisions "
                                             "of that hour leak in, reported for comparison only",
                "settled_values_known_at_use": int(known.notna().sum()),
                "estimate": f"oculstorm.anchor.revision_correction with its merged defaults: window {WINDOW} h, e_hat = 0 with "
                            f"fewer than {MIN_HOURS} past revisions; nothing fitted on the log",
                "b": b,
                "revisions_realised": {"hours": int(len(valid)), "mean": round(float(valid.mean()), 3),
                                       "sd": round(float(valid.std()), 3), "rmse": round(float(np.sqrt(np.mean(valid ** 2))), 3),
                                       "lag1": None if lag1 is None else round(lag1, 3)},
                "e_hat_realised": {"mean": round(float(frame["e_hat"].mean()), 3), "sd": round(float(frame["e_hat"].std()), 3),
                                   "zero_rows": int((frame["e_hat"] == 0).sum())},
            },
            "scoring": "rows with observed, persistence, gru and xgb, as agents/bin/live_score.py; last N days are target hours "
                       "at or after the newest target minus N days, as live_score.py --days N; skill is "
                       "1 - (RMSE / RMSE persistence)^2 against the logged persistence",
            "oracle": "F(T) minus the full newest hour error, persistence(T) - observed(T - 1) as logged now (b = 1, not a "
                      "method): the ceiling; scored on the rows where observed(T - 1) is in the log",
            "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired, blocks of 24 consecutive scored rows",
                          "block_rows": 24, "resamples": 2000, "seed": 0},
            "scores": scores,
            "result": ("live log evidence only, not a validation result and no retrain policy label: corrected GRU MSE over "
                       f"the whole log {gru_all['mse_change_percent']:+.2f}% against raw, 95% interval "
                       f"{gru_all['mse_change_percent_ci95']}"),
        }
    report["seconds"] = round(time.time() - started)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    for fam, block in passthrough["families"].items():
        print(f"b {fam}: {block['b']}  gate {block['quiet_median_in_gate']}  {block['by_regime']}")
    for name, block in report.get("scores", {}).items():
        print(f"\n== {name} {block['since']} .. {block['until']}")
        for col in families:
            s, o = block[col], block[f"{col} oracle"]
            d = s["versus_raw"][f"{col} corrected"]
            print(f"  {col}: {s['hours']} h RMSE {s['rmse']} skill {s['skill']}  MSE {d['mse_change_percent']:+.2f}% "
                  f"{d['mse_change_percent_ci95']}  oracle RMSE {o['rmse'][f'{col} oracle']}")
    print(f"\nresult: {report['result']}")


SYMH_SEEDS = (0, 1, 2)
SYMH_PERIODS = {"1995..2004": ("1995", "2004"), "2005..2016": ("2005", "2016"), "2017..2020": ("2017", "2020")}


def symh_alignment(frame: pd.DataFrame, dst: pd.Series) -> dict:
    """Correlation of the hourly SYM-H mean at t with OMNI dst at t+lag, levels and first differences."""
    from oculstorm.symh import alignment

    hourly = frame.reindex(dst.index)
    lags = (-2, -1, 0, 1, 2)

    def named(values: dict) -> dict:
        return {f"{lag:+d}" if lag else "0": round(v, 4) for lag, v in values.items()}

    by_period = {}
    for name, (first, last) in SYMH_PERIODS.items():
        part = hourly.loc[first:last]
        values = alignment(part.diff(), dst.loc[first:last].diff())
        by_period[name] = [round(values[lag], 3) for lag in (-1, 0, 1)]
    return {
        "method": "correlation of the hourly SYM-H mean at t (records starting in hour t) with OMNI dst at t+lag, "
                  "1995 .. 2020, levels and first differences (oculstorm.symh.alignment)",
        "levels": named(alignment(hourly, dst, lags)),
        "first_differences": named(alignment(hourly.diff(), dst.diff(), lags)),
        "first_differences_by_period_lag_-1_0_+1": by_period,
    }


def symh_experiment(out_path: Path, seeds=SYMH_SEEDS) -> None:
    """Issue 120 on validation: XGBoost with and without the end of hour SYM-H features."""
    import importlib.util

    import xgboost as xgb

    from oculstorm import symh
    from oculstorm.data import TEST_START, load_hourly, split
    from oculstorm.features import build_features
    from oculstorm.metrics import paired_comparison, persistence

    spec = importlib.util.spec_from_file_location("train_xgb", ROOT / "scripts" / "train_xgb.py")
    train_xgb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_xgb)

    started = time.time()
    df = load_hourly()
    try:
        frame = symh.hourly_features()
    finally:
        symh.clean()
    assert frame.index.max() < pd.Timestamp(TEST_START)
    download_seconds = round(time.time() - started)
    check = symh_alignment(frame, df.loc[df.index < TEST_START, "dst"])
    print("alignment, first differences at lag -2 .. +2:", check["first_differences"])

    X_base, y = build_features(df)
    X_symh, _ = build_features(df, symh=frame)
    X_va, y_va = split(X_base)[1], split(y)[1]
    assert X_va.index.equals(split(X_symh)[1].index)
    truth, reference = y_va.to_numpy(), persistence(X_va)

    preds, runs = {}, {}
    fit_started = time.time()
    for kind, X in (("baseline", X_base), ("symh", X_symh)):
        for s in seeds:
            t0 = time.time()
            model, val_pred, _ = train_xgb.fit(X, y, params=train_xgb.PARAMS | {"random_state": s}, test=False)
            name = f"{kind}_s{s}"
            preds[name] = val_pred
            runs[name] = {"trees": train_xgb.n_trees(model), "seconds": round(time.time() - t0)}
            if kind == "symh":
                gain = pd.Series(model.get_booster().get_score(importance_type="total_gain"))
                share = (gain / gain.sum()).sort_values(ascending=False)
                runs[name]["gain_share_symh"] = {c: round(float(share[c]), 4) for c in symh.FEATURES}
                runs[name]["gain_rank_symh"] = {c: int(share.index.get_loc(c)) + 1 for c in symh.FEATURES}
            print(name, runs[name])
    fit_seconds = round(time.time() - fit_started)

    booster = xgb.XGBRegressor()
    booster.load_model(ROOT / "models" / "xgb_dst_1h.ubj")
    names = booster.get_booster().feature_names
    production = X_va["dst_lag0"].to_numpy() + booster.predict(X_va[names])
    same = float(np.max(np.abs(production - preds[f"baseline_s{seeds[0]}"])))

    def compare(baseline: np.ndarray, candidate: np.ndarray) -> dict:
        return paired_comparison(truth, reference, baseline, candidate)

    comparisons = {f"symh_s{s}_vs_baseline_s{s}": compare(preds[f"baseline_s{s}"], preds[f"symh_s{s}"]) for s in seeds}
    mean_base = np.mean([preds[f"baseline_s{s}"] for s in seeds], axis=0)
    mean_symh = np.mean([preds[f"symh_s{s}"] for s in seeds], axis=0)
    comparisons["symh_seed_mean_vs_baseline_seed_mean"] = compare(mean_base, mean_symh)
    comparisons[f"symh_s{seeds[0]}_vs_production"] = compare(production, preds[f"symh_s{seeds[0]}"])

    def passes(c: dict) -> bool:
        """Retrain policy bar: overall MSE 2% lower, or storm 3% lower with overall at most 1% higher, interval excluding zero."""
        overall, storm = c["all"], c["storm (Dst <= -50)"]
        if overall["mse_change_pct"] <= -2 and overall["mse_change_pct_ci95"][1] < 0:
            return True
        return storm["mse_change_pct"] <= -3 and storm["mse_change_pct_ci95"][1] < 0 and overall["mse_change_pct"] <= 1

    bar = {name: passes(c) for name, c in comparisons.items()}
    mean = comparisons["symh_seed_mean_vs_baseline_seed_mean"]
    out = {
        "issue": 120,
        "title": "End of hour SYM-H level and slope as inputs for the 1 hour forecast",
        "result": "promising" if all(bar.values()) else "no-gain",
        "split": "validation only, 2017-01-01 .. 2020-12-31; train 1995 .. 2016; test years not downloaded, predicted or scored",
        "horizon_hours": 1,
        "reproduce": "OMP_NUM_THREADS=3 python scripts/compare_models.py --symh-trend (needs data/kaggle/omni2_hourly.parquet)",
        "configuration": {
            "option": "build_features(symh=frame), --symh-trend in scripts/train_xgb.py (tag _symh, needs --validation-only); default None, off",
            "source": "OMNI high resolution 5 minute files omni_5min1995.asc .. omni_5min2020.asc, SYM/H field (hroformat.txt), "
                      "fetched year by year into data/symh and deleted; only hourly features kept",
            "features": {
                "symh_end": "mean of the 5 minute records starting at minute 45, 50, 55 of hour t minus the mean of the 12 records "
                            "of hour t (nT); needs 2 of 3 and 6 of 12 valid records",
                "symh_slope30": "least squares slope of the 6 records starting at minute 30 .. 55 of hour t, x at record centres "
                                "(nT per hour); needs 4 of 6",
            },
            "causality": "row t uses only 5 minute records that start inside hour t; tests/test_symh.py changes every record after "
                         "the end of hour t and checks the features of row t and earlier are unchanged",
            "xgboost_features": f"production {X_base.shape[1]} plus symh_end and symh_slope30 at lag 0 ({X_symh.shape[1]})",
            "models": "production hyperparameters (PARAMS in scripts/train_xgb.py), storm weight 1, early stopping on validation "
                      f"as in production, seeds {', '.join(map(str, seeds))} for baseline and candidate; production is models/xgb_dst_1h.ubj",
            "gru": "not run in this experiment; the GRU needs the two features as sequence channels in oculstorm/sequences.py (follow up)",
        },
        "alignment_check": check,
        "bootstrap": {
            "method": "oculstorm.metrics.paired_comparison (block_bootstrap_rmse, paired)",
            "block_hours": 168, "resamples": 2000, "seed": 0,
            "intervals": "95% for candidate minus baseline RMSE and for the MSE change in percent; resamples with no hour of the "
                         "regime are dropped (valid_resamples)",
        },
        "baseline_check": {"max_abs_difference_baseline_s0_vs_production_nT": round(same, 6),
                           "trees_baseline_s0": runs[f"baseline_s{seeds[0]}"]["trees"]},
        "runs": runs,
        "comparisons": comparisons,
        "meets_retrain_policy_bar": bar,
        "verdict": (f"XGBoost seed mean: overall validation MSE {mean['all']['mse_change_pct']:+.2f}% "
                    f"(95% interval {mean['all']['mse_change_pct_ci95'][0]} to {mean['all']['mse_change_pct_ci95'][1]}), "
                    f"storm {mean['storm (Dst <= -50)']['mse_change_pct']:+.2f}% "
                    f"({mean['storm (Dst <= -50)']['mse_change_pct_ci95'][0]} to {mean['storm (Dst <= -50)']['mse_change_pct_ci95'][1]}). "
                    "Live use needs a real-time SYM-H like source that production does not have: owner decision before any retrain."),
        "run_time_seconds": {"symh_download_and_features": download_seconds, "xgb_fits": fit_seconds,
                             "total": round(time.time() - started)},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v["all"] for k, v in comparisons.items()}, indent=1))
    print(f"wrote {out_path}")


POSITION_SEEDS = (0, 1, 2)


def position_experiment(out_path: Path, seeds=POSITION_SEEDS) -> None:
    """Issue 135 on validation: XGBoost with and without the L1 monitor position, scored by regime and distance bucket."""
    import importlib.util
    import shutil

    import xgboost as xgb

    from oculstorm import monitor_position as mp
    from oculstorm import realtime_inputs as rt
    from oculstorm.data import TEST_START, VAL_START, load_hourly, split
    from oculstorm.features import build_features
    from oculstorm.metrics import paired_comparison, persistence

    spec = importlib.util.spec_from_file_location("train_xgb", ROOT / "scripts" / "train_xgb.py")
    train_xgb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_xgb)

    started = time.time()
    df = load_hourly()
    try:
        frame = mp.hourly_features()
    finally:
        mp.clean()
    assert frame.index.max() < pd.Timestamp(TEST_START)
    download_seconds = round(time.time() - started)

    X_base, y = build_features(df)
    X_pos, _ = build_features(df, monitor_position=frame)
    (X_tr, X_va, _), y_va = split(X_base), split(y)[1]
    assert X_va.index.equals(split(X_pos)[1].index)
    truth, reference = y_va.to_numpy(), persistence(X_va)

    def positions(index: pd.DatetimeIndex) -> pd.DataFrame:
        return frame.reindex(index)

    def bucket_counts(index: pd.DatetimeIndex, target: np.ndarray | None = None) -> dict:
        pos = positions(index)
        out = {}
        for name, mask in mp.bucket_masks(pos["sc_rperp"]).items():
            ace = mask & (pos["imf_spacecraft"] == mp.ACE).to_numpy()
            out[name] = {"hours": int(mask.sum()), "ace_hours": int(ace.sum())}
            if target is not None:
                out[name]["storm_hours"] = int((mask & (target <= -50)).sum())
                out[name]["intense_hours"] = int((mask & (target <= -100)).sum())
        out["no position"] = int(pos["sc_rperp"].isna().sum())
        return out

    counts = {"train": bucket_counts(X_tr.index), "validation": bucket_counts(X_va.index, truth)}
    spacecraft = {split_name: {str(int(k)) if np.isfinite(k) else "none": int(v)
                               for k, v in positions(idx)["imf_spacecraft"].value_counts(dropna=False).items()}
                  for split_name, idx in (("train", X_tr.index), ("validation", X_va.index))}
    print("bucket hours:", json.dumps(counts))

    preds, runs, models = {}, {}, {}
    fit_started = time.time()
    for kind, X in (("baseline", X_base), ("position", X_pos)):
        for s in seeds:
            t0 = time.time()
            model, val_pred, _ = train_xgb.fit(X, y, params=train_xgb.PARAMS | {"random_state": s}, test=False)
            name = f"{kind}_s{s}"
            preds[name], models[name] = val_pred, model
            runs[name] = {"trees": train_xgb.n_trees(model), "seconds": round(time.time() - t0)}
            if kind == "position":
                gain = pd.Series(model.get_booster().get_score(importance_type="total_gain"))
                share = (gain / gain.sum()).sort_values(ascending=False)
                runs[name]["gain_share"] = {c: round(float(share.get(c, 0.0)), 4) for c in mp.FEATURES}
                runs[name]["gain_rank"] = {c: int(share.index.get_loc(c)) + 1 if c in share else None for c in mp.FEATURES}
                runs[name]["n_features"] = len(X.columns)
            print(name, runs[name], flush=True)
    fit_seconds = round(time.time() - fit_started)

    booster = xgb.XGBRegressor()
    booster.load_model(ROOT / "models" / "xgb_dst_1h.ubj")
    names = booster.get_booster().feature_names
    production = X_va["dst_lag0"].to_numpy() + booster.predict(X_va[names])
    same = float(np.max(np.abs(production - preds[f"baseline_s{seeds[0]}"])))
    mean_base = np.mean([preds[f"baseline_s{s}"] for s in seeds], axis=0)
    mean_pos = np.mean([preds[f"position_s{s}"] for s in seeds], axis=0)

    def by_subset(y_true, ref, base, cand, pos: pd.DataFrame) -> dict:
        """Paired comparison on every distance bucket, on ACE hours only and on ACE hours by bucket."""
        buckets = mp.bucket_masks(pos["sc_rperp"])
        ace = (pos["imf_spacecraft"] == mp.ACE).to_numpy() if "imf_spacecraft" in pos else None
        out = {"all hours": paired_comparison(y_true, ref, base, cand)}
        out |= {name: paired_comparison(y_true, ref, base, cand, rows=mask) for name, mask in buckets.items()}
        if ace is not None:
            out["ACE IMF hours"] = paired_comparison(y_true, ref, base, cand, rows=ace)
            out |= {f"ACE IMF hours, {name}": paired_comparison(y_true, ref, base, cand, rows=mask & ace) for name, mask in buckets.items()}
        return out

    val_pos = positions(X_va.index)
    comparisons = {f"position_s{s}_vs_baseline_s{s}": paired_comparison(truth, reference, preds[f"baseline_s{s}"], preds[f"position_s{s}"])
                   for s in seeds}
    comparisons["position_seed_mean_vs_baseline_seed_mean"] = by_subset(truth, reference, mean_base, mean_pos, val_pos)
    comparisons[f"position_s{seeds[0]}_vs_production"] = by_subset(truth, reference, production, preds[f"position_s{seeds[0]}"], val_pos)

    def passes(c: dict) -> bool:
        """Retrain policy bar: overall MSE 2% lower, or storm 3% lower with overall at most 1% higher, interval excluding zero."""
        c = c.get("all hours", c)
        overall, storm = c["all"], c["storm (Dst <= -50)"]
        if overall["mse_change_pct"] <= -2 and overall["mse_change_pct_ci95"][1] < 0:
            return True
        return storm["mse_change_pct"] <= -3 and storm["mse_change_pct_ci95"][1] < 0 and overall["mse_change_pct"] <= 1

    bar = {name: passes(c) for name, c in comparisons.items()}

    # The same models on the archived real-time ACE validation copy of issue 31; the position is ACE's own.
    rt_started = time.time()
    cache = ROOT / "data" / "ace_rt_position"
    try:
        rt.download(cache, kinds=(*rt.KINDS, "loc"))
        ace, loc = rt.load_ace(cache), rt.load_position(cache)
    finally:
        shutil.rmtree(cache, ignore_errors=True)
    lead = rt.DELAYS[0]
    table = rt.with_solar_wind(rt.validation_table(df), rt.delayed(ace, lead))
    ace_pos = mp.from_gse(rt.delayed(loc, lead))
    X_rt, y_rt = build_features(table, monitor_position=ace_pos)
    keep = rt.issue_mask(X_rt.index, lead)
    X_rt, y_rt = X_rt[keep], y_rt[keep]
    assert X_rt.index.max() < pd.Timestamp(TEST_START) and X_rt.index.min() >= pd.Timestamp(VAL_START)
    rt_truth, rt_ref = y_rt.to_numpy(), persistence(X_rt)

    def predict(model, X: pd.DataFrame) -> np.ndarray:
        cols = model.get_booster().feature_names
        return X["dst_lag0"].to_numpy() + model.predict(X[cols])

    rt_base = np.mean([predict(models[f"baseline_s{s}"], X_rt) for s in seeds], axis=0)
    rt_cand = np.mean([predict(models[f"position_s{s}"], X_rt) for s in seeds], axis=0)
    rt_prod = X_rt["dst_lag0"].to_numpy() + booster.predict(X_rt[names])
    rt_rows = ace_pos.reindex(X_rt.index)
    realtime = {
        "position_seed_mean_vs_baseline_seed_mean": by_subset(rt_truth, rt_ref, rt_base, rt_cand, rt_rows),
        f"position_s{seeds[0]}_vs_production": by_subset(rt_truth, rt_ref, rt_prod, predict(models[f"position_s{seeds[0]}"], X_rt), rt_rows),
    }
    rt_counts = {name: int(mask.sum()) for name, mask in mp.bucket_masks(rt_rows["sc_rperp"]).items()}
    rt_seconds = round(time.time() - rt_started)

    mean = comparisons["position_seed_mean_vs_baseline_seed_mean"]["all hours"]
    out = {
        "issue": 135,
        "title": "L1 monitor off Sun-Earth line distance as an input for trusting the solar wind drivers",
        "result": "promising" if all(bar.values()) else "no-gain",
        "split": "validation only, 2017-01-01 .. 2020-12-31; train 1995 .. 2016; test years not downloaded, predicted or scored",
        "horizon_hours": 1,
        "reproduce": "OMP_NUM_THREADS=3 python scripts/compare_models.py --monitor-position (needs data/kaggle/omni2_hourly.parquet)",
        "configuration": {
            "option": "build_features(monitor_position=frame), --monitor-position in scripts/train_xgb.py (tag _pos, needs "
                      "--validation-only); default None, off",
            "source": "OMNI high resolution 5 minute files omni_5min1995.asc .. omni_5min2020.asc, X(s/c), Y(s/c), Z(s/c) GSE "
                      "and the IMF spacecraft ID (hroformat.txt), fetched year by year into data/monitor_position and deleted",
            "features": {
                "sc_x": "mean X (GSE, Earth radii) of the source spacecraft over the 5 minute records starting in hour t",
                "sc_rperp": "mean sqrt(Y^2 + Z^2) (GSE, Earth radii) over the same records; NaN where bz_gsm of hour t is missing",
            },
            "causality": "row t uses only 5 minute records that start inside hour t; tests/test_monitor_position.py changes every "
                         "record after the end of hour t and checks the features of row t and earlier are unchanged",
            "xgboost_features": f"production {X_base.shape[1]} plus sc_x and sc_rperp at lag 0 ({X_pos.shape[1]})",
            "models": "production hyperparameters (PARAMS in scripts/train_xgb.py), storm weight 1, early stopping on validation "
                      f"as in production, seeds {', '.join(map(str, seeds))} for baseline and candidate; production is "
                      "models/xgb_dst_1h.ubj",
            "buckets": "sc_rperp below 45 Re, 45 to 70 Re, above 70 Re (Milan et al. 2022); ACE IMF hours are hours whose most "
                       "frequent OMNI IMF spacecraft ID is 71",
            "realtime_copy": "issue 31 copy: validation OMNI table with the eight solar wind columns from the archived real-time "
                             f"ACE hourly files delayed {lead} hour, sc_x and sc_rperp from YYYYMM_ace_loc_1h.txt delayed the same "
                             "hour; first issue hours dropped as in oculstorm.realtime_inputs.issue_mask; same fitted models",
            "gru": "not run; the GRU would need the two features as sequence channels in oculstorm/sequences.py",
        },
        "bucket_hours": counts,
        "imf_spacecraft_hours": spacecraft,
        "bootstrap": {
            "method": "oculstorm.metrics.paired_comparison (block_bootstrap_rmse, paired); buckets and ACE subsets use its rows mask, "
                      "blocks drawn on the full validation axis",
            "block_hours": 168, "resamples": 2000, "seed": 0,
            "intervals": "95% for candidate minus baseline RMSE and for the MSE change in percent; resamples with no hour of the "
                         "subset are dropped (valid_resamples)",
        },
        "baseline_check": {"max_abs_difference_baseline_s0_vs_production_nT": round(same, 6),
                           "trees_baseline_s0": runs[f"baseline_s{seeds[0]}"]["trees"]},
        "runs": runs,
        "comparisons": comparisons,
        "meets_retrain_policy_bar": bar,
        "realtime_ace_copy": {"hours": int(len(X_rt)), "bucket_hours": rt_counts, "comparisons": realtime},
        "summary": (f"XGBoost seed mean: overall validation MSE {mean['all']['mse_change_pct']:+.2f}% "
                    f"(95% interval {mean['all']['mse_change_pct_ci95'][0]} to {mean['all']['mse_change_pct_ci95'][1]}), "
                    f"storm {mean['storm (Dst <= -50)']['mse_change_pct']:+.2f}% "
                    f"({mean['storm (Dst <= -50)']['mse_change_pct_ci95'][0]} to {mean['storm (Dst <= -50)']['mse_change_pct_ci95'][1]})."),
        "run_time_seconds": {"position_download_and_features": download_seconds, "xgb_fits": fit_seconds,
                             "realtime_copy": rt_seconds, "total": round(time.time() - started)},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: (v.get("all hours", v))["all"] for k, v in comparisons.items()}, indent=1))
    print(f"wrote {out_path}")


HP30_SEEDS = (0, 1, 2)
HP30_NOISE = dict(level=1.0, copies=2, seed=0)  # --sw-noise-aug 1 --sw-noise-copies 2 of variant B


def policy_passes(c: dict) -> bool:
    """Retrain policy bar: overall MSE 2% lower, or storm 3% lower with overall at most 1% higher, interval excluding zero."""
    overall, storm = c["all"], c["storm (Dst <= -50)"]
    if overall["mse_change_pct"] <= -2 and overall["mse_change_pct_ci95"][1] < 0:
        return True
    return storm["mse_change_pct"] <= -3 and storm["mse_change_pct_ci95"][1] < 0 and overall["mse_change_pct"] <= 1


def hp30_alignment(frame: pd.DataFrame, dst: pd.Series, lags=(-2, -1, 0, 1, 2)) -> dict:
    """Correlation of hp30_last at t with the hourly Dst change dst(t+lag) - dst(t+lag-1)."""
    last = frame["hp30_last"].reindex(dst.index)
    change = dst.diff()
    return {f"{lag:+d}" if lag else "0": round(float(last.corr(-change.shift(-lag))), 4) for lag in lags}


def hp30_experiment(out_path: Path, seeds=HP30_SEEDS, realtime: bool = True) -> None:
    """Issue 136 on validation: XGBoost with and without the GFZ Hp30 features, variants A and B."""
    import importlib.util
    import shutil

    import xgboost as xgb

    from oculstorm import hp30
    from oculstorm import realtime_inputs as rt
    from oculstorm.augment import train_copies
    from oculstorm.data import TEST_START, VAL_START, load_hourly, split
    from oculstorm.features import build_features
    from oculstorm.metrics import paired_comparison, persistence

    spec = importlib.util.spec_from_file_location("train_xgb", ROOT / "scripts" / "train_xgb.py")
    train_xgb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_xgb)

    started = time.time()
    df = load_hourly()
    df = df[df.index < TEST_START]  # nothing of the test years reaches a feature, a fit or a score
    try:
        frame = hp30.load()
    finally:
        hp30.clean()
    assert frame.index.max() < pd.Timestamp(TEST_START)
    download_seconds = round(time.time() - started)
    coverage = hp30.coverage_by_year(frame, df.index)
    alignment = hp30_alignment(frame, df["dst"])
    print("Hp30 coverage per year:", coverage)
    print("corr(hp30_last(t), -dDst(t+lag)):", alignment)

    noise = train_copies(df, HP30_NOISE["level"], HP30_NOISE["copies"], HP30_NOISE["seed"])
    designs = {  # name -> (features of build_features, noisy copies)
        "baseline": ({}, False), "hp30": ({"hp30": frame}, False),
        "swn": ({}, True), "swn_hp30": ({"hp30": frame}, True),
    }
    tables = {}
    for kind, (features, noisy) in designs.items():
        X, y = build_features(df, **features)
        extra = [build_features(copy, **features) for copy in noise] if noisy else []
        tables[kind] = (X, y, extra)
    X_va, y_va = split(tables["baseline"][0])[1], split(tables["baseline"][1])[1]
    for kind, (X, _, _) in tables.items():
        assert split(X)[1].index.equals(X_va.index), kind
    truth, reference = y_va.to_numpy(), persistence(X_va)

    preds, models, runs = {}, {}, {}
    fit_started = time.time()
    for kind, (X, y, extra) in tables.items():
        for s in seeds:
            t0 = time.time()
            model, val_pred, _ = train_xgb.fit(X, y, params=train_xgb.PARAMS | {"random_state": s}, test=False, extra=extra)
            name = f"{kind}_s{s}"
            preds[name], models[name] = val_pred, model
            runs[name] = {"trees": train_xgb.n_trees(model), "seconds": round(time.time() - t0)}
            if "hp30" in kind:
                gain = pd.Series(model.get_booster().get_score(importance_type="total_gain"))
                share = (gain / gain.sum()).sort_values(ascending=False)
                runs[name]["gain_share_hp30"] = {c: round(float(share.get(c, 0.0)), 4) for c in hp30.FEATURES}
                runs[name]["gain_rank_hp30"] = {c: int(share.index.get_loc(c)) + 1 if c in share.index else None for c in hp30.FEATURES}
            print(name, runs[name], flush=True)
    fit_seconds = round(time.time() - fit_started)

    booster = xgb.XGBRegressor()
    booster.load_model(ROOT / "models" / "xgb_dst_1h.ubj")
    names = booster.get_booster().feature_names
    production = X_va["dst_lag0"].to_numpy() + booster.predict(X_va[names])
    same = float(np.max(np.abs(production - preds[f"baseline_s{seeds[0]}"])))

    def seed_mean(kind: str, values: dict) -> np.ndarray:
        return np.mean([values[f"{kind}_s{s}"] for s in seeds], axis=0)

    def comparisons_for(y, ref, values: dict, prod: np.ndarray) -> dict:
        def compare(baseline, candidate) -> dict:
            return paired_comparison(y, ref, baseline, candidate)

        out = {
            "A_hp30_seed_mean_vs_baseline_seed_mean": compare(seed_mean("baseline", values), seed_mean("hp30", values)),
            f"A_hp30_s{seeds[0]}_vs_production": compare(prod, values[f"hp30_s{seeds[0]}"]),
            "B_swn_hp30_seed_mean_vs_swn_seed_mean": compare(seed_mean("swn", values), seed_mean("swn_hp30", values)),
            "B_swn_hp30_seed_mean_vs_baseline_seed_mean": compare(seed_mean("baseline", values), seed_mean("swn_hp30", values)),
            f"B_swn_hp30_s{seeds[0]}_vs_production": compare(prod, values[f"swn_hp30_s{seeds[0]}"]),
            "swn_seed_mean_vs_baseline_seed_mean": compare(seed_mean("baseline", values), seed_mean("swn", values)),
        }
        for s in seeds:
            out[f"A_hp30_s{s}_vs_baseline_s{s}"] = compare(values[f"baseline_s{s}"], values[f"hp30_s{s}"])
            out[f"B_swn_hp30_s{s}_vs_swn_s{s}"] = compare(values[f"swn_s{s}"], values[f"swn_hp30_s{s}"])
        return out

    copies = {"clean_validation": {
        "inputs": "OMNI solar wind and Dst, definitive Hp30",
        "hours": int(len(truth)),
        "comparisons": comparisons_for(truth, reference, preds, production),
    }}

    if realtime:
        rt_started = time.time()
        try:
            rt.download(rt.CACHE)
            ace = rt.load_ace(rt.CACHE)
        finally:
            shutil.rmtree(rt.CACHE, ignore_errors=True)
        omni = rt.validation_table(df)
        table = rt.with_solar_wind(omni, rt.delayed(ace, rt.DELAYS[0]))
        X_rt, y_rt = build_features(table)
        X_rt_hp30, _ = build_features(table, hp30=frame)
        keep = rt.issue_mask(X_rt.index)
        X_rt, y_rt, X_rt_hp30 = X_rt[keep], y_rt[keep], X_rt_hp30[keep]
        assert X_rt.index.equals(X_rt_hp30.index) and X_rt.index.min() >= pd.Timestamp(VAL_START)
        values = {}
        for name, model in models.items():
            X_use = X_rt_hp30 if "hp30" in name else X_rt
            values[name] = X_use["dst_lag0"].to_numpy() + model.predict(X_use[model.get_booster().feature_names])
        prod_rt = X_rt["dst_lag0"].to_numpy() + booster.predict(X_rt[names])
        copies["realtime_ace_validation"] = {
            "inputs": "issue 31 copy: archived real-time ACE solar wind delayed 1 hour in place of OMNI (gaps kept), "
                      "OMNI Dst and F10.7, definitive Hp30",
            "hours": int(len(y_rt)),
            "first_hour": str(X_rt.index.min()),
            "comparisons": comparisons_for(y_rt.to_numpy(), persistence(X_rt), values, prod_rt),
        }
        rt_seconds = round(time.time() - rt_started)
    else:
        rt_seconds = 0

    bar = {copy: {name: policy_passes(c) for name, c in block["comparisons"].items()} for copy, block in copies.items()}
    primary = {}
    for copy, passed in bar.items():
        a = passed["A_hp30_seed_mean_vs_baseline_seed_mean"] and passed[f"A_hp30_s{seeds[0]}_vs_production"]
        b = (passed["B_swn_hp30_seed_mean_vs_swn_seed_mean"] and passed["B_swn_hp30_seed_mean_vs_baseline_seed_mean"]
             and passed[f"B_swn_hp30_s{seeds[0]}_vs_production"])
        primary[copy] = {"A": a, "B": b}
    promising = any(v for block in primary.values() for v in block.values())
    clean = copies["clean_validation"]["comparisons"]
    worse = all(clean[n]["all"]["mse_change_pct_ci95"][0] > 0
                for n in ("A_hp30_seed_mean_vs_baseline_seed_mean", "B_swn_hp30_seed_mean_vs_swn_seed_mean"))

    def line(copy: str, name: str) -> str:
        c = copies[copy]["comparisons"][name]
        o, st = c["all"], c["storm (Dst <= -50)"]
        return (f"{copy} {name}: overall MSE {o['mse_change_pct']:+.2f}% {o['mse_change_pct_ci95']}, "
                f"storm {st['mse_change_pct']:+.2f}% {st['mse_change_pct_ci95']}")

    headline = [line(copy, n) for copy in copies for n in ("A_hp30_seed_mean_vs_baseline_seed_mean", "B_swn_hp30_seed_mean_vs_swn_seed_mean")]
    out = {
        "issue": 136,
        "title": "GFZ Hp30 ground activity index of the half hours up to t:30 as an XGBoost 1 hour input",
        "result": "promising" if promising else "worse" if worse else "no-gain",
        "split": "validation only, 2017-01-01 .. 2020-12-31; train 1995 .. 2016; the Hp30 file is parsed only up to "
                 "2020-12-31 and the OMNI table is cut at 2021-01-01; no test hour is predicted or scored",
        "horizon_hours": 1,
        "reproduce": "OMP_NUM_THREADS=3 python scripts/compare_models.py --hp30-driver (needs data/kaggle/omni2_hourly.parquet)",
        "configuration": {
            "option": "build_features(hp30=frame), --hp30 in scripts/train_xgb.py (tag _hp30, needs --validation-only); default None, off",
            "source": "GFZ Hp30_ap30_complete_series.txt (Hpo v3.0, https://doi.org/10.5880/Hpo.0003, CC BY 4.0), streamed and "
                      "parsed line by line until the first 2021 row; only hourly features cached in data/hp30 and deleted",
            "features": {
                "hp30_last": "Hp30 of the half hour starting at t:00 (ends t:30)",
                "hp30_max3": "maximum of the 6 half hours starting t-2:30 .. t:00",
                "hp30_mean6": "mean of the 12 half hours starting t-5:30 .. t:00",
            },
            "causality": "row t uses only half hours that end at or before t:30, because the live forecast of row t runs at t+1:07 "
                         "and the half hour t:30 .. t+1:00 is not reliably in the nowcast then; tests/test_hp30.py changes every "
                         "half hour starting at t:30 or later and checks row t and earlier are unchanged",
            "variants": {
                "A": "production features plus the 3 Hp30 features, clean OMNI training",
                "B": "the same plus --sw-noise-aug 1 --sw-noise-copies 2 (seed 0); compared against --sw-noise-aug 1 "
                     "--sw-noise-copies 2 alone so the noise copies are not credited to Hp30; the noisy copies keep the "
                     "unperturbed Hp30",
            },
            "xgboost_features": f"production {tables['baseline'][0].shape[1]} plus 3 ({tables['hp30'][0].shape[1]})",
            "models": "production hyperparameters (PARAMS in scripts/train_xgb.py), storm weight 1, early stopping on clean "
                      f"validation as in production, seeds {', '.join(map(str, seeds))}; production is models/xgb_dst_1h.ubj",
            "gru": "not run; the issue and the assignment ask for XGBoost 1 hour",
        },
        "hp30_coverage_per_year": coverage,
        "alignment_check": {"method": "correlation of hp30_last at t with -(dst(t+lag) - dst(t+lag-1)), 1995 .. 2020",
                            "values": alignment},
        "realtime_availability": {
            "exists_in_real_time": True,
            "source": "https://kp.gfz.de/app/files/Hp30_ap30_nowcast.txt, preliminary nowcast values that may change",
            "observed_latency": "2026-12-08: at 16:43 UTC the file (modified 16:34) held the half hour starting 16:00 as its "
                                "newest valid value, about 4 minutes after its end; the issue saw 10 to 20 minutes on 07:50 UTC",
            "at_issue_time": "the live forecast of row t runs at t+1:07; the half hour starting t:00 has ended 37 minutes earlier "
                             "and is available; the half hour starting t:30 ended 7 minutes earlier and is not reliably there, so "
                             "it is not used",
            "caveat": "validation uses definitive Hp30; the nowcast lacks the final quiet level correction and can differ, "
                      "so validation flatters the live case; a live nowcast log against definitive values is needed before "
                      "any owner decision",
        },
        "bootstrap": {
            "method": "oculstorm.metrics.paired_comparison (block_bootstrap_rmse, paired)",
            "block_hours": 168, "resamples": 2000, "seed": 0,
            "intervals": "95% for candidate minus baseline RMSE and for the MSE change in percent",
        },
        "baseline_check": {"max_abs_difference_baseline_s0_vs_production_nT": round(same, 6),
                           "trees_baseline_s0": runs[f"baseline_s{seeds[0]}"]["trees"]},
        "runs": runs,
        "copies": copies,
        "meets_retrain_policy_bar": bar,
        "primary_decision": {
            "rule": "A passes when its seed mean against the baseline seed mean and its seed 0 against production both meet "
                    "the bar; B passes when its seed mean meets the bar against the noise only seed mean and the baseline "
                    "seed mean and its seed 0 against production; promising if A or B passes on either copy",
            "passes": primary,
        },
        "headline": headline,
        "run_time_seconds": {"hp30_download_and_features": download_seconds, "xgb_fits": fit_seconds,
                             "realtime_copy": rt_seconds, "total": round(time.time() - started)},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print("\n".join(headline))
    print("primary:", primary)
    print(f"wrote {out_path}")


SW_END_SEEDS = (0, 1, 2)
MAIN_PHASE = "main phase (storm, Dst falling)"


def sw_end_alignment(frame: pd.DataFrame, bz: pd.Series, lags=(-2, -1, 0, 1, 2)) -> dict:
    """Correlation of the hourly mean of 5 minute Bz at t with OMNI2 bz_gsm at t+lag, levels and first differences."""
    from oculstorm.sw_end import alignment

    hourly = frame.reindex(bz.index)

    def named(values: dict) -> dict:
        return {f"{lag:+d}" if lag else "0": round(v, 4) for lag, v in values.items()}

    by_period = {}
    for name, (first, last) in SYMH_PERIODS.items():
        values = alignment(hourly.loc[first:last].diff(), bz.loc[first:last].diff())
        by_period[name] = [round(values[lag], 3) for lag in (-1, 0, 1)]
    levels, diffs = named(alignment(hourly, bz, lags)), named(alignment(hourly.diff(), bz.diff(), lags))
    return {
        "method": "correlation of the hourly mean of the 5 minute Bz GSM at t (records starting in hour t) with OMNI2 bz_gsm at "
                  "t+lag, 1995 .. 2020, levels and first differences (oculstorm.sw_end.alignment)",
        "levels": levels,
        "first_differences": diffs,
        "first_differences_by_period_lag_-1_0_+1": by_period,
        "peaks_at_lag_0": max(levels, key=levels.get) == "0" and max(diffs, key=diffs.get) == "0",
    }


def regime_comparison(y: np.ndarray, reference: np.ndarray, baseline: np.ndarray, candidate: np.ndarray) -> dict:
    """paired_comparison per regime plus the main phase hours: storm targets below the Dst of the issue hour."""
    from oculstorm.metrics import paired_comparison

    out = paired_comparison(y, reference, baseline, candidate)
    main = (y <= -50) & (y < reference)
    out[MAIN_PHASE] = paired_comparison(y, reference, baseline, candidate, rows=main)["storm (Dst <= -50)"]
    return out


def sw_end_experiment(out_path: Path, seeds=SW_END_SEEDS) -> None:
    """Issue 190 on validation: XGBoost with and without the end of hour solar wind drivers, also on top of SYM-H."""
    import importlib.util

    import xgboost as xgb

    from oculstorm import sw_end
    from oculstorm.data import TEST_START, load_hourly, split
    from oculstorm.features import SW_END_FEATURES, build_features
    from oculstorm.metrics import persistence
    from oculstorm.symh import FEATURES as SYMH_FEATURES

    spec = importlib.util.spec_from_file_location("train_xgb", ROOT / "scripts" / "train_xgb.py")
    train_xgb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_xgb)

    started = time.time()
    df = load_hourly()
    df = df[df.index < TEST_START]  # nothing of the test years reaches a feature, a fit or a score
    try:
        frame = sw_end.hourly_features()
    finally:
        sw_end.clean()
    assert frame.index.max() < pd.Timestamp(TEST_START)
    download_seconds = round(time.time() - started)
    check = sw_end_alignment(frame, df["bz_gsm"])
    symh_check = symh_alignment(frame, df["dst"])
    coverage = {name: round(float(frame[name].reindex(df.index).notna().mean()), 4) for name in SW_END_FEATURES}
    print("Bz alignment, first differences at lag -2 .. +2:", check["first_differences"], flush=True)
    print("SYM-H alignment, first differences:", symh_check["first_differences"], flush=True)
    print("coverage of the train and validation hours:", coverage, flush=True)

    designs = {"baseline": {}, "swend": {"sw_end": frame}, "symh": {"symh": frame}, "symh_swend": {"symh": frame, "sw_end": frame}}
    tables = {kind: build_features(df, **features) for kind, features in designs.items()}
    X_va, y_va = split(tables["baseline"][0])[1], split(tables["baseline"][1])[1]
    for kind, (X, _) in tables.items():
        assert split(X)[1].index.equals(X_va.index), kind
    truth, reference = y_va.to_numpy(), persistence(X_va)

    preds, runs = {}, {}
    fit_started = time.time()
    for kind, (X, y) in tables.items():
        for s in seeds:
            t0 = time.time()
            model, val_pred, _ = train_xgb.fit(X, y, params=train_xgb.PARAMS | {"random_state": s}, test=False)
            name = f"{kind}_s{s}"
            preds[name] = val_pred
            runs[name] = {"trees": train_xgb.n_trees(model), "seconds": round(time.time() - t0)}
            new = [c for c in X.columns if c in SW_END_FEATURES or c in SYMH_FEATURES]
            if new:
                gain = pd.Series(model.get_booster().get_score(importance_type="total_gain"))
                share = (gain / gain.sum()).sort_values(ascending=False)
                runs[name]["gain_share"] = {c: round(float(share.get(c, 0.0)), 4) for c in new}
                runs[name]["gain_rank"] = {c: int(share.index.get_loc(c)) + 1 if c in share.index else None for c in new}
                runs[name]["gain_share_sw_end_total"] = round(float(sum(share.get(c, 0.0) for c in SW_END_FEATURES)), 4)
            print(name, runs[name], flush=True)
    fit_seconds = round(time.time() - fit_started)

    booster = xgb.XGBRegressor()
    booster.load_model(ROOT / "models" / "xgb_dst_1h.ubj")
    names = booster.get_booster().feature_names
    production = X_va["dst_lag0"].to_numpy() + booster.predict(X_va[names])
    same = float(np.max(np.abs(production - preds[f"baseline_s{seeds[0]}"])))

    def mean(kind: str) -> np.ndarray:
        return np.mean([preds[f"{kind}_s{s}"] for s in seeds], axis=0)

    def compare(baseline: np.ndarray, candidate: np.ndarray) -> dict:
        return regime_comparison(truth, reference, baseline, candidate)

    comparisons = {f"swend_s{s}_vs_baseline_s{s}": compare(preds[f"baseline_s{s}"], preds[f"swend_s{s}"]) for s in seeds}
    comparisons["swend_seed_mean_vs_baseline_seed_mean"] = compare(mean("baseline"), mean("swend"))
    comparisons[f"swend_s{seeds[0]}_vs_production"] = compare(production, preds[f"swend_s{seeds[0]}"])
    comparisons["symh_swend_seed_mean_vs_symh_seed_mean"] = compare(mean("symh"), mean("symh_swend"))
    comparisons["symh_seed_mean_vs_baseline_seed_mean"] = compare(mean("baseline"), mean("symh"))
    comparisons["symh_swend_seed_mean_vs_baseline_seed_mean"] = compare(mean("baseline"), mean("symh_swend"))
    decisive = [f"swend_s{s}_vs_baseline_s{s}" for s in seeds] + ["swend_seed_mean_vs_baseline_seed_mean"]
    bar = {name: policy_passes(c) for name, c in comparisons.items()}
    result = "promising" if all(bar[name] for name in decisive) else (
        "worse" if comparisons["swend_seed_mean_vs_baseline_seed_mean"]["all"]["mse_change_pct_ci95"][0] > 0 else "no-gain")
    m = comparisons["swend_seed_mean_vs_baseline_seed_mean"]
    on_symh = comparisons["symh_swend_seed_mean_vs_symh_seed_mean"]

    def text(c: dict, regime: str) -> str:
        r = c[regime]
        return f"{r['mse_change_pct']:+.2f}% ({r['mse_change_pct_ci95'][0]} to {r['mse_change_pct_ci95'][1]})"

    out = {
        "issue": 190,
        "title": "End of hour solar wind drivers from 5 minute OMNI as inputs for the 1 hour forecast",
        "result": result,
        "split": "validation only, 2017-01-01 .. 2020-12-31; train 1995 .. 2016; the hourly table is cut before 2021 and the test "
                 "years are not downloaded, predicted or scored",
        "horizon_hours": 1,
        "reproduce": "OMP_NUM_THREADS=3 python scripts/compare_models.py --sw-end (needs data/kaggle/omni2_hourly.parquet)",
        "configuration": {
            "option": "build_features(sw_end=frame), --sw-end in scripts/train_xgb.py (tag _swend, needs --validation-only); default None, off",
            "source": "OMNI high resolution 5 minute files omni_5min1995.asc .. omni_5min2020.asc, By and Bz GSM, flow speed, flow "
                      "pressure and SYM/H fields (hroformat.txt), fetched year by year into data/sw_end in one pass and deleted; only "
                      "hourly features kept",
            "features": {
                "bz_end, vbs_end, newell_end, pressure_end": "mean of the 5 minute values of the records starting at minute 45, 50, 55 of "
                                                              "hour t minus the mean of the 12 records of hour t; needs 2 of 3 and 6 of 12 "
                                                              "valid records (as oculstorm.symh); VBs and Newell per record with the "
                                                              "formulas of oculstorm.features._coupling, pressure is the flow pressure in nPa",
                "bz_slope30, vbs_slope30": "least squares slope of the 6 records starting at minute 30 .. 55 of hour t, x at record "
                                           "centres (per hour); needs 4 of 6",
            },
            "causality": "row t uses only 5 minute records that start inside hour t; tests/test_sw_end.py changes every record after "
                         "the end of hour t and checks the features of row t and earlier are unchanged",
            "xgboost_features": f"production {tables['baseline'][0].shape[1]} plus the six columns at lag 0 ({tables['swend'][0].shape[1]}); "
                                f"on top of symh_end and symh_slope30: {tables['symh_swend'][0].shape[1]}",
            "models": "production hyperparameters (PARAMS in scripts/train_xgb.py), storm weight 1, early stopping on validation as "
                      f"in production, seeds {', '.join(map(str, seeds))} for every design; production is models/xgb_dst_1h.ubj",
            "main_phase": "storm hours (target Dst <= -50 nT) where the target is below the Dst of the issue hour",
            "gru": "not run; XGBoost first as the issue asks",
        },
        "coverage_of_train_and_validation_hours": coverage,
        "alignment_check": check,
        "symh_alignment_check": symh_check,
        "bootstrap": {
            "method": "oculstorm.metrics.paired_comparison (block_bootstrap_rmse, paired); main phase with rows=main phase mask",
            "block_hours": 168, "resamples": 2000, "seed": 0,
            "intervals": "95% for candidate minus baseline RMSE and for the MSE change in percent; resamples with no hour of the "
                         "regime are dropped (valid_resamples)",
        },
        "baseline_check": {"max_abs_difference_baseline_s0_vs_production_nT": round(same, 6),
                           "trees_baseline_s0": runs[f"baseline_s{seeds[0]}"]["trees"]},
        "runs": runs,
        "comparisons": comparisons,
        "meets_retrain_policy_bar": bar,
        "decided_on": decisive,
        "verdict": (f"XGBoost seed mean against the production configuration: overall validation MSE {text(m, 'all')}, storm "
                    f"{text(m, 'storm (Dst <= -50)')}, main phase {text(m, MAIN_PHASE)}. On top of the end of hour SYM-H: overall "
                    f"{text(on_symh, 'all')}, storm {text(on_symh, 'storm (Dst <= -50)')}."),
        "run_time_seconds": {"download_and_features": download_seconds, "xgb_fits": fit_seconds, "total": round(time.time() - started)},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: {r: v[r]["mse_change_pct"] for r in v} for k, v in comparisons.items()}, indent=1))
    print(f"result: {result}; wrote {out_path}")


def ground_inputs(hours: pd.DatetimeIndex, settled: pd.Series, cache: Path) -> dict:
    """Ground rebuilds of the newest Dst hour on `hours` and the checks of their input error (issue 119)."""
    from oculstorm.ground_dst import (STATIONS, clean_change, dipole_latitude, fit_scale, hourly_change, hourly_series, rebuild,
                                      remove_sq, station_change)

    start, end = str(hours[0]), str(hours[-1] + pd.Timedelta(hours=1))
    latitudes = {name: dipole_latitude(*STATIONS[name]) for name in STATIONS}
    changes = {name: hourly_change(hourly_series(name, "H", start, end, cache)).reindex(hours) for name in STATIONS}
    cosine = {name: np.cos(np.radians(latitudes[name])) for name in STATIONS}
    cleaned = {name: remove_sq(clean_change(changes[name] / cosine[name])) * cosine[name] for name in STATIONS}
    ux3 = hourly_change(hourly_series("USGS", "UX3", "2019-01-01", end, cache)).reindex(hours)
    ground = {"stations as specified": station_change(changes, latitudes),
              "stations cleaned": station_change(cleaned, latitudes),
              "ux3": ux3, "ux3 cleaned": clean_change(ux3)}
    target_change = settled - settled.shift(1)

    halves = [("2017-2018", hours < "2019-01-01"), ("2019-2020", hours >= "2019-01-01")]
    rebuilt, scales = {}, {}
    for name in ("stations as specified", "stations cleaned"):
        scale = pd.Series(np.nan, index=hours)
        scales[name] = {}
        for (fit_name, fit_mask), (score_name, score_mask) in [(halves[0], halves[1]), (halves[1], halves[0])]:
            s = fit_scale(target_change[fit_mask], ground[name][fit_mask])
            scale[score_mask] = s
            scales[name][f"fit {fit_name}, score {score_name}"] = round(s, 4)
        rebuilt[name] = rebuild(settled, ground[name], scale.to_numpy())
    for name in ("ux3", "ux3 cleaned"):  # already in Dst units: scale 1, and a fitted scale for reference (2019 to 2020 only)
        rebuilt[f"{name}, scale 1"] = rebuild(settled, ground[name], 1.0)
        s = fit_scale(target_change, ground[name])
        scales[f"{name}, in sample"] = round(s, 4)
        rebuilt[f"{name}, in sample scale"] = rebuild(settled, ground[name], s)
    rebuilt["no ground change (Dst(t-1))"] = settled.shift(1)

    alignment = {name: {f"lag {lag}": round(float(g.corr(target_change.shift(-lag))), 4) for lag in (-1, 0, 1)}
                 for name, g in ground.items()}
    per_station = {name: {"dipole_latitude": round(latitudes[name], 2), "hours": int(changes[name].notna().sum()),
                          "corr lag 0 as specified": round(float(changes[name].corr(target_change)), 4),
                          "corr lag 0 cleaned": round(float(cleaned[name].corr(target_change)), 4),
                          "hours dropped as spikes": int((changes[name].notna() & clean_change(changes[name] / cosine[name]).isna()).sum()),
                          "changes by month": {str(m): int(c) for m, c in changes[name].groupby(hours.to_period("M")).count().items()}}
                   for name in STATIONS}

    def error_stats(error: pd.Series) -> dict:
        out = {}
        for regime, mask_fn in REGIMES.items():
            mask = mask_fn(settled.to_numpy()) & error.notna().to_numpy()
            if not mask.any():
                out[regime] = {"n_hours": 0}
                continue
            e = error[mask]
            out[regime] = {"n_hours": int(mask.sum()), "rmse": round(float(np.sqrt(np.mean(e**2))), 3),
                           "bias": round(float(e.mean()), 3), "sd": round(float(e.std()), 3)}
        whole = error.dropna()
        out["all"]["lag1_autocorrelation"] = round(float(error.autocorr(1)), 3)
        out["all"]["abs_error_p95"] = round(float(np.percentile(np.abs(whole), 95)), 3)
        return out

    errors = {name: rebuilt[name] - settled for name in rebuilt}
    checks = {name: error_stats(e) for name, e in errors.items()}
    checks["stations cleaned, by fold"] = {n: error_stats(errors["stations cleaned"].where(m)) for n, m in halves}
    checks["stations cleaned, on the ux3 hours"] = error_stats(errors["stations cleaned"].where(errors["ux3 cleaned, scale 1"].notna()))
    checks["coverage"] = {"hours": len(hours), **{name: int(r.notna().sum()) for name, r in rebuilt.items()},
                          "ux3 first": str(ux3.first_valid_index()), "ux3 last": str(ux3.last_valid_index())}
    return {"rebuilt": rebuilt, "scales": scales, "alignment": alignment, "per_station": per_station, "checks": checks}


ANCHOR_59_INPUT_RMSE = 3.214  # nT, newest input RMSE of the issue 59 correction on the issue 30 copy (59-anchor-correction.json)
GROUND_VARIANTS = {"specified": "stations as specified", "cleaned": "stations cleaned"}


def ground_anchor_experiment(out_path: Path, cache: Path | None, variant: str = "specified") -> None:
    """Validation only: rebuild the newest Dst hour from the settled previous hour plus a ground change (issue 119).

    The pre-registered stop rule of issue 119 is applied to `variant` before any model is scored: the run stops with
    no-gain when its input RMSE is not below the 3.214 nT of issue 59. `cleaned` was designed on validation after the
    specified recipe failed; issue 127 fixed it in advance and checked it on 2010 to 2016 first
    (oculstorm.ground_input_check), so a run with it is the issue 127 step 2 and writes an issue 127 report.
    """
    import shutil
    import tempfile
    from oculstorm.anchor import blend, blend_weight, revision_correction
    from oculstorm.augment import NEWEST_ERROR, newest_hour_error
    from oculstorm.data import TEST_START, VAL_START, load_hourly
    from oculstorm.ground_dst import inverse_variance_weight
    from oculstorm.metrics import skill

    started = time.time()
    seed = 12345  # the issue 30 validation copy
    hours = pd.date_range(VAL_START, TEST_START, freq="h", inclusive="left")
    settled = load_hourly()["dst"].reindex(hours).astype(float)
    scratch = cache is None
    if scratch:
        (ROOT / "data" / "raw").mkdir(parents=True, exist_ok=True)
        cache = Path(tempfile.mkdtemp(prefix="ground_dst_", dir=ROOT / "data" / "raw"))
    cached_at_start = len(list(cache.glob("*"))) if cache.exists() else 0
    try:
        ground = ground_inputs(hours, settled, cache)
    finally:
        if scratch:
            shutil.rmtree(cache, ignore_errors=True)
    download_seconds = round(time.time() - started)
    gated = GROUND_VARIANTS[variant]
    rebuilt = ground["rebuilt"][gated]
    station_rmse = ground["checks"][gated]["all"]["rmse"]
    print(f"alignment {ground['alignment']}\nscales {ground['scales']}\nper station {ground['per_station']}")
    for name, check in ground["checks"].items():
        print(f"{name}: {check}")

    report = {
        "issue": 127 if variant == "cleaned" else 119,
        "experiment": "rebuild the unsettled newest Dst hour from a ground change: Dst_in(t) = Dst(t-1) + s * (G(t) - G(t-1))",
        "horizon_hours": 1,
        "models": "production models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, not retrained",
        "data": f"validation {hours[0]} .. {hours[-1]}, table cut before {TEST_START}, test years not used; ground data from the "
                "USGS geomagnetism web service (adjusted 1 minute values, not the first issued real-time minutes), downloaded "
                "for 2017 to 2020 only and deleted after the run",
        "ground": {
            "stations as specified": "G = mean over HON, SJG, GUA (those with hour t and t-1) of the change of the hourly mean "
                                     "H divided by cos(dipole latitude, dipole pole 80.5 N 72.7 W); s fitted through the origin "
                                     "on the settled Dst change of one half of validation, applied to the other half (both ways)",
            "stations cleaned": "as specified, but per station first a change above 50 nT (after the cosine) is dropped as a "
                                "spike or baseline jump, then the median change at the same UT hour of the previous 27 days "
                                "is subtracted (causal Sq estimate); designed on these validation hours after the as specified "
                                "version failed the input gate (spikes up to thousands of nT at SJG and GUA, daily Sq change), "
                                "then fixed in advance by issue 127 and checked on 2010 to 2016 before this run",
            "ux3": "G = hourly mean of the USGS 3 station near real-time Dst (observatory USGS, element UX3), s = 1 or fitted in "
                   "sample (reference only, it covers too few validation hours to score the models); cleaned drops changes "
                   "above 50 nT",
            "no ground change (Dst(t-1))": "Dst_in(t) = Dst(t-1), the settled previous hour alone, for reference",
            "hour convention": "G(t) is the mean of the minutes t:00 to t:59, the OMNI hour labelled t; an hour needs 45 valid minutes",
            "alignment check": "correlation of G(t) - G(t-1) with the settled Dst(t + lag) - Dst(t + lag - 1)",
        },
        "alignment": ground["alignment"],
        "per_station": ground["per_station"],
        "scales": ground["scales"],
        "input_error_vs_settled_dst": ground["checks"],
        "input_error_note": "error of the rebuilt Dst_in(t) against the settled OMNI Dst(t), regimes by Dst(t); the issue 59 "
                            "corrected input has RMSE 3.214 nT on the issue 30 copy (reports/experiments/59-anchor-correction.json)",
    }
    gate = station_rmse < ANCHOR_59_INPUT_RMSE
    report["input_gate"] = {
        "rule": "issue 119, fixed before the run: stop and close as no-gain if the station variant RMSE is not clearly below "
                f"the {ANCHOR_59_INPUT_RMSE} nT of issue 59; 'clearly' is not quantified there, so only the necessary condition "
                "(RMSE below 3.214 nT) is checked here",
        "variant": gated,
        "pre_registered": True,
        "station_rmse": station_rmse, "passed": bool(gate)}
    if variant != "specified":
        report["input_gate"]["note"] = ("the cleaned variant was designed on these validation hours after the specified recipe "
                                        "of issue 119 failed; issue 127 fixed it before this run and it passed the issue 127 "
                                        "check on 2010 to 2016 first (reports/experiments/127-ground-cleaned-2010-2016.json)")
    report["run"] = {"ground_cache": "scratch, deleted after the run" if scratch else "given by --ground-cache",
                     "cache_files_at_start": cached_at_start, "download_and_input_seconds": download_seconds}
    if not gate:
        report["result"] = "no-gain: the pre-registered input gate failed, models not scored"
        report["seconds"] = round(time.time() - started)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"input gate failed ({gated} {station_rmse} nT), models not scored")
        return

    copies = {
        "issue 30 copy": newest_hour_error(hours, seed),
        "mismatch coefficient 0.3": newest_hour_error(hours, seed, coef=0.3),
        "mismatch coefficient 0.8": newest_hour_error(hours, seed, coef=0.8),
        "mismatch UT dependent mean": newest_hour_error(hours, seed, mean=0.0) + ut_mean_profile(hours),
    }
    families = ["gru", "xgboost"]
    halves = [("2017-2018", hours < "2019-01-01"), ("2019-2020", hours >= "2019-01-01")]
    folds = [(halves[0], halves[1]), (halves[1], halves[0])]
    production = validation_predictions()
    ground_error = rebuilt - settled
    results = {}
    for copy_name, error in copies.items():
        raw = validation_predictions(error)
        anchor_error = error - revision_correction(error)["e_hat"]  # issue 59, variant A
        # (a) the ground rebuild; where the ground change is missing the quick-look value is kept
        ground_input_error = ground_error.where(ground_error.notna(), error)
        # (c) inverse variance blend of (a) and (b), weights from the errors of one half, applied to the other
        w_of_hour = pd.Series(np.nan, index=hours)
        weights = {}
        for (fit_name, fit_mask), (score_name, score_mask) in folds:
            w = inverse_variance_weight(ground_error[fit_mask], anchor_error[fit_mask])
            w_of_hour[score_mask] = w
            weights[f"fit {fit_name}, score {score_name}"] = round(w, 4)
        blend_error = (w_of_hour * ground_error + (1 - w_of_hour) * anchor_error).where(ground_error.notna(), anchor_error)
        inputs = {"anchor 59": anchor_error, "ground": ground_input_error, "ground anchor blend": blend_error}
        runs = {name: validation_predictions(e) for name, e in inputs.items()}

        # Issue 59 variant B (blend toward the forecast issued at t-1), the best issue 59 variant, as a second reference.
        anchor_input = settled + anchor_error
        blends59, ks = {}, {}
        for m in families:
            previous = runs["anchor 59"][m].reindex(hours).shift(1)
            k_of_hour = pd.Series(np.nan, index=hours)
            ks[m] = {}
            for (fit_name, fit_mask), (score_name, score_mask) in folds:
                k = blend_weight(settled[fit_mask], anchor_input[fit_mask], previous[fit_mask])
                k_of_hour[score_mask] = k
                ks[m][f"fit {fit_name}, score {score_name}"] = round(k, 4)
            blends59[m] = validation_predictions(pd.Series(blend(anchor_input, previous, k_of_hour.to_numpy()), index=hours) - settled)[m]

        frame = pd.DataFrame({"observed": raw["observed"], "persistence": raw["persistence"]})
        for m in families:
            frame[m] = raw[m]
            frame[f"{m} anchor 59"] = runs["anchor 59"][m]
            frame[f"{m} anchor 59 blend"] = blends59[m]
            frame[f"{m} ground"] = runs["ground"][m]
            frame[f"{m} ground anchor blend"] = runs["ground anchor blend"][m]
            frame[f"{m} oracle"] = production[m]
        frame = frame.dropna()
        assert frame.index.max() < pd.Timestamp(TEST_START)

        y = frame["observed"].to_numpy()
        block = {
            "n_hours": len(frame),
            "rmse_newest_input": {name: round(float(np.sqrt(np.nanmean(e**2))), 3) for name, e in
                                  {"uncorrected": error, **inputs}.items()},
            "blend_weight_of_ground": weights,
            "anchor_59_blend_k": ks,
            "scores_vs_uncorrected": {}, "scores_vs_anchor_59": {}, "scores_vs_anchor_59_blend": {},
            "skill_vs_persistence": {}, "oracle_gain_recovered": {}, "meets_policy_bar": {},
        }
        for m in families:
            variants = [m, f"{m} anchor 59", f"{m} anchor 59 blend", f"{m} ground", f"{m} ground anchor blend", f"{m} oracle"]
            block["scores_vs_uncorrected"][m] = score(frame, ["persistence", *variants], reference=m)
            block["scores_vs_anchor_59"][m] = score(frame, ["persistence", *variants], reference=f"{m} anchor 59")
            block["scores_vs_anchor_59_blend"][m] = score(frame, ["persistence", *variants], reference=f"{m} anchor 59 blend")
            block["skill_vs_persistence"][m] = {}
            block["oracle_gain_recovered"][m] = {}
            for regime, mask_fn in REGIMES.items():
                mask = mask_fn(y)
                if not mask.any():
                    continue
                block["skill_vs_persistence"][m][regime] = {
                    v: round(skill(y[mask], frame[v].to_numpy()[mask], frame["persistence"].to_numpy()[mask]), 4) for v in variants}
                mse = {v: float(np.mean((y[mask] - frame[v].to_numpy()[mask]) ** 2)) for v in variants}
                ceiling = mse[m] - mse[f"{m} oracle"]
                block["oracle_gain_recovered"][m][regime] = {
                    v: (round((mse[m] - mse[v]) / ceiling, 3) if abs(ceiling) > 1e-9 else None) for v in variants[1:5]}
            for ref_name, ref_key in (("uncorrected", "scores_vs_uncorrected"), ("anchor 59", "scores_vs_anchor_59"),
                                      ("anchor 59 blend", "scores_vs_anchor_59_blend")):
                ref = m if ref_name == "uncorrected" else f"{m} {ref_name}"
                for v in (f"{m} ground", f"{m} ground anchor blend"):
                    d_all = block[ref_key][m]["all"]["differences"][f"{v} minus {ref}"]
                    d_storm = block[ref_key][m]["storm (Dst <= -50)"]["differences"][f"{v} minus {ref}"]
                    overall = d_all["mse_change_percent"] <= -2 and d_all["rmse_ci95"][1] < 0
                    storm = d_storm["mse_change_percent"] <= -3 and d_storm["rmse_ci95"][1] < 0 and d_all["mse_change_percent"] <= 1
                    block["meets_policy_bar"][f"{v} vs {ref_name}"] = bool(overall or storm)
        results[copy_name] = block

    report |= {
        "variants": {
            "anchor 59": "issue 59 variant A: Dst_in(t) = QL(t) - e_hat(t) (oculstorm.anchor.revision_correction)",
            "anchor 59 blend": "issue 59 variant B: (1 - k) * anchor 59 + k * F(t | t-1), k cross-fitted on the halves",
            "ground": f"Dst_in(t) = Dst(t-1) + s * (G(t) - G(t-1)) with G of '{gated}', settled Dst(t-1) clean as issue 59 assumes; "
                      "the uncorrected QL(t) where the ground change is missing",
            "ground anchor blend": "w * ground + (1 - w) * anchor 59, w = var(anchor 59 error) / (var ground + var anchor 59) "
                                   "(mean square errors) from one half of validation, applied to the other; anchor 59 where "
                                   "the ground change is missing",
            "oracle": "the settled Dst(t): the ceiling",
        },
        "inputs": {
            "issue 30 copy": f"oculstorm.augment.newest_hour_error, seed {seed}, mean {NEWEST_ERROR[0]:g} nT, sd {NEWEST_ERROR[1]:g} "
                             f"nT, coefficient {NEWEST_ERROR[2]:g}",
            "mismatch coefficient 0.3": "same seed, mean and sd, coefficient 0.3",
            "mismatch coefficient 0.8": "same seed, mean and sd, coefficient 0.8",
            "mismatch UT dependent mean": "same seed, sd 4 nT, coefficient 0.6 around a mean of -8 nT at 05 to 06 UT and 0 at "
                                          "17 to 01 UT, linear in between",
        },
        "persistence": "the uncorrected QL(t) of the copy, the live reference",
        "scoring_regimes": "by the clean target Dst(t+1), as in oculstorm.metrics.REGIMES",
        "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired on the same copy",
                      "block_hours": 168, "resamples": 2000, "seed": 0},
        "promising_bar": "retrain policy per copy, against the uncorrected model, the issue 59 correction (the bar of the issue) "
                         "and the issue 59 blend: overall MSE at least 2% lower, or storm MSE at least 3% lower with overall at "
                         "most 1% higher, intervals excluding zero",
        "results": results,
    }
    report["seconds"] = round(time.time() - started)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    for copy_name, block in results.items():
        print(f"\n== {copy_name}: {block['n_hours']:,} hours  input rmse {block['rmse_newest_input']}  w {block['blend_weight_of_ground']}")
        for m in families:
            for regime, result in block["scores_vs_anchor_59"][m].items():
                if not result["n_hours"]:
                    continue
                print(f"  {regime} ({result['n_hours']:,} h): " + "  ".join(f"{k} {r['value']:.4f}" for k, r in result["rmse"].items()))
                for d, v in result["differences"].items():
                    print(f"    {d:<44} MSE {v['mse_change_percent']:+7.2f}% {v['mse_change_percent_ci95']}")
        print(f"  meets bar {block['meets_policy_bar']}")


GATES = ("none", "quiet")  # --gate of --anchor-correct: none is the issue 59 run, quiet the issue 157 run
GATE_BAR_OVERALL = -50.0  # issue 157: overall copy MSE change against production at or below this, in percent


def gated_anchor_experiment(out_path: Path, cache: Path | None) -> None:
    """Validation only, issue 157: newest Dst hour remedies used only in the hours of the causal quiet condition.

    The gate is oculstorm.shrink.quiet_condition of the inputs as the production models see them at t (on a copy,
    of the perturbed quick-look dst_lag0 and dst_min24, and vbs_mean3); nothing is fitted on it. Inside the gate the
    remedy of the variant replaces the newest hour, outside it the raw quick-look hour (G1) or the issue 59 A
    correction (G2, G3) is kept. Scored on clean validation and the issue 30 copy against production (the
    uncorrected input) and against the ungated remedy.
    """
    import shutil
    import tempfile
    from oculstorm.anchor import blend, blend_weight, quiet_gated, revision_correction
    from oculstorm.augment import NEWEST_ERROR, newest_hour_error
    from oculstorm.data import TEST_START, VAL_START, load_hourly
    from oculstorm.shrink import QUIET_DST, QUIET_MIN24, QUIET_VBS, quiet_condition

    started = time.time()
    seed = 12345  # the issue 30 validation copy
    hours = pd.date_range(VAL_START, TEST_START, freq="h", inclusive="left")
    settled = load_hourly()["dst"].reindex(hours).astype(float)
    scratch = cache is None
    if scratch:
        (ROOT / "data" / "raw").mkdir(parents=True, exist_ok=True)
        cache = Path(tempfile.mkdtemp(prefix="ground_dst_", dir=ROOT / "data" / "raw"))
    cached_at_start = len(list(cache.glob("*"))) if cache.exists() else 0
    try:
        ground = ground_inputs(hours, settled, cache)
    finally:
        if scratch:
            shutil.rmtree(cache, ignore_errors=True)
    download_seconds = round(time.time() - started)
    ground_error = ground["rebuilt"][GROUND_VARIANTS["cleaned"]] - settled  # the issue 127 cleaned rebuild

    families = ["gru", "xgboost"]
    halves = [("2017-2018", hours < "2019-01-01"), ("2019-2020", hours >= "2019-01-01")]
    folds = [(halves[0], halves[1]), (halves[1], halves[0])]
    copies = {"clean": pd.Series(0.0, index=hours), "issue 30 copy": newest_hour_error(hours, seed)}
    production = validation_predictions()
    inside_name, outside_name = "inside the gate (causal quiet condition)", "outside the gate"
    results = {}
    for copy_name, error in copies.items():
        assert error.index.equals(hours)
        raw = production if copy_name == "clean" else validation_predictions(error)
        gate = pd.Series(quiet_condition(raw["dst_lag0"], raw["dst_min24"], raw["vbs_mean3"]), index=raw.index)
        gate = gate.reindex(hours).eq(True)
        anchor_error = error - revision_correction(error)["e_hat"]  # issue 59, variant A
        ground_input_error = ground_error.where(ground_error.notna(), error)  # issue 127 as run: raw QL where no ground change
        inputs = {"anchor 59": anchor_error, "ground": ground_input_error,
                  "G1": quiet_gated(ground_error, error, gate), "G2": quiet_gated(ground_error, anchor_error, gate)}
        runs = {name: validation_predictions(e) for name, e in inputs.items()}

        anchor_input = settled + anchor_error
        blend_errors, ks, b59, g3 = {}, {}, {}, {}
        for m in families:  # issue 59 variant B per family, k cross-fitted on the halves as in the issue 59 run
            previous = runs["anchor 59"][m].reindex(hours).shift(1)
            k_of_hour = pd.Series(np.nan, index=hours)
            ks[m] = {}
            for (fit_name, fit_mask), (score_name, score_mask) in folds:
                k = blend_weight(settled[fit_mask], anchor_input[fit_mask], previous[fit_mask])
                k_of_hour[score_mask] = k
                ks[m][f"fit {fit_name}, score {score_name}"] = round(k, 4)
            blend_errors[m] = pd.Series(blend(anchor_input, previous, k_of_hour.to_numpy()), index=hours) - settled
            b59[m] = validation_predictions(blend_errors[m])[m]
            g3[m] = validation_predictions(quiet_gated(blend_errors[m], anchor_error, gate))[m]

        frame = pd.DataFrame({"observed": raw["observed"], "persistence": raw["persistence"]})
        for m in families:
            frame[m] = raw[m]
            frame[f"{m} anchor 59"] = runs["anchor 59"][m]
            frame[f"{m} anchor 59 blend"] = b59[m]
            frame[f"{m} ground"] = runs["ground"][m]
            frame[f"{m} G1"] = runs["G1"][m]
            frame[f"{m} G2"] = runs["G2"][m]
            frame[f"{m} G3"] = g3[m]
            frame[f"{m} oracle"] = production[m]
        frame = frame.dropna()
        assert frame.index.max() < pd.Timestamp(TEST_START)
        inside = gate.reindex(frame.index).to_numpy()
        extra = {inside_name: inside, outside_name: ~inside}

        rms = lambda e: round(float(np.sqrt(np.nanmean(e.reindex(frame.index) ** 2))), 3)  # noqa: E731
        input_errors = {"uncorrected": error, **inputs, **{f"anchor 59 blend, {m}": blend_errors[m] for m in families},
                        **{f"G3, {m}": quiet_gated(blend_errors[m], anchor_error, gate) for m in families}}
        block = {
            "n_hours": len(frame),
            "n_hours_inside_gate": int(inside.sum()),
            "gate_hours_by_regime": {r: int((inside & f(frame["observed"].to_numpy())).sum()) for r, f in REGIMES.items()},
            "rmse_newest_input": {name: rms(e) for name, e in input_errors.items()},
            "rmse_newest_input_inside_gate": {name: rms(e.where(gate)) for name, e in input_errors.items()},
            "anchor_59_blend_k": ks,
            "scores_vs_production": {}, "scores_vs_ungated": {}, "scores_vs_anchor_59": {},
            "meets_policy_bar_vs_production": {}, "meets_issue_bar": {},
        }
        for m in families:
            variants = [m, f"{m} anchor 59", f"{m} anchor 59 blend", f"{m} ground", f"{m} G1", f"{m} G2", f"{m} G3", f"{m} oracle"]
            vs_prod = score(frame, ["persistence", *variants], reference=m, extra=extra)
            block["scores_vs_production"][m] = vs_prod
            block["scores_vs_anchor_59"][m] = score(frame, ["persistence", *variants], reference=f"{m} anchor 59", extra=extra)
            block["scores_vs_ungated"][m] = {
                "G1 and G2 vs ground": score(frame, [f"{m} ground", f"{m} G1", f"{m} G2"], reference=f"{m} ground", extra=extra),
                "G3 vs anchor 59 blend": score(frame, [f"{m} anchor 59 blend", f"{m} G3"], reference=f"{m} anchor 59 blend", extra=extra),
            }
            for v in variants[1:7]:
                d = {r: vs_prod[r]["differences"][f"{v} minus {m}"] for r in ("all", "storm (Dst <= -50)", "intense (Dst <= -100)")
                     if vs_prod[r].get("n_hours")}
                overall = d["all"]["mse_change_percent"] <= -2 and d["all"]["rmse_ci95"][1] < 0
                storm = (d["storm (Dst <= -50)"]["mse_change_percent"] <= -3 and d["storm (Dst <= -50)"]["rmse_ci95"][1] < 0
                         and d["all"]["mse_change_percent"] <= 1)
                block["meets_policy_bar_vs_production"][v] = bool(overall or storm)
                block["meets_issue_bar"][v] = bool(d["all"]["mse_change_percent"] <= GATE_BAR_OVERALL and all(
                    d[r]["mse_change_percent_ci95"][0] <= 0 for r in ("storm (Dst <= -50)", "intense (Dst <= -100)") if r in d))
        results[copy_name] = block

    report = {
        "issue": 157,
        "experiment": "newest Dst hour remedies used only in the hours of the causal quiet condition, the raw or issue 59 A "
                      "corrected quick-look hour elsewhere",
        "horizon_hours": 1,
        "models": "production models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, not retrained",
        "data": f"validation {hours[0]} .. {hours[-1]}, table cut before {TEST_START}, test years not used; ground data from the "
                "USGS geomagnetism web service for 2017 to 2020 only, deleted after the run",
        "gate": f"oculstorm.shrink.quiet_condition: dst_lag0 > {QUIET_DST:g}, dst_min24 > {QUIET_MIN24:g} and vbs_mean3 < "
                f"{QUIET_VBS:g}, from the inputs the production models see at t (on the copy the perturbed quick-look dst_lag0 "
                "and dst_min24), never from the target; a missing value is not quiet; fixed in issue 32, nothing fitted here",
        "variants": {
            "anchor 59": "issue 59 variant A everywhere: Dst_in(t) = QL(t) - e_hat(t) (oculstorm.anchor.revision_correction)",
            "anchor 59 blend": "issue 59 variant B everywhere: (1 - k) * anchor 59 + k * F(t | t-1), F the same family's anchor 59 "
                               "forecast issued at t-1, k cross-fitted on the halves",
            "ground": "issue 127 cleaned ground rebuild everywhere: Dst(t-1) + s * (G(t) - G(t-1)), raw QL(t) where the ground "
                      "change is missing (as in reports/experiments/127-ground-anchor-validation.json)",
            "G1": "ground rebuild inside the gate, raw QL(t) outside; raw QL(t) inside where the ground change is missing",
            "G2": "ground rebuild inside the gate, anchor 59 outside; anchor 59 inside where the ground change is missing",
            "G3": "anchor 59 blend inside the gate, anchor 59 outside (F(t | t-1) is the ungated anchor 59 forecast)",
            "oracle": "the settled Dst(t): the ceiling",
        },
        "inputs": {
            "clean": "validation as it is; anchor 59 is then exactly the production input, the ground rebuild and the blend are not",
            "issue 30 copy": f"oculstorm.augment.newest_hour_error, seed {seed}, mean {NEWEST_ERROR[0]:g} nT, sd {NEWEST_ERROR[1]:g} "
                             f"nT, coefficient {NEWEST_ERROR[2]:g}",
        },
        "production": "the production models fed the uncorrected newest hour of the input (QL(t) on the copy)",
        "persistence": "the uncorrected newest hour of the input",
        "scoring_regimes": "by the clean target Dst(t+1), as in oculstorm.metrics.REGIMES, plus inside and outside the gate",
        "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired on the same input", "block_hours": 168,
                      "resamples": 2000, "seed": 0},
        "issue_bar": f"on the issue 30 copy: overall MSE change against production at or below {GATE_BAR_OVERALL:g}% and no storm "
                     "or intense MSE change interval above zero",
        "promising_bar": "retrain policy against production: overall MSE at least 2% lower, or storm MSE at least 3% lower with "
                         "overall at most 1% higher, intervals excluding zero",
        "run": {"ground_cache": "scratch, deleted after the run" if scratch else "given by --ground-cache",
                "cache_files_at_start": cached_at_start, "download_and_input_seconds": download_seconds},
        "results": results,
    }
    report["seconds"] = round(time.time() - started)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    for copy_name, block in results.items():
        print(f"\n== {copy_name}: {block['n_hours']:,} hours, {block['n_hours_inside_gate']:,} inside the gate "
              f"{block['gate_hours_by_regime']}\n  input rmse {block['rmse_newest_input']}")
        for m in families:
            for regime, result in block["scores_vs_production"][m].items():
                if not result["n_hours"]:
                    continue
                print(f"  {regime} ({result['n_hours']:,} h)")
                for d, v in result["differences"].items():
                    print(f"    {d:<36} MSE {v['mse_change_percent']:+8.2f}% {v['mse_change_percent_ci95']}")
            for name, scores in block["scores_vs_ungated"][m].items():
                for regime, result in scores.items():
                    if result["n_hours"]:
                        print(f"  {name} {regime}: " + "  ".join(f"{d} {v['mse_change_percent']:+.2f}% {v['mse_change_percent_ci95']}"
                                                                 for d, v in result["differences"].items()))
        print(f"  policy bar {block['meets_policy_bar_vs_production']}\n  issue bar {block['meets_issue_bar']}")


KYOTO_SETS = {"kyoto3": ("KAK", "HON", "SJG"), "kyoto4": ("KAK", "HON", "SJG", "HER")}


def kyoto_ground(hours: pd.DatetimeIndex, settled: pd.Series, cache: Path) -> dict:
    """Kyoto station rebuilds of the newest Dst hour on `hours` and the checks of their input error (issue 140)."""
    from concurrent.futures import ThreadPoolExecutor

    from oculstorm.ground_dst import (SQ_DAYS, STATIONS_KYOTO, clean_change, dipole_latitude, fit_scale, gin_hourly_series,
                                      hourly_change, kyoto_change, rebuild, remove_sq)
    from oculstorm.ground_input_check import error_stats

    warmup = (hours[0] - pd.Timedelta(days=SQ_DAYS + 8)).strftime("%Y-%m-01")  # Sq days and the previous hour of the first hour
    end = str(hours[-1] + pd.Timedelta(hours=1))
    assert pd.Timestamp(end) <= pd.Timestamp("2021-01-01"), "issue 140 reads the validation years only"
    latitudes = {name: dipole_latitude(*STATIONS_KYOTO[name]) for name in STATIONS_KYOTO}
    with ThreadPoolExecutor(len(STATIONS_KYOTO)) as pool:  # one station per thread, months in order
        fetched = dict(zip(STATIONS_KYOTO, pool.map(lambda n: gin_hourly_series(n, warmup, end, cache), STATIONS_KYOTO)))
    hourly = {name: series for name, (series, _) in fetched.items()}
    data_types = {name: kinds for name, (_, kinds) in fetched.items()}
    cleaned = {}
    for name in STATIONS_KYOTO:  # issue 127 cleaning, unchanged: spikes and Sq on the cosine scaled change
        cosine = np.cos(np.radians(latitudes[name]))
        cleaned[name] = (remove_sq(clean_change(hourly_change(hourly[name]) / cosine)) * cosine).reindex(hours)
    target_change = settled - settled.shift(1)
    halves = [("2017-2018", hours < "2019-01-01"), ("2019-2020", hours >= "2019-01-01")]

    ground, rebuilt, scales = {}, {}, {}
    for set_name, names in KYOTO_SETS.items():
        g = kyoto_change({n: cleaned[n] for n in names}, latitudes)
        ground[set_name] = g
        rebuilt[f"{set_name}, scale 1"] = rebuild(settled, g, 1.0)
        scale = pd.Series(np.nan, index=hours)
        scales[set_name] = {}
        for (fit_name, fit_mask), (score_name, score_mask) in [(halves[0], halves[1]), (halves[1], halves[0])]:
            s = fit_scale(target_change[fit_mask], g[fit_mask])
            scale[score_mask] = s
            scales[set_name][f"fit {fit_name}, score {score_name}"] = round(s, 4)
        rebuilt[f"{set_name}, fitted scale"] = rebuild(settled, g, scale.to_numpy())
    rebuilt["no ground change (Dst(t-1))"] = settled.shift(1)

    errors = {name: r - settled for name, r in rebuilt.items()}
    common = errors["kyoto3, scale 1"].notna()
    checks = {name: error_stats(e, settled) for name, e in errors.items()}
    checks["no ground change (Dst(t-1)), on the kyoto3 hours"] = error_stats(errors["no ground change (Dst(t-1))"].where(common), settled)
    checks["kyoto4, scale 1, on the kyoto3 hours"] = error_stats(errors["kyoto4, scale 1"].where(common), settled)
    in_hours = lambda x: x.reindex(hours)  # noqa: E731
    per_station = {name: {"dipole_latitude": round(latitudes[name], 2),
                          "hourly_means": int(in_hours(hourly[name]).notna().sum()),
                          "changes_after_cleaning": int(cleaned[name].notna().sum()),
                          "corr_cleaned_with_dst_change": round(float(cleaned[name].corr(target_change)), 4),
                          "data_types": sorted(set(data_types[name].values())),
                          "months_without_data": [m for m, c in in_hours(hourly[name]).groupby(hours.to_period("M")).count().items()
                                                  if c == 0]}
                   for name in STATIONS_KYOTO}
    for name in per_station:
        per_station[name]["months_without_data"] = [str(m) for m in per_station[name]["months_without_data"]]
    stations_per_hour = pd.DataFrame({n: cleaned[n] for n in KYOTO_SETS["kyoto4"]}).notna().sum(axis=1)
    alignment = {name: {f"lag {lag}": round(float(g.corr(target_change.shift(-lag))), 4) for lag in (-1, 0, 1)}
                 for name, g in ground.items()}
    return {"rebuilt": rebuilt, "scales": scales, "alignment": alignment, "per_station": per_station, "checks": checks,
            "stations_per_hour": {str(k): int(v) for k, v in stations_per_hour.value_counts().sort_index().items()},
            "coverage": {"hours": len(hours), **{name: int(r.notna().sum()) for name, r in rebuilt.items()}}}


def kyoto_anchor_experiment(out_path: Path, cache: Path | None) -> None:
    """Validation only: production models fed the newest Dst hour rebuilt from the Kyoto stations (issue 140).

    Baseline is production as it runs live: the same models fed the uncorrected quick-look copy of issue 30.
    Candidates are the same models fed Dst_in(t) = Dst(t-1) + s * G(t), G the Kyoto normalised, issue 127
    cleaned change of KAK, HON, SJG (kyoto3, live feasible) or plus HER (kyoto4, offline bound), s = 1 as the
    issue fixes it; the fitted scale is reported for the input only. Where no station has the hour, the
    uncorrected quick-look value is kept.
    """
    import shutil
    import tempfile
    from oculstorm.anchor import revision_correction
    from oculstorm.augment import NEWEST_ERROR, newest_hour_error
    from oculstorm.data import TEST_START, VAL_START, load_hourly
    from oculstorm.metrics import paired_comparison

    started = time.time()
    seed = 12345  # the issue 30 validation copy
    hours = pd.date_range(VAL_START, TEST_START, freq="h", inclusive="left")
    settled = load_hourly()["dst"].reindex(hours).astype(float)
    scratch = cache is None
    if scratch:
        (ROOT / "data" / "raw").mkdir(parents=True, exist_ok=True)
        cache = Path(tempfile.mkdtemp(prefix="ground_kyoto_", dir=ROOT / "data" / "raw"))
    try:
        ground = kyoto_ground(hours, settled, cache)
    finally:
        if scratch:
            shutil.rmtree(cache, ignore_errors=True)
    download_seconds = round(time.time() - started)
    for name, check in ground["checks"].items():
        print(f"{name}: {check}")
    print(f"scales {ground['scales']}\nalignment {ground['alignment']}\nper station {ground['per_station']}")

    error = newest_hour_error(hours, seed)
    inputs = {"anchor 59": error - revision_correction(error)["e_hat"]}
    for set_name in KYOTO_SETS:
        e = ground["rebuilt"][f"{set_name}, scale 1"] - settled
        inputs[f"{set_name} s1"] = e.where(e.notna(), error)
    families = ["gru", "xgboost"]
    raw = validation_predictions(error)
    oracle = validation_predictions()
    runs = {name: validation_predictions(e) for name, e in inputs.items()}
    frame = pd.DataFrame({"observed": raw["observed"], "persistence": raw["persistence"]})
    for m in families:
        frame[m] = raw[m]
        frame[f"{m} oracle"] = oracle[m]
        for name in inputs:
            frame[f"{m} {name}"] = runs[name][m]
    frame = frame.dropna()
    assert frame.index.max() < pd.Timestamp(TEST_START)

    y = frame["observed"].to_numpy()
    comparisons, bar = {}, {}
    for m in families:
        comparisons[m] = {}
        for name in [*inputs, "oracle"]:
            c = paired_comparison(y, frame["persistence"], frame[m], frame[f"{m} {name}"])
            comparisons[m][name] = c
            if name in ("anchor 59", "oracle"):
                continue
            d_all, d_storm = c["all"], c["storm (Dst <= -50)"]
            overall = d_all["mse_change_pct"] <= -2 and d_all["rmse_difference_ci95"][1] < 0
            storm = (d_storm["mse_change_pct"] <= -3 and d_storm["rmse_difference_ci95"][1] < 0
                     and d_all["mse_change_pct"] <= 1)
            bar[f"{m} {name}"] = {"overall": bool(overall), "storm": bool(storm), "passes": bool(overall or storm)}

    def regression(m: str, name: str, regime: str) -> bool:
        """The interval of the MSE change excludes zero on the worse side."""
        return comparisons[m][name][regime]["mse_change_pct_ci95"][0] > 0

    storm_guard = {f"{m} {name}": {"storm regression": regression(m, name, "storm (Dst <= -50)"),
                                   "intense regression": regression(m, name, "intense (Dst <= -100)")}
                   for m in families for name in inputs if name != "anchor 59"}
    passed = {k for k, v in bar.items() if v["passes"]}
    primary = [f"{m} kyoto3 s1" for m in families]
    promising = any(k in passed and not any(storm_guard[k].values()) for k in primary)
    if promising:
        result = "promising"
    elif any(k in passed for k in primary):  # as issue 127: the bar is met overall, but storm or intense hours regress
        result = "needs-human: kyoto3 meets the retrain policy bar overall, but storm or intense hours regress with intervals excluding zero"
    else:
        result = "no-gain"
    report = {
        "issue": 140,
        "title": "Rebuild the newest Dst hour from the Kyoto station set with the Kyoto normalisation and scale 1",
        "horizon_hours": 1,
        "models": "production models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, not retrained",
        "data": f"validation {hours[0]} .. {hours[-1]}, table cut before {TEST_START}, test years not used; ground data from "
                "the INTERMAGNET GIN web service at BGS (publicationState best-avail, which is definitive for these years, not "
                "the first reported real-time minutes), downloaded for 2016-11 to 2020-12 only and deleted after the run",
        "scope": "validation 2017 to 2020 only, as assigned; the issue's step 1 input gate on 2010 to 2016 was not run",
        "recipe": {
            "ground change": "per station the change of the hourly mean H (sqrt(X^2 + Y^2)), issue 127 cleaning unchanged "
                             "(changes above 50 nT after the cosine dropped, minus the median change at the same UT hour of "
                             "the previous 27 days), then G(t) = mean_i(dH_i(t)) / mean_i(cos(dipole latitude_i)) over the "
                             "stations that have hour t (oculstorm.ground_dst.kyoto_change)",
            "kyoto3": "KAK, HON, SJG: the set the real-time service has today",
            "kyoto4": "KAK, HON, SJG, HER: offline upper bound, HER is not on the real-time service now",
            "kakioka minutes": "KAK hourly mean of t:00 to t:50 only, what the live run at about t+1:08 can see",
            "rebuild": "Dst_in(t) = Dst(t-1) + s * G(t) with s = 1; where no station has the hour the uncorrected quick-look "
                       "value of the copy is kept",
            "fitted scale": "s fitted through the origin on one half of validation and applied to the other, input check only",
            "hour convention": "G(t) from the minutes t:00 to t:59 (t:50 for KAK), the OMNI hour labelled t; 45 valid minutes",
        },
        "baseline": f"production: the same models fed the uncorrected issue 30 copy (oculstorm.augment.newest_hour_error, seed "
                    f"{seed}, mean {NEWEST_ERROR[0]:g} nT, sd {NEWEST_ERROR[1]:g} nT, coefficient {NEWEST_ERROR[2]:g}); "
                    "persistence is the uncorrected quick-look value",
        "references": {"anchor 59": "issue 59 variant A correction of the same copy",
                       "oracle": "the settled Dst(t): the ceiling",
                       "issue 127 cleaned (USGS HON, SJG, GUA, fitted scale)": "reports/experiments/127-ground-anchor-validation.json"},
        "per_station": ground["per_station"],
        "stations_per_hour_kyoto4": ground["stations_per_hour"],
        "coverage": ground["coverage"],
        "alignment": ground["alignment"],
        "fitted_scales": ground["scales"],
        "input_error_vs_settled_dst": ground["checks"],
        "rmse_newest_input": {name: round(float(np.sqrt(np.nanmean(e**2))), 3) for name, e in {"uncorrected": error, **inputs}.items()},
        "n_hours": len(frame),
        "comparisons_vs_production": comparisons,
        "bootstrap": {"method": "oculstorm.metrics.paired_comparison", "block_hours": 168, "resamples": 2000, "seed": 0},
        "promising_bar": "retrain policy against production: overall MSE at least 2% lower, or storm MSE at least 3% lower with "
                         "overall at most 1% higher, intervals excluding zero; the issue adds that storm and intense hours must "
                         "not regress with an interval excluding zero (storm_guard), otherwise agents:needs-human as issue 127",
        "meets_retrain_policy_bar": bar,
        "storm_guard": storm_guard,
        "result": result,
    }
    report["seconds"] = {"download_and_inputs": download_seconds, "total": round(time.time() - started)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    print(f"input rmse {report['rmse_newest_input']}")
    for m in families:
        for name, c in comparisons[m].items():
            print(f"{m} {name}: " + "  ".join(f"{r} {v['mse_change_pct']:+.2f}% {v['mse_change_pct_ci95']}" for r, v in c.items()
                                              if v.get("n_hours")))
    print(f"bar {bar}\nstorm guard {storm_guard}\nresult {report['result']}\nwrote {out_path}")


PROVISIONAL_SEEDS = (0, 1, 2)  # XGBoost refits of the production configuration and of the remedies (issue 211)
DST_VERSIONS = ("final", "provisional")  # --dst-version: final is the OMNI table as it is (off), provisional runs issue 211


def offset_terciles(offset: pd.Series, index: pd.DatetimeIndex) -> dict:
    """Masks of `index` by the tercile of the monthly mean of `offset` (provisional minus final Dst) of its month."""
    monthly = offset.groupby(offset.index.to_period("M")).mean()
    low, high = np.quantile(monthly.to_numpy(), [1 / 3, 2 / 3])
    month_mean = monthly.reindex(index.to_period("M")).to_numpy()
    return {
        f"offset tercile low (monthly mean <= {low:.2f} nT)": month_mean <= low,
        f"offset tercile mid ({low:.2f} .. {high:.2f} nT)": (month_mean > low) & (month_mean <= high),
        f"offset tercile high (monthly mean > {high:.2f} nT)": month_mean > high,
    }


def copy_shift(clean: pd.DataFrame, other: pd.DataFrame, models: list[str], extra: dict | None = None,
               n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired change of every model and of persistence from the clean copy to `other`, on the same hours.

    Each copy is scored against its own target; regimes are those of the clean target. All four
    error series (model and persistence on both copies) share the block resamples, so the MSE
    change and the skill change have paired 95% intervals.
    """
    index = clean.index.intersection(other.index)
    a, b = clean.loc[index], other.loc[index]
    y = a["observed"].to_numpy()
    masks = {regime: fn(y) for regime, fn in REGIMES.items()}
    masks |= {k: np.asarray(v, dtype=bool)[clean.index.get_indexer(index)] for k, v in (extra or {}).items()}
    out = {}
    for regime, mask in masks.items():
        if not mask.any():
            out[regime] = {"n_hours": 0}
            continue
        errors = {}
        for m in ["persistence", *models]:
            errors[f"{m} a"] = a[m].to_numpy() - a["observed"].to_numpy()
            errors[f"{m} b"] = b[m].to_numpy() - b["observed"].to_numpy()
        boot = block_bootstrap_rmse(np.zeros(len(index)), errors, mask, n_boot=n_boot, seed=seed)
        col = {k: j for j, k in enumerate(errors)}
        value = {k: float(np.sqrt(np.mean(e[mask] ** 2))) for k, e in errors.items()}
        result = {"n_hours": int(mask.sum())}
        for m in ["persistence", *models]:
            ra, rb = boot[:, col[f"{m} a"]], boot[:, col[f"{m} b"]]
            entry = {"rmse_clean": round(value[f"{m} a"], 4), "rmse_copy": round(value[f"{m} b"], 4),
                     "mse_change_percent": round(100 * (value[f"{m} b"] ** 2 / value[f"{m} a"] ** 2 - 1), 2),
                     "mse_change_percent_ci95": [round(float(v), 2) for v in np.nanpercentile(100 * (rb**2 / ra**2 - 1), [2.5, 97.5])]}
            if m != "persistence":
                pa, pb = boot[:, col["persistence a"]], boot[:, col["persistence b"]]
                sa, sb = 1 - (ra / pa) ** 2, 1 - (rb / pb) ** 2
                entry |= {"skill_clean": round(1 - value[f"{m} a"] ** 2 / value["persistence a"] ** 2, 4),
                          "skill_clean_ci95": [round(float(v), 4) for v in np.nanpercentile(sa, [2.5, 97.5])],
                          "skill_copy": round(1 - value[f"{m} b"] ** 2 / value["persistence b"] ** 2, 4),
                          "skill_copy_ci95": [round(float(v), 4) for v in np.nanpercentile(sb, [2.5, 97.5])],
                          "skill_change_ci95": [round(float(v), 4) for v in np.nanpercentile(sb - sa, [2.5, 97.5])]}
            result[m] = entry
        out[regime] = result
    return out


def cross_fit_bias(frame: pd.DataFrame, m: str, kw: dict) -> tuple[pd.Series, dict]:
    """Issue 60 decaying bias correction of column `m`, w cross-fitted on the two halves of validation."""
    from oculstorm.bias import WEIGHTS, correct

    y = frame["observed"]
    runs = {w: correct(frame[m], y, w, **kw) for w in WEIGHTS}
    halves = [("2017-2018", frame.index < "2019-01-01"), ("2019-2020", frame.index >= "2019-01-01")]
    column, pick = pd.Series(np.nan, index=frame.index), {}
    for (fit_name, fit_rows), (score_name, score_rows) in [(halves[0], halves[1]), (halves[1], halves[0])]:
        w = min(WEIGHTS, key=lambda w: float(np.mean((y[fit_rows] - runs[w][fit_rows]) ** 2)))
        pick[f"fit {fit_name}, score {score_name}"] = w
        column[score_rows] = runs[w][score_rows]
    assert column.notna().all()
    return column, pick


def provisional_experiment(out_path: Path, cache: Path | None = None, seeds=PROVISIONAL_SEEDS) -> None:
    """Issue 211 on validation: Kyoto provisional Dst in place of final Dst, inputs and target alike.

    Copies: (a) clean, (b) provisional, (c) provisional plus the issue 30 newest hour error. Scores the
    production models, persistence and the merged level remedies (issue 60 bias correction A and B,
    issue 59 A anchor correction on copy c, XGBoost refits with --dst-offset-aug 1 and --dst-baseline)
    on every copy. Only 2017 to 2020 is downloaded; the table is cut before the test years.
    """
    import importlib.util

    from oculstorm import kyoto_versions
    from oculstorm.anchor import revision_correction
    from oculstorm.augment import NEWEST_ERROR, newest_hour_error
    from oculstorm.bias import BLOCK_HOURS
    from oculstorm.data import TEST_START, VAL_START, load_hourly, split
    from oculstorm.features import build_features

    spec = importlib.util.spec_from_file_location("train_xgb", ROOT / "scripts" / "train_xgb.py")
    train_xgb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_xgb)

    started = time.time()
    keep = cache is not None
    cache = cache or kyoto_versions.CACHE
    try:
        provisional = kyoto_versions.fetch("dst_provisional", VAL_START, TEST_START, cache)
        final = kyoto_versions.fetch("dst_final", VAL_START, TEST_START, cache)
    finally:
        if not keep:
            kyoto_versions.clean(cache)
    download_seconds = round(time.time() - started)
    hours = provisional.index
    df = load_hourly()
    df = df[df.index < TEST_START]  # nothing of the test years reaches a feature, a fit or a score
    omni = df["dst"].reindex(hours).astype(float)

    # Step 1, gate: the OMNI Dst of the validation years must be the Kyoto final Dst.
    both = omni.notna() & final.notna()
    equal = float((omni[both] == final[both]).mean())
    gate = {"hours_compared": int(both.sum()), "share_equal": round(equal, 6),
            "rmse_nT": round(float(np.sqrt(np.mean((omni[both] - final[both]) ** 2))), 4),
            "missing_final": int(final.isna().sum()), "missing_provisional": int(provisional.isna().sum())}
    reference = omni if equal >= 0.99 else final
    gate["reference"] = "OMNI dst (equal to iSWA dst_final in at least 99% of hours)" if equal >= 0.99 else "iSWA dst_final"
    print("gate:", gate, flush=True)
    offset = (provisional - reference).fillna(0.0)
    if equal < 0.99:
        offset = offset + (final - omni).fillna(0.0)  # moves OMNI to final first, then to provisional
    monthly = offset.groupby(offset.index.to_period("M")).mean()
    difference = {
        "mean": round(float(offset.mean()), 3), "sd": round(float(offset.std()), 3),
        "rmse": round(float(np.sqrt(np.mean(offset**2))), 3),
        "q05_q95": [round(float(v), 2) for v in offset.quantile([0.05, 0.95])],
        "by_year_mean": {str(k): round(float(v), 3) for k, v in offset.groupby(offset.index.year).mean().items()},
        "monthly_mean_range": [round(float(monthly.min()), 2), round(float(monthly.max()), 2)],
        "one_hour_change_rmse": round(float(np.sqrt(np.nanmean(offset.diff() ** 2))), 3),
        "mean_on_final_storm_hours": round(float(offset[reference <= -50].mean()), 3),
        "n_final_storm_hours": int((reference <= -50).sum()),
    }
    print("provisional minus final:", difference, flush=True)

    seed = 12345  # the issue 30 copy
    newest = newest_hour_error(hours, seed)
    copies = {"a clean": {}, "b provisional": {"dst_offset": offset},
              "c provisional plus newest hour error": {"dst_offset": offset, "dst_error": newest}}
    # XGBoost refits on the clean train years, early stopping on clean validation as in production. They run before
    # validation_predictions imports torch: xgboost with several threads after torch crashes on macOS.
    designs = {"refit": ({}, False), "offset_aug": ({}, True), "dst_baseline": ({"dst_baseline": True}, False)}
    fitted, runs = {}, {}
    fit_started = time.time()
    for kind, (features, offset_aug) in designs.items():
        X, y = build_features(df, **features)
        extra = [train_xgb.offset_copies(df, 1, 1)] if offset_aug else []
        for s in seeds:
            t0 = time.time()
            model, _, _ = train_xgb.fit(X, y, params=train_xgb.PARAMS | {"random_state": s}, test=False, extra=extra)
            fitted[f"{kind}_s{s}"] = (model, features)
            runs[f"{kind}_s{s}"] = {"trees": train_xgb.n_trees(model), "seconds": round(time.time() - t0)}
            print(kind, s, runs[f"{kind}_s{s}"], flush=True)
    fit_seconds = round(time.time() - fit_started)

    def refit_predictions(kw: dict) -> pd.DataFrame:
        shifted = df.copy()
        if "dst_offset" in kw:
            shifted["dst"] = shifted["dst"] + kw["dst_offset"].reindex(shifted.index).fillna(0.0).to_numpy(dtype=float)
        out = {}
        tables = {}
        for name, (model, features) in fitted.items():
            key = tuple(sorted(features))
            if key not in tables:
                X, _ = build_features(shifted, **features)
                if "dst_error" in kw:
                    X = newest_hour_features(X, shifted["dst"], kw["dst_error"])
                    if "dst_above_quiet" in X:  # dst_lag0 minus the 27 day level: the newest hour error moves it too
                        X["dst_above_quiet"] = X["dst_above_quiet"] + kw["dst_error"].reindex(X.index).to_numpy(dtype=float)
                tables[key] = split(X)[1]
            X_va = tables[key]
            names = model.get_booster().feature_names
            out[name] = pd.Series(X_va["dst_lag0"].to_numpy() + model.predict(X_va[names]), index=X_va.index)
        frame = pd.DataFrame(out)
        for kind in designs:
            frame[f"xgboost {kind}"] = frame[[f"{kind}_s{s}" for s in seeds]].mean(axis=1)
        return frame

    def kind_columns() -> list[str]:
        return [f"xgboost {kind}" for kind in designs]

    refit_frames = {name: refit_predictions(kw) for name, kw in copies.items()}

    frames = {name: validation_predictions(**kw) for name, kw in copies.items()}
    index = frames["a clean"].index
    for name, frame in frames.items():
        assert frame.index.equals(index), name
        assert frame.index.max() < pd.Timestamp(TEST_START)

    # Issue 59 A on copy c: the newest hour corrected by the error predicted from past revisions.
    est = revision_correction(newest)
    anchored = validation_predictions(newest - est["e_hat"], dst_offset=offset)
    assert anchored.index.equals(index)

    refit_check = {"max_abs_difference_refit_s0_vs_production_clean_nT": round(float(np.max(np.abs(
        refit_frames["a clean"][f"refit_s{seeds[0]}"].reindex(index).to_numpy() - frames["a clean"]["xgboost"].to_numpy()))), 6)}
    print(refit_check, flush=True)

    terciles = offset_terciles(offset, index)
    results, frames_all = {}, {}
    for name, kw in copies.items():
        frame = frames[name].copy()
        refits = refit_frames[name].reindex(index)
        assert refits.notna().all().all(), name
        frame = frame.join(refits[kind_columns()])
        picks = {}
        for m in ("gru", "xgboost"):
            for v, kw_bias in {"bias A": {}, "bias B": {"blocks": BLOCK_HOURS}}.items():
                frame[f"{m} {v}"], picks[f"{m} {v}"] = cross_fit_bias(frame, m, kw_bias)
        if name.startswith("c "):
            for m in ("gru", "xgboost"):
                frame[f"{m} anchor A"] = anchored[m]
        frames_all[name] = frame
        block = {"n_hours": len(frame), "bias_w_chosen": picks, "production_vs_persistence": score(
            frame, ["persistence", "gru", "xgboost"], reference="persistence", extra=terciles), "remedies": {}}
        for m in ("gru", "xgboost"):
            remedies = [f"{m} bias A", f"{m} bias B"] + ([f"{m} anchor A"] if name.startswith("c ") else [])
            block["remedies"][m] = score(frame, ["persistence", m, *remedies], reference=m, extra=terciles)
        # XGBoost refits: each seed mean against the refit of the production configuration (same seeds).
        block["remedies"]["xgboost refits"] = score(frame, ["persistence", *kind_columns()], reference="xgboost refit",
                                                   extra=terciles)
        results[name] = block
        print(f"scored copy {name}", flush=True)

    clean = frames_all["a clean"]
    models = ["gru", "xgboost", *kind_columns(), "gru bias A", "gru bias B", "xgboost bias A", "xgboost bias B"]
    shifts = {name: copy_shift(clean, frames_all[name], models, extra=terciles) for name in list(copies)[1:]}

    # The decision of the issue: does production quiet skill on (b) leave its clean interval, and does a remedy
    # recover at least half of the (b) loss with a clean cost under 1%?
    quiet = "quiet (Dst > -50)"
    loss = {}
    for m, base in (("gru", "gru"), ("xgboost", "xgboost"), ("xgboost refit", "xgboost refit")):
        s = shifts["b provisional"][quiet][base]
        loss[m] = {"skill_clean": s["skill_clean"], "skill_clean_ci95": s["skill_clean_ci95"], "skill_copy": s["skill_copy"],
                   "skill_copy_ci95": s["skill_copy_ci95"], "skill_change_ci95": s["skill_change_ci95"],
                   "copy_skill_outside_clean_interval": bool(s["skill_copy"] < s["skill_clean_ci95"][0]
                                                             or s["skill_copy"] > s["skill_clean_ci95"][1])}

    def mse(frame: pd.DataFrame, col: str, mask=None) -> float:
        e = frame[col].to_numpy() - frame["observed"].to_numpy()
        return float(np.mean(e[mask] ** 2) if mask is not None else np.mean(e**2))

    b_frame = frames_all["b provisional"]
    recovery = {}
    pairs = [("gru", "gru bias A"), ("gru", "gru bias B"), ("xgboost", "xgboost bias A"), ("xgboost", "xgboost bias B"),
             ("xgboost refit", "xgboost offset_aug"), ("xgboost refit", "xgboost dst_baseline")]
    for base, cand in pairs:
        loss_all = mse(b_frame, base) - mse(clean, base)
        recovered = (mse(b_frame, base) - mse(b_frame, cand)) / loss_all if abs(loss_all) > 1e-9 else None
        clean_cost = 100 * (mse(clean, cand) / mse(clean, base) - 1)
        recovery[cand] = {"baseline": base, "mse_loss_b_minus_a_nT2": round(loss_all, 4),
                          "share_of_b_loss_recovered": None if recovered is None else round(recovered, 3),
                          "clean_mse_change_percent": round(clean_cost, 2),
                          "meets_issue_bar": bool(recovered is not None and loss_all > 0 and recovered >= 0.5 and clean_cost < 1)}
    mismatch = any(v["copy_skill_outside_clean_interval"] and v["skill_copy"] < v["skill_clean"] for v in loss.values())
    if not mismatch:
        result = "no-gain"
    elif any(v["meets_issue_bar"] for v in recovery.values()):
        result = "promising"
    else:
        result = "no-gain"

    report = {
        "issue": 211,
        "title": "Kyoto provisional Dst validation copy for the real-time Dst version gap",
        "result": result,
        "split": "validation only, 2017-01-01 .. 2020-12-31; train 1995 .. 2016; the hourly table is cut before 2021, the loader "
                 "refuses any time at or after 2021-01-01, the test years are not downloaded, predicted or scored",
        "horizon_hours": 1,
        "reproduce": "OMP_NUM_THREADS=3 python scripts/compare_models.py --dst-version provisional (needs data/kaggle/omni2_hourly.parquet)",
        "source": {"server": kyoto_versions.HAPI, "datasets": list(kyoto_versions.DATASETS),
                   "requests": "one per calendar month (the server caps a request at 31 days), fill 9999 to NaN, cache deleted after the run"},
        "gate": gate,
        "provisional_minus_final": difference,
        "copies": {
            "a clean": "validation as it is (final Dst)",
            "b provisional": "every Dst value of 2017 to 2020 moved by provisional minus final (validation_predictions(dst_offset=...)), "
                             "inputs and target alike; 2016 hours in the first windows stay final",
            "c provisional plus newest hour error": f"copy b plus oculstorm.augment.newest_hour_error seed {seed} (mean {NEWEST_ERROR[0]:g}, "
                                                    f"sd {NEWEST_ERROR[1]:g}, coefficient {NEWEST_ERROR[2]:g} nT) on the newest Dst hour of "
                                                    "every row; persistence is that newest hour",
        },
        "models": {
            "gru, xgboost": "production models/gru_dst_1h_seed*.pt (seed mean) and models/xgb_dst_1h.ubj, not retrained",
            "bias A, bias B": "issue 60 decaying bias correction (oculstorm.bias), single and 6 h UT blocks, w cross-fitted on 2017-2018 "
                              "and 2019-2020 of the same copy, scored out of fold",
            "anchor A": "issue 59 A on copy c only: newest hour minus e_hat of oculstorm.anchor.revision_correction of the newest hour errors",
            "xgboost refit": f"production configuration (PARAMS of scripts/train_xgb.py) refitted, seeds {list(seeds)}, mean of the seeds; "
                             "the paired baseline of the refits",
            "xgboost offset_aug": "the same with --dst-offset-aug 1 (issue 23)",
            "xgboost dst_baseline": "the same with --dst-baseline (issue 199); on copy c dst_above_quiet carries the newest hour error, "
                                    "the 27 and 60 day quantiles are left without it",
            "fits": "train 1995 .. 2016 on final Dst, early stopping on clean validation as in production, OMP_NUM_THREADS=3",
        },
        "regimes": "oculstorm.metrics.REGIMES by each copy's own target, plus terciles of the monthly mean of provisional minus final "
                   "(by the month of the issue hour); copy shifts use the regimes of the clean target",
        "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired", "block_hours": 168, "resamples": 2000, "seed": 0},
        "decision_rule": "from the issue: if production quiet skill on copy b stays within its clean 95% interval, the version mismatch is "
                         "not part of the live gap (no-gain); otherwise a remedy that recovers at least half of the copy b MSE loss of its "
                         "baseline with a clean MSE cost under 1% is promising",
        "runs": runs,
        "refit_check": refit_check,
        "quiet_skill_production_copy_b": loss,
        "copy_shifts": shifts,
        "recovery_on_copy_b": recovery,
        "results": results,
        "run_time_seconds": {"download": download_seconds, "xgb_fits": fit_seconds, "total": round(time.time() - started)},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"loss": loss, "recovery": recovery}, indent=1))
    print(f"result: {result}; wrote {out_path}")


FEATURE_STACK_SEED = 12345  # the issue 30 validation copy
QUIET_GATE = "causal quiet condition (issue 32 gate)"


def feature_stack_experiment(out_path: Path) -> None:
    """Validation only (issue 207): cross-fit a feature weighted blend of persistence and each model."""
    from oculstorm import stacking
    from oculstorm.augment import NEWEST_ERROR, newest_hour_error
    from oculstorm.data import TEST_START, VAL_START, load_hourly
    from oculstorm.ensemble import combine, fit_weight
    from oculstorm.features import AGE_SOURCES, observation_age
    from oculstorm.metrics import skill
    from oculstorm.shrink import fit_alpha, quiet_condition, shrink

    started = time.time()
    hours = pd.date_range(VAL_START, TEST_START, freq="h", inclusive="left")
    table = load_hourly()
    table = table[table.index < TEST_START]
    ages = pd.DataFrame({name: observation_age(table[column].notna()) for name, column in AGE_SOURCES.items()}, index=table.index)
    extra = ("dst_diff1", "hour_sin", "hour_cos")
    frames = {"clean": validation_predictions(extra=extra),
              "issue 30 copy": validation_predictions(newest_hour_error(hours, FEATURE_STACK_SEED), extra=extra)}
    for name, frame in frames.items():
        frame = frame.join(ages)
        frame["quiet"] = quiet_condition(frame["dst_lag0"], frame["dst_min24"], frame["vbs_mean3"])
        assert frame.index.max() < pd.Timestamp(TEST_START)
        frames[name] = frame
    assert frames["clean"].index.equals(frames["issue 30 copy"].index)
    prediction_seconds = round(time.time() - started)

    families = ["gru", "xgboost"]
    scenarios = {"clean": ("clean", "clean"), "issue 30 copy": ("issue 30 copy", "issue 30 copy"),
                 "fit on the issue 30 copy, score on clean": ("issue 30 copy", "clean")}
    folds_order = [("2017-2018", "2019-2020"), ("2019-2020", "2017-2018")]

    def half(frame: pd.DataFrame, name: str) -> pd.DataFrame:
        return frame[frame.index < "2019-01-01"] if name == "2017-2018" else frame[frame.index >= "2019-01-01"]

    results = {}
    for scenario, (fit_name, score_name) in scenarios.items():
        folds, held_out = {}, []
        for fit_years, score_years in folds_order:
            fit, held = half(frames[fit_name], fit_years), half(frames[score_name], score_years).copy()
            w_ens = fit_weight(fit["observed"], fit["gru"], fit["xgboost"])
            held["ensemble #7"] = combine(held["gru"], held["xgboost"], w_ens)
            fold = {"fit_hours": len(fit), "scored_hours": len(held), "ensemble_gru_weight": w_ens, "shrink_alpha": {},
                    "coefficients": {}, "weight_on_scored_hours": {}}
            for m in families:
                change = (fit[m] - fit["dst_lag0"]).to_numpy()
                model = stacking.fit(fit["observed"], fit["dst_lag0"], change, stacking.meta_features(fit, change))
                alpha = fit_alpha(fit["observed"], fit["dst_lag0"], change, fit["quiet"])
                held_change = (held[m] - held["dst_lag0"]).to_numpy()
                meta = stacking.meta_features(held, held_change)
                w = stacking.weight(model, meta)
                held[f"{m} stacked"] = stacking.blend(held["dst_lag0"], held_change, model, meta)
                held[f"{m} shrink #32"] = shrink(held["dst_lag0"], held_change, alpha, held["quiet"])
                held[f"{m} weight"] = w
                fold["shrink_alpha"][m] = round(alpha, 4)
                fold["coefficients"][m] = stacking.coefficients(model)
                fold["weight_on_scored_hours"][m] = {
                    "mean": round(float(w.mean()), 4), "p05": round(float(np.percentile(w, 5)), 4),
                    "p95": round(float(np.percentile(w, 95)), 4), "share_at_0": round(float(np.mean(w == 0)), 4),
                    "share_at_max": round(float(np.mean(w == stacking.W_MAX)), 4),
                }
            held_out.append(held)
            folds[f"fit {fit_years}, score {score_years}"] = fold
        pooled = pd.concat(held_out).sort_index()
        assert len(pooled) == len(frames[score_name]) and pooled.index.max() < pd.Timestamp(TEST_START)

        y = pooled["observed"].to_numpy()
        quiet = pooled["quiet"].to_numpy()
        main = (y <= -50) & (y < pooled["persistence"].to_numpy())
        subsets = {QUIET_GATE: quiet, MAIN_PHASE: main}
        block = {"n_hours": len(pooled), "n_hours_quiet_gate": int(quiet.sum()), "n_hours_main_phase": int(main.sum()),
                 "folds": folds, "mean_weight_by_subset": {}, "scores": {}, "stacked_vs_other_remedies": {},
                 "skill_vs_persistence": {}, "passes_bar_formula": {}}
        for m in families:
            stacked, shrunk = f"{m} stacked", f"{m} shrink #32"
            change = (pooled[m] - pooled["dst_lag0"]).to_numpy()
            w = pooled[f"{m} weight"].to_numpy()
            block["mean_weight_by_subset"][m] = {
                subset: round(float(w[mask].mean()), 4) for subset, mask in [
                    ("all", np.ones(len(w), dtype=bool)), (QUIET_GATE, quiet), ("predicted change below -1 nT", change < -1),
                    ("predicted change above +1 nT", change > 1), ("storm (Dst <= -50)", y <= -50), (MAIN_PHASE, main)] if mask.any()
            }
            scores = score(pooled, ["persistence", m, shrunk, "ensemble #7", stacked], reference=m, extra=subsets)
            block["scores"][m] = scores
            block["stacked_vs_other_remedies"][m] = {
                ref: {regime: r.get("differences", {}).get(f"{stacked} minus {ref}") for regime, r in
                      score(pooled, [ref, stacked], reference=ref, extra=subsets).items()}
                for ref in (shrunk, "ensemble #7")
            }
            block["skill_vs_persistence"][m] = {
                regime: {v: round(skill(y[mask], pooled[v].to_numpy()[mask], pooled["persistence"].to_numpy()[mask]), 4)
                         for v in (m, shrunk, "ensemble #7", stacked)}
                for regime, mask in [*((r, f(y)) for r, f in REGIMES.items()), *subsets.items()] if mask.any()
            }
            d_all = scores["all"]["differences"][f"{stacked} minus {m}"]
            d_storm = scores["storm (Dst <= -50)"]["differences"][f"{stacked} minus {m}"]
            overall = d_all["mse_change_percent"] <= -2 and d_all["rmse_ci95"][1] < 0
            storm = d_storm["mse_change_percent"] <= -3 and d_storm["rmse_ci95"][1] < 0 and d_all["mse_change_percent"] <= 1
            block["passes_bar_formula"][stacked] = bool(overall or storm)
        results[scenario] = block

    report = {
        "issue": 207,
        "experiment": "feature weighted stacking of persistence and each model: forecast = Dst(t) + w(m_t) * change, "
                      f"w = clip(a . m_t, 0, {stacking.W_MAX:g})",
        "date": time.strftime("%Y-%m-%d"),
        "horizon_hours": 1,
        "models": "production models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, not retrained",
        "data": f"validation {hours[0]} .. {hours[-1]}, table cut before {TEST_START}, test years not used",
        "meta_features": {
            "names": list(stacking.META),
            "definition": "at the issue time t from the inputs as the model saw them: the issue 32 quiet gate "
                          "(oculstorm.shrink.quiet_condition), sign of the predicted change, |change| clipped at "
                          f"{stacking.CHANGE_CLIP:g} nT, vbs_mean3, |dst_diff1|, hour_sin and hour_cos of the UT hour, imf_age and "
                          "plasma_age (oculstorm.features.observation_age, capped at 48 h); a missing vbs_mean3 or dst_diff1 counts as 0",
        },
        "fit": f"ridge least squares of y - Dst(t) on m_j * change, meta features standardized on the fitting half, lambda "
               f"{stacking.LAMBDA:g} on every coefficient but the constant; the clip is applied after the fit",
        "cross_fit": "fit 2017 to 2018 and score 2019 to 2020, then the reverse; scores are on the pooled out of fold hours",
        "comparisons": {
            "production": "the model as it is (w = 1), the baseline of the promising bar",
            "shrink #32": "issue 32 single alpha on the quiet gate hours, refitted on the same fitting half and the same inputs",
            "ensemble #7": "issue 7 global GRU plus XGBoost grid weight, refitted on the same fitting half and the same inputs",
        },
        "inputs": {
            "clean": "validation as it is",
            "issue 30 copy": f"oculstorm.augment.newest_hour_error seed {FEATURE_STACK_SEED}, AR(1) mean {NEWEST_ERROR[0]:g} nT, "
                             f"sd {NEWEST_ERROR[1]:g} nT, coefficient {NEWEST_ERROR[2]:g} on the newest Dst hour of every forecast; "
                             "persistence, the models and the meta features see it, the target is clean",
            "fit on the issue 30 copy, score on clean": "coefficients fitted on the copy, applied to clean inputs: the cost if the "
                                                        "live regime is assumed wrongly",
            "not_run": "issue 124 live statistics copy: its generator is not on main (issue 124 closed as no-gain)",
        },
        "scoring_regimes": "by the observed target Dst, as in oculstorm.metrics.REGIMES, plus the quiet gate and the main phase "
                           "(storm target below the persistence value)",
        "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired against the production model of the same family",
                      "block_hours": 168, "resamples": 2000, "seed": 0},
        "promising_bar": "retrain policy on the pooled out of fold clean hours: overall MSE at least 2% lower, or storm MSE at least "
                         "3% lower with overall at most 1% higher, intervals excluding zero; passes_bar_formula applies the same "
                         "formula to every scenario, promising is the clean one",
        "results": results,
        "promising": results["clean"]["passes_bar_formula"],
    }
    report["seconds"] = {"predictions": prediction_seconds, "total": round(time.time() - started)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1) + "\n")

    for scenario, block in results.items():
        print(f"\n== {scenario}: {block['n_hours']:,} hours, {block['n_hours_quiet_gate']:,} quiet gate, "
              f"{block['n_hours_main_phase']:,} main phase")
        for name, fold in block["folds"].items():
            print(f"  {name}: alpha {fold['shrink_alpha']}  ensemble w {fold['ensemble_gru_weight']}")
            for m in families:
                print(f"    {m} coef {fold['coefficients'][m]}  weight {fold['weight_on_scored_hours'][m]}")
        for m in families:
            print(f"  {m} mean weight {block['mean_weight_by_subset'][m]}")
            for regime, result in block["scores"][m].items():
                if not result["n_hours"]:
                    continue
                print(f"  {regime} ({result['n_hours']:,} h): " + "  ".join(f"{k} {r['value']:.3f}" for k, r in result["rmse"].items()))
                for d, v in result["differences"].items():
                    print(f"    {d:<36} MSE {v['mse_change_percent']:+6.2f}% {v['mse_change_percent_ci95']}  "
                          f"RMSE {v['rmse_value']:+.4f} {v['rmse_ci95']}")
        print(f"  passes the bar formula {block['passes_bar_formula']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--horizon", type=int, default=HORIZON, choices=HORIZONS, help="hours ahead")
    parser.add_argument("--storm-weight", type=float, help="also compare the storm-weighted runs with this weight")
    parser.add_argument("--ensemble", action="store_true", help="validation only: fit and score GRU plus XGBoost weights at 1 hour")
    parser.add_argument("--shrink", action="store_true", help="validation only: cross-fit a shrink factor for the predicted change in quiet conditions at 1 hour")
    parser.add_argument("--shrink-bins", choices=["size", "sign"], default="size", help="with --shrink: size runs issue 32 (one alpha and |change| bins), sign runs issue 206 (alpha_down and alpha_up, with and without a flat bin)")
    parser.add_argument("--bias-correct", action="store_true", help="validation only: cross-fit a decaying average bias correction of the forecasts at 1 hour")
    parser.add_argument("--anchor-correct", action="store_true", help="validation only: correct the unsettled newest Dst hour by the error predicted from past revisions at 1 hour")
    parser.add_argument("--gate", choices=GATES, default="none", help="with --anchor-correct: quiet uses the newest hour remedies only in the causal quiet condition of issue 32 (issue 157, validation only, downloads USGS ground data)")
    parser.add_argument("--live-replay-anchor", action="store_true", help="validation pass-through of the newest Dst hour, then replay the issue 59 correction on the archived live log (issue 131)")
    parser.add_argument("--symh-trend", action="store_true", help="validation only: XGBoost with and without the end of hour SYM-H features, seeds 0 1 2 (issue 120)")
    parser.add_argument("--sw-end", action="store_true", help="validation only: XGBoost with and without the end of hour solar wind drivers, also on top of SYM-H, seeds 0 1 2 (issue 190)")
    parser.add_argument("--monitor-position", action="store_true", help="validation only: XGBoost with and without the L1 monitor position, seeds 0 1 2 (issue 135)")
    parser.add_argument("--hp30-driver", action="store_true", help="validation only: XGBoost with and without the GFZ Hp30 features, variants A and B, seeds 0 1 2 (issue 136)")
    parser.add_argument("--no-realtime-copy", action="store_true", help="with --hp30-driver: score clean validation only, skip the real-time ACE copy")
    parser.add_argument("--ground-anchor", action="store_true", help="validation only: rebuild the unsettled newest Dst hour from the settled previous hour plus a USGS ground change at 1 hour")
    parser.add_argument("--ground-variant", choices=sorted(GROUND_VARIANTS), default="specified", help="ground series the --ground-anchor input gate and models use: specified (issue 119 as written) or cleaned (issue 127, pre-registered)")
    parser.add_argument("--kyoto-anchor", action="store_true", help="validation only: rebuild the unsettled newest Dst hour from the Kyoto stations of INTERMAGNET with scale 1 at 1 hour (issue 140)")
    parser.add_argument("--feature-stack", action="store_true", help="validation only: cross-fit a feature weighted blend of persistence and each production model at 1 hour (issue 207)")
    parser.add_argument("--ground-cache", type=Path, help="keep the hourly USGS ground means for --ground-anchor or --anchor-correct --gate quiet, or the Kyoto station means for --kyoto-anchor, in DIR (default: a scratch directory under data/raw/, deleted after the run)")
    parser.add_argument("--dst-version", choices=DST_VERSIONS, default="final", help="validation only: provisional scores the production models and the merged level remedies on a copy with Kyoto provisional Dst in place of final Dst, inputs and target (issue 211, downloads from the CCMC iSWA HAPI server); final, the default, is off")
    parser.add_argument("--kyoto-cache", type=Path, help="with --dst-version provisional: keep the monthly HAPI files in DIR (default: data/raw/kyoto_versions, deleted after the run)")
    parser.add_argument("--out", type=Path, help="report of --ensemble, --shrink, --bias-correct, --anchor-correct, --symh-trend, --monitor-position, --kyoto-anchor or --ground-anchor (default reports/experiments/7-gru-xgb-ensemble.json, 32-shrink.json, 60-decaying-bias.json, 59-anchor-correction.json, 120-symh-trend.json, 135-monitor-position.json, 140-kyoto-stations-anchor.json or 119-ground-anchor.json)")
    args = parser.parse_args()
    if args.dst_version == "provisional":
        provisional_experiment(args.out or REPORTS / "experiments" / "211-provisional-dst-copy.json", args.kyoto_cache)
        return
    if args.feature_stack:
        feature_stack_experiment(args.out or REPORTS / "experiments" / "207-feature-weighted-stacking.json")
        return
    if args.ensemble:
        ensemble_experiment(args.out or REPORTS / "experiments" / "7-gru-xgb-ensemble.json")
        return
    if args.shrink and args.shrink_bins == "sign":
        sign_shrink_experiment(args.out or REPORTS / "experiments" / "206-sign-shrink.json")
        return
    if args.shrink:
        shrink_experiment(args.out or REPORTS / "experiments" / "32-shrink.json")
        return
    if args.bias_correct:
        bias_experiment(args.out or REPORTS / "experiments" / "60-decaying-bias.json")
        return
    if args.anchor_correct and args.gate == "quiet":
        gated_anchor_experiment(args.out or REPORTS / "experiments" / "157-quiet-gated-anchor.json", args.ground_cache)
        return
    if args.anchor_correct:
        anchor_experiment(args.out or REPORTS / "experiments" / "59-anchor-correction.json")
        return
    if args.live_replay_anchor:
        live_replay_experiment(args.out or REPORTS / "experiments" / "131-live-replay-anchor.json")
        return
    if args.symh_trend:
        symh_experiment(args.out or REPORTS / "experiments" / "120-symh-trend.json")
        return
    if args.sw_end:
        sw_end_experiment(args.out or REPORTS / "experiments" / "190-sw-end-of-hour.json")
        return
    if args.monitor_position:
        position_experiment(args.out or REPORTS / "experiments" / "135-monitor-position.json")
        return
    if args.hp30_driver:
        hp30_experiment(args.out or REPORTS / "experiments" / "136-hp30-ground-driver.json", realtime=not args.no_realtime_copy)
        return
    if args.kyoto_anchor:
        kyoto_anchor_experiment(args.out or REPORTS / "experiments" / "140-kyoto-stations-anchor.json", args.ground_cache)
        return
    if args.ground_anchor:
        default = "127-ground-anchor-validation.json" if args.ground_variant == "cleaned" else "119-ground-anchor.json"
        ground_anchor_experiment(args.out or REPORTS / "experiments" / default, args.ground_cache, args.ground_variant)
        return
    h = args.horizon

    frame = load(h, 1.0)
    pairs = [("gru", "xgboost")]
    if args.storm_weight:
        weighted = load(h, args.storm_weight).drop(columns=["observed", "persistence"])
        frame = frame.join(weighted, how="inner")
        pairs += [("xgboost weighted", "xgboost"), ("gru weighted", "gru"), ("gru weighted", "xgboost weighted")]
    models = [c for c in frame.columns if c != "observed"]
    y = frame["observed"].to_numpy()

    out = {"horizon_hours": h, "storm_weight": args.storm_weight, "test_hours": len(frame),
           "block_hours": 168, "resamples": 2000, "regimes": {}}
    for regime, mask_fn in REGIMES.items():
        mask = mask_fn(y)
        boot = block_bootstrap_rmse(y, {m: frame[m] for m in models}, mask)
        col = {m: j for j, m in enumerate(models)}
        result = {"n_hours": int(mask.sum()), "rmse": {}, "differences": {}}
        for m in models:
            result["rmse"][m] = {"value": round(rmse(y[mask], frame[m].to_numpy()[mask]), 3), "ci95": interval(boot[:, col[m]])}
        for a, b in pairs:
            diff = boot[:, col[a]] - boot[:, col[b]]
            low, high = interval(diff)
            result["differences"][f"{a} minus {b}"] = {
                "value": round(result["rmse"][a]["value"] - result["rmse"][b]["value"], 3),
                "ci95": [low, high],
                "significant": bool(low > 0 or high < 0),
                "share_first_better": round(float(np.nanmean(diff < 0)), 3),
            }
        out["regimes"][regime] = result

    print(f"horizon {h}h, {len(frame):,} test hours, RMSE in nT with 95% block bootstrap intervals")
    for regime, result in out["regimes"].items():
        print(f"\n{regime}  ({result['n_hours']:,} hours)")
        for m, r in result["rmse"].items():
            print(f"  {m:<18} {r['value']:7.2f}  [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]")
        for name, d in result["differences"].items():
            flag = "significant" if d["significant"] else "not significant"
            print(f"  {name:<36} {d['value']:+6.2f}  [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]  {flag}")
    (REPORTS / f"comparison{suffix(h)}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
