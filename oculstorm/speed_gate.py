"""Per hour DSCOVR flow speed quality gate from the one minute data (issue 114).

Usage: python -m oculstorm.speed_gate [--out reports/experiments/114-dscovr-speed-gate.json] [--keep]
Reads : data/kaggle/omni2_hourly.parquet, the production 1 hour models, the SWPC monthly ACE files
        and the NCEI DSCOVR one minute files of oculstorm/realtime_inputs.py for 2017 to 2020
        (streamed, deleted at the end unless --keep)
Writes: the JSON report

Validation only, inference only. The reference is copy (a) of issue 90: DSCOVR first, ACE real-time
block fallback, delayed 1 hour. The gate judges every hour whose speed comes from DSCOVR, in time
order, with three checks that need no second monitor:

- fewer than `min_minutes` accepted one minute speed samples in the hour,
- a within hour standard deviation of those samples above `max_std` km/s,
- a jump of more than `max_jump` km/s against the last accepted speed (at most `max_age` hours old)
  while |Bt(t) - Bt(t-1)| stays below `b_jump` nT (a real shock moves both). When Bt is missing at
  t or t-1 the field change is unknown and the jump check does not reject the hour.

A failing hour gets the ACE real-time speed of the hour (variant `ace_fill`), else the last accepted
speed up to `max_age` hours old, else NaN. Hours whose speed already comes from ACE are not judged
and count as accepted. Pressure and electric field are recomputed with the formulas of
oculstorm/live.py. Everything at hour t uses hour t and earlier only.

The setting is chosen by cross fit: the grid is ranked on 2017 to 2018 and the choice scored on
2019 to 2020, and the reverse. A setting whose storm MSE on the fit years is worse than the
reference with a bootstrap interval above zero is not eligible. Nothing here changes the live forecast.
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
from .data import ROOT, VAL_START, load_hourly
from .features import SOLAR_WIND
from .metrics import REGIMES

OUT = ROOT / "reports" / "experiments" / "114-dscovr-speed-gate.json"
MAX_AGE = 3  # hours an accepted speed may be carried forward, and how far back the jump check looks
GRID = {"max_std": (15.0, 30.0), "min_minutes": (10, 30), "max_jump": (40.0, 80.0), "b_jump": (2.0,)}
FOLDS = {"fit_2017_2018_score_2019_2020": (("2017", "2018"), ("2019", "2020")),
         "fit_2019_2020_score_2017_2018": (("2019", "2020"), ("2017", "2018"))}
STOP_SHARE = 0.01  # the issue stops when fewer than 1% of the hours fail


def setting_name(max_std: float, min_minutes: int, max_jump: float, b_jump: float) -> str:
    return f"std{max_std:g}_min{min_minutes}_jump{max_jump:g}_b{b_jump:g}"


def settings() -> dict[str, dict]:
    """Every grid setting by name."""
    keys = list(GRID)
    return {setting_name(*values): dict(zip(keys, values)) for values in itertools.product(*GRID.values())}


def speed_gate(speed, minutes, spread, bt, judged, max_std: float, min_minutes: int, max_jump: float,
               b_jump: float, max_age: int = MAX_AGE) -> tuple[np.ndarray, np.ndarray]:
    """Gate decisions and the carry forward value of every hour, in one causal pass.

    `speed`, `minutes` (accepted minutes), `spread` (minute std), `bt` are hourly arrays in time
    order; `judged` marks the hours the gate decides (DSCOVR sourced speed). Returns `failed`
    (True where a judged hour fails) and `carried` (the last accepted speed from an earlier hour at
    most `max_age` hours old, else NaN). Both at index t depend on indices <= t only.
    """
    speed, minutes, spread, bt = (np.asarray(a, dtype=float) for a in (speed, minutes, spread, bt))
    judged = np.asarray(judged, dtype=bool)
    n = len(speed)
    failed = np.zeros(n, dtype=bool)
    carried = np.full(n, np.nan)
    last_value, last_hour = np.nan, -10**9
    for i in range(n):
        recent = i - last_hour <= max_age
        if recent:
            carried[i] = last_value
        v = speed[i]
        if not np.isfinite(v):
            continue
        fail = False
        if judged[i]:
            fail = not (minutes[i] >= min_minutes) or (np.isfinite(spread[i]) and spread[i] > max_std)
            if not fail and recent and i > 0:
                db = abs(bt[i] - bt[i - 1])
                fail = abs(v - last_value) > max_jump and np.isfinite(db) and db < b_jump
        failed[i] = fail
        if not fail:
            last_value, last_hour = v, i
    return failed, carried


def gated_copy(merged: pd.DataFrame, quality: pd.DataFrame, ace: pd.DataFrame, plasma_from_ace: pd.Series,
               ace_fill: bool, max_age: int = MAX_AGE, **setting) -> tuple[pd.DataFrame, pd.Series]:
    """Copy (a) `merged` with the flow speed of failing hours replaced; returns the table and the failed mask.

    Fill order for a failing hour: the ACE real-time speed of the same hour (when `ace_fill`), else
    the last accepted speed up to `max_age` hours old, else NaN.
    """
    index = merged.index
    quality = quality.reindex(index)
    judged = (~plasma_from_ace.reindex(index).fillna(False).astype(bool)) & merged["flow_speed"].notna()
    failed, carried = speed_gate(merged["flow_speed"], quality["speed_minutes"].fillna(0.0), quality["speed_std"],
                                 merged["b_mag_avg"], judged, max_age=max_age, **setting)
    fill = pd.Series(carried, index=index)
    if ace_fill:
        fill = ace["flow_speed"].reindex(index).where(lambda s: s.notna(), fill)
    out = merged.copy()
    failed = pd.Series(failed, index=index)
    out.loc[failed, "flow_speed"] = fill[failed]
    out["flow_pressure"] = 2e-6 * out["proton_density"] * out["flow_speed"] ** 2
    out["electric_field"] = -out["flow_speed"] * out["bz_gsm"] * 1e-3
    return out[SOLAR_WIND], failed


def fail_shares(failed: pd.Series, dst: pd.Series) -> dict:
    """Share of hours that fail, overall and by the Dst regime of the hour the speed reaches the model."""
    failed = failed.reindex(dst.index).fillna(False).astype(bool).to_numpy()
    y = dst.to_numpy()
    out = {}
    for regime, mask_fn in REGIMES.items():
        mask = mask_fn(y) & np.isfinite(y)
        out[regime] = {"hours": int(mask.sum()), "failed": int(failed[mask].sum()),
                       "share": round(float(failed[mask].mean()), 4) if mask.any() else None}
    return out


def years_mask(index: pd.DatetimeIndex, years) -> np.ndarray:
    return np.isin(index.year.astype(str), list(years))


def choose(frame: pd.DataFrame, reference: str, names: list[str], rows: np.ndarray) -> tuple[str, dict]:
    """The eligible setting with the lowest overall MSE on `rows`; the reference when none beats it.

    Not eligible: storm MSE worse than the reference with a 95% interval above zero on `rows`.
    """
    scores = rt.score(frame, reference, names, rows)
    ranking = {}
    for name in names:
        storm = scores["storm (Dst <= -50)"].get("differences", {}).get(f"{name} minus {reference}", {})
        low = (storm.get("mse_change_percent_ci95") or [None])[0]
        ranking[name] = {"mse_change_percent_all": scores["all"]["differences"][f"{name} minus {reference}"]["mse_change_percent"],
                         "mse_change_percent_storm": storm.get("mse_change_percent"),
                         "eligible": not (low is not None and low > 0)}
    eligible = {n: r["mse_change_percent_all"] for n, r in ranking.items() if r["eligible"]}
    best = min(eligible, key=eligible.get) if eligible else reference
    if best != reference and eligible[best] >= 0:
        best = reference
    return best, ranking


def cross_fit(frame: pd.DataFrame, reference: str, names: list[str], label: str) -> tuple[pd.Series, dict]:
    """The cross fit forecast: on each half the setting chosen on the other half."""
    out = frame[reference].copy()
    folds = {}
    for fold, (fit, held) in FOLDS.items():
        best, ranking = choose(frame, reference, names, years_mask(frame.index, fit))
        rows = years_mask(frame.index, held)
        out[rows] = frame[best].to_numpy()[rows]
        folds[fold] = {"chosen": best, "fit_years_ranking": ranking}
    return out.rename(label), folds


def run(args) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    from live_forecast import predict_gru, predict_xgb

    started = time.time()
    hourly_cache = args.dscovr_cache / "dscovr_hourly_quality.csv"
    try:
        files = rt.download(args.cache)
        ace_megabytes = sum(p.stat().st_size for p in files) / 1e6
        ace = rt.load_ace(args.cache)
        if hourly_cache.exists():
            dscovr = pd.read_csv(hourly_cache, index_col=0, parse_dates=True)
            dscovr_source = json.loads((args.dscovr_cache / "source.json").read_text())
            dscovr_source["reused_hourly_cache"] = True
        else:
            dscovr, dscovr_source = rt.load_dscovr(args.dscovr_cache, args.workers, quality=True)
            if args.keep:
                dscovr.to_csv(hourly_cache)
                (args.dscovr_cache / "source.json").write_text(json.dumps(dscovr_source))
    finally:
        if not args.keep:
            shutil.rmtree(args.cache, ignore_errors=True)
            shutil.rmtree(args.dscovr_cache, ignore_errors=True)
    download_seconds = round(time.time() - started)

    quality = dscovr[rt.SPEED_QUALITY]
    merged, used = rt.merge_primary(dscovr[SOLAR_WIND], ace)
    reference = "dscovr_ace_delay1h"
    raw = {reference: merged}
    failed = {}
    grid = settings()
    for variant, ace_fill in (("ace_fill", True), ("no_ace_fill", False)):
        for name, setting in grid.items():
            raw[f"{variant}_{name}"], failed[name] = gated_copy(merged, quality, ace, used["plasma"], ace_fill, **setting)
    copies = {k: rt.delayed(v, 1) for k, v in raw.items()}
    omni = rt.validation_table(load_hourly())
    tables = {k: rt.with_solar_wind(omni, v) for k, v in copies.items()}

    # Gate statistics: fail shares by the regime of the hour the delayed speed reaches the model.
    dst = omni["dst"]
    gate_stats = {}
    for name in grid:
        delayed_failed = rt.delayed(failed[name].astype(float).to_frame(), 1).iloc[:, 0].fillna(0.0).astype(bool)
        speed_stats = {k: rt.difference_statistics(omni, copies[f"{k}_{name}"] if k != reference else copies[reference], "flow_speed")
                       for k in (reference, "ace_fill", "no_ace_fill")}
        on_failed = {k: rt.difference_statistics(omni, copies[f"{k}_{name}"] if k != reference else copies[reference], "flow_speed",
                                                 delayed_failed) for k in (reference, "ace_fill", "no_ace_fill")}
        gate_stats[name] = {"fail_share_by_regime": fail_shares(delayed_failed, dst),
                            "fail_share_of_dscovr_judged_hours": round(float(failed[name].sum() / max(
                                ((~used["plasma"]) & merged["flow_speed"].notna()).sum(), 1)), 4),
                            "flow_speed_vs_omni_all_hours": speed_stats,
                            "flow_speed_vs_omni_failed_hours": on_failed,
                            "failed_by_year": {str(y): int(v) for y, v in failed[name].groupby(failed[name].index.year).sum().items()}}
    max_share = max(s["fail_share_by_regime"]["all"]["share"] for s in gate_stats.values())

    report = {
        "issue": 114,
        "title": "Per hour DSCOVR flow speed quality gate from the one minute data",
        "split": f"validation only, {VAL_START} .. 2020-12-31; no training; the table is cut to these years before any model call",
        "horizon_hours": 1,
        "command": "python -m oculstorm.speed_gate",
        "source": {"dscovr": {"url": rt.DSCOVR_URL, "version": "the earliest processing time (p...) of each day", **dscovr_source},
                   "ace": {"url": rt.BASE_URL, "files": len(files), "megabytes": round(ace_megabytes, 2)},
                   "user_agent": rt.USER_AGENT, "kept": bool(args.keep), "download_and_read_seconds": download_seconds},
        "configuration": {
            "models": "models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, loaded by scripts/live_forecast.py",
            "reference": "(a) of issue 90: DSCOVR first, ACE real-time block fallback, delayed 1 hour, ungated",
            "dscovr_minutes": "as issue 90: overall_quality 0, fill_flag 0, backfill_flag 0; hourly mean needs "
                              f"{rt.MIN_MINUTES} minutes (MIN_MINUTES of oculstorm/live.py)",
            "gate": "judged: hours whose speed comes from DSCOVR. Fail if accepted speed minutes < min_minutes, or minute std > "
                    f"max_std, or |V - V_last_accepted| > max_jump with V_last_accepted at most {MAX_AGE} h old while "
                    "|Bt(t) - Bt(t-1)| < b_jump (Bt of copy (a); unknown Bt change never rejects). Causal, one pass in time order.",
            "fill": {"ace_fill": f"ACE real-time speed of the hour, else last accepted speed up to {MAX_AGE} h old, else NaN",
                     "no_ace_fill": f"last accepted speed up to {MAX_AGE} h old, else NaN (single monitor variant)"},
            "derived": "flow_pressure = 2e-6 * n * V^2, electric_field = -V * Bz * 1e-3, recomputed, as oculstorm/live.py",
            "grid": {k: list(v) for k, v in GRID.items()},
            "selection": "cross fit: rank the grid on the fit years by overall MSE against (a); not eligible when the storm MSE "
                         "change has a 95% interval above zero on the fit years; keep (a) when no eligible setting lowers overall "
                         "MSE; score the choice on the other years; both halves joined",
            "folds": {k: {"fit": list(f), "score": list(s)} for k, (f, s) in FOLDS.items()},
        },
        "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired", "block_hours": 168, "resamples": 2000, "seed": 0,
                      "intervals": "95%; differences are candidate minus reference for the same model"},
        "gate_statistics": gate_stats,
        "max_fail_share_all_hours": max_share,
    }
    if max_share < STOP_SHARE:
        report["stopped"] = f"every setting fails fewer than {STOP_SHARE:.0%} of the hours; models not scored, as the issue says"
    else:
        frames = {"xgb": rt.forecast_frame(tables, predict_xgb, 1),
                  "gru": rt.forecast_frame(tables, lambda t: predict_gru(t).mean(axis=1), 1)}
        hours = frames["xgb"].index
        report["issue_hours"] = len(hours)
        report["scores"], report["cross_fit"] = {}, {}
        for model, frame in frames.items():
            report["cross_fit"][model] = {}
            crossfit_names = []
            for variant in ("ace_fill", "no_ace_fill"):
                names = [f"{variant}_{n}" for n in grid]
                column, folds = cross_fit(frame, reference, names, f"crossfit_{variant}")
                frame[column.name] = column
                crossfit_names.append(column.name)
                report["cross_fit"][model][variant] = folds
            report["scores"][model] = {
                "cross_fit_against_reference": rt.score(frame, reference, crossfit_names),
                "against_persistence": rt.score(frame, "persistence", [reference, *crossfit_names]),
                "every_setting_full_period_in_sample": rt.score(frame, reference, [c for c in frame.columns if c.startswith(
                    ("ace_fill_", "no_ace_fill_"))]),
            }
    report["seconds"] = round(time.time() - started)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    for name, s in gate_stats.items():
        print(name, {r: v["share"] for r, v in s["fail_share_by_regime"].items()},
              {k: v.get("std_difference") for k, v in s["flow_speed_vs_omni_all_hours"].items()})
    for model, parts in report.get("scores", {}).items():
        print(f"\n{model}", {v: f["chosen"] for v, fs in report["cross_fit"][model].items() for f in fs.values()})
        for regime, r in parts["cross_fit_against_reference"].items():
            for d, v in r.get("differences", {}).items():
                print(f"  {regime} ({r['n_hours']:,} h) {d}: MSE {v['mse_change_percent']:+.2f}% {v['mse_change_percent_ci95']}")
    print(f"\n-> {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path, default=rt.CACHE, help="folder for the monthly ACE files")
    parser.add_argument("--dscovr-cache", type=Path, default=rt.DSCOVR_CACHE, help="folder for the daily DSCOVR files")
    parser.add_argument("--workers", type=int, default=rt.WORKERS, help="parallel DSCOVR day downloads")
    parser.add_argument("--keep", action="store_true", help="do not delete the downloaded files at the end")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
