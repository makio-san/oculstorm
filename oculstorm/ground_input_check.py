"""Input check of the cleaned ground rebuild of the newest Dst hour on 2010 to 2016 (issue 127, step 1).

The station cleaning of issue 119 (`oculstorm.ground_dst`: drop changes above SPIKE_LIMIT nT,
subtract the causal Sq median of the previous SQ_DAYS days, station mean) was chosen on the
validation hours. Issue 127 fixes it before the run and checks it on training years it was not
chosen on. Only the ground input is scored against the settled OMNI Dst(t); no model is run and
nothing at or after VAL_START is read.

    python -m oculstorm.ground_input_check [--cache DIR] [--out PATH]

The pre-registered gate: the cleaned rebuild passes only if (a) its overall RMSE is below the
3.214 nT of issue 59 and (b) its storm hour (Dst <= -50) RMSE is not above that of Dst(t-1) alone,
on the same hours.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from oculstorm import ground_dst
from oculstorm.metrics import REGIMES

ROOT = Path(__file__).resolve().parents[1]
START, END = "2010-01-01", "2017-01-01"  # scored hours [START, END), training years only
WARMUP_DAYS = 35  # downloaded before START so the first scored hours have their Sq days and previous hour
FOLDS = {"2010-2012": ("2010-01-01", "2013-01-01"), "2013-2016": ("2013-01-01", "2017-01-01")}
ANCHOR_59_INPUT_RMSE = 3.214  # nT, reports/experiments/59-anchor-correction.json, issue 30 copy
DATA_TYPE = "variation"  # the service default (adjusted) has no values before 2017; variation is the closest archive
MIN_STATION_COVERAGE = 0.5  # a station with fewer hourly means over the scored hours stops the run
CLEANED, SPECIFIED, PREVIOUS = "stations cleaned", "stations as specified", "no ground change (Dst(t-1))"


def cleaned_changes(changes: dict[str, pd.Series], latitudes: dict[str, float]) -> dict[str, pd.Series]:
    """Per station: drop spikes and remove Sq on the cosine scaled change, then undo the cosine (as in issue 119)."""
    out = {}
    for name, change in changes.items():
        cosine = np.cos(np.radians(latitudes[name]))
        out[name] = ground_dst.remove_sq(ground_dst.clean_change(change / cosine)) * cosine
    return out


def cross_fitted_rebuild(settled: pd.Series, change: pd.Series, folds: dict = FOLDS) -> tuple[pd.Series, dict]:
    """Rebuild with the scale fitted on one block of years and applied to the other, both ways."""
    target_change = settled - settled.shift(1)
    scale = pd.Series(np.nan, index=settled.index)
    scales = {}
    masks = {name: (settled.index >= a) & (settled.index < b) for name, (a, b) in folds.items()}
    names = list(masks)
    for fit_name in names:
        score_name = next(n for n in names if n != fit_name)
        s = ground_dst.fit_scale(target_change[masks[fit_name]], change[masks[fit_name]])
        scale[masks[score_name]] = s
        scales[f"fit {fit_name}, score {score_name}"] = round(s, 4)
    return ground_dst.rebuild(settled, change, scale.to_numpy()), scales


def finite(value: float, digits: int = 3) -> float | None:
    """Rounded value, or None when it is not finite (JSON has no NaN)."""
    return round(float(value), digits) if np.isfinite(value) else None


def error_stats(error: pd.Series, settled: pd.Series) -> dict:
    """RMSE, bias and lag 1 autocorrelation of the error by regime of the settled Dst(t)."""
    out = {}
    for regime, mask_fn in REGIMES.items():
        mask = pd.Series(mask_fn(settled.to_numpy()), index=settled.index) & error.notna()
        if not mask.any():
            out[regime] = {"n_hours": 0}
            continue
        e = error[mask]
        out[regime] = {"n_hours": int(mask.sum()), "rmse": round(float(np.sqrt(np.mean(e**2))), 3),
                       "bias": round(float(e.mean()), 3),
                       "lag1_autocorrelation": finite(error.where(mask).autocorr(1))}
    return out


def gate(errors: dict[str, pd.Series], settled: pd.Series) -> dict:
    """The pre-registered gate of issue 127 on the hours the cleaned rebuild has."""
    common = errors[CLEANED].notna()
    storm = common & (settled <= -50)
    rmse = lambda e, m: float(np.sqrt(np.mean(e[m] ** 2)))  # noqa: E731
    overall = rmse(errors[CLEANED], common)
    storm_cleaned, storm_previous = rmse(errors[CLEANED], storm), rmse(errors[PREVIOUS], storm)
    a, b = overall < ANCHOR_59_INPUT_RMSE, storm_cleaned <= storm_previous
    return {"rule": f"(a) cleaned overall RMSE below {ANCHOR_59_INPUT_RMSE} nT (issue 59) and (b) cleaned storm hour "
                    "(Dst <= -50) RMSE not above that of Dst(t-1) alone on the same hours; fixed in issue 127 before the run",
            "hours": int(common.sum()), "storm_hours": int(storm.sum()),
            "cleaned_rmse": round(overall, 3), "a_passed": bool(a),
            "cleaned_storm_rmse": round(storm_cleaned, 3), "previous_hour_storm_rmse": round(storm_previous, 3),
            "b_passed": bool(b), "passed": bool(a and b)}


def station_hours(cache: Path, start: str, end: str) -> dict[str, pd.Series]:
    """Hourly H of every station, downloaded in parallel; a month that comes back empty is fetched once more."""
    def one(name: str) -> pd.Series:
        series = ground_dst.hourly_series(name, "H", start, end, cache, data_type=DATA_TYPE)
        for month, count in series.groupby(series.index.to_period("M")).count().items():
            if count == 0:
                (cache / f"{name}_H_{DATA_TYPE}_{month.start_time:%Y-%m}.csv").unlink(missing_ok=True)
        return ground_dst.hourly_series(name, "H", start, end, cache, data_type=DATA_TYPE)

    with ThreadPoolExecutor(len(ground_dst.STATIONS)) as pool:
        return dict(zip(ground_dst.STATIONS, pool.map(one, ground_dst.STATIONS)))


def run(settled_all: pd.Series, cache: Path) -> dict:
    """Step 1 of issue 127 on [START, END) with the settled Dst `settled_all` (any longer index)."""
    hours = pd.date_range(START, END, freq="h", inclusive="left")
    first = (pd.Timestamp(START) - pd.Timedelta(days=WARMUP_DAYS)).strftime("%Y-%m-01")
    assert pd.Timestamp(END) <= pd.Timestamp("2017-01-01"), "issue 127 step 1 reads training years only"
    settled = settled_all.reindex(hours).astype(float)
    latitudes = {name: ground_dst.dipole_latitude(*ground_dst.STATIONS[name]) for name in ground_dst.STATIONS}
    hourly = station_hours(cache, first, END)
    for name, series in hourly.items():
        coverage = float(series.reindex(hours).notna().mean())
        if coverage < MIN_STATION_COVERAGE:
            raise RuntimeError(f"{name}: hourly means on only {coverage:.1%} of the scored hours; check the USGS data type")
    changes = {name: ground_dst.hourly_change(series) for name, series in hourly.items()}
    cleaned = {name: c.reindex(hours) for name, c in cleaned_changes(changes, latitudes).items()}
    specified = {name: c.reindex(hours) for name, c in changes.items()}

    ground = {CLEANED: ground_dst.station_change(cleaned, latitudes), SPECIFIED: ground_dst.station_change(specified, latitudes)}
    rebuilt, scales = {}, {}
    for name, change in ground.items():
        rebuilt[name], scales[name] = cross_fitted_rebuild(settled, change)
    rebuilt[PREVIOUS] = settled.shift(1)
    errors = {name: r - settled for name, r in rebuilt.items()}
    on_cleaned_hours = errors[CLEANED].notna()

    checks = {name: error_stats(e, settled) for name, e in errors.items()}
    checks[f"{PREVIOUS}, on the cleaned hours"] = error_stats(errors[PREVIOUS].where(on_cleaned_hours), settled)
    checks[f"{SPECIFIED}, on the cleaned hours"] = error_stats(errors[SPECIFIED].where(on_cleaned_hours), settled)
    for fold, (a, b) in FOLDS.items():
        in_fold = (hours >= a) & (hours < b)
        checks[f"{CLEANED}, scored on {fold}"] = error_stats(errors[CLEANED].where(in_fold), settled)

    target_change = settled - settled.shift(1)
    in_hours = lambda s: s.reindex(hours)  # noqa: E731
    per_station = {name: {"dipole_latitude": round(latitudes[name], 2), "hourly_means": int(in_hours(hourly[name]).notna().sum()),
                          "changes": int(specified[name].notna().sum()), "changes_after_cleaning": int(cleaned[name].notna().sum()),
                          "corr_with_dst_change_as_specified": finite(specified[name].corr(target_change), 4),
                          "corr_with_dst_change_cleaned": finite(cleaned[name].corr(target_change), 4)}
                   for name in ground_dst.STATIONS}
    by_month = {name: {str(m): int(c) for m, c in in_hours(hourly[name]).groupby(hours.to_period("M")).count().items()}
                for name in ground_dst.STATIONS}
    empty_months = {name: [m for m, c in months.items() if c == 0] for name, months in by_month.items()}
    return {"gate": gate(errors, settled), "scales": scales, "per_station": per_station, "hours_by_station_and_month": by_month,
            "empty_months_after_one_refetch": empty_months,
            "coverage": {"hours": len(hours), **{name: int(r.notna().sum()) for name, r in rebuilt.items()}},
            "input_error_vs_settled_dst": checks}


def main() -> None:
    from oculstorm.data import load_hourly

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cache", type=Path, help="keep the hourly ground means here (default: scratch, deleted)")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "experiments" / "127-ground-cleaned-2010-2016.json")
    args = parser.parse_args()

    started = time.time()
    settled = load_hourly()["dst"]
    settled = settled[settled.index < END]
    scratch = args.cache is None
    cache = Path(tempfile.mkdtemp(prefix="ground_dst_", dir=ROOT / "data")) if scratch else args.cache
    try:
        result = run(settled, cache)
    finally:
        if scratch:
            shutil.rmtree(cache, ignore_errors=True)
    passed = result["gate"]["passed"]
    report = {
        "issue": 127,
        "title": "Pre-registered station cleaning for the ground rebuild of the newest Dst hour, step 1 on 2010 to 2016",
        "result": "passed the step 1 gate, step 2 on validation is next" if passed else
                  "no-gain: the pre-registered step 1 gate failed, validation and models not scored",
        "step": 1,
        "split": f"training years only, scored hours {START} .. 2016-12-31 23:00; ground data from {WARMUP_DAYS} days before "
                 "for the Sq median; no validation or test hour read, no model run",
        "reproduce": "python -m oculstorm.ground_input_check (needs data/kaggle/omni2_hourly.parquet and the USGS web service)",
        "recipe": {
            "module": "oculstorm.ground_dst as in PR 126 (commit 834d883); cleaning, scale and rebuild unchanged, only an optional data_type argument added to the download",
            "stations cleaned": f"per station HON, SJG, GUA: hourly change of H divided by cos(dipole latitude), changes above "
                                f"SPIKE_LIMIT = {ground_dst.SPIKE_LIMIT} nT dropped, minus the median change at the same UT hour of "
                                f"the previous SQ_DAYS = {ground_dst.SQ_DAYS} days, then the mean over the stations that have the hour",
            "stations as specified": "the same without spike drop and Sq removal (the issue 119 recipe), for reference",
            "scale": "s fitted through the origin on the settled Dst change of one block of years and applied to the other "
                     "(2010 to 2012 and 2013 to 2016, both ways)",
            "rebuild": "Dst_in(t) = Dst(t-1) + s * (G(t) - G(t-1)), scored against the settled OMNI Dst(t); regimes by Dst(t)",
            "data_type": f"USGS type={DATA_TYPE}: the module default (adjusted, used for 2017 to 2020 in issue 119) returns "
                         "only null values before 2017, so step 1 as written could not run; variation is the archive closest "
                         "to adjusted (same minutes without the baseline correction, which cancels in hourly changes except "
                         "at baseline steps). Chosen after the empty download and before any score was computed; a deviation "
                         "from the issue text, which did not name a data type",
            "dipole_pole": list(ground_dst.DIPOLE_POLE),
            "minimum_minutes_per_hour": ground_dst.MIN_MINUTES,
        },
        "data_source": f"USGS geomagnetism web service, archived 1 minute values of type {DATA_TYPE} (not the first issued real-time minutes); "
                       "HON and SJG are also Kyoto Dst stations, so the comparison with settled Dst is optimistic",
        **result,
        "seconds": round(time.time() - started),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: report[k] for k in ("result", "gate", "scales", "coverage", "empty_months_after_one_refetch")}, indent=2))


if __name__ == "__main__":
    main()
