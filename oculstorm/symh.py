"""End of hour SYM-H level and slope from the 5 minute OMNI files (issue 120).

The hourly Dst of OMNI hour t is the mean over t .. t+59 min. SYM-H is a 1 minute ring current
index from nearly the same stations; inside hour t it shows where the index stands at the end
of the hour, which the hourly mean only sees with about half an hour of lag. For every hour t
this module returns, from the 5 minute SYM-H records that start inside hour t only:

- symh_end: mean of the last 15 minutes (records starting at minute 45, 50, 55) minus the
  mean of the whole hour, in nT;
- symh_slope30: least squares slope of the last 30 minutes (records starting at minute
  30 .. 55), in nT per hour;
- symh_mean60: the hourly mean, used only to check the hour convention against OMNI dst.

No minute after the end of hour t enters row t. Only train and validation years are
downloaded; the test years are refused.
"""
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ROOT, START, TEST_START

CACHE = ROOT / "data" / "symh"
URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni/omni_5min{year}.asc"
SYMH_COLUMNS = slice(269, 275)  # I6 field of SYM/H in the fixed width HRO record (hroformat.txt)
FILL = 99999
FEATURES = ("symh_end", "symh_slope30")
MIN_HOUR, MIN_END, MIN_SLOPE = 6, 2, 4  # records needed for the hourly mean, the end mean and the slope
YEARS = range(pd.Timestamp(START).year, pd.Timestamp(TEST_START).year)  # 1995 .. 2020


def parse_lines(lines) -> pd.Series:
    """5 minute SYM-H in nT indexed by the record start time; fill values become NaN."""
    stamps, values = [], []
    for line in lines:
        if len(line) < SYMH_COLUMNS.stop:
            continue
        stamps.append([int(x) for x in line[:14].split()])
        values.append(int(line[SYMH_COLUMNS]))
    stamps = np.array(stamps, dtype="int64").reshape(-1, 4)
    years = pd.to_datetime(stamps[:, 0].astype(str), format="%Y")
    times = years + pd.to_timedelta(stamps[:, 1] - 1, unit="D") + pd.to_timedelta(stamps[:, 2] * 60 + stamps[:, 3], unit="min")
    v = np.array(values, dtype="float64")
    v[np.abs(v) >= FILL] = np.nan
    return pd.Series(v, index=pd.DatetimeIndex(times), name="symh")


def end_of_hour_features(symh: pd.Series) -> pd.DataFrame:
    """Per hour t: symh_mean60, symh_end and symh_slope30 from the records starting in hour t.

    `symh` holds 5 minute values indexed by record start time. Hours with too few valid
    records (MIN_HOUR, MIN_END, MIN_SLOPE) get NaN in the affected column.
    """
    symh = symh.sort_index()
    hour = symh.index.floor("h")
    minute = symh.index.minute.to_numpy()
    frame = pd.DataFrame({"v": symh.to_numpy(), "hour": hour, "minute": minute})
    valid = frame["v"].notna()
    grouped = frame.groupby("hour")
    mean60 = grouped["v"].mean().where(grouped["v"].count() >= MIN_HOUR)

    end = frame[frame["minute"] >= 45].groupby("hour")["v"]
    end_mean = end.mean().where(end.count() >= MIN_END)

    last = frame[(frame["minute"] >= 30) & valid].copy()
    last["x"] = (last["minute"] + 2.5) / 60.0  # record centre in hours
    g = last.groupby("hour")
    n = g["v"].count()
    mx, my = g["x"].mean(), g["v"].mean()
    last["dx"] = last["x"] - last["hour"].map(mx)
    last["dy"] = last["v"] - last["hour"].map(my)
    sxy = (last["dx"] * last["dy"]).groupby(last["hour"]).sum()
    sxx = (last["dx"] ** 2).groupby(last["hour"]).sum()
    slope = (sxy / sxx).where(n >= MIN_SLOPE)

    out = pd.DataFrame({"symh_mean60": mean60})
    out["symh_end"] = end_mean.reindex(out.index) - out["symh_mean60"]
    out["symh_slope30"] = slope.reindex(out.index)
    out.index.name = "time"
    return out


def download_year(year: int, cache: Path = CACHE) -> pd.DataFrame:
    """Hourly features of one year; the 34 MB raw file is deleted right after parsing."""
    if year not in YEARS:
        raise ValueError(f"SYM-H is only fetched for {YEARS.start} .. {YEARS.stop - 1}; the test years are never downloaded")
    cache.mkdir(parents=True, exist_ok=True)
    raw = cache / f"omni_5min{year}.asc"
    try:
        with urllib.request.urlopen(URL.format(year=year), timeout=120) as response, raw.open("wb") as out:
            shutil.copyfileobj(response, out)
        with raw.open() as lines:
            series = parse_lines(lines)
    finally:
        raw.unlink(missing_ok=True)
    return end_of_hour_features(series)


def hourly_features(cache: Path = CACHE, years=YEARS) -> pd.DataFrame:
    """Hourly SYM-H features for `years`, kept in cache/symh_hourly.parquet between calls."""
    path = cache / "symh_hourly.parquet"
    if path.exists():
        return pd.read_parquet(path)
    frame = pd.concat([download_year(year, cache) for year in years])
    frame = frame[frame.index < TEST_START]
    cache.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path)
    return frame


def alignment(symh: pd.DataFrame, dst: pd.Series, lags=(-1, 0, 1)) -> dict[int, float]:
    """Correlation of the hourly SYM-H mean at t with OMNI dst at t+lag; the peak should be at lag 0."""
    mean60 = symh["symh_mean60"].reindex(dst.index)
    return {lag: float(mean60.corr(dst.shift(-lag))) for lag in lags}


def clean(cache: Path = CACHE) -> None:
    shutil.rmtree(cache, ignore_errors=True)
