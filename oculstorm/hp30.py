"""GFZ Hp30 half-hourly geomagnetic activity index as a ground-based driver (issue 136).

Hp30 (Yamazaki et al. 2024, data publication https://doi.org/10.5880/Hpo.0003, CC BY 4.0) is a
half-hourly Kp-like index from 13 observatories, none of them a Dst station, open ended and
available from 1985 on. GFZ also publishes a preliminary nowcast a few minutes to about 20
minutes after the end of each half hour.

Timing. Row t holds OMNI hour t (t:00 .. t+1:00) and the live forecast that uses it runs at
t+1:07. The half hour t:30 .. t+1:00 has then only just ended and is usually not in the nowcast
yet, so row t uses only half hours that END at or before t:30, that is intervals that START at or
before t:00:

- hp30_last: the interval starting at t:00;
- hp30_max3: maximum over the 6 intervals ending in (t-2:30, t:30], starts t-2:30 .. t:00;
- hp30_mean6: mean over the 12 intervals ending in (t-5:30, t:30], starts t-5:30 .. t:00.

Missing values (-1 in the file) are NaN; a window with at least one valid interval gives a value.
The complete series file is streamed and parsed line by line and reading stops at the first row
of the test years (TEST_START); no test year value is kept or written. Only the parsed hourly
features are cached in data/hp30 and `clean` deletes them.
"""
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ROOT, START, TEST_START

CACHE = ROOT / "data" / "hp30"
URL = "https://kp.gfz.de/app/files/Hp30_ap30_complete_series.txt"
NOWCAST_URL = "https://kp.gfz.de/app/files/Hp30_ap30_nowcast.txt"
USER_AGENT = "python-urllib"  # generic on purpose: nothing about the project or its owner
MISSING = -1.0
FEATURES = ("hp30_last", "hp30_max3", "hp30_mean6")
WINDOWS = {"hp30_max3": 6, "hp30_mean6": 12}  # half hours per window, all ending with the interval starting t:00


def parse_lines(lines, stop: str = TEST_START, start: str = START) -> pd.Series:
    """Hp30 indexed by the interval start time, from `start` up to (not including) `stop`.

    Comment lines are skipped, -1 becomes NaN. The file is in time order, so reading stops at
    the first interval at or after `stop` and nothing later is ever parsed.
    """
    stop_ts, start_ts = pd.Timestamp(stop), pd.Timestamp(start)
    stop_key = (stop_ts.year, stop_ts.month, stop_ts.day)
    stamps, values = [], []
    for line in lines:
        if isinstance(line, bytes):
            line = line.decode("ascii", errors="replace")
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        year, month, day = int(parts[0]), int(parts[1]), int(parts[2])
        if (year, month, day) >= stop_key:
            break
        stamps.append((year, month, day, float(parts[3])))
        values.append(float(parts[7]))
    if not stamps:
        return pd.Series(dtype="float64", name="hp30")
    arr = np.array(stamps, dtype="float64")
    days = pd.to_datetime(pd.DataFrame({"year": arr[:, 0].astype(int), "month": arr[:, 1].astype(int), "day": arr[:, 2].astype(int)}))
    times = pd.DatetimeIndex(days) + pd.to_timedelta(np.round(arr[:, 3] * 60).astype(int), unit="min")
    v = np.array(values, dtype="float64")
    v[v <= MISSING] = np.nan
    series = pd.Series(v, index=times, name="hp30")
    series = series[(series.index >= start_ts) & (series.index < stop_ts)]
    return series[~series.index.duplicated(keep="last")].sort_index()


def hourly_features(hp30: pd.Series) -> pd.DataFrame:
    """hp30_last, hp30_max3 and hp30_mean6 per hour t, from intervals starting at or before t:00 only.

    `hp30` is indexed by interval start on a 30 minute grid (gaps allowed). The windows are
    trailing windows on that grid read at the interval starting t:00, so the interval starting
    t:30 and every later one never reach row t.
    """
    if hp30.empty:
        return pd.DataFrame(columns=list(FEATURES), index=pd.DatetimeIndex([], name="time"), dtype="float64")
    grid = pd.date_range(hp30.index.min().floor("h"), hp30.index.max().ceil("h"), freq="30min")
    half = hp30.reindex(grid)
    out = pd.DataFrame({"hp30_last": half})
    out["hp30_max3"] = half.rolling(WINDOWS["hp30_max3"], min_periods=1).max()
    out["hp30_mean6"] = half.rolling(WINDOWS["hp30_mean6"], min_periods=1).mean()
    out = out[out.index.minute == 0]
    out.index.name = "time"
    return out


def download(url: str = URL, stop: str = TEST_START) -> pd.Series:
    """Stream the complete series and parse it up to `stop`; the connection is closed there."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=300) as response:
        return parse_lines(response, stop=stop)


def load(cache: Path = CACHE) -> pd.DataFrame:
    """Hourly Hp30 features of 1995 .. 2020, kept in cache/hp30_hourly.parquet between calls."""
    path = cache / "hp30_hourly.parquet"
    if path.exists():
        return pd.read_parquet(path)
    frame = hourly_features(download())
    frame = frame[frame.index < TEST_START]
    cache.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path)
    return frame


def coverage_by_year(frame: pd.DataFrame, index: pd.DatetimeIndex) -> dict[str, float]:
    """Share of the hours of `index` per year with a valid hp30_last."""
    last = frame["hp30_last"].reindex(index)
    return {str(year): round(float(part.notna().mean()), 4) for year, part in last.groupby(last.index.year)}


def clean(cache: Path = CACHE) -> None:
    shutil.rmtree(cache, ignore_errors=True)
