"""Kyoto provisional and final Dst of the validation years from the CCMC iSWA HAPI server (issue 211).

The OMNI table carries the final Dst for 2017 to 2020. The real-time Dst read live uses the
baseline and Sq of the five quietest days of the previous month; the provisional Dst uses the
same method for the current month with manual noise and offset corrections (Kyoto WDC, "Definitions
of the AE and Dst index versions" v4). Provisional Dst in place of final Dst is therefore a
validation copy with a real, not simulated, version error.

The HAPI server (https://iswa.gsfc.nasa.gov/IswaSystemWebApp/hapi) serves the datasets
`dst_provisional` and `dst_final` as plain CSV, "time,value" per hour, fill 9999. A request may
span at most 31 days, so `fetch` reads one calendar month per request and caches each month as a
small CSV in `cache`. Any time at or after TEST_START is refused before a request is made, so no
value of the test years is ever downloaded. `clean` deletes the cache.
"""
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ROOT, TEST_START, VAL_START

HAPI = "https://iswa.gsfc.nasa.gov/IswaSystemWebApp/hapi/data"
DATASETS = ("dst_provisional", "dst_final")
FILL = 9999.0
CACHE = ROOT / "data" / "raw" / "kyoto_versions"
USER_AGENT = "python-urllib"  # generic on purpose: nothing about the project or its owner


def month_starts(start: str, stop: str) -> pd.DatetimeIndex:
    """First hour of every calendar month that overlaps [start, stop)."""
    first = pd.Timestamp(start).to_period("M").to_timestamp()
    return pd.date_range(first, pd.Timestamp(stop), freq="MS", inclusive="left")


def check_range(start: str, stop: str) -> None:
    """Refuse a range that reaches the test years or is empty."""
    if pd.Timestamp(stop) > pd.Timestamp(TEST_START):
        raise ValueError(f"refusing Kyoto Dst at or after {TEST_START}: the test years are never downloaded")
    if pd.Timestamp(start) >= pd.Timestamp(stop):
        raise ValueError("empty time range")


def url(dataset: str, start: pd.Timestamp, stop: pd.Timestamp) -> str:
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset}")
    check_range(str(start), str(stop))
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    return f"{HAPI}?id={dataset}&time.min={start.strftime(fmt)}&time.max={stop.strftime(fmt)}&format=csv"


def parse_csv(text: str) -> pd.Series:
    """Hourly series from HAPI CSV lines "time,value"; the fill value and blanks become NaN."""
    times, values = [], []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        stamp, value = line.split(",")[:2]
        ts = pd.Timestamp(stamp)
        times.append(ts.tz_convert(None) if ts.tzinfo else ts)
        try:
            v = float(value)
        except ValueError:
            v = np.nan
        values.append(np.nan if v == FILL else v)
    return pd.Series(values, index=pd.DatetimeIndex(times, name="time"), dtype=float)


def _download(address: str) -> str:
    request = urllib.request.Request(address, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("ascii")


def fetch(dataset: str, start: str = VAL_START, stop: str = TEST_START, cache: Path | None = None) -> pd.Series:
    """Hourly Dst of `dataset` on [start, stop), one HAPI request per month, cached in `cache`.

    Hours the server does not return are NaN. Refuses any stop after TEST_START.
    """
    check_range(start, stop)
    cache = CACHE if cache is None else Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    parts = []
    for month in month_starts(start, stop):
        path = cache / f"{dataset}_{month:%Y-%m}.csv"
        if not path.exists():
            text = _download(url(dataset, month, month + pd.offsets.MonthBegin(1)))
            path.write_text(text)
        parts.append(parse_csv(path.read_text()))
    series = pd.concat(parts)
    series = series[~series.index.duplicated(keep="first")].sort_index()
    hours = pd.date_range(start, stop, freq="h", inclusive="left", name="time")
    out = series.reindex(hours)
    assert out.index.max() < pd.Timestamp(TEST_START)
    return out.rename(dataset)


def clean(cache: Path | None = None) -> None:
    shutil.rmtree(CACHE if cache is None else cache, ignore_errors=True)
