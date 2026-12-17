"""End of hour solar wind drivers from the 5 minute OMNI files (issue 190).

The hourly OMNI2 drivers are means over hour t, so a southward turning or a pressure jump at
minute 45 of hour t shows up in them at a quarter of its size. Issue 120 found that the end of
hour SYM-H carries information the hourly mean hides; this module does the same for the
drivers. For every hour t it returns, from the 5 minute records that start inside hour t only:

- bz_end, vbs_end, newell_end, pressure_end: mean of the records starting at minute 45, 50 and
  55 minus the mean of the 12 records of hour t (Bz GSM in nT, VBs and Newell as in
  oculstorm.features._coupling, flow pressure in nPa);
- bz_slope30, vbs_slope30: least squares slope of the records starting at minute 30 .. 55, per
  hour;
- bz_mean60: the hourly mean of the 5 minute Bz, used only to check the hour convention against
  OMNI2 bz_gsm;
- symh_end, symh_slope30, symh_mean60 of oculstorm.symh from the same pass, so the variant on
  top of --symh-trend needs no second download.

The minimum record counts are those of oculstorm.symh. No record after the end of hour t enters
row t. Only train and validation years are downloaded; the test years are refused.
"""
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import symh
from .data import ROOT, TEST_START
from .features import SW_END_FEATURES as FEATURES

CACHE = ROOT / "data" / "sw_end"
YEARS = symh.YEARS
# Fixed width fields of the HRO record (hroformat.txt, F8.2, F8.2, F8.1, F6.2, I6) and their fill limits.
FIELDS = {
    "by_gsm": (slice(91, 99), 9999.0),
    "bz_gsm": (slice(99, 107), 9999.0),
    "flow_speed": (slice(123, 131), 99999.0),
    "flow_pressure": (slice(171, 177), 99.0),
    "symh": (symh.SYMH_COLUMNS, symh.FILL),
}
END = ("bz", "vbs", "newell", "pressure")
SLOPE = ("bz", "vbs")


def parse_lines(lines) -> pd.DataFrame:
    """5 minute By, Bz (GSM), flow speed, flow pressure and SYM-H indexed by record start time; fills become NaN."""
    stop = max(cut.stop for cut, _ in FIELDS.values())
    stamps, rows = [], []
    for line in lines:
        if len(line) < stop:
            continue
        stamps.append([int(x) for x in line[:14].split()])
        rows.append([float(line[cut]) for cut, _ in FIELDS.values()])
    stamps = np.array(stamps, dtype="int64").reshape(-1, 4)
    years = pd.to_datetime(stamps[:, 0].astype(str), format="%Y")
    times = years + pd.to_timedelta(stamps[:, 1] - 1, unit="D") + pd.to_timedelta(stamps[:, 2] * 60 + stamps[:, 3], unit="min")
    out = pd.DataFrame(np.array(rows, dtype="float64").reshape(-1, len(FIELDS)), index=pd.DatetimeIndex(times), columns=list(FIELDS))
    for name, (_, fill) in FIELDS.items():
        out[name] = out[name].where(out[name].abs() < fill)
    return out


def drivers(records: pd.DataFrame) -> pd.DataFrame:
    """Per 5 minute record: bz, vbs, newell and pressure with the formulas of oculstorm.features._coupling."""
    v, by, bz = records["flow_speed"], records["by_gsm"], records["bz_gsm"]
    bt = np.sqrt(by**2 + bz**2)
    clock = np.arctan2(by, bz)
    return pd.DataFrame({
        "bz": bz,
        "vbs": v * (-bz).clip(lower=0) * 1e-3,
        "newell": v ** (4 / 3) * bt ** (2 / 3) * np.abs(np.sin(clock / 2)) ** (8 / 3) * 1e-3,
        "pressure": records["flow_pressure"],
    }, index=records.index)


def end_of_hour_features(records: pd.DataFrame) -> pd.DataFrame:
    """Hourly FEATURES, bz_mean60 and, if `records` has a symh column, the SYM-H features of oculstorm.symh."""
    terms = drivers(records)
    parts = {}
    for name in END:
        hourly = symh.end_of_hour_features(terms[name])
        parts[f"{name}_end"] = hourly["symh_end"]
        if name in SLOPE:
            parts[f"{name}_slope30"] = hourly["symh_slope30"]
        if name == "bz":
            parts["bz_mean60"] = hourly["symh_mean60"]
    out = pd.DataFrame(parts)[list(FEATURES) + ["bz_mean60"]]
    if "symh" in records:
        out = out.join(symh.end_of_hour_features(records["symh"]), how="outer")
    out.index.name = "time"
    return out


def download_year(year: int, cache: Path = CACHE) -> pd.DataFrame:
    """Hourly features of one year; the 34 MB raw file is deleted right after parsing."""
    if year not in YEARS:
        raise ValueError(f"5 minute OMNI is only fetched for {YEARS.start} .. {YEARS.stop - 1}; the test years are never downloaded")
    cache.mkdir(parents=True, exist_ok=True)
    raw = cache / f"omni_5min{year}.asc"
    try:
        with urllib.request.urlopen(symh.URL.format(year=year), timeout=120) as response, raw.open("wb") as out:
            shutil.copyfileobj(response, out)
        with raw.open() as lines:
            records = parse_lines(lines)
    finally:
        raw.unlink(missing_ok=True)
    return end_of_hour_features(records)


def hourly_features(cache: Path = CACHE, years=YEARS) -> pd.DataFrame:
    """Hourly features for `years`, kept in cache/sw_end_hourly.parquet between calls."""
    path = cache / "sw_end_hourly.parquet"
    if path.exists():
        return pd.read_parquet(path)
    frame = pd.concat([download_year(year, cache) for year in years])
    frame = frame[frame.index < TEST_START]
    cache.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path)
    return frame


def alignment(frame: pd.DataFrame, bz: pd.Series, lags=(-1, 0, 1)) -> dict[int, float]:
    """Correlation of the hourly mean of 5 minute Bz at t with OMNI2 bz_gsm at t+lag; the peak should be at lag 0."""
    mean60 = frame["bz_mean60"].reindex(bz.index)
    return {lag: float(mean60.corr(bz.shift(-lag))) for lag in lags}


def clean(cache: Path = CACHE) -> None:
    shutil.rmtree(cache, ignore_errors=True)
