"""Hourly position of the L1 monitor behind the OMNI solar wind (issue 135).

The farther the monitor sits from the Sun-Earth line, the less the plasma it measures is the
plasma that reaches the magnetosphere (Milan et al. 2022, doi:10.1029/2021JA030212). Every
5 minute OMNI record carries the GSE position of its source spacecraft (X, Y, Z in Earth radii)
and the IDs of the IMF and plasma spacecraft (hroformat.txt). For every hour t this module
returns, from the records that start inside hour t only:

- sc_x: mean upstream distance X of the source spacecraft, in Earth radii;
- sc_rperp: mean off Sun-Earth line distance sqrt(Y^2 + Z^2), in Earth radii;
- imf_spacecraft: the IMF spacecraft ID of most records of the hour (71 ACE, 51 Wind), used
  only to split the scores, never as a model input.

No record after the end of hour t enters row t. Only train and validation years are
downloaded; the test years are refused. The raw files are the ones oculstorm.symh reads.
"""
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ROOT, TEST_START
from .symh import URL, YEARS

CACHE = ROOT / "data" / "monitor_position"
FEATURES = ("sc_x", "sc_rperp")
IMF_ID = slice(14, 17)  # I3 ID of the IMF spacecraft
POSITION = {"x": slice(197, 205), "y": slice(205, 213), "z": slice(213, 221)}  # F8.2 X(s/c), Y(s/c), Z(s/c), GSE, Re
POSITION_FILL = 9999.0  # 9999.99 marks a missing position
ID_FILL = 99
ACE, WIND = 71, 51
BUCKETS = (("below 45 Re", 0.0, 45.0), ("45 to 70 Re", 45.0, 70.0), ("above 70 Re", 70.0, np.inf))  # Milan et al. (2022)


def parse_lines(lines) -> pd.DataFrame:
    """5 minute spacecraft position and IMF spacecraft ID indexed by the record start time; fills become NaN."""
    stamps, rows = [], []
    for line in lines:
        if len(line) < POSITION["z"].stop:
            continue
        stamps.append([int(x) for x in line[:14].split()])
        rows.append([float(line[IMF_ID])] + [float(line[cut]) for cut in POSITION.values()])
    stamps = np.array(stamps, dtype="int64").reshape(-1, 4)
    years = pd.to_datetime(stamps[:, 0].astype(str), format="%Y")
    times = years + pd.to_timedelta(stamps[:, 1] - 1, unit="D") + pd.to_timedelta(stamps[:, 2] * 60 + stamps[:, 3], unit="min")
    out = pd.DataFrame(np.array(rows, dtype="float64").reshape(-1, 4), index=pd.DatetimeIndex(times),
                       columns=["imf_id", "x", "y", "z"])
    out.loc[out["imf_id"] >= ID_FILL, "imf_id"] = np.nan
    position = out[list(POSITION)]
    out[list(POSITION)] = position.where(position.abs() < POSITION_FILL)
    return out


def hourly_position(records: pd.DataFrame) -> pd.DataFrame:
    """Per hour t: sc_x, sc_rperp and imf_spacecraft from the records that start in hour t.

    `records` holds the columns of parse_lines indexed by record start time. An hour without a
    valid position gets NaN; sc_rperp is the mean of the per record distances.
    """
    records = records.sort_index()
    frame = pd.DataFrame({
        "sc_x": records["x"].to_numpy(),
        "sc_rperp": np.hypot(records["y"], records["z"]).to_numpy(),
        "imf_id": records["imf_id"].to_numpy(),
        "hour": records.index.floor("h"),
    })
    grouped = frame.groupby("hour")
    out = grouped[["sc_x", "sc_rperp"]].mean()
    out["imf_spacecraft"] = grouped["imf_id"].agg(lambda ids: ids.mode().iloc[0] if ids.notna().any() else np.nan)
    out.index.name = "time"
    return out


def download_year(year: int, cache: Path = CACHE) -> pd.DataFrame:
    """Hourly position of one year; the 34 MB raw file is deleted right after parsing."""
    if year not in YEARS:
        raise ValueError(f"monitor positions are only fetched for {YEARS.start} .. {YEARS.stop - 1}; the test years are never downloaded")
    cache.mkdir(parents=True, exist_ok=True)
    raw = cache / f"omni_5min{year}.asc"
    try:
        with urllib.request.urlopen(URL.format(year=year), timeout=120) as response, raw.open("wb") as out:
            shutil.copyfileobj(response, out)
        with raw.open() as lines:
            records = parse_lines(lines)
    finally:
        raw.unlink(missing_ok=True)
    return hourly_position(records)


def hourly_features(cache: Path = CACHE, years=YEARS) -> pd.DataFrame:
    """Hourly monitor position for `years`, kept in cache/position_hourly.parquet between calls."""
    path = cache / "position_hourly.parquet"
    if path.exists():
        return pd.read_parquet(path)
    frame = pd.concat([download_year(year, cache) for year in years])
    frame = frame[frame.index < TEST_START]
    cache.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path)
    return frame


def from_gse(position: pd.DataFrame) -> pd.DataFrame:
    """sc_x and sc_rperp from hourly GSE columns x_gse, y_gse, z_gse (for example the archived ACE positions)."""
    return pd.DataFrame({"sc_x": position["x_gse"], "sc_rperp": np.hypot(position["y_gse"], position["z_gse"])},
                        index=position.index)


def bucket_masks(rperp) -> dict[str, np.ndarray]:
    """Boolean masks of the Milan et al. distance buckets; NaN distances fall in none."""
    r = np.asarray(rperp, dtype=float)
    return {name: (r >= low) & (r < high) for name, low, high in BUCKETS}


def clean(cache: Path = CACHE) -> None:
    shutil.rmtree(cache, ignore_errors=True)
