"""Score the production 1 hour models on validation with archived real-time ACE solar wind.

Usage: python -m oculstorm.realtime_inputs [--out reports/experiments/31-realtime-ace-inputs.json] [--keep]
       python -m oculstorm.realtime_inputs --propagated   (issue 82, writes 82-speed-dependent-delay.json)
       python -m oculstorm.realtime_inputs --primary dscovr [--router-seeds 0 1 2]   (issue 90, writes 90-dscovr-ace-fallback.json)
       python -m oculstorm.realtime_inputs --primary dscovr --combine   (issue 97, writes 97-multi-monitor-inputs.json)
       python -m oculstorm.realtime_inputs --primary dscovr --speed-source ace   (issue 113, writes 113-ace-first-speed.json)
Reads : data/kaggle/omni2_hourly.parquet, models/xgb_dst_1h.ubj, models/gru_dst_1h_seed*.pt,
        models/gru_channels.json, and the SWPC monthly files YYYYMM_ace_mag_1h.txt and
        YYYYMM_ace_swepam_1h.txt for 2017 to 2020 (downloaded into data/ace_rt, deleted at the end)
Writes: the JSON report

Validation only, no training. The table is cut to 2017-01-01 .. 2020-12-31 before a model sees it,
and file names outside those months are refused, so no test hour is downloaded, read or scored.
Dst and F10.7 stay from the parquet; only the eight solar wind columns are replaced.

The ACE files are hourly averages measured at L1 and not time shifted. They are delayed by
DELAYS hours (1.5 million km takes 0.5 to 1.5 hours), never advanced. Rows whose status is not 0
or that hold a missing sentinel become NaN, and the models cope with them as they do live.

With --primary dscovr (issue 90) a third copy is built the way the live feed gets its solar wind:
DSCOVR first, from the NCEI archive one minute files (oe_f1m and oe_m1m, one per day, streamed day by day
and deleted after use), and the ACE real-time hour only where a DSCOVR block (IMF or plasma) is
missing. Minutes with overall_quality other than 0, the fill flag, a fill value or the backfill
flag set are dropped; hourly means use the live rule (MIN_MINUTES of oculstorm/live.py).

With --combine (issue 97) the DSCOVR first, ACE fallback copy is the reference, and two copies
combine both monitors where both report in the hour: (b) the IMF (bz, by, bt) as the mean of the
two, (c) the IMF and the flow speed as the mean. Every other value is the reference value.

With --speed-source ace (issue 113) the DSCOVR first, ACE fallback copy is again the reference, and two
copies take single variables from ACE wherever the ACE hour reports them: (d) the flow speed, (e) the flow
speed and the proton temperature. The IMF and the density stay those of the reference.

With --propagated a second copy is added that replaces the fixed shift with the flat delay SWPC
uses live, (X_ACE - X_bowshock) / V, from YYYYMM_ace_loc_1h.txt and the real-time speed. Each L1
hour is spread over the arrival hours it overlaps; see `propagated`.
"""
import argparse
import json
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ROOT, TEST_START, VAL_START, load_hourly
from .features import HORIZON, N_LAGS, SOLAR_WIND
from .live import MIN_MINUTES
from .metrics import REGIMES, block_bootstrap_rmse, rmse, skill
from .sequences import WINDOW

BASE_URL = "https://sohoftp.nascom.nasa.gov/sdb/goes/ace/monthly"
USER_AGENT = "python-urllib"  # generic on purpose: nothing about the project or its owner
CACHE = ROOT / "data" / "ace_rt"
OUT = ROOT / "reports" / "experiments" / "31-realtime-ace-inputs.json"
DELAYS = (1, 0)  # hours the L1 measurement is moved later; the first one is the main variant
KINDS = {
    "mag": ["bx", "by_gsm", "bz_gsm", "b_mag_avg", "lat", "lon"],
    "swepam": ["proton_density", "flow_speed", "proton_temp"],
}
TRAIN_ACE_START = "2001-01-01"  # first month of the archive used for the train years mode (issue 50)
YEARS = {"validation": (VAL_START, TEST_START), "train": (TRAIN_ACE_START, VAL_START)}
POSITION = {"loc": ["x_gse", "y_gse", "z_gse"]}  # predicted ACE position in Earth radii, no status column
BOWSHOCK_RE = 13.0  # X of the bow shock nose in Earth radii, as in the SWPC flat delay
EARTH_RADIUS_KM = 6371.0
MIN_WEIGHT = 0.5  # an arrival hour needs at least half of it covered by observed L1 values
MAX_LEAD = 3  # history hours kept free in front of the first issue hour in the propagated run
OUT_PROPAGATED = ROOT / "reports" / "experiments" / "82-speed-dependent-delay.json"
SENTINEL = -999.0  # every missing value in the files is at or below this (-999.9, -9999.9, -1.00e+05)
BZ_LARGE = 4.0  # nT, the StormFocus threshold for a large real-time against OMNI Bz difference
# NCEI archive (S3 behind a proxy; the old ngdc.noaa.gov/dscovr links redirect to it). The umbra.nascom.nasa.gov
# mirror holds the same files uncompressed but answered in about 100 s per file, too slow for 2,922 files.
DSCOVR_URL = "https://archive.data.noaa.gov/satellite-spaceweather"
DSCOVR_PREFIX = "DSCOVR/DSCOVR"
DSCOVR_FOLDERS = {"f1m": "FC/f1m", "m1m": "MAG/m1m"}
DSCOVR_CACHE = ROOT / "data" / "dscovr"
OUT_DSCOVR = ROOT / "reports" / "experiments" / "90-dscovr-ace-fallback.json"
DSCOVR_KINDS = {  # file kind: {netCDF variable: OMNI column}
    "m1m": {"bz_gsm": "bz_gsm", "by_gsm": "by_gsm", "bt": "b_mag_avg"},
    "f1m": {"proton_speed": "flow_speed", "proton_density": "proton_density", "proton_temperature": "proton_temp"},
}
DSCOVR_NAME = re.compile(r"oe_(f1m|m1m)_dscovr_s(\d{8})000000_e\d{14}_p(\d{14})_pub\.nc(?:\.gz)?")
DSCOVR_FILL = -99990.0  # the files mark missing values with -99999
BLOCKS = {"imf": ["bz_gsm", "by_gsm", "b_mag_avg"], "plasma": ["flow_speed", "proton_density", "proton_temp"]}
OUT_COMBINED = ROOT / "reports" / "experiments" / "97-multi-monitor-inputs.json"
COMBINED = {"imf_mean": BLOCKS["imf"], "imf_speed_mean": [*BLOCKS["imf"], "flow_speed"]}  # issue 97 copies (b), (c)
OUT_SPEED = ROOT / "reports" / "experiments" / "113-ace-first-speed.json"
SPEED_SOURCE = {"ace_speed": ["flow_speed"], "ace_speed_temp": ["flow_speed", "proton_temp"]}  # issue 113 copies (d), (e)
WORKERS = 8  # parallel day downloads; each day's files are deleted as soon as they are read
SPEED_QUALITY = ["speed_minutes", "speed_std"]  # issue 114: accepted flow speed minutes and their std per hour


def months(start: str = VAL_START, stop: str = TEST_START) -> list[str]:
    """YYYYMM of every validation month, 2017-01 .. 2020-12."""
    return [m.strftime("%Y%m") for m in pd.date_range(start, stop, freq="MS", inclusive="left")]


def year_months(years: str = "validation") -> list[str]:
    """YYYYMM of every month of `years`: validation 2017-01 .. 2020-12, train 2001-01 .. 2016-12."""
    if years not in YEARS:
        raise ValueError(f"unknown years {years}")
    return months(*YEARS[years])


def file_name(month: str, kind: str, years: str = "validation") -> str:
    """Name of one monthly file; months outside `years` are refused, and no mode reaches the test years."""
    if month not in year_months(years) or month >= TEST_START[:7].replace("-", ""):
        raise ValueError(f"{month} is outside the {years} years; nothing else may be downloaded or read")
    if kind not in KINDS and kind not in POSITION:
        raise ValueError(f"unknown file kind {kind}")
    return f"{month}_ace_{kind}_1h.txt"


def download(cache: Path = CACHE, kinds=tuple(KINDS), years: str = "validation") -> list[Path]:
    """Fetch the monthly files of `kinds` and `years` that are not in `cache` yet.

    For mag and swepam that is 96 files for validation and 384 for train.
    """
    cache.mkdir(parents=True, exist_ok=True)
    paths = []
    for month in year_months(years):
        for kind in kinds:
            path = cache / file_name(month, kind, years)
            if not path.exists():
                request = urllib.request.Request(f"{BASE_URL}/{path.name}", headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(request, timeout=60) as response:
                    path.write_bytes(response.read())
            paths.append(path)
    return paths


def parse_month(text: str, kind: str) -> pd.DataFrame:
    """One monthly file as a frame indexed by the hour; bad status or sentinel values are NaN."""
    names = {**KINDS, **POSITION}[kind]
    status = kind in KINDS  # the position files have no status column
    times, rows = [], []
    for line in text.splitlines():
        if not line.strip() or line[0] in ":#":
            continue
        parts = line.split()
        if len(parts) != 6 + status + len(names):
            raise ValueError(f"unexpected row in an ACE {kind} file: {line!r}")
        times.append(pd.Timestamp(int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3][:2]), int(parts[3][2:])))
        values = np.array(parts[6 + status:], dtype=float)
        if status and int(parts[6]) != 0:
            values[:] = np.nan
        values[values <= SENTINEL] = np.nan
        rows.append(values)
    return pd.DataFrame(rows, index=pd.DatetimeIndex(times), columns=names, dtype=float)


def load_ace(cache: Path = CACHE, years: str = "validation") -> pd.DataFrame:
    """Hourly real-time ACE table on the hours of `years`, named like the OMNI columns, not delayed."""
    index = pd.date_range(*YEARS[years], freq="h", inclusive="left")
    parts = []
    for kind in KINDS:
        frames = []
        for month in year_months(years):
            frame = parse_month((cache / file_name(month, kind, years)).read_text(), kind)
            frames.append(frame[frame.index.strftime("%Y%m") == month])  # a file only speaks for its own month
        joined = pd.concat(frames)
        parts.append(joined[~joined.index.duplicated(keep="last")].reindex(index))
    ace = pd.concat(parts, axis=1)
    out = ace[["bz_gsm", "by_gsm", "b_mag_avg", "flow_speed", "proton_density", "proton_temp"]].copy()
    # Same formulas as oculstorm/live.py (5% helium for the pressure).
    out["flow_pressure"] = 2e-6 * out["proton_density"] * out["flow_speed"] ** 2
    out["electric_field"] = -out["flow_speed"] * out["bz_gsm"] * 1e-3
    return out[SOLAR_WIND]


def load_position(cache: Path = CACHE) -> pd.DataFrame:
    """Hourly predicted ACE GSE position (Earth radii) on the validation hours."""
    index = pd.date_range(VAL_START, TEST_START, freq="h", inclusive="left")
    frames = []
    for month in months():
        frame = parse_month((cache / file_name(month, "loc")).read_text(), "loc")
        frames.append(frame[frame.index.strftime("%Y%m") == month])
    joined = pd.concat(frames)
    return joined[~joined.index.duplicated(keep="last")].reindex(index)


def delay_seconds(ace: pd.DataFrame, loc: pd.DataFrame, bowshock_re: float = BOWSHOCK_RE) -> pd.Series:
    """Flat L1 to bow shock delay of every L1 hour, (X - X_bowshock) / V, in seconds.

    The position is carried forward over its gaps (never back). Where the speed or the position
    is missing the delay falls back to 1 hour, the shift of the fixed copy.
    """
    x = loc["x_gse"].reindex(ace.index).ffill()
    seconds = (x - bowshock_re) * EARTH_RADIUS_KM / ace["flow_speed"]
    return seconds.where(np.isfinite(seconds), 3600.0).rename("delay_seconds")


def propagated(ace: pd.DataFrame, loc: pd.DataFrame, bowshock_re: float = BOWSHOCK_RE,
               min_weight: float = MIN_WEIGHT) -> pd.DataFrame:
    """The L1 table moved to the bow shock with a speed dependent delay, on the same hourly index.

    L1 hour s covers [s, s + 1 h); delayed by d(s) it covers [s + d, s + d + 1 h), which overlaps
    two arrival hours. Each arrival hour h is the overlap weighted mean of the observed values that
    land in it (overtaken samples are averaged), and NaN when less than `min_weight` of the hour is
    covered by observed values. A negative delay would look ahead and is refused, so arrival hour
    h only ever uses L1 hours s <= h.
    """
    hours = delay_seconds(ace, loc, bowshock_re).to_numpy() / 3600.0
    if (hours < 0).any():
        raise ValueError("the L1 measurements may be delayed, never advanced")
    n = len(ace)
    start = np.arange(n) + hours
    first = np.floor(start).astype(int)
    frac = start - first  # share of the L1 hour that falls into the second arrival hour
    out = {}
    for col in ace.columns:
        values = ace[col].to_numpy(dtype=float)
        seen = np.isfinite(values)
        num, den = np.zeros(n), np.zeros(n)
        for target, weight in ((first, 1.0 - frac), (first + 1, frac)):
            keep = seen & (target < n) & (weight > 0)
            np.add.at(num, target[keep], weight[keep] * values[keep])
            np.add.at(den, target[keep], weight[keep])
        with np.errstate(invalid="ignore", divide="ignore"):
            out[col] = np.where(den >= min_weight, num / den, np.nan)
    return pd.DataFrame(out, index=ace.index)[list(ace.columns)]


def delay_distribution(ace: pd.DataFrame, loc: pd.DataFrame) -> dict:
    """Quantiles of the delay in minutes, overall and by speed band, and the fallback share."""
    minutes = delay_seconds(ace, loc) / 60.0
    speed = ace["flow_speed"]
    measured = minutes[speed.notna()]

    def quantiles(values: pd.Series) -> dict:
        q = values.quantile([0.01, 0.1, 0.5, 0.9, 0.99]) if len(values) else pd.Series(dtype=float)
        return {"hours": int(len(values)), **{f"p{int(round(100 * k))}": round(float(v), 1) for k, v in q.items()}}

    bands = {"below 350 km/s": speed < 350, "350 to 500 km/s": (speed >= 350) & (speed < 500),
             "500 to 650 km/s": (speed >= 500) & (speed < 650), "650 km/s and above": speed >= 650}
    return {
        "minutes_with_speed": quantiles(measured),
        "by_speed": {name: quantiles(minutes[mask]) for name, mask in bands.items()},
        "fallback_1h_share": round(float(speed.isna().mean()), 4),
        "share_below_45_minutes": round(float((measured < 45).mean()), 4),
        "share_above_75_minutes": round(float((measured > 75).mean()), 4),
        "ace_x_re": {"min": round(float(loc["x_gse"].min()), 1), "max": round(float(loc["x_gse"].max()), 1)},
    }


def days(start: str = VAL_START, stop: str = TEST_START) -> list[str]:
    """YYYYMMDD of every validation day, 2017-01-01 .. 2020-12-31."""
    return [d.strftime("%Y%m%d") for d in pd.date_range(start, stop, freq="D", inclusive="left")]


def dscovr_choice(names, month: str) -> dict:
    """{(day, kind): file name} for one month listing, the first processed version of each day.

    The earliest processing time is the closest to what was there in real time. File names of
    days outside `month` or outside the validation years are refused.
    """
    file_name(month, "mag")  # refuses months outside the validation years
    allowed = set(days())
    chosen = {}
    for name in names:
        match = DSCOVR_NAME.fullmatch(name)
        if not match:
            continue
        kind, day, processed = match.groups()
        if day not in allowed or day[:6] != month:
            raise ValueError(f"{name} is outside the validation month {month}; nothing else may be downloaded or read")
        key = (day, kind)
        if key not in chosen or processed < DSCOVR_NAME.fullmatch(chosen[key]).group(3):
            chosen[key] = name
    return chosen


def dscovr_folder(kind: str, month: str) -> str:
    """Archive key prefix of one kind and validation month, for example DSCOVR/DSCOVR/FC/f1m/2018/01/."""
    file_name(month, "mag")  # refuses months outside the validation years
    return f"{DSCOVR_PREFIX}/{DSCOVR_FOLDERS[kind]}/{month[:4]}/{month[4:]}/"


def dscovr_listing(month: str) -> dict:
    """The chosen file of every (day, kind) in the archive folders of one validation month."""
    names = []
    for kind in DSCOVR_KINDS:
        url = f"{DSCOVR_URL}?list-type=2&prefix={dscovr_folder(kind, month)}"
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response:
            page = response.read().decode("utf-8", "replace")
        if "<IsTruncated>true</IsTruncated>" in page:
            raise RuntimeError(f"listing of {url} is truncated")
        names += re.findall(r"oe_[fm]1m_dscovr_s\d{8}000000_e\d{14}_p\d{14}_pub\.nc(?:\.gz)?", page)
    return dscovr_choice(sorted(set(names)), month)


def read_dscovr(path: Path, kind: str) -> pd.DataFrame:
    """One daily file as a minute frame named like the OMNI columns; rejected minutes are NaN.

    A minute is kept only with overall_quality 0, no fill flag and no backfill flag (backfilled
    minutes arrived after the fact, so the live feed never had them); fill values become NaN.
    """
    from scipy.io import netcdf_file  # netCDF3; scipy comes with the environment, imported only here

    names = DSCOVR_KINDS[kind]
    if path.suffix == ".gz":  # the archive stores the files gzipped; read them from memory
        import gzip
        import io

        source = io.BytesIO(gzip.decompress(path.read_bytes()))
    else:
        source = str(path)
    with netcdf_file(source, "r", mmap=False) as nc:
        variables = nc.variables
        times = pd.to_datetime(np.asarray(variables["time"].data, dtype=float), unit="ms")
        good = np.asarray(variables["overall_quality"].data) == 0
        for flag in ("backfill_flag", "fill_flag"):
            good &= np.asarray(variables[flag].data) == 0
        out = {}
        for var, col in names.items():
            values = np.asarray(variables[var].data, dtype=float)
            values[(values <= DSCOVR_FILL) | ~good] = np.nan
            out[col] = values
    return pd.DataFrame(out, index=pd.DatetimeIndex(times))


def hourly_means(minutes: pd.DataFrame, min_minutes: int = MIN_MINUTES) -> pd.DataFrame:
    """Hourly means with the live rule: an hour needs at least `min_minutes` observed minutes per column."""
    grouped = minutes.groupby(minutes.index.floor("h"))
    return grouped.mean().where(grouped.count() >= min_minutes)


def speed_quality(minutes: pd.DataFrame) -> pd.DataFrame:
    """Issue 114: per hour, the count of accepted flow speed minutes and their standard deviation (km/s)."""
    grouped = minutes["flow_speed"].groupby(minutes.index.floor("h"))
    return pd.DataFrame({"speed_minutes": grouped.count().astype(float), "speed_std": grouped.std()})


def dscovr_day(day: str, chosen: dict, cache: Path, quality: bool = False) -> tuple[pd.DataFrame, dict]:
    """Hourly DSCOVR values of one validation day; the day's files are deleted after use.

    With `quality` the frame also holds the SPEED_QUALITY columns of the plasma minutes (issue 114).
    """
    if day not in set(days()):
        raise ValueError(f"{day} is outside the validation years")
    hours = pd.date_range(pd.Timestamp(day), periods=24, freq="h")
    parts, info = [], {"bytes": 0, "files": 0, "absent": []}
    for kind, names in DSCOVR_KINDS.items():
        name = chosen.get((day, kind))
        if name is None:
            info["absent"].append(kind)
            parts.append(pd.DataFrame(np.nan, index=hours, columns=list(names.values())))
            if quality and kind == "f1m":
                parts.append(pd.DataFrame({"speed_minutes": 0.0, "speed_std": np.nan}, index=hours))
            continue
        path = cache / name
        try:
            url = f"{DSCOVR_URL}/{dscovr_folder(kind, day[:6])}{name}"
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(request, timeout=120) as response:
                        path.write_bytes(response.read())
                    break
                except (urllib.error.URLError, TimeoutError):
                    if attempt == 3:
                        raise
                    time.sleep(5)
            info["bytes"] += path.stat().st_size
            info["files"] += 1
            minutes = read_dscovr(path, kind)
        finally:
            path.unlink(missing_ok=True)
        minutes = minutes[minutes.index.floor("D") == pd.Timestamp(day)]  # a file only speaks for its own day
        parts.append(hourly_means(minutes).reindex(hours))
        if quality and kind == "f1m":
            parts.append(speed_quality(minutes).reindex(hours).fillna({"speed_minutes": 0.0}))
    return pd.concat(parts, axis=1), info


def load_dscovr(cache: Path = DSCOVR_CACHE, workers: int = WORKERS, quality: bool = False) -> tuple[pd.DataFrame, dict]:
    """Hourly DSCOVR table on the validation hours, not delayed, streamed one day at a time.

    With `quality` the SPEED_QUALITY columns follow the solar wind columns (issue 114).
    """
    cache.mkdir(parents=True, exist_ok=True)
    chosen = {}
    for month in months():
        chosen.update(dscovr_listing(month))
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda d: dscovr_day(d, chosen, cache, quality), days()))
    index = pd.date_range(VAL_START, TEST_START, freq="h", inclusive="left")
    raw = pd.concat([r[0] for r in results]).reindex(index)
    out = raw[["bz_gsm", "by_gsm", "b_mag_avg", "flow_speed", "proton_density", "proton_temp"]].copy()
    out["flow_pressure"] = 2e-6 * out["proton_density"] * out["flow_speed"] ** 2
    out["electric_field"] = -out["flow_speed"] * out["bz_gsm"] * 1e-3
    if quality:
        out[SPEED_QUALITY] = raw[SPEED_QUALITY]
    absent = {kind: sorted(d for d, (_, i) in zip(days(), results) if kind in i["absent"]) for kind in DSCOVR_KINDS}
    source = {"files": sum(i["files"] for _, i in results), "megabytes": round(sum(i["bytes"] for _, i in results) / 1e6, 1),
              "days_without_file": {k: len(v) for k, v in absent.items()},
              "first_and_last_day_without_file": {k: [v[0], v[-1]] if v else [] for k, v in absent.items()}}
    return out[SOLAR_WIND + (SPEED_QUALITY if quality else [])], source


def merge_primary(primary: pd.DataFrame, fallback: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The primary table with each block (IMF, plasma) taken from `fallback` where the primary block is incomplete.

    A block is replaced as a whole and only where the fallback block is complete, so the values of
    one hour and one block always come from one spacecraft, as with the single active source live.
    Returns the merged table and a boolean frame of the hours each block came from the fallback.
    """
    fallback = fallback.reindex(primary.index)
    out = primary.copy()
    used = {}
    for block, cols in BLOCKS.items():
        take = primary[cols].isna().any(axis=1) & fallback[cols].notna().all(axis=1)
        out.loc[take, cols] = fallback.loc[take, cols].to_numpy()
        used[block] = take
    out["flow_pressure"] = 2e-6 * out["proton_density"] * out["flow_speed"] ** 2
    out["electric_field"] = -out["flow_speed"] * out["bz_gsm"] * 1e-3
    return out[SOLAR_WIND], pd.DataFrame(used)


def combine_monitors(primary: pd.DataFrame, secondary: pd.DataFrame, reference: pd.DataFrame,
                     columns) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Issue 97: `reference` with each of `columns` replaced by the mean of the two monitors where both report.

    Per variable and hour: where `primary` and `secondary` both hold a value, the column is their
    mean; elsewhere it keeps the `reference` value (the DSCOVR first, ACE fallback copy). Both
    monitors measure the same L1 hour, so nothing from a later hour enters. The derived columns are
    recomputed as oculstorm/live.py does. Returns the table and a boolean frame of the averaged hours.
    """
    secondary = secondary.reindex(primary.index)
    out = reference.reindex(primary.index).copy()
    both = {}
    for col in columns:
        take = primary[col].notna() & secondary[col].notna()
        out.loc[take, col] = (primary.loc[take, col] + secondary.loc[take, col]) / 2.0
        both[col] = take
    out["flow_pressure"] = 2e-6 * out["proton_density"] * out["flow_speed"] ** 2
    out["electric_field"] = -out["flow_speed"] * out["bz_gsm"] * 1e-3
    return out[SOLAR_WIND], pd.DataFrame(both, index=primary.index)


def swap_source(secondary: pd.DataFrame, reference: pd.DataFrame, columns) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Issue 113: `reference` with each of `columns` taken from `secondary` wherever `secondary` reports it.

    Per variable and hour, the `secondary` value (ACE real-time) replaces the reference value (the DSCOVR
    first, ACE fallback copy) when it is observed; elsewhere the reference value stays. Only same hour
    values are swapped, so nothing from a later hour enters. The derived columns are recomputed as
    oculstorm/live.py does. Returns the table and a boolean frame of the swapped hours.
    """
    out = reference.copy()
    secondary = secondary.reindex(out.index)
    swapped = {}
    for col in columns:
        take = secondary[col].notna()
        out.loc[take, col] = secondary.loc[take, col]
        swapped[col] = take
    out["flow_pressure"] = 2e-6 * out["proton_density"] * out["flow_speed"] ** 2
    out["electric_field"] = -out["flow_speed"] * out["bz_gsm"] * 1e-3
    return out[SOLAR_WIND], pd.DataFrame(swapped, index=out.index)


def difference_statistics(omni: pd.DataFrame, wind: pd.DataFrame, col: str, rows=None) -> dict:
    """Bias, std of difference and correlation of `wind[col]` against OMNI on `rows` where both are observed."""
    a, o = wind[col].reindex(omni.index), omni[col]
    both = a.notna() & o.notna()
    if rows is not None:
        both &= pd.Series(rows, index=omni.index).reindex(omni.index).fillna(False).astype(bool)
    if both.sum() < 3:
        return {"hours": int(both.sum())}
    diff = (a - o)[both]
    return {"hours": int(both.sum()), "bias": round(float(diff.mean()), 4), "std_difference": round(float(diff.std()), 4),
            "correlation": round(float(np.corrcoef(a[both], o[both])[0, 1]), 4)}


def monitor_statistics(omni: pd.DataFrame, copies: dict[str, pd.DataFrame], both: pd.DataFrame) -> dict:
    """Issue 97: per variable, every copy against OMNI on the hours both monitors report that variable,
    overall and split by the OMNI source spacecraft (imf_spacecraft_id for the IMF, plasma_spacecraft_id
    for the plasma). A monitor that built OMNI in some hours looks better there than it is."""
    out = {}
    for col in both.columns:
        rows = both[col].reindex(omni.index).fillna(False).to_numpy(dtype=bool)
        source = "imf_spacecraft_id" if col in BLOCKS["imf"] else "plasma_spacecraft_id"
        entry = {"share_of_hours_both_monitors": round(float(rows.mean()), 4), "omni_source_column": source,
                 "all": {k: difference_statistics(omni, w, col, rows) for k, w in copies.items()}, "by_omni_source": {}}
        if source in omni:
            ids = omni[source].fillna(-1).astype(int)
            for sid in sorted(set(ids[rows])):
                sub = rows & (ids == sid).to_numpy()
                entry["by_omni_source"][str(sid)] = {k: difference_statistics(omni, w, col, sub) for k, w in copies.items()}
        out[col] = entry
    return out


def missing_by_year(copies: dict[str, pd.DataFrame], used: pd.DataFrame) -> dict:
    """Per block and year: the missing share of each copy and the hours the merge took from ACE."""
    out = {}
    for block, cols in BLOCKS.items():
        out[block] = {}
        for year in sorted(set(used.index.year)):
            rows = used.index.year == year
            entry = {f"missing_share_{name}": round(float(wind.loc[rows, cols].isna().any(axis=1).mean()), 4)
                     for name, wind in copies.items()}
            entry["hours_from_ace"] = int(used.loc[rows, block].sum())
            entry["hours"] = int(rows.sum())
            out[block][str(year)] = entry
        entry = {f"missing_share_{name}": round(float(wind[cols].isna().any(axis=1).mean()), 4) for name, wind in copies.items()}
        out[block]["all"] = {**entry, "hours_from_ace": int(used[block].sum()), "hours": len(used)}
    return out


def delayed(ace: pd.DataFrame, hours: int) -> pd.DataFrame:
    """The table with every value moved `hours` later. A negative delay would look ahead and is refused."""
    if hours < 0:
        raise ValueError("the L1 measurements may be delayed, never advanced")
    return ace.shift(hours)


def validation_table(table: pd.DataFrame) -> pd.DataFrame:
    """Only the validation years: no train hour and no test hour reaches a model or a statistic."""
    return table[(table.index >= VAL_START) & (table.index < TEST_START)]


def train_table(omni: pd.DataFrame, ace: pd.DataFrame, delay: int = DELAYS[0]) -> pd.DataFrame:
    """Train years 2001 .. 2016 of `omni` with the real-time ACE solar wind delayed `delay` hours (issue 50).

    Dst and F10.7 stay from OMNI. Rows before TRAIN_ACE_START and from VAL_START on are dropped,
    so the table can only ever feed the training rows.
    """
    rows = omni[(omni.index >= TRAIN_ACE_START) & (omni.index < VAL_START)]
    return with_solar_wind(rows, delayed(ace[ace.index < VAL_START], delay))


def with_solar_wind(omni: pd.DataFrame, wind: pd.DataFrame) -> pd.DataFrame:
    """The OMNI table with its solar wind columns replaced by `wind`; Dst and F10.7 are kept."""
    out = omni.copy()
    out[SOLAR_WIND] = wind[SOLAR_WIND].reindex(omni.index)
    return out


def input_statistics(omni: pd.DataFrame, wind: pd.DataFrame) -> dict:
    """Per solar wind variable: bias and spread of real-time minus OMNI, and the missing shares."""
    stats = {}
    for col in SOLAR_WIND:
        a, o = wind[col].reindex(omni.index), omni[col]
        both = a.notna() & o.notna()
        diff = (a - o)[both]
        stats[col] = {
            "bias": round(float(diff.mean()), 4),
            "std_difference": round(float(diff.std()), 4),
            "correlation": round(float(np.corrcoef(a[both], o[both])[0, 1]), 4),
            "omni_mean": round(float(o[both].mean()), 4),
            "omni_std": round(float(o[both].std()), 4),
            "missing_share_realtime": round(float(a.isna().mean()), 4),
            "missing_share_omni": round(float(o.isna().mean()), 4),
            "hours_compared": int(both.sum()),
        }
    bz = (wind["bz_gsm"].reindex(omni.index) - omni["bz_gsm"]).dropna()
    density = (wind["proton_density"].reindex(omni.index) - omni["proton_density"]).dropna()
    if "b_vector_mag" in omni:
        # The ACE hourly Bt is the magnitude of the averaged vector, OMNI b_mag_avg the averaged magnitude.
        vector = (wind["b_mag_avg"].reindex(omni.index) - omni["b_vector_mag"]).dropna()
        stats["b_mag_avg"]["bias_to_omni_b_vector_mag"] = round(float(vector.mean()), 4)
        stats["b_mag_avg"]["std_difference_to_omni_b_vector_mag"] = round(float(vector.std()), 4)
    stats["bz_gsm"][f"share_abs_difference_above_{BZ_LARGE:g}nT"] = round(float((bz.abs() > BZ_LARGE).mean()), 4)
    stats["proton_density"]["share_realtime_below_omni"] = round(float((density < 0).mean()), 4)
    return stats


def coverage(ace: pd.DataFrame) -> dict:
    """Where the real-time record is missing: per year, and how much of it is in gaps a 3 hour fill bridges."""
    out = {}
    for label, col in {"imf": "bz_gsm", "plasma": "flow_speed"}.items():
        missing = ace[col].isna()
        lengths = missing.groupby((missing != missing.shift()).cumsum()[missing]).sum()
        out[label] = {
            "missing_share_by_year": {str(y): round(float(v), 4) for y, v in missing.groupby(ace.index.year).mean().items()},
            "gaps": int(len(lengths)),
            "longest_gap_hours": int(lengths.max()) if len(lengths) else 0,
            "share_of_missing_hours_in_gaps_up_to_3h": round(float(lengths[lengths <= 3].sum() / max(missing.sum(), 1)), 4),
        }
    return out


def alignment(omni: pd.DataFrame, ace: pd.DataFrame, delays=(0, 1, 2, 3)) -> dict:
    """Correlation with OMNI for each causal delay, a check of the time stamps and of the L1 travel time."""
    return {f"delay{d}h": {col: round(float(delayed(ace, d)[col].corr(omni[col])), 4) for col in ("bz_gsm", "by_gsm", "flow_speed")}
            for d in delays}


def issue_mask(index: pd.DatetimeIndex, lead: int = max(DELAYS)) -> np.ndarray:
    """Issue hours with WINDOW hours of validation history behind them, also after the longest delay."""
    return np.asarray(index >= pd.Timestamp(VAL_START) + pd.Timedelta(hours=WINDOW - 1 + lead))


def inputs_observed(table: pd.DataFrame) -> pd.Series:
    """True at hour t when every solar wind input was observed at each of the hours t-N_LAGS+1 .. t."""
    observed = table[SOLAR_WIND].notna().all(axis=1).astype(float)
    return observed.rolling(N_LAGS, min_periods=N_LAGS).min().fillna(0.0).astype(bool)


def interval(values: np.ndarray, digits: int = 3) -> list:
    """95% interval over the bootstrap resamples that hold at least one hour of the regime."""
    values = values[np.isfinite(values)]
    if not len(values):
        return [None, None]
    return [round(float(v), digits) for v in np.percentile(values, [2.5, 97.5])]


def score(frame: pd.DataFrame, reference: str, candidates: list[str], rows: np.ndarray | None = None) -> dict:
    """RMSE and skill per regime, and the paired block bootstrap of each candidate against `reference`.

    `frame` holds the observed Dst, persistence and one forecast column per input variant, in
    time order. `rows` limits the scored hours (the bootstrap still draws blocks of the full axis).
    """
    y = frame["observed"].to_numpy()
    rows = np.ones(len(y), dtype=bool) if rows is None else np.asarray(rows, dtype=bool)
    names = [reference, *candidates]
    out = {}
    for regime, mask_fn in REGIMES.items():
        mask = mask_fn(y) & rows
        result = {"n_hours": int(mask.sum())}
        if mask.any():
            base = frame["persistence"].to_numpy()[mask]
            result["rmse_persistence"] = round(rmse(y[mask], base), 4)
            value = {m: rmse(y[mask], frame[m].to_numpy()[mask]) for m in names}
            boot = block_bootstrap_rmse(y, {m: frame[m].to_numpy() for m in names}, mask)
            result["inputs"] = {
                m: {"rmse": round(value[m], 4), "rmse_ci95": interval(boot[:, j]),
                    "skill": round(skill(y[mask], frame[m].to_numpy()[mask], base), 4)}
                for j, m in enumerate(names)
            }
            result["differences"] = {}
            for j, m in enumerate(names[1:], start=1):
                low, high = interval(boot[:, j] - boot[:, 0])
                result["differences"][f"{m} minus {reference}"] = {
                    "rmse": round(value[m] - value[reference], 4),
                    "rmse_ci95": [low, high],
                    "mse_change_percent": round(100 * (value[m] ** 2 / value[reference] ** 2 - 1), 2),
                    "mse_change_percent_ci95": interval(100 * (boot[:, j] ** 2 / boot[:, 0] ** 2 - 1), 2),
                    "skill_change": round(result["inputs"][m]["skill"] - result["inputs"][reference]["skill"], 4),
                    "significant": bool(low is not None and (low > 0 or high < 0)),
                    "resamples_with_hours": int(np.isfinite(boot[:, 0]).sum()),
                }
        out[regime] = result
    return out


def forecast_frame(tables: dict[str, pd.DataFrame], predict, lead: int = max(DELAYS)) -> pd.DataFrame:
    """Observed Dst, persistence and `predict` on every table, indexed by the issue hour."""
    first = next(iter(tables.values()))
    frame = pd.DataFrame({"observed": first["dst"].shift(-HORIZON), "persistence": first["dst"]})
    for name, table in tables.items():
        frame[name] = predict(table).reindex(frame.index)
    return frame[issue_mask(frame.index, lead)].dropna()


def run_propagated(args) -> None:
    """Issue 82: the fixed 1 hour copy against the speed dependent bow shock delay copy."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from live_forecast import predict_gru, predict_xgb

    started = time.time()
    try:
        files = download(args.cache, (*KINDS, *POSITION))
        megabytes = sum(p.stat().st_size for p in files) / 1e6
        ace = load_ace(args.cache)
        loc = load_position(args.cache)
    finally:
        if not args.keep:
            shutil.rmtree(args.cache, ignore_errors=True)

    omni = validation_table(load_hourly())
    copies = {"ace_delay1h": delayed(ace, 1), "ace_propagated": propagated(ace, loc)}
    tables = {"omni": omni, **{k: with_solar_wind(omni, v) for k, v in copies.items()}}
    frames = {"xgb": forecast_frame(tables, predict_xgb, MAX_LEAD),
              "gru": forecast_frame(tables, lambda t: predict_gru(t).mean(axis=1), MAX_LEAD)}
    hours = frames["xgb"].index
    complete = inputs_observed(tables["omni"])
    for k in copies:
        complete &= inputs_observed(tables[k])
    complete = complete.reindex(hours).to_numpy()

    def compare(rows=None) -> dict:
        return {m: {"against_omni": score(f, "omni", list(copies), rows),
                    "propagated_against_fixed": score(f, "ace_delay1h", ["ace_propagated"], rows)}
                for m, f in frames.items()}

    stamp = lambda t: t.strftime("%Y-%m-%dT%H:%M")  # noqa: E731
    report = {
        "issue": 82,
        "title": "Speed dependent L1 to bow shock delay for the archived real-time ACE validation copy",
        "split": f"validation only, {VAL_START} .. 2020-12-31; no training; the table is cut to these years before any model call",
        "horizon_hours": HORIZON,
        "command": "python -m oculstorm.realtime_inputs --propagated",
        "source": {"url": BASE_URL, "files": len(files), "megabytes": round(megabytes, 2),
                   "pattern": "YYYYMM_ace_mag_1h.txt, YYYYMM_ace_swepam_1h.txt, YYYYMM_ace_loc_1h.txt",
                   "user_agent": USER_AGENT, "kept": bool(args.keep)},
        "configuration": {
            "models": "models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, loaded by scripts/live_forecast.py",
            "copies": {
                "ace_delay1h": "every L1 hour moved exactly 1 hour later (the copy of issue 31)",
                "ace_propagated": f"delay d = (X_ACE - {BOWSHOCK_RE:g} Re) * {EARTH_RADIUS_KM:g} km / V per L1 hour; "
                                  "1 hour where V or X is missing; each L1 hour spread over the two arrival hours it "
                                  f"overlaps, overlap weighted mean of observed values, NaN below {MIN_WEIGHT:g} hour of coverage",
            },
            "replaced_columns": SOLAR_WIND,
            "kept_from_parquet": ["dst", "f107"],
            "scored_hours": f"issue hours from {stamp(hours.min())} to {stamp(hours.max())}, the same for every input; "
                            f"the first {WINDOW - 1 + MAX_LEAD} hours only serve as input history",
            "router_issue_65": "not scored: its code (PR 71) is not on main",
        },
        "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired", "block_hours": 168, "resamples": 2000, "seed": 0,
                      "intervals": "95%; differences are candidate minus reference for the same model"},
        "delay_distribution": delay_distribution(ace, loc),
        "input_statistics": {k: input_statistics(omni, v) for k, v in copies.items()},
        "issue_hours": {"all": len(hours), "all_inputs_observed_last_6h_in_every_variant": int(complete.sum())},
        "scores": {"all_hours": compare(), "inputs_observed": compare(complete)},
    }
    report["seconds"] = round(time.time() - started)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    print(json.dumps(report["delay_distribution"], indent=1))
    for col in ("bz_gsm", "by_gsm", "flow_speed", "electric_field"):
        print(col, {k: v[col]["correlation"] for k, v in report["input_statistics"].items()},
              {k: v[col]["missing_share_realtime"] for k, v in report["input_statistics"].items()})
    for subset, by_model in report["scores"].items():
        for model, parts in by_model.items():
            print(f"\n{subset} / {model}")
            for part in parts.values():
                for regime, r in part.items():
                    for d, v in r.get("differences", {}).items():
                        print(f"  {regime} ({r['n_hours']:,} h) {d}: MSE {v['mse_change_percent']:+.1f}% {v['mse_change_percent_ci95']}")
    print(f"\n-> {args.out}")


def router_and_fill(df: pd.DataFrame, tables: dict[str, pd.DataFrame], seeds, limits=(1, 2, 3)) -> dict:
    """Issue 90: the issue 65 router k1 and the issue 80 fill before it, rescored on each table.

    Per table, all against the production XGBoost on the same inputs: router k1 (reduced members
    refitted per seed on the train years, as in oculstorm.reduced), the fill of k hours alone
    (production on filled inputs) and the fill before the router. The fill is also scored against
    the router on the same inputs. Scored hours are those of the other issue 90 comparisons.
    """
    import xgboost as xgb

    from . import carry_forward as cf
    from . import reduced

    production = xgb.XGBRegressor()
    production.load_model(ROOT / "models" / "xgb_dst_1h.ubj")
    fitted = {seed: reduced.fit_members(df, seed) for seed in seeds}

    def members(table: pd.DataFrame, seed: int, full: pd.Series) -> dict:
        m = fitted[seed]["models"]
        return {"full": full, "imf_only": reduced.predict(m["imf_only"], table),
                "dst_only": reduced.predict(m["dst_only"], table, use_solar_wind=False)}

    out = {"trees": {str(s): f["trees"] for s, f in fitted.items()}, "limits": list(limits), "inputs": {}}
    for label, table in tables.items():
        filled = {f"fill{k}": cf.carry_forward(table, k) for k in limits}
        full = reduced.predict(production, table)
        frame = pd.DataFrame({"observed": table["dst"].shift(-HORIZON), "persistence": table["dst"], "production": full})
        raw_choice = reduced.route(table, k=1)
        choices = {name: reduced.route(t, k=1) for name, t in filled.items()}
        full_filled = {name: reduced.predict(production, t) for name, t in filled.items()}
        for name in filled:
            frame[f"production_{name}"] = full_filled[name]
        for seed in seeds:
            frame[f"router_seed{seed}"] = reduced.routed(members(table, seed, full), raw_choice)
            for name, t in filled.items():
                frame[f"{name}_router_seed{seed}"] = reduced.routed(members(t, seed, full_filled[name]), choices[name])
        frame = frame[issue_mask(frame.index, 1)].dropna()
        hours = frame.index
        candidates = [c for c in frame.columns if c not in ("observed", "persistence", "production")]
        out["inputs"][label] = {
            "issue_hours": len(hours),
            "routing_share": {name: {m: round(float((c.reindex(hours) == m).mean()), 4) for m in ("full", "imf_only", "dst_only")}
                              for name, c in {"raw": raw_choice, **choices}.items()},
            "filled_share": {name: round(float(cf.filled_hours(table, t).reindex(hours).mean()), 4) for name, t in filled.items()},
            "against_production": score(frame, "production", candidates),
            "fill_against_router": {f"seed{s}": score(frame, f"router_seed{s}", [f"{n}_router_seed{s}" for n in filled]) for s in seeds},
        }
    return out


def run_combined(args) -> None:
    """Issue 97: (b) IMF mean and (c) IMF and speed mean of DSCOVR and ACE against (a) DSCOVR first, ACE fallback."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from live_forecast import predict_gru, predict_xgb

    started = time.time()
    hourly_cache = args.dscovr_cache / "dscovr_hourly.csv"  # only kept with --keep, to rescore without a new download
    try:
        files = download(args.cache)
        ace_megabytes = sum(p.stat().st_size for p in files) / 1e6
        ace = load_ace(args.cache)
        if hourly_cache.exists():
            dscovr = pd.read_csv(hourly_cache, index_col=0, parse_dates=True)[SOLAR_WIND]
            dscovr_source = json.loads((args.dscovr_cache / "source.json").read_text())
            dscovr_source["reused_hourly_cache"] = True
        else:
            dscovr, dscovr_source = load_dscovr(args.dscovr_cache, args.workers)
            if args.keep:
                dscovr.to_csv(hourly_cache)
                (args.dscovr_cache / "source.json").write_text(json.dumps(dscovr_source))
    finally:
        if not args.keep:
            shutil.rmtree(args.cache, ignore_errors=True)
            shutil.rmtree(args.dscovr_cache, ignore_errors=True)
    download_seconds = round(time.time() - started)

    merged, used = merge_primary(dscovr, ace)
    raw = {"dscovr_ace": merged}
    averaged = {}
    for name, cols in COMBINED.items():
        raw[name], averaged[name] = combine_monitors(dscovr, ace, merged, cols)
    copies = {f"{k}_delay1h": delayed(v, 1) for k, v in raw.items()}
    reference, candidates = "dscovr_ace_delay1h", [f"{k}_delay1h" for k in COMBINED]
    omni = validation_table(load_hourly())
    tables = {k: with_solar_wind(omni, v) for k, v in copies.items()}
    frames = {"xgb": forecast_frame(tables, predict_xgb, 1),
              "gru": forecast_frame(tables, lambda t: predict_gru(t).mean(axis=1), 1)}
    hours = frames["xgb"].index
    # Hours where both monitors observed the whole IMF block at each of the last N_LAGS hours (after the delay).
    imf_both = (delayed(dscovr, 1)[BLOCKS["imf"]].notna().all(axis=1) & delayed(ace, 1)[BLOCKS["imf"]].notna().all(axis=1))
    imf_both = imf_both.astype(float).rolling(N_LAGS, min_periods=N_LAGS).min().fillna(0.0).astype(bool)
    imf_both = imf_both.reindex(hours).fillna(False).to_numpy(dtype=bool)
    complete = inputs_observed(tables[reference]).reindex(hours).to_numpy(dtype=bool)

    def compare(rows=None) -> dict:
        return {m: score(f, reference, candidates, rows) for m, f in frames.items()}

    singles = {"dscovr_delay1h": delayed(dscovr, 1), "ace_delay1h": delayed(ace, 1), **copies}
    both_delayed = delayed(averaged["imf_speed_mean"].astype(float), 1).fillna(0.0).astype(bool)
    stamp = lambda t: t.strftime("%Y-%m-%dT%H:%M")  # noqa: E731
    report = {
        "issue": 97,
        "title": "Robust combination of the DSCOVR and ACE real-time monitors for the validation solar wind inputs",
        "split": f"validation only, {VAL_START} .. 2020-12-31; no training; the table is cut to these years before any model call",
        "horizon_hours": HORIZON,
        "command": "python -m oculstorm.realtime_inputs --primary dscovr --combine",
        "source": {
            "dscovr": {"url": DSCOVR_URL, "version": "the earliest processing time (p...) of each day", **dscovr_source},
            "ace": {"url": BASE_URL, "files": len(files), "megabytes": round(ace_megabytes, 2),
                    "pattern": "YYYYMM_ace_mag_1h.txt, YYYYMM_ace_swepam_1h.txt"},
            "user_agent": USER_AGENT, "kept": bool(args.keep), "download_and_read_seconds": download_seconds,
        },
        "configuration": {
            "models": "models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, loaded by scripts/live_forecast.py",
            "dscovr_minutes": "as issue 90: overall_quality 0, fill_flag 0 and backfill_flag 0 only; hourly mean needs "
                              f"{MIN_MINUTES} minutes per column (MIN_MINUTES of oculstorm/live.py)",
            "copies": {
                "dscovr_ace_delay1h": "(a) reference: DSCOVR first, ACE real-time block fallback (the issue 90 copy)",
                "imf_mean_delay1h": "(b) bz_gsm, by_gsm, b_mag_avg as the mean of DSCOVR and ACE per variable where both report, "
                                    "else the (a) value; plasma as (a)",
                "imf_speed_mean_delay1h": "(c) as (b) and flow_speed also the mean where both report; density and temperature as (a)",
            },
            "delay_hours": 1,
            "derived": "flow_pressure = 2e-6 * n * V^2, electric_field = -V * Bz * 1e-3, recomputed after combining, as oculstorm/live.py",
            "replaced_columns": SOLAR_WIND,
            "kept_from_parquet": ["dst", "f107"],
            "scored_hours": f"issue hours from {stamp(hours.min())} to {stamp(hours.max())}, the same for every input; "
                            f"the first {WINDOW} hours only serve as input history",
            "subsets": {"all_hours": "every scored hour",
                        "both_monitors_imf": f"both DSCOVR and ACE observed the whole IMF block at each of the last {N_LAGS} hours",
                        "inputs_observed": f"every input of (a) observed at each of the last {N_LAGS} hours"},
        },
        "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired", "block_hours": 168, "resamples": 2000, "seed": 0,
                      "intervals": "95%; differences are candidate minus (a) for the same model"},
        "averaged_share_of_hours": {name: {c: round(float(a[c].mean()), 4) for c in a.columns} for name, a in averaged.items()},
        "omni_source_share": {c: {str(int(k)) if k == k else "missing": round(float(v), 4)
                                  for k, v in omni[c].value_counts(normalize=True, dropna=False).items()}
                              for c in ("imf_spacecraft_id", "plasma_spacecraft_id")},
        "input_statistics": {k: input_statistics(omni, v) for k, v in copies.items()},
        "monitor_statistics_hours_both_report": monitor_statistics(omni, singles, both_delayed),
        "issue_hours": {"all": len(hours), "both_monitors_imf": int(imf_both.sum()), "inputs_observed": int(complete.sum())},
        "scores": {"all_hours": compare(), "both_monitors_imf": compare(imf_both), "inputs_observed": compare(complete)},
    }
    report["seconds"] = round(time.time() - started)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    for col, e in report["monitor_statistics_hours_both_report"].items():
        print(col, e["share_of_hours_both_monitors"], {k: v.get("std_difference") for k, v in e["all"].items()})
    for subset, by_model in report["scores"].items():
        for model, regimes in by_model.items():
            print(f"\n{subset} / {model}")
            for regime, r in regimes.items():
                for d, v in r.get("differences", {}).items():
                    print(f"  {regime} ({r['n_hours']:,} h) {d}: MSE {v['mse_change_percent']:+.1f}% {v['mse_change_percent_ci95']}")
    print(f"\n-> {args.out}")


def load_monitors(args) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The ACE real-time and the DSCOVR hourly tables of the validation years, not delayed, and their source notes.

    Downloads are deleted at the end unless --keep; with --keep the DSCOVR hourly table is cached to rescore
    without a new download.
    """
    started = time.time()
    hourly_cache = args.dscovr_cache / "dscovr_hourly.csv"
    try:
        files = download(args.cache)
        ace_megabytes = sum(p.stat().st_size for p in files) / 1e6
        ace = load_ace(args.cache)
        if hourly_cache.exists():
            dscovr = pd.read_csv(hourly_cache, index_col=0, parse_dates=True)[SOLAR_WIND]
            dscovr_source = json.loads((args.dscovr_cache / "source.json").read_text())
            dscovr_source["reused_hourly_cache"] = True
        else:
            dscovr, dscovr_source = load_dscovr(args.dscovr_cache, args.workers)
            if args.keep:
                dscovr.to_csv(hourly_cache)
                (args.dscovr_cache / "source.json").write_text(json.dumps(dscovr_source))
    finally:
        if not args.keep:
            shutil.rmtree(args.cache, ignore_errors=True)
            shutil.rmtree(args.dscovr_cache, ignore_errors=True)
    source = {
        "dscovr": {"url": DSCOVR_URL, "version": "the earliest processing time (p...) of each day", **dscovr_source},
        "ace": {"url": BASE_URL, "files": len(files), "megabytes": round(ace_megabytes, 2),
                "pattern": "YYYYMM_ace_mag_1h.txt, YYYYMM_ace_swepam_1h.txt"},
        "user_agent": USER_AGENT, "kept": bool(args.keep), "download_and_read_seconds": round(time.time() - started),
    }
    return ace, dscovr, source


def policy_bar(regimes: dict, difference: str) -> dict:
    """The promising bar of agents/retrain-policy.md for one candidate: overall MSE at least 2% lower,
    or storm MSE at least 3% lower with overall at most 1% higher, the claimed gain's interval excluding zero."""
    overall = regimes["all"]["differences"][difference]
    storm = regimes["storm (Dst <= -50)"].get("differences", {}).get(difference)
    overall_gain = overall["mse_change_percent"] <= -2.0 and overall["mse_change_percent_ci95"][1] < 0
    storm_gain = (storm is not None and storm["mse_change_percent"] <= -3.0 and storm["mse_change_percent_ci95"][1] < 0
                  and overall["mse_change_percent"] <= 1.0)
    return {"overall_mse_change_percent": overall["mse_change_percent"], "overall_ci95": overall["mse_change_percent_ci95"],
            "storm_mse_change_percent": storm and storm["mse_change_percent"], "storm_ci95": storm and storm["mse_change_percent_ci95"],
            "promising": bool(overall_gain or storm_gain)}


def run_speed_source(args) -> None:
    """Issue 113: (d) ACE speed and (e) ACE speed and temperature against (a) DSCOVR first, ACE fallback."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from live_forecast import predict_gru, predict_xgb

    started = time.time()
    ace, dscovr, source = load_monitors(args)
    merged, _ = merge_primary(dscovr, ace)
    raw = {"dscovr_ace": merged}
    swapped = {}
    for name, cols in SPEED_SOURCE.items():
        raw[name], swapped[name] = swap_source(ace, merged, cols)
    copies = {f"{k}_delay1h": delayed(v, 1) for k, v in raw.items()}
    reference, candidates = "dscovr_ace_delay1h", [f"{k}_delay1h" for k in SPEED_SOURCE]
    omni = validation_table(load_hourly())
    tables = {k: with_solar_wind(omni, v) for k, v in copies.items()}
    frames = {"xgb": forecast_frame(tables, predict_xgb, 1),
              "gru": forecast_frame(tables, lambda t: predict_gru(t).mean(axis=1), 1)}
    hours = frames["xgb"].index
    complete = inputs_observed(tables[reference]).reindex(hours).to_numpy(dtype=bool)

    def compare(rows=None) -> dict:
        return {m: score(f, reference, candidates, rows) for m, f in frames.items()}

    singles = {"dscovr_delay1h": delayed(dscovr, 1), "ace_delay1h": delayed(ace, 1), **copies}
    both = pd.DataFrame({c: dscovr[c].notna() & ace[c].reindex(dscovr.index).notna() for c in SPEED_SOURCE["ace_speed_temp"]})
    both_delayed = delayed(both.astype(float), 1).fillna(0.0).astype(bool)
    scores = {"all_hours": compare(), "inputs_observed": compare(complete)}
    stamp = lambda t: t.strftime("%Y-%m-%dT%H:%M")  # noqa: E731
    report = {
        "issue": 113,
        "title": "ACE first flow speed in the DSCOVR first real-time validation copy",
        "split": f"validation only, {VAL_START} .. 2020-12-31; no training; the table is cut to these years before any model call",
        "horizon_hours": HORIZON,
        "command": "python -m oculstorm.realtime_inputs --primary dscovr --speed-source ace",
        "source": source,
        "configuration": {
            "models": "models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, loaded by scripts/live_forecast.py",
            "dscovr_minutes": "as issue 90: overall_quality 0, fill_flag 0 and backfill_flag 0 only; hourly mean needs "
                              f"{MIN_MINUTES} minutes per column (MIN_MINUTES of oculstorm/live.py)",
            "copies": {
                "dscovr_ace_delay1h": "(a) reference: DSCOVR first, ACE real-time block fallback (the issue 90 copy)",
                "ace_speed_delay1h": "(d) as (a) with flow_speed from ACE real-time wherever the ACE hour reports it, else (a)",
                "ace_speed_temp_delay1h": "(e) as (d) and proton_temp from ACE real-time too; IMF and density as (a)",
            },
            "delay_hours": 1,
            "derived": "flow_pressure = 2e-6 * n * V^2, electric_field = -V * Bz * 1e-3, recomputed after the swap, as oculstorm/live.py",
            "replaced_columns": SOLAR_WIND,
            "kept_from_parquet": ["dst", "f107"],
            "scored_hours": f"issue hours from {stamp(hours.min())} to {stamp(hours.max())}, the same for every input; "
                            f"the first {WINDOW} hours only serve as input history",
            "subsets": {"all_hours": "every scored hour",
                        "inputs_observed": f"every input of (a) observed at each of the last {N_LAGS} hours"},
        },
        "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired", "block_hours": 168, "resamples": 2000, "seed": 0,
                      "intervals": "95%; differences are candidate minus (a) for the same model"},
        "swapped_share_of_hours": {name: {c: round(float(a[c].mean()), 4) for c in a.columns} for name, a in swapped.items()},
        "input_statistics": {k: input_statistics(omni, v) for k, v in copies.items()},
        "monitor_statistics_hours_both_report": monitor_statistics(omni, singles, both_delayed),
        "issue_hours": {"all": len(hours), "inputs_observed": int(complete.sum())},
        "scores": scores,
        "policy_bar_all_hours": {m: {c: policy_bar(scores["all_hours"][m], f"{c} minus {reference}") for c in candidates}
                                 for m in frames},
    }
    report["seconds"] = round(time.time() - started)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    for col, e in report["monitor_statistics_hours_both_report"].items():
        print(col, e["share_of_hours_both_monitors"], {k: (v.get("bias"), v.get("std_difference")) for k, v in e["all"].items()})
    for subset, by_model in report["scores"].items():
        for model, regimes in by_model.items():
            print(f"\n{subset} / {model}")
            for regime, r in regimes.items():
                for d, v in r.get("differences", {}).items():
                    print(f"  {regime} ({r['n_hours']:,} h) {d}: MSE {v['mse_change_percent']:+.2f}% {v['mse_change_percent_ci95']}")
    print(json.dumps(report["policy_bar_all_hours"], indent=1))
    print(f"\n-> {args.out}")


def run_dscovr(args) -> None:
    """Issue 90: DSCOVR first, ACE real-time fallback, against the ACE only copy and clean OMNI."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from live_forecast import predict_gru, predict_xgb

    started = time.time()
    hourly_cache = args.dscovr_cache / "dscovr_hourly.csv"  # only kept with --keep, to rescore without a new download
    try:
        files = download(args.cache)
        ace_megabytes = sum(p.stat().st_size for p in files) / 1e6
        ace = load_ace(args.cache)
        if hourly_cache.exists():
            dscovr = pd.read_csv(hourly_cache, index_col=0, parse_dates=True)[SOLAR_WIND]
            dscovr_source = json.loads((args.dscovr_cache / "source.json").read_text())
            dscovr_source["reused_hourly_cache"] = True
        else:
            dscovr, dscovr_source = load_dscovr(args.dscovr_cache, args.workers)
            if args.keep:
                dscovr.to_csv(hourly_cache)
                (args.dscovr_cache / "source.json").write_text(json.dumps(dscovr_source))
    finally:
        if not args.keep:
            shutil.rmtree(args.cache, ignore_errors=True)
            shutil.rmtree(args.dscovr_cache, ignore_errors=True)
    download_seconds = round(time.time() - started)

    merged, used = merge_primary(dscovr, ace)
    raw = {"ace": ace, "dscovr": dscovr, "dscovr_ace": merged}
    copies = {f"{k}_delay1h": delayed(v, 1) for k, v in raw.items()}
    omni = validation_table(load_hourly())
    tables = {"omni": omni, **{k: with_solar_wind(omni, v) for k, v in copies.items()}}
    frames = {"xgb": forecast_frame(tables, predict_xgb, 1),
              "gru": forecast_frame(tables, lambda t: predict_gru(t).mean(axis=1), 1)}
    hours = frames["xgb"].index
    complete = inputs_observed(tables["omni"])
    for k in copies:
        complete &= inputs_observed(tables[k])
    complete = complete.reindex(hours).to_numpy()

    def compare(rows=None) -> dict:
        return {m: {"against_omni": score(f, "omni", list(copies), rows),
                    "merged_against_ace_only": score(f, "ace_delay1h", ["dscovr_ace_delay1h"], rows)}
                for m, f in frames.items()}

    stamp = lambda t: t.strftime("%Y-%m-%dT%H:%M")  # noqa: E731
    report = {
        "issue": 90,
        "title": "DSCOVR first, ACE real-time fallback solar wind copy for the validation years",
        "split": f"validation only, {VAL_START} .. 2020-12-31; no training; the table is cut to these years before any model call",
        "horizon_hours": HORIZON,
        "command": "python -m oculstorm.realtime_inputs --primary dscovr",
        "source": {
            "dscovr": {"url": DSCOVR_URL, "pattern": f"{DSCOVR_PREFIX}/FC/f1m/YYYY/MM/oe_f1m_dscovr_sYYYYMMDD000000_..._pub.nc.gz and MAG/m1m/.../oe_m1m_...",
                       "version": "the earliest processing time (p...) of each day", **dscovr_source,
                       "streamed": "one day at a time, each file deleted right after it was read"},
            "ace": {"url": BASE_URL, "files": len(files), "megabytes": round(ace_megabytes, 2),
                    "pattern": "YYYYMM_ace_mag_1h.txt, YYYYMM_ace_swepam_1h.txt"},
            "user_agent": USER_AGENT, "kept": bool(args.keep), "download_and_read_seconds": download_seconds,
        },
        "configuration": {
            "models": "models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, loaded by scripts/live_forecast.py",
            "dscovr_minutes": "kept only with overall_quality 0, fill_flag 0 and backfill_flag 0; values at or below -99990 are NaN; "
                              "m1m bz_gsm, by_gsm, bt and f1m proton_speed, proton_density, proton_temperature",
            "hourly_rule": f"mean of the kept minutes binned by L1 time, NaN below {MIN_MINUTES} minutes per column (MIN_MINUTES of oculstorm/live.py)",
            "fallback": "per block (IMF: bz, by, bt; plasma: speed, density, temperature), the whole ACE real-time block of the hour "
                        "replaces the DSCOVR block where the DSCOVR block is incomplete and the ACE block is complete",
            "delay_hours": 1,
            "copies": {"ace_delay1h": "ACE real-time only, the copy of issue 31",
                       "dscovr_delay1h": "DSCOVR alone", "dscovr_ace_delay1h": "DSCOVR first, ACE fallback"},
            "derived": "flow_pressure = 2e-6 * n * V^2, electric_field = -V * Bz * 1e-3, as oculstorm/live.py",
            "replaced_columns": SOLAR_WIND,
            "kept_from_parquet": ["dst", "f107"],
            "scored_hours": f"issue hours from {stamp(hours.min())} to {stamp(hours.max())}, the same for every input; "
                            f"the first {WINDOW} hours only serve as input history",
            "router_and_fill": "issue 65 router k1 and issue 80 carry forward (k = 1, 2, 3, both blocks) on the ACE only and the merged "
                               f"copies, reduced members refitted with seeds {list(args.router_seeds)} (oculstorm.reduced.fit_members)",
        },
        "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired", "block_hours": 168, "resamples": 2000, "seed": 0,
                      "intervals": "95%; differences are candidate minus reference for the same model"},
        "missing_by_year": missing_by_year(raw, used),
        "coverage": {k: coverage(v) for k, v in raw.items()},
        "input_statistics": {k: input_statistics(omni, v) for k, v in copies.items()},
        "alignment_correlation_with_omni": {"dscovr": alignment(omni, dscovr)},
        "issue_hours": {"all": len(hours), "all_inputs_observed_last_6h_in_every_variant": int(complete.sum())},
        "scores": {"all_hours": compare(), "inputs_observed": compare(complete)},
    }
    if args.router_seeds:
        report["router_and_fill"] = router_and_fill(
            load_hourly(), {k: tables[k] for k in ("ace_delay1h", "dscovr_ace_delay1h")}, args.router_seeds)
    report["seconds"] = round(time.time() - started)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    for block, years in report["missing_by_year"].items():
        for year, e in years.items():
            print(block, year, {k: v for k, v in e.items()})
    for subset, by_model in report["scores"].items():
        for model, parts in by_model.items():
            print(f"\n{subset} / {model}")
            for part in parts.values():
                for regime, r in part.items():
                    for d, v in r.get("differences", {}).items():
                        print(f"  {regime} ({r['n_hours']:,} h) {d}: MSE {v['mse_change_percent']:+.1f}% {v['mse_change_percent_ci95']}")
    print(f"\n-> {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--cache", type=Path, default=CACHE, help="folder for the monthly files")
    parser.add_argument("--keep", action="store_true", help="do not delete the downloaded files at the end")
    parser.add_argument("--propagated", action="store_true",
                        help="issue 82: add the speed dependent bow shock delay copy and compare it with the fixed 1 hour copy")
    parser.add_argument("--primary", choices=["ace", "dscovr"], default="ace",
                        help="issue 90: dscovr builds the DSCOVR first, ACE fallback copy and scores it next to ACE only and OMNI")
    parser.add_argument("--dscovr-cache", type=Path, default=DSCOVR_CACHE, help="folder for the daily DSCOVR files")
    parser.add_argument("--workers", type=int, default=WORKERS, help="parallel DSCOVR day downloads")
    parser.add_argument("--router-seeds", type=int, nargs="*", default=[0, 1, 2],
                        help="issue 90: seeds of the issue 65 reduced members for the router and fill rescoring; none skips it")
    parser.add_argument("--combine", action="store_true",
                        help="issue 97 (needs --primary dscovr): average DSCOVR and ACE where both report and score against the fallback copy")
    parser.add_argument("--speed-source", choices=["dscovr", "ace"], default="dscovr",
                        help="issue 113 (needs --primary dscovr): ace takes the flow speed (and in a second copy the temperature) "
                             "from ACE wherever ACE reports and scores against the fallback copy")
    args = parser.parse_args()
    if args.speed_source == "ace":
        if args.primary != "dscovr" or args.combine:
            parser.error("--speed-source ace needs --primary dscovr and no --combine")
        args.out = args.out or OUT_SPEED
        run_speed_source(args)
        return
    if args.combine:
        if args.primary != "dscovr":
            parser.error("--combine needs --primary dscovr")
        args.out = args.out or OUT_COMBINED
        run_combined(args)
        return
    if args.primary == "dscovr":
        args.out = args.out or OUT_DSCOVR
        run_dscovr(args)
        return
    if args.propagated:
        args.out = args.out or OUT_PROPAGATED
        run_propagated(args)
        return
    args.out = args.out or OUT

    sys.path.insert(0, str(ROOT / "scripts"))
    from live_forecast import predict_gru, predict_xgb  # the models are loaded exactly as the live forecast does

    started = time.time()
    try:
        files = download(args.cache)
        megabytes = sum(p.stat().st_size for p in files) / 1e6
        ace = load_ace(args.cache)
    finally:
        if not args.keep:
            shutil.rmtree(args.cache, ignore_errors=True)

    omni = validation_table(load_hourly())
    name = lambda d: f"ace_delay{d}h"  # noqa: E731
    tables = {"omni": omni, **{name(d): with_solar_wind(omni, delayed(ace, d)) for d in DELAYS}}
    candidates = [name(d) for d in DELAYS]

    # XGBoost first, then torch with one thread: see predict_gru in scripts/live_forecast.py.
    frames = {"xgb": forecast_frame(tables, predict_xgb),
              "gru": forecast_frame(tables, lambda t: predict_gru(t).mean(axis=1))}
    hours = frames["xgb"].index
    complete = inputs_observed(tables["omni"])
    for d in DELAYS:
        complete &= inputs_observed(tables[name(d)])
    complete = complete.reindex(hours).to_numpy()

    stamp = lambda t: t.strftime("%Y-%m-%dT%H:%M")  # noqa: E731
    report = {
        "issue": 31,
        "title": "Production 1 hour models on validation with archived real-time ACE solar wind in place of OMNI",
        "split": f"validation only, {VAL_START} .. 2020-12-31; no training; the table is cut to these years before any model call",
        "horizon_hours": HORIZON,
        "source": {"url": BASE_URL, "files": len(files), "megabytes": round(megabytes, 2),
                   "pattern": "YYYYMM_ace_mag_1h.txt, YYYYMM_ace_swepam_1h.txt", "user_agent": USER_AGENT,
                   "kept": bool(args.keep)},
        "configuration": {
            "models": "models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, loaded by scripts/live_forecast.py",
            "replaced_columns": SOLAR_WIND,
            "kept_from_parquet": ["dst", "f107"],
            "missing": "status other than 0 or a value at or below -999 becomes NaN; XGBoost reads NaN, the GRU forward fills 3 hours and masks",
            "derived": "flow_pressure = 2e-6 * n * V^2, electric_field = -V * Bz * 1e-3, as oculstorm/live.py",
            "delays_hours": list(DELAYS),
            "scored_hours": f"issue hours from {stamp(hours.min())} to {stamp(hours.max())}, the same for every input; "
                            f"the first {WINDOW - 1 + max(DELAYS)} hours only serve as input history",
        },
        "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired", "block_hours": 168, "resamples": 2000, "seed": 0,
                      "intervals": "95%; differences are ACE inputs minus OMNI inputs for the same model"},
        "input_statistics": {name(d): input_statistics(omni, delayed(ace, d)) for d in DELAYS},
        "coverage": coverage(ace),
        "alignment_correlation_with_omni": alignment(omni, ace),
        "issue_hours": {"all": len(hours), "all_inputs_observed_last_6h_in_every_variant": int(complete.sum())},
        "scores": {
            "all_hours": {m: score(f, "omni", candidates) for m, f in frames.items()},
            "inputs_observed": {m: score(f, "omni", candidates, complete) for m, f in frames.items()},
        },
    }
    report["seconds"] = round(time.time() - started)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    for variant, stats in report["input_statistics"].items():
        print(f"\n{variant}: real-time minus OMNI")
        for col, s in stats.items():
            print(f"  {col:15s} bias {s['bias']:9.3f}  std {s['std_difference']:9.3f}  r {s['correlation']:.3f}  missing {100 * s['missing_share_realtime']:.1f}%")
    for subset, by_model in report["scores"].items():
        for model, regimes in by_model.items():
            print(f"\n{subset} / {model}")
            for regime, r in regimes.items():
                if not r["n_hours"]:
                    print(f"  {regime}: no hours")
                    continue
                line = "  ".join(f"{m} {v['rmse']:.3f} ({v['skill']:.3f})" for m, v in r["inputs"].items())
                print(f"  {regime} ({r['n_hours']:,} h): {line}")
                for d, v in r["differences"].items():
                    print(f"    {d}: MSE {v['mse_change_percent']:+.1f}% {v['mse_change_percent_ci95']}")
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
