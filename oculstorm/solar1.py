"""Issue 143: SOLAR-1 operational solar wind in place of OMNI on the post-cutoff holdout hours.

Usage: python -m oculstorm.solar1 [--omni data/raw/omni2_2026.dat] [--out reports/experiments/143-solar1-holdout.json]
Reads : the OMNI2 yearly file of 2026 (https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_2026.dat),
        the NCEI SOLAR-1 level 3 one minute MAG and SWiPS files and the SOLAR-1 definitive ephemeris
        (https://archive.data.noaa.gov/satellite-spaceweather/SWFO/SOLAR-1/), the committed 1 hour models
Writes: reports/experiments/143-solar1-holdout.json

Since 2026-06-30 the live forecast reads SOLAR-1, while the models were trained and validated on OMNI.
This scores the production models on the holdout hours after the last test hour with four copies of
the solar wind and the same settled OMNI Dst and F10.7:
  (a) OMNI as in reports/holdout.json, (b) SOLAR-1 for all eight solar wind columns,
  (c) SOLAR-1 IMF with OMNI plasma, (d) OMNI IMF with SOLAR-1 plasma.
Every copy is scored on the same issue hours: every input observed in both sources in each of the
last N_LAGS hours. Diagnostic only, no model is fit or chosen on these hours.

Nothing at or before the cutoff is read: the OMNI table is cut to the hours after it before anything
else, and the SOLAR-1 loader refuses any day at or before the cutoff day.

SOLAR-1 hours are built like the SWPC propagated product the live run reads: minutes with SWiPS
flags 0 and backfill 0 (MAG L3 carries no usable per minute flag, only fill values are dropped),
shifted by the flat delay (X - 13 Re) / V with X the GSE X of SOLAR-1 from the definitive
ephemeris, after its end from the 28 day predictive one (a fixed 235 Re where neither covers
the minute), binned by arrival hour and
averaged when an hour has at least MIN_MINUTES minutes. MAG minutes take the speed of the nearest
SWiPS minute within SPEED_TOLERANCE. Flow pressure and the electric field are derived as in
oculstorm/live.py.
"""
import argparse
import gzip
import io
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from oculstorm.features import N_LAGS, SOLAR_WIND
from oculstorm.live import MIN_MINUTES

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = "https://archive.data.noaa.gov/satellite-spaceweather"
PREFIXES = {"mag": "SWFO/SOLAR-1/MAG/mag-l3", "swips": "SWFO/SOLAR-1/SWIPS/swips-l3"}
EPHEM_PREFIX = "SWFO/SOLAR-1/auxiliary/Ephem_Def"
PREDICTED_PREFIX = "SWFO/SOLAR-1/auxiliary/Ephem_28day"
PREDICTED_NAME = re.compile(r"SWFO_Ephem_28day_(\d{7})_(\d{11})\.oem$")
PREDICTED_DAYS = 28
FILE_NAME = re.compile(r"oe_(mag|swips)-l3_solar1_s(\d{8})T000000Z_e\d{8}T\d{6}Z_p(\d{8}T\d{6})Z_pub\.nc\.gz$")
EPHEM_NAME = re.compile(r"SWFO_DefEphem_(\d{7})(\d{4})_(\d{7})(\d{4})_(\d{11})\.oem$")
CUTOFF = pd.Timestamp("2026-10-30T13:00")  # last hour of the test set
OMNI_URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_2026.dat"
OUT = ROOT / "reports" / "experiments" / "143-solar1-holdout.json"
USER_AGENT = "python-urllib"  # generic on purpose: nothing about the project or its owner
TIMEOUT = 120  # seconds per request
EPOCH = pd.Timestamp("1958-01-01")
FILL = -9990.0  # the L3 files mark missing values with -9999
EARTH_RADIUS_KM = 6371.0
BOWSHOCK_RE = 13.0  # as in the SWPC flat delay
FIXED_X_RE = 235.0  # SOLAR-1 X when no ephemeris covers a minute
SPEED_TOLERANCE = pd.Timedelta(minutes=10)
WORKERS = 4
IMF = ["bz_gsm", "by_gsm", "b_mag_avg"]
PLASMA = ["flow_speed", "proton_density", "proton_temp"]
COPIES = {
    "a_omni": "OMNI solar wind, as in reports/holdout.json",
    "b_solar1": "SOLAR-1 for all eight solar wind columns",
    "c_solar1_imf": "SOLAR-1 IMF with OMNI plasma",
    "d_solar1_plasma": "OMNI IMF with SOLAR-1 plasma",
}


def first_day(cutoff: pd.Timestamp = CUTOFF) -> pd.Timestamp:
    """The first whole day after the cutoff day; earlier SOLAR-1 days are never read."""
    return cutoff.normalize() + pd.Timedelta(days=1)


def check_day(day, cutoff: pd.Timestamp = CUTOFF) -> pd.Timestamp:
    day = pd.Timestamp(day).normalize()
    if day < first_day(cutoff):
        raise ValueError(f"SOLAR-1 day {day.date()} is at or before the cutoff day {cutoff.date()}; refused")
    return day


def _open(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(5)


def list_keys(prefix: str) -> list[str]:
    """Every object key under prefix in the NCEI S3 archive (list-type 2, follows continuation)."""
    keys, token = [], None
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if token:
            query["continuation-token"] = token
        text = _open(f"{ARCHIVE}/?{urllib.parse.urlencode(query)}").decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", text)
        token = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", text)
        if not token:
            return keys
        token = token.group(1)


def day_files(keys: list[str], kind: str) -> dict[pd.Timestamp, str]:
    """The newest processing of every day of one file kind."""
    best = {}
    for key in keys:
        match = FILE_NAME.search(key)
        if not match or match.group(1) != kind:
            continue
        day = pd.Timestamp(match.group(2))
        if day not in best or match.group(3) > best[day][0]:
            best[day] = (match.group(3), key)
    return {day: key for day, (_, key) in sorted(best.items())}


def ephemeris_files(keys: list[str]) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """(start, stop, key) of the definitive ephemeris files, newest creation per span."""
    best = {}
    for key in keys:
        match = EPHEM_NAME.search(key)
        if not match:
            continue
        start = pd.to_datetime(match.group(1) + match.group(2), format="%Y%j%H%M")
        stop = pd.to_datetime(match.group(3) + match.group(4), format="%Y%j%H%M")
        if (start, stop) not in best or match.group(5) > best[(start, stop)][0]:
            best[(start, stop)] = (match.group(5), key)
    return [(start, stop, key) for (start, stop), (_, key) in sorted(best.items())]


def predicted_files(keys: list[str]) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """(start, stop, key) of the 28 day predictive ephemeris files, newest creation per start."""
    best = {}
    for key in keys:
        match = PREDICTED_NAME.search(key)
        if not match:
            continue
        start = pd.to_datetime(match.group(1), format="%Y%j")
        if start not in best or match.group(2) > best[start][0]:
            best[start] = (match.group(2), key)
    return [(start, start + pd.Timedelta(days=PREDICTED_DAYS), key) for start, (_, key) in sorted(best.items())]


def parse_oem(text: str) -> pd.DataFrame:
    """Position (km, EME2000, Earth centred) of a CCSDS OEM file, indexed by UTC time."""
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 7 and re.match(r"\d{4}-\d{2}-\d{2}T", parts[0]):
            rows.append((parts[0], float(parts[1]), float(parts[2]), float(parts[3])))
    frame = pd.DataFrame(rows, columns=["time", "x", "y", "z"])
    frame.index = pd.to_datetime(frame.pop("time"))
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def sun_direction(times: pd.DatetimeIndex) -> np.ndarray:
    """Unit vector from Earth to the Sun in mean equatorial coordinates (Astronomical Almanac low precision, 0.01 deg)."""
    n = (times - pd.Timestamp("2000-01-01T12:00")) / pd.Timedelta(days=1)
    n = np.asarray(n, dtype=float)
    mean_longitude = np.radians((280.460 + 0.9856474 * n) % 360)
    anomaly = np.radians((357.528 + 0.9856003 * n) % 360)
    longitude = mean_longitude + np.radians(1.915) * np.sin(anomaly) + np.radians(0.020) * np.sin(2 * anomaly)
    obliquity = np.radians(23.439 - 4e-7 * n)
    return np.column_stack([np.cos(longitude), np.cos(obliquity) * np.sin(longitude), np.sin(obliquity) * np.sin(longitude)])


def x_gse_re(position: pd.DataFrame) -> pd.Series:
    """GSE X (toward the Sun) in Earth radii from EME2000 positions in km."""
    xyz = position[["x", "y", "z"]].to_numpy()
    x = (xyz * sun_direction(position.index)).sum(axis=1) / EARTH_RADIUS_KM
    return pd.Series(x, index=position.index)


def _times(values) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(EPOCH + pd.to_timedelta(np.asarray(values, dtype=float), unit="us"))


def _clean(values) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return np.where(np.isfinite(values) & (values > FILL), values, np.nan)


def read_mag(raw: bytes) -> pd.DataFrame:
    """One minute GSM field of a MAG L3 day file (gzip bytes): bz_gsm, by_gsm and the averaged magnitude."""
    from scipy.io import netcdf_file

    with netcdf_file(io.BytesIO(gzip.decompress(raw)), "r", mmap=False) as nc:
        index = _times(nc.variables["time_min"].data.copy())
        gsm = _clean(nc.variables["b_gsm_min"].data.copy())
        total = _clean(nc.variables["b_gsm_sphr_min"].data[:, 0].copy())
    frame = pd.DataFrame({"by_gsm": gsm[:, 1], "bz_gsm": gsm[:, 2], "b_mag_avg": total}, index=index)
    return frame.dropna(how="all")


def read_swips(raw: bytes) -> pd.DataFrame:
    """One minute proton moments of a SWiPS L3 day file (gzip bytes), only minutes with flags 0 and backfill 0."""
    from scipy.io import netcdf_file

    with netcdf_file(io.BytesIO(gzip.decompress(raw)), "r", mmap=False) as nc:
        if nc.variables["time_utc"].data.size == 0:
            return pd.DataFrame(columns=PLASMA, dtype=float)
        index = _times(nc.variables["time_utc"].data.copy())
        good = (nc.variables["flags"].data == 0) & (nc.variables["backfill"].data == 0)
        frame = pd.DataFrame({
            "flow_speed": _clean(nc.variables["speed_proton"].data.copy()),
            "proton_density": _clean(nc.variables["n_proton"].data.copy()),
            "proton_temp": _clean(nc.variables["T_proton"].data.copy()),
        }, index=index)
    frame = frame[good]
    frame = frame[(frame["flow_speed"] > 0) & (frame["proton_density"] > 0) & (frame["proton_temp"] > 0)]
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def x_at(times: pd.DatetimeIndex, x_re: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """SOLAR-1 GSE X at `times`, interpolated in the ephemeris; FIXED_X_RE outside it. Also the mask of covered minutes."""
    out = np.full(len(times), FIXED_X_RE)
    covered = np.zeros(len(times), dtype=bool)
    if len(x_re):
        t = times.asi8.astype(float)
        e = x_re.index.asi8.astype(float)
        covered = (t >= e[0]) & (t <= e[-1])
        out[covered] = np.interp(t[covered], e, x_re.to_numpy())
    return out, covered


def arrival(minutes: pd.DataFrame, speed: np.ndarray, x_re: pd.Series) -> pd.DatetimeIndex:
    """Arrival time at Earth of every minute with the flat SWPC delay (X - 13 Re) / V."""
    x, _ = x_at(minutes.index, x_re)
    delay = (x - BOWSHOCK_RE) * EARTH_RADIUS_KM / speed
    return minutes.index + pd.to_timedelta(delay, unit="s")


def hourly(minutes: pd.DataFrame, arrive: pd.DatetimeIndex, min_minutes: int = MIN_MINUTES) -> pd.DataFrame:
    """Means per arrival hour (stamped at the start of the hour, OMNI convention), hours with too few minutes missing."""
    grouped = minutes.groupby(arrive.floor("h"))
    return grouped.mean().where(grouped.count() >= min_minutes)


def solar1_hourly(mag: pd.DataFrame, swips: pd.DataFrame, x_re: pd.Series) -> pd.DataFrame:
    """The eight OMNI solar wind columns from SOLAR-1 minutes, propagated to the bow shock."""
    plasma = pd.DataFrame(columns=PLASMA, dtype=float)
    if len(swips):
        plasma = hourly(swips, arrival(swips, swips["flow_speed"].to_numpy(), x_re))
    imf = pd.DataFrame(columns=IMF, dtype=float)
    if len(mag) and len(swips):
        speed = swips["flow_speed"].reindex(mag.index, method="nearest", tolerance=SPEED_TOLERANCE)
        keep = speed.notna().to_numpy()
        imf = hourly(mag[keep], arrival(mag[keep], speed[keep].to_numpy(), x_re))
    out = imf.join(plasma, how="outer").reindex(columns=[*IMF, *PLASMA])
    out["flow_pressure"] = 2e-6 * out["proton_density"] * out["flow_speed"] ** 2
    out["electric_field"] = -out["flow_speed"] * out["bz_gsm"] * 1e-3
    return out[SOLAR_WIND]


def mixed(omni: pd.DataFrame, solar1: pd.DataFrame, imf_from: str, plasma_from: str) -> pd.DataFrame:
    """The OMNI table with the IMF and the plasma each taken from one source; derived columns recomputed."""
    sources = {"omni": omni, "solar1": solar1.reindex(omni.index)}
    out = omni.copy()
    out[IMF] = sources[imf_from][IMF].to_numpy()
    out[PLASMA] = sources[plasma_from][PLASMA].to_numpy()
    if plasma_from == "solar1":
        out["flow_pressure"] = sources["solar1"]["flow_pressure"].to_numpy()
    if (imf_from, plasma_from) != ("omni", "omni"):
        out["electric_field"] = -out["flow_speed"] * out["bz_gsm"] * 1e-3
    return out


def copies(omni: pd.DataFrame, solar1: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "a_omni": omni.copy(),
        "b_solar1": mixed(omni, solar1, "solar1", "solar1"),
        "c_solar1_imf": mixed(omni, solar1, "solar1", "omni"),
        "d_solar1_plasma": mixed(omni, solar1, "omni", "solar1"),
    }


def both_observed(omni: pd.DataFrame, solar1: pd.DataFrame, lags: int = N_LAGS) -> pd.Series:
    """True at hour t when every solar wind input is observed in both sources at each of the hours t-lags+1 .. t."""
    s1 = solar1.reindex(omni.index)
    observed = (omni[SOLAR_WIND].notna().all(axis=1) & s1[SOLAR_WIND].notna().all(axis=1)).astype(float)
    return observed.rolling(lags, min_periods=lags).min().fillna(0.0).astype(bool)


def read_omni_year(path: Path, after: pd.Timestamp = CUTOFF) -> pd.DataFrame:
    """The hours strictly after `after` of an OMNI2 yearly file, parsed as scripts/build_dataset.py does."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from build_dataset import COLUMNS

    names = [c for c, _ in COLUMNS]
    df = pd.read_csv(path, sep=r"\s+", header=None, names=names)
    df.index = pd.to_datetime(df["year"].astype(str) + df["doy"].astype(str).str.zfill(3), format="%Y%j") \
        + pd.to_timedelta(df["hour"], unit="h")
    df.index.name = "time"
    df = df[df.index > after]  # nothing at or before the cutoff goes further
    for name, fill in COLUMNS:
        if fill is not None:
            df[name] = df[name].astype("float64").mask(df[name] == fill).astype("float32")
    df = df.loc[: df["dst"].last_valid_index()]
    if not (df.index.to_series().diff().dropna() == pd.Timedelta("1h")).all():
        raise ValueError("OMNI time axis is not a regular 1 hour grid")
    return df


def load_day(day: pd.Timestamp, keys: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """MAG and SWiPS minutes of one day; the downloaded bytes are kept in memory only."""
    check_day(day)
    out = []
    for kind in ("mag", "swips"):
        key = keys.get(kind)
        if key is None:
            out.append(pd.DataFrame())
            continue
        raw = _open(f"{ARCHIVE}/{key}")
        out.append(read_mag(raw) if kind == "mag" else read_swips(raw))
    return out[0], out[1]


def load_solar1(days: list[pd.Timestamp], workers: int = WORKERS) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """MAG and SWiPS minutes of `days` and the files used per kind."""
    for day in days:
        check_day(day)
    months = sorted({day.strftime("%Y/%m") for day in days})
    files = {kind: {} for kind in PREFIXES}
    for kind, prefix in PREFIXES.items():
        for month in months:
            files[kind].update(day_files(list_keys(f"{prefix}/{month}/"), kind))
    tasks = [(day, {kind: files[kind].get(day) for kind in PREFIXES}) for day in days]
    with ThreadPoolExecutor(workers) as pool:
        loaded = list(pool.map(lambda task: load_day(task[0], task[1]), tasks))
    mag = pd.concat([m for m, _ in loaded if len(m)]).sort_index() if any(len(m) for m, _ in loaded) else pd.DataFrame(columns=IMF)
    swips = pd.concat([s for _, s in loaded if len(s)]).sort_index() if any(len(s) for _, s in loaded) else pd.DataFrame(columns=PLASMA)
    used = {kind: {str(day.date()): (keys[kind].rsplit("/", 1)[-1] if keys[kind] else None) for day, keys in tasks} for kind in PREFIXES}
    return mag, swips, used


def _positions(chosen: list[tuple[pd.Timestamp, pd.Timestamp, str]]) -> pd.DataFrame:
    if not chosen:
        return pd.DataFrame(columns=["x", "y", "z"], dtype=float)
    position = pd.concat([parse_oem(_open(f"{ARCHIVE}/{key}").decode()) for _, _, key in chosen])
    return position[~position.index.duplicated(keep="last")].sort_index()


def merge_ephemeris(definitive: pd.DataFrame, predicted: pd.DataFrame) -> pd.DataFrame:
    """Definitive positions where they exist, predictive ones only after the last definitive time."""
    if len(definitive) and len(predicted):
        predicted = predicted[predicted.index > definitive.index.max()]
    parts = [p for p in (definitive, predicted) if len(p)]
    return pd.concat(parts).sort_index() if parts else definitive


def load_ephemeris(start: pd.Timestamp, stop: pd.Timestamp) -> tuple[pd.Series, dict]:
    """SOLAR-1 GSE X (Re) over [start, stop]: the definitive ephemeris, then the 28 day predictive one after its end."""
    months = [m.strftime("%Y/%m") for m in pd.period_range(start - pd.Timedelta(days=PREDICTED_DAYS), stop, freq="M")]
    definitive_keys, predicted_keys = [], []
    for month in months:
        definitive_keys += list_keys(f"{EPHEM_PREFIX}/{month}/")
        predicted_keys += list_keys(f"{PREDICTED_PREFIX}/{month}/")
    chosen = [(a, b, key) for a, b, key in ephemeris_files(definitive_keys) if b >= start and a <= stop]
    definitive = _positions(chosen)
    after = definitive.index.max() if len(definitive) else start
    predicted_chosen = [(a, b, key) for a, b, key in predicted_files(predicted_keys) if b >= after and a <= stop]
    position = merge_ephemeris(definitive, _positions(predicted_chosen))
    position = position[(position.index >= start) & (position.index <= stop)]
    used = {"definitive": [key.rsplit("/", 1)[-1] for _, _, key in chosen],
            "predictive_after_definitive_end": [key.rsplit("/", 1)[-1] for _, _, key in predicted_chosen],
            "definitive_end": after.strftime("%Y-%m-%dT%H:%M") if len(definitive) else None}
    return (x_gse_re(position) if len(position) else pd.Series(dtype=float)), used


def input_statistics(omni: pd.DataFrame, solar1: pd.DataFrame, rows: pd.Series) -> dict:
    """Per solar wind variable: SOLAR-1 against OMNI on the scored hours and on every hour both observe."""
    out = {}
    s1 = solar1.reindex(omni.index)
    for col in SOLAR_WIND:
        entry = {}
        for name, mask in {"scored_issue_hours": rows, "all_hours_both_observed": pd.Series(True, index=omni.index)}.items():
            both = s1[col].notna() & omni[col].notna() & mask.reindex(omni.index).fillna(False).astype(bool)
            a, o = s1[col][both], omni[col][both].astype(float)
            if both.sum() < 3:
                entry[name] = {"hours": int(both.sum())}
                continue
            item = {"hours": int(both.sum()), "omni_mean": round(float(o.mean()), 4), "solar1_mean": round(float(a.mean()), 4),
                    "bias": round(float((a - o).mean()), 4), "std_difference": round(float((a - o).std()), 4),
                    "correlation": round(float(np.corrcoef(a, o)[0, 1]), 4)}
            if (o > 0).all() and (a > 0).all():
                ratio = a / o
                item["median_ratio"] = round(float(ratio.median()), 4)
                item["ratio_p10_p90"] = [round(float(v), 4) for v in ratio.quantile([0.1, 0.9])]
            entry[name] = item
        out[col] = entry
    return out


def run(args) -> dict:
    sys.path.insert(0, str(ROOT / "scripts"))
    from live_forecast import predict_gru, predict_xgb
    from score_holdout import forecasts

    from oculstorm.metrics import paired_comparison

    started = time.time()
    omni = read_omni_year(args.omni, CUTOFF)
    observed = omni[SOLAR_WIND].notna().all(axis=1)
    last_needed = observed[observed].index.max() if observed.any() else omni.index.max()
    days = list(pd.date_range(first_day(CUTOFF), last_needed.normalize() + pd.Timedelta(days=1), freq="D"))
    x_re, ephem_used = load_ephemeris(days[0], days[-1] + pd.Timedelta(days=1))
    mag, swips, used = load_solar1(days)
    solar1 = solar1_hourly(mag, swips, x_re)
    _, covered = x_at(swips.index, x_re) if len(swips) else (None, np.zeros(0, dtype=bool))

    tables = copies(omni, solar1)
    predictors = {"xgb": predict_xgb, "gru": predict_gru}
    frames = {name: forecasts(table, predictors) for name, table in tables.items()}
    full = frames["a_omni"]
    reproduction = {"rule": "copy (a) on every hour the holdout rule of scripts/score_holdout.py scores (OMNI inputs only)",
                    "hours": int(len(full))}
    for model in ("gru", "xgb"):
        err, ref = full["observed"] - full[model], full["observed"] - full["persistence"]
        reproduction[f"{model}_skill"] = round(float(1 - (err**2).mean() / (ref**2).mean()), 4) if len(full) else None
    rows = both_observed(omni, solar1)
    target_hours = (rows[rows].index + pd.Timedelta(hours=1))
    common = frames["a_omni"].index.intersection(target_hours)
    for frame in frames.values():
        common = common.intersection(frame.index)
    frames = {name: frame.loc[common] for name, frame in frames.items()}
    base = frames["a_omni"]
    for name, frame in frames.items():
        if not np.allclose(frame["persistence"], base["persistence"]) or not np.allclose(frame["observed"], base["observed"]):
            raise AssertionError(f"copy {name} does not share Dst with the OMNI copy")

    y, reference = base["observed"].to_numpy(), base["persistence"].to_numpy()
    results = {}
    for model in ("gru", "xgb"):
        results[model] = {}
        for name, frame in frames.items():
            pred = frame[model].to_numpy()
            entry = {"rmse": round(float(np.sqrt(np.mean((y - pred) ** 2))), 4),
                     "skill": round(float(1 - np.mean((y - pred) ** 2) / np.mean((y - reference) ** 2)), 4)}
            if name != "a_omni":
                entry["against_a_omni"] = paired_comparison(y, reference, base[model].to_numpy(), pred,
                                                            n_boot=args.n_boot, block=args.block, seed=0)
            results[model][name] = entry

    issue_rows = pd.Series(True, index=common - pd.Timedelta(hours=1))
    stamp = lambda t: t.strftime("%Y-%m-%dT%H:%M")  # noqa: E731
    gru_b = results["gru"]["b_solar1"]["against_a_omni"]["all"]
    low, high = gru_b["mse_change_pct_ci95"]
    verdict = "worse" if low > 0 else "no-gain"
    return {
        "issue": 143,
        "purpose": "share of the live gap from the SOLAR-1 monitor: production models on post-cutoff holdout hours, SOLAR-1 against OMNI solar wind, settled OMNI Dst",
        "cutoff": stamp(CUTOFF),
        "omni_file": OMNI_URL.rsplit("/", 1)[-1],
        "omni_hours_after_cutoff": len(omni),
        "newest_omni_hour": stamp(omni.index.max()),
        "newest_omni_hour_all_solar_wind": stamp(last_needed),
        "solar1_days": [str(days[0].date()), str(days[-1].date())],
        "solar1_minutes": {"mag": int(len(mag)), "swips_flags0_backfill0": int(len(swips))},
        "solar1_days_with_swips_minutes": int(swips.index.normalize().nunique()) if len(swips) else 0,
        "solar1_files": used,
        "propagation": {
            "rule": "flat delay (X - 13 Re) / V per minute, binned by arrival hour, hourly mean with at least MIN_MINUTES minutes",
            "min_minutes": MIN_MINUTES,
            "x_source": "SOLAR-1 ephemeris (EME2000, projected on the Earth-Sun line): definitive, then the 28 day predictive one after the definitive end" if len(x_re) else f"fixed {FIXED_X_RE} Re",
            "ephemeris_files": ephem_used,
            "share_swips_minutes_with_ephemeris": round(float(covered.mean()), 4) if len(covered) else None,
            "x_gse_re_range": [round(float(x_re.min()), 2), round(float(x_re.max()), 2)] if len(x_re) else None,
            "fixed_x_re_fallback": FIXED_X_RE,
            "imf_speed": f"speed of the nearest SWiPS minute within {int(SPEED_TOLERANCE.total_seconds() // 60)} minutes",
            "quality": "SWiPS flags 0 and backfill 0; MAG L3 flags are a constant fill value, only fill values dropped",
            "derived": "flow_pressure = 2e-6 n V^2, electric_field = -V Bz 1e-3, as in oculstorm/live.py",
        },
        "copies": COPIES,
        "hour_rule": f"same target hours for every copy: issue hour has every solar wind input observed in both OMNI and SOLAR-1 in each of the last {N_LAGS} hours, a full GRU window of post-cutoff history, and both models give a forecast",
        "omni_holdout_reproduction": reproduction,
        "hours": int(len(common)),
        "storm_hours": int((y <= -50).sum()),
        "first_target_hour": stamp(common.min()) if len(common) else None,
        "last_target_hour": stamp(common.max()) if len(common) else None,
        "persistence_rmse": round(float(np.sqrt(np.mean((y - reference) ** 2))), 4),
        "skill": "1 - MSE_model / MSE_persistence",
        "bootstrap": {"method": "oculstorm.metrics.paired_comparison", "block_hours": args.block, "resamples": args.n_boot, "seed": 0},
        "results": results,
        "input_statistics": input_statistics(omni, solar1, issue_rows),
        "omni_source_spacecraft_on_scored_issue_hours": {
            col: {str(int(k)) if k == k else "missing": int(v)
                  for k, v in omni[col].reindex(issue_rows.index).value_counts(dropna=False).items()}
            for col in ("imf_spacecraft_id", "plasma_spacecraft_id")},
        "omni_source_note": "OMNI spacecraft ids: 51 Wind, 71 ACE, 60 Geotail, 52 IMP8 (OMNI2 format)",
        "verdict": {
            "rule": "GRU, all hours: result:worse when the 95% interval of the MSE change of (b) against (a) is above zero, result:no-gain otherwise",
            "gru_b_mse_change_pct": gru_b["mse_change_pct"],
            "gru_b_mse_change_pct_ci95": [low, high],
            "label": f"result:{verdict}",
        },
        "test_years_read": False,
        "run_seconds": round(time.time() - started, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--omni", type=Path, default=ROOT / "data" / "raw" / "omni2_2026.dat")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--block", type=int, default=24)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    payload = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({k: payload[k] for k in ("hours", "storm_hours", "first_target_hour", "last_target_hour", "verdict")}, indent=1))
    for model, entries in payload["results"].items():
        for name, entry in entries.items():
            change = entry.get("against_a_omni", {}).get("all", {})
            print(f"{model} {name}: rmse {entry['rmse']} skill {entry['skill']} "
                  f"mse change {change.get('mse_change_pct', '-')} {change.get('mse_change_pct_ci95', '')}")


if __name__ == "__main__":
    main()
