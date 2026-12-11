"""Rebuild the unsettled newest Dst hour from a real-time ground magnetometer change (issue 119).

At issue time t the newest quick-look hour Dst(t) is not settled, but Dst(t-1) is. An
independent ground network measures the change between the two hours, so

    Dst_in(t) = Dst(t-1) + scale * (G(t) - G(t-1)),

with G the hourly mean of a ground disturbance series over the minutes of hour t, that is
t:00 to t:59 for the OMNI hour labelled t. Only changes are used, so no baseline or secular
variation is needed. Two ground series are used:

- stations: the mean over Honolulu (HON), San Juan (SJG) and Guam (GUA) of the hourly change of
  H divided by the cosine of the dipole latitude, the classic Dst recipe; the cleaned version
  first drops spikes (`clean_change`) and subtracts a causal estimate of the daily Sq change
  (`remove_sq`) per station;
- ux3: the USGS 3 station near real-time Dst (observatory USGS, element UX3), which exists in
  validation only from 2019-09 to 2020-10.

Data comes from the USGS geomagnetism web service (https://geomag.usgs.gov/ws/data/), one month
of 1 minute values per request, and is cached as hourly means in a directory the caller passes
and deletes afterwards. Experiment code, validation only; nothing in the live path uses it.

Issue 140 adds the station set Kyoto itself uses (Kakioka, Honolulu, San Juan, Hermanus,
`STATIONS_KYOTO`) from the INTERMAGNET GIN web service at BGS (`gin_hourly_series`) and the Kyoto
normalisation (`kyoto_change`): the mean of the station changes divided by the mean cosine of
their dipole latitudes, over the stations that have the hour.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

SERVICE = "https://geomag.usgs.gov/ws/data/"
STATIONS = {"HON": (21.316, -158.0), "SJG": (18.111, -66.150), "GUA": (13.588, 144.867)}  # geographic lat, lon
DIPOLE_POLE = (80.5, -72.7)  # IGRF dipole north pole near 2017 to 2020, lat, lon
MIN_MINUTES = 45  # an hour with fewer valid minutes has no hourly mean
SPIKE_LIMIT = 50.0  # nT; a larger hourly change of one station (after the cosine) is taken as an artifact
SQ_DAYS = 27  # days of past changes for the causal Sq estimate, about one solar rotation

GIN_SERVICE = "https://imag-data.bgs.ac.uk/GIN_V1/GINServices"  # INTERMAGNET GIN at BGS (issue 140)
STATIONS_KYOTO = {"KAK": (36.232, 140.186), "HON": (21.320, -158.0), "SJG": (18.110, -66.150),
                  "HER": (-34.425, 19.225)}  # geographic lat, lon from the GIN capabilities
LAST_MINUTE = {"KAK": 50}  # newest minute of hour t a live run at about t+1:08 sees; KAK reaches the service ~14 min late


def dipole_latitude(lat: float, lon: float, pole: tuple[float, float] = DIPOLE_POLE) -> float:
    """Dipole latitude in degrees of a site at geographic `lat`, `lon`."""
    p_lat, p_lon = np.radians(pole)
    la, lo = np.radians(lat), np.radians(lon)
    s = np.sin(la) * np.sin(p_lat) + np.cos(la) * np.cos(p_lat) * np.cos(lo - p_lon)
    return float(np.degrees(np.arcsin(s)))


def hourly_mean(minutes: pd.Series, min_minutes: int = MIN_MINUTES, last_minute: int = 59) -> pd.Series:
    """Mean of the minutes t:00 .. t:`last_minute` labelled t; NaN with fewer than `min_minutes` valid minutes.

    Hour t reads only minutes inside [t, t + 1h), so nothing after the end of hour t enters it.
    """
    minutes = minutes.astype(float)
    if last_minute < 59:
        minutes = minutes.where(minutes.index.minute <= last_minute)
    grouped = minutes.resample("h", label="left", closed="left")
    mean, count = grouped.mean(), grouped.count()
    return mean.where(count >= min_minutes)


def hourly_change(hourly: pd.Series) -> pd.Series:
    """G(t) - G(t-1) on a regular hourly index; NaN if either hour is missing."""
    hourly = hourly.asfreq("h")
    return hourly - hourly.shift(1)


def clean_change(change: pd.Series, limit: float = SPIKE_LIMIT) -> pd.Series:
    """The change with hours of |change| above `limit` nT set missing (spikes and baseline jumps)."""
    return change.where(change.abs() <= limit)


def remove_sq(change: pd.Series, days: int = SQ_DAYS) -> pd.Series:
    """Change minus the median change at the same UT hour of the previous `days` days.

    A causal estimate of the regular daily (Sq) variation, which dominates quiet hourly changes
    of a single station and is not part of Dst. Row t reads only rows t - 24 h, t - 48 h, ...
    """
    change = change.asfreq("h")
    past = pd.concat([change.shift(24 * k) for k in range(1, days + 1)], axis=1)
    return change - past.median(axis=1, skipna=True)


def station_change(changes: dict[str, pd.Series], latitudes: dict[str, float]) -> pd.Series:
    """Mean over stations of dH(t) / cos(dipole latitude), over the stations that have hour t."""
    frame = pd.DataFrame({name: changes[name] / np.cos(np.radians(latitudes[name])) for name in changes})
    return frame.mean(axis=1, skipna=True)


def kyoto_change(changes: dict[str, pd.Series], latitudes: dict[str, float]) -> pd.Series:
    """Kyoto normalisation: mean over stations of dH(t) divided by the mean cos(dipole latitude) of the same stations.

    Only the stations that have hour t enter both means, so a missing station changes the
    denominator with the numerator, as Kyoto does.
    """
    frame = pd.DataFrame(changes)
    cosine = pd.Series({name: np.cos(np.radians(latitudes[name])) for name in frame.columns})
    present = frame.notna()
    return frame.mean(axis=1, skipna=True) / present.mul(cosine, axis=1).sum(axis=1).div(present.sum(axis=1))


def fit_scale(target_change, ground_change) -> float:
    """Least squares s of target_change = s * ground_change, through the origin, on hours both have."""
    y, x = np.asarray(target_change, dtype=float), np.asarray(ground_change, dtype=float)
    ok = np.isfinite(y) & np.isfinite(x)
    power = float(np.sum(x[ok] ** 2))
    return float(np.sum(x[ok] * y[ok]) / power) if power > 0 else 0.0


def rebuild(settled: pd.Series, change: pd.Series, scale) -> pd.Series:
    """Dst_in(t) = settled(t-1) + scale * change(t); NaN where either is missing.

    `settled` is the settled Dst by hour, `change` the ground change G(t) - G(t-1) by hour and
    `scale` a number or a series of numbers by hour. Row t reads settled(t-1) and the ground
    minutes of hours t-1 and t only.
    """
    previous = settled.astype(float).shift(1)
    return previous + np.asarray(scale, dtype=float) * change.reindex(settled.index).astype(float)


def inverse_variance_weight(error_a, error_b) -> float:
    """Weight w of a in w * a + (1 - w) * b from the error variances of a and b on hours both have."""
    a, b = np.asarray(error_a, dtype=float), np.asarray(error_b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    va, vb = float(np.var(a[ok])) + float(np.mean(a[ok])) ** 2, float(np.var(b[ok])) + float(np.mean(b[ok])) ** 2
    return vb / (va + vb) if va + vb > 0 else 0.5


def _parse(payload: dict, element: str) -> pd.Series:
    """Values by minute. Some spans carry sample times a fraction of a minute after the minute (for example
    00:00:35.909); each is labelled with the minute it falls in, so it stays inside its own hour."""
    times = pd.to_datetime(payload["times"], utc=True).tz_localize(None).floor("min")
    values = next(v["values"] for v in payload["values"] if v["id"] == element)
    series = pd.Series([np.nan if v is None else float(v) for v in values], index=times, dtype=float)
    return series[~series.index.duplicated()]


def fetch_minutes(observatory: str, element: str, start: pd.Timestamp, end: pd.Timestamp, retries: int = 3,
                  data_type: str | None = None) -> pd.Series:
    """1 minute values of [start, end) from the USGS web service (NaN where missing).

    The service answers 404 for some spans it has no data for; those minutes stay NaN. `data_type` None asks for the
    service default (adjusted, which is empty before 2017); "variation" or "definitive" ask for that archive.
    """
    index = pd.date_range(start, end, freq="min", inclusive="left")
    last = end - pd.Timedelta(minutes=1)
    url = (f"{SERVICE}?id={observatory}&elements={element}&starttime={start:%Y-%m-%dT%H:%M:00Z}"
           f"&endtime={last:%Y-%m-%dT%H:%M:00Z}&sampling_period=60&format=json" + (f"&type={data_type}" if data_type else ""))
    request = urllib.request.Request(url, headers={"User-Agent": "oculstorm-experiment"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return _parse(json.loads(response.read()), element).reindex(index)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return pd.Series(np.nan, index=index, dtype=float)
            if attempt == retries - 1:
                raise
        except Exception:
            if attempt == retries - 1:
                raise
        time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def fetch_month(observatory: str, element: str, month: pd.Timestamp, days: int = 8, data_type: str | None = None) -> pd.Series:
    """1 minute values of one calendar month, requested in spans of `days` days."""
    end = month + pd.offsets.MonthBegin(1)
    edges = list(pd.date_range(month, end, freq=f"{days}D")) + [end]
    edges = sorted(set(edges))
    return pd.concat([fetch_minutes(observatory, element, a, b, data_type=data_type) for a, b in zip(edges[:-1], edges[1:])])


def hourly_series(observatory: str, element: str, start: str, end: str, cache: Path, data_type: str | None = None) -> pd.Series:
    """Hourly means of [start, end) for one observatory and element, cached per month in `cache`."""
    cache.mkdir(parents=True, exist_ok=True)
    parts = []
    for month in pd.date_range(pd.Timestamp(start).replace(day=1), end, freq="MS", inclusive="left"):
        kind = f"_{data_type}" if data_type else ""
        path = cache / f"{observatory}_{element}{kind}_{month:%Y-%m}.csv"
        if not path.exists():
            hourly = hourly_mean(fetch_month(observatory, element, month, data_type=data_type))
            hourly.rename("value").to_csv(path, index_label="time")
        parts.append(pd.read_csv(path, index_col="time", parse_dates=True)["value"])
    series = pd.concat(parts).sort_index()
    index = pd.date_range(start, end, freq="h", inclusive="left")
    return series[~series.index.duplicated()].reindex(index)


def _parse_gin(payload: dict) -> pd.Series:
    """Horizontal intensity H by minute from a GIN JSON answer: H itself, or sqrt(X^2 + Y^2) for XYZ data."""
    times = pd.to_datetime(payload["datetime"], utc=True).tz_localize(None).floor("min")

    def values(key: str) -> np.ndarray:
        out = np.array([np.nan if v is None else float(v) for v in payload[key]], dtype=float)
        out[np.abs(out) >= 88888] = np.nan  # IAGA missing value markers
        return out

    h = values("H") if "H" in payload else np.hypot(values("X"), values("Y"))
    series = pd.Series(h, index=times, dtype=float)
    return series[~series.index.duplicated()]


def fetch_gin_month(station: str, month: pd.Timestamp, publication_state: str = "best-avail",
                    retries: int = 3) -> tuple[pd.Series, str]:
    """1 minute H of one calendar month from the INTERMAGNET GIN service, and the data type it reports."""
    start = pd.Timestamp(month).replace(day=1)
    end = start + pd.offsets.MonthBegin(1)
    index = pd.date_range(start, end, freq="min", inclusive="left")
    url = (f"{GIN_SERVICE}?Request=GetData&observatoryIagaCode={station}&samplesPerDay=minute&dataStartDate={start:%Y-%m-%d}"
           f"&dataDuration={(end - start).days}&publicationState={publication_state}&format=json&orientation=native")
    request = urllib.request.Request(url, headers={"User-Agent": "oculstorm-experiment"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                body = response.read()
            if not body.strip():
                return pd.Series(np.nan, index=index, dtype=float), "none"
            payload = json.loads(body)
            return _parse_gin(payload).reindex(index), str(payload.get("@info", {}).get("data_type", "unknown"))
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return pd.Series(np.nan, index=index, dtype=float), "none"
            if attempt == retries - 1:
                raise
        except Exception:
            if attempt == retries - 1:
                raise
        time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def gin_hourly_series(station: str, start: str, end: str, cache: Path, publication_state: str = "best-avail") -> tuple[pd.Series, dict]:
    """Hourly mean H of [start, end) for one GIN station, cached per month in `cache`, and the data type of each month.

    The hourly mean uses the minutes up to LAST_MINUTE of the station (t:59 when not listed).
    """
    cache.mkdir(parents=True, exist_ok=True)
    last = LAST_MINUTE.get(station, 59)
    parts, kinds = [], {}
    for month in pd.date_range(pd.Timestamp(start).replace(day=1), end, freq="MS", inclusive="left"):
        path = cache / f"gin_{station}_{publication_state}_m{last}_{month:%Y-%m}.csv"
        if not path.exists():
            minutes, kind = fetch_gin_month(station, month, publication_state)
            frame = hourly_mean(minutes, last_minute=last).rename("value").to_frame()
            frame["data_type"] = kind
            frame.to_csv(path, index_label="time")
        frame = pd.read_csv(path, index_col="time", parse_dates=True)
        kinds[f"{month:%Y-%m}"] = str(frame["data_type"].iloc[0]) if len(frame) else "none"
        parts.append(frame["value"])
    series = pd.concat(parts).sort_index()
    index = pd.date_range(start, end, freq="h", inclusive="left")
    return series[~series.index.duplicated()].reindex(index), kinds
