"""Rerun the production models on archived live hours to split the live gap (issue 145).

Usage: python -m oculstorm.live_replay --solar1 DIR [--archive-ref origin/live-archive]
           [--omni data/raw/omni2_all_years.dat] [--out reports/experiments/145-live-gap-split.json]
Reads : the live-archive branch (forecasts.csv at every hourly commit), the newest OMNI2 file
        (agents/bin/data.sh raw), SOLAR-1 operational L3 one minute files from NCEI
        (oe_mag-l3_solar1_* and oe_swips-l3_solar1_*, one per day, in DIR; --download fetches them),
        models/xgb_dst_1h.ubj, models/gru_dst_1h_seed*.pt, models/gru_channels.json
Writes: the JSON report

Diagnostic only: no training, no fit, nothing changes in production or live. The live log starts
on 2026-11-14, after the test years; no day at or before 2026-10-30 is downloaded or read.

The live run kept no inputs, so they are rebuilt:
- solar wind: SOLAR-1 L3 minutes (SWiPS with flags 0 and backfill 0; MAG b_gsm_min), moved to
  Earth with the flat SWPC delay (X - 13 Re) / V from a fixed X of L1_X_RE Earth radii, then
  binned by oculstorm.live.solar_wind_hourly, the function the live run uses (MIN_MINUTES);
- F10.7 from OMNI;
- three Dst histories for each logged forecast issued at T for target hour h:
  R0, every hour as the log held it in the commit the same live run wrote (that run filled
  `observed` from the Kyoto table it had just read, so this is what it saw; the newest hour
  equals the logged persistence); R1, R0 with the newest hour h-1 from OMNI; R2, all from OMNI.
Hours without a log row have no R0 value, so a forecast is only replayed when all WINDOW hours
of its R0 history are in the log ("complete" rows).

First the reconstruction is checked: RMSE between the R0 forecasts and the logged gru and xgb.
Above RECONSTRUCTION_GATE nT for either family the split is not trustworthy, and the report
says so; the split is still written for the record but flagged.
"""
import argparse
import gzip
import io
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .live import solar_wind_hourly
from .metrics import rmse
from .sequences import WINDOW

ROOT = Path(__file__).resolve().parent.parent

OMNI_RAW = ROOT / "data" / "raw" / "omni2_all_years.dat"
OUT = ROOT / "reports" / "experiments" / "145-live-gap-split.json"
CUTOFF = pd.Timestamp("2026-10-30T13:00")  # last hour of the test set; nothing at or before it is read
NCEI = "https://archive.data.noaa.gov/satellite-spaceweather"
SOLAR1 = {"mag": "SWFO/SOLAR-1/MAG/mag-l3", "swips": "SWFO/SOLAR-1/SWIPS/swips-l3"}
FILE_DAY = re.compile(r"oe_(mag|swips)-l3_solar1_s(\d{8})T")
EPOCH = pd.Timestamp("1958-01-01")
FILL = -9990.0  # the L3 files mark missing values with -9999
L1_X_RE = 235.0  # SOLAR-1 X in Earth radii (fixed, as in issue 143; the auxiliary ephemeris is not used)
BOWSHOCK_RE = 13.0
EARTH_RADIUS_KM = 6371.0
HISTORY_DAYS = 7  # the live table starts about a week back (propagated-solar-wind.json)
RECONSTRUCTION_GATE = 1.0  # nT
BLOCK = 24
N_BOOT = 2000
UT_BLOCKS = {"00-05": range(0, 6), "06-11": range(6, 12), "12-17": range(12, 18), "18-23": range(18, 24)}
STORM = -50.0


# ---------- inputs ----------

def refuse_test_days(day: pd.Timestamp) -> None:
    if day.normalize() <= CUTOFF.normalize():
        raise ValueError(f"{day.date()} is at or before the end of the test set; not read")


def download(folder: Path, first: pd.Timestamp, last: pd.Timestamp) -> list[Path]:
    """SOLAR-1 L3 MAG and SWiPS daily files from first to last day (the newest processing of each)."""
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for kind, prefix in SOLAR1.items():
        chosen = {}
        for month in pd.period_range(first, last, freq="M"):
            url = f"{NCEI}/?list-type=2&prefix={prefix}/{month.year}/{month.month:02d}/"
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}), timeout=60) as r:
                keys = re.findall(r"<Key>([^<]+)</Key>", r.read().decode())
            for key in keys:
                match = FILE_DAY.search(key)
                day = pd.Timestamp(match.group(2)) if match else None
                if day is not None and first <= day <= last:
                    chosen[day] = max(chosen.get(day, key), key)  # later processing time sorts last
        for day, key in sorted(chosen.items()):
            refuse_test_days(day)
            path = folder / key.rsplit("/", 1)[-1]
            if not path.exists():
                urllib.request.urlretrieve(f"{NCEI}/{key}", path)
            out.append(path)
    return out


def _netcdf(path: Path):
    from scipy.io import netcdf_file

    return netcdf_file(io.BytesIO(gzip.open(path).read()), mmap=False)


def _times(values) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(EPOCH + pd.to_timedelta(np.asarray(values, dtype="int64"), unit="us"))


def read_mag(path: Path) -> pd.DataFrame:
    nc = _netcdf(path)
    b = np.asarray(nc.variables["b_gsm_min"][:], dtype=float)
    b[b <= FILL] = np.nan
    frame = pd.DataFrame(b, columns=["bx", "by", "bz"], index=_times(nc.variables["time_min"][:]))
    frame["bt"] = np.sqrt((frame[["bx", "by", "bz"]] ** 2).sum(axis=1, min_count=3))
    return frame[["by", "bz", "bt"]]


def read_swips(path: Path) -> pd.DataFrame:
    nc = _netcdf(path)
    good = (np.asarray(nc.variables["flags"][:]) == 0) & (np.asarray(nc.variables["backfill"][:]) == 0)
    frame = pd.DataFrame(
        {name: np.asarray(nc.variables[var][:], dtype=float) for name, var in
         [("speed", "speed_proton"), ("density", "n_proton"), ("temperature", "T_proton")]},
        index=_times(nc.variables["time_utc"][:]),
    )
    frame = frame.mask(frame <= FILL)
    return frame[good]


def load_solar1(folder: Path) -> pd.DataFrame:
    """All SOLAR-1 minutes in folder, MAG and SWiPS joined on the minute."""
    parts = {"mag": [], "swips": []}
    for path in sorted(folder.glob("oe_*-l3_solar1_*.nc.gz")):
        match = FILE_DAY.search(path.name)
        refuse_test_days(pd.Timestamp(match.group(2)))
        parts[match.group(1)].append(read_mag(path) if match.group(1) == "mag" else read_swips(path))
    mag, swips = (pd.concat(p).sort_index() for p in (parts["mag"], parts["swips"]))
    mag, swips = (f[~f.index.duplicated(keep="last")] for f in (mag, swips))
    mag.index, swips.index = mag.index.floor("min"), swips.index.floor("min")
    return mag.join(swips, how="outer")


def propagate(minutes: pd.DataFrame, x_re: float = L1_X_RE) -> list:
    """Rows shaped like propagated-solar-wind.json: the flat delay (X - 13 Re) / V per minute.

    Minutes without a speed take the nearest speed within 10 minutes; without one they are dropped.
    """
    speed = minutes["speed"].interpolate(method="nearest", limit=10, limit_area="inside")
    speed = speed.ffill(limit=10).bfill(limit=10)
    delay = (x_re - BOWSHOCK_RE) * EARTH_RADIUS_KM / speed
    keep = delay.notna()
    arrival = minutes.index[keep] + pd.to_timedelta(delay[keep].to_numpy(), unit="s")
    columns = ["speed", "density", "temperature", "by", "bz", "bt"]
    body = minutes.loc[keep, columns].astype(object).where(minutes.loc[keep, columns].notna(), None).to_numpy().tolist()
    tags = arrival.strftime("%Y-%m-%dT%H:%M:%S")
    return [["propagated_time_tag", *columns], *([t, *row] for t, row in zip(tags, body))]


def read_omni(path: Path) -> pd.DataFrame:
    """Dst and F10.7 of the newest OMNI2 file, only for hours after the test set."""
    cols = {0: "year", 1: "doy", 2: "hour", 40: "dst", 50: "f107"}
    raw = pd.read_csv(path, sep=r"\s+", header=None, usecols=list(cols), names=None)
    raw = raw.rename(columns=cols)
    raw = raw[raw["year"] >= CUTOFF.year]
    index = pd.to_datetime(raw["year"].astype(str) + raw["doy"].astype(str).str.zfill(3), format="%Y%j") + pd.to_timedelta(raw["hour"], unit="h")
    out = pd.DataFrame({"dst": raw["dst"].where(raw["dst"] != 99999).astype(float).to_numpy(),
                        "f107": raw["f107"].where(raw["f107"] < 999).astype(float).to_numpy()}, index=pd.DatetimeIndex(index))
    return out[out.index > CUTOFF]


# ---------- the live log ----------

def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout


def _csv(text: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text), parse_dates=["target"], index_col="target", dtype={"issued": str})


def archive_commits(ref: str) -> pd.DataFrame:
    """Every commit of the log branch with its commit time (UTC), oldest first."""
    lines = _git("log", "--reverse", "--format=%H %ct", ref).split()
    sha, stamp = lines[0::2], lines[1::2]
    return pd.DataFrame({"sha": sha}, index=pd.to_datetime(np.asarray(stamp, dtype="int64"), unit="s"))


def same_run_commit(commits: pd.DataFrame, issued: pd.Timestamp) -> str | None:
    """The first commit at or after `issued`: the one the issuing run wrote, before the next run."""
    later = commits[commits.index >= issued]
    if later.empty or later.index[0] - issued > pd.Timedelta("50min"):
        return None
    return later["sha"].iloc[0]


def r0_history(log_at_issue: pd.DataFrame, target: pd.Timestamp, window: int = WINDOW) -> pd.Series:
    """Dst of the WINDOW hours before `target` as the log held it; NaN for hours without a row."""
    hours = pd.date_range(target - pd.Timedelta(hours=window), target - pd.Timedelta(hours=1), freq="h")
    return log_at_issue["observed"].reindex(hours).astype(float)


def histories(r0: pd.Series, omni_dst: pd.Series) -> dict[str, pd.Series]:
    r1 = r0.copy()
    r1.iloc[-1] = omni_dst.get(r0.index[-1], np.nan)
    return {"R0": r0, "R1": r1, "R2": omni_dst.reindex(r0.index).astype(float)}


def issue_table(wind: pd.DataFrame, f107: pd.Series, dst: pd.Series, target: pd.Timestamp) -> pd.DataFrame:
    """Hourly table ending at target - 1 h, as build_live_table makes it, with the given Dst history."""
    index = pd.date_range(target - pd.Timedelta(days=HISTORY_DAYS), target - pd.Timedelta(hours=1), freq="h")
    table = wind.reindex(index)
    table["dst"] = dst.reindex(index)
    table["f107"] = f107.reindex(index.floor("D")).to_numpy()
    return table


# ---------- scoring ----------

def block_starts(n: int, n_boot: int = N_BOOT, block: int = BLOCK, seed: int = 0) -> np.ndarray:
    block = min(block, n)
    return np.random.default_rng(seed).integers(0, n - block + 1, size=(n_boot, int(np.ceil(n / block))))


def boot_mse(squared: np.ndarray, mask: np.ndarray, starts: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """MSE over the masked hours of every moving block resample (same starts for every caller)."""
    def sums(values):
        total = np.concatenate([[0.0], np.cumsum(values)])
        return total[block:] - total[:-block]

    block = min(block, len(mask))
    count = sums(mask.astype(float))[starts].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return sums(np.where(mask, squared, 0.0))[starts].sum(axis=1) / count


def step(a: np.ndarray, b: np.ndarray, mask: np.ndarray, starts: np.ndarray) -> dict:
    """b against a, both squared errors on the hourly axis: MSE change of b in percent with a 95% interval."""
    if mask.sum() == 0:
        return {"n_hours": 0}
    ma, mb = boot_mse(a, mask, starts), boot_mse(b, mask, starts)
    ok = np.isfinite(ma) & np.isfinite(mb) & (ma > 0)
    change = 100 * (mb[ok] / ma[ok] - 1)
    rmse_diff = np.sqrt(mb[ok]) - np.sqrt(ma[ok])
    return {
        "n_hours": int(mask.sum()),
        "rmse_from": round(float(np.sqrt(a[mask].mean())), 3),
        "rmse_to": round(float(np.sqrt(b[mask].mean())), 3),
        "mse_change_pct": round(float(100 * (b[mask].mean() / a[mask].mean() - 1)), 2),
        "mse_change_pct_ci95": [round(float(v), 2) for v in np.percentile(change, [2.5, 97.5])],
        "rmse_difference_ci95": [round(float(v), 3) for v in np.percentile(rmse_diff, [2.5, 97.5])],
        "valid_resamples": int(ok.sum()),
    }


def masks(frame: pd.DataFrame, truth: str) -> dict[str, np.ndarray]:
    y = frame[truth].to_numpy(dtype=float)
    scored = frame["scored"].to_numpy(dtype=bool) & np.isfinite(y)
    hour = frame.index.hour
    out = {"all": scored, "quiet (Dst > -50)": scored & (np.nan_to_num(y, nan=0) > STORM),
           "storm (Dst <= -50)": scored & (np.nan_to_num(y, nan=0) <= STORM)}
    for name, hours in UT_BLOCKS.items():
        out[f"UT {name}"] = scored & np.isin(hour, list(hours))
    return out


def table_scores(frame: pd.DataFrame, truth: str, reference: dict[str, str]) -> dict:
    """RMSE and skill of every forecast column against `truth`, skill against its own persistence."""
    out = {}
    for regime, mask in masks(frame, truth).items():
        if not mask.any():
            out[regime] = {"n_hours": 0}
            continue
        y = frame[truth].to_numpy(dtype=float)[mask]
        row = {"n_hours": int(mask.sum())}
        for column, ref in reference.items():
            pred, base = frame[column].to_numpy(dtype=float)[mask], frame[ref].to_numpy(dtype=float)[mask]
            r, rp = rmse(y, pred), rmse(y, base)
            row[column] = {"rmse": round(r, 3), "rmse_persistence": round(rp, 3), "skill": round(1 - (r / rp) ** 2, 4) if rp > 0 else None}
        out[regime] = row
    return out


def split_steps(frame: pd.DataFrame, family: str, starts: np.ndarray) -> dict:
    def sq(column: str, truth: str) -> np.ndarray:
        return np.nan_to_num((frame[truth].to_numpy(dtype=float) - frame[column].to_numpy(dtype=float)) ** 2, nan=0.0)

    steps = {}
    for truth in ("observed", "omni"):
        regimes = masks(frame, truth)
        pairs = {"logged_to_R0": (f"{family}_logged", f"{family}_R0"), "R0_to_R1": (f"{family}_R0", f"{family}_R1"),
                 "R1_to_R2": (f"{family}_R1", f"{family}_R2"), "R0_to_R2": (f"{family}_R0", f"{family}_R2")}
        steps[f"truth_{truth}"] = {name: {regime: step(sq(a, truth), sq(b, truth), m, starts) for regime, m in regimes.items()}
                                   for name, (a, b) in pairs.items()}
    both = masks(frame, "observed")["all"] & masks(frame, "omni")["all"]
    steps["truth_swap_observed_to_omni"] = {
        variant: step(sq(f"{family}_{variant}", "observed"), sq(f"{family}_{variant}", "omni"), both, starts)
        for variant in ("logged", "R0", "R1", "R2")
    }
    return steps


# ---------- main ----------

def predict_all(tables: dict, family: str) -> dict:
    sys.path.insert(0, str(ROOT / "scripts"))
    from live_forecast import predict_gru, predict_xgb  # the loaders the live run uses

    out = {}
    for key, table in tables.items():
        if family == "xgb":
            series = predict_xgb(table)
            out[key] = float(series.iloc[-1]) if len(series) and series.index[-1] == table.index[-1] else np.nan
        else:
            members = predict_gru(table)
            out[key] = float(members.iloc[-1].mean()) if len(members) and members.index[-1] == table.index[-1] else np.nan
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--solar1", type=Path, required=True, help="folder with the SOLAR-1 L3 daily files")
    parser.add_argument("--download", action="store_true", help="fetch the SOLAR-1 files the replay needs into --solar1")
    parser.add_argument("--archive-ref", default="origin/live-archive")
    parser.add_argument("--omni", type=Path, default=OMNI_RAW)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    started = time.time()

    head = _git("rev-parse", args.archive_ref).strip()
    log = _csv(_git("show", f"{head}:forecasts.csv"))
    omni = read_omni(args.omni)
    omni_dst = omni["dst"].dropna()
    log = log[log.index.isin(omni_dst.index)]  # live hours OMNI Dst already covers
    first_day = (log.index.min() - pd.Timedelta(days=HISTORY_DAYS)).normalize()
    first_day = max(first_day, CUTOFF.normalize() + pd.Timedelta(days=1))
    if args.download:
        download(args.solar1, first_day, log.index.max().normalize())
    minutes = load_solar1(args.solar1)
    wind = solar_wind_hourly(propagate(minutes))
    f107 = omni["f107"].groupby(omni.index.floor("D")).first().ffill()

    commits = archive_commits(head)
    snapshots: dict[str, pd.DataFrame] = {}
    rows, tables = [], {"xgb": {}, "gru": {}}
    for target, entry in log.iterrows():
        issued = pd.Timestamp(entry["issued"]).tz_localize(None)
        sha = same_run_commit(commits, issued)
        if sha is None:
            rows.append({"target": target, "complete": False, "reason": "no commit of the issuing run"})
            continue
        if sha not in snapshots:
            snapshots[sha] = _csv(_git("show", f"{sha}:forecasts.csv"))
        r0 = r0_history(snapshots[sha], target)
        complete = bool(r0.notna().all())
        newest_matches = bool(np.isclose(r0.iloc[-1], entry["persistence"])) if complete else None
        row = {"target": target, "issued": issued, "sha": sha, "complete": complete, "newest_matches_persistence": newest_matches}
        rows.append(row)
        if not complete:
            continue
        for name, dst in histories(r0, omni_dst).items():
            table = issue_table(wind, f107, dst, target)
            for family in tables:
                tables[family][(target, name)] = table

    xgb = predict_all(tables["xgb"], "xgb")  # before torch is imported, as in live_forecast.py
    gru = predict_all(tables["gru"], "gru")

    meta = pd.DataFrame(rows).set_index("target")
    done = meta.index[meta["complete"]]
    hours = pd.date_range(log.index.min(), log.index.max(), freq="h")
    frame = pd.DataFrame(index=hours)
    frame["scored"] = frame.index.isin(done)
    frame["observed"] = log["observed"].reindex(hours).astype(float)
    frame["omni"] = omni_dst.reindex(hours)
    frame["persistence_logged"] = log["persistence"].reindex(hours).astype(float)
    frame["persistence_omni"] = omni_dst.reindex(hours - pd.Timedelta(hours=1)).to_numpy()
    for family, preds in (("xgb", xgb), ("gru", gru)):
        frame[f"{family}_logged"] = log[family].reindex(hours).astype(float)
        for name in ("R0", "R1", "R2"):
            frame[f"{family}_{name}"] = pd.Series({t: preds.get((t, name), np.nan) for t in done}, dtype=float).reindex(hours)
    frame.loc[frame[[c for c in frame.columns if c.endswith(("_R0", "_R1", "_R2"))]].isna().any(axis=1), "scored"] = False

    scored = frame[frame["scored"]]
    reconstruction = {}
    for family in ("gru", "xgb"):
        diff = scored[f"{family}_R0"] - scored[f"{family}_logged"]
        reconstruction[family] = {"rmse": round(float(np.sqrt((diff**2).mean())), 3), "mean": round(float(diff.mean()), 3),
                                  "max_abs": round(float(diff.abs().max()), 3)}
    newest = scored["persistence_logged"] - scored["persistence_omni"]
    newest_error = {"rmse": round(float(np.sqrt((newest**2).mean())), 3), "mean": round(float(newest.mean()), 3),
                    "max_abs": round(float(newest.abs().max()), 3), "share_nonzero": round(float((newest != 0).mean()), 3)}
    gate_passed = all(v["rmse"] <= RECONSTRUCTION_GATE for v in reconstruction.values())

    reference = {"gru_logged": "persistence_logged", "xgb_logged": "persistence_logged", "persistence_logged": "persistence_logged",
                 "gru_R0": "persistence_logged", "xgb_R0": "persistence_logged",
                 "gru_R1": "persistence_omni", "xgb_R1": "persistence_omni",
                 "gru_R2": "persistence_omni", "xgb_R2": "persistence_omni", "persistence_omni": "persistence_omni"}
    starts = block_starts(len(frame))
    wind_hours = wind.reindex(hours)
    report = {
        "issue": 145,
        "experiment": "live gap split: production models rerun on archived live hours with SOLAR-1 L3 solar wind and three Dst histories",
        "horizon_hours": 1,
        "models": "production models/xgb_dst_1h.ubj and the mean of models/gru_dst_1h_seed*.pt, not retrained",
        "live_archive": {"ref": args.archive_ref, "sha": head, "rows_with_omni_dst": len(log),
                         "first_target": str(log.index.min()), "last_target": str(log.index.max())},
        "omni": {"file": "omni2_all_years.dat (agents/bin/data.sh raw source, fetched with a curl time limit)",
                 "last_dst_hour": str(omni_dst.index.max())},
        "solar_wind": {
            "source": "SOLAR-1 operational L3 one minute files from NCEI (MAG b_gsm_min; SWiPS n_proton, speed_proton, T_proton with flags 0 and backfill 0)",
            "propagation": f"flat delay (X - {BOWSHOCK_RE:g} Re) / V with fixed X = {L1_X_RE:g} Re (no ephemeris), binned by oculstorm.live.solar_wind_hourly",
            "hourly_coverage_on_targets": {c: round(float(wind_hours[c].notna().mean()), 3) for c in ["bz_gsm", "flow_speed", "proton_density"]},
            "days": [str(d.date()) for d in pd.date_range(first_day, log.index.max().normalize(), freq="D")],
        },
        "dst_histories": {
            "R0": "each hour as the log held it in the commit written by the issuing run (newest hour = logged persistence)",
            "R1": "R0 with the newest hour from OMNI",
            "R2": "all hours from OMNI",
        },
        "rows": {"replayed_complete": int(frame["scored"].sum()), "skipped_incomplete_history": int((~meta["complete"]).sum()),
                 "newest_hour_equals_logged_persistence": int(meta["newest_matches_persistence"].fillna(False).sum())},
        "newest_hour_logged_minus_omni": newest_error,
        "reconstruction_check": {"gate_rmse_nT": RECONSTRUCTION_GATE, "R0_minus_logged": reconstruction, "passed": gate_passed},
        "bootstrap": {"block_hours": BLOCK, "resamples": N_BOOT, "seed": 0},
        "scores": {f"truth_{t}": table_scores(frame, t, reference) for t in ("observed", "omni")},
        "steps": {family: split_steps(frame, family, starts) for family in ("gru", "xgb")},
        "seconds": round(time.time() - started, 1),
    }
    report["trustworthy"] = gate_passed
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"rows": report["rows"], "reconstruction": report["reconstruction_check"]}, indent=1))


if __name__ == "__main__":
    main()
