"""Carry short real-time solar wind gaps forward before the reduced model router (issue 80).

Usage: python -m oculstorm.carry_forward [--out reports/experiments/80-carry-forward.json] [--seeds 0 1 2] [--keep]
Reads : data/kaggle/omni2_hourly.parquet, models/xgb_dst_1h.ubj and the SWPC monthly ACE files of
        oculstorm/realtime_inputs.py for 2017 to 2020 (downloaded into data/ace_rt, deleted at the end)
Writes: the JSON report

Validation only, inference only. `carry_forward` repeats the last observed value of each solar
wind block (IMF, plasma) over at most `limit` missing hours, strictly forward: the filled value
at hour t comes from an hour at or before t, so a gap at the newest end is bridged the way it
would be live. Gaps longer than `limit` keep their first `limit` hours filled and the rest
missing, which the issue 65 router then sends to its reduced members. The reduced members are
fitted as in oculstorm/reduced.py (train years, early stopping on clean validation); the test
years are never predicted. Nothing here changes the production forecast.

The production model has no gap age features (`imf_age`, `plasma_age`), so the fill reaches the
model only through the solar wind values and the columns derived from them.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import realtime_inputs as rt
from . import reduced
from .data import ROOT, VAL_START, load_hourly
from .features import HORIZON, SOLAR_WIND

OUT = ROOT / "reports" / "experiments" / "80-carry-forward.json"
# Columns carried forward with each block. The electric field needs both blocks and is rebuilt
# from the filled speed and Bz where it was missing (the formula of oculstorm/live.py).
BLOCKS = {
    "imf": ["bz_gsm", "by_gsm", "b_mag_avg"],
    "plasma": ["flow_speed", "proton_density", "proton_temp", "flow_pressure"],
}
LIMITS = (1, 2, 3)
BLOCK_SETS = {"": ("imf", "plasma"), "_imf": ("imf",), "_plasma": ("plasma",)}


def carry_forward(wind: pd.DataFrame, limit: int, blocks=("imf", "plasma")) -> pd.DataFrame:
    """`wind` with each block's last observed value repeated over at most `limit` missing hours.

    Only `ffill` is used, so row t depends on rows at or before t. Observed values are never
    changed. The electric field is rebuilt as -V * Bz * 1e-3 only on hours where it was missing.
    """
    if limit < 1:
        raise ValueError("limit must be at least 1")
    unknown = set(blocks) - set(BLOCKS)
    if unknown:
        raise ValueError(f"unknown blocks {sorted(unknown)}")
    out = wind.copy()
    for block in blocks:
        cols = [c for c in BLOCKS[block] if c in out]
        out[cols] = out[cols].ffill(limit=limit)
    if {"electric_field", "flow_speed", "bz_gsm"} <= set(out.columns):
        gone = out["electric_field"].isna()
        out.loc[gone, "electric_field"] = -out.loc[gone, "flow_speed"] * out.loc[gone, "bz_gsm"] * 1e-3
    return out


def filled_hours(before: pd.DataFrame, after: pd.DataFrame) -> pd.Series:
    """True at hour t when at least one solar wind value at t was missing and is now filled."""
    cols = [c for c in SOLAR_WIND if c in before]
    return (before[cols].isna() & after[cols].notna()).any(axis=1)


def variants(table: pd.DataFrame, block_sets: dict) -> dict[str, pd.DataFrame]:
    """The filled copies of `table` by name, fill{k}{tag}, for every limit and block set."""
    return {f"fill{k}{tag}": carry_forward(table, k, blocks) for k in LIMITS for tag, blocks in block_sets.items()}


def _print(label: str, result: dict) -> None:
    for regime, r in result.items():
        if not r["n_hours"]:
            continue
        print(f"  {label} {regime} ({r['n_hours']:,} h)")
        for d, v in r["differences"].items():
            print(f"    {d}: MSE {v['mse_change_percent']:+.2f}% {v['mse_change_percent_ci95']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="XGBoost seeds of the reduced members")
    parser.add_argument("--cache", type=Path, default=rt.CACHE, help="folder for the monthly ACE files")
    parser.add_argument("--keep", action="store_true", help="do not delete the downloaded files at the end")
    args = parser.parse_args()

    import xgboost as xgb

    started = time.time()
    try:
        rt.download(args.cache)
        ace = rt.load_ace(args.cache)
    finally:
        if not args.keep:
            shutil.rmtree(args.cache, ignore_errors=True)

    df = load_hourly()
    omni = rt.validation_table(df)
    wind = rt.delayed(ace, 1)
    tables = {"ace_delay1h": rt.with_solar_wind(omni, wind), "omni_ace_mask": reduced.masked(omni, wind), "omni": omni}
    # The separate IMF and plasma fills are run on the ACE copy, where the gaps are real.
    block_sets = {"ace_delay1h": BLOCK_SETS, "omni_ace_mask": {"": BLOCK_SETS[""]}, "omni": {"": BLOCK_SETS[""]}}

    production = xgb.XGBRegressor()
    production.load_model(ROOT / "models" / "xgb_dst_1h.ubj")
    fitted = {seed: reduced.fit_members(df, seed)["models"] for seed in args.seeds}

    def members(table: pd.DataFrame, seed: int, full: pd.Series) -> dict:
        m = fitted[seed]
        return {"full": full, "imf_only": reduced.predict(m["imf_only"], table),
                "dst_only": reduced.predict(m["dst_only"], table, use_solar_wind=False)}

    report = {
        "issue": 80,
        "title": "Carry short real-time solar wind gaps forward before the reduced model router",
        "split": f"validation only, {VAL_START} .. 2020-12-31; reduced members fitted on 1995 .. 2016 with early stopping on clean validation "
                 "(oculstorm.reduced.fit_members); the test years are never predicted",
        "horizon_hours": HORIZON,
        "configuration": {
            "fill": "carry_forward: per block, pandas ffill(limit=k) over the past only; electric field rebuilt as -V * Bz * 1e-3 where it was missing",
            "blocks": BLOCKS,
            "limits": list(LIMITS),
            "block_sets": {"fill{k}": "IMF and plasma", "fill{k}_imf": "IMF only", "fill{k}_plasma": "plasma only (ACE copy only)"},
            "variants": {
                "production": "(a) models/xgb_dst_1h.ubj on the raw inputs",
                "production_fill{k}": "(b) production on the filled inputs",
                "router_seed{s}": "(c) issue 65 router k1 on the raw inputs (IMF missing at t: dst_only, else plasma missing at t: imf_only, else full)",
                "fill{k}_router_seed{s}": "(d) router k1 on the filled inputs, so only what is still missing is routed",
            },
            "seeds": args.seeds,
            "inputs": {"ace_delay1h": "the issue 31 real-time ACE inputs at 1 hour delay",
                       "omni_ace_mask": "OMNI with the real-time ACE missing mask (1 hour delay)", "omni": "clean OMNI"},
            "filled_hours": "issue hours where at least one solar wind value at t was missing and is filled",
            "gap_age_features": "not used by the production model, so not part of the run",
        },
        "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired", "block_hours": 168, "resamples": 2000, "seed": 0,
                      "intervals": "95%; differences are candidate minus reference on the same inputs"},
        "inputs": {},
    }

    for label, table in tables.items():
        filled = variants(table, block_sets[label])
        full = reduced.predict(production, table)
        frame = pd.DataFrame({"observed": table["dst"].shift(-HORIZON), "persistence": table["dst"], "production": full})
        raw_choice = reduced.route(table, k=1)
        choices = {name: reduced.route(t, k=1) for name, t in filled.items()}
        full_filled = {}
        for name, t in filled.items():
            full_filled[name] = reduced.predict(production, t)
            frame[f"production_{name}"] = full_filled[name]
        for seed in args.seeds:
            frame[f"router_seed{seed}"] = reduced.routed(members(table, seed, full), raw_choice)
            for name, t in filled.items():
                frame[f"{name}_router_seed{seed}"] = reduced.routed(members(t, seed, full_filled[name]), choices[name])
        frame = frame[rt.issue_mask(frame.index)].dropna()
        hours = frame.index
        prod_filled = [f"production_{n}" for n in filled]
        routers = [c for c in frame.columns if "router_seed" in c]
        entry = {
            "issue_hours": len(hours),
            "filled_share": {n: round(float(filled_hours(table, t).reindex(hours).mean()), 4) for n, t in filled.items()},
            "routing_share": {n: {m: round(float((c.reindex(hours) == m).mean()), 4) for m in ("full", "imf_only", "dst_only")}
                              for n, c in {"raw": raw_choice, **choices}.items()},
            "against_production": rt.score(frame, "production", prod_filled + routers),
            "against_router": {},
            "filled_hours_only": {},
        }
        print(f"\n{label} ({len(hours):,} issue hours)")
        _print("vs production", entry["against_production"])
        for seed in args.seeds:
            cands = [f"{n}_router_seed{seed}" for n in filled]
            entry["against_router"][f"seed{seed}"] = rt.score(frame, f"router_seed{seed}", prod_filled + cands)
            _print(f"vs router seed{seed}", entry["against_router"][f"seed{seed}"])
        for name, t in filled.items():
            rows = filled_hours(table, t).reindex(hours).to_numpy()
            if not rows.any():
                continue
            cands = [f"production_{name}"] + [f"{name}_router_seed{s}" for s in args.seeds]
            entry["filled_hours_only"][name] = {
                "against_production": rt.score(frame, "production", cands, rows),
                "against_router": {f"seed{s}": rt.score(frame, f"router_seed{s}", [f"{name}_router_seed{s}"], rows) for s in args.seeds},
            }
        report["inputs"][label] = entry
    report["seconds"] = round(time.time() - started)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
