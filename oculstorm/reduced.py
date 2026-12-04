"""Reduced XGBoost models for issue hours whose real-time solar wind block is missing (issue 65).

Usage: python -m oculstorm.reduced [--out reports/experiments/65-reduced-models.json] [--seeds 0 1 2] [--keep]
Reads : data/kaggle/omni2_hourly.parquet, models/xgb_dst_1h.ubj and the SWPC monthly ACE files of
        oculstorm/realtime_inputs.py for 2017 to 2020 (downloaded into data/ace_rt, deleted at the end)
Writes: the JSON report

Validation only. The reduced members are fitted on the train years with the production
parameters and early stopping on clean validation, exactly like the production model; the
test years are never predicted. Scoring uses the validation table alone, as in issue 31.

Members (Saar-Tsechansky and Provost 2007, one model per pattern of missing inputs):
- full: the production model models/xgb_dst_1h.ubj, unchanged;
- imf_only: the production features without any column that needs the plasma (speed, density,
  temperature and everything derived from them: pressure, electric field, VBs, Newell);
- no_density: the literal variant of the issue, without density, temperature and pressure only
  (it still needs the flow speed, which real-time SWEPAM loses together with the density);
- dst_only: build_features(use_solar_wind=False).
The router picks a member per issue hour from the missing pattern at that hour and earlier only.
Nothing here changes the production forecast: it is used only when this module is run.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import realtime_inputs as rt
from .data import ROOT, TEST_START, VAL_START, load_hourly
from .features import HORIZON, build_features

OUT = ROOT / "reports" / "experiments" / "65-reduced-models.json"
IMF = ["bz_gsm", "by_gsm", "b_mag_avg"]
PLASMA = ["flow_speed", "proton_density", "proton_temp"]
# Feature roots that need a plasma value; their lag, mean and memory columns all start with "<root>_".
PLASMA_ROOTS = ("flow_speed", "proton_density", "proton_temp", "flow_pressure", "electric_field", "vbs", "newell", "sqrt_pressure")
DENSITY_ROOTS = ("proton_density", "proton_temp", "flow_pressure", "sqrt_pressure")
DRIVER_BLOCKS = {"all": (), "imf": PLASMA_ROOTS, "no-density": DENSITY_ROOTS}
SHARE_WINDOW = 6  # hours looked at by the share router
SHARE_THRESHOLD = 0.5


def drop_roots(columns, roots) -> list[str]:
    """The feature columns that do not belong to any of `roots` (a root and its _lag, _mean, _ewm columns)."""
    return [c for c in columns if not any(c == r or c.startswith(r + "_") for r in roots)]


def block_columns(columns, block: str) -> list[str]:
    """Feature columns of a driver block: all (production), imf (no plasma at all) or no-density."""
    return drop_roots(columns, DRIVER_BLOCKS[block])


def missing_blocks(table: pd.DataFrame) -> pd.DataFrame:
    """Per hour, whether any IMF value and whether any plasma value is missing at that hour."""
    return pd.DataFrame({"imf": table[IMF].isna().any(axis=1), "plasma": table[PLASMA].isna().any(axis=1)}, index=table.index)


def route(table: pd.DataFrame, k: int | None = None, share: float | None = None, imf_member: str = "imf_only") -> pd.Series:
    """Member used at each issue hour t, from the inputs at t and earlier only.

    With k: any IMF hour missing in t-k+1 .. t gives dst_only, else any plasma hour missing gives
    `imf_member`, else full. With share: the same with the missing share of the last
    SHARE_WINDOW hours at or above `share`, so single hour gaps stay with the full model.
    """
    if (k is None) == (share is None):
        raise ValueError("give exactly one of k and share")
    missing = missing_blocks(table).astype(float)
    if k is not None:
        if k < 1:
            raise ValueError("k must be at least 1")
        recent = missing.rolling(k, min_periods=1).max() > 0
    else:
        recent = missing.rolling(SHARE_WINDOW, min_periods=1).mean() >= share
    out = pd.Series("full", index=table.index, dtype=object)
    out[recent["plasma"].to_numpy()] = imf_member
    out[recent["imf"].to_numpy()] = "dst_only"
    return out


def routers() -> dict[str, dict]:
    """The routing variants of the issue, by name."""
    return {
        "router_k1": dict(k=1),
        "router_k3": dict(k=3),
        f"router_share{SHARE_WINDOW}": dict(share=SHARE_THRESHOLD),
        "router_k1_no_density": dict(k=1, imf_member="no_density"),
    }


def routed(members: dict[str, pd.Series], choice: pd.Series) -> pd.Series:
    """The forecast of the chosen member at every hour (NaN where that member gives none)."""
    out = pd.Series(np.nan, index=choice.index)
    for name, pred in members.items():
        rows = (choice == name).to_numpy()
        out[rows] = pred.reindex(choice.index).to_numpy()[rows]
    return out


def fit_members(df: pd.DataFrame, seed: int) -> dict:
    """Fit imf_only, no_density and dst_only on the train years, early stopping on validation."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_xgb import PARAMS, fit

    df = df[df.index < TEST_START]  # nothing of the test years reaches a fit
    params = {**PARAMS, "random_state": seed}
    X, y = build_features(df)
    X_dst, y_dst = build_features(df, use_solar_wind=False)
    members, trees = {}, {}
    for name, (X_m, y_m) in {"imf_only": (X[block_columns(X.columns, "imf")], y),
                             "no_density": (X[block_columns(X.columns, "no-density")], y),
                             "dst_only": (X_dst, y_dst)}.items():
        model, _, _ = fit(X_m, y_m, params=params, test=False)
        members[name], trees[name] = model, int(model.best_iteration + 1)
    return {"models": members, "trees": trees}


def predict(model, table: pd.DataFrame, use_solar_wind: bool = True) -> pd.Series:
    """Full Dst forecast of a change model on every hour of `table` (no target needed)."""
    X, _ = build_features(table, use_solar_wind=use_solar_wind, require_target=False)
    X = X[model.get_booster().feature_names]
    return pd.Series(X["dst_lag0"].to_numpy() + model.predict(X), index=X.index)


def masked(omni: pd.DataFrame, wind: pd.DataFrame) -> pd.DataFrame:
    """OMNI values where the real-time record has them, NaN where it is missing (isolates the gaps)."""
    out = omni.copy()
    for col in rt.SOLAR_WIND:
        out[col] = omni[col].where(wind[col].reindex(omni.index).notna())
    return out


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
    tables = {"omni": omni, "omni_ace_mask": masked(omni, wind), "ace_delay1h": rt.with_solar_wind(omni, wind)}

    production = xgb.XGBRegressor()
    production.load_model(ROOT / "models" / "xgb_dst_1h.ubj")
    fitted = {seed: fit_members(df, seed) for seed in args.seeds}
    print("trees:", {seed: f["trees"] for seed, f in fitted.items()})

    report = {
        "issue": 65,
        "title": "Reduced XGBoost models for issue hours with a missing solar wind block",
        "split": f"validation only, {VAL_START} .. 2020-12-31; reduced members fitted on 1995 .. 2016 with early stopping on clean validation; "
                 "the test years are never predicted",
        "horizon_hours": HORIZON,
        "configuration": {
            "production": "models/xgb_dst_1h.ubj, unchanged (member full)",
            "members": {"imf_only": f"production features without {list(PLASMA_ROOTS)} and their lags and means",
                        "no_density": f"production features without {list(DENSITY_ROOTS)} (the literal variant of the issue)",
                        "dst_only": "build_features(use_solar_wind=False)"},
            "params": "scripts/train_xgb.py PARAMS with random_state = seed",
            "seeds": args.seeds,
            "missing": {"imf": f"any of {IMF} NaN", "plasma": f"any of {PLASMA} NaN"},
            "routers": {
                "router_k1": "IMF missing at t: dst_only; else plasma missing at t: imf_only; else full",
                "router_k3": "the same over t-2 .. t",
                f"router_share{SHARE_WINDOW}": f"the same with the missing share of t-{SHARE_WINDOW - 1} .. t at or above {SHARE_THRESHOLD}",
                "router_k1_no_density": "router_k1 with no_density in place of imf_only",
            },
            "inputs": {"omni": "clean OMNI", "omni_ace_mask": "OMNI with the real-time ACE missing mask (1 hour delay), isolates the gaps",
                       "ace_delay1h": "the issue 31 real-time ACE inputs at 1 hour delay"},
        },
        "bootstrap": {"method": "oculstorm.metrics.block_bootstrap_rmse, paired", "block_hours": 168, "resamples": 2000, "seed": 0,
                      "intervals": "95%; differences are router minus production on the same inputs"},
        "trees": {str(seed): f["trees"] for seed, f in fitted.items()},
        "inputs": {},
    }
    for label, table in tables.items():
        frame = pd.DataFrame({"observed": table["dst"].shift(-HORIZON), "persistence": table["dst"],
                              "production": predict(production, table)})
        members = {"full": frame["production"]}
        choices = {}
        for name, spec in routers().items():
            choices[name] = route(table, **spec)
        for seed, f in fitted.items():
            preds = {**members, "imf_only": predict(f["models"]["imf_only"], table),
                     "no_density": predict(f["models"]["no_density"], table),
                     "dst_only": predict(f["models"]["dst_only"], table, use_solar_wind=False)}
            for name, choice in choices.items():
                frame[f"{name}_seed{seed}"] = routed(preds, choice)
        frame = frame[rt.issue_mask(frame.index)].dropna()
        candidates = [c for c in frame.columns if c.startswith("router_")]
        hours = frame.index
        entry = {"issue_hours": len(hours), "routing_share": {}, "all_hours": rt.score(frame, "production", candidates), "routed_hours": {}}
        for name, choice in choices.items():
            choice = choice.reindex(hours)
            entry["routing_share"][name] = {m: round(float((choice == m).mean()), 4) for m in ("full", "imf_only", "no_density", "dst_only")}
            same = (choice == "full").to_numpy()
            for c in candidates:
                if c.startswith(name + "_seed"):
                    assert np.array_equal(frame[c].to_numpy()[same], frame["production"].to_numpy()[same])
            for member in ("imf_only", "no_density", "dst_only"):
                rows = (choice == member).to_numpy()
                if rows.any():
                    cols = [c for c in candidates if c.startswith(name + "_seed")]
                    entry["routed_hours"][f"{name}:{member}"] = rt.score(frame, "production", cols, rows)
        report["inputs"][label] = entry
        print(f"\n{label} ({len(hours):,} issue hours)")
        for regime, r in entry["all_hours"].items():
            if not r["n_hours"]:
                continue
            print(f"  {regime} ({r['n_hours']:,} h): production {r['inputs']['production']['rmse']:.3f}")
            for d, v in r["differences"].items():
                print(f"    {d}: MSE {v['mse_change_percent']:+.2f}% {v['mse_change_percent_ci95']}")
    report["seconds"] = round(time.time() - started)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
