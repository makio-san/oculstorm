"""Issue 139: calibration invariant relative plasma features on the real-time validation copies.

Validation 2017 to 2020 only. Step 0 compares, without any model, the plasma level and its
relative terms (oculstorm.features.relative_terms) of the archived real-time ACE copy and the
DSCOVR first, ACE fallback copy with the same features from OMNI. Step 1 fits XGBoost with the
production configuration, variant A (relative terms in place of the plasma levels) and variant B
(levels kept, relative terms added) for a few seeds on the train years, early stopping on clean
validation as scripts/train_xgb.py does, and scores the seed means on clean OMNI validation and on
both real-time copies with the paired block bootstrap. Nothing is fitted, predicted or printed on
the test years: the training table is cut before TEST_START and the scored tables are the
validation years only.

Usage: python -m oculstorm.relative_plasma [--monitors DIR] [--seeds 0 1 2] [--gate-only] [--out PATH]
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import realtime_inputs as rt
from .data import ROOT, TEST_START, VAL_START, load_hourly
from .features import HORIZON, RELATIVE_PLASMA, RELATIVE_VARIANTS, build_features, relative_terms

OUT = ROOT / "reports" / "experiments" / "139-relative-plasma.json"
GATE_VARIABLE = "flow_pressure"
GATE_GAIN = 0.20  # rel24 of the gate variable must have at least 20% lower normalised RMSE than the level on both copies
VARIANT_NAMES = {"replace": "variant_a", "add": "variant_b"}


def plasma_levels(table: pd.DataFrame) -> pd.DataFrame:
    """The four plasma inputs of RELATIVE_PLASMA as levels, with sqrt_pressure from the flow pressure."""
    out = table[list(RELATIVE_PLASMA[:3])].copy()
    out["sqrt_pressure"] = np.sqrt(table["flow_pressure"].where(table["flow_pressure"] >= 0))
    return out


def feature_agreement(omni: pd.DataFrame, copy: pd.DataFrame, rows: pd.Index) -> dict:
    """Per plasma variable: RMSE of real-time minus OMNI divided by the OMNI standard deviation,
    for the level, rel24 and dlog1, on `rows` where both are finite, and the relative gain of rel24."""
    levels = {"omni": plasma_levels(omni), "copy": plasma_levels(copy)}
    out = {}
    for name in RELATIVE_PLASMA:
        features = {}
        for key, frame in levels.items():
            terms = relative_terms(frame[name])
            features[key] = {"level": frame[name], "rel24": terms["rel24"], "dlog1": terms["dlog1"]}
        entry = {}
        for kind in ("level", "rel24", "dlog1"):
            o, c = features["omni"][kind].reindex(rows), features["copy"][kind].reindex(rows)
            both = np.isfinite(o) & np.isfinite(c)
            diff = (c - o)[both]
            entry[kind] = {
                "normalised_rmse": round(float(np.sqrt(np.mean(diff**2)) / o[both].std()), 4),
                "bias_over_std": round(float(diff.mean() / o[both].std()), 4),
                "correlation": round(float(np.corrcoef(o[both], c[both])[0, 1]), 4),
                "hours": int(both.sum()),
            }
        entry["rel24_gain_over_level"] = round(1 - entry["rel24"]["normalised_rmse"] / entry["level"]["normalised_rmse"], 4)
        out[name] = entry
    return out


def gate(agreement: dict) -> dict:
    gains = {copy: stats[GATE_VARIABLE]["rel24_gain_over_level"] for copy, stats in agreement.items()}
    return {"variable": GATE_VARIABLE, "required_gain": GATE_GAIN, "gains": gains,
            "passed": bool(all(g >= GATE_GAIN for g in gains.values()))}


def load_train_xgb():
    spec = importlib.util.spec_from_file_location("train_xgb", ROOT / "scripts" / "train_xgb.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fit_models(seeds) -> dict:
    """Production configuration and both variants, one XGBoost per seed, fitted on the train years.

    The table is cut at TEST_START first, so the test years are never built, fitted or predicted.
    """
    train_xgb = load_train_xgb()
    df = load_hourly()
    df = df[df.index < TEST_START]
    models = {}
    for variant in (None, *RELATIVE_VARIANTS):
        X, y = build_features(df, horizon=HORIZON, **({"relative_plasma": variant} if variant else {}))
        name = VARIANT_NAMES.get(variant, "production_config")
        models[name] = {}
        for seed in seeds:
            started = time.time()
            params = {**train_xgb.PARAMS, "random_state": seed}
            model, _, _ = train_xgb.fit(X, y, params=params, test=False)
            models[name][seed] = {"model": model, "variant": variant, "trees": train_xgb.n_trees(model),
                                  "seconds": round(time.time() - started)}
            print(f"{name} seed {seed}: {models[name][seed]['trees']} trees, {X.shape[1]} features, {models[name][seed]['seconds']} s", flush=True)
    return models


def predict(entry: dict, table: pd.DataFrame) -> pd.Series:
    variant = entry["variant"]
    X, _ = build_features(table, require_target=False, **({"relative_plasma": variant} if variant else {}))
    X = X[entry["model"].get_booster().feature_names]
    return pd.Series(X["dst_lag0"].to_numpy() + entry["model"].predict(X), index=X.index)


def forecast_frames(models: dict, tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Per input table: observed Dst, persistence, the committed production model and every seed mean."""
    import xgboost as xgb

    production = xgb.XGBRegressor()
    production.load_model(ROOT / "models" / "xgb_dst_1h.ubj")
    committed = {"model": production, "variant": None}
    frames = {}
    for label, table in tables.items():
        frame = pd.DataFrame({"observed": table["dst"].shift(-HORIZON), "persistence": table["dst"]})
        frame["production"] = predict(committed, table).reindex(frame.index)
        for name, by_seed in models.items():
            members = pd.concat([predict(e, table) for e in by_seed.values()], axis=1)
            frame[name] = members.mean(axis=1).reindex(frame.index)
            for seed, e in by_seed.items():
                frame[f"{name}_seed{seed}"] = members.iloc[:, list(by_seed).index(seed)].reindex(frame.index)
        frames[label] = frame
    # The same issue hours in every table: history in front of the first one, the target known.
    rows = None
    for frame in frames.values():
        ok = frame.notna().all(axis=1) & rt.issue_mask(frame.index, 1)
        rows = ok if rows is None else rows & ok
    return {label: frame[rows] for label, frame in frames.items()}


def issue_criterion(scores: dict) -> dict:
    """The issue's own bar: quiet MSE lower on both real-time copies with the interval excluding zero,
    and clean overall MSE at most 1% higher."""
    out = {}
    for variant in VARIANT_NAMES.values():
        key = f"{variant} minus production_config"
        quiet = {c: scores[c]["quiet (Dst > -50)"]["differences"][key] for c in ("ace_delay1h", "dscovr_ace_delay1h")}
        clean = scores["omni"]["all"]["differences"][key]
        out[variant] = {
            "quiet_mse_change_percent": {c: [q["mse_change_percent"], q["mse_change_percent_ci95"]] for c, q in quiet.items()},
            "clean_overall_mse_change_percent": [clean["mse_change_percent"], clean["mse_change_percent_ci95"]],
            "met": bool(all(q["mse_change_percent_ci95"][1] < 0 for q in quiet.values()) and clean["mse_change_percent"] <= 1.0),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--monitors", type=Path, default=None,
                        help="folder with ace_hourly.csv, dscovr_hourly.csv and source.json from an earlier download; "
                             "without it the monitors are downloaded (oculstorm.realtime_inputs.load_monitors) and deleted")
    parser.add_argument("--cache", type=Path, default=rt.CACHE)
    parser.add_argument("--dscovr-cache", type=Path, default=rt.DSCOVR_CACHE)
    parser.add_argument("--workers", type=int, default=rt.WORKERS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--gate-only", action="store_true", help="step 0 only, no model is fitted")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.keep = False

    started = time.time()
    if args.monitors:
        read = lambda name: pd.read_csv(args.monitors / name, index_col=0, parse_dates=True)[rt.SOLAR_WIND]  # noqa: E731
        ace, dscovr = read("ace_hourly.csv"), read("dscovr_hourly.csv")
        source = json.loads((args.monitors / "source.json").read_text())
    else:
        ace, dscovr, source = rt.load_monitors(args)
    merged, _ = rt.merge_primary(dscovr, ace)
    omni = rt.validation_table(load_hourly())
    copies = {"ace_delay1h": rt.delayed(ace, 1), "dscovr_ace_delay1h": rt.delayed(merged, 1)}
    tables = {"omni": omni, **{k: rt.with_solar_wind(omni, v) for k, v in copies.items()}}
    gate_rows = omni.index[rt.issue_mask(omni.index, 1)]
    agreement = {k: feature_agreement(omni, tables[k], gate_rows) for k in copies}
    report = {
        "issue": 139,
        "title": "Calibration invariant relative plasma features against real-time monitor bias",
        "split": f"validation only, {VAL_START} .. 2020-12-31 for every score; fit on the train years with early stopping "
                 f"on clean validation; the table is cut at {TEST_START} before any feature is built",
        "horizon_hours": HORIZON,
        "command": "python -m oculstorm.relative_plasma" + (" --gate-only" if args.gate_only else ""),
        "source": source,
        "configuration": {
            "relative_terms": "rel24 = log(x(t) / median(x(t-23) .. x(t))), NaN with fewer than 12 observed hours; "
                              "dlog1 = log(x(t) / x(t-1)); values at or below 0 are missing (oculstorm.features.relative_terms)",
            "variables": list(RELATIVE_PLASMA),
            "variant_a": "--relative-plasma replace: rel24 lags 0 .. 5 and dlog1 lag 0 in place of the level lags 0 .. 5",
            "variant_b": "--relative-plasma add: the production features plus the same relative terms",
            "copies": {"ace_delay1h": "real-time ACE moved 1 hour later (issue 31)",
                       "dscovr_ace_delay1h": "DSCOVR first, ACE real-time block fallback, moved 1 hour later (issue 90)"},
            "kept_from_parquet": ["dst", "f107"],
        },
        "step0_feature_agreement": agreement,
        "step0_gate": gate(agreement),
    }
    print(json.dumps(report["step0_gate"], indent=1))
    for copy, stats in agreement.items():
        for name, e in stats.items():
            print(f"{copy:20s} {name:15s} level {e['level']['normalised_rmse']:.3f}  rel24 {e['rel24']['normalised_rmse']:.3f}  "
                  f"dlog1 {e['dlog1']['normalised_rmse']:.3f}  gain {e['rel24_gain_over_level']:+.3f}")

    if not args.gate_only and report["step0_gate"]["passed"]:
        models = fit_models(args.seeds)
        frames = forecast_frames(models, tables)
        hours = next(iter(frames.values())).index
        names = list(models)
        candidates = [n for n in names if n != "production_config"]
        report["models"] = {n: {str(s): {"trees": e["trees"], "seconds": e["seconds"]} for s, e in by.items()} for n, by in models.items()}
        report["bootstrap"] = {"method": "oculstorm.metrics.block_bootstrap_rmse, paired", "block_hours": 168, "resamples": 2000,
                               "seed": 0, "intervals": "95%; differences are candidate minus reference on the same input table"}
        report["scored_hours"] = {"n": len(hours), "first": f"{hours.min():%Y-%m-%dT%H:%M}", "last": f"{hours.max():%Y-%m-%dT%H:%M}",
                                  "note": "the same issue hours in every table"}
        report["scores_against_production_config"] = {label: rt.score(f, "production_config", candidates) for label, f in frames.items()}
        report["scores_against_committed_production"] = {label: rt.score(f, "production", names) for label, f in frames.items()}
        report["policy_bar"] = {label: {c: rt.policy_bar(report["scores_against_production_config"][label], f"{c} minus production_config")
                                        for c in candidates} for label in frames}
        report["issue_criterion"] = issue_criterion(report["scores_against_production_config"])
        report["single_seed_rmse"] = {label: {c: round(float(np.sqrt(np.mean((f["observed"] - f[c]) ** 2))), 4)
                                              for c in f.columns if "_seed" in c or c == "production"} for label, f in frames.items()}
        for label, regimes in report["scores_against_production_config"].items():
            print(f"\n{label}")
            for regime, r in regimes.items():
                for d, v in r.get("differences", {}).items():
                    print(f"  {regime} ({r['n_hours']:,} h) {d}: MSE {v['mse_change_percent']:+.2f}% {v['mse_change_percent_ci95']}")
    report["seconds"] = round(time.time() - started)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
