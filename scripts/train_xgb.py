"""Train the XGBoost baseline and compare it with persistence on the held out test years.

Usage: python scripts/train_xgb.py [--horizon H] [--storm-weight K] [--ring-current] [--driver-memory]
       [--n-lags N] [--max-depth D] [--min-child-weight W] [--learning-rate R] [--subsample S]
       [--colsample-bytree C] [--n-estimators T] [--seed S] [--objective {squarederror,pseudohuber,absolute}]
       [--huber-slope D] [--dst-offset-aug K] [--sw-noise-aug LEVEL] [--sw-noise-copies K]
       [--sw-noise-seed S] [--gap-aug K] [--gap-aug-rate R] [--gap-aug-seed S] [--gap-age]
       [--dst-skip S] [--dst-newest-noise K] [--dst-newest-flag K] [--revision-inputs {both,prev}]
       [--driver-block {all,imf,no-density}]
       [--boynton {a,b}] [--bz-spread {bz,b}] [--timing-robust {add,replace}] [--quantiles]
       [--train-inputs {omni,ace_rt,omni+ace_rt}] [--monotone {drivers,drivers_dst}] [--max-bin B]
       [--symh-trend] [--monitor-position] [--hp30] [--validation-only] [--backtest-shift S]
       [--fixed-trees N] [--regime-split {hard,soft}] [--tilt {a,b}] [--precondition]
       [--dst-trend {t,settled,none}] [--dst-baseline] [--sw-end] [--relative-plasma {replace,add}]
Writes: models/xgb_dst_{H}h{_swK}{variant}.ubj, reports/xgb_baseline{_Hh}{_swK}{variant}.json,
reports/xgb_test_predictions{_Hh}{_swK}{variant}.parquet
(the 1 hour reports keep their names without the suffix; _swK only when K is not 1;
--ring-current adds the O'Brien and McPherron terms and the tag _rc to every file name;
--driver-memory adds decaying means of VBs and Newell and the tag _mem;
a lag count other than N_LAGS adds _lN and any other model option that differs from PARAMS
adds _hp, and --dst-offset-aug K adds _oaK, so a tuned run never overwrites the production files.
--dst-skip S ends the Dst history at t-S and adds _dsS: persistence and the learned change then
start from Dst(t-S), so the persistence rows are S+H hour persistence;
--dst-newest-noise K trains on K extra copies of the train years whose newest Dst hour carries
an AR(1) error and adds _nnK; --dst-newest-flag K trains on the same copies and adds the
feature dst_newest_unsettled (0 on clean rows, the error level of the copy on noisy rows) and
the tag _nfK. --revision-inputs both (issue 158, needs --dst-newest-flag) also adds
dst_prev_revision, the error of the previous newest hour r(t-1), and dst_revision_mean, its online
mean m(t) (oculstorm.anchor.revision_inputs), built from the error series of each noisy copy and 0
on clean rows, and the tag _rvm; prev adds dst_prev_revision only and the tag _rv.
--driver-block imf drops every feature that needs the plasma (speed, density, temperature and what is
derived from them) and adds the tag _imf; no-density drops density, temperature and pressure only and
adds _nodens (issue 65, see oculstorm/reduced.py); the default all is the production feature set.
--sw-noise-aug LEVEL (off at 0, the default) adds K real-time like perturbed copies of the
training years, see oculstorm/augment.py, and the tag _swnLEVEL; validation and test stay clean.
--gap-aug K (off at 0, the default) adds K copies of the training years with real-time like IMF
and plasma gaps (oculstorm.augment.blank_gaps, issue 41) and the tag _gaK (_gaK_rR for a rate
other than 1); --gap-age adds the imf_age and plasma_age features and the tag _age.
--boynton a adds the Boynton et al. (2011) coupling function p^(1/2) V^(4/3) BT sin^6(theta/2)
with lags and 3 and 12 hour means (issue 66) and the tag _bya; --boynton b leaves out the
pressure factor and adds _byb.
--bz-spread bz adds the expected rectified southward field from the hourly mean Bz and sigma_bz,
its V times E[Bs] driving term and the spread itself, with lags and 3 and 12 hour means (issue 95),
and the tag _bzsbz; --bz-spread b takes the spread from sigma_b / sqrt(3) and adds _bzsb.
--timing-robust add (issue 51) adds trailing 2 and 3 hour maxima and minima and the 2 hour mean
of VBs, Newell and Bz and the tag _tr; replace also drops their lag 0 and adds the tag _trr.
--quantiles (off by default, needs --validation-only) fits one multi-quantile change model at
QUANTILES 0.1, 0.5 and 0.9, prints the coverage and the mean width of the 80% interval per
regime and scores the 0.5 quantile as the point forecast;
--train-inputs ace_rt (issue 50) trains on the 2001 to 2016 rows with the archived real-time ACE
solar wind delayed 1 hour in place of OMNI (oculstorm.realtime_inputs, Dst and F10.7 from OMNI)
and adds _acert; omni+ace_rt keeps the OMNI train years and adds the ACE copy, tag _omniacert.
Early stopping, validation and test keep OMNI inputs. The default omni changes nothing.
--monotone drivers (issue 110, off by default) makes the predicted change non-increasing in every
southward driving input (vbs_*, newell_*, electric_field_*, their means and memories) and
non-decreasing in bz_gsm_*, with XGBoost monotone_constraints, tag _mono; drivers_dst also makes it
non-increasing in dst_lag0 (decay toward zero), tag _monod. --max-bin B sets the histogram bins
(default 256, the XGBoost default) and adds _mbB when it differs.
--symh-trend (issue 120, off by default, needs --validation-only) adds symh_end and symh_slope30,
the end of hour SYM-H level relative to the hourly mean and the slope of the last 30 minutes of
hour t, from the 5 minute OMNI files of 1995 to 2020 (oculstorm.symh, downloaded into data/symh
and deleted afterwards), and the tag _symh.
--sw-end (issue 190, off by default, needs --validation-only) adds bz_end, vbs_end, newell_end and
pressure_end (mean of the last 15 minutes of hour t minus the hourly mean) and bz_slope30 and
vbs_slope30 (slope of the last 30 minutes), from the 5 minute OMNI records of hour t only
(oculstorm.sw_end, same files as --symh-trend, downloaded into data/sw_end and deleted afterwards),
and the tag _swend.
--monitor-position (issue 135, off by default, needs --validation-only) adds sc_x and sc_rperp,
the upstream and off Sun-Earth line distance (GSE, Earth radii) of the L1 monitor behind the OMNI
solar wind of hour t, from the same 5 minute files (oculstorm.monitor_position, downloaded into
data/monitor_position and deleted afterwards), and the tag _pos.
--hp30 (issue 136, off by default, needs --validation-only) adds hp30_last, hp30_max3 and hp30_mean6
from the GFZ Hp30 half hours that start at or before t:00 (oculstorm.hp30, streamed from GFZ up to
2020 only, cached in data/hp30 and deleted afterwards), and the tag _hp30.
--relative-plasma replace (issue 139, off by default) puts the log ratio to the trailing 24 hour
median (lags 0 .. N-1) and the 1 hour log change of proton density, flow pressure, proton
temperature and sqrt pressure in place of their levels and adds the tag _rpr; add keeps the
levels and adds _rpa.
--plasma-type a (issue 178, off by default) adds the proton specific entropy log10(Tp / n^(2/3))
and the temperature ratio log10(Tp / Texp) with Texp = (V / 258)^3.113 eV, with lags and 6 and
24 hour means (oculstorm.features.plasma_type_terms), and the tag _ptypea; b also adds VBs and
Newell during plasma colder than expected for its speed, and the tag _ptypeb.
--validation-only fits, prints the validation scores and writes nothing; the test years are
not predicted;
--backtest-shift S and --fixed-trees N are the refit backtest of issue 44 and imply --validation-only:
the first fits on the train years up to S years before validation and early stops on those S years,
the second fits on all train years with N trees and no early stopping; both are scored on validation)
--regime-split hard (issue 171, off by default, needs --validation-only) also fits a storm specialist
change model on the training hours outside the causal quiet gate of issue 32 (oculstorm.regime,
early stopping on the active validation hours) and scores a forecast that takes the specialist in
active hours and the production configuration in quiet hours; soft takes the fixed mean of both
in active hours.
--tilt a (issue 165, off by default, needs --validation-only) adds the dipole tilt angle of hours t and
t+1 and its absolute value at t (oculstorm.features.dipole_tilt) and the tag _tilta; --tilt b also
adds newell_lag0 * cos(tilt) and sqrt_pressure_lag0 * |tilt| and the tag _tiltb.
--precondition (issue 186, off by default, needs --validation-only) adds the previous day
preconditioning inputs of oculstorm.features.precondition_terms: the northward IMF share and the
mean proton density and log10 temperature over hours t-29 .. t-6, and the northward share over
t-23 .. t, and the tag _precond.
--dst-trend (issue 196, needs --validation-only) sets the Dst trend columns: t, the default, is the
production dst_diff1 = Dst(t) - Dst(t-1) and dst_diff3 = Dst(t) - Dst(t-3); settled ends both at the
last settled hour, Dst(t-1) - Dst(t-2) and Dst(t-1) - Dst(t-4), tag _dtS; none drops both, tag _dtN.
--dst-baseline (issue 199, off by default, needs --validation-only) adds the trailing quiet level of
Dst of oculstorm.features.dst_baseline_terms: the 75th percentile of Dst over the last 27 and 60 days,
the 27 day median and Dst(t) minus the 27 day quiet level, and the tag _dstbase.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from oculstorm.anchor import REVISION_INPUTS, revision_inputs  # noqa: E402
from oculstorm.augment import consistent_rows, gap_copies, newest_hour_error, offset_table, train_copies  # noqa: E402
from oculstorm.data import TEST_START, VAL_START, backtest_split, backtest_start, load_hourly, split  # noqa: E402
from oculstorm.features import (  # noqa: E402
    BOYNTON_VARIANTS, BZ_SPREAD_VARIANTS, DST_TREND_VARIANTS, HORIZON, HORIZONS, MEMORY_TAUS, N_LAGS, PLASMA_TYPE_VARIANTS,
    RELATIVE_VARIANTS, TILT_VARIANTS, TIMING_VARIANTS, build_features, suffix, weight_tag,
)
from oculstorm.reduced import DRIVER_BLOCKS, block_columns  # noqa: E402
from oculstorm.metrics import REGIMES, evaluate, paired_comparison, persistence, storm_weights, trend_persistence  # noqa: E402
from oculstorm.regime import MODES as REGIME_MODES, active_hours, route  # noqa: E402

PARAMS = dict(
    n_estimators=3000,
    learning_rate=0.03,
    max_depth=6,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist",
    early_stopping_rounds=100,
    random_state=0,
)


# Model options that can be changed from the command line; the defaults are PARAMS.
TUNABLE = {
    "max_depth": int, "min_child_weight": float, "learning_rate": float, "subsample": float,
    "colsample_bytree": float, "n_estimators": int, "random_state": int,
}

# Loss of the change model: name -> (XGBoost objective, early stopping metric). The default
# squared error is left out of the params so the production configuration is unchanged.
OBJECTIVES = {
    "squarederror": None,
    "pseudohuber": ("reg:pseudohubererror", "mphe"),
    "absolute": ("reg:absoluteerror", "mae"),
}


QUANTILES = (0.1, 0.5, 0.9)  # lower end, median and upper end of the 80% interval of --quantiles


def quantile_params(quantiles: tuple[float, ...] = QUANTILES) -> dict:
    """Extra XGBoost params for one multi-quantile change model, early stopping on the pinball loss."""
    return {"objective": "reg:quantileerror", "quantile_alpha": list(quantiles), "eval_metric": "quantile"}


def interval_scores(y: pd.Series, quantile_pred: np.ndarray, lower: int = 0, upper: int = -1) -> pd.DataFrame:
    """Coverage and mean width of the interval between two quantile columns, per regime.

    Rows of `quantile_pred` are sorted first, so crossing quantiles never give a negative width.
    """
    truth, q = y.to_numpy(), np.sort(np.asarray(quantile_pred, dtype=float), axis=1)
    rows = []
    for regime, mask_fn in REGIMES.items():
        mask = mask_fn(truth)
        lo, hi = q[mask, lower], q[mask, upper]
        rows.append({
            "regime": regime,
            "n_hours": int(mask.sum()),
            "coverage": float(np.mean((truth[mask] >= lo) & (truth[mask] <= hi))) if mask.any() else float("nan"),
            "mean_width": float(np.mean(hi - lo)) if mask.any() else float("nan"),
        })
    return pd.DataFrame(rows)


MONOTONE_VARIANTS = ("drivers", "drivers_dst")
# Sign of the physical response of the change Dst(t+h) - Dst(t) to each driver, by feature name prefix
# (Burton and O'Brien and McPherron injection): more southward driving gives a more negative change.
# OMNI E = -V Bz, so a positive electric_field is southward. Pressure, density, speed, By and the
# Dst history other than dst_lag0 are left unconstrained.
MONOTONE_PREFIXES = {"vbs_": -1, "newell_": -1, "electric_field_": -1, "bz_gsm_": 1}
MAX_BIN = 256  # XGBoost default for tree_method="hist"; PARAMS leaves it out


def monotone_constraints(columns, variant: str | None) -> dict[str, int]:
    """XGBoost monotone_constraints by feature name for a --monotone variant (issue 110), empty when off.

    Only constrained features are listed; every other feature is free (0).
    """
    if variant is None:
        return {}
    if variant not in MONOTONE_VARIANTS:
        raise ValueError(f"unknown monotone variant {variant!r}")
    out = {}
    for col in columns:
        for prefix, sign in MONOTONE_PREFIXES.items():
            if col.startswith(prefix):
                out[col] = sign
    if variant == "drivers_dst" and "dst_lag0" in columns:
        out["dst_lag0"] = -1  # the more negative Dst(t), the larger the recovery toward zero
    return out


def objective_params(objective: str, huber_slope: float = 3.0) -> dict:
    """Extra XGBoost params for a robust loss, empty for the default squared error."""
    if OBJECTIVES[objective] is None:
        return {}
    name, metric = OBJECTIVES[objective]
    return {"objective": name, "eval_metric": metric, **({"huber_slope": huber_slope} if objective == "pseudohuber" else {})}


def offset_copies(
    df: pd.DataFrame, copies: int, horizon: int, ring_current: bool = False, n_lags: int = N_LAGS, seed: int = 1,
    memory: tuple[float, ...] = (), gap_age: bool = False, boynton: str | None = None, bz_spread: str | None = None,
    timing_robust: str | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Train years of `copies` Dst offset copies of the table (oculstorm.augment), features and target.

    Only rows before the validation years are returned, so no augmented row reaches validation or test.
    """
    parts = []
    for k in range(copies):
        shifted = offset_table(df, seed + k)
        X_k, y_k = build_features(shifted, horizon=horizon, ring_current=ring_current, n_lags=n_lags, memory=memory, gap_age=gap_age,
                                  boynton=boynton, bz_spread=bz_spread, timing_robust=timing_robust)
        rows = pd.Series(consistent_rows(df.index, horizon), index=df.index).reindex(X_k.index)
        X_k, y_k = X_k[rows.to_numpy()], y_k[rows.to_numpy()]
        X_k, y_k = split(X_k)[0], split(y_k)[0]
        parts.append((X_k, y_k))
    return pd.concat([p[0] for p in parts]), pd.concat([p[1] for p in parts])


NOISE_LEVELS = (1.0, 0.5)  # share of the newest hour error in the first and the second noisy copy


def noisy_copies(
    df: pd.DataFrame, copies: int, horizon: int, n_lags: int = N_LAGS, seed: int = 1,
    memory: tuple[float, ...] = (), gap_age: bool = False, flag: bool = False, boynton: str | None = None,
    bz_spread: str | None = None, timing_robust: str | None = None, revision: str | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Train years of `copies` copies whose newest Dst hour carries an AR(1) error (issue 30), features and target.

    Copy k uses NOISE_LEVELS[k] of the error. With flag=True (issue 49) every copy also gets
    the column dst_newest_unsettled set to its error level. Only the Dst(t) seen from row t is wrong; the
    older lags and the target are clean. Only rows before the validation years are returned.
    With revision set to a variant of oculstorm.anchor.revision_inputs (issue 158) every copy
    also gets the revision inputs of its own error series: row t sees the error of hour t-1.
    """
    if not 0 <= copies <= len(NOISE_LEVELS):
        raise ValueError(f"at most {len(NOISE_LEVELS)} noisy copies")
    parts = []
    for k in range(copies):
        error = newest_hour_error(df.index, seed + k, NOISE_LEVELS[k])
        X_k, y_k = build_features(df, horizon=horizon, n_lags=n_lags, memory=memory, gap_age=gap_age, newest_dst_error=error,
                                  newest_flag=NOISE_LEVELS[k] if flag else None, boynton=boynton, bz_spread=bz_spread,
                                  timing_robust=timing_robust,
                                  revision=revision_inputs(error, revision) if revision else None)
        parts.append((split(X_k)[0], split(y_k)[0]))
    return pd.concat([p[0] for p in parts]), pd.concat([p[1] for p in parts])


TRAIN_INPUTS = {"omni": "", "ace_rt": "_acert", "omni+ace_rt": "_omniacert"}  # solar wind of the train years -> tag


def ace_train_rows(df: pd.DataFrame, features: dict, cache: Path | None = None, keep: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """Features and target of the train years 2001 .. 2016 with real-time ACE solar wind (issue 50).

    The monthly files are downloaded into `cache` (default data/ace_rt) and deleted afterwards
    unless `keep`. Only rows before VAL_START are returned.
    """
    import shutil

    from oculstorm import realtime_inputs as rt

    cache = rt.CACHE if cache is None else cache
    try:
        rt.download(cache, years="train")
        ace = rt.load_ace(cache, years="train")
    finally:
        if not keep:
            shutil.rmtree(cache, ignore_errors=True)
    X_ace, y_ace = build_features(rt.train_table(df, ace), **features)
    return split(X_ace)[0], split(y_ace)[0]


def fit(
    X: pd.DataFrame, y: pd.Series, peak: float = 1.0, params: dict | None = None, test: bool = True,
    extra: list[tuple[pd.DataFrame, pd.Series]] | None = None, backtest_shift: int = 0, fixed_trees: int | None = None,
    train: tuple[pd.DataFrame, pd.Series] | None = None,
) -> tuple[xgb.XGBRegressor, np.ndarray, np.ndarray | None]:
    """Fit on train, early stop on validation, return the model and validation and test predictions.

    The model learns the change Dst(t+h) - Dst(t), so an output of zero is exactly
    persistence and anything it learns is skill on top of it. With `peak` > 1 storm hours
    weigh more in the loss, on validation as well, so early stopping follows the same goal.
    `params` defaults to PARAMS. With test=False the test years are not predicted (None).
    `extra` holds more (X, y) training rows, for example the Dst offset copies of offset_copies,
    perturbed solar wind copies of the training years or the newest hour copies of noisy_copies;
    only their rows before VAL_START are used and validation and test are never extended.
    With `backtest_shift` S > 0 (issue 44) the fit ends S years before VAL_START and early stopping
    uses those S years, so the validation years are scored by a model that never saw them.
    With `fixed_trees` N the model is fitted on all training years with exactly N trees, without
    an eval set and without early stopping. Both options predict the validation years only.
    `train` replaces the training rows of X and y (for example the real-time ACE rows of
    ace_train_rows); validation and test still come from X. The backtest options refuse it.
    """
    if backtest_shift and fixed_trees:
        raise ValueError("backtest_shift and fixed_trees are separate runs of the backtest")
    if backtest_shift or fixed_trees:
        if extra or train is not None:
            raise ValueError("the backtest options take no extra or replaced training rows")
        test = False
    delta = y - X["dst_lag0"]
    (X_tr, X_va, X_te), (d_tr, d_va, _), (y_tr, y_va, _) = split(X), split(delta), split(y)
    if train is not None:
        X_tr, y_tr = split(train[0])[0][X_tr.columns], split(train[1])[0]
        d_tr = y_tr - X_tr["dst_lag0"]
    for X_more, y_more in extra or []:
        X_more, y_more = split(X_more)[0][X_tr.columns], split(y_more)[0]
        X_tr, y_tr = pd.concat([X_tr, X_more]), pd.concat([y_tr, y_more])
        d_tr = pd.concat([d_tr, y_more - X_more["dst_lag0"]])
    params = PARAMS if params is None else params
    if fixed_trees:
        params = {k: v for k, v in params.items() if k != "early_stopping_rounds"} | {"n_estimators": fixed_trees}
        model = xgb.XGBRegressor(**params)
        model.fit(X_tr, d_tr, sample_weight=storm_weights(y_tr, peak), verbose=False)
    else:
        X_es, d_es, y_es = X_va, d_va, y_va
        if backtest_shift:
            (X_tr, X_es, _), (d_tr, d_es, _), (y_tr, y_es, _) = (backtest_split(f, backtest_shift) for f in (X, delta, y))
        model = xgb.XGBRegressor(**params)
        model.fit(X_tr, d_tr, sample_weight=storm_weights(y_tr, peak), eval_set=[(X_es, d_es)],
                  sample_weight_eval_set=[storm_weights(y_es, peak)], verbose=False)
    val_pred = add_persistence(X_va, model.predict(X_va))
    test_pred = add_persistence(X_te, model.predict(X_te)) if test else None
    return model, val_pred, test_pred


def fit_specialist(X: pd.DataFrame, y: pd.Series, peak: float = 1.0, params: dict | None = None) -> xgb.XGBRegressor:
    """Storm specialist of issue 171: the change model fitted on the active training hours only.

    Active means outside the causal quiet gate (oculstorm.regime.active_hours), computed from the
    feature columns of row t. Early stopping uses the active validation hours. The test years are
    never used. Predict with add_persistence(X, model.predict(X)) and combine with regime.route.
    """
    delta = y - X["dst_lag0"]
    active = pd.Series(active_hours(X), index=X.index)
    (X_tr, X_va, _), (d_tr, d_va, _), (y_tr, y_va, _), (a_tr, a_va, _) = split(X), split(delta), split(y), split(active)
    X_tr, d_tr, y_tr = X_tr[a_tr.to_numpy()], d_tr[a_tr.to_numpy()], y_tr[a_tr.to_numpy()]
    X_va, d_va, y_va = X_va[a_va.to_numpy()], d_va[a_va.to_numpy()], y_va[a_va.to_numpy()]
    model = xgb.XGBRegressor(**(PARAMS if params is None else params))
    model.fit(X_tr, d_tr, sample_weight=storm_weights(y_tr, peak), eval_set=[(X_va, d_va)],
              sample_weight_eval_set=[storm_weights(y_va, peak)], verbose=False)
    return model


def add_persistence(X: pd.DataFrame, change: np.ndarray) -> np.ndarray:
    """Dst(t) plus the predicted change; a multi-quantile change has one column per quantile."""
    base = X["dst_lag0"].to_numpy()
    return (base[:, None] if change.ndim == 2 else base) + change


def n_trees(model: xgb.XGBRegressor) -> int:
    """Trees the model predicts with: best_iteration + 1 after early stopping, else all of them."""
    try:
        return int(model.best_iteration + 1)
    except AttributeError:
        return int(model.get_booster().num_boosted_rounds())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--horizon", type=int, default=HORIZON, choices=HORIZONS, help="hours ahead")
    parser.add_argument("--storm-weight", type=float, default=1.0, help="loss weight at Dst <= -100 nT relative to quiet time")
    parser.add_argument("--ring-current", action="store_true", help="add the O'Brien and McPherron (2000) ring current terms")
    parser.add_argument("--driver-memory", action="store_true",
                        help=f"add decaying means of VBs and Newell with time constants {MEMORY_TAUS} h")
    parser.add_argument("--n-lags", type=int, default=N_LAGS, help="hours of history in the lag features (lag 0 .. N-1)")
    for name, kind in TUNABLE.items():
        flag = "--seed" if name == "random_state" else "--" + name.replace("_", "-")
        parser.add_argument(flag, dest=name, type=kind, default=PARAMS[name], help=f"XGBoost {name} (default {PARAMS[name]})")
    parser.add_argument("--objective", choices=list(OBJECTIVES), default="squarederror", help="loss of the change model (default squarederror)")
    parser.add_argument("--huber-slope", type=float, default=3.0, help="pseudo-Huber slope in nT, only with --objective pseudohuber")
    parser.add_argument("--dst-offset-aug", type=int, default=0, metavar="K", help="train on K extra copies of the train years with a random Dst offset per 168 hours (0 = off)")
    parser.add_argument("--sw-noise-aug", type=float, default=0.0, metavar="LEVEL",
                        help="add real-time like perturbed copies of the training years; 1 is the recipe of issue 24, 0 (default) is off")
    parser.add_argument("--sw-noise-copies", type=int, default=1, help="perturbed copies of the training years added with --sw-noise-aug")
    parser.add_argument("--sw-noise-seed", type=int, default=0, help="seed of the first perturbed copy")
    parser.add_argument("--gap-aug", type=int, default=0, metavar="K",
                        help="add K copies of the training years with real-time like IMF and plasma gaps (issue 41); 0 (default) is off")
    parser.add_argument("--gap-aug-rate", type=float, default=1.0, help="missing share of the gap copies relative to the issue 31 rates (default 1)")
    parser.add_argument("--gap-aug-seed", type=int, default=0, help="seed of the first gap copy")
    parser.add_argument("--gap-age", action="store_true", help="add imf_age and plasma_age, hours since the last observed IMF and plasma hour")
    parser.add_argument("--dst-skip", type=int, default=0, metavar="S", help="end the Dst history at t-S instead of t (0 = off)")
    parser.add_argument("--dst-newest-noise", type=int, default=0, metavar="K", choices=range(len(NOISE_LEVELS) + 1),
                        help="train on K extra copies of the train years with an AR(1) error on the newest Dst hour (0 = off)")
    parser.add_argument("--dst-newest-flag", type=int, default=0, metavar="K", choices=range(len(NOISE_LEVELS) + 1),
                        help="as --dst-newest-noise K, plus the feature dst_newest_unsettled: 0 on clean rows, the error level on the copies (0 = off)")
    parser.add_argument("--revision-inputs", choices=REVISION_INPUTS, default=None,
                        help="with --dst-newest-flag, add the error of the previous newest hour (prev) and its online mean (both), "
                             "0 on clean rows (issue 158); off by default")
    parser.add_argument("--driver-block", choices=list(DRIVER_BLOCKS), default="all",
                        help="solar wind features kept: all (default, production), imf (no plasma) or no-density")
    parser.add_argument("--boynton", choices=BOYNTON_VARIANTS, default=None,
                        help="add the Boynton et al. (2011) coupling function (a: with p^(1/2), b: without); off by default")
    parser.add_argument("--bz-spread", choices=BZ_SPREAD_VARIANTS, default=None,
                        help="add the expected rectified southward field from the within hour Bz spread "
                             "(bz: sigma_bz, b: sigma_b / sqrt(3)) and its V E[Bs] term; off by default")
    parser.add_argument("--timing-robust", choices=TIMING_VARIANTS, default=None,
                        help="add trailing 2 and 3 hour extremes and the 2 hour mean of VBs, Newell and Bz (issue 51); replace also drops their lag 0 (default off)")
    parser.add_argument("--quantiles", action="store_true",
                        help=f"fit one multi-quantile change model at {QUANTILES} and print the 80%% interval coverage and width (needs --validation-only)")
    parser.add_argument("--train-inputs", choices=list(TRAIN_INPUTS), default="omni",
                        help="solar wind of the train years: omni (default), ace_rt (real-time ACE 2001 to 2016, issue 50) or omni+ace_rt")
    parser.add_argument("--monotone", choices=MONOTONE_VARIANTS, default=None,
                        help="issue 110: physics monotone constraints on the southward drivers (drivers) and also on dst_lag0 (drivers_dst); off by default")
    parser.add_argument("--max-bin", type=int, default=MAX_BIN, help=f"XGBoost max_bin of the hist method (default {MAX_BIN})")
    parser.add_argument("--symh-trend", action="store_true",
                        help="add the end of hour SYM-H level and 30 minute slope of hour t (issue 120, needs --validation-only); off by default")
    parser.add_argument("--monitor-position", action="store_true",
                        help="add the upstream and off Sun-Earth line distance of the L1 monitor of hour t (issue 135, needs --validation-only); off by default")
    parser.add_argument("--hp30", action="store_true",
                        help="add the GFZ Hp30 ground activity index of the half hours up to t:30 (issue 136, needs --validation-only); off by default")
    parser.add_argument("--relative-plasma", choices=RELATIVE_VARIANTS, default=None,
                        help="calibration invariant plasma terms (issue 139): replace swaps the density, pressure and temperature "
                             "levels for their log ratio to the 24 h median and 1 h log change, add keeps the levels; off by default")
    parser.add_argument("--sw-end", action="store_true",
                        help="add the end of hour solar wind drivers of the 5 minute OMNI records of hour t (issue 190, needs --validation-only)")
    parser.add_argument("--plasma-type", choices=PLASMA_TYPE_VARIANTS, default=None,
                        help="add the proton entropy and expected temperature ratio plasma type indicators (issue 178; "
                             "b also adds the cold plasma coupling); off by default")
    parser.add_argument("--validation-only", action="store_true", help="print validation scores only, write nothing, never predict the test years")
    parser.add_argument("--backtest-shift", type=int, default=0, metavar="S",
                        help="fit on the train years up to S years before validation and early stop on those S years (0 = off); implies --validation-only")
    parser.add_argument("--fixed-trees", type=int, default=0, metavar="N",
                        help="fit on all train years with exactly N trees, no early stopping (0 = off); implies --validation-only")
    parser.add_argument("--regime-split", choices=REGIME_MODES, default=None,
                        help="issue 171: route active hours (outside the issue 32 quiet gate) to a storm specialist fitted on active "
                             "training hours (hard) or to its mean with the production model (soft); needs --validation-only, off by default")
    parser.add_argument("--tilt", choices=TILT_VARIANTS, default=None,
                        help="issue 165: add the dipole tilt of hours t and t+1 and |tilt| (a), plus its products with the "
                             "Newell function and sqrt pressure (b); needs --validation-only, off by default")
    parser.add_argument("--precondition", action="store_true",
                        help="issue 186: add the northward IMF share and the mean proton density and temperature of hours "
                             "t-29 .. t-6 and the northward share of t-23 .. t; needs --validation-only, off by default")
    parser.add_argument("--dst-trend", choices=DST_TREND_VARIANTS, default="t",
                        help="issue 196: end dst_diff1 and dst_diff3 at Dst(t) (t, production), at the last settled hour "
                             "Dst(t-1) (settled) or drop them (none); settled and none need --validation-only")
    parser.add_argument("--dst-baseline", action="store_true",
                        help="issue 199: add the 75th percentile of Dst over the last 27 and 60 days, the 27 day median and "
                             "Dst(t) minus the 27 day quiet level; needs --validation-only, off by default")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.ring_current and (args.dst_skip or args.dst_newest_noise or args.dst_newest_flag):
        parser.error("--ring-current cannot be combined with --dst-skip, --dst-newest-noise or --dst-newest-flag")
    if args.dst_skip and (args.dst_newest_noise or args.dst_newest_flag or args.dst_offset_aug):
        parser.error("--dst-skip cannot be combined with --dst-newest-noise, --dst-newest-flag or --dst-offset-aug")
    if args.ring_current and args.driver_block != "all":
        parser.error("--ring-current cannot be combined with --driver-block; its terms need the pressure")
    if args.boynton and args.driver_block != "all":
        parser.error("--boynton cannot be combined with --driver-block; the coupling function needs the plasma")
    if args.bz_spread and args.driver_block != "all":
        parser.error("--bz-spread cannot be combined with --driver-block; its V E[Bs] term needs the plasma")
    if args.plasma_type and args.driver_block != "all":
        parser.error("--plasma-type cannot be combined with --driver-block; its terms need the plasma")
    if args.plasma_type and (args.dst_offset_aug or args.dst_newest_noise or args.dst_newest_flag):
        parser.error("--plasma-type cannot be combined with --dst-offset-aug, --dst-newest-noise or --dst-newest-flag")
    if args.dst_newest_noise and args.dst_newest_flag:
        parser.error("--dst-newest-noise and --dst-newest-flag cannot be combined; the flag option adds the same copies")
    if args.dst_newest_flag and args.dst_offset_aug:
        parser.error("--dst-newest-flag cannot be combined with --dst-offset-aug")
    if args.revision_inputs and not args.dst_newest_flag:
        parser.error("--revision-inputs needs --dst-newest-flag; the revisions come from its noisy copies")
    if args.backtest_shift and args.fixed_trees:
        parser.error("--backtest-shift and --fixed-trees are separate runs")
    backtest = args.backtest_shift or args.fixed_trees
    if backtest and (args.dst_offset_aug or args.sw_noise_aug or args.gap_aug or args.dst_newest_noise or args.dst_newest_flag
                     or args.train_inputs != "omni"):
        parser.error("--backtest-shift and --fixed-trees take no augmentation and no --train-inputs")
    if args.backtest_shift:
        backtest_start(args.backtest_shift)  # raises on a shift that leaves no fit years
    args.validation_only = args.validation_only or bool(backtest)
    if args.symh_trend and not args.validation_only:
        parser.error("--symh-trend needs --validation-only; SYM-H is only fetched for the train and validation years")
    if args.symh_trend and (args.dst_offset_aug or args.dst_newest_noise or args.dst_newest_flag):
        parser.error("--symh-trend cannot be combined with --dst-offset-aug, --dst-newest-noise or --dst-newest-flag")
    if args.sw_end and not args.validation_only:
        parser.error("--sw-end needs --validation-only; the 5 minute OMNI files are only fetched for the train and validation years")
    if args.sw_end and (args.dst_offset_aug or args.dst_newest_noise or args.dst_newest_flag or args.driver_block != "all"
                        or args.train_inputs != "omni"):
        parser.error("--sw-end cannot be combined with --dst-offset-aug, --dst-newest-noise, --dst-newest-flag, --driver-block or --train-inputs")
    if args.monitor_position and not args.validation_only:
        parser.error("--monitor-position needs --validation-only; the monitor positions are only fetched for the train and validation years")
    if args.monitor_position and (args.dst_offset_aug or args.dst_newest_noise or args.dst_newest_flag or args.train_inputs != "omni"):
        parser.error("--monitor-position cannot be combined with --dst-offset-aug, --dst-newest-noise, --dst-newest-flag or --train-inputs")
    if args.hp30 and not args.validation_only:
        parser.error("--hp30 needs --validation-only; Hp30 is only read for the train and validation years")
    if args.hp30 and (args.dst_offset_aug or args.dst_newest_noise or args.dst_newest_flag or args.train_inputs != "omni"):
        parser.error("--hp30 cannot be combined with --dst-offset-aug, --dst-newest-noise, --dst-newest-flag or --train-inputs")
    if args.relative_plasma and (args.ring_current or args.boynton == "a" or args.driver_block != "all"):
        parser.error("--relative-plasma cannot be combined with --ring-current, --boynton a or --driver-block")
    if args.relative_plasma and (args.dst_offset_aug or args.dst_newest_noise or args.dst_newest_flag):
        parser.error("--relative-plasma cannot be combined with --dst-offset-aug, --dst-newest-noise or --dst-newest-flag")
    if args.quantiles and (not args.validation_only or args.objective != "squarederror"):
        parser.error("--quantiles needs --validation-only and cannot be combined with --objective")
    if args.regime_split and not args.validation_only:
        parser.error("--regime-split needs --validation-only")
    if args.regime_split and (backtest or args.quantiles or args.dst_offset_aug or args.sw_noise_aug or args.gap_aug or args.dst_newest_noise
                              or args.dst_newest_flag or args.train_inputs != "omni"):
        parser.error("--regime-split takes no augmentation, --train-inputs, --quantiles or backtest option")
    if args.tilt and not args.validation_only:
        parser.error("--tilt needs --validation-only")
    if args.tilt and (args.dst_offset_aug or args.dst_newest_noise or args.dst_newest_flag or args.driver_block != "all"):
        parser.error("--tilt cannot be combined with --dst-offset-aug, --dst-newest-noise, --dst-newest-flag or --driver-block")
    if args.precondition and not args.validation_only:
        parser.error("--precondition needs --validation-only")
    if args.precondition and (args.dst_offset_aug or args.dst_newest_noise or args.dst_newest_flag or args.driver_block != "all"):
        parser.error("--precondition cannot be combined with --dst-offset-aug, --dst-newest-noise, --dst-newest-flag or --driver-block")
    if args.dst_trend != "t" and not args.validation_only:
        parser.error("--dst-trend settled or none needs --validation-only")
    if args.dst_trend != "t" and (args.dst_skip or args.dst_offset_aug or args.dst_newest_noise or args.dst_newest_flag):
        parser.error("--dst-trend settled or none cannot be combined with --dst-skip, --dst-offset-aug, --dst-newest-noise or --dst-newest-flag")
    if args.dst_baseline and not args.validation_only:
        parser.error("--dst-baseline needs --validation-only")
    if args.dst_baseline and (args.dst_offset_aug or args.dst_newest_noise or args.dst_newest_flag):
        parser.error("--dst-baseline cannot be combined with --dst-offset-aug, --dst-newest-noise or --dst-newest-flag")
    skip, flagged = args.dst_skip, args.dst_newest_flag
    newest = args.dst_newest_noise or flagged
    flag_feature = dict(newest_flag=0.0) if flagged else {}
    revision = args.revision_inputs
    if revision:  # clean rows: every revision is 0
        flag_feature["revision"] = revision_inputs(pd.Series(0.0, index=pd.DatetimeIndex([], name="time")), revision)
    h, peak, n_lags = args.horizon, args.storm_weight, args.n_lags
    params = {**PARAMS, **{name: getattr(args, name) for name in TUNABLE}, **objective_params(args.objective, args.huber_slope),
              **(quantile_params() if args.quantiles else {})}
    rc = "_rc" if args.ring_current else ""
    memory = MEMORY_TAUS if args.driver_memory else ()
    noise = args.sw_noise_aug if args.sw_noise_copies > 0 else 0.0
    variant = rc + ("_mem" if memory else "") + (f"_l{n_lags}" if n_lags != N_LAGS else "") + ("_hp" if params != PARAMS else "")
    variant += f"_oa{args.dst_offset_aug}" if args.dst_offset_aug else ""
    variant += f"_swn{noise:g}" if noise > 0 else ""
    gaps = args.gap_aug if args.gap_aug_rate > 0 else 0
    variant += (f"_ga{gaps}" + (f"_r{args.gap_aug_rate:g}" if args.gap_aug_rate != 1 else "")) if gaps > 0 else ""
    variant += "_age" if args.gap_age else ""
    variant += {"all": "", "imf": "_imf", "no-density": "_nodens"}[args.driver_block]
    variant += (f"_ds{skip}" if skip else "") + (f"_nf{flagged}" if flagged else f"_nn{newest}" if newest else "")
    variant += {None: "", "both": "_rvm", "prev": "_rv"}[revision]
    variant += f"_by{args.boynton}" if args.boynton else ""
    variant += f"_bzs{args.bz_spread}" if args.bz_spread else ""
    timing = args.timing_robust
    variant += {None: "", "add": "_tr", "replace": "_trr"}[timing]
    variant += TRAIN_INPUTS[args.train_inputs]
    variant += {None: "", "drivers": "_mono", "drivers_dst": "_monod"}[args.monotone]
    variant += f"_mb{args.max_bin}" if args.max_bin != MAX_BIN else ""
    variant += "_symh" if args.symh_trend else ""
    variant += "_swend" if args.sw_end else ""
    variant += "_pos" if args.monitor_position else ""
    variant += "_hp30" if args.hp30 else ""
    variant += f"_tilt{args.tilt}" if args.tilt else ""
    variant += "_precond" if args.precondition else ""
    variant += {"t": "", "settled": "_dtS", "none": "_dtN"}[args.dst_trend]
    variant += "_dstbase" if args.dst_baseline else ""
    variant += {None: "", "replace": "_rpr", "add": "_rpa"}[args.relative_plasma]
    variant += f"_ptype{args.plasma_type}" if args.plasma_type else ""
    features = dict(horizon=h, ring_current=args.ring_current, n_lags=n_lags, memory=memory, gap_age=args.gap_age, dst_skip=skip,
                    boynton=args.boynton, bz_spread=args.bz_spread, timing_robust=timing, **flag_feature,
                    **({"tilt": args.tilt} if args.tilt else {}), **({"precondition": True} if args.precondition else {}),
                    **({"dst_trend": args.dst_trend} if args.dst_trend != "t" else {}),
                    **({"dst_baseline": True} if args.dst_baseline else {}),
                    **({"relative_plasma": args.relative_plasma} if args.relative_plasma else {}),
                    **({"plasma_type": args.plasma_type} if args.plasma_type else {}))
    tag = suffix(h) + weight_tag(peak) + variant
    df = load_hourly()
    if args.symh_trend:
        from oculstorm import symh

        try:
            features["symh"] = symh.hourly_features()
        finally:
            symh.clean()
    if args.sw_end:
        from oculstorm import sw_end

        try:
            features["sw_end"] = sw_end.hourly_features()
        finally:
            sw_end.clean()
    if args.monitor_position:
        from oculstorm import monitor_position

        try:
            features["monitor_position"] = monitor_position.hourly_features()
        finally:
            monitor_position.clean()
    if args.hp30:
        from oculstorm import hp30

        try:
            features["hp30"] = hp30.load()
        finally:
            hp30.clean()
    X, y = build_features(df, **features)
    X = X[block_columns(X.columns, args.driver_block)]
    constraints = monotone_constraints(X.columns, args.monotone)
    params = {**params, **({"monotone_constraints": constraints} if constraints else {}),
              **({"max_bin": args.max_bin} if args.max_bin != MAX_BIN else {})}
    (_, X_va, X_te), (_, y_va, y_te) = split(X), split(y)
    print(f"horizon: {h}h  storm weight: {peak:g}  ring current: {args.ring_current}  lags: {n_lags}  features: {X.shape[1]}  train: {len(split(X)[0]):,}  val: {len(split(X)[1]):,}")
    if params != PARAMS:
        print("params:", {k: v for k, v in params.items() if v != PARAMS.get(k)})

    offset = [offset_copies(df, args.dst_offset_aug, h, args.ring_current, n_lags, memory=memory, gap_age=args.gap_age,
                            boynton=args.boynton, bz_spread=args.bz_spread, timing_robust=timing)] if args.dst_offset_aug else []
    if offset:
        print(f"offset augmentation: {args.dst_offset_aug} copies, {len(offset[0][0]):,} extra train rows")
    noisy = [build_features(copy, **features) for copy in train_copies(df, noise, args.sw_noise_copies, args.sw_noise_seed)]
    if noisy:
        print(f"solar wind noise: level {noise:g}, {len(noisy)} perturbed copies of the training years, {sum(len(x) for x, _ in noisy):,} extra rows")
    gapped = [build_features(copy, **features) for copy in gap_copies(df, gaps, args.gap_aug_rate, args.gap_aug_seed)]
    if gapped:
        print(f"gap augmentation: rate {args.gap_aug_rate:g}, {len(gapped)} copies of the training years, {sum(len(x) for x, _ in gapped):,} extra rows")
    newest_rows = [noisy_copies(df, newest, h, n_lags, memory=memory, gap_age=args.gap_age, flag=bool(flagged),
                                boynton=args.boynton, bz_spread=args.bz_spread, timing_robust=timing,
                                revision=revision)] if newest else []
    if newest_rows:
        print(f"newest hour noise: {newest} copies, {len(newest_rows[0][0]):,} extra train rows" + (", flagged" if flagged else "")
              + (f", revision inputs {revision}" if revision else ""))
    if skip:
        print(f"Dst history ends at t-{skip}: persistence below is Dst(t-{skip}), {skip + h} hours before the target")
    extra = offset + noisy + gapped + newest_rows
    train = None
    if args.train_inputs != "omni":
        ace_rows = ace_train_rows(df, features)
        print(f"train inputs: {args.train_inputs}, {len(ace_rows[0]):,} real-time ACE rows of 2001 to 2016")
        if args.train_inputs == "ace_rt":
            train = ace_rows
        else:
            extra = extra + [ace_rows]

    if args.validation_only:
        model, val_pred, _ = fit(X, y, peak, params, test=False, extra=extra, train=train,
                                 backtest_shift=args.backtest_shift, fixed_trees=args.fixed_trees or None)
        if args.backtest_shift:
            print(f"backtest: fit before {backtest_start(args.backtest_shift):%Y-%m-%d}, early stopping until {VAL_START}, scored on validation")
        print(f"trees: {n_trees(model)} of {args.fixed_trees or params['n_estimators']}")
        if args.quantiles:
            print(f"\nValidation {QUANTILES[0]:g} to {QUANTILES[-1]:g} quantile interval:")
            print(interval_scores(y_va, val_pred).round(4).to_string(index=False))
            val_pred = np.sort(val_pred, axis=1)[:, QUANTILES.index(0.5)]
        predictions = {"persistence": persistence(X_va), "xgboost (solar wind + Dst)": val_pred}
        if args.regime_split:
            specialist = fit_specialist(X, y, peak, params)
            active = active_hours(X_va)
            routed = route(val_pred, add_persistence(X_va, specialist.predict(X_va)), active, args.regime_split)
            print(f"regime split {args.regime_split}: specialist trees {n_trees(specialist)}, active hours "
                  f"train {active_hours(split(X)[0]).mean():.1%}, validation {active.mean():.1%}")
            predictions[f"regime split {args.regime_split}"] = routed
        val_scores = evaluate(y_va, predictions)
        print("\nValidation:")
        print(val_scores.round(4).to_string(index=False))
        if args.regime_split:
            print("\nMSE change of the regime split against the single model (paired 168 h block bootstrap):")
            for regime, r in paired_comparison(y_va, predictions["persistence"], val_pred, routed).items():
                if r["n_hours"]:
                    print(f"  {regime} ({r['n_hours']:,} h): {r['mse_change_pct']:+.2f}% {r['mse_change_pct_ci95']}")
        return

    X_dst, _ = build_features(df, use_solar_wind=False, horizon=h, n_lags=n_lags, dst_skip=skip, **flag_feature)
    model, val_pred, pred = fit(X, y, peak, params, extra=extra, train=train)
    extra_dst = [offset_copies(df, args.dst_offset_aug, h, False, n_lags)] if args.dst_offset_aug else []
    extra_dst += newest_rows  # fit keeps only the Dst only columns
    dst_constraints = monotone_constraints(X_dst.columns, args.monotone)  # the Dst only model has no driver columns
    params_dst = {k: v for k, v in params.items() if k != "monotone_constraints"}
    params_dst = {**params_dst, **({"monotone_constraints": dst_constraints} if dst_constraints else {})}
    model_dst, _, pred_dst = fit(X_dst, y, peak, params_dst, extra=extra_dst)
    print(f"test: {len(X_te):,}  trees: full={model.best_iteration + 1}, dst-only={model_dst.best_iteration + 1}")

    predictions = {
        "persistence": persistence(X_te),
        "trend persistence": trend_persistence(X_te, h),
        "xgboost (Dst history only)": pred_dst,
        "xgboost (solar wind + Dst)": pred,
    }
    scores = evaluate(y_te, predictions)
    pd.set_option("display.width", 200)
    print(scores.round(3).to_string(index=False))
    # Choices such as the storm weight are made on these validation scores, never on test.
    val_scores = evaluate(y_va, {"persistence": persistence(X_va), "xgboost (solar wind + Dst)": val_pred})
    print("\nValidation:")
    print(val_scores.round(3).to_string(index=False))

    gain = pd.Series(model.get_booster().get_score(importance_type="total_gain"))
    top = (gain / gain.sum()).sort_values(ascending=False).head(15)
    print("\nTop features by share of total gain:")
    print(top.round(4).to_string())

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    model.save_model(ROOT / "models" / f"xgb_dst_{h}h{weight_tag(peak)}{variant}.ubj")
    pd.DataFrame({"dst_observed": y_te, **predictions}).to_parquet(ROOT / "reports" / f"xgb_test_predictions{tag}.parquet")
    report = {
        "horizon_hours": h,
        "storm_weight": peak,
        "ring_current": args.ring_current,
        "driver_memory_taus": list(memory),
        "n_lags": n_lags,
        "dst_offset_aug": args.dst_offset_aug,
        "sw_noise_aug": {"level": noise, "copies": len(noisy), "seed": args.sw_noise_seed},
        "gap_aug": {"copies": len(gapped), "rate": args.gap_aug_rate, "seed": args.gap_aug_seed},
        "gap_age": args.gap_age,
        "dst_skip": skip,
        "dst_newest_noise": args.dst_newest_noise,
        "dst_newest_flag": flagged,
        "revision_inputs": revision,
        "driver_block": args.driver_block,
        "boynton": args.boynton,
        "bz_spread": args.bz_spread,
        "timing_robust": timing,
        "relative_plasma": args.relative_plasma,
        "train_inputs": args.train_inputs,
        "monotone": args.monotone,
        "max_bin": args.max_bin,
        "train": f"1995-01-01 .. {VAL_START} (exclusive)",
        "validation": f"{VAL_START} .. {TEST_START} (exclusive)",
        "test": f"{TEST_START} .. {y_te.index.max()}",
        "n_features": int(X.shape[1]),
        "best_iteration": int(model.best_iteration + 1),
        "params": params,
        "scores": json.loads(scores.round(4).to_json(orient="records")),
        "validation_scores": json.loads(val_scores.round(4).to_json(orient="records")),
        "top_features_gain_share": top.round(4).to_dict(),
    }
    (ROOT / "reports" / f"xgb_baseline{tag}.json").write_text(json.dumps(report, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
