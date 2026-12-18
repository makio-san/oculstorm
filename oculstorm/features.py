"""Feature engineering for Dst forecasting a few hours ahead.

Every feature for row t uses only records at hour t or earlier. The target is
Dst at hour t+horizon (1 hour by default). Kp, ap, AE, AL, AU and PC are deliberately excluded: Kp and ap
are 3 hour values that cover hours after t (leakage), and the others are
geomagnetic responses rather than solar wind drivers.
"""
import numpy as np
import pandas as pd

HORIZON = 1  # default hours ahead
HORIZONS = (1, 3, 6, 12)  # lead times the models are trained for
N_LAGS = 6  # hours of history given to the model (lag 0 .. N_LAGS-1)
MEMORY_TAUS = (3, 8, 24)  # e-folding times (hours) of the optional decaying driver memory
MEMORY_DRIVERS = ("vbs", "newell")
TIMING_DRIVERS = ("vbs", "newell", "bz_gsm")  # drivers of the timing robust windows (issue 51)
TIMING_VARIANTS = ("add", "replace")  # replace also drops the lag 0 of TIMING_DRIVERS
BOYNTON_VARIANTS = ("a", "b")  # a: with the pressure factor, b: without it (issue 66)
BZ_SPREAD_VARIANTS = ("bz", "b")  # within hour Bz spread from sigma_bz, or from sigma_b / sqrt(3) (issue 95)
BZ_SPREAD_FLOOR = 0.1  # nT; smaller spreads are raised to this before the expected rectified field
PLASMA_TYPE_VARIANTS = ("a", "b")  # a: entropy and temperature ratio, b: also the cold plasma coupling (issue 178)
KELVIN_PER_EV = 11604.5
TEXP_SPEED, TEXP_POWER = 258.0, 3.113  # Texp = (V / 258 km/s)^3.113 eV (Xu and Borovsky 2015)
RELATIVE_PLASMA = ("proton_density", "flow_pressure", "proton_temp", "sqrt_pressure")  # issue 139
RELATIVE_VARIANTS = ("replace", "add")  # replace drops the plasma levels (variant A), add keeps them (variant B)
RELATIVE_WINDOW = 24  # hours t-23 .. t of the trailing median
RELATIVE_MIN_HOURS = 12  # observed hours the trailing median needs, else NaN
TILT_VARIANTS = ("a", "b")  # a: tilt of t and t+1 and |tilt|, b: also its products with the drivers (issue 165)
# Layout of the Dst trend columns (issue 196): t ends them at Dst(t) (production), settled at Dst(t-1),
# none drops dst_diff1 and dst_diff3.
DST_TREND_VARIANTS = ("t", "settled", "none")
SW_END_FEATURES = ("bz_end", "vbs_end", "newell_end", "pressure_end", "bz_slope30", "vbs_slope30")  # issue 190, oculstorm.sw_end
# IGRF-13 north geomagnetic pole of epoch 2015 (degrees); one fixed pole, the secular drift is second order.
DIPOLE_POLE_LAT, DIPOLE_POLE_LON = 80.4, -72.6
# Previous day preconditioning window of issue 186: 24 hours ending PRECONDITION_GAP hours before t
# (hours t-29 .. t-6). Fixed in advance from the issue, never tuned on validation.
PRECONDITION_WINDOW, PRECONDITION_GAP, PRECONDITION_MIN_HOURS = 24, 6, 12
# Trailing quiet level of Dst of issue 199: the DST_BASELINE_QUANTILE of Dst over the last 27 and 60
# days (648 and 1440 hours ending at t), NaN with fewer than half the hours observed. Fixed in
# advance from the issue, never tuned on validation.
DST_BASELINE_QUANTILE, DST_BASELINE_SHORT, DST_BASELINE_LONG = 0.75, 648, 1440
DST_BASELINE_COLUMNS = ("dst_q75_27d", "dst_q75_60d", "dst_med27d", "dst_above_quiet")

def suffix(horizon: int) -> str:
    """File name suffix for reports of a horizon; the 1 hour files keep their original names."""
    return "" if horizon == 1 else f"_{horizon}h"


def weight_tag(storm_weight: float) -> str:
    """File name tag of a storm-weighted run; the unweighted baseline has none."""
    return "" if storm_weight == 1 else f"_sw{storm_weight:g}"


SOLAR_WIND = [
    "bz_gsm", "by_gsm", "b_mag_avg", "flow_speed", "proton_density",
    "flow_pressure", "electric_field", "proton_temp",
]


AGE_CAP = 48  # hours; older gaps all look the same to the gap age features
AGE_SOURCES = {"imf_age": "bz_gsm", "plasma_age": "flow_speed"}  # block -> column that marks it observed


def observation_age(observed: pd.Series, cap: int = AGE_CAP) -> pd.Series:
    """Hours since the last observed hour at or before t (0 if t itself is observed), capped at `cap`.

    Counts backwards from t only: the value at t depends on `observed` up to t. Hours before
    the first observation get `cap`.
    """
    step = np.arange(len(observed), dtype="float64")
    last = pd.Series(np.where(observed.to_numpy(dtype=bool), step, np.nan), index=observed.index).ffill()
    return (step - last).fillna(cap).clip(upper=cap)


def _coupling(df: pd.DataFrame, boynton: str | None = None) -> pd.DataFrame:
    """Physics based solar wind / magnetosphere coupling terms.

    boynton="a" adds the Boynton et al. (2011) NARMAX function p^(1/2) V^(4/3) BT sin^6(theta/2),
    boynton="b" the same without the pressure factor; None, the default, adds neither.
    """
    out = pd.DataFrame(index=df.index)
    v, by, bz = df["flow_speed"], df["by_gsm"], df["bz_gsm"]
    # Rectified dawn-dusk electric field: only southward IMF drives the ring current.
    out["vbs"] = v * (-bz).clip(lower=0) * 1e-3
    # Newell et al. (2007) coupling function.
    bt = np.sqrt(by**2 + bz**2)
    clock = np.arctan2(by, bz)
    out["newell"] = v ** (4 / 3) * bt ** (2 / 3) * np.abs(np.sin(clock / 2)) ** (8 / 3) * 1e-3
    # Magnetopause current contribution to Dst scales with sqrt(dynamic pressure).
    out["sqrt_pressure"] = np.sqrt(df["flow_pressure"])
    if boynton is not None:
        # Boynton et al. (2011); the 1e-4 only keeps the numbers readable.
        term = v ** (4 / 3) * bt * np.abs(np.sin(clock / 2)) ** 6 * 1e-4
        out["boynton"] = np.sqrt(df["flow_pressure"]) * term if boynton == "a" else term
    return out


def bz_spread_terms(df: pd.DataFrame, variant: str = "bz") -> pd.DataFrame:
    """Expected rectified southward field from the hourly mean Bz and its within hour spread (issue 95).

    With Bz normal with mean m (bz_gsm) and standard deviation s inside the hour,
    E[max(-Bz, 0)] = s * phi(m / s) - m * Phi(-m / s). variant "bz" takes s from sigma_bz,
    "b" from sigma_b / sqrt(3), which does not depend on the GSE versus GSM frame. s is floored
    at BZ_SPREAD_FLOOR; a missing s gives the plain max(-m, 0). Returns bz_spread (the s used,
    before the floor), bs_exp and vbs_exp = flow_speed * bs_exp * 1e-3, all from hour t only.
    """
    from scipy.special import ndtr  # only needed with the option on

    if variant not in BZ_SPREAD_VARIANTS:
        raise ValueError(f"bz_spread must be one of {BZ_SPREAD_VARIANTS} or None")
    m = df["bz_gsm"]
    spread = df["sigma_bz"] if variant == "bz" else df["sigma_b"] / np.sqrt(3)
    s = spread.clip(lower=BZ_SPREAD_FLOOR)
    z = m / s
    expected = s * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi) - m * ndtr(-z)
    bs = expected.where(s.notna(), (-m).clip(lower=0)).clip(lower=0)
    out = pd.DataFrame(index=df.index)
    out["bz_spread"] = spread
    out["bs_exp"] = bs
    out["vbs_exp"] = df["flow_speed"] * bs * 1e-3
    return out


def plasma_type_terms(df: pd.DataFrame, variant: str = "a") -> pd.DataFrame:
    """Solar wind plasma type indicators of the Xu and Borovsky (2015) scheme (issue 178), hour t only.

    With Tp the proton temperature in eV, log_sp = log10(Tp / n^(2/3)) is the proton specific
    entropy (eV cm^2) and log_trel = log10(Tp / Texp) with Texp = (V / 258)^3.113 eV, so
    log10(Texp / Tp) = -log_trel; below zero the plasma is colder than expected for its speed,
    as in magnetic ejecta. Variant "b" also returns vbs_x_cold and newell_x_cold, the VBs and
    Newell coupling where log_trel < 0 and 0 elsewhere (the cut is fixed, not tuned). Every term
    is NaN where an input is missing or not positive.
    """
    if variant not in PLASMA_TYPE_VARIANTS:
        raise ValueError(f"plasma_type must be one of {PLASMA_TYPE_VARIANTS} or None")
    tp = (df["proton_temp"] / KELVIN_PER_EV).where(df["proton_temp"] > 0)
    n = df["proton_density"].where(df["proton_density"] > 0)
    v = df["flow_speed"].where(df["flow_speed"] > 0)
    out = pd.DataFrame(index=df.index)
    out["log_sp"] = np.log10(tp / n ** (2 / 3))
    out["log_trel"] = np.log10(tp / (v / TEXP_SPEED) ** TEXP_POWER)
    if variant == "b":
        cold = (out["log_trel"] < 0).astype("float64").where(out["log_trel"].notna())
        coupling = _coupling(df)
        out["vbs_x_cold"] = coupling["vbs"] * cold
        out["newell_x_cold"] = coupling["newell"] * cold
    return out


def relative_terms(x: pd.Series, window: int = RELATIVE_WINDOW, min_hours: int = RELATIVE_MIN_HOURS) -> pd.DataFrame:
    """Calibration invariant terms of a positive plasma series (issue 139), from hours t-window+1 .. t only.

    rel24 = log(x(t) / median(x(t-window+1) .. x(t))), NaN with fewer than `min_hours` observed
    hours in the window, and dlog1 = log(x(t) / x(t-1)). A constant factor on x (a monitor that
    reads 40% high) cancels in both. Values at or below zero count as missing.
    """
    x = x.where(x > 0)
    median = x.rolling(window, min_periods=min_hours).median()
    return pd.DataFrame({"rel24": np.log(x / median), "dlog1": np.log(x / x.shift(1))}, index=x.index)


def dipole_tilt(index: pd.DatetimeIndex) -> np.ndarray:
    """Dipole tilt angle psi in degrees at the middle of each hour of `index` (issue 165).

    psi is the angle between the Sun direction and the plane perpendicular to a centred dipole
    whose north geomagnetic pole sits at DIPOLE_POLE_LAT, DIPOLE_POLE_LON; it is positive when
    the northern dipole axis tips toward the Sun. The subsolar point comes from the day of year
    and UT only (Spencer 1971 declination and equation of time), so psi depends on nothing but
    the timestamp and is known in advance for any hour.
    """
    mid = index + pd.Timedelta(minutes=30)
    ut = mid.hour + mid.minute / 60.0
    gamma = 2 * np.pi / 365.0 * (mid.day_of_year - 1 + (ut - 12) / 24)
    decl = (0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma) - 0.006758 * np.cos(2 * gamma)
            + 0.000907 * np.sin(2 * gamma) - 0.002697 * np.cos(3 * gamma) + 0.00148 * np.sin(3 * gamma))
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
                    - 0.014615 * np.cos(2 * gamma) - 0.040849 * np.sin(2 * gamma))  # minutes
    sub_lon = np.radians(-15.0 * (ut - 12) - eot / 4.0)
    pole_lat, pole_lon = np.radians(DIPOLE_POLE_LAT), np.radians(DIPOLE_POLE_LON)
    sin_psi = (np.cos(decl) * np.cos(sub_lon) * np.cos(pole_lat) * np.cos(pole_lon)
               + np.cos(decl) * np.sin(sub_lon) * np.cos(pole_lat) * np.sin(pole_lon)
               + np.sin(decl) * np.sin(pole_lat))
    return np.degrees(np.arcsin(np.clip(np.asarray(sin_psi, dtype="float64"), -1, 1)))


def precondition_terms(df: pd.DataFrame) -> pd.DataFrame:
    """Previous day preconditioning of the magnetosphere (issue 186, Lavraud et al. 2006).

    Over the PRECONDITION_WINDOW hours that end PRECONDITION_GAP hours before t (t-29 .. t-6):
    north_frac24, the share of observed hours with bz_gsm > 0, density_mean24, the mean
    proton_density, and log_temp_mean24, the mean log10(proton_temp). north_frac24_now is the
    northward share over t-23 .. t. Missing hours are left out; a window with fewer than
    PRECONDITION_MIN_HOURS observed hours gives NaN. Trailing windows only: row t sees hours up to t.
    """
    bz = df["bz_gsm"]
    north = (bz > 0).astype("float64").where(bz.notna())
    log_temp = np.log10(df["proton_temp"].where(df["proton_temp"] > 0))
    window, gap, least = PRECONDITION_WINDOW, PRECONDITION_GAP, PRECONDITION_MIN_HOURS

    def before(x: pd.Series) -> pd.Series:
        return x.shift(gap).rolling(window, min_periods=least).mean()

    out = pd.DataFrame(index=df.index)
    out["north_frac24"] = before(north)
    out["density_mean24"] = before(df["proton_density"])
    out["log_temp_mean24"] = before(log_temp)
    out["north_frac24_now"] = north.rolling(window, min_periods=least).mean()
    return out


def dst_baseline_terms(dst: pd.Series) -> pd.DataFrame:
    """Slowly varying quiet level of Dst from trailing windows ending at t (issue 199).

    dst_q75_27d and dst_q75_60d are the DST_BASELINE_QUANTILE of Dst over the last
    DST_BASELINE_SHORT and DST_BASELINE_LONG hours (t included), dst_med27d the median over the
    short window, and dst_above_quiet = Dst(t) - dst_q75_27d. Missing hours are left out; a
    window with fewer than half its hours observed gives NaN. `dst` must be on a regular hourly
    index; only hours up to t enter row t.
    """
    out = pd.DataFrame(index=dst.index)
    for name, window in (("dst_q75_27d", DST_BASELINE_SHORT), ("dst_q75_60d", DST_BASELINE_LONG)):
        out[name] = dst.rolling(window, min_periods=window // 2).quantile(DST_BASELINE_QUANTILE)
    out["dst_med27d"] = dst.rolling(DST_BASELINE_SHORT, min_periods=DST_BASELINE_SHORT // 2).median()
    out["dst_above_quiet"] = dst - out["dst_q75_27d"]
    return out


def decaying_memory(x: pd.Series, tau: float) -> pd.Series:
    """Causal exponentially weighted mean of `x` with e-folding time `tau` hours.

    m(t) = a * x(t) + (1 - a) * m(t-1) with a = 1 - exp(-1/tau), so it uses hour t and earlier
    only. Missing hours keep the last value and the weights of older hours decay through the gap.
    """
    return x.ewm(alpha=1 - np.exp(-1 / tau), adjust=False).mean()
# O'Brien and McPherron (2000) ring current model, Burton form dDst*/dt = Q - Dst*/tau.
OM_PRESSURE = 7.26  # nT / sqrt(nPa)
OM_QUIET = 11.0  # nT
OM_VBS_THRESHOLD = 0.49  # mV/m
OM_INJECTION = -4.4  # nT/h per mV/m


def _ring_current(df: pd.DataFrame) -> pd.DataFrame:
    """O'Brien and McPherron (2000) terms at hour t, from Dst, VBs and pressure at t (and P at t-1).

    dst_star is the pressure corrected Dst, q_om the injection, tau_om the decay time in hours,
    om_step the predicted Dst* change over the next hour and dpress the pressure correction
    change over the last hour. Missing pressure or VBs gives NaN, like the other drivers.
    """
    vbs = _coupling(df)["vbs"]
    sqrt_p = np.sqrt(df["flow_pressure"])
    out = pd.DataFrame(index=df.index)
    out["dst_star"] = df["dst"] - OM_PRESSURE * sqrt_p + OM_QUIET
    out["q_om"] = OM_INJECTION * (vbs - OM_VBS_THRESHOLD).clip(lower=0)
    out["tau_om"] = 2.40 * np.exp(9.74 / (4.69 + vbs))
    out["om_step"] = out["q_om"] - out["dst_star"] / out["tau_om"]
    out["dpress"] = OM_PRESSURE * (sqrt_p - sqrt_p.shift(1))
    return out


def build_features(
    df: pd.DataFrame, use_solar_wind: bool = True, require_target: bool = True, horizon: int = HORIZON,
    memory: tuple[float, ...] = (),
    ring_current: bool = False, n_lags: int = N_LAGS, gap_age: bool = False,
    dst_skip: int = 0, newest_dst_error: pd.Series | None = None, newest_flag: float | None = None,
    boynton: str | None = None, bz_spread: str | None = None, timing_robust: str | None = None,
    symh: pd.DataFrame | None = None, monitor_position: pd.DataFrame | None = None,
    hp30: pd.DataFrame | None = None, revision: pd.DataFrame | None = None, tilt: str | None = None,
    precondition: bool = False, dst_trend: str = "t", dst_baseline: bool = False,
    sw_end: pd.DataFrame | None = None, relative_plasma: str | None = None,
    plasma_type: str | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) where y is Dst at t+horizon and X only looks backwards from t.

    X does not depend on the horizon; only the target moves.

    With use_solar_wind=False only the Dst history and calendar terms are kept,
    which shows how much of the skill actually comes from the solar wind.
    With require_target=False the newest hours, whose target is not known yet, are kept.
    `memory` lists time constants (hours) of decaying means of VBs and the Newell function
    (see MEMORY_TAUS); empty, the default, adds none. They are computed on the full hourly
    index before any row is dropped.
    With ring_current=True the O'Brien and McPherron (2000) terms are added (needs the solar wind).
    n_lags sets how many hours of history (lag 0 .. n_lags-1) the lag columns cover; the
    default N_LAGS is what the production models and the live forecast use.
    With gap_age=True imf_age and plasma_age are added: hours since bz_gsm and flow_speed were
    last observed at or before t, capped at AGE_CAP (needs the solar wind).
    dst_skip=S (issue 30) builds every Dst feature from Dst shifted by S hours, so the Dst
    history of row t ends at t-S: dst_lag0 is Dst(t-S), and persistence and the learned change
    start from that hour. Solar wind features and the target stay where they are. The default
    0 is the production layout. Not available together with ring_current.
    newest_dst_error (issue 30) is an error in nT, indexed like df, added to Dst(t) as seen
    from row t only: dst_lag0, both differences and the 24 hour minimum and mean of row t see
    the erroneous newest hour, while the older lags, the same hour seen from later rows and
    the target stay clean. It imitates a quick-look value that is not settled when the
    forecast is issued. None, the default, adds nothing.
    newest_flag (issue 49) adds the constant column dst_newest_unsettled with this value: 0
    on clean rows, the error level on rows built with newest_dst_error, so the model can be
    told whether the newest Dst hour is settled. It is known at issue time and depends on no
    data. None, the default, adds no column.
    revision (issue 158) is a frame indexed by hour with the columns of
    oculstorm.anchor.revision_inputs (dst_prev_revision, and dst_revision_mean with variant
    "both"), built from the revisions of hours t-1 and earlier; they are added as they are and
    hours the frame does not cover get 0 (clean, settled rows). None, the default, adds nothing.
    boynton (issue 66) adds the Boynton et al. (2011) coupling function with lags 0 .. n_lags-1
    and 3 and 12 hour means, like newell: "a" is p^(1/2) V^(4/3) BT sin^6(theta/2) with p the
    flow pressure, "b" leaves out p^(1/2). None, the default, adds nothing (needs the solar wind).
    bz_spread (issue 95) adds the expected rectified southward field of bz_spread_terms with
    the within hour spread from sigma_bz ("bz") or sigma_b / sqrt(3) ("b"): bz_spread, bs_exp
    and vbs_exp with lags 0 .. n_lags-1, and 3 and 12 hour means of bs_exp and vbs_exp, like
    vbs. None, the default, adds nothing (needs the solar wind).
    timing_robust (issue 51) adds windowed extremes of VBs, Newell and Bz that end at t, so a
    structure that arrives an hour early or late gives the same value: {name}_max2 and _min2
    over t-1 .. t, _max3 and _min3 over t-2 .. t and _mean2 over t-1 .. t (trailing windows,
    min_periods=1, never centred). "add" keeps every other column, "replace" also drops the
    {name}_lag0 of those three drivers. None, the default, adds nothing (needs the solar wind).
    symh (issue 120) is a frame indexed by hour with the columns symh_end and symh_slope30 of
    oculstorm.symh.end_of_hour_features, built from the minutes of hour t only; both are added
    at lag 0, and hours the frame does not cover get NaN. None, the default, adds nothing.
    monitor_position (issue 135) is a frame indexed by hour with the columns sc_x and sc_rperp of
    oculstorm.monitor_position.hourly_position, the upstream and off Sun-Earth line distance of
    the L1 monitor from the records of hour t only; both are added at lag 0 and are NaN where
    bz_gsm of hour t is missing, like the other solar wind inputs. None, the default, adds
    nothing (needs the solar wind).
    hp30 (issue 136) is a frame indexed by hour with the columns hp30_last, hp30_max3 and
    hp30_mean6 of oculstorm.hp30.hourly_features, built from GFZ Hp30 half hours that start at or
    before t:00 only; all three are added as they are, and hours the frame does not cover get
    NaN. None, the default, adds nothing.
    tilt (issue 165) adds the dipole tilt angle of dipole_tilt in degrees: "a" adds tilt_t (hour
    t), tilt_t1 (hour t+1, known in advance because it depends on the clock only, whatever the
    horizon) and abs_tilt_t; "b" also adds newell_x_costilt = newell_lag0 * cos(psi_t) and
    pressure_x_abstilt = sqrt_pressure_lag0 * |psi_t| (needs the solar wind). None, the default,
    adds nothing.
    With precondition=True (issue 186) the four columns of precondition_terms are added: the
    northward IMF share and the mean proton density and log temperature over hours t-29 .. t-6,
    and the northward share over t-23 .. t (needs the solar wind). False, the default, adds nothing.
    dst_trend (issue 196) sets the Dst trend columns: "t", the default, is the production layout
    dst_diff1 = Dst(t) - Dst(t-1) and dst_diff3 = Dst(t) - Dst(t-3); "settled" ends both at the last
    settled hour, dst_diff1 = Dst(t-1) - Dst(t-2) and dst_diff3 = Dst(t-1) - Dst(t-4), under the same
    names; "none" leaves both out. With newest_dst_error only the "t" layout carries the error in
    its differences, since the other two never read Dst(t).
    With dst_baseline=True (issue 199) the four columns of dst_baseline_terms are added: the 75th
    percentile of Dst over the last 27 and 60 days, the 27 day median and Dst(t) minus the 27 day
    quiet level, from the Dst history of the rows (after dst_skip). Not available together with
    newest_dst_error. False, the default, adds nothing.
    sw_end (issue 190) is a frame indexed by hour with the columns of oculstorm.sw_end.FEATURES
    (bz_end, vbs_end, newell_end, pressure_end, bz_slope30, vbs_slope30), built from the 5 minute
    records of hour t only; all six are added at lag 0, and hours the frame does not cover get
    NaN. None, the default, adds nothing (needs the solar wind).
    relative_plasma (issue 139) adds, for each of RELATIVE_PLASMA, {name}_rel24 with lags
    0 .. n_lags-1 and {name}_dlog1 at lag 0 (relative_terms: log ratio to the trailing 24 hour
    median and the 1 hour log change), which do not move when a monitor reads a constant factor
    too high or too low. "replace" also drops the {name}_lag columns of those four (variant A),
    "add" keeps them (variant B). Not available with ring_current or boynton "a", which use the
    pressure level. None, the default, adds nothing (needs the solar wind).
    plasma_type (issue 178) adds the terms of plasma_type_terms: log_sp and log_trel with lags
    0 .. n_lags-1 and trailing 6 and 24 hour means (hours t-5 .. t and t-23 .. t), and with "b"
    also vbs_x_cold and newell_x_cold at lag 0. None, the default, adds nothing (needs the
    solar wind).
    """
    if dst_baseline and newest_dst_error is not None:
        raise ValueError("dst_baseline cannot be combined with newest_dst_error")
    if dst_trend not in DST_TREND_VARIANTS:
        raise ValueError(f"dst_trend must be one of {DST_TREND_VARIANTS}")
    if precondition and not use_solar_wind:
        raise ValueError("precondition needs the solar wind")
    if tilt is not None and tilt not in TILT_VARIANTS:
        raise ValueError(f"tilt must be one of {TILT_VARIANTS} or None")
    if tilt == "b" and not use_solar_wind:
        raise ValueError("tilt 'b' needs the solar wind")
    if relative_plasma is not None and relative_plasma not in RELATIVE_VARIANTS:
        raise ValueError(f"relative_plasma must be one of {RELATIVE_VARIANTS} or None")
    if relative_plasma is not None and (ring_current or boynton == "a"):
        raise ValueError("relative_plasma cannot be combined with ring_current or boynton 'a'; they use the pressure level")
    if plasma_type is not None and plasma_type not in PLASMA_TYPE_VARIANTS:
        raise ValueError(f"plasma_type must be one of {PLASMA_TYPE_VARIANTS} or None")
    if bz_spread is not None and bz_spread not in BZ_SPREAD_VARIANTS:
        raise ValueError(f"bz_spread must be one of {BZ_SPREAD_VARIANTS} or None")
    if boynton is not None and boynton not in BOYNTON_VARIANTS:
        raise ValueError(f"boynton must be one of {BOYNTON_VARIANTS} or None")
    if n_lags < 1:
        raise ValueError("n_lags must be at least 1")
    if dst_skip < 0:
        raise ValueError("dst_skip must be 0 or more")
    if ring_current and (dst_skip or newest_dst_error is not None):
        raise ValueError("ring_current cannot be combined with dst_skip or newest_dst_error")
    if dst_skip and newest_dst_error is not None:
        raise ValueError("dst_skip and newest_dst_error cannot be combined")
    if sw_end is not None and not use_solar_wind:
        raise ValueError("sw_end needs the solar wind")
    if monitor_position is not None and not use_solar_wind:
        raise ValueError("monitor_position needs the solar wind")
    if timing_robust is not None and timing_robust not in TIMING_VARIANTS:
        raise ValueError(f"timing_robust must be one of {TIMING_VARIANTS} or None")
    cols: dict[str, pd.Series] = {}
    target_source = df["dst"]
    dst = target_source.shift(dst_skip) if dst_skip else target_source

    for lag in range(n_lags):
        cols[f"dst_lag{lag}"] = dst.shift(lag)
    if dst_trend == "t":
        cols["dst_diff1"] = dst - dst.shift(1)
        cols["dst_diff3"] = dst - dst.shift(3)
    elif dst_trend == "settled":
        cols["dst_diff1"] = dst.shift(1) - dst.shift(2)
        cols["dst_diff3"] = dst.shift(1) - dst.shift(4)
    cols["dst_min24"] = dst.rolling(24, min_periods=1).min()
    cols["dst_mean24"] = dst.rolling(24, min_periods=1).mean()
    if dst_baseline:
        for name, values in dst_baseline_terms(dst).items():
            cols[name] = values
    if newest_dst_error is not None:
        error = newest_dst_error.reindex(df.index).astype("float64")
        if error.isna().any():
            raise ValueError("newest_dst_error must cover every hour of the table")
        for name in ["dst_lag0"] + (["dst_diff1", "dst_diff3"] if dst_trend == "t" else []):
            cols[name] = cols[name] + error
        # The window of row t is the clean hours t-23 .. t-1 and the erroneous hour t.
        cols["dst_min24"] = np.fmin(dst + error, dst.shift(1).rolling(23, min_periods=1).min())
        cols["dst_mean24"] = cols["dst_mean24"] + error / dst.rolling(24, min_periods=1).count()
    if symh is not None:
        for name in ("symh_end", "symh_slope30"):
            cols[name] = symh[name].reindex(df.index).astype("float64")
    if sw_end is not None:
        for name in SW_END_FEATURES:
            cols[name] = sw_end[name].reindex(df.index).astype("float64")
    if hp30 is not None:
        for name in ("hp30_last", "hp30_max3", "hp30_mean6"):
            cols[name] = hp30[name].reindex(df.index).astype("float64")
    if newest_flag is not None:
        cols["dst_newest_unsettled"] = pd.Series(float(newest_flag), index=df.index)
    if revision is not None:
        for name in revision.columns:
            cols[name] = revision[name].reindex(df.index).astype("float64").fillna(0.0)

    if use_solar_wind:
        drivers = pd.concat([df[SOLAR_WIND], _coupling(df, boynton)]
                            + ([bz_spread_terms(df, bz_spread)] if bz_spread else []), axis=1)
        for name in drivers:
            for lag in range(n_lags):
                cols[f"{name}_lag{lag}"] = drivers[name].shift(lag)
        means = ["vbs", "newell", "bz_gsm", "flow_speed"] + (["boynton"] if boynton else [])
        for name in means + (["bs_exp", "vbs_exp"] if bz_spread else []):
            for window in (3, 12):
                cols[f"{name}_mean{window}"] = drivers[name].rolling(window, min_periods=1).mean()
        for name in MEMORY_DRIVERS:
            for tau in memory:
                cols[f"{name}_ewm{tau:g}"] = decaying_memory(drivers[name], tau)
        if timing_robust is not None:
            for name in TIMING_DRIVERS:
                for window in (2, 3):
                    rolling = drivers[name].rolling(window, min_periods=1)
                    cols[f"{name}_max{window}"] = rolling.max()
                    cols[f"{name}_min{window}"] = rolling.min()
                cols[f"{name}_mean2"] = drivers[name].rolling(2, min_periods=1).mean()
                if timing_robust == "replace":
                    del cols[f"{name}_lag0"]
        if plasma_type is not None:
            ptype = plasma_type_terms(df, plasma_type)
            for name in ("log_sp", "log_trel"):
                for lag in range(n_lags):
                    cols[f"{name}_lag{lag}"] = ptype[name].shift(lag)
                for window in (6, 24):
                    cols[f"{name}_mean{window}"] = ptype[name].rolling(window, min_periods=1).mean()
            for name in ("vbs_x_cold", "newell_x_cold"):
                if name in ptype:
                    cols[name] = ptype[name]
        if relative_plasma is not None:
            for name in RELATIVE_PLASMA:
                terms = relative_terms(drivers[name])
                for lag in range(n_lags):
                    cols[f"{name}_rel24_lag{lag}"] = terms["rel24"].shift(lag)
                cols[f"{name}_dlog1"] = terms["dlog1"]
                if relative_plasma == "replace":
                    for lag in range(n_lags):
                        del cols[f"{name}_lag{lag}"]
        if precondition:
            for name, values in precondition_terms(df).items():
                cols[name] = values
        cols["f107"] = df["f107"]
        if monitor_position is not None:
            observed = df["bz_gsm"].notna()
            for name in ("sc_x", "sc_rperp"):
                cols[name] = monitor_position[name].reindex(df.index).astype("float64").where(observed)
        if gap_age:
            for name, column in AGE_SOURCES.items():
                cols[name] = observation_age(df[column].notna())
        if ring_current:
            om = _ring_current(df)
            for name in ["dst_star", "om_step"]:
                for lag in range(n_lags):
                    cols[f"{name}_lag{lag}"] = om[name].shift(lag)
            for name in ["q_om", "tau_om", "dpress"]:
                cols[name] = om[name]

    # Dst has a diurnal and a semiannual (Russell-McPherron) modulation.
    hour = df.index.hour + 0.0
    doy = df.index.day_of_year + 0.0
    cols["hour_sin"] = pd.Series(np.sin(2 * np.pi * hour / 24), index=df.index)
    cols["hour_cos"] = pd.Series(np.cos(2 * np.pi * hour / 24), index=df.index)
    cols["doy_sin"] = pd.Series(np.sin(2 * np.pi * doy / 365.25), index=df.index)
    cols["doy_cos"] = pd.Series(np.cos(2 * np.pi * doy / 365.25), index=df.index)

    if tilt is not None:
        psi = pd.Series(dipole_tilt(df.index), index=df.index)
        cols["tilt_t"] = psi
        cols["tilt_t1"] = pd.Series(dipole_tilt(df.index + pd.Timedelta(hours=1)), index=df.index)
        cols["abs_tilt_t"] = psi.abs()
        if tilt == "b":
            cols["newell_x_costilt"] = drivers["newell"] * np.cos(np.radians(psi))
            cols["pressure_x_abstilt"] = drivers["sqrt_pressure"] * psi.abs()

    X = pd.DataFrame(cols).astype("float32")
    y = target_source.shift(-horizon).rename("dst_target")

    keep = X["dst_lag0"].notna()
    if require_target:
        keep &= y.notna()
    return X[keep], y[keep]
