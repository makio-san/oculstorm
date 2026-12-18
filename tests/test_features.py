"""Guards against look-ahead leakage in the feature pipeline."""
import math

import numpy as np
import pandas as pd

from oculstorm.data import load_hourly
import pytest

from oculstorm.features import (
    BZ_SPREAD_VARIANTS, HORIZONS, MEMORY_TAUS, N_LAGS, PLASMA_TYPE_VARIANTS, RELATIVE_PLASMA, RELATIVE_VARIANTS,
    TILT_VARIANTS, TIMING_DRIVERS, TIMING_VARIANTS, build_features, DST_BASELINE_COLUMNS, bz_spread_terms,
    decaying_memory, dipole_tilt, dst_baseline_terms, plasma_type_terms, precondition_terms, relative_terms,
)

CUT = pd.Timestamp("2024-05-10 12:00")

# The leakage tests overwrite future hours with -1234, a negative flow pressure, so
# sqrt_pressure warns there. The NaN it gives is still a change the tests can see.
NEGATIVE_PRESSURE = pytest.mark.filterwarnings("ignore:invalid value encountered in sqrt:RuntimeWarning")


@pytest.mark.requires_data
@NEGATIVE_PRESSURE
def test_features_do_not_depend_on_the_future():
    df = load_hourly("2024-01-01")
    X, _ = build_features(df)

    corrupted = df.copy()
    floats = corrupted.select_dtypes("float").columns
    corrupted.loc[corrupted.index > CUT, floats] = -1234.0
    X_corrupted, _ = build_features(corrupted)

    past = X[X.index <= CUT]
    assert past.equals(X_corrupted.loc[past.index])
    assert not X[X.index > CUT].head(50).equals(X_corrupted[X_corrupted.index > CUT].head(50))


@pytest.mark.requires_data
@pytest.mark.parametrize("horizon", HORIZONS)
def test_target_is_dst_one_horizon_ahead(horizon):
    df = load_hourly("2024-01-01")
    X, y = build_features(df, horizon=horizon)
    expected = df["dst"].shift(-horizon).loc[y.index]
    assert (y == expected).all()
    assert y.index.max() == df.index.max() - pd.Timedelta(hours=horizon)
    # The inputs are the same whatever the lead time; only the target moves.
    X1, _ = build_features(df, horizon=1)
    assert X.equals(X1.loc[X.index])


@pytest.mark.requires_data
@NEGATIVE_PRESSURE
def test_ring_current_features_do_not_depend_on_the_future():
    df = load_hourly("2024-01-01")
    X, _ = build_features(df, ring_current=True)
    assert {"dst_star_lag0", "om_step_lag5", "q_om", "tau_om", "dpress"} <= set(X.columns)

    corrupted = df.copy()
    floats = corrupted.select_dtypes("float").columns
    corrupted.loc[corrupted.index > CUT, floats] = -1234.0
    X_corrupted, _ = build_features(corrupted, ring_current=True)

    past = X[X.index <= CUT]
    assert past.equals(X_corrupted.loc[past.index])


@pytest.mark.requires_data
def test_ring_current_is_off_by_default_and_matches_the_published_formulas():
    df = load_hourly("2024-01-01")
    X, _ = build_features(df)
    X_om, _ = build_features(df, ring_current=True)
    assert not any(c.startswith(("dst_star", "om_step")) for c in X.columns)
    assert X.equals(X_om[X.columns])

    t = CUT
    p, dst = df.loc[t, "flow_pressure"], df.loc[t, "dst"]
    vbs = df.loc[t, "flow_speed"] * max(-df.loc[t, "bz_gsm"], 0) * 1e-3
    dst_star = dst - 7.26 * np.sqrt(p) + 11
    q = -4.4 * max(vbs - 0.49, 0)
    tau = 2.40 * np.exp(9.74 / (4.69 + vbs))
    prev_p = df.loc[t - pd.Timedelta(hours=1), "flow_pressure"]
    row = X_om.loc[t]
    assert row["dst_star_lag0"] == pytest.approx(dst_star, rel=1e-5)
    assert row["q_om"] == pytest.approx(q, rel=1e-5, abs=1e-6)
    assert row["tau_om"] == pytest.approx(tau, rel=1e-5)
    assert row["om_step_lag0"] == pytest.approx(q - dst_star / tau, rel=1e-5, abs=1e-5)
    assert row["dpress"] == pytest.approx(7.26 * (np.sqrt(p) - np.sqrt(prev_p)), rel=1e-4, abs=1e-5)
    assert row["om_step_lag1"] == X_om.loc[t - pd.Timedelta(hours=1), "om_step_lag0"]


@pytest.mark.requires_data
@NEGATIVE_PRESSURE
def test_n_lags_default_is_unchanged_and_longer_history_does_not_look_ahead():
    df = load_hourly("2024-01-01")
    X, _ = build_features(df)
    assert X.equals(build_features(df, n_lags=N_LAGS)[0])

    X10, _ = build_features(df, n_lags=10)
    assert {"dst_lag9", "bz_gsm_lag9", "newell_lag9"} <= set(X10.columns)
    assert "dst_lag10" not in X10.columns
    # Rows are the same (dst_lag0 decides them); the extra lags only add columns.
    assert X.equals(X10[X.columns])
    lagged = df["bz_gsm"].shift(9).astype("float32").loc[X10.index]
    assert X10["bz_gsm_lag9"].equals(lagged.rename("bz_gsm_lag9"))

    corrupted = df.copy()
    floats = corrupted.select_dtypes("float").columns
    corrupted.loc[corrupted.index > CUT, floats] = -1234.0
    X10_corrupted, _ = build_features(corrupted, n_lags=10)
    past = X10[X10.index <= CUT]
    assert past.equals(X10_corrupted.loc[past.index])

    with pytest.raises(ValueError):
        build_features(df, n_lags=0)


@pytest.mark.requires_data
@NEGATIVE_PRESSURE
def test_driver_memory_does_not_depend_on_the_future():
    df = load_hourly("2024-01-01")
    X, _ = build_features(df, memory=MEMORY_TAUS)
    memory_cols = [c for c in X if "_ewm" in c]
    assert len(memory_cols) == 2 * len(MEMORY_TAUS)

    corrupted = df.copy()
    floats = corrupted.select_dtypes("float").columns
    corrupted.loc[corrupted.index > CUT, floats] = -1234.0
    X_corrupted, _ = build_features(corrupted, memory=MEMORY_TAUS)

    past = X[X.index <= CUT]
    assert past.equals(X_corrupted.loc[past.index])
    future = X.index[X.index > CUT][:50]
    assert not X.loc[future, memory_cols].equals(X_corrupted.loc[future, memory_cols])
    # Off by default: the baseline columns are unchanged by the option.
    X_default, _ = build_features(df)
    assert X_default.equals(X[X_default.columns])
    assert not any("_ewm" in c for c in X_default)


def test_decaying_memory_is_a_causal_exponential_filter():
    index = pd.date_range("2020-01-01", periods=48, freq="h")
    x = pd.Series(0.0, index=index)
    x.iloc[10] = 1.0
    m = decaying_memory(x, 8)
    a = 1 - np.exp(-1 / 8)
    assert (m.iloc[:10] == 0).all()
    assert np.allclose(m.iloc[10:].to_numpy(), a * (1 - a) ** np.arange(38))


@pytest.mark.requires_data
@pytest.mark.parametrize("future", [-1234.0, np.nan])
@NEGATIVE_PRESSURE
def test_gap_age_features_do_not_depend_on_the_future(future):
    """imf_age and plasma_age count backwards from t: a corrupted or missing future changes nothing."""
    df = load_hourly("2024-01-01")
    X, _ = build_features(df, gap_age=True)
    assert {"imf_age", "plasma_age"} <= set(X.columns)

    corrupted = df.copy()
    floats = corrupted.select_dtypes("float").columns.drop("dst")
    corrupted.loc[corrupted.index > CUT, floats] = future
    X_corrupted, _ = build_features(corrupted, gap_age=True)

    past = X[X.index <= CUT]
    assert past.equals(X_corrupted.loc[past.index])


@pytest.mark.requires_data
def test_gap_age_is_off_by_default():
    df = load_hourly("2024-01-01")
    X, _ = build_features(df)
    X_age, _ = build_features(df, gap_age=True)
    assert "imf_age" not in X.columns and "plasma_age" not in X.columns
    assert X.equals(X_age[X.columns])


@pytest.mark.requires_data
@pytest.mark.parametrize("variant", ["a", "b"])
@NEGATIVE_PRESSURE
def test_boynton_features_do_not_depend_on_the_future(variant):
    """Issue 66: the Boynton coupling, its lags and its 3 and 12 hour means look backwards from t only."""
    df = load_hourly("2024-01-01")
    X, _ = build_features(df, boynton=variant)
    new = [c for c in X if c.startswith("boynton")]
    assert set(new) == {f"boynton_lag{lag}" for lag in range(N_LAGS)} | {"boynton_mean3", "boynton_mean12"}

    corrupted = df.copy()
    floats = corrupted.select_dtypes("float").columns
    corrupted.loc[corrupted.index > CUT, floats] = -1234.0
    X_corrupted, _ = build_features(corrupted, boynton=variant)

    past = X[X.index <= CUT]
    assert past.equals(X_corrupted.loc[past.index])
    future = X.index[X.index > CUT][:50]
    assert not X.loc[future, new].equals(X_corrupted.loc[future, new])


@pytest.mark.requires_data
def test_boynton_is_off_by_default_and_matches_the_published_formula():
    df = load_hourly("2024-01-01")
    X, _ = build_features(df)
    X_a, _ = build_features(df, boynton="a")
    X_b, _ = build_features(df, boynton="b")
    assert not any(c.startswith("boynton") for c in X.columns)
    assert X.equals(X_a[X.columns]) and X.equals(X_b[X.columns])

    t = CUT
    v, by, bz, p = (df.loc[t, c] for c in ["flow_speed", "by_gsm", "bz_gsm", "flow_pressure"])
    theta = np.arctan2(by, bz)
    b = v ** (4 / 3) * np.hypot(by, bz) * abs(np.sin(theta / 2)) ** 6 * 1e-4
    assert X_b.loc[t, "boynton_lag0"] == pytest.approx(b, rel=1e-5, abs=1e-6)
    assert X_a.loc[t, "boynton_lag0"] == pytest.approx(np.sqrt(p) * b, rel=1e-5, abs=1e-6)
    assert X_a.loc[t, "boynton_lag1"] == X_a.loc[t - pd.Timedelta(hours=1), "boynton_lag0"]
    hours = pd.date_range(end=t, periods=3, freq="h")
    expected = (np.sqrt(df.loc[hours, "flow_pressure"]) * df.loc[hours, "flow_speed"] ** (4 / 3)
                * np.hypot(df.loc[hours, "by_gsm"], df.loc[hours, "bz_gsm"])
                * np.abs(np.sin(np.arctan2(df.loc[hours, "by_gsm"], df.loc[hours, "bz_gsm"]) / 2)) ** 6 * 1e-4).mean()
    assert X_a.loc[t, "boynton_mean3"] == pytest.approx(expected, rel=1e-4, abs=1e-6)
    with pytest.raises(ValueError):
        build_features(df, boynton="c")


@pytest.mark.requires_data
@pytest.mark.parametrize("variant", BZ_SPREAD_VARIANTS)
@NEGATIVE_PRESSURE
def test_bz_spread_features_do_not_depend_on_the_future(variant):
    """Issue 95: the expected rectified field, its lags and its means look backwards from t only."""
    df = load_hourly("2024-01-01")
    X, _ = build_features(df, bz_spread=variant)
    new = [c for c in X if c.startswith(("bz_spread", "bs_exp", "vbs_exp"))]
    expected = {f"{name}_lag{lag}" for name in ("bz_spread", "bs_exp", "vbs_exp") for lag in range(N_LAGS)}
    assert set(new) == expected | {f"{name}_mean{w}" for name in ("bs_exp", "vbs_exp") for w in (3, 12)}

    corrupted = df.copy()
    floats = corrupted.select_dtypes("float").columns
    corrupted.loc[corrupted.index > CUT, floats] = -1234.0
    X_corrupted, _ = build_features(corrupted, bz_spread=variant)

    past = X[X.index <= CUT]
    assert past.equals(X_corrupted.loc[past.index])
    future = X.index[X.index > CUT][:50]
    assert not X.loc[future, new].equals(X_corrupted.loc[future, new])


@pytest.mark.requires_data
def test_bz_spread_is_off_by_default():
    df = load_hourly("2024-01-01")
    X, _ = build_features(df)
    assert not any(c.startswith(("bz_spread", "bs_exp", "vbs_exp")) for c in X.columns)
    for variant in BZ_SPREAD_VARIANTS:
        X_s, _ = build_features(df, bz_spread=variant)
        assert X.equals(X_s[X.columns])
    with pytest.raises(ValueError):
        build_features(df, bz_spread="z")


def test_bz_spread_terms_match_the_rectified_normal_mean():
    """E[max(-Bz, 0)] for Bz ~ N(m, s), the floor, the missing spread fallback and variant b."""
    index = pd.date_range("2018-01-01", periods=5, freq="h")
    df = pd.DataFrame({
        "bz_gsm": [0.0, -5.0, 5.0, -3.0, -4.0],
        "sigma_bz": [2.0, 0.0, 1.0, np.nan, 3.0],
        "sigma_b": [2.0 * np.sqrt(3), 0.0, np.sqrt(3), np.nan, 3.0 * np.sqrt(3)],
        "flow_speed": [400.0, 500.0, 600.0, 700.0, 800.0],
    }, index=index)
    out = bz_spread_terms(df)
    bs = out["bs_exp"].to_numpy()
    assert bs[0] == pytest.approx(2.0 / np.sqrt(2 * np.pi))  # m = 0: s * phi(0)
    assert bs[1] == pytest.approx(5.0)  # floored spread, strongly southward: plain max(-m, 0)
    m, s = 5.0, 1.0  # northward mean, some southward excursions
    phi = np.exp(-0.5 * (m / s) ** 2) / np.sqrt(2 * np.pi)
    cdf = 0.5 * (1 + math.erf(-m / s / np.sqrt(2)))
    assert bs[2] == pytest.approx(s * phi - m * cdf) and 0 < bs[2] < 1e-5
    assert bs[3] == pytest.approx(3.0)  # missing spread: plain max(-m, 0)
    assert bs[4] > 4.0  # the spread adds to the rectified mean
    assert out["vbs_exp"].to_numpy() == pytest.approx(df["flow_speed"].to_numpy() * bs * 1e-3)
    assert out["bz_spread"].iloc[1] == 0.0
    pd.testing.assert_frame_equal(bz_spread_terms(df, "b"), out, check_exact=False, rtol=1e-12)
    with pytest.raises(ValueError):
        bz_spread_terms(df, "z")


TIMING_SUFFIXES = ("max2", "min2", "max3", "min3", "mean2")


@pytest.mark.requires_data
@pytest.mark.parametrize("variant", TIMING_VARIANTS)
@NEGATIVE_PRESSURE
def test_timing_robust_windows_do_not_depend_on_the_future(variant):
    df = load_hourly("2024-01-01")
    X, _ = build_features(df, timing_robust=variant)
    window_cols = [f"{name}_{s}" for name in TIMING_DRIVERS for s in TIMING_SUFFIXES]
    assert set(window_cols) <= set(X.columns)

    # Every hour after CUT is corrupted, so a window that reached past t would change rows <= CUT.
    corrupted = df.copy()
    floats = corrupted.select_dtypes("float").columns
    corrupted.loc[corrupted.index > CUT, floats] = -1234.0
    X_corrupted, _ = build_features(corrupted, timing_robust=variant)
    past = X[X.index <= CUT]
    assert past.equals(X_corrupted.loc[past.index])
    future = X.index[X.index > CUT][:50]
    assert not X.loc[future, window_cols].equals(X_corrupted.loc[future, window_cols])

    # Corrupting only hour CUT + 1 leaves row CUT unchanged and changes row CUT + 1.
    one = df.copy()
    one.loc[CUT + pd.Timedelta(hours=1), floats] = -1234.0
    X_one, _ = build_features(one, timing_robust=variant)
    assert X.loc[:CUT].equals(X_one.loc[:CUT])
    assert not X.loc[[CUT + pd.Timedelta(hours=1)], window_cols].equals(X_one.loc[[CUT + pd.Timedelta(hours=1)], window_cols])


@pytest.mark.requires_data
def test_timing_robust_is_off_by_default_and_uses_trailing_windows():
    df = load_hourly("2024-01-01")
    X, _ = build_features(df)
    assert not any(c.endswith(TIMING_SUFFIXES) for c in X.columns)
    X_add, _ = build_features(df, timing_robust="add")
    assert X.equals(X_add[X.columns])
    X_rep, _ = build_features(df, timing_robust="replace")
    dropped = {f"{name}_lag0" for name in TIMING_DRIVERS}
    assert set(X_add.columns) - set(X_rep.columns) == dropped
    assert X_add.drop(columns=sorted(dropped)).equals(X_rep)

    rows = X_add.loc[CUT - pd.Timedelta(hours=48):CUT]
    for name in TIMING_DRIVERS:
        lags = rows[[f"{name}_lag{k}" for k in range(3)]].astype("float64")
        assert np.allclose(rows[f"{name}_max2"], lags.iloc[:, :2].max(axis=1), rtol=1e-6, equal_nan=True)
        assert np.allclose(rows[f"{name}_min2"], lags.iloc[:, :2].min(axis=1), rtol=1e-6, equal_nan=True)
        assert np.allclose(rows[f"{name}_max3"], lags.max(axis=1), rtol=1e-6, equal_nan=True)
        assert np.allclose(rows[f"{name}_min3"], lags.min(axis=1), rtol=1e-6, equal_nan=True)
        assert np.allclose(rows[f"{name}_mean2"], lags.iloc[:, :2].mean(axis=1), rtol=1e-5, atol=1e-6, equal_nan=True)

    with pytest.raises(ValueError):
        build_features(df, timing_robust="centred")


def _synthetic_wind(hours: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2018-01-01", periods=hours, freq="h")
    speed = 400 + 50 * rng.standard_normal(hours)
    density = np.exp(1.5 + 0.4 * rng.standard_normal(hours))
    df = pd.DataFrame({
        "dst": -10 + 5 * rng.standard_normal(hours), "f107": 80.0,
        "bz_gsm": rng.standard_normal(hours), "by_gsm": rng.standard_normal(hours), "b_mag_avg": 5 + rng.random(hours),
        "flow_speed": speed, "proton_density": density, "flow_pressure": 2e-6 * density * speed**2,
        "electric_field": rng.standard_normal(hours), "proton_temp": np.exp(11 + 0.5 * rng.standard_normal(hours)),
    }, index=index)
    df.iloc[30:34, df.columns.get_loc("proton_density")] = np.nan
    return df


@pytest.mark.parametrize("variant", RELATIVE_VARIANTS)
def test_relative_plasma_does_not_depend_on_the_future(variant):
    df = _synthetic_wind()
    X, _ = build_features(df, relative_plasma=variant)
    rel_cols = [c for c in X.columns if "_rel24_" in c or c.endswith("_dlog1")]
    assert len(rel_cols) == len(RELATIVE_PLASMA) * (N_LAGS + 1)
    cut = df.index[120]
    corrupted = df.copy()
    corrupted.loc[corrupted.index > cut, RELATIVE_PLASMA[:3]] = 1e6
    X_corrupted, _ = build_features(corrupted, relative_plasma=variant)
    assert X.loc[:cut].equals(X_corrupted.loc[:cut])
    assert not X.loc[X.index > cut, rel_cols].equals(X_corrupted.loc[X_corrupted.index > cut, rel_cols])


def test_relative_plasma_is_off_by_default_and_invariant_to_a_calibration_factor():
    df = _synthetic_wind()
    X, _ = build_features(df)
    assert not any("_rel24_" in c or c.endswith("_dlog1") for c in X.columns)
    X_add, _ = build_features(df, relative_plasma="add")
    assert X.equals(X_add[X.columns])
    X_rep, _ = build_features(df, relative_plasma="replace")
    levels = {f"{name}_lag{k}" for name in RELATIVE_PLASMA for k in range(N_LAGS)}
    assert set(X_add.columns) - set(X_rep.columns) == levels
    assert X_add.drop(columns=sorted(levels)).equals(X_rep)

    # A monitor that reads density, and so pressure, 40% high and temperature 2.5 times high.
    biased = df.copy()
    biased[["proton_density", "flow_pressure"]] *= 1.4
    biased["proton_temp"] *= 2.5
    X_biased, _ = build_features(biased, relative_plasma="replace")
    assert np.allclose(X_rep.to_numpy(np.float64), X_biased.to_numpy(np.float64), rtol=1e-4, atol=1e-5, equal_nan=True)

    with pytest.raises(ValueError):
        build_features(df, relative_plasma="centred")
    with pytest.raises(ValueError):
        build_features(df, relative_plasma="add", ring_current=True)


def test_relative_terms_use_the_trailing_median_and_need_twelve_hours():
    x = pd.Series(np.arange(1.0, 31.0), index=pd.date_range("2019-01-01", periods=30, freq="h"))
    terms = relative_terms(x)
    assert terms["rel24"].iloc[:11].isna().all() and np.isfinite(terms["rel24"].iloc[11])
    assert math.isclose(terms["rel24"].iloc[29], math.log(30 / np.median(np.arange(7.0, 31.0))))
    assert math.isclose(terms["dlog1"].iloc[29], math.log(30 / 29))
    assert relative_terms(x.where(x != 15, -1.0))["dlog1"].iloc[14:16].isna().all()


def test_dipole_tilt_reaches_the_solstice_extremes_and_averages_zero_at_the_equinoxes():
    """Issue 165: about +/-33 deg at the solstices, near 0 on average over an equinox day."""
    year = pd.date_range("2018-01-01", "2019-01-01", freq="h", inclusive="left")
    psi = pd.Series(dipole_tilt(year), index=year)
    assert 32 < psi.max() < 35 and -35 < psi.min() < -32
    assert psi.idxmax().month == 6 and psi.idxmin().month == 12
    for day in ("2018-03-20", "2018-09-23"):
        assert abs(psi[day].mean()) < 1.5
    assert psi["2018-06-21"].mean() > 20 and psi["2018-12-21"].mean() < -20


def test_dipole_tilt_depends_only_on_the_timestamp():
    hours = pd.DatetimeIndex(["2019-06-21 16:00", "2020-03-20 05:00", "2017-12-21 04:00"])
    shuffled = hours[[2, 0, 1]]
    assert np.allclose(dipole_tilt(hours)[[2, 0, 1]], dipole_tilt(shuffled))
    assert np.array_equal(dipole_tilt(hours), dipole_tilt(pd.DatetimeIndex(list(hours))))


def _tilt_table() -> pd.DataFrame:
    index = pd.date_range("2018-01-01", periods=200, freq="h", name="time")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({c: rng.normal(5, 1, len(index)) for c in
                       ["bz_gsm", "by_gsm", "b_mag_avg", "flow_speed", "proton_density", "flow_pressure",
                        "electric_field", "proton_temp", "f107"]}, index=index)
    df["flow_speed"] = 400 + 50 * rng.random(len(index))
    df["dst"] = rng.normal(-10, 5, len(index))
    return df


@NEGATIVE_PRESSURE
def test_tilt_is_off_by_default_and_does_not_look_ahead():
    """Issue 165: tilt adds only its own columns; the drivers in b come from hour t."""
    df = _tilt_table()
    X, _ = build_features(df)
    assert not any("tilt" in c for c in X.columns)
    X_a, _ = build_features(df, tilt="a")
    X_b, _ = build_features(df, tilt="b")
    assert X.equals(X_a[X.columns]) and X.equals(X_b[X.columns])
    assert set(X_a.columns) - set(X.columns) == {"tilt_t", "tilt_t1", "abs_tilt_t"}
    assert set(X_b.columns) - set(X_a.columns) == {"newell_x_costilt", "pressure_x_abstilt"}
    t = X_b.index[100]
    psi = dipole_tilt(pd.DatetimeIndex([t]))[0]
    assert X_b.loc[t, "tilt_t"] == pytest.approx(psi, abs=1e-4)
    assert X_b.loc[t, "tilt_t1"] == pytest.approx(dipole_tilt(pd.DatetimeIndex([t + pd.Timedelta(hours=1)]))[0], abs=1e-4)
    assert X_b.loc[t, "newell_x_costilt"] == pytest.approx(X_b.loc[t, "newell_lag0"] * np.cos(np.radians(psi)), rel=1e-5)
    assert X_b.loc[t, "pressure_x_abstilt"] == pytest.approx(X_b.loc[t, "sqrt_pressure_lag0"] * abs(psi), rel=1e-5)

    corrupted = df.copy()
    corrupted.loc[corrupted.index > t] = -1234.0
    X_c, _ = build_features(corrupted, tilt="b", require_target=False)
    past = X_b.index[X_b.index <= t]
    assert X_b.loc[past].equals(X_c.loc[past])
    with pytest.raises(ValueError):
        build_features(df, tilt="c")
    with pytest.raises(ValueError):
        build_features(df, tilt="b", use_solar_wind=False)
    assert TILT_VARIANTS == ("a", "b")


PRECONDITION_COLUMNS = {"north_frac24", "density_mean24", "log_temp_mean24", "north_frac24_now"}


@pytest.mark.requires_data
@NEGATIVE_PRESSURE
def test_precondition_is_off_by_default_and_does_not_depend_on_the_future():
    """Issue 186: the previous day windows add only their own columns and look backwards from t."""
    df = load_hourly("2024-01-01")
    X, _ = build_features(df)
    X_p, _ = build_features(df, precondition=True)
    assert not PRECONDITION_COLUMNS & set(X.columns)
    assert set(X_p.columns) - set(X.columns) == PRECONDITION_COLUMNS
    assert X.equals(X_p[X.columns])

    corrupted = df.copy()
    floats = corrupted.select_dtypes("float").columns
    corrupted.loc[corrupted.index > CUT, floats] = -1234.0
    X_c, _ = build_features(corrupted, precondition=True)
    past = X_p[X_p.index <= CUT]
    assert past.equals(X_c.loc[past.index])
    # The lagged window of row t ends at t-6, so it only sees the corrupted hours from CUT + 7 h on.
    new = sorted(PRECONDITION_COLUMNS)
    early = X_p.index[(X_p.index > CUT) & (X_p.index <= CUT + pd.Timedelta(hours=6))]
    lagged = ["north_frac24", "density_mean24", "log_temp_mean24"]
    assert X_p.loc[early, lagged].equals(X_c.loc[early, lagged])
    future = X_p.index[X_p.index > CUT][:50]
    assert not X_p.loc[future, new].equals(X_c.loc[future, new])
    with pytest.raises(ValueError):
        build_features(df, precondition=True, use_solar_wind=False)


def test_precondition_terms_use_the_window_t29_to_t6():
    """Hand built table: Bz north on hours 0 .. 23, density equal to the hour number, a gap of missing hours."""
    index = pd.date_range("2018-03-01", periods=60, freq="h")
    hours = np.arange(60, dtype="float64")
    df = pd.DataFrame({
        "bz_gsm": np.where(hours < 24, 3.0, -2.0), "proton_density": hours, "proton_temp": np.full(60, 1e5),
    }, index=index)
    df.loc[index[40:52], "bz_gsm"] = np.nan
    out = precondition_terms(df)
    t = 29  # window 0 .. 23: all northward, density 0 .. 23
    assert out["north_frac24"].iloc[t] == 1.0
    assert out["density_mean24"].iloc[t] == pytest.approx(11.5)
    assert out["log_temp_mean24"].iloc[t] == pytest.approx(5.0)
    assert out["north_frac24_now"].iloc[t] == pytest.approx(18 / 24)  # hours 6 .. 29, 18 of them northward
    assert out["north_frac24"].iloc[35] == pytest.approx(18 / 24)  # hours 6 .. 29
    assert out["north_frac24"].iloc[:17].isna().all()  # fewer than 12 hours before t-6
    assert out["north_frac24"].iloc[17] == 1.0  # hours 0 .. 11
    # Hours 28 .. 51 with 40 .. 51 missing: 12 observed, all southward, still enough.
    assert out["north_frac24"].iloc[57] == 0.0
    assert out["north_frac24_now"].iloc[51] == 0.0
    df_short = df.copy()
    df_short.loc[index[30:40], "bz_gsm"] = np.nan  # now only hours 28 and 29 of that window are observed
    short = precondition_terms(df_short)
    assert np.isnan(short["north_frac24"].iloc[57]) and np.isnan(short["north_frac24_now"].iloc[51])


@pytest.mark.requires_data
def test_dst_baseline_is_off_by_default_and_does_not_depend_on_the_future():
    """Issue 199: the trailing quiet level adds only its own columns and looks backwards from t."""
    df = load_hourly("2024-01-01")
    X, _ = build_features(df)
    X_b, _ = build_features(df, dst_baseline=True)
    assert not set(DST_BASELINE_COLUMNS) & set(X.columns)
    assert set(X_b.columns) - set(X.columns) == set(DST_BASELINE_COLUMNS)
    assert X.equals(X_b[X.columns])

    corrupted = df.copy()
    corrupted.loc[corrupted.index > CUT, "dst"] = -1234.0
    X_c, _ = build_features(corrupted, dst_baseline=True)
    past = X_b[X_b.index <= CUT]
    assert past.equals(X_c.loc[past.index])
    future = X_b.index[X_b.index > CUT][:50]
    assert not X_b.loc[future, list(DST_BASELINE_COLUMNS)].equals(X_c.loc[future, list(DST_BASELINE_COLUMNS)])
    with pytest.raises(ValueError):
        build_features(df, dst_baseline=True, newest_dst_error=pd.Series(0.0, index=df.index))


def test_dst_baseline_terms_use_trailing_windows_of_648_and_1440_hours():
    """Hand built Dst: hour number as value, so every quantile of a window is known exactly."""
    index = pd.date_range("2018-03-01", periods=2000, freq="h")
    dst = pd.Series(np.arange(2000, dtype="float64"), index=index)
    out = dst_baseline_terms(dst)
    t = 1500  # 27 day window: hours 853 .. 1500; 60 day window: hours 61 .. 1500
    assert out["dst_q75_27d"].iloc[t] == pytest.approx(853 + 0.75 * 647)
    assert out["dst_med27d"].iloc[t] == pytest.approx(853 + 0.5 * 647)
    assert out["dst_q75_60d"].iloc[t] == pytest.approx(61 + 0.75 * 1439)
    assert out["dst_above_quiet"].iloc[t] == pytest.approx(1500 - (853 + 0.75 * 647))
    assert out["dst_q75_27d"].iloc[:323].isna().all() and out["dst_q75_27d"].iloc[323:].notna().all()
    assert out["dst_q75_60d"].iloc[:719].isna().all() and out["dst_q75_60d"].iloc[719:].notna().all()
    gappy = dst.copy()
    gappy.iloc[1000:1400] = np.nan  # the 27 day window of hour 1500 keeps only 248 observed hours
    assert np.isnan(dst_baseline_terms(gappy)["dst_q75_27d"].iloc[1500])


@pytest.mark.requires_data
@pytest.mark.parametrize("variant", PLASMA_TYPE_VARIANTS)
@NEGATIVE_PRESSURE
def test_plasma_type_features_do_not_depend_on_the_future(variant):
    """Issue 178: the entropy and temperature ratio terms, their lags and means look backwards from t only."""
    df = load_hourly("2024-01-01")
    X, _ = build_features(df, plasma_type=variant)
    new = [c for c in X if c.startswith(("log_sp", "log_trel", "vbs_x_cold", "newell_x_cold"))]
    expected = {f"{name}_{kind}" for name in ("log_sp", "log_trel")
                for kind in [f"lag{lag}" for lag in range(N_LAGS)] + ["mean6", "mean24"]}
    assert set(new) == expected | ({"vbs_x_cold", "newell_x_cold"} if variant == "b" else set())

    corrupted = df.copy()
    floats = corrupted.select_dtypes("float").columns
    corrupted.loc[corrupted.index > CUT, floats] = -1234.0
    X_corrupted, _ = build_features(corrupted, plasma_type=variant)

    past = X[X.index <= CUT]
    assert past.equals(X_corrupted.loc[past.index])
    future = X.index[X.index > CUT][:50]
    assert not X.loc[future, new].equals(X_corrupted.loc[future, new])


@pytest.mark.requires_data
def test_plasma_type_is_off_by_default():
    df = load_hourly("2024-01-01")
    X, _ = build_features(df)
    assert not any(c.startswith(("log_sp", "log_trel", "vbs_x_cold", "newell_x_cold")) for c in X.columns)
    for variant in PLASMA_TYPE_VARIANTS:
        X_p, _ = build_features(df, plasma_type=variant)
        assert X.equals(X_p[X.columns])
    with pytest.raises(ValueError):
        build_features(df, plasma_type="c")


def test_plasma_type_terms_match_a_hand_computed_hour():
    """One hour by hand: Tp 116045 K is 10 eV, n 8 cm^-3, V 516 km/s; and a hot, a cold and a missing hour."""
    index = pd.date_range("2017-09-08", periods=3, freq="h")
    df = pd.DataFrame({
        "proton_temp": [116045.0, 5000.0, np.nan], "proton_density": [8.0, 8.0, 5.0],
        "flow_speed": [516.0, 516.0, 400.0], "by_gsm": [0.0, 0.0, 1.0], "bz_gsm": [-10.0, -10.0, -5.0],
        "flow_pressure": [2.0, 2.0, 2.0],
    }, index=index)
    out = plasma_type_terms(df, "b")
    # Sp = 10 / 8^(2/3) = 10 / 4 = 2.5 eV cm^2; Texp = 2^3.113 = 8.651 eV.
    assert out["log_sp"].iloc[0] == pytest.approx(math.log10(2.5))
    assert out["log_trel"].iloc[0] == pytest.approx(math.log10(10 / 2 ** 3.113))
    assert out["log_trel"].iloc[0] > 0 and out["log_trel"].iloc[1] < 0
    assert out["vbs_x_cold"].iloc[0] == 0.0
    assert out["vbs_x_cold"].iloc[1] == pytest.approx(516 * 10 * 1e-3)
    assert out["newell_x_cold"].iloc[1] == pytest.approx(516 ** (4 / 3) * 10 ** (2 / 3) * 1e-3)
    assert out.iloc[2].isna().all()
    assert list(plasma_type_terms(df, "a").columns) == ["log_sp", "log_trel"]
    with pytest.raises(ValueError):
        plasma_type_terms(df, "c")
