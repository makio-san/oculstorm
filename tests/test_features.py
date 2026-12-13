"""Guards against look-ahead leakage in the feature pipeline."""
import math

import numpy as np
import pandas as pd

from oculstorm.data import load_hourly
import pytest

from oculstorm.features import (
    BZ_SPREAD_VARIANTS, HORIZONS, MEMORY_TAUS, N_LAGS, PLASMA_TYPE_VARIANTS, TIMING_DRIVERS, TIMING_VARIANTS, build_features,
    bz_spread_terms, decaying_memory, plasma_type_terms,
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


@pytest.mark.requires_data
@pytest.mark.parametrize("variant", PLASMA_TYPE_VARIANTS)
@NEGATIVE_PRESSURE
@pytest.mark.filterwarnings("ignore:invalid value encountered in log10:RuntimeWarning")
def test_plasma_type_features_do_not_depend_on_the_future(variant):
    """Issue 178: entropy, temperature ratio, their lags and their 6 and 24 hour means look backwards from t only."""
    df = load_hourly("2024-01-01")
    X, _ = build_features(df, plasma_type=variant)
    names = ["log_sp", "log_trel"] + (["vbs_x_cold", "newell_x_cold"] if variant == "b" else [])
    new = [c for c in X if c.startswith(tuple(names))]
    expected = {f"{name}_lag{lag}" for name in names for lag in range(N_LAGS)}
    assert set(new) == expected | {f"{name}_mean{w}" for name in ("log_sp", "log_trel") for w in (6, 24)}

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
    """Issue 178: Tp = 116045 K is 10 eV; n = 8 cm^-3 gives n^(2/3) = 4; V = 516 km/s gives Texp = 2^3.113 eV."""
    index = pd.date_range("2018-01-01", periods=4, freq="h")
    df = pd.DataFrame({
        "proton_temp": [116045.0, 116045.0, np.nan, 1.0e5],
        "proton_density": [8.0, 8.0, 5.0, 5.0],
        "flow_speed": [516.0, 258.0, 400.0, 400.0],
        "by_gsm": [0.0, 0.0, 0.0, 3.0],
        "bz_gsm": [-10.0, -10.0, -5.0, -4.0],
        "flow_pressure": [2.0, 2.0, 2.0, 2.0],
    }, index=index)
    a = plasma_type_terms(df, "a")
    assert list(a.columns) == ["log_sp", "log_trel"]
    assert a["log_sp"].iloc[0] == pytest.approx(math.log10(10 / 4))
    assert a["log_trel"].iloc[0] == pytest.approx(math.log10(10 / 2**3.113))  # Texp(516) = 8.65 eV
    assert a["log_trel"].iloc[1] == pytest.approx(1.0)  # V = 258 km/s: Texp = 1 eV
    assert a.iloc[2].isna().all()  # missing temperature gives NaN
    b = plasma_type_terms(df, "b")
    # Row 0: log_trel = log10(10 / 8.65) > 0, warm plasma, so the cold coupling is 0.
    assert b["vbs_x_cold"].iloc[0] == 0.0 and b["newell_x_cold"].iloc[0] == 0.0
    cold = df.iloc[[0]].assign(proton_temp=11604.5)  # 1 eV at 516 km/s, colder than 8.65 eV
    bc = plasma_type_terms(cold, "b")
    assert bc["log_trel"].iloc[0] < 0
    assert bc["vbs_x_cold"].iloc[0] == pytest.approx(516 * 10 * 1e-3)
    assert bc["newell_x_cold"].iloc[0] == pytest.approx(516 ** (4 / 3) * 10 ** (2 / 3) * 1e-3)
    assert np.isnan(b["vbs_x_cold"].iloc[2])
    with pytest.raises(ValueError):
        plasma_type_terms(df, "c")
