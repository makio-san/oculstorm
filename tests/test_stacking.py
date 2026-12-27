"""Feature weighted stacking of persistence and a model (issue 207): meta features, fit and blend."""
import numpy as np
import pandas as pd

from oculstorm import stacking
from oculstorm.features import build_features, observation_age


def _inputs(n=2000, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2018-01-01", periods=n, freq="h")
    frame = pd.DataFrame({
        "dst_lag0": rng.normal(-15, 15, n), "dst_min24": rng.normal(-30, 20, n), "vbs_mean3": rng.exponential(0.5, n),
        "dst_diff1": rng.normal(0, 2, n), "hour_sin": np.sin(2 * np.pi * hours.hour / 24),
        "hour_cos": np.cos(2 * np.pi * hours.hour / 24), "imf_age": rng.integers(0, 4, n).astype(float),
        "plasma_age": rng.integers(0, 4, n).astype(float),
    }, index=hours)
    return frame


def test_meta_features_shape_and_missing_values():
    frame = _inputs(50)
    frame.iloc[3, frame.columns.get_loc("vbs_mean3")] = np.nan
    frame.iloc[4, frame.columns.get_loc("dst_diff1")] = np.nan
    change = np.linspace(-20, 20, 50)
    meta = stacking.meta_features(frame, change)
    assert meta.shape == (50, len(stacking.META))
    assert np.isfinite(meta).all()
    assert (meta[:, 0] == 1).all()
    assert meta[3, stacking.META.index("quiet")] == 0  # a missing vbs_mean3 is not quiet
    assert meta[:, stacking.META.index("abs_change")].max() == stacking.CHANGE_CLIP
    assert set(np.unique(meta[:, stacking.META.index("sign_change")])) <= {-1.0, 0.0, 1.0}


def test_fit_recovers_a_known_feature_weight():
    frame = _inputs()
    rng = np.random.default_rng(1)
    base = frame["dst_lag0"].to_numpy()
    change = rng.normal(0, 3, len(frame))
    meta = stacking.meta_features(frame, change)
    quiet = meta[:, stacking.META.index("quiet")]
    true_w = np.where(quiet == 1, 0.3, 1.0)
    y = base + true_w * change
    model = stacking.fit(y, base, change, meta, lam=0.0)
    w = stacking.weight(model, meta)
    assert np.allclose(w, true_w, atol=1e-6)
    assert np.allclose(stacking.blend(base, change, model, meta), y, atol=1e-6)


def test_identity_target_gives_weight_one_and_the_model():
    frame = _inputs(500, seed=2)
    change = np.random.default_rng(3).normal(0, 2, 500)
    meta = stacking.meta_features(frame, change)
    base = frame["dst_lag0"].to_numpy()
    model = stacking.fit(base + change, base, change, meta)
    assert np.allclose(stacking.weight(model, meta), 1.0, atol=1e-3)
    assert stacking.coefficients(model)["constant"] > 0.99


def test_weight_is_clipped():
    frame = _inputs(300, seed=4)
    change = np.random.default_rng(5).normal(0, 2, 300)
    meta = stacking.meta_features(frame, change)
    base = frame["dst_lag0"].to_numpy()
    big = stacking.fit(base + 3 * change, base, change, meta)
    negative = stacking.fit(base - 2 * change, base, change, meta)
    assert np.allclose(stacking.weight(big, meta), stacking.W_MAX)
    assert np.allclose(stacking.weight(negative, meta), 0.0)


def test_meta_features_of_hour_t_ignore_later_hours():
    """Leakage: the meta features of row t come from the features of row t and the change issued at t."""
    n = 300
    hours = pd.date_range("2018-01-01", periods=n, freq="h")
    rng = np.random.default_rng(6)
    df = pd.DataFrame({c: rng.normal(size=n) for c in ["bz_gsm", "by_gsm", "b_mag_avg", "proton_density", "proton_temp",
                                                        "electric_field"]}, index=hours)
    df["flow_speed"] = 400 + 50 * rng.random(n)
    df["flow_pressure"] = 2 + rng.random(n)
    df["f107"] = 100.0
    df["dst"] = -20 + 15 * np.sin(np.arange(n) / 40) + rng.normal(0, 2, n)
    df.iloc[100:110, df.columns.get_loc("bz_gsm")] = np.nan

    def meta_of(table: pd.DataFrame) -> pd.DataFrame:
        X, _ = build_features(table)
        X = X.copy()
        X["imf_age"] = observation_age(table["bz_gsm"].notna()).reindex(X.index)
        X["plasma_age"] = observation_age(table["flow_speed"].notna()).reindex(X.index)
        X = X.dropna(subset=["dst_lag0", "dst_min24"])
        change = np.zeros(len(X)) + 1.0
        return pd.DataFrame(stacking.meta_features(X, change), index=X.index, columns=stacking.META)

    cut = hours[200]
    before = meta_of(df)
    later = df.copy()
    later.loc[later.index > cut, ["bz_gsm", "flow_speed"]] = np.nan
    later.loc[later.index > cut, "dst"] = -300.0
    after = meta_of(later)
    common = before.index[before.index <= cut].intersection(after.index)
    assert len(common) > 100
    pd.testing.assert_frame_equal(before.loc[common], after.loc[common])
