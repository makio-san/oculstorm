"""Step 0 of issue 139: the feature agreement and its gate."""
import numpy as np
import pandas as pd

from oculstorm import relative_plasma as rp
from oculstorm.features import RELATIVE_PLASMA


def _plasma(hours: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2018-01-01", periods=hours, freq="h")
    density = np.exp(1.5 + 0.3 * np.sin(np.arange(hours) / 20) + 0.1 * rng.standard_normal(hours))
    speed = 400 + 20 * rng.standard_normal(hours)
    return pd.DataFrame({"proton_density": density, "flow_pressure": 2e-6 * density * speed**2,
                         "proton_temp": np.exp(11 + 0.2 * rng.standard_normal(hours))}, index=index)


def test_a_constant_calibration_factor_only_hurts_the_level():
    omni = _plasma()
    biased = omni * 1.4
    agreement = rp.feature_agreement(omni, biased, omni.index[30:])
    assert set(agreement) == set(RELATIVE_PLASMA)
    for name in RELATIVE_PLASMA:
        assert agreement[name]["level"]["normalised_rmse"] > 0.1
        assert agreement[name]["rel24"]["normalised_rmse"] < 1e-6
        assert agreement[name]["dlog1"]["normalised_rmse"] < 1e-6
        assert agreement[name]["rel24_gain_over_level"] > 0.99
    result = rp.gate({"a": agreement, "b": agreement})
    assert result["passed"] and result["variable"] == "flow_pressure"


def test_the_gate_needs_both_copies():
    omni = _plasma()
    good = rp.feature_agreement(omni, omni * 1.4, omni.index[30:])
    noisy = omni * np.exp(0.3 * np.random.default_rng(1).standard_normal(omni.shape))
    bad = rp.feature_agreement(omni, noisy, omni.index[30:])
    assert bad["flow_pressure"]["rel24_gain_over_level"] < rp.GATE_GAIN
    assert not rp.gate({"a": good, "b": bad})["passed"]
