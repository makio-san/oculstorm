"""Issue 143: SOLAR-1 loader and copies on synthetic data (no download)."""
import numpy as np
import pandas as pd
import pytest

from oculstorm import solar1
from oculstorm.features import SOLAR_WIND


def test_days_at_or_before_the_cutoff_are_refused():
    assert solar1.first_day() == pd.Timestamp("2026-10-31")
    for day in ("2026-10-30", "2026-10-29", "2021-05-01"):
        with pytest.raises(ValueError):
            solar1.check_day(day)
    assert solar1.check_day("2026-10-31T05:00") == pd.Timestamp("2026-10-31")
    with pytest.raises(ValueError):
        solar1.load_day(pd.Timestamp("2026-10-30"), {"mag": "x", "swips": "y"})


def test_newest_processing_per_day_is_chosen():
    keys = [
        "p/oe_mag-l3_solar1_s20261105T000000Z_e20261105T235959Z_p20261106T021602Z_pub.nc.gz",
        "p/oe_mag-l3_solar1_s20261105T000000Z_e20261105T235959Z_p20261106T021512Z_pub.nc.gz",
        "p/oe_mag-l3_solar1_s20261105T000000Z_e20261105T235959Z_p20261107T000000Z_pub.nc.gz",
        "p/oe_swips-l3_solar1_s20261105T000000Z_e20261105T235959Z_p20261108T000000Z_pub.nc.gz",
    ]
    chosen = solar1.day_files(keys, "mag")
    assert list(chosen) == [pd.Timestamp("2026-11-05")]
    assert "p20261107T000000Z" in chosen[pd.Timestamp("2026-11-05")]
    assert "swips" in solar1.day_files(keys, "swips")[pd.Timestamp("2026-11-05")]


def test_ephemeris_names_and_oem_parse():
    keys = ["a/SWFO_DefEphem_20263010000_20263080000_20263081704.oem",
            "a/SWFO_DefEphem_20263010000_20263080000_20263081600.oem"]
    (start, stop, key), = solar1.ephemeris_files(keys)
    assert (start, stop) == (pd.Timestamp("2026-10-28"), pd.Timestamp("2026-11-04"))
    assert key.endswith("1704.oem")
    (start, stop, _), = solar1.predicted_files(["b/SWFO_Ephem_28day_2026308_20263081704.oem"])
    assert start == pd.Timestamp("2026-11-04") and stop == pd.Timestamp("2026-12-02")
    text = "META_START\nREF_FRAME = EME2000\nMETA_STOP\n\n" \
           "2026-11-04T00:00:00.000 1.0e6 2.0e5 3.0e4 0.1 0.2 0.3\n" \
           "2026-11-04T00:10:00.000 1.1e6 2.1e5 3.1e4 0.1 0.2 0.3\n"
    frame = solar1.parse_oem(text)
    assert list(frame.columns) == ["x", "y", "z"] and len(frame) == 2
    assert frame["x"].iloc[1] == 1.1e6


def test_merge_ephemeris_keeps_definitive_and_appends_prediction_after_it():
    t = pd.date_range("2026-11-03", periods=4, freq="12h")
    definitive = pd.DataFrame({"x": [1.0, 2.0], "y": 0.0, "z": 0.0}, index=t[:2])
    predicted = pd.DataFrame({"x": [9.0, 9.0, 3.0, 4.0], "y": 0.0, "z": 0.0}, index=t)
    merged = solar1.merge_ephemeris(definitive, predicted)
    assert merged["x"].tolist() == [1.0, 2.0, 3.0, 4.0]


def test_sun_direction_and_gse_x():
    times = pd.DatetimeIndex(["2026-03-20T15:00", "2026-06-21T12:00", "2026-11-05T00:00"])
    sun = solar1.sun_direction(times)
    assert np.allclose(np.linalg.norm(sun, axis=1), 1.0)
    assert sun[0, 0] > 0.999  # March equinox: the Sun is along +X of the equatorial frame
    assert np.degrees(np.arcsin(sun[1, 2])) == pytest.approx(23.44, abs=0.05)  # June solstice declination
    km = 1.5e6
    position = pd.DataFrame(km * sun[2:], columns=["x", "y", "z"], index=times[2:])
    assert solar1.x_gse_re(position).iloc[0] == pytest.approx(km / solar1.EARTH_RADIUS_KM)


def test_minutes_are_propagated_and_binned_by_arrival_hour():
    index = pd.date_range("2026-11-05T00:00", periods=120, freq="min")
    swips = pd.DataFrame({"flow_speed": 400.0, "proton_density": 5.0, "proton_temp": 1e5}, index=index)
    mag = pd.DataFrame({"by_gsm": 1.0, "bz_gsm": -2.0, "b_mag_avg": 5.0}, index=index)
    x = pd.Series(dtype=float)  # no ephemeris: fixed X
    delay = (solar1.FIXED_X_RE - solar1.BOWSHOCK_RE) * solar1.EARTH_RADIUS_KM / 400.0
    arrive = solar1.arrival(swips, swips["flow_speed"].to_numpy(), x)
    assert (arrive - index).total_seconds().to_numpy() == pytest.approx(np.full(120, delay))
    hourly = solar1.solar1_hourly(mag, swips, x)
    assert list(hourly.columns) == SOLAR_WIND
    assert hourly.index.min() == (index[0] + pd.Timedelta(seconds=delay)).floor("h")
    row = hourly.dropna().iloc[0]
    assert row["flow_pressure"] == pytest.approx(2e-6 * 5.0 * 400.0**2)
    assert row["electric_field"] == pytest.approx(-400.0 * -2.0 * 1e-3)
    few = solar1.hourly(swips.iloc[:5], swips.index[:5])
    assert few.isna().all().all()  # fewer than MIN_MINUTES minutes in the hour


def _tables():
    index = pd.date_range("2026-11-05", periods=10, freq="h")
    omni = pd.DataFrame({col: 1.0 for col in SOLAR_WIND}, index=index)
    omni["dst"] = -5.0
    omni["flow_speed"] = 500.0
    omni["bz_gsm"] = -1.0
    solar = pd.DataFrame({col: 2.0 for col in SOLAR_WIND}, index=index)
    solar["flow_speed"] = 400.0
    solar["bz_gsm"] = -3.0
    solar["flow_pressure"] = 7.0
    return omni, solar


def test_copies_swap_only_their_block_and_keep_dst():
    omni, solar = _tables()
    tables = solar1.copies(omni, solar)
    assert set(tables) == set(solar1.COPIES)
    for table in tables.values():
        assert (table["dst"] == -5.0).all()
    pd.testing.assert_frame_equal(tables["a_omni"], omni)
    b, c, d = tables["b_solar1"], tables["c_solar1_imf"], tables["d_solar1_plasma"]
    assert (b["bz_gsm"] == -3.0).all() and (b["flow_speed"] == 400.0).all() and (b["flow_pressure"] == 7.0).all()
    assert b["electric_field"].to_numpy() == pytest.approx(np.full(10, -400.0 * -3.0 * 1e-3))
    assert (c["bz_gsm"] == -3.0).all() and (c["flow_speed"] == 500.0).all() and (c["flow_pressure"] == 1.0).all()
    assert c["electric_field"].to_numpy() == pytest.approx(np.full(10, -500.0 * -3.0 * 1e-3))
    assert (d["bz_gsm"] == -1.0).all() and (d["flow_speed"] == 400.0).all() and (d["flow_pressure"] == 7.0).all()
    assert d["electric_field"].to_numpy() == pytest.approx(np.full(10, -400.0 * -1.0 * 1e-3))


def test_issue_hours_need_both_sources_over_the_lags():
    omni, solar = _tables()
    solar.iloc[7, 0] = np.nan
    rows = solar1.both_observed(omni, solar, lags=3)
    assert rows.tolist() == [False, False, True, True, True, True, True, False, False, False]


def test_omni_year_is_cut_after_the_cutoff(tmp_path):
    def line(doy, hour, dst):
        values = ["2026", str(doy), str(hour)] + ["1"] * 52
        values[40] = str(dst)
        return " ".join(values)

    lines = [line(303, h, -h) for h in range(10, 16)] + [line(303, 16, 99999)]
    path = tmp_path / "omni2_2026.dat"
    path.write_text("\n".join(lines) + "\n")
    table = solar1.read_omni_year(path, pd.Timestamp("2026-10-30T13:00"))
    assert table.index.min() == pd.Timestamp("2026-10-30T14:00")
    assert table.index.max() == pd.Timestamp("2026-10-30T15:00")
    assert table["dst"].tolist() == [-14.0, -15.0]
