"""The real-time ACE score must stay on the validation years and never look ahead."""
import numpy as np
import pandas as pd
import pytest

from oculstorm import realtime_inputs as rt
from oculstorm.data import TEST_START, VAL_START
from oculstorm.features import SOLAR_WIND
from oculstorm.sequences import WINDOW

MAG = """:Product: 201701_ace_mag_1h.txt
# Status(S): 0 = nominal data, 1 to 8 = bad data record, 9 = no data
# YR MO DA  HHMM    Day      Day    S     Bx      By      Bz      Bt     Lat.   Long.
2017 01 01  0000   57754       0    9  -999.9  -999.9  -999.9  -999.9  -999.9  -999.9
2017 01 01  0100   57754    3600    0     2.0    -2.1    -0.6     2.9   -10.8   314.0
2017 01 01  0200   57754    7200    3    -0.7     2.1    -2.8     3.6   -51.2   109.2
2017 01 01  0300   57754   10800    0    -2.9  -999.9     0.1     2.9     1.7   185.0
"""
SWEPAM = """:Product: 201701_ace_swepam_1h.txt
# YR MO DA  HHMM    Day     Day     S    Density     Speed     Temperature
2017 01 01  0000   57754       0    9    -9999.9    -9999.9    -1.00e+05
2017 01 01  0100   57754    3600    0        2.7      542.8     1.73e+05
2017 01 01  0200   57754    7200    0        3.3    -9999.9    -1.00e+05
"""


def _omni(start="2016-12-25", stop="2021-01-10") -> pd.DataFrame:
    hours = pd.date_range(start, stop, freq="h")
    table = pd.DataFrame({"dst": -20 + 30 * np.sin(np.arange(len(hours)) / 9), "f107": 70.0}, index=hours)
    for i, col in enumerate(SOLAR_WIND):
        table[col] = i + 1 + np.cos(np.arange(len(hours)) / 7)
    return table


def test_only_validation_months_are_named():
    names = [rt.file_name(m, kind) for m in rt.months() for kind in rt.KINDS]
    assert len(names) == 96
    assert names[0] == "201701_ace_mag_1h.txt" and names[-1] == "202012_ace_swepam_1h.txt"
    for month in ("201612", "202101", "202405"):
        with pytest.raises(ValueError):
            rt.file_name(month, "mag")


def test_bad_status_and_sentinels_become_missing():
    mag = rt.parse_month(MAG, "mag")
    assert list(mag.index) == list(pd.date_range("2017-01-01", periods=4, freq="h"))
    assert mag.iloc[0].isna().all() and mag.iloc[2].isna().all()
    assert mag.loc["2017-01-01 01:00", "bz_gsm"] == -0.6 and mag.loc["2017-01-01 01:00", "b_mag_avg"] == 2.9
    assert np.isnan(mag.loc["2017-01-01 03:00", "by_gsm"]) and mag.loc["2017-01-01 03:00", "bz_gsm"] == 0.1
    plasma = rt.parse_month(SWEPAM, "swepam")
    assert plasma.iloc[0].isna().all()
    assert plasma.loc["2017-01-01 01:00"].tolist() == [2.7, 542.8, 1.73e5]
    assert plasma.loc["2017-01-01 02:00", "proton_density"] == 3.3
    assert plasma.loc["2017-01-01 02:00", ["flow_speed", "proton_temp"]].isna().all()


def test_loaded_table_covers_only_validation_hours_and_derives_like_live(tmp_path):
    for month in rt.months():
        stray = f"{month[:4]} {month[4:]} 01  0000   57754       0    0"
        (tmp_path / rt.file_name(month, "mag")).write_text(MAG if month == "201701" else stray + "     1.0     1.0    -5.0     5.2     0.0     0.0\n")
        # A row of another month inside a file must be ignored.
        other = "2021 01 01  0000   59215       0    0        9.0      900.0     9.00e+05\n"
        (tmp_path / rt.file_name(month, "swepam")).write_text(SWEPAM if month == "201701" else stray + "        4.0      400.0     1.00e+05\n" + other)
    ace = rt.load_ace(tmp_path)
    assert ace.index.min() == pd.Timestamp(VAL_START) and ace.index.max() == pd.Timestamp(TEST_START) - pd.Timedelta("1h")
    assert list(ace.columns) == SOLAR_WIND
    row = ace.loc["2017-02-01 00:00"]
    assert row["flow_pressure"] == pytest.approx(2e-6 * 4.0 * 400.0**2)
    assert row["electric_field"] == pytest.approx(400.0 * 5.0 * 1e-3)
    assert ace["flow_speed"].max() == 542.8  # the stray 2021 row never arrives


def test_delay_moves_values_later_and_never_earlier():
    ace = pd.DataFrame({"bz_gsm": np.arange(5.0)}, index=pd.date_range("2017-01-01", periods=5, freq="h"))
    late = rt.delayed(ace, 1)
    assert np.isnan(late["bz_gsm"].iloc[0]) and late["bz_gsm"].iloc[1:].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert rt.delayed(ace, 0).equals(ace)
    with pytest.raises(ValueError):
        rt.delayed(ace, -1)


def test_no_hour_outside_validation_reaches_a_model():
    omni = rt.validation_table(_omni())
    wind = pd.DataFrame(0.5, index=omni.index, columns=SOLAR_WIND)
    tables = {"omni": omni, "ace_delay1h": rt.with_solar_wind(omni, rt.delayed(wind, 1))}
    seen = []

    def predict(table: pd.DataFrame) -> pd.Series:
        seen.append((table.index.min(), table.index.max()))
        return table["dst"] + table["bz_gsm"].fillna(0.0)

    frame = rt.forecast_frame(tables, predict)
    last = pd.Timestamp(TEST_START) - pd.Timedelta("1h")
    assert seen == [(pd.Timestamp(VAL_START), last)] * 2
    assert frame.index.min() == pd.Timestamp(VAL_START) + pd.Timedelta(hours=WINDOW - 1 + max(rt.DELAYS))
    assert frame.index.max() == last - pd.Timedelta("1h")  # the target of the last issue hour is still 2020
    # Dst and F10.7 are untouched, only the solar wind columns are replaced.
    assert tables["ace_delay1h"]["dst"].equals(omni["dst"]) and tables["ace_delay1h"]["f107"].equals(omni["f107"])
    assert (tables["ace_delay1h"][SOLAR_WIND].iloc[1:] == 0.5).all().all()
    assert tables["ace_delay1h"][SOLAR_WIND].iloc[0].isna().all()


def test_input_statistics_report_bias_spread_and_missing_share():
    omni = rt.validation_table(_omni()).iloc[:1000]
    wind = omni[SOLAR_WIND] + 2.0
    wind.iloc[:100] = np.nan
    stats = rt.input_statistics(omni, wind)
    for col in SOLAR_WIND:
        assert stats[col]["bias"] == pytest.approx(2.0)
        assert stats[col]["std_difference"] == pytest.approx(0.0)
        assert stats[col]["missing_share_realtime"] == pytest.approx(0.1)
        assert stats[col]["hours_compared"] == 900


def test_score_is_paired_and_respects_the_row_filter():
    rng = np.random.default_rng(0)
    hours = pd.date_range("2017-01-02", periods=3000, freq="h")
    observed = -20 + 60 * np.sin(np.arange(3000) / 40)
    frame = pd.DataFrame({"observed": observed, "persistence": observed + rng.normal(0, 3, 3000),
                          "omni": observed + rng.normal(0, 1, 3000)}, index=hours)
    frame["ace"] = frame["omni"] + rng.normal(0, 2, 3000)
    result = rt.score(frame, "omni", ["ace"])
    diff = result["all"]["differences"]["ace minus omni"]
    assert result["all"]["n_hours"] == 3000 and diff["mse_change_percent"] > 100 and diff["significant"]
    assert diff["mse_change_percent_ci95"][0] > 0
    assert result["all"]["inputs"]["omni"]["skill"] > result["all"]["inputs"]["ace"]["skill"]
    rows = np.arange(3000) < 500
    part = rt.score(frame, "omni", ["ace"], rows)
    assert part["all"]["n_hours"] == 500
    assert part["storm (Dst <= -50)"]["n_hours"] == int(((observed <= -50) & rows).sum())


def test_train_years_mode_names_only_2001_to_2016_and_never_the_test_years():
    names = [rt.file_name(m, kind, "train") for m in rt.year_months("train") for kind in rt.KINDS]
    assert len(names) == 384
    assert names[0] == "200101_ace_mag_1h.txt" and names[-1] == "201612_ace_swepam_1h.txt"
    for month in ("200012", "201701", "202101", "202405"):
        with pytest.raises(ValueError):
            rt.file_name(month, "mag", "train")
    with pytest.raises(ValueError):
        rt.year_months("test")


def test_train_table_feeds_only_train_rows_and_keeps_dst():
    omni = _omni(start="2000-12-20", stop="2017-01-05")
    hours = pd.date_range(rt.TRAIN_ACE_START, VAL_START, freq="h", inclusive="left")
    ace = pd.DataFrame({col: 100.0 + i for i, col in enumerate(SOLAR_WIND)}, index=hours)
    ace.iloc[5:, 0] = np.arange(len(hours) - 5, dtype=float)
    table = rt.train_table(omni, ace)
    assert table.index.min() == pd.Timestamp(rt.TRAIN_ACE_START) and table.index.max() < pd.Timestamp(VAL_START)
    assert table["dst"].equals(omni["dst"].reindex(table.index)) and table["f107"].equals(omni["f107"].reindex(table.index))
    assert table[SOLAR_WIND].iloc[0].isna().all()  # delayed 1 hour, the first hour has no earlier value
    col = SOLAR_WIND[0]
    assert (table[col].iloc[1:] == ace[col].shift(1).iloc[1:]).all()  # value at t was measured at t-1, never later


LOC = """:Product: 201701_ace_loc_1h.txt
# Missing data values: -999.9
# YR MO DA  HHMM    Day      Day       X        Y        Z
2017 01 01  0000   57754       0     226.1    -39.0     17.3
2017 01 01  0100   57754    3600    -999.9   -999.9   -999.9
"""


def _l1(speeds, x=226.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    index = pd.date_range("2017-01-01", periods=len(speeds), freq="h")
    ace = pd.DataFrame({"flow_speed": np.asarray(speeds, dtype=float), "bz_gsm": np.arange(len(speeds), dtype=float)}, index=index)
    return ace, pd.DataFrame({"x_gse": x}, index=index)


def test_position_files_are_parsed_and_only_validation_months_named():
    loc = rt.parse_month(LOC, "loc")
    assert loc.loc["2017-01-01 00:00", "x_gse"] == 226.1 and loc.iloc[1].isna().all()
    assert rt.file_name("201701", "loc") == "201701_ace_loc_1h.txt"
    with pytest.raises(ValueError):
        rt.file_name("202101", "loc")


def test_delay_follows_speed_and_falls_back_to_one_hour():
    km = (226.0 - 13.0) * 6371.0
    ace, loc = _l1([km / 3600.0, km / 1800.0, np.nan])
    seconds = rt.delay_seconds(ace, loc)
    assert seconds.tolist() == pytest.approx([3600.0, 1800.0, 3600.0])


def test_fractional_delays_are_split_over_two_arrival_hours():
    km = (226.0 - 13.0) * 6371.0
    # Every L1 hour arrives 30 minutes later: arrival hour h is half of hour h-1 and half of hour h.
    ace, loc = _l1([km / 1800.0] * 6)
    out = rt.propagated(ace, loc)
    assert out["bz_gsm"].iloc[1:].tolist() == pytest.approx([0.5, 1.5, 2.5, 3.5, 4.5])
    assert out["bz_gsm"].iloc[0] == 0.0  # half of hour 0 lands in arrival hour 0
    # A 1 hour delay everywhere is exactly the fixed copy.
    ace, loc = _l1([km / 3600.0] * 6)
    pd.testing.assert_series_equal(rt.propagated(ace, loc)["bz_gsm"], rt.delayed(ace, 1)["bz_gsm"])


def test_missing_values_need_half_an_hour_of_coverage():
    km = (226.0 - 13.0) * 6371.0
    ace, loc = _l1([km / 1800.0] * 4)
    ace.loc[ace.index[1], "bz_gsm"] = np.nan
    out = rt.propagated(ace, loc)["bz_gsm"]
    assert out.iloc[1] == 0.0 and out.iloc[2] == 2.0  # half an hour of observed values is enough
    out = rt.propagated(ace, loc, min_weight=0.6)["bz_gsm"]
    assert np.isnan(out.iloc[1]) and np.isnan(out.iloc[2])


def test_propagated_never_looks_ahead():
    rng = np.random.default_rng(1)
    ace, loc = _l1(rng.uniform(250, 900, 200))
    ace["bz_gsm"] = rng.normal(0, 5, 200)
    base = rt.propagated(ace, loc)
    for h in (0, 37, 120, 198):
        changed = ace.copy()
        changed.iloc[h + 1:] = rng.normal(0, 5, changed.iloc[h + 1:].shape) + 600.0
        assert rt.propagated(changed, loc).iloc[: h + 1].equals(base.iloc[: h + 1])
    with pytest.raises(ValueError):
        rt.propagated(ace, pd.DataFrame({"x_gse": 5.0}, index=ace.index))  # inside the bow shock: negative delay


def _dscovr_name(kind: str, day: str, processed: str) -> str:
    return f"oe_{kind}_dscovr_s{day}000000_e{day}235959_p{processed}_pub.nc"


def test_dscovr_files_only_from_validation_days_and_first_version():
    names = [_dscovr_name("f1m", "20170122", "20170123021929"), _dscovr_name("f1m", "20170122", "20170124042132"),
             _dscovr_name("m1m", "20170122", "20170124042132"), "index.html"]
    chosen = rt.dscovr_choice(names, "201701")
    assert chosen == {("20170122", "f1m"): names[0], ("20170122", "m1m"): names[2]}
    with pytest.raises(ValueError):
        rt.dscovr_choice([_dscovr_name("f1m", "20210101", "20210102000000")], "202012")
    with pytest.raises(ValueError):
        rt.dscovr_choice([], "202101")
    with pytest.raises(ValueError):
        rt.dscovr_day("20161231", {}, None)
    assert rt.days()[0] == "20170101" and rt.days()[-1] == "20201231" and len(rt.days()) == 1461


def _write_netcdf(path, kind, values, quality, backfill, fill):
    from scipy.io import netcdf_file

    n = len(quality)
    with netcdf_file(str(path), "w") as nc:
        nc.createDimension("time", n)
        start = pd.Timestamp("2018-01-01").value // 10**6
        nc.createVariable("time", "f8", ("time",))[:] = start + 60_000 * np.arange(n)
        for name, data in (("overall_quality", quality), ("backfill_flag", backfill), ("fill_flag", fill)):
            nc.createVariable(name, "b", ("time",))[:] = data
        for var in rt.DSCOVR_KINDS[kind]:
            nc.createVariable(var, "f4", ("time",))[:] = values


def test_dscovr_minutes_with_bad_quality_fill_or_backfill_are_dropped(tmp_path):
    values = np.array([1.0, 2.0, 3.0, 4.0, -99999.0, 6.0])
    path = tmp_path / "day.nc"
    _write_netcdf(path, "m1m", values, quality=[0, 1, 0, 0, 0, 0], backfill=[0, 0, 1, 0, 0, 0], fill=[0, 0, 0, 1, 0, 0])
    minutes = rt.read_dscovr(path, "m1m")
    assert list(minutes.columns) == ["bz_gsm", "by_gsm", "b_mag_avg"]
    assert minutes["bz_gsm"].tolist()[0] == 1.0 and minutes["bz_gsm"].tolist()[5] == 6.0
    assert minutes["bz_gsm"].iloc[1:5].isna().all()
    assert minutes.index[0] == pd.Timestamp("2018-01-01 00:00") and minutes.index[1] == pd.Timestamp("2018-01-01 00:01")


def test_hourly_means_follow_the_live_minimum_of_minutes():
    index = pd.date_range("2018-01-01", periods=120, freq="min")
    values = np.arange(120, dtype=float)
    values[60 + rt.MIN_MINUTES - 1:] = np.nan  # the second hour keeps one minute too few
    hourly = rt.hourly_means(pd.DataFrame({"bz_gsm": values}, index=index))
    assert hourly.loc["2018-01-01 00:00", "bz_gsm"] == pytest.approx(29.5)
    assert np.isnan(hourly.loc["2018-01-01 01:00", "bz_gsm"])


def test_fallback_fills_whole_blocks_only_where_the_primary_misses():
    hours = pd.date_range("2018-01-01", periods=4, freq="h")
    base = {"bz_gsm": -2.0, "by_gsm": 1.0, "b_mag_avg": 3.0, "flow_speed": 400.0, "proton_density": 5.0, "proton_temp": 1e5}
    primary = pd.DataFrame([base] * 4, index=hours)
    fallback = primary * 2
    primary.loc[hours[1], "bz_gsm"] = np.nan              # IMF block incomplete, ACE complete: take the ACE IMF block
    primary.loc[hours[2], "flow_speed"] = np.nan          # plasma incomplete, ACE plasma also missing: stays missing
    fallback.loc[hours[2], "proton_density"] = np.nan
    primary.loc[hours[3]] = np.nan                        # all missing: both ACE blocks
    for frame in (primary, fallback):
        frame["flow_pressure"] = 2e-6 * frame["proton_density"] * frame["flow_speed"] ** 2
        frame["electric_field"] = -frame["flow_speed"] * frame["bz_gsm"] * 1e-3
    merged, used = rt.merge_primary(primary[SOLAR_WIND], fallback[SOLAR_WIND])
    assert list(merged.columns) == SOLAR_WIND
    assert merged.loc[hours[0]].equals(primary.loc[hours[0], SOLAR_WIND])
    assert merged.loc[hours[1], ["bz_gsm", "by_gsm", "b_mag_avg"]].tolist() == [-4.0, 2.0, 6.0]
    assert merged.loc[hours[1], "flow_speed"] == 400.0
    assert merged.loc[hours[1], "electric_field"] == pytest.approx(-400.0 * -4.0 * 1e-3)
    assert np.isnan(merged.loc[hours[2], "flow_speed"]) and merged.loc[hours[2], "bz_gsm"] == -2.0
    assert merged.loc[hours[3], "flow_speed"] == 800.0 and merged.loc[hours[3], "bz_gsm"] == -4.0
    assert used["imf"].tolist() == [False, True, False, True] and used["plasma"].tolist() == [False, False, False, True]
    shares = rt.missing_by_year({"dscovr": primary, "merged": merged}, used)
    assert shares["plasma"]["2018"]["missing_share_dscovr"] == 0.5
    assert shares["plasma"]["2018"]["missing_share_merged"] == 0.25
    assert shares["imf"]["all"]["hours_from_ace"] == 2


def test_merged_copy_is_only_delayed_never_advanced():
    hours = pd.date_range("2018-01-01", periods=6, freq="h")
    wind = pd.DataFrame({c: np.arange(6.0) for c in SOLAR_WIND}, index=hours)
    merged, _ = rt.merge_primary(wind, wind + 100)
    late = rt.delayed(merged, 1)
    assert np.isnan(late.iloc[0]).all() and late["bz_gsm"].iloc[1:].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_dscovr_reads_gzipped_archive_files_and_names(tmp_path):
    import gzip

    plain = tmp_path / "day.nc"
    _write_netcdf(plain, "f1m", np.array([400.0, 410.0]), quality=[0, 0], backfill=[0, 1], fill=[0, 0])
    packed = tmp_path / "day.nc.gz"
    packed.write_bytes(gzip.compress(plain.read_bytes()))
    minutes = rt.read_dscovr(packed, "f1m")
    assert minutes["flow_speed"].iloc[0] == 400.0 and np.isnan(minutes["flow_speed"].iloc[1])
    name = _dscovr_name("m1m", "20180101", "20180102023019") + ".gz"
    assert rt.dscovr_choice([name], "201801") == {("20180101", "m1m"): name}
    assert rt.dscovr_folder("f1m", "201801") == "DSCOVR/DSCOVR/FC/f1m/2018/01/"
    with pytest.raises(ValueError):
        rt.dscovr_folder("m1m", "202101")


def _wind(hours, scale=1.0) -> pd.DataFrame:
    base = {"bz_gsm": -2.0, "by_gsm": 1.0, "b_mag_avg": 3.0, "flow_speed": 400.0, "proton_density": 5.0, "proton_temp": 1e5}
    frame = pd.DataFrame([base] * len(hours), index=hours) * scale
    frame["flow_pressure"] = 2e-6 * frame["proton_density"] * frame["flow_speed"] ** 2
    frame["electric_field"] = -frame["flow_speed"] * frame["bz_gsm"] * 1e-3
    return frame[SOLAR_WIND]


def test_combined_monitors_average_only_where_both_report():
    hours = pd.date_range("2018-01-01", periods=4, freq="h")
    dscovr, ace = _wind(hours), _wind(hours, 2.0)
    dscovr.loc[hours[1], "bz_gsm"] = np.nan          # only ACE: the reference (block fallback) value stays
    ace.loc[hours[2], "by_gsm"] = np.nan             # only DSCOVR for by: DSCOVR stays, bz still averaged
    ace.loc[hours[3], "proton_density"] = np.nan
    reference, _ = rt.merge_primary(dscovr, ace)
    imf, both = rt.combine_monitors(dscovr, ace, reference, rt.COMBINED["imf_mean"])
    assert list(imf.columns) == SOLAR_WIND
    assert imf.loc[hours[0], "bz_gsm"] == -3.0 and imf.loc[hours[0], "b_mag_avg"] == 4.5
    assert imf.loc[hours[1], "bz_gsm"] == reference.loc[hours[1], "bz_gsm"] == -4.0
    assert imf.loc[hours[2], "by_gsm"] == 1.0 and imf.loc[hours[2], "bz_gsm"] == -3.0
    assert (imf["flow_speed"] == reference["flow_speed"]).all()  # (b) keeps the plasma of the reference
    assert imf.loc[hours[0], "electric_field"] == pytest.approx(-400.0 * -3.0 * 1e-3)
    assert both["bz_gsm"].tolist() == [True, False, True, True] and both["by_gsm"].tolist() == [True, True, False, True]
    speed, _ = rt.combine_monitors(dscovr, ace, reference, rt.COMBINED["imf_speed_mean"])
    assert speed.loc[hours[0], "flow_speed"] == 600.0
    assert speed.loc[hours[0], "flow_pressure"] == pytest.approx(2e-6 * 5.0 * 600.0 ** 2)
    assert speed.loc[hours[3], "proton_density"] == 5.0  # density is never averaged


def test_combined_copy_never_uses_a_later_hour():
    hours = pd.date_range("2018-01-01", periods=6, freq="h")
    dscovr = pd.DataFrame({c: np.arange(6.0) for c in SOLAR_WIND}, index=hours)
    ace = dscovr + 10.0
    reference, _ = rt.merge_primary(dscovr, ace)
    combined, _ = rt.combine_monitors(dscovr, ace, reference, rt.COMBINED["imf_speed_mean"])
    changed = dscovr.copy()
    changed.iloc[4:] = 999.0
    again, _ = rt.combine_monitors(changed, ace, rt.merge_primary(changed, ace)[0], rt.COMBINED["imf_speed_mean"])
    pd.testing.assert_frame_equal(combined.iloc[:4], again.iloc[:4])
    late = rt.delayed(combined, 1)
    assert np.isnan(late["bz_gsm"].iloc[0]) and late["bz_gsm"].iloc[1:].tolist() == [5.0, 6.0, 7.0, 8.0, 9.0]


def test_monitor_statistics_split_by_omni_source():
    hours = pd.date_range("2018-01-01", periods=8, freq="h")
    omni = _wind(hours)
    omni["bz_gsm"] = np.arange(8.0)
    omni["imf_spacecraft_id"] = [51.0] * 4 + [71.0] * 4
    omni["plasma_spacecraft_id"] = 52.0
    dscovr, ace = omni[SOLAR_WIND] + 1.0, omni[SOLAR_WIND] - 1.0
    reference, _ = rt.merge_primary(dscovr, ace)
    combined, both = rt.combine_monitors(dscovr, ace, reference, ["bz_gsm"])
    stats = rt.monitor_statistics(omni, {"dscovr": dscovr, "ace": ace, "mean": combined}, both)
    assert stats["bz_gsm"]["share_of_hours_both_monitors"] == 1.0
    assert stats["bz_gsm"]["all"]["dscovr"]["bias"] == 1.0 and stats["bz_gsm"]["all"]["mean"]["bias"] == 0.0
    assert set(stats["bz_gsm"]["by_omni_source"]) == {"51", "71"}
    assert stats["bz_gsm"]["by_omni_source"]["71"]["ace"]["hours"] == 4


def test_speed_source_swaps_only_the_named_columns_where_ace_reports():
    hours = pd.date_range("2018-01-01", periods=3, freq="h")
    dscovr, ace = _wind(hours), _wind(hours, 2.0)
    ace.loc[hours[1], "flow_speed"] = np.nan          # ACE speed missing: the reference speed stays
    reference, _ = rt.merge_primary(dscovr, ace)
    speed, swapped = rt.swap_source(ace, reference, rt.SPEED_SOURCE["ace_speed"])
    assert list(speed.columns) == SOLAR_WIND
    assert speed["flow_speed"].tolist() == [800.0, 400.0, 800.0]
    assert swapped["flow_speed"].tolist() == [True, False, True]
    for col in ("bz_gsm", "by_gsm", "b_mag_avg", "proton_density", "proton_temp"):
        assert (speed[col] == reference[col]).all()  # IMF, density and temperature stay DSCOVR
    assert speed.loc[hours[0], "flow_pressure"] == pytest.approx(2e-6 * 5.0 * 800.0 ** 2)
    assert speed.loc[hours[0], "electric_field"] == pytest.approx(-800.0 * -2.0 * 1e-3)
    both, _ = rt.swap_source(ace, reference, rt.SPEED_SOURCE["ace_speed_temp"])
    assert both.loc[hours[0], "proton_temp"] == 2e5 and both.loc[hours[0], "proton_density"] == 5.0


def test_speed_source_never_uses_a_later_hour():
    hours = pd.date_range("2018-01-01", periods=6, freq="h")
    dscovr = pd.DataFrame({c: np.arange(6.0) for c in SOLAR_WIND}, index=hours)
    ace = dscovr + 10.0
    reference, _ = rt.merge_primary(dscovr, ace)
    swapped, _ = rt.swap_source(ace, reference, rt.SPEED_SOURCE["ace_speed_temp"])
    changed = ace.copy()
    changed.iloc[4:] = 999.0
    again, _ = rt.swap_source(changed, rt.merge_primary(dscovr, changed)[0], rt.SPEED_SOURCE["ace_speed_temp"])
    pd.testing.assert_frame_equal(swapped.iloc[:4], again.iloc[:4])
    late = rt.delayed(swapped, 1)
    assert np.isnan(late["flow_speed"].iloc[0]) and late["flow_speed"].iloc[1:].tolist() == [10.0, 11.0, 12.0, 13.0, 14.0]
