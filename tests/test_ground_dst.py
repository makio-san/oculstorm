"""Ground magnetometer rebuild of the newest Dst hour (issue 119): causality and the small helpers."""
import io
import json
import urllib.error

import numpy as np
import pandas as pd
import pytest

from oculstorm import ground_dst
from oculstorm.ground_dst import (clean_change, dipole_latitude, fit_scale, hourly_change, hourly_mean, inverse_variance_weight, kyoto_change,
                                  rebuild, remove_sq, station_change)


def minutes(hours: int = 48, seed: int = 0) -> pd.Series:
    index = pd.date_range("2018-03-01", periods=hours * 60, freq="min")
    return pd.Series(np.random.default_rng(seed).normal(size=len(index)).cumsum(), index=index)


def rebuilt_from(series: pd.Series, settled: pd.Series) -> pd.Series:
    return rebuild(settled, hourly_change(hourly_mean(series)), 1.3)


def test_hourly_mean_uses_the_minutes_of_its_own_hour():
    m = minutes(3)
    hourly = hourly_mean(m)
    assert hourly.index[1] == pd.Timestamp("2018-03-01 01:00")
    assert hourly.iloc[1] == pytest.approx(m["2018-03-01 01:00":"2018-03-01 01:59"].mean())


def test_hourly_mean_needs_enough_minutes():
    m = minutes(2)
    m.iloc[:20] = np.nan  # hour 0 keeps 40 minutes
    hourly = hourly_mean(m)
    assert np.isnan(hourly.iloc[0]) and np.isfinite(hourly.iloc[1])


def test_rebuilt_hour_ignores_every_minute_after_its_end():
    m = minutes(48)
    hours = pd.date_range("2018-03-01", periods=48, freq="h")
    settled = pd.Series(np.random.default_rng(1).normal(-10, 5, size=48), index=hours)
    base = rebuilt_from(m, settled)
    for t in (5, 20, 46):
        end = hours[t] + pd.Timedelta(hours=1)
        changed = m.copy()
        changed[changed.index >= end] += 500.0
        assert rebuilt_from(changed, settled).iloc[: t + 1].equals(base.iloc[: t + 1])
        # a minute inside hour t does change it
        inside = m.copy()
        inside[hours[t] + pd.Timedelta(minutes=30)] += 600.0
        assert rebuilt_from(inside, settled).iloc[t] != base.iloc[t]


def test_rebuilt_hour_ignores_the_settled_value_of_its_own_hour_and_later():
    m = minutes(24)
    hours = pd.date_range("2018-03-01", periods=24, freq="h")
    settled = pd.Series(np.arange(24, dtype=float), index=hours)
    base = rebuilt_from(m, settled)
    t = 10
    changed = settled.copy()
    changed.iloc[t:] += 99.0
    assert rebuilt_from(m, changed).iloc[: t + 1].equals(base.iloc[: t + 1])


def test_rebuild_with_an_exact_change_recovers_the_settled_hour():
    hours = pd.date_range("2018-03-01", periods=10, freq="h")
    settled = pd.Series(np.linspace(-5, -40, 10), index=hours)
    change = (settled - settled.shift(1)) / 2.0
    out = rebuild(settled, change, 2.0)
    assert np.isnan(out.iloc[0])
    np.testing.assert_allclose(out.iloc[1:], settled.iloc[1:])


def test_remove_sq_reads_only_earlier_days():
    hours = pd.date_range("2018-03-01", periods=24 * 40, freq="h")
    change = pd.Series(np.random.default_rng(2).normal(size=len(hours)), index=hours)
    base = remove_sq(change, days=5)
    t = 24 * 30 + 7
    later = change.copy()
    later.iloc[t:] += 100.0
    out = remove_sq(later, days=5)
    pd.testing.assert_series_equal(out.iloc[:t], base.iloc[:t])
    assert out.iloc[t] == pytest.approx(base.iloc[t] + 100.0)  # its own change moves, the Sq estimate does not


def test_remove_sq_cancels_a_repeating_daily_change():
    hours = pd.date_range("2018-03-01", periods=24 * 10, freq="h")
    daily = pd.Series(np.tile(np.sin(np.arange(24) / 24 * 2 * np.pi) * 5, 10), index=hours)
    np.testing.assert_allclose(remove_sq(daily, days=3).iloc[24:], 0.0, atol=1e-12)


def test_clean_change_drops_spikes_only():
    change = pd.Series([1.0, -49.0, 51.0, -300.0, np.nan])
    out = clean_change(change, limit=50.0)
    assert out.iloc[:2].tolist() == [1.0, -49.0] and out.iloc[2:].isna().all()


def test_station_change_divides_by_the_cosine_and_skips_missing_stations():
    hours = pd.date_range("2018-03-01", periods=3, freq="h")
    changes = {"A": pd.Series([1.0, np.nan, 2.0], index=hours), "B": pd.Series([3.0, 4.0, np.nan], index=hours)}
    out = station_change(changes, {"A": 60.0, "B": 0.0})
    np.testing.assert_allclose(out.to_numpy(), [(2.0 + 3.0) / 2, 4.0, 4.0])


def test_fit_scale_and_inverse_variance_weight():
    x = np.array([1.0, -2.0, 3.0, np.nan])
    assert fit_scale(2.5 * x, x) == pytest.approx(2.5)
    assert fit_scale([1.0], [0.0]) == 0.0
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 5000), rng.normal(0, 2, 5000)
    assert inverse_variance_weight(a, b) == pytest.approx(0.8, abs=0.02)


def test_dipole_latitude_of_the_dst_stations():
    assert dipole_latitude(80.5, -72.7) == pytest.approx(90.0)
    lat = {name: dipole_latitude(*ground_dst.STATIONS[name]) for name in ground_dst.STATIONS}
    assert 15 < lat["HON"] < 25 and 25 < lat["SJG"] < 32 and 0 < lat["GUA"] < 12


def test_fetch_minutes_parses_nulls_and_treats_404_as_missing(monkeypatch):
    start, end = pd.Timestamp("2019-10-01"), pd.Timestamp("2019-10-01 00:04")
    payload = {"times": [f"2019-10-01T00:0{i}:00.000Z" for i in range(4)],
               "values": [{"id": "UX3", "values": [1.0, None, 3.0, 4.0]}]}
    monkeypatch.setattr(ground_dst.urllib.request, "urlopen", lambda request, timeout: io.BytesIO(json.dumps(payload).encode()))
    out = ground_dst.fetch_minutes("USGS", "UX3", start, end)
    assert len(out) == 4 and np.isnan(out.iloc[1]) and out.iloc[3] == 4.0

    def missing(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", None, None)

    monkeypatch.setattr(ground_dst.urllib.request, "urlopen", missing)
    out = ground_dst.fetch_minutes("HON", "H", start, end)
    assert len(out) == 4 and out.isna().all()


def test_parse_labels_offset_sample_times_with_their_minute():
    payload = {"times": ["2018-03-01T00:00:35.909Z", "2018-03-01T00:01:35.909Z", "2018-03-01T00:59:35.909Z"],
               "values": [{"id": "H", "values": [1.0, None, 3.0]}]}
    series = ground_dst._parse(payload, "H")
    index = pd.date_range("2018-03-01", periods=60, freq="min")
    on_grid = series.reindex(index)
    assert on_grid.iloc[0] == 1.0 and np.isnan(on_grid.iloc[1]) and on_grid.iloc[59] == 3.0


# Issue 140: Kyoto station set from INTERMAGNET GIN and the Kyoto normalisation.

def test_hourly_mean_can_stop_at_an_earlier_minute():
    m = minutes(2)
    hourly = hourly_mean(m, last_minute=50)
    assert hourly.iloc[0] == pytest.approx(m["2018-03-01 00:00":"2018-03-01 00:50"].mean())
    late = m.copy()
    late[late.index.minute > 50] += 1000.0
    pd.testing.assert_series_equal(hourly_mean(late, last_minute=50), hourly)


def test_kyoto_change_divides_the_mean_change_by_the_mean_cosine_of_the_stations_present():
    hours = pd.date_range("2018-03-01", periods=3, freq="h")
    changes = {"A": pd.Series([1.0, np.nan, 2.0], index=hours), "B": pd.Series([3.0, 4.0, np.nan], index=hours),
               "C": pd.Series([np.nan, np.nan, np.nan], index=hours)}
    out = kyoto_change(changes, {"A": 60.0, "B": 0.0, "C": 30.0})
    np.testing.assert_allclose(out.to_numpy(), [(1.0 + 3.0) / 2 / ((0.5 + 1.0) / 2), 4.0 / 1.0, 2.0 / 0.5])
    none = kyoto_change({"A": pd.Series([np.nan], index=hours[:1])}, {"A": 10.0})
    assert np.isnan(none.iloc[0])


def test_kyoto_rebuild_ignores_every_minute_after_its_end():
    hours = pd.date_range("2018-03-01", periods=48, freq="h")
    raw = {"KAK": minutes(48, 3), "HON": minutes(48, 4)}
    latitudes = {"KAK": 28.0, "HON": 22.0}
    settled = pd.Series(np.random.default_rng(5).normal(-10, 5, size=48), index=hours)

    def rebuilt(series: dict) -> pd.Series:
        last = {"KAK": 50, "HON": 59}
        changes = {n: hourly_change(hourly_mean(s, last_minute=last[n])) for n, s in series.items()}
        return rebuild(settled, kyoto_change(changes, latitudes), 1.0)

    base = rebuilt(raw)
    for t in (3, 30, 46):
        end = hours[t] + pd.Timedelta(hours=1)
        changed = {n: s.where(s.index < end, s + 700.0) for n, s in raw.items()}
        assert rebuilt(changed).iloc[: t + 1].equals(base.iloc[: t + 1])
        kak_late = dict(raw, KAK=raw["KAK"].copy())
        kak_late["KAK"][hours[t] + pd.Timedelta(minutes=55)] += 900.0  # after t:50, unseen live
        assert rebuilt(kak_late).iloc[: t + 1].equals(base.iloc[: t + 1])


def test_parse_gin_builds_h_from_x_and_y_and_drops_missing_markers():
    payload = {"datetime": ["2018-03-01T00:00:00.000Z", "2018-03-01T00:01:00.000Z", "2018-03-01T00:02:00.000Z"],
               "X": [3.0, None, 99999.0], "Y": [4.0, 1.0, 1.0], "Z": [0.0, 0.0, 0.0]}
    out = ground_dst._parse_gin(payload)
    assert out.iloc[0] == pytest.approx(5.0) and out.iloc[1:].isna().all()
    assert ground_dst._parse_gin({"datetime": payload["datetime"], "H": [7.0, 8.0, None]}).iloc[1] == 8.0


def test_fetch_gin_month_reads_one_month_and_its_data_type(monkeypatch):
    seen = []
    times = [f"2018-02-01T00:0{i}:00.000Z" for i in range(3)]
    payload = {"datetime": times, "@info": {"data_type": "definitive"}, "X": [3.0, 6.0, None], "Y": [4.0, 8.0, 1.0]}

    def answer(request, timeout):
        seen.append(request.full_url)
        return io.BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr(ground_dst.urllib.request, "urlopen", answer)
    out, kind = ground_dst.fetch_gin_month("KAK", pd.Timestamp("2018-02-01"))
    assert kind == "definitive" and len(out) == 28 * 24 * 60
    assert out.iloc[0] == pytest.approx(5.0) and out.iloc[1] == pytest.approx(10.0) and out.iloc[2:].isna().all()
    assert "observatoryIagaCode=KAK" in seen[0] and "dataStartDate=2018-02-01" in seen[0] and "dataDuration=28" in seen[0]


def test_kyoto_stations_have_kyoto_dipole_latitudes():
    lat = {name: dipole_latitude(*ground_dst.STATIONS_KYOTO[name]) for name in ground_dst.STATIONS_KYOTO}
    assert 25 < lat["KAK"] < 31 and 18 < lat["HON"] < 25 and 25 < lat["SJG"] < 31 and -37 < lat["HER"] < -31
