"""A truncated NOAA download must be retried, not cost the hour its logged forecast (issue 75)."""
import io
import json

import pytest

from oculstorm import live


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _serve(monkeypatch, bodies):
    calls = []

    def urlopen(request, timeout):
        calls.append(request.full_url)
        return _Response(bodies[len(calls) - 1])

    monkeypatch.setattr(live.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(live.time, "sleep", lambda s: None)
    return calls


def test_truncated_json_is_downloaded_again(monkeypatch):
    whole = json.dumps([["time_tag", "speed"], ["2026-11-30T06:00:00Z", "400"]]).encode()
    calls = _serve(monkeypatch, [whole[: len(whole) // 2], whole])
    assert live._get(live.SOLAR_WIND_URL) == [["time_tag", "speed"], ["2026-11-30T06:00:00Z", "400"]]
    assert len(calls) == 2


def test_gives_up_after_the_last_attempt(monkeypatch):
    calls = _serve(monkeypatch, [b'[["a"] ["b"]]'] * 3)
    with pytest.raises(json.JSONDecodeError):
        live._get(live.SOLAR_WIND_URL, attempts=3)
    assert len(calls) == 3
