"""The hindcast CSV download on the dashboard: made in the browser from live.js (issue #84)."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text(encoding="utf-8")


def _function(name: str) -> str:
    match = re.search(r"\n  function " + name + r"\(.*?\n  }\n", PAGE, re.S)
    assert match, f"{name} is missing from the page"
    return match.group(0)


def test_link_sits_in_the_live_card_and_starts_hidden():
    live = re.search(r'<section[^>]*id="live".*?</section>', PAGE, re.S).group(0)
    link = re.search(r'<a [^>]*id="csv-live"[^>]*>', live)
    assert link, "the download link is missing from the live section"
    assert " download=" in link.group(0) and " hidden" in link.group(0)
    assert "wireCsv(L);" in re.search(r"function renderLive\(\).*?\n  }\n", PAGE, re.S).group(0)


def test_csv_is_built_locally_without_network():
    script = _function("liveCsv") + _function("wireCsv")
    assert "fetch(" not in script
    assert "http" not in script


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_csv_has_one_row_per_hour_with_empty_cells_for_missing_values():
    payload = {"start": "2026-01-01T02:00", "hours": 3, "generated": "2026-01-01T04:20Z",
               "observed": [-20, -31, None], "gru": [-21.5, -30.2, -41.0],
               "xgb": [-25.0, None, -40.1], "persistence": [-10, -20, -31]}
    js = ("const HOUR = 3600000; const iso = (ms) => new Date(ms).toISOString();\n"
          + _function("liveCsv")
          + f"\nprocess.stdout.write(liveCsv({json.dumps(payload)}));\n")
    out = subprocess.run(["node", "-e", js], capture_output=True, check=True).stdout.decode("utf-8")
    assert out == ("time_utc,observed,gru,xgboost,persistence\r\n"
                   "2026-01-01T02:00Z,-20,-21.5,-25,-10\r\n"
                   "2026-01-01T03:00Z,-31,-30.2,,-20\r\n"
                   "2026-01-01T04:00Z,,-41,-40.1,-31\r\n")
