"""The agents panel on the dashboard: read at view time from the public GitHub API, hidden until it works (issue #74)."""
import re
from pathlib import Path

PAGE = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text(encoding="utf-8")


def _section() -> str:
    match = re.search(r'<section[^>]*id="agents".*?</section>', PAGE, re.S)
    assert match, "the agents section is missing"
    return match.group(0)


def _script() -> str:
    match = re.search(r"// ---------- agents panel ----------.*?\n  }\n", PAGE, re.S)
    assert match, "the agents panel script is missing"
    return match.group(0)


def test_section_starts_hidden_and_is_reachable_from_the_top_bar():
    assert re.match(r'<section[^>]*\bhidden\b', _section())
    assert '<a class="sec" href="#agents">' in PAGE


def test_reads_the_public_api_without_a_token():
    script = _script()
    urls = re.findall(r'"(https://api\.github\.com/[^"]+)"', script)
    assert urls == ["https://api.github.com/repos/makio-san/oculstorm/pulls?state=closed&sort=updated&direction=desc&per_page=50"]
    assert "Authorization" not in script and "Bearer" not in script and "ghp_" not in script


def test_lists_only_merged_agent_branches_and_shows_the_section_only_on_success():
    script = _script()
    assert "p.merged_at" in script and r"/^agents\//" in script
    assert script.count('$("agents").hidden = false') == 1
    assert script.index("if (!res.ok) return;") < script.index('$("agents").hidden = false')
    assert "catch" in script and "AbortController" in script


def test_api_text_is_never_parsed_as_html():
    assert "innerHTML" not in _script()
    assert "insertAdjacentHTML" not in _script()


def test_panel_is_called_on_load():
    assert "\n  renderAgents();\n})();" in PAGE
