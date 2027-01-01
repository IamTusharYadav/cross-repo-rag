"""The site's accuracy figures are written by hand, so check them against the report."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_accuracy_figures_match_the_report():
    page = (ROOT / "web/index.html").read_text(encoding="utf-8")
    report = (ROOT / "eval/saleor_report.md").read_text(encoding="utf-8")
    scores = dict(re.findall(r"^\| `(\w+)`: .*\| \**(\d+/\d+)\** \|$", report, re.M))
    shown = re.findall(r'data-score="(\w+)">([^<]+)<', page)
    assert {name for name, _ in shown} == set(scores) == {"facts", "right", "code", "code_before", "code_hybrid", "turned_away"}
    assert all(value == scores[name] for name, value in shown)
