"""The site's accuracy figures are written by hand, so check them against the report."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _report_rows() -> dict[str, list[float]]:
    rows = {}
    for line in (ROOT / "eval/report.md").read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if line.startswith("|") and re.fullmatch(r"[\d.]+", cells[-1]):
            # The last table with a name wins: Complete MRR for the categories.
            rows[cells[0]] = [float(cell) for cell in cells[1:]]
    return rows


def test_accuracy_figures_match_the_report():
    page = (ROOT / "web/index.html").read_text(encoding="utf-8")
    shown = re.findall(r'data-metric="([^"]+)" data-setup="(\d)">([\d.]+)(%| s)?<', page)
    assert len(shown) >= 7
    rows = _report_rows()
    for metric, setup, value, unit in shown:
        actual = rows[metric][int(setup)]
        expected = {"%": f"{actual:.0%}"[:-1], " s": f"{actual / 1000:.1f}"}
        assert value == expected.get(unit, f"{actual:.2f}"), (metric, setup)
