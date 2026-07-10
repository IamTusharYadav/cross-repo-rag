"""Dashboard smoke checks: report parsing and page rendering (API offline is fine)."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from views import common

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_report_tables_parse():
    tables = common.load_report_tables.__wrapped__()  # bypass st.cache_data
    assert tables and len(tables) >= 3
    aggregate = tables[0]
    assert common.PRODUCTION_CONFIG in aggregate.columns
    assert "Strict MRR" in aggregate.index
    # All non-index cells parsed as numbers.
    assert aggregate.notna().all().all()


def test_dashboard_renders_without_backend():
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
    assert len(at.metric) == 4  # overview KPI row
