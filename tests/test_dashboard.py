"""Dashboard checks: report parsing, source labels, and the ask flow (no API needed)."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from views import ask, common

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHUNK = {
    "repo": "qdrant-client",
    "file_path": "qdrant-client/qdrant_client/async_qdrant_client.py",
    "symbol_name": "AsyncQdrantClient::close",
    "start_line": 158,
    "end_line": 165,
    "language": "python",
    "chunk_text": (
        "File: qdrant-client/qdrant_client/async_qdrant_client.py\nMethod: close\n"
        + "-" * 40
        + "\n\nasync def close(self): ..."
    ),
}
ANSWER = {
    "answer": "Close it after the yield.",
    "supporting_symbols": [],
    "limitations": [],
    "used_documents": [CHUNK],
    "llm_latency_ms": 2000.0,
    "total_pipeline_latency_ms": 2500.0,
    "model_name": "Bedrock/google.gemma-4-31b",
    "prompt_tokens": 100,
}


@pytest.fixture
def app(monkeypatch):
    """The real app with a fake API; app.asked lists the paid questions sent."""
    asked = []

    def api_post(path, payload, timeout=30):
        asked.append(payload["query"])
        return {**ANSWER, "query": payload["query"]}

    monkeypatch.setattr(common, "api_post", api_post)
    monkeypatch.setattr(common, "get_health", lambda: "healthy")
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()
    return SimpleNamespace(at=at, asked=asked)


def _button(at, label):
    return next(b for b in at.button if b.label == label)


def test_report_tables_parse():
    tables = common.load_report_tables.__wrapped__()  # bypass st.cache_data
    assert tables and len(tables) >= 3
    aggregate = tables[0]
    assert common.PRODUCTION_CONFIG in aggregate.columns
    assert "Strict MRR" in aggregate.index
    # All non-index cells parsed as numbers.
    assert aggregate.notna().all().all()


def test_home_page_is_the_question_box(app):
    assert not app.at.exception
    assert len(app.at.text_input) == 1
    assert _button(app.at, ask.EXAMPLES[0])


def test_an_example_question_shows_its_answer(app):
    _button(app.at, ask.EXAMPLES[0]).click().run()
    assert not app.at.exception
    assert app.at.title[0].value == ask.EXAMPLES[0]
    assert "Close it after the yield." in [m.value for m in app.at.markdown]


def test_reopening_an_earlier_answer_does_not_pay_for_it_again(app):
    app.at.text_input[0].set_value("first question")
    _button(app.at, "Ask").click().run()
    app.at.text_input[0].set_value("second question")
    _button(app.at, "Ask").click().run()

    _button(app.at, "first question").click().run()

    assert app.at.title[0].value == "first question"
    assert app.asked == ["first question", "second question"]


@pytest.mark.parametrize("page", ["search", "accuracy", "how_it_works"])
def test_other_pages_render_without_the_api(page):
    script = f"from views import {page}\n{page}.page()"
    at = AppTest.from_string(script, default_timeout=30).run()
    assert not at.exception
    assert at.title


def test_source_labels_are_readable():
    source = common.describe_source(CHUNK)
    assert source["symbol"] == "AsyncQdrantClient.close"
    assert source["path"] == "qdrant_client/async_qdrant_client.py"
    assert source["code"] == "async def close(self): ..."
    assert source["url"] == (
        "https://github.com/qdrant/qdrant-client/blob/HEAD/"
        "qdrant_client/async_qdrant_client.py"
    )


def test_docs_section_labels_drop_the_anchor_markup():
    chunk = {**CHUNK, "symbol_name": "`shutdown` event { #shutdown-event }"}
    assert common.describe_source(chunk)["symbol"] == "shutdown event"


def test_api_error_message_reaches_the_user(monkeypatch):
    # A spent budget is also a 503, but it is not "still starting up".
    body = {"success": False, "error": {"message": "Daily budget reached."}}
    reply = SimpleNamespace(status_code=503, json=lambda: body, text="")
    monkeypatch.setattr(common.requests, "post", lambda *a, **k: reply)
    with pytest.raises(common.APIError, match="Daily budget reached."):
        common.api_post("/query", {"query": "q"})


def test_unreachable_api_message_hides_internal_addresses(monkeypatch):
    def refuse(*args, **kwargs):
        raise common.requests.ConnectionError

    monkeypatch.setattr(common.requests, "post", refuse)
    with pytest.raises(common.APIError) as error:
        common.api_post("/query", {"query": "q"})
    assert common.API_URL not in str(error.value)
