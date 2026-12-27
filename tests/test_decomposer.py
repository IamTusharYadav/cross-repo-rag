"""Query decomposition must never take retrieval down with it."""

import pytest

from src.core.config import settings
from src.core.exceptions import LLMProviderError
from src.retriever.query_decomposer import QueryDecomposer


@pytest.fixture
def decomposer(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "BUDGET_DB_PATH", tmp_path / "budget.db")
    monkeypatch.setattr(settings, "INDEXED_REPOS", ["fastapi", "qdrant-client"])
    return QueryDecomposer()


def test_keeps_only_known_repos_with_a_query(decomposer, monkeypatch):
    raw = {"fastapi": " lifespan ", "qdrant-client": "", "django": "views"}
    monkeypatch.setattr(
        decomposer.llm, "complete", lambda messages, fmt, parse: (parse(raw), "Bedrock/m")
    )
    assert decomposer.decompose("q") == {"fastapi": "lifespan"}


def test_falls_back_to_the_raw_query_when_every_provider_fails(decomposer, monkeypatch):
    def fail(*args):
        raise LLMProviderError("down")

    monkeypatch.setattr(decomposer.llm, "complete", fail)
    assert decomposer.decompose("q") == {}
