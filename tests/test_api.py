"""HTTP contract of /query limits. No lifespan, so no models or Qdrant load."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src import main
from src.core.exceptions import BudgetExceededError


@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.mark.parametrize("path", ["/query", "/retrieve"])
def test_questions_over_1000_characters_are_rejected(client, path):
    assert client.post(path, json={"query": "a" * 1001}).status_code == 422
    # At the limit it passes validation and reaches the "not initialized" check.
    assert client.post(path, json={"query": "a" * 1000}).status_code == 503


def test_spent_budget_gives_a_clear_response(client, monkeypatch):
    def over_budget(query, documents):
        raise BudgetExceededError()

    trace = SimpleNamespace(retrieved_documents=[], total_latency_ms=1.0)
    monkeypatch.setattr(
        main, "retrieval_pipeline", SimpleNamespace(retrieve=lambda q: trace)
    )
    monkeypatch.setattr(main, "generator_service", SimpleNamespace(generate=over_budget))

    response = client.post("/query", json={"query": "q"})

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "RAG_BUDGET_REACHED"
