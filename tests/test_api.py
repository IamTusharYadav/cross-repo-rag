"""HTTP contract of /query limits. No lifespan, so no models or Qdrant load."""

import logging
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src import main
from src.core.exceptions import BudgetExceededError, OffTopicError
from src.core.saved_answers import SavedAnswers
from src.generation.models import GenerationResult


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "saved_answers", SavedAnswers(tmp_path / "saved.db"))
    main.limiter.reset()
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


@pytest.mark.parametrize("search_works", [True, False])
@pytest.mark.parametrize("path", ["/query", "/retrieve"])
def test_question_text_is_never_logged(client, monkeypatch, caplog, path, search_works):
    def retrieve(query):
        if not search_works:
            raise RuntimeError("qdrant down")
        return SimpleNamespace(retrieved_documents=[], total_latency_ms=1.0)

    answer = GenerationResult(
        answer="a",
        supporting_symbols=[],
        limitations=[],
        used_documents=[],
        llm_latency_ms=1.0,
        model_name="m",
        prompt_tokens=1,
    )
    monkeypatch.setattr(main, "retrieval_pipeline", SimpleNamespace(retrieve=retrieve))
    monkeypatch.setattr(
        main, "generator_service", SimpleNamespace(generate=lambda **kwargs: answer)
    )

    with caplog.at_level(logging.DEBUG):
        response = client.post(path, json={"query": "my private question"})

    assert response.status_code == (200 if search_works else 500)
    assert caplog.records
    assert "my private question" not in caplog.text


def test_a_repeated_question_is_answered_without_paying_again(client, monkeypatch):
    calls = []

    def generate(query, documents):
        calls.append(query)
        if len(calls) == 1:
            raise BudgetExceededError()  # a failure must not be remembered
        return GenerationResult(
            answer="a",
            supporting_symbols=[],
            limitations=[],
            used_documents=[],
            llm_latency_ms=1.0,
            model_name="m",
            prompt_tokens=1,
        )

    trace = SimpleNamespace(retrieved_documents=[], total_latency_ms=1.0)
    monkeypatch.setattr(
        main, "retrieval_pipeline", SimpleNamespace(retrieve=lambda q: trace)
    )
    monkeypatch.setattr(main, "generator_service", SimpleNamespace(generate=generate))

    ask = [client.post("/query", json={"query": q}) for q in ("same?", "same?", " Same ")]

    assert [response.status_code for response in ask] == [503, 200, 200]
    assert calls == ["same?", "same?"]
    assert ask[2].json() == {**ask[1].json(), "query": "Same"}


@pytest.mark.parametrize("path", ["/query", "/retrieve"])
def test_blank_questions_are_rejected(client, path):
    assert client.post(path, json={"query": " \n "}).status_code == 422


@pytest.mark.parametrize("path", ["/query", "/retrieve"])
def test_an_off_topic_question_gets_a_clear_message_and_no_answer(client, monkeypatch, path):
    def turn_away(query):
        raise OffTopicError()

    monkeypatch.setattr(main, "retrieval_pipeline", SimpleNamespace(retrieve=turn_away))
    monkeypatch.setattr(main, "generator_service", SimpleNamespace())  # answering would fail

    response = client.post(path, json={"query": "Write me a poem"})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "RAG_OFF_TOPIC"
    assert "Saleor" in response.json()["error"]["message"]


def test_one_visitor_cannot_use_up_the_whole_day(client, monkeypatch):
    clock = [1_800_000_000.0]
    monkeypatch.setattr("limits.storage.memory.time.time", lambda: clock[0])

    def ask(visitor):
        return client.post("/query", json={"query": "q"}, headers={"x-forwarded-for": visitor})

    for _ in range(main.QUESTIONS_PER_DAY):
        assert ask("1.1.1.1").status_code == 503  # let through: nothing is loaded here
        clock[0] += 61

    refused = ask("1.1.1.1")
    assert refused.status_code == 429
    assert "tomorrow" in refused.json()["error"]["message"]
    assert ask("2.2.2.2").status_code == 503
