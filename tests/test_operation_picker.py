"""Choosing the operations a question is about must never take search down with it."""

import pytest

from src.core.config import settings
from src.core.exceptions import LLMProviderError
from src.retriever.operation_picker import OperationPicker


@pytest.fixture
def picker(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "BUDGET_DB_PATH", tmp_path / "budget.db")
    return OperationPicker()


def answers(monkeypatch, picker, raw):
    asked = []

    def complete(messages, fmt, parse, **options):
        asked.append(messages)
        return parse(raw), "Bedrock/m"

    monkeypatch.setattr(picker.llm, "complete", complete)
    return asked


def test_only_operations_that_exist_are_kept(picker, monkeypatch):
    answers(monkeypatch, picker, {"operations": ["orderVoid", "orderExplode", 7]})
    assert picker.pick("q", ("orderVoid", "orderCancel")) == ["orderVoid"]


def test_a_repeated_question_is_not_paid_for_twice(picker, monkeypatch):
    asked = answers(monkeypatch, picker, {"operations": ["orderVoid"]})
    picker.pick("q", ("orderVoid",))
    picker.pick("q", ("orderVoid",))
    assert len(asked) == 1


def test_search_goes_on_without_it_when_every_model_fails(picker, monkeypatch):
    def fail(*args, **options):
        raise LLMProviderError("down")

    monkeypatch.setattr(picker.llm, "complete", fail)
    assert picker.pick("q", ("orderVoid",)) == []
