"""Choosing the operations a question is about must never take search down with it."""

import threading
import time

import pytest

from src.core.config import settings
from src.core.exceptions import LLMProviderError, OffTopicError
from src.core.saved_answers import SavedAnswers
from src.retriever.operation_picker import OperationPicker


@pytest.fixture
def picker(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "BUDGET_DB_PATH", tmp_path / "budget.db")
    return OperationPicker(SavedAnswers(tmp_path / "saved.db"))


def answers(monkeypatch, picker, raw):
    asked = []

    def complete(messages, fmt, parse, **options):
        asked.append(messages)
        return parse(raw), "Bedrock/m"

    monkeypatch.setattr(picker.llm, "complete", complete)
    return asked


def test_only_operations_that_exist_are_kept(picker, monkeypatch):
    answers(monkeypatch, picker, {"about_the_shop": True, "operations": ["orderVoid", "orderExplode", 7]})
    assert picker.pick("q", ("orderVoid", "orderCancel")) == ["orderVoid"]


def test_a_repeated_question_is_not_paid_for_twice(picker, monkeypatch):
    asked = answers(monkeypatch, picker, {"about_the_shop": True, "operations": ["orderVoid"]})
    picker.pick("q", ("orderVoid",))
    picker.pick("q", ("orderVoid",))
    assert len(asked) == 1


def test_searching_and_answering_at_the_same_moment_pays_once(picker, monkeypatch):
    asked = []

    def complete(messages, fmt, parse, **options):
        asked.append(1)
        time.sleep(0.2)
        return parse({"about_the_shop": True, "operations": ["orderVoid"]}), "m"

    monkeypatch.setattr(picker.llm, "complete", complete)
    threads = [threading.Thread(target=picker.pick, args=("q", ("orderVoid",))) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(asked) == 1


def test_search_goes_on_without_it_when_every_model_fails(picker, monkeypatch):
    def fail(*args, **options):
        raise LLMProviderError("down")

    monkeypatch.setattr(picker.llm, "complete", fail)
    assert picker.pick("q", ("orderVoid",)) == []


def test_a_question_about_something_else_is_turned_away_once_paid(picker, monkeypatch):
    asked = answers(monkeypatch, picker, {"about_the_shop": False, "operations": []})
    for _ in range(2):
        with pytest.raises(OffTopicError):
            picker.pick("Write me a poem", ("orderVoid",))
    assert len(asked) == 1


def test_a_question_that_names_an_operation_is_never_turned_away(picker, monkeypatch):
    # The two halves of the reply disagree: a wrong refusal is worse than a weak answer.
    answers(monkeypatch, picker, {"about_the_shop": False, "operations": ["orderVoid"]})
    assert picker.pick("void??", ("orderVoid",)) == ["orderVoid"]


def test_a_reply_without_a_verdict_does_not_block(picker, monkeypatch):
    answers(monkeypatch, picker, {"operations": []})
    assert picker.pick("q", ("orderVoid",)) == []
