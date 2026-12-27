"""The answer generator's contract with the LLM cascade."""

import json

import pytest

from src.core.config import settings
from src.generation.generator import LLMGenerator


@pytest.fixture
def generator(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "BUDGET_DB_PATH", tmp_path / "budget.db")
    return LLMGenerator()


def test_answer_is_parsed_and_the_schema_is_strict_mode_safe(generator, monkeypatch):
    sent = {}

    def complete(messages, response_format, parse):
        sent.update(response_format)
        raw = {"answer": "ok", "supporting_symbols": ["f"], "limitations": []}
        return parse(json.loads(json.dumps(raw))), "Bedrock/m"

    monkeypatch.setattr(generator.llm, "complete", complete)
    result = generator.generate("question?", [])

    assert (result.answer, result.supporting_symbols) == ("ok", ["f"])
    assert result.model_name == "Bedrock/m"
    # Bedrock rejects a schema that lacks these.
    schema = sent["json_schema"]["schema"]
    assert schema["additionalProperties"] is False
    assert sorted(schema["required"]) == ["answer", "limitations", "supporting_symbols"]
