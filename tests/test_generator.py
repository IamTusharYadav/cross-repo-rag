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
        raw = {"conditions": [], "answer": "ok", "supporting_symbols": ["f"], "limitations": []}
        return parse(json.loads(json.dumps(raw))), "Bedrock/m"

    monkeypatch.setattr(generator.llm, "complete", complete)
    result = generator.generate("question?", [])

    assert (result.answer, result.supporting_symbols) == ("ok", ["f"])
    assert result.model_name == "Bedrock/m"
    # Bedrock rejects a schema that lacks these.
    schema = sent["json_schema"]["schema"]
    assert schema["additionalProperties"] is False
    assert sorted(schema["required"]) == ["answer", "conditions", "limitations", "supporting_symbols"]
    # The model writes in this order, so it lists the conditions before answering.
    assert list(schema["properties"])[0] == "conditions"


@pytest.mark.parametrize("answer, warned", [("`magic_refund()` runs.", True), ("It runs.", False)])
def test_names_that_are_not_in_the_code_come_with_a_warning(generator, monkeypatch, answer, warned):
    raw = {"conditions": [], "answer": answer, "supporting_symbols": [], "limitations": []}
    monkeypatch.setattr(generator.llm, "complete", lambda messages, fmt, parse: (parse(raw), "Bedrock/m"))

    limitations = generator.generate("How are refunds made?", []).limitations

    assert any("magic_refund" in text for text in limitations) == warned
    assert bool(limitations) == warned
