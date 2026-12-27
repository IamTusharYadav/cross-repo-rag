"""Bedrock model cascade, using the real OpenAI client over a fake network."""

import functools
import json

import httpx
import openai
import pytest

from src.core import llm
from src.core.config import settings
from src.core.exceptions import BudgetExceededError, LLMProviderError

def _completion(content='{"ok": true}', prompt=1000, completion=1000):
    return httpx.Response(
        200,
        json={
            "id": "c1",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": content},
                }
            ],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
            },
        },
    )


RATE_LIMITED = httpx.Response(429, json={"error": {"message": "slow down"}})


@pytest.fixture
def network(monkeypatch, tmp_path):
    """Set network.replies[model]; read network.requests for what was sent."""

    class Network:
        def __init__(self):
            self.replies, self.requests = {}, []

        def handle(self, request):
            self.requests.append(request)
            reply = self.replies[json.loads(request.content)["model"]]
            if isinstance(reply, Exception):
                raise reply
            return reply

        def urls(self):
            return [str(r.url) for r in self.requests]

    net = Network()
    http_client = httpx.Client(transport=httpx.MockTransport(net.handle))
    monkeypatch.setattr(
        llm, "OpenAI", functools.partial(openai.OpenAI, http_client=http_client)
    )
    monkeypatch.setattr(settings, "BEDROCK_API_KEY", "bedrock-key")
    monkeypatch.setattr(settings, "BEDROCK_REGION", "eu-central-1")
    monkeypatch.setattr(settings, "BUDGET_DB_PATH", tmp_path / "budget.db")
    monkeypatch.setattr(settings, "LLM_DAILY_BUDGET_USD", 0.50)
    monkeypatch.setattr(
        settings,
        "LLM_CASCADE",
        [("first", "/openai/v1", 0.10, 0.40), ("second", "/v1", 0.20, 0.79)],
    )
    return net


def _ask(cascade):
    return cascade.complete(
        [{"role": "user", "content": "hi"}], {"type": "json_object"}, lambda raw: raw
    )


def test_first_model_answers_and_is_charged(network):
    network.replies = {"first": _completion()}
    cascade = llm.LLMCascade()

    assert _ask(cascade) == ({"ok": True}, "Bedrock/first")
    assert network.requests[0].headers["authorization"] == "Bearer bedrock-key"
    # 1,000 tokens in at $0.10/M + 1,000 out at $0.40/M
    assert cascade.budget.spent_today() == pytest.approx(0.0005)


def test_rate_limited_model_hands_over_without_retrying(network):
    network.replies = {"first": RATE_LIMITED, "second": _completion()}
    cascade = llm.LLMCascade()

    assert _ask(cascade) == ({"ok": True}, "Bedrock/second")
    # Bedrock serves some models under /openai/v1 and others under /v1.
    host = "https://bedrock-mantle.eu-central-1.api.aws"
    assert network.urls() == [
        f"{host}/openai/v1/chat/completions",
        f"{host}/v1/chat/completions",
    ]
    # Only the call that was answered is charged, at its own price.
    assert cascade.budget.spent_today() == pytest.approx(0.00099)


def test_output_length_is_capped_and_reasoning_is_explicit(network):
    # Gemma scores below gpt-oss without reasoning, and AWS documents no default.
    network.replies = {"first": _completion()}
    _ask(llm.LLMCascade())
    body = json.loads(network.requests[0].content)
    assert body["max_completion_tokens"] == settings.LLM_MAX_OUTPUT_TOKENS
    assert body["reasoning_effort"] == "medium"


def test_unusable_answer_is_charged_and_the_next_model_tried(network):
    network.replies = {"first": _completion("not json"), "second": _completion()}
    cascade = llm.LLMCascade()
    assert _ask(cascade)[1] == "Bedrock/second"
    assert cascade.budget.spent_today() == pytest.approx(0.0005 + 0.00099)


def test_spent_budget_stops_every_call(network, monkeypatch):
    monkeypatch.setattr(settings, "LLM_DAILY_BUDGET_USD", 0.0)
    with pytest.raises(BudgetExceededError):
        _ask(llm.LLMCascade())
    assert network.requests == []


def test_rejected_calls_are_refunded(network):
    network.replies = {"first": RATE_LIMITED, "second": RATE_LIMITED}
    cascade = llm.LLMCascade()
    with pytest.raises(LLMProviderError):
        _ask(cascade)
    assert cascade.budget.spent_today() == 0


def test_timed_out_call_keeps_its_reservation(network):
    # Bedrock may have finished, and billed, an answer we never received.
    network.replies = {"first": httpx.ReadTimeout("slow"), "second": RATE_LIMITED}
    cascade = llm.LLMCascade()
    with pytest.raises(LLMProviderError):
        _ask(cascade)
    assert cascade.budget.spent_today() > 0


def test_missing_key_fails_cleanly_without_calling_anyone(network, monkeypatch):
    monkeypatch.setattr(settings, "BEDROCK_API_KEY", None)
    with pytest.raises(LLMProviderError):
        _ask(llm.LLMCascade())
    assert network.requests == []
