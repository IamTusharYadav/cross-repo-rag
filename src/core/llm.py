import json
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar

from openai import APIStatusError, OpenAI

from src.core.budget import DailyBudget
from src.core.config import settings
from src.core.exceptions import BudgetExceededError, LLMProviderError

logger = logging.getLogger(__name__)
T = TypeVar("T")


class LLMCascade:
    """Tries each Bedrock model in settings.LLM_CASCADE until one answers usably.

    Every LLM call in the app goes through here, so the daily budget cannot be
    bypassed.
    """

    def __init__(self, models: Optional[List[Tuple[str, str, float, float]]] = None):
        self.models = models  # None: settings.LLM_CASCADE
        self.host = f"https://bedrock-mantle.{settings.BEDROCK_REGION}.api.aws"
        # No SDK retries: they sleep on a 429 before the next model gets a turn.
        # Two timeouts must fit inside the dashboard's 90 s wait.
        self.client = (
            OpenAI(
                api_key=settings.BEDROCK_API_KEY,
                base_url=self.host,
                max_retries=0,
                timeout=40,
            )
            if settings.BEDROCK_API_KEY
            else None
        )
        self.budget = DailyBudget(
            settings.BUDGET_DB_PATH, settings.LLM_DAILY_BUDGET_USD
        )

    def complete(
        self,
        messages: List[Dict[str, str]],
        response_format: Dict[str, Any],
        parse: Callable[[Dict[str, Any]], T],
        effort: str = "medium",
    ) -> Tuple[T, str]:
        """Returns (parsed answer, "Bedrock/model").

        `parse` receives the decoded JSON; if it raises, the next model is tried.
        """
        if not self.client:
            raise LLMProviderError(
                message="The AI model is not configured on this server.",
                internal_message="BEDROCK_API_KEY is not set.",
            )

        last_error: Optional[Exception] = None
        over_budget = False
        # ~3 characters per token overestimates English and code, which is the
        # safe direction for a reservation.
        prompt_estimate = sum(len(m["content"]) for m in messages) // 3

        for model, path, usd_in, usd_out in self.models or settings.LLM_CASCADE:
            name = f"Bedrock/{model}"

            def cost(tokens_in: int, tokens_out: int) -> float:
                return (tokens_in * usd_in + tokens_out * usd_out) / 1_000_000

            reserved = cost(prompt_estimate, settings.LLM_MAX_OUTPUT_TOKENS)
            try:
                if not self.budget.reserve(reserved):
                    logger.warning(f"Skipping {name}: daily budget reached.")
                    over_budget = True
                    continue

                client = self.client.with_options(base_url=self.host + path)
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=0.0,
                    reasoning_effort=effort,
                    max_completion_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
                    response_format=response_format,
                )
                usage = response.usage
                if usage:
                    spent = cost(usage.prompt_tokens, usage.completion_tokens)
                    self.budget.settle(reserved, spent)
                    logger.info(
                        f"{name}: {usage.prompt_tokens} tokens in, "
                        f"{usage.completion_tokens} out, ${spent:.5f}"
                    )
                return parse(json.loads(response.choices[0].message.content)), name

            except Exception as e:
                # An error status means the call was rejected, not billed. After a
                # timeout we can't tell, so that reservation stays.
                if isinstance(e, APIStatusError):
                    self.budget.settle(reserved, 0.0)
                logger.warning(f"{name} failed, trying the next model: {e}")
                last_error = e

        if over_budget:
            raise BudgetExceededError()
        logger.error("All models in the LLM cascade failed.", exc_info=last_error)
        raise LLMProviderError(
            message="All AI models failed to answer. Please try again shortly.",
            internal_message=str(last_error),
        )
