import json
import time
import logging
from abc import ABC, abstractmethod
from typing import List

from groq import Groq
from cerebras.cloud.sdk import Cerebras

from src.core.config import settings
from src.core.exceptions import LLMProviderError
from src.retriever.models import RetrievedDocument
from src.generation.models import LLMReasoningOutput, GenerationResult
from src.generation.prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)


class BaseGenerator(ABC):
    @abstractmethod
    def generate(
        self, query: str, documents: List[RetrievedDocument]
    ) -> GenerationResult:
        pass


class LLMGenerator(BaseGenerator):
    """
    Generator that uses Groq as the primary engine and falls back to Cerebras
    if rate limits are hit or an API goes down.
    """

    def __init__(self):
        groq_key = settings.GROQ_API_KEY
        cerebras_key = settings.CEREBRAS_API_KEY

        # Initialize standard OpenAI-compatible clients
        self.groq_client = Groq(api_key=groq_key) if groq_key else None
        self.cerebras_client = Cerebras(api_key=cerebras_key) if cerebras_key else None

        self.prompt_builder = PromptBuilder(max_context_tokens=4000)

        # The Fallback Cascade: (Provider Name, Client Instance, Model ID)
        self.cascade = [
            ("Groq", self.groq_client, "qwen/qwen3-32b"),  # Primary
            ("Cerebras", self.cerebras_client, "gpt-oss-120b"),  # Fallback 1
            ("Cerebras", self.cerebras_client, "gemma-4-31b"),  # Fallback 2
        ]

    def generate(
        self, query: str, documents: List[RetrievedDocument]
    ) -> GenerationResult:
        start_time = time.perf_counter()

        # Budget tokens and extract strictly used documents
        system_msg = self.prompt_builder.build_system_instruction()

        user_msg, used_docs, prompt_tokens = self.prompt_builder.build_context(
            query, documents
        )

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

        last_error = None

        # Iterate through the model cascade
        for provider_name, client, model_id in self.cascade:
            if not client:
                logger.warning(
                    f"Skipping {provider_name} ({model_id}) - API Key not initialized."
                )
                continue

            try:
                logger.info(f"Attempting generation with {provider_name} -> {model_id}")

                # Both Groq and Cerebras support the exact same interface
                response = client.chat.completions.create(
                    model=model_id,
                    messages=messages,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                )

                raw_json = json.loads(response.choices[0].message.content)
                structured = LLMReasoningOutput(**raw_json)
                logger.info(
                    f"Generation succeeded with {provider_name}/{model_id} "
                    f"({prompt_tokens} prompt tokens, {len(used_docs)} context docs)."
                )

                return GenerationResult(
                    answer=structured.answer,
                    supporting_symbols=structured.supporting_symbols,
                    limitations=structured.limitations,
                    used_documents=used_docs,
                    llm_latency_ms=(time.perf_counter() - start_time) * 1000,
                    model_name=f"{provider_name}/{model_id}",
                    prompt_tokens=prompt_tokens,
                )

            except Exception as e:
                # If rate-limited or API is down, log it and try the next model
                logger.warning(
                    f"{provider_name} ({model_id}) failed, trying next in cascade: {e}"
                )
                last_error = e
                continue

        # Complete Failure State (All models failed)
        logger.error(
            "All generators in the LLM cascade failed.", exc_info=last_error
        )
        raise LLMProviderError(
            message="All LLM providers in the generation cascade failed.",
            internal_message=str(last_error),
        )
