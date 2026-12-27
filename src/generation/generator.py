import time
from abc import ABC, abstractmethod
from typing import List

from src.core.llm import LLMCascade
from src.retriever.models import RetrievedDocument
from src.generation.models import LLMReasoningOutput, GenerationResult
from src.generation.prompt_builder import PromptBuilder

# Pydantic omits additionalProperties, which Bedrock requires.
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "answer",
        "schema": {
            **LLMReasoningOutput.model_json_schema(),
            "additionalProperties": False,
        },
    },
}


class BaseGenerator(ABC):
    @abstractmethod
    def generate(
        self, query: str, documents: List[RetrievedDocument]
    ) -> GenerationResult:
        pass


class LLMGenerator(BaseGenerator):
    """Builds the prompt and asks the LLM cascade for a structured answer."""

    def __init__(self):
        self.llm = LLMCascade()
        self.prompt_builder = PromptBuilder(max_context_tokens=4000)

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

        structured, model_name = self.llm.complete(
            messages, RESPONSE_FORMAT, lambda raw: LLMReasoningOutput(**raw)
        )

        return GenerationResult(
            answer=structured.answer,
            supporting_symbols=structured.supporting_symbols,
            limitations=structured.limitations,
            used_documents=used_docs,
            llm_latency_ms=(time.perf_counter() - start_time) * 1000,
            model_name=model_name,
            prompt_tokens=prompt_tokens,
        )
