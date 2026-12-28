from typing import List
from pydantic import BaseModel, Field
from src.retriever.models import RetrievedDocument


class LLMReasoningOutput(BaseModel):
    """The strict JSON schema enforced on the LLM output."""

    conditions: List[str] = Field(
        description="Every check, status, limit or setting in the code that changes the answer."
    )
    answer: str = Field(description="The answer in Markdown, including those conditions.")
    supporting_symbols: List[str] = Field(
        description="Symbols (functions, classes) explicitly discussed."
    )
    limitations: List[str] = Field(
        description="What is missing from the context to fully answer the query."
    )


class GenerationResult(BaseModel):
    """The full payload returned by the Generation layer to the Service layer."""

    answer: str
    supporting_symbols: List[str]
    limitations: List[str]
    used_documents: List[
        RetrievedDocument
    ]  # Deterministic citations based on token budget
    llm_latency_ms: float
    model_name: str
    prompt_tokens: int = 0
