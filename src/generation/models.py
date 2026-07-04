from typing import List
from pydantic import BaseModel, Field
from src.retriever.models import RetrievedDocument


class LLMReasoningOutput(BaseModel):
    """The strict JSON schema enforced on the LLM output."""

    answer: str = Field(description="Clear architectural solution markdown.")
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
