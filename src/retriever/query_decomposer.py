import json
import logging
from typing import Dict

from groq import Groq
from cerebras.cloud.sdk import Cerebras

from src.core.config import settings

logger = logging.getLogger(__name__)

# Short concept hints so the LLM aims each sub-query at the framework mechanism
# rather than echoing the cross-library integration (which is what makes the raw
# query miss the non-dominant repo's file). Keyed by repo_name in the collection.
_REPO_HINTS = {
    "fastapi": (
        "the FastAPI web framework: routing, dependency injection (Depends), "
        "application lifespan/startup, background tasks, JSON encoding, exception handling"
    ),
    "qdrant-client": (
        "the Qdrant vector-database Python client: QdrantClient/AsyncQdrantClient, "
        "search/query points, upsert, payload conversion, HTTP exceptions"
    ),
}


class QueryDecomposer:
    """Rewrites a cross-repo question into focused, repo-scoped search sub-queries.

    Reuses the Groq -> Cerebras cascade pattern from LLMGenerator (same clients,
    OpenAI-compatible JSON mode). Degrades to an empty dict on any failure or
    missing keys, so the caller falls back to the raw query — retrieval never
    hard-fails on the LLM hop.
    """

    def __init__(self):
        groq_key = settings.GROQ_API_KEY
        cerebras_key = settings.CEREBRAS_API_KEY
        self.groq_client = Groq(api_key=groq_key) if groq_key else None
        self.cerebras_client = Cerebras(api_key=cerebras_key) if cerebras_key else None
        # ponytail: same cascade shape as LLMGenerator; not abstracted for 2 callers.
        self.cascade = [
            ("Groq", self.groq_client, "qwen/qwen3-32b"),
            ("Cerebras", self.cerebras_client, "gpt-oss-120b"),
            ("Cerebras", self.cerebras_client, "gemma-4-31b"),
        ]

    def _system_prompt(self) -> str:
        repo_lines = "\n".join(
            f"- {repo}: {hint}" for repo, hint in _REPO_HINTS.items()
        )
        return (
            "You turn a developer question that spans two libraries into a "
            "separate, focused code-search query for EACH library it involves.\n\n"
            "Indexed repositories:\n"
            f"{repo_lines}\n\n"
            "Rules:\n"
            "1. For each repository the question involves, write ONE query "
            "(5-12 words). Name the SPECIFIC public API symbol that library "
            "exposes for the concept — its real class, function, decorator, or "
            "method name (the identifier a developer would actually import or "
            "call) — not a generic paraphrase. A precise symbol name retrieves "
            "the file that implements it; a vague description retrieves "
            "unrelated files.\n"
            "2. NEVER mention the other library, its data, or the integration "
            "itself. Strip the cross-library framing completely, so the query "
            "would make sense to someone who only knows that one library.\n"
            "   Example question: 'How do I record timing for every Qdrant call "
            "in a FastAPI app?' -> the fastapi query is 'custom middleware "
            "process request and response', NOT 'time Qdrant calls in FastAPI'.\n"
            "3. Omit any repository the question does not involve.\n"
            "4. Respond as a JSON object mapping repository name to query, e.g. "
            '{"fastapi": "...", "qdrant-client": "..."}. Only relevant keys.'
        )

    def decompose(self, query: str) -> Dict[str, str]:
        """Return {repo_name: focused_sub_query} for the relevant repos, or {}."""
        messages = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": query},
        ]

        for provider_name, client, model_id in self.cascade:
            if not client:
                continue
            try:
                response = client.chat.completions.create(
                    model=model_id,
                    messages=messages,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                )
                raw = json.loads(response.choices[0].message.content)
                # Keep only known repos with a non-empty string query.
                subqueries = {
                    repo: q.strip()
                    for repo, q in raw.items()
                    if repo in settings.INDEXED_REPOS
                    and isinstance(q, str)
                    and q.strip()
                }
                if subqueries:
                    logger.info(
                        f"Decomposed via {provider_name}/{model_id}: "
                        f"{list(subqueries.keys())}"
                    )
                    return subqueries
            except Exception as e:
                logger.warning(
                    f"Decompose failed on {provider_name}/{model_id}, "
                    f"trying next: {e}"
                )
                continue

        logger.warning("Query decomposition unavailable; falling back to raw query.")
        return {}
