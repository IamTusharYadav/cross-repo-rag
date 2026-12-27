import logging
from typing import Any, Dict

from src.core.config import settings
from src.core.exceptions import BaseRAGException
from src.core.llm import LLMCascade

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

    Degrades to an empty dict on any LLM failure, missing keys or a spent budget,
    so the caller falls back to the raw query — retrieval never
    hard-fails on the LLM hop.
    """

    def __init__(self):
        self.llm = LLMCascade()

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

        try:
            subqueries, model_name = self.llm.complete(
                messages, {"type": "json_object"}, self._parse
            )
        except BaseRAGException as e:
            logger.warning(f"Query decomposition unavailable, using raw query: {e}")
            return {}
        logger.info(f"Decomposed via {model_name}: {list(subqueries)}")
        return subqueries

    @staticmethod
    def _parse(raw: Dict[str, Any]) -> Dict[str, str]:
        """Keeps only known repos with a non-empty string query."""
        subqueries = {
            repo: q.strip()
            for repo, q in raw.items()
            if repo in settings.INDEXED_REPOS and isinstance(q, str) and q.strip()
        }
        if not subqueries:
            raise ValueError("no usable sub-queries in the response")
        return subqueries
