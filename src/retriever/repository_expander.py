import logging
from typing import List, Set
from src.retriever.models import RetrievalConfig, ExpansionStrategy, RetrievedDocument
from src.retriever.search_engine import CodebaseSearchEngine

logger = logging.getLogger(__name__)


class RepositoryExpander:
    def __init__(self, search_engine: CodebaseSearchEngine):
        self.search_engine = search_engine

    def execute_expansion(
        self,
        query_text: str,
        primary_candidates: List[RetrievedDocument],
        config: RetrievalConfig,
    ) -> List[RetrievedDocument]:
        if config.expansion_strategy == ExpansionStrategy.NONE:
            return primary_candidates

        detected_repos: Set[str] = {
            doc.repo for doc in primary_candidates if doc.repo != "unknown"
        }
        if len(detected_repos) < 2:
            return primary_candidates

        expanded_pool = list(primary_candidates)
        seen_ids = {doc.id for doc in expanded_pool}

        for repo in detected_repos:
            try:
                repo_docs = self.search_engine.search_by_repo(query_text, repo, config)
                for doc in repo_docs:
                    if doc.id not in seen_ids:
                        seen_ids.add(doc.id)
                        expanded_pool.append(doc)
            except Exception:
                # Degrade gracefully to the primary candidate pool, but never
                # silently: an invisible failure here disabled expansion for weeks.
                logger.exception(
                    f"Repository expansion query failed for repo '{repo}'; "
                    "continuing with primary candidates only."
                )
                continue

        return expanded_pool
