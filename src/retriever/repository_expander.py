import logging
from itertools import zip_longest
from typing import List, Optional, Set
from src.core.config import settings
from src.retriever.models import RetrievalConfig, ExpansionStrategy, RetrievedDocument
from src.retriever.search_engine import CodebaseSearchEngine
from src.retriever.operation_picker import OperationPicker
from src.retriever.query_decomposer import QueryDecomposer

logger = logging.getLogger(__name__)


class RepositoryExpander:
    def __init__(
        self,
        search_engine: CodebaseSearchEngine,
        decomposer: Optional[QueryDecomposer] = None,
        picker: Optional[OperationPicker] = None,
    ):
        self.search_engine = search_engine
        self.decomposer = decomposer
        self.picker = picker
        self._shared: Optional[tuple] = None

    def execute_expansion(
        self,
        query_text: str,
        primary_candidates: List[RetrievedDocument],
        config: RetrievalConfig,
    ) -> List[RetrievedDocument]:
        if config.expansion_strategy == ExpansionStrategy.NONE:
            return primary_candidates

        if config.expansion_strategy == ExpansionStrategy.DECOMPOSE:
            return self._decompose_expansion(query_text, primary_candidates, config)

        if config.expansion_strategy == ExpansionStrategy.LINKED:
            return self._linked_expansion(query_text, config)

        if config.expansion_strategy == ExpansionStrategy.ALL_REPOS:
            # Query EVERY indexed repo, always — so a cross-repo question gets a
            # guaranteed per-repo slot even when the primary pass is dominated by
            # one repo. (REPOSITORY only re-queries repos already present and bails
            # when fewer than two are, which structurally misses the second repo.)
            target_repos: List[str] = list(settings.INDEXED_REPOS)
        else:  # ExpansionStrategy.REPOSITORY
            detected_repos: Set[str] = {
                doc.repo for doc in primary_candidates if doc.repo != "unknown"
            }
            if len(detected_repos) < 2:
                return primary_candidates
            target_repos = list(detected_repos)

        expanded_pool = list(primary_candidates)
        seen_ids = {doc.id for doc in expanded_pool}

        for repo in target_repos:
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

        if config.expansion_strategy == ExpansionStrategy.ALL_REPOS:
            # Merge the sub-query results by fusion score so each repo's strongest
            # candidates interleave by relevance. A repo the query doesn't match
            # scores low and won't crowd out single-repo results; a genuinely
            # cross-repo query surfaces both repos near the top. Without this the
            # appended per-repo docs would sit at the bottom under a no-op reranker.
            expanded_pool.sort(key=lambda d: d.dense_score or 0.0, reverse=True)

        return expanded_pool

    def _linked_expansion(
        self, query_text: str, config: RetrievalConfig
    ) -> List[RetrievedDocument]:
        """Code tied to the operations the question is about, then each repo's own hits
        in turn. A hit tied to another operation brings its best match across the link."""
        search = self.search_engine.search_by_repo
        repos = settings.INDEXED_REPOS
        merged = {}

        def add(docs) -> None:
            for doc in filter(None, docs):
                merged.setdefault(doc.id, doc)

        per_operation = []
        for operation in self._pick_operations(query_text):
            tied = [search(query_text, repo, config, [operation], limit=5) for repo in repos]
            # What the code calls by name, such as cancel_order(), often does the work.
            called = [
                search(query_text, repo, config, names=names, limit=2) if names else []
                for repo, docs in zip(repos, tied)
                for names in [sorted({c for d in docs for c in d.metadata.get("calls") or []})]
            ]
            per_operation.append([doc for tier in zip_longest(*tied, *called) for doc in tier])
        for tier in zip_longest(*per_operation):
            add(tier)

        for tier in zip_longest(*(search(query_text, repo, config) for repo in repos)):
            for doc in filter(None, tier):
                add([doc])
                operations = doc.metadata.get("operations")
                for repo in repos if operations else ():
                    if repo != doc.repo:
                        add(search(query_text, repo, config, operations, limit=1))
        return list(merged.values())

    def _pick_operations(self, query_text: str) -> List[str]:
        if self.picker is None:
            return []
        if self._shared is None:  # the index never changes while the app runs
            known = [self.search_engine.operations_in(r) for r in settings.INDEXED_REPOS]
            self._shared = tuple(sorted(set.intersection(*known)))
        return self.picker.pick(query_text, self._shared)

    def _decompose_expansion(
        self,
        query_text: str,
        primary_candidates: List[RetrievedDocument],
        config: RetrievalConfig,
    ) -> List[RetrievedDocument]:
        """LLM splits the query into one focused sub-query per relevant repo; each
        is retrieved repo-scoped, then interleaved round-robin so BOTH repos'
        strongest hits sit near the top (the reranker is a no-op in this config,
        so this order IS the final ranking). Dense scores aren't calibrated across
        repos/sub-queries, so we interleave by within-repo rank, not by score.
        """
        subqueries = {}
        if self.decomposer is not None:
            try:
                subqueries = self.decomposer.decompose(query_text)
            except Exception:
                logger.exception("Query decomposition raised; using raw query.")

        # Fallback: no decomposer or the LLM failed -> raw query, every repo.
        if not subqueries:
            subqueries = {repo: query_text for repo in settings.INDEXED_REPOS}

        per_repo_lists: List[List[RetrievedDocument]] = []
        for repo, subq in subqueries.items():
            try:
                per_repo_lists.append(
                    self.search_engine.search_by_repo(subq, repo, config)
                )
            except Exception:
                logger.exception(
                    f"Decomposed sub-query failed for repo '{repo}'; skipping it."
                )

        merged: List[RetrievedDocument] = []
        seen: Set[str] = set()

        def add(doc: RetrievedDocument) -> None:
            if doc is not None and doc.id not in seen:
                seen.add(doc.id)
                merged.append(doc)

        # Round-robin by rank: repoA#1, repoB#1, repoA#2, repoB#2, ...
        for tier in zip_longest(*per_repo_lists):
            for doc in tier:
                add(doc)

        # Keep the raw global pass as backup coverage below the focused hits.
        for doc in primary_candidates:
            add(doc)

        return merged
