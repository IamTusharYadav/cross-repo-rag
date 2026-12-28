import logging
import re
from collections import Counter, defaultdict
from itertools import zip_longest
from typing import Dict, List, Optional, Set
from src.core.config import settings
from src.retriever.models import RetrievalConfig, ExpansionStrategy, RetrievedDocument
from src.retriever.search_engine import CodebaseSearchEngine
from src.retriever.operation_picker import OperationPicker
from src.retriever.query_decomposer import QueryDecomposer

logger = logging.getLogger(__name__)

_PARENTS = re.compile(r"^class \w+\(([^)]*)\)", re.M)
# A method name this many classes share, such as save(), says nothing about which is meant.
_TOO_COMMON = 4
# Slices of one long function or page that may go in front of everything else.
_MAX_SLICES = 3
_JOB = re.compile(r"\b(\w+)\.delay\(")  # starts a background job: export_task.delay(...)
_RUNS = "::perform_mutation"  # what a Saleor operation executes
_SHOWN = re.compile(r"<([A-Z]\w+)")  # a component a page renders: <OrderFulfillPage


def _names_used(
    docs: List[RetrievedDocument], methods: Dict[str, List[str]]
) -> List[str]:
    """Names of the code these pieces rely on: their own other pieces, the functions they
    call, including those of their parent classes and of objects such as order.can_cancel(),
    the background jobs they start and the components they show. `methods` maps a method name to every class that has it."""
    names = {doc.symbol_name for doc in docs if doc.symbol_name}
    calls = {name for doc in docs for name in doc.metadata.get("calls") or []}
    parents = set()
    for doc in docs:
        names.update(_SHOWN.findall(doc.chunk_text) + _JOB.findall(doc.chunk_text))
        for listed in _PARENTS.findall(doc.chunk_text):
            parents.update(p.strip().split(".")[-1] for p in listed.split(",") if p.strip())
    for call in calls:
        owners = methods.get(call, [])
        inherited = [name for name in owners if name.split("::")[0] in parents]
        if inherited or len(owners) < _TOO_COMMON:
            names.update(inherited or owners)
    return sorted(names | calls)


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
        self._methods: Dict[str, Dict[str, List[str]]] = {}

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

        def follow(docs, repo, known, limit) -> List[RetrievedDocument]:
            names = _names_used(docs, self._methods_in(repo))
            if not names:
                return []
            # Pieces already found also match, so leave room for them.
            hits = search(query_text, repo, config, names=names, limit=limit + len(known))
            return [doc for doc in hits if doc.id not in known][:limit]

        per_operation = []
        for operation in self._pick_operations(query_text):
            tied = [
                sorted(
                    search(query_text, repo, config, [operation], limit=8),
                    key=lambda doc: not (doc.symbol_name or "").endswith(_RUNS),
                )
                for repo in repos
            ]
            # What the code calls, inherits or shows often does the work, or holds the
            # rule. What that calls in turn joins from the third round.
            called, deeper = [], []
            for repo, docs in zip(repos, tied):
                known = {doc.id for doc in docs}
                called.append(follow(docs, repo, known, 5))
                known |= {doc.id for doc in called[-1]}
                deeper.append(follow(called[-1], repo, known, 4))
            tiers = zip_longest(*tied, *called, *([None, None, *docs] for docs in deeper))
            slices, front, back = Counter(), [], []
            for doc in (doc for tier in tiers for doc in tier if doc):
                slices[doc.file_path, doc.symbol_name] += 1
                in_front = slices[doc.file_path, doc.symbol_name] <= _MAX_SLICES
                (front if in_front else back).append(doc)
            per_operation.append(front + back)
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

    def _methods_in(self, repo: str) -> Dict[str, List[str]]:
        if repo not in self._methods:  # the index never changes while the app runs
            methods = defaultdict(list)
            for name in self.search_engine.names_in(repo):
                if "::" in name:
                    methods[name.split("::")[-1]].append(name)
            self._methods[repo] = dict(methods)
        return self._methods[repo]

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
