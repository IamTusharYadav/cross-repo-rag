"""logic tests: redaction, eval metric math, reranker ordering, prompt budget."""

from src.core.config import settings
from src.utils.redactor import redact_python_text, redact_markdown_text
from src.retriever.models import (
    RetrievalConfig,
    RerankerStrategy,
    ExpansionStrategy,
    RetrievedDocument,
)
from src.retriever.repository_expander import RepositoryExpander
from src.retriever.reranker import CodebaseReranker
from src.generation.prompt_builder import PromptBuilder
from src.chunkers.chunk_python import PythonASTChunker
from eval.run_eval import RetrievalEvaluator


# Redactor
def test_redacts_api_key_assignment():
    text = 'api_key = "sk_live_abcdef123456789"'
    assert "[REDACTED_SECRET]" in redact_python_text(text)
    assert "sk_live_abcdef123456789" not in redact_python_text(text)


def test_redacts_bearer_token():
    text = "Authorization: Bearer abcdef123456789xyz"
    assert "[REDACTED_SECRET]" in redact_python_text(text)


def test_markdown_redacts_email_and_ip_but_python_does_not():
    text = "Contact admin@example.com at 192.168.1.1"
    md = redact_markdown_text(text)
    assert "[REDACTED_EMAIL]" in md and "[REDACTED_IP]" in md
    # Python source keeps emails/IPs (they are usually test fixtures, not PII leaks)
    assert redact_python_text(text) == text


def test_plain_code_is_untouched():
    text = "def add(a, b):\n    return a + b\n"
    assert redact_python_text(text) == text


# Eval metric math
def test_strict_mrr_first_hit_rank():
    metrics = RetrievalEvaluator._calculate_metrics(
        expected_files=["fastapi/fastapi/applications.py"],
        optional_files=[],
        retrieved_paths=["other/x.py", "fastapi/fastapi/applications.py", "y.py"],
    )
    assert metrics["strict_mrr"] == 0.5
    assert metrics["strict_recall_1"] == 0.0
    assert metrics["strict_recall_3"] == 1.0


def test_repository_recall():
    metrics = RetrievalEvaluator._calculate_metrics(
        expected_files=["fastapi/app.py", "qdrant-client/client.py"],
        optional_files=[],
        retrieved_paths=["fastapi/app.py"],
    )
    assert metrics["repository_recall"] == 0.5


def test_no_hits_gives_zero_metrics():
    metrics = RetrievalEvaluator._calculate_metrics(
        expected_files=["fastapi/app.py"],
        optional_files=[],
        retrieved_paths=["unrelated/z.py"],
    )
    assert metrics["strict_mrr"] == 0.0
    assert metrics["strict_recall_10"] == 0.0


def test_complete_mrr_requires_all_expected_files():
    # complete_mrr = 1 / rank at which the LAST golden file appears.
    m = RetrievalEvaluator._calculate_metrics(
        expected_files=["a/one.py", "b/two.py"],
        optional_files=[],
        retrieved_paths=["a/one.py", "z/other.py", "b/two.py"],
    )
    assert m["strict_mrr"] == 1.0  # first golden at rank 1
    assert m["complete_mrr"] == 1.0 / 3  # both present only by rank 3


def test_complete_mrr_zero_when_a_golden_file_is_missing():
    m = RetrievalEvaluator._calculate_metrics(
        expected_files=["a/one.py", "b/two.py"],
        optional_files=[],
        retrieved_paths=["a/one.py", "a/three.py"],
    )
    assert m["strict_mrr"] == 1.0
    assert m["complete_mrr"] == 0.0  # b/two.py never retrieved


def test_duplicate_chunks_dedupe_before_recall_window():
    # Three chunks of the same first file must not push the golden out of @3.
    m = RetrievalEvaluator._calculate_metrics(
        expected_files=["pkg/target.py"],
        optional_files=[],
        retrieved_paths=["a/x.py", "a/x.py", "a/x.py", "pkg/target.py"],
    )
    assert m["strict_mrr"] == 0.5  # dedup -> [a/x.py, pkg/target.py]
    assert m["strict_recall_3"] == 1.0


def test_exact_match_treats_sync_and_async_client_as_distinct():
    # qdrant_client.py must NOT match async_qdrant_client.py.
    m = RetrievalEvaluator._calculate_metrics(
        expected_files=["qc/qdrant_client.py"],
        optional_files=[],
        retrieved_paths=["qc/async_qdrant_client.py", "qc/qdrant_client.py"],
    )
    assert m["strict_mrr"] == 0.5  # async file (rank 1) ignored; exact at rank 2


# Reranker
def _doc(doc_id, file_path, score, symbol=None):
    return RetrievedDocument(
        id=doc_id,
        repo="fastapi",
        file_path=file_path,
        chunk_id=doc_id,
        chunk_text="text",
        dense_score=score,
        symbol_name=symbol,
    )


def test_none_strategy_returns_documents_unchanged():
    docs = [_doc("1", "a.py", 0.9), _doc("2", "b.py", 0.1)]
    config = RetrievalConfig(reranker_strategy=RerankerStrategy.NONE)
    result = CodebaseReranker(None).apply_reranking("query", docs, config)
    assert [d.id for d in result] == ["1", "2"]
    assert all(d.rerank_score is None for d in result)


def test_ast_bonus_breaks_ties_toward_path_and_symbol_matches():
    # Both candidates share a fusion score; the AST keyword bonus breaks the tie.
    docs = [
        _doc("plain", "unrelated.py", 0.5),
        _doc("match", "applications.py", 0.5, symbol="applications"),
    ]
    config = RetrievalConfig(reranker_strategy=RerankerStrategy.AST)
    result = CodebaseReranker(None).apply_reranking(
        "how do applications work", docs, config
    )
    assert result[0].id == "match"
    assert result[0].ast_bonus > result[1].ast_bonus


def test_ast_bonus_ignores_short_filler_tokens():
    # "the"/"a"/"do" must not create spurious path matches.
    docs = [_doc("x", "the_a_do.py", 0.5)]
    CodebaseReranker(None).apply_reranking(
        "the a do", docs, RetrievalConfig(reranker_strategy=RerankerStrategy.AST)
    )
    assert docs[0].ast_bonus == 0.0


class _StubCrossEncoder:
    def predict_scores(self, pairs, batch_size=32):
        # Score the last document highest regardless of input order
        return [float(i) for i in range(len(pairs))]


def test_cross_encoder_strategy_sorts_by_model_score():
    docs = [_doc("1", "a.py", 0.9), _doc("2", "b.py", 0.1)]
    config = RetrievalConfig(reranker_strategy=RerankerStrategy.CROSS_ENCODER)
    result = CodebaseReranker(_StubCrossEncoder()).apply_reranking("q", docs, config)
    assert [d.id for d in result] == ["2", "1"]


def test_cross_encoder_logit_is_sole_authority_over_ast_bonus():
    # The AST bonus favors "kw" (path + symbol match), but the cross-encoder
    # scores "sem" higher. CE must win: logits are the sole sort key, never
    # blended with the keyword bonus.
    docs = [
        _doc("kw", "applications.py", 0.9, symbol="applications"),
        _doc("sem", "unrelated.py", 0.1),
    ]
    config = RetrievalConfig(reranker_strategy=RerankerStrategy.AST_AND_CROSS_ENCODER)
    result = CodebaseReranker(_StubCrossEncoder()).apply_reranking(
        "how do applications work", docs, config
    )
    # Pool is pre-sorted by fusion score (kw, sem); stub scores sem highest.
    assert result[0].id == "sem"


# Chunk breadcrumb: repo-relative file path is embedded into the vector text
def test_repo_relative_path_strips_data_prefix():
    chunker = PythonASTChunker()
    p = chunker._repo_relative_path("/x/data/fastapi/fastapi/applications.py")
    assert p == "fastapi/fastapi/applications.py"


def test_breadcrumb_embeds_repo_relative_file_path():
    chunker = PythonASTChunker()
    chunker._display_path = "fastapi/fastapi/applications.py"
    header = chunker._build_breadcrumb("applications", "FastAPI", "__init__", "method")
    assert "File: fastapi/fastapi/applications.py" in header
    assert "Class: FastAPI" in header


# Repository expansion (Stage 0: ALL_REPOS queries every indexed repo)
def _rdoc(doc_id, repo, score):
    return RetrievedDocument(
        id=doc_id,
        repo=repo,
        file_path=f"{repo}/f.py",
        chunk_id=doc_id,
        chunk_text="x",
        dense_score=score,
    )


class _StubSearchEngine:
    def __init__(self, by_repo):
        self._by_repo = by_repo

    def search_by_repo(self, query, repo, config):
        return self._by_repo.get(repo, [])


def test_all_repos_expansion_reaches_second_repo_from_single_repo_primary(monkeypatch):
    monkeypatch.setattr(settings, "INDEXED_REPOS", ["fastapi", "qdrant-client"])
    # Primary pass is ALL fastapi — the cross-repo failure mode.
    primary = [_rdoc("f1", "fastapi", 0.03)]
    stub = _StubSearchEngine(
        {
            "fastapi": [_rdoc("f1", "fastapi", 0.03)],
            "qdrant-client": [_rdoc("q1", "qdrant-client", 0.02)],
        }
    )
    expander = RepositoryExpander(stub)

    # Old REPOSITORY strategy bails (only 1 repo in primary) -> misses qdrant.
    repo_cfg = RetrievalConfig(expansion_strategy=ExpansionStrategy.REPOSITORY)
    repos_seen = {d.repo for d in expander.execute_expansion("q", primary, repo_cfg)}
    assert "qdrant-client" not in repos_seen

    # ALL_REPOS queries every indexed repo -> second repo present, pool sorted.
    all_cfg = RetrievalConfig(expansion_strategy=ExpansionStrategy.ALL_REPOS)
    out = expander.execute_expansion("q", primary, all_cfg)
    assert "qdrant-client" in {d.repo for d in out}
    scores = [d.dense_score for d in out]
    assert scores == sorted(scores, reverse=True)


class _StubDecomposer:
    def __init__(self, mapping):
        self._mapping = mapping

    def decompose(self, query):
        return dict(self._mapping)


def test_decompose_expansion_interleaves_and_dedupes():
    # Per-repo focused hits interleave round-robin (so BOTH repos sit near the
    # top for completeness); the raw primary pool follows as backup, deduped.
    stub = _StubSearchEngine(
        {
            "fastapi": [_rdoc("f1", "fastapi", 0.9), _rdoc("f2", "fastapi", 0.8)],
            "qdrant-client": [_rdoc("q1", "qdrant-client", 0.5)],
        }
    )
    expander = RepositoryExpander(
        stub, _StubDecomposer({"fastapi": "fa", "qdrant-client": "qd"})
    )
    cfg = RetrievalConfig(expansion_strategy=ExpansionStrategy.DECOMPOSE)
    primary = [_rdoc("f1", "fastapi", 0.03), _rdoc("p1", "qdrant-client", 0.02)]

    out = expander.execute_expansion("raw", primary, cfg)

    # round-robin f1,q1,f2 then primary tail p1 (f1 already seen -> deduped).
    assert [d.id for d in out] == ["f1", "q1", "f2", "p1"]


# Prompt token budget
def test_prompt_builder_respects_token_budget():
    instructions = PromptBuilder().build_context("question?", [])[2]
    limit = instructions + 500
    builder = PromptBuilder(max_context_tokens=limit)
    docs = [_doc(str(i), f"file_{i}.py", 0.5) for i in range(20)]
    for d in docs:
        d.chunk_text = "word " * 200  # ~200 tokens per doc

    user_msg, used_docs, prompt_tokens = builder.build_context("question?", docs)

    assert 0 < len(used_docs) < len(docs)
    assert prompt_tokens <= limit
    # Documents are consumed in ranked order
    assert [d.id for d in used_docs] == [str(i) for i in range(len(used_docs))]
