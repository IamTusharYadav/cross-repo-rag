"""Stored chunk -> RetrievedDocument mapping."""

from types import SimpleNamespace

from src.retriever.search_engine import CodebaseSearchEngine


def test_symbol_and_lines_come_from_the_chunk_itself():
    # Payload keys as the chunkers write them: `name`, and a chunk range that is
    # narrower than the enclosing class or section.
    payload = {
        "repo_name": "qdrant-client",
        "file_path": "qdrant-client/qdrant_client/async_qdrant_client.py",
        "text_content": "async def close(self): ...",
        "name": "AsyncQdrantClient::close",
        "start_line": 80,
        "end_line": 900,
        "chunk_start_line": 120,
        "chunk_end_line": 131,
    }
    doc = CodebaseSearchEngine.parse_point(
        None, SimpleNamespace(id="1", score=0.5, payload=payload)
    )
    assert doc.symbol_name == "AsyncQdrantClient::close"
    assert (doc.start_line, doc.end_line) == (120, 131)


# Following an operation from one project to the other


def _doc(id, repo, operations=(), calls=(), name=None):
    from src.retriever.models import RetrievedDocument

    return RetrievedDocument(
        id=id, repo=repo, file_path=f"{repo}/{id}", chunk_id=id, chunk_text=id, symbol_name=name or id,
        metadata={"operations": list(operations), "calls": list(calls)},
    )


class _Index:
    """Stands in for the database: returns stored documents in order, honouring the filters."""

    def __init__(self, *docs):
        self.docs = docs

    def search_by_repo(self, query, repo, config, operations=None, names=None, limit=None):
        return [
            d for d in self.docs
            if d.repo == repo
            and (operations is None or set(operations) & set(d.metadata["operations"]))
            and (names is None or d.symbol_name in names)
        ][: limit or config.expansion_depth_per_repo]

    def operations_in(self, repo):
        return {o for d in self.docs if d.repo == repo for o in d.metadata["operations"]}


class _Picker:
    def __init__(self, *picked):
        self.picked = list(picked)

    def pick(self, question, operations):
        self.offered = operations
        return self.picked


def _linked(monkeypatch, *docs, depth=1, picker=None):
    from src.retriever import repository_expander as module
    from src.retriever.models import ExpansionStrategy, RetrievalConfig

    monkeypatch.setattr(module.settings, "INDEXED_REPOS", ["web", "api"])
    config = RetrievalConfig(expansion_strategy=ExpansionStrategy.LINKED, expansion_depth_per_repo=depth)
    found = module.RepositoryExpander(_Index(*docs), picker=picker).execute_expansion("q", [], config)
    return [d.id for d in found]


def test_the_picked_operation_brings_the_button_its_handler_and_what_that_calls(monkeypatch):
    docs = [
        _doc("w", "web"), _doc("a", "api"),
        _doc("button", "web", ["orderCancel"]),
        _doc("handler", "api", ["orderCancel"], calls=["cancel_order"]),
        _doc("work", "api", name="cancel_order"),
    ]
    assert _linked(monkeypatch, *docs, picker=_Picker("orderCancel")) == ["button", "handler", "work", "w", "a"]


def test_only_operations_both_projects_know_are_offered(monkeypatch):
    picker = _Picker()
    _linked(monkeypatch, _doc("b", "web", ["shared", "webOnly"]), _doc("h", "api", ["shared", "apiOnly"]), picker=picker)
    assert picker.offered == ("shared",)


def test_without_a_pick_a_hit_still_brings_the_code_across_the_link(monkeypatch):
    docs = [_doc("button", "web", ["orderCancel"]), _doc("unrelated", "api"), _doc("handler", "api", ["orderCancel"])]
    assert _linked(monkeypatch, *docs) == ["button", "handler", "unrelated"]


def test_projects_take_turns_when_nothing_is_linked(monkeypatch):
    docs = [_doc("w1", "web"), _doc("w2", "web"), _doc("a1", "api"), _doc("a2", "api")]
    assert _linked(monkeypatch, *docs, depth=2) == ["w1", "a1", "w2", "a2"]
