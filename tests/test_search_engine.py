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


def _doc(id, repo, operations=(), calls=(), name=None, text=""):
    from src.retriever.models import RetrievedDocument

    return RetrievedDocument(
        id=id, repo=repo, file_path=f"{repo}/{name or id}", chunk_id=id, chunk_text=text or id, symbol_name=name or id,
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

    def names_in(self, repo):
        return {d.symbol_name for d in self.docs if d.repo == repo}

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


def test_a_rule_kept_in_a_parent_class_is_followed(monkeypatch):
    docs = [
        _doc("class", "api", ["discountAdd"], name="DiscountAdd", text="class DiscountAdd(\n    DiscountCommon, base.Mutation\n):"),
        _doc("handler", "api", ["discountAdd"], calls=["validate_order"], name="DiscountAdd::perform"),
        _doc("other", "api", name="InvoiceCommon::validate_order"),
        _doc("rule", "api", name="DiscountCommon::validate_order"),
        _doc("w", "web", ["discountAdd"]),
    ]
    found = _linked(monkeypatch, *docs, depth=1, picker=_Picker("discountAdd"))
    assert "rule" in found
    assert "other" not in found


def test_what_a_called_function_calls_is_followed_too(monkeypatch):
    docs = [
        _doc("button", "web", ["orderCancel"]),
        _doc("handler", "api", ["orderCancel"], calls=["cancel_order"]),
        _doc("work", "api", calls=["release_stock"], name="cancel_order"),
        _doc("stock", "api", name="release_stock"),
    ]
    assert "stock" in _linked(monkeypatch, *docs, picker=_Picker("orderCancel"))


def test_the_parts_a_page_shows_are_followed_through_all_its_pieces(monkeypatch):
    docs = [
        _doc("view", "web", ["orderFulfill"], name="Fulfill", text="useFulfillOrderMutation()"),
        _doc("view, second half", "web", name="Fulfill", text="return <FulfillPage errors={errors} />"),
        _doc("page", "web", name="FulfillPage"),
        _doc("handler", "api", ["orderFulfill"]),
    ]
    found = _linked(monkeypatch, *docs, picker=_Picker("orderFulfill"))
    assert "view, second half" in found and "page" in found


def test_code_already_found_does_not_crowd_out_called_functions(monkeypatch):
    own = [_doc(f"check{i}", "api", ["orderCancel"], calls=["work"] + [f"check{n}" for n in range(8)], name=f"check{i}") for i in range(8)]
    docs = [_doc("button", "web", ["orderCancel"]), *own, _doc("work", "api", name="work")]
    assert "work" in _linked(monkeypatch, *docs, picker=_Picker("orderCancel"))


def test_a_check_on_the_object_is_followed_but_not_names_everything_has(monkeypatch):
    docs = [
        _doc("button", "web", ["orderCancel"]),
        _doc("handler", "api", ["orderCancel"], calls=["can_cancel", "save"]),
        _doc("rule", "api", name="Order::can_cancel"),
        *(_doc(f"save{i}", "api", name=f"Model{i}::save") for i in range(5)),
    ]
    found = _linked(monkeypatch, *docs, picker=_Picker("orderCancel"))
    assert "rule" in found
    assert not any(id.startswith("save") for id in found[:4])


def test_the_function_that_runs_comes_first_and_long_code_does_not_take_over(monkeypatch):
    slices = [_doc(f"slice{i}", "web", ["orderCancel"], name="Page") for i in range(5)]
    docs = [
        *slices,
        _doc("check", "api", ["orderCancel"], name="Cancel::clean"),
        _doc("runs", "api", ["orderCancel"], name="Cancel::perform_mutation"),
        *(_doc(f"more{i}", "api", ["orderCancel"]) for i in range(4)),
    ]
    found = _linked(monkeypatch, *docs, picker=_Picker("orderCancel"))
    assert found[:4] == ["slice0", "runs", "slice1", "check"]
    assert found.index("slice3") > found.index("more3") > found.index("slice2")


def test_a_background_job_is_followed_to_its_code(monkeypatch):
    docs = [
        _doc("button", "web", ["export"]),
        _doc("handler", "api", ["export"], calls=["delay"], text="export_task.delay(file.pk)"),
        _doc("job", "api", name="export_task"),
    ]
    assert "job" in _linked(monkeypatch, *docs, picker=_Picker("export"))
