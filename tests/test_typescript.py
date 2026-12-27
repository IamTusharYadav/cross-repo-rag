"""Reading TypeScript, and linking a dashboard action to the backend code that handles it."""
import pytest

from src.chunkers.chunk_typescript import TypeScriptChunker
from src.chunkers.operations import backend_operations, dashboard_operations

VIEW = '''import { useCancelMutation } from "@dashboard/graphql";

interface Props {
  id: string;
}

export const CancelView = ({ id }: Props) => {
  const [cancel] = useCancelMutation({ onCompleted: close });
  return <button onClick={() => cancel({ variables: { id } })}>Cancel</button>;
};

export function other() {
  return 1;
}
'''
OPERATIONS = '''import { gql } from "@apollo/client";
export const cancel = gql`
  mutation Cancel($id: ID!, $input: CancelInput = { force: true }) {
    result: orderCancel(id: $id) {
      errors { field }
    }
    shop { name }
  }
`;
export const details = gql`
  query Details($id: ID!) {
    order(id: $id) { ...Order }
  }
`;
'''


@pytest.fixture()
def dashboard(tmp_path):
    root = tmp_path / "data" / "shop-dashboard"
    root.mkdir(parents=True)
    (root / "View.tsx").write_text(VIEW)
    (root / "mutations.ts").write_text(OPERATIONS)
    return root


def chunks(root, name, **options):
    return TypeScriptChunker(dashboard_operations(root), **options).chunk_file(str(root / name))


def test_each_function_is_its_own_chunk_with_its_name_and_lines(dashboard):
    found = {c["metadata"]["name"]: c["metadata"] for c in chunks(dashboard, "View.tsx")}
    assert (found["CancelView"]["chunk_start_line"], found["CancelView"]["chunk_end_line"]) == (7, 10)
    assert (found["other"]["chunk_start_line"], found["other"]["chunk_end_line"]) == (12, 14)


def test_a_chunk_says_which_file_it_is_from(dashboard):
    assert "File: shop-dashboard/View.tsx" in chunks(dashboard, "View.tsx")[0]["text"]


def test_a_component_is_linked_to_the_backend_operations_its_hooks_send(dashboard):
    found = {c["metadata"]["name"]: c["metadata"]["operations"] for c in chunks(dashboard, "View.tsx")}
    assert found["CancelView"] == ["orderCancel", "shop"]
    assert found["other"] == []


def test_operations_are_read_past_defaults_aliases_and_nested_fields(dashboard):
    assert dashboard_operations(dashboard) == {"Cancel": ["orderCancel", "shop"], "Details": ["order"]}


def test_a_long_component_is_split_without_losing_a_line(dashboard):
    body = "".join(f"  const value{i} = compute({i});\n" for i in range(200))
    (dashboard / "Long.tsx").write_text("export const Long = () => {\n" + body + "  return null;\n};\n")
    parts = chunks(dashboard, "Long.tsx", max_tokens=300)
    assert len(parts) > 3 and {p["metadata"]["name"] for p in parts} == {"Long"}
    covered = [n for p in parts for n in range(p["metadata"]["chunk_start_line"], p["metadata"]["chunk_end_line"] + 1)]
    assert covered == list(range(1, 204))


def test_the_backend_class_behind_each_operation_is_found(tmp_path):
    (tmp_path / "schema.py").write_text(
        "class OrderMutations(graphene.ObjectType):\n"
        "    order_cancel = OrderCancel.Field()\n"
        "    order_note_add = order_mutations.OrderNoteAdd.Field(\n        description='x'\n    )\n"
    )
    assert backend_operations(tmp_path) == {"OrderCancel": ["orderCancel"], "OrderNoteAdd": ["orderNoteAdd"]}


# Indexing


@pytest.fixture()
def indexer(tmp_path, monkeypatch):
    """The real pipeline with the search models and database left out; keeps what would be stored."""
    from src.ingest import RepositoryIngestionPipeline

    class Store:
        def __init__(self):
            self.stored = {}

        def embed_chunks(self, texts):
            return [], []

        def upsert_chunks(self, texts, embeddings, metas):
            self.stored.update({m["point_id"]: {**m, "text": t} for t, m in zip(texts, metas)})

        def prune_file_chunks(self, *args):
            pass

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("src.ingest.VectorStoreManager", Store)
    monkeypatch.setattr("src.ingest.settings.DB_PATH", tmp_path / "state.db")
    monkeypatch.setattr(RepositoryIngestionPipeline, "DATA_DIR", str(tmp_path / "data"))
    return RepositoryIngestionPipeline()


def index(indexer, repo):
    root = indexer.repo_root
    from pathlib import Path

    indexer.link_operations(repo)
    for path in sorted((Path(root) / repo).rglob("*.*")):
        assert indexer._process_file(str(path), path.relative_to(root).as_posix(), repo)
    return list(indexer.vdb_manager.stored.values())


def test_files_that_share_a_name_do_not_overwrite_each_other(tmp_path, indexer):
    for folder in ("order", "product"):
        (tmp_path / "data" / "shop" / folder).mkdir(parents=True)
        (tmp_path / "data" / "shop" / folder / "utils.py").write_text("def clean():\n    return 1\n")
    stored = index(indexer, "shop")
    assert {c["file_path"] for c in stored if c["name"] == "clean"} == {"shop/order/utils.py", "shop/product/utils.py"}


def test_typescript_is_indexed_with_its_operations(dashboard, indexer):
    stored = {c["name"]: c for c in index(indexer, "shop-dashboard")}
    assert stored["CancelView"]["operations"] == ["orderCancel", "shop"]


def test_backend_methods_carry_the_operation_their_class_handles(tmp_path, indexer):
    root = tmp_path / "data" / "shop"
    root.mkdir(parents=True)
    (root / "schema.py").write_text("class M:\n    order_cancel = OrderCancel.Field()\n")
    (root / "cancel.py").write_text(
        "class OrderCancel(Base):\n    def perform(self):\n        return 1\n\ndef helper():\n    return 2\n"
    )
    stored = {c["name"]: c for c in index(indexer, "shop")}
    assert stored["OrderCancel::perform"]["operations"] == ["orderCancel"]
    assert not stored["helper"].get("operations")


def test_a_class_chunk_holds_its_fields_and_settings(tmp_path):
    from src.chunkers.chunk_python import PythonASTChunker

    path = tmp_path / "data" / "shop" / "cancel.py"
    path.parent.mkdir(parents=True)
    path.write_text(
        "class Cancel(Base):\n    order = Field(Order)\n\n    class Meta:\n        permissions = (MANAGE_ORDERS,)\n\n"
        "    @classmethod\n    def perform(cls):\n        return cancel()\n"
    )
    import os

    here = os.getcwd()
    os.chdir(tmp_path)
    try:
        found = {c["metadata"]["name"]: c for c in PythonASTChunker().chunk_file(str(path))}
    finally:
        os.chdir(here)
    assert set(found) == {"Cancel", "Cancel::perform"}
    assert "permissions = (MANAGE_ORDERS,)" in found["Cancel"]["text"] and "def perform" not in found["Cancel"]["text"]
    assert found["Cancel"]["metadata"]["chunk_end_line"] in (5, 6)
