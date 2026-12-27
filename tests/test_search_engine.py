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
