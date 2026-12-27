"""Retrieval Inspector - ranked chunks with scores, no LLM generation."""

from collections import Counter

import pandas as pd
import streamlit as st

from views import common


def _render_result(result: dict) -> None:
    documents = result["documents"]
    st.divider()
    st.markdown(f"**Results for:** {result['query']}")

    if not documents:
        st.info("No chunks were retrieved for this query. Try rephrasing it.")
        return

    repo_counts = Counter(doc["repo"] for doc in documents)
    st.caption(
        f"{result['document_count']} chunks in {result['retrieval_latency_ms']:.0f} ms - "
        + " · ".join(
            f"{count} from {repo}" for repo, count in sorted(repo_counts.items())
        )
    )

    rows = []
    for rank, doc in enumerate(documents, start=1):
        rows.append(
            {
                "Rank": rank,
                "Repo": doc["repo"],
                "File": doc["file_path"],
                "Symbol": doc.get("symbol_name") or "-",
                "Lines": (
                    f"{doc['start_line']}–{doc['end_line']}"
                    if doc.get("start_line") is not None
                    else "-"
                ),
                "Dense score": doc.get("dense_score"),
                "Sparse score": doc.get("sparse_score"),
                "Rerank score": doc.get("rerank_score"),
            }
        )
    # Drop score columns the active pipeline config doesn't produce.
    table = pd.DataFrame(rows).dropna(axis=1, how="all")
    score_columns = {
        name: st.column_config.NumberColumn(name, format="%.3f")
        for name in ("Dense score", "Sparse score", "Rerank score")
        if name in table.columns
    }
    st.dataframe(table, hide_index=True, width="stretch", column_config=score_columns)

    st.markdown("**Chunk contents**")
    for rank, doc in enumerate(documents, start=1):
        symbol = doc.get("symbol_name") or "module level"
        with st.expander(f"{rank}.  {doc['repo']} / {doc['file_path']} - {symbol}"):
            st.code(
                doc.get("chunk_text", ""),
                language=(doc.get("language") or "python").lower(),
            )


def page() -> None:
    st.title("Retrieval Inspector")
    st.markdown(
        "Runs the retrieval stage only - no LLM. Use it to see exactly which "
        "chunks a query pulls from each repository, in what order, and how they "
        "scored."
    )

    with st.form("inspect_form", border=False):
        input_col, button_col = st.columns([6, 1])
        query = input_col.text_input(
            "Query",
            max_chars=1000,
            placeholder="Search both repositories…",
            label_visibility="collapsed",
        )
        submitted = button_col.form_submit_button(
            "Retrieve", type="primary", width="stretch"
        )

    if submitted:
        if not query.strip():
            st.warning("Type a query first.")
        else:
            try:
                with st.spinner("Retrieving…"):
                    st.session_state["inspect_result"] = common.api_post(
                        "/retrieve", {"query": query.strip()}
                    )
            except common.APIError as ex:
                st.error(str(ex))

    result = st.session_state.get("inspect_result")
    if result is None:
        st.caption(
            "No query yet. Retrieval takes ~200 ms with the production "
            "configuration (hybrid search + repository expansion)."
        )
        return

    _render_result(result)
