"""Search the code: ranked matches from both projects, without an AI answer."""

import pandas as pd
import streamlit as st

from views import common

FIRST_RESULTS = 10


def _render_matches(documents: list[dict]) -> None:
    for doc in documents:
        source = common.describe_source(doc)
        repo = common.REPOS[doc["repo"]]
        common.render_source(
            doc, f":{repo['color']}[{repo['name']}] **{source['symbol']}**"
        )


def _render_result(result: dict) -> None:
    documents = result["documents"]
    st.header(f"Results for “{result['query']}”", anchor=False)
    if not documents:
        st.info("Nothing matched. Try naming the function or class you have in mind.")
        return

    st.caption(
        f"{len(documents)} pieces of code, best match first, found in "
        f"{result['retrieval_latency_ms'] / 1000:.1f} seconds"
    )
    _render_matches(documents[:FIRST_RESULTS])
    rest = documents[FIRST_RESULTS:]
    if rest and st.toggle(f"Show {len(rest)} weaker matches"):
        _render_matches(rest)

    with st.expander("Match scores, for the curious"):
        rows = [
            {
                "Rank": rank,
                "Project": common.REPOS[doc["repo"]]["name"],
                "Match": common.describe_source(doc)["symbol"],
                "File": common.describe_source(doc)["path"],
                "Score": doc.get("dense_score"),
            }
            for rank, doc in enumerate(documents, start=1)
        ]
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            column_config={"Score": st.column_config.NumberColumn(format="%.3f")},
        )


def page() -> None:
    with st.container(key="lead"):
        st.title("Search the code", anchor=False)
        st.markdown(
            "Find the matching code and docs in both projects yourself, without an "
            "AI answer."
        )

    with st.form("search_form", border=False):
        input_col, button_col = st.columns([6, 1], vertical_alignment="bottom")
        query = input_col.text_input(
            "What are you looking for?",
            max_chars=1000,
            placeholder="close AsyncQdrantClient on shutdown",
        )
        submitted = button_col.form_submit_button(
            "Search", type="primary", width="stretch"
        )

    if submitted:
        if not query.strip():
            st.warning("Type something to search for first.")
        else:
            try:
                with st.spinner("Searching both projects…"):
                    st.session_state["search_result"] = common.api_post(
                        "/retrieve", {"query": query.strip()}
                    )
            except common.APIError as ex:
                st.error(str(ex))

    if "search_result" in st.session_state:
        _render_result(st.session_state["search_result"])
