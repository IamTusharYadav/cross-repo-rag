"""Ask - full RAG: retrieve across both repos, generate a grounded answer."""

from collections import Counter

import streamlit as st

from views import common

EXAMPLES = [
    "How should an AsyncQdrantClient be initialized inside a FastAPI lifespan?",
    "How do I return Qdrant search results from a FastAPI endpoint as a response model?",
    "How does the Qdrant client handle request timeouts, and how should a FastAPI dependency deal with them?",
]


def _run(query: str) -> None:
    """Runs /query and stores the outcome in session state so it survives reruns."""
    try:
        with st.spinner("Retrieving context and generating the answer…"):
            st.session_state["ask_result"] = common.api_post(
                "/query", {"query": query}, timeout=90
            )
    except common.APIError as ex:
        st.session_state["ask_error"] = str(ex)
        return
    history = st.session_state.setdefault("ask_history", [])
    if query in history:
        history.remove(query)
    history.insert(0, query)
    del history[8:]


def _render_result(result: dict) -> None:
    st.divider()
    st.markdown(f"##### {result['query']}")
    st.markdown(result["answer"])
    st.caption(
        f"Answered by `{result['model_name']}` · "
        f"{result['total_pipeline_latency_ms']:.0f} ms total "
        f"({result['llm_latency_ms']:.0f} ms LLM) · "
        f"{result['prompt_tokens']} prompt tokens"
    )

    if result["limitations"]:
        st.markdown("**Limitations**")
        for item in result["limitations"]:
            st.markdown(f"- {item}")

    if result["supporting_symbols"]:
        st.markdown(
            "**Referenced symbols:** "
            + ", ".join(f"`{s}`" for s in result["supporting_symbols"])
        )

    st.subheader("Sources")
    documents = result["used_documents"]
    if not documents:
        st.caption("The answer did not cite specific code chunks.")
        return
    repo_counts = Counter(doc["repo"] for doc in documents)
    st.caption(
        f"{len(documents)} code chunks - "
        + " · ".join(
            f"{count} from {repo}" for repo, count in sorted(repo_counts.items())
        )
    )
    for rank, doc in enumerate(documents, start=1):
        symbol = doc.get("symbol_name") or "module level"
        lines = (
            f" · L{doc['start_line']}–{doc['end_line']}"
            if doc.get("start_line") is not None
            else ""
        )
        with st.expander(
            f"{rank}.  {doc['repo']} / {doc['file_path']} - {symbol}{lines}"
        ):
            st.code(
                doc.get("chunk_text", ""),
                language=(doc.get("language") or "python").lower(),
            )


def page() -> None:
    st.title("Ask a question")
    st.markdown(
        "Ask a technical question spanning **FastAPI** and the **Qdrant Python "
        "client**. The system retrieves relevant code from both repositories and "
        "generates an answer grounded in the exact chunks shown below it."
    )

    with st.form("ask_form", border=False):
        input_col, button_col = st.columns([6, 1])
        query = input_col.text_input(
            "Question",
            max_chars=1000,
            placeholder="e.g., How do I initialize a Qdrant client inside a FastAPI lifespan?",
            label_visibility="collapsed",
        )
        submitted = button_col.form_submit_button(
            "Ask", type="primary", width="stretch"
        )

    if submitted:
        if query.strip():
            _run(query.strip())
        else:
            st.warning("Type a question first.")

    error = st.session_state.pop("ask_error", None)
    if error:
        st.error(error)

    result = st.session_state.get("ask_result")
    if result is None:
        st.caption("Not sure where to start? Try one of these:")
        for example in EXAMPLES:
            if st.button(example, key=f"example-{example}", width="stretch"):
                _run(example)
                st.rerun()
        return

    _render_result(result)

    previous = [
        q for q in st.session_state.get("ask_history", []) if q != result["query"]
    ]
    if previous:
        with st.expander("Recent questions"):
            for question in previous:
                if st.button(question, key=f"history-{question}", width="stretch"):
                    _run(question)
                    st.rerun()
