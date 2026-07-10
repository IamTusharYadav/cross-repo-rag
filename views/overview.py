"""Overview - what this system is, whether it's up, and how it's configured."""

import streamlit as st

from views import ask, common


def page() -> None:
    st.title("Cross-Repository RAG")
    st.markdown(
        "**Ask one question that spans two codebases - get an answer grounded in "
        "both.** This system indexes [FastAPI](https://github.com/fastapi/fastapi) "
        "and the [Qdrant Python client](https://github.com/qdrant/qdrant-client) "
        "*together* and answers integration questions no single doc site covers, "
        "citing the exact code it drew from."
    )

    _, status_label = common.STATUS[common.get_health()]
    tables = common.load_report_tables()
    aggregate = tables[0] if tables else None
    production = common.PRODUCTION_CONFIG

    def benchmark_value(row: str, fmt: str) -> str:
        if (
            aggregate is not None
            and row in aggregate.index
            and production in aggregate.columns
        ):
            return fmt.format(aggregate.at[row, production])
        return "-"

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("API status", status_label, help="Live check against /health")
    col2.metric(
        "Strict MRR",
        benchmark_value("Strict MRR", "{:.3f}"),
        help="Production config on the 30-question benchmark (see Benchmarks)",
    )
    col3.metric(
        "Repository Recall",
        benchmark_value("Repository Recall", "{:.2f}"),
        help="How often retrieval reaches every repository a question needs",
    )
    col4.metric(
        "P95 retrieval latency",
        benchmark_value("P95 Latency (ms)", "{:,.0f} ms"),
        help="Retrieval only, excluding LLM generation",
    )

    left, right = st.columns(2)

    with left:
        st.subheader("How it works")
        st.markdown(
            "1. **Retrieve** - hybrid search (dense code embeddings + BM25, fused "
            "with RRF) over both repositories at once.\n"
            "2. **Expand** - repository-aware expansion pulls in chunks from a "
            "repo the top results missed, so cross-repo questions get evidence "
            "from both sides.\n"
            "3. **Generate** - an LLM cascade writes the answer from the "
            "retrieved chunks only, and reports its sources and limitations."
        )

    with right:
        st.subheader("Live configuration")
        config = common.get_runtime_config()
        if config is None:
            st.info(
                "Configuration unavailable - the API is not reachable. "
                "Start it with `uvicorn src.main:app`."
            )
        else:
            cascade = config.get("llm_cascade") or []
            dense_model = (config.get("dense_model") or "-").split("/")[-1]
            st.markdown(
                f"- **Search:** `{config['search_strategy']}` (dense + BM25 + RRF)\n"
                f"- **Expansion:** `{config['expansion_strategy']}`\n"
                f"- **Reranker:** `{config['reranker_strategy']}`\n"
                f"- **Dense model:** `{dense_model}`\n"
                f"- **LLM cascade:** {' → '.join(f'`{m}`' for m in cascade) or '-'}"
            )
            st.caption("Reported live by the API's /metrics endpoint.")

    st.subheader("Try it")
    st.markdown("Open **Ask** in the sidebar and start with one of these:")
    for example in ask.EXAMPLES:
        st.markdown(f"- *{example}*")
    st.caption(
        "Prefer to see the machinery? The **Retrieval Inspector** shows the raw "
        "ranked chunks for any query, and **Benchmarks** shows the measured "
        "evidence behind the production configuration."
    )
