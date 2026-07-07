import os
from pathlib import Path

import streamlit as st
import requests

# Configure page metadata layout constraints
st.set_page_config(
    page_title="Cross-Repo RAG Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

EVAL_REPORT_PATH = Path("eval/report.md")

API_URL = os.getenv("BACKEND_API_URL", "http://localhost:8000")

st.sidebar.markdown("# Management Center")
navigation_view = st.sidebar.radio(
    "Select Interface Console View:",
    ["Query Console", "Retrieval Inspector", "Benchmark Analytics Framework"],
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    **Architecture Specifications Summary:**
    * **Dense Embeddings:** BGE-Base-en-v1.5
    * **Lexical Index:** FastEmbed BM25
    * **Vector Target Store:** Qdrant DB
    * **Orchestration:** FastAPI
    """
)

# View 1: Query Console
if navigation_view == "Query Console":
    st.title("Multi-Repository Natural Language Query Interface")
    st.markdown(
        "Ask technical questions spanning multiple codebases simultaneously. The system dynamically resolves cross-library dependencies using automated context reasoning."
    )

    query_string = st.text_input(
        "Enter cross-library programming query:",
        placeholder="e.g., How do I safely initialize a background vector upsert inside a FastAPI lifespan without blocking the event loop?",
        key="nl_query_input",
    )

    if st.button("Execute Pipeline Sync", type="primary"):
        if not query_string.strip():
            st.warning(
                "Please supply a valid text query expression to activate processing channels."
            )
        else:
            with st.spinner(
                "Processing deep retrieval expansion and response compilation..."
            ):
                try:
                    response = requests.post(
                        f"{API_URL}/query", json={"query": query_string}, timeout=30
                    )

                    if response.status_code == 200:
                        data = response.json()

                        # Performance metrics layout cards
                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("LLM Latency", f"{data['llm_latency_ms']} ms")
                        col2.metric(
                            "Total E2E Pipeline",
                            f"{data['total_pipeline_latency_ms']} ms",
                        )
                        col3.metric(
                            "Prompt Footprint", f"{data['prompt_tokens']} Tokens"
                        )
                        col4.metric(
                            "Active Model Target", data["model_name"].split("/")[0]
                        )

                        st.markdown("### Generated Architectural Solution Synthesis")
                        st.markdown(data["answer"])

                        # Architectural boundaries check boxes
                        if data["limitations"]:
                            st.markdown("#### Identified Context Limitations")
                            for lim in data["limitations"]:
                                st.markdown(f"- *{lim}*")

                        if data["supporting_symbols"]:
                            st.markdown("#### Referenced Code Symbols")
                            st.markdown(
                                ", ".join(
                                    [f"`{sym}`" for sym in data["supporting_symbols"]]
                                )
                            )

                    else:
                        st.error(
                            f"API Backend responded with status layout fault: {response.status_code} - {response.text}"
                        )
                except Exception as ex:
                    st.error(f"Could not reach the backend API at {API_URL}: {ex}")

# View 2: Retrieval Inspector
elif navigation_view == "Retrieval Inspector":
    st.title("Real-time Context Retrieval Audit Inspector")
    st.markdown(
        "Inspect raw source chunks pulled from the target vector storage tables."
    )

    query_string = st.text_input(
        "Enter query text to isolate candidate retrieval arrays:",
        placeholder="Search repositories directly...",
        key="inspect_query_input",
    )

    if st.button("Audit Retrieval Layer Layout"):
        if not query_string.strip():
            st.warning("Please define data inputs to query vector tables.")
        else:
            with st.spinner("Fetching active repository database contents..."):
                try:
                    response = requests.post(
                        f"{API_URL}/query", json={"query": query_string}, timeout=30
                    )
                    if response.status_code == 200:
                        data = response.json()
                        docs = data["used_documents"]

                        if not docs:
                            st.info(
                                "No source context chunks were recovered for the provided query string."
                            )
                        else:
                            for idx, doc in enumerate(docs, start=1):
                                # Expander structures showing source document metadata
                                with st.expander(
                                    f"Rank [{idx}] — Repository: {doc.get('repo', 'N/A')} | File: {doc.get('file_path', 'N/A')}"
                                ):
                                    st.markdown(
                                        f"**Target Programming Language:** `{doc.get('language', 'Unknown')}`"
                                    )
                                    st.markdown(
                                        f"**Context Element Symbol:** `{doc.get('symbol_name') or 'Global Context Block'}`"
                                    )
                                    st.markdown(
                                        f"**Line Configurations Range Bounds:** Line {doc.get('start_line', '?')} to Line {doc.get('end_line', '?')}"
                                    )
                                    st.markdown("**Extracted Source Context Text:**")
                                    st.code(
                                        doc.get("chunk_text", ""),
                                        language=doc.get("language", "python").lower(),
                                    )
                    else:
                        st.error(
                            f"Error reading backend telemetry tables: {response.status_code}"
                        )
                except Exception as ex:
                    st.error(f"Could not reach the backend API at {API_URL}: {ex}")

# View 3: Benchmark Results
elif navigation_view == "Benchmark Analytics Framework":
    st.title("Retrieval Ablation Benchmark Results")
    st.markdown(
        "Metrics comparing the retrieval pipeline configurations across the "
        "30-question benchmark dataset (`eval/dataset_v3.json`). "
        "Full methodology and historical results: `docs/decisions.md`."
    )

    if EVAL_REPORT_PATH.exists():
        st.markdown(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
    else:
        st.warning(
            "No benchmark report found. Run `python -m eval.run_eval` to generate "
            f"`{EVAL_REPORT_PATH}`; this page renders it directly."
        )
