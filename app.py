import os
from pathlib import Path

import streamlit as st
import requests

from src.core.config import settings

st.set_page_config(
    page_title="Cross-Repo RAG",
    layout="wide",
    initial_sidebar_state="expanded",
)

EVAL_REPORT_PATH = Path("eval/report.md")
API_URL = os.getenv("BACKEND_API_URL", "http://localhost:8000")

st.sidebar.markdown("# Cross-Repo RAG")
view = st.sidebar.radio("View", ["Query", "Retrieval Inspector", "Benchmarks"])

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"""
    **Stack**
    - Dense: `{settings.DENSE_EMBEDDING_MODEL.split("/")[-1]}`
    - Sparse: BM25 (FastEmbed)
    - Vector store: Qdrant
    - API: FastAPI
    """
)

# View 1: Query — full RAG (retrieve + generate)
if view == "Query":
    st.title("Ask a question across FastAPI + Qdrant")
    st.markdown(
        "Ask a technical question spanning both codebases. The pipeline retrieves "
        "the most relevant chunks and generates a grounded answer with sources."
    )

    query = st.text_input(
        "Question",
        placeholder="e.g., How do I initialize a Qdrant client inside a FastAPI lifespan?",
        key="query_input",
    )

    if st.button("Run", type="primary"):
        if not query.strip():
            st.warning("Enter a question first.")
        else:
            with st.spinner("Retrieving and generating…"):
                try:
                    response = requests.post(
                        f"{API_URL}/query", json={"query": query}, timeout=30
                    )
                    if response.status_code == 200:
                        data = response.json()

                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("LLM latency", f"{data['llm_latency_ms']} ms")
                        col2.metric(
                            "Total latency", f"{data['total_pipeline_latency_ms']} ms"
                        )
                        col3.metric("Prompt tokens", data["prompt_tokens"])
                        col4.metric("Model", data["model_name"].split("/")[0])

                        st.markdown("### Answer")
                        st.markdown(data["answer"])

                        if data["limitations"]:
                            st.markdown("#### Limitations")
                            for lim in data["limitations"]:
                                st.markdown(f"- *{lim}*")

                        if data["supporting_symbols"]:
                            st.markdown("#### Referenced symbols")
                            st.markdown(
                                ", ".join(f"`{s}`" for s in data["supporting_symbols"])
                            )
                    else:
                        st.error(f"API error {response.status_code}: {response.text}")
                except Exception as ex:
                    st.error(f"Could not reach the API at {API_URL}: {ex}")

# View 2: Retrieval Inspector — retrieval only, no LLM (uses /retrieve)
elif view == "Retrieval Inspector":
    st.title("Retrieval Inspector")
    st.markdown("See the raw chunks retrieved for a query — no LLM generation.")

    query = st.text_input(
        "Query",
        placeholder="Search both repositories…",
        key="inspect_input",
    )

    if st.button("Retrieve"):
        if not query.strip():
            st.warning("Enter a query first.")
        else:
            with st.spinner("Retrieving…"):
                try:
                    response = requests.post(
                        f"{API_URL}/retrieve", json={"query": query}, timeout=30
                    )
                    if response.status_code == 200:
                        data = response.json()
                        docs = data["documents"]
                        st.caption(
                            f"{data['document_count']} chunks in "
                            f"{data['retrieval_latency_ms']} ms"
                        )
                        if not docs:
                            st.info("No chunks retrieved for this query.")
                        else:
                            for idx, doc in enumerate(docs, start=1):
                                with st.expander(
                                    f"[{idx}] {doc.get('repo', '?')} · {doc.get('file_path', '?')}"
                                ):
                                    st.markdown(
                                        f"**Symbol:** `{doc.get('symbol_name') or 'module-level'}`  \n"
                                        f"**Lines:** {doc.get('start_line', '?')}–{doc.get('end_line', '?')}"
                                    )
                                    st.code(
                                        doc.get("chunk_text", ""),
                                        language=(doc.get("language") or "python").lower(),
                                    )
                    else:
                        st.error(f"API error {response.status_code}: {response.text}")
                except Exception as ex:
                    st.error(f"Could not reach the API at {API_URL}: {ex}")

# View 3: Benchmarks — renders the live eval report
elif view == "Benchmarks":
    st.title("Retrieval benchmark")
    st.markdown(
        "Ablation across retrieval configs on the 30-question benchmark "
        "(`eval/dataset_v3.json`). Methodology and history: `docs/decisions.md`."
    )
    if EVAL_REPORT_PATH.exists():
        st.markdown(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
    else:
        st.warning(
            "No benchmark report found. Run `python -m eval.run_eval` to generate "
            f"`{EVAL_REPORT_PATH}`; this page renders it directly."
        )
