"""Ask: the home page. A question box, then an answer with the code behind it."""

import streamlit as st

from views import common

EXAMPLES = [
    "How do I open and close an AsyncQdrantClient in a FastAPI lifespan?",
    "How do I return Qdrant search results from a FastAPI endpoint?",
    "What happens if a Qdrant request times out inside a FastAPI dependency?",
]
MAX_KEPT_ANSWERS = 8


def _ask(question: str) -> None:
    """Gets an answer and keeps it, so going back to it later costs nothing."""
    try:
        with st.spinner("Reading both codebases, then writing your answer…"):
            result = common.api_post("/query", {"query": question}, timeout=90)
    except common.APIError as ex:
        st.error(str(ex))
        return
    answers = st.session_state.setdefault("answers", [])
    answers[:] = [a for a in answers if a["query"] != question]
    answers.insert(0, result)
    del answers[MAX_KEPT_ANSWERS:]
    st.session_state["current"] = result
    st.rerun()


def _render_sources(documents: list[dict]) -> None:
    st.header("The code behind this answer", anchor=False)
    by_repo = {
        repo: [doc for doc in documents if doc["repo"] == repo] for repo in common.REPOS
    }
    for column, (repo, docs) in zip(st.columns(len(by_repo), gap="medium"), by_repo.items()):
        name = common.REPOS[repo]["name"]
        color = common.REPOS[repo]["color"]
        with column, st.container(key=f"from-{repo}"):
            st.markdown(f"**:{color}[{name}]**")
            if not docs:
                st.caption(f"No {name} code was used for this answer.")
            for i, doc in enumerate(docs):
                source = common.describe_source(doc)
                common.render_source(doc, f"**{source['symbol']}**", expanded=i == 0)


def _render_answer(result: dict) -> None:
    with st.container(key="question"):
        st.title(result["query"], anchor=False)
    with st.container(key="answer"):
        st.markdown(result["answer"])
        if result["limitations"]:
            st.markdown("**What the code didn't show**")
            st.markdown("\n".join(f"- {item}" for item in result["limitations"]))
        model = result["model_name"].split("/")[-1].split(".", 1)[-1]
        st.caption(
            f"Written by {model} in {result['total_pipeline_latency_ms'] / 1000:.1f} "
            "seconds. AI can make mistakes, so check the code below."
        )
    if result["used_documents"]:
        _render_sources(result["used_documents"])


def _render_welcome() -> str | None:
    """Examples and scope. Returns the example that was clicked, if any."""
    clicked = None
    st.space("small")
    with st.container(key="questions"):
        st.markdown("**Try one of these**")
        for example in EXAMPLES:
            if st.button(example, width="stretch"):
                clicked = example

    st.space("medium")
    about = {
        "fastapi": "A Python framework for building web APIs. Its code and docs are searched.",
        "qdrant-client": "The Python library for the Qdrant vector database. Its code and docs are searched.",
    }
    for column, (repo, text) in zip(st.columns(2, gap="medium"), about.items()):
        info = common.REPOS[repo]
        with column, st.container(key=f"about-{repo}"):
            st.markdown(f"**:{info['color']}[{info['name']}]**")
            st.markdown(f"{text} [See it on GitHub]({info['url']})")
    return clicked


def page() -> None:
    current = st.session_state.get("current")
    if current is None:
        with st.container(key="lead"):
            st.title("Ask how FastAPI and Qdrant work together", anchor=False)
            st.markdown(
                "Get an answer written from the source code of both projects, with "
                "the exact code it used shown underneath."
            )

    with st.form("ask_form", border=False, clear_on_submit=current is not None):
        input_col, button_col = st.columns([6, 1], vertical_alignment="bottom")
        question = input_col.text_input(
            "Your question" if current is None else "Ask another question",
            max_chars=1000,
            placeholder="How do I share one Qdrant client across requests?",
        )
        submitted = button_col.form_submit_button("Ask", type="primary", width="stretch")

    if submitted:
        if question.strip():
            _ask(question.strip())
        else:
            st.warning("Type a question first.")

    if current is None:
        example = _render_welcome()
        if example:
            _ask(example)
        return

    _render_answer(current)

    earlier = [a for a in st.session_state["answers"] if a["query"] != current["query"]]
    if earlier:
        with st.container(key="questions"):
            st.header("Your earlier questions", anchor=False)
            for answer in earlier:
                if st.button(answer["query"], width="stretch"):
                    st.session_state["current"] = answer
                    st.rerun()
