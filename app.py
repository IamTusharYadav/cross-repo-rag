"""Dashboard entry point: page config, styling, and navigation."""

import streamlit as st

from views import accuracy, ask, common, how_it_works, search

st.set_page_config(
    page_title="Cross-Repo RAG: FastAPI and Qdrant questions",
    page_icon=":material/code:",
    layout="wide",
)
st.logo("assets/logo.svg", size="large")
st.html(
    """
    <style>
    .block-container { max-width: 1080px; padding-top: 6rem; padding-bottom: 6rem; }
    .st-key-lead, .st-key-answer { max-width: 760px; }
    .st-key-lead p { font-size: 1.125rem; line-height: 1.6; color: #4A515C; }

    .st-key-question h1 { font-size: 1.75rem; line-height: 1.25; }

    /* Example and earlier questions read as a list, not as centered buttons. */
    .st-key-questions button { justify-content: flex-start; text-align: left; min-height: 48px; }
    .st-key-questions button > div { justify-content: flex-start; }

    /* The signature: a colored edge says which project a piece of code is from. */
    .st-key-from-fastapi, .st-key-about-fastapi { border-top: 3px solid #00796B; padding-top: 12px; }
    .st-key-from-qdrant-client, .st-key-about-qdrant-client { border-top: 3px solid #C41E45; padding-top: 12px; }

    .bars { display: grid; grid-template-columns: minmax(120px, 320px) 1fr 48px; gap: 12px 16px; align-items: center; }
    .bars .track { background: #F5F6F7; border-radius: 4px; height: 20px; }
    .bars .fill { background: #A9B0BA; border-radius: 4px; height: 20px; }
    .bars .live { font-weight: 600; }
    .bars .fill.live { background: #1B1F27; }
    .bars .value { text-align: right; font-variant-numeric: tabular-nums; }
    </style>
    """
)

navigation = st.navigation(
    [
        st.Page(ask.page, title="Ask", default=True),
        st.Page(search.page, title="Search the code", url_path="search"),
        st.Page(how_it_works.page, title="How it works", url_path="how-it-works"),
        st.Page(accuracy.page, title="Accuracy", url_path="accuracy"),
    ],
    position="top",
)

common.warn_if_unavailable()
navigation.run()
