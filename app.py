"""Dashboard entry point: page config, theme tweaks, and navigation."""

import streamlit as st

from views import ask, benchmarks, common, inspector, overview

st.set_page_config(
    page_title="Cross-Repo RAG",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { max-width: 1150px; padding-top: 3rem; }
    [data-testid="stMetricValue"] { font-size: 1.6rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

navigation = st.navigation(
    [
        st.Page(
            overview.page,
            title="Overview",
            icon=":material/home:",
            url_path="overview",
            default=True,
        ),
        st.Page(ask.page, title="Ask", icon=":material/forum:", url_path="ask"),
        st.Page(
            inspector.page,
            title="Retrieval Inspector",
            icon=":material/manage_search:",
            url_path="inspector",
        ),
        st.Page(
            benchmarks.page,
            title="Benchmarks",
            icon=":material/monitoring:",
            url_path="benchmarks",
        ),
    ]
)

common.render_sidebar_status()
navigation.run()
