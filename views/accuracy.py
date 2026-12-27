"""Accuracy: the retrieval benchmark in plain words, with the full table below."""

import html

import pandas as pd
import streamlit as st

from views import common

# Report column -> what a visitor can understand.
SETUPS = {
    "Dense Baseline": "Meaning only",
    "Hybrid (Dense + BM25 + RRF)": "Meaning + exact words",
    "Hybrid + Repo Expansion": "Plus a second look per project",
    "Hybrid + All-Repos Expansion": "Always search both projects",
    "Hybrid + Repo Expansion + Cross-Encoder": "Plus an AI re-ranker",
}


def _bars(row: pd.Series) -> str:
    cells = []
    for setup, value in row.items():
        live = " live" if setup == common.PRODUCTION_CONFIG else ""
        label = SETUPS.get(setup, setup) + (" (this site)" if live else "")
        cells.append(
            f'<div class="{live}">{html.escape(label)}</div>'
            f'<div class="track"><div class="fill{live}" style="width:{value:.0%}"></div></div>'
            f'<div class="value{live}">{value:.0%}</div>'
        )
    return f'<div class="bars">{"".join(cells)}</div>'


def page() -> None:
    with st.container(key="lead"):
        st.title("How accurate is the search?", anchor=False)
        st.markdown(
            "An answer can only be as good as the code it is based on. So the search "
            "was tested on 30 questions where the right files are known."
        )

    tables = common.load_report_tables()
    if not tables:
        st.info("The test results aren't available right now.")
        return
    scores = tables[0]
    live = scores[common.PRODUCTION_CONFIG]
    both_projects = tables[2].at["cross-repo", common.PRODUCTION_CONFIG]

    columns = st.columns(3, gap="medium")
    columns[0].metric("Reaches the right projects", f"{live['Repository Recall']:.0%}")
    columns[1].metric(
        "Needed files in the first 10", f"{live['Strict Recall@10']:.0%}"
    )
    columns[2].metric(
        "19 of 20 searches finish within", f"{live['P95 Latency (ms)'] / 1000:.1f} s",
        help="Search only. Writing the answer comes on top.",
    )

    with st.container(key="answer"):
        st.header("Where it struggles", anchor=False)
        st.markdown(
            "Questions that need one exact file from each project. The search usually "
            "puts one of them near the top, but rarely both: it scores "
            f"{both_projects:.2f} on that test, where 0.50 is the best possible."
        )

    st.header("Which kind of search finds the needed files", anchor=False)
    st.caption("Share of the needed files in the first 10 results, averaged over 30 questions")
    st.html(_bars(scores.loc["Strict Recall@10"]))
    st.caption(
        "The AI re-ranker isn't used: it scored lower and took over 12 seconds. "
        "Differences of a few points mean little with only 30 questions."
    )

    with st.expander("All measurements"):
        st.dataframe(scores.style.format("{:,.3f}"), width="stretch")
        st.markdown(
            "How each one is defined, and why each choice was made: "
            "[decision log](https://github.com/IamTusharYadav/cross-repo-rag/blob/main/docs/decisions.md)"
        )
