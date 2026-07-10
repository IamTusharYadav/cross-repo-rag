"""Benchmarks - the retrieval ablation report, made readable."""

import re

import streamlit as st

from views import common


def page() -> None:
    st.title("Retrieval benchmarks")
    st.markdown(
        "Ablation of retrieval configurations on the 30-question benchmark "
        "(`eval/dataset_v4.json`), scored retrieval-only - no LLM involved. "
        "Methodology and decision history live in `docs/decisions.md`."
    )

    tables = common.load_report_tables()
    if not tables:
        st.info(
            "No benchmark report found. Generate one with `python -m eval.run_eval` "
            f"- this page renders `{common.EVAL_REPORT_PATH}`."
        )
        return

    report_text = common.EVAL_REPORT_PATH.read_text(encoding="utf-8")
    generated = re.search(r"Generated on: (.+)", report_text)
    if generated:
        st.caption(f"Report generated {generated.group(1).strip()}")

    aggregate = tables[0]
    production = common.PRODUCTION_CONFIG

    st.subheader("All metrics")
    styler = aggregate.style.format("{:,.3f}", na_rep="-")
    if production in aggregate.columns:
        styler = styler.set_properties(
            subset=[production],
            **{"background-color": "#EEF2F7", "font-weight": "600"},
        )
    st.dataframe(styler, width="stretch")
    st.caption(f"Production configuration: **{production}**.")

    with st.expander("Raw report (eval/report.md)"):
        st.markdown(report_text)
