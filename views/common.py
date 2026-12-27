"""Shared plumbing for the dashboard: API access, health, and report parsing.

The dashboard talks to the backend only over HTTP (no src.* imports), so it can
run anywhere the API is reachable.
"""

import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("BACKEND_API_URL", "http://localhost:8000")
EVAL_REPORT_PATH = Path("eval/report.md")

PRODUCTION_CONFIG = "Hybrid + Repo Expansion"
BASELINE_CONFIG = "Dense Baseline"

# Chart colors (validated: contrast >= 3:1 on white, CVD-safe pair). The gray is
# deliberately low-chroma - it de-emphasizes non-production configs while the
# axis labels carry identity.
ACCENT = "#3B6EA5"
NEUTRAL = "#717D8C"

STATUS = {
    "healthy": ("#2E7D46", "Online"),
    "degraded": ("#B7791F", "Degraded"),
    "offline": ("#B3382C", "Offline"),
}


class APIError(Exception):
    """API failure with a message fit to show the user."""


def api_post(path: str, payload: dict, timeout: int = 30) -> dict:
    try:
        response = requests.post(f"{API_URL}{path}", json=payload, timeout=timeout)
    except requests.RequestException:
        raise APIError(
            f"The API at `{API_URL}` is not reachable. If you are running "
            "locally, start it with `uvicorn src.main:app` and try again."
        )
    # Domain errors (budget reached, all LLMs down) carry a user-ready message.
    try:
        message = response.json()["error"]["message"]
    except (ValueError, KeyError, TypeError):
        message = None
    if message:
        raise APIError(message)
    if response.status_code == 429:
        raise APIError("Rate limit reached. Wait a moment and try again.")
    if response.status_code == 503:
        raise APIError(
            "The API is still starting up (models loading) or degraded. "
            "Try again shortly."
        )
    if response.status_code != 200:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise APIError(f"The API returned an error ({response.status_code}): {detail}")
    return response.json()


@st.cache_data(ttl=30, show_spinner=False)
def get_health() -> str:
    """'healthy' | 'degraded' | 'offline' from the live /health endpoint."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=3)
        if response.status_code != 200:
            return "degraded"
        return response.json().get("status", "degraded")
    except Exception:
        return "offline"


@st.cache_data(ttl=300, show_spinner=False)
def get_runtime_config() -> dict | None:
    """Live runtime configuration from /metrics, or None if unreachable."""
    try:
        response = requests.get(f"{API_URL}/metrics", timeout=3)
        return response.json() if response.status_code == 200 else None
    except Exception:
        return None


@st.cache_data(ttl=60, show_spinner=False)
def load_report_tables() -> list[pd.DataFrame] | None:
    """Parses the markdown tables in eval/report.md into DataFrames.

    Returns [aggregate, strict_mrr_by_category, complete_mrr_by_category]
    (whatever tables the report contains, in order), or None if the report
    does not exist. First column of each table becomes the index; remaining
    columns are numeric.
    """
    if not EVAL_REPORT_PATH.exists():
        return None
    blocks, current = [], []
    for line in EVAL_REPORT_PATH.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("|"):
            current.append(line.strip())
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)

    frames = []
    for block in blocks:
        rows = [[cell.strip() for cell in row.strip("|").split("|")] for row in block]
        if len(rows) < 3:  # header + separator + at least one data row
            continue
        frame = pd.DataFrame(rows[2:], columns=rows[0])
        for column in frame.columns[1:]:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frames.append(frame.set_index(frame.columns[0]))
    return frames


def render_sidebar_status() -> None:
    """Live API status + active retrieval strategy, pinned under the nav."""
    color, label = STATUS[get_health()]
    st.sidebar.divider()
    st.sidebar.markdown(
        f'<span style="color:{color};">&#9679;</span> **API {label}**',
        unsafe_allow_html=True,
    )
    config = get_runtime_config()
    if config:
        st.sidebar.caption(
            f"{config['search_strategy']} search · "
            f"{config['expansion_strategy']} expansion · "
            f"reranker: {config['reranker_strategy']}"
        )
    st.sidebar.caption(API_URL)
