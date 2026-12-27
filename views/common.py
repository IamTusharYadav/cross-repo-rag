"""Shared plumbing for the dashboard: API access, health, and report parsing.

The dashboard talks to the backend only over HTTP (no src.* imports), so it can
run anywhere the API is reachable.
"""

import os
import re
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("BACKEND_API_URL", "http://localhost:8000")
EVAL_REPORT_PATH = Path("eval/report.md")

PRODUCTION_CONFIG = "Hybrid + Repo Expansion"

# repo name in the index -> how visitors see it. Colors are set in config.toml.
REPOS = {
    "fastapi": {
        "name": "FastAPI",
        "color": "green",
        "url": "https://github.com/fastapi/fastapi",
    },
    "qdrant-client": {
        "name": "Qdrant client",
        "color": "red",
        "url": "https://github.com/qdrant/qdrant-client",
    },
}


class APIError(Exception):
    """API failure with a message fit to show the user."""


def api_post(path: str, payload: dict, timeout: int = 30) -> dict:
    try:
        response = requests.post(f"{API_URL}{path}", json=payload, timeout=timeout)
    except requests.RequestException:
        raise APIError("The service isn't responding. Try again in a minute.")
    # Domain errors (budget reached, all LLMs down) carry a user-ready message.
    try:
        message = response.json()["error"]["message"]
    except (ValueError, KeyError, TypeError):
        message = None
    if message:
        raise APIError(message)
    if response.status_code == 429:
        raise APIError("That's a lot of questions at once. Wait a minute and try again.")
    if response.status_code == 503:
        raise APIError("The service is still starting up. Try again in a minute.")
    if response.status_code != 200:
        raise APIError("Something went wrong on our side. Try again in a minute.")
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


def warn_if_unavailable() -> None:
    """Says so up front when questions would fail, and stays silent otherwise."""
    if get_health() != "healthy":
        st.warning(
            "The service is starting up or unavailable, so answers may not work yet. "
            "Try again in a minute."
        )


def describe_source(doc: dict) -> dict:
    """Turns a stored chunk into what a reader needs: label, path, link and code."""
    path = doc["file_path"].split("/", 1)[-1]  # drop the repo folder
    symbol = re.sub(r"\s*\{\s*#.*?\}", "", doc.get("symbol_name") or "")
    symbol = symbol.replace("`", "").replace("::", ".").strip()
    # Chunks open with an embedding header (file, class, method) and a dashed rule.
    code = re.split(r"^-{40}\s*\n", doc.get("chunk_text", ""), maxsplit=1, flags=re.M)
    return {
        "symbol": symbol or path.rsplit("/", 1)[-1],
        "path": path,
        # HEAD, without a line number: the indexed commit was not recorded, so an
        # exact line could point at the wrong code.
        "url": f"{REPOS[doc['repo']]['url']}/blob/HEAD/{path}",
        "code": code[-1].strip("\n"),
        "language": (doc.get("language") or "python").lower(),
        "lines": (
            f"lines {doc['start_line']}–{doc['end_line']}"
            if doc.get("start_line") is not None
            else ""
        ),
    }


def render_source(doc: dict, label: str, expanded: bool = False) -> None:
    source = describe_source(doc)
    with st.expander(label, expanded=expanded):
        where = f"{source['path']}, {source['lines']}" if source["lines"] else source["path"]
        st.caption(f"{where} · [Open on GitHub]({source['url']})")
        # Long chunks scroll in place, so one docs page can't bury the other sources.
        is_long = len(source["code"]) > 700
        st.code(
            source["code"],
            language=source["language"],
            wrap_lines=True,
            height=320 if is_long else "content",
        )
