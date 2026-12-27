"""How it works: three plain steps, the limits, and the live technical setup."""

import streamlit as st

from views import common


def page() -> None:
    with st.container(key="lead"):
        st.title("How it works", anchor=False)
        st.markdown(
            "Questions about two libraries used together often have no single docs "
            "page. This app reads both codebases and answers from what it finds."
        )

    with st.container(key="answer"):
        st.header("From question to answer", anchor=False)
        st.markdown(
            "1. **Search.** Your question is matched against both projects in two "
            "ways: by meaning, and by exact words such as function names.\n"
            "2. **Look again in each project.** When the first results include both "
            "projects, each one is searched again on its own, so neither crowds out "
            "the other.\n"
            "3. **Write.** An AI model gets only the code that was found. It writes "
            "the answer, names the files it used, and says what the code didn't show."
        )

        st.header("What it can't do", anchor=False)
        st.markdown(
            "- It knows a saved copy of each project, not today's version.\n"
            "- It only knows FastAPI and the Qdrant Python client.\n"
            "- It can miss a file that matters. [Accuracy](/accuracy) shows how often."
        )

        with st.expander("Technical setup"):
            config = common.get_runtime_config()
            if config is None:
                st.caption("The live settings aren't available right now.")
            else:
                models = ", then ".join(
                    f"`{model.split('/')[-1]}`" for model in config["llm_cascade"]
                )
                st.markdown(
                    f"- **Search:** {config['search_strategy']}, dense embeddings and "
                    "BM25 merged with reciprocal rank fusion\n"
                    f"- **Second pass:** {config['expansion_strategy']} expansion\n"
                    f"- **Reranker:** {config['reranker_strategy']}\n"
                    f"- **Embedding model:** `{config['dense_model'].split('/')[-1]}`\n"
                    f"- **Answer models:** {models}, on Amazon Bedrock"
                )
        st.markdown(
            "[Source code on GitHub](https://github.com/IamTusharYadav/cross-repo-rag)"
        )
