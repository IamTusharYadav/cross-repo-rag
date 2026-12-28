"""Checks, without AI, that an answer cites only what it was given."""
import re
from typing import List

from src.retriever.models import RetrievedDocument

_QUOTED = re.compile(r"```\w*\n(.*?)```|`([^`\n]+)`", re.S)
_PATH = re.compile(r"[\w./\[\]-]+\.(?:py|tsx?|jsx?|graphql|md)")
# snake_case, camelCase, or CAPITALS: names from code rather than plain words.
_NAME = re.compile(r"\b(?=\w*(?:_|[a-z][A-Z]|[A-Z]{4}))[A-Za-z]\w*")


def ungrounded(answer: str, question: str, documents: List[RetrievedDocument]) -> List[str]:
    """Files and names the answer puts in code style that are neither in the code nor the question."""
    paths = ["/" + d.file_path for d in documents]
    known = set(re.findall(r"\w+", " ".join([question, *paths, *(d.chunk_text for d in documents)])))
    unknown = []
    for match in _QUOTED.finditer(answer):
        quoted = (match[1] or match[2]).strip()
        if _PATH.fullmatch(quoted):
            if not any(path.endswith("/" + quoted.lstrip("/")) for path in paths):
                unknown.append(quoted)
        else:
            unknown += [name for name in _NAME.findall(quoted) if name not in known]
    return list(dict.fromkeys(unknown))
