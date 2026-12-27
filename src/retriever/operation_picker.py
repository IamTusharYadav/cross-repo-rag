import logging
from functools import lru_cache
from typing import Any, Dict, List, Tuple

from src.core.exceptions import BaseRAGException
from src.core.llm import LLMCascade

logger = logging.getLogger(__name__)

MAX_PICKED = 2


class OperationPicker:
    """Chooses which backend operations a plain-words question is about.

    People say "delete one size of a product"; the code says `productVariantDelete`.
    Search can't bridge that reliably, and the operation is the link between both projects.
    Returns [] on any failure, so search carries on without it.
    """

    def __init__(self):
        self.llm = LLMCascade()
        # The page searches and answers in two calls: the second must not pay again.
        self._ask = lru_cache(maxsize=500)(self._ask)

    def pick(self, question: str, operations: Tuple[str, ...]) -> List[str]:
        if not operations:
            return []
        try:
            return list(self._ask(question, operations))
        except BaseRAGException as e:
            logger.warning(f"Operation picking unavailable, searching without it: {e}")
            return []

    def _ask(self, question: str, operations: Tuple[str, ...]) -> Tuple[str, ...]:
        def parse(raw: Dict[str, Any]) -> Tuple[str, ...]:
            chosen = [name for name in raw["operations"] if name in operations]
            return tuple(dict.fromkeys(chosen))[:MAX_PICKED]

        messages = [
            {
                "role": "system",
                "content": (
                    "Staff run a shop from a dashboard, which calls these backend operations:\n"
                    f"{', '.join(operations)}\n\n"
                    f"Pick the operations the user's question is about, the most relevant first, at most {MAX_PICKED}. "
                    "Pick a second one only if the question needs it, or could be read as meaning either. "
                    "Pick none if no operation fits.\n"
                    'Reply with JSON only: {"operations": ["name"]}'
                ),
            },
            {"role": "user", "content": question},
        ]
        chosen, model = self.llm.complete(messages, {"type": "json_object"}, parse, effort="low")
        logger.info(f"Operations picked by {model}: {chosen}")
        return chosen
