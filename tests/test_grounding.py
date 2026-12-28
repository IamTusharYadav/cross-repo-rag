"""An answer may only cite files and names that were in the code it was given."""

import pytest

from src.generation.grounding import ungrounded
from src.retriever.models import RetrievedDocument

DOCS = [
    RetrievedDocument(
        id="1",
        repo="saleor",
        file_path="saleor/saleor/order/actions.py",
        chunk_id="1",
        chunk_text="def cancel_order(order):\n    order.status = OrderStatus.CANCELED",
        language="python",
    )
]


@pytest.mark.parametrize(
    "answer",
    [
        "See `saleor/saleor/order/actions.py`.",
        "See `saleor/order/actions.py` or `actions.py`.",  # a shorter path to the same file
        "`cancel_order()` sets `OrderStatus.CANCELED`.",
        "`order.status = OrderStatus.CANCELED`",
        "It is `cancelled` for `all items`.",  # plain words, not names from code
        "You asked about `orderExplode`.",  # the visitor's own word
        "No code at all.",
    ],
)
def test_real_sources_pass(answer):
    assert ungrounded(answer, "What is orderExplode?", DOCS) == []


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("See `saleor/saleor/order/refunds.py`.", ["saleor/saleor/order/refunds.py"]),
        ("See `ctions.py`.", ["ctions.py"]),  # the end of a name is not a file
        ("`refund_order()` runs, then `refund_order()` again.", ["refund_order"]),
        ("`OrderStatus.EXPLODED` is set.", ["EXPLODED"]),
        ("It sends `notifyCustomer: true`.", ["notifyCustomer"]),
        ("```python\nmagic_refund(order)\n```", ["magic_refund"]),
    ],
)
def test_made_up_sources_are_found(answer, expected):
    assert ungrounded(answer, "How are refunds made?", DOCS) == expected
