import logging

import pytest

from src.core.exceptions import OffTopicError
from src.core.timing import log_duration


@pytest.mark.parametrize(
    "error, level", [(OffTopicError(), logging.INFO), (ValueError("broken"), logging.ERROR)]
)
def test_only_real_failures_are_logged_as_errors(caplog, error, level):
    with caplog.at_level(logging.INFO), pytest.raises(type(error)):
        with log_duration("search"):
            raise error
    assert [record.levelno for record in caplog.records] == [level]
