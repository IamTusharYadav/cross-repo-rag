# src/core/exceptions.py
from typing import Any, Dict, Optional


class BaseRAGException(Exception):
    """
    Base structural exception for all core system states.
    """

    def __init__(
        self,
        message: str,
        error_code: str,
        internal_message: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(message)
        self.message = message  # Safe for client/end-user view
        self.error_code = error_code  # Stable reference tracking code
        self.internal_message = internal_message or message  # Detailed developer view
        self.details = details or {}  # Pure machine-readable key-value payloads


# Domain Layer Exceptions
class IngestionError(BaseRAGException):
    """Raised when repository delta parsing, token validation, or AST tracking collapses."""

    def __init__(
        self,
        message: str,
        internal_message: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            message=message,
            error_code="RAG_INGEST_FAIL",
            internal_message=internal_message,
            details=details,
        )


class VectorStoreError(BaseRAGException):
    """Raised when underlying query operations or data points fail to resolve on Qdrant."""

    def __init__(
        self,
        message: str,
        internal_message: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            message=message,
            error_code="RAG_DB_UNAVAILABLE",
            internal_message=internal_message,
            details=details,
        )


class LLMProviderError(BaseRAGException):
    """Raised when third-party provider APIs time out, hit rate-limits, or reject keys."""

    def __init__(
        self,
        message: str,
        internal_message: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            message=message,
            error_code="RAG_LLM_TIMEOUT",
            internal_message=internal_message,
            details=details,
        )


class BudgetExceededError(BaseRAGException):
    """Raised when only paid models are left and today's budget is spent."""

    def __init__(self):
        super().__init__(
            message="The daily AI budget is used up. It resets at midnight UTC.",
            error_code="RAG_BUDGET_REACHED",
        )


class OffTopicError(BaseRAGException):
    """Raised when a question has nothing to do with the indexed projects."""

    def __init__(self):
        super().__init__(
            message=(
                "This site only answers questions about how Saleor's dashboard and backend work. "
                "Try something like: What happens when staff refund an order?"
            ),
            error_code="RAG_OFF_TOPIC",
        )


class RepositoryNotFoundError(BaseRAGException):
    """Raised when a context query targets a code workspace that hasn't completed ingestion."""

    def __init__(
        self,
        message: str,
        internal_message: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            message=message,
            error_code="RAG_REPO_NOT_FOUND",
            internal_message=internal_message,
            details=details,
        )
