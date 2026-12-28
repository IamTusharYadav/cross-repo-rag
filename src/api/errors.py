from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from src.core.exceptions import (
    BaseRAGException,
    BudgetExceededError,
    RepositoryNotFoundError,
    VectorStoreError,
    LLMProviderError,
    IngestionError,
    OffTopicError,
)

# Explicit presentation map linking Domain Exceptions -> Web HTTP status codes
EXCEPTION_HTTP_MAP = {
    RepositoryNotFoundError: 404,
    IngestionError: 422,
    OffTopicError: 422,
    LLMProviderError: 502,
    BudgetExceededError: 503,
    VectorStoreError: 503,
}


def register_exception_handlers(app: FastAPI) -> None:
    """
    Wires up the global middleware translation layer on the FastAPI application instance.
    Guarantees every error returns an identical, structured JSON contract.
    """

    @app.exception_handler(BaseRAGException)
    async def handle_domain_exception(request: Request, exc: BaseRAGException):
        # Look up the appropriate status code, or default to 500 Internal Server Error
        status_code = 500
        for exc_type, status in EXCEPTION_HTTP_MAP.items():
            if isinstance(exc, exc_type):
                status_code = status
                break

        # Build standard production response schema payload
        return JSONResponse(
            status_code=status_code,
            content={
                "success": False,
                "error": {
                    "code": exc.error_code,
                    "message": exc.message,
                    "details": exc.details,
                },
            },
        )

    @app.exception_handler(Exception)
    async def handle_unhandled_exception(request: Request, exc: Exception):
        """Catch-all for unhandled fallback errors (Python bugs, syntax limits)."""
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": {
                    "code": "RAG_INTERNAL_SERVER_ERROR",
                    "message": "An unexpected server-side error occurred.",
                    "details": {"type": type(exc).__name__},
                },
            },
        )
