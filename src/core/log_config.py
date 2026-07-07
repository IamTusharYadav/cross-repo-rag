import logging
import sys
from logging.handlers import RotatingFileHandler
from src.core.config import settings

VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


def setup_logging():
    """
    Idempotently configures global logging. Inspects existing handlers
    to prevent duplication in shared runtimes (e.g., pytest, uvicorn).
    """
    requested_level = settings.LOG_LEVEL.upper()
    if requested_level not in VALID_LOG_LEVELS:
        raise ValueError(
            f"Invalid LOG_LEVEL configuration: '{settings.LOG_LEVEL}'. "
            f"Must be one of {VALID_LOG_LEVELS}"
        )

    numeric_level = getattr(logging, requested_level)
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    # Ensure log output folder exists safely
    settings.LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file_path = settings.LOG_DIR / "app.log"

    # Idempotent Target Inspection
    has_console = False
    has_file = False

    for handler in root_logger.handlers:
        if isinstance(handler, logging.StreamHandler) and handler.stream == sys.stdout:
            has_console = True
        if isinstance(handler, RotatingFileHandler):
            # Resolve paths cleanly to check if they match our app log target
            if getattr(handler, "baseFilename", None) == str(log_file_path.resolve()):
                has_file = True

    log_format = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Attach Console Handler only if not already initialized by runtime
    if not has_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(log_format)
        console_handler.setLevel(numeric_level)
        root_logger.addHandler(console_handler)

    # Attach Bounded File Handler only if not already initialized by runtime
    if not has_file:
        file_handler = RotatingFileHandler(
            filename=log_file_path,
            maxBytes=10 * 1024 * 1024,  # 10MB bounds
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setFormatter(log_format)
        file_handler.setLevel(numeric_level)
        root_logger.addHandler(file_handler)

    logging.getLogger("src.core.log_config").info(
        f"Logging armed. Active Level: {requested_level} | Target: {log_file_path}"
    )
