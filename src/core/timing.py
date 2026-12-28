import time
import logging
from contextlib import contextmanager

from src.core.exceptions import OffTopicError

logger = logging.getLogger(__name__)


@contextmanager
def log_duration(stage_name: str, **metadata):
    """
    Context manager measuring system latency. Explicitly logs failures
    with a full traceback if an active exception is encountered.
    """
    start_time = time.perf_counter()
    success = False
    try:
        yield
        success = True
    except OffTopicError:  # the guardrail working, not a failure
        logger.info(f"[TURNED AWAY] {stage_name}")
        raise
    except Exception:
        # Automatically extracts the active traceback context and dumps to logs/app.log
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        meta_str = " | ".join(f"{k}: {v}" for k, v in metadata.items())
        log_msg = f"[FAILED] {stage_name}"
        if meta_str:
            log_msg += f" | {meta_str}"
        log_msg += f" | Latency: {elapsed_ms:.2f} ms"

        logger.exception(log_msg)
        raise
    finally:
        if success:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            meta_str = " | ".join(f"{k}: {v}" for k, v in metadata.items())
            log_msg = f"[SUCCESS] {stage_name}"
            if meta_str:
                log_msg += f" | {meta_str}"
            log_msg += f" | Latency: {elapsed_ms:.2f} ms"
            logger.info(log_msg)
