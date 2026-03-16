import functools
import time
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def log_execution(func):
    """
    Decorator that records execution time and logs success/failure.
    Applied to classification and preprocessing functions for monitoring.
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        try:
            result = func(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            logger.info(f"{func.__name__} completed in {elapsed_ms:.2f}ms")
            return result
        except Exception as e:
            logger.error(f"{func.__name__} failed: {e}")
            raise
    return wrapper


def validate_input(func):
    """
    Decorator that ensures review text is non-empty before classification.
    """
    @functools.wraps(func)
    def wrapper(self, text, *args, **kwargs):
        if not text or not text.strip():
            raise ValueError(f"Empty review text passed to {func.__name__}")
        return func(self, text, *args, **kwargs)
    return wrapper