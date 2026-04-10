import logging
from pathlib import Path

from backend.utils.config import Settings, get_settings

LOGGER_NAME = "isl_backend"


def configure_logging(settings: Settings | None = None) -> logging.Logger:
    active_settings = settings or get_settings()
    log_path = Path(active_settings.logs_dir) / "app.log"

    logger = logging.getLogger(LOGGER_NAME)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    logger.propagate = False
    return logger


def get_logger() -> logging.Logger:
    return configure_logging(get_settings())

