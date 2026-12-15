"""Standardized logging setup for YOLOF-Soup CLI and application entrypoints.

Library modules should simply use ``logging.getLogger(__name__)`` and never
configure handlers at import time. Call :func:`configure_logging` once at
process startup (for example, inside the CLI entrypoint).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

DEFAULT_LOG_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(name)s | %(funcName)s | %(message)s"
)
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(
    level: int | str = logging.INFO,
    log_file: str | Path | None = None,
    *,
    logger_name: str = "yolof_soup",
    fmt: str = DEFAULT_LOG_FORMAT,
    datefmt: str = DEFAULT_DATE_FORMAT,
) -> logging.Logger:
    """Configure console (and optional file) logging for the package root logger."""
    resolved_level = (
        getattr(logging, level.upper(), logging.INFO)
        if isinstance(level, str)
        else level
    )
    logger = logging.getLogger(logger_name)
    logger.setLevel(resolved_level)

    # Clear existing non-NullHandler handlers to prevent duplicate log lines.
    logger.handlers = [
        h for h in logger.handlers if isinstance(h, logging.NullHandler)
    ]

    formatter = logging.Formatter(fmt=fmt, datefmt=datefmt)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(resolved_level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(resolved_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger
