"""Backward-compatibility shim for legacy ``yolof_soup.utils.global_logger``."""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

from yolof_soup.logging import configure_logging


def get_logger(
    level: int = logging.INFO,
    add_file_handler: bool = False,
    log_file: str | None = None,
    log_dir: str = "logs",
) -> logging.Logger:
    """Deprecated compatibility wrapper around :func:`yolof_soup.logging.configure_logging`."""
    warnings.warn(
        "yolof_soup.utils.global_logger.get_logger is deprecated; "
        "use logging.getLogger(__name__) in library code and "
        "yolof_soup.logging.configure_logging() in CLI entrypoints.",
        DeprecationWarning,
        stacklevel=2,
    )
    resolved_file = Path(log_dir) / log_file if (add_file_handler and log_file) else None
    return configure_logging(level=level, log_file=resolved_file)
