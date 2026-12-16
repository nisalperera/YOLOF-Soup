"""Backward-compatibility shim for legacy ``yolof_soup.utils.logging_utils``."""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

from yolof_soup.logging import configure_logging


class EmptyHandler(logging.NullHandler):
    """Deprecated alias for :class:`logging.NullHandler`."""


class PrintLogger:
    """Deprecated minimal print-based logger."""

    def info(self, msg: object) -> None:
        print(msg)

    def debug(self, msg: object) -> None:
        print(msg)

    def warn(self, msg: object) -> None:
        print(msg)

    def error(self, msg: object) -> None:
        print(msg)

    def critical(self, msg: object) -> None:
        print(msg)


def setup_logging(
    level: int = logging.INFO,
    filename: str = "logs.log",
    use_stdout: bool = True,
) -> logging.Logger:
    """Deprecated compatibility wrapper around :func:`yolof_soup.logging.configure_logging`."""
    warnings.warn(
        "yolof_soup.utils.logging_utils.setup_logging is deprecated; "
        "use yolof_soup.logging.configure_logging() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    _ = use_stdout
    return configure_logging(level=level, log_file=Path("logs") / filename)
