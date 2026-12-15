"""YOLOF-Soup: Component-specific parameter weight merging for YOLOF object detection."""

from __future__ import annotations

import logging as _logging

from yolof_soup.config.settings import (
    BootstrapConfig,
    DatasetSplitsConfig,
    HardwareConfig,
    LandscapeConfig,
    MergeConfig,
    PackageConfig,
    PathConfig,
)
from yolof_soup.logging import configure_logging

__version__ = "0.2.0"

# Library best practice: attach a NullHandler so importing yolof_soup never
# emits "No handler found" warnings or creates log files on disk.
_logging.getLogger(__name__).addHandler(_logging.NullHandler())

__all__ = [
    "__version__",
    "BootstrapConfig",
    "DatasetSplitsConfig",
    "HardwareConfig",
    "LandscapeConfig",
    "MergeConfig",
    "PackageConfig",
    "PathConfig",
    "configure_logging",
]
