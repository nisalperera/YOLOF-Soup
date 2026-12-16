"""Backward-compatibility shim for ``yolof_soup.utils.state_dict_utils``.

Use :mod:`yolof_soup.io.state_dict` for new code.
"""

from __future__ import annotations

import warnings

from yolof_soup.io.state_dict import assign_state_to_model, validate_state_dict

warnings.warn(
    "yolof_soup.utils.state_dict_utils is deprecated; use yolof_soup.io.state_dict instead.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["assign_state_to_model", "validate_state_dict"]
