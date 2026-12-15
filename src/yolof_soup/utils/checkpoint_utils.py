"""Backward-compatibility shim for ``yolof_soup.utils.checkpoint_utils``.

Use :mod:`yolof_soup.io.checkpoints` for new code.
"""

from __future__ import annotations

import warnings

from yolof_soup.io.checkpoints import (
    load_checkpoint_metadata as load_metadata,
    load_checkpoint_state as load_state,
    load_checkpoint_states as load_states,
    save_checkpoint,
    save_ingredient_checkpoints as save_ingredients,
    save_metadata_json as save_metadata,
)

warnings.warn(
    "yolof_soup.utils.checkpoint_utils is deprecated; use yolof_soup.io.checkpoints instead.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "load_metadata",
    "load_state",
    "load_states",
    "save_checkpoint",
    "save_ingredients",
    "save_metadata",
]
