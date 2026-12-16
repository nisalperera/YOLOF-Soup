"""Checkpoint and metadata I/O for YOLOF-Soup.

Supports loading baseline and ingredient checkpoints (Chapter 3, Section 3.4,
Step 1) in YOLOF/Detectron2 format ``{"model": state_dict, ...}`` as well as
bare PyTorch state dictionaries, without requiring Detectron2 or YOLOF to be
installed for CPU-only state-dict manipulation.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)

StateDict = dict[str, torch.Tensor]


def load_checkpoint_state(path: str | Path) -> StateDict:
    """Load a checkpoint file onto CPU and return its bare parameter state dict."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(raw, Mapping):
        if "model" in raw and isinstance(raw["model"], Mapping):
            return {str(k): v for k, v in raw["model"].items()}
        if "state_dict" in raw and isinstance(raw["state_dict"], Mapping):
            return {str(k): v for k, v in raw["state_dict"].items()}
        return {str(k): v for k, v in raw.items() if isinstance(v, torch.Tensor)}

    raise TypeError(f"Unsupported checkpoint object type in {ckpt_path}: {type(raw)!r}")


def load_baseline_checkpoint(path: str | Path) -> StateDict:
    """Load the converged baseline checkpoint (theta_0)."""
    logger.info("Loading baseline checkpoint: %s", path)
    return load_checkpoint_state(path)


def load_checkpoint_states(paths: Sequence[str | Path]) -> list[StateDict]:
    """Load an ordered sequence of checkpoints and return their CPU state dicts."""
    states: list[StateDict] = []
    for path in paths:
        logger.info("Loading checkpoint: %s", path)
        states.append(load_checkpoint_state(path))
    return states


def load_checkpoint_metadata(path: str | Path) -> dict[str, Any] | None:
    """Return the optional ``metadata`` dictionary stored inside a checkpoint."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(raw, Mapping):
        meta = raw.get("metadata")
        if isinstance(meta, dict):
            return meta
    return None


def save_checkpoint(
    path: str | Path,
    state_dict: Mapping[str, torch.Tensor],
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a state dict in YOLOF/Detectron2 ``{"model": ...}`` format."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {"model": dict(state_dict)}
    if metadata is not None:
        payload["metadata"] = metadata

    torch.save(payload, str(output_path))
    logger.info("Checkpoint saved -> %s", output_path)
    return output_path


def save_ingredient_checkpoints(
    paths: Sequence[str | Path],
    state_dicts: Sequence[Mapping[str, torch.Tensor]],
    metadatas: Sequence[dict[str, Any] | None] | None = None,
) -> list[Path]:
    """Bulk-save a sequence of state dicts to their corresponding paths."""
    if len(paths) != len(state_dicts):
        raise ValueError("paths and state_dicts must have the same length.")
    metas: Sequence[dict[str, Any] | None] = (
        metadatas if metadatas is not None else [None] * len(paths)
    )
    if len(metas) != len(paths):
        raise ValueError("metadatas must match the length of paths.")
    return [save_checkpoint(p, sd, metadata=m) for p, sd, m in zip(paths, state_dicts, metas)]


def save_metadata_json(path: str | Path, metadata: Mapping[str, Any]) -> Path:
    """Write a metadata dictionary to a formatted JSON file."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metadata, indent=4, default=str), encoding="utf-8")
    logger.info("Metadata saved -> %s", output_path)
    return output_path
