"""Shared data structures and blending primitives for model merging."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from yolof_soup.io.checkpoints import StateDict
from yolof_soup.io.subspaces import (
    SubspacePartition,
    assemble_subspaces,
    partition_state_dict,
    weighted_average_state_dicts,
)


@dataclass
class SoupResult:
    """Container for a constructed model soup and its provenance metadata."""

    strategy: str
    state_dict: StateDict
    weights: dict[str, list[float]] = field(default_factory=dict)
    temperatures: dict[str, float] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    selected_backbone_index: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def set_deterministic_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible merging."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_simplex_weights(raw_weights: Sequence[float]) -> list[float]:
    """Validate and normalize non-negative weights onto the unit simplex."""
    arr = np.asarray(raw_weights, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("raw_weights must be a non-empty 1D sequence.")
    if np.any(arr < 0):
        raise ValueError("Simplex weights must be non-negative.")
    total = float(arr.sum())
    if total <= 0.0:
        raise ValueError("Sum of weights must be strictly positive.")
    return (arr / total).tolist()


def blend_subspace_states(
    ingredient_states: Sequence[Mapping[str, torch.Tensor]],
    *,
    backbone_weights: Sequence[float],
    cls_weights: Sequence[float],
    reg_weights: Sequence[float],
    obj_weights: Sequence[float],
    shared_weights: Sequence[float] | None = None,
    partition: SubspacePartition | None = None,
) -> StateDict:
    """Blend ingredient state dicts using independent weights per YOLOF subspace."""
    if not ingredient_states:
        raise ValueError("ingredient_states must be non-empty.")

    part = partition or partition_state_dict(ingredient_states[0])
    n = len(ingredient_states)
    resolved_shared = shared_weights if shared_weights is not None else [1.0 / n] * n

    parts: list[StateDict] = []
    if part.backbone_encoder:
        parts.append(
            weighted_average_state_dicts(
                ingredient_states, backbone_weights, keys=part.backbone_encoder
            )
        )
    if part.classification:
        parts.append(
            weighted_average_state_dicts(
                ingredient_states, cls_weights, keys=part.classification
            )
        )
    if part.regression:
        parts.append(
            weighted_average_state_dicts(
                ingredient_states, reg_weights, keys=part.regression
            )
        )
    if part.objectness:
        parts.append(
            weighted_average_state_dicts(
                ingredient_states, obj_weights, keys=part.objectness
            )
        )
    if part.shared:
        parts.append(
            weighted_average_state_dicts(
                ingredient_states, resolved_shared, keys=part.shared
            )
        )

    return assemble_subspaces(*parts)


def bake_temperature_into_head(
    state_dict: Mapping[str, torch.Tensor],
    *,
    cls_temperature: float = 1.0,
    reg_temperature: float = 1.0,
    obj_temperature: float = 1.0,
) -> StateDict:
    """Bake scalar logit/output temperatures directly into static decoder head weights.

    Scales ``cls_score``, ``bbox_pred``, and ``object_pred`` weight/bias tensors
    by ``1 / temperature`` (Chapter 3, Section 3.4, Steps 7-8).
    """
    for name, temp in (
        ("cls_temperature", cls_temperature),
        ("reg_temperature", reg_temperature),
        ("obj_temperature", obj_temperature),
    ):
        if temp <= 0.0:
            raise ValueError(f"{name} must be strictly positive, got {temp}.")

    out: StateDict = {k: v.clone() for k, v in state_dict.items()}
    for key, tensor in out.items():
        if not torch.is_floating_point(tensor):
            continue
        if "cls_score" in key and cls_temperature != 1.0:
            out[key] = (tensor.float() / cls_temperature).to(dtype=tensor.dtype)
        elif "bbox_pred" in key and reg_temperature != 1.0:
            out[key] = (tensor.float() / reg_temperature).to(dtype=tensor.dtype)
        elif ("object_pred" in key or "objectness" in key) and obj_temperature != 1.0:
            out[key] = (tensor.float() / obj_temperature).to(dtype=tensor.dtype)
    return out
