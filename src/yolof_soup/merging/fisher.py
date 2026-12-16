"""Empirical Fisher information trace weighted decoder merging (Chapter 3, Section 3.4, Step 5)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import torch

from yolof_soup.io.subspaces import partition_state_dict
from yolof_soup.merging.base import (
    SoupResult,
    blend_subspace_states,
    normalize_simplex_weights,
)


def normalize_fisher_traces(
    traces: Sequence[float],
    *,
    inverse: bool = False,
    eps: float = 1e-12,
) -> list[float]:
    """Convert raw Fisher/Hessian traces into normalized simplex mixing weights."""
    arr = np.asarray(traces, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("traces must be a non-empty 1D sequence.")
    if np.any(arr < 0):
        raise ValueError("Fisher traces must be non-negative.")

    raw = 1.0 / np.maximum(arr, eps) if inverse else np.maximum(arr, eps)
    return normalize_simplex_weights(raw.tolist())


def build_fisher_decoder_soup(
    ingredient_states: Sequence[Mapping[str, torch.Tensor]],
    *,
    cls_traces: Sequence[float],
    reg_traces: Sequence[float],
    obj_traces: Sequence[float],
    inverse: bool = False,
) -> SoupResult:
    """Merge decoder subspaces in proportion to empirical Fisher traces (Condition C4).

    Retains the uniform 1/N backbone and dilated encoder while weighting the
    classification, regression, and objectness subspaces according to their
    normalized Fisher information traces.
    """
    if not ingredient_states:
        raise ValueError("ingredient_states must be non-empty.")

    n = len(ingredient_states)
    uniform = [1.0 / n] * n
    cls_w = normalize_fisher_traces(cls_traces, inverse=inverse)
    reg_w = normalize_fisher_traces(reg_traces, inverse=inverse)
    obj_w = normalize_fisher_traces(obj_traces, inverse=inverse)

    part = partition_state_dict(ingredient_states[0])
    merged = blend_subspace_states(
        ingredient_states,
        backbone_weights=uniform,
        cls_weights=cls_w,
        reg_weights=reg_w,
        obj_weights=obj_w,
        partition=part,
    )
    return SoupResult(
        strategy="fisher_decoder",
        state_dict=merged,
        weights={
            "backbone_encoder": uniform,
            "classification": cls_w,
            "regression": reg_w,
            "objectness": obj_w,
        },
        metadata={
            "inverse": inverse,
            "cls_traces": list(cls_traces),
            "reg_traces": list(reg_traces),
            "obj_traces": list(obj_traces),
        },
    )
