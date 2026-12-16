"""Joint and tri-component learned decoder merging (Chapter 3, Section 3.4, Steps 7-8)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from yolof_soup.io.subspaces import partition_state_dict
from yolof_soup.merging.base import (
    SoupResult,
    bake_temperature_into_head,
    blend_subspace_states,
    normalize_simplex_weights,
)


def build_joint_learned_decoder_soup(
    ingredient_states: Sequence[Mapping[str, torch.Tensor]],
    *,
    alpha: Sequence[float],
    temperature: float = 1.0,
) -> SoupResult:
    """Assemble a jointly learned decoder soup with shared mixing vector and temperature (Condition C5).

    The backbone and dilated encoder remain locked at their uniform 1/N average,
    while a single simplex mixing vector ``alpha`` and a shared scalar temperature
    ``temperature`` are applied across all three decoder subspaces and baked into
    the static merged decoder weights.
    """
    if not ingredient_states:
        raise ValueError("ingredient_states must be non-empty.")

    n = len(ingredient_states)
    uniform = [1.0 / n] * n
    norm_alpha = normalize_simplex_weights(alpha)
    part = partition_state_dict(ingredient_states[0])

    merged = blend_subspace_states(
        ingredient_states,
        backbone_weights=uniform,
        cls_weights=norm_alpha,
        reg_weights=norm_alpha,
        obj_weights=norm_alpha,
        shared_weights=norm_alpha,
        partition=part,
    )
    calibrated = bake_temperature_into_head(
        merged,
        cls_temperature=temperature,
        reg_temperature=temperature,
        obj_temperature=temperature,
    )
    return SoupResult(
        strategy="joint_learned_decoder",
        state_dict=calibrated,
        weights={
            "backbone_encoder": uniform,
            "decoder": norm_alpha,
        },
        temperatures={"shared": float(temperature)},
        metadata={"num_ingredients": n},
    )


def build_tri_component_learned_decoder_soup(
    ingredient_states: Sequence[Mapping[str, torch.Tensor]],
    *,
    cls_alpha: Sequence[float],
    reg_alpha: Sequence[float],
    obj_alpha: Sequence[float],
    cls_temperature: float = 1.0,
    reg_temperature: float = 1.0,
    obj_temperature: float = 1.0,
) -> SoupResult:
    """Assemble a tri-component learned decoder soup with independent temperatures (Condition C6).

    The backbone and dilated encoder remain locked at their uniform 1/N average,
    while independent mixing vectors and scalar temperatures are applied to the
    classification, regression, and objectness subspaces and baked directly into
    the static merged decoder weights.
    """
    if not ingredient_states:
        raise ValueError("ingredient_states must be non-empty.")

    n = len(ingredient_states)
    uniform = [1.0 / n] * n
    cls_w = normalize_simplex_weights(cls_alpha)
    reg_w = normalize_simplex_weights(reg_alpha)
    obj_w = normalize_simplex_weights(obj_alpha)
    part = partition_state_dict(ingredient_states[0])

    merged = blend_subspace_states(
        ingredient_states,
        backbone_weights=uniform,
        cls_weights=cls_w,
        reg_weights=reg_w,
        obj_weights=obj_w,
        partition=part,
    )
    calibrated = bake_temperature_into_head(
        merged,
        cls_temperature=cls_temperature,
        reg_temperature=reg_temperature,
        obj_temperature=obj_temperature,
    )
    return SoupResult(
        strategy="tri_component_learned_decoder",
        state_dict=calibrated,
        weights={
            "backbone_encoder": uniform,
            "classification": cls_w,
            "regression": reg_w,
            "objectness": obj_w,
        },
        temperatures={
            "classification": float(cls_temperature),
            "regression": float(reg_temperature),
            "objectness": float(obj_temperature),
        },
        metadata={"num_ingredients": n},
    )
