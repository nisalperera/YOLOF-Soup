"""Baseline static uniform merging strategies (Chapter 3, Section 3.4, Step 4)."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence

import torch

from yolof_soup.io.checkpoints import StateDict
from yolof_soup.io.subspaces import (
    assemble_subspaces,
    compute_mean_state,
    extract_subspace,
    partition_state_dict,
)
from yolof_soup.merging.base import SoupResult

logger = logging.getLogger(__name__)

EvaluateFn = Callable[[StateDict], float]


def build_global_uniform_soup(
    ingredient_states: Sequence[Mapping[str, torch.Tensor]],
) -> SoupResult:
    """Merge every model weight via a single global 1/N arithmetic mean (Condition C1)."""
    if not ingredient_states:
        raise ValueError("ingredient_states must be non-empty.")

    n = len(ingredient_states)
    uniform = [1.0 / n] * n
    merged = compute_mean_state(ingredient_states)
    return SoupResult(
        strategy="global_uniform",
        state_dict=merged,
        weights={"global": uniform},
        metadata={"num_ingredients": n},
    )


def build_selected_backbone_uniform_decoder_soup(
    ingredient_states: Sequence[Mapping[str, torch.Tensor]],
    evaluate_fn: EvaluateFn,
    *,
    ingredient_names: Sequence[str] | None = None,
) -> SoupResult:
    """Pair a component-uniform decoder with the best ingredient backbone/encoder (Condition C2).

    Evaluates each ingredient's backbone and encoder paired with the uniformly
    averaged decoder subspaces via ``evaluate_fn`` (e.g., on the 3,047-image
    fine-tuning evaluation split) and retains the highest-scoring configuration.
    """
    if not ingredient_states:
        raise ValueError("ingredient_states must be non-empty.")

    n = len(ingredient_states)
    names = list(ingredient_names) if ingredient_names is not None else [f"ingredient_{i}" for i in range(n)]
    if len(names) != n:
        raise ValueError("ingredient_names must match the length of ingredient_states.")

    part = partition_state_dict(ingredient_states[0])
    uniform = [1.0 / n] * n

    # Component-uniform decoder across cls, reg, obj (and any shared keys).
    decoder_mean = compute_mean_state(ingredient_states, keys=part.decoder_keys)

    best_idx = 0
    best_score = float("-inf")
    best_state: StateDict | None = None
    candidate_scores: dict[str, float] = {}

    for idx, state in enumerate(ingredient_states):
        be_subdict = extract_subspace(state, part.backbone_encoder)
        candidate = assemble_subspaces(be_subdict, decoder_mean)
        score = float(evaluate_fn(candidate))
        candidate_scores[names[idx]] = score
        logger.info("Candidate backbone '%s' score: %.4f", names[idx], score)

        if score > best_score:
            best_score = score
            best_idx = idx
            best_state = candidate

    assert best_state is not None
    return SoupResult(
        strategy="selected_backbone_uniform_decoder",
        state_dict=best_state,
        weights={
            "classification": uniform,
            "regression": uniform,
            "objectness": uniform,
        },
        metrics={"selection_score": best_score},
        selected_backbone_index=best_idx,
        metadata={
            "selected_backbone_name": names[best_idx],
            "candidate_scores": candidate_scores,
        },
    )
