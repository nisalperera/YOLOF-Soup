"""Greedy model-soup construction over ranked ingredient checkpoints."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence

import torch

from yolof_soup.io.checkpoints import StateDict
from yolof_soup.io.subspaces import compute_mean_state
from yolof_soup.merging.base import SoupResult

logger = logging.getLogger(__name__)

EvaluateFn = Callable[[StateDict], float]


def build_greedy_soup(
    ingredient_states: Sequence[Mapping[str, torch.Tensor]],
    evaluate_fn: EvaluateFn,
    *,
    initial_scores: Sequence[float] | None = None,
    ingredient_names: Sequence[str] | None = None,
) -> SoupResult:
    """Construct a greedy uniform soup by iteratively adding ingredients that improve score."""
    if not ingredient_states:
        raise ValueError("ingredient_states must be non-empty.")

    n = len(ingredient_states)
    names = list(ingredient_names) if ingredient_names is not None else [f"ingredient_{i}" for i in range(n)]
    if len(names) != n:
        raise ValueError("ingredient_names must match the length of ingredient_states.")

    if initial_scores is not None:
        if len(initial_scores) != n:
            raise ValueError("initial_scores must match the length of ingredient_states.")
        scores = [float(s) for s in initial_scores]
    else:
        scores = [float(evaluate_fn(dict(sd))) for sd in ingredient_states]

    ranked_indices = sorted(range(n), key=lambda i: scores[i], reverse=True)
    selected_indices: list[int] = [ranked_indices[0]]
    best_score = scores[ranked_indices[0]]
    best_state: StateDict = {k: v.clone() for k, v in ingredient_states[ranked_indices[0]].items()}

    for idx in ranked_indices[1:]:
        trial_indices = [*selected_indices, idx]
        trial_state = compute_mean_state([ingredient_states[i] for i in trial_indices])
        trial_score = float(evaluate_fn(trial_state))
        logger.info(
            "Greedy trial +%s -> score=%.4f (best=%.4f)",
            names[idx],
            trial_score,
            best_score,
        )
        if trial_score >= best_score:
            selected_indices = trial_indices
            best_score = trial_score
            best_state = trial_state

    weights = [0.0] * n
    w_val = 1.0 / len(selected_indices)
    for idx in selected_indices:
        weights[idx] = w_val

    return SoupResult(
        strategy="greedy_soup",
        state_dict=best_state,
        weights={"global": weights},
        metrics={"validation_score": best_score},
        metadata={
            "selected_indices": selected_indices,
            "selected_names": [names[i] for i in selected_indices],
        },
    )
