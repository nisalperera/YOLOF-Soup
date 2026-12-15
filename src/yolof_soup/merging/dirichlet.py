"""Calibration-guided Dirichlet simplex search for decoder merging (Chapter 3, Section 3.4, Step 5)."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import torch

from yolof_soup.io.checkpoints import StateDict
from yolof_soup.io.subspaces import partition_state_dict
from yolof_soup.merging.base import SoupResult, blend_subspace_states

logger = logging.getLogger(__name__)

EvaluateFn = Callable[[StateDict], float]


def build_dirichlet_decoder_soup(
    ingredient_states: Sequence[Mapping[str, torch.Tensor]],
    evaluate_fn: EvaluateFn,
    *,
    num_samples: int = 50,
    concentration: float = 1.0,
    seed: int = 42,
) -> SoupResult:
    """Search independent Dirichlet simplices for decoder subspaces (Condition C3).

    Keeps the backbone and dilated encoder at their uniform 1/N average and
    samples ``num_samples`` independent simplex vectors for classification,
    regression, and objectness subspaces, retaining the highest-scoring soup
    according to ``evaluate_fn`` (evaluated on the calibration split).
    """
    if not ingredient_states:
        raise ValueError("ingredient_states must be non-empty.")
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    if concentration <= 0.0:
        raise ValueError("concentration must be strictly positive.")

    n = len(ingredient_states)
    part = partition_state_dict(ingredient_states[0])
    uniform = [1.0 / n] * n
    rng = np.random.default_rng(seed)
    alpha_vec = np.full(n, concentration, dtype=np.float64)

    best_score = float("-inf")
    best_state: StateDict | None = None
    best_weights: dict[str, list[float]] = {}

    for sample_idx in range(num_samples):
        cls_w = rng.dirichlet(alpha_vec).tolist()
        reg_w = rng.dirichlet(alpha_vec).tolist()
        obj_w = rng.dirichlet(alpha_vec).tolist()

        candidate = blend_subspace_states(
            ingredient_states,
            backbone_weights=uniform,
            cls_weights=cls_w,
            reg_weights=reg_w,
            obj_weights=obj_w,
            partition=part,
        )
        score = float(evaluate_fn(candidate))
        logger.debug("Dirichlet sample %d/%d score: %.4f", sample_idx + 1, num_samples, score)

        if score > best_score:
            best_score = score
            best_state = candidate
            best_weights = {
                "backbone_encoder": uniform,
                "classification": cls_w,
                "regression": reg_w,
                "objectness": obj_w,
            }

    assert best_state is not None
    return SoupResult(
        strategy="dirichlet_decoder",
        state_dict=best_state,
        weights=best_weights,
        metrics={"calibration_score": best_score},
        metadata={
            "num_samples": num_samples,
            "concentration": concentration,
            "seed": seed,
        },
    )
