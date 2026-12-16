"""Linear Mode Connectivity (LMC) grid sampling with rotating baseline control.

Implements the component-isolated LMC evaluation protocol from Chapter 3,
Section 3.4, Step 6:
  - Evaluates interpolation routes across grid steps for all unique ingredient pairs.
  - Freezes non-target subspaces at a designated base model ``theta_base``.
  - Repeats across every ingredient model acting as ``theta_base`` and averages
    the resulting grid metrics to isolate the target subspace's loss barrier.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from yolof_soup.io.checkpoints import StateDict
from yolof_soup.io.subspaces import partition_state_dict, weighted_average_state_dicts

LossFn = Callable[[StateDict], float]


@dataclass(frozen=True)
class LMCProfile:
    """Linear interpolation loss profile and barrier for one pair/subspace."""

    pair: tuple[str, str]
    subspace: str
    alphas: tuple[float, ...]
    losses: tuple[float, ...]
    barrier: float
    base_model: str | None = None


def interpolate_state_dicts(
    state_a: Mapping[str, torch.Tensor],
    state_b: Mapping[str, torch.Tensor],
    alpha: float,
    *,
    keys: Sequence[str] | None = None,
    base_state: Mapping[str, torch.Tensor] | None = None,
) -> StateDict:
    """Linearly interpolate ``(1 - alpha) * state_a + alpha * state_b``.

    If ``keys`` and ``base_state`` are provided, only ``keys`` are interpolated
    and all remaining parameters are held fixed at ``base_state``.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}.")

    interpolated = weighted_average_state_dicts(
        [state_a, state_b], [1.0 - alpha, alpha], keys=keys
    )
    if base_state is None or keys is None:
        return interpolated

    combined: StateDict = {k: v.clone() for k, v in base_state.items()}
    combined.update(interpolated)
    return combined


def compute_lmc_barrier(
    state_a: Mapping[str, torch.Tensor],
    state_b: Mapping[str, torch.Tensor],
    loss_fn: LossFn,
    *,
    grid_steps: int = 10,
    keys: Sequence[str] | None = None,
    base_state: Mapping[str, torch.Tensor] | None = None,
    pair: tuple[str, str] = ("A", "B"),
    subspace: str = "global",
    base_model: str | None = None,
) -> LMCProfile:
    """Evaluate LMC loss along ``grid_steps`` intervals and compute the loss barrier."""
    if grid_steps <= 0:
        raise ValueError("grid_steps must be positive.")

    alphas = tuple(float(a) for a in np.linspace(0.0, 1.0, grid_steps + 1))
    losses = tuple(
        float(
            loss_fn(
                interpolate_state_dicts(
                    state_a, state_b, alpha, keys=keys, base_state=base_state
                )
            )
        )
        for alpha in alphas
    )
    endpoint_mean = 0.5 * (losses[0] + losses[-1])
    barrier = float(max(losses) - endpoint_mean)
    return LMCProfile(
        pair=pair,
        subspace=subspace,
        alphas=alphas,
        losses=losses,
        barrier=barrier,
        base_model=base_model,
    )


def compute_rotating_baseline_lmc(
    ingredient_states: Sequence[Mapping[str, torch.Tensor]],
    loss_fn: LossFn,
    *,
    subspace: str,
    ingredient_names: Sequence[str] | None = None,
    grid_steps: int = 10,
) -> list[LMCProfile]:
    """Compute pairwise per-subspace LMC profiles averaged over all rotating base models.

    For each unique pair ``(i, j)`` of ingredients, interpolates only the target
    ``subspace`` keys while freezing all other subspaces at ``ingredient_states[b]``
    for each ``b`` in ``0..N-1``, then averages the grid losses and barriers.
    """
    n = len(ingredient_states)
    if n < 2:
        raise ValueError("At least two ingredient states are required for pairwise LMC.")

    names = (
        list(ingredient_names)
        if ingredient_names is not None
        else [f"ingredient_{i}" for i in range(n)]
    )
    if len(names) != n:
        raise ValueError("ingredient_names must match the length of ingredient_states.")

    part = partition_state_dict(ingredient_states[0])
    subspace_map = part.as_dict()
    if subspace != "global" and subspace not in subspace_map:
        raise ValueError(f"Unknown subspace '{subspace}'. Expected one of {sorted(subspace_map)}.")

    target_keys = None if subspace == "global" else subspace_map[subspace]
    profiles: list[LMCProfile] = []

    for i, j in itertools.combinations(range(n), 2):
        pair_label = (names[i], names[j])
        if target_keys is None:
            profiles.append(
                compute_lmc_barrier(
                    ingredient_states[i],
                    ingredient_states[j],
                    loss_fn,
                    grid_steps=grid_steps,
                    pair=pair_label,
                    subspace="global",
                )
            )
            continue

        base_profiles = [
            compute_lmc_barrier(
                ingredient_states[i],
                ingredient_states[j],
                loss_fn,
                grid_steps=grid_steps,
                keys=target_keys,
                base_state=ingredient_states[b],
                pair=pair_label,
                subspace=subspace,
                base_model=names[b],
            )
            for b in range(n)
        ]

        mean_losses = tuple(
            float(x) for x in np.mean([p.losses for p in base_profiles], axis=0)
        )
        mean_barrier = float(np.mean([p.barrier for p in base_profiles]))
        profiles.append(
            LMCProfile(
                pair=pair_label,
                subspace=subspace,
                alphas=base_profiles[0].alphas,
                losses=mean_losses,
                barrier=mean_barrier,
                base_model="rotating_mean",
            )
        )

    return profiles
