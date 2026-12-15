"""State-dict validation and safe in-place loading utilities."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StateDictValidationReport:
    """Summary of key and shape compatibility between two state dicts."""

    missing_keys: tuple[str, ...]
    extra_keys: tuple[str, ...]
    shape_mismatches: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...]

    @property
    def is_compatible(self) -> bool:
        return len(self.shape_mismatches) == 0


def validate_state_dict(
    target_state: Mapping[str, torch.Tensor],
    incoming_state: Mapping[str, torch.Tensor],
) -> StateDictValidationReport:
    """Compare ``incoming_state`` against ``target_state`` for key and shape mismatches."""
    target_keys = set(target_state.keys())
    incoming_keys = set(incoming_state.keys())

    missing = tuple(sorted(target_keys - incoming_keys))
    extra = tuple(sorted(incoming_keys - target_keys))

    mismatches: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
    for key in sorted(target_keys & incoming_keys):
        expected_shape = tuple(target_state[key].shape)
        actual_shape = tuple(incoming_state[key].shape)
        if expected_shape != actual_shape:
            mismatches.append((key, expected_shape, actual_shape))

    return StateDictValidationReport(
        missing_keys=missing,
        extra_keys=extra,
        shape_mismatches=tuple(mismatches),
    )


def _unwrap_module(model: torch.nn.Module | Any) -> torch.nn.Module:
    if isinstance(model, torch.nn.Module):
        return model
    inner = getattr(model, "model", None)
    if isinstance(inner, torch.nn.Module):
        return inner
    raise TypeError(f"Expected torch.nn.Module or wrapper with .model attribute, got {type(model)!r}")


def assign_state_to_model(
    model: torch.nn.Module | Any,
    state_dict: Mapping[str, torch.Tensor],
    *,
    strict: bool = True,
) -> StateDictValidationReport:
    """Validate and load ``state_dict`` into ``model`` in place.

    Raises:
        ValueError: If any overlapping tensor has a mismatched shape.
    """
    module = _unwrap_module(model)
    model_state = module.state_dict()
    report = validate_state_dict(model_state, state_dict)

    if report.missing_keys:
        logger.warning(
            "assign_state_to_model: %d keys missing from incoming state dict",
            len(report.missing_keys),
        )
    if report.extra_keys:
        logger.debug(
            "assign_state_to_model: %d extra keys in incoming state dict (ignored)",
            len(report.extra_keys),
        )
    if report.shape_mismatches:
        details = "; ".join(
            f"{k}: expected {exp}, got {got}" for k, exp, got in report.shape_mismatches[:5]
        )
        raise ValueError(f"State-dict shape mismatch: {details}")

    updated = dict(model_state)
    for key, value in state_dict.items():
        if key in updated:
            updated[key] = value

    module.load_state_dict(updated, strict=strict)
    return report
