"""Descriptive statistical summaries for LMC geometry, temperatures, and per-class AP."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ScalarSummary:
    """Descriptive summary statistics for a sequence of scalar observations."""

    count: int
    mean: float
    std: float
    median: float
    min: float
    max: float


def summarize_scalar_distribution(values: Sequence[float]) -> ScalarSummary:
    """Compute descriptive statistics without inferential hypothesis testing."""
    if not values:
        raise ValueError("values must be non-empty.")
    arr = np.asarray(values, dtype=np.float64)
    return ScalarSummary(
        count=int(arr.size),
        mean=float(arr.mean()),
        std=float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        median=float(np.median(arr)),
        min=float(arr.min()),
        max=float(arr.max()),
    )


def cohens_d_paired(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute paired Cohen's d effect size for ``b - a``."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape or arr_a.size < 2:
        raise ValueError("a and b must have identical shape with at least 2 elements.")
    diff = arr_b - arr_a
    sd = float(diff.std(ddof=1))
    return 0.0 if sd == 0.0 else float(diff.mean() / sd)
