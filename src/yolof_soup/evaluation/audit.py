"""Ingredient pool quality audit and outlier screening."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class IngredientAuditEntry:
    """Audit status for a single ingredient model."""

    run_id: str
    ap: float
    delta_from_median: float
    is_outlier: bool


@dataclass(frozen=True)
class PoolAuditReport:
    """Summary report for an ingredient pool quality audit."""

    entries: tuple[IngredientAuditEntry, ...]
    median_ap: float
    best_run_id: str
    best_ap: float
    spread_pp: float
    outliers: tuple[str, ...]


def audit_ingredient_scores(
    scores_by_run: Mapping[str, float],
    *,
    outlier_threshold_pp: float = 3.0,
) -> PoolAuditReport:
    """Screen ingredient pool mAP scores and flag underperforming outliers."""
    if not scores_by_run:
        raise ValueError("scores_by_run must be non-empty.")

    values = np.asarray(list(scores_by_run.values()), dtype=np.float64)
    median_ap = float(np.median(values))
    best_run_id = max(scores_by_run, key=lambda k: scores_by_run[k])
    best_ap = float(scores_by_run[best_run_id])
    spread_pp = float(values.max() - values.min())

    entries: list[IngredientAuditEntry] = []
    outliers: list[str] = []
    for run_id, ap in scores_by_run.items():
        delta = float(ap - median_ap)
        is_outlier = delta < -abs(outlier_threshold_pp)
        if is_outlier:
            outliers.append(run_id)
        entries.append(
            IngredientAuditEntry(
                run_id=run_id,
                ap=float(ap),
                delta_from_median=delta,
                is_outlier=is_outlier,
            )
        )

    return PoolAuditReport(
        entries=tuple(entries),
        median_ap=median_ap,
        best_run_id=best_run_id,
        best_ap=best_ap,
        spread_pp=spread_pp,
        outliers=tuple(outliers),
    )
