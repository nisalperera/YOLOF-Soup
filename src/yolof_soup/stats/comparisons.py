"""Planned contrast family runner with Holm-Bonferroni adjustment (Chapter 3, Table 3)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from yolof_soup.stats.bootstrap import BootstrapComparisonResult
from yolof_soup.stats.corrections import (
    DecisionOutcome,
    apply_holm_bonferroni,
    evaluate_decision_criterion,
)


@dataclass(frozen=True)
class PlannedContrast:
    """Definition of one pre-specified directional comparison (model_b vs model_a)."""

    family: str
    model_a: str
    model_b: str
    description: str = ""


@dataclass(frozen=True)
class ContrastEvaluation:
    """Combined bootstrap result and adjusted decision outcome for one contrast."""

    contrast: PlannedContrast
    bootstrap: BootstrapComparisonResult
    decision: DecisionOutcome


def evaluate_contrast_family(
    contrasts: Sequence[PlannedContrast],
    bootstrap_results: Sequence[BootstrapComparisonResult],
    *,
    alpha: float = 0.05,
    min_practical_ap_gain: float = 0.5,
) -> list[ContrastEvaluation]:
    """Apply Holm-Bonferroni FWER adjustment across a family of planned contrasts."""
    if len(contrasts) != len(bootstrap_results):
        raise ValueError("contrasts and bootstrap_results must have the same length.")
    if not contrasts:
        return []

    raw_p = [res.one_sided_p_value for res in bootstrap_results]
    adjusted_p = apply_holm_bonferroni(raw_p)

    evaluations: list[ContrastEvaluation] = []
    for contrast, res, adj_p in zip(contrasts, bootstrap_results, adjusted_p, strict=True):
        decision = evaluate_decision_criterion(
            observed_diff=res.observed_diff,
            ci_95=res.ci_95,
            adjusted_p_value=adj_p,
            alpha=alpha,
            min_practical_ap_gain=min_practical_ap_gain,
        )
        evaluations.append(
            ContrastEvaluation(contrast=contrast, bootstrap=res, decision=decision)
        )
    return evaluations
