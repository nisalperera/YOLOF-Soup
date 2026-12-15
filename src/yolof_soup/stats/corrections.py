"""Multiple-comparison FWER adjustments and practical significance decision rules.

Implements Holm-Bonferroni family-wise error rate control and the practical
significance decision criteria from Chapter 3, Section 3.5.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class DecisionOutcome:
    """Evaluation of statistical and practical significance for one planned contrast."""

    observed_diff: float
    ci_95: tuple[float, float]
    adjusted_p_value: float
    alpha: float
    min_practical_ap_gain: float
    statistically_significant: bool
    ci_positive: bool
    practically_significant: bool

    @property
    def passes_all(self) -> bool:
        return (
            self.statistically_significant
            and self.ci_positive
            and self.practically_significant
        )


def apply_holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down adjustment to a family of p-values."""
    m = len(p_values)
    if m == 0:
        return []
    for p in p_values:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p-values must be in [0, 1], got {p}.")

    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [0.0] * m
    running_max = 0.0

    for rank, (orig_idx, p_val) in enumerate(indexed):
        scaled = min(1.0, p_val * (m - rank))
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = running_max

    return adjusted


def evaluate_decision_criterion(
    observed_diff: float,
    ci_95: tuple[float, float],
    adjusted_p_value: float,
    *,
    alpha: float = 0.05,
    min_practical_ap_gain: float = 0.5,
) -> DecisionOutcome:
    """Evaluate statistical and practical significance against Chapter 3, Section 3.5."""
    stat_sig = adjusted_p_value < alpha
    ci_pos = ci_95[0] > 0.0
    prac_sig = observed_diff >= min_practical_ap_gain

    return DecisionOutcome(
        observed_diff=float(observed_diff),
        ci_95=ci_95,
        adjusted_p_value=float(adjusted_p_value),
        alpha=float(alpha),
        min_practical_ap_gain=float(min_practical_ap_gain),
        statistically_significant=stat_sig,
        ci_positive=ci_pos,
        practically_significant=prac_sig,
    )
