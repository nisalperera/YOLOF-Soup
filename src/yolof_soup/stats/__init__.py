"""Statistical verification framework for YOLOF-Soup (Chapter 3, Section 3.5)."""

from __future__ import annotations

from yolof_soup.stats.bootstrap import (
    BootstrapComparisonResult,
    remap_resampled_coco_dataset,
    run_paired_coco_bootstrap,
    run_paired_image_bootstrap,
)
from yolof_soup.stats.comparisons import (
    ContrastEvaluation,
    PlannedContrast,
    evaluate_contrast_family,
)
from yolof_soup.stats.corrections import (
    DecisionOutcome,
    apply_holm_bonferroni,
    evaluate_decision_criterion,
)
from yolof_soup.stats.descriptive import (
    ScalarSummary,
    cohens_d_paired,
    summarize_scalar_distribution,
)

__all__ = [
    "BootstrapComparisonResult",
    "ContrastEvaluation",
    "DecisionOutcome",
    "PlannedContrast",
    "ScalarSummary",
    "apply_holm_bonferroni",
    "cohens_d_paired",
    "evaluate_contrast_family",
    "evaluate_decision_criterion",
    "remap_resampled_coco_dataset",
    "run_paired_coco_bootstrap",
    "run_paired_image_bootstrap",
    "summarize_scalar_distribution",
]
