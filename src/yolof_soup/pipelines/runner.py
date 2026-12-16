"""Workflow orchestration runners for YOLOF-Soup."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from yolof_soup.config.settings import PackageConfig
from yolof_soup.evaluation.audit import PoolAuditReport, audit_ingredient_scores
from yolof_soup.evaluation.coco import (
    CocoEvalSummary,
    evaluate_coco_detections,
    load_coco_detections,
)
from yolof_soup.io.checkpoints import load_checkpoint_states, save_checkpoint, save_metadata_json
from yolof_soup.merging.uniform import build_global_uniform_soup
from yolof_soup.stats.bootstrap import BootstrapComparisonResult, run_paired_coco_bootstrap

logger = logging.getLogger(__name__)


def run_pool_audit(
    scores_by_run: Mapping[str, float],
    *,
    outlier_threshold_pp: float = 3.0,
    output_json: str | Path | None = None,
) -> PoolAuditReport:
    """Audit ingredient pool mAP scores and optionally write a JSON report."""
    report = audit_ingredient_scores(
        scores_by_run, outlier_threshold_pp=outlier_threshold_pp
    )
    if output_json is not None:
        save_metadata_json(output_json, asdict(report))
    return report


def run_global_uniform_merge(
    checkpoint_paths: Sequence[str | Path],
    output_checkpoint: str | Path,
) -> Path:
    """Load ingredient checkpoints, build a global uniform soup, and save it."""
    states = load_checkpoint_states(checkpoint_paths)
    result = build_global_uniform_soup(states)
    return save_checkpoint(
        output_checkpoint,
        result.state_dict,
        metadata={
            "strategy": result.strategy,
            "weights": result.weights,
            "source_checkpoints": [str(p) for p in checkpoint_paths],
        },
    )


def run_coco_evaluation(
    ground_truth_json: str | Path,
    detections_json: str | Path,
    *,
    output_json: str | Path | None = None,
) -> CocoEvalSummary:
    """Evaluate a stored COCO detections JSON against ground-truth annotations."""
    summary = evaluate_coco_detections(ground_truth_json, detections_json)
    if output_json is not None:
        save_metadata_json(output_json, asdict(summary))
    return summary


def run_bootstrap_comparison(
    ground_truth_json: str | Path,
    detections_a_json: str | Path,
    detections_b_json: str | Path,
    *,
    model_a: str = "A",
    model_b: str = "B",
    num_replicates: int = 5_000,
    seed: int = 42,
    output_json: str | Path | None = None,
) -> BootstrapComparisonResult:
    """Run paired image-level COCO bootstrap on two stored detection JSON files."""
    gt_dataset: dict[str, Any] = json.loads(
        Path(ground_truth_json).read_text(encoding="utf-8")
    )
    dets_a = load_coco_detections(detections_a_json)
    dets_b = load_coco_detections(detections_b_json)

    result = run_paired_coco_bootstrap(
        gt_dataset,
        dets_a,
        dets_b,
        model_a=model_a,
        model_b=model_b,
        num_replicates=num_replicates,
        seed=seed,
    )
    if output_json is not None:
        save_metadata_json(output_json, asdict(result))
    return result


def inspect_config(config: PackageConfig) -> dict[str, Any]:
    """Return a JSON-serializable snapshot of the resolved package configuration."""
    return config.to_dict()
