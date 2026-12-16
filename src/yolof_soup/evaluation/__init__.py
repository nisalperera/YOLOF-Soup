"""Evaluation, COCO detection serialization, quality audit, and decoder fine-tuning."""

from __future__ import annotations

from yolof_soup.evaluation.audit import (
    IngredientAuditEntry,
    PoolAuditReport,
    audit_ingredient_scores,
)
from yolof_soup.evaluation.coco import (
    CocoEvalSummary,
    evaluate_coco_detections,
    load_coco_detections,
    save_coco_detections,
)
from yolof_soup.evaluation.finetune import (
    count_trainable_parameters,
    freeze_backbone_and_encoder,
)

__all__ = [
    "CocoEvalSummary",
    "IngredientAuditEntry",
    "PoolAuditReport",
    "audit_ingredient_scores",
    "count_trainable_parameters",
    "evaluate_coco_detections",
    "freeze_backbone_and_encoder",
    "load_coco_detections",
    "save_coco_detections",
]
