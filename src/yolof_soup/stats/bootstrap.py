"""Paired non-parametric image-level COCO bootstrap resampling (Chapter 3, Section 3.5).

Samples held-out image identifiers with replacement using a fixed random seed
and identical resampled image sequences for both models in each planned
comparison. Duplicate image occurrences are assigned distinct image identifiers
before COCO evaluation so every occurrence retains its ground-truth annotations
and stored detections.
"""

from __future__ import annotations

import contextlib
import io
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BootstrapComparisonResult:
    """Summary statistics for a paired image-level bootstrap comparison (B vs A)."""

    model_a: str
    model_b: str
    observed_diff: float
    mean_bootstrap_diff: float
    ci_95: tuple[float, float]
    one_sided_p_value: float
    positive_fraction: float
    num_replicates: int
    seed: int


def remap_resampled_coco_dataset(
    gt_dataset: Mapping[str, Any],
    detections: Sequence[Mapping[str, Any]],
    sampled_image_ids: Sequence[int],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Assign distinct sequential image IDs to each occurrence in ``sampled_image_ids``.

    Preserves all ground-truth annotations and stored detections associated with
    each sampled image occurrence so ``pycocotools.COCOeval`` evaluates duplicate
    occurrences accurately.
    """
    images_by_id: dict[int, Mapping[str, Any]] = {
        int(img["id"]): img for img in gt_dataset.get("images", [])
    }
    anns_by_img: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for ann in gt_dataset.get("annotations", []):
        anns_by_img[int(ann["image_id"])].append(ann)

    dets_by_img: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for det in detections:
        dets_by_img[int(det["image_id"])].append(det)

    new_images: list[dict[str, Any]] = []
    new_anns: list[dict[str, Any]] = []
    new_dets: list[dict[str, Any]] = []
    next_ann_id = 1

    for new_img_id, orig_img_id in enumerate(sampled_image_ids, start=1):
        img_meta = dict(images_by_id[int(orig_img_id)])
        img_meta["id"] = new_img_id
        new_images.append(img_meta)

        for ann in anns_by_img.get(int(orig_img_id), ()):
            copied_ann = dict(ann)
            copied_ann["id"] = next_ann_id
            copied_ann["image_id"] = new_img_id
            new_anns.append(copied_ann)
            next_ann_id += 1

        for det in dets_by_img.get(int(orig_img_id), ()):
            copied_det = dict(det)
            copied_det["image_id"] = new_img_id
            new_dets.append(copied_det)

    remapped_gt: dict[str, Any] = {
        "info": gt_dataset.get("info", {}),
        "licenses": gt_dataset.get("licenses", []),
        "categories": gt_dataset.get("categories", []),
        "images": new_images,
        "annotations": new_anns,
    }
    return remapped_gt, new_dets


def _eval_in_memory_coco_ap(
    gt_dict: dict[str, Any],
    detections: list[dict[str, Any]],
) -> float:
    """Evaluate COCO mAP50:95 (percentage points) from in-memory dicts."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if not detections:
        return 0.0

    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        coco_gt = COCO()
        coco_gt.dataset = gt_dict
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(detections)
        evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    return float(evaluator.stats[0] * 100.0)


def run_paired_image_bootstrap(
    image_ids: Sequence[int],
    eval_model_a_fn: Callable[[Sequence[int]], float],
    eval_model_b_fn: Callable[[Sequence[int]], float],
    *,
    model_a: str = "A",
    model_b: str = "B",
    num_replicates: int = 5_000,
    seed: int = 42,
) -> BootstrapComparisonResult:
    """Run paired non-parametric image-level bootstrap comparing ``model_b`` against ``model_a``."""
    if not image_ids:
        raise ValueError("image_ids must be non-empty.")
    if num_replicates <= 0:
        raise ValueError("num_replicates must be positive.")

    id_array = np.asarray(image_ids, dtype=np.int64)
    observed_diff = float(eval_model_b_fn(image_ids) - eval_model_a_fn(image_ids))

    rng = np.random.default_rng(seed)
    diffs = np.empty(num_replicates, dtype=np.float64)
    n = len(id_array)

    for b in range(num_replicates):
        sampled = rng.choice(id_array, size=n, replace=True).tolist()
        score_a = float(eval_model_a_fn(sampled))
        score_b = float(eval_model_b_fn(sampled))
        diffs[b] = score_b - score_a

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    # One-sided bootstrap p-value for H1: B > A (proportion of replicates <= 0).
    one_sided_p = float((np.sum(diffs <= 0.0) + 1.0) / (num_replicates + 1.0))
    positive_fraction = float(np.mean(diffs > 0.0))

    return BootstrapComparisonResult(
        model_a=model_a,
        model_b=model_b,
        observed_diff=observed_diff,
        mean_bootstrap_diff=float(diffs.mean()),
        ci_95=(float(ci_low), float(ci_high)),
        one_sided_p_value=one_sided_p,
        positive_fraction=positive_fraction,
        num_replicates=num_replicates,
        seed=seed,
    )


def run_paired_coco_bootstrap(
    gt_dataset: Mapping[str, Any],
    detections_a: Sequence[Mapping[str, Any]],
    detections_b: Sequence[Mapping[str, Any]],
    *,
    model_a: str = "A",
    model_b: str = "B",
    num_replicates: int = 5_000,
    seed: int = 42,
) -> BootstrapComparisonResult:
    """Run paired image-level COCO mAP50:95 bootstrap on stored detections."""
    image_ids = [int(img["id"]) for img in gt_dataset.get("images", [])]

    def _eval_a(sampled_ids: Sequence[int]) -> float:
        remapped_gt, remapped_dets = remap_resampled_coco_dataset(
            gt_dataset, detections_a, sampled_ids
        )
        return _eval_in_memory_coco_ap(remapped_gt, remapped_dets)

    def _eval_b(sampled_ids: Sequence[int]) -> float:
        remapped_gt, remapped_dets = remap_resampled_coco_dataset(
            gt_dataset, detections_b, sampled_ids
        )
        return _eval_in_memory_coco_ap(remapped_gt, remapped_dets)

    return run_paired_image_bootstrap(
        image_ids=image_ids,
        eval_model_a_fn=_eval_a,
        eval_model_b_fn=_eval_b,
        model_a=model_a,
        model_b=model_b,
        num_replicates=num_replicates,
        seed=seed,
    )
