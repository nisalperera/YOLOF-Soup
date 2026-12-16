"""COCO detection serialization and pycocotools evaluation utilities.

Supports single-pass inference serialization in standard COCO detection format
so stored predictions can be reused across bootstrap replicates without
repeating model inference (Chapter 3, Section 3.3.4 & Section 3.5).
"""

from __future__ import annotations

import contextlib
import io
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CocoEvalSummary:
    """Standard COCO bbox evaluation metrics (in percentage points 0-100)."""

    ap: float
    ap50: float
    ap75: float
    ap_small: float
    ap_medium: float
    ap_large: float


def save_coco_detections(
    detections: Sequence[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Serialize model detections in standard COCO JSON format."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(list(detections)), encoding="utf-8")
    return out


def load_coco_detections(path: str | Path) -> list[dict[str, Any]]:
    """Load stored COCO-format detections from JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list of detections in {path}.")
    return data


def evaluate_coco_detections(
    ground_truth_json: str | Path,
    detections: Sequence[dict[str, Any]] | str | Path,
    *,
    image_ids: Sequence[int] | None = None,
    quiet: bool = True,
) -> CocoEvalSummary:
    """Evaluate COCO bbox detections against a ground-truth annotation JSON."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    det_list = (
        load_coco_detections(detections)
        if isinstance(detections, (str, Path))
        else list(detections)
    )

    sink = io.StringIO()
    ctx = contextlib.redirect_stdout(sink) if quiet else contextlib.nullcontext()
    with ctx:
        coco_gt = COCO(str(ground_truth_json))
        if not det_list:
            return CocoEvalSummary(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        coco_dt = coco_gt.loadRes(det_list)
        evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")
        if image_ids is not None:
            evaluator.params.imgIds = list(image_ids)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    stats = evaluator.stats
    return CocoEvalSummary(
        ap=float(stats[0] * 100.0),
        ap50=float(stats[1] * 100.0),
        ap75=float(stats[2] * 100.0),
        ap_small=float(stats[3] * 100.0),
        ap_medium=float(stats[4] * 100.0),
        ap_large=float(stats[5] * 100.0),
    )
