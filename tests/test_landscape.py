"""CPU unit tests for loss-landscape geometry and evaluation utilities."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from yolof_soup.evaluation import (
    audit_ingredient_scores,
    count_trainable_parameters,
    freeze_backbone_and_encoder,
    load_coco_detections,
    save_coco_detections,
)
from yolof_soup.landscape import (
    compute_lmc_barrier,
    compute_rotating_baseline_lmc,
    estimate_hessian_trace_hutchinson,
)


def _make_state(val: float) -> dict[str, torch.Tensor]:
    return {
        "backbone.conv.weight": torch.full((2, 2), val),
        "encoder.conv.weight": torch.full((2, 2), val),
        "decoder.cls_score.weight": torch.full((2, 2), val),
        "decoder.bbox_pred.weight": torch.full((2, 2), val),
        "decoder.object_pred.weight": torch.full((2, 2), val),
    }


def test_lmc_barrier_quadratic_bump() -> None:
    s_a = _make_state(0.0)
    s_b = _make_state(2.0)

    # Loss peaks at x = 1.0 (midpoint) with value 1.0, endpoints are 0.0 -> barrier = 1.0
    def loss_fn(sd: dict[str, torch.Tensor]) -> float:
        x = float(sd["decoder.cls_score.weight"].mean())
        return float(1.0 - (x - 1.0) ** 2)

    profile = compute_lmc_barrier(s_a, s_b, loss_fn, grid_steps=10)
    assert len(profile.alphas) == 11
    assert profile.barrier == pytest.approx(1.0, abs=1e-6)


def test_rotating_baseline_lmc_isolates_target_subspace() -> None:
    ingredients = [_make_state(0.0), _make_state(2.0), _make_state(4.0)]

    # Loss depends on cls_score (target) and backbone (frozen at base_state)
    def loss_fn(sd: dict[str, torch.Tensor]) -> float:
        cls_v = float(sd["decoder.cls_score.weight"].mean())
        bb_v = float(sd["backbone.conv.weight"].mean())
        return (cls_v - 1.0) ** 2 + 0.1 * bb_v

    profiles = compute_rotating_baseline_lmc(
        ingredients,
        loss_fn,
        subspace="classification",
        ingredient_names=["L1", "L2", "L3"],
        grid_steps=4,
    )
    # 3 choose 2 = 3 unique pairs
    assert len(profiles) == 3
    assert all(p.base_model == "rotating_mean" for p in profiles)
    assert all(len(p.alphas) == 5 for p in profiles)


def test_hutchinson_hessian_trace_exact_quadratic() -> None:
    # f(w) = 0.5 * sum(diag * w^2) -> exact Hessian trace = sum(diag) = 1 + 2 + 3 + 4 = 10.0
    class _Quad(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(4))

    model = _Quad()
    diag = torch.tensor([1.0, 2.0, 3.0, 4.0])

    def loss_fn() -> torch.Tensor:
        return 0.5 * (diag * (model.w**2)).sum()

    res = estimate_hessian_trace_hutchinson(model, loss_fn, num_samples=10, seed=42)
    # For a diagonal Hessian, v^T H v == Tr(H) identically for every Rademacher vector v!
    assert res.trace == pytest.approx(10.0, abs=1e-5)
    assert res.std == pytest.approx(0.0, abs=1e-5)


def test_audit_ingredient_scores() -> None:
    report = audit_ingredient_scores(
        {"L1": 38.0, "L2": 38.2, "L3": 37.9, "L4": 34.0},
        outlier_threshold_pp=3.0,
    )
    assert report.best_run_id == "L2"
    assert report.outliers == ("L4",)
    assert report.spread_pp == pytest.approx(4.2)


def test_freeze_backbone_and_encoder() -> None:
    class _ToyYOLOF(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = torch.nn.Linear(4, 4, bias=False)
            self.encoder = torch.nn.Linear(4, 4, bias=False)
            self.decoder = torch.nn.Linear(4, 2, bias=False)

    model = _ToyYOLOF()
    trainable, frozen = freeze_backbone_and_encoder(model)
    assert frozen == 16 + 16
    assert trainable == 8
    assert count_trainable_parameters(model) == (8, 32)


def test_coco_detections_roundtrip(tmp_path: Path) -> None:
    dets = [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9}]
    out = save_coco_detections(dets, tmp_path / "dets.json")
    assert load_coco_detections(out) == dets
