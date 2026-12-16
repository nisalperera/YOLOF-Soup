"""CPU unit tests for paired image-level bootstrap, Holm-Bonferroni, and decision rules."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from yolof_soup.stats import (
    PlannedContrast,
    apply_holm_bonferroni,
    cohens_d_paired,
    evaluate_contrast_family,
    evaluate_decision_criterion,
    remap_resampled_coco_dataset,
    run_paired_image_bootstrap,
    summarize_scalar_distribution,
)


def test_remap_resampled_coco_dataset_assigns_unique_image_ids() -> None:
    gt = {
        "categories": [{"id": 1, "name": "person"}],
        "images": [
            {"id": 10, "width": 100, "height": 100},
            {"id": 20, "width": 100, "height": 100},
        ],
        "annotations": [
            {"id": 1, "image_id": 10, "category_id": 1, "bbox": [0, 0, 10, 10], "area": 100, "iscrowd": 0},
            {"id": 2, "image_id": 20, "category_id": 1, "bbox": [5, 5, 10, 10], "area": 100, "iscrowd": 0},
        ],
    }
    dets = [
        {"image_id": 10, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9},
        {"image_id": 20, "category_id": 1, "bbox": [5, 5, 10, 10], "score": 0.8},
    ]

    # Sample image 10 twice and image 20 once
    remapped_gt, remapped_dets = remap_resampled_coco_dataset(gt, dets, [10, 10, 20])
    assert [img["id"] for img in remapped_gt["images"]] == [1, 2, 3]
    assert [ann["image_id"] for ann in remapped_gt["annotations"]] == [1, 2, 3]
    assert [ann["id"] for ann in remapped_gt["annotations"]] == [1, 2, 3]
    assert [det["image_id"] for det in remapped_dets] == [1, 2, 3]


def test_paired_image_bootstrap_deterministic_and_significant() -> None:
    image_ids = list(range(1, 51))
    scores_a = {i: 37.0 + (i % 5) * 0.1 for i in image_ids}
    scores_b = {i: scores_a[i] + 1.0 for i in image_ids}

    def eval_a(ids: Sequence[int]) -> float:
        return sum(scores_a[i] for i in ids) / len(ids)

    def eval_b(ids: Sequence[int]) -> float:
        return sum(scores_b[i] for i in ids) / len(ids)

    r1 = run_paired_image_bootstrap(image_ids, eval_a, eval_b, num_replicates=200, seed=42)
    r2 = run_paired_image_bootstrap(image_ids, eval_a, eval_b, num_replicates=200, seed=42)

    assert r1 == r2
    assert r1.observed_diff == pytest.approx(1.0)
    assert r1.positive_fraction == pytest.approx(1.0)
    assert r1.ci_95[0] > 0.0
    assert r1.one_sided_p_value < 0.01


def test_holm_bonferroni_and_decision_criterion() -> None:
    adj = apply_holm_bonferroni([0.01, 0.04, 0.03, 0.005])
    # Sorted: 0.005 (*4=0.02), 0.01 (*3=0.03), 0.03 (*2=0.06), 0.04 (*1=0.04 -> max 0.06)
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02])

    passing = evaluate_decision_criterion(
        observed_diff=0.75, ci_95=(0.2, 1.3), adjusted_p_value=0.01
    )
    assert passing.passes_all is True

    below_practical = evaluate_decision_criterion(
        observed_diff=0.30, ci_95=(0.1, 0.5), adjusted_p_value=0.01
    )
    assert below_practical.statistically_significant is True
    assert below_practical.practically_significant is False
    assert below_practical.passes_all is False


def test_evaluate_contrast_family_and_descriptive() -> None:
    image_ids = list(range(1, 31))
    res1 = run_paired_image_bootstrap(
        image_ids, lambda ids: 37.0, lambda ids: 38.0, num_replicates=100, seed=42
    )
    res2 = run_paired_image_bootstrap(
        image_ids, lambda ids: 37.0, lambda ids: 37.1, num_replicates=100, seed=42
    )
    contrasts = [
        PlannedContrast(family="primary", model_a="global_uniform", model_b="tri_learned"),
        PlannedContrast(family="primary", model_a="best_ingredient", model_b="tri_learned"),
    ]
    evals = evaluate_contrast_family(contrasts, [res1, res2])
    assert len(evals) == 2
    assert evals[0].decision.passes_all is True
    assert evals[1].decision.practically_significant is False

    summary = summarize_scalar_distribution([1.0, 2.0, 3.0])
    assert summary.mean == pytest.approx(2.0)
    assert summary.median == pytest.approx(2.0)
    assert cohens_d_paired([1.0, 2.0, 3.0], [2.0, 3.5, 5.0]) > 0.0
