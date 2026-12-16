"""CPU unit tests for all YOLOF-Soup model-merging strategies."""

from __future__ import annotations

import pytest
import torch

from yolof_soup.merging import (
    bake_temperature_into_head,
    build_dirichlet_decoder_soup,
    build_fisher_decoder_soup,
    build_global_uniform_soup,
    build_greedy_soup,
    build_joint_learned_decoder_soup,
    build_selected_backbone_uniform_decoder_soup,
    build_tri_component_learned_decoder_soup,
    normalize_fisher_traces,
)


def _make_ingredient(val: float) -> dict[str, torch.Tensor]:
    return {
        "backbone.conv1.weight": torch.full((2, 2), val),
        "encoder.conv.weight": torch.full((2, 2), val),
        "decoder.cls_subnet.0.weight": torch.full((2, 2), val),
        "decoder.cls_score.weight": torch.full((2, 2), val),
        "decoder.bbox_subnet.0.weight": torch.full((2, 2), val),
        "decoder.bbox_pred.weight": torch.full((2, 2), val),
        "decoder.object_pred.weight": torch.full((2, 2), val),
    }


def test_global_uniform_soup() -> None:
    ingredients = [_make_ingredient(1.0), _make_ingredient(3.0)]
    result = build_global_uniform_soup(ingredients)
    assert result.strategy == "global_uniform"
    assert torch.allclose(result.state_dict["backbone.conv1.weight"], torch.full((2, 2), 2.0))
    assert torch.allclose(result.state_dict["decoder.cls_score.weight"], torch.full((2, 2), 2.0))


def test_selected_backbone_uniform_decoder_soup() -> None:
    ingredients = [_make_ingredient(1.0), _make_ingredient(5.0), _make_ingredient(3.0)]

    # Prefer the backbone whose weight is closest to 5.0
    def eval_fn(sd: dict[str, torch.Tensor]) -> float:
        return -abs(float(sd["backbone.conv1.weight"].mean()) - 5.0)

    result = build_selected_backbone_uniform_decoder_soup(
        ingredients, eval_fn, ingredient_names=["L1", "L2", "L3"]
    )
    assert result.selected_backbone_index == 1
    assert result.metadata["selected_backbone_name"] == "L2"
    assert torch.allclose(result.state_dict["backbone.conv1.weight"], torch.full((2, 2), 5.0))
    # Decoder is still uniform mean of (1, 5, 3) = 3.0
    assert torch.allclose(result.state_dict["decoder.cls_score.weight"], torch.full((2, 2), 3.0))


def test_dirichlet_decoder_soup_deterministic() -> None:
    ingredients = [_make_ingredient(1.0), _make_ingredient(4.0)]

    def eval_fn(sd: dict[str, torch.Tensor]) -> float:
        return float(sd["decoder.cls_score.weight"].mean())

    r1 = build_dirichlet_decoder_soup(ingredients, eval_fn, num_samples=10, seed=42)
    r2 = build_dirichlet_decoder_soup(ingredients, eval_fn, num_samples=10, seed=42)
    assert r1.weights == r2.weights
    assert torch.allclose(r1.state_dict["backbone.conv1.weight"], torch.full((2, 2), 2.5))


def test_fisher_decoder_soup() -> None:
    ingredients = [_make_ingredient(1.0), _make_ingredient(5.0)]
    result = build_fisher_decoder_soup(
        ingredients,
        cls_traces=[1.0, 3.0],  # 0.25, 0.75 -> 4.0
        reg_traces=[3.0, 1.0],  # 0.75, 0.25 -> 2.0
        obj_traces=[1.0, 1.0],  # 0.50, 0.50 -> 3.0
    )
    assert torch.allclose(result.state_dict["backbone.conv1.weight"], torch.full((2, 2), 3.0))
    assert torch.allclose(result.state_dict["decoder.cls_score.weight"], torch.full((2, 2), 4.0))
    assert torch.allclose(result.state_dict["decoder.bbox_pred.weight"], torch.full((2, 2), 2.0))
    assert torch.allclose(result.state_dict["decoder.object_pred.weight"], torch.full((2, 2), 3.0))

    inv = normalize_fisher_traces([1.0, 3.0], inverse=True)
    assert pytest.approx(inv) == [0.75, 0.25]


def test_joint_and_tri_component_learned_soups() -> None:
    ingredients = [_make_ingredient(2.0), _make_ingredient(6.0)]

    joint = build_joint_learned_decoder_soup(
        ingredients, alpha=[0.25, 0.75], temperature=2.0
    )
    # Blended decoder = 5.0; baked temperature 2.0 -> head pred = 2.5
    assert torch.allclose(joint.state_dict["backbone.conv1.weight"], torch.full((2, 2), 4.0))
    assert torch.allclose(joint.state_dict["decoder.cls_score.weight"], torch.full((2, 2), 2.5))
    assert torch.allclose(joint.state_dict["decoder.bbox_pred.weight"], torch.full((2, 2), 2.5))
    assert torch.allclose(joint.state_dict["decoder.object_pred.weight"], torch.full((2, 2), 2.5))

    tri = build_tri_component_learned_decoder_soup(
        ingredients,
        cls_alpha=[0.5, 0.5],  # 4.0 / 2.0 = 2.0
        reg_alpha=[0.0, 1.0],  # 6.0 / 3.0 = 2.0
        obj_alpha=[1.0, 0.0],  # 2.0 / 0.5 = 4.0
        cls_temperature=2.0,
        reg_temperature=3.0,
        obj_temperature=0.5,
    )
    assert torch.allclose(tri.state_dict["decoder.cls_score.weight"], torch.full((2, 2), 2.0))
    assert torch.allclose(tri.state_dict["decoder.bbox_pred.weight"], torch.full((2, 2), 2.0))
    assert torch.allclose(tri.state_dict["decoder.object_pred.weight"], torch.full((2, 2), 4.0))

    with pytest.raises(ValueError, match="strictly positive"):
        bake_temperature_into_head(ingredients[0], cls_temperature=0.0)


def test_greedy_soup() -> None:
    ingredients = [_make_ingredient(1.0), _make_ingredient(3.0), _make_ingredient(10.0)]

    # Optimal value is 2.0 (mean of 1.0 and 3.0); adding 10.0 degrades score
    def eval_fn(sd: dict[str, torch.Tensor]) -> float:
        return -abs(float(sd["backbone.conv1.weight"].mean()) - 2.0)

    result = build_greedy_soup(ingredients, eval_fn, ingredient_names=["A", "B", "C"])
    assert set(result.metadata["selected_names"]) == {"A", "B"}
    assert torch.allclose(result.state_dict["backbone.conv1.weight"], torch.full((2, 2), 2.0))
