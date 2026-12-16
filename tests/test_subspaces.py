"""Unit tests for checkpoint I/O, state-dict validation, and 4-subspace partitioning."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from yolof_soup.io import (
    assemble_subspaces,
    assign_state_to_model,
    compute_mean_state,
    compute_task_vectors,
    extract_subspace,
    load_baseline_checkpoint,
    load_checkpoint_metadata,
    load_checkpoint_state,
    partition_state_dict,
    save_checkpoint,
    save_metadata_json,
    validate_state_dict,
    weighted_average_state_dicts,
)


def _sample_yolof_state(scale: float = 1.0) -> dict[str, torch.Tensor]:
    return {
        "backbone.stem.conv1.weight": torch.full((4, 3, 3, 3), scale),
        "backbone.stem.conv1.norm.running_mean": torch.full((4,), scale * 10.0),
        "backbone.stem.conv1.norm.num_batches_tracked": torch.tensor(int(scale)),
        "encoder.lateral_conv.weight": torch.full((4, 4, 1, 1), scale),
        "decoder.cls_subnet.0.weight": torch.full((4, 4, 3, 3), scale),
        "decoder.cls_score.weight": torch.full((80, 4, 3, 3), scale),
        "decoder.bbox_subnet.0.weight": torch.full((4, 4, 3, 3), scale),
        "decoder.bbox_pred.weight": torch.full((4, 4, 3, 3), scale),
        "decoder.object_pred.weight": torch.full((1, 4, 3, 3), scale),
    }


def test_four_subspace_partitioning() -> None:
    state = _sample_yolof_state(1.0)
    part = partition_state_dict(state)

    assert len(part.backbone_encoder) == 4
    assert part.classification == (
        "decoder.cls_score.weight",
        "decoder.cls_subnet.0.weight",
    )
    assert part.regression == (
        "decoder.bbox_pred.weight",
        "decoder.bbox_subnet.0.weight",
    )
    assert part.objectness == ("decoder.object_pred.weight",)
    assert part.shared == ()
    assert set(part.all_keys) == set(state.keys())


def test_extract_and_assemble_subspaces() -> None:
    state = _sample_yolof_state(2.0)
    part = partition_state_dict(state)

    be = extract_subspace(state, part.backbone_encoder)
    cls = extract_subspace(state, part.classification)
    reg = extract_subspace(state, part.regression)
    obj = extract_subspace(state, part.objectness)

    rebuilt = assemble_subspaces(be, cls, reg, obj)
    assert set(rebuilt.keys()) == set(state.keys())

    with pytest.raises(KeyError):
        assemble_subspaces(cls, cls)

    with pytest.raises(KeyError):
        extract_subspace(state, ["nonexistent.weight"])


def test_weighted_average_and_mean_preserve_bn_buffers() -> None:
    s1 = _sample_yolof_state(1.0)
    s2 = _sample_yolof_state(3.0)

    mean_sd = compute_mean_state([s1, s2])
    assert torch.allclose(mean_sd["decoder.cls_score.weight"], torch.full((80, 4, 3, 3), 2.0))
    # BN running_mean and num_batches_tracked are preserved from the first state dict.
    assert torch.allclose(
        mean_sd["backbone.stem.conv1.norm.running_mean"],
        s1["backbone.stem.conv1.norm.running_mean"],
    )
    assert int(mean_sd["backbone.stem.conv1.norm.num_batches_tracked"]) == 1

    weighted = weighted_average_state_dicts([s1, s2], [0.25, 0.75], keys=["decoder.object_pred.weight"])
    assert list(weighted.keys()) == ["decoder.object_pred.weight"]
    assert torch.allclose(weighted["decoder.object_pred.weight"], torch.full((1, 4, 3, 3), 2.5))


def test_compute_task_vectors() -> None:
    anchor = _sample_yolof_state(1.0)
    s1 = _sample_yolof_state(2.5)
    s2 = _sample_yolof_state(0.5)

    vectors = compute_task_vectors(anchor, [s1, s2])
    assert torch.allclose(vectors[0]["decoder.cls_score.weight"], torch.full((80, 4, 3, 3), 1.5))
    assert torch.allclose(vectors[1]["decoder.cls_score.weight"], torch.full((80, 4, 3, 3), -0.5))


def test_checkpoint_save_and_load_roundtrip(tmp_path: Path) -> None:
    state = _sample_yolof_state(1.5)
    ckpt_path = tmp_path / "nested" / "baseline.pth"
    meta = {"source": "baseline", "map": 37.7}

    save_checkpoint(ckpt_path, state, metadata=meta)
    loaded = load_baseline_checkpoint(ckpt_path)
    loaded_meta = load_checkpoint_metadata(ckpt_path)

    assert set(loaded.keys()) == set(state.keys())
    assert torch.allclose(loaded["decoder.object_pred.weight"], state["decoder.object_pred.weight"])
    assert loaded_meta == meta

    # Bare state dict support
    bare_path = tmp_path / "bare.pth"
    torch.save(state, str(bare_path))
    assert set(load_checkpoint_state(bare_path).keys()) == set(state.keys())

    # Metadata JSON helper
    meta_json = tmp_path / "meta.json"
    save_metadata_json(meta_json, meta)
    assert meta_json.is_file()


def test_state_dict_validation_and_assignment() -> None:
    model = torch.nn.Linear(4, 2)
    new_state = {
        "weight": torch.ones(2, 4),
        "bias": torch.zeros(2),
    }
    report = assign_state_to_model(model, new_state)
    assert report.is_compatible
    assert torch.allclose(model.weight.data, torch.ones(2, 4))

    bad_state = {"weight": torch.ones(3, 4), "bias": torch.zeros(2)}
    bad_report = validate_state_dict(model.state_dict(), bad_state)
    assert not bad_report.is_compatible
    with pytest.raises(ValueError, match="shape mismatch"):
        assign_state_to_model(model, bad_state)
