"""Checkpoint I/O, state-dict validation, and YOLOF component subspace utilities."""

from __future__ import annotations

from yolof_soup.io.checkpoints import (
    StateDict,
    load_baseline_checkpoint,
    load_checkpoint_metadata,
    load_checkpoint_state,
    load_checkpoint_states,
    save_checkpoint,
    save_ingredient_checkpoints,
    save_metadata_json,
)
from yolof_soup.io.state_dict import (
    StateDictValidationReport,
    assign_state_to_model,
    validate_state_dict,
)
from yolof_soup.io.subspaces import (
    SubspacePartition,
    assemble_subspaces,
    compute_mean_state,
    compute_task_vectors,
    extract_subspace,
    is_backbone_encoder_key,
    is_classification_key,
    is_decoder_key,
    is_objectness_key,
    is_regression_key,
    partition_state_dict,
    weighted_average_state_dicts,
)

__all__ = [
    "StateDict",
    "StateDictValidationReport",
    "SubspacePartition",
    "assemble_subspaces",
    "assign_state_to_model",
    "compute_mean_state",
    "compute_task_vectors",
    "extract_subspace",
    "is_backbone_encoder_key",
    "is_classification_key",
    "is_decoder_key",
    "is_objectness_key",
    "is_regression_key",
    "load_baseline_checkpoint",
    "load_checkpoint_metadata",
    "load_checkpoint_state",
    "load_checkpoint_states",
    "partition_state_dict",
    "save_checkpoint",
    "save_ingredient_checkpoints",
    "save_metadata_json",
    "validate_state_dict",
    "weighted_average_state_dicts",
]
