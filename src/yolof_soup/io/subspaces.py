"""Component subspace partitioning and tensor arithmetic for YOLOF state dicts.

Decomposes a YOLOF state dictionary into four decoupled parameter subspaces
(Chapter 3, Section 3.2 & Section 3.4, Step 3):
  1. ``backbone_encoder``: ResNet-50 backbone and Dilated Encoder neck.
  2. ``classification``: ``cls_subnet`` and ``cls_score`` layers.
  3. ``regression``: ``bbox_subnet`` and ``bbox_pred`` layers.
  4. ``objectness``: ``object_pred`` module.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

StateDict = dict[str, torch.Tensor]

_BACKBONE_ENCODER_PREFIXES: tuple[str, ...] = ("backbone.", "encoder.")
_CLS_PATTERNS: tuple[str, ...] = ("cls_subnet", "cls_score", "cls_pred", "classification")
_REG_PATTERNS: tuple[str, ...] = (
    "bbox_subnet",
    "bbox_pred",
    "reg_pred",
    "box_reg",
    "regression",
    "delta",
)
_OBJ_PATTERNS: tuple[str, ...] = ("object_pred", "objectness")
_BN_BUFFER_SUFFIXES: tuple[str, ...] = ("running_mean", "running_var", "num_batches_tracked")


@dataclass(frozen=True)
class SubspacePartition:
    """Canonical four-subspace key partition of a YOLOF state dictionary."""

    backbone_encoder: tuple[str, ...]
    classification: tuple[str, ...]
    regression: tuple[str, ...]
    objectness: tuple[str, ...]
    shared: tuple[str, ...] = ()

    @property
    def decoder_keys(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                (*self.classification, *self.regression, *self.objectness, *self.shared)
            )
        )

    @property
    def all_keys(self) -> tuple[str, ...]:
        return tuple(sorted((*self.backbone_encoder, *self.decoder_keys)))

    def as_dict(self) -> dict[str, tuple[str, ...]]:
        return {
            "backbone_encoder": self.backbone_encoder,
            "classification": self.classification,
            "regression": self.regression,
            "objectness": self.objectness,
            "shared": self.shared,
        }


def is_backbone_encoder_key(key: str) -> bool:
    """Return True if ``key`` belongs to the ResNet-50 backbone or Dilated Encoder."""
    return key.startswith(_BACKBONE_ENCODER_PREFIXES)


def is_decoder_key(key: str) -> bool:
    """Return True if ``key`` belongs to the YOLOF detection decoder."""
    return not is_backbone_encoder_key(key)


def is_objectness_key(key: str) -> bool:
    """Return True if ``key`` belongs to the decoupled objectness module."""
    return is_decoder_key(key) and any(p in key for p in _OBJ_PATTERNS)


def is_classification_key(key: str) -> bool:
    """Return True if ``key`` belongs to the classification branch."""
    return (
        is_decoder_key(key)
        and not is_objectness_key(key)
        and any(p in key for p in _CLS_PATTERNS)
    )


def is_regression_key(key: str) -> bool:
    """Return True if ``key`` belongs to the bounding-box regression branch."""
    return (
        is_decoder_key(key)
        and not is_objectness_key(key)
        and not is_classification_key(key)
        and any(p in key for p in _REG_PATTERNS)
    )


def partition_state_dict(state_dict: Mapping[str, object]) -> SubspacePartition:
    """Partition state-dict keys into the four decoupled YOLOF subspaces."""
    backbone_encoder: list[str] = []
    classification: list[str] = []
    regression: list[str] = []
    objectness: list[str] = []
    shared: list[str] = []

    for key in sorted(state_dict.keys()):
        if is_backbone_encoder_key(key):
            backbone_encoder.append(key)
        elif is_objectness_key(key):
            objectness.append(key)
        elif is_classification_key(key):
            classification.append(key)
        elif is_regression_key(key):
            regression.append(key)
        else:
            shared.append(key)

    return SubspacePartition(
        backbone_encoder=tuple(backbone_encoder),
        classification=tuple(classification),
        regression=tuple(regression),
        objectness=tuple(objectness),
        shared=tuple(shared),
    )


def extract_subspace(
    state_dict: Mapping[str, torch.Tensor],
    keys: Sequence[str],
) -> StateDict:
    """Extract a subset of tensors by key, raising ``KeyError`` if any are missing."""
    missing = [k for k in keys if k not in state_dict]
    if missing:
        raise KeyError(f"Keys not found in state_dict: {missing[:5]}")
    return {k: state_dict[k] for k in keys}


def assemble_subspaces(*subdicts: Mapping[str, torch.Tensor]) -> StateDict:
    """Merge disjoint subspace state dicts into one, raising ``KeyError`` on overlap."""
    merged: StateDict = {}
    for subdict in subdicts:
        overlap = set(merged).intersection(subdict)
        if overlap:
            raise KeyError(f"Duplicate keys across subspaces: {sorted(overlap)[:5]}")
        merged.update(subdict)
    return merged


def _is_bn_buffer(key: str) -> bool:
    return key.endswith(_BN_BUFFER_SUFFIXES)


def weighted_average_state_dicts(
    state_dicts: Sequence[Mapping[str, torch.Tensor]],
    weights: Sequence[float],
    *,
    keys: Sequence[str] | None = None,
) -> StateDict:
    """Compute a weighted linear combination of state dicts over ``keys``.

    Floating-point parameters are combined with ``weights``; integer tensors and
    BatchNorm running buffers are cloned from the first state dict.
    """
    if not state_dicts:
        raise ValueError("state_dicts must be non-empty.")
    if len(state_dicts) != len(weights):
        raise ValueError("state_dicts and weights must have the same length.")

    target_keys = list(keys) if keys is not None else list(state_dicts[0].keys())
    result: StateDict = {}

    for key in target_keys:
        ref = state_dicts[0][key]
        if torch.is_floating_point(ref) and not _is_bn_buffer(key):
            acc = torch.zeros_like(ref, dtype=torch.float32)
            for sd, w in zip(state_dicts, weights):
                acc.add_(sd[key].float(), alpha=float(w))
            result[key] = acc.to(dtype=ref.dtype)
        else:
            result[key] = ref.clone()

    return result


def compute_mean_state(
    state_dicts: Sequence[Mapping[str, torch.Tensor]],
    *,
    keys: Sequence[str] | None = None,
) -> StateDict:
    """Compute the uniform 1/N arithmetic mean across ``state_dicts``."""
    if not state_dicts:
        raise ValueError("state_dicts must be non-empty.")
    uniform_weights = [1.0 / len(state_dicts)] * len(state_dicts)
    return weighted_average_state_dicts(state_dicts, uniform_weights, keys=keys)


def compute_task_vectors(
    anchor: Mapping[str, torch.Tensor],
    state_dicts: Sequence[Mapping[str, torch.Tensor]],
    *,
    keys: Sequence[str] | None = None,
) -> list[StateDict]:
    """Compute task vectors ``tau_i = theta_i - anchor`` for floating-point parameters."""
    target_keys = list(keys) if keys is not None else list(anchor.keys())
    vectors: list[StateDict] = []
    for sd in state_dicts:
        tau: StateDict = {}
        for key in target_keys:
            ref = anchor[key]
            if torch.is_floating_point(ref) and not _is_bn_buffer(key):
                tau[key] = (sd[key].float() - ref.float()).to(dtype=ref.dtype)
            else:
                tau[key] = ref.clone()
        vectors.append(tau)
    return vectors
