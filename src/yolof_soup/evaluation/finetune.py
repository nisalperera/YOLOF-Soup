"""Post-merge frozen-backbone decoder fine-tuning helpers (Chapter 3, Section 3.4, Steps 9-10)."""

from __future__ import annotations

import torch

from yolof_soup.io.subspaces import is_backbone_encoder_key


def freeze_backbone_and_encoder(model: torch.nn.Module) -> tuple[int, int]:
    """Freeze all backbone and encoder parameters, leaving decoder parameters trainable.

    Returns:
        ``(trainable_param_count, frozen_param_count)``
    """
    trainable = 0
    frozen = 0
    for name, param in model.named_parameters():
        if is_backbone_encoder_key(name):
            param.requires_grad = False
            frozen += param.numel()
        else:
            param.requires_grad = True
            trainable += param.numel()
    return trainable, frozen


def count_trainable_parameters(model: torch.nn.Module) -> tuple[int, int]:
    """Return ``(trainable_param_count, frozen_param_count)`` for ``model``."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return trainable, frozen
