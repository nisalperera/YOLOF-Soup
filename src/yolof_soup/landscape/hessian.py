"""Hutchinson stochastic Hessian trace estimation for loss-landscape curvature."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class HessianTraceResult:
    """Estimated Hessian trace and Monte Carlo standard deviation."""

    model_name: str
    subspace: str
    trace: float
    std: float
    num_samples: int


def estimate_hessian_trace_hutchinson(
    model: torch.nn.Module,
    loss_fn: Callable[[], torch.Tensor],
    *,
    param_names: Sequence[str] | None = None,
    num_samples: int = 20,
    seed: int = 42,
    model_name: str = "model",
    subspace: str = "global",
) -> HessianTraceResult:
    """Estimate ``Tr(H)`` using Hutchinson's Rademacher probe estimator.

    Uses ``E[v^T H v] = Tr(H)`` with ``v_i ~ Rademacher({-1, +1})``.
    """
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")

    name_filter = set(param_names) if param_names is not None else None
    params = [
        p
        for name, p in model.named_parameters()
        if p.requires_grad and (name_filter is None or name in name_filter)
    ]
    if not params:
        raise ValueError("No trainable parameters matched param_names.")

    gen = torch.Generator(device=params[0].device)
    gen.manual_seed(seed)

    loss = loss_fn()
    grads = torch.autograd.grad(loss, params, create_graph=True)

    estimates: list[float] = []
    for _ in range(num_samples):
        vs = [
            torch.randint(0, 2, p.shape, device=p.device, generator=gen, dtype=torch.int8)
            .to(dtype=p.dtype)
            .mul_(2.0)
            .sub_(1.0)
            for p in params
        ]
        grad_dot_v = sum((g * v).sum() for g, v in zip(grads, vs, strict=True))
        hvps = torch.autograd.grad(grad_dot_v, params, retain_graph=True)
        v_h_v = sum(float((hvp * v).sum().item()) for hvp, v in zip(hvps, vs, strict=True))
        estimates.append(v_h_v)

    arr = np.asarray(estimates, dtype=np.float64)
    return HessianTraceResult(
        model_name=model_name,
        subspace=subspace,
        trace=float(arr.mean()),
        std=float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        num_samples=num_samples,
    )
