"""Loss-landscape geometry: rotating-baseline LMC and Hutchinson Hessian trace."""

from __future__ import annotations

from yolof_soup.landscape.hessian import HessianTraceResult, estimate_hessian_trace_hutchinson
from yolof_soup.landscape.lmc import (
    LMCProfile,
    compute_lmc_barrier,
    compute_rotating_baseline_lmc,
    interpolate_state_dicts,
)
from yolof_soup.landscape.plotting import plot_hessian_traces, plot_lmc_profiles

__all__ = [
    "HessianTraceResult",
    "LMCProfile",
    "compute_lmc_barrier",
    "compute_rotating_baseline_lmc",
    "estimate_hessian_trace_hutchinson",
    "interpolate_state_dicts",
    "plot_hessian_traces",
    "plot_lmc_profiles",
]
