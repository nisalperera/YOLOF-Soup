"""Matplotlib plotting helpers for loss-landscape geometry (lazy-imported)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from yolof_soup.landscape.hessian import HessianTraceResult
from yolof_soup.landscape.lmc import LMCProfile


def plot_lmc_profiles(
    profiles: Sequence[LMCProfile],
    output_path: str | Path,
    *,
    title: str = "Linear Mode Connectivity Profiles",
) -> Path:
    """Plot LMC interpolation loss curves and save the figure to ``output_path``."""
    import matplotlib.pyplot as plt

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    for profile in profiles:
        label = f"{profile.pair[0]}-{profile.pair[1]} ({profile.subspace}, B={profile.barrier:.3f})"
        ax.plot(profile.alphas, profile.losses, marker="o", linewidth=1.5, label=label)

    ax.set_xlabel("Interpolation coefficient (alpha)")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_hessian_traces(
    results: Sequence[HessianTraceResult],
    output_path: str | Path,
    *,
    title: str = "Hessian Trace Estimates",
) -> Path:
    """Plot a bar chart of Hessian trace estimates with error bars."""
    import matplotlib.pyplot as plt

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    labels = [f"{r.model_name}\n({r.subspace})" for r in results]
    means = [r.trace for r in results]
    stds = [r.std for r in results]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, means, yerr=stds, capsize=4)
    ax.set_ylabel("Estimated Tr(H)")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
