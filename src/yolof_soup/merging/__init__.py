"""Model-merging algorithms for YOLOF-Soup."""

from __future__ import annotations

from yolof_soup.merging.base import (
    SoupResult,
    bake_temperature_into_head,
    blend_subspace_states,
    normalize_simplex_weights,
    set_deterministic_seed,
)
from yolof_soup.merging.dirichlet import build_dirichlet_decoder_soup
from yolof_soup.merging.fisher import build_fisher_decoder_soup, normalize_fisher_traces
from yolof_soup.merging.greedy import build_greedy_soup
from yolof_soup.merging.learned import (
    build_joint_learned_decoder_soup,
    build_tri_component_learned_decoder_soup,
)
from yolof_soup.merging.uniform import (
    build_global_uniform_soup,
    build_selected_backbone_uniform_decoder_soup,
)

__all__ = [
    "SoupResult",
    "bake_temperature_into_head",
    "blend_subspace_states",
    "build_dirichlet_decoder_soup",
    "build_fisher_decoder_soup",
    "build_global_uniform_soup",
    "build_greedy_soup",
    "build_joint_learned_decoder_soup",
    "build_selected_backbone_uniform_decoder_soup",
    "build_tri_component_learned_decoder_soup",
    "normalize_fisher_traces",
    "normalize_simplex_weights",
    "set_deterministic_seed",
]
