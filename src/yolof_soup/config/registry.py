"""Canonical registry for ingredient pool runs and merging strategies.

Tracks the hyperparameter-diversified ingredient pool and post-merge refinement
runs defined in Chapter 3, Section 3.3.2 (Table 1), along with the static and
learned merging strategies defined in Section 3.4.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelRunSpec:
    """Metadata for one named training or post-merge refinement run."""

    run_id: str
    role: str
    run_type: str
    run_name: str
    changed_hyperparameter: str
    batch_size: int
    schedule: str
    weight_decay: float
    expected_gpu: str
    source_checkpoint_kind: str
    ingredient_index: int | None = None


@dataclass(frozen=True)
class MergeStrategySpec:
    """Metadata for one parameter-merging strategy."""

    strategy_id: str
    name: str
    description: str


# Ingredient pool (L1-L4, R1-R2) and post-merge refinement runs (D1-D3)
# from Chapter 3, Section 3.3.2, Table 1.
MODEL_RUN_SPECS: tuple[ModelRunSpec, ...] = (
    ModelRunSpec(
        run_id="L1",
        role="ingredient",
        run_type="full_finetune",
        run_name="finetune_L1",
        changed_hyperparameter="base_learning_rate_taper",
        batch_size=8,
        schedule="1x_coco",
        weight_decay=0.0001,
        expected_gpu="RTX 5070 Ti",
        source_checkpoint_kind="pretrained_base",
        ingredient_index=0,
    ),
    ModelRunSpec(
        run_id="L2",
        role="ingredient",
        run_type="full_finetune",
        run_name="finetune_L2",
        changed_hyperparameter="elevated_learning_rate",
        batch_size=8,
        schedule="1x_coco",
        weight_decay=0.0001,
        expected_gpu="RTX 5070 Ti",
        source_checkpoint_kind="pretrained_base",
        ingredient_index=1,
    ),
    ModelRunSpec(
        run_id="L3",
        role="ingredient",
        run_type="full_finetune",
        run_name="finetune_L3",
        changed_hyperparameter="reduced_learning_rate_extended_schedule",
        batch_size=8,
        schedule="2x_coco",
        weight_decay=0.0001,
        expected_gpu="RTX 5070 Ti",
        source_checkpoint_kind="pretrained_base",
        ingredient_index=2,
    ),
    ModelRunSpec(
        run_id="L4",
        role="ingredient",
        run_type="full_finetune",
        run_name="finetune_L4",
        changed_hyperparameter="shifted_warmup_and_weight_decay",
        batch_size=8,
        schedule="1x_coco",
        weight_decay=0.0005,
        expected_gpu="RTX 5070 Ti",
        source_checkpoint_kind="pretrained_base",
        ingredient_index=3,
    ),
    ModelRunSpec(
        run_id="R1",
        role="ingredient",
        run_type="full_finetune",
        run_name="finetune_R1",
        changed_hyperparameter="expanded_batch_size",
        batch_size=16,
        schedule="1x_coco",
        weight_decay=0.0001,
        expected_gpu="RTX 5090",
        source_checkpoint_kind="pretrained_base",
        ingredient_index=4,
    ),
    ModelRunSpec(
        run_id="R2",
        role="ingredient",
        run_type="full_finetune",
        run_name="finetune_R2",
        changed_hyperparameter="expanded_batch_size_and_decay",
        batch_size=16,
        schedule="2x_coco",
        weight_decay=0.0002,
        expected_gpu="RTX 5090",
        source_checkpoint_kind="pretrained_base",
        ingredient_index=5,
    ),
    ModelRunSpec(
        run_id="D1",
        role="head_finetune",
        run_type="decoder_finetune",
        run_name="finetune_D1",
        changed_hyperparameter="post_merge_uniform_decoder_base",
        batch_size=8,
        schedule="2_epoch_frozen_backbone",
        weight_decay=0.0001,
        expected_gpu="RTX 5070 Ti",
        source_checkpoint_kind="merged_soup",
    ),
    ModelRunSpec(
        run_id="D2",
        role="head_finetune",
        run_type="decoder_finetune",
        run_name="finetune_D2",
        changed_hyperparameter="post_merge_best_static_base",
        batch_size=8,
        schedule="2_epoch_frozen_backbone",
        weight_decay=0.0001,
        expected_gpu="RTX 5070 Ti",
        source_checkpoint_kind="merged_soup",
    ),
    ModelRunSpec(
        run_id="D3",
        role="final_pipeline",
        run_type="decoder_finetune",
        run_name="finetune_D3",
        changed_hyperparameter="post_merge_tri_component_learned_base",
        batch_size=8,
        schedule="2_epoch_frozen_backbone",
        weight_decay=0.0001,
        expected_gpu="RTX 5090",
        source_checkpoint_kind="merged_soup",
    ),
)

# Merging strategies corresponding to Chapter 3, Section 3.4 (Conditions C1-C6).
MERGE_STRATEGIES: tuple[MergeStrategySpec, ...] = (
    MergeStrategySpec(
        strategy_id="global_uniform",
        name="global_uniform",
        description="Global uniform arithmetic mean across backbone, encoder, and all decoder subspaces.",
    ),
    MergeStrategySpec(
        strategy_id="selected_backbone_uniform_decoder",
        name="selected_backbone_uniform_decoder",
        description="Component-uniform decoder paired with best-performing ingredient backbone and encoder.",
    ),
    MergeStrategySpec(
        strategy_id="dirichlet_decoder",
        name="dirichlet_decoder",
        description="Uniform backbone/encoder with calibration-guided Dirichlet simplex search over decoder subspaces.",
    ),
    MergeStrategySpec(
        strategy_id="fisher_decoder",
        name="fisher_decoder",
        description="Uniform backbone/encoder with empirical Fisher trace weighted decoder subspaces.",
    ),
    MergeStrategySpec(
        strategy_id="joint_learned_decoder",
        name="joint_learned_decoder",
        description="Uniform backbone/encoder with jointly learned decoder mixing vector and shared temperature.",
    ),
    MergeStrategySpec(
        strategy_id="tri_component_learned_decoder",
        name="tri_component_learned_decoder",
        description="Uniform backbone/encoder with independent per-subspace mixing vectors and baked temperatures.",
    ),
)


def get_run_specs() -> tuple[ModelRunSpec, ...]:
    return MODEL_RUN_SPECS


def get_merge_strategies() -> tuple[MergeStrategySpec, ...]:
    return MERGE_STRATEGIES


def list_runs_by_role(role: str) -> list[ModelRunSpec]:
    return [run for run in MODEL_RUN_SPECS if run.role == role]


def ingredient_runs() -> list[ModelRunSpec]:
    runs = list_runs_by_role("ingredient")
    return sorted(runs, key=lambda r: int(r.ingredient_index or 0))


def ingredient_run_ids() -> list[str]:
    return [run.run_id for run in ingredient_runs()]


def validate_registry_specs(
    specs: Sequence[ModelRunSpec] = MODEL_RUN_SPECS,
) -> list[str]:
    """Validate run specs and return a list of error strings (empty if valid)."""
    errors: list[str] = []

    run_ids = [run.run_id for run in specs]
    if len(set(run_ids)) != len(run_ids):
        errors.append("Run IDs must be unique.")

    strategy_ids = [s.strategy_id for s in MERGE_STRATEGIES]
    if len(set(strategy_ids)) != len(strategy_ids):
        errors.append("Merge strategy IDs must be unique.")

    overlap = set(run_ids) & set(strategy_ids)
    if overlap:
        errors.append(f"Run IDs and strategy IDs overlap: {sorted(overlap)}")

    ingredients = [run for run in specs if run.role == "ingredient"]
    indices = [run.ingredient_index for run in ingredients]
    if any(idx is None for idx in indices):
        errors.append("All ingredient runs must define ingredient_index.")
    else:
        idx_vals = sorted(int(idx) for idx in indices if idx is not None)
        expected = list(range(len(idx_vals)))
        if idx_vals != expected:
            errors.append(
                f"Ingredient indices must be contiguous 0..N-1. Got {idx_vals}."
            )

    return errors


def resolve_ingredient_checkpoints(
    checkpoint_paths: Sequence[str | Path],
) -> list[Path]:
    """Map checkpoint paths to canonical ingredient run order."""
    runs = ingredient_runs()
    if len(checkpoint_paths) < len(runs):
        raise ValueError(
            f"Not enough checkpoint paths: expected {len(runs)}, got {len(checkpoint_paths)}"
        )
    return [Path(checkpoint_paths[int(run.ingredient_index or 0)]) for run in runs]


def build_manifest(
    decoder_paths: Sequence[str | Path],
    global_paths: Sequence[str | Path],
    checkpoint_dir: str | Path,
) -> dict[str, object]:
    """Build a JSON-serializable manifest with resolved run artifacts."""
    resolved_decoder = resolve_ingredient_checkpoints(decoder_paths)
    resolved_global = resolve_ingredient_checkpoints(global_paths)
    by_run: dict[str, dict[str, object]] = {}

    for i, run in enumerate(ingredient_runs()):
        by_run[run.run_id] = {
            **asdict(run),
            "decoder_checkpoint": str(resolved_decoder[i]),
            "global_checkpoint": str(resolved_global[i]),
        }

    checkpoint_root = Path(checkpoint_dir)
    for run in MODEL_RUN_SPECS:
        if run.role == "ingredient":
            continue
        by_run[run.run_id] = {
            **asdict(run),
            "source_checkpoint": str(checkpoint_root / f"{run.run_id.lower()}_source.pth"),
        }

    return {
        "runs": by_run,
        "merge_strategies": [asdict(s) for s in MERGE_STRATEGIES],
        "ingredient_run_ids": ingredient_run_ids(),
    }
