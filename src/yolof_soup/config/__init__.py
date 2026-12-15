"""Configuration, dataset splits, and run registry for YOLOF-Soup."""

from __future__ import annotations

from yolof_soup.config.detectron import build_eval_cfg, register_coco_splits
from yolof_soup.config.registry import (
    MERGE_STRATEGIES,
    MODEL_RUN_SPECS,
    MergeStrategySpec,
    ModelRunSpec,
    build_manifest,
    get_merge_strategies,
    get_run_specs,
    ingredient_run_ids,
    ingredient_runs,
    list_runs_by_role,
    resolve_ingredient_checkpoints,
    validate_registry_specs,
)
from yolof_soup.config.settings import (
    BootstrapConfig,
    DatasetSplitsConfig,
    HardwareConfig,
    LandscapeConfig,
    MergeConfig,
    PackageConfig,
    PathConfig,
)

__all__ = [
    "BootstrapConfig",
    "DatasetSplitsConfig",
    "HardwareConfig",
    "LandscapeConfig",
    "MERGE_STRATEGIES",
    "MODEL_RUN_SPECS",
    "MergeConfig",
    "MergeStrategySpec",
    "ModelRunSpec",
    "PackageConfig",
    "PathConfig",
    "build_eval_cfg",
    "build_manifest",
    "get_merge_strategies",
    "get_run_specs",
    "ingredient_run_ids",
    "ingredient_runs",
    "list_runs_by_role",
    "register_coco_splits",
    "resolve_ingredient_checkpoints",
    "validate_registry_specs",
]
