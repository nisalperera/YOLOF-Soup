"""Unit tests for typed configuration, registry validation, and logging hygiene."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import yolof_soup
from yolof_soup.config import (
    BootstrapConfig,
    DatasetSplitsConfig,
    PackageConfig,
    PathConfig,
    ingredient_run_ids,
    resolve_ingredient_checkpoints,
    validate_registry_specs,
)
from yolof_soup.logging import configure_logging


def test_package_import_has_no_filesystem_side_effects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = PackageConfig.from_env()
    assert cfg.paths.project_root == tmp_path
    assert not (tmp_path / "output").exists()
    assert not (tmp_path / "results").exists()
    assert not (tmp_path / "logs").exists()
    assert isinstance(yolof_soup.__version__, str)


def test_path_config_ensure_dirs(tmp_path: Path) -> None:
    paths = PathConfig(project_root=tmp_path)
    assert not paths.resolved_results_dir.exists()
    paths.ensure_dirs()
    assert paths.resolved_checkpoint_dir.is_dir()
    assert paths.resolved_ingredients_dir.is_dir()
    assert paths.resolved_results_dir.is_dir()
    assert paths.resolved_log_dir.is_dir()


def test_package_config_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YOLOF_SOUP_ROOT", str(tmp_path))
    monkeypatch.setenv("YOLOF_SOUP_NUM_GPUS", "2")
    monkeypatch.setenv("YOLOF_SOUP_BATCH_SIZE_PER_GPU", "8")
    monkeypatch.setenv("YOLOF_SOUP_N_INGREDIENTS", "6")

    cfg = PackageConfig.from_env()
    assert cfg.paths.project_root == tmp_path
    assert cfg.hardware.num_gpus == 2
    assert cfg.hardware.batch_size_per_gpu == 8
    assert cfg.merging.num_ingredients == 6


def test_package_config_from_json(tmp_path: Path) -> None:
    payload = {
        "paths": {"project_root": str(tmp_path)},
        "hardware": {"num_gpus": 4, "device": "cpu"},
        "bootstrap": {"num_replicates": 5000, "seed": 42, "min_practical_ap_gain": 0.5},
    }
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps(payload), encoding="utf-8")

    cfg = PackageConfig.from_json(cfg_file)
    assert cfg.paths.project_root == tmp_path
    assert cfg.hardware.num_gpus == 4
    assert cfg.hardware.use_amp is False
    assert cfg.bootstrap == BootstrapConfig(
        num_replicates=5000, seed=42, min_practical_ap_gain=0.5
    )


def test_dataset_splits_defaults(tmp_path: Path) -> None:
    splits = DatasetSplitsConfig(coco_root=tmp_path / "coco")
    assert splits.resolved_train_annotations.name == "instances_train2017.json"
    assert splits.resolved_calibration_annotations.name == "instances_val2017_calib.json"
    assert (
        splits.resolved_finetune_eval_annotations.name
        == "instances_val2017_finetune_eval.json"
    )
    assert (
        splits.resolved_statistical_test_annotations.name
        == "instances_val2017_stat_test.json"
    )


def test_registry_validation_and_ordering() -> None:
    assert validate_registry_specs() == []
    assert ingredient_run_ids() == ["L1", "L2", "L3", "L4", "R1", "R2"]

    paths = [f"ckpt_{i}.pth" for i in range(6)]
    resolved = resolve_ingredient_checkpoints(paths)
    assert [p.name for p in resolved] == paths


def test_configure_logging_writes_file(tmp_path: Path) -> None:
    log_path = tmp_path / "sub" / "run.log"
    logger = configure_logging(level="DEBUG", log_file=log_path, logger_name="yolof_soup_test")
    logger.info("hello world")
    assert log_path.is_file()
    assert "hello world" in log_path.read_text(encoding="utf-8")
