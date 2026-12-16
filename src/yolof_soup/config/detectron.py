"""Detectron2 / YOLOF configuration factories and idempotent dataset registration.

All Detectron2 and YOLOF imports are performed lazily so that pure-Python and
PyTorch modules can be imported on CPU-only machines without Detectron2.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from yolof_soup.config.settings import DatasetSplitsConfig, PackageConfig

logger = logging.getLogger(__name__)


def register_coco_splits(splits: DatasetSplitsConfig) -> list[str]:
    """Idempotently register the four COCO 2017 splits with Detectron2."""
    try:
        from detectron2.data import DatasetCatalog
        from detectron2.data.datasets import register_coco_instances
    except ImportError:
        logger.warning("Detectron2 not available — dataset registration skipped.")
        return []

    registered: list[str] = []
    entries = (
        (splits.train_dataset, splits.resolved_train_annotations, splits.train_images_dir),
        (
            splits.calibration_dataset,
            splits.resolved_calibration_annotations,
            splits.val_images_dir,
        ),
        (
            splits.finetune_eval_dataset,
            splits.resolved_finetune_eval_annotations,
            splits.val_images_dir,
        ),
        (
            splits.statistical_test_dataset,
            splits.resolved_statistical_test_annotations,
            splits.val_images_dir,
        ),
    )

    existing = set(DatasetCatalog.list())
    for name, ann_path, img_dir in entries:
        if name in existing:
            continue
        if not ann_path.is_file():
            logger.warning(
                "Annotation file not found for '%s': %s — skipping registration.",
                name,
                ann_path,
            )
            continue
        register_coco_instances(name, {}, str(ann_path), str(img_dir))
        registered.append(name)

    return registered


def build_eval_cfg(
    config: PackageConfig,
    *,
    dataset: str | None = None,
    cfg_file: str | Path | None = None,
    weights_path: str | Path | None = None,
    calibration: bool = False,
) -> Any:
    """Build a frozen Detectron2/YOLOF CfgNode for inference or calibration."""
    import torch
    from yolof.config import get_cfg

    cfg = get_cfg()
    cfg.set_new_allowed(True)

    base_yaml = Path(cfg_file) if cfg_file is not None else config.paths.resolved_yolof_base_config
    if base_yaml.is_file():
        cfg.merge_from_file(str(base_yaml))
    else:
        logger.warning(
            "YOLOF base YAML not found at %s — using Detectron2 defaults.", base_yaml
        )

    cfg.MODEL.DEVICE = config.hardware.device
    cfg.DATALOADER.NUM_WORKERS = config.hardware.num_workers

    resolved_weights = (
        Path(weights_path) if weights_path is not None else config.paths.pretrained_weights
    )
    if resolved_weights is not None and resolved_weights.is_file():
        cfg.MODEL.WEIGHTS = str(resolved_weights)
    else:
        cfg.MODEL.WEIGHTS = ""
        if resolved_weights is not None:
            logger.warning("Weights file not found at %s.", resolved_weights)

    gpu_count = max(config.hardware.num_gpus, torch.cuda.device_count(), 1)
    per_gpu = (
        config.hardware.calibration_batch_size_per_gpu
        if calibration
        else config.hardware.batch_size_per_gpu
    )
    cfg.SOLVER.IMS_PER_BATCH = per_gpu * gpu_count

    target_dataset = dataset or config.datasets.finetune_eval_dataset
    cfg.DATASETS.TRAIN = (config.datasets.train_dataset,)
    cfg.DATASETS.TEST = (target_dataset,)
    cfg.OUTPUT_DIR = str(config.paths.resolved_results_dir)

    cfg.freeze()
    return cfg
