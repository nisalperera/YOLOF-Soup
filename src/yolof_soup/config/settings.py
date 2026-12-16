"""Typed configuration dataclasses for YOLOF-Soup.

All paths and hyperparameters are encapsulated in immutable/typed dataclasses
with zero import-time filesystem side effects. Call ``config.paths.ensure_dirs()``
explicitly before writing outputs.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def _default_project_root() -> Path:
    env_root = os.environ.get("YOLOF_SOUP_ROOT") or os.environ.get("THESIS_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path.cwd().resolve()


def _detect_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


@dataclass(frozen=True)
class HardwareConfig:
    """Compute device and dataloader hardware configuration."""

    num_gpus: int = 1
    batch_size_per_gpu: int = 16
    calibration_batch_size_per_gpu: int = 32
    num_workers: int = 4
    device: str = field(default_factory=_detect_device)
    amp_enabled: bool | None = None

    @property
    def use_amp(self) -> bool:
        if self.amp_enabled is not None:
            return self.amp_enabled
        return self.device.startswith("cuda")

    @classmethod
    def from_env(cls) -> HardwareConfig:
        device = os.environ.get("YOLOF_SOUP_DEVICE", _detect_device())
        return cls(
            num_gpus=int(
                os.environ.get(
                    "YOLOF_SOUP_NUM_GPUS",
                    os.environ.get("THESIS_NUM_GPUS", "1"),
                )
            ),
            batch_size_per_gpu=int(
                os.environ.get(
                    "YOLOF_SOUP_BATCH_SIZE_PER_GPU",
                    os.environ.get("THESIS_BATCH_SIZE_PER_GPU", "16"),
                )
            ),
            calibration_batch_size_per_gpu=int(
                os.environ.get(
                    "YOLOF_SOUP_CAL_BATCH_SIZE_PER_GPU",
                    os.environ.get("THESIS_CAL_BATCH_SIZE_PER_GPU", "32"),
                )
            ),
            num_workers=int(
                os.environ.get(
                    "YOLOF_SOUP_NUM_WORKERS",
                    os.environ.get("THESIS_NUM_WORKERS", "4"),
                )
            ),
            device=device,
        )


@dataclass(frozen=True)
class PathConfig:
    """Directory and checkpoint path layout (no side effects on construction)."""

    project_root: Path = field(default_factory=_default_project_root)
    data_dir: Path | None = None
    checkpoint_dir: Path | None = None
    ingredients_dir: Path | None = None
    results_dir: Path | None = None
    log_dir: Path | None = None
    pretrained_weights: Path | None = None
    yolof_base_config: Path | None = None

    @property
    def resolved_data_dir(self) -> Path:
        return self.data_dir or (self.project_root / "datasets")

    @property
    def resolved_checkpoint_dir(self) -> Path:
        return self.checkpoint_dir or (self.project_root / "output")

    @property
    def resolved_ingredients_dir(self) -> Path:
        return self.ingredients_dir or (
            self.resolved_checkpoint_dir / "soup_exps" / "ingredients-refined"
        )

    @property
    def resolved_results_dir(self) -> Path:
        return self.results_dir or (self.project_root / "results")

    @property
    def resolved_log_dir(self) -> Path:
        return self.log_dir or (self.project_root / "logs")

    @property
    def resolved_yolof_base_config(self) -> Path:
        if self.yolof_base_config is not None:
            return self.yolof_base_config
        cfg_dir = os.environ.get("YOLOF_CONFIG_DIR")
        base = Path(cfg_dir) if cfg_dir else (self.project_root / "configs")
        return base / "yolof_R_50_DC5_1x_thesis_base.yaml"

    def ensure_dirs(self) -> None:
        """Create output, ingredient, results, and log directories on disk."""
        for directory in (
            self.resolved_checkpoint_dir,
            self.resolved_ingredients_dir,
            self.resolved_results_dir,
            self.resolved_log_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> PathConfig:
        root = _default_project_root()
        weights_env = os.environ.get("YOLOF_SOUP_PRETRAINED_WEIGHTS")
        ingredients_env = os.environ.get("YOLOF_SOUP_INGREDIENTS_DIR")
        base_cfg_env = os.environ.get("YOLOF_SOUP_BASE_CONFIG")
        return cls(
            project_root=root,
            ingredients_dir=Path(ingredients_env) if ingredients_env else None,
            pretrained_weights=Path(weights_env) if weights_env else None,
            yolof_base_config=Path(base_cfg_env) if base_cfg_env else None,
        )


@dataclass(frozen=True)
class DatasetSplitsConfig:
    """MS COCO 2017 four-way split protocol (Chapter 3, Section 3.3.3, Table 2).

    - Training split (118,287 images): fine-tuning ingredient models only.
    - Calibration split (953 images): temperature calibration & merge-coefficient optimization.
    - Fine-tuning evaluation split (3,047 images): fine-tuning eval & condition selection.
    - Statistical-test split (1,000 images): locked held-out split for formal bootstrap tests.
    """

    coco_root: Path
    train_dataset: str = "coco2017_train"
    calibration_dataset: str = "coco2017_calibration"
    finetune_eval_dataset: str = "coco2017_finetune_eval"
    statistical_test_dataset: str = "coco2017_statistical_test"
    train_annotations: Path | None = None
    calibration_annotations: Path | None = None
    finetune_eval_annotations: Path | None = None
    statistical_test_annotations: Path | None = None

    @property
    def train_images_dir(self) -> Path:
        return self.coco_root / "images" / "train2017"

    @property
    def val_images_dir(self) -> Path:
        return self.coco_root / "images" / "val2017"

    @property
    def resolved_train_annotations(self) -> Path:
        return self.train_annotations or (
            self.coco_root / "annotations" / "instances_train2017.json"
        )

    @property
    def resolved_calibration_annotations(self) -> Path:
        return self.calibration_annotations or (
            self.coco_root / "annotations" / "instances_val2017_calib.json"
        )

    @property
    def resolved_finetune_eval_annotations(self) -> Path:
        return self.finetune_eval_annotations or (
            self.coco_root / "annotations" / "instances_val2017_finetune_eval.json"
        )

    @property
    def resolved_statistical_test_annotations(self) -> Path:
        return self.statistical_test_annotations or (
            self.coco_root / "annotations" / "instances_val2017_stat_test.json"
        )

    @classmethod
    def from_env(cls, data_dir: Path) -> DatasetSplitsConfig:
        coco_root = Path(os.environ.get("COCO_ROOT", str(data_dir / "coco")))
        return cls(coco_root=coco_root)


@dataclass(frozen=True)
class MergeConfig:
    """Hyperparameters for static and learned component-specific model merging."""

    num_ingredients: int = 6
    lambda_grid: tuple[float, ...] = (0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0)
    max_coordinate_descent_passes: int = 20
    convergence_tolerance: float = 1e-3
    seed: int = 42


@dataclass(frozen=True)
class LandscapeConfig:
    """Hyperparameters for loss-landscape LMC grid sampling and Hessian probes."""

    lmc_grid_steps: int = 10
    sam_rho: float = 0.05
    sharpness_steps: int = 5
    max_eval_images: int = 200


@dataclass(frozen=True)
class BootstrapConfig:
    """Paired non-parametric image-level bootstrap settings (Chapter 3, Section 3.5)."""

    alpha: float = 0.05
    num_replicates: int = 5_000
    seed: int = 42
    min_practical_ap_gain: float = 0.5
    cohens_d_threshold: float = 0.5
    spearman_r_threshold: float = 0.3


@dataclass(frozen=True)
class PackageConfig:
    """Top-level configuration container for YOLOF-Soup workflows."""

    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    datasets: DatasetSplitsConfig = field(
        default_factory=lambda: DatasetSplitsConfig(
            coco_root=_default_project_root() / "datasets" / "coco"
        )
    )
    merging: MergeConfig = field(default_factory=MergeConfig)
    landscape: LandscapeConfig = field(default_factory=LandscapeConfig)
    bootstrap: BootstrapConfig = field(default_factory=BootstrapConfig)

    @classmethod
    def from_env(cls) -> PackageConfig:
        paths = PathConfig.from_env()
        return cls(
            hardware=HardwareConfig.from_env(),
            paths=paths,
            datasets=DatasetSplitsConfig.from_env(paths.resolved_data_dir),
            merging=MergeConfig(
                num_ingredients=int(
                    os.environ.get(
                        "YOLOF_SOUP_N_INGREDIENTS",
                        os.environ.get("THESIS_N_INGREDIENTS", "6"),
                    )
                )
            ),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> PackageConfig:
        """Load configuration overrides from a JSON file."""
        raw: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        paths_raw = raw.get("paths", {})
        paths = PathConfig(
            project_root=Path(paths_raw.get("project_root", _default_project_root())),
            data_dir=Path(paths_raw["data_dir"]) if paths_raw.get("data_dir") else None,
            checkpoint_dir=(
                Path(paths_raw["checkpoint_dir"]) if paths_raw.get("checkpoint_dir") else None
            ),
            ingredients_dir=(
                Path(paths_raw["ingredients_dir"]) if paths_raw.get("ingredients_dir") else None
            ),
            results_dir=Path(paths_raw["results_dir"]) if paths_raw.get("results_dir") else None,
            log_dir=Path(paths_raw["log_dir"]) if paths_raw.get("log_dir") else None,
            pretrained_weights=(
                Path(paths_raw["pretrained_weights"])
                if paths_raw.get("pretrained_weights")
                else None
            ),
            yolof_base_config=(
                Path(paths_raw["yolof_base_config"])
                if paths_raw.get("yolof_base_config")
                else None
            ),
        )
        ds_raw = raw.get("datasets", {})
        datasets = DatasetSplitsConfig(
            coco_root=Path(ds_raw.get("coco_root", paths.resolved_data_dir / "coco")),
            train_dataset=ds_raw.get("train_dataset", "coco2017_train"),
            calibration_dataset=ds_raw.get("calibration_dataset", "coco2017_calibration"),
            finetune_eval_dataset=ds_raw.get("finetune_eval_dataset", "coco2017_finetune_eval"),
            statistical_test_dataset=ds_raw.get(
                "statistical_test_dataset", "coco2017_statistical_test"
            ),
        )
        return cls(
            hardware=HardwareConfig(**raw.get("hardware", {})),
            paths=paths,
            datasets=datasets,
            merging=MergeConfig(**raw.get("merging", {})),
            landscape=LandscapeConfig(**raw.get("landscape", {})),
            bootstrap=BootstrapConfig(**raw.get("bootstrap", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-friendly dictionary."""
        return asdict(self)
