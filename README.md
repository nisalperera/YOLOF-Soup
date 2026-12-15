# YOLOF-Soup

Component-specific parameter weight merging (model soups) for 1-stage **YOLOF** object detection.

## Overview

`yolof-soup` provides a modular Python package for:
- **Four-subspace YOLOF decomposition** (`backbone_encoder`, `classification`, `regression`, `objectness`)
- **Static & learned model merging**:
  - Global uniform soup
  - Selected-backbone uniform-decoder soup
  - Calibration-guided Dirichlet simplex search
  - Empirical Fisher information trace weighted decoder soup
  - Joint and tri-component learned decoder soups with static temperature baking
  - Greedy soup construction
- **Loss-landscape geometry**: Pairwise Linear Mode Connectivity (LMC) with rotating baseline control and Hutchinson stochastic Hessian trace estimation
- **Evaluation & post-merge refinement**: Single-pass COCO detection serialization, ingredient pool quality audit, and frozen-backbone/encoder decoder fine-tuning
- **Statistical verification**: Paired non-parametric image-level COCO bootstrap resampling ($B=5000$, seed `42`) with unique resampled image-ID remapping, Holm-Bonferroni FWER adjustment, and practical significance decision criteria

## Installation

```bash
# Core package (CPU-compatible for merging, subspaces, and bootstrap stats)
pip install -e .

# With development tools (pytest, ruff, mypy)
pip install -e ".[dev]"

# With optional experiment extras
pip install -e ".[wandb,hessian,stats]"
```

For GPU training/inference with YOLOF and Detectron2, see [docker/Dockerfile](docker/Dockerfile).

## CLI Usage

```bash
# Inspect resolved configuration
yolof-soup config

# Audit ingredient pool mAP scores
yolof-soup audit --scores-json results/ingredient_scores.json --outlier-threshold 3.0

# Construct a global uniform soup checkpoint
yolof-soup merge --strategy global_uniform --checkpoints ckpt1.pth ckpt2.pth --output soup.pth

# Evaluate stored COCO detections
yolof-soup evaluate --gt-json instances_val2017_stat_test.json --detections-json dets.json

# Run paired image-level COCO bootstrap (B vs A)
yolof-soup stats \
  --gt-json instances_val2017_stat_test.json \
  --detections-a dets_a.json \
  --detections-b dets_b.json \
  --model-a global_uniform \
  --model-b tri_component_learned \
  --replicates 5000 \
  --seed 42
```

## Package Layout

- `yolof_soup.config`: Typed dataclasses (`PackageConfig`, `DatasetSplitsConfig`, `HardwareConfig`, `MergeConfig`, `LandscapeConfig`, `BootstrapConfig`), run registry, and lazy Detectron2 factories.
- `yolof_soup.io`: Checkpoint loading/saving, state-dict shape validation, and 4-subspace partitioning.
- `yolof_soup.merging`: Uniform, selected-backbone, Dirichlet, Fisher, joint/tri-component learned, and greedy soup builders.
- `yolof_soup.landscape`: Rotating-baseline LMC, Hutchinson Hessian trace, and plotting.
- `yolof_soup.evaluation`: COCO detection serialization/evaluation, pool quality audit, and frozen-backbone fine-tuning helpers.
- `yolof_soup.stats`: Paired image-level COCO bootstrap, Holm-Bonferroni adjustment, planned contrast families, and descriptive summaries.
- `yolof_soup.pipelines` & `yolof_soup.cli`: Workflow runners and `argparse` CLI.

## Development & Testing

```bash
ruff check src tests
pytest -v
```
