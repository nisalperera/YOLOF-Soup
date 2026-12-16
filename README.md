# YOLOF-Soup

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://docs.astral.sh/ruff/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Learned Model Soup for Object Detection: Component-Specific Parameter Averaging in Composite Loss Landscape**

`yolof-soup` is both the official research implementation and a modular, production-ready Python package for constructing, analyzing, and statistically verifying component-partitioned model soups on the **YOLOF (ResNet-50 + Dilated Encoder)** object detector.

---

## Abstract & Methodology

Standard model soups average all parameters uniformly across fine-tuned checkpoints. In 1-stage object detectors such as YOLOF, the detection decoder separates into asymmetric, task-specific streams supervised by distinct loss functions (focal loss for classification, GIoU loss for bounding-box regression, and a doubly-coupled objectness module). Uniform global averaging can degrade detection accuracy when these subspaces exhibit different loss-landscape curvatures and linear mode connectivity (LMC) barriers.

`yolof-soup` implements a **two-stage, four-subspace parameter merging framework**:

1. **Four-Subspace Decomposition**: Every YOLOF checkpoint is partitioned into four disjoint parameter subspaces:
   - `backbone_encoder`: ResNet-50 feature extractor + Dilated Encoder neck
   - `classification`: `cls_subnet` + `cls_score`
   - `regression`: `bbox_subnet` + `bbox_pred`
   - `objectness`: `object_pred`
2. **Merging Strategies**:
   - **Global Uniform Soup**: Single $1/N$ arithmetic mean across all parameters.
   - **Selected-Backbone Uniform-Decoder Soup**: Component-uniform decoder paired with the best-performing ingredient backbone and encoder.
   - **Dirichlet Decoder Soup**: Uniform backbone/encoder with calibration-guided Dirichlet simplex search over decoder subspaces.
   - **Fisher Decoder Soup**: Uniform backbone/encoder with empirical Fisher information trace weighted decoder subspaces.
   - **Joint & Tri-Component Learned Decoder Soups**: Uniform backbone/encoder with learned simplex mixing weights and scalar logit temperatures ($\beta_{\text{cls}}, \beta_{\text{bbox}}, \beta_{\text{obj}}$) baked directly into static merged decoder weights (zero inference overhead).
   - **Greedy Soup**: Iterative validation-guided uniform averaging over ranked ingredients.
3. **Loss-Landscape Geometry**:
   - Pairwise **Linear Mode Connectivity (LMC)** with a **rotating baseline control mechanism** (interpolating one target subspace while freezing non-target subspaces to each ingredient model in turn and averaging across all base-model conditions).
   - **Hutchinson Stochastic Hessian Trace** estimation via Rademacher Hessian-vector products.
4. **Statistical Verification**:
   - **Paired non-parametric image-level COCO bootstrap** ($B = 5{,}000$ replicates, fixed seed `42`) on a locked 1,000-image held-out test split, reusing stored COCO detections with unique resampled image IDs.
   - **Holm-Bonferroni** family-wise error rate (FWER) adjustment and practical significance decision criteria ($\Delta\text{mAP}_{50:95} \ge 0.5\text{ pp}$, positive 95% CI, adjusted one-sided $p < 0.05$).

---

## Data Split Protocol (MS COCO 2017)

To prevent data leakage between ingredient training, coefficient optimization, checkpoint selection, and formal hypothesis testing, the package enforces a four-way MS COCO 2017 split protocol:

| Split | Size | Role | Permitted Use |
| --- | ---: | --- | --- |
| **Training** | 118,287 images | Ingredient pool fine-tuning | Fine-tuning ingredient models only |
| **Calibration** | 953 images | Temperature calibration & merge-coefficient optimization | Calibration & simplex search only |
| **Fine-Tuning Evaluation** | 3,047 images | Evaluation of fine-tuning & static configurations | Configuration selection, not final inference |
| **Statistical-Test** | 1,000 images | Locked held-out evaluation split | Formal paired image-level bootstrap tests only |

---

## Empirical Results (MS COCO 2017)

All formal model comparisons below were evaluated on the locked **1,000-image held-out COCO `val2017` statistical-test split** using paired non-parametric image-level bootstrap resampling ($B = 5{,}000$, seed `42`). Practical significance requires $\Delta\text{mAP}_{50:95} \ge 0.5\text{ pp}$, a strictly positive 95% bootstrap CI, and a Holm-adjusted one-sided $p < 0.05$.

### Formal Paired Bootstrap Comparisons

| Hypothesis | Comparison (B vs. A) | Model A AP | Model B AP | $\Delta$ AP (B − A) | 95% Bootstrap CI | Adjusted One-Sided $p$ | Practical ($\ge 0.5$ pp) | Decision |
| --- | --- | ---: | ---: | ---: | :---: | ---: | :---: | --- |
| **H1** | Tri-Component (`C6`) vs. Global Uniform (`C1`) | 41.45 | 41.83 | **+0.376** | `[0.238, 0.508]` | `0.0004` | No | Partially supported |
| **H1** | Tri-Component (`C6`) vs. Best Ingredient (`L4`) | 40.95 | 41.83 | **+0.880** | `[0.674, 1.084]` | `0.0004` | **Yes** | Supported |
| **H2** | Joint Learned (`C5`) vs. Selected-Backbone (`C2`) | 40.70 | 41.75 | **+1.058** | `[0.874, 1.255]` | `0.0010` | **Yes** | Equivalence rejected |
| **H2** | Tri-Component (`C6`) vs. Selected-Backbone (`C2`) | 40.70 | 41.83 | **+1.131** | `[0.944, 1.323]` | `0.0010` | **Yes** | Equivalence rejected |
| **H2** | Fisher (`C4`) vs. Dirichlet (`C3`) | 41.12 | 41.13 | +0.006 | `[-0.061, 0.052]` | `0.3333` | No | No reliable difference |
| **H3** | Tri-Component (`C6`) vs. Joint Learned (`C5`) | 41.75 | 41.83 | **+0.073** | `[0.020, 0.125]` | `0.0038` | No | Statistically supported, small effect |
| **H4** | Full Pipeline (`D3`) vs. Best Ingredient (`L4`) | 40.95 | 41.70 | **+0.753** | `[0.544, 0.954]` | `0.0002` | **Yes** | **Supported** |

> **Reference Context**: On the 3,047-image pool-audit split, the 6-model ingredient pool (`L1`–`L4`, `R1`–`R2`) achieved a mean $\text{mAP}_{50:95}$ of `39.50` (SD `0.15`), with `L4` highest at `39.77`. The full `D3` pipeline (`41.699` on the locked test split) exceeds the published YOLOF-ResNet-50 baseline (`37.7` mAP50:95) by `+3.999` AP points descriptively.

### Descriptive Loss-Landscape Geometry & Temperature Calibration

| Decoder Subspace | Mean LMC Barrier $B_c$ (15 pairs) | Mean Hessian Trace $\text{Tr}(H_c)$ | Learned Temperature $\beta_c$ (`C6`) | Deviation from `1.0` |
| --- | ---: | ---: | ---: | ---: |
| **Classification** (`cls_subnet`, `cls_score`) | `0.005 ± 0.002` | `476.50 ± 116.19` | `0.87` | `-0.13` |
| **Regression** (`bbox_subnet`, `bbox_pred`) | `0.015 ± 0.009` | `9.31 ± 62.70` | `1.01` | `+0.01` |
| **Objectness** (`object_pred`) | `0.008 ± 0.010` | `4.44 ± 0.71` | `0.94` | `-0.06` |
| *Backbone & Encoder (reference)* | *—* | *`1675.26 ± 272.17`* | *—* | *—* |

- **Geometry Dissociation**: The regression branch exhibits the highest linear interpolation barrier ($B_{\text{reg}} = 0.015$), whereas the classification branch exhibits the sharpest local curvature ($\text{Tr}(H_{\text{cls}}) = 476.50$, consistent with focal-loss sharpness).
- **Calibration Asymmetry**: Post-merge calibration correction is concentrated in the classification ($\beta_{\text{cls}} = 0.87$) and objectness ($\beta_{\text{obj}} = 0.94$) streams, while regression temperature remains near unity ($\beta_{\text{bbox}} = 1.01$).

---

## Installation

### Local Python Package (CPU & Core Merging / Stats)

```bash
git clone https://github.com/nisalperera/YOLOF-Soup.git
cd YOLOF-Soup

# Core package (state-dict I/O, subspaces, merging, LMC, COCO bootstrap)
pip install -e .

# With development tools (pytest, ruff, mypy)
pip install -e ".[dev]"

# With optional experiment extras (W&B, Hessian, plotting/stats)
pip install -e ".[wandb,hessian,stats]"
```

### Containerized GPU Environment (PyTorch 2.8 + CUDA 12.8 + Detectron2 + YOLOF)

For full GPU training and Detectron2 inference, build the provided [docker/Dockerfile](docker/Dockerfile):

```bash
docker build --ssh default -f docker/Dockerfile -t yolof-soup:latest .
docker run --gpus all -it -e WANDB_API_KEY="$WANDB_API_KEY" yolof-soup:latest
```

---

## Quickstart

### Python API

```python
from yolof_soup.io import load_checkpoint_states, partition_state_dict, save_checkpoint
from yolof_soup.merging import build_tri_component_learned_decoder_soup

# 1. Load fine-tuned ingredient checkpoints
states = load_checkpoint_states(["L1.pth", "L2.pth", "L3.pth", "L4.pth", "R1.pth", "R2.pth"])

# 2. Inspect the 4-subspace decomposition
partition = partition_state_dict(states[0])
print(len(partition.backbone_encoder), len(partition.classification), len(partition.regression), len(partition.objectness))

# 3. Build a tri-component learned decoder soup with baked temperatures
soup = build_tri_component_learned_decoder_soup(
    states,
    cls_alpha=[0.20, 0.20, 0.15, 0.15, 0.15, 0.15],
    reg_alpha=[0.15, 0.15, 0.20, 0.20, 0.15, 0.15],
    obj_alpha=[0.17, 0.17, 0.17, 0.17, 0.16, 0.16],
    cls_temperature=1.05,
    reg_temperature=1.00,
    obj_temperature=0.98,
)
save_checkpoint("output/tri_component_soup.pth", soup.state_dict, metadata=soup.metadata)
```

### Command-Line Interface (`yolof-soup`)

All logs are emitted to `stderr` while structured JSON results are written to `stdout` for clean piping.

```bash
# Inspect resolved configuration
yolof-soup config

# Screen ingredient pool mAP scores for outliers
yolof-soup audit --scores-json results/ingredient_scores.json --outlier-threshold 3.0

# Build a global uniform soup checkpoint
yolof-soup merge --strategy global_uniform --checkpoints L1.pth L2.pth L3.pth L4.pth R1.pth R2.pth --output output/global_uniform.pth

# Evaluate stored COCO detections JSON against ground truth
yolof-soup evaluate --gt-json instances_val2017_stat_test.json --detections-json dets.json

# Run paired image-level COCO bootstrap (B vs A)
yolof-soup stats \
  --gt-json instances_val2017_stat_test.json \
  --detections-a dets_global_uniform.json \
  --detections-b dets_tri_learned.json \
  --model-a global_uniform \
  --model-b tri_component_learned \
  --replicates 5000 \
  --seed 42
```

---

## Running Experiments & Tests

### 1. Environment Configuration

Configure paths via environment variables (or pass `--config config.json` to any `yolof-soup` CLI command):

```bash
export YOLOF_SOUP_ROOT=/path/to/YOLOF-Soup
export COCO_ROOT=/path/to/coco2017
export YOLOF_SOUP_PRETRAINED_WEIGHTS=/path/to/YOLOF_R50_DC5_1x.pth
export YOLOF_CONFIG_DIR=/path/to/YOLOF/configs
export YOLOF_SOUP_NUM_GPUS=1

# Verify resolved paths and hyperparameters
yolof-soup config
```

### 2. End-to-End Experimental Workflow

1. **Ingredient Pool Quality Audit** (screen the 6 fine-tuned ingredients `L1`–`L4`, `R1`–`R2`):
   ```bash
   # Audit from recorded mAP scores
   yolof-soup audit --scores-json results/ingredient_scores.json --outlier-threshold 3.0 --output results/audit_report.json

   # Or run full Detectron2 checkpoint audit (GPU)
   python -m yolof_soup.experiments.quality_audit
   ```
2. **Loss-Landscape Geometry** (rotating-baseline LMC across 15 pairs & Hutchinson Hessian trace):
   ```bash
   python -m yolof_soup.experiments.loss_landscape
   ```
3. **Model Soup Construction** (global uniform, selected-backbone uniform-decoder, Dirichlet, Fisher, joint & tri-component learned):
   ```bash
   # CLI static global uniform merge
   yolof-soup merge --strategy global_uniform \
     --checkpoints L1.pth L2.pth L3.pth L4.pth R1.pth R2.pth \
     --output output/global_uniform_soup.pth

   # Full GPU soup construction & learned optimization suite
   python -m yolof_soup.experiments.soup_construction
   ```
4. **Post-Merge Frozen-Backbone Decoder Fine-Tuning** (2-epoch budget on `D1`, `D2`, `D3`):
   ```bash
   python -m yolof_soup.experiments.head_finetuning
   ```
5. **Single-Pass COCO Evaluation** (on stored COCO detection JSON outputs):
   ```bash
   yolof-soup evaluate \
     --gt-json "$COCO_ROOT/annotations/instances_val2017_stat_test.json" \
     --detections-json results/dets_tri_learned.json \
     --output results/eval_tri_learned.json
   ```
6. **Formal Statistical Verification** (paired image-level COCO bootstrap, $B=5{,}000$, seed `42`, Holm-Bonferroni FWER):
   ```bash
   yolof-soup stats \
     --gt-json "$COCO_ROOT/annotations/instances_val2017_stat_test.json" \
     --detections-a results/dets_best_ingredient.json \
     --detections-b results/dets_tri_learned.json \
     --model-a L4 \
     --model-b tri_component_learned \
     --replicates 5000 \
     --seed 42 \
     --output results/bootstrap_tri_vs_L4.json
   ```

### 3. Running Unit Tests & Static Checks

All unit tests run on **CPU** without requiring CUDA, Detectron2, or COCO images:

```bash
# Run the full unit test suite
pytest -v

# Run tests with coverage report
pytest --cov=yolof_soup --cov-report=term-missing

# Run targeted test modules
pytest tests/test_config.py -v      # Configuration, registry & logging hygiene
pytest tests/test_subspaces.py -v   # Checkpoint I/O, shape validation & 4-subspace partition
pytest tests/test_merging.py -v     # All merging strategies & temperature baking
pytest tests/test_landscape.py -v   # Rotating-baseline LMC, Hutchinson Hessian, audit & freeze
pytest tests/test_bootstrap.py -v   # Paired image-level bootstrap & Holm-Bonferroni FWER
pytest tests/test_cli.py -v         # argparse CLI subcommands

# Lint, format check, and type check
ruff check src tests
ruff format --check src tests
mypy src/yolof_soup
```

---

## Package Architecture

| Module | Responsibility |
| --- | --- |
| `yolof_soup.config` | Typed `@dataclass` settings (`PackageConfig`, `DatasetSplitsConfig`, `HardwareConfig`, `MergeConfig`, `LandscapeConfig`, `BootstrapConfig`), run registry, and lazy Detectron2 factories |
| `yolof_soup.io` | Pure-PyTorch checkpoint I/O, state-dict shape validation, and canonical 4-subspace partitioning |
| `yolof_soup.merging` | Uniform, selected-backbone, Dirichlet, Fisher, joint/tri-component learned (with temperature baking), and greedy soup builders |
| `yolof_soup.landscape` | Rotating-baseline LMC grid sampling, Hutchinson Hessian trace estimator, and lazy matplotlib plotting |
| `yolof_soup.evaluation` | Single-pass COCO detection serialization/evaluation, ingredient pool quality audit, and frozen-backbone fine-tuning helpers |
| `yolof_soup.stats` | Paired image-level COCO bootstrap, Holm-Bonferroni FWER adjustment, planned contrast evaluation, and descriptive summaries |
| `yolof_soup.pipelines` & `yolof_soup.cli` | End-to-end workflow runners and stdlib `argparse` CLI |

---

## PR/MR Workflow (GitHub & GitLab)

### GitHub (Single Remote)

Configure the repo-local `git pr-gh` alias:

```bash
git config alias.pr-gh '!f() { \
    BRANCH=$(git rev-parse --abbrev-ref HEAD); \
    if [ "$BRANCH" = "main" ]; then \
      echo "Error: You are on main. Switch to a feature branch first."; \
      return 1; \
    fi; \
    git push -u origin "$BRANCH" || return 1; \
    if [ -n "$1" ] && [ -n "$2" ]; then \
      gh pr create -R nisalperera/YOLOF-Soup --base main --head "$BRANCH" --title "$1" --body "$2" --draft; \
    elif [ -n "$1" ]; then \
      gh pr create -R nisalperera/YOLOF-Soup --base main --head "$BRANCH" --title "$1" --body "" --draft; \
    else \
      gh pr create -R nisalperera/YOLOF-Soup --base main --head "$BRANCH" --fill --draft; \
    fi; \
  }; f'
```

Usage from any feature branch:

```bash
git pr-gh "<title>" "<description>"
```

### GitLab (Single Remote)

Configure the repo-local `git mr-gl` alias:

```bash
git config alias.mr-gl '!f() { \
    BRANCH=$(git rev-parse --abbrev-ref HEAD); \
    if [ "$BRANCH" = "main" ]; then \
      echo "Error: You are on main. Switch to a feature branch first."; \
      return 1; \
    fi; \
    git push -u origin "$BRANCH" || return 1; \
    if [ -n "$1" ] && [ -n "$2" ]; then \
      glab mr create -R ganisalchperera/YOLOF-Soup --target-branch main --source-branch "$BRANCH" --title "$1" --description "$2" ; \
    elif [ -n "$1" ]; then \
      glab mr create -R ganisalchperera/YOLOF-Soup --target-branch main --source-branch "$BRANCH" --title "$1" --description "" ; \
    else \
      glab mr create -R ganisalchperera/YOLOF-Soup --target-branch main --source-branch "$BRANCH" --fill ; \
    fi; \
  }; f'
```

Usage from any feature branch:

```bash
git mr-gl "<title>" "<description>"
```

### Dual-Remote (GitHub & GitLab)

To push a feature branch and open matching draft PR/MRs on both GitHub (`gh`) and GitLab (`glab`) in one command, configure the repo-local `git pr-both` alias:

```bash
git config alias.pr-both '!f() { \
  BRANCH=$(git rev-parse --abbrev-ref HEAD); \
  if [ "$BRANCH" = "main" ]; then \
    echo "Error: You are on main. Switch to a feature branch first."; \
    return 1; \
  fi; \
  git push -u origin "$BRANCH" || return 1; \
  if [ -n "$1" ] && [ -n "$2" ]; then \
    gh pr create -R nisalperera/YOLOF-Soup --base main --head "$BRANCH" --title "$1" --body "$2" && \
    GITLAB_HOST=gitlab.com glab mr create -R ganisalchperera/YOLOF-Soup --target-branch main --source-branch "$BRANCH" --title "$1" --description "$2" --yes; \
  elif [ -n "$1" ]; then \
    gh pr create -R nisalperera/YOLOF-Soup --base main --head "$BRANCH" --title "$1" --body "" && \
    GITLAB_HOST=gitlab.com glab mr create -R ganisalchperera/YOLOF-Soup --target-branch main --source-branch "$BRANCH" --title "$1" --description "" --yes; \
  else \
    gh pr create -R nisalperera/YOLOF-Soup --base main --head "$BRANCH" --fill && \
    GITLAB_HOST=gitlab.com glab mr create -R ganisalchperera/YOLOF-Soup --target-branch main --source-branch "$BRANCH" --fill --yes; \
  fi; \
}; f'
```

Usage from any feature branch:

```bash
git pr-both "<title>" "<description>"
```

---

## Reproducibility & Verification

```bash
# Static analysis (lint & format)
ruff check src tests
ruff format --check src tests

# Type checking
mypy src/yolof_soup

# CPU unit test suite (no GPU or Detectron2 required)
pytest -v
```

---

## Citation / How to Reference

If you use `yolof-soup` in your research or production pipelines, please cite this repository:

### BibTeX

```bibtex
@software{perera2026yolofsoup,
  author       = {Perera, Nisal},
  title        = {{YOLOF-Soup}: Learned Model Soup for Object Detection: Component-Specific Parameter Averaging in Composite Loss Landscape},
  year         = {2026},
  version      = {0.2.0},
  publisher    = {GitHub},
  url          = {https://github.com/nisalperera/YOLOF-Soup}
}
```

### Plain Text (APA)

> Perera, N. (2026). *Learned Model Soup for Object Detection: Component-Specific Parameter Averaging in Composite Loss Landscape* (Version 0.2.0) [Computer software]. https://github.com/nisalperera/YOLOF-Soup

### Acknowledgments

This work builds upon [YOLOF](https://github.com/megvii-model/YOLOF) (Chen et al., CVPR 2021), [Detectron2](https://github.com/facebookresearch/detectron2) (Wu et al., 2019), and [Model Soups](https://arxiv.org/abs/2203.05482) (Wortsman et al., ICML 2022).

---

## License

This project is licensed under the terms of the [LICENSE](LICENSE) file.
