# YOLOF-Soup Production Package Refactoring Plan

## 1. Objectives & Engineering Constraints

This plan refactors **YOLOF-Soup** (~14.1k lines of Python) from a research/thesis script repository into a clean, modular, installable, production-grade Python package aligned with **Chapter 3: Methodology and Experimental Design**.

### Confirmed Architectural Decisions
1. **Package Layout**: `src/yolof_soup/` (`src`-layout with `pyproject.toml`, Python 3.10+).
2. **Backward Compatibility**: Preserve thin compatibility shims under `yolof_soup.experiments.*`, `yolof_soup.utils.*`, `yolof_soup.config.*`, and `yolof_soup.statistics.*` (emitting `DeprecationWarning` on import) so existing scripts and notebooks continue to work during transition.
3. **CLI Framework**: Standard library `argparse` (zero extra third-party dependencies), exposed via `yolof-soup` console script.
4. **Execution Cadence**: Phase-by-phase delivery with explicit verification checkpoints between phases.
5. **Naming Discipline**: **No phase numbers, task numbers, step numbers, hypothesis IDs, or condition IDs** (e.g., `phase3_`, `step4_`, `h1_rq1_`, `m5_`, `c6_`) in **filenames, function names, or class names**. All thesis cross-references (e.g., *"Chapter 3, Section 3.4, Step 7 (Condition C5)"*) belong strictly in docstrings and comments.
6. **Git Workflow per Iteration**: Create a new branch in `feature/<branch-name>` format as the **first step** of each iteration before making any edits. After the user confirms that tests pass, stage, commit, and push changes to that branch. If `.gitignore` was not modified in that iteration, ask the user to confirm whether any new files or directories should be added to `.gitignore` before committing.

---

## 2. Codebase Audit Summary

| Area | Current State | Production Issue |
| --- | --- | --- |
| **Packaging** | `setup.py` + `requirements.txt`, no `pyproject.toml`, no `yolof_soup/__init__.py` | `setup.py` overwrites `requirements` with `[]` on line 32; git-URL deps break wheel builds; no CLI entrypoints |
| **Configuration** | `yolof_soup/config/experiment_config.py` | Import-time `mkdir()` & file-logger side effects; mutates `Path` → `str`; hardcoded `/home/nisalperera/YOLOF/...`; typo `ingridients-refined`; stale `__all__` in `config/__init__.py` |
| **Logging** | `utils/global_logger.py` & `utils/logging_utils.py` | Two competing loggers using `inspect.stack()[1]` and creating log files on import |
| **Core Algorithms** | `soup_construction.py` (2,893 lines), `loss_landscape.py` (1,335 lines), `statistical_analysis.py` (1,346 lines) | Monolithic scripts mixing math, key partitioning, Detectron2 evaluation, plotting, and CLI; mutable default args (`list = []`) |
| **Orchestration** | `run_all_experiments.sh`, `run_phases_2b_to_7.py` | Shell script references non-existent modules; Python orchestrator imports `main()` functions without invoking them |
| **Testing & CI** | No `tests/` suite, no CI workflow | No CPU-runnable unit tests, no `ruff`/`mypy` checks |
| **Docker** | `docker/Dockerfile` | Missing `&&` on `ssh-keyscan` (line 87); commented-out `requirements.txt`; `WANDB_API_KEY` baked into image layer |

---

## 3. Target Package Architecture

```text
YOLOF-Soup/
├── pyproject.toml
├── README.md
├── PLAN.md
├── LICENSE
├── .gitignore
├── .github/workflows/ci.yml
├── docker/Dockerfile
├── src/
│   └── yolof_soup/
│       ├── __init__.py                     # __version__, NullHandler, curated public API
│       ├── logging.py                      # Standard logging configuration helper (CLI-only setup)
│       ├── config/
│       │   ├── __init__.py
│       │   ├── settings.py                 # Typed dataclasses: DatasetSplits, HardwareConfig, MergeConfig, LandscapeConfig, BootstrapConfig, PackageConfig
│       │   ├── registry.py                 # Ingredient & downstream run metadata (L1-L4, R1-R2, D1-D3)
│       │   └── detectron.py                # Detectron2 CfgNode factories & idempotent dataset registration
│       ├── io/
│       │   ├── __init__.py
│       │   ├── checkpoints.py              # Baseline & ingredient checkpoint ingestion/saving
│       │   ├── state_dict.py               # Safe state-dict assignment, validation & shape checking
│       │   └── subspaces.py                # 4-subspace partitioning: backbone_encoder, classification, regression, objectness
│       ├── merging/
│       │   ├── __init__.py
│       │   ├── base.py                     # SoupResult dataclass, shared weighted-averaging & task-vector primitives
│       │   ├── uniform.py                  # Global uniform soup & selected-backbone uniform-decoder soup
│       │   ├── dirichlet.py                # Calibration-guided Dirichlet simplex random search
│       │   ├── fisher.py                   # Empirical Fisher information trace weighted decoder soup
│       │   ├── learned.py                  # Joint & tri-component learned decoder soups with temperature baking
│       │   └── greedy.py                   # Greedy soup selection algorithms
│       ├── landscape/
│       │   ├── __init__.py
│       │   ├── lmc.py                      # Pairwise LMC grid sampling with rotating baseline control
│       │   ├── hessian.py                  # Hutchinson Hessian trace & sharpness estimation
│       │   └── plotting.py                 # Lazy-imported matplotlib visualization utilities
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── coco.py                     # Detectron2 inference, COCO detection serialization & mAP evaluation
│       │   ├── audit.py                    # Ingredient pool quality audit & outlier detection
│       │   └── finetune.py                 # Frozen backbone/encoder post-merge decoder fine-tuning
│       ├── stats/
│       │   ├── __init__.py
│       │   ├── bootstrap.py                # Paired non-parametric image-level COCO bootstrap (B=5000, seed=42)
│       │   ├── corrections.py              # Holm-Bonferroni FWER adjustment & practical significance decision rules
│       │   ├── comparisons.py              # Planned formal contrast runners & descriptive summaries
│       │   └── descriptive.py              # Parametric/non-parametric helpers (Cohen's d, RM-ANOVA, per-class AP/AR)
│       ├── pipelines/
│       │   ├── __init__.py
│       │   └── runner.py                   # End-to-end & selective workflow orchestration
│       ├── cli/
│       │   ├── __init__.py
│       │   └── main.py                     # Unified argparse CLI (`yolof-soup <command>`)
│       ├── utils/                          # Thin backward-compatibility shims (DeprecationWarning)
│       ├── experiments/                    # Thin backward-compatibility shims (DeprecationWarning)
│       └── statistics/                     # Thin backward-compatibility shims (DeprecationWarning)
└── tests/
    ├── test_config.py
    ├── test_subspaces.py
    ├── test_merging.py
    ├── test_landscape.py
    ├── test_bootstrap.py
    └── test_cli.py
```

---

## 4. Mapping Chapter 3 Methodology to Package Modules

Every step from **Chapter 3, Section 3.4 (Step-by-Step Execution Protocol)** and **Section 3.5 (Statistical Verification Framework)** maps cleanly to domain-named modules without step/phase/condition numbers in identifiers:

| Chapter 3 Reference | Domain Capability | Target Module & Public Functions |
| --- | --- | --- |
| **Sec 3.3.3 (Table 2)** | Four-way COCO 2017 data split protocol: Training (`118,287`), Calibration (`953`), Fine-tuning Eval (`3,047`), Locked Statistical-Test (`1,000`) | `yolof_soup.config.settings.DatasetSplitsConfig` & `yolof_soup.config.detectron.register_coco_splits()` |
| **Sec 3.4, Step 1** | Baseline checkpoint ingestion ($\theta_0$, 37.7 mAP) | `yolof_soup.io.checkpoints.load_baseline_checkpoint()` |
| **Sec 3.4, Step 2 (Table 1)** | Hyperparameter-diversified ingredient pool tracking (`L1`–`L4`, `R1`–`R2`) & quality audit | `yolof_soup.config.registry` & `yolof_soup.evaluation.audit.audit_ingredient_pool()` |
| **Sec 3.2 & Step 3** | 4-subspace parameter decomposition (`backbone_encoder`, `classification`, `regression`, `objectness`) | `yolof_soup.io.subspaces.partition_state_dict()`, `extract_subspace()`, `assemble_subspaces()` |
| **Sec 3.4, Step 4** | Baseline static soups: Global uniform average (`C1`) and Component-uniform decoder paired with best ingredient backbone/encoder on 3,047-image eval split (`C2`) | `yolof_soup.merging.uniform.build_global_uniform_soup()`, `build_selected_backbone_uniform_decoder_soup()` |
| **Sec 3.4, Step 5** | Search-based & analytic decoder soups with uniform backbone/encoder: Dirichlet simplex search (`C3`) and empirical Fisher trace weighting (`C4`) on 953-image calibration split | `yolof_soup.merging.dirichlet.build_dirichlet_decoder_soup()`, `yolof_soup.merging.fisher.build_fisher_decoder_soup()` |
| **Sec 3.4, Step 6** | Pairwise LMC grid sampling (15 pairs × 10 steps) with rotating baseline control ($\theta_{\text{base}}$ averaged across all 6 ingredients) + Hessian trace | `yolof_soup.landscape.lmc.compute_rotating_baseline_lmc()`, `yolof_soup.landscape.hessian.compute_hessian_traces()` |
| **Sec 3.4, Step 7** | Joint decoder optimization (`C5`): locked uniform backbone/encoder, shared mixing vector $\alpha$ and shared temperature $\beta$ via validation cross-entropy | `yolof_soup.merging.learned.build_joint_learned_decoder_soup()` |
| **Sec 3.4, Step 8** | Tri-component decoder optimization (`C6`): locked uniform backbone/encoder, independent mixing vectors and temperature scalars ($\beta_{\text{cls}}, \beta_{\text{bbox}}, \beta_{\text{obj}}$) baked into static weights | `yolof_soup.merging.learned.build_tri_component_learned_decoder_soup()` |
| **Sec 3.4, Step 9** | Post-merge frozen-backbone decoder fine-tuning (`D1` from `C2`, `D2` from best static soup, 2-epoch budget) | `yolof_soup.evaluation.finetune.finetune_decoder_head()` |
| **Sec 3.4, Step 10** | Full-pipeline deployment validation (`D3` from `C6`, 2-epoch frozen-backbone budget) | `yolof_soup.evaluation.finetune.finetune_decoder_head()` + `yolof_soup.pipelines.runner` |
| **Sec 3.5 (Table 3)** | Paired non-parametric image-level COCO bootstrap ($B=5000$, seed=42) on locked 1,000-image split, reusing stored COCO detections with unique resampled image IDs, Holm-Bonferroni FWER adjustment, $\ge 0.5\text{ pp}$ practical significance rule, descriptive LMC/temperature summaries | `yolof_soup.stats.bootstrap.run_paired_image_bootstrap()`, `yolof_soup.stats.corrections.apply_holm_bonferroni()`, `yolof_soup.stats.comparisons.run_planned_comparisons()` |

---

## 5. Phased Implementation Plan

### Iteration 1: Packaging, `src/` Layout, Configuration & Logging
- **Packaging**:
  - Create `pyproject.toml` (PEP 621, `setuptools` with `where = ["src"]`, `requires-python = ">=3.10"`).
  - Declare core dependencies (`torch`, `numpy`, `scipy`, `opencv-python`, `pycocotools`) and optional extras (`[wandb]`, `[hessian]`, `[stats]`, `[dev]`).
  - Register `yolof-soup = "yolof_soup.cli.main:main"` console script.
  - Configure `ruff`, `mypy`, and `pytest` in `pyproject.toml`.
  - Remove legacy `setup.py` and `requirements.txt`.
- **Root & Logging**:
  - Create `src/yolof_soup/__init__.py` with `__version__` and `logging.NullHandler()`.
  - Create `src/yolof_soup/logging.py` with `configure_logging(level, log_file=None)`.
  - Replace `global_logger.py` and `logging_utils.py` with thin deprecation shims.
- **Configuration**:
  - Create `src/yolof_soup/config/settings.py` with typed `@dataclass` configs covering all four COCO splits (`train`, `calibration`, `finetune_eval`, `statistical_test`), hardware, merging, landscape, and bootstrap parameters (`n_replicates=5000`, `seed=42`, `min_practical_ap_gain=0.5`).
  - Eliminate all import-time filesystem side effects and hardcoded `/home/nisalperera/...` paths.
  - Create `src/yolof_soup/config/registry.py` reflecting Table 1 (`L1`–`L4`, `R1`–`R2`, `D1`–`D3`) and clean validation helpers.
  - Create `src/yolof_soup/config/detectron.py` with lazy Detectron2 imports and idempotent dataset registration.
- **Repo Hygiene**:
  - Update `.gitignore` (`output/`, `results/`, `logs/`).
  - Add `tests/test_config.py`.

---

### Iteration 2: Checkpoint I/O, State-Dict Validation & Component Subspaces
- Create `src/yolof_soup/io/checkpoints.py` (baseline and ingredient checkpoint loading/saving, metadata JSON I/O).
- Create `src/yolof_soup/io/state_dict.py` (fix silent `shape_mismatches` bug by raising `ValueError` on mismatch).
- Create `src/yolof_soup/io/subspaces.py`:
  - Canonical 4-subspace partitioning: `backbone_encoder`, `classification`, `regression`, `objectness`.
  - Deduplicate all key-matching helpers currently scattered across `key_utils.py` and `soup_construction.py`.
  - Provide `extract_subspace()`, `assemble_subspaces()`, `compute_task_vectors()`, and `weighted_average_state_dicts()`.
- Wire backward-compatibility shims in `src/yolof_soup/utils/`.
- Add `tests/test_subspaces.py`.

---

### Iteration 3: Model Merging Library (`yolof_soup.merging`)
Decompose the 2,893-line `soup_construction.py` and `greedy_*.py` into focused modules:
- `src/yolof_soup/merging/base.py`: `SoupResult` dataclass, deterministic seeding, and shared blending utilities.
- `src/yolof_soup/merging/uniform.py`:
  - `build_global_uniform_soup()` (uniform $1/N$ across all parameters).
  - `build_selected_backbone_uniform_decoder_soup()` (uniform $1/N$ per decoder subspace paired with best ingredient backbone/encoder on the 3,047-image eval split).
- `src/yolof_soup/merging/dirichlet.py`:
  - `build_dirichlet_decoder_soup()` (Dirichlet simplex search on the 953-image calibration split with clean multiprocessing worker isolation).
- `src/yolof_soup/merging/fisher.py`:
  - `build_fisher_decoder_soup()` (empirical Fisher information trace weighting per decoder subspace on the calibration split).
- `src/yolof_soup/merging/learned.py`:
  - `build_joint_learned_decoder_soup()` (shared mixing vector $\alpha$ and shared temperature $\beta$).
  - `build_tri_component_learned_decoder_soup()` (independent mixing vectors and temperature scalars $\beta_{\text{cls}}, \beta_{\text{bbox}}, \beta_{\text{obj}}$ baked directly into static merged decoder weights).
- `src/yolof_soup/merging/greedy.py`:
  - Consolidated greedy soup builders.
- Fix all mutable default arguments (`list = []` → `Sequence[str] | None = None`).
- Add `tests/test_merging.py` (CPU tests on synthetic tensors).

---

### Iteration 4: Loss Landscape Geometry & Evaluation (`yolof_soup.landscape`, `yolof_soup.evaluation`)
- `src/yolof_soup/landscape/lmc.py`:
  - Linear interpolation utilities and pairwise LMC grid sampling (15 pairs × 10 grid steps).
  - Rotating baseline control mechanism (`compute_rotating_baseline_lmc()`), freezing non-target subspaces to each of the 6 ingredient models $\theta_{\text{base}}$ and averaging barrier profiles across all 6 base-model conditions.
- `src/yolof_soup/landscape/hessian.py`:
  - Hutchinson Hessian trace & SAM sharpness estimation.
- `src/yolof_soup/landscape/plotting.py`:
  - Matplotlib plotting functions decoupled from numerical computation.
- `src/yolof_soup/evaluation/coco.py`:
  - Single-pass inference on fixed models, exporting detections in standard COCO JSON format for reuse in bootstrap evaluation.
- `src/yolof_soup/evaluation/audit.py` & `finetune.py`:
  - Ingredient pool quality audit and 2-epoch frozen-backbone/encoder decoder fine-tuning wrapper.
- Add `tests/test_landscape.py`.

---

### Iteration 5: Statistical Verification Framework (`yolof_soup.stats`)
Implement **Chapter 3, Section 3.5** cleanly and verifiably:
- `src/yolof_soup/stats/bootstrap.py`:
  - `run_paired_image_bootstrap()`: samples held-out 1,000-image IDs with replacement ($B = 5000$, fixed seed `42`), using the exact same resampled image sequence for both models A and B.
  - Reassigns distinct image IDs for duplicate sampled image occurrences before `pycocotools` evaluation so every occurrence retains its ground-truth annotations and stored detections.
  - Returns `BootstrapComparisonResult` (`observed_diff`, `mean_bootstrap_diff`, `ci_95`, `one_sided_p_value`, `positive_replicate_fraction`).
- `src/yolof_soup/stats/corrections.py`:
  - `apply_holm_bonferroni()` for multi-comparison families.
  - `evaluate_decision_criterion()` ($\Delta \text{AP} \ge 0.5\text{ pp}$, positive 95% CI, adjusted one-sided $p < 0.05$).
- `src/yolof_soup/stats/comparisons.py` & `descriptive.py`:
  - Formal planned comparisons table runner (Table 3) and descriptive-only reporting for LMC geometry, temperature scalars, and per-class AP/AR.
- Add `tests/test_bootstrap.py` (CPU tests verifying deterministic resampling, duplicate image-ID remapping, Holm-Bonferroni adjustment, and decision rules).

---

### Iteration 6: Unified `argparse` CLI, Pipeline Runner, Docker, CI & Docs
- `src/yolof_soup/pipelines/runner.py`:
  - Clean orchestration replacing broken `run_phases_2b_to_7.py` and `run_all_experiments.sh`.
- `src/yolof_soup/cli/main.py`:
  - `argparse`-based CLI with subcommands:
    - `yolof-soup audit`
    - `yolof-soup merge`
    - `yolof-soup landscape`
    - `yolof-soup finetune`
    - `yolof-soup evaluate`
    - `yolof-soup stats`
    - `yolof-soup pipeline`
- Wire remaining backward-compatibility shims in `src/yolof_soup/experiments/` and `src/yolof_soup/statistics/`.
- Fix `docker/Dockerfile`:
  - Fix missing `&&` on `ssh-keyscan` (line 87).
  - Remove `ARG/ENV WANDB_API_KEY` and `wandb login` from build layers (pass at runtime).
  - Install package via `pip install --no-cache-dir -e ".[wandb,hessian,stats]"`.
- Add `.github/workflows/ci.yml` (`ruff`, `mypy`, `pytest` on Python 3.10–3.12).
- Write complete `README.md` documenting installation, data split setup, CLI usage, and architecture.
- Add `tests/test_cli.py`.

---

## 6. Verification Plan (Manual Execution by User)

After each iteration, you can verify locally with:

```bash
# Editable install with dev tools
pip install -e ".[dev]"

# Static analysis
ruff check src tests
ruff format --check src tests
mypy src/yolof_soup

# CPU unit tests (no GPU / Detectron2 required)
pytest -v

# Import hygiene check (must create zero directories/files)
python -c "import yolof_soup; print(yolof_soup.__version__)"

# CLI smoke test
yolof-soup --help
```
