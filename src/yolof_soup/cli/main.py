"""Unified ``argparse`` CLI entrypoint for ``yolof-soup``."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from yolof_soup import __version__
from yolof_soup.config.settings import PackageConfig
from yolof_soup.logging import configure_logging
from yolof_soup.pipelines import (
    inspect_config,
    run_bootstrap_comparison,
    run_coco_evaluation,
    run_global_uniform_merge,
    run_pool_audit,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``yolof-soup`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="yolof-soup",
        description="Component-specific parameter weight merging for YOLOF object detection.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to a JSON configuration file (defaults to environment settings).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Console logging verbosity.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Optional path to write a log file.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # config
    subparsers.add_parser("config", help="Print resolved configuration as JSON.")

    # audit
    p_audit = subparsers.add_parser(
        "audit", help="Audit ingredient pool mAP scores and flag outliers."
    )
    p_audit.add_argument(
        "--scores-json",
        type=Path,
        required=True,
        help="Path to JSON mapping run_id -> mAP score.",
    )
    p_audit.add_argument(
        "--outlier-threshold",
        type=float,
        default=3.0,
        help="Outlier threshold in percentage points below pool median.",
    )
    p_audit.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")

    # merge
    p_merge = subparsers.add_parser(
        "merge", help="Construct a merged soup checkpoint from ingredient checkpoints."
    )
    p_merge.add_argument(
        "--strategy",
        default="global_uniform",
        choices=("global_uniform",),
        help="Merging strategy to execute.",
    )
    p_merge.add_argument(
        "--checkpoints",
        type=Path,
        nargs="+",
        required=True,
        help="Ordered list of ingredient checkpoint paths.",
    )
    p_merge.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination path for the merged checkpoint.",
    )

    # evaluate
    p_eval = subparsers.add_parser(
        "evaluate", help="Evaluate stored COCO detections JSON against ground truth."
    )
    p_eval.add_argument("--gt-json", type=Path, required=True, help="COCO ground-truth JSON.")
    p_eval.add_argument("--detections-json", type=Path, required=True, help="COCO detections JSON.")
    p_eval.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")

    # stats
    p_stats = subparsers.add_parser(
        "stats", help="Run paired image-level COCO bootstrap comparing model B vs model A."
    )
    p_stats.add_argument("--gt-json", type=Path, required=True, help="COCO ground-truth JSON.")
    p_stats.add_argument("--detections-a", type=Path, required=True, help="Model A detections JSON.")
    p_stats.add_argument("--detections-b", type=Path, required=True, help="Model B detections JSON.")
    p_stats.add_argument("--model-a", default="A", help="Display name for model A.")
    p_stats.add_argument("--model-b", default="B", help="Display name for model B.")
    p_stats.add_argument("--replicates", type=int, default=5_000, help="Bootstrap replicates.")
    p_stats.add_argument("--seed", type=int, default=42, help="Random seed.")
    p_stats.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)

    configure_logging(level=args.log_level, log_file=args.log_file)
    config = (
        PackageConfig.from_json(args.config)
        if args.config is not None
        else PackageConfig.from_env()
    )

    if args.command == "config":
        print(json.dumps(inspect_config(config), indent=2, default=str))
        return 0

    if args.command == "audit":
        scores = json.loads(args.scores_json.read_text(encoding="utf-8"))
        report = run_pool_audit(
            scores,
            outlier_threshold_pp=args.outlier_threshold,
            output_json=args.output,
        )
        print(json.dumps(asdict(report), indent=2))
        return 0

    if args.command == "merge":
        saved = run_global_uniform_merge(args.checkpoints, args.output)
        print(json.dumps({"strategy": args.strategy, "output": str(saved)}, indent=2))
        return 0

    if args.command == "evaluate":
        summary = run_coco_evaluation(
            args.gt_json, args.detections_json, output_json=args.output
        )
        print(json.dumps(asdict(summary), indent=2))
        return 0

    if args.command == "stats":
        result = run_bootstrap_comparison(
            args.gt_json,
            args.detections_a,
            args.detections_b,
            model_a=args.model_a,
            model_b=args.model_b,
            num_replicates=args.replicates,
            seed=args.seed,
            output_json=args.output,
        )
        print(json.dumps(asdict(result), indent=2))
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
