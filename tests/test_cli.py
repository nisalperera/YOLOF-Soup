"""Unit tests for the ``yolof-soup`` argparse CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from yolof_soup.cli import build_parser, main
from yolof_soup.io import load_checkpoint_state, save_checkpoint


def test_cli_config_command(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["config"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "hardware" in payload
    assert "bootstrap" in payload
    assert payload["bootstrap"]["num_replicates"] == 5000


def test_cli_audit_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    scores_path = tmp_path / "scores.json"
    scores_path.write_text(json.dumps({"L1": 38.0, "L2": 38.5, "L3": 33.0}), encoding="utf-8")
    out_path = tmp_path / "audit.json"

    rc = main(["audit", "--scores-json", str(scores_path), "--output", str(out_path)])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["best_run_id"] == "L2"
    assert report["outliers"] == ["L3"]
    assert out_path.is_file()


def test_cli_merge_global_uniform(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    c1 = save_checkpoint(tmp_path / "c1.pth", {"decoder.cls_score.weight": torch.full((2, 2), 1.0)})
    c2 = save_checkpoint(tmp_path / "c2.pth", {"decoder.cls_score.weight": torch.full((2, 2), 3.0)})
    out_ckpt = tmp_path / "soup.pth"

    rc = main(
        [
            "merge",
            "--strategy",
            "global_uniform",
            "--checkpoints",
            str(c1),
            str(c2),
            "--output",
            str(out_ckpt),
        ]
    )
    assert rc == 0
    output_info = json.loads(capsys.readouterr().out)
    assert output_info["strategy"] == "global_uniform"
    merged = load_checkpoint_state(out_ckpt)
    assert torch.allclose(merged["decoder.cls_score.weight"], torch.full((2, 2), 2.0))


def test_cli_parser_has_expected_subcommands() -> None:
    parser = build_parser()
    args = parser.parse_args(["config"])
    assert args.command == "config"
