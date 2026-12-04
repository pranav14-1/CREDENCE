"""End-to-end smoke tests through the real CLI entry point."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from bondval import __version__
from bondval.cli import app

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_run_writes_manifest(tmp_path: Path) -> None:
    result = runner.invoke(app, ["run", "--seed", "7", "--out", str(tmp_path)])
    assert result.exit_code == 0, result.stdout
    manifest = json.loads((tmp_path / "run_manifest.json").read_text())
    assert manifest["config"]["seed"] == 7
    assert manifest["bondval_version"] == __version__
    assert set(manifest["packages"]) >= {"numpy", "lightgbm", "polars"}


def test_run_rejects_negative_seed(tmp_path: Path) -> None:
    result = runner.invoke(app, ["run", "--seed", "-1", "--out", str(tmp_path)])
    assert result.exit_code != 0
