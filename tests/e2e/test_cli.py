"""End-to-end tests through the real CLI entry point."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from credence import __version__
from credence.cli import app

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_run_synthetic_end_to_end(tmp_path: Path) -> None:
    result = runner.invoke(app, ["run", "--seed", "7", "--out", str(tmp_path)])
    assert result.exit_code == 0, result.stdout
    manifest = json.loads((tmp_path / "run_manifest.json").read_text())
    assert manifest["config"]["seed"] == 7
    assert [s["name"] for s in manifest["stages"]] == [
        "Simulate market", "Load & validate", "Fit G-sec curves", "Observed spreads",
        "Spread models", "Calibrate ranges",
    ]  # fmt: skip
    for f in ("observations.parquet", "curve_fit.csv", "data_quality.json", "rejected_rows.csv",
              "predictions.parquet", "valuations.parquet", "model_tuning.csv",
              "valuations.csv", "range_backtest.parquet"):  # fmt: skip
        assert (tmp_path / f).exists(), f
    m = manifest["models"]["test_metrics"]
    assert m["mae_model"] < m["mae_last_trade"]
    assert "Test accuracy" in result.stdout
    assert "Range check" in result.stdout
    ranges = manifest["ranges"]
    assert ranges["n_valued"] > 0
    assert abs(ranges["online"]["coverage_90"] - 0.9) < 0.06


def test_run_is_reproducible(tmp_path: Path) -> None:
    for name in ("a", "b"):
        assert (
            runner.invoke(app, ["run", "--seed", "11", "--out", str(tmp_path / name)]).exit_code
            == 0
        )
    for f in ("observations.parquet", "predictions.parquet", "valuations.parquet",
              "valuations.csv", "range_backtest.parquet"):  # fmt: skip
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes(), f


def test_real_data_path_with_own_files(small_market_dir: Path, tmp_path: Path) -> None:
    """`run --data DIR` uses the company's files instead of simulating."""
    result = runner.invoke(app, ["run", "--data", str(small_market_dir), "--out", str(tmp_path)])
    assert result.exit_code == 0, result.stdout
    stages = json.loads((tmp_path / "run_manifest.json").read_text())["stages"]
    assert stages[0]["name"] == "Load & validate"


def test_template_then_validate(tmp_path: Path) -> None:
    assert runner.invoke(app, ["template", str(tmp_path / "t")]).exit_code == 0
    result = runner.invoke(
        app, ["validate", "--data", str(tmp_path / "t"), "--out", str(tmp_path / "r")]
    )
    assert result.exit_code == 0, result.stdout
    assert (tmp_path / "r" / "data_quality.json").exists()
    assert not (tmp_path / "r" / "valuations.parquet").exists(), "validate must not value bonds"


def test_too_little_data_skips_models_cleanly(tmp_path: Path) -> None:
    """A handful of trades: data checks still run, the models step explains why it stopped."""
    assert runner.invoke(app, ["template", str(tmp_path / "t")]).exit_code == 0
    result = runner.invoke(
        app, ["run", "--data", str(tmp_path / "t"), "--out", str(tmp_path / "o")]
    )
    assert result.exit_code == 0, result.stdout
    assert "Spread models skipped" in result.stdout
    manifest = json.loads((tmp_path / "o" / "run_manifest.json").read_text())
    assert "at least 100" in manifest["models"]["skipped"]


def test_simulate_command(tmp_path: Path) -> None:
    result = runner.invoke(app, ["simulate", str(tmp_path), "--issuers", "10", "--days", "40"])
    assert result.exit_code == 0, result.stdout
    assert {p.name for p in tmp_path.iterdir()} >= {"bonds.csv", "trades.csv", "truth.parquet"}


def test_missing_data_dir_fails_cleanly(tmp_path: Path) -> None:
    result = runner.invoke(app, ["run", "--data", str(tmp_path / "nope"), "--out", str(tmp_path)])
    assert result.exit_code == 1
    assert "not found" in result.stdout
    assert "Traceback" not in result.stdout


def test_run_rejects_negative_seed(tmp_path: Path) -> None:
    assert runner.invoke(app, ["run", "--seed", "-1", "--out", str(tmp_path)]).exit_code != 0
