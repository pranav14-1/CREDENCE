"""End-to-end tests through the real CLI entry point."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import polars as pl
import pytest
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
        "Spread models", "Calibrate ranges", "Evaluate & report",
    ]  # fmt: skip
    for f in ("observations.parquet", "curve_fit.csv", "data_quality.json", "rejected_rows.csv",
              "predictions.parquet", "valuations.parquet", "model_tuning.csv",
              "valuations.csv", "range_backtest.parquet", "report.html",
              "evaluation.json"):  # fmt: skip
        assert (tmp_path / f).exists(), f
    m = manifest["models"]["test_metrics"]
    assert m["mae_model"] < m["mae_last_trade"]
    assert "Test accuracy" in result.stdout
    assert "Range check" in result.stdout
    ranges = manifest["ranges"]
    assert ranges["n_valued"] > 0
    assert abs(ranges["online"]["coverage_90"] - 0.9) < 0.06


def test_run_is_reproducible(tmp_path: Path) -> None:
    """Same seed, same inputs, same folder → byte-identical outputs, report included."""
    files = (
        "observations.parquet", "predictions.parquet", "valuations.parquet", "valuations.csv",
        "range_backtest.parquet", "report.html", "evaluation.json",
    )  # fmt: skip
    out = tmp_path / "out"
    first: dict[str, bytes] = {}
    for _ in range(2):
        assert runner.invoke(app, ["run", "--seed", "11", "--out", str(out)]).exit_code == 0
        current = {f: (out / f).read_bytes() for f in files}
        first = first or current
        for f in files:
            assert current[f] == first[f], f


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


@pytest.fixture(scope="module")
def full_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("full")
    assert runner.invoke(app, ["run", "--seed", "5", "--out", str(out)]).exit_code == 0
    return out


def test_manifest_checksums_match_every_output(full_run: Path) -> None:
    manifest = json.loads((full_run / "run_manifest.json").read_text())
    assert manifest["inputs_sha256"]["trades.csv"]
    for name, rec in manifest["artifacts"].items():
        data = (full_run / name).read_bytes()
        assert rec["sha256"] == hashlib.sha256(data).hexdigest(), name
        assert rec["bytes"] == len(data)


def test_a_new_run_never_leaves_old_results_behind(tmp_path: Path) -> None:
    """Regression: a skipped-model run used to leave the previous run's valuations in place."""
    out = tmp_path / "o"
    assert runner.invoke(app, ["run", "--seed", "5", "--out", str(out)]).exit_code == 0
    assert (out / "valuations.csv").exists()
    assert runner.invoke(app, ["template", str(tmp_path / "t")]).exit_code == 0
    rerun = runner.invoke(app, ["run", "--data", str(tmp_path / "t"), "--out", str(out)])
    assert rerun.exit_code == 0
    for stale in ("valuations.csv", "valuations.parquet", "predictions.parquet", "evaluation.json"):
        assert not (out / stale).exists(), stale
    assert "No valuations in this run" in (out / "report.html").read_text()


def _first_bond(run: Path) -> str:
    return str(pl.read_csv(run / "valuations.csv")["bond_id"][0])


def test_price_card(full_run: Path) -> None:
    bond = _first_bond(full_run)
    res = runner.invoke(app, ["price", bond, "--run", str(full_run)])
    assert res.exit_code == 0, res.stdout
    assert "Price" in res.stdout
    assert "90%" in res.stdout
    card = json.loads(runner.invoke(app, ["price", bond, "--run", str(full_run), "--json"]).stdout)
    lo, hi = card["ranges"]["90%"]["price"]
    assert lo < card["clean_price"] < hi
    assert abs(sum(card["uncertainty_share"].values()) - 1) < 1e-9


def test_price_unknown_bond_suggests_close_matches(full_run: Path) -> None:
    res = runner.invoke(app, ["price", _first_bond(full_run)[:-1], "--run", str(full_run)])
    assert res.exit_code == 1
    assert "Did you mean" in res.stdout
    assert "Traceback" not in res.stdout


def test_price_refuses_tampered_results(full_run: Path, tmp_path: Path) -> None:
    copy = tmp_path / "copy"
    shutil.copytree(full_run, copy)
    with (copy / "valuations.csv").open("a") as f:
        f.write("\n")
    res = runner.invoke(app, ["price", "x", "--run", str(copy)])
    assert res.exit_code == 1
    assert "checksum" in res.stdout


def test_price_without_a_run(tmp_path: Path) -> None:
    res = runner.invoke(app, ["price", "X", "--run", str(tmp_path)])
    assert res.exit_code == 1
    assert "credence run" in res.stdout
