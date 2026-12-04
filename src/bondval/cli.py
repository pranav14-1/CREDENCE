"""Command-line entry point: ``bondval <command>``."""

from __future__ import annotations

import json
import platform
import time
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import typer

from bondval import __version__
from bondval.config import RunConfig

app = typer.Typer(
    name="bondval",
    help="Illiquid bond valuation with calibrated uncertainty.",
    no_args_is_help=True,
    add_completion=False,
)

_TRACKED_PACKAGES = ("numpy", "scipy", "polars", "lightgbm", "pydantic")


def build_manifest(cfg: RunConfig) -> dict[str, object]:
    """Record everything needed to reproduce a run: code version, libraries, config."""
    return {
        "bondval_version": __version__,
        "python": platform.python_version(),
        "packages": {pkg: version(pkg) for pkg in _TRACKED_PACKAGES},
        "config": cfg.model_dump(mode="json"),
    }


@app.command()
def run(
    seed: Annotated[int, typer.Option(help="Master random seed.")] = 42,
    out: Annotated[Path, typer.Option(help="Output directory.")] = Path("out"),
    data: Annotated[
        Path | None,
        typer.Option(help="Directory with bonds/trades/curve files. Omit to simulate."),
    ] = None,
) -> None:
    """Run the full pipeline end to end and write artifacts to OUT."""
    started = time.perf_counter()
    cfg = RunConfig(seed=seed, output_dir=out, data_dir=data)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = build_manifest(cfg)
    # Pipeline stages are wired in as later phases land (pricing → … → report).
    manifest["stages_completed"] = []
    manifest["elapsed_seconds"] = round(time.perf_counter() - started, 3)

    path = cfg.output_dir / "run_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    typer.echo(f"Run complete in {manifest['elapsed_seconds']}s. Manifest: {path}")


@app.command(name="version")
def show_version() -> None:
    """Print the engine version."""
    typer.echo(__version__)


if __name__ == "__main__":
    app()
