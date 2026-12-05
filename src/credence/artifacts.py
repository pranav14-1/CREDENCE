"""Run outputs: written atomically, tracked with checksums, never mixed across runs.

Two guarantees an evaluator or downstream system can rely on:

* **No stale files.** Every file a run can produce is registered in ``ARTIFACTS``.
  A run first removes all of them, so ``out/`` never holds a ``valuations.csv`` from
  an earlier run beside a manifest from this one (e.g. after a run whose model step
  was skipped).
* **No half-written files.** Each file is written to a temporary name in the same
  folder and moved into place with ``os.replace``, which is atomic on POSIX and
  Windows. A crash leaves either the complete file or none.

Every file's size and SHA-256 go into ``run_manifest.json``, so any output can be
traced to the exact run, code version and input data that produced it.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

ARTIFACTS: dict[str, str] = {
    "run_manifest.json": "Versions, config, timings, metrics and checksums of every output",
    "report.html": "Self-contained valuation report (open in any browser)",
    "valuations.csv": "One row per bond: price, ranges, evidence, status",
    "valuations.parquet": "Full valuation detail, including the uncertainty breakdown",
    "evaluation.json": "Accuracy and range-calibration metrics vs baselines",
    "predictions.parquet": "Every causal forecast made before each trade",
    "range_backtest.parquet": "Every past range and whether the trade landed inside",
    "model_tuning.csv": "Kalman noise levels tried, with their likelihood",
    "observations.parquet": "Trades converted to credit spreads, with flags",
    "curve_fit.csv": "Daily G-sec curve fit: method and error",
    "data_quality.json": "Rows read / accepted / rejected, top reasons",
    "rejected_rows.csv": "Every rejected input row with its reason",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class ArtifactStore:
    root: Path
    written: dict[str, dict[str, object]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

    def clear(self) -> None:
        """Remove every output a previous run may have left (inputs are never touched)."""
        for name in ARTIFACTS:
            (self.root / name).unlink(missing_ok=True)

    @contextmanager
    def atomic(self, name: str) -> Iterator[Path]:
        """``with store.atomic("x.csv") as tmp: df.write_csv(tmp)``; published on success."""
        if name not in ARTIFACTS:
            raise KeyError(f"unregistered artifact {name!r}: add it to ARTIFACTS")
        final = self.root / name
        tmp = self.root / f".{name}.{os.getpid()}.tmp"
        try:
            yield tmp
            os.replace(tmp, final)
        finally:
            tmp.unlink(missing_ok=True)
        self.written[name] = {"bytes": final.stat().st_size, "sha256": sha256_file(final)}

    def write(self, name: str, writer: Callable[[Path], object]) -> None:
        with self.atomic(name) as tmp:
            writer(tmp)

    def write_text(self, name: str, text: str) -> None:
        self.write(name, lambda p: p.write_text(text, encoding="utf-8"))


def fingerprint_inputs(data_dir: Path) -> dict[str, str]:
    """SHA-256 of each input file, so a manifest names the exact data it came from."""
    return {
        p.name: sha256_file(p)
        for p in sorted(data_dir.iterdir())
        if p.is_file() and p.suffix in {".csv", ".parquet", ".json"} and p.name != "truth.parquet"
    }
