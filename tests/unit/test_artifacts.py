"""Run outputs are atomic, checksummed and never mixed across runs."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from credence.artifacts import ArtifactStore, fingerprint_inputs


def test_clear_removes_only_registered_outputs(tmp_path: Path) -> None:
    (tmp_path / "valuations.csv").write_text("old run")
    (tmp_path / "trades.csv").write_text("user input")  # not an artifact: must survive
    ArtifactStore(tmp_path).clear()
    assert not (tmp_path / "valuations.csv").exists()
    assert (tmp_path / "trades.csv").read_text() == "user input"


def test_failed_write_leaves_previous_file_and_no_temp(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    store.write_text("valuations.csv", "complete")

    def crash(p: Path) -> None:
        p.write_text("half writ")
        raise RuntimeError("disk full")

    with pytest.raises(RuntimeError):
        store.write("valuations.csv", crash)
    assert (tmp_path / "valuations.csv").read_text() == "complete"
    assert not list(tmp_path.glob(".*.tmp"))


def test_checksums_are_recorded(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    store.write_text("evaluation.json", "{}\n")
    rec = store.written["evaluation.json"]
    assert rec == {"bytes": 3, "sha256": hashlib.sha256(b"{}\n").hexdigest()}


def test_unregistered_artifact_is_refused(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match="unregistered"):
        ArtifactStore(tmp_path).write_text("surprise.txt", "x")


def test_input_fingerprint_skips_evaluation_only_truth(tmp_path: Path) -> None:
    (tmp_path / "bonds.csv").write_text("a")
    (tmp_path / "truth.parquet").write_bytes(b"secret")
    assert set(fingerprint_inputs(tmp_path)) == {"bonds.csv"}
