"""Configuration and reproducibility primitives."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from credence.config import RunConfig, make_rng


def test_defaults() -> None:
    cfg = RunConfig()
    assert cfg.seed == 42
    assert cfg.confidence_levels == (0.80, 0.90, 0.95)


def test_levels_are_sorted() -> None:
    assert RunConfig(confidence_levels=(0.95, 0.8)).confidence_levels == (0.8, 0.95)


@pytest.mark.parametrize("levels", [(), (0.0,), (1.0,), (1.5,), (0.9, 0.9)])
def test_rejects_bad_levels(levels: tuple[float, ...]) -> None:
    with pytest.raises(ValidationError):
        RunConfig(confidence_levels=levels)


def test_rejects_negative_seed() -> None:
    with pytest.raises(ValidationError):
        RunConfig(seed=-1)


def test_rng_is_deterministic() -> None:
    a = make_rng(7, 1).standard_normal(1000)
    b = make_rng(7, 1).standard_normal(1000)
    np.testing.assert_array_equal(a, b)


def test_rng_streams_are_independent() -> None:
    """Different stream ids must give different numbers, so components don't share randomness."""
    a = make_rng(7, 1).standard_normal(1000)
    b = make_rng(7, 2).standard_normal(1000)
    assert not np.allclose(a, b)
