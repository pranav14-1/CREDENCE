"""Run configuration. One frozen object, passed explicitly through the pipeline.

No module reads globals or environment variables directly. That is what keeps
runs reproducible: same config and same seed give identical output.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from credence.contracts.enums import Scenario


class RunConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = Field(default=42, ge=0)
    output_dir: Path = Path("out")
    data_dir: Path | None = None
    """Optional directory of real/evaluator data. If None, a synthetic market is generated."""

    scenario: Scenario = Scenario.CREDIT_EVENT
    """Synthetic regime, used only when ``data_dir`` is None."""

    confidence_levels: tuple[float, ...] = (0.80, 0.90, 0.95)
    """Nominal coverage levels for the reported prediction intervals."""

    min_marketable_lot_cr: float = Field(default=5.0, ge=0.0)
    """Trades below this face amount (₹ crore) are flagged non-representative (AMFI waterfall)."""
    max_curve_stale_days: int = Field(default=5, ge=0)
    """Use an earlier day's G-sec curve for at most this many days; never a later one."""

    @field_validator("confidence_levels")
    @classmethod
    def _levels_valid(cls, v: tuple[float, ...]) -> tuple[float, ...]:
        if not v:
            raise ValueError("at least one confidence level is required")
        if any(not 0.0 < lvl < 1.0 for lvl in v):
            raise ValueError("confidence levels must lie strictly in (0, 1)")
        if len(set(v)) != len(v):
            raise ValueError("confidence levels must be unique")
        return tuple(sorted(v))


def make_rng(seed: int, *stream: int) -> np.random.Generator:
    """Build an independent, reproducible random stream.

    Each component draws from its own child stream (e.g. ``make_rng(seed, 1)`` for
    the simulator, ``make_rng(seed, 2)`` for model fitting). Adding random draws in
    one component then never shifts the numbers another component sees.
    """
    return np.random.default_rng(np.random.SeedSequence([seed, *stream]))
