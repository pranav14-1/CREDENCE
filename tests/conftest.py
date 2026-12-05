"""Shared test fixtures and Hypothesis profiles."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import polars as pl
import pytest
from hypothesis import HealthCheck, settings

from credence.contracts import Bond, DayCount, Frequency, Rating
from credence.curve import CurveSet
from credence.data import load_dataset
from credence.market_sim import SimConfig, SyntheticMarket, simulate
from credence.models import BondFrame, ModelRun, run_models
from credence.observations import build_observations
from credence.pricing import BondBook

World = tuple[pl.DataFrame, BondFrame, BondBook, CurveSet]

# "ci" runs more examples; "dev" stays fast for local iteration.
settings.register_profile("dev", max_examples=100, deadline=None)
# "dev" explores new random cases on every run; "ci" (CI and the container) is derandomized,
# so the same commit always gives the same test result for anyone who re-runs it.
settings.register_profile(
    "ci",
    max_examples=500,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))


@pytest.fixture
def sample_bond() -> Bond:
    """A plain 5-year, 8.5% annual-coupon AA-rated NBFC bond."""
    return Bond(
        bond_id="INE000A01001",
        issuer_id="NBFC-001",
        sector="NBFC",
        rating=Rating.AA,
        issue_date=date(2024, 3, 15),
        maturity_date=date(2029, 3, 15),
        coupon_rate=0.085,
        frequency=Frequency.ANNUAL,
        day_count=DayCount.ACT_ACT_ICMA,
        issue_size_cr=500.0,
    )


@pytest.fixture(scope="session")
def small_market() -> SyntheticMarket:
    """A small but complete synthetic market (credit event), shared across tests."""
    return simulate(SimConfig(seed=7, n_issuers=60, n_days=160))


@pytest.fixture(scope="session")
def small_market_dir(
    small_market: SyntheticMarket, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    d = tmp_path_factory.mktemp("market")
    small_market.write(d)
    return d


@pytest.fixture(scope="session")
def world(small_market_dir: Path) -> World:
    """The small market, loaded and turned into observed spreads (shared by model tests)."""
    ds, rep = load_dataset(small_market_dir)
    curves = CurveSet.fit(ds.curve)
    book = BondBook.from_bonds(ds.bonds)
    obs = build_observations(ds.bonds, book, ds.trades, curves, rep)
    return obs, BondFrame.from_bonds(ds.bonds), book, curves


@pytest.fixture(scope="session")
def model_run(world: World) -> ModelRun:
    obs, bf, book, curves = world
    return run_models(obs, bf, book, curves)
