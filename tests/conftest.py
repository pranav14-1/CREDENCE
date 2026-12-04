"""Shared test fixtures and Hypothesis profiles."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import pytest
from hypothesis import HealthCheck, settings

from credence.contracts import Bond, DayCount, Frequency, Rating
from credence.market_sim import SimConfig, SyntheticMarket, simulate

# "ci" runs more examples; "dev" stays fast for local iteration.
settings.register_profile("dev", max_examples=100, deadline=None)
settings.register_profile(
    "ci", max_examples=500, deadline=None, suppress_health_check=[HealthCheck.too_slow]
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
