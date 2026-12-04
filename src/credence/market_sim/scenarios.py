"""Market regimes for out-of-sample and stress testing.

Each scenario runs calm until the shock day (60% through the horizon by default),
then applies its effects from that day onward.
"""

from __future__ import annotations

from dataclasses import dataclass

from credence.contracts.enums import Scenario


@dataclass(frozen=True, slots=True)
class Effects:
    curve_level_jump: float = 0.0
    market_spread_jump_bps: float = 0.0
    stressed_sectors: tuple[str, ...] = ()
    """Empty means the liquidity/noise effects apply market-wide."""
    sector_jump_bps: float = 0.0
    sector_vol_mult: float = 1.0
    downgrade_prob: float = 0.0
    liquidity_mult: float = 1.0
    noise_mult: float = 1.0
    liquidity_premium_jump_bps: float = 0.0


EFFECTS: dict[Scenario, Effects] = {
    Scenario.CALM: Effects(),
    Scenario.RATE_SHOCK: Effects(
        curve_level_jump=0.02, market_spread_jump_bps=25.0, noise_mult=1.5
    ),
    Scenario.CREDIT_EVENT: Effects(
        stressed_sectors=("NBFC", "HFC"),
        sector_jump_bps=200.0,
        sector_vol_mult=3.0,
        downgrade_prob=0.4,
        liquidity_mult=0.3,
        noise_mult=1.5,
    ),
    Scenario.LIQUIDITY_DROUGHT: Effects(
        liquidity_mult=0.25, noise_mult=2.0, liquidity_premium_jump_bps=30.0
    ),
}
