"""Day-count conventions against hand-computed values."""

from __future__ import annotations

import numpy as np
import pytest

from credence.contracts import DayCount
from credence.pricing.daycount import convention_code, thirty_360, year_fraction, ymd


def _d(s: str) -> np.ndarray:
    return np.array([s], dtype="datetime64[D]")


def _yf(
    start: str, end: str, dc: DayCount, ref: tuple[str, str] | None = None, f: int = 1
) -> float:
    rs, re_ = ref or (start, end)
    out = year_fraction(
        _d(start),
        _d(end),
        _d(rs),
        _d(re_),
        np.array([convention_code(dc)]),
        np.array([f]),
    )
    return float(out[0])


def test_ymd_roundtrip() -> None:
    y, m, d = ymd(np.array(["2024-02-29", "1999-12-31"], dtype="datetime64[D]"))
    assert y.tolist() == [2024, 1999]
    assert m.tolist() == [2, 12]
    assert d.tolist() == [29, 31]


@pytest.mark.parametrize(
    ("start", "end", "dc", "expected"),
    [
        ("2024-01-01", "2025-01-01", DayCount.ACT_365F, 366 / 365),  # leap year
        ("2025-01-01", "2026-01-01", DayCount.ACT_365F, 1.0),
        ("2025-01-01", "2025-07-01", DayCount.ACT_360, 181 / 360),
        ("2025-01-31", "2025-03-31", DayCount.THIRTY_360, 60 / 360),  # 31→30 on both ends
        ("2025-01-30", "2025-03-31", DayCount.THIRTY_360, 60 / 360),  # start 30 ⇒ end 31→30
        ("2025-01-29", "2025-03-31", DayCount.THIRTY_360, 62 / 360),  # start 29 ⇒ end stays 31
        ("2025-02-28", "2025-03-31", DayCount.THIRTY_360, 33 / 360),  # Feb not adjusted
    ],
)
def test_known_values(start: str, end: str, dc: DayCount, expected: float) -> None:
    assert _yf(start, end, dc) == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize("f", [1, 2, 4, 12])
def test_icma_regular_period_is_exactly_one_over_frequency(f: int) -> None:
    """ICMA's defining property: any full regular period counts as 1/f years."""
    months = 12 // f
    start = np.datetime64("2024-01", "M")
    end = start + np.timedelta64(months, "M")
    s, e = str(start.astype("datetime64[D]")), str(end.astype("datetime64[D]"))
    assert _yf(s, e, DayCount.ACT_ACT_ICMA, ref=(s, e), f=f) == pytest.approx(1 / f, abs=1e-15)


def test_icma_partial_period() -> None:
    # 91 of 182 days in a semiannual period → half of 0.5 years.
    yf = _yf(
        "2025-01-01", "2025-04-02", DayCount.ACT_ACT_ICMA, ref=("2025-01-01", "2025-07-02"), f=2
    )
    assert yf == pytest.approx(91 / (2 * 182))


def test_vectorized_matches_elementwise() -> None:
    starts = np.array(["2024-01-31", "2024-02-29", "2023-12-31"], dtype="datetime64[D]")
    ends = np.array(["2024-07-31", "2025-02-28", "2024-03-31"], dtype="datetime64[D]")
    batch = thirty_360(starts, ends)
    single = [float(thirty_360(starts[i : i + 1], ends[i : i + 1])[0]) for i in range(3)]
    np.testing.assert_array_equal(batch, single)
