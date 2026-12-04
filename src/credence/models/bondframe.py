"""Static bond attributes as aligned arrays, plus business-day helpers.

Models index bonds by position (0..n-1), so per-bond state lives in plain arrays.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from credence.contracts import Bond

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
DateArray = NDArray[np.datetime64]

_EPOCH = np.datetime64("2000-01-03", "D")  # a Monday


def busday(d: DateArray | np.datetime64) -> IntArray:
    """Business-day ordinal: consecutive trading days differ by exactly 1.

    Uncertainty grows per *trading* day, so a weekend adds no staleness.
    """
    result: IntArray = np.busday_count(_EPOCH, np.asarray(d, dtype="datetime64[D]")).astype(
        np.int64
    )
    return result


@dataclass(frozen=True)
class BondFrame:
    ids: tuple[str, ...]
    index: dict[str, int]
    issuer: tuple[str, ...]
    sector: tuple[str, ...]
    notch: IntArray
    issue: DateArray
    maturity: DateArray
    log_size: FloatArray
    frequency: FloatArray

    @property
    def n(self) -> int:
        return len(self.ids)

    @classmethod
    def from_bonds(cls, bonds: Sequence[Bond]) -> BondFrame:
        return cls(
            ids=tuple(b.bond_id for b in bonds),
            index={b.bond_id: i for i, b in enumerate(bonds)},
            issuer=tuple(b.issuer_id for b in bonds),
            sector=tuple(b.sector for b in bonds),
            notch=np.array([b.rating.notch for b in bonds], dtype=np.int64),
            issue=np.array([b.issue_date for b in bonds], dtype="datetime64[D]"),
            maturity=np.array([b.maturity_date for b in bonds], dtype="datetime64[D]"),
            log_size=np.log(np.array([b.issue_size_cr for b in bonds], dtype=np.float64)),
            frequency=np.array([float(int(b.frequency)) for b in bonds]),
        )

    def tenor(self, rows: IntArray, on: DateArray) -> FloatArray:
        """Remaining years to maturity (ACT/365) for bonds ``rows`` on dates ``on``."""
        result: FloatArray = (self.maturity[rows] - on).astype(np.int64) / 365.0
        return result

    def age(self, rows: IntArray, on: DateArray) -> FloatArray:
        result: FloatArray = np.maximum((on - self.issue[rows]).astype(np.int64), 0) / 365.0
        return result
