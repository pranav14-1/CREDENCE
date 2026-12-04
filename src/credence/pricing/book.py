"""BondBook: compile many bonds once into arrays, then price them all at once.

Design: everything that depends only on the term sheet (coupon dates, coupon amounts,
reference periods) is computed once here. Pricing calls then do only cheap
array math that depends on settlement date and yield.

Layout is a padded matrix of shape ``(n_bonds, max_coupons)``. Row ``i`` holds bond
``i``'s coupons in date order; unused cells are masked by ``valid``. Trade-off: a
padded matrix wastes some memory on bonds with few coupons, but makes per-bond
cumulative sums exact and branch-free (``cumsum(axis=1)``). A ragged/CSR layout
would be the remedy at much larger scale.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from credence.contracts.schemas import Bond
from credence.pricing.daycount import convention_code, year_fraction
from credence.pricing.schedule import build_schedule

FACE = 100.0
"""All prices and amounts are per 100 of face value (market quoting convention)."""


@dataclass(frozen=True, eq=False)
class BondBook:
    bond_ids: tuple[str, ...]
    frequency: NDArray[np.int64]  # (n,)
    convention: NDArray[np.int64]  # (n,)
    coupon_rate: NDArray[np.float64]  # (n,)
    issue: NDArray[np.datetime64]  # (n,)
    maturity: NDArray[np.datetime64]  # (n,)
    accrual_start: NDArray[np.datetime64]  # (n, k)
    accrual_end: NDArray[np.datetime64]  # (n, k), also the payment date
    ref_start: NDArray[np.datetime64]  # (n, k)
    ref_end: NDArray[np.datetime64]  # (n, k)
    coupon_yf: NDArray[np.float64]  # (n, k) full-period year fraction
    coupon_amount: NDArray[np.float64]  # (n, k) per 100 face; 0 in padding
    valid: NDArray[np.bool_]  # (n, k)

    @property
    def size(self) -> int:
        return len(self.bond_ids)

    def take(self, rows: NDArray[np.intp]) -> BondBook:
        """Sub-book with the given rows, repeats allowed (e.g. one row per trade).

        Pure array indexing, so no schedules are rebuilt.
        """
        return BondBook(
            bond_ids=tuple(self.bond_ids[i] for i in rows),
            **{name: getattr(self, name)[rows] for name in _ARRAY_FIELDS},
        )

    @classmethod
    def from_bonds(cls, bonds: Sequence[Bond]) -> BondBook:
        if not bonds:
            raise ValueError("BondBook needs at least one bond")
        schedules = [build_schedule(b.issue_date, b.maturity_date, b.frequency) for b in bonds]
        n, k = len(bonds), max(len(s) for s in schedules)

        issue = np.array([b.issue_date for b in bonds], dtype="datetime64[D]")
        # Padding cells hold the issue date: a zero-length period that is never "alive".
        pad = np.repeat(issue[:, None], k, axis=1)
        start, end, rstart, rend = (pad.copy() for _ in range(4))
        valid = np.zeros((n, k), dtype=bool)
        for i, s in enumerate(schedules):
            m = len(s)
            start[i, :m] = s.accrual_start
            end[i, :m] = s.accrual_end
            rstart[i, :m] = s.ref_start
            rend[i, :m] = s.ref_end
            valid[i, :m] = True

        freq = np.array([int(b.frequency) for b in bonds], dtype=np.int64)
        conv = np.array([convention_code(b.day_count) for b in bonds], dtype=np.int64)
        rate = np.array([b.coupon_rate for b in bonds], dtype=np.float64)

        coupon_yf = np.where(
            valid, year_fraction(start, end, rstart, rend, conv[:, None], freq[:, None]), 0.0
        )
        return cls(
            bond_ids=tuple(b.bond_id for b in bonds),
            frequency=freq,
            convention=conv,
            coupon_rate=rate,
            issue=issue,
            maturity=np.array([b.maturity_date for b in bonds], dtype="datetime64[D]"),
            accrual_start=start,
            accrual_end=end,
            ref_start=rstart,
            ref_end=rend,
            coupon_yf=coupon_yf,
            coupon_amount=FACE * rate[:, None] * coupon_yf,
            valid=valid,
        )


_ARRAY_FIELDS = tuple(name for name in BondBook.__dataclass_fields__ if name != "bond_ids")
