"""Data-quality report: what was read, what was accepted and why rows were rejected.

Quarantine pattern: invalid rows are set aside with a reason instead of failing the
run. One bad row in 20,000 should never block a valuation run, and every rejection
stays visible and auditable.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl


@dataclass(frozen=True, slots=True)
class Rejection:
    table: str
    row: int
    """1-based row number in the source file (excluding the header)."""
    reason: str


@dataclass
class QualityReport:
    read: Counter[str] = field(default_factory=Counter)
    rejections: list[Rejection] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def reject(self, table: str, row: int, reason: str) -> None:
        self.rejections.append(Rejection(table, row, reason))

    def rejected(self, table: str) -> int:
        return sum(1 for r in self.rejections if r.table == table)

    def accepted(self, table: str) -> int:
        return self.read[table] - self.rejected(table)

    def summary(self) -> dict[str, object]:
        reasons = Counter((r.table, _short(r.reason)) for r in self.rejections)
        return {
            "tables": {
                t: {"read": n, "accepted": self.accepted(t), "rejected": self.rejected(t)}
                for t, n in self.read.items()
            },
            "top_rejection_reasons": [
                {"table": t, "reason": reason, "count": c}
                for (t, reason), c in reasons.most_common(10)
            ],
            "warnings": self.warnings,
        }

    def write(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "data_quality.json").write_text(json.dumps(self.summary(), indent=2) + "\n")
        self.rejections_frame().write_csv(out_dir / "rejected_rows.csv")

    def rejections_frame(self) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "table": [r.table for r in self.rejections],
                "row": [r.row for r in self.rejections],
                "reason": [r.reason for r in self.rejections],
            },
            schema={"table": pl.String, "row": pl.Int64, "reason": pl.String},
        )


def _short(reason: str, limit: int = 90) -> str:
    return reason if len(reason) <= limit else reason[: limit - 1] + "…"
