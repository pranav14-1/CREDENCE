"""Optional ``mapping.json``: adapt a company's own file layout without code changes."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from credence.errors import ContractViolation

MAPPING_FILE = "mapping.json"


class DataMapping(BaseModel):
    """How to read a dataset whose format differs from ours.

    Example::

        {
          "columns": {"bonds": {"ISIN": "bond_id", "Coupon (%)": "coupon_rate"}},
          "rates_in_percent": true,
          "date_format": "%d-%m-%Y",
          "curve_compounding": 2
        }
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    columns: dict[str, dict[str, str]] = Field(default_factory=dict)
    """Per table: {their column name: our column name}."""
    rates_in_percent: bool = False
    """True if coupon and yield columns are written as 8.25 rather than 0.0825."""
    date_format: str | None = None
    """``strptime`` format for date columns, e.g. ``%d-%m-%Y``. Default: ISO (YYYY-MM-DD)."""
    curve_compounding: int = Field(default=2, ge=1, le=12)
    """Compounding of the G-sec yields. Indian G-sec yields are semiannual (2)."""

    @classmethod
    def load(cls, data_dir: Path) -> DataMapping:
        path = data_dir / MAPPING_FILE
        if not path.exists():
            return cls()
        try:
            return cls.model_validate(json.loads(path.read_text()))
        except (json.JSONDecodeError, ValidationError) as e:
            raise ContractViolation(f"invalid {path}: {e}") from e
