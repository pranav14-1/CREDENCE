"""Load a dataset directory (CSV or Parquet), validate every row and quarantine bad ones.

Synthetic and real data take the same path: the simulator writes files in this
format and the pipeline always reads them back through ``load_dataset``. So every
synthetic run also exercises the real-data path.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from statistics import median
from typing import Any

import polars as pl
from pydantic import BaseModel, ValidationError

from credence.contracts import Bond, CurvePoint, Trade
from credence.data.mapping import DataMapping
from credence.data.quality import QualityReport
from credence.data.spec import BONDS, CURVE, TRADES, TableSpec
from credence.errors import ContractViolation

SUFFIXES = (".csv", ".parquet")
_ROW_ERROR = "__row_error__"  # set by _prepare when a value can't be converted


@dataclass(frozen=True)
class Dataset:
    bonds: tuple[Bond, ...]
    trades: pl.DataFrame
    """Columns: bond_id, trade_date, clean_price, notional_cr, source_row. Sorted by date.

    ``source_row`` is the 1-based row in the input file, so later rejections point at
    the line the user can actually fix."""
    curve: pl.DataFrame
    """Columns: obs_date, tenor_years, yield_rate. Sorted by date, tenor."""
    mapping: DataMapping
    source: Path


def find_table_file(data_dir: Path, table: str) -> Path:
    found = [data_dir / f"{table}{s}" for s in SUFFIXES if (data_dir / f"{table}{s}").exists()]
    if not found:
        raise ContractViolation(
            f"missing {table}.csv (or {table}.parquet) in {data_dir}. "
            f"Run `credence template <dir>` to see the expected files."
        )
    if len(found) > 1:
        raise ContractViolation(f"both {table}.csv and {table}.parquet exist in {data_dir}")
    return found[0]


def _read(path: Path) -> pl.DataFrame:
    if path.suffix == ".csv":
        # Read everything as text; each field is parsed and validated per row below,
        # so a malformed value rejects one row instead of crashing the reader.
        return pl.read_csv(path, infer_schema=False)
    return pl.read_parquet(path)


def _to_float(v: Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _prepare(
    spec: TableSpec, df: pl.DataFrame, mapping: DataMapping, report: QualityReport
) -> list[dict[str, Any]]:
    """Rename columns, check required ones exist, convert units and dates."""
    df = df.rename({k: v for k, v in mapping.columns.get(spec.name, {}).items() if k in df.columns})
    missing = [c for c in spec.required if c not in df.columns]
    if missing:
        raise ContractViolation(
            f"{spec.name}: missing required column(s) {missing}. Found {df.columns}. "
            f"Rename them, or map them in mapping.json under columns.{spec.name}."
        )
    extra = [c for c in df.columns if c not in spec.names]
    if extra:
        report.warnings.append(f"{spec.name}: ignored unknown column(s) {extra}")
    df = df.select([c for c in spec.names if c in df.columns])

    rate_cols = [c.name for c in spec.columns if c.is_rate and c.name in df.columns]
    if not mapping.rates_in_percent:
        for col in rate_cols:
            values = [f for v in df[col].to_list() if (f := _to_float(v)) is not None]
            if values and median(abs(v) for v in values) > 1.0:
                raise ContractViolation(
                    f"{spec.name}.{col} looks like percent (median {median(values):g}). "
                    f'Set "rates_in_percent": true in mapping.json, or use decimals (0.0825).'
                )

    date_cols = {c.name for c in spec.columns if c.is_date}
    rows: list[dict[str, Any]] = []
    for raw in df.to_dicts():
        row: dict[str, Any] = {}
        for k, v in raw.items():
            if v is None or (isinstance(v, str) and not v.strip()):
                continue  # absent → schema default applies, or "field required" if required
            if k in rate_cols and mapping.rates_in_percent:
                f = _to_float(v)
                v = f / 100.0 if f is not None else v
            elif k in date_cols and mapping.date_format and isinstance(v, str):
                try:
                    v = datetime.strptime(v.strip(), mapping.date_format).date()
                except ValueError:
                    row[_ROW_ERROR] = (
                        f"{k}: {v!r} is not a valid date in format {mapping.date_format}"
                    )
            row[k] = v
        rows.append(row)
    return rows


def _validate[M: BaseModel](
    table: str,
    rows: Iterable[dict[str, Any]],
    model: type[M],
    report: QualityReport,
    check: Callable[[M], str | None] | None = None,
) -> list[tuple[int, M]]:
    """Validate rows one by one; quarantine failures with a readable reason.

    Returns (1-based source row, validated object) pairs.
    """
    out: list[tuple[int, M]] = []
    for i, row in enumerate(rows, start=1):
        report.read[table] += 1
        if (problem := row.get(_ROW_ERROR)) is not None:
            report.reject(table, i, problem)
            continue
        try:
            obj = model.model_validate(row)
        except ValidationError as e:
            err = e.errors()[0]
            loc = ".".join(str(p) for p in err["loc"]) or "row"
            report.reject(table, i, f"{loc}: {err['msg']}")
            continue
        if check is not None and (problem := check(obj)) is not None:
            report.reject(table, i, problem)
            continue
        out.append((i, obj))
    return out


def load_dataset(data_dir: Path) -> tuple[Dataset, QualityReport]:
    if not data_dir.is_dir():
        raise ContractViolation(f"data directory not found: {data_dir}")
    mapping = DataMapping.load(data_dir)
    report = QualityReport()

    def rows(spec: TableSpec) -> list[dict[str, Any]]:
        return _prepare(spec, _read(find_table_file(data_dir, spec.name)), mapping, report)

    seen_bonds: set[str] = set()

    def bond_check(b: Bond) -> str | None:
        if b.bond_id in seen_bonds:
            return "bond_id: duplicate (first occurrence kept)"
        seen_bonds.add(b.bond_id)
        return None

    bonds = [b for _, b in _validate("bonds", rows(BONDS), Bond, report, bond_check)]
    if not bonds:
        raise ContractViolation("bonds: no valid rows. See rejected_rows.csv.")
    by_id = {b.bond_id: b for b in bonds}

    def trade_check(t: Trade) -> str | None:
        b = by_id.get(t.bond_id)
        if b is None:
            return "bond_id: not found in bonds (or that bond row was rejected)"
        if not b.issue_date <= t.trade_date < b.maturity_date:
            return "trade_date: outside the bond's life [issue, maturity)"
        return None

    trades = _validate("trades", rows(TRADES), Trade, report, trade_check)

    seen_points: set[tuple[date, float]] = set()

    def curve_check(p: CurvePoint) -> str | None:
        key = (p.obs_date, p.tenor_years)
        if key in seen_points:
            return "obs_date/tenor_years: duplicate point (first occurrence kept)"
        seen_points.add(key)
        return None

    curve = [p for _, p in _validate("gsec_curve", rows(CURVE), CurvePoint, report, curve_check)]
    if not curve:
        raise ContractViolation("gsec_curve: no valid rows. See rejected_rows.csv.")

    for table in ("bonds", "trades", "gsec_curve"):
        if report.read[table] and report.rejected(table) / report.read[table] > 0.2:
            report.warnings.append(
                f"{table}: {report.rejected(table)} of {report.read[table]} rows rejected (>20%)"
            )

    trades_df = pl.DataFrame(
        [t.model_dump() | {"source_row": i} for i, t in trades],
        schema={
            "bond_id": pl.String,
            "trade_date": pl.Date,
            "clean_price": pl.Float64,
            "notional_cr": pl.Float64,
            "source_row": pl.Int64,
        },
    ).sort("trade_date", "bond_id", "source_row")
    curve_df = pl.DataFrame(
        [p.model_dump() for p in curve],
        schema={"obs_date": pl.Date, "tenor_years": pl.Float64, "yield_rate": pl.Float64},
    ).sort("obs_date", "tenor_years")
    return (
        Dataset(tuple(bonds), trades_df, curve_df, mapping, data_dir),
        report,
    )
