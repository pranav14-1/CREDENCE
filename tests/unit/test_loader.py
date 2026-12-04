"""Data loading: published format, company formats via mapping.json, quarantine."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from credence.data import load_dataset, write_templates
from credence.errors import ContractViolation

BONDS_CSV = """bond_id,issuer_id,sector,rating,issue_date,maturity_date,coupon_rate,issue_size_cr
B1,I1,NBFC,AA,2024-01-15,2029-01-15,0.085,500
B2,I2,PSU,AAA,2023-06-01,2028-06-01,0.0745,1000
"""
TRADES_CSV = """bond_id,trade_date,clean_price,notional_cr
B1,2025-03-03,99.5,10
B2,2025-03-03,100.2,25
"""
CURVE_CSV = "obs_date,tenor_years,yield_rate\n" + "".join(
    f"2025-03-03,{t},{0.064 + 0.001 * t:.4f}\n" for t in (0.5, 1, 2, 3, 5, 7, 10)
)


def _write(
    d: Path, bonds: str = BONDS_CSV, trades: str = TRADES_CSV, curve: str = CURVE_CSV
) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "bonds.csv").write_text(bonds)
    (d / "trades.csv").write_text(trades)
    (d / "gsec_curve.csv").write_text(curve)
    return d


def test_clean_dataset_loads(tmp_path: Path) -> None:
    ds, report = load_dataset(_write(tmp_path))
    assert [b.bond_id for b in ds.bonds] == ["B1", "B2"]
    assert ds.trades.height == 2
    assert ds.trades["trade_date"].dtype == pl.Date
    assert ds.trades["source_row"].to_list() == [1, 2]
    assert not report.rejections


def test_company_format_via_mapping(tmp_path: Path) -> None:
    """Different column names, percent rates and DD-MM-YYYY dates, adapted by mapping.json."""
    bonds = (
        "ISIN,issuer_id,sector,rating,issue_date,maturity_date,Coupon (%),issue_size_cr,Notes\n"
        "B1,I1,NBFC,AA,15-01-2024,15-01-2029,8.5,500,hello\n"
    )
    trades = "ISIN,trade_date,clean_price,notional_cr\nB1,03-03-2025,99.5,10\n"
    curve = "obs_date,tenor_years,yield_rate\n" + "".join(
        f"03-03-2025,{t},{6.4 + 0.1 * t:.2f}\n" for t in (0.5, 1, 2, 3, 5, 7, 10)
    )
    d = _write(tmp_path, bonds, trades, curve)
    (d / "mapping.json").write_text(
        json.dumps(
            {
                "columns": {
                    "bonds": {"ISIN": "bond_id", "Coupon (%)": "coupon_rate"},
                    "trades": {"ISIN": "bond_id"},
                },
                "rates_in_percent": True,
                "date_format": "%d-%m-%Y",
            }
        )
    )
    ds, report = load_dataset(d)
    assert ds.bonds[0].coupon_rate == pytest.approx(0.085)
    assert ds.bonds[0].issue_date == date(2024, 1, 15)
    assert ds.curve["yield_rate"].max() == pytest.approx(0.074)
    assert any("Notes" in w for w in report.warnings)


def test_percent_rates_without_mapping_give_actionable_error(tmp_path: Path) -> None:
    d = _write(tmp_path, bonds=BONDS_CSV.replace("0.085", "8.5").replace("0.0745", "7.45"))
    with pytest.raises(ContractViolation, match="rates_in_percent"):
        load_dataset(d)


def test_missing_column_names_the_fix(tmp_path: Path) -> None:
    d = _write(tmp_path, bonds=BONDS_CSV.replace("issue_size_cr", "size"))
    with pytest.raises(ContractViolation, match=r"issue_size_cr.*mapping\.json"):
        load_dataset(d)


def test_missing_file(tmp_path: Path) -> None:
    d = _write(tmp_path)
    (d / "trades.csv").unlink()
    with pytest.raises(ContractViolation, match=r"missing trades\.csv"):
        load_dataset(d)


def test_bad_rows_are_quarantined_not_fatal(tmp_path: Path) -> None:
    bonds = BONDS_CSV + "B3,I3,NBFC,AAAA,2024-01-01,2029-01-01,0.08,100\n"  # bad rating
    bonds += "B1,I1,NBFC,AA,2024-01-15,2029-01-15,0.085,500\n"  # duplicate id
    trades = TRADES_CSV + (
        "NOPE,2025-03-03,99,5\n"  # unknown bond
        "B1,2023-01-01,99,5\n"  # before issue
        "B2,2025-03-03,abc,5\n"  # unparsable price
    )
    ds, report = load_dataset(_write(tmp_path, bonds, trades))
    assert len(ds.bonds) == 2
    assert ds.trades.height == 2
    reasons = {(r.table, r.row): r.reason for r in report.rejections}
    assert "rating" in reasons[("bonds", 3)]
    assert "duplicate" in reasons[("bonds", 4)]
    assert "not found" in reasons[("trades", 3)]
    assert "outside the bond's life" in reasons[("trades", 4)]
    assert "clean_price" in reasons[("trades", 5)]


def test_parquet_input(tmp_path: Path) -> None:
    d = _write(tmp_path)
    pl.read_csv(d / "gsec_curve.csv").write_parquet(d / "gsec_curve.parquet")
    (d / "gsec_curve.csv").unlink()
    ds, _ = load_dataset(d)
    assert ds.curve.height == 7


def test_all_bonds_invalid_is_fatal(tmp_path: Path) -> None:
    d = _write(tmp_path, bonds=BONDS_CSV.replace("AA,", "ZZ,").replace("AAA,", "ZZ,"))
    with pytest.raises(ContractViolation, match="no valid rows"):
        load_dataset(d)


def test_templates_are_loadable(tmp_path: Path) -> None:
    """The example rows in the templates must themselves pass validation."""
    write_templates(tmp_path)
    ds, report = load_dataset(tmp_path)
    assert len(ds.bonds) == 1
    assert ds.trades.height == 1
    assert ds.curve.height == 7
    assert not report.rejections
    assert (tmp_path / "DATA_GUIDE.md").exists()


def test_synthetic_roundtrip_is_lossless(small_market_dir: Path, small_market) -> None:  # type: ignore[no-untyped-def]
    """The simulator writes the published format; loading it back changes nothing."""
    ds, report = load_dataset(small_market_dir)
    assert not report.rejections
    assert ds.bonds == small_market.bonds
    assert (
        ds.trades.drop("source_row")
        .sort("trade_date", "bond_id", "clean_price")
        .equals(small_market.trades.sort("trade_date", "bond_id", "clean_price"))
    )
