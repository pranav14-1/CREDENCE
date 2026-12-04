"""Write datasets and blank templates in the published format."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from credence.contracts import Bond
from credence.data.mapping import MAPPING_FILE
from credence.data.spec import TABLES


def bonds_frame(bonds: Sequence[Bond]) -> pl.DataFrame:
    rows = [b.model_dump(mode="json") for b in bonds]
    return pl.DataFrame(rows).with_columns(
        pl.col("issue_date").str.to_date(), pl.col("maturity_date").str.to_date()
    )


def write_dataset(
    out_dir: Path, bonds: Sequence[Bond], trades: pl.DataFrame, curve: pl.DataFrame
) -> None:
    """Write the three input tables as CSV: human-readable and Excel-friendly."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bonds_frame(bonds).write_csv(out_dir / "bonds.csv")
    trades.write_csv(out_dir / "trades.csv", float_precision=6)
    curve.write_csv(out_dir / "gsec_curve.csv", float_precision=6)


def write_templates(out_dir: Path) -> list[Path]:
    """Blank CSV templates (header + one example row), a column guide and a sample mapping."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    guide = ["# Input data guide", "", "Put these three files (CSV or Parquet) in one folder.", ""]
    for spec in TABLES:
        path = out_dir / f"{spec.name}.csv"
        example = {c.name: [c.example] for c in spec.columns}
        if spec.name == "gsec_curve":
            # A curve needs several tenors per date to be usable, so give a full example.
            tenors = ["0.5", "1", "2", "3", "5", "10", "30"]
            example = {
                "obs_date": ["2026-11-20"] * len(tenors),
                "tenor_years": tenors,
                "yield_rate": [
                    "0.0610",
                    "0.0625",
                    "0.0640",
                    "0.0652",
                    "0.0668",
                    "0.0682",
                    "0.0710",
                ],
            }
        pl.DataFrame(example).write_csv(path)
        written.append(path)
        guide += [
            f"## {spec.name}.csv",
            "",
            spec.description,
            "",
            "| column | required | meaning |",
            "|---|---|---|",
        ]
        guide += [
            f"| `{c.name}` | {'yes' if c.required else 'no'} | {c.description} |"
            for c in spec.columns
        ]
        guide.append("")
    guide += [
        "## Conventions",
        "",
        "- Rates are decimals (8.25% = `0.0825`). Percent files: set `rates_in_percent` in "
        f"`{MAPPING_FILE}`.",
        "- Dates are `YYYY-MM-DD` unless `date_format` is set in the mapping.",
        "- Prices are clean prices per 100 face value.",
        "- Ratings: AAA, AA+, AA, AA-, A+, A, A-, BBB+, BBB, BBB-, BB, B, C, D.",
        "",
        f"## Optional `{MAPPING_FILE}`",
        "",
        f"See `{MAPPING_FILE}.example`. Rename it to `{MAPPING_FILE}` to use it.",
        "",
    ]
    (out_dir / "DATA_GUIDE.md").write_text("\n".join(guide))
    mapping_example: dict[str, object] = {
        "columns": {"bonds": {"ISIN": "bond_id"}, "trades": {"ISIN": "bond_id"}},
        "rates_in_percent": False,
        "date_format": None,
        "curve_compounding": 2,
    }
    (out_dir / f"{MAPPING_FILE}.example").write_text(json.dumps(mapping_example, indent=2) + "\n")
    written += [out_dir / "DATA_GUIDE.md", out_dir / f"{MAPPING_FILE}.example"]
    return written
