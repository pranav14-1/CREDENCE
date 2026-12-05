"""Command-line interface: ``credence <command>``.

credence run       full pipeline (synthetic market, or --data DIR for real data)
credence simulate  write a synthetic dataset in the published format
credence template  write blank input templates and a column guide
credence validate  check a dataset and explain every problem, without valuing
credence price     one bond's valuation card from the latest run
credence version   print the version
"""

from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict
from difflib import get_close_matches
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Any

import polars as pl
import typer
from rich.console import Console
from rich.table import Table

from credence import __version__
from credence.artifacts import sha256_file
from credence.config import RunConfig
from credence.contracts.enums import Scenario
from credence.data import write_templates
from credence.errors import CredenceError
from credence.market_sim import SimConfig, simulate
from credence.pipeline import PipelineResult, StageLog, StageRecord, manifest_text, run_pipeline
from credence.uncertainty.ranges import level_tag

app = typer.Typer(
    name="credence",
    help="CREDENCE: illiquid bond valuation with calibrated uncertainty.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
console = Console(highlight=False)

_TRACKED_PACKAGES = ("numpy", "scipy", "polars", "lightgbm", "pydantic")

SeedOpt = Annotated[int, typer.Option(min=0, help="Master random seed.")]
ScenarioOpt = Annotated[Scenario, typer.Option(help="Synthetic market regime.")]


def build_manifest(cfg: RunConfig) -> dict[str, object]:
    """Everything needed to reproduce a run: code version, libraries, config."""
    return {
        "credence_version": __version__,
        "python": platform.python_version(),
        "packages": {pkg: version(pkg) for pkg in _TRACKED_PACKAGES},
        "config": cfg.model_dump(mode="json"),
    }


def _print_stage(rec: StageRecord) -> None:
    console.print(f" [green]✔[/] {rec.name:<18} [cyan]{rec.seconds:5.2f}s[/]  [dim]{rec.detail}[/]")


def _fail(err: Exception) -> typer.Exit:
    console.print(f"[bold red]✘ {type(err).__name__}:[/] {err}")
    return typer.Exit(code=1)


def _quality_table(result: PipelineResult) -> Table:
    q = result.quality
    table = Table(title="Data quality", title_justify="left", box=None, pad_edge=False)
    for col in ("table", "read", "accepted", "rejected"):
        table.add_column(col, justify="left" if col == "table" else "right")
    for name, n in q.read.items():
        rej = q.rejected(name)
        table.add_row(name, f"{n:,}", f"{q.accepted(name):,}", f"[red]{rej:,}[/]" if rej else "0")
    return table


def _print_quality_details(result: PipelineResult) -> None:
    summary = result.quality.summary()
    reasons = summary["top_rejection_reasons"]
    assert isinstance(reasons, list)
    for r in reasons[:5]:
        console.print(f"   [red]•[/] {r['table']}: {r['reason']} ×{r['count']}")
    for w in result.quality.warnings:
        console.print(f"   [yellow]![/] {w}")


def _print_models(result: PipelineResult) -> None:
    if result.models_skipped:
        console.print(f"   [yellow]![/] Spread models skipped: {result.models_skipped}")
        return
    if result.models is None or not result.models.metrics:
        return
    m = result.models.metrics
    table = Table(
        title=f"Test accuracy · {int(m['n_test']):,} unseen trades",
        title_justify="left",
        box=None,
        pad_edge=False,
    )
    table.add_column("method")
    table.add_column("avg error", justify="right")
    table.add_column("vs CREDENCE", justify="right")
    best = m["mae_model"]
    for name, key in (("CREDENCE", "mae_model"), ("Last trade carried forward", "mae_last_trade"),
                      ("Similar bonds only (matrix)", "mae_peer")):  # fmt: skip
        diff = "" if key == "mae_model" else f"{m[key] / best - 1:+.0%} worse"
        style = "bold green" if key == "mae_model" else ""
        table.add_row(f"[{style}]{name}[/]" if style else name, f"{m[key]:.1f} bp", diff)
    console.print(table)
    v = result.models.valuations
    counts = dict(v.group_by("evidence").len().iter_rows())
    console.print(
        "   Evidence behind today's values: "
        + " · ".join(f"{k} {counts.get(k, 0)}" for k in ("traded", "issuer", "sector", "matrix"))
    )


def _print_ranges(result: PipelineResult) -> None:
    cal = result.calibration
    if cal is None:
        return
    n_review = cal.metrics["n_abstained"]
    test = cal.metrics.get("test")
    if isinstance(test, dict):
        _print_coverage(cal.levels, test)
    if n_review:
        console.print(
            f"   [yellow]![/] {n_review} bond(s) flagged for manual review: see valuations.csv"
        )


def _print_coverage(levels: tuple[float, ...], test: dict[str, Any]) -> None:
    table = Table(
        title=f"Range check · {test['n']:,} unseen trades (promised vs delivered)",
        title_justify="left",
        box=None,
        pad_edge=False,
    )
    for col in ("range", "promised", "CREDENCE", "model's own normal range"):
        table.add_column(col, justify="left" if col == "range" else "right")
    for lvl in levels:
        t = level_tag(lvl)
        got, gauss = test[f"coverage_{t}"], test[f"gaussian_coverage_{t}"]
        ok = "green" if abs(got - lvl) <= 0.03 else "yellow"
        table.add_row(f"{t}%", f"{t}%", f"[{ok}]{got:.1%}[/]", f"{gauss:.1%}")
    console.print(table)
    if "worst_month_coverage_90" in test:
        console.print(
            f"   Worst month for the 90% range: {test['worst_month_coverage_90']:.0%} "
            f"(normal range: {test['worst_month_gaussian_90']:.0%})"
        )


def _model_manifest(result: PipelineResult) -> dict[str, object]:
    if result.models is None:
        return {"models": {"skipped": result.models_skipped}}
    r = result.models
    return {
        "models": {
            "periods": {k: str(getattr(r.periods, k)) for k in r.periods.__slots__},
            "kalman_params": asdict(r.params),
            "gbm_gate": asdict(r.gate) | {"gain": r.gate.gain},
            "test_metrics": r.metrics,
            "filter": r.filter_stats,
        },
        "ranges": result.calibration.metrics if result.calibration is not None else None,
    }


@app.command()
def run(
    seed: SeedOpt = 42,
    out: Annotated[Path, typer.Option(help="Output directory.")] = Path("out"),
    data: Annotated[
        Path | None,
        typer.Option(help="Folder with bonds/trades/gsec_curve files. Omit to simulate."),
    ] = None,
    scenario: ScenarioOpt = Scenario.CREDIT_EVENT,
    min_lot_cr: Annotated[
        float, typer.Option(min=0.0, help="Minimum marketable lot, ₹ crore (AMFI waterfall).")
    ] = 5.0,
) -> None:
    """Run the full pipeline end to end and write results to OUT."""
    started = time.perf_counter()
    try:
        cfg = RunConfig(
            seed=seed,
            output_dir=out,
            data_dir=data,
            scenario=scenario,
            min_marketable_lot_cr=min_lot_cr,
        )
        console.print(
            f"[bold]CREDENCE {__version__}[/] · seed {seed} · "
            + (f"data: {data}" if data else f"data: synthetic ({scenario.value})")
        )
        console.rule(style="dim")
        result = run_pipeline(cfg, StageLog(on_done=_print_stage))
    except CredenceError as e:
        raise _fail(e) from e

    console.rule(style="dim")
    console.print(_quality_table(result))
    _print_quality_details(result)
    _print_models(result)
    _print_ranges(result)
    elapsed = time.perf_counter() - started
    manifest = (
        build_manifest(cfg)
        | {
            "data_source": result.data_source,
            "stages": [
                {"name": r.name, "seconds": round(r.seconds, 3), "detail": r.detail}
                for r in result.stages
            ],
            "elapsed_seconds": round(elapsed, 3),
        }
        | _model_manifest(result)
    )
    store = result.store
    if store is not None:
        manifest |= {"inputs_sha256": result.inputs, "artifacts": dict(store.written)}
        store.write_text("run_manifest.json", manifest_text(manifest))
        if "report.html" in store.written:
            console.print(
                f" Report → [bold]{cfg.output_dir / 'report.html'}[/]  (open in a browser)"
            )
    console.rule(style="dim")
    console.print(f" Outputs → [bold]{cfg.output_dir}/[/]   Total [cyan]{elapsed:.1f}s[/]")


@app.command(name="simulate")
def simulate_cmd(
    out: Annotated[Path, typer.Argument(help="Folder to write the dataset into.")],
    seed: SeedOpt = 42,
    scenario: ScenarioOpt = Scenario.CREDIT_EVENT,
    issuers: Annotated[int, typer.Option(min=5, help="Number of issuers.")] = 250,
    days: Annotated[int, typer.Option(min=30, help="Business days to simulate.")] = 500,
) -> None:
    """Write a synthetic dataset (same format as real data) plus hidden truth."""
    market = simulate(SimConfig(seed=seed, scenario=scenario, n_issuers=issuers, n_days=days))
    market.write(out)
    m = market.meta
    console.print(
        f"[green]✔[/] {m['n_bonds']:,} bonds · {m['n_trades']:,} trades · scenario "
        f"{m['scenario']} (shock {m['shock_date']}) → [bold]{out}/[/]"
    )
    console.print("  [dim]truth.parquet holds the noise-free spreads: for evaluation only.[/]")


@app.command()
def template(
    out: Annotated[Path, typer.Argument(help="Folder to write the templates into.")],
) -> None:
    """Write blank input templates, a column guide and an example mapping.json."""
    for p in write_templates(out):
        console.print(f"[green]✔[/] {p}")
    console.print(f"  Fill them in, then: [bold]credence validate --data {out}[/]")


@app.command()
def validate(
    data: Annotated[Path, typer.Option(help="Folder with bonds/trades/gsec_curve files.")],
    out: Annotated[Path, typer.Option(help="Where to write the quality report.")] = Path(
        "out/validation"
    ),
) -> None:
    """Check a dataset end to end (schema, cross-references, pricing) without valuing."""
    try:
        result = run_pipeline(
            RunConfig(data_dir=data, output_dir=out),
            StageLog(on_done=_print_stage),
            with_models=False,
        )
    except CredenceError as e:
        raise _fail(e) from e
    console.print(_quality_table(result))
    _print_quality_details(result)
    rejected = len(result.quality.rejections)
    verdict = "[green]✔ ready[/]" if not rejected else f"[yellow]! {rejected} row(s) set aside[/]"
    console.print(f" {verdict} · details: {out}/data_quality.json, {out}/rejected_rows.csv")


@app.command()
def price(
    bond_id: Annotated[str, typer.Argument(help="Bond identifier (e.g. ISIN).")],
    run_dir: Annotated[
        Path, typer.Option("--run", help="Output folder of a previous `credence run`.")
    ] = Path("out"),
    as_json: Annotated[bool, typer.Option("--json", help="Print machine-readable JSON.")] = False,
) -> None:
    """Show one bond's valuation card from the latest run: price, ranges and why."""
    try:
        card = _load_card(run_dir, bond_id)
    except CredenceError as e:
        raise _fail(e) from e
    if as_json:
        console.print_json(json.dumps(card, default=str))
        return
    _print_card(card)


def _load_card(run_dir: Path, bond_id: str) -> dict[str, Any]:
    parquet, table = run_dir / "valuations.parquet", run_dir / "valuations.csv"
    if not parquet.exists() or not table.exists():
        raise CredenceError(
            f"no valuations in {run_dir}/: run `credence run --out {run_dir}` first"
        )
    manifest_path = run_dir / "run_manifest.json"
    if manifest_path.exists():
        recorded = json.loads(manifest_path.read_text()).get("artifacts", {})
        for f in (parquet, table):
            want = recorded.get(f.name, {}).get("sha256")
            if want and want != sha256_file(f):
                raise CredenceError(
                    f"{f.name} does not match the checksum recorded by its run; re-run "
                    "`credence run` rather than trusting an edited file"
                )
    full = pl.read_parquet(parquet).filter(pl.col("bond_id") == bond_id)
    if full.is_empty():
        known = pl.read_parquet(parquet, columns=["bond_id"])["bond_id"].to_list()
        close = get_close_matches(bond_id, known, n=3)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        raise CredenceError(f"bond {bond_id!r} is not in this run's valuations.{hint}")
    row = full.row(0, named=True)
    rating = (
        pl.read_csv(table, columns=["bond_id", "rating"], infer_schema=False)
        .filter(pl.col("bond_id") == bond_id)["rating"]
        .to_list()
    )
    levels = sorted(
        {c.removeprefix("price_lo_") for c in full.columns if c.startswith("price_lo_")},
        key=float,
    )
    return {
        "bond_id": bond_id,
        "as_of": str(row["as_of"]),
        "issuer_id": row["issuer_id"],
        "sector": row["sector"],
        "rating": rating[0] if rating else None,
        "status": "REVIEW" if row["abstained"] else "OK",
        "review_reason": row["review_reason"] or None,
        "clean_price": row["clean_price"],
        "accrued": row["accrued"],
        "dirty_price": row["dirty_price"],
        "ytm_pct": row["ytm"] * 100,
        "spread_bps": row["spread_bps"],
        "ranges": {
            f"{lv}%": {
                "price": [row[f"price_lo_{lv}"], row[f"price_hi_{lv}"]],
                "spread_bps": [row[f"spread_lo_{lv}"], row[f"spread_hi_{lv}"]],
            }
            for lv in levels
        },
        "evidence": row["evidence"],
        "days_since_trade": row["days_since_trade"],
        "uncertainty_share": {
            k.removeprefix("unc_"): row[k] for k in full.columns if k.startswith("unc_")
        },
        "range_method": row["range_method"],
    }


_EVIDENCE_TEXT = {
    "traded": "its own recent trades",
    "issuer": "recent trades in the same issuer's other bonds",
    "sector": "recent trades in its sector",
    "matrix": "similar bonds only (no recent trades nearby)",
}


def _print_card(c: dict[str, Any]) -> None:
    status = (
        "[green]✔ OK[/]"
        if c["status"] == "OK"
        else f"[yellow]! REVIEW[/] [dim]{c['review_reason']}[/]"
    )
    console.print(
        f"[bold]{c['bond_id']}[/] · {c['issuer_id']} · {c['sector']} · {c['rating'] or '?'} · "
        f"as of {c['as_of']}   {status}"
    )
    console.rule(style="dim")
    if c["clean_price"] is None or c["clean_price"] != c["clean_price"]:
        console.print(" No price: no fresh G-sec curve for this date.")
        return
    console.print(
        f" Price   [bold]₹{c['clean_price']:.2f}[/] clean  (+ accrued {c['accrued']:.2f} = "
        f"{c['dirty_price']:.2f} dirty)   yield {c['ytm_pct']:.2f}% · spread "
        f"{c['spread_bps']:.0f} bp"
    )
    table = Table(box=None, pad_edge=False, show_header=True)
    for col in ("range", "price (₹)", "spread (bp)"):
        table.add_column(col, justify="left" if col == "range" else "right")
    for lv, r in c["ranges"].items():
        lo, hi = r["price"]
        slo, shi = r["spread_bps"]
        table.add_row(lv, f"{lo:.2f} – {hi:.2f}", f"{slo:.0f} – {shi:.0f}")
    console.print(table)
    days = c["days_since_trade"]
    traded = "never traded" if days >= 10_000 else f"last traded {days} business days ago"
    console.print(f" Based on {_EVIDENCE_TEXT.get(c['evidence'], c['evidence'])}; {traded}.")
    shares = " · ".join(f"{k.replace('_', ' ')} {v:.0%}" for k, v in c["uncertainty_share"].items())
    console.print(f" Uncertainty comes from: {shares}")


@app.command(name="version")
def show_version() -> None:
    """Print the engine version."""
    console.print(__version__)


if __name__ == "__main__":
    app()
