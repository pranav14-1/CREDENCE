"""End-to-end pipeline: data → validation → curves → spreads → models → ranges → report.

Each stage is timed and summarized. Timings go into ``run_manifest.json`` and the
terminal, so it is always visible where the time goes.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import polars as pl

from credence import __version__
from credence.artifacts import ArtifactStore, fingerprint_inputs
from credence.config import RunConfig
from credence.curve import CurveSet
from credence.data import Dataset, QualityReport, load_dataset
from credence.errors import InsufficientEvidence
from credence.evaluation import Evaluation, evaluate
from credence.market_sim import SimConfig, simulate
from credence.models import BondFrame, ModelRun, run_models
from credence.observations import ObservationConfig, build_observations
from credence.pricing import BondBook
from credence.report import ReportInputs, build_report
from credence.uncertainty import Calibration, calibrate
from credence.uncertainty.ranges import valuation_table


@dataclass(frozen=True, slots=True)
class StageRecord:
    name: str
    seconds: float
    detail: str


@dataclass
class StageLog:
    """Times each stage and reports it as it completes (e.g. to the terminal)."""

    on_done: Callable[[StageRecord], None] = lambda _r: None
    records: list[StageRecord] = field(default_factory=list)

    @contextmanager
    def stage(self, name: str) -> Iterator[list[str]]:
        """Usage: ``with log.stage("Fit curves") as detail: ...; detail.append("...")``."""
        detail: list[str] = []
        start = time.perf_counter()
        yield detail
        rec = StageRecord(name, time.perf_counter() - start, " · ".join(detail))
        self.records.append(rec)
        self.on_done(rec)


@dataclass(frozen=True)
class PipelineResult:
    dataset: Dataset
    quality: QualityReport
    curves: CurveSet
    observations: pl.DataFrame
    stages: tuple[StageRecord, ...]
    data_source: str
    models: ModelRun | None = None
    models_skipped: str | None = None
    """Why the model stage did not run (e.g. too few trades), if it did not."""
    calibration: Calibration | None = None
    evaluation: Evaluation | None = None
    store: ArtifactStore | None = None
    inputs: dict[str, str] = field(default_factory=dict)
    """SHA-256 of each input file."""


def run_pipeline(
    cfg: RunConfig, log: StageLog | None = None, *, with_models: bool = True
) -> PipelineResult:
    """Run every stage. ``with_models=False`` stops after the data checks (``validate``)."""
    log = log or StageLog()
    store = ArtifactStore(cfg.output_dir)
    store.clear()  # never leave a previous run's results beside this run's
    out = cfg.output_dir

    data_dir = cfg.data_dir
    if data_dir is None:
        with log.stage("Simulate market") as d:
            market = simulate(SimConfig(seed=cfg.seed, scenario=cfg.scenario))
            data_dir = out / "data"
            market.write(data_dir)
            d += [
                f"{market.meta['n_bonds']:,} bonds",
                f"{market.meta['n_issuers']} issuers",
                f"{market.meta['n_trades']:,} trades",
                f"scenario {cfg.scenario.value}",
            ]
        source = f"synthetic ({cfg.scenario.value}, seed {cfg.seed}) → {data_dir}"
    else:
        source = str(data_dir)

    with log.stage("Load & validate") as d:
        dataset, quality = load_dataset(data_dir)
        d += [
            f"{quality.accepted('bonds'):,}/{quality.read['bonds']:,} bonds",
            f"{quality.accepted('trades'):,}/{quality.read['trades']:,} trades",
            f"{quality.accepted('gsec_curve'):,}/{quality.read['gsec_curve']:,} curve points",
        ]

    with log.stage("Fit G-sec curves") as d:
        curves = CurveSet.fit(
            dataset.curve,
            compounding=dataset.mapping.curve_compounding,
            max_stale_days=cfg.max_curve_stale_days,
        )
        diag = curves.diagnostics()
        counts = diag.group_by("method").len().sort("method")
        d.append(f"{diag.height} days")
        d += [f"{m} {n}" for m, n in counts.iter_rows()]
        median_rmse = float(diag["rmse_bps"].median())  # type: ignore[arg-type]
        d.append(f"median fit error {median_rmse:.1f} bp")

    with log.stage("Observed spreads") as d:
        book = BondBook.from_bonds(dataset.bonds)
        obs = build_observations(
            dataset.bonds,
            book,
            dataset.trades,
            curves,
            quality,
            ObservationConfig(min_marketable_lot_cr=cfg.min_marketable_lot_cr),
        )
        if obs.height:
            d += [
                f"{obs.height:,} trades priced",
                f"{float(obs['is_marketable'].mean()):.0%} marketable",  # type: ignore[arg-type]
                f"{int(obs['is_outlier'].sum())} outliers flagged",
            ]

    models: ModelRun | None = None
    skipped: str | None = None
    if with_models:
        bf = BondFrame.from_bonds(dataset.bonds)
        with log.stage("Spread models") as d:
            try:
                models = run_models(obs, bf, book, curves)
            except InsufficientEvidence as e:
                skipped = str(e)
                d.append(f"skipped: {e}")
            else:
                m, gate = models.metrics, models.gate
                if m:
                    d.append(
                        f"test error {m['mae_model']:.1f} bp vs last trade "
                        f"{m['mae_last_trade']:.1f} bp"
                    )
                d.append(f"GBM correction {'on' if gate.enabled else 'off'}")
                d.append(f"{models.valuations.height:,} bonds valued")

    calib: Calibration | None = None
    if models is not None:
        with log.stage("Calibrate ranges") as d:
            calib = calibrate(models, obs, bf, book, cfg.confidence_levels)
            test = calib.metrics.get("test")
            if isinstance(test, dict) and "coverage_90" in test:
                d.append(f"90% range held {test['coverage_90']:.1%} of unseen trades")
            d.append(f"{calib.metrics['n_valued']:,} valuations")
            d.append(f"{calib.metrics['n_abstained']} flagged for review")

    inputs = fingerprint_inputs(data_dir)
    evaluation: Evaluation | None = None
    report: str | None = None
    if with_models:
        with log.stage("Evaluate & report") as d:
            if models is not None and calib is not None:
                evaluation = evaluate(models, calib, data_dir)
                if evaluation.wis:
                    d.append(
                        f"interval score {evaluation.wis['CREDENCE']:.1f} vs normal curve "
                        f"{evaluation.wis['Normal curve']:.1f}"
                    )
            report = build_report(
                ReportInputs(
                    version=__version__,
                    seed=cfg.seed,
                    data_source=source,
                    quality=quality,
                    bonds=dataset.bonds,
                    models=models,
                    models_skipped=skipped,
                    calibration=calib,
                    evaluation=evaluation,
                    input_fingerprint=inputs,
                )
            )
            d.append("report.html")

    _publish(store, quality, diag, obs, models, calib, evaluation, report, dataset)
    return PipelineResult(
        dataset, quality, curves, obs, tuple(log.records), source, models, skipped, calib,
        evaluation, store, inputs,
    )  # fmt: skip


def _publish(
    store: ArtifactStore,
    quality: QualityReport,
    diag: pl.DataFrame,
    obs: pl.DataFrame,
    models: ModelRun | None,
    calib: Calibration | None,
    evaluation: Evaluation | None,
    report: str | None,
    dataset: Dataset,
) -> None:
    """Write every output atomically (temp file + rename), recording its checksum."""
    store.write_text("data_quality.json", json.dumps(quality.summary(), indent=2) + "\n")
    store.write("rejected_rows.csv", quality.rejections_frame().write_csv)
    store.write("curve_fit.csv", diag.write_csv)
    if obs.height:
        store.write("observations.parquet", obs.write_parquet)
    if models is not None:
        store.write("predictions.parquet", models.predictions.write_parquet)
        store.write("model_tuning.csv", models.tuning.write_csv)
    if calib is not None:
        store.write("valuations.parquet", calib.valuations.write_parquet)
        store.write("valuations.csv", valuation_table(calib, dataset.bonds).write_csv)
        store.write("range_backtest.parquet", calib.backtest.write_parquet)
    if evaluation is not None:
        body = json.dumps(evaluation.to_json(), indent=2, default=str)
        store.write_text("evaluation.json", body + "\n")
    if report is not None:
        store.write_text("report.html", report)


def manifest_text(manifest: dict[str, object]) -> str:
    return json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n"
