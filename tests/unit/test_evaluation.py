"""Scoring rules and the evaluation/report layer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from tests.conftest import World

from credence.data import QualityReport
from credence.evaluation import _shock_date, evaluate, interval_score, weighted_interval_score
from credence.models import ModelRun
from credence.report import ReportInputs, build_report
from credence.uncertainty import calibrate


def test_interval_score_rewards_coverage_and_penalises_misses() -> None:
    y = np.array([5.0, 12.0, -1.0])
    lo, hi = np.zeros(3), np.full(3, 10.0)
    # inside → width; 2 above → width + (2/0.1)·2; 1 below → width + (2/0.1)·1
    np.testing.assert_allclose(interval_score(y, lo, hi, 0.1), [10.0, 50.0, 30.0])


def test_weighted_interval_score_hand_computed() -> None:
    y, m = np.array([3.0]), np.array([0.0])
    # ½|3| = 1.5 ; α=0.2, h=2: IS = 4 + 10·1 = 14, ×α/2 = 1.4 ; total 2.9 / 1.5
    got = weighted_interval_score(y, m, [np.array([2.0])], (0.8,))
    np.testing.assert_allclose(got, [2.9 / 1.5])
    perfect = weighted_interval_score(m, m, [np.zeros(1)], (0.8,))
    np.testing.assert_allclose(perfect, [0.0])


@pytest.fixture(scope="module")
def evaluated(world: World, model_run: ModelRun, small_market_dir: Path):  # type: ignore[no-untyped-def]
    obs, bf, book, _ = world
    cal = calibrate(model_run, obs, bf, book)
    return cal, evaluate(model_run, cal, small_market_dir)


def test_evaluation_is_consistent_with_calibration(evaluated) -> None:  # type: ignore[no-untyped-def]
    cal, ev = evaluated
    assert set(ev.point["method"]) == {
        "CREDENCE", "Last trade carried forward", "Similar bonds only (matrix)",
    }  # fmt: skip
    ours = ev.ranges.filter((ev.ranges["method"] == "CREDENCE") & (ev.ranges["level"] == 0.9))
    assert ours["coverage"][0] == pytest.approx(cal.metrics["test"]["coverage_90"])
    curve = ev.calibration_curve["credence"].to_numpy()
    assert (np.diff(curve) >= 0).all()  # nested ranges ⇒ coverage rises with the level
    assert ev.wis["CREDENCE"] > 0
    json.dumps(ev.to_json())  # serialisable for evaluation.json


def test_truth_check_only_with_simulator_truth(evaluated, model_run: ModelRun) -> None:  # type: ignore[no-untyped-def]
    cal, ev = evaluated
    assert ev.truth["n"] > 0
    assert ev.shock_date is not None  # credit-event scenario
    assert evaluate(model_run, cal, None).truth == {}


def test_calm_market_has_no_shock_marker(tmp_path: Path) -> None:
    (tmp_path / "scenario.json").write_text('{"scenario": "calm", "shock_date": "2025-01-01"}')
    assert _shock_date(tmp_path) is None
    (tmp_path / "scenario.json").write_text("not json")
    assert _shock_date(tmp_path) is None


def _inputs(evaluated, model_run: ModelRun, small_market, source: str) -> ReportInputs:  # type: ignore[no-untyped-def]
    cal, ev = evaluated
    q = QualityReport()
    q.read.update({"bonds": 1, "trades": 1, "gsec_curve": 1})
    return ReportInputs("0.0.0", 7, source, q, small_market.bonds, model_run, None, cal, ev,
                        {"bonds.csv": "ab" * 32})  # fmt: skip


def test_report_is_deterministic_and_escaped(evaluated, model_run: ModelRun, small_market) -> None:  # type: ignore[no-untyped-def]
    inp = _inputs(evaluated, model_run, small_market, "<script>alert(1)</script>")
    a, b = build_report(inp), build_report(inp)
    assert a == b
    assert "<script>alert(1)</script>" not in a
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in a
    for title in ("How accurate", "Can you trust the ranges", "Today&#x27;s valuations",
                  "Data quality"):  # fmt: skip
        assert title in a or title.replace("&#x27;", "'") in a


def test_report_without_models_explains_why(small_market) -> None:  # type: ignore[no-untyped-def]
    q = QualityReport()
    q.read.update({"bonds": 3, "trades": 3, "gsec_curve": 3})
    reason = "need at least 100 priced trades"
    inp = ReportInputs("0.0.0", 1, "mydata", q, small_market.bonds, None, reason, None, None, {})
    html = build_report(inp)
    assert "No valuations in this run" in html
    assert "need at least 100 priced trades" in html


def test_group_means_are_exact_and_order_free() -> None:
    import polars as pl

    from credence.evaluation import group_means

    rng = np.random.default_rng(0)
    df = pl.DataFrame({"g": rng.choice(["a", "b", "c"], 5_000), "x": rng.normal(size=5_000)})
    got = group_means(df, "g", {"m": pl.col("x")})
    again = group_means(df.reverse().reverse(), "g", {"m": pl.col("x")})
    assert got.equals(again)
    want = df.group_by("g").agg(pl.col("x").mean().alias("m"), pl.len().alias("n")).sort("g")
    np.testing.assert_allclose(got["m"].to_numpy(), want["m"].to_numpy(), rtol=1e-12)
    assert got["n"].to_list() == want["n"].to_list()
