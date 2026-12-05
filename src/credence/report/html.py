"""Self-contained HTML report: one file, opens offline in any browser.

Design rules (light theme):
* the headline numbers are stat tiles, not charts;
* one accent colour (blue) for CREDENCE, comparison methods in orange / grey;
* every chart has hover values, a legend or direct labels, and a "Show data" table,
  so nothing depends on colour alone;
* no timestamps or random ids, so the same run produces a byte-identical report.
"""

from __future__ import annotations

import html
from collections.abc import Sequence
from dataclasses import dataclass

import plotly.graph_objects as go
import plotly.io as pio
import polars as pl
from plotly.offline import get_plotlyjs

from credence.contracts import Bond
from credence.data import QualityReport
from credence.evaluation import Evaluation
from credence.models import ModelRun
from credence.uncertainty import Calibration
from credence.uncertainty.ranges import level_tag, valuation_table

# Reference palette (validated: CVD-safe adjacent pairs on white). Orange sits below
# 3:1 contrast on white, so every chart also carries labels and a data table.
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
BAND_95, BAND_80 = "#cce3fd", "#9dc8f7"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


@dataclass(frozen=True)
class ReportInputs:
    version: str
    seed: int
    data_source: str
    quality: QualityReport
    bonds: Sequence[Bond]
    models: ModelRun | None
    models_skipped: str | None
    calibration: Calibration | None
    evaluation: Evaluation | None
    input_fingerprint: dict[str, str]


# ------------------------------------------------------------------ charts ---


def _layout(fig: go.Figure, *, height: int, y_title: str = "", x_title: str = "") -> go.Figure:
    fig.update_layout(
        height=height,
        margin={"l": 64, "r": 24, "t": 16, "b": 48},
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font={"family": FONT, "size": 13, "color": INK},
        legend={"orientation": "h", "y": 1.08, "x": 0, "font": {"color": INK_2}},
        hoverlabel={"bgcolor": "#ffffff", "bordercolor": AXIS, "font": {"family": FONT}},
        barcornerradius=4,
    )
    axis = {"gridcolor": GRID, "linecolor": AXIS, "zeroline": False, "tickfont": {"color": INK_2},
            "title": {"font": {"color": INK_2}}}  # fmt: skip
    fig.update_xaxes(**axis, title_text=x_title)
    fig.update_yaxes(**axis, title_text=y_title)
    return fig


def _div(fig: go.Figure, div_id: str) -> str:
    out: str = pio.to_html(
        fig,
        include_plotlyjs=False,
        full_html=False,
        div_id=div_id,
        config={"displayModeBar": False, "responsive": True},
    )
    return out


def _accuracy_chart(point: pl.DataFrame) -> str:
    rows = point.sort("mae", descending=True)
    colors = [BLUE if m == "CREDENCE" else GREY for m in rows["method"]]
    fig = go.Figure(
        go.Bar(
            x=rows["mae"].to_list(),
            y=rows["method"].to_list(),
            orientation="h",
            marker={"color": colors},
            text=[f"{v:.1f} bp" for v in rows["mae"]],
            textposition="outside",
            textfont={"color": INK},
            hovertemplate="%{y}: %{x:.1f} bp average error<extra></extra>",
            width=0.5,
        )
    )
    _layout(fig, height=220, x_title="Average error on unseen trades (bp)")
    fig.update_xaxes(range=[0, float(rows["mae"].max()) * 1.2])  # type: ignore[arg-type]
    return _div(fig, "chart-accuracy")


def _calibration_chart(curve: pl.DataFrame) -> str:
    lv = [x * 100 for x in curve["level"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", name="Perfectly honest",
                             line={"color": AXIS, "width": 1}, hoverinfo="skip"))  # fmt: skip
    for col, name, color in (("normal", "Model's own normal-curve range", ORANGE),
                             ("credence", "CREDENCE", BLUE)):  # fmt: skip
        fig.add_trace(
            go.Scatter(
                x=lv,
                y=[x * 100 for x in curve[col]],
                mode="lines+markers",
                name=name,
                line={"color": color, "width": 2},
                marker={"size": 8, "line": {"color": "#ffffff", "width": 2}},
                hovertemplate=name + "<br>promised %{x:.0f}% → delivered %{y:.1f}%<extra></extra>",
            )
        )
    _layout(fig, height=360, x_title="Promised coverage (%)", y_title="Delivered coverage (%)")
    fig.update_xaxes(range=[0, 100])
    fig.update_yaxes(range=[0, 100])
    return _div(fig, "chart-calibration")


def _monthly_chart(monthly: pl.DataFrame, shock: str | None) -> str:
    months = [str(m) for m in monthly["month"]]
    fig = go.Figure()
    for col, name, color in (("normal", "Model's own normal-curve range", ORANGE),
                             ("credence", "CREDENCE", BLUE)):  # fmt: skip
        fig.add_trace(
            go.Scatter(
                x=months,
                y=[v * 100 for v in monthly[col]],
                mode="lines+markers",
                name=name,
                line={"color": color, "width": 2},
                marker={"size": 8, "line": {"color": "#ffffff", "width": 2}},
                hovertemplate=f"{name}: %{{y:.1f}}%<extra></extra>",
            )
        )
    fig.add_hline(y=90, line={"color": INK_2, "width": 1},
                  annotation_text="promised 90%", annotation_font_color=INK_2)  # fmt: skip
    if shock:
        fig.add_vline(x=shock, line={"color": INK_2, "width": 1})
        fig.add_annotation(
            x=shock,
            y=0.02,
            yref="paper",
            text=" market shock",
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
            font={"color": INK_2},
        )
    _layout(fig, height=320, y_title="Trades inside (%)")
    fig.update_layout(hovermode="x unified")
    lo = min(60.0, float(monthly["normal"].min() or 0.6) * 100 - 5)  # type: ignore[arg-type]
    fig.update_yaxes(range=[lo, 100])
    return _div(fig, "chart-monthly")


def _width_chart(monthly: pl.DataFrame, shock: str | None) -> str:
    fig = go.Figure(
        go.Scatter(
            x=[str(m) for m in monthly["month"]],
            y=monthly["width_bps"].to_list(),
            mode="lines+markers",
            name="CREDENCE 90% range width",
            line={"color": BLUE, "width": 2},
            marker={"size": 8, "line": {"color": "#ffffff", "width": 2}},
            hovertemplate="%{x|%b %Y}: %{y:.0f} bp wide<extra></extra>",
        )
    )
    if shock:
        fig.add_vline(x=shock, line={"color": INK_2, "width": 1})
    _layout(fig, height=240, y_title="Range width (bp)")
    fig.update_layout(showlegend=False)
    fig.update_yaxes(rangemode="tozero")
    return _div(fig, "chart-width")


def _showcase_chart(s: pl.DataFrame) -> str:
    """Step chart: between trades, the level shown is the estimate going into the next trade."""
    x = [str(d) for d in s["trade_date"]]
    step = "vh"
    fig = go.Figure()
    for lo, hi, color, name in (
        ("lo95", "hi95", BAND_95, "95% range"),
        ("lo80", "hi80", BAND_80, "80% range"),
    ):
        fig.add_trace(
            go.Scatter(x=x, y=s[hi].to_list(), mode="lines", showlegend=False, hoverinfo="skip",
                       line={"width": 0, "shape": step})
        )  # fmt: skip
        fig.add_trace(
            go.Scatter(x=x, y=s[lo].to_list(), mode="lines", fill="tonexty", fillcolor=color,
                       name=name, hoverinfo="skip", line={"width": 0, "shape": step})
        )  # fmt: skip
    fig.add_trace(
        go.Scatter(x=x, y=s["pred_spread"].to_list(), mode="lines", name="CREDENCE estimate",
                   line={"color": BLUE, "width": 2, "shape": step},
                   hovertemplate="estimate before trade %{y:.0f} bp<extra></extra>")
    )  # fmt: skip
    fig.add_trace(
        go.Scatter(x=x, y=s["spread_bps"].to_list(), mode="markers", name="Actual trade",
                   marker={"color": INK, "size": 8, "line": {"color": "#ffffff", "width": 2}},
                   hovertemplate="traded at %{y:.0f} bp<extra></extra>")
    )  # fmt: skip
    _layout(fig, height=320, y_title="Credit spread (bp)")
    fig.update_layout(hovermode="x unified")
    return _div(fig, "chart-showcase")


# ------------------------------------------------------------------ pieces ---


def _e(x: object) -> str:
    return html.escape(str(x))


def _table(df: pl.DataFrame, fmt: dict[str, str] | None = None, cls: str = "") -> str:
    """Plain HTML table. Numeric columns are right-aligned (header too) with tabular figures."""
    fmt = fmt or {}
    numeric = {c for c, t in df.schema.items() if t.is_numeric()}
    head = "".join(f'<th class="{"num" if c in numeric else ""}">{_e(c)}</th>' for c in df.columns)
    body = []
    for row in df.iter_rows():
        cells = []
        for c, v in zip(df.columns, row, strict=True):
            if v is None:
                text = ""
            elif c in fmt:
                text = format(v, fmt[c])
            elif isinstance(v, int) and not isinstance(v, bool):
                text = f"{v:,}"
            else:
                text = str(v)
            cells.append(f'<td class="{"num" if c in numeric else ""}">{_e(text)}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (f'<table class="{cls}"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table>')  # fmt: skip


def _data(df: pl.DataFrame, fmt: dict[str, str] | None = None, label: str = "data") -> str:
    return f"<details><summary>Show {_e(label)}</summary>{_table(df, fmt)}</details>"


def _tile(label: str, value: str, note: str) -> str:
    return (
        f'<div class="tile"><div class="label">{_e(label)}</div>'
        f'<div class="value">{_e(value)}</div><div class="note">{_e(note)}</div></div>'
    )


def _section(title: str, lead: str, body: str) -> str:
    return f'<section><h2>{_e(title)}</h2><p class="lead">{lead}</p>{body}</section>'


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


# ------------------------------------------------------------------ report ---


def build_report(r: ReportInputs) -> str:
    models, cal, ev = r.models, r.calibration, r.evaluation
    as_of = str(models.periods.as_of) if models is not None else "n/a"
    parts = [f'<div class="tiles">{"".join(_tiles(cal, ev))}</div>']
    if models is None or cal is None or ev is None:
        reason = _e(r.models_skipped or "the model step did not run")
        parts.append(
            f'<div class="notice"><strong>No valuations in this run.</strong> {reason}. '
            "The data checks below still ran.</div>"
        )
    else:
        parts.append(_valuation_sections(r, cal, ev))
    parts.append(_quality_section(r.quality))
    parts.append(_method_section(r, models))
    return _page(r, as_of, "".join(parts))


def _tiles(cal: Calibration | None, ev: Evaluation | None) -> list[str]:
    tiles: list[str] = []
    if cal is not None:
        n_review = int(cal.valuations["abstained"].sum()) if cal.valuations.height else 0
        note = f"{n_review} flagged for review" if n_review else "none need manual review"
        tiles.append(_tile("Bonds valued", f"{len(cal.records):,}", note))
    if ev is None:
        return tiles
    if ev.point.height:
        mae = dict(ev.point.select("method", "mae").iter_rows())
        ours, last = mae["CREDENCE"], mae["Last trade carried forward"]
        note = f"{1 - ours / last:.0%} lower than last trade carried forward"
        tiles.append(_tile("Average error, unseen trades", f"{ours:.1f} bp", note))
    r90 = ev.ranges.filter(pl.col("level") == 0.9)
    if r90.height == 2:
        cov = dict(r90.select("method", "coverage").iter_rows())
        tiles.append(_tile("90% range: trades inside", _pct(cov["CREDENCE"]),
                           f"promised 90% · normal curve {_pct(cov['Normal curve'])}"))  # fmt: skip
    if ev.monthly.height:
        worst = float(ev.monthly["credence"].min())  # type: ignore[arg-type]
        worst_n = float(ev.monthly["normal"].min())  # type: ignore[arg-type]
        tiles.append(_tile("Worst month, 90% range", _pct(worst),
                           f"normal curve {_pct(worst_n)}"))  # fmt: skip
    return tiles


_EVIDENCE_COLS = {"evidence": "Best evidence", "n": "Trades", "coverage_90": "Inside 90% range",
                  "width_90_bps": "Avg width (bp)", "mae_bps": "Avg error (bp)"}  # fmt: skip


def _valuation_sections(r: ReportInputs, cal: Calibration, ev: Evaluation) -> str:
    out: list[str] = []
    pt = ev.point.select(
        pl.col("method").alias("Method"), pl.col("n").alias("Trades"),
        pl.col("mae").alias("Avg error (bp)"), pl.col("rmse").alias("RMS error (bp)"),
        pl.col("bias").alias("Bias (bp)"),
    )  # fmt: skip
    n_test = int(ev.point["n"][0]) if ev.point.height else 0
    out.append(_section(
        "1 · How accurate are the values?",
        "Each bar is the average gap between a method's estimate and the next marketable trade, "
        f"on {n_test:,} trades the model had <em>not</em> seen. Lower is better.",
        _accuracy_chart(ev.point)
        + _data(pt, {"Avg error (bp)": ".1f", "RMS error (bp)": ".1f", "Bias (bp)": "+.1f"}),
    ))  # fmt: skip

    curve = ev.calibration_curve.select(
        (pl.col("level") * 100).alias("Promised %"),
        (pl.col("credence") * 100).alias("CREDENCE delivered %"),
        (pl.col("normal") * 100).alias("Normal curve delivered %"),
    )
    scores = ev.ranges.select(
        pl.col("method").alias("Method"), (pl.col("level") * 100).alias("Range %"),
        (pl.col("coverage") * 100).alias("Trades inside %"),
        pl.col("width_bps").alias("Avg width (bp)"),
        pl.col("interval_score").alias("Interval score"),
    )  # fmt: skip
    wis = ev.wis
    wis_note = (
        " Combined score over all levels (weighted interval score; lower is better, and it "
        f"penalises both misses and needless width): CREDENCE <strong>{wis['CREDENCE']:.1f}"
        f"</strong> vs normal curve {wis['Normal curve']:.1f}."
        if wis else ""
    )  # fmt: skip
    out.append(
        _section(
            "2 · Can you trust the ranges?",
            "A range that promises 90% should catch about 90% of trades. Points on the grey "
            "diagonal keep their promise; points below it are over-confident." + wis_note,
            _calibration_chart(ev.calibration_curve)
            + _data(curve, {c: ".1f" for c in curve.columns}, "calibration data")
            + _data(
                scores,
                {
                    "Range %": ".0f",
                    "Trades inside %": ".1f",
                    "Avg width (bp)": ".1f",
                    "Interval score": ".1f",
                },
                "range scores",
            ),
        )
    )

    if ev.monthly.height:
        m = ev.monthly.select(
            pl.col("month").alias("Month"), pl.col("n").alias("Trades"),
            (pl.col("credence") * 100).alias("CREDENCE inside %"),
            (pl.col("normal") * 100).alias("Normal curve inside %"),
            pl.col("width_bps").alias("CREDENCE width (bp)"),
        )  # fmt: skip
        out.append(
            _section(
                "3 · Do the ranges hold up through a shock?",
                "Month by month share of trades inside the 90% range. After a run of misses the "
                "ranges widen automatically (lower chart), then narrow as markets calm.",
                _monthly_chart(ev.monthly, ev.shock_date)
                + _width_chart(ev.monthly, ev.shock_date)
                + _data(
                    m,
                    {
                        "CREDENCE inside %": ".1f",
                        "Normal curve inside %": ".1f",
                        "CREDENCE width (bp)": ".0f",
                    },
                ),
            )
        )

    if ev.showcase.height:
        bond = _e(ev.showcase["bond_id"][0])
        sc = ev.showcase.drop("bond_id")
        out.append(_section(
            f"4 · One bond up close: {bond}",
            "The most-traded bond. The blue line is the estimate made <em>before</em> each trade; "
            "shaded bands are the 80% and 95% ranges; black dots are the trades that followed.",
            _showcase_chart(ev.showcase) + _data(sc, {c: ".1f" for c in sc.columns[1:]}),
        ))  # fmt: skip

    if ev.by_evidence.height:
        ev_tab = ev.by_evidence.rename(
            {k: v for k, v in _EVIDENCE_COLS.items() if k in ev.by_evidence.columns}
        ).with_columns(pl.col("Inside 90% range") * 100)
        out.append(
            _section(
                "5 · Where does uncertainty come from?",
                "Following the AMFI valuation waterfall, each estimate is labelled by its best "
                "evidence: the bond's own recent trades, its issuer's, or only its sector's. Less "
                "direct evidence → wider range, and each group is calibrated separately.",
                _table(
                    ev_tab,
                    {"Inside 90% range": ".1f", "Avg width (bp)": ".1f", "Avg error (bp)": ".1f"},
                ),
            )
        )

    if ev.truth:
        out.append(_truth_section(ev.truth))
    out.append(_valuations_section(cal, r.bonds))
    return "".join(out)


def _truth_section(t: dict[str, float]) -> str:
    return _section(
        "6 · Synthetic check against the hidden truth",
        "Only possible on simulated data: the simulator knows each bond's true fair spread. "
        "Average error vs truth: CREDENCE "
        f"<strong>{t['mae_vs_truth_pred_spread']:.1f} bp</strong>, last trade "
        f"{t['mae_vs_truth_last_trade']:.1f} bp, matrix {t['mae_vs_truth_peer']:.1f} bp. "
        f"The trades themselves are {t['mae_vs_truth_spread_bps']:.1f} bp off the truth on "
        "average (market noise). The true fair value was inside the 90% range "
        f"{_pct(t.get('fair_value_inside_90', float('nan')))} of the time: above 90% because "
        "ranges also cover trade-to-trade noise.",
        "",
    )


def _valuations_section(cal: Calibration, bonds: Sequence[Bond]) -> str:
    t = valuation_table(cal, bonds).sort(["status", "bond_id"], descending=[True, False])
    lv = level_tag(0.9) if 0.9 in cal.levels else level_tag(cal.levels[-1])
    rng = [
        "" if lo is None or hi is None else f"{lo:.2f} – {hi:.2f}"
        for lo, hi in t.select(f"price_lo_{lv}", f"price_hi_{lv}").iter_rows()
    ]
    view = t.select(
        pl.col("bond_id").alias("Bond"), pl.col("issuer_id").alias("Issuer"),
        pl.col("sector").alias("Sector"), pl.col("rating").alias("Rating"),
        pl.col("clean_price").alias("Price"),
        pl.Series(f"{lv}% range", rng, dtype=pl.String),
        pl.col("ytm_pct").alias("Yield %"), pl.col("spread_bps").alias("Spread (bp)"),
        pl.col("evidence").alias("Evidence"), pl.col("status").alias("Status"),
        pl.col("review_reason").alias("Review reason"),
    )  # fmt: skip
    controls = (
        '<div class="controls"><input id="q" type="search" placeholder="Search bond, issuer, '
        'sector…" aria-label="Search valuations"><label><input id="review" type="checkbox"> '
        f'Only bonds needing review</label><span id="count">{view.height:,} bonds</span></div>'
    )
    table = _table(view, {"Price": ".2f", "Yield %": ".2f", "Spread (bp)": ".0f"}, cls="vals")
    return _section(
        "Today's valuations",
        "Clean price per ₹100 face value. The full list with 80/90/95% ranges is in "
        "<code>valuations.csv</code>. <strong>REVIEW</strong> marks a bond the model has little "
        "basis for; its range is widened and it should go to a human (valuation committee).",
        controls + f'<div class="scroll">{table}</div>',
    )


def _quality_section(q: QualityReport) -> str:
    rows = pl.DataFrame(
        {
            "File": list(q.read),
            "Rows read": [q.read[k] for k in q.read],
            "Accepted": [q.accepted(k) for k in q.read],
            "Rejected": [q.rejected(k) for k in q.read],
        }
    )
    reasons = q.summary().get("top_rejection_reasons") or []
    extra = ""
    if isinstance(reasons, list) and reasons:
        items = "".join(f"<li>{_e(x['table'])}: {_e(x['reason'])} ×{_e(x['count'])}</li>"
                        for x in reasons[:8])  # fmt: skip
        extra = f"<p>Most common reasons:</p><ul>{items}</ul>"
    return _section(
        "Data quality",
        "Every input row is checked. Bad rows are set aside with a reason "
        "(<code>rejected_rows.csv</code>), never silently used.",
        _table(rows) + extra,
    )


def _method_section(r: ReportInputs, models: ModelRun | None) -> str:
    items = [
        "<li><strong>G-sec curve</strong> fitted daily (Nelson-Siegel-Svensson with fallbacks); "
        "a bond's spread is its yield over the curve.</li>",
        "<li><strong>Similar-bonds model</strong> (matrix pricing, monotone in rating) gives every "
        "bond a starting point.</li>",
        "<li><strong>Kalman filter</strong> updates each estimate with new trades: own bond most, "
        "same issuer next, sector a little; uncertainty grows while a bond goes untraded.</li>",
        "<li><strong>Ranges</strong> are sized from the model's own past misses (online conformal "
        "prediction), per evidence group, adapting after shocks.</li>",
        "<li><strong>No look-ahead:</strong> every number on this page is scored on forecasts made "
        "before the trade they are compared with.</li>",
    ]
    facts: list[tuple[str, str]] = [("CREDENCE version", r.version), ("Data", r.data_source)]
    if models is not None:
        p = models.periods
        facts += [
            (
                "Time split",
                f"warm-up to {p.warmup} · train to {p.train_end} · "
                f"validation to {p.valid_end} · test to {p.as_of}",
            ),
            (
                "ML correction (LightGBM)",
                f"{'on' if models.gate.enabled else 'off'}: validation gain "
                f"{models.gate.gain:+.1%} (needs ≥ 2%)",
            ),
        ]
    facts += [(f"SHA-256 · {k}", v[:16] + "…") for k, v in r.input_fingerprint.items()]
    dl = "".join(f"<dt>{_e(k)}</dt><dd>{_e(v)}</dd>" for k, v in facts)
    return _section("Method and reproducibility", "", f"<ul>{''.join(items)}</ul><dl>{dl}</dl>")


_CSS = """
:root{color-scheme:light}
*{box-sizing:border-box}
body{margin:0;background:#f9f9f9;color:#191919;
  font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1120px;margin:0 auto;padding:32px 24px 64px}
header h1{font-size:28px;margin:0 0 4px;letter-spacing:.02em}
header p{margin:0;color:#666}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin:24px 0}
.tile,section,.notice{background:#fff;border:1px solid rgba(11,11,11,.10);border-radius:8px}
.tile{padding:16px 18px}
.tile .label{color:#666;font-size:13px}
.tile .value{font-size:30px;font-weight:600;margin:4px 0}
.tile .note{color:#666;font-size:13px}
section{padding:20px 22px;margin:16px 0}
section h2{font-size:18px;margin:0 0 6px}
.lead{color:#444;margin:0 0 12px;max-width:85ch}
.notice{padding:16px 18px;margin:16px 0;border-left:4px solid #f2a600}
table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}
th,td{padding:6px 10px;border-bottom:1px solid #e7e7e7;text-align:left;white-space:nowrap}
th.num{text-align:right}
th{color:#666;font-weight:600;position:sticky;top:0;background:#fff}
td.num{text-align:right;font-variant-numeric:tabular-nums}
details{margin-top:8px}
summary{cursor:pointer;color:#1b64be;font-size:13px}
.controls{display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin:8px 0}
.controls input[type=search]{padding:7px 10px;border:1px solid #c2c2c2;border-radius:6px;
  min-width:260px;font:inherit}
#count{color:#666;font-size:13px}
.scroll{max-height:520px;overflow:auto;border:1px solid #e7e7e7;border-radius:6px}
.vals td:nth-child(10){font-weight:600}
dl{display:grid;grid-template-columns:max-content 1fr;gap:4px 16px;font-size:13px;color:#444}
dt{color:#666}
dd{margin:0;word-break:break-all}
code{background:#f3f3f3;padding:1px 4px;border-radius:4px}
footer{color:#666;font-size:12px;margin-top:24px}
"""

_JS = """
(function(){
  var q=document.getElementById('q'), rv=document.getElementById('review'),
      c=document.getElementById('count'), rows=document.querySelectorAll('table.vals tbody tr');
  if(!q) return;
  function f(){var t=q.value.toLowerCase(), n=0;
    rows.forEach(function(r){var s=r.textContent.toLowerCase();
      var ok=(!t||s.indexOf(t)>=0)&&(!rv.checked||s.indexOf('review')>=0);
      r.style.display=ok?'':'none'; if(ok) n++;});
    c.textContent=n.toLocaleString()+' bonds';}
  q.addEventListener('input',f); rv.addEventListener('change',f);
})();
"""


def _page(r: ReportInputs, as_of: str, body: str) -> str:
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>CREDENCE valuation report · {_e(as_of)}</title>"
        f"<style>{_CSS}</style><script>{get_plotlyjs()}</script></head><body><main>"
        "<header><h1>CREDENCE</h1>"
        f"<p>Valuation report for illiquid corporate bonds · as of <strong>{_e(as_of)}</strong> "
        f"· {_e(r.data_source)}</p></header>"
        f"{body}"
        "<footer>Spreads in basis points (1 bp = 0.01%). Prices are clean, per ₹100 face value. "
        "Ranges are where a marketable-size trade would print today with the stated "
        "probability.</footer>"
        f"</main><script>{_JS}</script></body></html>\n"
    )
