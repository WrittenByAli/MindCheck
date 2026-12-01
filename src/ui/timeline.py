"""Whole-game plan views (Task 2.5, Subtask 2.5.3).

* :func:`render_plan_segments` — one bar per side showing which plan the temporal
  tracker held on each of that side's turns.
* :func:`render_plan_timeline` — compact line chart of the plan scores across one
  side's turns, with a marker at the current position.

Plain inline HTML/SVG (no charting dependency), themed through the CSS variables
in :mod:`src.ui.style`. Games longer than 150 turns are downsampled.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, NamedTuple, Sequence

import chess
import streamlit as st

if TYPE_CHECKING:
    from src.ui.inference_runner import PlyAnalysis

from src.tracking.fusion import PLAN_LABELS
from src.ui.charts import PLAN_COLOURS

__all__ = [
    "PlanSegment",
    "plan_segments",
    "plan_segments_html",
    "render_plan_segments",
    "render_plan_timeline",
]

_MAX_POINTS = 150  # downsample above this ply count
_HEIGHT = 160  # SVG viewBox height
_WIDTH = 680  # SVG viewBox width
_PAD_L = 32  # left padding (y-axis labels)
_PAD_R = 10
_PAD_T = 10
_PAD_B = 20  # bottom padding (x-axis labels)
_LABEL_MIN_SHARE = 0.14  # narrower segments carry their name in the tooltip only


class PlanSegment(NamedTuple):
    """A run of one side's consecutive turns with the same active plan."""

    plan: str
    turns: int
    first_ply: int
    last_ply: int


def plan_segments(analysis: Sequence["PlyAnalysis"], color: chess.Color) -> List[PlanSegment]:
    """Runs of the tracker's active plan over ``color``'s turns, in game order."""
    segments: List[PlanSegment] = []
    for pa in analysis:
        if pa.color != color:
            continue
        state = pa.white_state if color == chess.WHITE else pa.black_state
        plan = state.active_plan
        if segments and segments[-1].plan == plan:
            last = segments[-1]
            segments[-1] = PlanSegment(plan, last.turns + 1, last.first_ply, pa.ply)
        else:
            segments.append(PlanSegment(plan, 1, pa.ply, pa.ply))
    return segments


def _marker(segments: Sequence[PlanSegment], current_ply: int) -> str:
    """Vertical line after the turns already reached at ``current_ply``."""
    total = sum(s.turns for s in segments)
    done = 0.0
    for seg in segments:
        if current_ply >= seg.last_ply:
            done += seg.turns
        elif current_ply >= seg.first_ply:
            span = max(seg.last_ply - seg.first_ply, 1)
            done += seg.turns * (current_ply - seg.first_ply) / span
    if not total or done <= 0:
        return ""
    return f"<div class='mc-seg-now' style='left:calc({100 * done / total:.1f}% - 2px)'></div>"


def plan_segments_html(analysis: Sequence["PlyAnalysis"], current_ply: int) -> str:
    """Both sides' tracker timelines plus a legend of the plans that appear."""
    rows: List[str] = []
    present: List[str] = []
    for name, color in (("White", chess.WHITE), ("Black", chess.BLACK)):
        segments = plan_segments(analysis, color)
        total = sum(s.turns for s in segments)
        cells = []
        for seg in segments:
            if seg.plan not in present:
                present.append(seg.plan)
            share = seg.turns / total
            text = seg.plan.replace("_", " ") if share >= _LABEL_MIN_SHARE else ""
            tip = f"{name}: {seg.plan}, plies {seg.first_ply}-{seg.last_ply}"
            cells.append(
                f"<div class='mc-seg mc-p-{seg.plan}' style='width:{100 * share:.2f}%' "
                f"title='{tip}'>{text}</div>"
            )
        rows.append(
            f"<div class='mc-seg-row'><span class='who'>{name}</span>"
            f"<div class='mc-seg-bar' role='img' aria-label='{name} plan timeline'>"
            f"{''.join(cells)}{_marker(segments, current_ply)}</div></div>"
        )
    legend = "".join(
        f"<span class='mc-p-{plan}'><i></i>{plan}</span>" for plan in PLAN_LABELS if plan in present
    )
    return "".join(rows) + f"<div class='mc-legend'>{legend}</div>"


def render_plan_segments(analysis: Sequence["PlyAnalysis"], current_ply: int) -> None:
    st.markdown(plan_segments_html(analysis, current_ply), unsafe_allow_html=True)


def _build_series(
    full_analysis: List["PlyAnalysis"],
) -> Dict[str, List[float]]:
    """Extract per-label hybrid probability series from full analysis."""
    series: Dict[str, List[float]] = {label: [] for label in PLAN_LABELS}
    for pa in full_analysis:
        for label in PLAN_LABELS:
            series[label].append(pa.fused.hybrid_scores.get(label, 0.0))
    return series


def _downsample(values: List[float], max_pts: int) -> List[float]:
    """Thin a series to at most ``max_pts`` points (uniform stride)."""
    n = len(values)
    if n <= max_pts:
        return values
    stride = n / max_pts
    return [values[int(i * stride)] for i in range(max_pts)]


def _polyline(xs: List[float], ys: List[float]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))


def render_plan_timeline(
    full_analysis: List["PlyAnalysis"],
    current_ply: int,
) -> None:
    """Render the plan-score line chart as an inline SVG.

    Args:
        full_analysis: :class:`~src.ui.inference_runner.PlyAnalysis` objects to plot
                       (the app passes one side's turns).
        current_ply:   Index into ``full_analysis`` of the current position.
    """
    if not full_analysis:
        st.info("No analysis data yet.")
        return

    n = len(full_analysis)
    series = _build_series(full_analysis)
    n_pts = min(n, _MAX_POINTS)
    sampled = {label: _downsample(series[label], n_pts) for label in PLAN_LABELS}

    plot_w = _WIDTH - _PAD_L - _PAD_R
    plot_h = _HEIGHT - _PAD_T - _PAD_B

    def px_x(idx: int) -> float:
        return _PAD_L + (idx / max(n_pts - 1, 1)) * plot_w

    def px_y(val: float) -> float:
        return _PAD_T + (1.0 - val) * plot_h

    xs = [px_x(i) for i in range(n_pts)]
    lines_svg = "".join(
        f'<polyline points="{_polyline(xs, [px_y(v) for v in sampled[label]])}" fill="none" '
        f'stroke="{PLAN_COLOURS.get(label, "#aaaaaa")}" stroke-width="1.8" />'
        for label in PLAN_LABELS
    )

    scrub_x = px_x(max(0, min(current_ply, n_pts - 1)))
    scrub_svg = (
        f'<line x1="{scrub_x:.1f}" y1="{_PAD_T}" x2="{scrub_x:.1f}" y2="{_PAD_T + plot_h}" '
        'style="stroke:var(--mc-text,#888)" stroke-width="1.2" stroke-dasharray="4,3" />'
    )
    text_style = 'style="fill:var(--mc-faint,#888)" font-size="9"'
    tick_step = max(1, n // 8)
    ticks_svg = "".join(
        f'<text x="{_PAD_L + (i / max(n - 1, 1)) * plot_w:.1f}" y="{_HEIGHT - 4}" '
        f'{text_style} text-anchor="middle">{i + 1}</text>'
        for i in range(0, n, tick_step)
    )
    y_labels_svg = "".join(
        f'<text x="{_PAD_L - 4}" y="{px_y(pct / 100) + 3:.1f}" {text_style} '
        f'text-anchor="end">{pct}</text>'
        for pct in (100, 50, 0)
    )
    axis_svg = "".join(
        f'<line x1="{_PAD_L}" y1="{px_y(pct / 100):.1f}" x2="{_WIDTH - _PAD_R}" '
        f'y2="{px_y(pct / 100):.1f}" style="stroke:var(--mc-border,#555)" stroke-width="1"/>'
        for pct in (50, 0)
    )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_WIDTH} {_HEIGHT}" '
        'role="img" aria-label="Plan scores over time" style="width:100%;display:block">'
        f"{axis_svg}{lines_svg}{scrub_svg}{ticks_svg}{y_labels_svg}</svg>"
    )
    legend = "".join(f"<span class='mc-p-{label}'><i></i>{label}</span>" for label in PLAN_LABELS)
    st.markdown(f"{svg}<div class='mc-legend'>{legend}</div>", unsafe_allow_html=True)
    st.caption(f"Plan scores (%) over {n} turns · dashed line = current position")
