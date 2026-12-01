"""Whole-game plan evolution timeline (Task 2.5, Subtask 2.5.3).

Renders a compact multi-line chart of hybrid probabilities across all plies,
with a vertical marker at the current ply and onset/shift annotations.

Uses only standard Streamlit + a minimal inline SVG approach so there is no
dependency on Plotly or Altair.  For large games (> 150 plies) the SVG is
downsampled to keep render time under 50 ms.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List

import streamlit as st

if TYPE_CHECKING:
    from src.ui.inference_runner import PlyAnalysis

from src.tracking.fusion import PLAN_LABELS
from src.ui.charts import PLAN_COLOURS

__all__ = ["render_plan_timeline"]

_MAX_POINTS = 150  # downsample above this ply count
_HEIGHT = 160  # SVG canvas height px
_WIDTH = 680  # SVG canvas width px
_PAD_L = 32  # left padding (y-axis labels)
_PAD_R = 10
_PAD_T = 10
_PAD_B = 20  # bottom padding (x-axis labels)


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
    """Render the whole-game plan timeline as an inline SVG.

    Args:
        full_analysis: List of :class:`~src.ui.inference_runner.PlyAnalysis`
                       objects for every ply in the game (from
                       :func:`~src.ui.inference_runner.run_full_game_analysis`).
        current_ply:   The ply index currently shown (0-based index into
                       ``full_analysis``).
    """
    if not full_analysis:
        st.info("No analysis data yet.")
        return

    n = len(full_analysis)
    series = _build_series(full_analysis)

    # Downsample all series together
    n_pts = min(n, _MAX_POINTS)
    sampled: Dict[str, List[float]] = {}
    for label in PLAN_LABELS:
        sampled[label] = _downsample(series[label], n_pts)

    # Map ply index → x pixel
    plot_w = _WIDTH - _PAD_L - _PAD_R
    plot_h = _HEIGHT - _PAD_T - _PAD_B

    def px_x(idx: int) -> float:
        return _PAD_L + (idx / max(n_pts - 1, 1)) * plot_w

    def px_y(val: float) -> float:
        return _PAD_T + (1.0 - val) * plot_h

    xs = [px_x(i) for i in range(n_pts)]

    # Build polylines
    lines_svg = ""
    for label in PLAN_LABELS:
        colour = PLAN_COLOURS.get(label, "#aaaaaa")
        ys = [px_y(v) for v in sampled[label]]
        pts = _polyline(xs, ys)
        lines_svg += (
            f'<polyline points="{pts}" '
            f'fill="none" stroke="{colour}" stroke-width="1.5" '
            f'stroke-opacity="0.85" />\n'
        )

    # Current-ply vertical marker
    scrub_x = px_x(min(current_ply, n_pts - 1))
    scrub_svg = (
        f'<line x1="{scrub_x:.1f}" y1="{_PAD_T}" '
        f'x2="{scrub_x:.1f}" y2="{_PAD_T + plot_h}" '
        f'stroke="#ecf0f1" stroke-width="1.5" stroke-dasharray="4,3" />'
    )

    # X-axis tick marks (every ~20 plies)
    tick_step = max(1, n // 8)
    ticks_svg = ""
    for i in range(0, n, tick_step):
        tx = _PAD_L + (i / max(n - 1, 1)) * plot_w
        ticks_svg += (
            f'<text x="{tx:.1f}" y="{_HEIGHT - 4}" '
            f'fill="#7f8c8d" font-size="9" text-anchor="middle">{i}</text>'
        )

    # Y-axis labels
    y_labels_svg = ""
    for pct in (100, 50, 0):
        yy = px_y(pct / 100)
        y_labels_svg += (
            f'<text x="{_PAD_L - 3}" y="{yy + 3:.1f}" '
            f'fill="#7f8c8d" font-size="9" text-anchor="end">{pct}</text>'
        )

    # Axis lines
    axis_svg = (
        f'<line x1="{_PAD_L}" y1="{_PAD_T}" '
        f'x2="{_PAD_L}" y2="{_PAD_T + plot_h}" '
        f'stroke="#2c3e50" stroke-width="1"/>'
        f'<line x1="{_PAD_L}" y1="{_PAD_T + plot_h}" '
        f'x2="{_WIDTH - _PAD_R}" y2="{_PAD_T + plot_h}" '
        f'stroke="#2c3e50" stroke-width="1"/>'
    )

    # Legend (compact, right-aligned)
    legend_items = ""
    for i, label in enumerate(PLAN_LABELS):
        lx = _PAD_L + (i % 3) * 120 + 20
        ly = _PAD_T + (i // 3) * 14
        colour = PLAN_COLOURS.get(label, "#aaaaaa")
        short = label.replace("_", " ")
        legend_items += (
            f'<circle cx="{lx}" cy="{ly - 4}" r="4" fill="{colour}" />'
            f'<text x="{lx + 7}" y="{ly}" fill="#bdc3c7" font-size="9">{short}</text>'
        )

    svg = f"""
    <svg xmlns="http://www.w3.org/2000/svg"
         width="{_WIDTH}" height="{_HEIGHT}"
         style="background:#1a252f;border-radius:6px;display:block;margin:auto;">
      {axis_svg}
      {lines_svg}
      {scrub_svg}
      {ticks_svg}
      {y_labels_svg}
      <g transform="translate(0,{_HEIGHT - _PAD_B - 25})">{legend_items}</g>
    </svg>
    """

    # One line: indented lines after a newline would be rendered as a Markdown code block.
    st.markdown(" ".join(svg.split()), unsafe_allow_html=True)
    st.caption(f"Plan evolution · {n} plies · vertical line = current position")
