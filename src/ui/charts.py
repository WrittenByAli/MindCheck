"""Probability bar charts and plan badges for MindCheck (Task 2.5, Subtask 2.5.2).

Provides:
  - ``render_plan_badge()``:  Coloured status chip (Active / In Transition / Abstained).
  - ``render_probability_bars()``:  Horizontal bar chart for all 6 plan classes with
    colour coding and an abstention-threshold dashed line.

Both functions render via native Streamlit widgets (no external charting lib needed).

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import html
from typing import Dict

import streamlit as st

__all__ = [
    "render_plan_badge",
    "render_probability_bars",
    "probability_bars_html",
    "PLAN_COLOURS",
]

# ── Per-plan accent colours (mirror app.py banner colours) ───────────────────
PLAN_COLOURS: Dict[str, str] = {
    "K_STORM": "#e74c3c",  # crimson
    "Q_EXP": "#3498db",  # blue
    "OUTPOST": "#f1c40f",  # gold
    "ROOK_FILE": "#9b59b6",  # purple
    "CHAIN_UNDERMINE": "#e67e22",  # orange
    "NO_PLAN": "#7f8c8d",  # grey
}

# Confidence threshold below which the system abstains
_CONF_THRESHOLD = 0.40


def render_plan_badge(
    predicted_class: str,
    is_abstained: bool,
    is_transitioning: bool = False,
) -> None:
    """Render a coloured pill badge below the plan label.

    States:
      - ``Active``       — a non-abstained plan is confirmed.
      - ``In Transition``— plan is in the hysteresis window.
      - ``Abstained``    — confidence or margin gates fired.
    """
    if is_abstained:
        label = "Abstained"
        bg = "#7f8c8d"
        fg = "#ffffff"
    elif is_transitioning:
        label = "In Transition"
        bg = "#f39c12"
        fg = "#ffffff"
    else:
        label = "Active"
        bg = PLAN_COLOURS.get(predicted_class, "#2c3e50")
        fg = "#ffffff"

    plan_display = predicted_class.replace("_", " ")
    st.markdown(
        f"""
        <div style="display:flex;align-items:center;gap:10px;margin-bottom:4px;">
          <span style="font-size:1.3rem;font-weight:700;color:{PLAN_COLOURS.get(predicted_class,'#ecf0f1')}">
            {plan_display}
          </span>
          <span style="
            background:{bg};color:{fg};
            border-radius:12px;padding:2px 10px;
            font-size:0.75rem;font-weight:600;letter-spacing:0.04em;
          ">{label}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def probability_bars_html(
    hybrid_scores: Dict[str, float],
    predicted_class: str,
    is_abstained: bool,
    conf_threshold: float = _CONF_THRESHOLD,
    title: str = "Hybrid prediction scores",
) -> str:
    """Bars for all 6 plans, highest first; widths are the real probabilities.

    Styled by the classes in :mod:`src.ui.style`. The tick on each track marks
    the abstention gate at ``conf_threshold``.
    """
    from src.tracking.fusion import PLAN_LABELS

    gate = f"{conf_threshold * 100:.0f}%"
    rows = []
    for label in sorted(PLAN_LABELS, key=lambda lb: -hybrid_scores.get(lb, 0.0)):
        score = max(0.0, min(1.0, hybrid_scores.get(label, 0.0)))
        winner = " win" if label == predicted_class and not is_abstained else ""
        rows.append(
            f"<div class='mc-bar-row mc-p-{label}{winner}'><div class='top'>"
            f"<span>{label.replace('_', ' ')}</span>"
            f"<span class='mc-mono'>{score:.0%}</span></div>"
            f"<div class='mc-track'><div class='fill' style='width:{score * 100:.1f}%'></div>"
            f"<div class='gate' style='left:{gate}'></div></div></div>"
        )
    return (
        f"<div class='mc-bars'><div class='mc-faint'>{html.escape(title)}</div>"
        + "".join(rows)
        + f"<div class='mc-faint'>Tick on each bar = abstention gate ({gate} confidence "
        "threshold)</div></div>"
    )


def render_probability_bars(
    hybrid_scores: Dict[str, float],
    predicted_class: str,
    is_abstained: bool,
    conf_threshold: float = _CONF_THRESHOLD,
    title: str = "Hybrid prediction scores",
) -> None:
    """Render :func:`probability_bars_html` as its own block."""
    st.markdown(
        probability_bars_html(hybrid_scores, predicted_class, is_abstained, conf_threshold, title),
        unsafe_allow_html=True,
    )
