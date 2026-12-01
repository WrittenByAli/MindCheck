"""Probability bar charts and plan badges for MindCheck (Task 2.5, Subtask 2.5.2).

Provides:
  - ``render_plan_badge()``:  Coloured status chip (Active / In Transition / Abstained).
  - ``render_probability_bars()``:  Horizontal bar chart for all 6 plan classes with
    colour coding and an abstention-threshold dashed line.

Both functions render via native Streamlit widgets (no external charting lib needed).

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

from typing import Dict

import streamlit as st

__all__ = [
    "render_plan_badge",
    "render_probability_bars",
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


def render_probability_bars(
    hybrid_scores: Dict[str, float],
    predicted_class: str,
    is_abstained: bool,
    conf_threshold: float = _CONF_THRESHOLD,
    title: str = "Hybrid prediction scores",
) -> None:
    """Render a horizontal bar chart for all 6 plan classes.

    Each bar uses the plan's accent colour and is proportional to the hybrid
    score (0–1).  The winning class gets a bold label.  A dashed line at
    ``conf_threshold`` indicates the abstention gate.

    Args:
        hybrid_scores:   Dict mapping plan label → hybrid probability (sum ≈ 1.0).
        predicted_class: The class selected by the fusion engine.
        is_abstained:    Whether the abstention gate fired.
        conf_threshold:  Confidence threshold shown as dashed reference line.
        title:           Caption above the bars (name the model that produced them).
    """
    from src.tracking.fusion import PLAN_LABELS

    st.markdown(
        "<p style='font-size:0.8rem;color:#95a5a6;margin-bottom:2px;'>" f"{title}" "</p>",
        unsafe_allow_html=True,
    )

    max_score = max(hybrid_scores.values()) if hybrid_scores else 1.0

    for label in PLAN_LABELS:
        score = hybrid_scores.get(label, 0.0)
        colour = PLAN_COLOURS.get(label, "#bdc3c7")
        is_winner = (label == predicted_class) and not is_abstained

        display = label.replace("_", " ")
        pct = int(score * 100)

        label_style = (
            "font-weight:700;font-size:0.85rem;"
            if is_winner
            else "font-weight:400;font-size:0.82rem;color:#bdc3c7;"
        )

        bar_width_pct = score / max_score * 100 if max_score > 0 else 0

        st.markdown(
            f"""
            <div style="margin-bottom:6px;">
              <div style="display:flex;justify-content:space-between;margin-bottom:1px;">
                <span style="{label_style}">{display}</span>
                <span style="font-size:0.78rem;color:#95a5a6;">{pct}%</span>
              </div>
              <div style="
                background:#2c3e50;border-radius:4px;height:10px;
                position:relative;overflow:hidden;
              ">
                <div style="
                  width:{bar_width_pct:.1f}%;height:100%;
                  background:{colour};border-radius:4px;
                  transition:width 0.3s ease;
                "></div>
                <!-- abstention threshold marker -->
                <div style="
                  position:absolute;top:0;bottom:0;
                  left:{conf_threshold / max_score * 100 if max_score > 0 else conf_threshold * 100:.1f}%;
                  width:2px;background:rgba(255,255,255,0.4);
                "></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Legend
    threshold_pct = int(conf_threshold * 100)
    st.markdown(
        f"<p style='font-size:0.72rem;color:#7f8c8d;margin-top:4px;'>"
        f"Dashed line = abstention gate ({threshold_pct}% confidence threshold)"
        f"</p>",
        unsafe_allow_html=True,
    )
