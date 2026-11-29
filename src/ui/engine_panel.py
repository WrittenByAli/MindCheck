"""Streamlit engine counterplay panel (Task 2.6, Subtasks 2.6.2–2.6.3).

Renders Tab 3 of the main app: Stockfish defensive move recommendations with
strategic disruption notes and the threat delta display.

All engine output is explicitly disclaimed as post-game study material, never
presented as a guaranteed counter-plan.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

from typing import List, Optional

import chess
import streamlit as st

from src.utils.stockfish_client import (
    EngineCandidateMove,
    StockfishAnalyzer,
    ThreatDelta,
)

__all__ = ["render_engine_panel", "get_stockfish_analyzer"]


@st.cache_resource(show_spinner="Loading Stockfish engine…")
def get_stockfish_analyzer() -> StockfishAnalyzer:
    """Singleton engine instance per Streamlit session."""
    return StockfishAnalyzer()


def _fmt_eval(candidate: EngineCandidateMove) -> str:
    if candidate.is_mate and candidate.mate_moves is not None:
        sign = "+" if candidate.mate_moves > 0 else "-"
        return f"{sign}M{abs(candidate.mate_moves)}"
    if candidate.eval_cp is not None:
        return f"{candidate.eval_cp / 100:+.2f}"
    return "?"


def render_engine_panel(
    board: chess.Board,
    detected_plan: str,
    attacker_color: chess.Color,
) -> None:
    """Render the engine counterplay tab.

    Args:
        board:          Current board position (defender to move).
        detected_plan:  Attacker's active plan label.
        attacker_color: Side executing the detected plan.
    """
    analyzer: StockfishAnalyzer = get_stockfish_analyzer()

    # ── Engine availability notice ────────────────────────────────────────────
    if not analyzer.is_available:
        st.info(f"ℹ️ {analyzer.unavailable_reason}")
        st.caption(
            "To enable engine analysis, install Stockfish and place the binary at "
            "`stockfish/stockfish.exe` (Windows) or ensure `stockfish` is on PATH."
        )
        return

    st.success("✅ Stockfish engine active")

    defender_name = "Black" if attacker_color == chess.WHITE else "White"
    st.markdown(
        f"**Defensive suggestions for {defender_name}** against "
        f"opponent's **{detected_plan.replace('_', ' ')}** plan"
    )

    # ── Run analysis ──────────────────────────────────────────────────────────
    # Only analyse when it is the defender's turn
    if board.turn != (not attacker_color):
        st.info(
            "Engine analysis shown when it is the defender's turn to move. "
            "Navigate to a ply where the defender is on move."
        )
        return

    with st.spinner("Analysing defensive options…"):
        candidates: List[EngineCandidateMove] = analyzer.analyze_defense(
            board,
            detected_plan=detected_plan,
        )
        delta: Optional[ThreatDelta] = analyzer.compute_threat_delta(board, candidates)

    if not candidates:
        st.warning("Engine returned no candidates for this position.")
        return

    # ── Candidate move cards ──────────────────────────────────────────────────
    st.subheader("Top Defensive Moves")

    for rank, cand in enumerate(candidates, start=1):
        eval_str = _fmt_eval(cand)
        disruption = cand.strategic_disruption_note

        with st.container():
            col_rank, col_move, col_eval, col_note = st.columns([0.4, 1.2, 0.8, 4])
            with col_rank:
                st.markdown(f"**#{rank}**")
            with col_move:
                st.markdown(f"`{cand.move_san}`")
            with col_eval:
                colour = "#2ecc71" if (cand.eval_cp or 0) >= 0 else "#e74c3c"
                st.markdown(
                    f"<span style='color:{colour};font-weight:700'>{eval_str}</span>",
                    unsafe_allow_html=True,
                )
            with col_note:
                if disruption:
                    st.markdown(f"💡 {disruption}")
                else:
                    st.markdown(
                        "<span style='color:#7f8c8d'>Best engine move</span>",
                        unsafe_allow_html=True,
                    )
        st.divider()

    # ── Threat delta ──────────────────────────────────────────────────────────
    if delta is not None:
        st.subheader("Threat Delta")
        col_a, col_b, col_c = st.columns([1, 1, 2])
        with col_a:
            sign_colour = "#2ecc71" if delta.delta_cp >= 0 else "#e74c3c"
            st.markdown(
                f"<div style='font-size:1.4rem;font-weight:700;color:{sign_colour}'>"
                f"Δ {delta.delta_cp / 100:+.2f}</div>",
                unsafe_allow_html=True,
            )
            st.caption("centipawns (proactive − passive)")
        with col_b:
            st.metric(
                "Proactive",
                f"{(delta.proactive_eval_cp or 0) / 100:+.2f}",
                label_visibility="visible",
            )
            st.caption(f"`{delta.proactive_san}`")
        with col_c:
            st.markdown(delta.interpretation)

    # ── Disclaimer (spec requirement) ────────────────────────────────────────
    st.caption(
        "⚠️ Engine-assisted suggestion for post-game study; " "not a guaranteed counter-plan."
    )
