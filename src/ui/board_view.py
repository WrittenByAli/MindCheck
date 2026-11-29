"""SVG chessboard renderer with strategic overlays (Task 2.5, Subtask 2.5.1).

Generates a ``python-chess`` SVG board enriched with:
  - Green arrow on the last move.
  - Translucent cyan arrows on the 2–3 prior history moves.
  - Gold highlight on occupied outpost squares.
  - Crimson highlight on the opponent-king quadrant when K_STORM is active.
  - Purple border highlight on open-file penetration squares.

Rendered via ``st.components.v1.html()`` so the full SVG is embedded inline
at exactly 450 × 450 px; the wrapper ``<div>`` clips it cleanly.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import chess
import chess.svg
import streamlit as st
import streamlit.components.v1 as components

from src.rules.fact_extractor import ExtractedBoardFacts

__all__ = [
    "render_svg_board",
    "build_overlay_data",
]

# ── Colour constants (spec §2.5.1) ────────────────────────────────────────────
_ARROW_LAST   = "#2ecc71"        # solid green — last move
_ARROW_HIST   = "#3498db88"      # translucent cyan — history
_SQ_OUTPOST   = "#f1c40f"        # gold — outpost
_SQ_STORM     = "#e74c3c"        # crimson — king-storm target
_SQ_OPENFILE  = "#9b59b6"        # purple — open file


# ── Overlay builder ───────────────────────────────────────────────────────────

def build_overlay_data(
    board: chess.Board,
    history_moves: List[chess.Move],
    active_plan: str,
    facts: Optional[ExtractedBoardFacts],
    attacker: chess.Color,
) -> tuple[List[chess.svg.Arrow], Dict[chess.Square, str]]:
    """Compute arrows and square highlights for the current position.

    Args:
        board:          Current board.
        history_moves:  Moves played in the last 8 plies (oldest first, newest last).
        active_plan:    Active plan label (e.g. ``"OUTPOST"``).
        facts:          Extracted board facts; ``None`` → no highlights.
        attacker:       Side whose perspective is shown.

    Returns:
        (arrows, fill_squares)
        ``arrows``       – list of :class:`chess.svg.Arrow` objects.
        ``fill_squares`` – dict mapping square → CSS colour string.
    """
    arrows: List[chess.svg.Arrow] = []
    fills: Dict[chess.Square, str] = {}

    # Last move — solid green arrow
    if history_moves:
        last = history_moves[-1]
        arrows.append(chess.svg.Arrow(last.from_square, last.to_square, color=_ARROW_LAST))

    # 2–3 prior history moves — translucent cyan
    for move in history_moves[-4:-1]:
        arrows.append(chess.svg.Arrow(move.from_square, move.to_square, color=_ARROW_HIST))

    if facts is None:
        return arrows, fills

    # Outpost highlights
    outposts = (
        facts.white_occupied_outposts if attacker == chess.WHITE
        else facts.black_occupied_outposts
    )
    for sq in outposts[:3]:
        fills[sq] = _SQ_OUTPOST

    # King-storm target quadrant (squares near opponent king)
    if active_plan == "K_STORM":
        opp_king = board.king(not attacker)
        if opp_king is not None:
            kf, kr = chess.square_file(opp_king), chess.square_rank(opp_king)
            for df in (-1, 0, 1):
                for dr in (-1, 0, 1):
                    sq = chess.square(
                        max(0, min(7, kf + df)),
                        max(0, min(7, kr + dr)),
                    )
                    if sq not in fills:
                        fills[sq] = _SQ_STORM

    # Open-file penetration squares (7th rank squares on open files)
    for f in facts.open_files[:3]:
        rank_7th = 6 if attacker == chess.WHITE else 1
        sq = chess.square(f, rank_7th)
        if sq not in fills:
            fills[sq] = _SQ_OPENFILE

    return arrows, fills


# ── Main renderer ─────────────────────────────────────────────────────────────

def render_svg_board(
    board: chess.Board,
    last_move: Optional[chess.Move] = None,
    history_moves: Optional[List[chess.Move]] = None,
    highlight_squares: Optional[Dict[chess.Square, str]] = None,
    flipped: bool = False,
    size: int = 450,
) -> None:
    """Render the board SVG inside a Streamlit HTML component.

    Args:
        board:             Current position.
        last_move:         Last played move (shown as green arrow).
        history_moves:     Recent move history for translucent cyan arrows.
        highlight_squares: Dict of square → CSS colour overrides (pre-built by
                           :func:`build_overlay_data` or caller).
        flipped:           Render from Black's perspective when ``True``.
        size:              Board pixel size (default 450).
    """
    history_moves = history_moves or []
    highlight_squares = highlight_squares or {}

    arrows: List[chess.svg.Arrow] = []
    # Last move arrow
    if last_move:
        arrows.append(chess.svg.Arrow(last_move.from_square, last_move.to_square, color=_ARROW_LAST))
    # History arrows (up to 3 prior moves excluding last)
    for mv in history_moves[-4:-1] if last_move else history_moves[-3:]:
        arrows.append(chess.svg.Arrow(mv.from_square, mv.to_square, color=_ARROW_HIST))

    svg_str = chess.svg.board(
        board,
        arrows=arrows,
        fill=highlight_squares,
        size=size,
        flipped=flipped,
        coordinates=True,
    )

    components.html(
        f"""
        <div style="display:flex;justify-content:center;align-items:center;">
          {svg_str}
        </div>
        """,
        height=size + 10,
        scrolling=False,
    )
