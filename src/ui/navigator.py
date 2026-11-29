"""Interactive move-by-move navigator widget (Task 2.4, Subtask 2.4.3).

Renders five navigation buttons (|< < Prev Play/Pause Next > >|), a ply
slider, and the current move label.  All controls write directly to
``st.session_state.current_ply``; the caller re-runs the app as normal.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import time
from typing import List

import chess
import chess.pgn
import streamlit as st

__all__ = ["render_move_navigator"]


def render_move_navigator(
    total_plies: int,
    move_entries: List,
) -> None:
    """Render navigation controls and update ``st.session_state.current_ply``.

    Args:
        total_plies:  Total number of half-moves in the game (len of move list).
        move_entries: List of ``MoveEntry`` objects from :func:`GameIndex.move_list`.
    """
    if total_plies == 0:
        st.info("No moves in this game.")
        return

    # Clamp current_ply to valid range
    ply = int(st.session_state.get("current_ply", 0))
    ply = max(0, min(ply, total_plies))
    st.session_state["current_ply"] = ply

    # ── Button row ────────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns([1, 1, 1.5, 1, 1])

    with c1:
        if st.button("|◀", key="nav_start", help="Start of game", use_container_width=True):
            st.session_state["current_ply"] = 0
            st.session_state["is_playing"] = False
            st.rerun()

    with c2:
        if st.button("◀ Prev", key="nav_prev", help="Previous move", use_container_width=True):
            st.session_state["current_ply"] = max(0, ply - 1)
            st.session_state["is_playing"] = False
            st.rerun()

    with c3:
        is_playing = bool(st.session_state.get("is_playing", False))
        label = "⏸ Pause" if is_playing else "▶ Play"
        if st.button(label, key="nav_play", use_container_width=True):
            st.session_state["is_playing"] = not is_playing
            st.rerun()

    with c4:
        if st.button("Next ▶", key="nav_next", help="Next move", use_container_width=True):
            st.session_state["current_ply"] = min(total_plies, ply + 1)
            st.session_state["is_playing"] = False
            st.rerun()

    with c5:
        if st.button("▶|", key="nav_end", help="End of game", use_container_width=True):
            st.session_state["current_ply"] = total_plies
            st.session_state["is_playing"] = False
            st.rerun()

    # ── Slider ────────────────────────────────────────────────────────────────
    slider_ply = st.slider(
        "Move",
        min_value=0,
        max_value=total_plies,
        value=st.session_state["current_ply"],
        format="Ply %d",
        key="nav_slider",
        label_visibility="collapsed",
    )
    if slider_ply != st.session_state["current_ply"]:
        st.session_state["current_ply"] = slider_ply
        st.session_state["is_playing"] = False
        st.rerun()

    # ── Current move label ────────────────────────────────────────────────────
    ply = st.session_state["current_ply"]
    if ply == 0:
        st.caption("**Starting position** (before move 1)")
    elif ply <= len(move_entries):
        entry = move_entries[ply - 1]
        full_move = (ply + 1) // 2
        side = "White" if ply % 2 == 1 else "Black"
        dots = "." if side == "White" else "..."
        st.caption(f"**Move {full_move}{dots} {entry.san}** ({side})")
    else:
        st.caption(f"**End of game** (ply {ply})")

    # ── Auto-play ─────────────────────────────────────────────────────────────
    if st.session_state.get("is_playing", False):
        if ply >= total_plies:
            st.session_state["is_playing"] = False
        else:
            time.sleep(1.5)
            st.session_state["current_ply"] = ply + 1
            st.rerun()
