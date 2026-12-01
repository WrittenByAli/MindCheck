"""Interactive move-by-move navigator widget (Task 2.4, Subtask 2.4.3).

Renders five navigation buttons (|< < Prev Play/Pause Next > >|), a ply
slider, and the current move label. The slider's session-state key is the
single source of truth; buttons change it through callbacks, which run before
the slider is drawn, so a click is never overwritten by the slider's old value.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import time
from typing import List

import streamlit as st

__all__ = ["render_move_navigator", "set_ply"]

_SLIDER_KEY = "nav_slider"


def set_ply(ply: int, total_plies: int) -> None:
    """Move to *ply* (clamped) and stop auto-play. Safe to call from callbacks."""
    ply = max(0, min(int(ply), total_plies))
    st.session_state["current_ply"] = ply
    st.session_state[_SLIDER_KEY] = ply
    st.session_state["is_playing"] = False


def _on_slider_change() -> None:
    st.session_state["current_ply"] = int(st.session_state[_SLIDER_KEY])
    st.session_state["is_playing"] = False


def _toggle_play() -> None:
    st.session_state["is_playing"] = not st.session_state.get("is_playing", False)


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

    ply = max(0, min(int(st.session_state.get("current_ply", 0)), total_plies))
    st.session_state["current_ply"] = ply
    if st.session_state.get(_SLIDER_KEY) != ply:
        st.session_state[_SLIDER_KEY] = ply

    c1, c2, c3, c4, c5 = st.columns([1, 1, 1.5, 1, 1])
    c1.button(
        "|◀",
        key="nav_start",
        help="Start of game",
        width="stretch",
        on_click=set_ply,
        args=(0, total_plies),
    )
    c2.button(
        "◀ Prev",
        key="nav_prev",
        help="Previous move",
        width="stretch",
        on_click=set_ply,
        args=(ply - 1, total_plies),
    )
    playing = bool(st.session_state.get("is_playing", False))
    c3.button(
        "⏸ Pause" if playing else "▶ Play",
        key="nav_play",
        type="primary",
        width="stretch",
        on_click=_toggle_play,
    )
    c4.button(
        "Next ▶",
        key="nav_next",
        help="Next move",
        width="stretch",
        on_click=set_ply,
        args=(ply + 1, total_plies),
    )
    c5.button(
        "▶|",
        key="nav_end",
        help="End of game",
        width="stretch",
        on_click=set_ply,
        args=(total_plies, total_plies),
    )

    st.slider(
        "Move",
        min_value=0,
        max_value=total_plies,
        format="Ply %d",
        key=_SLIDER_KEY,
        label_visibility="collapsed",
        on_change=_on_slider_change,
    )

    if ply == 0:
        st.caption("**Starting position** (before move 1)")
    elif ply <= len(move_entries):
        entry = move_entries[ply - 1]
        full_move = (ply + 1) // 2
        side = "White" if ply % 2 == 1 else "Black"
        dots = "." if side == "White" else "..."
        st.caption(f"**Move {full_move}{dots} {entry.san}** ({side})")

    if st.session_state.get("is_playing", False):
        if ply >= total_plies:
            st.session_state["is_playing"] = False
        else:
            time.sleep(1.5)
            st.session_state["current_ply"] = ply + 1  # slider syncs at the top of the rerun
            st.rerun()
