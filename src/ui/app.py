"""MindCheck Streamlit interactive application (Task 2.4, Subtask 2.4.1).

Entry point:
    streamlit run src/ui/app.py

Layout:
  - Sidebar: game selector, model info, diagnostics.
  - Left column: SVG board with current position.
  - Right column: plan prediction scores, temporal state, explanation.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import chess
import chess.pgn
import chess.svg
import streamlit as st

from src.ui.game_loader import GameIndex, render_game_loader
from src.ui.navigator import render_move_navigator
from src.ui.inference_runner import (
    InferenceEngine,
    PlyAnalysis,
    get_inference_engine,
    run_full_game_analysis,
    PLAN_LABELS,
)

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="MindCheck - Chess Plan AI",
    layout="wide",
    page_icon="♟️",
)

# ── Session state initialisation (Subtask 2.4.1) ─────────────────────────────

def _init_state() -> None:
    defaults = {
        "current_ply":      0,
        "game_moves":       [],       # list of chess.Move
        "board_positions":  [],       # list of chess.Board (position after each ply)
        "board_fens":       (),       # tuple of FEN strings for cache key
        "game_metadata":    {},       # headers dict
        "game_id":          "",       # cache-invalidation key
        "is_playing":       False,
        "analysis_cache":   {},       # ply -> PlyAnalysis
        "full_analysis":    [],       # pre-computed list[PlyAnalysis]
        "analysis_ready":   False,
        "last_game_id":     "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ── Sidebar ───────────────────────────────────────────────────────────────────

game = render_game_loader()

engine: InferenceEngine = get_inference_engine()

# Model status badge
st.sidebar.markdown("---")
st.sidebar.subheader("Model")
if engine.model_available:
    st.sidebar.success("✅ Neural model loaded")
else:
    st.sidebar.error(f"⚠️ {engine.model_error}")
    st.sidebar.caption(
        "Predictions are **rule-engine only** and will not reflect neural inference. "
        "Ensure `models/checkpoints/mindcheck_final.pt` exists."
    )

# Diagnostic badge placeholder (filled per-ply later)
diag_placeholder = st.sidebar.empty()

# ── Load game into session state ──────────────────────────────────────────────

if game is not None:
    h = game.headers
    gid = f"{h.get('White','?')}_{h.get('Black','?')}_{h.get('Date','?')}"

    if gid != st.session_state["last_game_id"]:
        # New game loaded — rebuild positions list
        boards: list[chess.Board] = [game.board()]
        moves: list[chess.Move] = []
        board = game.board()
        for move in game.mainline_moves():
            board = board.copy()
            board.push(move)
            boards.append(board)
            moves.append(move)

        st.session_state["game_moves"]      = moves
        st.session_state["board_positions"] = boards
        st.session_state["board_fens"]      = tuple(b.fen() for b in boards)
        st.session_state["game_metadata"]   = dict(h)
        st.session_state["game_id"]         = gid
        st.session_state["current_ply"]     = 0
        st.session_state["is_playing"]      = False
        st.session_state["full_analysis"]   = []
        st.session_state["analysis_ready"]  = False
        st.session_state["last_game_id"]    = gid

    # Pre-compute full game analysis (cached by game_id)
    if not st.session_state["analysis_ready"] and len(st.session_state["board_fens"]) > 1:
        try:
            analysis_list = run_full_game_analysis(
                engine,
                st.session_state["game_id"],
                st.session_state["board_fens"],
            )
            st.session_state["full_analysis"]  = analysis_list
            st.session_state["analysis_ready"] = True
        except Exception as exc:
            st.warning(f"Analysis pre-computation failed: {exc}")

# ── Main layout ───────────────────────────────────────────────────────────────

st.title("♟️ MindCheck: History-Aware Chess Plan Recognition")

if game is None:
    st.info("Select a game from the sidebar to begin.")
    st.stop()

# Gather state
boards       = st.session_state["board_positions"]
moves        = st.session_state["game_moves"]
meta         = st.session_state["game_metadata"]
current_ply  = int(st.session_state["current_ply"])
total_plies  = len(moves)

# Build MoveEntry list for the navigator display label
from src.ui.game_loader import MoveEntry

move_entries: list[MoveEntry] = []
_b = game.board()
for _m in game.mainline_moves():
    _san = _b.san(_m)
    _b.push(_m)
    move_entries.append(
        MoveEntry(ply=_b.ply(), san=_san, uci=_m.uci(), fen=_b.fen())
    )

# ── Game metadata banner ──────────────────────────────────────────────────────

col_white, col_vs, col_black, col_event = st.columns([2, 0.5, 2, 3])
with col_white:
    elo_w = meta.get("WhiteElo", "")
    st.metric("White", meta.get("White", "?"), delta=f"Elo {elo_w}" if elo_w else None, delta_color="off")
with col_vs:
    st.markdown("<div style='text-align:center;font-size:1.4em;padding-top:0.5em'>vs</div>",
                unsafe_allow_html=True)
with col_black:
    elo_b = meta.get("BlackElo", "")
    st.metric("Black", meta.get("Black", "?"), delta=f"Elo {elo_b}" if elo_b else None, delta_color="off")
with col_event:
    st.caption(
        f"**{meta.get('Event', '?')}** · {meta.get('Date', '?')}  \n"
        f"Result: **{meta.get('Result', '*')}** · "
        f"{meta.get('Opening', meta.get('ECO', ''))}"
    )

st.divider()

# ── Navigator ─────────────────────────────────────────────────────────────────

render_move_navigator(total_plies, move_entries)

st.divider()

# ── Main columns ─────────────────────────────────────────────────────────────

col_board, col_analysis = st.columns([1, 1], gap="large")

# Current board
current_board = boards[min(current_ply, len(boards) - 1)]

with col_board:
    st.subheader("Board")

    # Highlight last move if available
    lastmove = moves[current_ply - 1] if current_ply > 0 else None
    svg = chess.svg.board(
        current_board,
        lastmove=lastmove,
        size=420,
        coordinates=True,
    )
    st.image(svg.encode(), use_container_width=False, width=420)

    # FEN display (collapsed)
    with st.expander("FEN", expanded=False):
        st.code(current_board.fen(), language=None)

# Analysis
with col_analysis:
    st.subheader("Plan Analysis")

    if current_ply == 0:
        st.info("Navigate to any move to see plan analysis.")
    elif not st.session_state["analysis_ready"]:
        st.info("Computing analysis…")
    else:
        full_analysis: list[PlyAnalysis] = st.session_state["full_analysis"]
        idx = current_ply - 1  # analysis list is 0-indexed, ply 1 → index 0

        if idx < len(full_analysis):
            pa: PlyAnalysis = full_analysis[idx]

            # Update diagnostic badge
            if pa.model_available:
                diag_placeholder.caption(f"⚡ {pa.inference_ms:.1f} ms/ply · Neural")
            else:
                diag_placeholder.caption(f"⚡ {pa.inference_ms:.1f} ms/ply · Rules only")

            if pa.error:
                st.warning(f"Inference error: {pa.error}")

            # ── Prediction badge ──────────────────────────────────────────
            pred_plan = pa.fused.predicted_class
            conf_pct  = round(pa.fused.confidence * 100)
            side_name = "White" if pa.color == chess.WHITE else "Black"

            badge_color = {
                "K_STORM":         "#e74c3c",
                "Q_EXP":           "#3498db",
                "OUTPOST":         "#27ae60",
                "ROOK_FILE":       "#8e44ad",
                "CHAIN_UNDERMINE": "#e67e22",
                "NO_PLAN":         "#7f8c8d",
            }.get(pred_plan, "#7f8c8d")

            st.markdown(
                f"<div style='background:{badge_color};color:white;padding:0.5em 1em;"
                f"border-radius:0.4em;display:inline-block;font-size:1.1em;font-weight:bold'>"
                f"{'⚠️ Abstained → ' if pa.fused.is_abstained else ''}"
                f"{pred_plan} — {side_name} ({conf_pct}%)</div>",
                unsafe_allow_html=True,
            )
            st.markdown("")

            # ── Hybrid score bars ─────────────────────────────────────────
            st.caption("**Hybrid plan scores**")
            hybrid = pa.fused.hybrid_scores
            for plan in PLAN_LABELS:
                score = hybrid.get(plan, 0.0)
                st.progress(score, text=f"{plan}: {score:.2%}")

            # ── Explanation card ──────────────────────────────────────────
            card = pa.explanation
            st.divider()
            if card.is_fallback:
                st.warning("**Explanation:** " + card.summary)
            else:
                st.markdown(f"**{card.summary}**")

            if card.onset_note:
                st.caption(f"🕐 {card.onset_note}")

            for bullet in card.evidence_bullets:
                st.markdown(f"- {bullet}")

            if not card.verified:
                st.caption("⚠️ Evidence could not be verified against board — showing generic summary.")

            # ── Temporal state ────────────────────────────────────────────
            st.divider()
            st.caption("**Temporal Plan State**")
            tc1, tc2 = st.columns(2)
            with tc1:
                ws = pa.white_state
                st.markdown(f"**White:** {ws.active_plan}")
                if ws.active_plan != "NO_PLAN":
                    st.caption(f"Since ply {ws.onset_ply} · {ws.consecutive_plies_active} consecutive")
            with tc2:
                bs = pa.black_state
                st.markdown(f"**Black:** {bs.active_plan}")
                if bs.active_plan != "NO_PLAN":
                    st.caption(f"Since ply {bs.onset_ply} · {bs.consecutive_plies_active} consecutive")

        else:
            st.info(f"No analysis for ply {current_ply}.")
