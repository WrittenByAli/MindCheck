"""Play mode: play against Stockfish (or a friend on the same device) with a
live evaluation bar, a review of every move you make and the model's reading of
your strategic plan.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import datetime as _dt
from typing import List, Optional

import chess
import streamlit as st

from src.analysis.engine import ChessEngine
from src.analysis.review import MoveReview
from src.ui.components.chessboard import interactive_board
from src.ui.game_loader import PLAYED_PGN_KEY, SOURCE_PLAYED
from src.ui.inference_runner import PlyAnalysis
from src.ui.services import (
    LoadedGame,
    eval_position,
    game_from_moves,
    get_chess_engine,
    incremental_plan_analysis,
    pgn_text,
    review_single_move,
)
from src.ui.style import PLAN_NAMES, ambiguous_badge, chip, esc, html_block, label, plan_badge
from src.ui.views.common import (
    ARROW_BEST,
    render_engine_notice,
    render_move_card,
    render_plan_panel,
    render_rule_checks,
    side_name,
)

__all__ = [
    "render_play",
    "new_game",
    "take_back",
    "apply_typed_move",
    "OPP_ENGINE",
    "OPP_HUMAN",
]

OPP_ENGINE = "Stockfish"
OPP_HUMAN = "Two players (this device)"
PLAY_DEPTH = 12  # evaluation depth for the live bar and move reviews
BOARD_SIZE = 520


# ── State helpers (callbacks; also used by tests) ────────────────────────────


def _defaults() -> None:
    st.session_state.setdefault("play_moves", [])
    st.session_state.setdefault("play_start_fen", chess.STARTING_FEN)
    st.session_state.setdefault("play_result", None)
    st.session_state.setdefault("play_flip", False)
    st.session_state.setdefault("play_message", "")


def new_game() -> None:
    st.session_state["play_moves"] = []
    st.session_state["play_start_fen"] = chess.STARTING_FEN
    st.session_state["play_result"] = None
    st.session_state["play_message"] = ""
    st.session_state.pop("play_plan", None)


def _user_color() -> chess.Color:
    return chess.BLACK if st.session_state.get("play_color") == "Black" else chess.WHITE


def _vs_engine() -> bool:
    return (
        st.session_state.get("play_opp", OPP_ENGINE) == OPP_ENGINE and get_chess_engine().available
    )


def take_back() -> None:
    """Undo the last move; against the engine undo back to the user's turn."""
    moves: List[str] = list(st.session_state.get("play_moves", []))
    if not moves:
        return
    moves.pop()
    if _vs_engine():
        start = chess.Board(st.session_state.get("play_start_fen", chess.STARTING_FEN))
        while moves and (start.turn if len(moves) % 2 == 0 else not start.turn) != _user_color():
            moves.pop()
    st.session_state["play_moves"] = moves
    st.session_state["play_result"] = None


def _resign() -> None:
    loser = side_name(_user_color()) if _vs_engine() else side_name(_current_board().turn)
    st.session_state["play_result"] = f"{loser} resigned"


def _flip() -> None:
    st.session_state["play_flip"] = not st.session_state.get("play_flip", False)


def _current_board() -> chess.Board:
    board = chess.Board(st.session_state.get("play_start_fen", chess.STARTING_FEN))
    for uci in st.session_state.get("play_moves", []):
        board.push_uci(uci)
    return board


def apply_typed_move() -> None:
    """Callback of the 'type a move' box: accepts SAN (Nf3) or UCI (g1f3)."""
    text = str(st.session_state.get("play_typed", "")).strip()
    st.session_state["play_typed"] = ""
    if not text:
        return
    board = _current_board()
    if board.is_game_over() or st.session_state.get("play_result"):
        st.session_state["play_message"] = "The game is over."
        return
    if _vs_engine() and board.turn != _user_color():
        st.session_state["play_message"] = "Wait for Stockfish to move."
        return
    try:
        move = board.parse_san(text)
    except ValueError:
        try:
            move = chess.Move.from_uci(text.lower())
        except ValueError:
            move = None
        if move is not None and move not in board.legal_moves:
            move = None
    if move is None:
        st.session_state["play_message"] = f"'{text}' is not a legal move here."
        return
    st.session_state["play_message"] = ""
    st.session_state["play_moves"] = list(st.session_state["play_moves"]) + [move.uci()]


def _played_game() -> LoadedGame:
    if _vs_engine():
        bot = f"Stockfish (skill {int(st.session_state.get('play_skill', 5))})"
        white, black = ("You", bot) if _user_color() == chess.WHITE else (bot, "You")
    else:
        white, black = "Player 1", "Player 2"
    headers = {
        "Event": "MindCheck practice game",
        "Date": _dt.date.today().strftime("%Y.%m.%d"),
        "White": white,
        "Black": black,
    }
    return game_from_moves(
        st.session_state.get("play_start_fen", chess.STARTING_FEN),
        st.session_state.get("play_moves", []),
        headers,
    )


def _result_text(board: chess.Board) -> Optional[str]:
    if st.session_state.get("play_result"):
        res = str(st.session_state["play_result"])
        return res
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return None
    if outcome.winner is None:
        return f"Draw ({outcome.termination.name.replace('_', ' ').lower()})"
    return f"{side_name(outcome.winner)} wins by {outcome.termination.name.lower()}"


def _pgn_result(board: chess.Board) -> str:
    if st.session_state.get("play_result"):
        loser_white = str(st.session_state["play_result"]).startswith("White")
        return "0-1" if loser_white else "1-0"
    outcome = board.outcome(claim_draw=True)
    return outcome.result() if outcome else "*"


def _send_to_review(pgn: str) -> None:
    st.session_state[PLAYED_PGN_KEY] = pgn
    st.session_state["src_mode"] = SOURCE_PLAYED
    st.session_state["mode"] = "Review"


# ── Rendering ────────────────────────────────────────────────────────────────


def _latest_for(analysis: List[PlyAnalysis], color: chess.Color) -> Optional[PlyAnalysis]:
    for pa in reversed(analysis):
        if pa.color == color:
            return pa
    return None


def _plan_row(analysis: List[PlyAnalysis], color: chess.Color, title: str) -> str:
    """The model's latest plan reading for ``color`` and the tracker state."""
    pa = _latest_for(analysis, color)
    head = f"<div class='mc-card-head' style='margin-bottom:.2rem'><span class='mc-muted'>{esc(title)}</span>"
    if pa is None:
        return (
            f"{head}<span class='mc-badge plain'>no prediction yet</span></div>"
            f"<div class='mc-faint' style='margin-bottom:.7rem'>{side_name(color)} has not been "
            "to move after a move was played.</div>"
        )
    if not pa.model_available:
        return (
            f"{head}<span class='mc-badge plain'>model not available</span></div>"
            f"<div class='mc-faint' style='margin-bottom:.7rem'>{esc(pa.error)}</div>"
        )
    latest = analysis[-1]
    state = latest.white_state if color == chess.WHITE else latest.black_state
    if pa.fused.is_abstained:
        badge = ambiguous_badge()
        name = "abstained"
    else:
        badge = plan_badge(pa.fused.predicted_class, f"{pa.fused.confidence:.0%}")
        name = PLAN_NAMES.get(pa.fused.predicted_class, "")
    if state.active_plan != "NO_PLAN":
        since = state.active_since or state.onset_ply
        tracker = f"tracker: {esc(state.active_plan)} active since ply {since}"
    else:
        tracker = "tracker: no plan active yet"
    return (
        f"{head}{badge}</div><div class='mc-faint' style='margin-bottom:.7rem'>"
        f"{esc(name)} · {tracker} · read at ply {pa.ply}</div>"
    )


def _render_tracker_card(analysis: List[PlyAnalysis], user: Optional[chess.Color]) -> None:
    """The model's latest plan reading for both sides in one card."""
    if user is not None:
        rows = [(user, "Your plan"), (not user, "Stockfish's plan")]
    else:
        rows = [(chess.WHITE, "White's plan"), (chess.BLACK, "Black's plan")]
    model = analysis[-1].model_label if analysis else ""
    note = f"Model hypothesis · {esc(model)}" if model else "Model hypothesis"
    st.markdown(
        html_block(
            "<div class='mc-card'><div class='mc-card-head'>",
            f"{label('Plan tracker')}<span class='mc-faint'>{note}</span></div>",
            *(_plan_row(analysis, color, title) for color, title in rows),
            "</div>",
        ),
        unsafe_allow_html=True,
    )


def _last_move_review(lg: LoadedGame, who: Optional[chess.Color]) -> Optional[MoveReview]:
    """Review of the latest move by ``who`` (any side when ``None``)."""
    for i in range(lg.total_plies - 1, -1, -1):
        mover = lg.boards[i].turn
        if who is None or mover == who:
            ev_b = eval_position(lg.boards[i], PLAY_DEPTH)
            ev_a = eval_position(lg.boards[i + 1], PLAY_DEPTH)
            return review_single_move(lg.boards[i], lg.moves[i], ev_b, ev_a)
    return None


def _status_html(
    board: chess.Board, result: Optional[str], engine_turn: bool, vs_engine: bool
) -> str:
    """Whose move it is, or the game-over banner."""
    if result is not None:
        return html_block(
            "<div class='mc-banner'><span class='ic' aria-hidden='true'>&#9812;</span><div>",
            f"<div class='t'>Game over — {esc(result)}.</div>",
            "<div class='s'>Review this game to see where it turned.</div></div></div>",
        )
    if engine_turn:
        return "<div class='mc-status-row'><span class='mc-chip mc-pulse'>Stockfish is thinking…</span></div>"
    turn = side_name(board.turn)
    who = f"Your move ({turn})" if vs_engine else f"{turn} to move"
    return (
        f"<div class='mc-status-row'>{chip(who, kind='accent')}"
        "<span class='mc-faint'>Click a piece, then a square — or drag it.</span></div>"
    )


def render_play(model_key: str) -> None:
    """Render Play mode."""
    _defaults()
    engine = get_chess_engine()

    _render_setup(engine)

    if not engine.available:
        render_engine_notice(
            engine.unavailable_reason,
            "only two-player mode is available, without an evaluation bar or move grades.",
        )

    vs_engine = _vs_engine()
    user = _user_color() if vs_engine else None
    lg = _played_game()
    board = lg.boards[-1]
    result = _result_text(board)
    over = result is not None
    engine_turn = vs_engine and not over and board.turn != user

    orientation = "white"
    if vs_engine and user == chess.BLACK:
        orientation = "black"
    if st.session_state.get("play_flip"):
        orientation = "black" if orientation == "white" else "white"

    ev = eval_position(board, PLAY_DEPTH) if engine.available else None
    analysis = incremental_plan_analysis("play_plan", lg.boards, model_key)

    c_board, c_side = st.columns([5.5, 4.5], gap="medium")
    with c_board:
        st.markdown(_status_html(board, result, engine_turn, vs_engine), unsafe_allow_html=True)
        arrows = []
        if st.session_state.get("play_hint") and ev is not None and ev.best_move_uci and not over:
            arrows.append((ev.best_move_uci[:2], ev.best_move_uci[2:4], ARROW_BEST))
        mv = interactive_board(
            board,
            orientation=orientation,
            interactive=not over and not engine_turn,
            arrows=arrows,
            size=BOARD_SIZE,
            key="play_board",
            show_eval=True,
            eval_cp=ev.cp if ev else None,
            eval_mate=ev.mate if ev else None,
        )
        if mv:
            st.session_state["play_moves"] = list(st.session_state["play_moves"]) + [mv]
            st.rerun()
        st.text_input(
            "Type a move",
            key="play_typed",
            placeholder="…or type a move (e.g. Nf3, O-O, e7e8q) and press Enter",
            on_change=apply_typed_move,
            label_visibility="collapsed",
            disabled=over or engine_turn,
        )
        if st.session_state.get("play_message"):
            st.warning(st.session_state["play_message"])
        _render_controls(lg, board, over, engine.available)
    with c_side:
        _render_side(lg, analysis, user, engine.available)

    if lg.moves:
        moves_txt = " ".join(
            (f"{lg.boards[i].fullmove_number}. " if lg.boards[i].turn == chess.WHITE else "") + san
            for i, san in enumerate(lg.sans)
        )
        st.caption(f"Moves: {moves_txt}")

    # Engine reply last, so the page (with the user's move) is drawn first.
    if engine_turn:
        _engine_reply(engine, board)


def _render_setup(engine: ChessEngine) -> None:
    with st.sidebar:
        st.markdown(label("Game setup"), unsafe_allow_html=True)
        opp_options = [OPP_ENGINE, OPP_HUMAN] if engine.available else [OPP_HUMAN]
        if st.session_state.get("play_opp") not in opp_options:
            st.session_state["play_opp"] = opp_options[0]
        st.radio("Opponent", opp_options, key="play_opp")
        if engine.available:
            st.radio("You play", ["White", "Black"], key="play_color", horizontal=True)
            st.slider(
                "Stockfish strength (skill level)",
                0,
                20,
                key="play_skill",
                help="0 ≈ beginner, 10 ≈ club player, 20 = full strength.",
                disabled=st.session_state.get("play_opp") != OPP_ENGINE,
            )
        st.button("New game", on_click=new_game, width="stretch", type="primary")


def _render_controls(lg: LoadedGame, board: chess.Board, over: bool, engine_ok: bool) -> None:
    b1, b2, b3, b4 = st.columns(4)
    b1.button(
        "↶ Take back",
        key="play_takeback",
        on_click=take_back,
        width="stretch",
        disabled=not lg.moves,
    )
    b2.button("⇅ Flip", on_click=_flip, width="stretch")
    b3.button("⚑ Resign", key="play_resign", on_click=_resign, width="stretch", disabled=over)
    b4.toggle("Hint", key="play_hint", disabled=not engine_ok)
    pgn = pgn_text(lg, result=_pgn_result(board))
    d1, d2 = st.columns(2)
    d1.download_button(
        "⬇ Download PGN",
        pgn,
        file_name="mindcheck_game.pgn",
        mime="application/x-chess-pgn",
        width="stretch",
        disabled=not lg.moves,
    )
    d2.button(
        "Review this game ▶",
        key="play_to_review",
        on_click=_send_to_review,
        args=(pgn,),
        width="stretch",
        disabled=not lg.moves,
        type="primary",
    )


def _render_side(
    lg: LoadedGame,
    analysis: List[PlyAnalysis],
    user: Optional[chess.Color],
    engine_ok: bool,
) -> None:
    vs_engine = user is not None
    mr = _last_move_review(lg, user) if lg.moves else None
    title = "Your last move" if vs_engine else "Last move"
    if mr is None:
        st.markdown(
            f"<div class='mc-card'>{label(title)}<div class='mc-empty' style='margin-top:.6rem'>"
            "Make a move: it will be graded and explained here, and the model will start "
            "reading your plan.</div></div>",
            unsafe_allow_html=True,
        )
    else:
        render_move_card(mr, engine_ok=engine_ok, title=title)
    _render_tracker_card(analysis, user)
    with st.expander("Model details for the side to move"):
        render_plan_panel(analysis[-1] if analysis else None, user_color=user)
    render_rule_checks(lg.boards[-8:], (chess.WHITE, chess.BLACK))


def _engine_reply(engine: ChessEngine, board: chess.Board) -> None:
    reply = engine.choose_move(
        board, skill_level=int(st.session_state.get("play_skill", 5)), time=0.3
    )
    if reply is not None:
        st.session_state["play_moves"] = list(st.session_state["play_moves"]) + [reply.uci()]
        st.rerun()
    else:
        st.error(f"Stockfish could not move: {engine.unavailable_reason or 'unknown error'}")
