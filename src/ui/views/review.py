"""Review mode: step through a sample or imported game with engine review,
move explanations, accuracy for both players and the model's plan per ply.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import chess
import streamlit as st

from src.analysis.review import GameReview
from src.rules.fact_extractor import ChessFactExtractor
from src.ui.board_view import build_overlay_data
from src.ui.components.chessboard import interactive_board
from src.ui.components.eval_bar import render_eval_graph
from src.ui.game_loader import MoveEntry, render_game_loader
from src.ui.inference_runner import PlyAnalysis
from src.ui.navigator import render_move_navigator, set_ply
from src.ui.services import LoadedGame, get_chess_engine, get_plan_analysis, get_review, load_game
from src.ui.style import class_symbol, esc, label
from src.ui.timeline import render_plan_segments, render_plan_timeline
from src.ui.views.common import (
    ARROW_BEST,
    ARROW_PLAYED,
    fmt_eval,
    render_accuracy_card,
    render_engine_notice,
    render_move_card,
    render_plan_panel,
    render_players_bar,
    render_rule_checks,
)

__all__ = ["render_review", "move_list_labels", "move_rows"]

BOARD_SIZE = 520
_EXTRACTOR = ChessFactExtractor()

MoveRow = Tuple[int, Optional[int], Optional[int]]


def move_list_labels(lg: LoadedGame, review: Optional[GameReview]) -> List[str]:
    """Button labels (``SAN`` + quality symbol) for every ply of the game."""
    labels = []
    for i, san in enumerate(lg.sans):
        sym = ""
        if review is not None and i < len(review.moves):
            sym = class_symbol(review.moves[i].classification)
        labels.append(f"{san} {sym}".strip())
    return labels


def move_rows(lg: LoadedGame) -> List[MoveRow]:
    """``(move number, White's ply index, Black's ply index)`` per full move."""
    rows: List[MoveRow] = []
    for i in range(lg.total_plies):
        board = lg.boards[i]
        if board.turn == chess.WHITE:
            rows.append((board.fullmove_number, i, None))
        elif rows and rows[-1][0] == board.fullmove_number and rows[-1][2] is None:
            rows[-1] = (rows[-1][0], rows[-1][1], i)
        else:  # game starting with Black to move
            rows.append((board.fullmove_number, None, i))
    return rows


def _load_into_state(lg: LoadedGame) -> None:
    """Reset navigation when a different game is selected."""
    if st.session_state.get("last_game_id") != lg.game_id:
        st.session_state["last_game_id"] = lg.game_id
        st.session_state["game_id"] = lg.game_id
        st.session_state["board_fens"] = lg.fens
        st.session_state["game_metadata"] = lg.headers
        set_ply(0, lg.total_plies)


def _run_review(lg: LoadedGame, depth: int) -> GameReview:
    engine = get_chess_engine()
    key = (lg.game_id, depth if engine.available else "no-engine")
    if key in st.session_state.get("review_cache", {}):
        return st.session_state["review_cache"][key]
    if not engine.available:
        return get_review(lg, depth, engine)
    bar = st.progress(0.0, text=f"Stockfish is reviewing the game (depth {depth})…")

    def progress(done: int, total: int) -> None:
        bar.progress(done / max(total, 1), text=f"Stockfish review: {done}/{total} positions")

    review = get_review(lg, depth, engine, progress=progress)
    bar.empty()
    return review


def _render_move_list(lg: LoadedGame, review: Optional[GameReview], ply: int) -> None:
    """Two full moves per line; clicking a move jumps to it."""
    labels = move_list_labels(lg, review)
    total = lg.total_plies
    rows = move_rows(lg)
    with st.container(height=270, border=True, key="mc_movelist"):
        for start in range(0, len(rows), 2):
            cols = st.columns([0.4, 1, 1, 0.4, 1, 1], vertical_alignment="center")
            for pair, (number, white_i, black_i) in enumerate(rows[start : start + 2]):
                base = pair * 3
                cols[base].markdown(
                    f"<span class='mc-faint mc-mono'>{number}.</span>", unsafe_allow_html=True
                )
                for offset, i in ((1, white_i), (2, black_i)):
                    if i is None:
                        continue
                    cols[base + offset].button(
                        labels[i],
                        key=f"mv_{i + 1}",
                        type="primary" if ply == i + 1 else "tertiary",
                        width="stretch",
                        on_click=set_ply,
                        args=(i + 1, total),
                    )


def _plan_highlights(
    board: chess.Board, pa: Optional[PlyAnalysis], history: List[chess.Move]
) -> Dict[int, str]:
    if pa is None or not pa.model_available:
        return {}
    facts = _EXTRACTOR.extract_facts(board)
    _arrows, fills = build_overlay_data(board, history, pa.fused.predicted_class, facts, pa.color)
    return {sq: (c + "88" if len(c) == 7 else c) for sq, c in fills.items()}


def _render_stats(lg: LoadedGame, review: GameReview, ply: int, engine_ok: bool) -> None:
    """Accuracy cards for both players beside the evaluation graph."""
    acc_w, acc_b, graph = st.columns([1, 1, 1.9], gap="small")
    with acc_w:
        render_accuracy_card(lg.headers.get("White", "?"), chess.WHITE, review.white)
    with acc_b:
        render_accuracy_card(lg.headers.get("Black", "?"), chess.BLACK, review.black)
    with graph:
        with st.container(border=True, key="mc_graph"):
            st.markdown(label("Evaluation"), unsafe_allow_html=True)
            if engine_ok:
                evals = [(e.cp, e.mate) if e else None for e in review.evals]
                render_eval_graph(evals, ply, height=110)
                now = review.evals[ply] if ply < len(review.evals) else None
                st.markdown(
                    f"<div class='mc-faint'>Above the line: White ahead · position {ply} of "
                    f"{lg.total_plies} · {esc(fmt_eval(now))}</div>",
                    unsafe_allow_html=True,
                )
            else:
                reason = review.unavailable_reason or "no engine"
                st.markdown(
                    "<div class='mc-empty'>Accuracy and evaluation graph unavailable: "
                    f"{esc(reason)}</div>",
                    unsafe_allow_html=True,
                )
            for note in review.notes:
                st.caption(note)


def _render_timeline(analysis: List[PlyAnalysis], ply: int) -> None:
    with st.container(border=True, key="mc_timeline"):
        st.markdown(label("Plan timeline"), unsafe_allow_html=True)
        if not (analysis and analysis[0].model_available):
            st.info("Plan timeline unavailable: the selected model is not loaded.")
            return
        render_plan_segments(analysis, ply)
        st.markdown(
            "<div class='mc-faint'>The plan the temporal tracker held on each side's turns "
            f"({esc(analysis[0].model_label)}): a model hypothesis, not the player's stated "
            "intent.</div>",
            unsafe_allow_html=True,
        )
        with st.expander("Plan scores over time"):
            side = st.radio(
                "Timeline for",
                ["White", "Black"],
                key="review_tl_side",
                horizontal=True,
                label_visibility="collapsed",
            )
            color = chess.WHITE if side == "White" else chess.BLACK
            series = [pa for pa in analysis if pa.color == color]
            done = sum(1 for pa in series if pa.ply <= ply)
            render_plan_timeline(series, current_ply=max(0, done - 1))


def render_review(model_key: str, depth: int, game_area: Optional[Any] = None) -> None:
    """Render the Review mode (the game loader is drawn into ``game_area``)."""
    game = render_game_loader(game_area)
    if game is None:
        st.info(
            "Choose a sample game, upload a `.pgn` file or paste a PGN in the sidebar. "
            "Every move gets an explanation, an engine verdict and the model's plan."
        )
        return
    lg = load_game(game)
    if lg.total_plies == 0:
        st.warning("This game has no moves.")
        return
    _load_into_state(lg)
    engine = get_chess_engine()
    review = _run_review(lg, depth)
    analysis = get_plan_analysis(lg, model_key)

    total = lg.total_plies
    ply = max(0, min(int(st.session_state.get("current_ply", 0)), total))
    board = lg.boards[ply]
    mr = review.moves[ply - 1] if ply > 0 else None
    pa = analysis[ply - 1] if 0 < ply <= len(analysis) else None
    engine_ok = review.engine_used

    render_players_bar(lg.headers)
    if not engine.available:
        render_engine_notice(
            engine.unavailable_reason,
            "explanations still work, but evaluations, move classifications and accuracy "
            "are unavailable.",
        )

    orientation = "black" if st.session_state.get("review_flip") else "white"
    ev = review.evals[ply] if ply < len(review.evals) else None
    c_board, c_side = st.columns([5.5, 4.5], gap="medium")
    with c_board:
        arrows = []
        if mr is not None:
            arrows.append((mr.uci[:2], mr.uci[2:4], ARROW_PLAYED))
            if engine_ok and mr.best_move_uci and mr.best_move_uci != mr.uci:
                arrows.append((mr.best_move_uci[:2], mr.best_move_uci[2:4], ARROW_BEST))
        highlights = {}
        if st.session_state.get("review_plan_squares"):
            highlights = _plan_highlights(board, pa, lg.moves[max(0, ply - 8) : ply])
        interactive_board(
            board,
            orientation=orientation,
            interactive=False,
            last_move=lg.moves[ply - 1] if ply > 0 else None,
            arrows=arrows,
            highlights=highlights,
            size=BOARD_SIZE,
            key="review_board",
            show_eval=True,
            eval_cp=ev.cp if ev else None,
            eval_mate=ev.mate if ev else None,
        )
        nav_area = st.container()
        t1, t2 = st.columns(2)
        t1.toggle("Flip board", key="review_flip")
        t2.toggle("Highlight plan squares", key="review_plan_squares")
        if mr is not None and engine_ok:
            st.markdown(
                "<div class='mc-faint'>Arrows: <span style='color:#4a90d9'>■</span> blue = "
                "played move · <span style='color:#81b64c'>■</span> green = engine's best "
                "move</div>",
                unsafe_allow_html=True,
            )
    with c_side:
        render_move_card(mr, engine_ok=engine_ok, title="Move explained")
        render_plan_panel(pa)

    _render_stats(lg, review, ply, engine_ok)
    _render_timeline(analysis, ply)
    with st.container():
        st.markdown(f"<div class='mc-section'>{label('Move list')}</div>", unsafe_allow_html=True)
        _render_move_list(lg, review if engine_ok else None, ply)
    render_rule_checks(
        lg.boards[max(0, ply - 7) : ply + 1],
        (chess.WHITE, chess.BLACK),
        title="Rule checks (both sides)",
    )

    # Navigator last: its auto-play sleeps and reruns, so everything above is drawn first.
    with nav_area:
        entries = [
            MoveEntry(ply=i + 1, san=s, uci=m.uci(), fen=lg.fens[i + 1])
            for i, (s, m) in enumerate(zip(lg.sans, lg.moves))
        ]
        render_move_navigator(total, entries)
