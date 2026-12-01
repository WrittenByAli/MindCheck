"""Guess-the-move mode: replay a master (or your own imported) game from one
side, predict each move, then compare with the move actually played, the
engine's verdict on both and the explanation of the real move.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import chess
import streamlit as st

from src.ui.components.chessboard import interactive_board
from src.ui.game_loader import render_game_loader
from src.ui.services import (
    LoadedGame,
    eval_position,
    get_chess_engine,
    get_plan_analysis,
    load_game,
    review_single_move,
)
from src.ui.style import PLAN_NAMES, class_badge, esc, plan_badge, stat
from src.ui.views.common import (
    ARROW_BEST,
    render_engine_notice,
    render_move_card,
    side_name,
)

__all__ = ["render_guess", "submit_guess", "advance", "first_index", "GOOD_CLASSES"]

GUESS_DEPTH = 12
GOOD_CLASSES = ("best", "excellent", "good")
BOARD_SIZE = 470
_ARROW_GUESS = "#4a90e2cc"


def first_index(lg: LoadedGame, side: chess.Color, from_ply: int = 0) -> Optional[int]:
    """First position index ``>= from_ply`` where ``side`` is to move (``None`` at the end)."""
    for i in range(max(0, from_ply), lg.total_plies):
        if lg.boards[i].turn == side:
            return i
    return None


def _state(lg: LoadedGame, side: chess.Color, start_move: int) -> Dict[str, Any]:
    key = (lg.game_id, side, start_move)
    gs = st.session_state.get("guess")
    if not gs or gs.get("key") != key:
        start_ply = max(0, (start_move - 1) * 2)
        gs = {
            "key": key,
            "index": first_index(lg, side, start_ply),
            "revealed": False,
            "guess": None,
            "attempts": 0,
            "matched": 0,
            "approved": 0,
            "graded": 0,
            "log": [],
        }
        st.session_state["guess"] = gs
    return gs


def submit_guess(gs: Dict[str, Any], lg: LoadedGame, uci: Optional[str]) -> None:
    """Record a guess (``None`` = reveal without guessing) for the current position."""
    i = gs.get("index")
    if i is None or gs.get("revealed"):
        return
    actual = lg.moves[i].uci()
    gs["revealed"] = True
    gs["guess"] = uci
    if uci is not None:
        gs["attempts"] += 1
        gs["matched"] += int(uci == actual)
    gs["log"].append({"index": i, "guess": uci, "actual": actual})


def advance(gs: Dict[str, Any], lg: LoadedGame, side: chess.Color) -> None:
    """Go to the next position with ``side`` to move."""
    i = gs.get("index")
    if i is None:
        return
    gs["index"] = first_index(lg, side, i + 1)
    gs["revealed"] = False
    gs["guess"] = None


def _typed_guess(lg: LoadedGame) -> None:
    gs = st.session_state.get("guess")
    text = str(st.session_state.get("guess_typed", "")).strip()
    st.session_state["guess_typed"] = ""
    if not gs or gs.get("index") is None or gs.get("revealed") or not text:
        return
    board = lg.boards[gs["index"]]
    try:
        move = board.parse_san(text)
    except ValueError:
        try:
            move = chess.Move.from_uci(text.lower())
            if move not in board.legal_moves:
                raise ValueError(text)
        except ValueError:
            st.session_state["guess_message"] = f"'{text}' is not a legal move here."
            return
    st.session_state["guess_message"] = ""
    submit_guess(gs, lg, move.uci())


def _grade(lg: LoadedGame, gs: Dict[str, Any]) -> None:
    """Engine grade of the guess, counted once per position."""
    i, uci = gs["index"], gs.get("guess")
    if uci is None or gs.get("graded_index") == i:
        return
    before = lg.boards[i]
    move = chess.Move.from_uci(uci)
    after = before.copy()
    after.push(move)
    ev_b, ev_a = eval_position(before, GUESS_DEPTH), eval_position(after, GUESS_DEPTH)
    if ev_b is None or ev_a is None:
        return
    cls = review_single_move(before, move, ev_b, ev_a).classification
    gs["graded_index"] = i
    gs["graded"] += 1
    gs["approved"] += int(cls in GOOD_CLASSES)


def _render_settings() -> None:
    with st.sidebar:
        st.markdown("#### Guess settings")
        st.radio("Guess the moves of", ["White", "Black"], key="guess_side", horizontal=True)
        st.number_input("Start from move", min_value=1, max_value=200, key="guess_start")
        st.toggle("Show the model's plan as a hint", key="guess_hint")


def _score_html(gs: Dict[str, Any], engine_ok: bool) -> str:
    return (
        stat(f"{gs['matched']}/{gs['attempts']}", "matched the master")
        + stat(
            f"{gs['approved']}/{gs['graded']}" if engine_ok else "—",
            "engine-approved guesses",
        )
        + stat(
            f"{100 * gs['matched'] / gs['attempts']:.0f}%" if gs["attempts"] else "—",
            "match rate",
        )
    )


def _render_hint(lg: LoadedGame, model_key: str, i: int, side: chess.Color) -> None:
    """The model's plan for the guessing side at this position (a learning hint)."""
    analysis = get_plan_analysis(lg, model_key)
    pa = analysis[i - 1] if 0 < i <= len(analysis) else None
    if pa is not None and pa.model_available:
        plan = "NO_PLAN" if pa.fused.is_abstained else pa.fused.predicted_class
        st.markdown(
            f"<div class='mc-card'><h4>Hint · model's plan for {side_name(side)}</h4>"
            f"<div class='mc-plan'>{plan_badge(plan, f'{pa.fused.confidence:.0%}')}"
            f"<span class='mc-muted'>{esc(PLAN_NAMES.get(plan, ''))}</span></div>"
            f"<div class='mc-muted' style='margin-top:.3rem'>{esc(pa.model_label)} — "
            "which move continues this plan?</div></div>",
            unsafe_allow_html=True,
        )
    elif pa is not None:
        st.error(f"Plan hint unavailable: model not loaded ({pa.error}).")


def render_guess(model_key: str, game_area: Optional[Any] = None) -> None:
    """Render Guess-the-move mode (the game loader is drawn into ``game_area``)."""
    game = render_game_loader(game_area)
    _render_settings()
    if game is None:
        st.info("Pick a sample game or import your own in the sidebar, then guess each move.")
        return
    lg = load_game(game)
    side = chess.BLACK if st.session_state.get("guess_side") == "Black" else chess.WHITE
    gs = _state(lg, side, int(st.session_state.get("guess_start", 1)))
    engine = get_chess_engine()
    h = lg.headers
    st.markdown(
        f"<div class='mc-muted' style='font-size:.95rem;margin-bottom:.4rem'>Guess the moves "
        f"of <b>{esc(h.get(side_name(side), side_name(side)))}</b> ({side_name(side)}) · "
        f"{esc(lg.title())} · {esc(h.get('Event', ''))}</div>",
        unsafe_allow_html=True,
    )
    if not engine.available:
        render_engine_notice(
            engine.unavailable_reason,
            "you can still guess and read explanations; engine grades are unavailable.",
        )

    i = gs.get("index")
    score_html = _score_html(gs, engine.available)
    if i is None:
        st.success("End of the game — well done! Change the side or start move to play again.")
        st.markdown(
            f"<div class='mc-card'><div class='mc-stats'>{score_html}</div></div>",
            unsafe_allow_html=True,
        )
        return

    board = lg.boards[i]
    actual = lg.moves[i]
    revealed = bool(gs.get("revealed"))
    if revealed:
        _grade(lg, gs)
    orientation = "black" if side == chess.BLACK else "white"
    # The evaluation would give the answer away, so it is shown only after the reveal.
    ev = eval_position(board, GUESS_DEPTH) if revealed else None
    c_board, c_side = st.columns([5.04, 4.6], gap="small")
    with c_board:
        label = f"{board.fullmove_number}{'.' if board.turn == chess.WHITE else '...'}"
        st.caption(
            f"**Move {label}** — {side_name(side)} to play. What would the master play?"
            if not revealed
            else f"**Move {label}** — answer revealed."
        )
        arrows = []
        if revealed:
            arrows.append((actual.uci()[:2], actual.uci()[2:4], ARROW_BEST))
            if gs.get("guess") and gs["guess"] != actual.uci():
                arrows.append((gs["guess"][:2], gs["guess"][2:4], _ARROW_GUESS))
        mv = interactive_board(
            board,
            orientation=orientation,
            interactive=not revealed,
            arrows=arrows,
            size=BOARD_SIZE,
            key="guess_board",
            show_eval=True,
            eval_cp=ev.cp if ev else None,
            eval_mate=ev.mate if ev else None,
            eval_placeholder="no engine" if revealed else "hidden",
        )
        if mv:
            submit_guess(gs, lg, mv)
            st.rerun()
        st.text_input(
            "Type your guess",
            key="guess_typed",
            placeholder="…or type your guess (e.g. Nf3) and press Enter",
            on_change=_typed_guess,
            args=(lg,),
            label_visibility="collapsed",
            disabled=revealed,
        )
        if st.session_state.get("guess_message"):
            st.warning(st.session_state["guess_message"])
        n1, n2, n3 = st.columns(3)
        n1.button(
            "Reveal answer",
            key="guess_reveal",
            on_click=submit_guess,
            args=(gs, lg, None),
            disabled=revealed,
            width="stretch",
        )
        n2.button(
            "Skip",
            key="guess_skip",
            on_click=advance,
            args=(gs, lg, side),
            disabled=revealed,
            width="stretch",
        )
        n3.button(
            "Next position ▶",
            key="guess_next",
            on_click=advance,
            args=(gs, lg, side),
            disabled=not revealed,
            type="primary",
            width="stretch",
        )
        if revealed:
            st.caption(
                "Arrows: <span style='color:#5ec26a'>■</span> master's move · "
                "<span style='color:#4a90e2'>■</span> your guess",
                unsafe_allow_html=True,
            )
    with c_side:
        st.markdown(
            f"<div class='mc-card'><h4>Score</h4><div class='mc-stats'>{score_html}</div></div>",
            unsafe_allow_html=True,
        )
        if st.session_state.get("guess_hint"):
            _render_hint(lg, model_key, i, side)
        if revealed:
            _render_verdict(lg, gs, engine.available)


def _verdict_line(title: str, board: chess.Board, move: chess.Move, engine_ok: bool) -> str:
    san = board.san(move)
    if not engine_ok:
        return f"<div><b>{esc(title)}:</b> {esc(san)}</div>"
    after = board.copy()
    after.push(move)
    mr = review_single_move(
        board, move, eval_position(board, GUESS_DEPTH), eval_position(after, GUESS_DEPTH)
    )
    ev = mr.eval_after.format() if mr.eval_after else "—"
    return (
        f"<div style='margin:.2rem 0'><b>{esc(title)}:</b> <span class='mc-eval'>{esc(san)}</span> "
        f"{class_badge(mr.classification)} <span class='mc-muted'>eval after {esc(ev)}</span></div>"
    )


def _render_verdict(lg: LoadedGame, gs: Dict[str, Any], engine_ok: bool) -> None:
    i = gs["index"]
    board, actual = lg.boards[i], lg.moves[i]
    guess = chess.Move.from_uci(gs["guess"]) if gs.get("guess") else None
    if guess is None:
        head = "<b>Revealed.</b> Try the next one!"
    elif guess == actual:
        head = "<b style='color:#5ec26a'>✓ You found the master's move!</b>"
    else:
        head = "<b style='color:#f0883e'>✗ Different from the master.</b>"
    lines = [f"<div class='mc-card'><h4>Result</h4>{head}"]
    if guess is not None and guess != actual:
        lines.append(_verdict_line("Your guess", board, guess, engine_ok))
    lines.append(_verdict_line("Master played", board, actual, engine_ok))
    if engine_ok:
        ev = eval_position(board, GUESS_DEPTH)
        if ev is not None and ev.best_move_san:
            lines.append(
                f"<div class='mc-muted'>Engine's choice: <b>{esc(ev.best_move_san)}</b> "
                f"({esc(ev.format())})</div>"
            )
    lines.append("</div>")
    st.markdown("".join(lines), unsafe_allow_html=True)
    ev_b = eval_position(board, GUESS_DEPTH) if engine_ok else None
    ev_a = eval_position(lg.boards[i + 1], GUESS_DEPTH) if engine_ok else None
    render_move_card(
        review_single_move(board, actual, ev_b, ev_a),
        engine_ok=engine_ok,
        title="Why the master played it",
        show_best=False,
    )
