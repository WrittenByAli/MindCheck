"""Guess-the-move mode: replay a master (or your own imported) game from one
side, predict each move, then compare with the move actually played, the
engine's verdict on both and the explanation of the real move.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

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
from src.ui.style import (
    PLAN_NAMES,
    ambiguous_badge,
    chip,
    class_badge,
    esc,
    html_block,
    label,
    plan_badge,
    stat,
)
from src.ui.views.common import (
    ARROW_BEST,
    render_engine_notice,
    render_move_card,
    side_name,
)

__all__ = [
    "render_guess",
    "submit_guess",
    "advance",
    "first_index",
    "current_streak",
    "GOOD_CLASSES",
]

GUESS_DEPTH = 12
GOOD_CLASSES = ("best", "excellent", "good")
BOARD_SIZE = 520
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
        st.markdown(label("Guess settings"), unsafe_allow_html=True)
        st.radio("Guess the moves of", ["White", "Black"], key="guess_side", horizontal=True)
        st.number_input("Start from move", min_value=1, max_value=200, key="guess_start")
        st.toggle("Show the model's plan as a hint", key="guess_hint")


def current_streak(log: Sequence[Dict[str, Any]]) -> int:
    """Consecutive most recent positions where the guess matched the master.

    Revealing without guessing, or a different move, ends the streak.
    """
    count = 0
    for entry in reversed(log):
        if entry.get("guess") is None or entry["guess"] != entry["actual"]:
            break
        count += 1
    return count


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


def _progress_html(lg: LoadedGame, gs: Dict[str, Any], side: chess.Color, engine_ok: bool) -> str:
    """Position counter, streak and score chips."""
    positions = [i for i in range(lg.total_plies) if lg.boards[i].turn == side]
    number = positions.index(gs["index"]) + 1 if gs.get("index") in positions else len(positions)
    chips = [
        chip(f"Position {number} of {len(positions)}"),
        chip(f"Streak · {current_streak(gs.get('log', []))}", kind="gold"),
        chip(f"Matched · {gs['matched']}/{gs['attempts']}", kind="accent"),
    ]
    if engine_ok:
        chips.append(chip(f"Engine-approved · {gs['approved']}/{gs['graded']}"))
    return (
        "<div class='mc-status-row' style='justify-content:flex-end'>" + "".join(chips) + "</div>"
    )


def _render_hint(lg: LoadedGame, model_key: str, i: int, side: chess.Color) -> None:
    """The model's plan for the guessing side at this position (a learning hint)."""
    analysis = get_plan_analysis(lg, model_key)
    pa = analysis[i - 1] if 0 < i <= len(analysis) else None
    if pa is not None and pa.model_available:
        if pa.fused.is_abstained:
            badge, name = ambiguous_badge(), "the model abstained"
        else:
            badge = plan_badge(pa.fused.predicted_class, f"{pa.fused.confidence:.0%}")
            name = PLAN_NAMES.get(pa.fused.predicted_class, "")
        st.markdown(
            html_block(
                "<div class='mc-card'><div class='mc-card-head'>",
                label(f"Hint · model's plan for {side_name(side)}"),
                f"<span class='mc-faint'>Model hypothesis · {esc(pa.model_label)}</span></div>",
                f"<div class='mc-plan'>{badge}<span class='mc-muted'>{esc(name)} — which move "
                "would continue it?</span></div></div>",
            ),
            unsafe_allow_html=True,
        )
    elif pa is not None:
        st.error(f"Plan hint unavailable: model not loaded ({pa.error}).")


def _render_header(lg: LoadedGame, gs: Dict[str, Any], side: chess.Color, engine_ok: bool) -> None:
    """Whose moves are being guessed, with the progress chips."""
    h = lg.headers
    title_col, chips_col = st.columns([1, 1.15], vertical_alignment="center")
    title_col.markdown(
        f"<div class='mc-muted'>Guess the moves of <b>{esc(h.get(side_name(side), ''))}</b> "
        f"({side_name(side)}) · {esc(lg.title())} · {esc(h.get('Event', ''))}</div>",
        unsafe_allow_html=True,
    )
    if gs.get("index") is not None:
        chips_col.markdown(_progress_html(lg, gs, side, engine_ok), unsafe_allow_html=True)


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
    i = gs.get("index")
    if i is not None and gs.get("revealed"):
        _grade(lg, gs)  # before the header, so its engine-approved count is current
    _render_header(lg, gs, side, engine.available)
    if not engine.available:
        render_engine_notice(
            engine.unavailable_reason,
            "you can still guess and read explanations; engine grades are unavailable.",
        )

    if i is None:
        st.success("End of the game — well done! Change the side or start move to play again.")
        st.markdown(
            f"<div class='mc-card'><div class='mc-stats'>{_score_html(gs, engine.available)}"
            "</div></div>",
            unsafe_allow_html=True,
        )
        return

    board = lg.boards[i]
    actual = lg.moves[i]
    revealed = bool(gs.get("revealed"))
    orientation = "black" if side == chess.BLACK else "white"
    # The evaluation would give the answer away, so it is shown only after the reveal.
    ev = eval_position(board, GUESS_DEPTH) if revealed else None
    _, stage, _ = st.columns([0.6, 2, 0.6])
    with stage:
        prompt = (
            f"Move {board.fullmove_number} — your guess: {side_name(side)} to play"
            if not revealed
            else f"Move {board.fullmove_number} — answer revealed"
        )
        hidden = "" if revealed else chip("Eval hidden until reveal")
        st.markdown(
            f"<div class='mc-card-head' style='margin:0'><b class='mc-disp'>{prompt}</b>"
            f"{hidden}</div>",
            unsafe_allow_html=True,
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
            st.markdown(
                "<div class='mc-faint' style='margin-bottom:.6rem'>Arrows: "
                "<span style='color:#81b64c'>■</span> green = master's move · "
                "<span style='color:#4a90d9'>■</span> blue = your guess</div>",
                unsafe_allow_html=True,
            )
        if st.session_state.get("guess_hint") and not revealed:
            _render_hint(lg, model_key, i, side)
        if revealed:
            _render_verdict(lg, gs, engine.available)


def _verdict_line(title: str, board: chess.Board, move: chess.Move, engine_ok: bool) -> str:
    san = board.san(move)
    colour = "var(--mc-blue)" if title == "Your guess" else "var(--mc-accent-ink)"
    cell = [
        f"<div>{label(title)}<div class='mc-eval' style='font-size:1.15rem;color:{colour}'>"
        f"{esc(san)}</div>"
    ]
    if engine_ok:
        after = board.copy()
        after.push(move)
        mr = review_single_move(
            board, move, eval_position(board, GUESS_DEPTH), eval_position(after, GUESS_DEPTH)
        )
        ev = mr.eval_after.format() if mr.eval_after else "—"
        cell.append(
            f"{class_badge(mr.classification)}" f"<div class='mc-faint'>eval after {esc(ev)}</div>"
        )
    cell.append("</div>")
    return "".join(cell)


def _render_verdict(lg: LoadedGame, gs: Dict[str, Any], engine_ok: bool) -> None:
    i = gs["index"]
    board, actual = lg.boards[i], lg.moves[i]
    guess = chess.Move.from_uci(gs["guess"]) if gs.get("guess") else None
    if guess is None:
        head = "<span class='mc-badge plain'>Revealed</span> <span class='mc-muted'>Try the next one!</span>"
    elif guess == actual:
        head = "<span class='mc-badge mc-q-best'>✓ You found the master's move!</span>"
    else:
        head = "<span class='mc-badge mc-q-mistake'>✗ Different from the master.</span>"
    cells = [_verdict_line("Master played", board, actual, engine_ok)]
    if guess is not None:
        cells.append(_verdict_line("Your guess", board, guess, engine_ok))
    lines = [
        f"<div class='mc-card'><div style='margin-bottom:.75rem'>{head}</div>",
        f"<div class='mc-stats' style='gap:2.2rem;align-items:flex-start'>{''.join(cells)}</div>",
    ]
    if engine_ok:
        ev = eval_position(board, GUESS_DEPTH)
        if ev is not None and ev.best_move_san:
            lines.append(
                f"<div class='mc-engine' style='margin:.7rem 0 0 0'>Engine's choice: "
                f"<b>{esc(ev.best_move_san)}</b> ({esc(ev.format())})</div>"
            )
    lines.append("</div>")
    st.markdown(html_block(*lines), unsafe_allow_html=True)
    ev_b = eval_position(board, GUESS_DEPTH) if engine_ok else None
    ev_a = eval_position(lg.boards[i + 1], GUESS_DEPTH) if engine_ok else None
    render_move_card(
        review_single_move(board, actual, ev_b, ev_a),
        engine_ok=engine_ok,
        title="Why the master played it",
        show_best=False,
    )
