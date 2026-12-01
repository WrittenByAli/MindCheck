"""Bidirectional interactive chessboard component (click-to-move + drag-and-drop).

The frontend is a single hand-written ``frontend/index.html`` (no build step, no
network access) registered with ``streamlit.components.v1.declare_component``.
Python is the single source of truth for chess rules: it sends the FEN and the
complete list of legal moves (UCI, computed by python-chess); the browser only
ever offers moves from that list.

Consuming moves
---------------
``interactive_board`` returns the UCI string of a move the user has *just* made,
exactly once, and only if that move is legal on the ``board`` passed in. Apply it
and rerun so the board re-renders with the new position::

    board = st.session_state.board
    move = interactive_board(board, key="play_board")
    if move is not None:
        board.push_uci(move)
        st.rerun()

Why this is safe: Streamlit re-delivers a component's last value on every rerun.
The frontend tags each move with the FEN it was made from and a unique nonce;
the wrapper ignores values whose FEN differs from the current board and values
whose nonce it has already returned (tracked in ``st.session_state``).

Always pass a stable ``key``: with a key the iframe keeps its identity across
position changes (enabling move animation); without one Streamlit would remount
it every time the arguments change.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Union

import chess
import chess.svg

__all__ = [
    "interactive_board",
    "build_board_args",
    "evaluation_state",
    "legal_moves_uci",
    "piece_svgs",
    "resolve_move_value",
    "FRONTEND_DIR",
    "DEFAULT_KEY",
]

#: Directory holding ``index.html``; resolved relative to this file so the
#: package works from any checkout / zip extraction location.
FRONTEND_DIR: Path = Path(__file__).resolve().parent / "frontend"

#: Default widget key (override when showing more than one board on a page).
DEFAULT_KEY = "mindcheck_interactive_board"

_COMPONENT_NAME = "mindcheck_chessboard"
_NONCE_STATE_PREFIX = "_mindcheck_board_nonce::"
_DEFAULT_ARROW_COLOR = "#15781B"

SquareLike = Union[int, str]
ArrowLike = Union[chess.svg.Arrow, Sequence[Any], Mapping[str, Any]]

_component_func: Optional[Callable[..., Any]] = None


# ── Pure helpers (browser-free, unit-tested) ─────────────────────────────────


def _square_name(square: SquareLike) -> str:
    """Normalise a square given as an index (0-63) or a name (``"e4"``)."""
    if isinstance(square, bool):
        raise TypeError("square must be an int or a square name")
    if isinstance(square, int):
        if not 0 <= square < 64:
            raise ValueError(f"square index out of range: {square}")
        return chess.square_name(square)
    if isinstance(square, str):
        name = square.strip().lower()
        if name not in chess.SQUARE_NAMES:
            raise ValueError(f"invalid square name: {square!r}")
        return name
    raise TypeError(f"square must be an int or a square name, got {type(square).__name__}")


def legal_moves_uci(board: chess.Board) -> List[str]:
    """Return all legal moves of ``board`` in UCI, sorted for deterministic output.

    Castling uses standard king-destination encoding (``e1g1``) for normal chess
    and python-chess's king-takes-rook encoding for Chess960 boards. Promotions
    appear once per promotion piece (``e7e8q``, ``e7e8r``, ``e7e8b``, ``e7e8n``).
    """
    return sorted(board.uci(move) for move in board.legal_moves)


@lru_cache(maxsize=1)
def piece_svgs() -> Dict[str, str]:
    """Return python-chess piece SVGs keyed by FEN symbol (``P``..``K``, ``p``..``k``)."""
    return {sym: chess.svg.piece(chess.Piece.from_symbol(sym)) for sym in "PNBRQKpnbrqk"}


def _normalise_last_move(last_move: Optional[Union[chess.Move, str]]) -> Optional[List[str]]:
    if last_move is None:
        return None
    move = chess.Move.from_uci(last_move) if isinstance(last_move, str) else last_move
    if not move:  # null move
        return None
    return [chess.square_name(move.from_square), chess.square_name(move.to_square)]


def _normalise_arrow(arrow: ArrowLike) -> Dict[str, str]:
    if isinstance(arrow, chess.svg.Arrow):
        tail, head, color = arrow.tail, arrow.head, arrow.color
    elif isinstance(arrow, Mapping):
        tail, head = arrow["from"], arrow["to"]
        color = arrow.get("color", _DEFAULT_ARROW_COLOR)
    else:
        items = list(arrow)
        if len(items) not in (2, 3):
            raise ValueError(f"arrow must be (from, to) or (from, to, color): {arrow!r}")
        tail, head = items[0], items[1]
        color = items[2] if len(items) == 3 else _DEFAULT_ARROW_COLOR
    # chess.svg.Arrow uses colour names like "green"; map its defaults to hex.
    color = {"green": "#15781B", "red": "#882020", "yellow": "#e68f00", "blue": "#003088"}.get(
        str(color), str(color)
    )
    return {"from": _square_name(tail), "to": _square_name(head), "color": color}


def evaluation_state(
    board: chess.Board,
    cp: Optional[int],
    mate: Optional[int],
    placeholder: str = "no engine",
) -> Dict[str, Any]:
    """``{"share", "label"}`` for the built-in eval bar (scores from White's side).

    A finished game shows its result instead of an engine score; missing engine
    data gives ``share=None`` and the ``placeholder`` label (never a made-up number).
    """
    from src.ui.components.eval_bar import eval_bar_state

    if board.is_checkmate():
        white_won = board.turn == chess.BLACK
        return {"share": 100.0 if white_won else 0.0, "label": "1-0" if white_won else "0-1"}
    if board.is_game_over():
        return {"share": 50.0, "label": "½-½"}
    share, label = eval_bar_state(cp, mate)
    if share is None:
        label = placeholder
    return {"share": share, "label": label}


def build_board_args(
    board: chess.Board,
    *,
    orientation: str = "white",
    interactive: bool = True,
    last_move: Optional[Union[chess.Move, str]] = None,
    highlights: Optional[Mapping[SquareLike, str]] = None,
    arrows: Optional[Iterable[ArrowLike]] = None,
    size: int = 480,
    show_eval: bool = False,
    eval_cp: Optional[int] = None,
    eval_mate: Optional[int] = None,
    eval_placeholder: str = "no engine",
) -> Dict[str, Any]:
    """Build the JSON-serialisable argument dict sent to the frontend.

    Args:
        board:       Position to display. Its legal moves define what the user may play.
        orientation: ``"white"`` (White at the bottom) or ``"black"``.
        interactive: When ``False`` the board is display-only (no legal moves sent).
        last_move:   Move to highlight; defaults to ``board.peek()`` if the board has a
                     move stack.
        highlights:  Mapping square -> CSS colour (e.g. ``{chess.E4: "#f1c40f88"}``).
        arrows:      ``chess.svg.Arrow`` objects, ``(from, to[, color])`` tuples, or
                     ``{"from", "to", "color"}`` dicts.
        size:        Maximum board edge in CSS pixels (shrinks to fit narrow columns).
        show_eval:   Draw an evaluation bar beside the board, at the board's exact height.
        eval_cp:     Engine score in centipawns from White's side (``None``: no engine data).
        eval_mate:   Mate in N from White's side (negative: Black mates); overrides ``eval_cp``.
        eval_placeholder: Bar label when there is no score (e.g. ``"hidden"`` in a quiz).
    """
    if orientation not in ("white", "black"):
        raise ValueError(f"orientation must be 'white' or 'black', got {orientation!r}")
    size = int(size)
    if size < 160:
        raise ValueError("size must be at least 160 px")

    if last_move is None and board.move_stack:
        last_move = board.peek()

    check_square: Optional[str] = None
    if board.is_check():
        king = board.king(board.turn)
        if king is not None:
            check_square = chess.square_name(king)

    over = board.is_game_over()
    return {
        "fen": board.fen(),
        "turn": "w" if board.turn == chess.WHITE else "b",
        "legalMoves": legal_moves_uci(board) if interactive and not over else [],
        "orientation": orientation,
        "interactive": bool(interactive) and not over,
        "lastMove": _normalise_last_move(last_move),
        "check": check_square,
        "highlights": {_square_name(sq): str(c) for sq, c in (highlights or {}).items()},
        "arrows": [_normalise_arrow(a) for a in (arrows or [])],
        "size": size,
        "pieces": piece_svgs(),
        "evaluation": (
            evaluation_state(board, eval_cp, eval_mate, eval_placeholder) if show_eval else None
        ),
    }


def resolve_move_value(
    value: Any, board: chess.Board, consumed_nonce: Optional[str]
) -> Optional[str]:
    """Validate a raw component value and return its UCI move, or ``None``.

    A value is accepted only if it is a dict ``{"uci", "fen", "nonce"}`` whose
    ``nonce`` differs from ``consumed_nonce`` (not already returned), whose ``fen``
    equals ``board.fen()`` (made on this exact position) and whose ``uci`` is a
    legal move on ``board``.
    """
    if not isinstance(value, Mapping):
        return None
    uci, fen, nonce = value.get("uci"), value.get("fen"), value.get("nonce")
    if not isinstance(uci, str) or not isinstance(fen, str) or nonce is None:
        return None
    if consumed_nonce is not None and str(nonce) == consumed_nonce:
        return None
    if fen != board.fen():
        return None
    try:
        move = chess.Move.from_uci(uci)
    except (ValueError, chess.InvalidMoveError):
        return None
    if move not in board.legal_moves:
        return None
    return board.uci(move)


# ── Streamlit wrapper ────────────────────────────────────────────────────────


def _get_component() -> Callable[..., Any]:
    global _component_func
    if _component_func is None:
        import streamlit.components.v1 as components

        index = FRONTEND_DIR / "index.html"
        if not index.is_file():
            raise FileNotFoundError(f"chessboard frontend missing: {index}")
        _component_func = components.declare_component(_COMPONENT_NAME, path=str(FRONTEND_DIR))
    return _component_func


def interactive_board(
    board: chess.Board,
    *,
    orientation: str = "white",
    interactive: bool = True,
    last_move: Optional[Union[chess.Move, str]] = None,
    highlights: Optional[Mapping[SquareLike, str]] = None,
    arrows: Optional[Iterable[ArrowLike]] = None,
    size: int = 480,
    key: Optional[str] = DEFAULT_KEY,
    show_eval: bool = False,
    eval_cp: Optional[int] = None,
    eval_mate: Optional[int] = None,
    eval_placeholder: str = "no engine",
) -> Optional[str]:
    """Render an interactive board and return a newly played move (UCI) or ``None``.

    The returned move is guaranteed legal on ``board`` and is returned only once.
    The caller should push it and call ``st.rerun()`` (see module docstring).
    With ``show_eval`` an evaluation bar is drawn beside the board (see
    :func:`build_board_args`).
    """
    import streamlit as st

    args = build_board_args(
        board,
        orientation=orientation,
        interactive=interactive,
        last_move=last_move,
        highlights=highlights,
        arrows=arrows,
        size=size,
        show_eval=show_eval,
        eval_cp=eval_cp,
        eval_mate=eval_mate,
        eval_placeholder=eval_placeholder,
    )
    value = _get_component()(**args, key=key, default=None)

    state_key = f"{_NONCE_STATE_PREFIX}{key}"
    consumed = st.session_state.get(state_key)
    uci = resolve_move_value(value, board, consumed)
    if isinstance(value, Mapping) and value.get("nonce") is not None:
        # Mark every delivered value as consumed (valid or not) so it never replays.
        st.session_state[state_key] = str(value["nonce"])
    return uci
