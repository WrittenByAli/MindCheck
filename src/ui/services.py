"""Cached back-end services shared by every app mode.

* one Stockfish process per server (``st.cache_resource``), with an explicit
  "not installed" state;
* game loading into a light :class:`LoadedGame` record;
* whole-game engine reviews cached in ``st.session_state`` by game id + depth;
* neural plan analysis (cached by positions + model) and an incremental variant
  for games that are still being played;
* single-position evaluations cached by FEN + depth.

Nothing here fabricates numbers: a missing engine or model yields ``None`` /
an explicit error that the views display as such.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import atexit
import hashlib
import io
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import chess
import chess.pgn
import streamlit as st

from src.analysis.engine import ChessEngine, PositionEval
from src.analysis.review import GameReview, MoveReview, review_game
from src.tracking.state_tracker import TemporalPlanTracker
from src.ui.inference_runner import (
    DEFAULT_MODEL_KEY,
    PlyAnalysis,
    analyse_positions,
    get_inference_engine,
    run_full_game_analysis,
)

__all__ = [
    "ENGINE_DISABLE_ENV",
    "STRENGTHS",
    "INSTALL_HELP",
    "LoadedGame",
    "get_chess_engine",
    "load_game",
    "game_from_moves",
    "pgn_text",
    "get_review",
    "get_plan_analysis",
    "incremental_plan_analysis",
    "eval_position",
    "review_single_move",
]

_ROOT = Path(__file__).resolve().parents[2]

#: Set to ``1`` to run the app as if Stockfish were not installed (tests, demos).
ENGINE_DISABLE_ENV = "MINDCHECK_DISABLE_ENGINE"

#: Analysis strength -> engine depth per position.
STRENGTHS: Dict[str, int] = {"Fast": 10, "Normal": 14, "Deep": 18}

INSTALL_HELP = (
    "**Install Stockfish (free, ~2 minutes):** download "
    "`stockfish-windows-x86-64-universal.zip` from the official releases page "
    "(github.com/official-stockfish/Stockfish/releases), unzip it, and place the "
    "executable at `stockfish/stockfish.exe` inside the project folder (Linux/macOS: "
    "`stockfish/stockfish`, or install it on your PATH). Then restart the app."
)

_MAX_REVIEWS = 6
_MAX_EVALS = 400


# ── Engine ───────────────────────────────────────────────────────────────────


def _close_at_exit(engine: ChessEngine) -> None:
    """Quit Stockfish when the interpreter exits.

    python-chess drives the engine from a non-daemon thread, and Python joins
    those threads *before* running ``atexit`` handlers, so a plain ``atexit``
    hook would never fire and the process would hang on exit.
    ``threading._register_atexit`` runs before that join.
    """
    register = getattr(threading, "_register_atexit", None)
    try:
        (register or atexit.register)(engine.close)
    except RuntimeError:  # interpreter already shutting down
        atexit.register(engine.close)


@st.cache_resource(show_spinner=False)
def _engine_resource(disabled: bool) -> ChessEngine:
    if disabled:
        # An explicit path that does not exist yields the normal "not found" state.
        return ChessEngine(binary_path=str(_ROOT / "stockfish" / "__disabled__"))
    engine = ChessEngine()
    if engine.available:
        _close_at_exit(engine)
    return engine


def get_chess_engine() -> ChessEngine:
    """The shared Stockfish wrapper (check ``.available`` before relying on it)."""
    return _engine_resource(os.environ.get(ENGINE_DISABLE_ENV, "") == "1")


# ── Games ────────────────────────────────────────────────────────────────────


@dataclass
class LoadedGame:
    """A game's mainline expanded into boards and SAN strings."""

    game_id: str
    headers: Dict[str, str]
    start: chess.Board
    moves: List[chess.Move]
    boards: List[chess.Board]  # start position first; len(moves) + 1 entries
    sans: List[str]
    fens: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def total_plies(self) -> int:
        return len(self.moves)

    def title(self) -> str:
        h = self.headers
        return f"{h.get('White', '?')} vs {h.get('Black', '?')}"


def _build(start: chess.Board, moves: Sequence[chess.Move], headers: Dict[str, str]) -> LoadedGame:
    boards = [start.copy(stack=False)]
    sans: List[str] = []
    for mv in moves:
        sans.append(boards[-1].san(mv))
        nxt = boards[-1].copy()
        nxt.push(mv)
        boards.append(nxt)
    fens = tuple(b.fen() for b in boards)
    gid = hashlib.sha1("|".join(fens).encode()).hexdigest()
    return LoadedGame(
        game_id=gid,
        headers=dict(headers),
        start=boards[0],
        moves=list(moves),
        boards=boards,
        sans=sans,
        fens=fens,
    )


def load_game(game: chess.pgn.Game) -> LoadedGame:
    """Expand a parsed PGN game (identified by its positions, not its headers)."""
    return _build(game.board(), list(game.mainline_moves()), dict(game.headers))


def game_from_moves(
    start_fen: str, moves_uci: Sequence[str], headers: Optional[Dict[str, str]] = None
) -> LoadedGame:
    """Build a game from a start FEN and UCI moves (e.g. a game played in the app)."""
    start = chess.Board(start_fen)
    moves: List[chess.Move] = []
    board = start.copy()
    for uci in moves_uci:
        mv = chess.Move.from_uci(uci)
        if mv not in board.legal_moves:
            raise ValueError(f"illegal move {uci} in {board.fen()}")
        moves.append(mv)
        board.push(mv)
    return _build(start, moves, headers or {})


def pgn_text(lg: LoadedGame, result: Optional[str] = None) -> str:
    """Export a :class:`LoadedGame` as PGN text."""
    game = chess.pgn.Game()
    for k, v in lg.headers.items():
        game.headers[k] = v
    if lg.start.fen() != chess.STARTING_FEN:
        game.setup(lg.start)
    node: chess.pgn.GameNode = game
    for mv in lg.moves:
        node = node.add_variation(mv)
    if result:
        game.headers["Result"] = result
    out = io.StringIO()
    print(game, file=out, end="\n")
    return out.getvalue()


# ── Engine review (whole game) ───────────────────────────────────────────────


def get_review(
    lg: LoadedGame,
    depth: int,
    engine: Optional[ChessEngine] = None,
    progress: Optional[Callable[[int, int], None]] = None,
) -> GameReview:
    """Review a game once and cache it in the session (key: game id + depth).

    Without an available engine the review still carries explanations, with
    every evaluation, classification and accuracy left as ``None``.
    """
    engine = engine if engine is not None else get_chess_engine()
    key = (lg.game_id, depth if engine.available else "no-engine")
    cache: Dict[tuple, GameReview] = st.session_state.setdefault("review_cache", {})
    if key in cache:
        return cache[key]
    review = review_game(
        lg.start,
        lg.moves,
        engine=engine if engine.available else None,
        depth=depth,
        progress=progress,
    )
    if engine.available and review.unavailable_reason:
        # The engine died mid-review: do not cache a partial result as final.
        return review
    if len(cache) >= _MAX_REVIEWS:
        cache.pop(next(iter(cache)))
    cache[key] = review
    return review


# ── Plan analysis ────────────────────────────────────────────────────────────


def get_plan_analysis(lg: LoadedGame, model_key: str = DEFAULT_MODEL_KEY) -> List[PlyAnalysis]:
    """Per-ply plan analysis for a finished game (index ``i`` = after ply ``i+1``)."""
    if len(lg.fens) < 2:
        return []
    # Session-level memo on top of st.cache_data, which unpickles a copy on every hit.
    cache: Dict[tuple, List[PlyAnalysis]] = st.session_state.setdefault("plan_cache", {})
    key = (lg.game_id, model_key)
    if key not in cache:
        if len(cache) >= _MAX_REVIEWS:
            cache.pop(next(iter(cache)))
        cache[key] = run_full_game_analysis(
            get_inference_engine(model_key), lg.game_id, lg.fens, model_key=model_key
        )
    return cache[key]


def incremental_plan_analysis(
    state_key: str, boards: List[chess.Board], model_key: str = DEFAULT_MODEL_KEY
) -> List[PlyAnalysis]:
    """Plan analysis for a game in progress, extended move by move.

    The tracker and results live in ``st.session_state[state_key]``. When the
    model changes or the game is not an extension of what was analysed (take
    back, new game), the analysis is rebuilt from the start.
    """
    fens = [b.fen() for b in boards]
    store = st.session_state.get(state_key)
    if (
        not store
        or store["model"] != model_key
        or len(store["fens"]) > len(fens)
        or fens[: len(store["fens"])] != store["fens"]
    ):
        store = {"model": model_key, "fens": fens[:1], "tracker": TemporalPlanTracker(), "pa": []}
    start = len(store["fens"])
    if start < len(fens):
        new = analyse_positions(
            get_inference_engine(model_key), boards, start=start, tracker=store["tracker"]
        )
        store["pa"] = store["pa"] + new
        store["fens"] = fens
    st.session_state[state_key] = store
    return store["pa"]


# ── Single positions ─────────────────────────────────────────────────────────


def eval_position(
    board: chess.Board, depth: int, engine: Optional[ChessEngine] = None
) -> Optional[PositionEval]:
    """Evaluate one position (cached per session by FEN + depth); ``None`` without engine."""
    engine = engine if engine is not None else get_chess_engine()
    if not engine.available and not board.is_game_over():
        return None
    cache: Dict[Tuple[str, int], Optional[PositionEval]] = st.session_state.setdefault(
        "eval_cache", {}
    )
    key = (board.fen(), depth)
    if key not in cache:
        ev = engine.evaluate(board, depth=depth)
        if ev is None:
            return None
        if len(cache) >= _MAX_EVALS:
            cache.pop(next(iter(cache)))
        cache[key] = ev
    return cache[key]


def review_single_move(
    board: chess.Board,
    move: chess.Move,
    eval_before: Optional[PositionEval],
    eval_after: Optional[PositionEval],
) -> MoveReview:
    """Classify and explain one move from the evaluations around it."""
    return review_game(board, [move], evals=[eval_before, eval_after]).moves[0]
