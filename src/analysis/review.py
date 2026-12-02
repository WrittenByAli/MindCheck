"""Whole-game review: win%, per-move accuracy, classification, player accuracy.

Formulas
--------
* **Win%** (Lichess): ``50 + 50 * (2 / (1 + exp(-0.00368208 * cp)) - 1)``.
  As in lila (``WinPercent.fromCentiPawns``) the centipawn input is clamped to
  ``[-1000, 1000]``.
* **Per-move accuracy** (Lichess ``AccuracyPercent.fromWinPercents``):
  ``103.1668100711649 * exp(-0.04354415386753951 * (before - after))
  - 3.166924740191411``, plus lila's ``+1`` "uncertainty bonus", clamped to
  ``[0, 100]``; a move that does not lose win% scores exactly 100.  ``before``
  and ``after`` are win% from the **mover's** side.
* **Game accuracy per player** (Lichess ``AccuracyPercent.gameAccuracy``): the
  mean of (a) the volatility-weighted mean of the player's move accuracies,
  where each move's weight is the standard deviation of White-side win% over
  a sliding window (window size ``clamp(n_moves // 10, 2, 8)``, weight clamped
  to ``[0.5, 12]``) and (b) the harmonic mean of the player's move accuracies
  (each floored at 1).  This reproduces lila's algorithm; the only input
  difference is that the first win% comes from the engine's evaluation of the
  actual start position, whereas lila uses a fixed +15 cp constant.

Mate handling (documented choice)
---------------------------------
* For the accuracy formulas (per-move and game) a forced mate is converted to
  ``±1000`` cp before the win% transform, which is what lila's clamp produces.
* For **classification** win% loss, a forced mate counts as 100% / 0% for the
  mating / mated side (so throwing away a mate is a large loss), and the
  separate ``missed_mate`` flag is raised when the mover had a forced mate
  before the move and no longer has one after it.

Average centipawn loss uses mover-side scores with mates mapped to ±1000 cp
and centipawns clamped to ±1000, per-move loss floored at 0.

No evaluation is ever invented: if the engine is unavailable or an evaluation
is missing, the affected fields are ``None`` and game accuracy is ``None``.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import math
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import chess
import chess.pgn

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.analysis.engine import ENGINE_UNAVAILABLE_MESSAGE, PositionEval  # noqa: E402
from src.analysis.move_explainer import MoveExplanation, explain_move  # noqa: E402

__all__ = [
    "CLASSIFICATIONS",
    "EvalProvider",
    "GameReview",
    "MoveReview",
    "PlayerSummary",
    "classify_move",
    "game_accuracy",
    "move_accuracy",
    "review_game",
    "review_pgn_game",
    "win_percent",
    "win_percent_for",
]

# ── Constants ─────────────────────────────────────────────────────────────────

WIN_MULTIPLIER = -0.00368208
CP_CLAMP = 1000
MATE_CP = 1000
ACC_A = 103.1668100711649
ACC_K = -0.04354415386753951
ACC_B = -3.166924740191411
ACC_UNCERTAINTY_BONUS = 1.0

EXCELLENT_MAX_LOSS = 2.0
GOOD_MAX_LOSS = 5.0
INACCURACY_MAX_LOSS = 10.0
MISTAKE_MAX_LOSS = 20.0  # >= this is a blunder

CLASSIFICATIONS: Tuple[str, ...] = (
    "best",
    "excellent",
    "good",
    "inaccuracy",
    "mistake",
    "blunder",
)

WINDOW_MIN, WINDOW_MAX = 2, 8
WEIGHT_MIN, WEIGHT_MAX = 0.5, 12.0
ACCURACY_METHOD = (
    "Lichess game accuracy (volatility-weighted mean averaged with harmonic mean); "
    "start position scored by the engine instead of lila's fixed +15 cp."
)


# ── Formulas ──────────────────────────────────────────────────────────────────


def win_percent(cp: float) -> float:
    """Lichess win% (0–100) for a centipawn score; input clamped to ±1000."""
    c = max(-CP_CLAMP, min(CP_CLAMP, cp))
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(WIN_MULTIPLIER * c)) - 1.0)


def win_percent_for(ev: PositionEval, color: chess.Color, mate_is_certain: bool = True) -> float:
    """Win% of ``ev`` from ``color``'s side.

    Args:
        mate_is_certain: ``True`` maps a forced mate to 100 / 0 (classification);
            ``False`` maps it to ±1000 cp first, as lila does (accuracy).
    """
    side = ev.mating_side()
    if side is not None and mate_is_certain:
        return 100.0 if side == color else 0.0
    return win_percent(ev.cp_for(color, mate_cp=MATE_CP, cap=CP_CLAMP))


def move_accuracy(win_before: float, win_after: float) -> float:
    """Lichess per-move accuracy from mover-side win% before/after the move."""
    if win_after >= win_before:
        return 100.0
    raw = ACC_A * math.exp(ACC_K * (win_before - win_after)) + ACC_B
    return max(0.0, min(100.0, raw + ACC_UNCERTAINTY_BONUS))


def classify_move(win_loss: float, played_best: bool) -> str:
    """Classify a move by the mover's win% loss (thresholds in module constants)."""
    if played_best:
        return "best"
    if win_loss < EXCELLENT_MAX_LOSS:
        return "excellent"
    if win_loss < GOOD_MAX_LOSS:
        return "good"
    if win_loss < INACCURACY_MAX_LOSS:
        return "inaccuracy"
    if win_loss < MISTAKE_MAX_LOSS:
        return "mistake"
    return "blunder"


def _harmonic_mean(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return len(values) / sum(1.0 / max(1.0, v) for v in values)


def _weighted_mean(pairs: Sequence[Tuple[float, float]]) -> Optional[float]:
    total_w = sum(w for _, w in pairs)
    if not pairs or total_w <= 0:
        return None
    return sum(v * w for v, w in pairs) / total_w


def game_accuracy(
    white_win_percents: Sequence[float], start_color: chess.Color = chess.WHITE
) -> Dict[chess.Color, Optional[float]]:
    """Per-player Lichess game accuracy from White-side win% of every position.

    Args:
        white_win_percents: Win% (White's side, lila mate handling) for the
            start position followed by the position after each move, so
            ``len == n_moves + 1``.
        start_color: Side that played the first move.

    Returns:
        ``{chess.WHITE: acc, chess.BLACK: acc}``; ``None`` for a player with no
        moves.
    """
    wins = list(white_win_percents)
    n = len(wins) - 1
    result: Dict[chess.Color, Optional[float]] = {chess.WHITE: None, chess.BLACK: None}
    if n < 1:
        return result
    size = max(WINDOW_MIN, min(WINDOW_MAX, n // 10))
    windows = [wins[:size]] * (size - 2) + [wins[i : i + size] for i in range(len(wins) - size + 1)]
    weights = [max(WEIGHT_MIN, min(WEIGHT_MAX, statistics.pstdev(w))) for w in windows]
    per_color: Dict[chess.Color, List[Tuple[float, float]]] = {chess.WHITE: [], chess.BLACK: []}
    for i in range(n):
        color = start_color if i % 2 == 0 else not start_color
        prev, nxt = wins[i], wins[i + 1]
        before, after = (prev, nxt) if color == chess.WHITE else (100.0 - prev, 100.0 - nxt)
        per_color[color].append((move_accuracy(before, after), weights[i]))
    for color, pairs in per_color.items():
        wmean = _weighted_mean(pairs)
        hmean = _harmonic_mean([a for a, _ in pairs])
        if wmean is not None and hmean is not None:
            result[color] = (wmean + hmean) / 2.0
    return result


# ── Data model ────────────────────────────────────────────────────────────────


@dataclass
class MoveReview:
    """Review of one move.

    ``win_before`` / ``win_after`` / ``win_loss`` are mover-side win% with
    mate = 100/0 (classification scale); ``accuracy`` uses lila's mate
    handling (see module docstring).  Engine fields are ``None`` when no
    evaluation was available.
    """

    ply: int  # 1-based index of the move in the game
    move_number: int
    color: chess.Color
    side: str  # "white" / "black"
    san: str
    uci: str
    eval_before: Optional[PositionEval]
    eval_after: Optional[PositionEval]
    best_move_san: Optional[str]
    best_move_uci: Optional[str]
    win_before: Optional[float]
    win_after: Optional[float]
    win_loss: Optional[float]
    accuracy: Optional[float]
    cp_loss: Optional[int]
    classification: Optional[str]
    missed_mate: bool
    explanation: Optional[MoveExplanation]


@dataclass
class PlayerSummary:
    """Per-player totals."""

    color: chess.Color
    accuracy: Optional[float]
    counts: Dict[str, int]
    missed_mates: int
    acpl: Optional[float]
    moves: int
    analysed_moves: int
    accuracy_method: str = ACCURACY_METHOD


@dataclass
class GameReview:
    """Complete review of one game."""

    moves: List[MoveReview]
    white: PlayerSummary
    black: PlayerSummary
    evals: List[Optional[PositionEval]]
    engine_used: bool
    unavailable_reason: Optional[str] = None
    notes: List[str] = field(default_factory=list)

    def player(self, color: chess.Color) -> PlayerSummary:
        """Summary for ``color``."""
        return self.white if color == chess.WHITE else self.black


class EvalProvider(Protocol):
    """Anything with ChessEngine-compatible ``analyse_game`` (e.g. a test fake)."""

    @property
    def available(self) -> bool:  # pragma: no cover - protocol
        ...

    unavailable_reason: Optional[str]

    def analyse_game(
        self,
        boards: Sequence[chess.Board],
        depth: Optional[int] = None,
        time: Optional[float] = None,
        multipv: int = 1,
        progress: Optional[object] = None,
    ) -> List[Optional[PositionEval]]: ...  # pragma: no cover - protocol


# ── Review ────────────────────────────────────────────────────────────────────


def _positions(start: chess.Board, moves: Sequence[chess.Move]) -> List[chess.Board]:
    boards = [start.copy(stack=False)]
    cur = start.copy(stack=False)
    for i, mv in enumerate(moves):
        if not cur.is_legal(mv):
            raise ValueError(f"Illegal move #{i + 1} {mv.uci()} in {cur.fen()}")
        cur.push(mv)
        boards.append(cur.copy(stack=False))
    return boards


def _missed_mate(before: PositionEval, after: PositionEval, mover: chess.Color) -> bool:
    if before.mating_side() != mover or before.terminal is not None:
        return False
    return after.mating_side() != mover


def _review_move(
    board: chess.Board,
    move: chess.Move,
    ply: int,
    ev_b: Optional[PositionEval],
    ev_a: Optional[PositionEval],
    explain: bool,
) -> MoveReview:
    mover = board.turn
    win_b = win_a = loss = acc = None
    cp_loss: Optional[int] = None
    cls: Optional[str] = None
    missed = False
    if ev_b is not None and ev_a is not None:
        win_b, win_a = win_percent_for(ev_b, mover), win_percent_for(ev_a, mover)
        loss = max(0.0, win_b - win_a)
        acc = move_accuracy(
            win_percent_for(ev_b, mover, mate_is_certain=False),
            win_percent_for(ev_a, mover, mate_is_certain=False),
        )
        cp_b = ev_b.cp_for(mover, mate_cp=MATE_CP, cap=CP_CLAMP)
        cp_loss = max(0, cp_b - ev_a.cp_for(mover, mate_cp=MATE_CP, cap=CP_CLAMP))
        best = ev_b.best_move_uci == move.uci() or ev_a.terminal == "checkmate"
        cls = classify_move(loss, best)
        missed = _missed_mate(ev_b, ev_a, mover)
    expl = explain_move(board, move, ev_b, ev_a, cls, loss, missed_mate=missed) if explain else None
    return MoveReview(
        ply=ply,
        move_number=board.fullmove_number,
        color=mover,
        side="white" if mover == chess.WHITE else "black",
        san=board.san(move),
        uci=move.uci(),
        eval_before=ev_b,
        eval_after=ev_a,
        best_move_san=ev_b.best_move_san if ev_b else None,
        best_move_uci=ev_b.best_move_uci if ev_b else None,
        win_before=win_b,
        win_after=win_a,
        win_loss=loss,
        accuracy=acc,
        cp_loss=cp_loss,
        classification=cls,
        missed_mate=missed,
        explanation=expl,
    )


def _summarise(
    color: chess.Color, moves: List[MoveReview], accuracy: Optional[float]
) -> PlayerSummary:
    mine = [m for m in moves if m.color == color]
    analysed = [m for m in mine if m.classification is not None]
    counts = {c: sum(1 for m in analysed if m.classification == c) for c in CLASSIFICATIONS}
    losses = [m.cp_loss for m in analysed if m.cp_loss is not None]
    return PlayerSummary(
        color=color,
        accuracy=accuracy,
        counts=counts,
        missed_mates=sum(1 for m in analysed if m.missed_mate),
        acpl=(sum(losses) / len(losses)) if losses else None,
        moves=len(mine),
        analysed_moves=len(analysed),
    )


def _resolve_evals(
    boards: List[chess.Board],
    evals: Optional[Sequence[Optional[PositionEval]]],
    engine: Optional[EvalProvider],
    depth: Optional[int],
    time: Optional[float],
    progress: Optional[object],
) -> Tuple[List[Optional[PositionEval]], Optional[str]]:
    if evals is not None:
        if len(evals) != len(boards):
            raise ValueError(f"expected {len(boards)} evals (start + each move), got {len(evals)}")
        return list(evals), None
    if engine is None:
        return [None] * len(boards), f"{ENGINE_UNAVAILABLE_MESSAGE} (no engine supplied)"
    if not engine.available:
        return [None] * len(boards), engine.unavailable_reason or ENGINE_UNAVAILABLE_MESSAGE
    out = engine.analyse_game(boards, depth=depth, time=time, progress=progress)
    reason = None if engine.available else engine.unavailable_reason
    return list(out), reason


def review_game(
    start_board: chess.Board,
    moves: Sequence[chess.Move],
    evals: Optional[Sequence[Optional[PositionEval]]] = None,
    engine: Optional[EvalProvider] = None,
    depth: Optional[int] = None,
    time: Optional[float] = None,
    explain: bool = True,
    progress: Optional[object] = None,
) -> GameReview:
    """Review a game given its start position and moves.

    Args:
        start_board: Starting position (standard or from FEN); not modified.
        moves: Moves in order; each must be legal.
        evals: Pre-computed evaluations, one per position (start position
            first, so ``len(moves) + 1``).  Takes precedence over ``engine``.
        engine: A :class:`~src.analysis.engine.ChessEngine` (or compatible
            fake) used when ``evals`` is not given.
        depth / time: Search limit per position for ``engine``.
        explain: Build a :class:`MoveExplanation` for each move.
        progress: ``progress(done, total)`` callback forwarded to the engine.

    Raises:
        ValueError: On an illegal move or a wrong-length ``evals`` list.
    """
    boards = _positions(start_board, moves)
    ev_list, reason = _resolve_evals(boards, evals, engine, depth, time, progress)
    reviews = [
        _review_move(boards[i], mv, i + 1, ev_list[i], ev_list[i + 1], explain)
        for i, mv in enumerate(moves)
    ]
    notes: List[str] = []
    acc: Dict[chess.Color, Optional[float]] = {chess.WHITE: None, chess.BLACK: None}
    if ev_list and all(e is not None for e in ev_list):
        wins = [win_percent_for(e, chess.WHITE, mate_is_certain=False) for e in ev_list if e]
        acc = game_accuracy(wins, start_board.turn)
    elif any(e is not None for e in ev_list):
        notes.append("Some positions have no engine evaluation; game accuracy not computed.")
    return GameReview(
        moves=reviews,
        white=_summarise(chess.WHITE, reviews, acc[chess.WHITE]),
        black=_summarise(chess.BLACK, reviews, acc[chess.BLACK]),
        evals=ev_list,
        engine_used=any(e is not None and e.terminal is None for e in ev_list),
        unavailable_reason=reason,
        notes=notes,
    )


def review_pgn_game(game: chess.pgn.Game, **kwargs: object) -> GameReview:
    """Convenience wrapper: review the mainline of a parsed PGN game."""
    return review_game(game.board(), list(game.mainline_moves()), **kwargs)  # type: ignore[arg-type]
