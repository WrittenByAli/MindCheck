"""Long-lived Stockfish wrapper for game review and play-against-engine.

Design rules
------------
* Every evaluation is reported from **White's** point of view (centipawns, or a
  mate distance signed for White: ``+3`` = White mates in 3, ``-2`` = Black
  mates in 2).
* The wrapper never raises into the caller because the engine is missing, slow
  or crashed.  It switches to an explicit *unavailable* state
  (:attr:`ChessEngine.available` is ``False`` and
  :attr:`ChessEngine.unavailable_reason` explains why) and evaluation methods
  return ``None``.  Nothing is ever fabricated (CLAUDE.md): a missing evaluation
  stays ``None``.
* Terminal positions (checkmate / stalemate / insufficient material) are scored
  from the rules of chess without asking the engine, because they are facts.

Binary discovery is delegated to
:meth:`src.utils.stockfish_client.StockfishAnalyzer._find_binary` so there is a
single list of candidate paths in the project.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import logging
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence

import chess
import chess.engine

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.utils.stockfish_client import StockfishAnalyzer  # noqa: E402

__all__ = [
    "DEFAULT_TIME",
    "ENGINE_UNAVAILABLE_MESSAGE",
    "ChessEngine",
    "EngineLine",
    "PositionEval",
    "engine_available",
    "find_engine_binary",
]

logger = logging.getLogger(__name__)

ENGINE_UNAVAILABLE_MESSAGE = (
    "Stockfish engine not available: engine evaluations, move classifications and "
    "accuracy scores are disabled."
)
DEFAULT_TIME = 0.15  # seconds per position when neither depth nor time is given
DEFAULT_THREADS = 1
DEFAULT_HASH_MB = 64
MAX_PV_PLIES = 10
MIN_SKILL, MAX_SKILL = 0, 20
MIN_ELO, MAX_ELO = 1320, 3190  # Stockfish's UCI_Elo range

ProgressCallback = Callable[[int, int], None]


# ── Data model ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class EngineLine:
    """One principal variation (a MultiPV line), White's point of view."""

    move_uci: str
    move_san: str
    cp: Optional[int]
    mate: Optional[int]
    pv_san: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class PositionEval:
    """Engine (or rules-of-chess) evaluation of one position.

    Attributes:
        cp: Centipawns from White's point of view, ``None`` when a mate is found.
        mate: Mate distance signed for White (``+N`` White mates, ``-N`` Black
            mates).  ``0`` only for a position that *is* checkmate; then
            :attr:`winner` tells who delivered it.
        best_move_uci / best_move_san: Engine's top move (``None`` if terminal).
        pv_san: Principal variation in SAN, starting with the best move.
        depth: Search depth reached (``0`` for terminal positions).
        lines: All MultiPV lines (``lines[0]`` is the best line).
        terminal: ``"checkmate"``, ``"stalemate"``, ``"insufficient_material"``
            or ``None``.
        winner: Colour that delivered checkmate (only for ``terminal ==
            "checkmate"``).
    """

    cp: Optional[int]
    mate: Optional[int]
    best_move_uci: Optional[str] = None
    best_move_san: Optional[str] = None
    pv_san: List[str] = field(default_factory=list)
    depth: int = 0
    lines: List[EngineLine] = field(default_factory=list)
    terminal: Optional[str] = None
    winner: Optional[chess.Color] = None

    @property
    def is_mate(self) -> bool:
        """True when the score is a forced mate (or the position is mate)."""
        return self.mate is not None

    def mate_for(self, color: chess.Color) -> Optional[int]:
        """Mate distance from ``color``'s side: positive = ``color`` mates.

        Returns ``None`` when there is no mate score.  For a position that is
        already checkmate this returns ``0`` for both sides; use
        :meth:`mating_side` to tell who delivered it.
        """
        if self.mate is None:
            return None
        return self.mate if color == chess.WHITE else -self.mate

    def mating_side(self) -> Optional[chess.Color]:
        """Colour that has (or has delivered) a forced mate, else ``None``."""
        if self.mate is None:
            return None
        if self.mate == 0:
            return self.winner
        return chess.WHITE if self.mate > 0 else chess.BLACK

    def cp_for(self, color: chess.Color, mate_cp: int = 1000, cap: Optional[int] = None) -> int:
        """Centipawn score from ``color``'s side; mates map to ``±mate_cp``.

        Args:
            color: Point of view.
            mate_cp: Value substituted for a forced mate.
            cap: Optional symmetric clamp applied to centipawn scores.
        """
        side = self.mating_side()
        if side is not None:
            value = mate_cp if side == chess.WHITE else -mate_cp
        else:
            value = int(self.cp or 0)
            if cap is not None:
                value = max(-cap, min(cap, value))
        return value if color == chess.WHITE else -value

    def format(self) -> str:
        """Human-readable score from White's side: ``+0.39``, ``#3``, ``#-2``."""
        if self.terminal == "checkmate":
            return "1-0" if self.winner == chess.WHITE else "0-1"
        if self.mate is not None:
            return f"#{self.mate}"
        return f"{(self.cp or 0) / 100:+.2f}"


# ── Module-level helpers ──────────────────────────────────────────────────────


def find_engine_binary(explicit: Optional[str] = None) -> Optional[str]:
    """Return an absolute Stockfish path using the project's discovery rules."""
    path = StockfishAnalyzer._find_binary(explicit)
    return str(Path(path).resolve()) if path else None


def engine_available(explicit: Optional[str] = None) -> bool:
    """True when a Stockfish binary can be located (it is not launched)."""
    return find_engine_binary(explicit) is not None


def _score_to_cp_mate(score: chess.engine.PovScore) -> tuple[Optional[int], Optional[int]]:
    white = score.white()
    if white.is_mate():
        return None, white.mate()
    return white.score(), None


def _pv_to_san(board: chess.Board, pv: Sequence[chess.Move]) -> List[str]:
    """Convert a PV to SAN, stopping at the first illegal move (defensive)."""
    out: List[str] = []
    tmp = board.copy(stack=False)
    for mv in list(pv)[:MAX_PV_PLIES]:
        if not tmp.is_legal(mv):
            break
        out.append(tmp.san(mv))
        tmp.push(mv)
    return out


def terminal_eval(board: chess.Board) -> Optional[PositionEval]:
    """Score a finished position from the rules of chess, else ``None``."""
    if board.is_checkmate():
        return PositionEval(cp=None, mate=0, terminal="checkmate", winner=not board.turn)
    if board.is_stalemate():
        return PositionEval(cp=0, mate=None, terminal="stalemate")
    if board.is_insufficient_material():
        return PositionEval(cp=0, mate=None, terminal="insufficient_material")
    return None


def _info_to_line(board: chess.Board, info: dict) -> Optional[EngineLine]:
    pv = info.get("pv") or []
    score = info.get("score")
    if not pv or score is None or not board.is_legal(pv[0]):
        return None
    cp, mate = _score_to_cp_mate(score)
    return EngineLine(
        move_uci=pv[0].uci(),
        move_san=board.san(pv[0]),
        cp=cp,
        mate=mate,
        pv_san=_pv_to_san(board, pv),
    )


def _infos_to_eval(board: chess.Board, infos: List[dict]) -> Optional[PositionEval]:
    lines = [ln for ln in (_info_to_line(board, i) for i in infos) if ln is not None]
    if not lines:
        return None
    best = lines[0]
    return PositionEval(
        cp=best.cp,
        mate=best.mate,
        best_move_uci=best.move_uci,
        best_move_san=best.move_san,
        pv_san=list(best.pv_san),
        depth=int(infos[0].get("depth", 0) or 0),
        lines=lines,
    )


# ── Engine wrapper ────────────────────────────────────────────────────────────


class ChessEngine:
    """One long-lived ``chess.engine.SimpleEngine`` (Stockfish) process.

    Thread-safe (calls are serialised with a lock).  Use as a context manager
    or call :meth:`close` explicitly.  When the binary is missing or the process
    dies, :attr:`available` becomes ``False`` and methods return ``None`` /
    lists of ``None`` instead of raising.

    Args:
        binary_path: Explicit Stockfish path; ``None`` uses project discovery.
        threads: UCI ``Threads``.
        hash_mb: UCI ``Hash`` in MB.
        default_depth: Depth used when a call passes neither depth nor time.
        default_time: Seconds per position used when nothing else is given.
    """

    def __init__(
        self,
        binary_path: Optional[str] = None,
        threads: int = DEFAULT_THREADS,
        hash_mb: int = DEFAULT_HASH_MB,
        default_depth: Optional[int] = None,
        default_time: Optional[float] = DEFAULT_TIME,
    ) -> None:
        self._engine: Optional[chess.engine.SimpleEngine] = None
        self._lock = threading.Lock()
        self.binary_path: Optional[str] = None
        self.unavailable_reason: Optional[str] = None
        self.engine_name: Optional[str] = None
        self.default_depth = default_depth
        self.default_time = default_time

        path = find_engine_binary(binary_path)
        if path is None:
            self.unavailable_reason = f"{ENGINE_UNAVAILABLE_MESSAGE} (no Stockfish binary found)"
            logger.info(self.unavailable_reason)
            return
        try:
            self._engine = chess.engine.SimpleEngine.popen_uci(path)
            self._engine.configure(self._base_options(threads, hash_mb))
            self.binary_path = path
            self.engine_name = str(self._engine.id.get("name", "Stockfish"))
        except Exception as exc:  # any launch failure -> unavailable
            self._mark_dead(f"failed to start {path}: {exc}")

    # ------------------------------------------------------------------ #
    # State                                                               #
    # ------------------------------------------------------------------ #

    @property
    def available(self) -> bool:
        """True while a live engine process is attached."""
        return self._engine is not None

    def _base_options(self, threads: int, hash_mb: int) -> dict:
        assert self._engine is not None
        opts: dict = {}
        if "Threads" in self._engine.options:
            opts["Threads"] = max(1, int(threads))
        if "Hash" in self._engine.options:
            opts["Hash"] = max(1, int(hash_mb))
        return opts

    def _mark_dead(self, reason: str) -> None:
        self.unavailable_reason = f"{ENGINE_UNAVAILABLE_MESSAGE} ({reason})"
        logger.warning(self.unavailable_reason)
        engine, self._engine = self._engine, None
        if engine is not None:
            try:
                engine.quit()
            except Exception:
                pass

    def _limit(self, depth: Optional[int], time: Optional[float]) -> chess.engine.Limit:
        if depth is None and time is None:
            depth, time = self.default_depth, self.default_time
        if depth is None and time is None:
            time = DEFAULT_TIME
        return chess.engine.Limit(depth=depth, time=time)

    def _call(self, fn: Callable[[chess.engine.SimpleEngine], Any]) -> Any:
        """Run ``fn(engine)`` under the lock; any engine failure -> unavailable."""
        with self._lock:
            if self._engine is None:
                return None
            try:
                return fn(self._engine)
            except (chess.engine.EngineError, chess.engine.EngineTerminatedError) as exc:
                self._mark_dead(f"engine error: {exc}")
            except (TimeoutError, OSError) as exc:
                self._mark_dead(f"engine stopped responding: {exc}")
            return None

    # ------------------------------------------------------------------ #
    # Analysis                                                            #
    # ------------------------------------------------------------------ #

    def evaluate(
        self,
        board: chess.Board,
        depth: Optional[int] = None,
        time: Optional[float] = None,
        multipv: int = 1,
    ) -> Optional[PositionEval]:
        """Evaluate ``board``; ``None`` when the engine is unavailable or fails.

        Terminal positions are scored without the engine.
        """
        term = terminal_eval(board)
        if term is not None:
            return term
        limit = self._limit(depth, time)
        n = max(1, int(multipv))
        # A fresh ``game`` token makes python-chess send ``ucinewgame``, clearing the hash,
        # so a fixed-depth score does not depend on what was searched before (repeatable).
        token = object() if depth is not None else None
        infos = self._call(lambda eng: eng.analyse(board, limit, multipv=n, game=token))
        if infos is None:
            return None
        if isinstance(infos, dict):
            infos = [infos]
        return _infos_to_eval(board, infos)

    def analyse_game(
        self,
        boards: Sequence[chess.Board],
        depth: Optional[int] = None,
        time: Optional[float] = None,
        multipv: int = 1,
        progress: Optional[ProgressCallback] = None,
    ) -> List[Optional[PositionEval]]:
        """Evaluate every position (pass the start position too).

        Returns one entry per input board, ``None`` where no evaluation could
        be obtained.  ``progress(done, total)`` is called after each position.
        """
        out: List[Optional[PositionEval]] = []
        total = len(boards)
        for i, board in enumerate(boards):
            out.append(self.evaluate(board, depth=depth, time=time, multipv=multipv))
            if progress is not None:
                progress(i + 1, total)
        return out

    def choose_move(
        self,
        board: chess.Board,
        skill_level: int = MAX_SKILL,
        time: float = 0.1,
        elo: Optional[int] = None,
    ) -> Optional[chess.Move]:
        """Pick a move for a play-against-engine opponent.

        Args:
            board: Position with the engine to move.
            skill_level: Stockfish ``Skill Level`` 0–20 (ignored when ``elo``).
            time: Thinking time in seconds.
            elo: Optional ``UCI_Elo`` (clamped to 1320–3190) with
                ``UCI_LimitStrength``.

        Returns:
            A legal move, or ``None`` when the game is over or the engine is
            unavailable.  Options are applied only for this call.
        """
        if board.is_game_over():
            return None
        options: dict = {}
        if elo is not None:
            options = {"UCI_LimitStrength": True, "UCI_Elo": max(MIN_ELO, min(MAX_ELO, elo))}
        else:
            options = {"Skill Level": max(MIN_SKILL, min(MAX_SKILL, int(skill_level)))}
        limit = chess.engine.Limit(time=max(0.01, float(time)))
        result = self._call(lambda eng: eng.play(board, limit, options=options))
        move = getattr(result, "move", None)
        if move is None or not board.is_legal(move):
            return None
        return move

    # ------------------------------------------------------------------ #
    # Lifecycle                                                            #
    # ------------------------------------------------------------------ #

    def close(self) -> None:
        """Quit the engine process. Safe to call repeatedly."""
        with self._lock:
            engine, self._engine = self._engine, None
        if engine is not None:
            try:
                engine.quit()
            except Exception:
                pass
        if self.unavailable_reason is None:
            self.unavailable_reason = f"{ENGINE_UNAVAILABLE_MESSAGE} (engine closed)"

    def __enter__(self) -> "ChessEngine":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
