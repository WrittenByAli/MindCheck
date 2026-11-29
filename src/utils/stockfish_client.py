"""Stockfish UCI engine client for defensive counterplay analysis (Task 2.6).

Wraps ``chess.engine.popen_uci`` with graceful fallback when the Stockfish
binary is not installed.  All public methods are safe to call unconditionally;
when the engine is unavailable they return empty results and set ``is_available
= False`` rather than raising.

Subtasks covered:
  2.6.1 — UCI client wrapper with binary discovery and fallback.
  2.6.2 — ``analyze_defense()``: top-3 candidate moves with plan-disruption notes.
  2.6.3 — ``compute_threat_delta()``: Eval(proactive) − Eval(passive).

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import chess
import chess.engine

__all__ = [
    "EngineCandidateMove",
    "StockfishAnalyzer",
    "ThreatDelta",
]

logger = logging.getLogger(__name__)

# ── Binary search paths (spec §2.6.1) ────────────────────────────────────────
_CANDIDATE_PATHS: List[str] = [
    "stockfish/stockfish.exe",          # bundled alongside the project
    "stockfish/stockfish",
    "stockfish",                        # on PATH
]

_DEPTH        = 12          # search depth
_TIME_LIMIT   = 0.2         # seconds per position
_MULTIPV      = 3           # top candidate count
_FILE_NAMES   = "abcdefgh"


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class EngineCandidateMove:
    """One engine-suggested defensive move with evaluation and disruption note."""

    move_san:                 str
    move_uci:                 str
    eval_cp:                  Optional[int]   # centipawns from defender's POV
    is_mate:                  bool
    mate_moves:               Optional[int]
    strategic_disruption_note: str


@dataclass
class ThreatDelta:
    """Threat delta between the best proactive defence and the best passive move.

    Positive means the proactive defence improves the defender's position.
    """

    delta_cp:          int              # Δ in centipawns
    proactive_eval_cp: Optional[int]
    passive_eval_cp:   Optional[int]
    proactive_san:     str
    passive_san:       str
    interpretation:    str              # human-readable note


# ── Disruption heuristics (Subtask 2.6.2) ────────────────────────────────────

def _disruption_note(
    board: chess.Board,
    move: chess.Move,
    detected_plan: str,
    attacker: chess.Color,
) -> str:
    """Return a one-line disruption note for *move* against *detected_plan*.

    All checks are grounded in the board state — no fabricated intent.
    Returns an empty string when no disruption is detected.
    """
    defender = not attacker
    to_sq    = move.to_square
    from_sq  = move.from_square
    to_file  = chess.square_file(to_sq)
    to_rank  = chess.square_rank(to_sq)

    notes: List[str] = []

    if detected_plan == "OUTPOST":
        # Does the move attack or capture an outpost piece belonging to the attacker?
        opp_outpost_sqs = [
            sq for sq in chess.SQUARES
            if board.piece_at(sq) is not None
            and board.piece_at(sq).color == attacker
            and board.attacks(to_sq).mask & (1 << sq)
        ]
        attacked_outpost = board.attacks(to_sq) & board.pieces(chess.KNIGHT, attacker)
        if attacked_outpost:
            sq_name = chess.square_name(next(iter(attacked_outpost)))
            notes.append(f"Attacks outpost knight on {sq_name}")
        if board.is_capture(move) and board.piece_at(to_sq) is not None:
            if board.piece_at(to_sq).color == attacker:
                notes.append(f"Captures attacker piece on {chess.square_name(to_sq)}")

    elif detected_plan == "ROOK_FILE":
        # Closing an open file by moving to it (e.g. bishop to e4 on e-file)
        from src.rules.fact_extractor import ChessFactExtractor
        facts = ChessFactExtractor().extract_facts(board)
        if to_file in facts.open_files:
            moved_piece = board.piece_at(from_sq)
            if moved_piece and moved_piece.piece_type in (chess.BISHOP, chess.PAWN):
                notes.append(
                    f"Closes open {_FILE_NAMES[to_file]}-file, blocking rook penetration"
                )

    elif detected_plan == "K_STORM":
        # Blocking a storm pawn or defending king flank
        king_sq = board.king(defender)
        if king_sq is not None:
            king_file = chess.square_file(king_sq)
            if abs(to_file - king_file) <= 1:
                moved_piece = board.piece_at(from_sq)
                if moved_piece and moved_piece.piece_type == chess.PAWN:
                    notes.append("Shores up king flank with pawn advance")
            # Blocking the storm file with a piece
            if to_file == king_file:
                notes.append(f"Blocks storm approach on {_FILE_NAMES[to_file]}-file")

    elif detected_plan == "Q_EXP":
        # Counter-pushing on the queenside (files a-d)
        if to_file <= 3:
            moved_piece = board.piece_at(from_sq)
            if moved_piece and moved_piece.piece_type == chess.PAWN:
                notes.append("Queenside counter-push challenges expansion")

    elif detected_plan == "CHAIN_UNDERMINE":
        # Defending chain base pawn — move to its direct support square
        # Heuristic: move to rank 3/4 (white) or 4/5 (black) in central files
        central_files = {2, 3, 4, 5}
        if to_file in central_files:
            if (attacker == chess.WHITE and to_rank in (1, 2)) or \
               (attacker == chess.BLACK and to_rank in (5, 6)):
                notes.append("Reinforces pawn chain base against undermining")

    # Generic: central counter-strike
    if not notes:
        central = {chess.D4, chess.D5, chess.E4, chess.E5}
        if to_sq in central:
            notes.append("Counter-strikes in center")

    return notes[0] if notes else ""


# ── Main class (Subtasks 2.6.1–2.6.3) ────────────────────────────────────────

class StockfishAnalyzer:
    """Stockfish UCI wrapper with graceful fallback.

    Instantiate once per Streamlit session (use ``@st.cache_resource``).
    If the binary cannot be found, ``is_available`` is ``False`` and all
    analysis methods return empty / zero results without raising.

    Args:
        binary_path: Explicit path to the Stockfish executable.  When
                     ``None`` the constructor searches :data:`_CANDIDATE_PATHS`
                     and ``PATH``.
    """

    def __init__(self, binary_path: Optional[str] = None) -> None:
        self.is_available = False
        self._binary: Optional[str] = None
        self._engine: Optional[chess.engine.SimpleEngine] = None
        self.unavailable_reason = ""

        path = self._find_binary(binary_path)
        if path is None:
            self.unavailable_reason = (
                "Stockfish engine not detected. "
                "Displaying purely neural and symbolic analysis."
            )
            logger.info(self.unavailable_reason)
            return

        try:
            self._engine = chess.engine.SimpleEngine.popen_uci(path)
            self._binary = path
            self.is_available = True
            logger.info("Stockfish loaded from: %s", path)
        except Exception as exc:
            self.unavailable_reason = (
                f"Stockfish engine not detected. "
                f"Displaying purely neural and symbolic analysis. ({exc})"
            )
            logger.warning("Failed to open Stockfish at %s: %s", path, exc)

    # ------------------------------------------------------------------ #
    # Subtask 2.6.2: Defensive move screening                            #
    # ------------------------------------------------------------------ #

    def analyze_defense(
        self,
        board: chess.Board,
        detected_plan: str,
        time_limit: float = _TIME_LIMIT,
    ) -> List[EngineCandidateMove]:
        """Return top screened defensive moves, or ``[]`` if engine is unavailable.

        Candidates are ranked by engine score from the *defender's* perspective
        and annotated with plan-disruption notes.

        Args:
            board:         Current position (it is the defender's turn to move).
            detected_plan: Attacker's detected plan label (e.g. ``"OUTPOST"``).
            time_limit:    Per-position search time in seconds.

        Returns:
            List of up to :data:`_MULTIPV` :class:`EngineCandidateMove` objects,
            ordered best-first.  Empty when engine is unavailable.
        """
        if not self.is_available or self._engine is None:
            return []

        # Determine attacker (the side whose plan we are disrupting = NOT to-move)
        attacker = not board.turn  # defender is board.turn

        try:
            info_list = self._engine.analyse(
                board,
                chess.engine.Limit(depth=_DEPTH, time=time_limit),
                multipv=_MULTIPV,
            )
        except Exception as exc:
            logger.warning("Engine analysis failed: %s", exc)
            return []

        candidates: List[EngineCandidateMove] = []
        for info in info_list:
            pv = info.get("pv")
            if not pv:
                continue
            move = pv[0]
            score = info.get("score")

            eval_cp: Optional[int] = None
            is_mate = False
            mate_moves: Optional[int] = None

            if score is not None:
                pov_score = score.pov(board.turn)
                if pov_score.is_mate():
                    is_mate    = True
                    mate_moves = pov_score.mate()
                    eval_cp    = None
                else:
                    eval_cp = pov_score.score()

            san  = board.san(move)
            note = _disruption_note(board, move, detected_plan, attacker)

            candidates.append(
                EngineCandidateMove(
                    move_san=san,
                    move_uci=move.uci(),
                    eval_cp=eval_cp,
                    is_mate=is_mate,
                    mate_moves=mate_moves,
                    strategic_disruption_note=note,
                )
            )

        return candidates

    # ------------------------------------------------------------------ #
    # Subtask 2.6.3: Threat delta simulation                              #
    # ------------------------------------------------------------------ #

    def compute_threat_delta(
        self,
        board: chess.Board,
        candidates: List[EngineCandidateMove],
    ) -> Optional[ThreatDelta]:
        """Compute Δ_threat = Eval(proactive) − Eval(passive).

        Uses the engine-ranked candidates list from :meth:`analyze_defense`:
        - **Proactive** = best-scored move (candidates[0]).
        - **Passive**   = worst-scored move among candidates (candidates[-1]),
          as a proxy for allowing the opponent's plan to continue.

        Returns ``None`` when fewer than 2 candidates are available or when
        the engine is unavailable.

        Note shown in the UI: *"Engine-assisted suggestion for post-game study;
        not a guaranteed counter-plan."*
        """
        if not self.is_available or len(candidates) < 2:
            return None

        proactive = candidates[0]
        passive   = candidates[-1]

        def _cp(c: EngineCandidateMove) -> Optional[int]:
            if c.is_mate and c.mate_moves is not None:
                return 10_000 if c.mate_moves > 0 else -10_000
            return c.eval_cp

        pro_cp  = _cp(proactive)
        pass_cp = _cp(passive)

        if pro_cp is None or pass_cp is None:
            return None

        delta = pro_cp - pass_cp

        if delta > 100:
            interp = f"Proactive defense gains ≈ {delta / 100:+.2f} pawns over passive play."
        elif delta > 0:
            interp = f"Proactive defense is marginally better ({delta:+d} cp)."
        else:
            interp = "Engine sees little material difference between active and passive defence here."

        return ThreatDelta(
            delta_cp=delta,
            proactive_eval_cp=pro_cp,
            passive_eval_cp=pass_cp,
            proactive_san=proactive.move_san,
            passive_san=passive.move_san,
            interpretation=interp,
        )

    # ------------------------------------------------------------------ #
    # Lifecycle                                                            #
    # ------------------------------------------------------------------ #

    def close(self) -> None:
        """Shut down the engine process.  Safe to call even when unavailable."""
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:
                pass
            self._engine = None
            self.is_available = False

    def __del__(self) -> None:
        self.close()

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _find_binary(explicit: Optional[str]) -> Optional[str]:
        """Return the first usable Stockfish binary path, or ``None``."""
        if explicit:
            p = Path(explicit)
            if p.is_file():
                return str(p)
            logger.warning("Explicit binary path not found: %s", explicit)
            return None

        # Check candidate relative paths (from project root)
        project_root = Path(__file__).resolve().parents[2]
        for rel in _CANDIDATE_PATHS:
            candidate = project_root / rel
            if candidate.is_file():
                return str(candidate)

        # Check system PATH
        found = shutil.which("stockfish")
        if found:
            return found

        return None
