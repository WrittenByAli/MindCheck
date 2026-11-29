"""Temporal plan state tracker with hysteresis (Task 2.1, Subtasks 2.1.1–2.1.3).

Tracks the active strategic plan for White and Black independently as new
per-ply predictions arrive.  Hysteresis rules prevent flicker:

* Activation  — candidate plan C must score ≥ 0.45 for ≥ 2 consecutive plies.
* Persistence — active plan survives a single low-confidence ply.
* Switching   — 2 consecutive contradicting plies required to change active plan.
* Decay       — NO_PLAN for ≥ 3 consecutive plies resets the tracker to NO_PLAN.

Onset backtracking (2.1.2): when C activates, we walk back through up to the
last 8 confidence readings to find the earliest ply where evidence for C first
appeared (confidence > 0.35), so the UI can display "plan detected since ply N".

Progress/threat metrics (2.1.3): two [0, 1] floats derived from board facts
without requiring Stockfish.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chess

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.rules.fact_extractor import ChessFactExtractor, ExtractedBoardFacts

__all__ = [
    "PlyRecord",
    "PlayerPlanState",
    "TemporalPlanTracker",
    "compute_progress_score",
    "compute_threat_score",
]

PLAN_LABELS = ["K_STORM", "Q_EXP", "OUTPOST", "ROOK_FILE", "CHAIN_UNDERMINE", "NO_PLAN"]
NO_PLAN = "NO_PLAN"

# Hysteresis thresholds (§ CLAUDE.md)
_ACTIVATE_CONF   = 0.45   # min confidence to count toward activation
_ONSET_EVIDENCE  = 0.35   # min confidence counted as earliest evidence
_ACTIVATE_PLIES  = 2      # consecutive plies needed to activate
_SWITCH_PLIES    = 2      # consecutive contradicting plies needed to switch
_DECAY_PLIES     = 3      # NO_PLAN streak length before forced decay


@dataclass
class PlyRecord:
    """One per-ply snapshot fed into the tracker."""
    ply: int
    probs: Dict[str, float]   # label → probability (must sum to ~1)
    board: Optional[chess.Board] = None


@dataclass
class PlayerPlanState:
    """Running state for one player (White or Black)."""

    active_plan:   str  = NO_PLAN
    onset_ply:     int  = 0
    active_since:  int  = 0   # ply at which the current plan activated
    consecutive_plies_active: int = 0

    # Internal counters
    _candidate:        str = field(default=NO_PLAN, repr=False)
    _candidate_streak: int = field(default=0, repr=False)
    _contra_streak:    int = field(default=0, repr=False)
    _no_plan_streak:   int = field(default=0, repr=False)

    # Rolling history for onset backtracking (last 8 records)
    _history: List[PlyRecord] = field(default_factory=list, repr=False)

    # Plan timeline: list of (onset_ply, end_ply, plan) tuples
    timeline: List[Tuple[int, int, str]] = field(default_factory=list)

    # Progress / threat scores (updated each ply)
    progress_score: float = 0.0
    threat_score:   float = 0.0


class TemporalPlanTracker:
    """Feed per-ply predictions; get a stable active plan per player.

    Usage::

        tracker = TemporalPlanTracker()
        for ply, probs, board in game_sequence:
            color = chess.WHITE if ply % 2 == 1 else chess.BLACK
            tracker.update(ply, color, probs, board)

        white_plan = tracker.white.active_plan
        timeline   = tracker.white.timeline
    """

    def __init__(self) -> None:
        self.white = PlayerPlanState()
        self.black = PlayerPlanState()
        self._extractor = ChessFactExtractor()

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def update(
        self,
        ply: int,
        color: chess.Color,
        probs: Dict[str, float],
        board: Optional[chess.Board] = None,
    ) -> PlayerPlanState:
        """Process one ply prediction for the given player.

        Parameters
        ----------
        ply:    Half-move number (1-indexed, White = odd).
        color:  Which player's prediction this is.
        probs:  Dict mapping each of the 6 label strings to a probability.
        board:  Current board position (used for progress/threat metrics).

        Returns the updated :class:`PlayerPlanState` for that player.
        """
        state = self.white if color == chess.WHITE else self.black
        record = PlyRecord(ply=ply, probs=probs, board=board)

        # Keep rolling 8-ply window for onset backtracking
        state._history.append(record)
        if len(state._history) > 8:
            state._history.pop(0)

        top_plan, top_conf = _top(probs)
        self._apply_hysteresis(state, ply, top_plan, top_conf)

        if board is not None:
            facts = self._extractor.extract_facts(board)
            state.progress_score = compute_progress_score(state.active_plan, board, facts)
            state.threat_score   = compute_threat_score(color, board, facts)

        return state

    def reset(self) -> None:
        """Reset both players to initial state."""
        self.white = PlayerPlanState()
        self.black = PlayerPlanState()

    def active_plans(self) -> Dict[str, str]:
        return {"white": self.white.active_plan, "black": self.black.active_plan}

    # ------------------------------------------------------------------ #
    # Hysteresis engine                                                    #
    # ------------------------------------------------------------------ #

    def _apply_hysteresis(
        self,
        state: PlayerPlanState,
        ply: int,
        top_plan: str,
        top_conf: float,
    ) -> None:
        """Update state using the hysteresis rules from the spec."""

        # NO_PLAN decay tracking
        if top_plan == NO_PLAN and top_conf >= _ACTIVATE_CONF:
            state._no_plan_streak += 1
        else:
            state._no_plan_streak = 0

        # ── Case 1: currently NO_PLAN → try to activate a new plan ────────
        if state.active_plan == NO_PLAN:
            if top_plan != NO_PLAN and top_conf >= _ACTIVATE_CONF:
                if top_plan == state._candidate:
                    state._candidate_streak += 1
                else:
                    state._candidate = top_plan
                    state._candidate_streak = 1

                if state._candidate_streak >= _ACTIVATE_PLIES:
                    onset = _backtrack_onset(state._history, top_plan, _ONSET_EVIDENCE)
                    state.active_plan  = top_plan
                    state.onset_ply    = onset
                    state.active_since = ply
                    state.consecutive_plies_active = ply - onset + 1
                    state._candidate_streak = 0
            else:
                state._candidate = NO_PLAN
                state._candidate_streak = 0
            return

        # ── Case 2: plan is active ─────────────────────────────────────────

        # Forced decay: NO_PLAN streak ≥ 3
        if state._no_plan_streak >= _DECAY_PLIES:
            self._deactivate(state, ply)
            return

        # Same plan or confident enough — persist
        if top_plan == state.active_plan and top_conf >= _ACTIVATE_CONF:
            state._contra_streak = 0
            state.consecutive_plies_active = ply - state.active_since + 1
            return

        # Contradicting plan detected
        if top_plan != state.active_plan and top_plan != NO_PLAN and top_conf >= _ACTIVATE_CONF:
            if top_plan == state._candidate:
                state._candidate_streak += 1
            else:
                state._candidate = top_plan
                state._candidate_streak = 1

            state._contra_streak += 1
            if state._contra_streak >= _SWITCH_PLIES and state._candidate_streak >= _SWITCH_PLIES:
                # Switch to new plan
                old = state.active_plan
                onset = _backtrack_onset(state._history, top_plan, _ONSET_EVIDENCE)
                if state.active_plan != NO_PLAN:
                    state.timeline.append((state.active_since, ply - 1, old))
                state.active_plan  = top_plan
                state.onset_ply    = onset
                state.active_since = ply
                state.consecutive_plies_active = 1
                state._contra_streak  = 0
                state._candidate_streak = 0
        else:
            # Single low-confidence dip — persist (hysteresis)
            state._contra_streak = 0
            state.consecutive_plies_active = ply - state.active_since + 1

    def _deactivate(self, state: PlayerPlanState, ply: int) -> None:
        if state.active_plan != NO_PLAN:
            state.timeline.append((state.active_since, ply - 1, state.active_plan))
        state.active_plan  = NO_PLAN
        state.onset_ply    = ply
        state.active_since = ply
        state.consecutive_plies_active = 0
        state._candidate = NO_PLAN
        state._candidate_streak = 0
        state._contra_streak    = 0
        state._no_plan_streak   = 0


# ── Helpers ───────────────────────────────────────────────────────────────────

def _top(probs: Dict[str, float]) -> Tuple[str, float]:
    """Return the highest-probability (label, confidence) pair."""
    return max(probs.items(), key=lambda kv: kv[1])


def _backtrack_onset(history: List[PlyRecord], plan: str, min_conf: float) -> int:
    """Walk backward through history to find earliest ply with evidence for plan.

    Returns the ply of the earliest record where `plan`'s probability exceeded
    `min_conf`, or the ply of the most recent record if none qualify.
    """
    onset = history[-1].ply
    for record in reversed(history):
        if record.probs.get(plan, 0.0) >= min_conf:
            onset = record.ply
        else:
            break  # stop at the first ply without supporting evidence
    return onset


# ── Progress / Threat metrics (Subtask 2.1.3) ────────────────────────────────

def compute_progress_score(
    plan: str,
    board: chess.Board,
    facts: Optional[ExtractedBoardFacts] = None,
) -> float:
    """Return a [0, 1] float indicating how far the active plan has progressed.

    Measured purely from observed board geometry — no inference about intent.
    """
    if plan == NO_PLAN:
        return 0.0

    side = board.turn

    if plan == "K_STORM":
        return _ks_progress(board, side)
    if plan == "Q_EXP":
        return _qs_progress(board, side)
    if plan == "OUTPOST":
        return _outpost_progress(board, side)
    if plan == "ROOK_FILE":
        return _rook_file_progress(board, side)
    if plan == "CHAIN_UNDERMINE":
        return _chain_progress(board, side)
    return 0.0


def compute_threat_score(
    color: chess.Color,
    board: chess.Board,
    facts: Optional[ExtractedBoardFacts] = None,
) -> float:
    """Return a [0, 1] float for how much pressure `color` exerts on the opponent.

    Based on: king proximity of heavy pieces, open file attacks toward king zone,
    and attack count relative to defenders.
    """
    opp = not color
    opp_king = board.king(opp)
    if opp_king is None:
        return 1.0

    score = 0.0
    # Attackers aimed at king-zone squares
    king_zone = _king_zone(opp_king)
    attackers = 0
    for sq in king_zone:
        attackers += chess.popcount(board.attackers_mask(color, sq))
    # Normalize: 8 attackers → score 0.8
    score += min(attackers / 10.0, 0.8)

    # Open files leading to king's file
    king_file = chess.square_file(opp_king)
    all_pawns = int(board.pawns)
    file_mask = chess.BB_FILES[king_file]
    if not (file_mask & all_pawns):   # fully open file through king
        score += 0.15
    elif not (file_mask & int(board.pieces_mask(chess.PAWN, opp))):
        score += 0.08

    return min(score, 1.0)


# ── Plan-specific progress helpers ───────────────────────────────────────────

def _ks_progress(board: chess.Board, side: chess.Color) -> float:
    """Fraction of kingside pawns advanced past the halfway mark."""
    opp = not side
    opp_king = board.king(opp)
    if opp_king is None:
        return 0.0
    opp_file = chess.square_file(opp_king)
    if opp_file < 4:
        return 0.0
    total = adv = 0
    for sq in board.pieces(chess.PAWN, side):
        f = chess.square_file(sq)
        if f >= 4:
            total += 1
            rank = chess.square_rank(sq)
            steps = rank if side == chess.WHITE else (7 - rank)
            adv += max(0, steps - 2)
    if total == 0:
        return 0.0
    return min(adv / (total * 4.0), 1.0)


def _qs_progress(board: chess.Board, side: chess.Color) -> float:
    """Fraction of queenside pawns advanced."""
    total = adv = 0
    for sq in board.pieces(chess.PAWN, side):
        f = chess.square_file(sq)
        if f <= 2:
            total += 1
            rank = chess.square_rank(sq)
            steps = rank if side == chess.WHITE else (7 - rank)
            adv += max(0, steps - 1)
    if total == 0:
        return 0.0
    return min(adv / (total * 5.0), 1.0)


def _outpost_progress(board: chess.Board, side: chess.Color) -> float:
    """Score based on knights occupying uncontested advanced squares."""
    opp = not side
    score = 0.0
    for sq in board.pieces(chess.KNIGHT, side):
        rank = chess.square_rank(sq)
        in_opp_half = rank >= 4 if side == chess.WHITE else rank <= 3
        if not in_opp_half:
            continue
        attacked_by_pawn = False
        for psq in board.pieces(chess.PAWN, opp):
            pr = chess.square_rank(psq)
            pf = chess.square_file(psq)
            sf = chess.square_file(sq)
            sr = chess.square_rank(sq)
            if opp == chess.WHITE and pr + 1 == sr and abs(pf - sf) == 1:
                attacked_by_pawn = True; break
            if opp == chess.BLACK and pr - 1 == sr and abs(pf - sf) == 1:
                attacked_by_pawn = True; break
        if not attacked_by_pawn:
            score += 0.5
    return min(score, 1.0)


def _rook_file_progress(board: chess.Board, side: chess.Color) -> float:
    """Rooks on open/half-open files."""
    score = 0.0
    all_pawns = int(board.pieces_mask(chess.PAWN, chess.WHITE)) | int(board.pieces_mask(chess.PAWN, chess.BLACK))
    own_pawns = int(board.pieces_mask(chess.PAWN, side))
    for sq in board.pieces(chess.ROOK, side):
        f = chess.square_file(sq)
        mask = chess.BB_FILES[f]
        if not (mask & all_pawns):
            score += 0.5
        elif not (mask & own_pawns):
            score += 0.25
    return min(score, 1.0)


def _chain_progress(board: chess.Board, side: chess.Color) -> float:
    """Pawn chain undermining: measure opponent pawn isolation / doubles."""
    opp = not side
    score = 0.0
    for f in range(8):
        mask = chess.BB_FILES[f]
        cnt = chess.popcount(int(board.pieces_mask(chess.PAWN, opp)) & mask)
        if cnt == 0:
            score += 0.1   # file cleared
        elif cnt > 1:
            score += 0.05  # doubled pawns
    return min(score, 1.0)


def _king_zone(king_sq: int) -> List[int]:
    """Return the 3×3 square neighbourhood around king_sq."""
    zone = []
    kr = chess.square_rank(king_sq)
    kf = chess.square_file(king_sq)
    for dr in (-1, 0, 1):
        for df in (-1, 0, 1):
            r, f = kr + dr, kf + df
            if 0 <= r <= 7 and 0 <= f <= 7:
                zone.append(chess.square(f, r))
    return zone
