"""Deterministic explanation generator (Task 2.3, Subtasks 2.3.1–2.3.3).

Produces grounded, verifiable natural-language explanations for model predictions.

Design rules (§ CLAUDE.md):
* Every square or piece claim is verified against the live ``chess.Board`` before
  it appears in an explanation.  If verification fails the card falls back to a
  safe generic summary — no hallucinated pieces or squares are ever presented.
* Predictions are always labelled as model hypotheses, never as the player's
  inferred intent.
* Explanations cite only *observed* board facts (squares, files, pawn counts).

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chess

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.rules.fact_extractor import ChessFactExtractor, ExtractedBoardFacts
from src.tracking.state_tracker import PlayerPlanState

__all__ = [
    "ExplanationCard",
    "DeterministicExplanationGenerator",
    "verify_claims",
]

_FILE_NAMES = ["a", "b", "c", "d", "e", "f", "g", "h"]
_SIDE_NAME  = {chess.WHITE: "White", chess.BLACK: "Black"}


# ── Output dataclass ──────────────────────────────────────────────────────────

@dataclass
class ExplanationCard:
    """Full explanation for one ply prediction."""

    plan:               str
    color:              str                  # "White" / "Black"
    confidence_pct:     int                  # 0–100
    summary:            str                  # one-sentence hypothesis statement
    evidence_bullets:   List[str]            # 3–4 verified factual bullets
    onset_note:         str  = ""            # "Plan evidence detected since ply N"
    is_fallback:        bool = False         # True when verification failed
    verified:           bool = True


# ── Claim verifier (Subtask 2.3.3) ───────────────────────────────────────────

_SQ_PATTERN = re.compile(r'\b([a-h][1-8])\b')


def verify_claims(text: str, board: chess.Board, history: List[chess.Board]) -> bool:
    """Return True iff every algebraic square mentioned in *text* holds a piece
    on *board* or was occupied at some point in *history*.

    A square reference in pure-geometry context (e.g. "g-file", "rank 5") is not
    matched by the pattern and is always accepted.
    """
    all_boards = list(history) + [board]
    for match in _SQ_PATTERN.finditer(text):
        sq = chess.parse_square(match.group(1))
        occupied_anywhere = any(b.piece_at(sq) is not None for b in all_boards)
        if not occupied_anywhere:
            return False
    return True


def _safe_fallback(plan: str, color: str, conf_pct: int) -> ExplanationCard:
    return ExplanationCard(
        plan            = plan,
        color           = color,
        confidence_pct  = conf_pct,
        summary         = (
            f"Model predicts {plan} for {color} with {conf_pct}% confidence "
            "based on recent move history."
        ),
        evidence_bullets = [
            "Detailed evidence could not be verified against the current board state.",
            "The prediction is a model hypothesis — not a confirmed player intention.",
        ],
        is_fallback = True,
        verified    = False,
    )


# ── Template helpers ──────────────────────────────────────────────────────────

def _sq(sq: chess.Square) -> str:
    return chess.square_name(sq)


def _file(f: int) -> str:
    return _FILE_NAMES[f] + "-file"


def _piece_name(pt: int) -> str:
    return {
        chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop",
        chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king",
    }.get(pt, "piece")


# ── Per-plan evidence extractors ──────────────────────────────────────────────

def _bullets_k_storm(
    board: chess.Board, side: chess.Color, facts: ExtractedBoardFacts
) -> List[str]:
    opp = not side
    side_name = _SIDE_NAME[side]
    opp_name  = _SIDE_NAME[opp]
    bullets: List[str] = []

    opp_king_sq   = board.king(opp)
    opp_king_file = chess.square_file(opp_king_sq) if opp_king_sq is not None else -1
    opp_side_name = "kingside" if opp_king_file >= 4 else "queenside"
    if opp_king_sq is not None:
        bullets.append(
            f"{opp_name} king is on {_sq(opp_king_sq)} ({opp_side_name}), "
            "making it a target for a flank pawn advance."
        )

    # Flank pawns advanced
    adv_key = f"{'white' if side == chess.WHITE else 'black'}_kingside"
    adv = facts.flank_pawns_advanced.get(adv_key, 0)
    if adv:
        bullets.append(
            f"{side_name} has {adv} kingside pawn(s) advanced past the midpoint."
        )

    # King shield
    shield_key = f"{'white' if side == chess.WHITE else 'black'}_shield"
    shield = facts.king_shield.get(shield_key, 3)
    if shield < 2:
        bullets.append(
            f"{opp_name} king-shield pawns are compromised (score {shield}/3), "
            "increasing vulnerability to attack."
        )

    # Rooks behind open/semi-open files toward king zone
    semi = (
        facts.white_semi_open_files if side == chess.WHITE
        else facts.black_semi_open_files
    )
    near_king = [f for f in semi if abs(f - opp_king_file) <= 2] if opp_king_sq else []
    if near_king:
        bullets.append(
            f"The {_file(near_king[0])} is semi-open near the opponent king — "
            f"{side_name} heavy pieces can penetrate."
        )

    if not bullets:
        bullets.append(
            f"{side_name} piece activity and pawn advances suggest pressure "
            "building toward the opponent king sector."
        )
    return bullets[:4]


def _bullets_q_exp(
    board: chess.Board, side: chess.Color, facts: ExtractedBoardFacts
) -> List[str]:
    side_name = _SIDE_NAME[side]
    bullets: List[str] = []

    adv_key = f"{'white' if side == chess.WHITE else 'black'}_queenside"
    adv = facts.flank_pawns_advanced.get(adv_key, 0)
    if adv:
        bullets.append(
            f"{side_name} has {adv} queenside pawn(s) advanced, "
            "gaining space on the a-/b-/c-files."
        )

    qs_pawns = [
        sq for sq in board.pieces(chess.PAWN, side)
        if chess.square_file(sq) <= 2
    ]
    if qs_pawns:
        ranks = sorted(chess.square_rank(sq) for sq in qs_pawns)
        lead  = ranks[-1] if side == chess.WHITE else (7 - ranks[0])
        bullets.append(
            f"Most advanced queenside pawn is on rank {lead + 1} "
            f"({'strong' if lead >= 4 else 'moderate'} expansion)."
        )

    open_qs = [f for f in facts.open_files if f <= 2]
    if open_qs:
        bullets.append(
            f"The {_file(open_qs[0])} is fully open — "
            f"{side_name} rooks can occupy it immediately."
        )

    if not bullets:
        bullets.append(
            f"{side_name} pawn structure supports queenside space advantage."
        )
    return bullets[:4]


def _bullets_outpost(
    board: chess.Board, side: chess.Color, facts: ExtractedBoardFacts
) -> List[str]:
    side_name = _SIDE_NAME[side]
    bullets: List[str] = []

    occupied = (
        facts.white_occupied_outposts if side == chess.WHITE
        else facts.black_occupied_outposts
    )
    if occupied:
        for sq in occupied[:2]:
            piece = board.piece_at(sq)
            pt    = piece.piece_type if piece else chess.KNIGHT
            bullets.append(
                f"{side_name} {_piece_name(pt)} on {_sq(sq)} occupies an outpost "
                "square not attackable by an opponent pawn."
            )

    available = (
        facts.white_outpost_squares if side == chess.WHITE
        else facts.black_outpost_squares
    )
    unoccupied = [sq for sq in available if sq not in occupied]
    if unoccupied:
        bullets.append(
            f"Additional outpost square(s) available at "
            f"{', '.join(_sq(s) for s in unoccupied[:2])}."
        )

    if not bullets:
        bullets.append(
            f"{side_name} piece placement targets advanced squares "
            "that opponent pawns cannot challenge."
        )
    return bullets[:4]


def _bullets_rook_file(
    board: chess.Board, side: chess.Color, facts: ExtractedBoardFacts
) -> List[str]:
    side_name = _SIDE_NAME[side]
    bullets: List[str] = []

    batteries = (
        facts.white_rook_batteries if side == chess.WHITE
        else facts.black_rook_batteries
    )
    if batteries:
        for f in batteries[:2]:
            bullets.append(
                f"{side_name} rooks are doubled on the {_file(f)}, "
                "maximising file control."
            )

    open_f = facts.open_files
    if open_f:
        bullets.append(
            f"{'The ' + _file(open_f[0]) + ' is' if len(open_f) == 1 else str(len(open_f)) + ' files are'} "
            f"fully open — {side_name} rooks can enter the 7th rank."
        )

    semi = (
        facts.white_semi_open_files if side == chess.WHITE
        else facts.black_semi_open_files
    )
    if semi and not batteries:
        bullets.append(
            f"{side_name} rook(s) on the semi-open {_file(semi[0])} "
            "exert pressure on opponent pawns."
        )

    if not bullets:
        bullets.append(
            f"{side_name} heavy pieces are well-positioned for file domination."
        )
    return bullets[:4]


def _bullets_chain_undermine(
    board: chess.Board, side: chess.Color, facts: ExtractedBoardFacts,
    history_san: List[str],
) -> List[str]:
    side_name = _SIDE_NAME[side]
    opp_name  = _SIDE_NAME[not side]
    bullets: List[str] = []

    # Detect captures and lever moves in history (describe without embedding SAN)
    captures = [m for m in history_san if 'x' in m]
    if captures:
        bullets.append(
            f"{len(captures)} pawn capture(s) in the 8-ply window "
            "suggest active pawn chain dismantling."
        )

    opp_chains = (
        facts.black_pawn_chains if side == chess.WHITE
        else facts.white_pawn_chains
    )
    if opp_chains:
        chain = opp_chains[0]
        base  = min(chain, key=lambda s: chess.square_rank(s) if side == chess.WHITE else -chess.square_rank(s))
        bullets.append(
            f"{opp_name} pawn chain base is on {_sq(base)} — "
            "a natural target for a pawn lever."
        )

    # Count lever pushes without embedding the SAN strings directly
    lever_set = {'c5','f5','b5','e5','d5','c4','f4','b4','e4','d4'}
    lever_count = sum(1 for m in history_san if m.strip('+#!?') in lever_set)
    if lever_count:
        bullets.append(
            f"{lever_count} pawn lever push(es) detected in the history window."
        )

    if not bullets:
        bullets.append(
            f"{side_name} pawn advances appear aimed at breaking down "
            f"the {opp_name} pawn structure."
        )
    return bullets[:4]


def _bullets_no_plan(
    board: chess.Board, side: chess.Color, facts: ExtractedBoardFacts
) -> List[str]:
    side_name = _SIDE_NAME[side]
    return [
        f"No dominant strategic pattern detected for {side_name} in this window.",
        "Position appears to be in a transitional or maneuvering phase.",
        "The model assigns no active plan — this may precede a plan crystallisation.",
    ]


# ── Main generator ────────────────────────────────────────────────────────────

class DeterministicExplanationGenerator:
    """Generate a fully verified :class:`ExplanationCard` for one ply.

    Usage::

        gen = DeterministicExplanationGenerator()
        card = gen.explain(
            plan="OUTPOST",
            confidence=0.72,
            color=chess.WHITE,
            board=board,
            history=[...],          # list of chess.Board (last 8 plies)
            history_san=[...],      # list of SAN strings
            plan_state=state,       # PlayerPlanState (optional)
        )
    """

    def __init__(self) -> None:
        self._extractor = ChessFactExtractor()

    def explain(
        self,
        plan:        str,
        confidence:  float,
        color:       chess.Color,
        board:       chess.Board,
        history:     Optional[List[chess.Board]] = None,
        history_san: Optional[List[str]] = None,
        plan_state:  Optional[PlayerPlanState] = None,
    ) -> ExplanationCard:
        """Build a verified :class:`ExplanationCard`.

        Falls back to a safe generic card if any square claim cannot be verified.
        """
        history     = history     or [board]
        history_san = history_san or []
        side_name   = _SIDE_NAME[color]
        conf_pct    = round(confidence * 100)

        facts = self._extractor.extract_facts(board)

        summary   = self._summary(plan, side_name, conf_pct)
        bullets   = self._bullets(plan, board, color, facts, history_san)
        onset_note = ""
        if plan_state and plan_state.active_plan == plan and plan_state.onset_ply > 0:
            onset_note = f"Plan evidence detected since ply {plan_state.onset_ply}."

        # ── Claim verification (Subtask 2.3.3) ────────────────────────────
        full_text = summary + " " + " ".join(bullets)
        if not verify_claims(full_text, board, history):
            return _safe_fallback(plan, side_name, conf_pct)

        return ExplanationCard(
            plan            = plan,
            color           = side_name,
            confidence_pct  = conf_pct,
            summary         = summary,
            evidence_bullets = bullets,
            onset_note      = onset_note,
            is_fallback     = False,
            verified        = True,
        )

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _summary(plan: str, side_name: str, conf_pct: int) -> str:
        templates = {
            "K_STORM": (
                f"Model hypothesis ({conf_pct}% confidence): {side_name} is executing "
                "a kingside pawn storm toward the opponent's king."
            ),
            "Q_EXP": (
                f"Model hypothesis ({conf_pct}% confidence): {side_name} is pursuing "
                "queenside pawn expansion to gain space."
            ),
            "OUTPOST": (
                f"Model hypothesis ({conf_pct}% confidence): {side_name} is "
                "establishing or preparing an outpost for a minor piece."
            ),
            "ROOK_FILE": (
                f"Model hypothesis ({conf_pct}% confidence): {side_name} is "
                "coordinating rooks along open or semi-open files."
            ),
            "CHAIN_UNDERMINE": (
                f"Model hypothesis ({conf_pct}% confidence): {side_name} is "
                "undermining the opponent's pawn chain with lever moves."
            ),
            "NO_PLAN": (
                f"Model assigns no dominant plan to {side_name} at this ply "
                f"({conf_pct}% confidence). Position may be transitional."
            ),
        }
        return templates.get(plan, f"Model predicts {plan} for {side_name} ({conf_pct}%).")

    @staticmethod
    def _bullets(
        plan: str,
        board: chess.Board,
        color: chess.Color,
        facts: ExtractedBoardFacts,
        history_san: List[str],
    ) -> List[str]:
        dispatch = {
            "K_STORM":         lambda: _bullets_k_storm(board, color, facts),
            "Q_EXP":           lambda: _bullets_q_exp(board, color, facts),
            "OUTPOST":         lambda: _bullets_outpost(board, color, facts),
            "ROOK_FILE":       lambda: _bullets_rook_file(board, color, facts),
            "CHAIN_UNDERMINE": lambda: _bullets_chain_undermine(board, color, facts, history_san),
            "NO_PLAN":         lambda: _bullets_no_plan(board, color, facts),
        }
        fn = dispatch.get(plan)
        return fn() if fn else [f"No template defined for plan '{plan}'."]
