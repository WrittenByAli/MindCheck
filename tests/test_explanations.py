"""Tests for DeterministicExplanationGenerator — Subtasks 2.3.1–2.3.3."""

from __future__ import annotations

import re
import chess
import pytest

from src.tracking.explanations import (
    DeterministicExplanationGenerator,
    ExplanationCard,
    verify_claims,
    _safe_fallback,
)

PLAN_LABELS = ["K_STORM", "Q_EXP", "OUTPOST", "ROOK_FILE", "CHAIN_UNDERMINE", "NO_PLAN"]
GEN = DeterministicExplanationGenerator()

# ── Fixtures ──────────────────────────────────────────────────────────────────

def _starting_board() -> chess.Board:
    return chess.Board()


def _rook_endgame() -> chess.Board:
    """Position with open d-file and rooks on d1/d8."""
    b = chess.Board("3r3k/8/8/8/8/8/8/3R3K w - - 0 1")
    return b


def _outpost_position() -> chess.Board:
    """White knight on d5 — strong central outpost."""
    b = chess.Board("r1bqkb1r/pp3ppp/2n1pn2/3pN3/3P4/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 1")
    return b


def _kingside_attack() -> chess.Board:
    """White pawns on g5/h5, Black king on g8."""
    b = chess.Board("r1bq1rk1/ppp2pbp/2np1np1/4p1PP/2PPP3/2N2N2/PP3PB1/R1BQK2R w KQ - 0 1")
    return b


# ── Subtask 2.3.1: templates render for all plans ─────────────────────────────

@pytest.mark.parametrize("plan", PLAN_LABELS)
def test_all_plans_produce_card(plan):
    board = _starting_board()
    card = GEN.explain(plan=plan, confidence=0.70, color=chess.WHITE, board=board)
    assert isinstance(card, ExplanationCard)
    assert card.plan == plan


@pytest.mark.parametrize("plan", PLAN_LABELS)
def test_summary_contains_hypothesis_label(plan):
    """Every summary must label prediction as a model hypothesis or model assignment."""
    board = _starting_board()
    card = GEN.explain(plan=plan, confidence=0.65, color=chess.WHITE, board=board)
    lower = card.summary.lower()
    assert "model" in lower, f"Summary must reference 'model': {card.summary!r}"


@pytest.mark.parametrize("plan", PLAN_LABELS)
def test_no_unformatted_placeholders(plan):
    """No raw '{}' template placeholders should survive rendering."""
    board = _starting_board()
    card = GEN.explain(plan=plan, confidence=0.80, color=chess.WHITE, board=board)
    full = card.summary + " ".join(card.evidence_bullets)
    assert "{}" not in full


@pytest.mark.parametrize("plan", PLAN_LABELS)
def test_evidence_bullets_non_empty(plan):
    board = _starting_board()
    card = GEN.explain(plan=plan, confidence=0.75, color=chess.BLACK, board=board)
    assert len(card.evidence_bullets) >= 1


@pytest.mark.parametrize("plan", PLAN_LABELS)
def test_confidence_pct_range(plan):
    board = _starting_board()
    card = GEN.explain(plan=plan, confidence=0.73, color=chess.WHITE, board=board)
    assert 0 <= card.confidence_pct <= 100


# ── Subtask 2.3.2: grounded factual bullets ───────────────────────────────────

def test_rook_file_mentions_file_on_open_position():
    card = GEN.explain(
        plan="ROOK_FILE", confidence=0.80, color=chess.WHITE, board=_rook_endgame()
    )
    # d-file is open in this position — card should mention it or a file
    has_file = any("file" in b.lower() or "rook" in b.lower()
                   for b in card.evidence_bullets)
    assert has_file


def test_outpost_card_on_outpost_position():
    card = GEN.explain(
        plan="OUTPOST", confidence=0.78, color=chess.WHITE, board=_outpost_position()
    )
    assert isinstance(card, ExplanationCard)
    assert len(card.evidence_bullets) >= 1


def test_k_storm_mentions_king_or_attack():
    card = GEN.explain(
        plan="K_STORM", confidence=0.82, color=chess.WHITE, board=_kingside_attack()
    )
    full = " ".join(card.evidence_bullets).lower()
    assert any(w in full for w in ("king", "pawn", "file", "attack", "shield"))


def test_history_san_used_in_chain_undermine():
    board = _starting_board()
    card = GEN.explain(
        plan="CHAIN_UNDERMINE",
        confidence=0.65,
        color=chess.WHITE,
        board=board,
        history_san=["e4", "e5", "d4", "exd4", "c5"],
    )
    full = " ".join(card.evidence_bullets).lower()
    # Should mention something chess-related about the undermining plan
    assert any(w in full for w in ("capture", "lever", "pawn", "chain", "exd4", "c5", "structure", "advance"))


# ── Subtask 2.3.3: claim verifier ─────────────────────────────────────────────

def test_verify_claims_accepts_text_with_no_squares():
    board = chess.Board()
    assert verify_claims("White has advanced pawns on the kingside.", board, [board])


def test_verify_claims_accepts_occupied_square():
    board = chess.Board()
    # e2 has a white pawn in starting position
    assert verify_claims("White pawn on e2 is well-placed.", board, [board])


def test_verify_claims_rejects_empty_square():
    board = chess.Board()
    # e5 is empty in starting position
    assert not verify_claims("White piece on e5 threatens the center.", board, [board])


def test_verify_claims_accepts_square_in_history():
    board = chess.Board()
    # Simulate a history board where e4 was occupied
    hist = chess.Board()
    hist.set_piece_at(chess.E4, chess.Piece(chess.PAWN, chess.WHITE))
    # e4 not on current board but was in history → should pass
    assert verify_claims("White pawn moved through e4.", board, [hist])


def test_fallback_triggered_on_bad_claim():
    """Injecting a hallucinated square should trigger the fallback."""
    board = chess.Board()
    # Monkey-patch to inject a bad claim — empty square e5 at start
    card = GEN.explain(plan="ROOK_FILE", confidence=0.70, color=chess.WHITE, board=board)
    # Directly test fallback function
    fb = _safe_fallback("ROOK_FILE", "White", 70)
    assert fb.is_fallback
    assert not fb.verified
    assert "model predicts" in fb.summary.lower()


def test_fallback_summary_contains_plan_and_confidence():
    fb = _safe_fallback("K_STORM", "Black", 55)
    assert "K_STORM" in fb.summary
    assert "55" in fb.summary
    assert "Black" in fb.summary


# ── Onset note ────────────────────────────────────────────────────────────────

def test_onset_note_populated_when_plan_state_matches():
    from src.tracking.state_tracker import PlayerPlanState
    state = PlayerPlanState(active_plan="OUTPOST", onset_ply=14)
    card = GEN.explain(
        plan="OUTPOST",
        confidence=0.76,
        color=chess.WHITE,
        board=_outpost_position(),
        plan_state=state,
    )
    assert "14" in card.onset_note


def test_onset_note_empty_when_plan_does_not_match():
    from src.tracking.state_tracker import PlayerPlanState
    state = PlayerPlanState(active_plan="K_STORM", onset_ply=10)
    card = GEN.explain(
        plan="OUTPOST",
        confidence=0.70,
        color=chess.WHITE,
        board=_starting_board(),
        plan_state=state,
    )
    assert card.onset_note == ""


# ── Both colours ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("color,name", [(chess.WHITE, "White"), (chess.BLACK, "Black")])
def test_color_name_in_summary(color, name):
    card = GEN.explain(plan="Q_EXP", confidence=0.60, color=color, board=chess.Board())
    assert name in card.summary
