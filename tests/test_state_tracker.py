"""Tests for TemporalPlanTracker — Subtask 2.1.4."""

from __future__ import annotations

import chess
import pytest

from src.tracking.state_tracker import (
    NO_PLAN,
    PlyRecord,
    TemporalPlanTracker,
    _backtrack_onset,
    compute_progress_score,
    compute_threat_score,
)

LABELS = ["K_STORM", "Q_EXP", "OUTPOST", "ROOK_FILE", "CHAIN_UNDERMINE", "NO_PLAN"]


def _uniform() -> dict:
    return {lbl: 1 / 6 for lbl in LABELS}


def _spike(label: str, conf: float = 0.80) -> dict:
    rem = (1.0 - conf) / (len(LABELS) - 1)
    return {lbl: conf if lbl == label else rem for lbl in LABELS}


# ── Activation ────────────────────────────────────────────────────────────────


def test_activation_requires_two_consecutive_plies():
    t = TemporalPlanTracker()
    # Only 1 ply of OUTPOST — must NOT activate
    t.update(1, chess.WHITE, _spike("OUTPOST"))
    assert t.white.active_plan == NO_PLAN

    # Second consecutive ply — must activate
    t.update(3, chess.WHITE, _spike("OUTPOST"))
    assert t.white.active_plan == "OUTPOST"


def test_single_spike_does_not_activate():
    t = TemporalPlanTracker()
    t.update(1, chess.WHITE, _spike("K_STORM"))
    t.update(3, chess.WHITE, _uniform())  # noise after spike
    assert t.white.active_plan == NO_PLAN


def test_activation_records_onset_ply():
    t = TemporalPlanTracker()
    t.update(5, chess.WHITE, _spike("ROOK_FILE"))
    t.update(7, chess.WHITE, _spike("ROOK_FILE"))
    assert t.white.onset_ply <= 7
    assert t.white.active_plan == "ROOK_FILE"


# ── Persistence ───────────────────────────────────────────────────────────────


def test_active_plan_survives_one_dip():
    t = TemporalPlanTracker()
    # Activate OUTPOST
    t.update(1, chess.WHITE, _spike("OUTPOST"))
    t.update(3, chess.WHITE, _spike("OUTPOST"))
    assert t.white.active_plan == "OUTPOST"

    # One dip with low confidence
    t.update(5, chess.WHITE, _uniform())
    assert t.white.active_plan == "OUTPOST"


# ── Switching ─────────────────────────────────────────────────────────────────


def test_switch_requires_two_contradicting_plies():
    t = TemporalPlanTracker()
    # Activate ROOK_FILE
    t.update(1, chess.WHITE, _spike("ROOK_FILE"))
    t.update(3, chess.WHITE, _spike("ROOK_FILE"))
    assert t.white.active_plan == "ROOK_FILE"

    # One contradicting ply — must NOT switch
    t.update(5, chess.WHITE, _spike("K_STORM"))
    assert t.white.active_plan == "ROOK_FILE"

    # Second contradicting ply — now switch
    t.update(7, chess.WHITE, _spike("K_STORM"))
    assert t.white.active_plan == "K_STORM"


# ── Decay ─────────────────────────────────────────────────────────────────────


def test_no_plan_streak_decays_active_plan():
    t = TemporalPlanTracker()
    # Activate Q_EXP
    t.update(1, chess.WHITE, _spike("Q_EXP"))
    t.update(3, chess.WHITE, _spike("Q_EXP"))
    assert t.white.active_plan == "Q_EXP"

    # 3 consecutive NO_PLAN plies → decay
    for ply in (5, 7, 9):
        t.update(ply, chess.WHITE, _spike(NO_PLAN, conf=0.70))
    assert t.white.active_plan == NO_PLAN


# ── White / Black independence ────────────────────────────────────────────────


def test_white_and_black_track_independently():
    t = TemporalPlanTracker()
    # Activate different plans for each colour
    for ply in (1, 3):
        t.update(ply, chess.WHITE, _spike("K_STORM"))
    for ply in (2, 4):
        t.update(ply, chess.BLACK, _spike("Q_EXP"))

    assert t.white.active_plan == "K_STORM"
    assert t.black.active_plan == "Q_EXP"


# ── Onset backtracking ────────────────────────────────────────────────────────


def test_backtrack_onset_finds_earliest_evidence():
    history = [
        PlyRecord(ply=10, probs=_spike("OUTPOST", 0.30)),  # below threshold
        PlyRecord(ply=12, probs=_spike("OUTPOST", 0.40)),  # above 0.35
        PlyRecord(ply=14, probs=_spike("OUTPOST", 0.60)),
        PlyRecord(ply=16, probs=_spike("OUTPOST", 0.75)),
    ]
    onset = _backtrack_onset(history, "OUTPOST", 0.35)
    assert onset == 12


def test_backtrack_onset_at_first_ply():
    history = [
        PlyRecord(ply=1, probs=_spike("K_STORM", 0.50)),
        PlyRecord(ply=3, probs=_spike("K_STORM", 0.60)),
    ]
    onset = _backtrack_onset(history, "K_STORM", 0.35)
    assert onset == 1


# ── Timeline ──────────────────────────────────────────────────────────────────


def test_timeline_records_plan_switch():
    t = TemporalPlanTracker()
    for ply in (1, 3):
        t.update(ply, chess.WHITE, _spike("OUTPOST"))
    for ply in (5, 7):
        t.update(ply, chess.WHITE, _spike("K_STORM"))

    # Timeline should have one entry for the departed OUTPOST
    assert any(entry[2] == "OUTPOST" for entry in t.white.timeline)


# ── Progress / Threat bounds ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    "plan", ["K_STORM", "Q_EXP", "OUTPOST", "ROOK_FILE", "CHAIN_UNDERMINE", NO_PLAN]
)
def test_progress_score_in_bounds(plan):
    board = chess.Board()
    score = compute_progress_score(plan, board)
    assert 0.0 <= score <= 1.0


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
def test_threat_score_in_bounds(color):
    board = chess.Board()
    score = compute_threat_score(color, board)
    assert 0.0 <= score <= 1.0


def test_progress_no_plan_is_zero():
    assert compute_progress_score(NO_PLAN, chess.Board()) == 0.0


def test_active_plans_dict():
    t = TemporalPlanTracker()
    plans = t.active_plans()
    assert plans == {"white": NO_PLAN, "black": NO_PLAN}
