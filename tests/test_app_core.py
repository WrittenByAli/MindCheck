"""Tests for Task 2.4: Streamlit core application components.

Covers Subtasks 2.4.1–2.4.4 without launching a live Streamlit server.
Tests verify: PGN loading, game_loader helpers, inference pipeline logic,
and boundary conditions.  Streamlit-widget functions are not called directly
(they require a running server), but all non-widget helpers are tested.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import chess
import chess.pgn
import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# ── Subtask 2.4.2: PGN loader ─────────────────────────────────────────────────

from src.ui.game_loader import (
    SAMPLE_GAMES,
    GameIndex,
    MoveEntry,
    GameMeta,
    load_pgn_text,
)


def test_sample_games_dict_has_five_entries():
    assert len(SAMPLE_GAMES) == 5


def test_sample_games_all_files_exist():
    missing = [name for name, path in SAMPLE_GAMES.items() if not path.is_file()]
    assert missing == [], f"Sample files missing: {missing}"


@pytest.mark.parametrize("label,path", list(SAMPLE_GAMES.items()))
def test_sample_games_parse_without_error(label, path):
    with open(path, "r", encoding="utf-8") as fh:
        pgn_text = fh.read()
    game = load_pgn_text(pgn_text)
    assert game is not None, f"Could not parse {label}"
    # Verify at least some moves
    n_moves = sum(1 for _ in game.mainline_moves())
    assert n_moves >= 10, f"{label}: only {n_moves} moves — game may be truncated"


def test_load_pgn_text_returns_none_on_empty():
    assert load_pgn_text("") is None


def test_load_pgn_text_returns_none_on_garbage():
    result = load_pgn_text("not valid pgn content xyz")
    # chess.pgn reads an empty game on garbage — it won't have any moves
    # but it shouldn't crash; either None or a game with 0 moves is acceptable
    if result is not None:
        moves = list(result.mainline_moves())
        assert len(moves) == 0


def test_load_pgn_text_valid_short_game():
    pgn = """[Event "Test"]
[White "A"]
[Black "B"]
[Result "1-0"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 1-0
"""
    game = load_pgn_text(pgn)
    assert game is not None
    moves = list(game.mainline_moves())
    assert len(moves) == 6


def test_load_pgn_text_malformed_move_does_not_crash():
    pgn = """[Event "Test"]
[White "A"]
[Black "B"]
[Result "1-0"]

1. e4 e5 2. ZZZZ illegal_move 3. Nf3 1-0
"""
    # Should not raise; game may have partial moves or be None
    try:
        load_pgn_text(pgn)
    except Exception as exc:
        pytest.fail(f"load_pgn_text raised on malformed PGN: {exc}")


# ── GameIndex helpers ─────────────────────────────────────────────────────────

def _make_simple_game() -> chess.pgn.Game:
    """Build a short in-memory game for testing helpers."""
    game = chess.pgn.Game()
    game.headers["White"] = "Alice"
    game.headers["Black"] = "Bob"
    game.headers["Date"] = "2024.01.01"
    game.headers["Event"] = "Test"
    game.headers["Result"] = "1-0"

    board = game.board()
    node = game
    for san in ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O", "Be7"]:
        move = board.parse_san(san)
        node = node.add_variation(move)
        board.push(move)
    return game


def test_game_index_board_at_ply_zero():
    game = _make_simple_game()
    board = GameIndex.board_at_ply(game, ply=0)
    assert board == chess.Board()


def test_game_index_board_at_ply_matches_position():
    game = _make_simple_game()
    board = GameIndex.board_at_ply(game, ply=2)
    # After 1.e4 e5 the e-pawns are on e4 and e5
    assert board.piece_at(chess.E4) == chess.Piece(chess.PAWN, chess.WHITE)
    assert board.piece_at(chess.E5) == chess.Piece(chess.PAWN, chess.BLACK)


def test_game_index_board_at_ply_beyond_end():
    game = _make_simple_game()
    total = sum(1 for _ in game.mainline_moves())
    board_at_end = GameIndex.board_at_ply(game, ply=total)
    board_beyond = GameIndex.board_at_ply(game, ply=total + 50)
    assert board_at_end.fen() == board_beyond.fen()


def test_game_index_move_list_length():
    game = _make_simple_game()
    entries = GameIndex.move_list(game)
    assert len(entries) == 10


def test_game_index_move_list_first_entry():
    game = _make_simple_game()
    entries = GameIndex.move_list(game)
    assert entries[0].san == "e4"
    assert entries[0].ply == 1


def test_game_index_move_entry_to_chess_move():
    game = _make_simple_game()
    entries = GameIndex.move_list(game)
    move = entries[0].to_chess_move()
    assert isinstance(move, chess.Move)


def test_game_index_game_meta():
    game = _make_simple_game()
    meta = GameIndex.game_meta(game)
    assert isinstance(meta, GameMeta)
    assert meta.white == "Alice"
    assert meta.black == "Bob"


# ── Subtask 2.4.4: InferenceEngine (no Streamlit, no checkpoint needed) ───────

from src.ui.inference_runner import InferenceEngine, PlyAnalysis, PLAN_LABELS


def _make_history(n: int = 3) -> list[chess.Board]:
    board = chess.Board()
    history = [board.copy()]
    for san in ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O", "Be7"]:
        board.push_san(san)
        history.append(board.copy())
        if len(history) > n:
            break
    return history[-n:]


def test_inference_engine_instantiates():
    engine = InferenceEngine()
    assert isinstance(engine, InferenceEngine)


def test_inference_engine_model_available_or_error():
    engine = InferenceEngine()
    # Either the checkpoint is loaded OR there's a clear error message
    if not engine.model_available:
        assert engine.model_error != "", "Missing checkpoint must report an error message"


def test_inference_engine_run_ply_returns_analysis():
    engine = InferenceEngine()
    history = _make_history(3)
    result = engine.run_ply(ply=3, board_history=history)
    assert isinstance(result, PlyAnalysis)


def test_inference_engine_run_ply_predicted_class_is_valid_plan():
    engine = InferenceEngine()
    history = _make_history(4)
    result = engine.run_ply(ply=4, board_history=history)
    assert result.fused.predicted_class in PLAN_LABELS


def test_inference_engine_hybrid_scores_sum_to_one():
    engine = InferenceEngine()
    # Use 8 plies so the rule engine has richer context for non-zero scores
    history = _make_history(8)
    result = engine.run_ply(ply=8, board_history=history)
    total = sum(result.fused.hybrid_scores.values())
    assert abs(total - 1.0) < 1e-4, f"Hybrid scores sum to {total}, not 1.0"


def test_inference_engine_inference_ms_positive():
    engine = InferenceEngine()
    history = _make_history(3)
    result = engine.run_ply(ply=3, board_history=history)
    assert result.inference_ms >= 0.0


def test_inference_engine_explanation_non_empty():
    engine = InferenceEngine()
    history = _make_history(4)
    result = engine.run_ply(ply=4, board_history=history)
    assert result.explanation is not None
    assert len(result.explanation.evidence_bullets) >= 1


def test_inference_engine_model_unavailable_uses_rule_engine():
    """When checkpoint is missing the engine must NOT fabricate neural output."""
    engine = InferenceEngine()
    if engine.model_available:
        pytest.skip("Model is loaded; this test only applies when checkpoint is absent.")
    history = _make_history(3)
    result = engine.run_ply(ply=3, board_history=history)
    # Rule-only path: should still return a valid plan, not crash
    assert result.fused.predicted_class in PLAN_LABELS
    assert result.error != "" or result.fused.is_abstained or not result.model_available


def test_inference_engine_reset_tracker():
    engine = InferenceEngine()
    history = _make_history(4)
    engine.run_ply(ply=4, board_history=history)
    # After reset, tracker state should be cleared
    engine.reset_tracker()
    assert engine._tracker.white.active_plan == "NO_PLAN"
    assert engine._tracker.black.active_plan == "NO_PLAN"


# ── Boundary: single-ply window ───────────────────────────────────────────────

def test_inference_engine_single_board_history():
    engine = InferenceEngine()
    board = chess.Board()
    result = engine.run_ply(ply=1, board_history=[board])
    assert isinstance(result, PlyAnalysis)


# ── Sample games can be fully stepped through ─────────────────────────────────

@pytest.mark.parametrize("label,path", list(SAMPLE_GAMES.items()))
def test_sample_game_full_step_through(label, path):
    """Reconstruct every board position from a sample PGN — no position errors."""
    with open(path) as fh:
        game = chess.pgn.read_game(fh)
    assert game is not None, f"Failed to parse {label}"
    board = game.board()
    for i, move in enumerate(game.mainline_moves()):
        assert move in board.legal_moves, (
            f"{label}: illegal move {move} at ply {i+1}"
        )
        board.push(move)
