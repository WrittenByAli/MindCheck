"""End-to-end checks of the Streamlit app: real script, real widgets, full games.

These drive ``src/ui/app.py`` through Streamlit's AppTest harness, so they catch
problems that unit tests of individual helpers miss (navigation state, per-ply
inference over a whole game, upload handling).
"""

from __future__ import annotations

import sys
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

from src.data.tensor_encoder import ChessTensorEncoder  # noqa: E402
from src.models.inference import DeployableModel  # noqa: E402
from src.ui.game_loader import SAMPLE_GAMES, load_pgn_text, parse_user_pgn  # noqa: E402
from src.ui.inference_runner import InferenceEngine, run_full_game_analysis  # noqa: E402

APP = str(_ROOT / "src" / "ui" / "app.py")
FIRST_SAMPLE = next(iter(SAMPLE_GAMES.values()))


def _app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=300).run()


def _ply(at: AppTest) -> int:
    return int(at.session_state["current_ply"])


# ── Navigation ───────────────────────────────────────────────────────────────


def test_next_and_prev_buttons_move_the_board():
    at = _app()
    assert _ply(at) == 0
    at.button(key="nav_next").click().run()
    at.button(key="nav_next").click().run()
    assert _ply(at) == 2
    assert at.slider(key="nav_slider").value == 2
    at.button(key="nav_prev").click().run()
    assert _ply(at) == 1


def test_end_and_start_buttons_and_slider():
    at = _app()
    total = sum(1 for _ in load_pgn_text(FIRST_SAMPLE.read_text(encoding="utf-8")).mainline_moves())
    at.button(key="nav_end").click().run()
    assert _ply(at) == total
    at.button(key="nav_start").click().run()
    assert _ply(at) == 0
    at.slider(key="nav_slider").set_value(12).run()
    assert _ply(at) == 12
    at.button(key="nav_next").click().run()
    assert _ply(at) == 13


def test_switching_games_resets_to_the_start():
    at = _app()
    at.slider(key="nav_slider").set_value(10).run()
    at.selectbox(key="sample_choice").set_value(list(SAMPLE_GAMES)[1]).run()
    assert _ply(at) == 0
    assert not at.exception


# ── Whole-game inference ─────────────────────────────────────────────────────


def _engine_with_tiny_model() -> InferenceEngine:
    engine = InferenceEngine()
    torch.manual_seed(0)
    engine._model = DeployableModel(keep=56, channels=4, num_blocks=1).eval()
    engine._model_error = ""
    return engine


def test_every_ply_of_a_full_game_gets_a_prediction():
    game = load_pgn_text(FIRST_SAMPLE.read_text(encoding="utf-8"))
    boards = [game.board()]
    for move in game.mainline_moves():
        boards.append(boards[-1].copy())
        boards[-1].push(move)
    run_full_game_analysis.clear()
    analysis = run_full_game_analysis(
        _engine_with_tiny_model(), "full-game-test", tuple(b.fen() for b in boards)
    )
    assert len(analysis) == len(boards) - 1
    assert [a.error for a in analysis if a.error] == []
    assert all(a.model_available for a in analysis)


def test_model_sees_the_board_from_the_side_to_move():
    engine = _engine_with_tiny_model()
    seen = []
    engine._model.register_forward_pre_hook(lambda _m, args: seen.append(args[0][0].numpy()))
    board = chess.Board()
    history = [board.copy()]
    for san in ["e4", "e5", "Nf3", "Nc6", "Bb5"]:  # Black to move afterwards
        board.push_san(san)
        history.append(board.copy())
    result = engine.run_ply(ply=5, board_history=history)
    expected, _ = ChessTensorEncoder().encode_window(history, attacker=chess.BLACK)
    np.testing.assert_array_equal(seen[0], expected)
    assert result.color == chess.BLACK


# ── Importing games ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "text",
    ["", "   ", "this is not a chess game", '[Event "x"]\n\n*', "1. e4 e5 2. Ke7 *"],
)
def test_bad_pgn_is_rejected_with_a_message(text):
    games, error = parse_user_pgn(text)
    assert games == []
    assert error


def test_file_with_several_games_returns_all_of_them():
    text = '[White "A"]\n\n1. e4 e5 *\n\n[White "B"]\n\n1. d4 d5 2. c4 *\n'
    games, error = parse_user_pgn(text)
    assert error is None
    assert [g.headers["White"] for g in games] == ["A", "B"]


def test_pasted_games_with_identical_headers_are_not_confused():
    at = _app()
    at.radio(key="src_mode").set_value("Paste PGN").run()
    header = '[White "Me"]\n[Black "You"]\n[Date "2026.01.01"]\n\n'
    at.text_area(key="paste_text").set_value(header + "1. e4 e5 2. Nf3 *").run()
    first = list(at.session_state["board_fens"])
    at.text_area(key="paste_text").set_value(header + "1. d4 d5 2. c4 *").run()
    second = list(at.session_state["board_fens"])
    assert first != second
    assert chess.Board(second[-1]).piece_at(chess.C4) is not None


def test_pasting_garbage_shows_an_error_not_a_game():
    at = _app()
    at.radio(key="src_mode").set_value("Paste PGN").run()
    at.text_area(key="paste_text").set_value("hello world").run()
    assert at.sidebar.error, "expected an error message in the sidebar"
    assert not at.exception
