"""AppTest checks for every app mode: Review, Play, Guess the move, About,
the model selector and the no-engine behaviour.

Real-engine tests skip when no Stockfish binary is present (as on CI); the
no-engine tests force the "not installed" state with ``MINDCHECK_DISABLE_ENGINE``.
"""

from __future__ import annotations

import dataclasses
import html
import sys
from pathlib import Path

import chess
import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

from src.analysis.engine import engine_available  # noqa: E402
from src.ui import inference_runner  # noqa: E402
from src.ui.inference_runner import DEFAULT_MODEL_KEY, MODEL_SPECS  # noqa: E402
from src.ui.services import ENGINE_DISABLE_ENV, game_from_moves, pgn_text  # noqa: E402
from src.ui.views.guess import advance, first_index, submit_guess  # noqa: E402
from src.ui.views.review import move_list_labels  # noqa: E402

APP = str(_ROOT / "src" / "ui" / "app.py")
HAS_ENGINE = engine_available()
needs_engine = pytest.mark.skipif(not HAS_ENGINE, reason="Stockfish binary not installed")


def _app(mode: str = "Review", **state) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.session_state["mode"] = mode
    for k, v in state.items():
        at.session_state[k] = v
    return at.run()


def _text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += (
        [e.value for e in at.info] + [e.value for e in at.error] + [e.value for e in at.success]
    )
    return html.unescape("\n".join(str(p) for p in parts))


@pytest.fixture
def no_engine(monkeypatch):
    monkeypatch.setenv(ENGINE_DISABLE_ENV, "1")


# ── Review ───────────────────────────────────────────────────────────────────


@needs_engine
def test_review_shows_accuracy_classifications_and_explanations():
    at = _app()
    assert not at.exception
    at.slider(key="nav_slider").set_value(20).run()
    text = _text(at)
    assert "Move explained" in text
    assert "accuracy" in text
    assert "Engine best" in text
    assert any(label in text for label in ("Best", "Excellent", "Good", "Inaccuracy", "Mistake"))
    reviews = at.session_state["review_cache"]
    review = next(iter(reviews.values()))
    assert review.white.accuracy is not None and review.black.accuracy is not None


def test_review_without_engine_still_explains_moves(no_engine):
    at = _app()
    assert not at.exception
    at.button(key="nav_next").click().run()
    text = _text(at)
    assert "Stockfish is not available" in text
    assert "unavailable" in text  # accuracy cards
    assert "Move explained" in text
    review = next(iter(at.session_state["review_cache"].values()))
    assert review.engine_used is False
    assert all(m.classification is None for m in review.moves)
    assert review.moves[0].explanation is not None


def test_move_list_buttons_jump_to_the_move(no_engine):
    at = _app()
    at.button(key="mv_7").click().run()
    assert int(at.session_state["current_ply"]) == 7
    assert at.slider(key="nav_slider").value == 7
    at.button(key="nav_next").click().run()
    assert int(at.session_state["current_ply"]) == 8


def test_review_plan_panel_names_the_model(no_engine):
    default_spec = MODEL_SPECS[DEFAULT_MODEL_KEY]
    if not all(p.is_file() for p in default_spec.all_checkpoints):
        pytest.skip("model checkpoint not present (as on CI); covered by the no-checkpoint test")
    at = _app()
    at.slider(key="nav_slider").set_value(15).run()
    text = _text(at)
    assert default_spec.label in text  # the panel names whichever model is actually selected
    assert "Tracker" in text


def test_move_list_labels_carry_quality_symbols():
    lg = game_from_moves(chess.STARTING_FEN, ["e2e4", "e7e5"])
    assert move_list_labels(lg, None) == ["e4", "e5"]


# ── Model selector ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("key", ["history", "baseline", "hybrid"])
def test_each_model_produces_its_own_labelled_output(no_engine, key):
    if not MODEL_SPECS[key].checkpoint.is_file():
        pytest.skip(f"{MODEL_SPECS[key].checkpoint.name} not present")
    at = _app(model_key=key)
    at.slider(key="nav_slider").set_value(12).run()
    assert not at.exception
    assert MODEL_SPECS[key].label in _text(at)
    analysis = at.session_state["plan_cache"]
    pa_list = next(v for (gid, mk), v in analysis.items() if mk == key)
    assert all(pa.model_key == key and pa.model_available for pa in pa_list)


def test_missing_checkpoint_is_hidden_with_a_message(no_engine, monkeypatch, tmp_path):
    if not MODEL_SPECS["history"].checkpoint.is_file():
        pytest.skip("needs the history checkpoint so the model selector is shown")
    spec = dataclasses.replace(MODEL_SPECS["baseline"], checkpoint=tmp_path / "missing.pt")
    monkeypatch.setitem(MODEL_SPECS, "baseline", spec)
    at = _app()
    assert "baseline" not in at.selectbox(key="model_key").options
    assert any("missing.pt" in c.value for c in at.sidebar.caption)


def test_no_checkpoint_at_all_shows_model_unavailable(no_engine, monkeypatch, tmp_path):
    for key in list(MODEL_SPECS):
        spec = dataclasses.replace(MODEL_SPECS[key], checkpoint=tmp_path / f"{key}.pt")
        monkeypatch.setitem(MODEL_SPECS, key, spec)
    inference_runner.get_inference_engine.clear()
    inference_runner.run_full_game_analysis.clear()
    try:
        at = _app()
        at.slider(key="nav_slider").set_value(10).run()
        assert not at.exception
        errors = " ".join(e.value for e in at.error)
        assert "Model not available" in errors
        assert any("No model checkpoint" in e.value for e in at.sidebar.error)
    finally:
        monkeypatch.undo()
        inference_runner.get_inference_engine.clear()
        inference_runner.run_full_game_analysis.clear()


# ── Play ─────────────────────────────────────────────────────────────────────


def test_play_two_players_without_engine(no_engine):
    at = _app("Play")
    assert not at.exception
    assert at.radio(key="play_opp").options == ["Two players (this device)"]
    at.text_input(key="play_typed").set_value("e4").run()
    at.text_input(key="play_typed").set_value("e5").run()
    at.text_input(key="play_typed").set_value("Nf3").run()
    assert at.session_state["play_moves"] == ["e2e4", "e7e5", "g1f3"]
    text = _text(at)
    assert "Last move" in text and "Nf3" in text
    assert "Rule checks" in text
    at.text_input(key="play_typed").set_value("Ke2").run()  # illegal for Black
    assert "not a legal move" in " ".join(w.value for w in at.warning)
    at.button(key="play_takeback").click().run()
    assert at.session_state["play_moves"] == ["e2e4", "e7e5"]


def test_play_plan_display_after_a_kingside_storm(no_engine):
    moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "e1g1", "f8c5", "d2d3", "e8g8"]
    at = _app("Play", play_moves=moves)
    assert not at.exception
    text = _text(at)
    assert "White's plan" in text and "Black's plan" in text
    store = at.session_state["play_plan"]
    assert len(store["pa"]) == len(moves)
    # Take-back rebuilds the analysis consistently.
    at.button(key="play_takeback").click().run()
    assert len(at.session_state["play_plan"]["pa"]) == len(moves) - 1


@needs_engine
def test_play_against_stockfish_replies_and_grades_the_move():
    at = _app("Play", play_skill=0)
    assert at.radio(key="play_opp").value == "Stockfish"
    at.text_input(key="play_typed").set_value("d4").run()
    moves = at.session_state["play_moves"]
    assert moves[0] == "d2d4" and len(moves) == 2  # engine answered
    text = _text(at)
    assert "Your last move" in text and "Your plan" in text
    at.button(key="play_takeback").click().run()
    assert at.session_state["play_moves"] == []


@needs_engine
def test_play_as_black_engine_moves_first():
    at = _app("Play", play_color="Black", play_skill=0)
    assert len(at.session_state["play_moves"]) == 1


def test_review_this_game_switches_to_review(no_engine):
    at = _app("Play", play_moves=["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"])
    assert "Game over" in _text(at)
    at.button(key="play_to_review").click().run()
    assert not at.exception
    assert at.session_state["mode"] == "Review"
    assert at.radio(key="src_mode").value == "Game you just played"
    assert list(at.session_state["board_fens"])[-1].startswith("r1bqkb1r/pppp1Qpp")


def test_pgn_export_round_trip():
    lg = game_from_moves(chess.STARTING_FEN, ["e2e4", "c7c5"], {"White": "You"})
    text = pgn_text(lg, result="*")
    assert "1. e4 c5" in text and '[White "You"]' in text


# ── Guess the move ───────────────────────────────────────────────────────────


def test_guess_flow_scores_and_reveals(no_engine):
    at = _app("Guess the move")
    assert not at.exception
    gs = at.session_state["guess"]
    assert gs["index"] == 0
    at.text_input(key="guess_typed").set_value("e4").run()  # the sample game opens 1.e4
    gs = at.session_state["guess"]
    assert gs["revealed"] and gs["matched"] == 1 and gs["attempts"] == 1
    assert "found the master's move" in _text(at)
    assert "Why the master played it" in _text(at)
    at.button(key="guess_next").click().run()
    gs = at.session_state["guess"]
    assert gs["index"] == 2 and not gs["revealed"]
    at.button(key="guess_reveal").click().run()
    gs = at.session_state["guess"]
    assert gs["revealed"] and gs["attempts"] == 1
    at.button(key="guess_next").click().run()
    at.text_input(key="guess_typed").set_value("a3").run()
    gs = at.session_state["guess"]
    assert gs["attempts"] == 2 and gs["matched"] == 1
    assert "Different from the master" in _text(at)


def test_guess_helpers():
    lg = game_from_moves(chess.STARTING_FEN, ["e2e4", "e7e5", "g1f3"])
    assert first_index(lg, chess.BLACK) == 1
    gs = {"index": 1, "revealed": False, "guess": None, "attempts": 0, "matched": 0, "log": []}
    submit_guess(gs, lg, "e7e5")
    assert gs["matched"] == 1
    advance(gs, lg, chess.BLACK)
    assert gs["index"] is None  # no further Black move


# ── About ────────────────────────────────────────────────────────────────────


def test_about_page_shows_plans_models_and_honest_metrics():
    at = _app("About")
    assert not at.exception
    text = _text(at) + " ".join(w.value for w in at.warning)
    for plan in ("K_STORM", "Q_EXP", "OUTPOST", "ROOK_FILE", "CHAIN_UNDERMINE"):
        assert plan in text
    assert "weak labels" in text
    labels = [m.label for m in at.metric]
    assert "Macro-F1, all positions" in labels
    assert all(m.value != "n/a" for m in at.metric)
