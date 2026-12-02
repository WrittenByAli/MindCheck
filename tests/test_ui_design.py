"""Checks for the redesigned UI pieces: colour contrast, badges, plan timeline,
guess streak, move rows and what the app shows after a guess.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import chess
import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

from src.analysis.engine import engine_available  # noqa: E402
from src.tracking.fusion import PLAN_LABELS  # noqa: E402
from src.ui import style  # noqa: E402
from src.ui.charts import probability_bars_html  # noqa: E402
from src.ui.services import game_from_moves  # noqa: E402
from src.ui.timeline import plan_segments, plan_segments_html  # noqa: E402
from src.ui.views.guess import current_streak  # noqa: E402
from src.ui.views.review import move_rows  # noqa: E402

APP = str(_ROOT / "src" / "ui" / "app.py")


# ── Contrast (WCAG AA for small text) ────────────────────────────────────────


def _rgb(colour: str):
    return [int(colour[i : i + 2], 16) for i in (1, 3, 5)]


def _luminance(rgb) -> float:
    parts = []
    for value in rgb:
        value /= 255
        parts.append(value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4)
    return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2]


def _ratio(a, b) -> float:
    high, low = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("theme", [0, 1], ids=["light", "dark"])
def test_text_colours_meet_aa_on_every_surface(theme):
    surfaces = [_rgb(style._TOKENS[k][theme]) for k in ("surface", "surface-2", "bg")]
    for token in ("text", "dim", "faint"):
        for surface in surfaces:
            assert _ratio(_rgb(style._TOKENS[token][theme]), surface) >= 4.5, token


@pytest.mark.parametrize("theme", [0, 1], ids=["light", "dark"])
def test_badge_text_meets_aa_on_its_tinted_background(theme):
    tint = 0.10 if theme == 0 else 0.17
    surfaces = [_rgb(style._TOKENS[k][theme]) for k in ("surface", "surface-2")]
    badges = [(style._PLAN_TEXT[p][theme], style.PLAN_COLOURS[p]) for p in PLAN_LABELS]
    badges += [(style._QUALITY_TEXT[c][theme], style.CLASS_STYLE[c][1]) for c in style.CLASS_STYLE]
    for text, base in badges:
        for surface in surfaces:
            background = [tint * f + (1 - tint) * b for f, b in zip(_rgb(base), surface)]
            assert _ratio(_rgb(text), background) >= 4.5, (text, base)


def test_light_dark_is_only_used_with_colours():
    # light-dark() rejects percentages; doing that silently removed badge backgrounds.
    css = style._token_css() + style._RULES
    for chunk in css.split("light-dark(")[1:]:
        assert not chunk.lstrip()[:4].rstrip("0123456789").endswith("%")
        assert not chunk.lstrip()[:1].isdigit()


# ── Badges and bars ──────────────────────────────────────────────────────────


def test_quality_badge_has_symbol_and_word_not_only_colour():
    badge = style.class_badge("blunder", 3)
    assert "??" in badge and "3 Blunder" in badge
    assert "not classified" in style.class_badge(None)


def test_every_plan_has_a_name_icon_and_text_colours():
    for plan in PLAN_LABELS:
        assert plan in style.PLAN_NAMES and plan in style.PLAN_ICONS and plan in style._PLAN_TEXT


def test_header_states_the_engine_truthfully():
    assert "Stockfish 19 · ready" in style.header_html("Stockfish 19")
    assert "Engine not installed" in style.header_html(None)


def test_probability_bars_show_real_widths_and_match_badge_rounding():
    scores = {plan: 0.0 for plan in PLAN_LABELS}
    scores.update(K_STORM=0.586, Q_EXP=0.3, NO_PLAN=0.114)
    markup = probability_bars_html(scores, "K_STORM", is_abstained=False)
    assert "width:58.6%" in markup and ">59%<" in markup  # badge uses the same :.0%
    assert markup.index("K STORM") < markup.index("Q EXP") < markup.index("NO PLAN")


# ── Plan timeline, streak, move rows ─────────────────────────────────────────


def _pa(ply: int, color: chess.Color, white: str, black: str):
    return SimpleNamespace(
        ply=ply,
        color=color,
        white_state=SimpleNamespace(active_plan=white),
        black_state=SimpleNamespace(active_plan=black),
    )


def test_plan_segments_group_each_sides_own_turns():
    analysis = [
        _pa(1, chess.BLACK, "NO_PLAN", "NO_PLAN"),
        _pa(2, chess.WHITE, "NO_PLAN", "NO_PLAN"),
        _pa(3, chess.BLACK, "NO_PLAN", "Q_EXP"),
        _pa(4, chess.WHITE, "K_STORM", "Q_EXP"),
        _pa(6, chess.WHITE, "K_STORM", "Q_EXP"),
    ]
    white = plan_segments(analysis, chess.WHITE)
    assert [(s.plan, s.turns, s.first_ply, s.last_ply) for s in white] == [
        ("NO_PLAN", 1, 2, 2),
        ("K_STORM", 2, 4, 6),
    ]
    markup = plan_segments_html(analysis, current_ply=4)
    assert "Black: Q_EXP, plies 3-3" in markup
    assert "ROOK_FILE" not in markup  # the legend lists only plans that appear


def test_streak_counts_only_the_latest_consecutive_matches():
    hit = {"guess": "e2e4", "actual": "e2e4"}
    miss = {"guess": "a2a3", "actual": "d2d4"}
    revealed = {"guess": None, "actual": "d2d4"}
    assert current_streak([]) == 0
    assert current_streak([miss, hit, hit]) == 2
    assert current_streak([hit, miss]) == 0
    assert current_streak([hit, revealed]) == 0


def test_move_rows_handle_a_game_that_starts_with_black():
    lg = game_from_moves(chess.STARTING_FEN, ["e2e4", "e7e5", "g1f3"])
    assert move_rows(lg) == [(1, 0, 1), (2, 2, None)]
    board = chess.Board()
    board.push_san("e4")
    from_black = game_from_moves(board.fen(), ["e7e5", "g1f3"])
    assert move_rows(from_black) == [(1, None, 0), (2, 1, None)]


@pytest.mark.skipif(not engine_available(), reason="Stockfish binary not installed")
def test_engine_approved_count_updates_on_the_same_screen_as_the_guess():
    at = AppTest.from_file(APP, default_timeout=300)
    at.session_state["mode"] = "Guess the move"
    at.run()
    at.text_input(key="guess_typed").set_value("e4").run()
    text = " ".join(m.value for m in at.markdown)
    assert "Engine-approved · 1/1" in text
    assert "Streak · 1" in text
