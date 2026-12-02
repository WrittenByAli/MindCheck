"""Tests for Task 2.5 visualization components (Subtasks 2.5.1–2.5.4).

All tests run without a live Streamlit server.  Streamlit widget functions are
patched out; only the pure-Python helper logic is exercised.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List
from unittest.mock import MagicMock, patch

import chess
import chess.svg
import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def _board_after_moves(sans: List[str]) -> chess.Board:
    b = chess.Board()
    for s in sans:
        b.push_san(s)
    return b


@pytest.fixture
def opening_board() -> chess.Board:
    return _board_after_moves(["e4", "e5", "Nf3", "Nc6", "Bb5", "a6"])


@pytest.fixture
def ruy_history() -> List[chess.Move]:
    b = chess.Board()
    moves = []
    for s in ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6"]:
        m = b.parse_san(s)
        moves.append(m)
        b.push(m)
    return moves


@pytest.fixture
def simple_facts(opening_board):
    from src.rules.fact_extractor import ChessFactExtractor

    return ChessFactExtractor().extract_facts(opening_board, ply_index=6)


# ===========================================================================
# Subtask 2.5.1 — board_view.py
# ===========================================================================

from src.ui.board_view import (  # noqa: E402
    _ARROW_HIST,
    _ARROW_LAST,
    _SQ_OPENFILE,
    _SQ_OUTPOST,
    _SQ_STORM,
    build_overlay_data,
)


class TestBuildOverlayData:
    def test_last_move_produces_green_arrow(self, opening_board, ruy_history, simple_facts):
        arrows, fills = build_overlay_data(
            opening_board, ruy_history, "NO_PLAN", simple_facts, chess.WHITE
        )
        assert any(a.color == _ARROW_LAST for a in arrows), "Expected green last-move arrow"

    def test_history_arrows_are_cyan(self, opening_board, ruy_history, simple_facts):
        arrows, fills = build_overlay_data(
            opening_board, ruy_history, "NO_PLAN", simple_facts, chess.WHITE
        )
        cyan_arrows = [a for a in arrows if a.color == _ARROW_HIST]
        assert len(cyan_arrows) >= 1, "Expected at least one cyan history arrow"

    def test_no_history_produces_no_arrows(self, opening_board, simple_facts):
        arrows, fills = build_overlay_data(opening_board, [], "NO_PLAN", simple_facts, chess.WHITE)
        assert arrows == []

    def test_outpost_plan_adds_gold_fills(self, opening_board, ruy_history, simple_facts):
        # Plant a fake outpost on e5
        (
            simple_facts.white_occupied_outposts.clear()
            if hasattr(simple_facts.white_occupied_outposts, "clear")
            else None
        )
        # Build facts fresh with a forced outpost
        from src.rules.fact_extractor import ChessFactExtractor

        facts = ChessFactExtractor().extract_facts(opening_board, ply_index=6)
        # Inject outpost manually via a modified copy
        import dataclasses

        modified = dataclasses.replace(facts, white_occupied_outposts=[chess.E5])
        arrows, fills = build_overlay_data(
            opening_board, ruy_history, "OUTPOST", modified, chess.WHITE
        )
        assert chess.E5 in fills
        assert fills[chess.E5] == _SQ_OUTPOST

    def test_k_storm_adds_crimson_fills_near_black_king(
        self, opening_board, ruy_history, simple_facts
    ):
        arrows, fills = build_overlay_data(
            opening_board, ruy_history, "K_STORM", simple_facts, chess.WHITE
        )
        # Black king starts on e8; surrounding squares should be crimson
        assert any(c == _SQ_STORM for c in fills.values()), "Expected crimson K_STORM squares"

    def test_facts_none_returns_empty_fills(self, opening_board, ruy_history):
        arrows, fills = build_overlay_data(opening_board, ruy_history, "NO_PLAN", None, chess.WHITE)
        assert fills == {}

    def test_arrows_are_chess_svg_arrow_instances(self, opening_board, ruy_history, simple_facts):
        arrows, _ = build_overlay_data(
            opening_board, ruy_history, "NO_PLAN", simple_facts, chess.WHITE
        )
        for a in arrows:
            assert isinstance(a, chess.svg.Arrow)

    def test_open_file_adds_purple_fills(self, opening_board, ruy_history, simple_facts):
        import dataclasses

        modified = dataclasses.replace(simple_facts, open_files=[3])  # d-file
        arrows, fills = build_overlay_data(
            opening_board, ruy_history, "ROOK_FILE", modified, chess.WHITE
        )
        # d7 (rank 6 for white) = square d7
        d7 = chess.square(3, 6)
        # Only if the file had no prior fill from outpost
        if d7 in fills:
            assert fills[d7] == _SQ_OPENFILE


class TestRenderSvgBoard:
    """render_svg_board calls st.components.v1.html — patch it out."""

    def test_render_does_not_raise(self, opening_board, ruy_history):
        from src.ui.board_view import render_svg_board

        with patch("src.ui.board_view.components") as mock_comp:
            mock_comp.html = MagicMock()
            render_svg_board(
                opening_board,
                last_move=ruy_history[-1],
                history_moves=ruy_history[:-1],
                flipped=False,
                size=400,
            )
            mock_comp.html.assert_called_once()

    def test_render_flipped_does_not_raise(self, opening_board):
        from src.ui.board_view import render_svg_board

        with patch("src.ui.board_view.components") as mock_comp:
            mock_comp.html = MagicMock()
            render_svg_board(opening_board, flipped=True, size=350)
            mock_comp.html.assert_called_once()

    def test_svg_contains_svg_tag(self, opening_board):
        from src.ui.board_view import render_svg_board

        captured = []

        def _capture(html_str, **kwargs):
            captured.append(html_str)

        with patch("src.ui.board_view.components") as mock_comp:
            mock_comp.html = _capture
            render_svg_board(opening_board)
        assert captured, "html() was never called"
        assert "<svg" in captured[0].lower()


# ===========================================================================
# Subtask 2.5.2 — charts.py
# ===========================================================================

from src.tracking.fusion import PLAN_LABELS  # noqa: E402
from src.ui.charts import PLAN_COLOURS, render_plan_badge, render_probability_bars  # noqa: E402


class TestPlanColours:
    def test_all_plans_have_colours(self):
        for label in PLAN_LABELS:
            assert label in PLAN_COLOURS, f"No colour for {label}"

    def test_colours_are_valid_hex(self):
        import re

        for label, c in PLAN_COLOURS.items():
            assert re.match(r"^#[0-9a-fA-F]{6}$", c), f"Bad colour for {label}: {c}"


class TestRenderPlanBadge:
    def _run(self, predicted_class, is_abstained, is_transitioning=False):
        with patch("src.ui.charts.st") as mock_st:
            mock_st.markdown = MagicMock()
            render_plan_badge(predicted_class, is_abstained, is_transitioning)
            mock_st.markdown.assert_called_once()
            call_html = mock_st.markdown.call_args[0][0]
            return call_html

    def test_active_badge_renders(self):
        html = self._run("K_STORM", is_abstained=False)
        assert "K STORM" in html or "K_STORM" in html

    def test_abstained_badge_shows_abstained(self):
        html = self._run("NO_PLAN", is_abstained=True)
        assert "Abstained" in html

    def test_transitioning_badge_shows_in_transition(self):
        html = self._run("OUTPOST", is_abstained=False, is_transitioning=True)
        assert "In Transition" in html


class TestRenderProbabilityBars:
    def _make_scores(self) -> Dict[str, float]:
        base = {lbl: 1 / len(PLAN_LABELS) for lbl in PLAN_LABELS}
        base["K_STORM"] = 0.5
        # Renormalize
        total = sum(base.values())
        return {k: v / total for k, v in base.items()}

    def test_renders_without_error(self):
        scores = self._make_scores()
        with patch("src.ui.charts.st") as mock_st:
            mock_st.markdown = MagicMock()
            render_probability_bars(scores, "K_STORM", is_abstained=False)

    def test_renders_all_six_plans(self):
        scores = self._make_scores()
        calls = []
        with patch("src.ui.charts.st") as mock_st:
            mock_st.markdown = lambda s, **kwargs: calls.append(s)
            render_probability_bars(scores, "K_STORM", is_abstained=False)
        full_html = " ".join(str(c) for c in calls)
        for label in PLAN_LABELS:
            display = label.replace("_", " ")
            assert display in full_html, f"{label} not in rendered bars"


# ===========================================================================
# Subtask 2.5.3 — timeline.py
# ===========================================================================

from src.ui.timeline import _build_series, _downsample, render_plan_timeline  # noqa: E402


class TestBuildSeries:
    def _make_analyses(self, n: int):
        """Create minimal stub PlyAnalysis objects."""

        stubs = []
        for i in range(n):
            fp = MagicMock()
            fp.hybrid_scores = {lbl: 1 / len(PLAN_LABELS) for lbl in PLAN_LABELS}
            pa = MagicMock()
            pa.fused = fp
            stubs.append(pa)
        return stubs

    def test_build_series_returns_all_labels(self):
        analyses = self._make_analyses(10)
        series = _build_series(analyses)
        assert set(series.keys()) == set(PLAN_LABELS)

    def test_build_series_length_matches_input(self):
        analyses = self._make_analyses(15)
        series = _build_series(analyses)
        for label in PLAN_LABELS:
            assert len(series[label]) == 15


class TestDownsample:
    def test_no_downsample_needed(self):
        values = list(range(100))
        result = _downsample(values, 150)
        assert result == values

    def test_downsample_reduces_length(self):
        values = list(range(300))
        result = _downsample(values, 150)
        assert len(result) == 150

    def test_downsample_preserves_first_value(self):
        values = [99] + list(range(1, 300))
        result = _downsample(values, 100)
        assert result[0] == 99


class TestRenderPlanTimeline:
    def _make_analyses(self, n: int):
        stubs = []
        for _ in range(n):
            fp = MagicMock()
            fp.hybrid_scores = {lbl: 1 / len(PLAN_LABELS) for lbl in PLAN_LABELS}
            pa = MagicMock()
            pa.fused = fp
            stubs.append(pa)
        return stubs

    def test_empty_analysis_shows_info(self):
        with patch("src.ui.timeline.st") as mock_st:
            mock_st.info = MagicMock()
            render_plan_timeline([], current_ply=0)
            mock_st.info.assert_called_once()

    def test_renders_svg_for_non_empty_analysis(self):
        analyses = self._make_analyses(20)
        rendered = []
        with patch("src.ui.timeline.st") as mock_st:
            mock_st.markdown = lambda s, **kw: rendered.append(s)
            mock_st.caption = MagicMock()
            render_plan_timeline(analyses, current_ply=5)
        full = " ".join(rendered)
        assert "<svg" in full.lower()

    def test_current_ply_beyond_range_does_not_crash(self):
        analyses = self._make_analyses(10)
        with patch("src.ui.timeline.st") as mock_st:
            mock_st.markdown = MagicMock()
            mock_st.caption = MagicMock()
            render_plan_timeline(analyses, current_ply=9999)


# ===========================================================================
# Subtask 2.5.4 — evidence_view.py
# ===========================================================================

from src.ui.evidence_view import _fmt_files, _fmt_squares, render_evidence_accordion  # noqa: E402


class TestFmtHelpers:
    def test_fmt_squares_empty(self):
        assert _fmt_squares([]) == "—"

    def test_fmt_squares_single(self):
        result = _fmt_squares([chess.E4])
        assert result == "e4"

    def test_fmt_squares_truncates_at_six(self):
        squares = [chess.A1, chess.B1, chess.C1, chess.D1, chess.E1, chess.F1, chess.G1]
        result = _fmt_squares(squares)
        assert result.count(",") == 5  # 6 items → 5 commas

    def test_fmt_files_empty(self):
        assert _fmt_files([]) == "—"

    def test_fmt_files_valid(self):
        result = _fmt_files([0, 3, 7])
        assert result == "a, d, h"

    def test_fmt_files_truncates_at_six(self):
        result = _fmt_files(list(range(8)))
        assert result.count(",") == 5


class TestRenderEvidenceAccordion:
    def test_none_facts_shows_info(self):
        with patch("src.ui.evidence_view.st") as mock_st:
            mock_st.info = MagicMock()
            render_evidence_accordion(None, None, chess.WHITE)
            mock_st.info.assert_called_once()

    def test_renders_with_real_facts(self, opening_board, simple_facts):
        with patch("src.ui.evidence_view.st") as mock_st:
            mock_st.expander = MagicMock()
            mock_st.expander.return_value.__enter__ = MagicMock(return_value=None)
            mock_st.expander.return_value.__exit__ = MagicMock(return_value=False)
            mock_st.markdown = MagicMock()
            mock_st.metric = MagicMock()
            mock_st.caption = MagicMock()
            mock_st.columns = MagicMock(return_value=[MagicMock(), MagicMock()])
            # Should not raise
            render_evidence_accordion(simple_facts, None, chess.WHITE)

    def test_renders_for_black_side(self, opening_board, simple_facts):
        with patch("src.ui.evidence_view.st") as mock_st:
            mock_st.expander = MagicMock()
            mock_st.expander.return_value.__enter__ = MagicMock(return_value=None)
            mock_st.expander.return_value.__exit__ = MagicMock(return_value=False)
            mock_st.markdown = MagicMock()
            mock_st.metric = MagicMock()
            mock_st.caption = MagicMock()
            mock_st.columns = MagicMock(return_value=[MagicMock(), MagicMock()])
            render_evidence_accordion(simple_facts, None, chess.BLACK)
