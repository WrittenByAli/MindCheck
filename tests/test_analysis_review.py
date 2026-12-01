"""Tests for src.analysis.engine and src.analysis.review.

Formula / classification / accuracy tests use synthetic evaluations and a fake
engine, so they run anywhere.  Tests marked ``needs_stockfish`` skip when no
Stockfish binary is installed (CI has none).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import List, Optional, Sequence
from unittest.mock import MagicMock

import chess
import chess.engine
import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.analysis.engine import ChessEngine, PositionEval, engine_available  # noqa: E402
from src.analysis.review import (  # noqa: E402
    classify_move,
    game_accuracy,
    move_accuracy,
    review_game,
    win_percent,
    win_percent_for,
)

needs_stockfish = pytest.mark.skipif(not engine_available(), reason="Stockfish not installed")

# Scholar's mate: 1.e4 e5 2.Qh5 Nc6 3.Bc4 Nf6 4.Qxf7#
SCHOLAR = ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"]


def _moves(ucis: Sequence[str]) -> List[chess.Move]:
    return [chess.Move.from_uci(u) for u in ucis]


def _ev(
    cp: Optional[int] = None, mate: Optional[int] = None, best: Optional[str] = None
) -> PositionEval:
    return PositionEval(cp=cp, mate=mate, best_move_uci=best, best_move_san=best, depth=10)


class FakeEngine:
    """Minimal EvalProvider returning canned evaluations."""

    def __init__(self, evals: List[Optional[PositionEval]], available: bool = True) -> None:
        self._evals = evals
        self._available = available
        self.unavailable_reason: Optional[str] = None if available else "fake: offline"
        self.calls = 0

    @property
    def available(self) -> bool:
        return self._available

    def analyse_game(self, boards, depth=None, time=None, multipv=1, progress=None):
        self.calls += 1
        assert len(boards) == len(self._evals)
        return list(self._evals)


def _scholar_evals() -> List[Optional[PositionEval]]:
    # Evaluations of: start, after e4, e5, Qh5, Nc6, Bc4, Nf6 (mate-in-1 for White), final.
    return [
        _ev(30, best="e2e4"),
        _ev(30, best="e7e5"),
        _ev(30, best="g1f3"),
        _ev(0, best="b8c6"),
        _ev(10, best="f1c4"),
        _ev(20, best="d8e7"),  # Black must cover f7; Nf6 is the blunder
        _ev(mate=1, best="h5f7"),
        PositionEval(cp=None, mate=0, terminal="checkmate", winner=chess.WHITE),
    ]


# ── Formulas ──────────────────────────────────────────────────────────────────


class TestWinPercent:
    def test_known_values(self) -> None:
        assert win_percent(0) == pytest.approx(50.0)
        assert win_percent(100) == pytest.approx(59.10259, abs=1e-4)
        assert win_percent(-100) == pytest.approx(40.89741, abs=1e-4)
        assert win_percent(300) == pytest.approx(75.11255, abs=1e-4)

    def test_symmetry_and_clamp(self) -> None:
        for cp in (17, 250, 900):
            assert win_percent(cp) + win_percent(-cp) == pytest.approx(100.0)
        assert win_percent(5000) == pytest.approx(win_percent(1000))
        assert win_percent(1000) == pytest.approx(97.54474, abs=1e-4)

    def test_eval_perspective_and_mate(self) -> None:
        ev = _ev(100)
        assert win_percent_for(ev, chess.WHITE) == pytest.approx(59.10259, abs=1e-4)
        assert win_percent_for(ev, chess.BLACK) == pytest.approx(40.89741, abs=1e-4)
        mate_black = _ev(mate=-3)
        assert win_percent_for(mate_black, chess.BLACK) == 100.0
        assert win_percent_for(mate_black, chess.WHITE) == 0.0
        # Lichess mode: mate -> 1000 cp
        assert win_percent_for(mate_black, chess.BLACK, mate_is_certain=False) == pytest.approx(
            win_percent(1000)
        )
        mated = PositionEval(cp=None, mate=0, terminal="checkmate", winner=chess.BLACK)
        assert win_percent_for(mated, chess.BLACK) == 100.0


class TestMoveAccuracy:
    def test_known_values(self) -> None:
        assert move_accuracy(50, 50) == 100.0
        assert move_accuracy(40, 60) == 100.0  # improving never penalised
        assert move_accuracy(60, 50) == pytest.approx(64.57983, abs=1e-4)
        assert move_accuracy(80, 40) == pytest.approx(15.90900, abs=1e-4)
        assert move_accuracy(100, 0) == 0.0

    def test_matches_documented_formula(self) -> None:
        diff = 7.5
        expected = 103.1668 * math.exp(-0.04354 * diff) - 3.1669 + 1
        assert move_accuracy(57.5, 50) == pytest.approx(expected, abs=0.02)


class TestClassification:
    @pytest.mark.parametrize(
        "loss,expected",
        [
            (0.0, "excellent"),
            (1.99, "excellent"),
            (2.0, "good"),
            (4.99, "good"),
            (5.0, "inaccuracy"),
            (9.99, "inaccuracy"),
            (10.0, "mistake"),
            (19.99, "mistake"),
            (20.0, "blunder"),
            (80.0, "blunder"),
        ],
    )
    def test_thresholds(self, loss: float, expected: str) -> None:
        assert classify_move(loss, played_best=False) == expected

    def test_best_overrides(self) -> None:
        assert classify_move(3.0, played_best=True) == "best"


class TestGameAccuracy:
    def test_perfect_game(self) -> None:
        acc = game_accuracy([50.0] * 21)
        assert acc[chess.WHITE] == pytest.approx(100.0)
        assert acc[chess.BLACK] == pytest.approx(100.0)

    def test_hand_computed_weights(self) -> None:
        # n=4 moves -> window 2; windows [50,40],[40,40],[40,40],[40,40]
        wins = [50.0, 40.0, 40.0, 40.0, 40.0]
        a = move_accuracy(50, 40)
        w0 = 5.0  # pstdev([50, 40])
        w2 = 0.5  # pstdev([40, 40]) = 0 -> clamped to 0.5
        weighted = (a * w0 + 100.0 * w2) / (w0 + w2)
        harmonic = 2 / (1 / a + 1 / 100.0)
        acc = game_accuracy(wins)
        assert acc[chess.WHITE] == pytest.approx((weighted + harmonic) / 2)
        assert acc[chess.BLACK] == pytest.approx(100.0)

    def test_black_starts(self) -> None:
        acc = game_accuracy([50.0, 60.0], start_color=chess.BLACK)  # Black lost 10%
        assert acc[chess.BLACK] == pytest.approx(move_accuracy(50, 40))
        assert acc[chess.WHITE] is None

    def test_empty(self) -> None:
        assert game_accuracy([50.0]) == {chess.WHITE: None, chess.BLACK: None}


# ── Review on synthetic evaluations ──────────────────────────────────────────


class TestReviewGame:
    def test_scholars_mate_with_fake_engine(self) -> None:
        fake = FakeEngine(_scholar_evals())
        review = review_game(chess.Board(), _moves(SCHOLAR), engine=fake)
        assert fake.calls == 1
        assert [m.san for m in review.moves] == ["e4", "e5", "Qh5", "Nc6", "Bc4", "Nf6", "Qxf7#"]
        cls = [m.classification for m in review.moves]
        assert cls[0] == "best" and cls[1] == "best"
        assert cls[2] == "good"  # Qh5 instead of Nf3: 30 -> 0 cp (~3.3% loss)
        assert cls[5] == "blunder"  # Nf6 allows mate in 1
        assert cls[6] == "best"  # delivering mate
        assert review.moves[5].win_loss == pytest.approx(win_percent(-20), abs=1e-6)
        assert review.moves[5].best_move_san == "d8e7"
        assert review.white.counts["best"] == 3
        assert review.black.counts["blunder"] == 1
        assert review.white.accuracy is not None and review.black.accuracy is not None
        assert review.white.accuracy > review.black.accuracy
        assert review.black.acpl is not None and review.black.acpl > 0
        assert review.engine_used and review.unavailable_reason is None
        assert all(m.explanation is not None for m in review.moves)
        assert "checkmate" in review.moves[6].explanation.themes

    def test_missed_mate_flag(self) -> None:
        # 1.e4 e5 2.Qh5 Nc6 3.Bc4 Nf6 and instead of Qxf7# White plays Qe2.
        moves = _moves(SCHOLAR[:6] + ["h5e2"])
        evals = _scholar_evals()[:7] + [_ev(-20, best="f8c5")]
        review = review_game(chess.Board(), moves, evals=evals)
        last = review.moves[-1]
        assert last.missed_mate is True
        assert last.classification == "blunder"
        assert review.white.missed_mates == 1
        assert "missed_mate" in last.explanation.themes

    def test_mate_to_longer_mate_is_not_missed(self) -> None:
        board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
        moves = _moves(["a1a2"])
        evals = [_ev(mate=1, best="a1a8"), _ev(mate=4, best="g8f8")]
        review = review_game(board, moves, evals=evals)
        assert review.moves[0].missed_mate is False

    def test_engine_unavailable_gives_no_numbers(self) -> None:
        fake = FakeEngine([None] * 8, available=False)
        review = review_game(chess.Board(), _moves(SCHOLAR), engine=fake)
        assert fake.calls == 0
        assert all(m.classification is None and m.accuracy is None for m in review.moves)
        assert review.white.accuracy is None and review.black.accuracy is None
        assert review.unavailable_reason == "fake: offline"
        assert review.moves[0].explanation is not None  # explanations still work

    def test_no_engine_at_all(self) -> None:
        review = review_game(chess.Board(), _moves(SCHOLAR[:2]))
        assert review.unavailable_reason is not None
        assert not review.engine_used

    def test_partial_evals_skip_game_accuracy(self) -> None:
        evals = _scholar_evals()
        evals[3] = None
        review = review_game(chess.Board(), _moves(SCHOLAR), evals=evals)
        assert review.white.accuracy is None
        assert review.moves[2].classification is None  # eval after Qh5 missing
        assert review.moves[0].classification == "best"
        assert review.notes

    def test_wrong_eval_length_and_illegal_move(self) -> None:
        with pytest.raises(ValueError):
            review_game(chess.Board(), _moves(SCHOLAR[:2]), evals=[_ev(0)])
        with pytest.raises(ValueError):
            review_game(chess.Board(), _moves(["e2e5"]))


# ── Engine wrapper without Stockfish ─────────────────────────────────────────


class TestEngineUnavailable:
    def test_missing_binary(self) -> None:
        eng = ChessEngine(binary_path="definitely/not/here/stockfish.exe")
        assert not eng.available
        assert eng.unavailable_reason and "not available" in eng.unavailable_reason
        assert eng.evaluate(chess.Board()) is None
        assert eng.analyse_game([chess.Board(), chess.Board()]) == [None, None]
        assert eng.choose_move(chess.Board()) is None
        eng.close()  # idempotent
        eng.close()

    def test_terminal_positions_need_no_engine(self) -> None:
        eng = ChessEngine(binary_path="missing.exe")
        mated = chess.Board("R5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1")
        ev = eng.evaluate(mated)
        assert ev is not None and ev.terminal == "checkmate" and ev.winner == chess.WHITE
        assert ev.format() == "1-0"
        stale = chess.Board("k7/8/1Q6/8/8/8/8/7K b - - 0 1")
        assert eng.evaluate(stale).cp == 0

    def test_engine_crash_marks_unavailable(self) -> None:
        eng = ChessEngine(binary_path="missing.exe")
        dead = MagicMock()
        dead.analyse.side_effect = chess.engine.EngineTerminatedError("boom")
        eng._engine = dead
        assert eng.available
        assert eng.evaluate(chess.Board(), depth=5) is None
        assert not eng.available
        assert "boom" in (eng.unavailable_reason or "")

    def test_info_conversion_white_pov(self) -> None:
        eng = ChessEngine(binary_path="missing.exe")
        board = chess.Board()
        board.push_san("e4")  # Black to move
        info = {
            "pv": [chess.Move.from_uci("e7e5"), chess.Move.from_uci("g1f3")],
            "score": chess.engine.PovScore(chess.engine.Cp(-35), chess.BLACK),
            "depth": 12,
        }
        fake = MagicMock()
        fake.analyse.return_value = [info]
        eng._engine = fake
        ev = eng.evaluate(board, depth=12)
        assert ev is not None
        assert ev.cp == 35  # converted to White's point of view
        assert ev.best_move_san == "e5" and ev.pv_san == ["e5", "Nf3"]
        assert ev.format() == "+0.35"
        eng._engine = None

    def test_cp_for_and_format(self) -> None:
        assert _ev(mate=-2).format() == "#-2"
        assert _ev(mate=3).cp_for(chess.BLACK) == -1000
        assert _ev(cp=2500).cp_for(chess.WHITE, cap=1000) == 1000
        assert _ev(cp=-40).cp_for(chess.BLACK) == 40


# ── Real Stockfish (skipped in CI) ───────────────────────────────────────────


@needs_stockfish
class TestRealStockfish:
    @pytest.fixture(scope="class")
    def engine(self):
        eng = ChessEngine()
        yield eng
        eng.close()

    def test_start_position_small_white_plus(self, engine: ChessEngine) -> None:
        ev = engine.evaluate(chess.Board(), depth=14)
        assert ev is not None and ev.mate is None
        assert -10 <= ev.cp <= 80
        assert ev.best_move_san in {"e4", "d4", "Nf3", "c4", "g3", "e3"}

    def test_mate_in_one(self, engine: ChessEngine) -> None:
        ev = engine.evaluate(chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"), depth=10)
        assert ev is not None and ev.mate == 1 and ev.best_move_san == "Ra8#"
        black = engine.evaluate(chess.Board("r5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1"), depth=10)
        assert black is not None and black.mate == -1  # Black mates: negative for White

    def test_multipv_and_game(self, engine: ChessEngine) -> None:
        ev = engine.evaluate(chess.Board(), depth=8, multipv=3)
        assert ev is not None and len(ev.lines) == 3
        boards = [chess.Board()]
        b = chess.Board()
        for mv in _moves(SCHOLAR):
            b.push(mv)
            boards.append(b.copy())
        evals = engine.analyse_game(boards, time=0.05)
        assert len(evals) == 8 and all(e is not None for e in evals)
        assert evals[-1].terminal == "checkmate"
        review = review_game(chess.Board(), _moves(SCHOLAR), evals=evals)
        assert review.moves[5].classification == "blunder"

    def test_choose_move_is_legal(self, engine: ChessEngine) -> None:
        board = chess.Board()
        for skill in (0, 10, 20):
            mv = engine.choose_move(board, skill_level=skill, time=0.05)
            assert mv is not None and board.is_legal(mv)
        mv = engine.choose_move(board, elo=1500, time=0.05)
        assert mv is not None and board.is_legal(mv)
