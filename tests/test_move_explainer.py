"""Tests for src.analysis.move_explainer on hand-built positions.

Each position is constructed so the tactical / positional fact is real and
verifiable; the tests also check that facts are *not* reported when absent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import chess
import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.analysis.engine import PositionEval  # noqa: E402
from src.analysis.move_explainer import (  # noqa: E402
    CLASS_TIPS,
    THEME_TIPS,
    MoveExplanation,
    explain_move,
)


def _explain(fen: str, uci: str, **kwargs) -> MoveExplanation:
    return explain_move(chess.Board(fen), chess.Move.from_uci(uci), **kwargs)


def _text(expl: MoveExplanation) -> str:
    return " ".join([expl.headline] + expl.facts)


class TestBasics:
    def test_simple_move_and_development(self) -> None:
        expl = _explain(chess.STARTING_FEN, "g1f3")
        assert expl.facts[0] == "White's knight moves from g1 to f3."
        assert "development" in expl.themes
        assert "center_control" in expl.themes  # Nf3 newly attacks d4 and e5
        assert expl.headline.startswith("Nf3: ")

    def test_center_pawn(self) -> None:
        expl = _explain(chess.STARTING_FEN, "e2e4")
        assert "center_control" in expl.themes
        assert "occupies the centre square e4" in _text(expl)
        assert "king_safety" not in expl.themes  # king still on e1: no shield claim

    def test_capture_names_victim(self) -> None:
        fen = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
        expl = _explain(fen, "e4d5")
        assert "captures the black pawn on d5" in _text(expl)
        assert "capture" in expl.themes

    def test_castling(self) -> None:
        expl = _explain("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1")
        assert {"castling", "king_safety"} <= set(expl.themes)
        assert "White castles kingside: king e1-g1, rook h1-f1." in expl.facts
        assert expl.tip == THEME_TIPS["castling"]

    def test_loses_castling_rights(self) -> None:
        expl = _explain("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1f1")
        text = _text(expl)
        assert "White can no longer castle kingside." in text
        assert "White can no longer castle queenside." in text

    def test_promotion(self) -> None:
        expl = _explain("8/P7/8/8/8/8/8/k6K w - - 0 1", "a7a8q")
        assert "promotion" in expl.themes
        assert "The pawn promotes to a queen on a8." in expl.facts
        under = _explain("8/P7/8/8/8/8/8/k6K w - - 0 1", "a7a8n")
        assert "under-promotion" in _text(under)

    def test_en_passant(self) -> None:
        expl = _explain("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6")
        assert {"capture", "en_passant"} <= set(expl.themes)
        assert "captures the black pawn on d5 en passant, landing on d6" in _text(expl)

    def test_illegal_move_raises(self) -> None:
        with pytest.raises(ValueError):
            _explain(chess.STARTING_FEN, "e2e5")


class TestChecks:
    def test_checkmate(self) -> None:
        expl = _explain("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "a1a8")
        assert "checkmate" in expl.themes
        assert "checkmate" in expl.headline
        assert "fork" not in expl.themes

    def test_stalemate(self) -> None:
        expl = _explain("k7/8/8/8/8/8/8/1Q5K w - - 0 1", "b1b6")
        assert "stalemate" in expl.themes
        assert expl.tip == THEME_TIPS["stalemate"]

    def test_discovered_check(self) -> None:
        expl = _explain("4k3/8/8/8/8/8/4N3/4R1K1 w - - 0 1", "e2c3")
        assert "Discovered check" in _text(expl)
        assert {"check", "discovered_attack"} <= set(expl.themes)

    def test_double_check(self) -> None:
        expl = _explain("4k3/8/8/8/4N3/8/8/4R1K1 w - - 0 1", "e4d6")
        assert "Double check from" in _text(expl)

    def test_plain_check(self) -> None:
        expl = _explain("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", "a1a8")
        assert "The rook on a8 gives check." in expl.facts


class TestTactics:
    def test_knight_fork(self) -> None:
        expl = _explain("r3k3/8/8/1N6/8/8/8/4K3 w - - 0 1", "b5c7")
        assert "fork" in expl.themes
        assert "forks the black king on e8 and the black rook on a8" in expl.headline
        assert expl.tip == THEME_TIPS["fork"]

    def test_no_fork_on_defended_cheap_targets(self) -> None:
        # Knight on c7 checks the king but the other targets are pawns: not a fork.
        expl = _explain("4k3/8/p3p3/1N6/8/8/8/4K3 w - - 0 1", "b5c7")
        assert "fork" not in expl.themes

    def test_pin(self) -> None:
        expl = _explain("4k3/8/2n5/8/8/8/8/4KB2 w - - 0 1", "f1b5")
        assert "pin" in expl.themes
        assert "pins the black knight on c6 to the black king on e8" in _text(expl)

    def test_existing_pin_not_reclaimed(self) -> None:
        # Knight already pinned by the bishop on a4; a king move creates nothing new.
        expl = _explain("4k3/8/2n5/8/B7/8/8/4K3 w - - 0 1", "e1d2")
        assert "pin" not in expl.themes

    def test_discovered_attack(self) -> None:
        # Bishop b2 behind knight d4; Nd4-f5 uncovers an attack on the rook h8.
        expl = _explain("4k2r/8/8/8/3N4/8/1B6/4K3 w - - 0 1", "d4f5")
        assert "discovered_attack" in expl.themes
        assert "uncovers an attack by the bishop on b2 on the black rook on h8" in _text(expl)

    def test_threat_on_more_valuable_piece(self) -> None:
        expl = _explain("4k3/8/8/2q5/8/8/1P6/4K3 w - - 0 1", "b2b4")
        assert "threat" in expl.themes
        assert "now attacks the black queen on c5, which is worth more than the pawn" in _text(expl)

    def test_moved_piece_hanging(self) -> None:
        fen = "4k3/8/8/3p4/8/8/8/4KB2 w - - 0 1"
        expl = _explain(fen, "f1c4")
        assert "hanging_piece" in expl.themes
        assert "The bishop on c4 can be captured by the pawn on d5 (undefended)." in expl.facts
        blunder = _explain(fen, "f1c4", classification="blunder", win_loss=30.0)
        assert "hanging_piece" in blunder.themes and "sacrifice" not in blunder.themes
        assert blunder.tip == CLASS_TIPS["blunder"]

    def test_sacrifice_needs_engine_approval(self) -> None:
        fen = "4k3/8/8/3p4/8/8/8/4KB2 w - - 0 1"
        sac = _explain(fen, "f1c4", classification="best")
        assert "sacrifice" in sac.themes and "hanging_piece" not in sac.themes

    def test_defender_moves_away(self) -> None:
        expl = _explain("3rk3/8/8/8/3N4/8/8/3RK3 w - - 0 1", "d1a1")
        assert "hanging_piece" in expl.themes
        assert "the white knight on d4 can be captured by the rook on d8" in _text(expl)

    def test_even_trade_is_not_hanging(self) -> None:
        trade = _explain("4k3/1p6/2n5/1B6/8/8/8/4K3 w - - 0 1", "b5c6")
        assert "hanging_piece" not in trade.themes and "sacrifice" not in trade.themes


class TestPositional:
    def test_passed_pawn(self) -> None:
        expl = _explain("4k3/8/8/2p5/1P6/8/8/4K3 w - - 0 1", "b4c5")
        assert "passed_pawn" in expl.themes
        assert "The white pawn on c5 is now a passed pawn" in _text(expl)

    def test_advancing_existing_passer_not_new(self) -> None:
        expl = _explain("4k3/8/8/8/2P5/8/8/4K3 w - - 0 1", "c4c5")
        assert "passed_pawn" not in expl.themes

    def test_doubled_pawns(self) -> None:
        expl = _explain("4k3/8/8/8/8/2p5/1PP5/4K3 w - - 0 1", "b2c3")
        assert "pawn_structure" in expl.themes
        assert "White now has doubled pawns on the c-file." in expl.facts

    def test_isolated_pawn(self) -> None:
        # exd5 removes the e-pawn, so f2 (and the new d5 pawn) lose their neighbours.
        iso = _explain("4k3/8/8/3p4/4P3/8/5P2/4K3 w - - 0 1", "e4d5")
        assert "The white pawn on f2 is now isolated" in _text(iso)

    def test_open_file_rook(self) -> None:
        expl = _explain("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", "a1d1")
        assert "open_file" in expl.themes
        assert "The rook moves onto the open d-file." in expl.facts

    def test_pawn_capture_opens_file_for_rook(self) -> None:
        # c4xd5 removes White's last c-pawn: c-file becomes half-open for the rook on c1.
        expl = _explain("4k3/8/8/3p4/2P5/8/8/2R1K3 w - - 0 1", "c4d5")
        assert "This opens the c-file for the rook on c1." in expl.facts

    def test_outpost(self) -> None:
        expl = _explain("4k3/8/8/8/4P3/2N5/8/4K3 w - - 0 1", "c3d5")
        assert "outpost" in expl.themes
        assert "an outpost" in _text(expl)

    def test_king_shield_pawn_advance(self) -> None:
        expl = _explain("4k3/8/8/8/8/8/5PPP/6K1 w - - 0 1", "g2g4")
        assert "king_safety" in expl.themes
        assert "(was 3)" in _text(expl)


class TestEngineSentence:
    def test_preferred_move_sentence(self) -> None:
        before = PositionEval(cp=40, mate=None, best_move_uci="g1f3", best_move_san="Nf3")
        after = PositionEval(cp=-120, mate=None, best_move_uci="d7d5", best_move_san="d5")
        expl = _explain(
            chess.STARTING_FEN,
            "f2f3",
            eval_before=before,
            eval_after=after,
            classification="mistake",
            win_loss=15.0,
        )
        assert expl.engine_note is not None
        assert "Stockfish preferred Nf3 (+0.40); after f3 the evaluation is -1.20." in (
            expl.engine_note
        )
        assert "Classified as a mistake" in expl.engine_note
        assert expl.headline.startswith("f3 (mistake): ")
        assert expl.tip == CLASS_TIPS["mistake"]

    def test_top_choice_sentence(self) -> None:
        before = PositionEval(cp=30, mate=None, best_move_uci="e2e4", best_move_san="e4")
        after = PositionEval(cp=30, mate=None, best_move_uci="e7e5", best_move_san="e5")
        expl = _explain(chess.STARTING_FEN, "e2e4", eval_before=before, eval_after=after)
        assert expl.engine_note and expl.engine_note.startswith("This is Stockfish's top choice")

    def test_no_engine_no_sentence(self) -> None:
        expl = _explain(chess.STARTING_FEN, "e2e4")
        assert expl.engine_note is None
        assert not any("Stockfish" in f for f in expl.facts)

    def test_no_intent_language(self) -> None:
        fens = [
            ("r3k3/8/8/1N6/8/8/8/4K3 w - - 0 1", "b5c7"),
            ("4k3/8/2n5/8/8/8/8/4KB2 w - - 0 1", "f1b5"),
            (chess.STARTING_FEN, "e2e4"),
        ]
        for fen, uci in fens:
            text = _text(_explain(fen, uci)).lower()
            for word in ("wants", "intends", "plans to", "tries to", "hopes"):
                assert word not in text
