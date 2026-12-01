"""Weak labels must describe the player to move, identically for both colours."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import List, Optional

import chess
import chess.pgn
import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build_fresh_holdout as fh  # noqa: E402
import build_scaled_dataset as bsd  # noqa: E402

from src.data.tensor_encoder import ChessTensorEncoder  # noqa: E402
from src.data.weak_labeler import PLAN_ORDER, RetrospectiveWeakLabeler  # noqa: E402
from src.data.window_extractor import extract_windows  # noqa: E402
from src.rules.fact_extractor import ChessFactExtractor  # noqa: E402
from src.rules.rule_engine import SymbolicRuleEngine  # noqa: E402
from src.tracking.explanations import _bullets_chain_undermine  # noqa: E402

ENGINE = SymbolicRuleEngine()
# White has a knight on the d5 outpost; Black has no plan of its own.
_OUTPOST_FEN = "r5k1/8/3p4/3N4/4P3/8/8/R5K1 w - - 0 1"
_OUTPOST_MOVES = ["a1b1", "a8b8", "b1a1", "b8a8"] * 3


def make_game(moves: List[str], start: Optional[chess.Board] = None) -> chess.pgn.Game:
    board = (start or chess.Board()).copy(stack=False)
    game = chess.pgn.Game()
    if board.fen() != chess.STARTING_FEN:
        game.setup(board)
    node: chess.pgn.GameNode = game
    for uci in moves:
        move = chess.Move.from_uci(uci)
        assert move in board.legal_moves, f"{uci} in {board.fen()}"
        board.push(move)
        node = node.add_main_variation(move)
    return game


def colour_swapped(game: chess.pgn.Game) -> chess.pgn.Game:
    """The same game with colours exchanged and the board flipped top to bottom."""
    moves = [
        chess.Move(
            chess.square_mirror(m.from_square), chess.square_mirror(m.to_square), m.promotion
        ).uci()
        for m in game.mainline_moves()
    ]
    return make_game(moves, game.board().mirror())


def random_moves(seed: int, plies: int = 70) -> List[str]:
    """Legal random moves that favour pawn moves, so pawn plans and chains occur."""
    rng = random.Random(seed)
    board = chess.Board()
    out: List[str] = []
    for _ in range(plies):
        if board.is_game_over():
            break
        legal = sorted(board.legal_moves, key=str)
        pawns = [m for m in legal if board.piece_type_at(m.from_square) == chess.PAWN]
        move = rng.choice(pawns if pawns and rng.random() < 0.45 else legal)
        board.push(move)
        out.append(move.uci())
    return out


def labels(game: chess.pgn.Game, start_ply: int = 4):
    return RetrospectiveWeakLabeler(start_ply=start_ply).label_game(game, game_id="g")


# --------------------------------------------------------------------------- #
# Player-to-move labels                                                        #
# --------------------------------------------------------------------------- #
def test_white_to_move_gets_whites_plan_and_black_does_not_inherit_it() -> None:
    records = labels(make_game(_OUTPOST_MOVES, chess.Board(_OUTPOST_FEN)))
    white = {r.label_class for r in records if r.turn == "white"}
    black = {r.label_class for r in records if r.turn == "black"}
    assert white == {"OUTPOST"}
    assert black == {"NO_PLAN"}  # only the opponent has a plan


def test_black_to_move_gets_blacks_plan() -> None:
    game = colour_swapped(make_game(_OUTPOST_MOVES, chess.Board(_OUTPOST_FEN)))
    records = labels(game)
    assert {r.label_class for r in records if r.turn == "black"} == {"OUTPOST"}
    assert {r.label_class for r in records if r.turn == "white"} == {"NO_PLAN"}


class _OnePlanEach:
    """White always scores OUTPOST and Black always scores Q_EXP."""

    threshold = 0.5
    ambiguity_margin = 0.15

    def scores_by_color(self, history):
        zero = {p: 0.0 for p in PLAN_ORDER}
        return {
            chess.WHITE: {**zero, "OUTPOST": 1.0},
            chess.BLACK: {**zero, "Q_EXP": 1.0},
        }


def test_one_colour_is_held_for_the_whole_lookahead() -> None:
    # Switching colour with the turn inside the look-ahead would average the two
    # plans into a tie instead of giving each player their own.
    labeler = RetrospectiveWeakLabeler(engine=_OnePlanEach(), start_ply=4)
    records = labeler.label_game(make_game(random_moves(1, 30)), game_id="g")
    assert records
    for r in records:
        assert r.label_class == ("OUTPOST" if r.turn == "white" else "Q_EXP")
        assert r.weak_confidence == 1.0 and r.label_status == "plan"


class _TieForWhite(_OnePlanEach):
    def scores_by_color(self, history):
        zero = {p: 0.0 for p in PLAN_ORDER}
        return {
            chess.WHITE: {**zero, "OUTPOST": 0.8, "ROOK_FILE": 0.8},
            chess.BLACK: {**zero, "OUTPOST": 0.2},
        }


def test_no_plan_separates_ties_from_quiet_positions() -> None:
    labeler = RetrospectiveWeakLabeler(engine=_TieForWhite(), start_ply=4)
    records = labeler.label_game(make_game(random_moves(2, 30)), game_id="g")
    for r in records:
        assert r.label_class == "NO_PLAN"
        assert r.label_status == ("tie" if r.turn == "white" else "quiet")


@pytest.mark.parametrize("seed", range(20))
def test_colour_swapped_games_get_identical_labels(seed: int) -> None:
    game = make_game(random_moves(seed))
    original = labels(game, start_ply=12)
    swapped = labels(colour_swapped(game), start_ply=12)
    key = lambda r: (r.ply_index, r.label_class, r.label_status, r.weak_confidence)  # noqa: E731
    assert [key(r) for r in original] == [key(r) for r in swapped]
    assert all(a.turn != b.turn for a, b in zip(original, swapped))


@pytest.mark.parametrize("seed", range(10))
def test_rules_and_tensors_are_colour_symmetric(seed: int) -> None:
    boards = [w.board_history for w in extract_windows(make_game(random_moves(seed)), "g")]
    encoder = ChessTensorEncoder()
    for history in boards:
        mirrored = [b.mirror() for b in history]
        ours = ENGINE.scores_by_color(history)
        theirs = ENGINE.scores_by_color(mirrored)
        for colour in (chess.WHITE, chess.BLACK):
            assert ours[colour] == theirs[not colour]
            assert np.array_equal(
                encoder.encode_window(history, colour)[0],
                encoder.encode_window(mirrored, not colour)[0],
            )


def test_scores_by_color_matches_the_per_side_api() -> None:
    history = [w.board_history for w in extract_windows(make_game(random_moves(3)), "g")][-1]
    both = ENGINE.scores_by_color(history)
    for colour in (chess.WHITE, chess.BLACK):
        side = ENGINE.evaluate_for_side(history, colour)
        assert both[colour] == {p: round(v[0], 4) for p, v in side.items()}


def test_future_moves_change_labels_only_never_the_model_input() -> None:
    shared = random_moves(5, 24)
    board = chess.Board()
    for uci in shared:
        board.push_uci(uci)
    futures = []
    for pick in (0, -1):
        after, tail = board.copy(), []
        for _ in range(8):
            move = sorted(after.legal_moves, key=str)[pick]
            after.push(move)
            tail.append(move.uci())
        futures.append(make_game(shared + tail))
    assert str(futures[0]) != str(futures[1])
    encoder = ChessTensorEncoder()
    inputs = [
        {w.ply_index: encoder.encode_position_window(w)[0] for w in extract_windows(g, "g")}
        for g in futures
    ]
    for ply in range(12, len(shared) + 1):
        assert np.array_equal(inputs[0][ply], inputs[1][ply])


# --------------------------------------------------------------------------- #
# Pawn chains with two bases or two apexes                                     #
# --------------------------------------------------------------------------- #
def _lever(start: str, move: str):
    board = chess.Board(start)
    history = [board.copy(stack=False)]
    board.push_uci(move)
    history.append(board.copy(stack=False))
    return history


@pytest.mark.parametrize(
    "start, move, score, square",
    [
        # Chain c3-d4-e3: two bases.
        ("4k3/8/8/1p6/3P4/2P1P3/8/4K3 b - - 0 1", "b5b4", 1.0, "base on c3"),
        ("4k3/8/8/5p2/3P4/2P1P3/8/4K3 b - - 0 1", "f5f4", 1.0, "base on e3"),
        # Chain d3-c4/e4: two apexes.
        ("4k3/8/1p6/8/2P1P3/3P4/8/4K3 b - - 0 1", "b6b5", 0.8, "apex on c4"),
        ("4k3/8/5p2/8/2P1P3/3P4/8/4K3 b - - 0 1", "f6f5", 0.8, "apex on e4"),
    ],
)
def test_every_base_and_apex_counts_for_both_colours(start, move, score, square) -> None:
    history = _lever(start, move)
    found, evidence = ENGINE.evaluate_for_side(history, chess.BLACK)["CHAIN_UNDERMINE"]
    assert found == score and square in evidence[0]
    mirrored = [b.mirror() for b in history]
    assert ENGINE.evaluate_for_side(mirrored, chess.WHITE)["CHAIN_UNDERMINE"][0] == score


@pytest.mark.parametrize(
    "fen, side, base, apex",
    [
        # Black chain c4<-d5<-e6: its base is e6 (the old explanation named c4).
        ("4k3/8/4p3/3p4/2p5/8/8/4K3 w - - 0 1", chess.WHITE, "e6", "c4"),
        ("4k3/8/8/4P3/3P4/2P5/8/4K3 b - - 0 1", chess.BLACK, "c3", "e5"),
    ],
)
def test_explanation_names_the_real_chain_base(fen, side, base, apex) -> None:
    board = chess.Board(fen)
    facts = ChessFactExtractor().extract_facts(board)
    text = " ".join(_bullets_chain_undermine(board, side, facts, []))
    assert f"base is on {base}" in text
    assert f"base is on {apex}" not in text


# --------------------------------------------------------------------------- #
# Dataset and holdout plumbing                                                 #
# --------------------------------------------------------------------------- #
def _write_split(root: Path, statuses: List[str]) -> None:
    rows = [
        {
            "window_id": f"g{i}#12",
            "game_id": f"g{i}",
            "ply_index": 12,
            "turn": "white",
            "label_class": "NO_PLAN",
            "label_id": 5,
            "weak_confidence": 0.9,
            "label_status": status,
            "fen": chess.STARTING_FEN,
        }
        for i, status in enumerate(statuses)
    ]
    for split in ("train", "val"):
        with (root / f"{split}_records.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = bsd.csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        np.save(root / f"{split}_labels.npy", np.full(len(rows), 5, np.int64))
        np.save(root / f"{split}_tensors.npy", np.zeros((len(rows), 112, 8, 8), np.uint8))
        np.save(root / f"{split}_masks.npy", np.ones((len(rows), 8), np.uint8))


def test_ties_can_be_left_out_of_training_but_never_out_of_validation(tmp_path) -> None:
    _write_split(tmp_path, ["tie", "quiet", "quiet"])
    data = bsd.load_scaled_dataset(
        tmp_path, balance_train=False, splits=("train", "val"), exclude_train_status=("tie",)
    )
    assert len(data["train"]) == 2 and len(data["val"]) == 3


def test_status_filter_refuses_a_cache_without_statuses(tmp_path) -> None:
    _write_split(tmp_path, ["", ""])
    with pytest.raises(ValueError, match="label_status"):
        bsd.load_scaled_dataset(
            tmp_path, balance_train=False, splits=("train",), exclude_train_status=("tie",)
        )


def _used(root: Path, name: str, skipped: int, scanned: int, move_hash: str) -> Path:
    directory = root / name
    directory.mkdir()
    meta = {"raw_games_skipped": skipped, "raw_games_scanned_after_skip": scanned}
    (directory / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (directory / "games.csv").write_text(f"move_hash\n{move_hash}\n", encoding="utf-8")
    return directory


def test_third_holdout_excludes_every_earlier_one(tmp_path) -> None:
    exclude = tmp_path / "scaled"
    exclude.mkdir()
    (exclude / "games.csv").write_text("move_hash\ntrain\n", encoding="utf-8")
    first = _used(tmp_path, "holdout_full", 100, 20, "one")
    second = _used(tmp_path, "holdout2_full", 120, 30, "two")
    skip, excluded = fh._skip_and_excluded(exclude, {"games_scanned": 100}, [second, first])
    assert skip == 150 and excluded == {"train", "one", "two"}
    with pytest.raises(ValueError, match="every earlier holdout"):
        fh._skip_and_excluded(exclude, {"games_scanned": 100}, second)
    assert fh.unlisted_holdouts(tmp_path, [first]) == [second]
    assert fh.unlisted_holdouts(tmp_path, [first, second]) == []


def test_new_training_variants_change_one_thing_each() -> None:
    from final_training import VARIANTS

    base = VARIANTS["S1_stm_base"]
    changes = {
        "S2_stm_no_class_weights": {"weights"},
        "S3_stm_no_ties": {"drop_status"},
        "S4_stm_8ply": {"keep"},
        "S0_stm_1ply": {"keep"},
    }
    for name, expected in changes.items():
        other = VARIANTS[name]
        assert {k for k in set(base) | set(other) if base.get(k) != other.get(k)} == expected
