"""Tests for src/ui/components (interactive chessboard helpers and eval bar maths)."""

from __future__ import annotations

import json
import math

import chess
import chess.svg
import pytest

from src.ui.components.chessboard import (
    FRONTEND_DIR,
    build_board_args,
    legal_moves_uci,
    piece_svgs,
    resolve_move_value,
)
from src.ui.components.eval_bar import (
    GRAPH_CLAMP,
    eval_bar_html,
    eval_bar_state,
    eval_graph_html,
    eval_graph_points,
    eval_to_pawns,
    win_percent,
)

# ── Frontend packaging ───────────────────────────────────────────────────────


def test_frontend_index_exists_relative_to_module():
    index = FRONTEND_DIR / "index.html"
    assert index.is_file()
    text = index.read_text(encoding="utf-8")
    for token in (
        "streamlit:componentReady",
        "streamlit:setComponentValue",
        "streamlit:setFrameHeight",
        "streamlit:render",
        "isStreamlitMessage",
    ):
        assert token in text


def test_frontend_makes_no_network_requests():
    text = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    assert "http://" not in text and "https://" not in text
    assert "<script src" not in text and "<link" not in text


# ── Legal moves ──────────────────────────────────────────────────────────────


def test_legal_moves_start_position():
    moves = legal_moves_uci(chess.Board())
    assert len(moves) == 20
    assert "e2e4" in moves and "g1f3" in moves
    assert moves == sorted(moves)


def test_legal_moves_castling_encoding():
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    moves = legal_moves_uci(board)
    assert "e1g1" in moves and "e1c1" in moves
    assert "e1h1" not in moves  # standard chess: king-destination encoding


def test_legal_moves_promotion_encoding():
    board = chess.Board("8/4P3/8/8/8/8/k7/4K3 w - - 0 1")
    promos = [m for m in legal_moves_uci(board) if m.startswith("e7e8")]
    assert sorted(promos) == ["e7e8b", "e7e8n", "e7e8q", "e7e8r"]


def test_legal_moves_capture_promotion():
    board = chess.Board("3r4/4P3/8/8/8/8/k7/4K3 w - - 0 1")
    moves = legal_moves_uci(board)
    assert {"e7d8q", "e7d8n", "e7e8q"} <= set(moves)


# ── Argument building ────────────────────────────────────────────────────────


def test_build_args_basic_shape_and_json():
    args = build_board_args(chess.Board())
    json.dumps(args)  # must be JSON-serialisable for the component
    assert args["fen"] == chess.STARTING_FEN
    assert args["turn"] == "w"
    assert args["orientation"] == "white"
    assert args["interactive"] is True
    assert len(args["legalMoves"]) == 20
    assert args["lastMove"] is None
    assert args["check"] is None
    assert args["size"] == 480
    assert set(args["pieces"]) == set("PNBRQKpnbrqk")


def test_piece_svgs_are_python_chess_svgs():
    svgs = piece_svgs()
    assert svgs["N"] == chess.svg.piece(chess.Piece.from_symbol("N"))
    assert all(s.startswith("<svg") for s in svgs.values())


def test_build_args_last_move_defaults_to_stack():
    board = chess.Board()
    board.push_uci("e2e4")
    args = build_board_args(board)
    assert args["lastMove"] == ["e2", "e4"]
    assert args["turn"] == "b"
    assert build_board_args(board, last_move="g1f3")["lastMove"] == ["g1", "f3"]


def test_build_args_check_square():
    board = chess.Board()
    for uci in ("f2f3", "e7e5", "g2g4"):
        board.push_uci(uci)
    board.push_uci("d8h4")  # fool's mate: White king in check (and mated)
    args = build_board_args(board)
    assert args["check"] == "e1"
    assert args["legalMoves"] == [] and args["interactive"] is False  # game over


def test_build_args_check_not_mate():
    board = chess.Board("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1")
    args = build_board_args(board)
    assert args["check"] == "e1"
    assert args["interactive"] is True and "e1e2" in args["legalMoves"]


def test_build_args_non_interactive_sends_no_moves():
    args = build_board_args(chess.Board(), interactive=False, orientation="black")
    assert args["legalMoves"] == [] and args["interactive"] is False
    assert args["orientation"] == "black"


def test_build_args_highlights_and_arrows():
    args = build_board_args(
        chess.Board(),
        highlights={chess.E4: "#ff000080", "d5": "#00ff0080"},
        arrows=[
            chess.svg.Arrow(chess.E2, chess.E4),
            ("g1", "f3"),
            (chess.B1, chess.C3, "#123456"),
            {"from": "d2", "to": "d4", "color": "red"},
        ],
    )
    assert args["highlights"] == {"e4": "#ff000080", "d5": "#00ff0080"}
    assert args["arrows"][0] == {"from": "e2", "to": "e4", "color": "#15781B"}
    assert args["arrows"][1]["from"] == "g1" and args["arrows"][1]["to"] == "f3"
    assert args["arrows"][2]["color"] == "#123456"
    assert args["arrows"][3]["color"] == "#882020"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"orientation": "sideways"},
        {"size": 50},
        {"highlights": {"z9": "#fff"}},
        {"highlights": {64: "#fff"}},
        {"arrows": [("e2",)]},
    ],
)
def test_build_args_rejects_bad_input(kwargs):
    with pytest.raises((ValueError, TypeError)):
        build_board_args(chess.Board(), **kwargs)


# ── Move value validation / de-duplication ───────────────────────────────────


def _value(board: chess.Board, uci: str, nonce: str = "n1") -> dict:
    return {"uci": uci, "fen": board.fen(), "nonce": nonce}


def test_resolve_accepts_legal_fresh_move():
    board = chess.Board()
    assert resolve_move_value(_value(board, "e2e4"), board, None) == "e2e4"


def test_resolve_rejects_already_consumed_nonce():
    board = chess.Board()
    assert resolve_move_value(_value(board, "e2e4", "abc"), board, "abc") is None
    assert resolve_move_value(_value(board, "e2e4", "abd"), board, "abc") == "e2e4"


def test_resolve_rejects_stale_fen_after_move_applied():
    board = chess.Board()
    value = _value(board, "e2e4")
    board.push_uci("e2e4")
    # Streamlit re-delivers the old value on the next rerun: must be ignored.
    assert resolve_move_value(value, board, None) is None


def test_resolve_rejects_illegal_and_malformed():
    board = chess.Board()
    assert resolve_move_value(_value(board, "e2e5"), board, None) is None
    assert resolve_move_value(_value(board, "zz"), board, None) is None
    assert resolve_move_value(None, board, None) is None
    assert resolve_move_value("e2e4", board, None) is None
    assert resolve_move_value({"uci": "e2e4", "fen": board.fen()}, board, None) is None


def test_resolve_promotion_and_castling():
    board = chess.Board("8/4P3/8/8/8/8/k7/4K3 w - - 0 1")
    assert resolve_move_value(_value(board, "e7e8n"), board, None) == "e7e8n"
    assert resolve_move_value(_value(board, "e7e8"), board, None) is None  # no piece chosen
    castle = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    assert resolve_move_value(_value(castle, "e1g1"), castle, None) == "e1g1"


def test_resolve_numeric_nonce():
    board = chess.Board()
    value = {"uci": "g1f3", "fen": board.fen(), "nonce": 7}
    assert resolve_move_value(value, board, "7") is None
    assert resolve_move_value(value, board, "6") == "g1f3"


# ── Eval bar maths ───────────────────────────────────────────────────────────


def test_win_percent_matches_lichess_formula():
    assert win_percent(0) == pytest.approx(50.0)
    for cp in (-500, -100, 35, 300, 1000):
        expected = 50 + 50 * (2 / (1 + math.exp(-0.00368208 * cp)) - 1)
        assert win_percent(cp) == pytest.approx(expected)
    assert win_percent(100) == pytest.approx(100 - win_percent(-100))


def test_eval_bar_state_cp():
    share, label = eval_bar_state(130, None)
    assert label == "+1.3" and share == pytest.approx(61.74, abs=0.01)
    assert eval_bar_state(-40, None)[1] == "-0.4"
    assert eval_bar_state(0, None) == (50.0, "0.0")
    assert eval_bar_state(3, None)[1] == "0.0"


def test_eval_bar_state_mate():
    assert eval_bar_state(None, 4) == (100.0, "M4")
    assert eval_bar_state(None, -2) == (0.0, "-M2")
    assert eval_bar_state(500, 3) == (100.0, "M3")  # mate takes precedence
    assert eval_bar_state(None, 0) == (None, "#")


def test_eval_bar_state_none_is_neutral_no_number():
    share, label = eval_bar_state(None, None)
    assert share is None
    assert not any(ch.isdigit() for ch in label)


def test_eval_bar_html_orientation_and_none():
    white = eval_bar_html(200, None, orientation="white", height=400)
    black = eval_bar_html(200, None, orientation="black", height=400)
    assert "bottom:0;height:" in white and "top:0;height:" in black
    assert "+2.0" in white and "height:400px" in white
    none = eval_bar_html(None, None)
    assert "no engine" in none and "class='mc-white'" not in none
    with pytest.raises(ValueError):
        eval_bar_html(0, None, orientation="up")


# ── Eval graph ───────────────────────────────────────────────────────────────


def test_eval_graph_points_clamp_mate_and_gaps():
    pts = eval_graph_points(
        [(20, None), {"cp": 1500, "mate": None}, (None, -3), None, {"cp": -250}, (None, 2)]
    )
    assert pts == [0.2, GRAPH_CLAMP, -GRAPH_CLAMP, None, -2.5, GRAPH_CLAMP]
    assert eval_to_pawns((None, None)) is None
    assert eval_to_pawns((-2000, None)) == -GRAPH_CLAMP


def test_eval_graph_html_marker_and_empty():
    svg = eval_graph_html([(0, None), (50, None), None, (None, 1)], current_ply=1)
    assert svg.count("<svg") == 1 and "<circle" in svg
    assert "Ply 2: no eval" in svg
    assert "No evaluations yet" in eval_graph_html([], None)
    no_marker = eval_graph_html([(0, None)], current_ply=None)
    assert "<circle" not in no_marker


# ── Built-in evaluation bar (drawn inside the board component) ────────────────

from src.ui.components.chessboard import evaluation_state  # noqa: E402


def test_board_eval_bar_off_by_default():
    assert build_board_args(chess.Board())["evaluation"] is None


def test_board_eval_bar_uses_lichess_share_and_label():
    args = build_board_args(chess.Board(), show_eval=True, eval_cp=30)
    assert args["evaluation"]["label"] == "+0.3"
    assert 52.0 < args["evaluation"]["share"] < 53.5


def test_board_eval_bar_mate_scores():
    assert evaluation_state(chess.Board(), None, 3) == {"share": 100.0, "label": "M3"}
    assert evaluation_state(chess.Board(), 50, -2) == {"share": 0.0, "label": "-M2"}


def test_board_eval_bar_missing_engine_is_not_a_number():
    state = evaluation_state(chess.Board(), None, None)
    assert state == {"share": None, "label": "no engine"}
    assert evaluation_state(chess.Board(), None, None, "hidden")["label"] == "hidden"


def test_board_eval_bar_finished_games_show_the_result():
    mated_black = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert evaluation_state(mated_black, None, None) == {"share": 0.0, "label": "0-1"}
    white_mates = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    white_mates.push_san("Ra8#")
    assert evaluation_state(white_mates, None, None) == {"share": 100.0, "label": "1-0"}
    stalemate = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert evaluation_state(stalemate, None, None) == {"share": 50.0, "label": "½-½"}


def test_board_frontend_opts_out_of_browser_auto_dark():
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    assert '<meta name="color-scheme" content="dark">' in html
    assert '<meta name="darkreader-lock">' in html
    assert 'id="evalbar"' in html
