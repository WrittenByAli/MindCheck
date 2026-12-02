"""Game-analysis backend: Stockfish wrapper, game review and move explanations.

Pure Python (no Streamlit).  Three modules:

* :mod:`src.analysis.engine` — long-lived Stockfish wrapper returning
  :class:`PositionEval` objects (White's point of view), with an explicit
  *unavailable* state when no binary is present.
* :mod:`src.analysis.review` — win%, per-move accuracy, move classification and
  per-player game accuracy (Lichess algorithm).
* :mod:`src.analysis.move_explainer` — deterministic, template-based move
  explanations built only from verified board facts.
"""

from src.analysis.engine import (
    ENGINE_UNAVAILABLE_MESSAGE,
    ChessEngine,
    EngineLine,
    PositionEval,
    engine_available,
    find_engine_binary,
)
from src.analysis.move_explainer import MoveExplanation, explain_move
from src.analysis.review import (
    GameReview,
    MoveReview,
    PlayerSummary,
    classify_move,
    game_accuracy,
    move_accuracy,
    review_game,
    review_pgn_game,
    win_percent,
)

__all__ = [
    "ENGINE_UNAVAILABLE_MESSAGE",
    "ChessEngine",
    "EngineLine",
    "PositionEval",
    "engine_available",
    "find_engine_binary",
    "MoveExplanation",
    "explain_move",
    "GameReview",
    "MoveReview",
    "PlayerSummary",
    "classify_move",
    "game_accuracy",
    "move_accuracy",
    "review_game",
    "review_pgn_game",
    "win_percent",
]
