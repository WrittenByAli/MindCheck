"""Low-latency inference runner with Streamlit caching (Task 2.4, Subtask 2.4.4).

Pipeline per ply:
  board history (≤8) → ChessTensorEncoder → DeployableModel → HybridFusionEngine
      → TemporalPlanTracker → ChessFactExtractor → DeterministicExplanationGenerator

Model is loaded once with ``@st.cache_resource``; per-game encoding is cached
with ``@st.cache_data``.

Hard constraints (see CLAUDE.md / mindcheck-streamlit-qa skill):
- Neural predictions always come from a real forward pass through DeployableModel.
- If the checkpoint is missing or corrupt, the UI shows a clear error; the rule
  engine is NEVER silently substituted for the neural classifier.
- Rule scores are blended via HybridFusionEngine (alpha=0.70) ONLY when the
  neural model is loaded successfully.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chess
import chess.pgn
import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st  # noqa: E402

from src.data.tensor_encoder import ChessTensorEncoder  # noqa: E402
from src.models.inference import DeployableModel, load_deployable  # noqa: E402
from src.rules.fact_extractor import ChessFactExtractor  # noqa: E402
from src.rules.rule_engine import SymbolicRuleEngine  # noqa: E402
from src.tracking.explanations import (  # noqa: E402
    DeterministicExplanationGenerator,
    ExplanationCard,
)
from src.tracking.fusion import PLAN_LABELS, FusedPrediction, HybridFusionEngine  # noqa: E402
from src.tracking.state_tracker import PlayerPlanState, TemporalPlanTracker  # noqa: E402

__all__ = [
    "PlyAnalysis",
    "InferenceEngine",
    "get_inference_engine",
    "run_full_game_analysis",
]

_CHECKPOINT_PATH = _ROOT / "models" / "checkpoints" / "mindcheck_final.pt"
_ENCODER = ChessTensorEncoder()
_FACT_EXTRACTOR = ChessFactExtractor()
_RULE_ENGINE = SymbolicRuleEngine()
_EXPLAINER = DeterministicExplanationGenerator()


@dataclass
class PlyAnalysis:
    """Full analysis result for one ply."""

    ply: int
    board: chess.Board
    color: chess.Color

    # Neural output
    neural_probs: Dict[str, float]  # calibrated probabilities
    logits: List[float]  # raw logits from model

    # Rule output
    rule_scores: Dict[str, float]  # normalised symbolic scores

    # Fusion output
    fused: FusedPrediction

    # Temporal tracking
    white_state: PlayerPlanState
    black_state: PlayerPlanState

    # Explanation
    explanation: ExplanationCard

    # Diagnostic
    inference_ms: float
    model_available: bool
    error: str = ""


class InferenceEngine:
    """Wraps the full MindCheck inference pipeline.

    Instantiated once per session via :func:`get_inference_engine` and
    cached by ``@st.cache_resource``.
    """

    def __init__(self) -> None:
        self._model: Optional[DeployableModel] = None
        self._model_error: str = ""
        self._fusion = HybridFusionEngine(alpha=0.70, temperature=1.2)
        self._tracker = TemporalPlanTracker()
        self._load_model()

    # ------------------------------------------------------------------ #
    # Public                                                               #
    # ------------------------------------------------------------------ #

    @property
    def model_available(self) -> bool:
        return self._model is not None

    @property
    def model_error(self) -> str:
        return self._model_error

    def reset_tracker(self) -> None:
        """Reset temporal tracking state (call when a new game is loaded)."""
        self._tracker.reset()

    def run_ply(
        self,
        ply: int,
        board_history: List[chess.Board],
    ) -> PlyAnalysis:
        """Run the full pipeline for one ply.

        Args:
            ply:           Current half-move number (1-indexed).
            board_history: List of boards (oldest first, newest last), len ≤ 8.

        Returns:
            :class:`PlyAnalysis` with all computed fields populated.
        """
        t0 = time.perf_counter()
        board = board_history[-1]
        color = not board.turn  # side that JUST moved (attacker perspective)

        # ── Tensor encoding ───────────────────────────────────────────────
        tensor, _mask = _ENCODER.encode_window(board_history, attacker=color)
        tensor_t = torch.from_numpy(tensor).unsqueeze(0)  # (1, 112, 8, 8)

        # ── Neural forward pass ───────────────────────────────────────────
        logits_list: List[float] = []
        neural_probs: Dict[str, float] = {lbl: 1.0 / 6 for lbl in PLAN_LABELS}

        if self._model is None:
            error = self._model_error or "Model checkpoint not loaded."
        else:
            error = ""
            try:
                with torch.no_grad():
                    logits_t = self._model(tensor_t)
                logits_list = logits_t[0].tolist()
                from src.tracking.fusion import temperature_scale

                neural_probs = temperature_scale(logits_list, temperature=1.2)
            except Exception as exc:
                error = f"Model inference error: {exc}"

        # ── Rule engine ───────────────────────────────────────────────────
        rule_result = _RULE_ENGINE.evaluate_window(board_history)
        rule_raw: Dict[str, float] = rule_result.all_scores
        rule_raw.setdefault("NO_PLAN", 0.0)

        # ── Hybrid fusion (only when model is live) ───────────────────────
        if self._model is not None and not error:
            fused = self._fusion.fuse_probs(neural_probs, rule_raw)
        else:
            # Rule-only path — clearly labelled, never presented as neural
            from src.tracking.fusion import NO_PLAN, FusedPrediction, normalize_rule_scores

            rule_norm = normalize_rule_scores(rule_raw)
            top = max(rule_norm, key=rule_norm.get)
            conf = rule_norm[top]
            fused = FusedPrediction(
                predicted_class=top if conf >= 0.40 else NO_PLAN,
                class_id=PLAN_LABELS.index(top) if conf >= 0.40 else PLAN_LABELS.index(NO_PLAN),
                confidence=conf if conf >= 0.40 else 0.0,
                hybrid_scores=rule_norm,
                neural_probs={lbl: 1.0 / 6 for lbl in PLAN_LABELS},
                rule_scores=rule_norm,
                is_abstained=conf < 0.40,
                abstention_reason=(
                    "Model unavailable — using rule engine only." if conf < 0.40 else ""
                ),
                margin=0.0,
            )

        # ── Temporal tracking ─────────────────────────────────────────────
        self._tracker.update(ply, color, fused.hybrid_scores, board)
        white_state = PlayerPlanState(**vars(self._tracker.white))
        black_state = PlayerPlanState(**vars(self._tracker.black))

        # ── Explanation ───────────────────────────────────────────────────
        active_state = self._tracker.white if color == chess.WHITE else self._tracker.black
        explanation = _EXPLAINER.explain(
            plan=fused.predicted_class,
            confidence=fused.confidence,
            color=color,
            board=board,
            history=board_history,
            plan_state=active_state,
        )

        t1 = time.perf_counter()
        return PlyAnalysis(
            ply=ply,
            board=board,
            color=color,
            neural_probs=neural_probs,
            logits=logits_list,
            rule_scores=rule_raw,
            fused=fused,
            white_state=white_state,
            black_state=black_state,
            explanation=explanation,
            inference_ms=(t1 - t0) * 1000,
            model_available=self._model is not None and not error,
            error=error,
        )

    # ------------------------------------------------------------------ #
    # Private                                                              #
    # ------------------------------------------------------------------ #

    def _load_model(self) -> None:
        path = _CHECKPOINT_PATH
        if not path.is_file():
            self._model_error = f"Checkpoint not found: {path}"
            return
        try:
            self._model = load_deployable(path)
            self._model.eval()
        except Exception as exc:
            self._model = None
            self._model_error = f"Failed to load checkpoint ({path.name}): {exc}"


@st.cache_resource(show_spinner="Loading MindCheck model…")
def get_inference_engine() -> InferenceEngine:
    """Return the singleton :class:`InferenceEngine` for this session.

    Loaded once via ``@st.cache_resource``; subsequent calls return the
    cached instance with zero overhead.
    """
    return InferenceEngine()


@st.cache_data(show_spinner="Analysing game…", max_entries=10)
def run_full_game_analysis(
    _engine: InferenceEngine,
    _game_id: str,
    board_fens: Tuple[str, ...],
) -> List[PlyAnalysis]:
    """Pre-compute analysis for every ply of a game.

    Args:
        _engine:    Inference engine (not hashed by cache_data).
        _game_id:   Unique key for cache invalidation (e.g. White+Black+Date).
        board_fens: Tuple of FEN strings, one per ply (starting position first).

    Returns:
        List of :class:`PlyAnalysis`, one per ply (index 0 = after move 1).
    """
    # Reconstruct boards from FENs
    boards: List[chess.Board] = [chess.Board(fen) for fen in board_fens]

    _engine.reset_tracker()
    results: List[PlyAnalysis] = []

    for ply_idx in range(1, len(boards)):
        window_start = max(0, ply_idx - 8)
        history = boards[window_start : ply_idx + 1]
        try:
            analysis = _engine.run_ply(ply=ply_idx, board_history=history)
        except Exception as exc:
            # Wrap unexpected errors so the game can still be stepped through
            dummy_board = boards[ply_idx]
            from src.tracking.fusion import NO_PLAN

            analysis = PlyAnalysis(
                ply=ply_idx,
                board=dummy_board,
                color=not dummy_board.turn,
                neural_probs={lbl: 1.0 / 6 for lbl in PLAN_LABELS},
                logits=[],
                rule_scores={},
                fused=FusedPrediction(
                    predicted_class=NO_PLAN,
                    class_id=PLAN_LABELS.index(NO_PLAN),
                    confidence=0.0,
                    hybrid_scores={lbl: 0.0 for lbl in PLAN_LABELS},
                    neural_probs={lbl: 1.0 / 6 for lbl in PLAN_LABELS},
                    rule_scores={},
                    is_abstained=True,
                    abstention_reason=str(exc),
                    margin=0.0,
                ),
                white_state=PlayerPlanState(),
                black_state=PlayerPlanState(),
                explanation=_EXPLAINER.explain(NO_PLAN, 0.0, not dummy_board.turn, dummy_board),
                inference_ms=0.0,
                model_available=False,
                error=str(exc),
            )
        results.append(analysis)

    return results
