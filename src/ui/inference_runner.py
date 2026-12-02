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
from typing import Dict, List, Optional, Tuple, Union

import chess
import chess.pgn
import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st  # noqa: E402

from src.data.tensor_encoder import ChessTensorEncoder  # noqa: E402
from src.models.inference import (  # noqa: E402
    DeployableModel,
    EnsembleDeployableModel,
    load_deployable,
    load_ensemble,
)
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
    "ModelSpec",
    "MODEL_SPECS",
    "DEFAULT_MODEL_KEY",
    "InferenceEngine",
    "available_models",
    "get_inference_engine",
    "analyse_positions",
    "run_full_game_analysis",
]

_CHECKPOINT_DIR = _ROOT / "models" / "checkpoints"
_CHECKPOINT_PATH = _CHECKPOINT_DIR / "mindcheck_final.pt"


@dataclass(frozen=True)
class ModelSpec:
    """One selectable model configuration shown in the UI.

    ``checkpoint`` is the first (and usually only) file. ``extra_checkpoints`` lists
    any further files that, together with ``checkpoint``, form an averaged ensemble
    (see :data:`src.models.inference.EnsembleDeployableModel`); leave it empty for a
    single-file model.
    """

    key: str
    label: str
    checkpoint: Path
    fuse_rules: bool  # blend symbolic rule scores into the neural probabilities
    description: str
    extra_checkpoints: Tuple[Path, ...] = ()

    @property
    def all_checkpoints(self) -> Tuple[Path, ...]:
        return (self.checkpoint, *self.extra_checkpoints)


_V4_SEEDS = (42, 123, 999)
_V4_CHECKPOINTS = tuple(_CHECKPOINT_DIR / f"mindcheck_v4_ensemble_s{seed}.pt" for seed in _V4_SEEDS)

MODEL_SPECS: Dict[str, ModelSpec] = {
    "hybrid_v4": ModelSpec(
        key="hybrid_v4",
        label="Neural-rule hybrid v4 (3-seed ensemble, corrected labels)",
        checkpoint=_V4_CHECKPOINTS[0],
        extra_checkpoints=_V4_CHECKPOINTS[1:],
        fuse_rules=True,
        description=(
            "Three History CNNs trained on corrected side-to-move labels and ~34% more "
            "games (seeds 42/123/999), averaged, then blended 70/30 with the rule scores "
            "for the side to move. See docs/V4_PROTOCOL.md."
        ),
    ),
    "history_v4": ModelSpec(
        key="history_v4",
        label="History CNN v4 (3-seed ensemble, corrected labels)",
        checkpoint=_V4_CHECKPOINTS[0],
        extra_checkpoints=_V4_CHECKPOINTS[1:],
        fuse_rules=False,
        description="Pure neural output of the same 3-seed ensemble, no rule blending.",
    ),
    "hybrid": ModelSpec(
        key="hybrid",
        label="Neural-rule hybrid v1 (legacy, either-colour labels)",
        checkpoint=_CHECKPOINT_PATH,
        fuse_rules=True,
        description=(
            "History CNN probabilities (70%) blended with the symbolic rule scores for "
            "the side to move (30%). Kept for comparison; trained on labels that did not "
            "reliably track whose turn it was — see docs/PHASE1_GENERALIZATION_AUDIT.md."
        ),
    ),
    "history": ModelSpec(
        key="history",
        label="History CNN v1 (legacy, either-colour labels)",
        checkpoint=_CHECKPOINT_PATH,
        fuse_rules=False,
        description="Residual CNN reading the last 4 positions; pure neural output.",
    ),
    "baseline": ModelSpec(
        key="baseline",
        label="1-ply baseline CNN",
        checkpoint=_CHECKPOINT_DIR / "baseline_1ply.pt",
        fuse_rules=False,
        description="Same network trained on the current position only (no history).",
    ),
}
DEFAULT_MODEL_KEY = "hybrid_v4"


def available_models() -> Dict[str, bool]:
    """``{model_key: every one of its checkpoint files exists}`` for :data:`MODEL_SPECS`."""
    return {
        key: all(p.is_file() for p in spec.all_checkpoints) for key, spec in MODEL_SPECS.items()
    }


def _snapshot(state: PlayerPlanState) -> PlayerPlanState:
    """Copy a tracker state so later updates never change a stored snapshot."""
    snap = PlayerPlanState(**vars(state))
    snap.timeline = list(state.timeline)
    snap._history = list(state._history)
    return snap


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
    model_key: str = DEFAULT_MODEL_KEY
    model_label: str = ""


class InferenceEngine:
    """Wraps the full MindCheck inference pipeline.

    Instantiated once per session via :func:`get_inference_engine` and
    cached by ``@st.cache_resource``.
    """

    def __init__(self, model_key: str = DEFAULT_MODEL_KEY) -> None:
        if model_key not in MODEL_SPECS:
            raise ValueError(f"unknown model {model_key!r}; choose from {list(MODEL_SPECS)}")
        self.spec: ModelSpec = MODEL_SPECS[model_key]
        self._model: Optional[Union[DeployableModel, EnsembleDeployableModel]] = None
        self._model_error: str = ""
        # alpha=1.0 makes the "fused" scores exactly the neural probabilities while
        # keeping the same abstention gates, so every model is gated identically.
        self._fusion = HybridFusionEngine(
            alpha=0.70 if self.spec.fuse_rules else 1.0, temperature=1.2
        )
        self._tracker = TemporalPlanTracker()
        self._load_model()

    @property
    def model_key(self) -> str:
        return self.spec.key

    @property
    def model_label(self) -> str:
        return self.spec.label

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
        tracker: Optional[TemporalPlanTracker] = None,
    ) -> PlyAnalysis:
        """Run the full pipeline for one ply.

        Args:
            ply:           Current half-move number (1-indexed).
            board_history: List of boards (oldest first, newest last), len ≤ 8.
            tracker:       Temporal tracker to update; defaults to the engine's own.
                           Pass a private tracker when the engine is shared.

        Returns:
            :class:`PlyAnalysis` with all computed fields populated.
        """
        t0 = time.perf_counter()
        board = board_history[-1]
        color = board.turn  # side to move: the attacker perspective the model was trained on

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

        # ── Rule engine (same side as the model: the side to move) ────────
        side_rules = _RULE_ENGINE.evaluate_for_side(board_history, color)
        rule_raw: Dict[str, float] = {plan: float(sc) for plan, (sc, _ev) in side_rules.items()}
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
        trk = tracker if tracker is not None else self._tracker
        trk.update(ply, color, fused.hybrid_scores, board)
        white_state = _snapshot(trk.white)
        black_state = _snapshot(trk.black)

        # ── Explanation ───────────────────────────────────────────────────
        active_state = trk.white if color == chess.WHITE else trk.black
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
            model_key=self.spec.key,
            model_label=self.spec.label,
        )

    # ------------------------------------------------------------------ #
    # Private                                                              #
    # ------------------------------------------------------------------ #

    def _load_model(self) -> None:
        paths = self.spec.all_checkpoints
        missing = [p for p in paths if not p.is_file()]
        if missing:
            if len(paths) == 1:
                self._model_error = f"Checkpoint not found: {missing[0]}"
            else:
                self._model_error = (
                    f"{len(missing)} of {len(paths)} ensemble checkpoints not found "
                    f"(e.g. {missing[0]})."
                )
            return
        try:
            self._model = load_deployable(paths[0]) if len(paths) == 1 else load_ensemble(paths)
            self._model.eval()
        except Exception as exc:
            self._model = None
            self._model_error = f"Failed to load checkpoint ({paths[0].name}): {exc}"


@st.cache_resource(show_spinner="Loading MindCheck model…")
def get_inference_engine(model_key: str = DEFAULT_MODEL_KEY) -> InferenceEngine:
    """Return the cached :class:`InferenceEngine` for ``model_key``.

    Loaded once per model via ``@st.cache_resource``. The engine is shared by
    every session, so callers pass their own tracker (see
    :func:`analyse_positions`) instead of relying on the engine's tracker.
    """
    return InferenceEngine(model_key)


def _error_analysis(
    ply: int, board: chess.Board, exc: Exception, engine: InferenceEngine
) -> PlyAnalysis:
    from src.tracking.fusion import NO_PLAN

    return PlyAnalysis(
        ply=ply,
        board=board,
        color=board.turn,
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
        explanation=_EXPLAINER.explain(NO_PLAN, 0.0, board.turn, board),
        inference_ms=0.0,
        model_available=False,
        error=str(exc),
        model_key=engine.model_key,
        model_label=engine.model_label,
    )


def analyse_positions(
    engine: InferenceEngine,
    boards: List[chess.Board],
    start: int = 1,
    tracker: Optional[TemporalPlanTracker] = None,
) -> List[PlyAnalysis]:
    """Analyse ``boards[start:]`` (``boards[0]`` is the start position).

    Each ply sees at most 8 boards of history (the encoder's limit). ``tracker``
    carries the temporal state; pass the same tracker again to extend an
    analysis incrementally (e.g. while a game is being played).
    """
    trk = tracker if tracker is not None else TemporalPlanTracker()
    results: List[PlyAnalysis] = []
    for ply_idx in range(max(1, start), len(boards)):
        history = boards[max(0, ply_idx - 7) : ply_idx + 1]
        try:
            analysis = engine.run_ply(ply=ply_idx, board_history=history, tracker=trk)
        except Exception as exc:  # keep the game steppable after an unexpected error
            analysis = _error_analysis(ply_idx, boards[ply_idx], exc, engine)
        results.append(analysis)
    return results


@st.cache_data(show_spinner="Analysing game…", max_entries=10)
def run_full_game_analysis(
    _engine: InferenceEngine,
    _game_id: str,
    board_fens: Tuple[str, ...],
    model_key: str = DEFAULT_MODEL_KEY,
) -> List[PlyAnalysis]:
    """Pre-compute analysis for every ply of a game.

    Args:
        _engine:    Inference engine (not hashed by cache_data).
        _game_id:   Game identifier (informational; the FENs are the cache key).
        board_fens: Tuple of FEN strings, one per ply (starting position first).
        model_key:  Model whose output this is (part of the cache key).

    Returns:
        List of :class:`PlyAnalysis`, one per ply (index 0 = after move 1).
    """
    boards: List[chess.Board] = [chess.Board(fen) for fen in board_fens]
    return analyse_positions(_engine, boards, tracker=TemporalPlanTracker())
