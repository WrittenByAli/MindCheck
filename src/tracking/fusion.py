"""Neural-rule evidence fusion engine (Task 2.2, Subtasks 2.2.1–2.2.3).

Blends calibrated neural probabilities with normalised symbolic rule scores:

    S_hybrid(c) = α · P_neural(c) + (1-α) · S_rule(c)

Default α = 0.70 (configurable via YAML / constructor).

Temperature scaling (2.2.1): P_neural = softmax(logits / T), T ≈ 1.2.
Rule normalization (2.2.1):   S_rule   = raw_scores / (sum + ε).
Abstention gates (2.2.3):
  - confidence gate:  max(S_hybrid) < θ_conf   (default 0.40)
  - margin gate:      top1 - top2  < θ_margin  (default 0.10)
  Abstained predictions are assigned NO_PLAN with status 'Strategically Ambiguous'.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

__all__ = [
    "FusedPrediction",
    "HybridFusionEngine",
    "temperature_scale",
    "normalize_rule_scores",
]

PLAN_LABELS: List[str] = [
    "K_STORM", "Q_EXP", "OUTPOST", "ROOK_FILE", "CHAIN_UNDERMINE", "NO_PLAN"
]
NO_PLAN = "NO_PLAN"
_EPS = 1e-8


# ── Output dataclass ──────────────────────────────────────────────────────────

@dataclass
class FusedPrediction:
    """Result of one fusion call."""

    predicted_class:   str
    class_id:          int
    confidence:        float                  # max hybrid score
    hybrid_scores:     Dict[str, float]       # all 6 hybrid probabilities
    neural_probs:      Dict[str, float]       # calibrated neural probabilities
    rule_scores:       Dict[str, float]       # normalised rule scores
    is_abstained:      bool  = False
    abstention_reason: str   = ""
    margin:            float = 0.0            # top1 - top2 hybrid gap


# ── Calibration helpers (Subtask 2.2.1) ──────────────────────────────────────

def temperature_scale(
    logits: Sequence[float],
    temperature: float = 1.2,
) -> Dict[str, float]:
    """Softmax with temperature scaling.  Returns label→probability dict."""
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}.")
    scaled = [l / temperature for l in logits]
    max_l  = max(scaled)
    exp    = [math.exp(v - max_l) for v in scaled]
    total  = sum(exp)
    probs  = [e / total for e in exp]
    return dict(zip(PLAN_LABELS, probs))


def normalize_rule_scores(raw: Dict[str, float]) -> Dict[str, float]:
    """L1-normalise rule scores to sum to 1.0.

    When all scores are near-zero (rule engine has no opinion) the result is
    a uniform distribution over PLAN_LABELS, so the hybrid blend always sums
    to 1.0 regardless of the rule engine's confidence.
    """
    total = sum(raw.values())
    if total < _EPS:
        uniform = 1.0 / len(PLAN_LABELS)
        return {label: uniform for label in PLAN_LABELS}
    return {label: raw.get(label, 0.0) / total for label in PLAN_LABELS}


# ── Fusion engine ─────────────────────────────────────────────────────────────

class HybridFusionEngine:
    """Blend calibrated neural probabilities with normalised rule scores.

    Parameters
    ----------
    alpha:        Weight on the neural component (0 = rule-only, 1 = neural-only).
    temperature:  Temperature for neural logit scaling.
    conf_threshold:   Abstention confidence gate.
    margin_threshold: Abstention margin gate.
    """

    def __init__(
        self,
        alpha:            float = 0.70,
        temperature:      float = 1.2,
        conf_threshold:   float = 0.40,
        margin_threshold: float = 0.10,
    ) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}.")
        self.alpha            = alpha
        self.temperature      = temperature
        self.conf_threshold   = conf_threshold
        self.margin_threshold = margin_threshold

    # ------------------------------------------------------------------ #
    # Main entry point                                                     #
    # ------------------------------------------------------------------ #

    def fuse(
        self,
        logits: Sequence[float],
        rule_raw: Dict[str, float],
    ) -> FusedPrediction:
        """Fuse neural logits and raw rule scores into a :class:`FusedPrediction`.

        Parameters
        ----------
        logits:    Raw model logits for the 6 plan classes (order: PLAN_LABELS).
        rule_raw:  Raw (unnormalised) rule scores from :class:`SymbolicRuleEngine`,
                   keyed by plan label.

        Returns
        -------
        :class:`FusedPrediction` with hybrid scores, abstention flag, etc.
        """
        neural = temperature_scale(logits, self.temperature)
        rule   = normalize_rule_scores(rule_raw)

        hybrid: Dict[str, float] = {
            label: self.alpha * neural[label] + (1.0 - self.alpha) * rule[label]
            for label in PLAN_LABELS
        }

        top1_label, top1_score = max(hybrid.items(), key=lambda kv: kv[1])
        sorted_scores = sorted(hybrid.values(), reverse=True)
        margin = sorted_scores[0] - sorted_scores[1] if len(sorted_scores) > 1 else 1.0

        # ── Abstention gates (Subtask 2.2.3) ──────────────────────────────
        is_abstained   = False
        abstain_reason = ""
        if top1_score < self.conf_threshold:
            is_abstained   = True
            abstain_reason = f"confidence {top1_score:.3f} < threshold {self.conf_threshold}"
        elif margin < self.margin_threshold:
            is_abstained   = True
            abstain_reason = f"margin {margin:.3f} < threshold {self.margin_threshold}"

        if is_abstained:
            final_class = NO_PLAN
            final_id    = PLAN_LABELS.index(NO_PLAN)
        else:
            final_class = top1_label
            final_id    = PLAN_LABELS.index(top1_label)

        return FusedPrediction(
            predicted_class   = final_class,
            class_id          = final_id,
            confidence        = top1_score,
            hybrid_scores     = hybrid,
            neural_probs      = neural,
            rule_scores       = rule,
            is_abstained      = is_abstained,
            abstention_reason = abstain_reason,
            margin            = margin,
        )

    def fuse_probs(
        self,
        neural_probs: Dict[str, float],
        rule_raw: Dict[str, float],
    ) -> FusedPrediction:
        """Fuse already-calibrated neural probabilities (skip temperature scaling).

        Use when probabilities are pre-computed (e.g. from :meth:`DeployableModel.predict_proba`).
        """
        rule = normalize_rule_scores(rule_raw)
        hybrid: Dict[str, float] = {
            label: self.alpha * neural_probs.get(label, 0.0) + (1.0 - self.alpha) * rule[label]
            for label in PLAN_LABELS
        }

        top1_label, top1_score = max(hybrid.items(), key=lambda kv: kv[1])
        sorted_scores = sorted(hybrid.values(), reverse=True)
        margin = sorted_scores[0] - sorted_scores[1] if len(sorted_scores) > 1 else 1.0

        is_abstained   = False
        abstain_reason = ""
        if top1_score < self.conf_threshold:
            is_abstained   = True
            abstain_reason = f"confidence {top1_score:.3f} < threshold {self.conf_threshold}"
        elif margin < self.margin_threshold:
            is_abstained   = True
            abstain_reason = f"margin {margin:.3f} < threshold {self.margin_threshold}"

        if is_abstained:
            final_class = NO_PLAN
            final_id    = PLAN_LABELS.index(NO_PLAN)
        else:
            final_class = top1_label
            final_id    = PLAN_LABELS.index(top1_label)

        return FusedPrediction(
            predicted_class   = final_class,
            class_id          = final_id,
            confidence        = top1_score,
            hybrid_scores     = hybrid,
            neural_probs      = neural_probs,
            rule_scores       = rule,
            is_abstained      = is_abstained,
            abstention_reason = abstain_reason,
            margin            = margin,
        )
