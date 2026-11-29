"""Tests for HybridFusionEngine — Subtasks 2.2.1–2.2.3."""

from __future__ import annotations

import pytest

from src.tracking.fusion import (
    NO_PLAN,
    PLAN_LABELS,
    HybridFusionEngine,
    normalize_rule_scores,
    temperature_scale,
)

# ── temperature_scale ─────────────────────────────────────────────────────────


def test_temperature_scale_sums_to_one():
    logits = [1.0, 0.5, 2.0, -1.0, 0.0, 0.3]
    probs = temperature_scale(logits)
    assert abs(sum(probs.values()) - 1.0) < 1e-6


def test_temperature_scale_all_positive():
    logits = [1.0, 0.5, 2.0, -1.0, 0.0, 0.3]
    probs = temperature_scale(logits)
    assert all(v > 0 for v in probs.values())


def test_temperature_scale_higher_T_flattens():
    logits = [2.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    low_t = temperature_scale(logits, temperature=0.5)
    high_t = temperature_scale(logits, temperature=2.0)
    # Higher T → lower max probability
    assert max(high_t.values()) < max(low_t.values())


def test_temperature_scale_invalid_T():
    with pytest.raises(ValueError):
        temperature_scale([1.0] * 6, temperature=0.0)


# ── normalize_rule_scores ─────────────────────────────────────────────────────


def test_normalize_rule_scores_sums_to_one():
    raw = {
        "K_STORM": 2.0,
        "Q_EXP": 1.0,
        "OUTPOST": 0.5,
        "ROOK_FILE": 0.5,
        "CHAIN_UNDERMINE": 0.0,
        "NO_PLAN": 1.0,
    }
    normed = normalize_rule_scores(raw)
    assert abs(sum(normed.values()) - 1.0) < 1e-6


def test_normalize_rule_scores_all_zero_safe():
    raw = {lbl: 0.0 for lbl in PLAN_LABELS}
    normed = normalize_rule_scores(raw)
    # All should be equal (ε prevents div-by-zero)
    vals = list(normed.values())
    assert abs(max(vals) - min(vals)) < 1e-5


def test_normalize_rule_scores_covers_all_labels():
    raw = {"K_STORM": 1.0}
    normed = normalize_rule_scores(raw)
    assert set(normed.keys()) == set(PLAN_LABELS)


# ── HybridFusionEngine.fuse ───────────────────────────────────────────────────


def _logits(winner: str, margin: float = 3.0) -> list:
    base = [0.0] * 6
    idx = PLAN_LABELS.index(winner)
    base[idx] = margin
    return base


def _rule(winner: str, score: float = 2.0) -> dict:
    raw = {lbl: 0.0 for lbl in PLAN_LABELS}
    raw[winner] = score
    return raw


def test_fuse_hybrid_scores_sum_to_one():
    engine = HybridFusionEngine()
    result = engine.fuse(_logits("OUTPOST"), _rule("OUTPOST"))
    assert abs(sum(result.hybrid_scores.values()) - 1.0) < 1e-5


def test_fuse_all_hybrid_scores_non_negative():
    engine = HybridFusionEngine()
    result = engine.fuse(_logits("K_STORM"), _rule("K_STORM"))
    assert all(v >= 0 for v in result.hybrid_scores.values())


def test_fuse_confident_prediction_not_abstained():
    engine = HybridFusionEngine()
    result = engine.fuse(_logits("ROOK_FILE", margin=5.0), _rule("ROOK_FILE", score=3.0))
    assert not result.is_abstained
    assert result.predicted_class == "ROOK_FILE"


def test_fuse_uniform_logits_abstains():
    engine = HybridFusionEngine(conf_threshold=0.40)
    uniform = [0.0] * 6
    uniform_rule = {lbl: 1.0 for lbl in PLAN_LABELS}
    result = engine.fuse(uniform, uniform_rule)
    assert result.is_abstained
    assert result.predicted_class == NO_PLAN


def test_fuse_close_margin_abstains():
    engine = HybridFusionEngine(margin_threshold=0.10)
    # Two classes nearly tied
    logits = [2.0, 1.95, 0.0, 0.0, 0.0, 0.0]
    rule = {
        "K_STORM": 1.0,
        "Q_EXP": 1.0,
        "OUTPOST": 0.0,
        "ROOK_FILE": 0.0,
        "CHAIN_UNDERMINE": 0.0,
        "NO_PLAN": 0.0,
    }
    result = engine.fuse(logits, rule)
    assert result.is_abstained


def test_fuse_abstain_reason_non_empty_when_abstained():
    engine = HybridFusionEngine()
    result = engine.fuse([0.0] * 6, {lbl: 0.0 for lbl in PLAN_LABELS})
    assert result.is_abstained
    assert result.abstention_reason != ""


# ── fuse_probs ────────────────────────────────────────────────────────────────


def test_fuse_probs_accepts_pre_computed_probs():
    engine = HybridFusionEngine()
    probs = {lbl: 1 / 6 for lbl in PLAN_LABELS}
    probs["OUTPOST"] = 0.60
    # Renormalize
    total = sum(probs.values())
    probs = {k: v / total for k, v in probs.items()}
    result = engine.fuse_probs(probs, _rule("OUTPOST"))
    assert result.predicted_class in PLAN_LABELS


# ── alpha parameter ───────────────────────────────────────────────────────────


def test_alpha_zero_uses_rule_only():
    engine = HybridFusionEngine(alpha=0.0)
    logits = _logits("K_STORM", margin=10.0)
    rule = _rule("ROOK_FILE", score=5.0)
    result = engine.fuse(logits, rule)
    # With alpha=0 the neural component is ignored
    assert result.predicted_class == "ROOK_FILE"


def test_alpha_one_uses_neural_only():
    engine = HybridFusionEngine(alpha=1.0)
    logits = _logits("K_STORM", margin=10.0)
    rule = _rule("ROOK_FILE", score=5.0)
    result = engine.fuse(logits, rule)
    assert result.predicted_class == "K_STORM"


def test_alpha_invalid_raises():
    with pytest.raises(ValueError):
        HybridFusionEngine(alpha=1.5)


# ── FusedPrediction structure ─────────────────────────────────────────────────


def test_fused_prediction_class_id_matches_label():
    engine = HybridFusionEngine()
    result = engine.fuse(_logits("OUTPOST", 5.0), _rule("OUTPOST", 3.0))
    if not result.is_abstained:
        assert result.class_id == PLAN_LABELS.index(result.predicted_class)


def test_fused_prediction_margin_non_negative():
    engine = HybridFusionEngine()
    result = engine.fuse(_logits("ROOK_FILE"), _rule("ROOK_FILE"))
    assert result.margin >= 0.0
