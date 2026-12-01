"""The v3 selection rules, gates and past-only rule baseline."""

from __future__ import annotations

import sys
from pathlib import Path

import chess
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import final_training as ft  # noqa: E402
import run_v3  # noqa: E402

from src.data.weak_labeler import RetrospectiveWeakLabeler  # noqa: E402

S1, S2, S3, S4 = run_v3.SCREEN


def test_baseline_wins_unless_a_change_gains_enough() -> None:
    assert run_v3.pick_winner({S1: 0.600, S2: 0.6049, S3: 0.601, S4: 0.590}) == S1
    assert run_v3.pick_winner({S1: 0.600, S2: 0.606, S3: 0.601, S4: 0.590}) == S2


def test_combined_run_must_beat_the_best_single_change() -> None:
    name = ft.combined_name(S2, S4)
    scores = {S1: 0.600, S2: 0.612, S3: 0.601, S4: 0.608}
    assert run_v3.qualifying(scores) == [S2, S4]
    assert run_v3.pick_winner({**scores, name: 0.616}, name) == S2
    assert run_v3.pick_winner({**scores, name: 0.618}, name) == name


def test_combined_variants_apply_both_changes_and_nothing_else() -> None:
    base = ft.VARIANTS[S1]
    for first, second in ((S2, S3), (S2, S4), (S3, S4)):
        combo = ft.VARIANTS[ft.combined_name(second, first)]
        assert combo == {**base, **ft.V3_CHANGES[first], **ft.V3_CHANGES[second]}


def _seed(score=0.62, raw=0.55, f1_gap=0.02, acc_gap=0.01):
    return {"score": score, "raw_f1": raw, "f1_gap": f1_gap, "acc_gap": acc_gap}


def test_validation_gates() -> None:
    good = {s: _seed() for s in (42, 123, 999)}
    assert all(g["passed"] for g in run_v3.validation_gates(good, 0.60).values())
    assert not run_v3.validation_gates(good, 0.615)["A"]["passed"]
    wide = {**good, 123: _seed(acc_gap=0.021)}
    assert run_v3.validation_gates(wide, 0.60)["B"] == {"passed": False, "failed_seeds": [123]}
    unstable = {**good, 999: _seed(raw=0.57)}
    assert not run_v3.validation_gates(unstable, 0.60)["C"]["passed"]


def test_holdout_gates() -> None:
    row = {"val_raw_f1": 0.55, "holdout_raw_f1": 0.545, "holdout_biased_f1": 0.62}
    seeds = {s: dict(row) for s in (42, 123, 999)}
    assert all(g["passed"] for g in run_v3.holdout_gates(seeds, 0.60, 42).values())
    assert not run_v3.holdout_gates(seeds, 0.615, 42)["E"]["passed"]
    seeds[999]["holdout_raw_f1"] = 0.52
    assert not run_v3.holdout_gates(seeds, 0.60, 42)["D"]["passed"]
    seeds[42]["holdout_biased_f1"] = 0.59  # the chosen seed must beat v1 itself
    assert not run_v3.holdout_gates(seeds, 0.60, 42)["E"]["passed"]


def test_filtered_mask_uses_confidence_and_material() -> None:
    rows = [
        {"weak_confidence": c, "material_balance": m}
        for c, m in (("0.55", "800"), ("0.5499", "0"), ("0.9", "-801"), ("1.0", "-800"))
    ]
    assert run_v3.filtered_mask(rows).tolist() == [True, False, False, True]


def test_metrics_against_hand_computed_values() -> None:
    y = np.array([0, 0, 1, 1, 2, 3, 4, 5])
    pred = np.array([0, 1, 1, 1, 2, 3, 4, 5])
    out = run_v3.metrics(y, pred)
    assert out["accuracy"] == 7 / 8
    assert out["per_class"]["K_STORM"] == {
        "precision": 1.0,
        "recall": 0.5,
        "f1": 2 / 3,
        "support": 2,
    }
    assert np.isclose(out["macro_f1"], (2 / 3 + 0.8 + 4) / 6)
    assert out["confusion_matrix"][0][:2] == [1, 1]


def test_bootstrap_difference_is_zero_for_identical_predictions() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 6, 600)
    games = [f"g{i // 20}" for i in range(600)]
    assert run_v3.bootstrap_f1_diff(y, y, y, games, draws=50) == [0.0, 0.0]
    worse = np.where(rng.random(600) < 0.5, (y + 1) % 6, y)
    low, high = run_v3.bootstrap_f1_diff(y, y, worse, games, draws=100)
    assert 0 < low <= high


def test_rule_baseline_ignores_moves_after_the_scored_ply() -> None:
    board = chess.Board("r5k1/8/3p4/3N4/4P3/8/8/R5K1 w - - 0 1")
    boards = [board.copy(stack=False)]
    for uci in ["a1b1", "a8b8", "b1a1", "b8a8", "d5c3", "a8b8"]:
        board.push_uci(uci)
        boards.append(board.copy(stack=False))
    labeler = RetrospectiveWeakLabeler()
    with_future = run_v3.rule_predictions_for_game(labeler, boards, [2])
    without_future = run_v3.rule_predictions_for_game(labeler, boards[:3], [2])
    assert with_future == without_future
    ply, four, eight, scores = with_future[0]
    assert (ply, four, eight) == (2, 2, 2) and scores[2] == 1.0  # White's outpost
